//! Cross sections from tables, for molecules with too many lines to list, such as the CFCs.
//!
//! They are measured at a number of temperatures and pressures and published as tables over the
//! wavenumber. [`crate::io`] has readers for HITRAN's and LBLRTM's files.

use rayon::ThreadPool;

use crate::continuum::piecewise::{Piecewise, check_table};
use crate::continuum::{Sigma, cross_sections, state_vjp};
use crate::{Condition, Error, Result, State};

/// One torr, Pa.
pub(crate) const TORR: f64 = 101_325.0 / 760.0;

/// The cross section of a band at one temperature and pressure, for [`CrossSectionTable::new`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CrossSectionDataSet {
    /// The temperature, K.
    pub temperature: f64,
    /// The pressure, **Pa** (HITRAN's files have torr); 0 for one that is unknown or too low to
    /// matter.
    pub pressure: f64,
    /// The wavenumbers, cm⁻¹: at least two, strictly increasing.
    pub wavenumber: Vec<f64>,
    /// The cross section at the wavenumbers, cm² per molecule (HITRAN's unit). Measured ones can be
    /// negative, by their noise.
    pub cross_section: Vec<f64>,
}

/// The tabulated cross sections of a molecule, in one band or several, and their derivatives with
/// respect to the state.
///
/// [`read_hitran_xsc`](crate::io::read_hitran_xsc) and [`read_lblrtm_xs`](crate::io::read_lblrtm_xs)
/// make one from files.
///
/// Between the data sets of a band, σ is linear in ν, in ln(p + 1 torr) and in T: it is interpolated
/// to p at the nearest temperatures on either side of T, and then to T. Outside the data:
///
/// - Below the lowest and above the highest pressure of a temperature, σ is constant.
/// - Beyond the first and the last temperature, σ goes on linearly, by at most the range that the
///   temperatures span, and is constant from there on. With one temperature it does not depend on T.
/// - Outside the bands, σ is zero.
///
/// The logarithm is a better approximation than a σ linear in p, and the offset allows a pressure of
/// zero. σ does not depend on the VMR.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossSectionTable {
    /// In each band, by increasing temperature and, at a temperature, by increasing pressure.
    bands: Vec<Vec<CrossSectionDataSet>>,
    molecule: String,
}

impl CrossSectionTable {
    /// The cross sections in the bands `bands`, each given by data sets at different temperatures and
    /// pressures, in any order. The pressures need not be the same at each temperature. Data sets of
    /// a band may cover different ranges: at a wavenumber, those that cover it are used. Where a
    /// band covers wavenumbers of an earlier one, it replaces it: the bands are not added.
    ///
    /// Measured temperatures scatter: data sets at 202.3 and 202.4 K are two temperatures here. Give
    /// them the same one if they are meant to be; the readers do.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if there is no band or a band has no data set, two data sets of a band
    /// have the same temperature and pressure, a temperature is not finite and positive or a pressure
    /// not finite and non-negative, or a data set does not have at least two finite and strictly
    /// increasing wavenumbers with one finite cross section each.
    pub fn new(mut bands: Vec<Vec<CrossSectionDataSet>>) -> Result<CrossSectionTable> {
        if bands.is_empty() {
            return Err(Error::InvalidInput("there are no bands".into()));
        }
        for (b, band) in bands.iter_mut().enumerate() {
            if band.is_empty() {
                return Err(Error::InvalidInput(format!("band {b} has no data sets")));
            }
            for (s, set) in band.iter().enumerate() {
                check(set).map_err(|message| {
                    Error::InvalidInput(format!("band {b}, data set {s}: {message}"))
                })?;
            }
            band.sort_by(|a, b| {
                let by_pressure = || a.pressure.total_cmp(&b.pressure);
                a.temperature
                    .total_cmp(&b.temperature)
                    .then_with(by_pressure)
            });
            let same = |w: &&[CrossSectionDataSet]| {
                w[0].temperature == w[1].temperature && w[0].pressure == w[1].pressure
            };
            if let Some(w) = band.windows(2).find(same) {
                return Err(Error::InvalidInput(format!(
                    "band {b} has two data sets at {} K and {} Pa",
                    w[0].temperature, w[0].pressure
                )));
            }
        }
        Ok(CrossSectionTable {
            bands,
            molecule: String::new(),
        })
    }

    pub(crate) fn with_molecule(mut self, molecule: String) -> CrossSectionTable {
        self.molecule = molecule;
        self
    }

    /// The data sets of each band, by increasing temperature and, at a temperature, by increasing
    /// pressure.
    pub fn bands(&self) -> &[Vec<CrossSectionDataSet>] {
        &self.bands
    }

    /// The molecule as the files name it (`"CCl3F"`); empty for data sets given to
    /// [`new`](Self::new).
    pub fn molecule(&self) -> &str {
        &self.molecule
    }

    /// Cross sections σ (m²/molecule) at every grid point for every condition into `out`, row-major
    /// `[condition][grid point]`, as [`LineByLine::cross_section`](crate::LineByLine::cross_section).
    /// They are zero outside the bands.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if the grid is not finite and strictly increasing, if a condition
    /// is invalid (see [`Condition`]), or if `out` has the wrong length; `out` is then left
    /// unchanged.
    pub fn cross_section(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        out: &mut [f64],
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        self.cross_section_state_jacobian(grid, conditions, &[], out, &mut [], pool)
    }

    /// Cross sections, as [`cross_section`](Self::cross_section), and their derivatives with
    /// respect to the state directions `states`, into `jac`, row-major
    /// `[direction][condition][grid point]`, as
    /// [`LineByLine::cross_section_state_jacobian`](crate::LineByLine::cross_section_state_jacobian).
    /// The one with respect to the VMR is zero. The values and each direction's row do not depend on
    /// the other directions requested, nor on the number of threads.
    ///
    /// The derivatives are those of the interpolated σ: at a temperature or a pressure of the data,
    /// those of the interval above, except at the last temperature, whose derivative is that of the
    /// interval below. In particular, ∂σ/∂p is zero below the lowest pressure of the data and from
    /// the highest on.
    ///
    /// # Errors
    ///
    /// Those of [`cross_section`](Self::cross_section), and [`Error::InvalidInput`] if a direction
    /// is repeated or `jac` has the wrong length. On error, `out` and `jac` are left unchanged.
    pub fn cross_section_state_jacobian(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        states: &[State],
        out: &mut [f64],
        jac: &mut [f64],
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        let evaluate = |grid: &[f64], condition: &Condition, sigma: &mut [Sigma]| {
            self.evaluate(grid, condition, sigma);
        };
        cross_sections(grid, conditions, states, (out, jac), pool, evaluate)
    }

    /// The vector–Jacobian product of the cross sections: for a scalar L with `grad` = ∂L/∂σ,
    /// row-major `[condition][grid point]` (per m²/molecule), the gradient of L with respect to the
    /// state of every condition, row-major `[condition][T, p, VMR]`, as
    /// [`LineGradient::state`](crate::LineGradient::state). It needs no memory for the derivatives
    /// themselves, and does not depend on the number of threads.
    ///
    /// # Errors
    ///
    /// Those of [`cross_section`](Self::cross_section), with `grad` in place of `out`, and
    /// [`Error::InvalidInput`] if a value of `grad` is not finite.
    pub fn cross_section_vjp(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        grad: &[f64],
        pool: Option<&ThreadPool>,
    ) -> Result<Vec<f64>> {
        let evaluate = |grid: &[f64], condition: &Condition, sigma: &mut [Sigma]| {
            self.evaluate(grid, condition, sigma);
        };
        state_vjp(grid, conditions, grad, pool, evaluate)
    }

    fn evaluate(&self, grid: &[f64], condition: &Condition, sigma: &mut [Sigma]) {
        for band in &self.bands {
            evaluate(band, grid, condition, sigma);
        }
    }
}

/// What is wrong with a data set, if anything.
fn check(set: &CrossSectionDataSet) -> std::result::Result<(), String> {
    let (t, p) = (set.temperature, set.pressure);
    if !(t.is_finite() && t > 0.0) {
        return Err(format!("temperature {t} K must be finite and positive"));
    }
    if !(p.is_finite() && p >= 0.0) {
        return Err(format!("pressure {p} Pa must be finite and non-negative"));
    }
    check_table(&set.wavenumber, &set.cross_section, "cross section")
}

/// A data set's part in the interpolated σ.
struct Term {
    /// Its index in the band.
    set: usize,
    /// Its weight and the derivatives of that with respect to T and p.
    weight: [f64; 3],
}

/// σ and its derivatives at the points of `grid` that the band covers, for `condition`, into
/// `sigma`; the other points are left as they are.
fn evaluate(
    band: &[CrossSectionDataSet],
    grid: &[f64],
    condition: &Condition,
    sigma: &mut [Sigma],
) {
    let mut tables: Vec<Piecewise> = band
        .iter()
        .map(|s| Piecewise::new(&s.wavenumber, &s.cross_section))
        .collect();
    let ranges: Vec<(f64, f64)> = tables.iter().map(Piecewise::range).collect();
    // The points in the band's range (some may be in none of its data sets).
    let first = ranges.iter().fold(f64::INFINITY, |a, r| a.min(r.0));
    let last = ranges.iter().fold(f64::NEG_INFINITY, |a, r| a.max(r.1));
    let start = grid.partition_point(|&nu| nu < first);
    let end = grid.partition_point(|&nu| nu <= last);
    // The terms are the same as long as the same data sets cover ν: below `before`, where another one
    // starts, and up to `until`, where one ends.
    let mut terms = Vec::new();
    let (mut before, mut until) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (&nu, point) in grid[start..end].iter().zip(&mut sigma[start..end]) {
        if nu >= before || nu > until {
            terms = interpolate(band, |set| tables[set].covers(nu), condition);
            let starts = ranges.iter().map(|r| r.0).filter(|&v| v > nu);
            let ends = ranges.iter().map(|r| r.1).filter(|&v| v >= nu);
            before = starts.fold(f64::INFINITY, f64::min);
            until = ends.fold(f64::INFINITY, f64::min);
        }
        if terms.is_empty() {
            continue;
        }
        let mut sum = [0.0; 3];
        for term in &terms {
            // From cm² to m².
            let s = 1e-4 * tables[term.set].read(nu);
            for (sum, w) in sum.iter_mut().zip(&term.weight) {
                *sum += w * s;
            }
        }
        *point = [sum[0], sum[1], sum[2], 0.0];
    }
}

/// The weights of the data sets that `covers` accepts, at the state `condition`: two temperatures at
/// most, with two pressures each at most, and nothing if it accepts none.
fn interpolate(
    band: &[CrossSectionDataSet],
    covers: impl Fn(usize) -> bool,
    condition: &Condition,
) -> Vec<Term> {
    // The indices of the data sets at each temperature, by increasing temperature and pressure.
    let mut temperatures: Vec<(f64, Vec<usize>)> = Vec::new();
    for (i, set) in band.iter().enumerate().filter(|(i, _)| covers(*i)) {
        match temperatures.last_mut() {
            Some((t, sets)) if *t == set.temperature => sets.push(i),
            _ => temperatures.push((set.temperature, vec![i])),
        }
    }
    let (t, p) = (condition.temperature, condition.pressure);
    let mut terms = Vec::with_capacity(4);
    let mut add = |sets: &[usize], weight: f64, by_t: f64| {
        for (set, w, by_p) in pressures(band, sets, p).into_iter().flatten() {
            terms.push(Term {
                set,
                weight: [weight * w, by_t * w, weight * by_p],
            });
        }
    };
    match &temperatures[..] {
        [] => (),
        [(_, only)] => add(only, 1.0, 0.0),
        [(first, _), .., (last, _)] => {
            // The interval that holds T, or the first or the last one.
            let above = temperatures.partition_point(|(v, _)| *v <= t);
            let above = above.clamp(1, temperatures.len() - 1);
            let ((a, colder), (b, warmer)) = (&temperatures[above - 1], &temperatures[above]);
            let span = last - first;
            let limited = t.clamp(first - span, last + span);
            let s = (limited - a) / (b - a);
            let by_t = if limited == t { 1.0 / (b - a) } else { 0.0 };
            add(colder, 1.0 - s, -by_t);
            add(warmer, s, by_t);
        }
    }
    terms
}

/// The weights at the pressure `p` of the data sets `sets` (at least one, all at one temperature, by
/// increasing pressure), and their derivatives with respect to p.
fn pressures(
    band: &[CrossSectionDataSet],
    sets: &[usize],
    p: f64,
) -> [Option<(usize, f64, f64)>; 2] {
    let above = sets.partition_point(|&i| band[i].pressure <= p);
    if above == 0 || above == sets.len() {
        return [Some((sets[above.saturating_sub(1)], 1.0, 0.0)), None];
    }
    let (a, b) = (sets[above - 1], sets[above]);
    let x = |p: f64| ((p + TORR) / (band[a].pressure + TORR)).ln();
    let interval = x(band[b].pressure);
    let s = x(p) / interval;
    let by_p = 1.0 / ((p + TORR) * interval);
    [Some((a, 1.0 - s, -by_p)), Some((b, s, by_p))]
}
