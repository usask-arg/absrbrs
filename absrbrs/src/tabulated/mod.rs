//! Cross sections from tables, for molecules with too many lines to list, such as the CFCs.
//!
//! They are measured at a number of temperatures and pressures and published as tables over the
//! wavenumber. [`crate::io`] has readers for HITRAN's and LBLRTM's files.

mod broaden;

use std::sync::{Arc, OnceLock};

use rayon::ThreadPool;

use self::broaden::{Broadened, Spectrum};
use crate::continuum::piecewise::{Piecewise, check_table};
use crate::continuum::{Sigma, cross_sections, state_vjp};
use crate::state::{ATM, T_REF};
use crate::{Condition, Error, Result, State};

/// One torr, Pa.
pub(crate) const TORR: f64 = 101_325.0 / 760.0;

/// The cross section of a band at one temperature and pressure, for [`CrossSectionTable::new`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CrossSectionDataSet {
    /// The temperature, K.
    pub temperature: f64,
    /// The pressure, **Pa** (HITRAN's files have torr); 0 for one that is too low to matter.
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
/// [`read_hitran_xsc`](crate::io::read_hitran_xsc) and
/// [`read_lblrtm_xs`](crate::io::read_lblrtm_xs) make one from files.
///
/// Between the data sets of a band, σ is linear in ν, in ln(p + 1 torr) and in T: it is
/// interpolated to p at the nearest temperatures on either side of T, and then to T. Outside the
/// data:
///
/// - Above the highest pressure p′ of a temperature, the table for p′ is broadened to p: it is
///   convolved with a Lorentzian of the half width γ_air (296 K/T)^n_air (p − p′), beyond its ends
///   continued by its mirror image. Many tables were measured at a low pressure, and are too sharp
///   for a higher one. γ_air and n_air are about those of many heavy molecules, unless
///   [`with_broadening`](Self::with_broadening) gives the molecule's own or turns the broadening
///   off.
/// - Below the lowest pressure of a temperature, σ is constant.
/// - Beyond the first and the last temperature, σ goes on linearly, by at most the range that the
///   temperatures span, and is constant from there on. With one temperature it does not depend on
///   T. Neither holds for the width of the broadening, which is always that at T.
/// - Outside the bands, σ is zero.
///
/// The logarithm is a better approximation than a σ linear in p, and the offset allows a pressure
/// of zero. σ does not depend on the VMR.
#[derive(Clone, Debug)]
pub struct CrossSectionTable {
    /// In each band, by increasing temperature and, at a temperature, by increasing pressure.
    bands: Vec<Vec<CrossSectionDataSet>>,
    /// The transforms of the data sets in `bands` that have been broadened so far. They depend on
    /// the data only, so that every call after the first can use them.
    spectra: Arc<Vec<Vec<OnceLock<Spectrum>>>>,
    molecule: String,
    /// The half width by which a table is broadened above the pressure that it was measured at,
    /// cm⁻¹/atm at 296 K, and the exponent of its temperature dependence.
    gamma_air: f64,
    n_air: f64,
}

impl PartialEq for CrossSectionTable {
    fn eq(&self, other: &Self) -> bool {
        // All but `spectra`, which follow from the bands.
        let broadening = |t: &Self| [t.gamma_air, t.n_air];
        self.bands == other.bands
            && self.molecule == other.molecule
            && broadening(self) == broadening(other)
    }
}

impl CrossSectionTable {
    /// The γ_air of a new table, cm⁻¹/atm: about that of many heavy molecules, for which the lines
    /// are mostly not known.
    pub const DEFAULT_GAMMA_AIR: f64 = 0.08;
    /// The n_air of a new table.
    pub const DEFAULT_N_AIR: f64 = 0.75;

    /// The cross sections in the bands `bands`, each given by data sets at different temperatures
    /// and pressures, in any order. The pressures need not be the same at each temperature. Data
    /// sets of a band may cover different ranges: at a wavenumber, those that cover it are used.
    /// Where a band covers wavenumbers of an earlier one, it replaces it: the bands are not added.
    ///
    /// Measured temperatures scatter: data sets at 202.3 and 202.4 K are two temperatures here.
    /// Give them the same one if they are meant to be; the readers do.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if there is no band or a band has no data set, two data sets of a
    /// band have the same temperature and pressure, a temperature is not finite and positive or a
    /// pressure not finite and non-negative, or a data set does not have at least two finite and
    /// strictly increasing wavenumbers with one finite cross section each.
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
            spectra: Arc::new(bands.iter().map(|sets| not_yet(sets)).collect()),
            bands,
            molecule: String::new(),
            gamma_air: Self::DEFAULT_GAMMA_AIR,
            n_air: Self::DEFAULT_N_AIR,
        })
    }

    /// The table with the broadening `gamma_air` (HITRAN's γ_air: the half width at half maximum at
    /// 296 K, cm⁻¹/atm) and `n_air` (its temperature exponent) for pressures above the highest that
    /// was measured. That of the molecule's lines is best, if it is known; `gamma_air` = 0 turns
    /// the broadening off.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if `gamma_air` is not finite and non-negative or `n_air` not finite.
    pub fn with_broadening(mut self, gamma_air: f64, n_air: f64) -> Result<CrossSectionTable> {
        if !(gamma_air.is_finite() && gamma_air >= 0.0) {
            return Err(Error::InvalidInput(format!(
                "gamma_air {gamma_air} cm⁻¹/atm must be finite and non-negative"
            )));
        }
        if !n_air.is_finite() {
            return Err(Error::InvalidInput(format!("n_air {n_air} must be finite")));
        }
        (self.gamma_air, self.n_air) = (gamma_air, n_air);
        Ok(self)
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

    /// The broadening above the highest measured pressure, cm⁻¹/atm at 296 K; see
    /// [`with_broadening`](Self::with_broadening).
    pub fn gamma_air(&self) -> f64 {
        self.gamma_air
    }

    /// The temperature exponent of [`gamma_air`](Self::gamma_air).
    pub fn n_air(&self) -> f64 {
        self.n_air
    }

    /// Cross sections σ (m²/molecule) at every grid point for every condition into `out`, row-major
    /// `[condition][grid point]`, as
    /// [`LineByLine::cross_section`](crate::LineByLine::cross_section). They are zero outside the
    /// bands.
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
    /// The one with respect to the VMR is zero. The values and each direction's row do not depend
    /// on the other directions requested, nor on the number of threads.
    ///
    /// The derivatives are those of the interpolated σ: at a temperature or a pressure of the data,
    /// those of the interval above, except at the last temperature, whose derivative is that of the
    /// interval below. In particular, ∂σ/∂p is zero below the lowest pressure of the data, and that
    /// of the broadening from the highest on.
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
        let prepare = |condition: &Condition| self.at(condition);
        let evaluate = |grid: &[f64], at: &At, sigma: &mut [Sigma]| {
            self.evaluate(at, grid, sigma);
        };
        let output = (out, jac);
        cross_sections(grid, conditions, states, output, pool, prepare, evaluate)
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
        let prepare = |condition: &Condition| self.at(condition);
        let evaluate = |grid: &[f64], at: &At, sigma: &mut [Sigma]| {
            self.evaluate(at, grid, sigma);
        };
        state_vjp(grid, conditions, grad, pool, prepare, evaluate)
    }

    fn at(&self, condition: &Condition) -> At {
        let per_atm = self.gamma_air * (T_REF / condition.temperature).powf(self.n_air);
        At {
            condition: *condition,
            width: (self.gamma_air > 0.0)
                .then_some([per_atm / ATM, -self.n_air / condition.temperature]),
            broadened: self.bands.iter().map(|sets| not_yet(sets)).collect(),
        }
    }

    /// σ and its derivatives at the points of `grid` that the bands cover, into `sigma`; the other
    /// points are left as they are.
    fn evaluate(&self, at: &At, grid: &[f64], sigma: &mut [Sigma]) {
        for ((sets, spectra), broadened) in
            (self.bands.iter().zip(self.spectra.iter())).zip(&at.broadened)
        {
            let ranges: Vec<(f64, f64)> = sets
                .iter()
                .map(|s| (s.wavenumber[0], s.wavenumber[s.wavenumber.len() - 1]))
                .collect();
            // The points in the band's range (some may be in none of its data sets).
            let first = ranges.iter().fold(f64::INFINITY, |a, r| a.min(r.0));
            let last = ranges.iter().fold(f64::NEG_INFINITY, |a, r| a.max(r.1));
            let start = grid.partition_point(|&nu| nu < first);
            let end = grid.partition_point(|&nu| nu <= last);
            let (mut grid, mut sigma) = (&grid[start..end], &mut sigma[start..end]);
            while let Some(&nu) = grid.first() {
                // The terms are the same as long as the same data sets cover ν: below `before`,
                // where another one starts, and up to `until`, where one ends.
                let covers = |set: usize| ranges[set].0 <= nu && nu <= ranges[set].1;
                let starts = ranges.iter().map(|r| r.0).filter(|&v| v > nu);
                let ends = ranges.iter().map(|r| r.1).filter(|&v| v >= nu);
                let before = starts.fold(f64::INFINITY, f64::min);
                let until = ends.fold(f64::INFINITY, f64::min);
                let n = grid.partition_point(|&nu| nu < before && nu <= until);
                let terms: Vec<Reader> = (interpolate(sets, covers, &at.condition).into_iter())
                    .map(|term| {
                        reader(
                            &sets[term.set],
                            &spectra[term.set],
                            &term,
                            at,
                            &broadened[term.set],
                        )
                    })
                    .collect();
                let (points, others) = std::mem::take(&mut sigma).split_at_mut(n);
                if !terms.is_empty() {
                    add(terms, &grid[..n], points);
                }
                (grid, sigma) = (&grid[n..], others);
            }
        }
    }
}

/// For each data set of a band, something that is made when it is needed.
fn not_yet<T>(sets: &[CrossSectionDataSet]) -> Vec<OnceLock<T>> {
    sets.iter().map(|_| OnceLock::new()).collect()
}

/// What the tiles of a condition share.
struct At {
    condition: Condition,
    /// If the tables are broadened: ∂w/∂p of the half width w, cm⁻¹/Pa, and ∂ ln w/∂T.
    width: Option<[f64; 2]>,
    /// The data sets that have been broadened to the condition's pressure, for each band.
    broadened: Vec<Vec<OnceLock<Broadened>>>,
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
    /// Whether the pressure is at least the highest at the data set's temperature, which is its.
    highest: bool,
}

/// A term with its tables.
struct Reader<'a> {
    weight: [f64; 3],
    table: Piecewise<'a>,
    /// If it is broadened: the derivative of σ with respect to the half width, and its part in
    /// those with respect to T and p.
    by_width: Option<(Piecewise<'a>, [f64; 2])>,
}

/// The points of [`add`] at a time.
const BLOCK: usize = 256;

/// The sum of `terms` at the points of `grid`, into `sigma`.
fn add(mut terms: Vec<Reader>, grid: &[f64], sigma: &mut [Sigma]) {
    for (grid, sigma) in grid.chunks(BLOCK).zip(sigma.chunks_mut(BLOCK)) {
        let mut sums = [[0.0; BLOCK]; 3];
        let mut values = [0.0; BLOCK];
        let mut add = |table: &mut Piecewise, sums: &mut [[f64; BLOCK]], weights: &[f64]| {
            table.read_all(grid, &mut values[..grid.len()]);
            for (sum, w) in sums.iter_mut().zip(weights) {
                for (sum, s) in sum.iter_mut().zip(&values) {
                    // From cm² to m².
                    *sum += w * (1e-4 * s);
                }
            }
        };
        for term in &mut terms {
            add(&mut term.table, &mut sums, &term.weight);
            if let Some((table, by_state)) = &mut term.by_width {
                add(table, &mut sums[1..], by_state);
            }
        }
        for (i, point) in sigma.iter_mut().enumerate() {
            *point = [sums[0][i], sums[1][i], sums[2][i], 0.0];
        }
    }
}

/// The tables of `term`, one of the band `band`, at the condition of `at`. `broadened` is where the
/// tiles of the condition share its data set after the broadening.
fn reader<'a>(
    set: &'a CrossSectionDataSet,
    spectrum: &OnceLock<Spectrum>,
    term: &Term,
    at: &At,
    broadened: &'a OnceLock<Broadened>,
) -> Reader<'a> {
    let (x, y) = (&set.wavenumber, &set.cross_section);
    let (Some([per_pa, by_t]), true) = (at.width, term.highest) else {
        return Reader {
            weight: term.weight,
            table: Piecewise::new(x, y),
            by_width: None,
        };
    };
    let width = per_pa * (at.condition.pressure - set.pressure);
    let broadened = broadened.get_or_init(|| {
        let spectrum = spectrum.get_or_init(|| Spectrum::new(x, y));
        spectrum.broadened(x, y, width)
    });
    let by_state = [term.weight[0] * by_t * width, term.weight[0] * per_pa];
    Reader {
        weight: term.weight,
        table: Piecewise::new(x, &broadened.values),
        by_width: Some((Piecewise::new(x, &broadened.by_width), by_state)),
    }
}

/// The weights of the data sets that `covers` accepts, at the state `condition`: two temperatures
/// at most, with two pressures each at most, and nothing if it accepts none.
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
        let highest = band[sets[sets.len() - 1]].pressure <= p;
        for (set, w, by_p) in pressures(band, sets, p).into_iter().flatten() {
            terms.push(Term {
                set,
                weight: [weight * w, by_t * w, weight * by_p],
                highest,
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

/// The weights at the pressure `p` of the data sets `sets` (at least one, all at one temperature,
/// by increasing pressure), and their derivatives with respect to p.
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
