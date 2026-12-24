//! Collision-induced absorption: the absorption by pairs of colliding molecules, A and B, that
//! neither absorbs alone.
//!
//! The absorption coefficient is k(ν, T) ρ_A ρ_B, with ρ the number densities and k the binary
//! coefficient, which is tabulated. Per molecule of A, the cross section is
//!
//! σ(ν) = k(ν, T)·ρ_B = k(ν, T)·VMR_B·p/(k_B T).
//!
//! k is linear between the tabulated wavenumbers and between the temperatures of the tables, and
//! constant beyond the first and the last of these.

use rayon::ThreadPool;

use super::{Sigma, cross_sections};
use crate::state::K_B;
use crate::{Condition, Error, Result, State};

/// The binary absorption coefficient of a band at one temperature, for
/// [`CollisionInducedAbsorption::new`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CiaDataSet {
    /// The temperature, K.
    pub temperature: f64,
    /// The wavenumbers, cm⁻¹: at least two, strictly increasing.
    pub wavenumber: Vec<f64>,
    /// The coefficient k at the wavenumbers, cm⁵ molecule⁻² (HITRAN's unit). Measured ones can be
    /// negative, by their noise.
    pub coefficient: Vec<f64>,
}

/// The collision-induced absorption by a pair of molecules, A–B: its cross sections, per molecule
/// of A, and their derivatives with respect to the state.
///
/// [`read_hitran_cia`](crate::io::read_hitran_cia) makes one from a file of HITRAN's.
///
/// The VMR of a [`Condition`] is that of the *partner* B here: that of N₂ for O₂–N₂, that of O₂ for
/// O₂–O₂, and 1 for O₂ with dry air. The absorption coefficient is the cross section times the
/// number density of A.
#[derive(Clone, Debug, PartialEq)]
pub struct CollisionInducedAbsorption {
    /// In each band, by increasing temperature.
    bands: Vec<Vec<CiaDataSet>>,
    pair: String,
}

impl CollisionInducedAbsorption {
    /// The absorption in the bands `bands`, each given by data sets at different temperatures, in
    /// any order. Data sets of a band may cover different ranges: at a wavenumber, those that cover
    /// it are used. Where a band covers wavenumbers of an earlier one, it replaces it: the bands
    /// are not added.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if there is no band or a band has no data set, two data sets of a band
    /// have the same temperature, a temperature is not finite and positive, or a data set does not
    /// have at least two finite and strictly increasing wavenumbers with one finite coefficient
    /// each.
    pub fn new(mut bands: Vec<Vec<CiaDataSet>>) -> Result<CollisionInducedAbsorption> {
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
            band.sort_by(|a, b| a.temperature.total_cmp(&b.temperature));
            if let Some(w) = band
                .windows(2)
                .find(|w| w[0].temperature == w[1].temperature)
            {
                return Err(Error::InvalidInput(format!(
                    "band {b} has two data sets at {} K",
                    w[0].temperature
                )));
            }
        }
        Ok(CollisionInducedAbsorption {
            bands,
            pair: String::new(),
        })
    }

    pub(crate) fn with_pair(mut self, pair: String) -> CollisionInducedAbsorption {
        self.pair = pair;
        self
    }

    /// The data sets of each band, by increasing temperature.
    pub fn bands(&self) -> &[Vec<CiaDataSet>] {
        &self.bands
    }

    /// The pair of molecules that the file names, A before B (`"O2-N2"`); empty for data sets
    /// given to [`new`](Self::new).
    pub fn pair(&self) -> &str {
        &self.pair
    }

    /// Cross sections σ (m² per molecule of A) at every grid point for every condition, whose VMR
    /// is that of B, into `out`, row-major `[condition][grid point]`, as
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
    /// respect to the state directions `states` ([`State::Vmr`] is the VMR of B), into `jac`,
    /// row-major `[direction][condition][grid point]`, as
    /// [`LineByLine::cross_section_state_jacobian`](crate::LineByLine::cross_section_state_jacobian).
    /// The values and each direction's row do not depend on the other directions requested, nor on
    /// the number of threads.
    ///
    /// The temperature derivative is that of the interpolated k: at a temperature of the data it is
    /// the one of the interval above.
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
            for band in &self.bands {
                evaluate(band, grid, condition, sigma);
            }
        };
        cross_sections(grid, conditions, states, (out, jac), pool, evaluate)
    }
}

/// What is wrong with a data set, if anything.
fn check(set: &CiaDataSet) -> std::result::Result<(), String> {
    let (nu, k) = (&set.wavenumber, &set.coefficient);
    if !(set.temperature.is_finite() && set.temperature > 0.0) {
        let t = set.temperature;
        return Err(format!("temperature {t} K must be finite and positive"));
    }
    if nu.len() != k.len() {
        let (n, m) = (nu.len(), k.len());
        return Err(format!("{n} wavenumbers, but {m} coefficients"));
    }
    if nu.len() < 2 {
        let n = nu.len();
        return Err(format!("at least 2 wavenumbers are needed, not {n}"));
    }
    for (name, column) in [("wavenumber", nu), ("coefficient", k)] {
        if let Some(i) = column.iter().position(|v| !v.is_finite()) {
            let v = column[i];
            return Err(format!("the {name} at index {i} is not finite: {v}"));
        }
    }
    if let Some(i) = (1..nu.len()).find(|&i| nu[i] <= nu[i - 1]) {
        let (a, b) = (nu[i - 1], nu[i]);
        return Err(format!(
            "the wavenumbers must increase, but {b} at index {i} follows {a}"
        ));
    }
    Ok(())
}

/// A data set read at increasing wavenumbers.
struct Reader<'a> {
    set: &'a CiaDataSet,
    /// The interval of the last wavenumber read: it starts at this index.
    at: Option<usize>,
}

impl Reader<'_> {
    fn covers(&self, nu: f64) -> bool {
        let table = &self.set.wavenumber;
        table[0] <= nu && nu <= table[table.len() - 1]
    }

    /// k at `nu`, which the set covers and which is not below the last one read.
    fn read(&mut self, nu: f64) -> f64 {
        let (table, k) = (&self.set.wavenumber, &self.set.coefficient);
        // The interval whose upper end is the first wavenumber not below `nu`.
        let mut i = self
            .at
            .unwrap_or_else(|| table.partition_point(|&v| v < nu).saturating_sub(1));
        while table[i + 1] < nu {
            i += 1;
        }
        self.at = Some(i);
        let s = (nu - table[i]) / (table[i + 1] - table[i]);
        (1.0 - s) * k[i] + s * k[i + 1]
    }
}

/// σ and its derivatives at the points of `grid` that the band covers, for `condition`, into
/// `sigma`; the other points are left as they are.
fn evaluate(band: &[CiaDataSet], grid: &[f64], condition: &Condition, sigma: &mut [Sigma]) {
    // The points in the band's range (some may be in none of its data sets).
    let first = band.iter().map(|s| s.wavenumber[0]);
    let last = band.iter().map(|s| s.wavenumber[s.wavenumber.len() - 1]);
    let (first, last) = (
        first.fold(f64::INFINITY, f64::min),
        last.fold(f64::NEG_INFINITY, f64::max),
    );
    let start = grid.partition_point(|&nu| nu < first);
    let end = grid.partition_point(|&nu| nu <= last);
    if start == end {
        return;
    }
    let (grid, sigma) = (&grid[start..end], &mut sigma[start..end]);
    let (t, p, vmr) = (condition.temperature, condition.pressure, condition.vmr);
    let mut sets: Vec<Reader> = band.iter().map(|set| Reader { set, at: None }).collect();
    let (colder, warmer) = sets.split_at_mut(band.partition_point(|s| s.temperature <= t));
    // The number density per unit of VMR and pressure, and the conversion from cm⁵ to m⁵.
    let density = 1e-10 / (K_B * t);
    for (&nu, point) in grid.iter().zip(sigma) {
        // The nearest temperatures on either side among the sets that cover ν.
        let below = colder.iter_mut().rev().find(|s| s.covers(nu));
        let above = warmer.iter_mut().find(|s| s.covers(nu));
        let (k, d_k) = match (below, above) {
            (None, None) => continue,
            (Some(only), None) | (None, Some(only)) => (only.read(nu), 0.0),
            (Some(a), Some(b)) => {
                let (t_a, t_b) = (a.set.temperature, b.set.temperature);
                let (k_a, k_b) = (a.read(nu), b.read(nu));
                let s = (t - t_a) / (t_b - t_a);
                ((1.0 - s) * k_a + s * k_b, (k_b - k_a) / (t_b - t_a))
            }
        };
        let factor = vmr * p * density;
        *point = [
            k * factor,
            (d_k - k / t) * factor,
            k * vmr * density,
            k * p * density,
        ];
    }
}
