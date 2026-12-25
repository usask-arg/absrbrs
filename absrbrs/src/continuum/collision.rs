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

use super::piecewise::{Piecewise, check_table};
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

    /// The absorption with the name `pair` for its pair of molecules, A before B (`"O2-N2"`).
    pub fn with_pair(mut self, pair: String) -> CollisionInducedAbsorption {
        self.pair = pair;
        self
    }

    /// The data sets of each band, by increasing temperature.
    pub fn bands(&self) -> &[Vec<CiaDataSet>] {
        &self.bands
    }

    /// The pair of molecules that the file names, A before B (`"O2-N2"`); empty for data sets
    /// given to [`new`](Self::new), unless [`with_pair`](Self::with_pair) names it.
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
        let output = (out, jac);
        cross_sections(
            grid,
            conditions,
            states,
            output,
            pool,
            Condition::clone,
            evaluate,
        )
    }
}

/// What is wrong with a data set, if anything.
fn check(set: &CiaDataSet) -> std::result::Result<(), String> {
    if !(set.temperature.is_finite() && set.temperature > 0.0) {
        let t = set.temperature;
        return Err(format!("temperature {t} K must be finite and positive"));
    }
    check_table(&set.wavenumber, &set.coefficient, "coefficient")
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
    let mut sets: Vec<(f64, Piecewise)> = band
        .iter()
        .map(|s| {
            let table = Piecewise::new(&s.wavenumber, &s.coefficient);
            (s.temperature, table)
        })
        .collect();
    let (colder, warmer) = sets.split_at_mut(band.partition_point(|s| s.temperature <= t));
    // The number density per unit of VMR and pressure, and the conversion from cm⁵ to m⁵.
    let density = 1e-10 / (K_B * t);
    for (&nu, point) in grid.iter().zip(sigma) {
        // The nearest temperatures on either side among the sets that cover ν.
        let below = colder.iter_mut().rev().find(|s| s.1.covers(nu));
        let above = warmer.iter_mut().find(|s| s.1.covers(nu));
        let (k, d_k) = match (below, above) {
            (None, None) => continue,
            (Some(only), None) | (None, Some(only)) => (only.1.read(nu), 0.0),
            (Some(a), Some(b)) => {
                let (t_a, t_b) = (a.0, b.0);
                let (k_a, k_b) = (a.1.read(nu), b.1.read(nu));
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
