//! The line-by-line engine (spec §7, the phase 1c-i design): cross sections and their state
//! Jacobians on a wavenumber grid, for a set of atmospheric conditions.
//!
//! A line contributes to the grid points ν with ν₀ − W ≤ ν < ν₀ + W, where ν₀ is its catalogue
//! (unshifted) centre and W the cutoff width; the profile is evaluated about the shifted centre
//! ν₀′. The window does not depend on the state, so σ is smooth in T, p and VMR.

mod params;
mod tile;

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use rayon::ThreadPool;

pub use params::{LineJacobianLayout, LineParam};
pub use tile::TILE;

use crate::faddeeva::Tier;
use crate::lines::{self, LineField, LineList};
use crate::partition::PartitionFunction;
use crate::state::{LineConstants, LineParameters, PartitionRatio, T_REF};
use crate::{Error, Result};

/// The options of a [`LineByLine`] calculator.
///
/// Build them from the default with the `with_*` methods:
///
/// ```
/// use absrbrs::{Options, faddeeva::Tier};
/// let options = Options::default().with_tier(Tier::Accurate).with_cutoff(10.0);
/// assert_eq!(options.cutoff, 10.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Options {
    /// The accuracy tier of the Faddeeva kernel. Default [`Tier::Fast`].
    pub tier: Tier,
    /// The cutoff width W, cm⁻¹: a line contributes to the grid points ν with
    /// ν₀ − W ≤ ν < ν₀ + W. Default 25.
    pub cutoff: f64,
    /// When `Some(s)`, the lines with S_ref < s (cm⁻¹/(molecule cm⁻²)) are dropped. Default
    /// `None` (no culling). sasktran2's `cull_factor` f selects the same lines with
    /// s = f · k_B · 10⁻⁷ · 296 / max p_self (k_B in J/K, p_self in Pa).
    pub cull_below: Option<f64>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            tier: Tier::Fast,
            cutoff: 25.0,
            cull_below: None,
        }
    }
}

impl Options {
    /// These options with the kernel tier `tier`.
    pub fn with_tier(mut self, tier: Tier) -> Options {
        self.tier = tier;
        self
    }

    /// These options with the cutoff width `cutoff`, cm⁻¹ (finite and positive; checked by
    /// [`LineByLine::new`]).
    pub fn with_cutoff(mut self, cutoff: f64) -> Options {
        self.cutoff = cutoff;
        self
    }

    /// These options with the intensity cull `cull_below` (finite and non-negative when
    /// `Some`; checked by [`LineByLine::new`]).
    pub fn with_cull_below(mut self, cull_below: Option<f64>) -> Options {
        self.cull_below = cull_below;
        self
    }

    fn validate(&self) -> Result<()> {
        if !(self.cutoff.is_finite() && self.cutoff > 0.0) {
            return Err(Error::InvalidInput(format!(
                "the cutoff must be finite and positive, not {}",
                self.cutoff
            )));
        }
        if let Some(s) = self.cull_below {
            if !(s.is_finite() && s >= 0.0) {
                return Err(Error::InvalidInput(format!(
                    "cull_below must be finite and non-negative, not {s}"
                )));
            }
        }
        Ok(())
    }
}

/// An atmospheric condition: temperature T (K), total pressure p (Pa) and the volume mixing
/// ratio of the absorber (dimensionless). Valid conditions have T > 0, p ≥ 0 and
/// 0 ≤ VMR ≤ 1, all finite; p_self = VMR·p and p_air = (1 − VMR)·p.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Condition {
    /// Temperature T, K.
    pub temperature: f64,
    /// Total pressure p, Pa.
    pub pressure: f64,
    /// Volume mixing ratio of the absorber (0 to 1).
    pub vmr: f64,
}

impl Condition {
    /// The condition (T, p, VMR).
    pub const fn new(temperature: f64, pressure: f64, vmr: f64) -> Condition {
        Condition {
            temperature,
            pressure,
            vmr,
        }
    }
}

/// A state direction of the Jacobian: ∂σ/∂T (per K), ∂σ/∂p (per Pa) or ∂σ/∂VMR, each with the
/// other two held fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum State {
    /// Temperature, K.
    Temperature,
    /// Total pressure, Pa.
    Pressure,
    /// Volume mixing ratio of the absorber. The derivative includes the self-broadening and
    /// self-shift terms.
    Vmr,
}

/// An isotopologue present in the line list (after culling).
#[derive(Clone, Copy, Debug)]
struct Species {
    molecule: u16,
    isotopologue: u16,
    /// ln Q(T_ref).
    ln_q_ref: f64,
}

/// The condition-independent data of one line.
#[derive(Clone, Copy, Debug)]
struct EngineLine {
    params: LineParameters<f64>,
    constants: LineConstants<f64>,
    /// Index into `LineByLine::species`.
    species: usize,
}

/// A line-by-line cross-section calculator: a line list prepared for repeated evaluation.
///
/// It owns its data (it borrows nothing from the line list or the partition function it was
/// built from), and is `Send + Sync`, so one calculator can serve many threads.
#[derive(Clone)]
pub struct LineByLine {
    options: Options,
    partition: Arc<dyn PartitionFunction>,
    species: Vec<Species>,
    /// The line centres ν₀ of `lines`, sorted (for the binary searches).
    nu: Vec<f64>,
    lines: Vec<EngineLine>,
    /// The index of each of `lines` in the list it came from (increasing).
    list_index: Vec<usize>,
    /// The length of that list, before culling.
    list_len: usize,
}

impl fmt::Debug for LineByLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LineByLine")
            .field("options", &self.options)
            .field("lines", &self.lines.len())
            .field("isotopologues", &self.species.len())
            .finish_non_exhaustive()
    }
}

/// The isotopologue data that `LineByLine::new` checks: its mass, and ln Q(T_ref).
fn resolve_species(
    partition: &dyn PartitionFunction,
    molecule: u16,
    isotopologue: u16,
) -> Result<(f64, Species)> {
    let mass = lines::isotopologue(molecule, isotopologue)
        .map(|iso| iso.mass)
        .filter(|m| m.is_finite() && *m > 0.0)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "molecule {molecule}, isotopologue {isotopologue} has no known mass (it is not \
                 in the isotopologue table), so its Doppler width is unknown"
            ))
        })?;
    let value = match partition.evaluate(molecule, isotopologue, T_REF) {
        Err(Error::OutsideTable { .. }) => {
            let coverage = match partition.temperature_range(molecule, isotopologue) {
                Some((lo, hi)) => format!("covers {lo} K to {hi} K, which does not include"),
                None => "does not cover".to_owned(),
            };
            return Err(Error::InvalidInput(format!(
                "the partition function of molecule {molecule}, isotopologue {isotopologue} \
                 {coverage} the reference temperature {T_REF} K"
            )));
        }
        other => other?,
    };
    if !(value.q.is_finite() && value.q > 0.0) {
        return Err(Error::InvalidInput(format!(
            "the partition function of molecule {molecule}, isotopologue {isotopologue} gives \
             Q = {} at {T_REF} K; Q must be finite and positive",
            value.q
        )));
    }
    let species = Species {
        molecule,
        isotopologue,
        ln_q_ref: value.q.ln(),
    };
    Ok((mass, species))
}

impl LineByLine {
    /// Prepares `lines` for evaluation with the partition functions `partition` (for example
    /// `absrbrs::partition::tips2021()`, or an owned
    /// [`TabulatedPartition`](crate::partition::TabulatedPartition)).
    ///
    /// The lines with S_ref below `options.cull_below` are dropped here. For every
    /// isotopologue of the lines kept, `new` resolves its mass and Q(T_ref = 296 K).
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidInput`] if the options are invalid (a cutoff that is not finite and
    ///   positive, a `cull_below` that is not finite and non-negative), if an isotopologue has
    ///   no known mass (some TIPS-2021 isotopologues are not in the isotopologue table), or if
    ///   its partition function does not cover 296 K or is not finite and positive there; the
    ///   message names the isotopologue (and the table's range, when known).
    /// - [`Error::MissingPartitionFunction`] if an isotopologue has no partition function.
    pub fn new<P: PartitionFunction + 'static>(
        lines: &LineList,
        partition: P,
        options: Options,
    ) -> Result<LineByLine> {
        options.validate()?;
        let partition: Arc<dyn PartitionFunction> = Arc::new(partition);
        let mut species = Vec::new();
        let mut masses = Vec::new();
        let mut index = BTreeMap::new();
        let mut kept = Vec::new();
        let mut nu = Vec::new();
        let mut list_index = Vec::new();
        for i in 0..lines.len() {
            if options
                .cull_below
                .is_some_and(|s| lines.value(LineField::SRef, i) < s)
            {
                continue;
            }
            let params = LineParameters::from_list(lines, i);
            let key = (lines.molecule()[i], lines.isotopologue()[i]);
            let s = match index.get(&key) {
                Some(&s) => s,
                None => {
                    let (mass, sp) = resolve_species(&*partition, key.0, key.1)?;
                    species.push(sp);
                    masses.push(mass);
                    index.insert(key, species.len() - 1);
                    species.len() - 1
                }
            };
            nu.push(params.nu);
            list_index.push(i);
            kept.push(EngineLine {
                params,
                constants: LineConstants::new(&params, masses[s]),
                species: s,
            });
        }
        Ok(LineByLine {
            options,
            partition,
            species,
            nu,
            lines: kept,
            list_index,
            list_len: lines.len(),
        })
    }

    /// The options the calculator was built with.
    pub fn options(&self) -> Options {
        self.options
    }

    /// The number of lines evaluated (after culling).
    pub fn len(&self) -> usize {
        self.lines.len()
    }

    /// Whether no line is evaluated (an empty list, or every line culled).
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    /// Cross sections σ (m²/molecule) at every grid point for every condition, into `out`,
    /// row-major `[condition][grid point]` (`out.len()` = `conditions.len() · grid.len()`).
    /// `out` is overwritten.
    ///
    /// `grid` is in cm⁻¹, finite and strictly increasing (it need not be uniform).
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidInput`] if the grid is not finite and strictly increasing, if a
    ///   condition is invalid (see [`Condition`]), or if `out` has the wrong length.
    /// - [`Error::OutsideTable`] if a temperature is outside an isotopologue's partition
    ///   function (the first in condition order, then isotopologue order, the order of first
    ///   appearance in the sorted line list), and [`Error::InvalidInput`] if a partition
    ///   function returns a value that is not finite (or a Q that is not positive). The
    ///   partition functions are evaluated, and can fail, even when the grid is empty.
    ///
    /// The (condition, tile) tasks run on `pool`, or serially for `None`; the results are
    /// bitwise identical either way, for any number of threads.
    ///
    /// On error, `out` is left unchanged.
    pub fn cross_section(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        out: &mut [f64],
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        let ratios = self.prepare(grid, conditions, out.len())?;
        if grid.is_empty() || conditions.is_empty() {
            return Ok(());
        }
        let call = tile::Call {
            grid,
            conditions,
            ratios: &ratios,
        };
        let tasks = tile::split::<0>(out, &mut [], grid.len());
        run(pool, tasks, |task| self.values_task(&call, task));
        Ok(())
    }

    /// Cross sections, as [`cross_section`](Self::cross_section), and their derivatives with
    /// respect to the state directions `states`, into `jac`, row-major
    /// `[direction][condition][grid point]` (`jac.len()` = `states.len() · conditions.len() ·
    /// grid.len()`): ∂σ/∂T in m²/(molecule K), ∂σ/∂p in m²/(molecule Pa) and ∂σ/∂VMR in
    /// m²/molecule. Both buffers are overwritten.
    ///
    /// The values equal those of [`cross_section`](Self::cross_section) bitwise, and the row
    /// of each direction does not depend on the other directions requested.
    ///
    /// # Errors
    ///
    /// Those of [`cross_section`](Self::cross_section), and [`Error::InvalidInput`] if a
    /// direction is repeated or `jac` has the wrong length. On error, `out` and `jac` are
    /// left unchanged.
    pub fn cross_section_state_jacobian(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        states: &[State],
        out: &mut [f64],
        jac: &mut [f64],
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        for (k, s) in states.iter().enumerate() {
            if states[..k].contains(s) {
                return Err(Error::InvalidInput(format!(
                    "the state direction {s:?} is requested twice"
                )));
            }
        }
        let n = [states.len(), conditions.len(), grid.len()];
        check_len("jac", jac.len(), &n)?;
        let ratios = self.prepare(grid, conditions, out.len())?;
        if grid.is_empty() || conditions.is_empty() {
            return Ok(());
        }
        let call = tile::Call {
            grid,
            conditions,
            ratios: &ratios,
        };
        match states {
            [] => {
                let tasks = tile::split::<0>(out, jac, grid.len());
                run(pool, tasks, |task| self.values_task(&call, task));
            }
            [a] => self.jacobian_tasks(&call, &[*a], out, jac, pool),
            [a, b] => self.jacobian_tasks(&call, &[*a, *b], out, jac, pool),
            [a, b, c] => self.jacobian_tasks(&call, &[*a, *b, *c], out, jac, pool),
            // Defensive and unreachable: there are three directions and a repeat is rejected
            // above, so `states` has at most 3 elements. An error rather than a panic, should
            // `State` ever gain a variant.
            _ => {
                return Err(Error::InvalidInput(format!(
                    "at most 3 state directions, not {}",
                    states.len()
                )));
            }
        }
        Ok(())
    }

    /// Every Jacobian task of a call, for N directions.
    fn jacobian_tasks<const N: usize>(
        &self,
        call: &tile::Call<'_>,
        states: &[State; N],
        out: &mut [f64],
        jac: &mut [f64],
        pool: Option<&ThreadPool>,
    ) {
        let tasks = tile::split::<N>(out, jac, call.grid.len());
        run(pool, tasks, |task| self.jacobian_task(call, states, task));
    }

    /// Validates the inputs of a call (the grid, the conditions and the length of `out`) and
    /// returns the partition ratios of every (condition, isotopologue).
    fn prepare(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        out_len: usize,
    ) -> Result<Vec<PartitionRatio>> {
        validate_grid(grid)?;
        validate_conditions(conditions)?;
        check_len("out", out_len, &[conditions.len(), grid.len()])?;
        self.partition_ratios(conditions)
    }

    /// ln(Q(T_ref)/Q(T)) and d ln Q/dT for every (condition, isotopologue), row-major.
    fn partition_ratios(&self, conditions: &[Condition]) -> Result<Vec<PartitionRatio>> {
        let mut ratios = Vec::with_capacity(conditions.len() * self.species.len());
        for condition in conditions {
            let t = condition.temperature;
            for s in &self.species {
                let v = self.partition.evaluate(s.molecule, s.isotopologue, t)?;
                if !(v.q.is_finite() && v.q > 0.0 && v.dlnq_dt.is_finite()) {
                    return Err(Error::InvalidInput(format!(
                        "the partition function of molecule {}, isotopologue {} returned \
                         Q = {}, d ln Q/dT = {} at {t} K; they must be finite and Q positive",
                        s.molecule, s.isotopologue, v.q, v.dlnq_dt
                    )));
                }
                ratios.push(PartitionRatio {
                    log_q_ratio: s.ln_q_ref - v.q.ln(),
                    dlnq_dt: v.dlnq_dt,
                });
            }
        }
        Ok(ratios)
    }
}

/// Runs `f` on every task: on `pool`, or in order on this thread for `None`. Each task writes
/// only its own slices, so the order does not change the results.
fn run<T: Send>(pool: Option<&ThreadPool>, tasks: Vec<T>, f: impl Fn(T) + Send + Sync) {
    use rayon::iter::{IntoParallelIterator, ParallelIterator};
    match pool {
        None => tasks.into_iter().for_each(f),
        Some(pool) => pool.install(|| tasks.into_par_iter().for_each(f)),
    }
}

/// `InvalidInput` unless `grid` is finite and strictly increasing.
fn validate_grid(grid: &[f64]) -> Result<()> {
    for (i, &nu) in grid.iter().enumerate() {
        if !nu.is_finite() {
            return Err(Error::InvalidInput(format!(
                "the wavenumber grid is not finite: {nu} at index {i}"
            )));
        }
        if i > 0 && grid[i - 1] >= nu {
            return Err(Error::InvalidInput(format!(
                "the wavenumber grid is not strictly increasing: {} then {nu} at index {i}",
                grid[i - 1]
            )));
        }
    }
    Ok(())
}

/// `InvalidInput` unless every condition has T > 0, p ≥ 0 and 0 ≤ VMR ≤ 1, all finite.
fn validate_conditions(conditions: &[Condition]) -> Result<()> {
    for (k, c) in conditions.iter().enumerate() {
        let problem = if !(c.temperature.is_finite() && c.temperature > 0.0) {
            format!(
                "temperature {} K must be finite and positive",
                c.temperature
            )
        } else if !(c.pressure.is_finite() && c.pressure >= 0.0) {
            format!("pressure {} Pa must be finite and non-negative", c.pressure)
        } else if !(0.0..=1.0).contains(&c.vmr) {
            format!("vmr {} must be between 0 and 1", c.vmr)
        } else {
            continue;
        };
        return Err(Error::InvalidInput(format!("condition {k}: {problem}")));
    }
    Ok(())
}

/// `InvalidInput` unless a buffer of `len` values matches the product of `dims`.
fn check_len(what: &str, len: usize, dims: &[usize]) -> Result<()> {
    let expected = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    if expected == Some(len) {
        return Ok(());
    }
    let shape = dims
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(" × ");
    Err(Error::InvalidInput(format!(
        "{what} has {len} values, but the shape {shape} needs {}",
        expected.map_or("more than usize::MAX".to_owned(), |n| n.to_string())
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::faddeeva;
    use crate::lines::LineColumns;
    use crate::partition::tips2021;
    use crate::profile::LineProfile;
    use crate::state::{StateCondition, line_shape, line_shift};

    /// 40 lines of two CO₂ isotopologues and H₂O between 960 and 1040 cm⁻¹, on a grid from 980
    /// to 1020 cm⁻¹: with W = 5 some windows straddle the grid's edges, and some lines lie
    /// outside the grid but within W of it, or just beyond W.
    fn list() -> LineList {
        let n = 40;
        let pick = |k: usize, v: &[f64]| v[k % v.len()];
        LineList::from_columns(LineColumns {
            molecule: (0..n).map(|k| [2, 2, 1][k % 3]).collect(),
            isotopologue: (0..n).map(|k| [1, 2, 1][k % 3]).collect(),
            nu: (0..n)
                .map(|k| 960.0 + 2.0 * k as f64 + 0.37 * (k % 3) as f64)
                .collect(),
            s_ref: (0..n)
                .map(|k| pick(k, &[1e-20, 3e-22, 2e-21, 5e-23]))
                .collect(),
            e_lower: (0..n)
                .map(|k| pick(k, &[100.0, 500.0, 0.0, 1500.0]))
                .collect(),
            gamma_air: (0..n).map(|k| pick(k, &[0.07, 0.065, 0.09])).collect(),
            gamma_self: (0..n).map(|k| pick(k, &[0.09, 0.4, 0.085])).collect(),
            n_air: (0..n).map(|k| pick(k, &[0.75, 0.7, 0.68])).collect(),
            delta_air: (0..n).map(|k| pick(k, &[-0.002, 0.0, -0.01])).collect(),
            n_self: Some((0..n).map(|k| pick(k, &[0.7, f64::NAN])).collect()),
            delta_self: Some(
                (0..n)
                    .map(|k| pick(k, &[f64::NAN, -0.004, -0.02]))
                    .collect(),
            ),
            deltap_air: Some((0..n).map(|k| pick(k, &[0.0, 1e-5])).collect()),
        })
        .unwrap()
    }

    /// 5 000 points from 980 to 1020 cm⁻¹, with a spacing that varies (so that the tiles
    /// cover different widths).
    fn grid() -> Vec<f64> {
        (0..5000)
            .map(|i| {
                let s = i as f64 / 4999.0;
                980.0 + 40.0 * (s + 0.05 * (std::f64::consts::PI * s).sin())
            })
            .collect()
    }

    const CONDITIONS: [Condition; 4] = [
        Condition::new(296.0, 101_325.0, 0.01),
        Condition::new(220.0, 5000.0, 0.0),
        Condition::new(1000.0, 0.0, 1.0),
        Condition::new(150.0, 2e5, 0.5),
    ];

    /// σ at one point by a naive sum over every line, in sorted order, without tiles or line
    /// selection.
    fn naive(lbl: &LineByLine, c: &Condition, nu: f64) -> f64 {
        let sc = StateCondition {
            temperature: c.temperature,
            pressure: c.pressure,
            vmr: c.vmr,
        };
        let w = lbl.options.cutoff;
        let mut sigma = 0.0;
        for line in &lbl.lines {
            let nu0 = line.params.nu;
            if !(nu0 - w <= nu && nu < nu0 + w) {
                continue;
            }
            let s = lbl.species[line.species];
            let value = lbl
                .partition
                .evaluate(s.molecule, s.isotopologue, c.temperature);
            let log_q_ratio = s.ln_q_ref - value.unwrap().q.ln();
            let q = line_shape(&sc, &line.params, &line.constants, log_q_ratio);
            let p = LineProfile::new(nu0, line_shift(&sc, &line.params), &q);
            sigma += p.amplitude * faddeeva::kernel(p.x(nu), p.y, lbl.options.tier).k;
        }
        sigma
    }

    /// This checks bookkeeping (line selection, windows, tiling and summation order) against
    /// a naive sum that uses the same per-term arithmetic, not physics: the values are checked
    /// against Arb in Task 3 (the cross-section reference tests).
    #[test]
    fn values_equal_a_naive_sum_bitwise() {
        let grid = grid();
        for tier in [Tier::Fast, Tier::Accurate] {
            let options = Options::default().with_tier(tier).with_cutoff(5.0);
            let lbl = LineByLine::new(&list(), tips2021(), options).unwrap();
            let mut out = vec![f64::NAN; CONDITIONS.len() * grid.len()];
            lbl.cross_section(&grid, &CONDITIONS, &mut out, None)
                .unwrap();
            for (c, row) in CONDITIONS.iter().zip(out.chunks(grid.len())) {
                for (i, (&nu, &v)) in grid.iter().zip(row).enumerate() {
                    let expected = naive(&lbl, c, nu);
                    assert_eq!(
                        v.to_bits(),
                        expected.to_bits(),
                        "{tier:?}, {c:?}, ν[{i}] = {nu}"
                    );
                }
            }
        }
    }
}
