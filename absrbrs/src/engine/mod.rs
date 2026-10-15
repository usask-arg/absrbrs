//! The line-by-line engine (spec §7, the phase 1c-i design): cross sections and their state
//! Jacobians on a wavenumber grid, for a set of atmospheric conditions.
//!
//! A line contributes to the grid points ν with ν₀ − W ≤ ν < ν₀ + W, where ν₀ is its catalogue
//! (unshifted) centre and W the cutoff width; the profile is evaluated about the shifted centre
//! ν₀′. The window does not depend on the state, so σ is smooth in T, p and VMR.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::faddeeva::Tier;
use crate::lines::{self, LineField, LineList};
use crate::partition::PartitionFunction;
use crate::state::{LineConstants, LineParameters, T_REF};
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
#[allow(dead_code)] // read by the cross-section paths (Task 2)
struct Species {
    molecule: u16,
    isotopologue: u16,
    /// ln Q(T_ref).
    ln_q_ref: f64,
}

/// The condition-independent data of one line.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)] // read by the cross-section paths (Task 2)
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
#[allow(dead_code)] // `partition` and `nu` are read by the cross-section paths (Task 2)
pub struct LineByLine {
    options: Options,
    partition: Arc<dyn PartitionFunction>,
    species: Vec<Species>,
    /// The line centres ν₀ of `lines`, sorted (for the binary searches).
    nu: Vec<f64>,
    lines: Vec<EngineLine>,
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
}
