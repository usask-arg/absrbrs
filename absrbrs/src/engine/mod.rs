//! The line-by-line engine (spec §7, the phase 1c-i and 1c-ii designs): cross sections and
//! their derivatives with respect to the state and to the line parameters, on a wavenumber grid
//! for a set of atmospheric conditions.
//!
//! A line contributes to the grid points ν with ν₀ − W ≤ ν < ν₀ + W, where ν₀ is its catalogue
//! (unshifted) centre and W the cutoff width; the profile is evaluated about the shifted centre
//! ν₀′. The window does not depend on the state, so σ is smooth in T, p and VMR.

mod adjoint;
mod line;
mod params;
pub(crate) mod tile;
mod wings;

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use rayon::ThreadPool;

pub use adjoint::LineGradient;
pub use params::{LineJacobianLayout, LineParam};
pub use tile::TILE;

use crate::faddeeva::Tier;
use crate::lines::{self, LineField, LineList, LineMixing};
use crate::partition::PartitionFunction;
use crate::state::{
    LineConstants, LineParameters, PartitionRatio, StateCondition, T_REF, line_shape,
};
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
    /// Whether the line-mixing coefficients of the list ([`LineList::mixing`]) are used.
    /// Default `true`; it changes nothing for a list without them.
    pub line_mixing: bool,
    /// Whether each line contributes its profile less its pedestal, the profile's value at the
    /// cutoff: A·(K(x, y) − K(W/σ_D, y)). Default `false`. For H₂O with the MT_CKD continuum
    /// ([`WaterContinuum`](crate::continuum::WaterContinuum)), which holds the pedestals of the
    /// lines for W = 25 cm⁻¹: without the subtraction they are counted twice. The part of a line
    /// that comes from its mixing, which changes its sign at the centre, is multiplied by 1 − (ν −
    /// ν₀′)²/W² instead. LBLRTM does both for every molecule but CO₂. Near the edges of its window
    /// a shifted line can then contribute slightly less than zero.
    pub subtract_pedestal: bool,
    /// Whether each line's profile, mixing included, is multiplied by (1 − (ν − ν₀′)²/W²)², which
    /// takes it to zero at the cutoff. Default `false`. For CO₂ with the MT_CKD continuum
    /// ([`CarbonDioxideContinuum`](crate::continuum::CarbonDioxideContinuum)), which is defined for
    /// lines tapered in this way with W = 25 cm⁻¹ and with their line mixing. Not together with
    /// [`subtract_pedestal`](Self::subtract_pedestal).
    pub taper: bool,
    /// Whether the lines have the shape of Van Vleck and Huber: each profile F(ν) becomes (F(ν) +
    /// F(−ν))·R(ν)/R(ν₀), where R(ν) = ν tanh(c₂ν/2T) is the radiation term. Default `false`,
    /// HITRAN's definition of the cross section, which has neither. It matters below some 100 cm⁻¹,
    /// where ν changes by much of itself within a line's wings. LBLRTM uses this shape, and
    /// MT_CKD's continua are made for it. The mirror image F(−ν) contributes where ν₀ + ν < W. The
    /// grid must then not have negative wavenumbers.
    pub van_vleck_huber: bool,
    /// Whether γ_air and δ_air of O₂ and N₂ count the collisions in air with the absorber itself,
    /// 21 % of them for O₂ and 79 % for N₂. Default `false`, HITRAN's formula, which adds γ_self
    /// p_self to γ_air p_air with p_air = (1 − VMR) p for every molecule, and so counts those
    /// twice. With `true`, p_air = (1 − VMR) p/(1 − s) and p_self = p − p_air with the share s, so
    /// that a line has the width γ_air p where VMR = s, in air. LBLRTM does this. It changes
    /// nothing for the other molecules. It is not for the lines of O₂ above 44 000 cm⁻¹, whose
    /// γ_air is less than their 0.21 γ_self: a call that reaches one of them is an error where its
    /// width is negative.
    pub self_in_air: bool,
    /// Whether the wings of the lines are interpolated. Default `true`: away from its centre, a
    /// line is evaluated at a few nodes of cells of the grid whose size grows with the distance,
    /// not at every grid point. The cost of a line then hardly depends on the grid. The error is
    /// below 10⁻⁷ of the line's own contribution on the Fast tier, whose kernel's bound is 10⁻⁶,
    /// and at the rounding level on the Accurate one (of its parts, if line mixing nearly cancels
    /// it). Where every line at every point of its window costs no more (short and coarse grids),
    /// that is what is done. `false` does it always.
    pub interpolate_wings: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            tier: Tier::Fast,
            cutoff: 25.0,
            cull_below: None,
            line_mixing: true,
            subtract_pedestal: false,
            taper: false,
            van_vleck_huber: false,
            self_in_air: false,
            interpolate_wings: true,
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

    /// These options with (`true`) or without (`false`) the list's line mixing.
    pub fn with_line_mixing(mut self, line_mixing: bool) -> Options {
        self.line_mixing = line_mixing;
        self
    }

    /// These options with (`true`) or without (`false`) the subtraction of each line's
    /// pedestal.
    pub fn with_subtract_pedestal(mut self, subtract_pedestal: bool) -> Options {
        self.subtract_pedestal = subtract_pedestal;
        self
    }

    /// These options with (`true`) or without (`false`) the taper of each line's profile.
    pub fn with_taper(mut self, taper: bool) -> Options {
        self.taper = taper;
        self
    }

    /// These options with (`true`) or without (`false`) the Van Vleck–Huber shape.
    pub fn with_van_vleck_huber(mut self, van_vleck_huber: bool) -> Options {
        self.van_vleck_huber = van_vleck_huber;
        self
    }

    /// These options with the widths and shifts of O₂ and N₂ in air taken to count the collisions
    /// with the absorber itself (`true`) or not (`false`).
    pub fn with_self_in_air(mut self, self_in_air: bool) -> Options {
        self.self_in_air = self_in_air;
        self
    }

    /// These options with the wings of the lines interpolated (`true`), or with every line
    /// evaluated at every grid point of its window (`false`).
    pub fn with_interpolate_wings(mut self, interpolate_wings: bool) -> Options {
        self.interpolate_wings = interpolate_wings;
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
        if self.taper && self.subtract_pedestal {
            return Err(Error::InvalidInput(
                "taper and subtract_pedestal are two treatments of the line wings: choose one"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// An atmospheric condition: temperature T (K), total pressure p (Pa) and the volume mixing
/// ratio of the absorber (dimensionless). Valid conditions have T > 0, p ≥ 0 and
/// 0 ≤ VMR ≤ 1, all finite; p_self = VMR·p and p_air = (1 − VMR)·p.
///
/// [`Condition::new`] makes one. Later versions may add fields, such as the mixing ratio of a
/// second gas that broadens the lines; `new` then leaves them out of the line shape.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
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

/// The derivatives requested from [`LineByLine::cross_section_jacobian`]: state directions and
/// line parameters.
///
/// ```
/// use absrbrs::{Derivatives, LineParam, State};
/// use absrbrs::lines::LineField;
/// let states = [State::Temperature];
/// let lines = [LineParam::single(0, LineField::SRef)];
/// let derivatives = Derivatives::new(&states, &lines);
/// assert_eq!(derivatives.lines.len(), 1);
/// ```
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct Derivatives<'a> {
    /// The state directions, each at most once: the rows of the state block, in this order.
    pub states: &'a [State],
    /// The line parameters: the parameters of the line block, in this order.
    pub lines: &'a [LineParam],
}

impl<'a> Derivatives<'a> {
    /// The state directions `states` and the line parameters `lines`.
    pub fn new(states: &'a [State], lines: &'a [LineParam]) -> Derivatives<'a> {
        Derivatives { states, lines }
    }
}

/// An isotopologue present in the line list (after culling).
#[derive(Clone, Copy, Debug)]
struct Species {
    molecule: u16,
    isotopologue: u16,
    /// ln Q(T_ref).
    ln_q_ref: f64,
    /// The part of air that is this molecule (`line::share_of_air`), with `Options::self_in_air`; 0
    /// otherwise.
    share: f64,
}

/// The condition-independent data of one line.
#[derive(Clone, Copy, Debug)]
struct EngineLine {
    params: LineParameters<f64>,
    constants: LineConstants<f64>,
    /// Index into `LineByLine::species`.
    species: usize,
    /// The line's row of `LineByLine::mixing`, if it has mixing.
    mixing: Option<usize>,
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
    /// The mixing coefficients of the lines that have any (and are used), if there are such
    /// lines.
    mixing: Option<LineMixing>,
    /// The index of each of `lines` in the list it came from (increasing).
    list_index: Vec<usize>,
    /// The length of that list, before culling.
    list_len: usize,
    /// A fixed tile size for every call ([`with_tile_size`](Self::with_tile_size), for tests),
    /// or `None` for [`tile::tile_size`]'s choice.
    tile: Option<usize>,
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
        share: 0.0,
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
    ///   positive, a `cull_below` that is not finite and non-negative, both `taper` and
    ///   `subtract_pedestal`), if an isotopologue has no known mass (some TIPS-2021 isotopologues
    ///   are not in the isotopologue table), or if its partition function does not cover 296 K or
    ///   is not finite and positive there; the message names the isotopologue (and the table's
    ///   range, when known).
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
        let mixing = lines.mixing().filter(|_| options.line_mixing);
        let mut mixed = Vec::new();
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
                    let (mass, mut sp) = resolve_species(&*partition, key.0, key.1)?;
                    if options.self_in_air {
                        sp.share = line::share_of_air(key.0);
                    }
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
                mixing: mixing.filter(|m| m.is_mixed(i)).map(|_| {
                    mixed.push(i);
                    mixed.len() - 1
                }),
            });
        }
        Ok(LineByLine {
            options,
            partition,
            species,
            nu,
            lines: kept,
            mixing: mixing.filter(|_| !mixed.is_empty()).map(|m| m.take(&mixed)),
            list_index,
            list_len: lines.len(),
            tile: None,
        })
    }

    /// Fixes the tile size of every call at `tile` points (rounded down to a multiple of 64,
    /// at least 64) instead of choosing it per call. For tests of the invariance of the
    /// results to the tiling; not part of the public API.
    #[doc(hidden)]
    #[must_use]
    pub fn with_tile_size(mut self, tile: usize) -> Self {
        self.tile = Some((tile / 64).max(1) * 64);
        self
    }

    /// The tile size of a call over `n_grid` points and `n_conditions` conditions on `pool`.
    fn tile(&self, n_grid: usize, n_conditions: usize, pool: Option<&ThreadPool>) -> usize {
        self.tile.unwrap_or_else(|| {
            let threads = pool.map_or(1, ThreadPool::current_num_threads);
            tile::tile_size(n_grid, n_conditions, threads)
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
    /// - [`Error::InvalidInput`] if the grid is not finite and strictly increasing (or has
    ///   negative wavenumbers, with [`Options::van_vleck_huber`]), if a condition is invalid (see
    ///   [`Condition`]), if `out` has the wrong length, or if the width of a line that reaches the
    ///   grid would be negative with [`Options::self_in_air`].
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
        self.state_tasks(&call, &[], out, &mut [], pool)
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
        check_states(states)?;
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
        self.state_tasks(&call, states, out, jac, pool)
    }

    /// Cross sections, as [`cross_section`](Self::cross_section), with their derivatives with
    /// respect to the state directions and the line parameters of `derivatives`, in one pass
    /// (one kernel evaluation per point, the triplet or the rational form's parts, feeds both
    /// blocks):
    ///
    /// - `state_jac`, row-major `[direction][condition][grid point]`, as in
    ///   [`cross_section_state_jacobian`](Self::cross_section_state_jacobian) (bitwise equal to
    ///   it, as are the values);
    /// - `line_jac`, the window-sparse line-parameter block, row-major
    ///   `[condition][parameter][value]` with the layout of
    ///   [`line_jacobian_layout`](Self::line_jacobian_layout)`(grid, derivatives.lines)`:
    ///   `line_jac.len()` = `layout.values_len(conditions.len())`. A parameter is in units of σ
    ///   per unit of its fields (∂σ/∂S_ref in m²/molecule per cm⁻¹/(molecule cm⁻²), say),
    ///   weighted; a scale is dimensionless.
    ///
    /// The window of a line sits on its unshifted ν₀ and does not move with it: the ν₀
    /// derivative is that of the profile inside the window, without the jumps where a grid
    /// point crosses a window edge as ν₀ changes (the convention for truncated profiles). The
    /// intensity cull uses the catalogue S_ref and is fixed for a call, so the S_ref derivative
    /// has no cull term. Every buffer is overwritten.
    ///
    /// The (condition, tile) tasks run on `pool`, or serially for `None`; the values and both
    /// blocks are bitwise identical either way, for any number of threads.
    ///
    /// # Errors
    ///
    /// Those of [`cross_section_state_jacobian`](Self::cross_section_state_jacobian) and of
    /// [`line_jacobian_layout`](Self::line_jacobian_layout), and [`Error::InvalidInput`] if
    /// `line_jac` has the wrong length. On error, the three buffers are left unchanged.
    #[allow(clippy::too_many_arguments)] // the values and the two blocks are separate buffers
    pub fn cross_section_jacobian(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        derivatives: Derivatives<'_>,
        out: &mut [f64],
        state_jac: &mut [f64],
        line_jac: &mut [f64],
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        let states = derivatives.states;
        check_states(states)?;
        let layout = self.line_jacobian_layout(grid, derivatives.lines)?;
        let n = [states.len(), conditions.len(), grid.len()];
        check_len("state_jac", state_jac.len(), &n)?;
        let n_lines = [conditions.len(), layout.total_nnz()];
        check_len("line_jac", line_jac.len(), &n_lines)?;
        let ratios = self.prepare(grid, conditions, out.len())?;
        if grid.is_empty() || conditions.is_empty() {
            return Ok(());
        }
        let call = tile::Call {
            grid,
            conditions,
            ratios: &ratios,
        };
        if layout.n_params() == 0 {
            return self.state_tasks(&call, states, out, state_jac, pool);
        }
        let buffers = (out, state_jac, line_jac);
        match states {
            [] => self.combined_tasks(&call, &[], &layout, buffers, pool),
            [a] => self.combined_tasks(&call, &[*a], &layout, buffers, pool),
            [a, b] => self.combined_tasks(&call, &[*a, *b], &layout, buffers, pool),
            [a, b, c] => self.combined_tasks(&call, &[*a, *b, *c], &layout, buffers, pool),
            // Unreachable, as in `state_tasks`.
            _ => {
                return Err(Error::InvalidInput(format!(
                    "at most 3 state directions, not {}",
                    states.len()
                )));
            }
        }
        Ok(())
    }

    /// Every combined task of a call, for N state directions: `buffers` holds `out`,
    /// `state_jac` and `line_jac`.
    fn combined_tasks<const N: usize>(
        &self,
        call: &tile::Call<'_>,
        states: &[State; N],
        layout: &LineJacobianLayout,
        (out, state_jac, line_jac): (&mut [f64], &mut [f64], &mut [f64]),
        pool: Option<&ThreadPool>,
    ) {
        let n_grid = call.grid.len();
        let size = self.tile(n_grid, call.conditions.len(), pool);
        if let Some(wings) = self.wings(call.grid) {
            // The line block has a value per line and point: it is evaluated at the points. The σ
            // of that pass is left out, so that σ and the state rows are those of the other entry
            // points.
            self.interpolated(call, &wings, states, out, state_jac, pool);
            let mut tasks = tile::split::<0>(out, &mut [], n_grid, size);
            tile::split_lines(&mut tasks, line_jac, layout, n_grid, size);
            run(pool, tasks, |task| self.lines_task(call, layout, task));
            return;
        }
        let mut tasks = tile::split::<N>(out, state_jac, n_grid, size);
        tile::split_lines(&mut tasks, line_jac, layout, n_grid, size);
        run(pool, tasks, |task| {
            self.combined_task(call, states, layout, task, false)
        });
    }

    /// The state Jacobian's tasks (σ alone for no direction), dispatched on the number of
    /// directions.
    fn state_tasks(
        &self,
        call: &tile::Call<'_>,
        states: &[State],
        out: &mut [f64],
        jac: &mut [f64],
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        match states {
            [] => self.jacobian_tasks(call, &[], out, jac, pool),
            [a] => self.jacobian_tasks(call, &[*a], out, jac, pool),
            [a, b] => self.jacobian_tasks(call, &[*a, *b], out, jac, pool),
            [a, b, c] => self.jacobian_tasks(call, &[*a, *b, *c], out, jac, pool),
            // Defensive and unreachable: there are three directions and the callers reject a
            // repeat (`check_states`), so `states` has at most 3 elements. An error rather than
            // a panic, should `State` ever gain a variant.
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
        if let Some(wings) = self.wings(call.grid) {
            self.interpolated(call, &wings, states, out, jac, pool);
            return;
        }
        let size = self.tile(call.grid.len(), call.conditions.len(), pool);
        if N == 0 {
            let tasks = tile::split::<0>(out, jac, call.grid.len(), size);
            run(pool, tasks, |task| self.values_task(call, task));
            return;
        }
        let tasks = tile::split::<N>(out, jac, call.grid.len(), size);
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
        self.check_grid(grid)?;
        validate_conditions(conditions)?;
        check_len("out", out_len, &[conditions.len(), grid.len()])?;
        self.check_widths(grid, conditions)?;
        self.partition_ratios(conditions)
    }

    /// `InvalidInput` unless `grid` is finite and strictly increasing, and not negative with the
    /// Van Vleck–Huber shape.
    fn check_grid(&self, grid: &[f64]) -> Result<()> {
        validate_grid(grid)?;
        match grid.first() {
            Some(nu) if self.options.van_vleck_huber && *nu < 0.0 => Err(Error::InvalidInput(
                format!("the wavenumber grid must not be negative with van_vleck_huber, not {nu}"),
            )),
            _ => Ok(()),
        }
    }

    /// `InvalidInput` if a line that reaches a point of `grid` has a negative width at one of
    /// `conditions`: with `self_in_air`, one whose γ_air is less than the absorber's own part of
    /// it. The lines of other bands do not matter: those of O₂ above 44 000 cm⁻¹ have such widths.
    fn check_widths(&self, grid: &[f64], conditions: &[Condition]) -> Result<()> {
        if grid.is_empty() || self.species.iter().all(|s| s.share == 0.0) {
            return Ok(());
        }
        for line::Pass { line, mirrored } in self.passes(grid) {
            let line = &self.lines[line];
            let species = &self.species[line.species];
            if species.share == 0.0 {
                continue;
            }
            if self.window(grid, self.centre(line, mirrored)).is_empty() {
                continue;
            }
            let negative = |c: &&Condition| {
                let state = StateCondition {
                    temperature: c.temperature,
                    pressure: c.pressure,
                    vmr: c.vmr,
                };
                let state = line::beyond_air(state, species.share);
                line_shape(&state, &line.params, &line.constants, 0.0).y < 0.0
            };
            if let Some(c) = conditions.iter().find(negative) {
                return Err(Error::InvalidInput(format!(
                    "with self_in_air, the width of the line of molecule {} at {} cm⁻¹ is negative \
                     at {} K and a VMR of {}: its gamma_air is less than {} times its gamma_self. \
                     Leave the option off, or the line out",
                    species.molecule, line.params.nu, c.temperature, c.vmr, species.share
                )));
            }
        }
        Ok(())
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
pub(crate) fn run<T: Send>(pool: Option<&ThreadPool>, tasks: Vec<T>, f: impl Fn(T) + Send + Sync) {
    use rayon::iter::{IntoParallelIterator, ParallelIterator};
    match pool {
        None => tasks.into_iter().for_each(f),
        Some(pool) => pool.install(|| tasks.into_par_iter().for_each(f)),
    }
}

/// `InvalidInput` if a state direction is requested twice.
pub(crate) fn check_states(states: &[State]) -> Result<()> {
    for (k, s) in states.iter().enumerate() {
        if states[..k].contains(s) {
            return Err(Error::InvalidInput(format!(
                "the state direction {s:?} is requested twice"
            )));
        }
    }
    Ok(())
}

/// `InvalidInput` unless `grid` is finite and strictly increasing.
pub(crate) fn validate_grid(grid: &[f64]) -> Result<()> {
    // Without a way out of the loop, which then vectorises. No NaN is less than anything, nor
    // anything than it.
    let increasing = grid.windows(2).fold(true, |ok, w| ok & (w[0] < w[1]));
    let ends = grid.first().into_iter().chain(grid.last());
    if increasing && ends.into_iter().all(|nu| nu.is_finite()) {
        return Ok(());
    }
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
pub(crate) fn validate_conditions(conditions: &[Condition]) -> Result<()> {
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
pub(crate) fn check_len(what: &str, len: usize, dims: &[usize]) -> Result<()> {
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
    use crate::profile::{self, Coefficients, LineProfile};
    use crate::state::{
        StateCondition, line_shape, line_shape_line_jacobian, line_shape_state_jacobian, line_shift,
    };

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
            mixing: None,
        })
        .unwrap()
    }

    /// 20 000 points (about 2.4 tiles) from 980 to 1020 cm⁻¹, with a spacing that varies (so
    /// that the tiles cover different widths).
    fn grid() -> Vec<f64> {
        (0..20_000)
            .map(|i| {
                let s = i as f64 / 19_999.0;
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
    /// selection, of each line's term there (`profile::add_value`).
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
            sigma = profile::add_value(&p, nu, lbl.options.tier, sigma);
        }
        sigma
    }

    /// This checks bookkeeping (line selection, windows, tiling, the region ranges and
    /// summation order) against a naive sum that uses the same per-term arithmetic
    /// (`profile::add_value`), not physics: the values are checked against Arb in the
    /// cross-section reference tests.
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

    /// The line parameters of the line-block tests: every field of line 9 (whose window is cut
    /// by the grid's start), line 15 (n_self and δ_self absent) and line 20 (whose window
    /// crosses the first tile boundary); a scale of γ_air over every line; an offset of ν₀
    /// over every third line; a combination of fields of lines 25 and 26 (across the second
    /// tile boundary); and line 0, whose window (955 to 965 cm⁻¹) misses the grid.
    fn line_params() -> Vec<LineParam> {
        let mut params: Vec<LineParam> = [9, 15, 20]
            .into_iter()
            .flat_map(|l| LineField::ALL.map(|f| LineParam::single(l, f)))
            .collect();
        params.push(LineParam::scale(LineField::GammaAir, 0..40));
        params.push(LineParam::offset(LineField::Nu, (0..40).step_by(3)));
        params.push(LineParam::combination(vec![
            (25, LineField::NAir, 0.5),
            (25, LineField::NSelf, -2.0),
            (26, LineField::SRef, 1e20),
        ]));
        params.push(LineParam::single(0, LineField::SRef));
        params
    }

    /// ∂σ/∂θ of every parameter at one point, by a naive sum over every line in sorted order,
    /// without tiles, line selection or segments (`resolved`: each parameter's entries).
    fn naive_lines(
        lbl: &LineByLine,
        c: &Condition,
        nu: f64,
        resolved: &[Vec<(usize, LineField, f64)>],
    ) -> Vec<f64> {
        let sc = StateCondition {
            temperature: c.temperature,
            pressure: c.pressure,
            vmr: c.vmr,
        };
        let w = lbl.options.cutoff;
        let mut d = vec![0.0; resolved.len()];
        for (l, line) in lbl.lines.iter().enumerate() {
            let nu0 = line.params.nu;
            if !(nu0 - w <= nu && nu < nu0 + w) {
                continue;
            }
            let s = lbl.species[line.species];
            let value = lbl
                .partition
                .evaluate(s.molecule, s.isotopologue, c.temperature)
                .unwrap();
            let ratio = PartitionRatio {
                log_q_ratio: s.ln_q_ref - value.q.ln(),
                dlnq_dt: value.dlnq_dt,
            };
            let (q, dl) = line_shape_line_jacobian(&sc, &line.params, &line.constants, ratio);
            let p = LineProfile::new(nu0, line_shift(&sc, &line.params), &q);
            for (j, entries) in resolved.iter().enumerate() {
                let weights: Vec<(LineField, f64)> = entries
                    .iter()
                    .filter(|e| e.0 == l)
                    .map(|e| (e.1, e.2))
                    .collect();
                if !weights.is_empty() {
                    let dq = tile::combine(&dl, &weights);
                    let c = Coefficients::new(&q, &dq);
                    d[j] += profile::derivative_term(&p, &c, nu, lbl.options.tier);
                }
            }
        }
        d
    }

    /// The line block, made dense, equals a naive sum at every point bitwise, and is zero
    /// outside the segments. The naive sum shares `resolve`, `combine`, the per-point terms
    /// (`profile::derivative_term`) and `line_shape_line_jacobian` with the code, so this
    /// checks the bookkeeping (segments, tiles, the split of the block, the value indices, the
    /// region ranges, summation order), not those. The
    /// derivatives themselves are checked against Arb and finite differences in
    /// `tests/cross_section_reference.rs` and `tests/engine_lines.rs`.
    #[test]
    fn line_block_equals_a_naive_dense_sum_bitwise() {
        let grid = grid();
        let params = line_params();
        let states = [State::Vmr, State::Temperature];
        for tier in [Tier::Fast, Tier::Accurate] {
            let options = Options::default().with_tier(tier).with_cutoff(5.0);
            let lbl = LineByLine::new(&list(), tips2021(), options).unwrap();
            let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
            let resolved: Vec<_> = params
                .iter()
                .enumerate()
                .map(|(j, p)| lbl.resolve(j, p).unwrap())
                .collect();
            let n = CONDITIONS.len() * grid.len();
            let (mut out, mut state_jac) = (vec![f64::NAN; n], vec![f64::NAN; 2 * n]);
            let mut line_jac = vec![f64::NAN; layout.values_len(CONDITIONS.len()).unwrap()];
            let derivatives = Derivatives::new(&states, &params);
            lbl.cross_section_jacobian(
                &grid,
                &CONDITIONS,
                derivatives,
                &mut out,
                &mut state_jac,
                &mut line_jac,
                None,
            )
            .unwrap();
            assert!(layout.segments(params.len() - 1).is_empty());
            for (c, condition) in CONDITIONS.iter().enumerate() {
                let mut dense = vec![vec![0.0; grid.len()]; params.len()];
                for (j, row) in dense.iter_mut().enumerate() {
                    let mut values = line_jac[layout.value_range(j, c)].iter();
                    for segment in layout.segments(j) {
                        for v in &mut row[segment.clone()] {
                            *v = *values.next().unwrap();
                        }
                    }
                }
                for (i, &nu) in grid.iter().enumerate() {
                    let expected = naive_lines(&lbl, condition, nu, &resolved);
                    for (j, e) in expected.iter().enumerate() {
                        assert_eq!(
                            dense[j][i].to_bits(),
                            e.to_bits(),
                            "{tier:?}, {condition:?}, parameter {j}, ν[{i}] = {nu}"
                        );
                    }
                }
            }
        }
    }

    /// A deterministic pseudo-random cotangent in [−1, 1), one value per (condition, point).
    fn cotangent(n: usize) -> Vec<f64> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
            })
            .collect()
    }

    /// The term scales at one point: Σ over the lines of |a K| + |(b + c x) K_x| + |d K_y|, for
    /// each state direction (T, p, VMR) and each parameter (`resolved`: its entries).
    fn term_scales(
        lbl: &LineByLine,
        c: &Condition,
        nu: f64,
        resolved: &[Vec<(usize, LineField, f64)>],
    ) -> ([f64; 3], Vec<f64>) {
        let sc = StateCondition {
            temperature: c.temperature,
            pressure: c.pressure,
            vmr: c.vmr,
        };
        let w = lbl.options.cutoff;
        let (mut states, mut params) = ([0.0; 3], vec![0.0; resolved.len()]);
        for (l, line) in lbl.lines.iter().enumerate() {
            let nu0 = line.params.nu;
            if !(nu0 - w <= nu && nu < nu0 + w) {
                continue;
            }
            let s = lbl.species[line.species];
            let value = lbl
                .partition
                .evaluate(s.molecule, s.isotopologue, c.temperature)
                .unwrap();
            let ratio = PartitionRatio {
                log_q_ratio: s.ln_q_ref - value.q.ln(),
                dlnq_dt: value.dlnq_dt,
            };
            let (q, dq) = line_shape_state_jacobian(&sc, &line.params, &line.constants, ratio);
            let (_, dl) = line_shape_line_jacobian(&sc, &line.params, &line.constants, ratio);
            let p = LineProfile::new(nu0, line_shift(&sc, &line.params), &q);
            let x = p.x_of(nu, lbl.options.tier);
            let k = faddeeva::kernel(x, p.y, lbl.options.tier);
            for (s, d) in states.iter_mut().zip([dq.temperature, dq.pressure, dq.vmr]) {
                *s += Coefficients::new(&q, &d).magnitude(x, k);
            }
            for (j, entries) in resolved.iter().enumerate() {
                let weights: Vec<(LineField, f64)> = entries
                    .iter()
                    .filter(|e| e.0 == l)
                    .map(|e| (e.1, e.2))
                    .collect();
                if !weights.is_empty() {
                    let dq = tile::combine(&dl, &weights);
                    params[j] += Coefficients::new(&q, &dq).magnitude(x, k);
                }
            }
        }
        (states, params)
    }

    /// The adjoint against the forward derivatives: ⟨g, J v⟩ = ⟨Jᵀ g, v⟩ for every state
    /// direction at every condition and every line parameter (v a unit vector), to 1e-12 of
    /// Σ |g| × the term scale (the sums run in different orders, so they differ by rounding).
    #[test]
    fn adjoint_equals_the_forward_derivatives_in_dot_products() {
        let grid = grid();
        let params = line_params();
        let states = [State::Temperature, State::Pressure, State::Vmr];
        let n = grid.len();
        let g = cotangent(CONDITIONS.len() * n);
        let mut worst = 0.0f64;
        // Where the scale is zero (∂σ/∂VMR at p = 0, a parameter off the grid) both are zero.
        let mut check = |forward: f64, adjoint: f64, scale: f64, what: &str| {
            if scale == 0.0 {
                assert_eq!((forward, adjoint), (0.0, 0.0), "{what}");
                return;
            }
            let err = (forward - adjoint).abs() / scale;
            assert!(err <= 1e-12, "{what}: {err:e}");
            worst = worst.max(err);
        };
        for tier in [Tier::Fast, Tier::Accurate] {
            // The cull drops the 10 lines with S_ref = 5e-23 (line 15 among them), so the kept
            // lines' list indices differ from their positions.
            let options = Options::default()
                .with_tier(tier)
                .with_cutoff(5.0)
                .with_cull_below(Some(1e-22));
            let lbl = LineByLine::new(&list(), tips2021(), options).unwrap();
            assert_eq!(lbl.len(), 30);
            assert_ne!(lbl.list_index, (0..30).collect::<Vec<_>>());
            let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
            let resolved: Vec<_> = params
                .iter()
                .enumerate()
                .map(|(j, p)| lbl.resolve(j, p).unwrap())
                .collect();
            let m = CONDITIONS.len() * n;
            let (mut out, mut state_jac) = (vec![0.0; m], vec![0.0; 3 * m]);
            let mut line_jac = vec![0.0; layout.values_len(CONDITIONS.len()).unwrap()];
            lbl.cross_section_jacobian(
                &grid,
                &CONDITIONS,
                Derivatives::new(&states, &params),
                &mut out,
                &mut state_jac,
                &mut line_jac,
                None,
            )
            .unwrap();
            let gradient = lbl.cross_section_vjp(&grid, &CONDITIONS, &g, None).unwrap();
            let mut forward = vec![0.0; params.len()];
            let mut scale = vec![0.0; params.len()];
            for (c, condition) in CONDITIONS.iter().enumerate() {
                let gc = &g[c * n..(c + 1) * n];
                let mut state_scale = [0.0; 3];
                for (i, &nu) in grid.iter().enumerate() {
                    let (s, p) = term_scales(&lbl, condition, nu, &resolved);
                    for k in 0..3 {
                        state_scale[k] += gc[i].abs() * s[k];
                    }
                    for (a, b) in scale.iter_mut().zip(&p) {
                        *a += gc[i].abs() * b;
                    }
                }
                for k in 0..3 {
                    let row = &state_jac[(k * CONDITIONS.len() + c) * n..][..n];
                    let fwd: f64 = gc.iter().zip(row).map(|(a, b)| a * b).sum();
                    let adj = gradient.state()[3 * c + k];
                    check(
                        fwd,
                        adj,
                        state_scale[k],
                        &format!("{tier:?}, {condition:?}, state {k}"),
                    );
                }
                for (j, f) in forward.iter_mut().enumerate() {
                    let values = &line_jac[layout.value_range(j, c)];
                    let mut points = layout.segments(j).iter().flat_map(|s| s.clone());
                    *f += values
                        .iter()
                        .map(|v| v * gc[points.next().unwrap()])
                        .sum::<f64>();
                }
            }
            for (j, entries) in resolved.iter().enumerate() {
                let adj: f64 = entries
                    .iter()
                    .map(|&(l, field, w)| w * gradient.field(field)[lbl.list_index[l]])
                    .sum();
                check(
                    forward[j],
                    adj,
                    scale[j],
                    &format!("{tier:?}, parameter {j}"),
                );
            }
        }
        eprintln!("adjoint vs forward dot products: worst {worst:e} of the term scale");
    }

    /// More conditions than one batch of the adjoint (130 > `MAX_BATCH` = 64: three batches):
    /// each condition's state gradient equals that of a call with that condition alone, and
    /// the field gradients equal the sum of those calls' in condition order, bitwise.
    #[test]
    fn the_adjoint_over_batches_equals_one_call_per_condition() {
        let grid = grid();
        let n = grid.len();
        // T ≤ 458.3 K, p ≥ 0.01 Pa, VMR ≤ 0.0325.
        let conditions: Vec<Condition> = (0..130)
            .map(|k| {
                let k = f64::from(k);
                Condition::new(
                    200.3 + 2.0 * k,
                    101_325.0 * (-k / 8.0).exp(),
                    0.01 * k / 40.0,
                )
            })
            .collect();
        let g = cotangent(n * conditions.len());
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for tier in [Tier::Fast, Tier::Accurate] {
            let options = Options::default().with_tier(tier).with_cutoff(5.0);
            let lbl = LineByLine::new(&list(), tips2021(), options).unwrap();
            let all = lbl.cross_section_vjp(&grid, &conditions, &g, None).unwrap();
            let mut sums: [Vec<f64>; LineField::COUNT] =
                std::array::from_fn(|_| vec![0.0; lbl.list_len()]);
            for (c, condition) in conditions.iter().enumerate() {
                let one = lbl
                    .cross_section_vjp(&grid, &[*condition], &g[c * n..(c + 1) * n], None)
                    .unwrap();
                assert_eq!(
                    bits(one.state()),
                    bits(&all.state()[3 * c..3 * c + 3]),
                    "{tier:?}, condition {c}"
                );
                for field in LineField::ALL {
                    for (s, v) in sums[field as usize].iter_mut().zip(one.field(field)) {
                        *s += v;
                    }
                }
            }
            for field in LineField::ALL {
                assert!(all.field(field).iter().any(|&v| v != 0.0), "{field:?}");
                assert_eq!(
                    bits(all.field(field)),
                    bits(&sums[field as usize]),
                    "{tier:?}, {field:?}"
                );
            }
        }
    }
}
