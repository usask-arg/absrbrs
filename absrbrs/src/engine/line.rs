//! A line at a condition, as the options of the calculator want it: its shape quantities and their
//! derivatives (`state`), adapted before the profile layer sees them.
//!
//! - **The share of the absorber in air** (`Options::self_in_air`). γ_air and δ_air of O₂ and N₂
//!   are those of air, a part s of which is the absorber itself. Then p_air counts air, and p_self
//!   only the absorber beyond its share of it: p_air = (1 − VMR) p/(1 − s) and p_self = p − p_air.
//!   These are the pressures of the VMR v = (VMR − s)/(1 − s), which can be negative.
//! - **The Van Vleck–Huber shape** (`Options::van_vleck_huber`): σ = Σ A R(ν)/R(ν₀) [F(ν) + F(−ν)],
//!   with R the radiation term ([`crate::state::radiation`]). Here each amplitude is divided by
//!   R(ν₀); the tasks multiply the sum by R(ν) at the end ([`Radiation`]). F(−ν), the mirror image,
//!   is the profile of a line at −ν₀ with the shift reversed, and with L reversed. It is a second
//!   pass over the line, on its window about −ν₀.

use super::tile::Call;
use super::{Condition, EngineLine, LineByLine};
use crate::lines::LineField;
use crate::profile::LineProfile;
use crate::state::{
    LineJacobians, LineShape, Mixing, MixingCondition, PartitionRatio, RadiationRun,
    StateCondition, StateJacobian, line_shape, line_shape_jacobians, line_shape_state_jacobian,
    line_shift, radiation, radiation_log_slopes,
};

/// The parts of air that are O₂ and N₂, in the γ_air of HITRAN (0.21 γ(O₂) + 0.79 γ(N₂)).
pub(super) fn share_of_air(molecule: u16) -> f64 {
    match molecule {
        7 => 0.21,
        22 => 0.79,
        _ => 0.0,
    }
}

/// `state` with the VMR that gives the pressures of air and of the absorber beyond its share
/// `share` of air: `state` itself for a share of 0.
pub(super) fn beyond_air(state: StateCondition<f64>, share: f64) -> StateCondition<f64> {
    if share == 0.0 {
        return state;
    }
    StateCondition {
        vmr: (state.vmr - share) / (1.0 - share),
        ..state
    }
}

/// A pass over a line: the line itself, or its mirror image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Pass {
    /// The line, an index into `LineByLine::lines`.
    pub line: usize,
    pub mirrored: bool,
}

/// What the lines of a call share at one condition.
pub(super) struct LineCondition<'a> {
    state: StateCondition<f64>,
    ratios: &'a [PartitionRatio],
    /// The place between the nodes of the mixing coefficients, if a line has any.
    mixing: Option<MixingCondition>,
    /// The radiation term, with the Van Vleck–Huber shape.
    pub radiation: Option<Radiation>,
}

/// The radiation term at one temperature.
#[derive(Clone, Copy, Debug)]
pub(super) struct Radiation {
    temperature: f64,
}

impl Radiation {
    /// R(ν).
    pub fn at(&self, nu: f64) -> f64 {
        radiation(nu, self.temperature)
    }

    /// R for the points from `low` to `high`, if they are near enough to each other.
    pub fn run(&self, low: f64, high: f64) -> Option<RadiationRun> {
        RadiationRun::new(low, high, self.temperature)
    }

    /// ∂ln R(ν)/∂T.
    pub fn log_slope(&self, nu: f64) -> f64 {
        radiation_log_slopes(nu, self.temperature)[0]
    }
}

impl LineByLine {
    /// What the lines share at condition `c` of `call`.
    pub(super) fn condition<'a>(&self, call: &'a Call<'_>, c: usize) -> LineCondition<'a> {
        let Condition {
            temperature,
            pressure,
            vmr,
        } = call.conditions[c];
        let n = self.species.len();
        let state = StateCondition {
            temperature,
            pressure,
            vmr,
        };
        let mixing = self.mixing.as_ref();
        LineCondition {
            state,
            ratios: &call.ratios[c * n..(c + 1) * n],
            mixing: mixing.map(|m| MixingCondition::new(m.temperatures(), &state)),
            radiation: self
                .options
                .van_vleck_huber
                .then_some(Radiation { temperature }),
        }
    }

    /// The passes over the lines that can reach a grid point in `grid` (sorted, non-empty): the
    /// lines and then the mirror images, each in the order of ν₀.
    pub(super) fn passes(&self, grid: &[f64]) -> impl Iterator<Item = Pass> + use<> {
        let pass = |mirrored| move |line| Pass { line, mirrored };
        let lines = self.candidate_lines(grid).map(pass(false));
        lines.chain((0..self.images(grid)).map(pass(true)))
    }

    /// The number of mirror images that can reach a grid point in `grid`: those of the first lines.
    pub(super) fn images(&self, grid: &[f64]) -> usize {
        // An image reaches ν when −ν₀ − W ≤ ν < −ν₀ + W, and ν ≥ 0 (`check_grid`).
        let (w, first) = (self.options.cutoff, grid[0]);
        if self.options.van_vleck_huber {
            self.nu.partition_point(|&nu| first < -nu + w)
        } else {
            0
        }
    }

    /// The state of the condition `at` for `line`: its pressures of air and of the absorber.
    fn state(&self, at: &LineCondition<'_>, line: &EngineLine) -> StateCondition<f64> {
        beyond_air(at.state, self.share(line))
    }

    /// The part of air that is the absorber of `line`, if that matters.
    fn share(&self, line: &EngineLine) -> f64 {
        self.species[line.species].share
    }

    /// The profile of `line`, or of its mirror image, with the shape `q` and the shift `shift`.
    fn profile(
        &self,
        line: &EngineLine,
        mirrored: bool,
        q: &LineShape<f64>,
        shift: f64,
    ) -> LineProfile {
        let sign = if mirrored { -1.0 } else { 1.0 };
        LineProfile::new(sign * line.params.nu, sign * shift, q)
    }

    /// The centre ν₀ of the pass `mirrored` over `line`, about which its window is.
    pub(super) fn centre(&self, line: &EngineLine, mirrored: bool) -> f64 {
        if mirrored {
            -line.params.nu
        } else {
            line.params.nu
        }
    }

    /// The profile of `line` at the condition `at`.
    pub(super) fn line_profile(
        &self,
        at: &LineCondition<'_>,
        line: &EngineLine,
        mirrored: bool,
    ) -> LineProfile {
        let state = self.state(at, line);
        let ratio = at.ratios[line.species].log_q_ratio;
        let mut q = line_shape(&state, &line.params, &line.constants, ratio);
        if let Some(r) = at.radiation {
            q.amplitude *= 1.0 / r.at(line.params.nu);
        }
        self.profile(line, mirrored, &q, line_shift(&state, &line.params))
    }

    /// The profile of `line` at the condition `at`, and q with its derivatives with respect to the
    /// state.
    pub(super) fn line_state_jacobian(
        &self,
        at: &LineCondition<'_>,
        line: &EngineLine,
        mirrored: bool,
    ) -> (LineProfile, LineShape<f64>, StateJacobian) {
        let state = self.state(at, line);
        let ratio = at.ratios[line.species];
        let (mut q, mut dq) =
            line_shape_state_jacobian(&state, &line.params, &line.constants, ratio);
        self.adapt(at, line, mirrored, &mut q, &mut dq, &mut []);
        let p = self.profile(line, mirrored, &q, line_shift(&state, &line.params));
        (p, q, dq)
    }

    /// The profile of `line` at the condition `at`, and q with its derivatives with respect to the
    /// state and to the line's fields.
    pub(super) fn line_jacobians(
        &self,
        at: &LineCondition<'_>,
        line: &EngineLine,
        mirrored: bool,
    ) -> (LineProfile, LineJacobians) {
        let state = self.state(at, line);
        let ratio = at.ratios[line.species];
        let mut j = line_shape_jacobians(&state, &line.params, &line.constants, ratio);
        self.adapt(at, line, mirrored, &mut j.q, &mut j.state, &mut j.line);
        (self.profile(line, mirrored, &j.q, j.shift), j)
    }

    /// Adapts q and its derivatives, those with respect to the fields (all of them, or none) too,
    /// from the line at [`state`](Self::state): to the VMR, to the amplitude A/R(ν₀) and to the
    /// mirror image. Without the options that need it, nothing changes.
    fn adapt(
        &self,
        at: &LineCondition<'_>,
        line: &EngineLine,
        mirrored: bool,
        q: &mut LineShape<f64>,
        state: &mut StateJacobian,
        fields: &mut [LineShape<f64>],
    ) {
        let share = self.share(line);
        if share != 0.0 {
            // Of the shape quantities, only ν₀′ and y depend on the VMR.
            state.vmr.centre /= 1.0 - share;
            state.vmr.y /= 1.0 - share;
        }
        let Some(Radiation { temperature }) = at.radiation else {
            return;
        };
        let nu0 = line.params.nu;
        let factor = 1.0 / radiation(nu0, temperature);
        let [by_t, by_nu] = radiation_log_slopes(nu0, temperature);
        q.amplitude *= factor;
        let states = [&mut state.temperature, &mut state.pressure, &mut state.vmr];
        for d in states.into_iter().chain(fields.iter_mut()) {
            d.amplitude *= factor;
            if mirrored {
                d.centre = -d.centre;
            }
        }
        state.temperature.amplitude -= q.amplitude * by_t;
        if let Some(d) = fields.get_mut(LineField::Nu as usize) {
            d.amplitude -= q.amplitude * by_nu;
        }
    }

    /// The mixing of `line` at the condition `at`, or `None` for a line without mixing. If the
    /// lines are tapered, one without mixing gets a mixing of nothing: the paths of the mixed lines
    /// are the ones that taper.
    pub(super) fn mixing(
        &self,
        at: &LineCondition<'_>,
        line: &EngineLine,
        mirrored: bool,
    ) -> Option<Mixing> {
        let own = || {
            let place = at.mixing.as_ref()?;
            Some(place.of(self.mixing.as_ref()?, line.mixing?))
        };
        let mixing = own().or(self.options.taper.then_some(Mixing::NONE))?;
        Some(if mirrored { mixing.mirrored() } else { mixing })
    }
}
