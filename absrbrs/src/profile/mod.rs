//! The profile layer (spec §6.4): one line's contribution over the grid points of its window,
//! from its shape quantities q = (A, ν₀′, σ_D, y). The reduced offset is formed as
//! x = ((ν − ν₀) − Δ)/σ_D with Δ = ν₀′ − ν₀ (see [`LineProfile::x`]), not as (ν − ν₀′)/σ_D.

use crate::faddeeva::{self, Tier};
use crate::state::LineShape;

/// The inputs of one line's profile at one condition.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LineProfile {
    /// The unshifted centre ν₀, cm⁻¹.
    pub nu0: f64,
    /// The pressure shift ν₀′ − ν₀, cm⁻¹ (`state::line_shift`).
    pub shift: f64,
    /// 1/σ_D, cm.
    pub inv_width: f64,
    /// A, m²/molecule.
    pub amplitude: f64,
    /// y = γ_L/σ_D.
    pub y: f64,
}

impl LineProfile {
    /// The profile of a line at ν₀ = `nu0` with shift `shift` and shape `q`.
    pub(crate) fn new(nu0: f64, shift: f64, q: &LineShape<f64>) -> LineProfile {
        LineProfile {
            nu0,
            shift,
            inv_width: 1.0 / q.doppler_width,
            amplitude: q.amplitude,
            y: q.y,
        }
    }

    /// x = ((ν − ν₀) − shift)/σ_D at the grid point `nu`. Every path computes x with this
    /// function, so the values and the Jacobian see the same x.
    #[inline]
    pub(crate) fn x(&self, nu: f64) -> f64 {
        ((nu - self.nu0) - self.shift) * self.inv_width
    }
}

/// Adds A·K(xᵢ, y) to `out[i]` for each grid point `grid[i]` (the two slices have the same
/// length: the line's window within a tile).
pub(crate) fn add_values(grid: &[f64], p: &LineProfile, tier: Tier, out: &mut [f64]) {
    for (o, &nu) in out.iter_mut().zip(grid) {
        *o += p.amplitude * faddeeva::kernel(p.x(nu), p.y, tier).k;
    }
}
