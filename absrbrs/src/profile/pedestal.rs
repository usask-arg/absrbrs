//! The pedestal of a line: the value A·K_W of its profile at the cutoff W from its centre,
//! K_W = K(x_W, y) with x_W = W/σ_D. With pedestal subtraction (`Options::subtract_pedestal`) a
//! line contributes A·(K − K_W) over its window.
//!
//! The pedestal is one constant per line, condition and output, subtracted after the line's own
//! loop, which therefore does not depend on it. x_W is measured from the shifted centre, so the
//! shift does not enter: with the coefficients a, b, c and d of [`Coefficients`], the derivative
//! of A·K_W is a·K_W + c·x_W·K_x(x_W, y) + d·K_y(x_W, y).

use super::{Coefficients, LineProfile};
use crate::cpu::cpu_fn;
use crate::faddeeva::{self, Tier};

/// The pedestal of one line at one condition.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pedestal {
    /// A·K_W.
    value: f64,
    /// K_W, x_W·K_x(x_W, y) and K_y(x_W, y): the factors of a, c and d.
    factors: [f64; 3],
}

impl LineProfile {
    /// The profile with what its pedestal needs, so that [`Pedestal::new`] with the same arguments
    /// evaluates the kernel no more: for a line that is evaluated in parts.
    pub(crate) fn with_pedestal(self, cutoff: f64, tier: Tier) -> LineProfile {
        LineProfile {
            pedestal: Some(Pedestal::factors(&self, cutoff, tier)),
            ..self
        }
    }
}

impl Pedestal {
    /// The pedestal of the line `p` with the cutoff `cutoff` (cm⁻¹), with the kernel of `tier`.
    pub(crate) fn new(p: &LineProfile, cutoff: f64, tier: Tier) -> Pedestal {
        let factors = (p.pedestal).unwrap_or_else(|| Pedestal::factors(p, cutoff, tier));
        Pedestal {
            value: p.amplitude * factors[0],
            factors,
        }
    }

    /// K_W, x_W·K_x(x_W, y) and K_y(x_W, y).
    fn factors(p: &LineProfile, cutoff: f64, tier: Tier) -> [f64; 3] {
        let x = cutoff * p.inv_width;
        let k = faddeeva::kernel(x, p.y, tier);
        [k.k, x * k.k_x, k.k_y]
    }

    /// A·K_W, m²/molecule.
    pub(crate) fn value(&self) -> f64 {
        self.value
    }

    /// ∂(A·K_W)/∂θ for the direction of the coefficients `c`.
    pub(crate) fn derivative(&self, c: &Coefficients) -> f64 {
        let [k, x_k_x, k_y] = self.factors;
        c.a * k + c.c * x_k_x + c.d * k_y
    }

    /// The adjoint sums of the line with its pedestal subtracted, from those without
    /// ([`super::adjoint_sums`]) and the sum `total` = Σ gᵢ of the weights of its window ([`sum`]):
    /// G₀ − K_W Σ gᵢ, G₁, G₂ − x_W K_x Σ gᵢ and G₃ − K_y Σ gᵢ.
    pub(crate) fn adjoint_sums(&self, sums: [f64; 4], total: f64) -> [f64; 4] {
        let [k, x_k_x, k_y] = self.factors;
        [
            sums[0] - k * total,
            sums[1],
            sums[2] - x_k_x * total,
            sums[3] - k_y * total,
        ]
    }
}

cpu_fn! {
    /// Σ gᵢ, in eight interleaved partial sums, so that the loop vectorises: an in-order sum does
    /// not on x86-64.
    pub(crate) fn sum<C>(g: &[f64]) -> f64 {
        let blocks = g.chunks_exact(8);
        let rest = blocks.remainder();
        let mut lanes = [0.0; 8];
        for block in blocks {
            for (lane, g) in lanes.iter_mut().zip(block) {
                *lane += g;
            }
        }
        lanes.iter().chain(rest).sum()
    }
}

cpu_fn! {
    /// Subtracts `constant` from every value.
    pub(crate) fn subtract<C>(values: &mut [f64], constant: f64) {
        for v in values {
            *v -= constant;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::case;
    use super::super::{add_values, add_values_and_derivatives, adjoint_sums};
    use super::*;
    use proptest::prelude::*;

    const TIERS: [Tier; 2] = [Tier::Fast, Tier::Accurate];

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        /// The pedestal is the profile's own value and derivative at W above the shifted
        /// centre, less the terms of the shift (b = 0 here), whatever the region of that point.
        #[test]
        fn pedestal_is_the_profile_at_the_cutoff((p, grid) in case(), cutoff in 1e-3..30.0f64) {
            // A line at ν₀ = 0 without a shift, so that the point at W has exactly x = x_W.
            let p = LineProfile { nu0: 0.0, shift: 0.0, ..p };
            let _ = grid;
            for tier in TIERS {
                let pedestal = Pedestal::new(&p, cutoff, tier);
                let c = Coefficients::with(0.7 * p.amplitude, 0.0, -1.3 * p.amplitude, 0.4 * p.amplitude, p.y);
                let (mut out, mut row) = ([0.0], [0.0]);
                add_values_and_derivatives(&[cutoff], &p, &[c], tier, &mut out, &mut [&mut row], ());
                let close = |a: f64, b: f64, size: f64| (a - b).abs() <= 1e-13 * size;
                prop_assert!(close(pedestal.value(), out[0], out[0].abs()), "{:?}", tier);
                let [k, xkx, ky] = pedestal.factors;
                let size = (c.a * k).abs() + (c.c * xkx).abs() + (c.d * ky).abs();
                prop_assert!(close(pedestal.derivative(&c), row[0], size), "{:?}", tier);
            }
        }

        /// The adjoint sums with the pedestal give the products of the weights with the forward
        /// derivatives less the pedestal's.
        #[test]
        fn adjoint_sums_match_the_forward_terms((p, grid) in case(), seed in 0..1000u64) {
            let g: Vec<f64> = (0..grid.len() as u64)
                .map(|i| ((i * 31 + seed) % 17) as f64 - 8.3)
                .collect();
            let cutoff = 3.0;
            for tier in TIERS {
                let pedestal = Pedestal::new(&p, cutoff, tier);
                let sums = pedestal.adjoint_sums(adjoint_sums(&grid, &g, &p, tier), sum(&g));
                let c = Coefficients::with(0.7, 1.9, -1.3, 0.4, p.y);
                let (mut out, mut row) = (vec![0.0; grid.len()], vec![0.0; grid.len()]);
                add_values_and_derivatives(&grid, &p, &[c], tier, &mut out, &mut [&mut row], ());
                let size: f64 = row.iter().zip(&g).map(|(d, g)| (d * g).abs()).sum::<f64>()
                    + pedestal.factors.iter().map(|f| f.abs()).sum::<f64>()
                        * 2.0
                        * g.iter().map(|g| g.abs()).sum::<f64>();
                subtract(&mut row, pedestal.derivative(&c));
                let forward: f64 = row.iter().zip(&g).map(|(d, g)| d * g).sum();
                // A term of the triplet may cancel (b K_x against c x K_x): its own scale.
                let scale: f64 = grid.iter().zip(&g).map(|(&nu, g)| {
                    let x = p.x_of(nu, tier);
                    c.magnitude(x, faddeeva::kernel(x, p.y, tier)).abs() * g.abs()
                }).sum();
                prop_assert!((c.dot(&sums) - forward).abs() <= 1e-12 * (size + scale), "{:?}", tier);
            }
        }
    }

    #[test]
    fn sum_adds_every_value() {
        for n in 0..=40 {
            let g: Vec<f64> = (1..=n).map(f64::from).collect();
            assert_eq!(sum(&g), f64::from(n * (n + 1) / 2));
        }
    }

    #[test]
    fn subtract_takes_the_constant_from_every_value() {
        let p = LineProfile {
            nu0: 1000.0,
            shift: -0.01,
            inv_width: 500.0,
            amplitude: 2.0,
            y: 30.0,
            points: crate::profile::Points::Window,
            pedestal: None,
        };
        let grid: Vec<f64> = (0..50).map(|i| 990.0 + 0.4 * i as f64).collect();
        let mut plain = vec![0.0; grid.len()];
        add_values(&grid, &p, Tier::Fast, &mut plain);
        let mut less = plain.clone();
        subtract(&mut less, 0.25);
        for (a, b) in plain.iter().zip(&less) {
            assert_eq!(a - 0.25, *b);
        }
    }
}
