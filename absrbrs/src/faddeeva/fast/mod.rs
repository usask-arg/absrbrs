//! The Fast tier (spec §6.3): the composite chosen in phase 0 (docs/plans/phase-0-followups.md),
//! with the continued-fraction bands of phase 1d (docs/theory/faddeeva.md).

pub(crate) mod taylor_coefficients;
mod weideman;

use num_complex::Complex64;

use super::cf::gauss_cf;
use super::composite::{Composite, Region};
use super::{Tier, taylor};
use taylor_coefficients::{COEFFICIENTS, PATCHES, TERMS};

/// The Fast tier's composite.
///
/// Y_GAUSS: the bands' error at x = 6 grows as y falls (they lack w's exp(−x²) term): it reaches
/// phase 0's half-target 5 × 10⁻⁷ near y = 4 × 10⁻⁸ and the bound 10⁻⁶ near 1.5 × 10⁻⁸, so
/// Y_GAUSS keeps a margin of more than 20 (`strip_bands_have_a_margin_below_y_gauss`).
///
/// R_HUGE: in the rational form of depth 0, 1/B² underflows (the derivative loses precision)
/// near |z| = 10⁷⁷, and X overflows near 10¹⁵⁴.
pub(crate) enum Fast {}

impl Composite for Fast {
    const TIER: Tier = Tier::Fast;
    const Y_STRIP: f64 = 0.01;
    const X_TAYLOR: f64 = 6.0;
    const Y_GAUSS: f64 = 1e-6;
    const X_GAUSS_MAX: f64 = 27.0;
    const BANDS: [(f64, Region); 4] = [
        (1750.0, Region::Cf0),
        (50.0, Region::Cf1),
        (15.0, Region::Cf2),
        (5.75, Region::Cf5),
    ];
    const R_HUGE: f64 = 1e50;

    #[inline(always)]
    fn taylor<const DERIVATIVE: bool>(x: f64, y: f64) -> (Complex64, Complex64) {
        taylor::w::<DERIVATIVE, TERMS, PATCHES>(&COEFFICIENTS, x, y)
    }

    #[inline(always)]
    fn gauss<const DERIVATIVE: bool>(x: f64, y: f64) -> (Complex64, Complex64) {
        gauss_cf::<DERIVATIVE>(Complex64::new(x, y), 5)
    }

    #[inline(always)]
    fn weideman<const DERIVATIVE: bool>(z: Complex64) -> (Complex64, Complex64) {
        weideman::w::<DERIVATIVE>(z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::faddeeva::composite::{self, with_rational};

    #[test]
    fn region_follows_the_table() {
        use Region::*;
        for ((x, y), want) in [
            ((10.0, 1e-7), Gauss),
            ((26.9, 0.0), Gauss),
            ((10.0, 0.001), Cf5),
            ((20.0, 0.001), Cf2),
            ((1e60, 3.0), Lorentzian),
            ((5000.0, 3.0), Cf0),
            ((100.0, 20.0), Cf1),
            ((20.0, 5.0), Cf2),
            ((10.0, 5.0), Cf5),
            ((6.0, 5.5), Cf5),
            ((5.0, 3.2), Cf5),
            ((2.0, 0.001), Taylor),
            ((5.9, 0.005), Taylor),
            ((2.0, 1.0), Weideman),
        ] {
            assert_eq!(composite::region::<Fast>(x, y), want, "({x}, {y})");
        }
    }

    /// The margin of Y_GAUSS (design §2.1 of phase 1d part 2): in the strip 6 ≤ x < 27 the |z|
    /// bands meet the tier's bounds with phase 0's half-target margin (values ≤ 5 × 10⁻⁷ of K,
    /// derivatives ≤ 5 × 10⁻⁶ of |w′|) from y = 10⁻⁷, a decade below Y_GAUSS, up to
    /// Y_STRIP, against the Accurate tier (itself within 2 × 10⁻¹⁴ of Arb). Measured: worst
    /// K and w′ 4.75 × 10⁻⁷, at the depth-2 edge |z| = 15; below this range the value error at
    /// x = 6 grows as 1/y (6.1 × 10⁻⁷ at y = 3 × 10⁻⁸, 1.6 × 10⁻⁶ at 10⁻⁸).
    #[test]
    fn strip_bands_have_a_margin_below_y_gauss() {
        let mut xs: Vec<f64> = (0..=4200)
            .map(|i| 6.0 + 21.0 * f64::from(i) / 4200.0)
            .collect();
        let r_2 = Fast::BANDS[2].0;
        xs.extend((-4..=4).map(|k| f64::from_bits(r_2.to_bits().wrapping_add_signed(k))));
        xs.retain(|&x| x < Fast::X_GAUSS_MAX);
        let ys = (0..=40).map(|k| 10f64.powf(-7.0 + 5.0 * f64::from(k) / 40.0));
        let (mut worst_k, mut worst_d) = ((0.0f64, 0.0, 0.0), (0.0f64, 0.0, 0.0));
        for y in ys {
            for &x in &xs {
                let (w, dw) = with_rational!(
                    Fast,
                    composite::band::<Fast>(x, y),
                    y,
                    |r| r.w::<true>(x),
                    unreachable!()
                );
                let (wa, dwa) = crate::faddeeva::w(Complex64::new(x, y), Tier::Accurate);
                let ek = (w.re - wa.re).abs() / wa.re;
                let ed = (dw.re - dwa.re).abs().max((dw.im - dwa.im).abs()) / dwa.norm();
                if ek > worst_k.0 {
                    worst_k = (ek, x, y);
                }
                if ed > worst_d.0 {
                    worst_d = (ed, x, y);
                }
            }
        }
        eprintln!("strip bands from y = 1e-7: K {worst_k:?}, w′ {worst_d:?}");
        assert!(worst_k.0 <= 5e-7, "K: {worst_k:?}");
        assert!(worst_d.0 <= 5e-6, "w′: {worst_d:?}");
    }
}
