//! The Accurate tier (spec §6.3; docs/theory/faddeeva.md): the methods of the Fast tier with more
//! terms. The continued fraction has depths 2 to 9 instead of 0 to 5, the Taylor patches order 18
//! instead of 9, and Weideman's approximation 40 terms instead of 24.

pub(crate) mod taylor_coefficients;
mod weideman;

use std::marker::PhantomData;

use num_complex::Complex64;

use super::cf::laplace_cf;
use super::composite::{Composite, Form, Region};
use super::{Tier, taylor};
use crate::cpu::{Cpu, Target};
use taylor_coefficients::{COEFFICIENTS, PATCHES, TERMS};

/// The Accurate tier's composite.
///
/// The bands' edges are where the truncation error of each depth has fallen to about 10⁻¹⁴ of K
/// (9.13, 22.3, 77.9 and 284, from a scan against Arb over all angles), rounded up. The depth-2
/// form's 1/B² ∝ |z|⁻¹² limits R_HUGE to about 10²⁵.
///
/// Y_GAUSS: at x = 9.5 the bands lack exp(−90.25) = 6.4 × 10⁻⁴⁰ against K ≈ y/(√π x²), which is
/// 10⁻¹⁵ of K at y = 10⁻²². Only (nearly) zero pressure is below it.
pub(crate) struct Accurate<C = Target>(PhantomData<C>);

impl<C: Cpu> Composite for Accurate<C> {
    const TIER: Tier = Tier::Accurate;
    type Cpu = C;
    type With<D: Cpu> = Accurate<D>;
    const Y_STRIP: f64 = 0.25;
    const X_TAYLOR: f64 = 9.5;
    const Y_GAUSS: f64 = 1e-22;
    const X_GAUSS_MAX: f64 = 27.0;
    const BANDS: [(f64, Region); 4] = [
        (300.0, Region::Cf2),
        (80.0, Region::Cf3),
        (23.0, Region::Cf5),
        (9.5, Region::Cf9),
    ];
    const R_HUGE: f64 = 1e20;
    const ONE_FORM_TO: f64 = 0.0;

    type Strip = Patches;
    type Gauss = Gauss;
    type Core = Weideman;

    #[inline(always)]
    fn strip(y: f64) -> Patches {
        Patches { y }
    }

    #[inline(always)]
    fn gauss(y: f64) -> Gauss {
        Gauss { y }
    }

    #[inline(always)]
    fn core(y: f64) -> Weideman {
        Weideman { y }
    }
}

/// The Taylor patches at y.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Patches {
    y: f64,
}

impl Form for Patches {
    #[inline(always)]
    fn w<C: Cpu, const DERIVATIVE: bool>(&self, x: f64) -> (Complex64, Complex64) {
        taylor::w::<C, DERIVATIVE, TERMS, PATCHES>(&COEFFICIENTS, x, self.y)
    }
}

/// [`gauss`] at y.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gauss {
    y: f64,
}

impl Form for Gauss {
    #[inline(always)]
    fn w<C: Cpu, const DERIVATIVE: bool>(&self, x: f64) -> (Complex64, Complex64) {
        gauss::<DERIVATIVE>(x, self.y)
    }
}

/// Weideman's approximation at y.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Weideman {
    y: f64,
}

impl Form for Weideman {
    #[inline(always)]
    fn w<C: Cpu, const DERIVATIVE: bool>(&self, x: f64) -> (Complex64, Complex64) {
        weideman::w::<DERIVATIVE>(Complex64::new(x, self.y))
    }
}

/// exp(−z²) plus the continued fraction of depth 9, for 9.5 ≤ x < 27 and y < 10⁻²², and (when
/// `DERIVATIVE`; otherwise 0) the derivative. There exp(−z²) is exp(−x²) to rounding, and K may be
/// nothing else. The rounding of x·x would cost it x² ulps, up to 10⁻¹³, so x is split: x₀ is x
/// rounded to 1/16, x₀² and x − x₀ are exact, and exp(−x²) = exp(−x₀²) exp(−(x − x₀)(x + x₀)).
#[inline]
fn gauss<const DERIVATIVE: bool>(x: f64, y: f64) -> (Complex64, Complex64) {
    let x0 = (x * 16.0).round() / 16.0;
    let g = (-(x0 * x0)).exp() * (-((x - x0) * (x + x0))).exp();
    let (w, dw) = laplace_cf::<DERIVATIVE>(Complex64::new(x, y), 9);
    if !DERIVATIVE {
        return (w + g, dw);
    }
    // −2z exp(−z²): its imaginary part, of order y exp(−x²), is nothing beside w′.
    (w + g, dw - 2.0 * (x * g))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::faddeeva::composite;

    /// (x, exp(−x²)) at the double x: Arb's values (300 bits), rounded to the nearest double.
    const EXP_MINUS_X_SQUARED: [(f64, f64); 7] = [
        (9.5, 6.381503448060791e-40),
        (9.7, 1.3716149109493725e-41),
        (12.34, 7.371352698949502e-67),
        (17.03, 1.1105126074640975e-126),
        (20.96875, 1.1110174302882426e-191),
        (25.1, 2.4554633491644656e-274),
        (26.4, 2.0611893636665214e-303),
    ];

    #[test]
    fn region_follows_the_table() {
        use Region::*;
        for ((x, y), want) in [
            ((10.0, 0.0), Gauss),
            ((26.9, 1e-23), Gauss),
            ((27.0, 0.0), Cf5),
            ((10.0, 1e-7), Cf9),
            ((30.0, 0.001), Cf5),
            ((1e21, 3.0), Lorentzian),
            ((1e10, 3.0), Cf2),
            ((100.0, 20.0), Cf3),
            ((20.0, 20.0), Cf5),
            ((8.0, 8.0), Cf9),
            ((2.0, 0.001), Strip),
            ((9.4, 0.25), Strip),
            ((9.4, 0.26), Core),
            ((2.0, 1.0), Core),
        ] {
            assert_eq!(composite::region::<Accurate>(x, y), want, "({x}, {y})");
        }
    }

    /// In the Gauss region at y = 0, K = exp(−x²) to 2 × 10⁻¹⁵: x² is not rounded before the
    /// exponential.
    #[test]
    fn gauss_keeps_exp_minus_x_squared() {
        for (x, exact) in EXP_MINUS_X_SQUARED {
            let (w, dw) = gauss::<true>(x, 0.0);
            assert!(
                (w.re - exact).abs() <= 2e-15 * exact,
                "{x}: {} vs {exact}",
                w.re
            );
            let k_x = -2.0 * x * exact;
            assert!((dw.re - k_x).abs() <= 2e-15 * k_x.abs(), "{x}: {}", dw.re);
        }
    }
}
