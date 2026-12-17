//! The Fast tier (spec §6.3): the composite chosen in phase 0 (docs/plans/phase-0-followups.md),
//! with the continued-fraction bands of phase 1d (docs/theory/faddeeva.md).

pub(crate) mod rational;
mod rational_coefficients;
mod taylor;
mod taylor_coefficients;
mod weideman;

use num_complex::Complex64;

pub(crate) use rational_coefficients::{DEPTH_0, DEPTH_1, DEPTH_2, DEPTH_5};

use super::cf::gauss_cf;
use super::{FRAC_1_SQRT_PI, Kernel};

/// Near-axis threshold: y ≤ Y_NEAR_AXIS and x < X_TAYLOR_GAUSS selects the Taylor patches.
pub(crate) const Y_NEAR_AXIS: f64 = 0.01;
/// Near the axis, the Taylor patches for x < X_TAYLOR_GAUSS.
pub(crate) const X_TAYLOR_GAUSS: f64 = 6.0;
/// The Gauss continued fraction for y < Y_GAUSS and X_TAYLOR_GAUSS ≤ x < X_GAUSS_MAX; from
/// Y_GAUSS up, the |z| bands. Their error at x = 6 grows as y falls (they lack w's exp(−x²)
/// term): it reaches phase 0's half-target 5 × 10⁻⁷ near y = 4 × 10⁻⁸ and the bound 10⁻⁶ near
/// 1.5 × 10⁻⁸, so Y_GAUSS keeps a margin of more than 20
/// (`strip_bands_have_a_margin_below_y_gauss`).
pub(crate) const Y_GAUSS: f64 = 1e-6;
/// Below Y_GAUSS, the Gauss continued fraction for x < X_GAUSS_MAX.
pub(crate) const X_GAUSS_MAX: f64 = 27.0;
/// The |z| edges of the continued-fraction bands, from the outside in: depth 0 for
/// `R[0]` ≤ |z| < R_HUGE, then depths 1, 2 and 5 down to `R[3]`. Each edge's square is exact in
/// f64, and [`region`] compares x·x + y·y with it.
pub(crate) const R: [f64; 4] = [1750.0, 50.0, 15.0, 5.75];
/// The |z| from which depth 0 is evaluated through `hypot` ([`Region::Lorentzian`]): in the
/// rational form, 1/B² underflows (the derivative loses precision) near |z| = 10⁷⁷, and X
/// overflows near 10¹⁵⁴.
pub(crate) const R_HUGE: f64 = 1e50;

/// a·b + c: fused (one rounding) where the target has a fused multiply-add instruction (every
/// aarch64 target, and x86-64 built with the `fma` target feature), a multiplication and an
/// addition otherwise, where `f64::mul_add` would be a slow library call. The two kinds of
/// target therefore give different last bits; on each, the results are deterministic.
#[inline(always)]
pub(crate) fn fma(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

/// The regions of the composite, each named after its method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Region {
    /// y < Y_GAUSS and X_TAYLOR_GAUSS ≤ x < X_GAUSS_MAX: `gauss_cf(z, 5)`.
    GaussCf5,
    /// y ≤ Y_NEAR_AXIS and x < X_TAYLOR_GAUSS: the Taylor patches of order 9.
    Taylor,
    /// |z|² ≥ R_HUGE²: depth 0 through `hypot`, finite up to |z| = f64::MAX.
    Lorentzian,
    /// `R[0]` ≤ |z| < R_HUGE: depth 0 (the Lorentzian), rational in x².
    Cf0,
    /// `R[1]` ≤ |z| < `R[0]`: depth 1 (Humlíček's region I), rational in x².
    Cf1,
    /// `R[2]` ≤ |z| < `R[1]`: depth 2, rational in x².
    Cf2,
    /// `R[3]` ≤ |z| < `R[2]`: depth 5, rational in x².
    Cf5,
    /// Everything else: Weideman's 24-term rational approximation.
    Weideman24,
}

/// Evaluates `$body` with `$r` bound to the rational form ([`rational::Rational`]) of
/// `$region`'s depth at y = `$y`, one copy per depth (so each loop in `$body` is monomorphized),
/// or evaluates `$other` outside the regions `Cf0`, `Cf1`, `Cf2` and `Cf5`.
macro_rules! with_rational {
    ($region:expr, $y:expr, |$r:ident| $body:expr, $other:expr) => {{
        use $crate::faddeeva::fast;
        match $region {
            fast::Region::Cf0 => {
                let $r = fast::DEPTH_0.at($y);
                $body
            }
            fast::Region::Cf1 => {
                let $r = fast::DEPTH_1.at($y);
                $body
            }
            fast::Region::Cf2 => {
                let $r = fast::DEPTH_2.at($y);
                $body
            }
            fast::Region::Cf5 => {
                let $r = fast::DEPTH_5.at($y);
                $body
            }
            _ => $other,
        }
    }};
}
pub(crate) use with_rational;

/// The region of the composite at x + iy, for x ≥ 0 and y ≥ 0: the first matching row of the
/// table in docs/theory/faddeeva.md. The near-axis strip is tested first (the Taylor patches,
/// and below Y_GAUSS the Gauss continued fraction); the |z| bands then compare r² = x·x + y·y
/// with each `R[n]`², which is non-decreasing in x at fixed y (IEEE multiplication and addition
/// are monotone), so each band edge is crossed once. At fixed y the region is therefore one
/// interval of |x| each, as the profile layer's ranges need.
#[inline]
pub(crate) fn region(x: f64, y: f64) -> Region {
    if y <= Y_NEAR_AXIS {
        if x < X_TAYLOR_GAUSS {
            return Region::Taylor;
        }
        if y < Y_GAUSS && x < X_GAUSS_MAX {
            return Region::GaussCf5;
        }
    }
    band(x, y)
}

/// The |z| band of x + iy (x ≥ 0, y ≥ 0), outside the near-axis strip: the second part of
/// [`region`].
#[inline]
fn band(x: f64, y: f64) -> Region {
    let r2 = x * x + y * y;
    if r2 >= R_HUGE * R_HUGE {
        Region::Lorentzian
    } else if r2 >= R[0] * R[0] {
        Region::Cf0
    } else if r2 >= R[1] * R[1] {
        Region::Cf1
    } else if r2 >= R[2] * R[2] {
        Region::Cf2
    } else if r2 >= R[3] * R[3] {
        Region::Cf5
    } else {
        Region::Weideman24
    }
}

/// The values of |x| at which [`region`] changes along a line of constant y ≥ 0, in increasing
/// order (at most 5 of the 7 slots are used): the near-axis strip's x edges where y is in the
/// strip, and √(R² − y²) for each |z| edge R > y that is not inside the strip's regions. Each is
/// the analytic edge, a hint only: the profile layer starts its search for the region's exact end
/// there (`fast::region` itself decides).
pub(crate) fn x_edges(y: f64) -> ([f64; 7], usize) {
    let mut edges = [0.0; 7];
    let mut n = 0;
    let strip = y <= Y_NEAR_AXIS;
    let gauss = y < Y_GAUSS;
    let mut push = |e: f64| {
        edges[n] = e;
        n += 1;
    };
    if strip {
        push(X_TAYLOR_GAUSS);
    }
    if gauss {
        push(X_GAUSS_MAX);
    }
    for r in [R[3], R[2], R[1], R[0], R_HUGE] {
        if y >= r {
            continue;
        }
        let x = ((r - y) * (r + y)).sqrt();
        if (strip && x < X_TAYLOR_GAUSS) || (gauss && x < X_GAUSS_MAX) {
            continue;
        }
        push(x);
    }
    (edges, n)
}

/// w(z) and w′(z) for Re z ≥ 0 and Im z ≥ 0, by the method of [`region`].
pub(crate) fn w_and_derivative(z: Complex64) -> (Complex64, Complex64) {
    w::<true>(z)
}

/// K = Re w for Re z ≥ 0 and Im z ≥ 0, without the derivative: the value of the same code as
/// [`w_and_derivative`], so the result is bitwise equal to its Re w by construction (the
/// value-only kernel of the phase 1c-i design).
pub(crate) fn k(x: f64, y: f64) -> f64 {
    w::<false>(Complex64::new(x, y)).0.re
}

/// w(z) and (when `DERIVATIVE`; otherwise 0) w′(z) for Re z ≥ 0 and Im z ≥ 0, by the method of
/// [`region`]: the one implementation behind [`w_and_derivative`] and [`k`].
#[inline]
fn w<const DERIVATIVE: bool>(z: Complex64) -> (Complex64, Complex64) {
    let (x, y) = (z.re, z.im);
    let region = region(x, y);
    with_rational!(
        region,
        y,
        |r| r.w::<DERIVATIVE>(x),
        match region {
            Region::GaussCf5 => gauss_cf::<DERIVATIVE>(z, 5),
            Region::Taylor => taylor::w::<DERIVATIVE>(x, y),
            Region::Lorentzian => lorentzian::<DERIVATIVE>(x, y, x.hypot(y)),
            _ => weideman::w::<DERIVATIVE>(z),
        }
    )
}

/// Calls `f(i, K)` for each x = `xs[i]` (all in `region` at y once reflected to |x|), with K by
/// that region's formula without its derivative: bitwise equal to
/// `faddeeva::kernel_value(x, y, Fast)` for y ≥ 0 (already `+ 0.0`). The loop runs one formula,
/// without per-point classification, on |x|. `region` is not a rational region (Cf0, Cf1, Cf2,
/// Cf5): the profile layer evaluates those from the rational forms' parts (`with_rational!`), so
/// the formulas here are those of the other regions only (those would get Weideman's, not bitwise
/// the kernel's: a debug assertion, on in the tests, and the profile layer's bitwise tests against
/// point-by-point evaluation guard it).
///
/// The loop is spelled out here and in [`triplets_in_region`] (the formulas are not): one
/// loop shared by both, generic over the derivative, made the engine's O₂ values path 19%
/// slower (phase 1c-ii, Task 1).
pub(crate) fn values_in_region(
    region: Region,
    y: f64,
    xs: impl Iterator<Item = f64>,
    mut f: impl FnMut(usize, f64),
) {
    debug_assert!(!matches!(
        region,
        Region::Cf0 | Region::Cf1 | Region::Cf2 | Region::Cf5
    ));
    macro_rules! each {
        (|$a:ident| $w:expr) => {
            for (i, x) in xs.enumerate() {
                let $a = if x < 0.0 { -x } else { x };
                let (w, _): (Complex64, Complex64) = $w;
                f(i, w.re);
            }
        };
    }
    match region {
        Region::GaussCf5 => each!(|a| gauss_cf::<false>(Complex64::new(a, y), 5)),
        Region::Taylor => each!(|a| taylor::w::<false>(a, y)),
        Region::Lorentzian => each!(|a| lorentzian::<false>(a, y, a.hypot(y))),
        _ => each!(|a| weideman::w::<false>(Complex64::new(a, y))),
    }
}

/// Calls `f(i, x, triplet)` for each x = `xs[i]` (all in `region` at y once reflected to |x|),
/// with the triplet by that region's formula: bitwise equal to `faddeeva::kernel(x, y, Fast)`
/// for y ≥ 0 (already `+ 0.0`), with K_x's sign restored for x < 0. As in
/// [`values_in_region`], `region` is not a rational region.
pub(crate) fn triplets_in_region(
    region: Region,
    y: f64,
    xs: impl Iterator<Item = f64>,
    mut f: impl FnMut(usize, f64, Kernel),
) {
    debug_assert!(!matches!(
        region,
        Region::Cf0 | Region::Cf1 | Region::Cf2 | Region::Cf5
    ));
    macro_rules! each {
        (|$a:ident| $w:expr) => {
            for (i, x) in xs.enumerate() {
                let $a = if x < 0.0 { -x } else { x };
                let (w, dw): (Complex64, Complex64) = $w;
                // As `faddeeva::w`: w′(−x + iy) = −conj(w′(x + iy)) negates Re w′ only.
                let k_x = if x < 0.0 { -dw.re } else { dw.re };
                f(
                    i,
                    x,
                    Kernel {
                        k: w.re,
                        k_x,
                        k_y: -dw.im,
                    },
                );
            }
        };
    }
    match region {
        Region::GaussCf5 => each!(|a| gauss_cf::<true>(Complex64::new(a, y), 5)),
        Region::Taylor => each!(|a| taylor::w::<true>(a, y)),
        Region::Lorentzian => each!(|a| lorentzian::<true>(a, y, a.hypot(y))),
        _ => each!(|a| weideman::w::<true>(Complex64::new(a, y))),
    }
}

/// Depth 0 through `hypot`: w = i/(√π z), and (when `DERIVATIVE`; otherwise 0) w′ = −i/(√π z²).
/// With r = |z|, c = x/r and s = y/r: w = (s + ic)/(√π r) and w′ = −(2cs + i(c − s)(c + s))/(√π
/// r²), dividing by r twice so that nothing overflows for |z| up to f64::MAX.
#[inline]
fn lorentzian<const DERIVATIVE: bool>(x: f64, y: f64, r: f64) -> (Complex64, Complex64) {
    let (c, s) = (x / r, y / r);
    let k = FRAC_1_SQRT_PI / r;
    let w = Complex64::new(s * k, c * k);
    if !DERIVATIVE {
        return (w, Complex64::new(0.0, 0.0));
    }
    let k2 = k / r;
    (
        w,
        Complex64::new(-2.0 * c * s * k2, -(c - s) * (c + s) * k2),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::faddeeva::cf::laplace_cf;

    /// The next double above a positive v.
    fn up(v: f64) -> f64 {
        f64::from_bits(v.to_bits() + 1)
    }

    /// The next double below a positive v.
    fn down(v: f64) -> f64 {
        f64::from_bits(v.to_bits() - 1)
    }

    /// The band edges are exact squares: R[n]·R[n] has no rounding error.
    #[test]
    fn band_edges_square_exactly() {
        for r in R {
            let r2 = r * r;
            assert_eq!(r.mul_add(r, -r2), 0.0, "{r}");
        }
        assert!(R.windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn region_follows_the_table() {
        use Region::*;
        let interior = [
            ((10.0, 1e-7), GaussCf5),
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
            ((2.0, 1.0), Weideman24),
        ];
        // (below the edge, at the edge): points on both sides of every boundary.
        let mut edges = vec![
            // On the near-axis strip, beyond X_GAUSS_MAX.
            ((down(R[1]), 0.0), Cf2, (R[1], 0.0), Cf1),
            ((down(R[0]), 0.0), Cf1, (R[0], 0.0), Cf0),
            // The x thresholds of the strip.
            (
                (down(X_TAYLOR_GAUSS), 0.0),
                Taylor,
                (X_TAYLOR_GAUSS, 0.0),
                GaussCf5,
            ),
            ((down(X_GAUSS_MAX), 0.0), GaussCf5, (X_GAUSS_MAX, 0.0), Cf2),
            // The y threshold of the Gauss continued fraction.
            ((7.0, down(Y_GAUSS)), GaussCf5, (7.0, Y_GAUSS), Cf5),
            ((20.0, down(Y_GAUSS)), GaussCf5, (20.0, Y_GAUSS), Cf2),
            ((5.9, down(Y_GAUSS)), Taylor, (5.9, Y_GAUSS), Taylor),
            // The y threshold: (at the edge, above it) here, so the order is reversed.
            (
                (2.0, Y_NEAR_AXIS),
                Taylor,
                (2.0, up(Y_NEAR_AXIS)),
                Weideman24,
            ),
            ((5.9, Y_NEAR_AXIS), Taylor, (5.9, up(Y_NEAR_AXIS)), Cf5),
            ((10.0, Y_NEAR_AXIS), Cf5, (10.0, up(Y_NEAR_AXIS)), Cf5),
            ((20.0, Y_NEAR_AXIS), Cf2, (20.0, up(Y_NEAR_AXIS)), Cf2),
        ];
        // The |z| circles, off the near-axis strip (on the imaginary axis).
        let depths = [Cf0, Cf1, Cf2, Cf5];
        edges.push(((0.0, down(R_HUGE)), Cf0, (0.0, R_HUGE), Lorentzian));
        for n in 0..R.len() {
            let below = depths.get(n + 1).copied().unwrap_or(Weideman24);
            edges.push(((0.0, down(R[n])), below, (0.0, R[n]), depths[n]));
        }
        for ((x, y), want) in interior {
            assert_eq!(region(x, y), want, "({x}, {y})");
        }
        for ((x0, y0), want0, (x1, y1), want1) in edges {
            assert_eq!(region(x0, y0), want0, "({x0}, {y0})");
            assert_eq!(region(x1, y1), want1, "({x1}, {y1})");
        }
    }

    /// The Lorentzian does not overflow: w and w′ stay finite up to |z| = f64::MAX, and so does
    /// depth 0 just below R_HUGE.
    #[test]
    fn lorentzian_is_finite_for_huge_z() {
        let below = down(R_HUGE);
        for (x, y) in [
            (1e200, 0.0),
            (1e155, 1e155),
            (0.0, 1e160),
            (f64::MAX, 0.0),
            (below, 0.0),
            (0.0, below),
            (below * 0.6, below * 0.8),
        ] {
            let (w, dw) = w_and_derivative(Complex64::new(x, y));
            assert!(
                w.re.is_finite() && w.im.is_finite() && dw.re.is_finite() && dw.im.is_finite(),
                "({x}, {y}): w = {w}, w′ = {dw}"
            );
        }
    }

    /// The kernel in the continued-fraction regions equals the complex continued fraction of the
    /// region's depth (`laplace_cf`) to rounding, on both sides of each band edge.
    #[test]
    fn cf_regions_match_the_continued_fraction() {
        let depths = [
            (Region::Cf0, 0),
            (Region::Cf1, 1),
            (Region::Cf2, 2),
            (Region::Cf5, 5),
        ];
        for (x, y) in [
            (50.0, 0.0),
            (60.0, 1e-3),
            (200.0, 37.0),
            (1749.0, 5.0),
            (1750.0, 0.0),
            (1e5, 1e4),
            (3e3, 2e3),
            (7.0, 1.0),
            (10.0, 3.0),
            (20.0, 0.5),
            (6.0, 2.0),
            (5.0, 3.0),
            (0.0, 5.8),
            // The near-axis strip from Y_GAUSS up.
            (6.0, 1e-6),
            (14.9, 1e-3),
            (15.0, 1e-6),
            (26.9, 0.01),
        ] {
            let z = Complex64::new(x, y);
            let region = region(x, y);
            let (_, depth) = depths.iter().find(|d| d.0 == region).unwrap();
            let (w, dw) = w_and_derivative(z);
            let (wc, dwc) = laplace_cf::<true>(z, *depth);
            assert!(
                (w.re - wc.re).abs() <= 1e-14 * wc.re.abs().max(f64::MIN_POSITIVE),
                "K, {region:?} at ({x}, {y})"
            );
            assert!(
                (w - wc).norm() <= 1e-14 * wc.norm(),
                "w, {region:?} at ({x}, {y})"
            );
            assert!(
                (dw - dwc).norm() <= 1e-14 * dwc.norm(),
                "w′, {region:?} at ({x}, {y})"
            );
        }
    }

    /// The margin of Y_GAUSS (design §2.1 of phase 1d part 2): in the strip 6 ≤ x < 27 the |z|
    /// bands meet the tier's bounds with phase 0's half-target margin (values ≤ 5 × 10⁻⁷ of K,
    /// derivatives ≤ 5 × 10⁻⁶ of |w′|) from y = 10⁻⁷, a decade below Y_GAUSS, up to
    /// Y_NEAR_AXIS, against the Accurate tier (itself within 2 × 10⁻¹³ of Arb). Measured: worst
    /// K and w′ 4.75 × 10⁻⁷, at the depth-2 edge |z| = 15; below this range the value error at
    /// x = 6 grows as 1/y (6.1 × 10⁻⁷ at y = 3 × 10⁻⁸, 1.6 × 10⁻⁶ at 10⁻⁸).
    #[test]
    fn strip_bands_have_a_margin_below_y_gauss() {
        use crate::faddeeva::{self as faddeeva, Tier};
        let mut xs: Vec<f64> = (0..=4200)
            .map(|i| 6.0 + 21.0 * f64::from(i) / 4200.0)
            .collect();
        xs.extend((-4..=4).map(|k| f64::from_bits(R[2].to_bits().wrapping_add_signed(k))));
        xs.retain(|&x| x < X_GAUSS_MAX);
        let ys = (0..=40).map(|k| 10f64.powf(-7.0 + 5.0 * f64::from(k) / 40.0));
        let (mut worst_k, mut worst_d) = ((0.0f64, 0.0, 0.0), (0.0f64, 0.0, 0.0));
        for y in ys {
            for &x in &xs {
                let (w, dw) = with_rational!(band(x, y), y, |r| r.w::<true>(x), unreachable!());
                let (wa, dwa) = faddeeva::w(Complex64::new(x, y), Tier::Accurate);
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
