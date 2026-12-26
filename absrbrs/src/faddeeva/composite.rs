//! What the tiers share. Each tier is a composite of a form for a strip near the real axis, the
//! Laplace continued fraction in rational form in bands of |z|, and a form for the core in between
//! (docs/theory/faddeeva.md). A tier is a type that implements
//! [`Composite`]: its region edges, the depth of each band, and its tables. The classification
//! ([`region`]), the kernel ([`w`]) and the loops of the profile layer are generic over it, so
//! that each tier gets loops of its own.

use num_complex::Complex64;

use super::{FRAC_1_SQRT_PI, Kernel, Tier};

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

/// The regions of a composite, each named after its method. A tier uses four of the continued
/// fraction's depths ([`Composite::BANDS`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Region {
    /// y ≤ Y_STRIP and x < X_TAYLOR: the tier's form about the real axis.
    Strip,
    /// y < Y_GAUSS and X_TAYLOR ≤ x < X_GAUSS_MAX: exp(−z²) plus the continued fraction.
    Gauss,
    /// |z|² ≥ R_HUGE²: depth 0 through `hypot`, finite up to |z| = f64::MAX.
    Lorentzian,
    /// The continued fraction of depth 0 (the Lorentzian), rational in x².
    Cf0,
    /// Depth 1 (Humlíček's region I), rational in x².
    Cf1,
    /// Depth 2, rational in x².
    Cf2,
    /// Depth 3, rational in x².
    Cf3,
    /// Depth 5, rational in x².
    Cf5,
    /// Depth 9, rational in x².
    Cf9,
    /// Everything else: the tier's form for the core.
    Core,
}

/// One tier's composite. The first matching row of its table in docs/theory/faddeeva.md is
/// [`region`]'s.
pub(crate) trait Composite {
    /// The tier.
    const TIER: Tier;
    /// The height of the near-axis strip: y ≤ Y_STRIP and x < X_TAYLOR selects
    /// [`Region::Strip`].
    const Y_STRIP: f64;
    /// The length of the strip's form, which on the Accurate tier is a table of Taylor patches.
    const X_TAYLOR: f64;
    /// The Gauss continued fraction for y < Y_GAUSS and X_TAYLOR ≤ x < X_GAUSS_MAX; from Y_GAUSS
    /// up, the |z| bands, which lack w's exp(−x²) term.
    const Y_GAUSS: f64;
    /// Below Y_GAUSS, the Gauss continued fraction for x < X_GAUSS_MAX.
    const X_GAUSS_MAX: f64;
    /// The |z| bands of the continued fraction, from the outside in: each one's inner edge and its
    /// region. The first reaches out to R_HUGE. Each edge's square is exact in f64, and [`region`]
    /// compares x·x + y·y with it.
    const BANDS: [(f64, Region); 4];
    /// The |z| from which depth 0 is evaluated through `hypot` ([`Region::Lorentzian`]), before
    /// the powers of |z| in the outermost band's form (up to 1/B²) leave the range of f64.
    const R_HUGE: f64;

    /// The |x| up to which the forms of the strip (for y ≤ Y_STRIP) and of the core (above it) are
    /// good, whatever the region: 0 if they are not outside theirs. The profile layer then uses one
    /// of them for all points near a line.
    const ONE_FORM_TO: f64;

    /// w in [`Region::Strip`], [`Region::Gauss`] and [`Region::Core`].
    type Strip: Form;
    type Gauss: Form;
    type Core: Form;

    /// Those at y.
    fn strip(y: f64) -> Self::Strip;
    fn gauss(y: f64) -> Self::Gauss;
    fn core(y: f64) -> Self::Core;
}

/// w at one y, for any x of a region: what depends on y alone is in the value.
pub(crate) trait Form: Copy {
    /// w(x + iy) and (when `DERIVATIVE`; otherwise 0) w′(x + iy), for x ≥ 0. The real part of w is
    /// bitwise the same in both.
    fn w<const DERIVATIVE: bool>(&self, x: f64) -> (Complex64, Complex64);
}

/// Evaluates `$body` with `$form` bound to the [`Form`] of `$region` at y = `$y` for the tier
/// `$tier`, one copy per region outside the bands.
macro_rules! with_form {
    ($tier:ty, $region:expr, $y:expr, |$form:ident| $body:expr) => {
        match $region {
            Region::Gauss => {
                let $form = <$tier>::gauss($y);
                $body
            }
            Region::Strip => {
                let $form = <$tier>::strip($y);
                $body
            }
            Region::Lorentzian => {
                let $form = Lorentzian { y: $y };
                $body
            }
            _ => {
                let $form = <$tier>::core($y);
                $body
            }
        }
    };
}

/// Whether `T` has a band of `region`: false for every region that is not rational.
pub(crate) const fn has_band<T: Composite>(region: Region) -> bool {
    let mut n = 0;
    while n < T::BANDS.len() {
        if T::BANDS[n].1 as u8 == region as u8 {
            return true;
        }
        n += 1;
    }
    false
}

/// Evaluates `$body` with `$r` bound to the rational form ([`super::rational::Rational`]) of
/// `$region`'s depth at y = `$y`, one copy per depth of the tier `$tier` (so each loop in
/// `$body` is monomorphized), or evaluates `$other` outside the tier's continued-fraction bands.
macro_rules! with_rational {
    ($tier:ty, $region:expr, $y:expr, |$r:ident| $body:expr, $other:expr) => {{
        use $crate::faddeeva::composite::{Region, has_band};
        use $crate::faddeeva::rational_coefficients as forms;
        match $region {
            Region::Cf0 if const { has_band::<$tier>(Region::Cf0) } => {
                let $r = forms::DEPTH_0.at($y);
                $body
            }
            Region::Cf1 if const { has_band::<$tier>(Region::Cf1) } => {
                let $r = forms::DEPTH_1.at($y);
                $body
            }
            Region::Cf2 if const { has_band::<$tier>(Region::Cf2) } => {
                let $r = forms::DEPTH_2.at($y);
                $body
            }
            Region::Cf3 if const { has_band::<$tier>(Region::Cf3) } => {
                let $r = forms::DEPTH_3.at($y);
                $body
            }
            Region::Cf5 if const { has_band::<$tier>(Region::Cf5) } => {
                let $r = forms::DEPTH_5.at($y);
                $body
            }
            Region::Cf9 if const { has_band::<$tier>(Region::Cf9) } => {
                let $r = forms::DEPTH_9.at($y);
                $body
            }
            _ => $other,
        }
    }};
}
pub(crate) use with_rational;

/// The region of `T`'s composite at x + iy, for x ≥ 0 and y ≥ 0: the first matching row of the
/// tier's table in docs/theory/faddeeva.md. The near-axis strip is tested first (its own
/// form, and below Y_GAUSS the Gauss continued fraction); the |z| bands then compare
/// r² = x·x + y·y with the square of each band's edge, which is non-decreasing in x at fixed y
/// (IEEE multiplication and addition are monotone), so each band edge is crossed once. At fixed y
/// the region is therefore one interval of |x| each, as the profile layer's ranges need.
#[inline]
pub(crate) fn region<T: Composite>(x: f64, y: f64) -> Region {
    if y <= T::Y_STRIP {
        if x < T::X_TAYLOR {
            return Region::Strip;
        }
        if y < T::Y_GAUSS && x < T::X_GAUSS_MAX {
            return Region::Gauss;
        }
    }
    band::<T>(x, y)
}

/// The region whose form is good at y for all |x| ≤ `farthest`, if there is one
/// ([`Composite::ONE_FORM_TO`]).
#[inline]
pub(crate) fn one_form<T: Composite>(farthest: f64, y: f64) -> Option<Region> {
    (farthest <= T::ONE_FORM_TO && y <= T::ONE_FORM_TO).then_some(if y <= T::Y_STRIP {
        Region::Strip
    } else {
        Region::Core
    })
}

/// The |z| band of x + iy (x ≥ 0, y ≥ 0), outside the near-axis strip: the second part of
/// [`region`].
#[inline]
pub(crate) fn band<T: Composite>(x: f64, y: f64) -> Region {
    let r2 = x * x + y * y;
    let [(r_0, band_0), (r_1, band_1), (r_2, band_2), (r_3, band_3)] = T::BANDS;
    if r2 >= T::R_HUGE * T::R_HUGE {
        Region::Lorentzian
    } else if r2 >= r_0 * r_0 {
        band_0
    } else if r2 >= r_1 * r_1 {
        band_1
    } else if r2 >= r_2 * r_2 {
        band_2
    } else if r2 >= r_3 * r_3 {
        band_3
    } else {
        Region::Core
    }
}

/// The values of |x| at which [`region`] changes along a line of constant y ≥ 0, in increasing
/// order (at most 5 of the 7 slots are used): the near-axis strip's x edges where y is in the
/// strip, and √(R² − y²) for each |z| edge R > y that is not inside the strip's regions. Each is
/// the analytic edge, a hint only: the profile layer starts its search for the region's exact end
/// there ([`region`] itself decides).
pub(crate) fn x_edges<T: Composite>(y: f64) -> ([f64; 7], usize) {
    let mut edges = [0.0; 7];
    let mut n = 0;
    let strip = y <= T::Y_STRIP;
    let gauss = y < T::Y_GAUSS;
    let mut push = |e: f64| {
        edges[n] = e;
        n += 1;
    };
    if strip {
        push(T::X_TAYLOR);
    }
    if gauss {
        push(T::X_GAUSS_MAX);
    }
    let [(r_0, _), (r_1, _), (r_2, _), (r_3, _)] = T::BANDS;
    for r in [r_3, r_2, r_1, r_0, T::R_HUGE] {
        if y >= r {
            continue;
        }
        let x = ((r - y) * (r + y)).sqrt();
        if (strip && x < T::X_TAYLOR) || (gauss && x < T::X_GAUSS_MAX) {
            continue;
        }
        push(x);
    }
    (edges, n)
}

/// w(z) and (when `DERIVATIVE`; otherwise 0) w′(z) for Re z ≥ 0 and Im z ≥ 0, by the method of
/// [`region`]. One implementation for both, so the value-only K is bitwise the full kernel's.
#[inline]
pub(crate) fn w<T: Composite, const DERIVATIVE: bool>(z: Complex64) -> (Complex64, Complex64) {
    let (x, y) = (z.re, z.im);
    let region = region::<T>(x, y);
    with_rational!(
        T,
        region,
        y,
        |r| r.w::<DERIVATIVE>(x),
        with_form!(T, region, y, |form| form.w::<DERIVATIVE>(x))
    )
}

/// The points that the forms evaluate together. In a loop over an array the compiler evaluates two
/// or four at a time (`tools/check_vectorised.py`), which it did not in one that calls a closure at
/// each point.
pub(crate) const LANES: usize = 8;

/// w and w′ at some points of one y: x, Re w, Im w, Re w′ and Im w′.
pub(crate) struct Lanes {
    pub x: [f64; LANES],
    pub w: [[f64; LANES]; 2],
    pub dw: [[f64; LANES]; 2],
}

impl Lanes {
    /// w and w′ at the point `i`.
    #[inline(always)]
    pub fn at(&self, i: usize) -> (f64, Complex64, Complex64) {
        let [re, im] = self.w;
        let [d_re, d_im] = self.dw;
        (
            self.x[i],
            Complex64::new(re[i], im[i]),
            Complex64::new(d_re[i], d_im[i]),
        )
    }

    /// The triplet at the point `i`.
    #[inline(always)]
    pub fn triplet(&self, i: usize) -> Kernel {
        Kernel {
            k: self.w[0][i],
            k_x: self.dw[0][i],
            k_y: -self.dw[1][i],
        }
    }
}

/// K at each of `x`.
#[cfg_attr(absrbrs_check_vectorised, inline(never))]
#[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
fn form_values<F: Form>(form: &F, x: &[f64; LANES]) -> [f64; LANES] {
    let mut k = [0.0; LANES];
    for i in 0..LANES {
        let x = x[i];
        k[i] = form.w::<false>(if x < 0.0 { -x } else { x }).0.re;
    }
    k
}

/// w and (when `DERIVATIVE`; otherwise 0) w′ at each of `x`.
#[cfg_attr(absrbrs_check_vectorised, inline(never))]
#[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
fn form_w<F: Form, const DERIVATIVE: bool>(form: &F, x: &[f64; LANES]) -> Lanes {
    let zero = [[0.0; LANES]; 2];
    let mut lanes = Lanes {
        x: *x,
        w: zero,
        dw: zero,
    };
    for i in 0..LANES {
        let x = x[i];
        let (w, dw) = form.w::<DERIVATIVE>(if x < 0.0 { -x } else { x });
        // As `faddeeva::w`: w(−x + iy) = conj(w(x + iy)) negates Im w only, and
        // w′(−x + iy) = −conj(w′(x + iy)) Re w′ only.
        lanes.w[0][i] = w.re;
        lanes.w[1][i] = if x < 0.0 { -w.im } else { w.im };
        lanes.dw[0][i] = if x < 0.0 { -dw.re } else { dw.re };
        lanes.dw[1][i] = dw.im;
    }
    lanes
}

/// The x of the points `grid` (at most [`LANES`]): the last one again after them.
#[inline(always)]
fn lanes(grid: &[f64], x: impl Fn(f64) -> f64) -> [f64; LANES] {
    if let Ok(grid) = <&[f64; LANES]>::try_from(grid) {
        return grid.map(x);
    }
    let last = grid.last().map_or(0.0, |nu| x(*nu));
    let mut xs = [last; LANES];
    for (to, nu) in xs.iter_mut().zip(grid) {
        *to = x(*nu);
    }
    xs
}

/// Calls `f(start, K)` for the points of `grid` in blocks of [`LANES`] (the last one with fewer
/// points, and something else after them), from the first point `start` on. The points are all in
/// `region` at y, with x = `x(ν)` once reflected to |x|. K is by that region's formula without its
/// derivative: bitwise equal to `faddeeva::kernel_value(x, y, T::TIER)` for y ≥ 0 (already `+
/// 0.0`). `region` is not one of the tier's bands: the profile layer evaluates those from the
/// rational forms' parts (`with_rational!`), so the formulas here are those of the other regions
/// only (the bands would get the core's, not bitwise the kernel's: a debug assertion, on in the
/// tests, and the profile layer's bitwise tests against point-by-point evaluation guard it).
#[inline(always)]
pub(crate) fn values_in_region<T: Composite>(
    region: Region,
    y: f64,
    grid: &[f64],
    x: impl Fn(f64) -> f64,
    mut f: impl FnMut(usize, &[f64; LANES]),
) {
    debug_assert!(!has_band::<T>(region));
    with_form!(T, region, y, |form| {
        for (block, grid) in grid.chunks(LANES).enumerate() {
            f(block * LANES, &form_values(&form, &lanes(grid, &x)));
        }
    });
}

/// [`values_in_region`] for w and (when `DERIVATIVE`; otherwise 0) w′ : bitwise equal to
/// `faddeeva::w(x + iy, T::TIER)` for y ≥ 0 (already `+ 0.0`), with the signs of Im w and Re w′
/// restored for x < 0.
#[inline(always)]
pub(crate) fn w_in_region<T: Composite, const DERIVATIVE: bool>(
    region: Region,
    y: f64,
    grid: &[f64],
    x: impl Fn(f64) -> f64,
    mut f: impl FnMut(usize, &Lanes),
) {
    debug_assert!(!has_band::<T>(region));
    with_form!(T, region, y, |form| {
        for (block, grid) in grid.chunks(LANES).enumerate() {
            f(
                block * LANES,
                &form_w::<_, DERIVATIVE>(&form, &lanes(grid, &x)),
            );
        }
    });
}

/// [`lorentzian`] at y.
#[derive(Clone, Copy, Debug)]
struct Lorentzian {
    y: f64,
}

impl Form for Lorentzian {
    #[inline(always)]
    fn w<const DERIVATIVE: bool>(&self, x: f64) -> (Complex64, Complex64) {
        lorentzian::<DERIVATIVE>(x, self.y, x.hypot(self.y))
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
    use crate::faddeeva::accurate::Accurate;
    use crate::faddeeva::cf::laplace_cf;
    use crate::faddeeva::fast::Fast;

    /// The next double above a positive v.
    fn up(v: f64) -> f64 {
        f64::from_bits(v.to_bits() + 1)
    }

    /// The next double below a positive v.
    fn down(v: f64) -> f64 {
        f64::from_bits(v.to_bits() - 1)
    }

    /// The continued fraction's depth in each rational region.
    fn depth(region: Region) -> Option<u32> {
        match region {
            Region::Cf0 => Some(0),
            Region::Cf1 => Some(1),
            Region::Cf2 => Some(2),
            Region::Cf3 => Some(3),
            Region::Cf5 => Some(5),
            Region::Cf9 => Some(9),
            _ => None,
        }
    }

    /// The bands' edges are exact squares (R·R has no rounding error) and fall inwards, the
    /// depth rises inwards, and the strip's regions fit the bands: the strip's form covers it up
    /// to the innermost edge or beyond, so the core never meets the strip.
    fn bands_are_well_formed<T: Composite>() {
        for (r, _) in T::BANDS {
            assert_eq!(r.mul_add(r, -(r * r)), 0.0, "{r}");
        }
        assert!(T::BANDS.windows(2).all(|w| w[0].0 > w[1].0));
        assert!(T::BANDS.windows(2).all(|w| depth(w[0].1) < depth(w[1].1)));
        assert!(T::BANDS[0].0 < T::R_HUGE);
        assert!(T::BANDS[3].0 <= T::X_TAYLOR && T::X_TAYLOR < T::X_GAUSS_MAX);
        assert!(T::Y_GAUSS < T::Y_STRIP);
    }

    #[test]
    fn bands_are_well_formed_in_both_tiers() {
        bands_are_well_formed::<Fast>();
        bands_are_well_formed::<Accurate>();
    }

    /// Each edge of the composite belongs to the region its table gives it: the point below the
    /// edge and the point at it.
    fn regions_change_at_the_edges<T: Composite>() {
        use Region::*;
        let bands = T::BANDS;
        // The band at |z| = r, for r ≥ the innermost edge.
        let band_at = |r: f64| bands.iter().find(|b| r >= b.0).unwrap().1;
        let (taylor, gauss) = (T::X_TAYLOR, T::X_GAUSS_MAX);
        let (strip, y_gauss) = (T::Y_STRIP, T::Y_GAUSS);
        let mut edges = vec![
            // The x thresholds of the strip.
            ((down(taylor), 0.0), Strip, (taylor, 0.0), Gauss),
            ((down(gauss), 0.0), Gauss, (gauss, 0.0), band_at(gauss)),
            // The y threshold of the Gauss continued fraction.
            (
                (taylor, down(y_gauss)),
                Gauss,
                (taylor, y_gauss),
                band_at(taylor),
            ),
            ((20.0, down(y_gauss)), Gauss, (20.0, y_gauss), band_at(20.0)),
            ((2.0, down(y_gauss)), Strip, (2.0, y_gauss), Strip),
            // The strip's top: at the edge, then above it.
            ((2.0, strip), Strip, (2.0, up(strip)), Core),
            (
                (taylor, strip),
                band_at(taylor),
                (taylor, up(strip)),
                band_at(taylor),
            ),
            // The |z| from which `hypot` is used, on both axes.
            (
                (0.0, down(T::R_HUGE)),
                bands[0].1,
                (0.0, T::R_HUGE),
                Lorentzian,
            ),
            (
                (down(T::R_HUGE), 0.0),
                bands[0].1,
                (T::R_HUGE, 0.0),
                Lorentzian,
            ),
        ];
        // The |z| circles, off the strip (on the imaginary axis), and on the real axis beyond
        // the Gauss region.
        for n in 0..4 {
            let below = if n < 3 { bands[n + 1].1 } else { Core };
            let r = bands[n].0;
            edges.push(((0.0, down(r)), below, (0.0, r), bands[n].1));
            if r > gauss {
                edges.push(((down(r), 0.0), below, (r, 0.0), bands[n].1));
            }
        }
        for ((x0, y0), want0, (x1, y1), want1) in edges {
            assert_eq!(region::<T>(x0, y0), want0, "({x0}, {y0})");
            assert_eq!(region::<T>(x1, y1), want1, "({x1}, {y1})");
        }
    }

    #[test]
    fn regions_change_at_the_edges_in_both_tiers() {
        regions_change_at_the_edges::<Fast>();
        regions_change_at_the_edges::<Accurate>();
    }

    /// The Lorentzian does not overflow: w and w′ stay finite up to |z| = f64::MAX, and so does
    /// the outermost band's form just below R_HUGE, where it still equals the Lorentzian.
    fn finite_for_huge_z<T: Composite>() {
        let below = down(T::R_HUGE);
        for (x, y) in [
            (1e200, 0.0),
            (1e155, 1e155),
            (0.0, 1e160),
            (f64::MAX, 0.0),
            (below, 0.0),
            (0.0, below),
            (below * 0.6, below * 0.8),
        ] {
            let (w, dw) = w::<T, true>(Complex64::new(x, y));
            assert!(
                w.re.is_finite() && w.im.is_finite() && dw.re.is_finite() && dw.im.is_finite(),
                "({x}, {y}): w = {w}, w′ = {dw}"
            );
            let (wl, dwl) = lorentzian::<true>(x, y, x.hypot(y));
            assert!(
                (w.re - wl.re).abs() <= 1e-15 * wl.re,
                "({x}, {y}): {w} vs {wl}"
            );
            assert!(
                (dw - dwl).norm() <= 1e-15 * dwl.norm(),
                "({x}, {y}): {dw} vs {dwl}"
            );
        }
    }

    #[test]
    fn both_tiers_are_finite_for_huge_z() {
        finite_for_huge_z::<Fast>();
        finite_for_huge_z::<Accurate>();
    }

    /// The kernel in the continued-fraction regions equals the complex continued fraction of the
    /// region's depth (`laplace_cf`) to rounding, on both sides of each band edge.
    fn cf_regions_match_the_continued_fraction<T: Composite>() {
        let mut points = vec![
            (60.0, 1e-3),
            (200.0, 37.0),
            (1e5, 1e4),
            (3e3, 2e3),
            (30.0, 0.0),
        ];
        for (r, _) in T::BANDS {
            for t in [0.0, 1e-3, 0.3, 0.8, 1.2, std::f64::consts::FRAC_PI_2] {
                for r in [r * (1.0 - 1e-12), r * (1.0 + 1e-12), 1.3 * r] {
                    points.push((r * f64::cos(t), r * f64::sin(t)));
                }
            }
        }
        // The strip from Y_GAUSS up.
        for y in [T::Y_GAUSS, 1e-6, 1e-3, T::Y_STRIP] {
            points.extend([T::X_TAYLOR, 14.9, 15.0, 22.9, 23.0, 26.9].map(|x| (x, y)));
        }
        let mut seen = Vec::new();
        for (x, y) in points {
            let z = Complex64::new(x, y);
            let region = region::<T>(x, y);
            let Some(depth) = depth(region) else {
                continue;
            };
            seen.push(region);
            let (w, dw) = w::<T, true>(z);
            let (wc, dwc) = laplace_cf::<true>(z, depth);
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
        for (_, band) in T::BANDS {
            assert!(seen.contains(&band), "{band:?} not reached");
        }
    }

    #[test]
    fn cf_regions_match_the_continued_fraction_in_both_tiers() {
        cf_regions_match_the_continued_fraction::<Fast>();
        cf_regions_match_the_continued_fraction::<Accurate>();
    }
}
