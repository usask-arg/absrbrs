//! The profile layer (spec §6.4): one line's contribution over the grid points of its window,
//! from its shape quantities q = (A, ν₀′, σ_D, y). The reduced offset is formed from ν − ν₀
//! and Δ = ν₀′ − ν₀, not as (ν − ν₀′)/σ_D: x = ((ν − ν₀) − Δ)/σ_D on the Accurate tier
//! ([`LineProfile::x`]), fma(ν − ν₀, 1/σ_D, −Δ/σ_D) on the Fast tier
//! ([`LineProfile::x_fast`]). The loops are generic over the tier's composite
//! (`faddeeva::composite::Composite`).
//!
//! In the rational regions (the tier's bands of the continued fraction: the line wings), the line's
//! constants are folded into the rational forms of `faddeeva::rational`, so that each
//! grid point costs a short chain of multiply-adds on the form's parts: σ gets
//! fma(A C y·A(X), 1/B(X), σ) ([`LineProfile::add_value_at`]), not σ + A × K, and the
//! derivatives get the chains of [`Coefficients`]. Each path (values, state Jacobian, line
//! block) computes each point with the same function, so σ and the state rows agree bitwise
//! across the paths; `add_value`, `add_derivative` and `derivative_term` compute one point
//! at a time, for the tests. The terms are therefore not bitwise
//! A × `faddeeva::kernel_value` there; the kernel's accuracy bounds hold for them all the same.

mod mixing;
mod pedestal;
mod series;

use std::hint::black_box;
use std::marker::PhantomData;
use std::ops::Range;

use crate::cpu::{Cpu, cpu_fn};
#[cfg(test)]
use crate::faddeeva;
use crate::faddeeva::accurate::Accurate;
use crate::faddeeva::composite::{
    self, Composite, LANES, Region, form_values, form_w, with_form, with_rational,
};
use crate::faddeeva::fast::Fast;
use crate::faddeeva::rational::{Parts, Rational, scales};
use crate::faddeeva::{FRAC_1_SQRT_PI, Kernel, Tier};
use crate::state::LineShape;
pub(crate) use mixing::{
    MixedCoefficients, MixedProfile, Taper, add_mixed_values, add_mixed_values_and_derivatives,
    mixed_adjoint_sums,
};
pub(crate) use pedestal::{Pedestal, subtract, sum};
pub(crate) use series::{
    CONSTANT, Origin, Series, add_mixed_wing, add_wing, mixed_wing_adjoint_sums, wing_adjoint_sums,
};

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
    /// What is known of the points at which the profile is evaluated.
    points: Points,
    /// The factors of the pedestal, if they are known ([`LineProfile::with_pedestal`]).
    pedestal: Option<[f64; 3]>,
}

/// The points at which a profile is evaluated.
#[derive(Clone, Copy, Debug)]
enum Points {
    /// A window of a grid, in order.
    Window,
    /// Some hundreds of points about the centre, in order ([`LineProfile::near`]).
    Near,
    /// Any points in the line's wings, the nearest at this |x| ([`LineProfile::in_wings`]).
    Wings(f64),
}

/// The largest |x| of the wings that one form of the continued fraction covers: beyond it the
/// squares of the denominators of depth 9, of degree 40 in x, come near the end of the range of
/// f64.
const X_ONE_FORM: f64 = 1e7;

impl LineProfile {
    /// The profile of a line at ν₀ = `nu0` with shift `shift` and shape `q`.
    pub(crate) fn new(nu0: f64, shift: f64, q: &LineShape<f64>) -> LineProfile {
        LineProfile {
            nu0,
            shift,
            inv_width: 1.0 / q.doppler_width,
            amplitude: q.amplitude,
            y: q.y,
            points: Points::Window,
            pedestal: None,
        }
    }

    /// The profile for points that are all in the line's wings, where the Gaussian part of w does
    /// not count, between the distances `nearest` and `farthest` (cm⁻¹) from the shifted centre.
    /// One form of the continued fraction then serves them all, that of the nearest point: the
    /// deeper forms are as good farther out. The loops are spared the search for the regions, and
    /// the points need not be in order.
    pub(crate) fn in_wings(&self, nearest: f64, farthest: f64) -> LineProfile {
        let points = if farthest * self.inv_width < X_ONE_FORM {
            Points::Wings(nearest * self.inv_width)
        } else {
            Points::Window
        };
        LineProfile { points, ..*self }
    }

    /// The profile for the few points nearest to the centre. If the tier has a form that is good
    /// everywhere, all of them are evaluated with it, which costs less than the search for the
    /// regions.
    pub(crate) fn near(&self) -> LineProfile {
        LineProfile {
            points: Points::Near,
            ..*self
        }
    }

    /// Whether the line is so wide that its profile is that of its wings everywhere: without a
    /// core.
    pub(crate) fn is_smooth(&self, tier: Tier) -> bool {
        fn on<T: Composite>(y: f64) -> bool {
            composite::has_band::<T>(composite::band::<T>(0.0, y))
        }
        match tier {
            Tier::Fast => on::<Fast>(self.y),
            Tier::Accurate => on::<Accurate>(self.y),
        }
    }

    /// The profile with its amplitude times `factor`.
    pub(crate) fn scaled(&self, factor: f64) -> LineProfile {
        LineProfile {
            amplitude: self.amplitude * factor,
            ..*self
        }
    }

    /// x = ((ν − ν₀) − shift)/σ_D at the grid point `nu`: the x of the Accurate tier
    /// (non-decreasing in ν, as the region ranges need). Every path of a tier computes x with one
    /// function ([`x_on`](Self::x_on)), so the values and the Jacobians see the same x.
    #[inline]
    pub(crate) fn x(&self, nu: f64) -> f64 {
        ((nu - self.nu0) - self.shift) * self.inv_width
    }

    /// x at `nu` as one multiply-add, fma(ν − ν₀, 1/σ_D, −shift/σ_D): the x of the Fast tier
    /// (ν − ν₀ is exact when ν and ν₀ are within a factor of two, as in every window of a line
    /// with ν₀ ≥ 2W, and correctly rounded otherwise; the compiler hoists −shift/σ_D out of the
    /// loops). Non-decreasing in ν, as the region ranges need.
    #[inline(always)]
    pub(crate) fn x_fast<C: Cpu>(&self, nu: f64) -> f64 {
        C::fma(
            nu - self.nu0,
            self.inv_width,
            -(self.shift * self.inv_width),
        )
    }

    /// x at `nu` on `tier`, for the tests.
    #[cfg(test)]
    pub(crate) fn x_of(&self, nu: f64, tier: Tier) -> f64 {
        match tier {
            Tier::Fast => fast_x(self, nu),
            Tier::Accurate => self.x(nu),
        }
    }

    /// x at `nu` on the tier of `T`: [`x_fast`](Self::x_fast) or [`x`](Self::x).
    #[inline(always)]
    pub(crate) fn x_on<T: Composite>(&self, nu: f64) -> f64 {
        match T::TIER {
            Tier::Fast => self.x_fast::<T::Cpu>(nu),
            Tier::Accurate => self.x(nu),
        }
    }

    /// x at each point of `grid` (at most [`LANES`]), and the last one again after them.
    #[inline(always)]
    fn lanes<T: Composite>(&self, grid: &[f64]) -> [f64; LANES] {
        let mut x = [0.0; LANES];
        if let Ok(grid) = <&[f64; LANES]>::try_from(grid) {
            for i in 0..LANES {
                x[i] = self.x_on::<T>(grid[i]);
            }
            return x;
        }
        if let Some(last) = grid.last() {
            x = [self.x_on::<T>(*last); LANES];
        }
        for (x, nu) in x.iter_mut().zip(grid) {
            *x = self.x_on::<T>(*nu);
        }
        x
    }
}

cpu_fn! {
    /// [`LineProfile::x_fast`], for the tests.
    #[cfg(test)]
    fn fast_x<C>(p: &LineProfile, nu: f64) -> f64 {
        p.x_fast::<C>(nu)
    }
}

/// The one region of all of `grid` (a line's window, in order) in `T`'s composite, where the points
/// are known to be in the line's wings ([`LineProfile::in_wings`]) or near its centre
/// ([`LineProfile::near`]).
#[inline(always)]
fn one_region<T: Composite>(grid: &[f64], p: &LineProfile, y: f64) -> Option<Region> {
    match (p.points, grid) {
        (Points::Wings(x), _) => {
            Some(composite::band::<T>(x, y)).filter(|band| composite::has_band::<T>(*band))
        }
        (Points::Near, [first, .., last]) => {
            let farthest = p.x_on::<T>(*last).max(-p.x_on::<T>(*first));
            composite::one_form::<T>(farthest, y)
        }
        _ => None,
    }
}

/// The ranges of `grid` (a line's window, in order) over which the region of `T`'s composite does
/// not change, in grid order: one range ([`one_region`]), or those of [`region_ranges`].
#[inline(always)]
fn ranges<T: Composite>(grid: &[f64], p: &LineProfile, y: f64) -> Ranges {
    match one_region::<T>(grid, p, y) {
        Some(region) => {
            let mut ranges = Ranges::new();
            ranges.push(region, grid.len());
            ranges
        }
        None => region_ranges_on::<T>(grid, p, y),
    }
}

/// The region ranges of a window: at most 6 on each side of the line centre (one per region the
/// side crosses; `composite::x_edges` has at most 5 edges).
struct Ranges {
    regions: [Region; 12],
    /// Where each range ends: the next one starts there.
    ends: [usize; 12],
    len: usize,
}

impl Ranges {
    #[inline(always)]
    fn new() -> Ranges {
        Ranges {
            regions: [Region::Core; 12],
            ends: [0; 12],
            len: 0,
        }
    }

    /// Adds the range from the end of the last one to `end`.
    #[inline(always)]
    fn push(&mut self, region: Region, end: usize) {
        self.regions[self.len] = region;
        self.ends[self.len] = end;
        self.len += 1;
    }

    /// The range `i` < `len` for a line at y: its region, its points, and y. The y is one that the
    /// compiler does not know to be the same for each range. It would compute what every form needs
    /// of it before a loop over the ranges, and most windows have few regions.
    #[inline(always)]
    fn get(&self, i: usize, y: f64) -> (Region, Range<usize>, f64) {
        let start = if i > 0 { self.ends[i - 1] } else { 0 };
        (self.regions[i], start..self.ends[i], black_box(y))
    }
}

cpu_fn! {
    /// [`region_ranges`], out of line, so that the profile loops around its one call site are
    /// compiled on their own.
    fn region_ranges_on<C>[T: Composite][T](grid: &[f64], p: &LineProfile, y: f64) -> Ranges {
        region_ranges::<T::With<C>>(grid, p, y)
    }
}

/// The region ranges of `grid` (a line's window, in order) for the line `p` at y. The region
/// depends on |x| for the line's y only, and |x| falls, then rises, along the window, so each
/// region is one range on each side of the centre. Each range's end is found from a guess, the
/// grid index of the next region edge in |x| (`composite::x_edges`) on the window's mean spacing,
/// by galloping from it ([`first_not`]) with the kernel's own classification of each point: the
/// ranges are therefore exactly those of a binary search with that classification, whatever the
/// guess (on a uniform grid the guess is usually exact, and costs two classifications).
///
/// This relies on the classification being monotone in |x| at fixed y, and it is:
/// `composite::region` compares x·x + y·y with each band edge, and IEEE multiplication and addition
/// are monotone, so each edge is crossed once; and x = `LineProfile::x_on(ν)` is non-decreasing in
/// ν (IEEE subtraction is monotone, and so are a multiplication and a multiply-add by a positive
/// 1/σ_D, fused or not). `tests::thresholds_are_monotone_and_ranges_bitwise_exact` checks it at
/// every edge, and `tests::galloping_ranges_equal_the_binary_search` checks the ranges against a
/// binary search.
#[inline(always)]
fn region_ranges<T: Composite>(grid: &[f64], p: &LineProfile, y: f64) -> Ranges {
    let mut ranges = Ranges::new();
    let n = grid.len();
    if n == 0 {
        return ranges;
    }
    let region_at = |i: usize| {
        let x = p.x_on::<T>(grid[i]);
        composite::region::<T>(if x < 0.0 { -x } else { x }, y)
    };
    let (edges, n_edges) = composite::x_edges::<T>(y);
    let edges = &edges[..n_edges];
    // The index guess of the first grid point at or above ν, on the window's mean spacing.
    let (first, spacing) = (
        grid[0],
        if n > 1 {
            (grid[n - 1] - grid[0]) / (n - 1) as f64
        } else {
            1.0
        },
    );
    let guess = |nu: f64| {
        let i = ((nu - first) / spacing).ceil();
        if i > 0.0 { (i as usize).min(n) } else { 0 }
    };
    let width = 1.0 / p.inv_width;
    let centre_nu = p.nu0 + p.shift;
    let left = |i: usize| p.x_on::<T>(grid[i]) < 0.0;
    let centre = if left(0) {
        first_not(0, n, guess(centre_nu), left)
    } else {
        0
    };
    // Below the centre, |x| falls: a range ends where |x| drops below the largest edge ≤ |xᵢ|.
    let mut i = 0;
    while i < centre {
        let region = region_at(i);
        let x = -p.x_on::<T>(grid[i]);
        let end = match edges.iter().rev().find(|&&e| e <= x) {
            Some(&e) => first_not(i, centre, guess(centre_nu - e * width), |j| {
                region_at(j) == region
            }),
            None => centre,
        };
        ranges.push(region, end);
        i = end;
    }
    // From the centre on, |x| rises: a range ends where |x| reaches the smallest edge > |xᵢ|.
    while i < n {
        let region = region_at(i);
        let x = p.x_on::<T>(grid[i]);
        let end = match edges.iter().find(|&&e| e > x) {
            Some(&e) => first_not(i, n, guess(centre_nu + e * width), |j| {
                region_at(j) == region
            }),
            None => n,
        };
        ranges.push(region, end);
        i = end;
    }
    ranges
}

/// The first index j in lo..hi with `holds(j)` false, or `hi`, given that `holds(lo)` is true and
/// that `holds` is true then false over lo..hi: by galloping from the guess `g` (steps 1, 2,
/// 4, … forward or backward, to bracket the change), then a binary search of the bracket.
#[inline(always)]
fn first_not(lo: usize, hi: usize, g: usize, holds: impl Fn(usize) -> bool) -> usize {
    if lo >= hi {
        return hi;
    }
    let g = g.clamp(lo + 1, hi);
    // `t` holds, `f` does not (or is hi): the change is in t + 1..=f.
    let (mut t, mut f) = (lo, hi);
    if g < hi && holds(g) {
        t = g;
        let mut step = 1;
        while t + step < hi {
            if holds(t + step) {
                t += step;
                step *= 2;
            } else {
                f = t + step;
                break;
            }
        }
    } else {
        f = g;
        let mut step = 1;
        while step < f - lo {
            if holds(f - step) {
                t = f - step;
                break;
            }
            f -= step;
            step *= 2;
        }
    }
    // Binary search of t + 1..f (`holds` is true at t and false at f, or f = hi).
    let (mut a, mut b) = (t + 1, f);
    while a < b {
        let m = a + (b - a) / 2;
        if holds(m) {
            a = m + 1;
        } else {
            b = m;
        }
    }
    a
}

/// The kernel at one grid point of a line's window, in the form that the profile loops use there:
/// the parts of the rational form in the rational regions, the triplet (K, K_x, K_y) elsewhere.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Point {
    /// The triplet, bitwise `faddeeva::kernel(x, y, tier)`.
    Triplet(Kernel),
    /// The parts of the region's rational form at x.
    Rational(Parts),
}

impl LineProfile {
    /// A C y: the line's factor of A(X)/B(X) in σ's term in the rational regions.
    #[inline(always)]
    fn factor(&self) -> f64 {
        self.amplitude * scales(self.y + 0.0).0
    }

    /// `acc` plus this line's term of σ where the kernel value is `k`: acc + A·k. Every path
    /// adds σ's terms outside the rational regions with this function.
    #[inline(always)]
    fn add_k(&self, k: f64, acc: f64) -> f64 {
        acc + self.amplitude * k
    }

    /// `acc` plus this line's term of σ at a point: acc + A·K ([`add_k`](Self::add_k)), or in
    /// the rational regions fma((A C y)·A(X), 1/B(X), acc), with the line's factor A C y
    /// ([`factor`](Self::factor)) folded into A's coefficients once per range
    /// (`Rational::with_factor`) and the addition fused with the last multiplication. Every
    /// path builds the point's parts from the form with that factor, so σ agrees bitwise.
    #[inline(always)]
    fn add_value_at<C: Cpu>(&self, point: &Point, acc: f64) -> f64 {
        match point {
            Point::Triplet(k) => self.add_k(k.k, acc),
            Point::Rational(parts) => C::fma(parts.sa, parts.inv, acc),
        }
    }
}

/// The point of `p`'s window at x on `tier`, classified one point at a time: bitwise what the
/// range loops compute there.
#[cfg(test)]
fn point(p: &LineProfile, x: f64, tier: Tier) -> Point {
    match tier {
        Tier::Fast => point_on::<Fast>(p, x),
        Tier::Accurate => point_on::<Accurate>(p, x),
    }
}

/// `acc` plus this line's term of σ at the grid point `nu`, one point at a time: what every
/// path computes there ([`LineProfile::add_value_at`]). The tests' reference.
#[cfg(test)]
pub(crate) fn add_value(p: &LineProfile, nu: f64, tier: Tier, acc: f64) -> f64 {
    point_value(p, &point(p, p.x_of(nu, tier), tier), acc)
}

/// `acc` plus this line's term of the state derivative with coefficients `c` at the grid point
/// `nu`, one point at a time ([`Coefficients::add_term_at`]). The tests' reference.
#[cfg(test)]
pub(crate) fn add_derivative(
    p: &LineProfile,
    c: &Coefficients,
    nu: f64,
    tier: Tier,
    acc: f64,
) -> f64 {
    let x = p.x_of(nu, tier);
    point_derivative(c, x, &point(p, x, tier), acc)
}

/// This line's term of a line parameter's derivative with coefficients `c` at the grid point
/// `nu`, one point at a time ([`Coefficients::term_at`]). The tests' reference.
#[cfg(test)]
pub(crate) fn derivative_term(p: &LineProfile, c: &Coefficients, nu: f64, tier: Tier) -> f64 {
    let x = p.x_of(nu, tier);
    point_term(c, x, &point(p, x, tier))
}

cpu_fn! {
    #[cfg(test)]
    fn point_on<C>[T: Composite][T](p: &LineProfile, x: f64) -> Point {
        let y = p.y + 0.0;
        let region = composite::region::<T>(if x < 0.0 { -x } else { x }, y);
        with_rational!(
            T::With<C>,
            region,
            y,
            |r| Point::Rational(r.with_factor(p.factor()).parts::<C>(x)),
            Point::Triplet(faddeeva::kernel(x, p.y, T::TIER))
        )
    }
}

cpu_fn! {
    #[cfg(test)]
    fn point_value<C>(p: &LineProfile, point: &Point, acc: f64) -> f64 {
        p.add_value_at::<C>(point, acc)
    }
}

cpu_fn! {
    #[cfg(test)]
    fn point_derivative<C>(c: &Coefficients, x: f64, point: &Point, acc: f64) -> f64 {
        c.add_term_at::<C>(x, point, acc)
    }
}

cpu_fn! {
    #[cfg(test)]
    fn point_term<C>(c: &Coefficients, x: f64, point: &Point) -> f64 {
        c.term_at::<C>(x, point)
    }
}

/// Adds A·K(xᵢ, y) to `out[i]` for each grid point `grid[i]` (the two slices have the same
/// length: the line's window within a tile), in one loop per region range ([`Ranges`]). σ is
/// bitwise that of [`add_values_and_derivatives`], by construction: in the rational regions
/// each point is [`LineProfile::add_value_at`] (the loop still vectorises, its per-line factor
/// hoisted), elsewhere `LineProfile::add_k` with the value-only kernel, which is bitwise the
/// triplet's K.
pub(crate) fn add_values(grid: &[f64], p: &LineProfile, tier: Tier, out: &mut [f64]) {
    match tier {
        Tier::Fast => add_values_on::<Fast>(grid, p, out),
        Tier::Accurate => add_values_on::<Accurate>(grid, p, out),
    }
}

cpu_fn! {
    /// [`add_values`] on the tier of `T`.
    fn add_values_on<C>[T: Composite][T](grid: &[f64], p: &LineProfile, out: &mut [f64]) {
        let y = p.y + 0.0;
        if let Some(region) = one_region::<T::With<C>>(grid, p, y) {
            add_values_in_region::<T>(region, y, grid, p, out);
            return;
        }
        let ranges = region_ranges_on::<T>(grid, p, y);
        for i in 0..ranges.len {
            let (region, range, y) = ranges.get(i, y);
            add_values_in_region::<T>(region, y, &grid[range.clone()], p, &mut out[range]);
        }
    }
}

cpu_fn! {
    /// [`add_values`] on the tier of `T`, for points that are all in `region` at y. A function by
    /// itself, and so are those of the other tier and of the search for the regions: the loops are
    /// slower when compiled together with either.
    fn add_values_in_region<C>[T: Composite][T](
        region: Region,
        y: f64,
        grid: &[f64],
        p: &LineProfile,
        out: &mut [f64],
    ) {
        add_values_in_region_with::<T::With<C>>(region, y, grid, p, out);
    }
}

/// [`add_values_in_region`] for the composite `T`.
#[inline(always)]
fn add_values_in_region_with<T: Composite>(
    region: Region,
    y: f64,
    grid: &[f64],
    p: &LineProfile,
    out: &mut [f64],
) {
    with_rational!(
        T,
        region,
        y,
        |r| rational_values(&r.with_factor(p.factor()), p, grid, out, PhantomData::<T>),
        with_form!(T, region, y, |form| {
            let n = grid.len();
            let mut i = 0;
            while i < n {
                // The last block starts early enough to be a whole one, if there are enough points:
                // it evaluates some of them again, which is faster than to fill up a part of one.
                let start = if n < LANES { 0 } else { i.min(n - LANES) };
                let end = n.min(start + LANES);
                let k = form_values::<_, T::Cpu>(&form, &p.lanes::<T>(&grid[start..end]));
                // `black_box` keeps K in memory. Without it LLVM unrolls both loops and has no use
                // for the array, and on aarch64 it then computes the eight K one by one. The copy
                // is one that the compiler knows `out` not to overlap.
                let k = *black_box(&k);
                match <&mut [f64; LANES]>::try_from(&mut out[i..end]) {
                    Ok(out) => {
                        for i in 0..LANES {
                            out[i] = p.add_k(k[i], out[i]);
                        }
                    }
                    Err(_) => {
                        for (o, k) in out[i..end].iter_mut().zip(&k[i - start..]) {
                            *o = p.add_k(*k, *o);
                        }
                    }
                }
                i = end;
            }
        })
    );
}

/// The coefficients of one line's derivative with respect to one direction θ (spec §6.4; the
/// pedestal term is [`Pedestal`]'s): ∂σ/∂θ = a·K + (b + c·x)·K_x + d·K_y, with a = ∂A/∂θ,
/// b = −A (∂ν₀′/∂θ)/σ_D, c = −A (∂σ_D/∂θ)/σ_D and d = A ∂y/∂θ; and the same folded into the
/// factors of the rational forms at the line's y (`rational::scales`): a·C y, b·2C y, c·2C y
/// and d·C. `lean` marks a = c = 0 exactly (the pressure and VMR directions, where neither A
/// nor σ_D depends on θ): the rational regions' chain then has two multiply-adds, not four.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Coefficients {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    folded: [f64; 4],
    lean: bool,
}

impl Coefficients {
    /// The coefficients for q and its derivative `dq` with respect to θ.
    pub(crate) fn new(q: &LineShape<f64>, dq: &LineShape<f64>) -> Coefficients {
        Coefficients::from_parts(q.amplitude, 1.0 / q.doppler_width, q.y, dq)
    }

    /// [`new`](Self::new) with the A, 1/σ_D and y of the line's profile `p` (made from the same
    /// q, so bitwise the same coefficients), without recomputing 1/σ_D for each θ.
    pub(crate) fn for_profile(p: &LineProfile, dq: &LineShape<f64>) -> Coefficients {
        Coefficients::from_parts(p.amplitude, p.inv_width, p.y, dq)
    }

    fn from_parts(amplitude: f64, inv_width: f64, y: f64, dq: &LineShape<f64>) -> Coefficients {
        Coefficients::with(
            dq.amplitude,
            -amplitude * dq.centre * inv_width,
            -amplitude * dq.doppler_width * inv_width,
            amplitude * dq.y,
            y,
        )
    }

    /// The coefficients of the line `p` with its amplitude times r ([`LineProfile::scaled`]), from
    /// these of `p` itself: `r` is [r, ∂r/∂θ].
    pub(crate) fn scaled(&self, p: &LineProfile, [r, dr]: [f64; 2]) -> Coefficients {
        let a = r * self.a + p.amplitude * dr;
        Coefficients::with(a, r * self.b, r * self.c, r * self.d, p.y)
    }

    /// The coefficients a, b, c and d of a line whose y is `y`.
    fn with(a: f64, b: f64, c: f64, d: f64, y: f64) -> Coefficients {
        let (cy, c2y) = scales(y + 0.0);
        Coefficients {
            a,
            b,
            c,
            d,
            folded: [a * cy, b * c2y, c * c2y, d * FRAC_1_SQRT_PI],
            lean: a == 0.0 && c == 0.0,
        }
    }

    /// The line's ∂σ/∂θ at x with the triplet `k`: a·K + (b + c·x)·K_x + d·K_y.
    #[inline]
    pub(crate) fn term(&self, x: f64, k: Kernel) -> f64 {
        self.a * k.k + (self.b + self.c * x) * k.k_x + self.d * k.k_y
    }

    /// `acc` plus the line's ∂σ/∂θ at x at the point `point`: acc + [`term`](Self::term), or in
    /// the rational regions, with the folded coefficients and the parts of the rational form,
    /// (a C y)·(A/B) + (c 2C y)·(x² Nₓ/B²) + (b 2C y)·(x Nₓ/B²) + (d C)·(N_y/B²) + acc as a chain
    /// of fused multiply-adds that starts from acc; for a `lean` direction (a = c = 0) the chain
    /// has its last two links only. A row's chain depends on its own coefficients only, so it
    /// does not depend on the other directions of the call. The state rows (every path) use
    /// this.
    #[inline(always)]
    pub(crate) fn add_term_at<C: Cpu>(&self, x: f64, point: &Point, acc: f64) -> f64 {
        match point {
            Point::Triplet(k) => acc + self.term(x, *k),
            Point::Rational(p) => {
                let [fa, fb, fc, fd] = self.folded;
                let tail = C::fma(fb, p.xn, C::fma(fd, p.ny, acc));
                if self.lean {
                    tail
                } else {
                    C::fma(fa, p.k, C::fma(fc, p.xxn, tail))
                }
            }
        }
    }

    /// The line's ∂σ/∂θ at x at the point `point`: [`term`](Self::term), or in the rational
    /// regions the chain of [`add_term_at`](Self::add_term_at) (all four links) without acc.
    /// The line parameters (every path) add this term to their sums, so that the sum over the
    /// lines of an offset is the sum of the single lines' terms.
    #[inline(always)]
    pub(crate) fn term_at<C: Cpu>(&self, x: f64, point: &Point) -> f64 {
        match point {
            Point::Triplet(k) => self.term(x, *k),
            Point::Rational(p) => {
                let [fa, fb, fc, fd] = self.folded;
                let tail = C::fma(fb, p.xn, fd * p.ny);
                C::fma(fa, p.k, C::fma(fc, p.xxn, tail))
            }
        }
    }

    /// The size of [`term`](Self::term)'s terms, |a·K| + |(b + c·x)·K_x| + |d·K_y|: the scale of
    /// its rounding errors, for the tests.
    #[cfg(test)]
    pub(crate) fn magnitude(&self, x: f64, k: Kernel) -> f64 {
        (self.a * k.k).abs() + ((self.b + self.c * x) * k.k_x).abs() + (self.d * k.k_y).abs()
    }

    /// The line's gᵀ ∂σ/∂θ from its adjoint sums G ([`adjoint_sums`]): a·G₀ + b·G₁ + c·G₂ +
    /// d·G₃.
    pub(crate) fn dot(&self, g: &[f64; 4]) -> f64 {
        self.a * g[0] + self.b * g[1] + self.c * g[2] + self.d * g[3]
    }
}

/// The adjoint sums of one line over the grid points `grid` of its window with the weights `g`
/// (spec §6.4; `g` has the length of `grid`): G₀ = Σ gᵢ K, G₁ = Σ gᵢ K_x, G₂ = Σ gᵢ xᵢ K_x and
/// G₃ = Σ gᵢ K_y. Each region range is summed in grid order and the ranges' sums are added in
/// grid order: outside the rational regions with the triplets, inside them with the parts of
/// the rational form, the factors C y, 2C y (`rational::scales`) and C taken out of the range's
/// sums (Σ gᵢ Aᵢ/Bᵢ, Σ gᵢ xᵢ Nₓ/B², Σ gᵢ xᵢ² Nₓ/B² and Σ gᵢ N_y/B², then multiplied by C y,
/// 2C y, 2C y and C; [`rational_adjoint`]). The sums depend on the window's grid points and
/// weights only (not on the tiles).
pub(crate) fn adjoint_sums(grid: &[f64], g: &[f64], p: &LineProfile, tier: Tier) -> [f64; 4] {
    match tier {
        Tier::Fast => adjoint_sums_on::<Fast>(grid, g, p),
        Tier::Accurate => adjoint_sums_on::<Accurate>(grid, g, p),
    }
}

cpu_fn! {
    /// [`adjoint_sums`] on the tier of `T`; a function of its own, as for [`add_values_on`].
    fn adjoint_sums_on<C>[T: Composite][T](
        grid: &[f64],
        g: &[f64],
        p: &LineProfile,
    ) -> [f64; 4] {
        adjoint_sums_with::<T::With<C>>(grid, g, p)
    }
}

/// [`adjoint_sums`] for the composite `T`.
#[inline(always)]
fn adjoint_sums_with<T: Composite>(grid: &[f64], g: &[f64], p: &LineProfile) -> [f64; 4] {
    let mut sums = [0.0; 4];
    let y = p.y + 0.0;
    let (cy, c2y) = scales(y);
    let mut terms: AdjointTerms = [[0.0; BLOCK]; 4];
    let ranges = ranges::<T>(grid, p, y);
    for i in 0..ranges.len {
        let (region, range, y) = ranges.get(i, y);
        let (grid, g) = (&grid[range.clone()], &g[range]);
        with_rational!(
            T,
            region,
            y,
            |r| {
                let s = rational_adjoint(&r, p, grid, g, &mut terms, PhantomData::<T>);
                let factors = [cy, c2y, c2y, FRAC_1_SQRT_PI];
                for j in 0..4 {
                    sums[j] = T::Cpu::fma(factors[j], s[j], sums[j]);
                }
            },
            with_form!(T, region, y, |form| {
                for (grid, g) in grid.chunks(LANES).zip(g.chunks(LANES)) {
                    let lanes = form_w::<_, T::Cpu, true>(&form, &p.lanes::<T>(grid));
                    for (i, g) in g.iter().enumerate() {
                        add_triplet(&mut sums, *g, lanes.x[i], lanes.triplet(i));
                    }
                }
            })
        );
    }
    sums
}

/// Adds the terms of one point with the weight `gi` and the triplet `k` to the adjoint sums.
#[inline(always)]
fn add_triplet(sums: &mut [f64; 4], gi: f64, x: f64, k: Kernel) {
    sums[0] += gi * k.k;
    sums[1] += gi * k.k_x;
    sums[2] += gi * x * k.k_x;
    sums[3] += gi * k.k_y;
}

/// One line's terms of the line parameters, which [`add_values_and_derivatives`] adds beside σ
/// and the state rows; `()` for none.
pub(crate) trait LineTerms {
    /// The number of state rows from which the rational regions run in blocks
    /// ([`rational_derivatives_in_blocks`], [`add_block`](Self::add_block)) and not in one loop
    /// over the points ([`rational_derivatives`], [`add_at`](Self::add_at)). Where the one loop
    /// vectorises, it is the faster of the two (up to 37 % less time on x86-64 with FMA); it does
    /// not when it writes too many slices, or loops over the terms at each point. The blocks'
    /// loops do either way.
    const BLOCKS_FROM: usize;

    /// The terms at the window's points `range` alone, from its first point on. A loop over the
    /// range gets it by value: behind a reference, the compiler may not know that the loop's
    /// writes leave the slices' places alone, and the loop does not vectorise.
    fn part(&mut self, range: &Range<usize>) -> impl LineTerms;

    /// Adds the terms at the window's point `i`, at x.
    fn add_at<C: Cpu>(&mut self, i: usize, x: f64, point: &Point);

    /// Adds the terms at the points of `block`, the window's points from `start` on: bitwise
    /// [`add_at`](Self::add_at) at each.
    fn add_block<C: Cpu>(&mut self, start: usize, block: &Block);
}

impl LineTerms for () {
    const BLOCKS_FROM: usize = usize::MAX;

    #[inline(always)]
    fn part(&mut self, _: &Range<usize>) -> impl LineTerms {}

    #[inline(always)]
    fn add_at<C: Cpu>(&mut self, _: usize, _: f64, _: &Point) {}

    fn add_block<C: Cpu>(&mut self, _: usize, _: &Block) {}
}

/// Adds this line's σ term to `out[i]` ([`LineProfile::add_value_at`]), and its derivative
/// terms to `jac[k][i]` for each of the N directions ([`Coefficients::add_term_at`]), at each
/// grid point `grid[i]` (every slice has the length of `grid`), and the line parameters' terms
/// (`more`, or nothing). The directions are independent, so the result for one direction does
/// not depend on N or on `more`. There is one loop per region range ([`Ranges`]), or in a
/// rational range one per block and output ([`LineTerms::BLOCKS_FROM`]). Each way, each point's
/// [`Point`] is bitwise that of `point`, one point at a time.
pub(crate) fn add_values_and_derivatives<const N: usize, M: LineTerms>(
    grid: &[f64],
    p: &LineProfile,
    coefficients: &[Coefficients; N],
    tier: Tier,
    out: &mut [f64],
    jac: &mut [&mut [f64]; N],
    more: M,
) {
    match tier {
        Tier::Fast => {
            add_values_and_derivatives_on::<Fast, N, M>(grid, p, coefficients, out, jac, more)
        }
        Tier::Accurate => {
            add_values_and_derivatives_on::<Accurate, N, M>(grid, p, coefficients, out, jac, more)
        }
    }
}

cpu_fn! {
    /// [`add_values_and_derivatives`] on the tier of `T`; a function of its own, as for
    /// [`add_values_on`].
    fn add_values_and_derivatives_on<C>[T: Composite, const N: usize, M: LineTerms][T, N, M](
        grid: &[f64],
        p: &LineProfile,
        coefficients: &[Coefficients; N],
        out: &mut [f64],
        jac: &mut [&mut [f64]; N],
        more: M,
    ) {
        add_values_and_derivatives_with::<T::With<C>, N, M>(grid, p, coefficients, out, jac, more);
    }
}

/// [`add_values_and_derivatives`] for the composite `T`.
#[inline(always)]
fn add_values_and_derivatives_with<T: Composite, const N: usize, M: LineTerms>(
    grid: &[f64],
    p: &LineProfile,
    coefficients: &[Coefficients; N],
    out: &mut [f64],
    jac: &mut [&mut [f64]; N],
    mut more: M,
) {
    let y = p.y + 0.0;
    let mut block = Block::new();
    let ranges = ranges::<T>(grid, p, y);
    for i in 0..ranges.len {
        let (region, range, y) = ranges.get(i, y);
        let mut more = more.part(&range);
        // Every slice cut to the range's length n, so that the indexing below needs no check.
        let (grid, out) = (&grid[range.clone()], &mut out[range.clone()]);
        let n = grid.len();
        let out = &mut out[..n];
        let mut rows = jac.each_mut().map(|row| &mut row[range.clone()][..n]);
        with_rational!(
            T,
            region,
            y,
            |r| {
                let r = r.with_factor(p.factor());
                let rows = &mut rows;
                if N >= M::BLOCKS_FROM {
                    rational_derivatives_in_blocks(
                        &r,
                        p,
                        coefficients,
                        grid,
                        out,
                        rows,
                        more,
                        &mut block,
                        PhantomData::<T>,
                    );
                } else {
                    rational_derivatives(
                        &r,
                        p,
                        coefficients,
                        grid,
                        out,
                        rows,
                        more,
                        PhantomData::<T>,
                    );
                }
            },
            with_form!(T, region, y, |form| {
                for (b, grid) in grid.chunks(LANES).enumerate() {
                    let lanes = form_w::<_, T::Cpu, true>(&form, &p.lanes::<T>(grid));
                    let first = b * LANES;
                    let n = grid.len();
                    for (o, k) in out[first..first + n].iter_mut().zip(&lanes.w[0]) {
                        *o = p.add_k(*k, *o);
                    }
                    for (row, c) in rows.iter_mut().zip(coefficients) {
                        for (i, v) in row[first..first + n].iter_mut().enumerate() {
                            *v += c.term(lanes.x[i], lanes.triplet(i));
                        }
                    }
                    for i in 0..n {
                        let point = Point::Triplet(lanes.triplet(i));
                        more.add_at::<T::Cpu>(first + i, lanes.x[i], &point);
                    }
                }
            })
        );
    }
}

/// The loops of the rational regions (Cf0 to Cf9): the hot loops of both tiers, each a
/// function by itself. `tools/check_vectorised.py` checks that each copy of each keeps its
/// packed operations (nothing else notices when a change stops one vectorising: the results are
/// the same). They are inlined into their paths, where the check finds them by the line tables;
/// where it cannot (macOS), it builds with `--cfg absrbrs_check_vectorised`, which keeps them
/// out of line, and finds them by name. Out of line in every build they would cost 10 to 15 % on
/// some paths (the values on x86-64, the Jacobians with FMA; i9-7920X).
///
/// Their last argument is the tier, whose x they use: Rust 1.85 cannot infer the const arguments
/// of a call that names a type argument.
///
/// [`add_values`]'s loop: adds s·A/B to `out[i]` at each `grid[i]` (`r` carries the line's
/// factor s, [`Rational::with_factor`]).
#[cfg_attr(absrbrs_check_vectorised, inline(never))]
#[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
fn rational_values<
    T: Composite,
    const NA: usize,
    const NB: usize,
    const NX: usize,
    const NY: usize,
>(
    r: &Rational<NA, NB, NX, NY>,
    p: &LineProfile,
    grid: &[f64],
    out: &mut [f64],
    _: PhantomData<T>,
) {
    for (o, &nu) in out.iter_mut().zip(grid) {
        let point = Point::Rational(r.parts::<T::Cpu>(p.x_on::<T>(nu)));
        *o = p.add_value_at::<T::Cpu>(&point, *o);
    }
}

/// The points per block of [`rational_sums_in_blocks`] and of [`Block`]. On x86-64 (i9-7920X,
/// with and without FMA) 32 was the adjoint's fastest of 16 to 256, or level with it, on grids
/// of 30 to 10⁵ points; for the line parameters 16 to 64 were within about 15 %.
const BLOCK: usize = 32;

/// The four terms of the adjoint sums at each point of a block ([`rational_terms`]).
type AdjointTerms = [[f64; BLOCK]; 4];

/// [`adjoint_sums`]' sums over one range: gᵢ times k, x Nₓ/B², x² Nₓ/B² and N_y/B², each summed
/// in grid order with plain additions. In one loop on aarch64 ([`rational_sums`]), in two
/// passes elsewhere ([`rational_sums_in_blocks`], with the scratch `terms`): LLVM vectorises the
/// divisions of a loop with in-order floating-point sums on aarch64 only, and on x86-64 the one
/// loop took about twice as long. The two add the same terms in the same order, so the sums are
/// bitwise the same (`tests::adjoint_sums_in_blocks_equal_the_one_loop`).
#[inline(always)]
fn rational_adjoint<
    T: Composite,
    const NA: usize,
    const NB: usize,
    const NX: usize,
    const NY: usize,
>(
    r: &Rational<NA, NB, NX, NY>,
    p: &LineProfile,
    grid: &[f64],
    g: &[f64],
    terms: &mut AdjointTerms,
    _: PhantomData<T>,
) -> [f64; 4] {
    if cfg!(target_arch = "aarch64") {
        rational_sums(r, p, grid, g, PhantomData::<T>)
    } else {
        rational_sums_in_blocks(r, p, grid, g, terms, PhantomData::<T>)
    }
}

/// [`rational_adjoint`] in one loop. Not with fused multiply-adds: a reduction accumulated with
/// them does not vectorise on aarch64 either (phase 1d, Task 4 review: the divisions then ran
/// one at a time, and the adjoint was 13 to 15 % slower).
#[cfg_attr(absrbrs_check_vectorised, inline(never))]
#[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
fn rational_sums<
    T: Composite,
    const NA: usize,
    const NB: usize,
    const NX: usize,
    const NY: usize,
>(
    r: &Rational<NA, NB, NX, NY>,
    p: &LineProfile,
    grid: &[f64],
    g: &[f64],
    _: PhantomData<T>,
) -> [f64; 4] {
    let mut s = [0.0; 4];
    for (&gi, &nu) in g.iter().zip(grid) {
        let q = r.parts::<T::Cpu>(p.x_on::<T>(nu));
        s[0] += gi * q.k;
        s[1] += gi * q.xn;
        s[2] += gi * q.xxn;
        s[3] += gi * q.ny;
    }
    s
}

/// [`rational_adjoint`] block by block in two passes: the terms into `terms` (overwritten), then
/// their sums. The first pass carries nothing from point to point, so it vectorises.
#[inline(always)]
fn rational_sums_in_blocks<
    T: Composite,
    const NA: usize,
    const NB: usize,
    const NX: usize,
    const NY: usize,
>(
    r: &Rational<NA, NB, NX, NY>,
    p: &LineProfile,
    grid: &[f64],
    g: &[f64],
    terms: &mut AdjointTerms,
    _: PhantomData<T>,
) -> [f64; 4] {
    let mut s = [0.0; 4];
    for (grid, g) in grid.chunks(BLOCK).zip(g.chunks(BLOCK)) {
        rational_terms(r, p, grid, g, terms, PhantomData::<T>);
        let [t0, t1, t2, t3] = &*terms;
        for (((a, b), c), d) in t0.iter().zip(t1).zip(t2).zip(t3).take(grid.len()) {
            s[0] += a;
            s[1] += b;
            s[2] += c;
            s[3] += d;
        }
    }
    s
}

/// The first pass of [`rational_sums_in_blocks`]: gᵢ times k, x Nₓ/B², x² Nₓ/B² and N_y/B² at
/// each point of one block (`grid` and `g` have the same length, at most [`BLOCK`]),
/// into the first places of `terms`.
#[cfg_attr(absrbrs_check_vectorised, inline(never))]
#[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
fn rational_terms<
    T: Composite,
    const NA: usize,
    const NB: usize,
    const NX: usize,
    const NY: usize,
>(
    r: &Rational<NA, NB, NX, NY>,
    p: &LineProfile,
    grid: &[f64],
    g: &[f64],
    terms: &mut AdjointTerms,
    _: PhantomData<T>,
) {
    // Every slice cut to the length n, so that the indexing below needs no check.
    let n = grid.len().min(BLOCK);
    let (grid, g) = (&grid[..n], &g[..n]);
    let [t0, t1, t2, t3] = terms;
    for i in 0..n {
        let q = r.parts::<T::Cpu>(p.x_on::<T>(grid[i]));
        t0[i] = g[i] * q.k;
        t1[i] = g[i] * q.xn;
        t2[i] = g[i] * q.xxn;
        t3[i] = g[i] * q.ny;
    }
}

/// [`add_values_and_derivatives`]' loop: σ into `out`, each direction's term into its row of
/// `rows`, then the terms of `more` (every slice has the length of `grid`).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(absrbrs_check_vectorised, inline(never))]
#[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
fn rational_derivatives<
    T: Composite,
    const N: usize,
    const NA: usize,
    const NB: usize,
    const NX: usize,
    const NY: usize,
>(
    r: &Rational<NA, NB, NX, NY>,
    p: &LineProfile,
    coefficients: &[Coefficients; N],
    grid: &[f64],
    out: &mut [f64],
    rows: &mut [&mut [f64]; N],
    mut more: impl LineTerms,
    _: PhantomData<T>,
) {
    // Every slice cut to the length n, so that the indexing below needs no check. The line's
    // constants are copied: behind their references, the compiler may not know that the loop's
    // writes leave them alone (it then reads them again at every point, and the loop does not
    // vectorise; phase 1d part 2: the state Jacobian took two to three times as long).
    let n = grid.len();
    let (grid, out) = (&grid[..n], &mut out[..n]);
    let mut rows = rows.each_mut().map(|row| &mut row[..n]);
    let (p, coefficients) = (*p, *coefficients);
    for i in 0..n {
        let x = p.x_on::<T>(grid[i]);
        let point = Point::Rational(r.parts::<T::Cpu>(x));
        out[i] = p.add_value_at::<T::Cpu>(&point, out[i]);
        for (row, c) in rows.iter_mut().zip(&coefficients) {
            row[i] = c.add_term_at::<T::Cpu>(x, &point, row[i]);
        }
        more.add_at::<T::Cpu>(i, x, &point);
    }
}

/// [`rational_derivatives`] in blocks of points, with a loop per output: each block's points
/// into `block` (overwritten), then σ, each direction's row and the line parameters' terms from
/// it (`more`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rational_derivatives_in_blocks<
    T: Composite,
    const N: usize,
    const NA: usize,
    const NB: usize,
    const NX: usize,
    const NY: usize,
>(
    r: &Rational<NA, NB, NX, NY>,
    p: &LineProfile,
    coefficients: &[Coefficients; N],
    grid: &[f64],
    out: &mut [f64],
    rows: &mut [&mut [f64]; N],
    mut more: impl LineTerms,
    block: &mut Block,
    _: PhantomData<T>,
) {
    for (b, grid) in grid.chunks(BLOCK).enumerate() {
        let points = b * BLOCK..b * BLOCK + grid.len();
        rational_block(r, p, grid, block, PhantomData::<T>);
        block.add_values::<T::Cpu>(p, &mut out[points.clone()]);
        for (row, c) in rows.iter_mut().zip(coefficients) {
            block.add_row::<T::Cpu>(c, &mut row[points.clone()]);
        }
        more.add_block::<T::Cpu>(points.start, block);
    }
}

/// The parts of the rational form at up to [`BLOCK`] points of a rational range, one array per
/// part: evaluated once by [`rational_block`], then read by one loop per output (σ, each state
/// row, each line parameter; [`block_update`](Self::block_update)). Each of these loops writes
/// one thing, so each vectorises, whatever the number of outputs. The outputs get the terms of
/// the paths that run point by point, by the same functions, so the results are bitwise theirs.
pub(crate) struct Block {
    len: usize,
    x: [f64; BLOCK],
    inv: [f64; BLOCK],
    k: [f64; BLOCK],
    xn: [f64; BLOCK],
    xxn: [f64; BLOCK],
    ny: [f64; BLOCK],
    sa: [f64; BLOCK],
}

impl Block {
    fn new() -> Block {
        let zero = [0.0; BLOCK];
        Block {
            len: 0,
            x: zero,
            inv: zero,
            k: zero,
            xn: zero,
            xxn: zero,
            ny: zero,
            sa: zero,
        }
    }

    /// x and the point at the block's point `i`.
    #[inline(always)]
    fn at(&self, i: usize) -> (f64, Point) {
        let parts = Parts {
            inv: self.inv[i],
            k: self.k[i],
            xn: self.xn[i],
            xxn: self.xxn[i],
            ny: self.ny[i],
            sa: self.sa[i],
        };
        (self.x[i], Point::Rational(parts))
    }

    /// Replaces the value of `values` at each of the block's points (`values` has the block's
    /// length) by `add(x, point, value)`.
    #[cfg_attr(absrbrs_check_vectorised, inline(never))]
    #[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
    fn block_update(&self, values: &mut [f64], add: impl Fn(f64, &Point, f64) -> f64) {
        // One bound for the slice and the arrays, so that the indexing below needs no check. Not
        // an iterator over `values`: σ's loop was then unrolled to BLOCK scalar steps.
        let n = values.len().min(BLOCK);
        let values = &mut values[..n];
        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            let (x, point) = self.at(i);
            values[i] = add(x, &point, values[i]);
        }
    }

    /// Adds the line's terms of σ ([`LineProfile::add_value_at`]).
    #[inline(always)]
    fn add_values<C: Cpu>(&self, p: &LineProfile, out: &mut [f64]) {
        let p = *p;
        self.block_update(out, move |_, point, acc| p.add_value_at::<C>(point, acc));
    }

    /// Adds the line's terms of a state direction ([`Coefficients::add_term_at`]).
    #[inline(always)]
    fn add_row<C: Cpu>(&self, c: &Coefficients, row: &mut [f64]) {
        let c = *c;
        self.block_update(row, move |x, point, acc| c.add_term_at::<C>(x, point, acc));
    }

    /// Adds the line's terms of a line parameter ([`Coefficients::term_at`]) to the block's
    /// points in `values`, which starts at the block's first point.
    #[inline(always)]
    pub(crate) fn add_terms<C: Cpu>(&self, c: &Coefficients, values: &mut [f64]) {
        let c = *c;
        self.block_update(&mut values[..self.len], move |x, point, acc| {
            acc + c.term_at::<C>(x, point)
        });
    }
}

/// Fills `block` with the points of `grid` (at most [`BLOCK`]).
#[cfg_attr(absrbrs_check_vectorised, inline(never))]
#[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
fn rational_block<
    T: Composite,
    const NA: usize,
    const NB: usize,
    const NX: usize,
    const NY: usize,
>(
    r: &Rational<NA, NB, NX, NY>,
    p: &LineProfile,
    grid: &[f64],
    block: &mut Block,
    _: PhantomData<T>,
) {
    // The grid cut to the length n, so that the indexing below needs no check.
    let n = grid.len().min(BLOCK);
    block.len = n;
    let grid = &grid[..n];
    #[allow(clippy::needless_range_loop)]
    for i in 0..n {
        let x = p.x_on::<T>(grid[i]);
        let q = r.parts::<T::Cpu>(x);
        block.x[i] = x;
        block.inv[i] = q.inv;
        block.k[i] = q.k;
        block.xn[i] = q.xn;
        block.xxn[i] = q.xxn;
        block.ny[i] = q.ny;
        block.sa[i] = q.sa;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::Target;
    use proptest::prelude::*;

    /// A line at 1000 cm⁻¹ with σ_D = 10^`width` cm⁻¹, y = 0 or 10^`y`, a small shift, and a
    /// sorted grid of up to 400 points within ±2000 σ_D of it (every region of both tiers).
    pub(super) fn case() -> impl Strategy<Value = (LineProfile, Vec<f64>)> {
        (
            -4.0..-1.0f64,
            prop::option::weighted(0.9, -8.0..4.0f64),
            -1e-3..1e-3f64,
            prop::collection::vec(-2000.0..2000.0f64, 1..400),
        )
            .prop_map(|(width, y, shift, xs)| {
                let sigma = 10f64.powf(width);
                let p = LineProfile {
                    nu0: 1000.0,
                    shift,
                    inv_width: 1.0 / sigma,
                    amplitude: 1.5e-23,
                    y: y.map_or(0.0, |y| 10f64.powf(y)),
                    points: Points::Window,
                    pedestal: None,
                };
                let mut grid: Vec<f64> = xs.iter().map(|x| 1000.0 + x * sigma).collect();
                grid.sort_by(f64::total_cmp);
                grid.dedup();
                (p, grid)
            })
    }

    /// The terms of two line parameters, in blocks from `FROM` state rows.
    struct Terms<'a, const FROM: usize> {
        terms: &'a [Coefficients; 2],
        values: [&'a mut [f64]; 2],
    }

    impl<const FROM: usize> LineTerms for Terms<'_, FROM> {
        const BLOCKS_FROM: usize = FROM;

        fn part(&mut self, range: &Range<usize>) -> impl LineTerms {
            Terms::<FROM> {
                terms: self.terms,
                values: self.values.each_mut().map(|v| &mut v[range.clone()]),
            }
        }

        fn add_at<C: Cpu>(&mut self, i: usize, x: f64, point: &Point) {
            for (values, c) in self.values.iter_mut().zip(self.terms) {
                values[i] += c.term_at::<C>(x, point);
            }
        }

        fn add_block<C: Cpu>(&mut self, start: usize, block: &Block) {
            for (values, c) in self.values.iter_mut().zip(self.terms) {
                block.add_terms::<C>(c, &mut values[start..]);
            }
        }
    }

    const TIERS: [Tier; 2] = [Tier::Fast, Tier::Accurate];

    /// [`add_values`], point by point with [`add_value`].
    fn values_pointwise(grid: &[f64], p: &LineProfile, tier: Tier, out: &mut [f64]) {
        for (out, &nu) in out.iter_mut().zip(grid) {
            *out = add_value(p, nu, tier, *out);
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(512))]

        /// The region ranges give every point the value of point-by-point evaluation, bitwise.
        #[test]
        fn region_ranges_equal_pointwise_values((p, grid) in case()) {
            let n = grid.len();
            for tier in TIERS {
                let (mut ranged, mut pointwise) = (start(n, p.amplitude), start(n, p.amplitude));
                add_values(&grid, &p, tier, &mut ranged);
                values_pointwise(&grid, &p, tier, &mut pointwise);
                prop_assert_eq!(ranged, pointwise, "{:?}", tier);
            }
        }

        /// The same for the values and derivatives of the paths with line parameters, whether
        /// the rational regions run in blocks or in one loop.
        #[test]
        fn line_terms_equal_pointwise_derivatives((p, grid) in case()) {
            let coefficients = [
                Coefficients::with(0.3, -1.7, 0.9, 2.2, p.y),
                Coefficients::with(0.0, -1.7, 0.0, 2.2, p.y),
            ];
            let terms = [
                Coefficients::with(-0.8, 1.1, 0.4, -2.5, p.y),
                Coefficients::with(0.0, 0.6, 0.0, 1.9, p.y),
            ];
            let n = grid.len();
            let starts = || [start(n, p.amplitude), start(n, 1.0), start(n, -1.0), start(n, 2.0), start(n, -2.0)];
            fn run<const FROM: usize>(grid: &[f64], p: &LineProfile, c: &[Coefficients; 2], tier: Tier, terms: &[Coefficients; 2], results: &mut [Vec<f64>; 5]) {
                let [o, a, b, u, v] = results;
                let more = Terms::<FROM> { terms, values: [u, v] };
                add_values_and_derivatives(grid, p, c, tier, o, &mut [a, b], more);
            }
            for tier in TIERS {
                let (mut blocks, mut one_loop, mut pointwise) = (starts(), starts(), starts());
                run::<0>(&grid, &p, &coefficients, tier, &terms, &mut blocks);
                run::<3>(&grid, &p, &coefficients, tier, &terms, &mut one_loop);
                let [o, a, b, u, v] = &mut pointwise;
                derivatives_pointwise(&grid, &p, &coefficients, tier, o, &mut [a, b]);
                for (values, c) in [u, v].into_iter().zip(&terms) {
                    for (value, &nu) in values.iter_mut().zip(&grid) {
                        *value += derivative_term(&p, c, nu, tier);
                    }
                }
                prop_assert_eq!(&blocks, &pointwise, "{:?}", tier);
                prop_assert_eq!(&one_loop, &pointwise, "{:?}", tier);
            }
        }

        /// The same for the values and derivatives of the Jacobian path.
        #[test]
        fn region_ranges_equal_pointwise_derivatives((p, grid) in case()) {
            let n = grid.len();
            let coefficients = [
                Coefficients::with(0.3, -1.7, 0.9, 2.2, p.y),
                Coefficients::with(-1.0, -1.7, 0.9, 2.2, p.y),
            ];
            for tier in TIERS {
                let (mut o1, mut o2) = (start(n, p.amplitude), start(n, p.amplitude));
                let (mut a1, mut b1, mut a2, mut b2) = (start(n, 1.0), start(n, -1.0), start(n, 1.0), start(n, -1.0));
                add_values_and_derivatives(&grid, &p, &coefficients, tier, &mut o1, &mut [&mut a1, &mut b1], ());
                derivatives_pointwise(&grid, &p, &coefficients, tier, &mut o2, &mut [&mut a2, &mut b2]);
                prop_assert_eq!(o1, o2, "{:?}", tier);
                prop_assert_eq!(a1, a2, "{:?}", tier);
                prop_assert_eq!(b1, b2, "{:?}", tier);
            }
        }

        /// The adjoint sums equal point-by-point sums of g·K, g·K_x, g·x·K_x and g·K_y with the
        /// kernel triplets, to rounding: 1e-13 of the sum of the terms' sizes (the rational
        /// forms' factors are taken out of each range's sums).
        #[test]
        fn adjoint_sums_equal_pointwise_sums((p, grid) in case(), seed in 0..1000u64) {
            let g: Vec<f64> = (0..grid.len() as u64)
                .map(|i| ((i * 31 + seed) % 17) as f64 - 8.0)
                .collect();
            for tier in TIERS {
                let sums = adjoint_sums(&grid, &g, &p, tier);
                let (mut expected, mut size) = ([0.0; 4], [0.0; 4]);
                for (&gi, &nu) in g.iter().zip(&grid) {
                    let x = p.x_of(nu, tier);
                    let k = faddeeva::kernel(x, p.y, tier);
                    let terms = [gi * k.k, gi * k.k_x, gi * x * k.k_x, gi * k.k_y];
                    for (j, t) in terms.into_iter().enumerate() {
                        expected[j] += t;
                        size[j] += t.abs();
                    }
                }
                for j in 0..4 {
                    prop_assert!(
                        (sums[j] - expected[j]).abs() <= 1e-13 * size[j],
                        "G{}, {:?}: {} vs {}", j, tier, sums[j], expected[j]
                    );
                }
            }
        }
    }

    /// The adjoint's sums over a range in blocks are bitwise those of the one loop, in every
    /// depth and at every length around the block's (each platform uses one of the two).
    #[test]
    fn adjoint_sums_in_blocks_equal_the_one_loop() {
        // The first |x| of each depth's range.
        adjoint_blocks_equal_the_one_loop::<Fast>(&[
            (Region::Cf5, 5.8),
            (Region::Cf2, 15.1),
            (Region::Cf1, 50.1),
            (Region::Cf0, 1750.1),
        ]);
        adjoint_blocks_equal_the_one_loop::<Accurate>(&[
            (Region::Cf9, 9.6),
            (Region::Cf5, 23.1),
            (Region::Cf3, 80.1),
            (Region::Cf2, 300.1),
        ]);
    }

    fn adjoint_blocks_equal_the_one_loop<T: Composite>(bands: &[(Region, f64); 4]) {
        let p = LineProfile {
            nu0: 1000.0,
            shift: 1e-3,
            inv_width: 100.0,
            amplitude: 1.5e-23,
            y: 0.3,
            points: Points::Window,
            pedestal: None,
        };
        let lengths = [0, 1, 2, 3, 31, 32, 33, 63, 64, 65, 1000];
        for &(region, x) in bands {
            for n in lengths {
                let grid: Vec<f64> = (0..n)
                    .map(|i| p.nu0 + (x + 8e-3 * i as f64) / p.inv_width)
                    .collect();
                let g: Vec<f64> = (0..n).map(|i| ((i * 31) % 17) as f64 - 8.3).collect();
                let mut terms = [[f64::NAN; BLOCK]; 4];
                let (one, blocks) = with_rational!(
                    T,
                    region,
                    p.y,
                    |r| (
                        rational_sums(&r, &p, &grid, &g, PhantomData::<T>),
                        rational_sums_in_blocks(&r, &p, &grid, &g, &mut terms, PhantomData::<T>)
                    ),
                    unreachable!()
                );
                assert_eq!(
                    one.map(f64::to_bits),
                    blocks.map(f64::to_bits),
                    "{region:?}, {n} points"
                );
                assert!(
                    n == 0 || one.iter().all(|s| *s != 0.0 && s.is_finite()),
                    "{region:?}, {n}"
                );
            }
        }
    }

    /// The ranges by binary search with the kernel's classification: the reference of
    /// [`region_ranges`] (as phase 1d part 1 computed the ranges).
    fn ranges_by_bisection<T: Composite>(
        grid: &[f64],
        p: &LineProfile,
        y: f64,
    ) -> Vec<(Region, usize, usize)> {
        let region_at = |nu: f64| {
            let x = p.x_on::<T>(nu);
            composite::region::<T>(if x < 0.0 { -x } else { x }, y)
        };
        let centre = grid.partition_point(|&nu| p.x_on::<T>(nu) < 0.0);
        let mut out = Vec::new();
        for side in [0..centre, centre..grid.len()] {
            let mut i = side.start;
            while i < side.end {
                let region = region_at(grid[i]);
                let end = i + grid[i..side.end].partition_point(|&nu| region_at(nu) == region);
                out.push((region, i, end));
                i = end;
            }
        }
        out
    }

    /// The regions of `ranges`, and the first and the last (not included) of the points of each.
    fn all(ranges: &Ranges) -> Vec<(Region, usize, usize)> {
        let range = |i| ranges.get(i, 0.0);
        let all = (0..ranges.len).map(range);
        all.map(|(region, points, _)| (region, points.start, points.end))
            .collect()
    }

    /// A window of `n` points from `lo` to `hi` (σ_D units about the centre), spaced uniformly,
    /// geometrically from the centre outwards, or in clusters.
    fn window(kind: u8, n: usize, lo: f64, hi: f64) -> Vec<f64> {
        let t = |i: usize| {
            if n > 1 {
                i as f64 / (n - 1) as f64
            } else {
                0.0
            }
        };
        let mut xs: Vec<f64> = match kind {
            0 => (0..n).map(|i| lo + (hi - lo) * t(i)).collect(),
            1 => (0..n)
                .map(|i| {
                    let s = 2.0 * t(i) - 1.0;
                    s.signum() * s.abs().powi(3) * lo.abs().max(hi.abs())
                })
                .collect(),
            _ => (0..n)
                .map(|i| {
                    lo + (hi - lo) * ((i / 7) as f64 / (n / 7 + 1) as f64 + 1e-4 * (i % 7) as f64)
                })
                .collect(),
        };
        xs.sort_by(f64::total_cmp);
        xs.dedup();
        xs
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2000))]

        /// The galloping ranges are exactly those of the binary search: windows uniform,
        /// geometric and clustered, of 1 to 3000 points, the centre inside, left of or right of
        /// the window, y from 0 to 10⁴ (every region).
        #[test]
        fn galloping_ranges_equal_the_binary_search(
            kind in 0u8..3,
            n in 1usize..3000,
            lo in -4000.0..100.0f64,
            span in 1e-3..6000.0f64,
            y in prop::option::weighted(0.85, -9.0..4.0f64),
            width in -4.0..-1.0f64,
            shift in -1e-3..1e-3f64,
        ) {
            let sigma = 10f64.powf(width);
            let p = LineProfile {
                nu0: 1000.0,
                shift,
                inv_width: 1.0 / sigma,
                amplitude: 1.0,
                y: y.map_or(0.0, |e| 10f64.powf(e)),
                points: Points::Window,
                pedestal: None,
            };
            let grid: Vec<f64> =
                window(kind, n, lo, lo + span).iter().map(|x| 1000.0 + x * sigma).collect();
            let y = p.y + 0.0;
            let ranges = region_ranges::<Fast>(&grid, &p, y);
            let expected = ranges_by_bisection::<Fast>(&grid, &p, y);
            prop_assert_eq!(all(&ranges), expected);
            let ranges = region_ranges::<Accurate>(&grid, &p, y);
            let expected = ranges_by_bisection::<Accurate>(&grid, &p, y);
            prop_assert_eq!(all(&ranges), expected);
        }
    }

    /// [`first_not`] finds the change from any guess, at every position of the change.
    #[test]
    fn first_not_finds_the_change_from_any_guess() {
        for (lo, hi) in [(0, 1), (0, 2), (3, 4), (0, 37), (5, 300)] {
            for change in lo + 1..=hi {
                for g in 0..=hi + 3 {
                    assert_eq!(
                        first_not(lo, hi, g, |j| j < change),
                        change,
                        "{lo}..{hi}, change {change}, guess {g}"
                    );
                }
            }
        }
        assert_eq!(first_not(4, 4, 0, |_| true), 4);
    }

    /// A lean direction (a = c = 0: pressure, VMR) is the full chain with those zeros: its two
    /// links give the four links' value to rounding (here exactly, since the dropped products
    /// are exact zeros), and a row with a or c nonzero is not lean.
    #[test]
    fn lean_rows_equal_the_full_chain_with_zero_a_and_c() {
        let y = 0.37;
        let lean = Coefficients::with(0.0, -1.7, 0.0, 2.2, y);
        let nearly = Coefficients::with(0.0, -1.7, 1e-300, 2.2, y);
        assert!(lean.lean && !nearly.lean);
        assert!(!Coefficients::with(1e-300, -1.7, 0.0, 2.2, y).lean);
        let r = faddeeva::rational_coefficients::DEPTH_1.at::<Target>(y);
        for x in [-300.0, -51.0, 60.0, 900.0, 1700.0] {
            let point = Point::Rational(r.parts::<Target>(x));
            let Point::Rational(parts) = point else {
                unreachable!()
            };
            let [fa, fb, fc, fd] = lean.folded;
            for acc in [0.0, 1.0, -3e-3] {
                let tail = Target::fma(fb, parts.xn, Target::fma(fd, parts.ny, acc));
                let full = Target::fma(fa, parts.k, Target::fma(fc, parts.xxn, tail));
                assert_eq!(
                    lean.add_term_at::<Target>(x, &point, acc),
                    full,
                    "x = {x}, acc = {acc}"
                );
            }
        }
    }

    /// [`add_values_and_derivatives`], point by point with [`add_value`] and
    /// [`add_derivative`].
    fn derivatives_pointwise<const N: usize>(
        grid: &[f64],
        p: &LineProfile,
        coefficients: &[Coefficients; N],
        tier: Tier,
        out: &mut [f64],
        jac: &mut [&mut [f64]; N],
    ) {
        for (i, &nu) in grid.iter().enumerate() {
            out[i] = add_value(p, nu, tier, out[i]);
            for (row, c) in jac.iter_mut().zip(coefficients) {
                row[i] = add_derivative(p, c, nu, tier, row[i]);
            }
        }
    }

    /// A nonzero starting accumulator for the bitwise tests, so that a fused and an unfused
    /// addition of a term differ: scale × m × 2⁻ᵉ at point i, with m in [1, 2) and e cycling
    /// through 0 to 47, so that it is comparable to the terms somewhere on every grid.
    fn start(n: usize, scale: f64) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let i = i as f64;
                scale * (1.0 + (i * 0.618_033_988_749_895).fract()) * (-(i % 48.0)).exp2()
            })
            .collect()
    }

    /// The next double `n` ulps above (n > 0) or below (n < 0) a positive v.
    fn ulps(v: f64, n: i64) -> f64 {
        f64::from_bits(v.to_bits().wrapping_add_signed(n))
    }

    /// The first x ≥ 0 with `x * x + y * y >= r * r` (y < r), by bisection on the bit patterns.
    fn crossing(r: f64, y: f64) -> f64 {
        let (mut lo, mut hi) = (0u64, r.to_bits());
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            let x = f64::from_bits(mid);
            if x * x + y * y >= r * r {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        f64::from_bits(hi)
    }

    /// The assumption of [`region_ranges`], at every |z| threshold of the tier and a spread
    /// of y: x·x + y·y is non-decreasing in x over ±64 ulps of each crossing; and on grids
    /// placed at each threshold (the |z| crossings, and the near-axis x edges) ± a few ulps, on
    /// both sides of the centre, the region ranges equal point-by-point evaluation bitwise, for
    /// the values and for the derivatives.
    #[test]
    fn thresholds_are_monotone_and_ranges_bitwise_exact() {
        thresholds_are_monotone::<Fast>();
        thresholds_are_monotone::<Accurate>();
    }

    fn thresholds_are_monotone<T: Composite>() {
        let mut radii = T::BANDS.map(|b| b.0).to_vec();
        radii.push(T::R_HUGE);
        let mut ys = vec![0.0, -0.0, 5e-324, 1e-300, 1e-8, 0.005];
        for &e in [T::Y_STRIP, T::Y_GAUSS].iter().chain(&radii) {
            ys.extend((-2..=2).map(|k| ulps(e, k)));
        }
        ys.extend((0..120).map(|i| 10f64.powf(-9.0 + 12.3 * f64::from(i) / 119.0)));
        // x = ν exactly, so the grid places x where we want it.
        let line = |y: f64| LineProfile {
            nu0: 0.0,
            shift: 0.0,
            inv_width: 1.0,
            amplitude: 1.0,
            y,
            points: Points::Window,
            pedestal: None,
        };
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let mut points = 0;
        for &y in &ys {
            let mut xs = vec![0.0];
            for e in [T::X_TAYLOR, T::X_GAUSS_MAX] {
                xs.extend((-4..=4).map(|k| ulps(e, k)));
            }
            for r in radii.iter().copied().filter(|&r| y.abs() < r) {
                let x0 = crossing(r, y.abs());
                let scan: Vec<f64> = (-64..=64).map(|k| ulps(x0, k)).collect();
                for w in scan.windows(2) {
                    assert!(
                        w[0] * w[0] + y * y <= w[1] * w[1] + y * y,
                        "x·x + y·y not monotone at x = {:e}, y = {y:e}",
                        w[0]
                    );
                }
                xs.extend((-4..=4).map(|k| ulps(x0, k)));
                let analytic = ((r - y) * (r + y)).sqrt();
                xs.extend((-4..=4).map(|k| ulps(analytic, k)));
            }
            let mut grid: Vec<f64> = xs.iter().flat_map(|&x| [-x, x]).collect();
            grid.sort_by(f64::total_cmp);
            grid.dedup_by(|a, b| a.to_bits() == b.to_bits());
            points += grid.len();
            let (p, n) = (line(y), grid.len());
            let coefficients = [
                Coefficients::with(0.3, -1.7, 0.9, 2.2, y),
                Coefficients::with(-1.0, 0.4, -0.6, 1.1, y),
                Coefficients::with(0.0, 1.0, 0.0, -0.5, y),
            ];
            let (mut ranged, mut pointwise) = (start(n, 1.0), start(n, 1.0));
            add_values(&grid, &p, T::TIER, &mut ranged);
            values_pointwise(&grid, &p, T::TIER, &mut pointwise);
            assert_eq!(bits(&ranged), bits(&pointwise), "values, y = {y:e}");
            let (mut o1, mut o2) = (start(n, 1.0), start(n, 1.0));
            let (mut j1, mut j2) = (
                [start(n, 1.0), start(n, -1.0), start(n, 0.5)],
                [start(n, 1.0), start(n, -1.0), start(n, 0.5)],
            );
            {
                let [a, b, c] = &mut j1;
                add_values_and_derivatives(
                    &grid,
                    &p,
                    &coefficients,
                    T::TIER,
                    &mut o1,
                    &mut [a, b, c],
                    (),
                );
            }
            {
                let [a, b, c] = &mut j2;
                derivatives_pointwise(&grid, &p, &coefficients, T::TIER, &mut o2, &mut [a, b, c]);
            }
            assert_eq!(bits(&o1), bits(&o2), "Jacobian path values, y = {y:e}");
            assert_eq!(
                bits(&o1),
                bits(&ranged),
                "values against the Jacobian path's K, y = {y:e}"
            );
            for k in 0..3 {
                assert_eq!(bits(&j1[k]), bits(&j2[k]), "derivative {k}, y = {y:e}");
            }
        }
        assert!(points > 10_000, "{points} points");
    }
}
