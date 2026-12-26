//! The profile of a line with first-order line mixing: A·(r K + m L) in place of A·K, with
//! K + iL = w(x + iy) and r and m from [`Mixing`].
//!
//! With F = r K + m L and the coefficients a, b, c and d of [`Coefficients`], a derivative is
//! a F + (b + c x) F_x + d F_y + A (r′ K + m′ L). By the Cauchy–Riemann equations
//! (L_x = −K_y and L_y = K_x) it is a combination of K, L, K_x and K_y
//! ([`MixedCoefficients`]).
//!
//! Every path evaluates w (and w′, if it needs it) once per point, in blocks of points
//! ([`WBlock`]), bitwise as `faddeeva::w` in every region, and then runs one loop over the block
//! per output. σ has the same terms in the values and in the derivatives, bitwise.
//!
//! The lines are also tapered here (`Options::taper`), whether they have mixing or not: σ is then
//! T·A F with T = (1 − u²)², where u = (ν − ν₀′)/W = x σ_D/W. At a fixed ν, T depends on the
//! parameters through ν₀′ only, and ν₀′ enters a derivative through b = −A (∂ν₀′/∂θ)/σ_D, the
//! coefficient of F_x: so a tapered derivative is T times the one without the taper, plus
//! b·F·∂T/∂x. Each block's K, L, K_x and K_y are multiplied by T once ([`WBlock::taper`]), before
//! the loops over the derivatives.
//!
//! With the pedestals subtracted (`Options::subtract_pedestal`) a line with mixing contributes A r
//! (K − K_W) + A m L (1 − u²). The first part is a line without mixing whose amplitude is A r, on
//! the paths of those; the second one is here, with r = 0 (`Mixing::dispersion`) and T = 1 − u²
//! ([`Taper::Linear`]).

use std::marker::PhantomData;

use super::{BLOCK, Coefficients, LineProfile, ranges};
use crate::cpu::{Cpu, cpu_fn};
use crate::faddeeva::accurate::Accurate;
use crate::faddeeva::composite::{Composite, LANES, form_w, with_form, with_rational};
use crate::faddeeva::fast::Fast;
use crate::faddeeva::rational::Rational;
use crate::faddeeva::{Complex64, Tier};
use crate::state::Mixing;

/// The factor T of a line's profile, by the distance W (cm⁻¹) at which it is zero, with
/// u = (ν − ν₀′)/W.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Taper {
    /// T = 1 − u².
    Linear(f64),
    /// T = (1 − u²)².
    Squared(f64),
}

/// One line's profile with its mixing.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MixedProfile {
    pub(super) line: LineProfile,
    pub(super) r: f64,
    pub(super) m: f64,
    /// A r and A m.
    pub(super) amplitudes: [f64; 2],
    /// The taper, if there is one, with (σ_D/W)² in place of W: u² = x² (σ_D/W)².
    pub(super) taper: Option<Taper>,
}

impl MixedProfile {
    /// The line `line` with the mixing `mixing`, and the taper `taper` if there is one.
    pub(crate) fn new(line: LineProfile, mixing: &Mixing, taper: Option<Taper>) -> MixedProfile {
        let scale = |cutoff: f64| (cutoff * line.inv_width).powi(-2);
        MixedProfile {
            line,
            r: mixing.r,
            m: mixing.m,
            amplitudes: [line.amplitude * mixing.r, line.amplitude * mixing.m],
            taper: taper.map(|t| match t {
                Taper::Linear(cutoff) => Taper::Linear(scale(cutoff)),
                Taper::Squared(cutoff) => Taper::Squared(scale(cutoff)),
            }),
        }
    }

    /// The coefficients of the derivative in a direction θ: `c` are those of the line without
    /// mixing, and `d_mixing` is [∂r/∂θ, ∂m/∂θ] (zero for every direction but T and p).
    pub(crate) fn coefficients(&self, c: &Coefficients, d_mixing: [f64; 2]) -> MixedCoefficients {
        let (r, m, amplitude) = (self.r, self.m, self.line.amplitude);
        MixedCoefficients {
            k: r * c.a + amplitude * d_mixing[0],
            l: m * c.a + amplitude * d_mixing[1],
            k_x: [r * c.b + m * c.d, r * c.c],
            k_y: [r * c.d - m * c.b, -m * c.c],
            f: c.b,
        }
    }
}

/// The coefficients of a mixed line's derivative in one direction: ∂σ/∂θ = `k`·K + `l`·L +
/// (`k_x[0]` + `k_x[1]`·x)·K_x + (`k_y[0]` + `k_y[1]`·x)·K_y, and with a taper + `f`·F·∂T/∂x.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MixedCoefficients {
    k: f64,
    l: f64,
    k_x: [f64; 2],
    k_y: [f64; 2],
    f: f64,
}

impl MixedCoefficients {
    /// The line's gᵀ ∂σ/∂θ from its adjoint sums ([`mixed_adjoint_sums`]).
    pub(crate) fn dot(&self, g: &[f64; 7]) -> f64 {
        self.k * g[0]
            + self.l * g[1]
            + self.k_x[0] * g[2]
            + self.k_x[1] * g[3]
            + self.k_y[0] * g[4]
            + self.k_y[1] * g[5]
            + self.f * g[6]
    }
}

/// x, K, L, K_x and K_y at up to [`BLOCK`] points (K_x and K_y only if the path asked for them:
/// 0 otherwise). With a taper, K to K_y times T, and F·∂T/∂x ([`taper`](Self::taper)).
pub(crate) struct WBlock {
    len: usize,
    tapered: bool,
    x: [f64; BLOCK],
    k: [f64; BLOCK],
    l: [f64; BLOCK],
    k_x: [f64; BLOCK],
    k_y: [f64; BLOCK],
    f_t_x: [f64; BLOCK],
}

impl WBlock {
    fn new() -> WBlock {
        let zero = [0.0; BLOCK];
        WBlock {
            len: 0,
            tapered: false,
            x: zero,
            k: zero,
            l: zero,
            k_x: zero,
            k_y: zero,
            f_t_x: zero,
        }
    }

    #[inline(always)]
    fn set(&mut self, i: usize, x: f64, w: Complex64, dw: Complex64) {
        self.x[i] = x;
        self.k[i] = w.re;
        self.l[i] = w.im;
        self.k_x[i] = dw.re;
        self.k_y[i] = -dw.im;
    }

    /// Adds the block's terms of the adjoint sums ([`mixed_adjoint_sums`]) with the weights `g` to
    /// `s`: the last one if the block is `TAPERED`.
    #[inline(always)]
    fn add_sums<const TAPERED: bool>(&self, g: &[f64], s: &mut [f64; 7]) {
        let g = &g[..g.len().min(BLOCK)];
        for (i, &gi) in g.iter().enumerate() {
            let (gx, gy) = (gi * self.k_x[i], gi * self.k_y[i]);
            s[0] += gi * self.k[i];
            s[1] += gi * self.l[i];
            s[2] += gx;
            s[3] += gx * self.x[i];
            s[4] += gy;
            s[5] += gy * self.x[i];
            if TAPERED {
                s[6] += gi * self.f_t_x[i];
            }
        }
    }

    /// Tapers the block's points for the derivatives, if the line is tapered: K, L, K_x and K_y
    /// times T, and F·∂T/∂x, with F = r K + m L before that.
    #[inline(always)]
    fn taper(&mut self, p: &MixedProfile) {
        self.tapered = p.taper.is_some();
        match p.taper {
            None => {}
            Some(Taper::Linear(scale)) => self.apply_taper::<1>(scale, p.r, p.m),
            Some(Taper::Squared(scale)) => self.apply_taper::<2>(scale, p.r, p.m),
        }
    }

    /// [`taper`](Self::taper) with T = (1 − u²)^`POWER` (1 or 2) and u² = `scale`·x².
    #[cfg_attr(absrbrs_check_vectorised, inline(never))]
    #[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
    fn apply_taper<const POWER: u8>(&mut self, scale: f64, r: f64, m: f64) {
        let n = self.len.min(BLOCK);
        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            let scaled = scale * self.x[i];
            let rest = 1.0 - scaled * self.x[i];
            let (taper, slope) = if POWER == 1 {
                (rest, -2.0 * scaled)
            } else {
                (rest * rest, -4.0 * scaled * rest)
            };
            let f = r * self.k[i] + m * self.l[i];
            self.k[i] *= taper;
            self.l[i] *= taper;
            self.k_x[i] *= taper;
            self.k_y[i] *= taper;
            self.f_t_x[i] = f * slope;
        }
    }

    /// Adds A·(r K + m L), tapered if the line is, to the block's points in `out`, which starts at
    /// the block's first point. The block must not be tapered yet ([`taper`](Self::taper)).
    #[inline(always)]
    fn add_values<C: Cpu>(&self, p: &MixedProfile, out: &mut [f64]) {
        match p.taper {
            None => self.mixed_values::<C, 0>(p.amplitudes, 0.0, out),
            Some(Taper::Linear(scale)) => self.mixed_values::<C, 1>(p.amplitudes, scale, out),
            Some(Taper::Squared(scale)) => self.mixed_values::<C, 2>(p.amplitudes, scale, out),
        }
    }

    /// [`add_values`](Self::add_values) with T = (1 − u²)^`POWER` (0, 1 or 2) and u² = `scale`·x².
    #[cfg_attr(absrbrs_check_vectorised, inline(never))]
    #[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
    fn mixed_values<C: Cpu, const POWER: u8>(
        &self,
        [ar, am]: [f64; 2],
        scale: f64,
        out: &mut [f64],
    ) {
        // One bound for the slice and the arrays, so that the indexing below needs no check.
        let n = self.len.min(BLOCK);
        let out = &mut out[..n];
        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            out[i] = if POWER == 0 {
                C::fma(ar, self.k[i], C::fma(am, self.l[i], out[i]))
            } else {
                let rest = 1.0 - scale * self.x[i] * self.x[i];
                let taper = if POWER == 1 { rest } else { rest * rest };
                C::fma(taper, C::fma(ar, self.k[i], am * self.l[i]), out[i])
            };
        }
    }

    /// Adds the line's terms of a derivative to the block's points in `values`, which starts at
    /// the block's first point. A state row and a line parameter get the same terms, so that
    /// the sum over the lines of an offset is the sum of the single lines' terms.
    pub(crate) fn add_terms(&self, c: &MixedCoefficients, values: &mut [f64]) {
        add_block_terms(self, c, values);
    }

    #[inline(always)]
    fn add_terms_with<C: Cpu>(&self, c: &MixedCoefficients, values: &mut [f64]) {
        if self.tapered {
            self.mixed_terms::<C, true>(c, values);
        } else {
            self.mixed_terms::<C, false>(c, values);
        }
    }

    /// [`add_terms`](Self::add_terms) for a block that is `TAPERED` or not.
    #[cfg_attr(absrbrs_check_vectorised, inline(never))]
    #[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
    fn mixed_terms<C: Cpu, const TAPERED: bool>(&self, c: &MixedCoefficients, values: &mut [f64]) {
        let c = *c;
        let n = self.len.min(BLOCK);
        let values = &mut values[..n];
        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            let x = self.x[i];
            let mut k_x = C::fma(c.k_x[1], x, c.k_x[0]) * self.k_x[i];
            if TAPERED {
                k_x = C::fma(c.f, self.f_t_x[i], k_x);
            }
            let k_y = C::fma(C::fma(c.k_y[1], x, c.k_y[0]), self.k_y[i], k_x);
            values[i] += C::fma(c.k, self.k[i], C::fma(c.l, self.l[i], k_y));
        }
    }
}

/// Calls `f(start, block)` for the points of `grid` (the window of the line `p`, or its part in
/// a tile), in grid order and in blocks that start at the point `start`: with K_x and K_y if
/// `DERIVATIVE`. Each point's w and w′ depend on that point alone, not on the blocks.
///
/// `f` is a `dyn` so that the loops over the kernel are compiled once per tier: it is called
/// once per block.
fn for_blocks<const DERIVATIVE: bool>(
    grid: &[f64],
    p: &LineProfile,
    tier: Tier,
    f: &mut dyn FnMut(usize, &mut WBlock),
) {
    match tier {
        Tier::Fast => for_blocks_on::<Fast, DERIVATIVE>(grid, p, f),
        Tier::Accurate => for_blocks_on::<Accurate, DERIVATIVE>(grid, p, f),
    }
}

cpu_fn! {
    /// [`for_blocks`] on the tier of `T`; a function of its own, as for [`super::add_values_on`].
    fn for_blocks_on<C>[T: Composite, const DERIVATIVE: bool][T, DERIVATIVE](
        grid: &[f64],
        p: &LineProfile,
        f: &mut dyn FnMut(usize, &mut WBlock),
    ) {
        for_blocks_with::<T::With<C>, DERIVATIVE>(grid, p, f);
    }
}

/// [`for_blocks`] for the composite `T`.
#[inline(always)]
fn for_blocks_with<T: Composite, const DERIVATIVE: bool>(
    grid: &[f64],
    p: &LineProfile,
    f: &mut dyn FnMut(usize, &mut WBlock),
) {
    let y = p.y + 0.0;
    let mut block = WBlock::new();
    let ranges = ranges::<T>(grid, p, y);
    for i in 0..ranges.len {
        let (region, range, y) = ranges.get(i, y);
        let starts = range.clone().step_by(BLOCK);
        let blocks = starts.zip(grid[range].chunks(BLOCK));
        with_rational!(
            T,
            region,
            y,
            |r| {
                for (start, grid) in blocks {
                    rational_w(&r, p, grid, &mut block, Path::<T, DERIVATIVE>(PhantomData));
                    f(start, &mut block);
                }
            },
            with_form!(T, region, y, |form| {
                for (start, grid) in blocks {
                    block.len = grid.len();
                    for (b, grid) in grid.chunks(LANES).enumerate() {
                        let x = p.lanes::<T>(grid);
                        let lanes = form_w::<_, T::Cpu, DERIVATIVE>(&form, &x);
                        for i in 0..grid.len() {
                            let (x, w, dw) = lanes.at(i);
                            block.set(b * LANES + i, x, w, dw);
                        }
                    }
                    f(start, &mut block);
                }
            })
        );
    }
}

/// The tier and `DERIVATIVE` of a call of [`rational_w`], as an argument: the call infers the sizes
/// of its form, and Rust before 1.89 cannot infer some of the const parameters and name others.
struct Path<T, const DERIVATIVE: bool>(PhantomData<T>);

/// Fills `block` with the points of `grid` (at most [`BLOCK`]), all in the region of `r`.
#[cfg_attr(absrbrs_check_vectorised, inline(never))]
#[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
fn rational_w<
    T: Composite,
    const DERIVATIVE: bool,
    const NA: usize,
    const NB: usize,
    const NX: usize,
    const NY: usize,
>(
    r: &Rational<NA, NB, NX, NY>,
    p: &LineProfile,
    grid: &[f64],
    block: &mut WBlock,
    _: Path<T, DERIVATIVE>,
) {
    // The grid cut to the length n, so that the indexing below needs no check.
    let n = grid.len().min(BLOCK);
    block.len = n;
    let grid = &grid[..n];
    #[allow(clippy::needless_range_loop)]
    for i in 0..n {
        let x = p.x_on::<T>(grid[i]);
        let (w, dw) = r.w::<T::Cpu, DERIVATIVE>(x);
        block.set(i, x, w, dw);
    }
}

/// Adds the line's σ to `out` at each point of `grid` (the two have the same length).
pub(crate) fn add_mixed_values(grid: &[f64], p: &MixedProfile, tier: Tier, out: &mut [f64]) {
    for_blocks::<false>(grid, &p.line, tier, &mut |start, block| {
        add_block_values(block, p, &mut out[start..]);
    });
}

/// Adds the line's σ to `out`, bitwise as [`add_mixed_values`], and its derivatives in N
/// directions to `rows` (each of the length of `grid`); `more(start, block)` adds what else the
/// caller wants from each block, whose first point is `start`.
pub(crate) fn add_mixed_values_and_derivatives<const N: usize>(
    grid: &[f64],
    p: &MixedProfile,
    coefficients: &[MixedCoefficients; N],
    tier: Tier,
    out: &mut [f64],
    rows: &mut [&mut [f64]; N],
    mut more: impl FnMut(usize, &WBlock),
) {
    for_blocks::<true>(grid, &p.line, tier, &mut |start, block| {
        add_block_derivatives(block, p, coefficients, start, out, rows);
        more(start, block);
    });
}

/// The adjoint sums of a mixed line over the points `grid` of its window with the weights `g`:
/// Σ gᵢ times K, L, K_x, x K_x, K_y and x K_y, each in grid order; with a taper, these times T, and
/// Σ gᵢ F ∂T/∂x (0 without).
pub(crate) fn mixed_adjoint_sums(
    grid: &[f64],
    g: &[f64],
    p: &MixedProfile,
    tier: Tier,
) -> [f64; 7] {
    let mut s = [0.0; 7];
    for_blocks::<true>(grid, &p.line, tier, &mut |start, b| {
        add_block_sums(b, p, &g[start..start + b.len], &mut s);
    });
    s
}

// What the paths do with each block, in functions of their own: `for_blocks` calls its closure, so
// that the closure has the target's instructions only.

cpu_fn! {
    /// [`WBlock::add_values`].
    fn add_block_values<C>(block: &WBlock, p: &MixedProfile, out: &mut [f64]) {
        block.add_values::<C>(p, out);
    }
}

cpu_fn! {
    /// [`WBlock::add_values`], and the terms of the derivatives in N directions, for the block that
    /// starts at the point `start` of `out` and `rows`. The block is tapered after it, if the line
    /// is.
    fn add_block_derivatives<C>[const N: usize][N](
        block: &mut WBlock,
        p: &MixedProfile,
        coefficients: &[MixedCoefficients; N],
        start: usize,
        out: &mut [f64],
        rows: &mut [&mut [f64]; N],
    ) {
        block.add_values::<C>(p, &mut out[start..]);
        block.taper(p);
        for (row, c) in rows.iter_mut().zip(coefficients) {
            block.add_terms_with::<C>(c, &mut row[start..]);
        }
    }
}

cpu_fn! {
    /// [`WBlock::add_terms`].
    fn add_block_terms<C>(block: &WBlock, c: &MixedCoefficients, values: &mut [f64]) {
        block.add_terms_with::<C>(c, values);
    }
}

cpu_fn! {
    /// Tapers the block and adds its terms of the adjoint sums ([`WBlock::add_sums`]).
    fn add_block_sums<C>(block: &mut WBlock, p: &MixedProfile, g: &[f64], s: &mut [f64; 7]) {
        block.taper(p);
        if block.tapered {
            block.add_sums::<true>(g, s);
        } else {
            block.add_sums::<false>(g, s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::case;
    use super::*;
    use crate::faddeeva;
    use proptest::prelude::*;

    const TIERS: [Tier; 2] = [Tier::Fast, Tier::Accurate];

    const MIXING: Mixing = Mixing {
        r: 0.93,
        m: -0.21,
        temperature: [2e-3, -1e-3],
        pressure: [-7e-7, -2e-6],
    };

    /// Every point of `grid` from the blocks: [x, K, L, K_x, K_y].
    fn collect<const DERIVATIVE: bool>(grid: &[f64], p: &LineProfile, tier: Tier) -> Vec<[f64; 5]> {
        let mut out = Vec::new();
        for_blocks::<DERIVATIVE>(grid, p, tier, &mut |start, b| {
            assert_eq!(start, out.len());
            assert!((1..=BLOCK).contains(&b.len));
            out.extend((0..b.len).map(|i| [b.x[i], b.k[i], b.l[i], b.k_x[i], b.k_y[i]]));
        });
        out
    }

    /// The same, point by point with `faddeeva::w`.
    fn pointwise(grid: &[f64], p: &LineProfile, tier: Tier) -> Vec<[f64; 5]> {
        let at = |&nu: &f64| {
            let x = p.x_of(nu, tier);
            let (w, dw) = faddeeva::w(Complex64::new(x, p.y), tier);
            [x, w.re, w.im, dw.re, -dw.im]
        };
        grid.iter().map(at).collect()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(512))]

        /// The blocks hold w and w′ of `faddeeva::w` at every point, bitwise, in every region;
        /// without the derivatives, w is the same.
        #[test]
        fn blocks_hold_the_kernel_bitwise((p, grid) in case()) {
            for tier in TIERS {
                let expected = pointwise(&grid, &p, tier);
                prop_assert_eq!(&collect::<true>(&grid, &p, tier), &expected, "{:?}", tier);
                let values: Vec<_> = expected.iter().map(|v| [v[0], v[1], v[2], 0.0, 0.0]).collect();
                prop_assert_eq!(&collect::<false>(&grid, &p, tier), &values, "{:?}", tier);
            }
        }

        /// σ is A·(r K + m L), and a derivative a F + (b + c x) F_x + d F_y + A (r′ K + m′ L),
        /// with F = r K + m L and its derivatives by the Cauchy–Riemann equations: to 1e-14 of
        /// the sum of the terms' sizes. σ is bitwise the same with and without the derivatives.
        #[test]
        fn terms_follow_the_formula((p, grid) in case()) {
            let mixed = MixedProfile::new(p, &MIXING, None);
            let (r, m, amplitude) = (MIXING.r, MIXING.m, p.amplitude);
            let [a, b, c, d] = [0.3, -1.7, 0.9, 2.2].map(|v| v * amplitude);
            let plain = Coefficients::with(a, b, c, d, p.y);
            for tier in TIERS {
                for [dr, dm] in [[0.0; 2], MIXING.temperature, MIXING.pressure] {
                    let n = grid.len();
                    let coefficients = [mixed.coefficients(&plain, [dr, dm])];
                    let (mut alone, mut out, mut row) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                    add_mixed_values(&grid, &mixed, tier, &mut alone);
                    add_mixed_values_and_derivatives(&grid, &mixed, &coefficients, tier, &mut out, &mut [&mut row], |_, _| ());
                    prop_assert_eq!(&alone, &out, "{:?}", tier);
                    for (i, [x, k, l, kx, ky]) in pointwise(&grid, &p, tier).into_iter().enumerate() {
                        let terms = [amplitude * r * k, amplitude * m * l];
                        let size: f64 = terms.iter().map(|t| t.abs()).sum();
                        let sum: f64 = terms.iter().sum();
                        prop_assert!((out[i] - sum).abs() <= 1e-14 * size, "{:?}: σ at x = {}", tier, x);
                        let (fx, fy) = ([r * kx, -m * ky], [r * ky, m * kx]);
                        let terms = [
                            a * r * k, a * m * l,
                            b * fx[0], b * fx[1], c * x * fx[0], c * x * fx[1],
                            d * fy[0], d * fy[1],
                            amplitude * dr * k, amplitude * dm * l,
                        ];
                        let size: f64 = terms.iter().map(|t| t.abs()).sum();
                        let sum: f64 = terms.iter().sum();
                        prop_assert!((row[i] - sum).abs() <= 1e-14 * size, "{:?}: ∂σ at x = {}", tier, x);
                    }
                }
            }
        }

        /// With either taper, σ is T·A F and a derivative T times the one without it, plus
        /// b F ∂T/∂x, to 1e-14 of the sum of the terms' sizes; and the adjoint sums give the same
        /// derivative.
        #[test]
        fn the_taper_multiplies_the_terms((p, grid) in case(), seed in 0..1000u64, squared: bool) {
            // Far enough that u² stays below 1 for the whole grid.
            let reach = grid.iter().map(|nu| (nu - p.nu0 - p.shift).abs()).fold(0.0, f64::max);
            let cutoff = 1.25 * reach + 1e-3;
            let kind = if squared { Taper::Squared } else { Taper::Linear };
            let mixed = MixedProfile::new(p, &MIXING, Some(kind(cutoff)));
            let plain = MixedProfile::new(p, &MIXING, None);
            let [a, b, c, d] = [0.3, -1.7, 0.9, 2.2].map(|v| v * p.amplitude);
            let c = plain.coefficients(&Coefficients::with(a, b, c, d, p.y), MIXING.temperature);
            let n = grid.len();
            for tier in TIERS {
                let run = |p: &MixedProfile| {
                    let (mut out, mut row) = (vec![0.0; n], vec![0.0; n]);
                    add_mixed_values_and_derivatives(&grid, p, &[c], tier, &mut out, &mut [&mut row], |_, _| ());
                    (out, row)
                };
                let (out, row) = run(&mixed);
                let mut alone = vec![0.0; n];
                add_mixed_values(&grid, &mixed, tier, &mut alone);
                prop_assert_eq!(&alone, &out);
                let g: Vec<f64> = (0..n as u64).map(|i| ((i * 31 + seed) % 17) as f64 - 8.3).collect();
                let (mut forward, mut total) = (0.0, 0.0);
                for (i, [x, k, l, kx, ky]) in pointwise(&grid, &p, tier).into_iter().enumerate() {
                    let u = x / (cutoff * p.inv_width);
                    let rest = 1.0 - u * u;
                    let u_x = 1.0 / (cutoff * p.inv_width);
                    let (t, t_x) = if squared {
                        (rest * rest, -4.0 * u * rest * u_x)
                    } else {
                        (rest, -2.0 * u * u_x)
                    };
                    let [f_k, f_l] = [MIXING.r * k, MIXING.m * l];
                    let (sum, size) = (f_k + f_l, f_k.abs() + f_l.abs());
                    let error = (out[i] - p.amplitude * sum * t).abs();
                    prop_assert!(error <= 1e-14 * p.amplitude * size, "{:?}: σ at x = {}", tier, x);
                    let terms = [
                        c.k * k, c.l * l,
                        c.k_x[0] * kx, c.k_x[1] * x * kx, c.k_y[0] * ky, c.k_y[1] * x * ky,
                    ].map(|v| v * t);
                    let extra = b * sum * t_x;
                    let sizes = terms.iter().map(|v| v.abs()).sum::<f64>() + (b * size * t_x).abs();
                    // T near the cutoff: 1 − u² to a rounding error of 1.
                    let sizes = sizes / rest;
                    let error = (row[i] - terms.iter().sum::<f64>() - extra).abs();
                    prop_assert!(error <= 1e-14 * sizes, "{:?}: ∂σ at x = {}", tier, x);
                    forward += g[i] * row[i];
                    total += (g[i] * sizes).abs();
                }
                let adjoint = c.dot(&mixed_adjoint_sums(&grid, &g, &mixed, tier));
                prop_assert!((adjoint - forward).abs() <= 1e-12 * total, "{:?}: {} {}", tier, adjoint, forward);
            }
        }

        /// The adjoint sums are the sums of the points' terms in grid order, bitwise.
        #[test]
        fn mixed_adjoint_sums_equal_pointwise_sums((p, grid) in case(), seed in 0..1000u64) {
            let g: Vec<f64> = (0..grid.len() as u64)
                .map(|i| ((i * 31 + seed) % 17) as f64 - 8.3)
                .collect();
            for tier in TIERS {
                let mut expected = [0.0; 7];
                for ([x, k, l, kx, ky], g) in pointwise(&grid, &p, tier).into_iter().zip(&g) {
                    for (s, t) in expected.iter_mut().zip([g * k, g * l, g * kx, g * kx * x, g * ky, g * ky * x]) {
                        *s += t;
                    }
                }
                let mixed = MixedProfile::new(p, &MIXING, None);
                prop_assert_eq!(mixed_adjoint_sums(&grid, &g, &mixed, tier), expected, "{:?}", tier);
            }
        }
    }
}
