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

use std::marker::PhantomData;

use super::{BLOCK, Coefficients, LineProfile, for_ranges};
use crate::faddeeva::accurate::Accurate;
use crate::faddeeva::composite::{self, Composite, fma, with_rational};
use crate::faddeeva::fast::Fast;
use crate::faddeeva::rational::Rational;
use crate::faddeeva::{Complex64, Tier};
use crate::state::Mixing;

/// One line's profile with its mixing.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MixedProfile {
    line: LineProfile,
    r: f64,
    m: f64,
    /// A r and A m.
    amplitudes: [f64; 2],
}

impl MixedProfile {
    pub(crate) fn new(line: LineProfile, mixing: &Mixing) -> MixedProfile {
        MixedProfile {
            line,
            r: mixing.r,
            m: mixing.m,
            amplitudes: [line.amplitude * mixing.r, line.amplitude * mixing.m],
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
        }
    }
}

/// The coefficients of a mixed line's derivative in one direction: ∂σ/∂θ = `k`·K + `l`·L +
/// (`k_x[0]` + `k_x[1]`·x)·K_x + (`k_y[0]` + `k_y[1]`·x)·K_y.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MixedCoefficients {
    k: f64,
    l: f64,
    k_x: [f64; 2],
    k_y: [f64; 2],
}

impl MixedCoefficients {
    /// The line's gᵀ ∂σ/∂θ from its adjoint sums ([`mixed_adjoint_sums`]).
    pub(crate) fn dot(&self, g: &[f64; 6]) -> f64 {
        self.k * g[0]
            + self.l * g[1]
            + self.k_x[0] * g[2]
            + self.k_x[1] * g[3]
            + self.k_y[0] * g[4]
            + self.k_y[1] * g[5]
    }
}

/// x, K, L, K_x and K_y at up to [`BLOCK`] points (K_x and K_y only if the path asked for them:
/// 0 otherwise).
pub(crate) struct WBlock {
    len: usize,
    x: [f64; BLOCK],
    k: [f64; BLOCK],
    l: [f64; BLOCK],
    k_x: [f64; BLOCK],
    k_y: [f64; BLOCK],
}

impl WBlock {
    fn new() -> WBlock {
        let zero = [0.0; BLOCK];
        WBlock {
            len: 0,
            x: zero,
            k: zero,
            l: zero,
            k_x: zero,
            k_y: zero,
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

    /// Adds A·(r K + m L) to the block's points in `out`, which starts at the block's first
    /// point.
    #[cfg_attr(absrbrs_check_vectorised, inline(never))]
    #[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
    fn mixed_values(&self, p: &MixedProfile, out: &mut [f64]) {
        let [ar, am] = p.amplitudes;
        // One bound for the slice and the arrays, so that the indexing below needs no check.
        let n = self.len.min(BLOCK);
        let out = &mut out[..n];
        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            out[i] = fma(ar, self.k[i], fma(am, self.l[i], out[i]));
        }
    }

    /// Adds the line's terms of a derivative to the block's points in `values`, which starts at
    /// the block's first point. A state row and a line parameter get the same terms, so that
    /// the sum over the lines of an offset is the sum of the single lines' terms.
    #[cfg_attr(absrbrs_check_vectorised, inline(never))]
    #[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
    pub(crate) fn mixed_terms(&self, c: &MixedCoefficients, values: &mut [f64]) {
        let c = *c;
        let n = self.len.min(BLOCK);
        let values = &mut values[..n];
        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            let x = self.x[i];
            let k_x = fma(c.k_x[1], x, c.k_x[0]) * self.k_x[i];
            let k_y = fma(fma(c.k_y[1], x, c.k_y[0]), self.k_y[i], k_x);
            values[i] += fma(c.k, self.k[i], fma(c.l, self.l[i], k_y));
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
    f: &mut dyn FnMut(usize, &WBlock),
) {
    match tier {
        Tier::Fast => for_blocks_on::<Fast, DERIVATIVE>(grid, p, f),
        Tier::Accurate => for_blocks_on::<Accurate, DERIVATIVE>(grid, p, f),
    }
}

/// [`for_blocks`] on the tier of `T`; a function of its own, as for [`super::add_values_on`].
#[inline(never)]
fn for_blocks_on<T: Composite, const DERIVATIVE: bool>(
    grid: &[f64],
    p: &LineProfile,
    f: &mut dyn FnMut(usize, &WBlock),
) {
    let y = p.y + 0.0;
    let mut block = WBlock::new();
    for_ranges::<T>(grid, p, y, |region, range| {
        let starts = range.clone().step_by(BLOCK);
        let blocks = starts.zip(grid[range].chunks(BLOCK));
        with_rational!(
            T,
            region,
            y,
            |r| {
                for (start, grid) in blocks {
                    rational_w(&r, p, grid, &mut block, Path::<T, DERIVATIVE>(PhantomData));
                    f(start, &block);
                }
            },
            {
                for (start, grid) in blocks {
                    let xs = grid.iter().map(|&nu| p.x_on::<T>(nu));
                    block.len = grid.len();
                    composite::w_in_region::<T, DERIVATIVE>(region, y, xs, |i, x, w, dw| {
                        block.set(i, x, w, dw)
                    });
                    f(start, &block);
                }
            }
        )
    });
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
        let (w, dw) = r.w::<DERIVATIVE>(x);
        block.set(i, x, w, dw);
    }
}

/// Adds the line's σ to `out` at each point of `grid` (the two have the same length).
pub(crate) fn add_mixed_values(grid: &[f64], p: &MixedProfile, tier: Tier, out: &mut [f64]) {
    for_blocks::<false>(grid, &p.line, tier, &mut |start, block| {
        block.mixed_values(p, &mut out[start..]);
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
        block.mixed_values(p, &mut out[start..]);
        for (row, c) in rows.iter_mut().zip(coefficients) {
            block.mixed_terms(c, &mut row[start..]);
        }
        more(start, block);
    });
}

/// The adjoint sums of a mixed line over the points `grid` of its window with the weights `g`:
/// Σ gᵢ times K, L, K_x, x K_x, K_y and x K_y, each in grid order.
pub(crate) fn mixed_adjoint_sums(grid: &[f64], g: &[f64], p: &LineProfile, tier: Tier) -> [f64; 6] {
    let mut s = [0.0; 6];
    for_blocks::<true>(grid, p, tier, &mut |start, b| {
        let n = b.len.min(BLOCK);
        for (i, &gi) in g[start..start + n].iter().enumerate() {
            let (gx, gy) = (gi * b.k_x[i], gi * b.k_y[i]);
            s[0] += gi * b.k[i];
            s[1] += gi * b.l[i];
            s[2] += gx;
            s[3] += gx * b.x[i];
            s[4] += gy;
            s[5] += gy * b.x[i];
        }
    });
    s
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
            let mixed = MixedProfile::new(p, &MIXING);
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

        /// The adjoint sums are the sums of the points' terms in grid order, bitwise.
        #[test]
        fn mixed_adjoint_sums_equal_pointwise_sums((p, grid) in case(), seed in 0..1000u64) {
            let g: Vec<f64> = (0..grid.len() as u64)
                .map(|i| ((i * 31 + seed) % 17) as f64 - 8.3)
                .collect();
            for tier in TIERS {
                let mut expected = [0.0; 6];
                for ([x, k, l, kx, ky], g) in pointwise(&grid, &p, tier).into_iter().zip(&g) {
                    for (s, t) in expected.iter_mut().zip([g * k, g * l, g * kx, g * kx * x, g * ky, g * ky * x]) {
                        *s += t;
                    }
                }
                prop_assert_eq!(mixed_adjoint_sums(&grid, &g, &p, tier), expected, "{:?}", tier);
            }
        }
    }
}
