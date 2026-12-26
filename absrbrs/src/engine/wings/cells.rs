//! The cells of a grid, and the passes between their nodes and the grid points.
//!
//! The leaves are [`LEAF`] grid points each, and a cell of level ℓ is 2^ℓ leaves: ranges of grid
//! indices, so that the grid need not be uniform. On each cell a sum of line wings is a polynomial
//! of degree P − 1, given by its values at the P Chebyshev nodes of the cell's interval ([first
//! point, last point]). [`Cells::down`] adds the polynomials of all cells to the grid points, from
//! the largest cells to the smallest; [`Cells::up`] is its transpose.
//!
//! A polynomial is evaluated from its Chebyshev coefficients at each point's own place in the cell,
//! not with weights tabulated for a uniform grid: the grids of real calls are uniform to rounding
//! only, and at 10⁻⁴ cm⁻¹ per point that is 10⁻⁹ of a leaf.

use std::cell::RefCell;
use std::ops::Range;

use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use crate::cpu::{Cpu, cpu_fn};

/// The grid points of a leaf. A line is evaluated at the points of about three leaves around its
/// centre and of the two that its window cuts, and at P nodes in each of its far cells: from 16 to
/// 48 points the total is nearly the same.
pub(crate) const LEAF: usize = 32;

/// The values of a block of sums: a block is added to other sums only if a line wrote to it.
const BLOCK: usize = 32;

/// The P Chebyshev nodes of the first kind on [−1, 1], in increasing order, and the matrix that
/// takes values at them to coefficients: those of the powers of t up to P = [`POWERS`], and those
/// of the Chebyshev polynomials beyond. The powers are half the work, but their coefficients are up
/// to (1 + √2)^(P − 1) times the values: 2 × 10⁴ for P = 12, whose rounding is nothing on the Fast
/// tier, and 6 × 10⁸ for P = 24.
pub(crate) struct Nodes<const P: usize> {
    pub t: [f64; P],
    /// `[j][k]`: the part of the value at node k in the coefficient of tʲ or T_j.
    to_coefficients: [[f64; P]; P],
}

/// The most nodes whose polynomials are evaluated by the powers of t.
const POWERS: usize = 12;

impl<const P: usize> Nodes<P> {
    pub fn new() -> Nodes<P> {
        let angle = |k: usize| std::f64::consts::PI * (2 * k + 1) as f64 / (2 * P) as f64;
        // T_j(−cos a) = (−1)^j cos(j a).
        let mut to_coefficients: [[f64; P]; P] = std::array::from_fn(|j| {
            std::array::from_fn(|k| {
                let c = if j == 0 { 1.0 } else { 2.0 } / P as f64;
                let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
                // j (2k + 1) reduced to one turn, 4P steps, so that the angle is exact.
                let steps = (j * (2 * k + 1)) % (4 * P);
                c * sign * (std::f64::consts::PI * steps as f64 / (2 * P) as f64).cos()
            })
        });
        if P <= POWERS {
            // The coefficients of T_j by T_j = 2t T_j₋₁ − T_j₋₂: integers.
            let mut powers = [[0.0; P]; P];
            powers[0][0] = 1.0;
            powers[1][1] = 1.0;
            for j in 2..P {
                for i in 0..P {
                    let below = if i > 0 {
                        2.0 * powers[j - 1][i - 1]
                    } else {
                        0.0
                    };
                    powers[j][i] = below - powers[j - 2][i];
                }
            }
            let chebyshev = to_coefficients;
            to_coefficients = std::array::from_fn(|i| {
                std::array::from_fn(|k| (0..P).map(|j| powers[j][i] * chebyshev[j][k]).sum())
            });
        }
        Nodes {
            t: std::array::from_fn(|k| -angle(k).cos()),
            to_coefficients,
        }
    }

    /// Where the nodes are in the interval of half the width `half` about `middle`.
    #[inline(always)]
    fn places<C: Cpu>(&self, middle: f64, half: f64) -> [f64; P] {
        let mut places = self.t;
        for t in &mut places {
            *t = C::fma(half, *t, middle);
        }
        places
    }

    /// The coefficients of the polynomial with the values `values` at the nodes.
    #[inline(always)]
    fn coefficients<C: Cpu>(&self, values: &[f64; P]) -> [f64; P] {
        // Σ_k by the columns k of the matrix would read it across its rows: in rows, with one lane
        // per node, the sum is over the lanes at the end.
        let mut c = [0.0; P];
        for (c, row) in c.iter_mut().zip(&self.to_coefficients) {
            *c = dot::<C, P>(row, values);
        }
        c
    }

    /// The transpose of [`coefficients`](Self::coefficients): the weights of the nodes, added to
    /// `weights`, from those of the coefficients.
    #[inline(always)]
    fn add_transposed<C: Cpu>(&self, moments: &[f64; P], weights: &mut [f64]) {
        let weights = &mut weights[..P];
        for (m, row) in moments.iter().zip(&self.to_coefficients) {
            for (w, r) in weights.iter_mut().zip(row) {
                *w = C::fma(*m, *r, *w);
            }
        }
    }
}

/// Σ aₖ bₖ in four interleaved partial sums, so that the loop vectorises.
#[inline(always)]
fn dot<C: Cpu, const P: usize>(a: &[f64; P], b: &[f64; P]) -> f64 {
    let mut lanes = [0.0; 4];
    for (a, b) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for i in 0..4 {
            lanes[i] = C::fma(a[i], b[i], lanes[i]);
        }
    }
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

/// Adds the polynomial with the coefficients `c` to `out[i]` at each of the `LANES` points `t`: by
/// Horner's rule up to P = [`POWERS`], and by Clenshaw's recurrence for Chebyshev polynomials
/// beyond.
#[cfg_attr(absrbrs_check_vectorised, inline(never))]
#[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
fn add_polynomial<C: Cpu, const P: usize, const LANES: usize>(
    c: &[f64; P],
    t: &[f64; LANES],
    out: &mut [f64; LANES],
) {
    if P <= POWERS {
        let mut sum = [c[P - 1]; LANES];
        for c in c[..P - 1].iter().rev() {
            for i in 0..LANES {
                sum[i] = C::fma(sum[i], t[i], *c);
            }
        }
        for i in 0..LANES {
            out[i] += sum[i];
        }
        return;
    }
    let (mut b1, mut b2) = ([0.0; LANES], [0.0; LANES]);
    for j in (1..P).rev() {
        for i in 0..LANES {
            let b0 = C::fma(2.0 * t[i], b1[i], c[j] - b2[i]);
            b2[i] = b1[i];
            b1[i] = b0;
        }
    }
    for i in 0..LANES {
        out[i] += C::fma(t[i], b1[i], c[0] - b2[i]);
    }
}

/// Adds Σᵢ gᵢ tᵢʲ (or gᵢ T_j(tᵢ)) to `moments[j]`: the transpose of [`add_polynomial`].
#[cfg_attr(absrbrs_check_vectorised, inline(never))]
#[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
fn add_moments<C: Cpu, const P: usize, const LANES: usize>(
    g: &[f64; LANES],
    t: &[f64; LANES],
    moments: &mut [f64; P],
) {
    // Σᵢ aᵢ in four interleaved partial sums, so that the loop vectorises.
    let sum = |a: &[f64; LANES]| {
        let mut quarters = [0.0; 4];
        for a in a.chunks_exact(4) {
            for i in 0..4 {
                quarters[i] += a[i];
            }
        }
        (quarters[0] + quarters[1]) + (quarters[2] + quarters[3])
    };
    if P <= POWERS {
        // gᵢ tᵢʲ, in an array for each j: with one array that is multiplied in place, LLVM unrolls
        // the loop into scalars on aarch64.
        let mut powers = [[0.0; LANES]; P];
        powers[0] = *g;
        moments[0] += sum(g);
        for j in 1..P {
            let (below, above) = powers.split_at_mut(j);
            let (below, above) = (&below[j - 1], &mut above[0]);
            for i in 0..LANES {
                above[i] = below[i] * t[i];
            }
            moments[j] += sum(above);
        }
        return;
    }
    // gᵢ T_j(tᵢ), by the recurrence of T_j.
    let mut a = *g;
    let mut b: [f64; LANES] = std::array::from_fn(|i| g[i] * t[i]);
    for m in moments.iter_mut() {
        *m += sum(&a);
        for i in 0..LANES {
            let next = C::fma(2.0 * t[i], b[i], -a[i]);
            a[i] = b[i];
            b[i] = next;
        }
    }
}

/// A part of a range of leaves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Cover {
    /// A cell, by its level and its index: evaluated at its nodes.
    Cell(usize, usize),
    /// A leaf, evaluated at its grid points.
    Leaf(usize),
}

/// The cells of one level.
struct Level {
    /// The middle of each cell's interval, cm⁻¹.
    mid: Vec<f64>,
    /// Half its width.
    half: Vec<f64>,
}

/// The cells of a grid, for sums with `p` nodes per cell.
pub(crate) struct Cells<'a> {
    pub grid: &'a [f64],
    /// The nodes per cell, P: 12 or 24 ([`with_nodes`]).
    pub p: usize,
    /// The width of the narrowest leaf, cm⁻¹.
    pub narrowest: f64,
    levels: Vec<Level>,
}

/// Evaluates `$body` with `$nodes` bound to the nodes of `$p` = 12 or 24, one copy for each; and
/// with the constants `$k` and `$n`, if they are given: the number of coefficients of a source's
/// series that goes with them (`sources`), up to (H/D)¹⁶ and (H/D)³², and that of the nodes.
macro_rules! with_nodes {
    ($p:expr, |$nodes:ident| $body:expr) => {
        $crate::engine::wings::cells::with_nodes!($p, |$nodes, _K, _P| $body)
    };
    ($p:expr, |$nodes:ident, $k:ident, $n:ident| $body:expr) => {{
        use std::sync::OnceLock;
        use $crate::engine::wings::cells::Nodes;
        static FAST: OnceLock<Nodes<12>> = OnceLock::new();
        static ACCURATE: OnceLock<Nodes<24>> = OnceLock::new();
        if $p == 12 {
            const $k: usize = 20;
            const $n: usize = 12;
            let $nodes = FAST.get_or_init(Nodes::new);
            $body
        } else {
            debug_assert_eq!($p, 24);
            const $k: usize = 36;
            const $n: usize = 24;
            let $nodes = ACCURATE.get_or_init(Nodes::new);
            $body
        }
    }};
}
pub(crate) use with_nodes;

impl<'a> Cells<'a> {
    /// The cells of `grid` (not empty, strictly increasing) with `p` nodes, up to the largest that
    /// can be a far cell of a line whose window is `cutoff` wide on each side.
    pub fn new(grid: &'a [f64], p: usize, cutoff: f64) -> Cells<'a> {
        let mut levels: Vec<Level> = Vec::new();
        for level in 0.. {
            let size = LEAF << level;
            let ends = |c: &[f64]| (c[0], c[c.len() - 1]);
            let (mid, half): (Vec<f64>, Vec<f64>) = grid
                .chunks(size)
                .map(ends)
                .map(|(lo, hi)| (lo + 0.5 * (hi - lo), 0.5 * (hi - lo)))
                .unzip();
            // A cell of the next level is at least as wide as each of its halves; beyond W/2 none
            // is both inside the window and its own width from the centre.
            let done = mid.len() == 1 || half.iter().all(|h| 4.0 * h > cutoff);
            levels.push(Level { mid, half });
            if done {
                break;
            }
        }
        let leaves: &Vec<f64> = &levels[0].half;
        let whole = &leaves[..(grid.len() / LEAF).max(1)];
        Cells {
            grid,
            p,
            narrowest: 2.0 * whole.iter().copied().fold(f64::INFINITY, f64::min),
            levels,
        }
    }

    /// The number of leaves.
    pub fn n_leaves(&self) -> usize {
        self.levels[0].mid.len()
    }

    /// The highest level.
    pub fn top(&self) -> usize {
        self.levels.len() - 1
    }

    /// The width of the widest cell of `level`, cm⁻¹.
    pub fn widest(&self, level: usize) -> f64 {
        2.0 * self.levels[level].half.iter().copied().fold(0.0, f64::max)
    }

    /// The first and the last point of the cell `c` of level `level`, cm⁻¹ (to rounding), its
    /// middle and half its width.
    #[inline(always)]
    pub fn cell(&self, level: usize, c: usize) -> (f64, f64) {
        let l = &self.levels[level];
        (l.mid[c], l.half[c])
    }

    /// The grid points of the leaf `q`.
    #[inline(always)]
    pub fn leaf(&self, q: usize) -> Range<usize> {
        q * LEAF..self.grid.len().min((q + 1) * LEAF)
    }

    /// The largest cells in the leaves `leaves` whose width is at most `smooth`, or their distance
    /// from the interval `low`..`high`; and the leaves that are in none, all in order.
    pub fn cover(
        &self,
        leaves: Range<usize>,
        [low, high]: [f64; 2],
        smooth: f64,
    ) -> impl Iterator<Item = Cover> {
        let to_end = leaves.end == self.n_leaves();
        let fits = move |level: usize, q: usize| {
            let size = 1usize << level;
            if q & (size - 1) != 0 || (q + size > leaves.end && !to_end) {
                return false;
            }
            let (mid, half) = self.cell(level, q >> level);
            let distance = (low - (mid + half)).max((mid - half) - high);
            2.0 * half <= distance.max(smooth)
        };
        let (mut q, mut level) = (leaves.start, 0);
        std::iter::from_fn(move || {
            if q >= leaves.end {
                return None;
            }
            // If a cell fits, so does its first half: the largest one is found from the last.
            if fits(level, q) {
                while level < self.top() && fits(level + 1, q) {
                    level += 1;
                }
            } else {
                while level > 0 {
                    level -= 1;
                    if fits(level, q) {
                        break;
                    }
                }
                // The last leaf can have fewer points than nodes.
                if level == 0 && !(fits(0, q) && self.leaf(q).len() > self.p) {
                    q += 1;
                    return Some(Cover::Leaf(q - 1));
                }
            }
            let part = if level == 0 && self.leaf(q).len() <= self.p {
                Cover::Leaf(q)
            } else {
                Cover::Cell(level, q >> level)
            };
            q += 1 << level;
            Some(part)
        })
    }

    /// The nodes of the cell `c` of `level`, relative to `origin`.
    #[inline(always)]
    pub fn nodes_from<C: Cpu, const P: usize>(
        &self,
        nodes: &Nodes<P>,
        level: usize,
        c: usize,
        origin: f64,
    ) -> [f64; P] {
        let (mid, half) = self.cell(level, c);
        nodes.places::<C>(mid - origin, half)
    }

    /// The layout of sums that hold the grid points `points` and more.
    pub fn layout(&self, points: &Range<usize>) -> Layout {
        let top = self.top();
        let size = LEAF << top;
        let tops = points.start / size..points.end.div_ceil(size).max(points.start / size);
        let fine = (tops.start * size).min(self.grid.len())..(tops.end * size).min(self.grid.len());
        // Each part starts at a new block.
        let mut len = fine.len().next_multiple_of(BLOCK);
        let levels = (0..=top)
            .map(|l| {
                let n = self.levels[l].mid.len();
                let cells = (tops.start << (top - l)).min(n)..(tops.end << (top - l)).min(n);
                let base = len;
                len += (cells.len() * self.p).next_multiple_of(BLOCK);
                (cells, base)
            })
            .collect();
        Layout {
            fine,
            levels,
            p: self.p,
            len,
        }
    }

    /// Adds the polynomials of the cells above the leaves of `sums` (laid out by `layout`) to the
    /// nodes of the leaves ([`leaf_sums`](Self::leaf_sums) is the rest). The sums at the nodes
    /// above are zero then.
    pub fn down(&self, layout: &Layout, sums: &mut [f64], parallel: bool) {
        with_nodes!(self.p, |nodes| self
            .down_with(nodes, layout, sums, parallel))
    }

    fn down_with<const P: usize>(
        &self,
        nodes: &Nodes<P>,
        layout: &Layout,
        sums: &mut [f64],
        parallel: bool,
    ) {
        for level in (1..=self.top()).rev() {
            let (cells, base) = &layout.levels[level];
            let (children, below) = &layout.levels[level - 1];
            let (lower, upper) = sums.split_at_mut(*base);
            let parents = &mut upper[..cells.len() * P];
            let lower = &mut lower[*below..*below + children.len() * P];
            let work = |(i, (parent, out)): (usize, (&mut [f64], &mut [f64]))| {
                let c = cells.start + i;
                cell_down(self, nodes, level, c, parent, out);
            };
            if parallel {
                let pairs = parents.par_chunks_mut(P).zip(lower.par_chunks_mut(2 * P));
                pairs.enumerate().with_min_len(64).for_each(work);
            } else {
                let pairs = parents.chunks_mut(P).zip(lower.chunks_mut(2 * P));
                pairs.enumerate().for_each(work);
            }
        }
    }

    /// The sums of a leaf at its grid points: those there, `fine`, plus the polynomial of the sums
    /// at its P nodes, `at_nodes`, into `out`. Both are zero then.
    #[inline(always)]
    pub fn leaf_sums<C: Cpu, const P: usize>(
        &self,
        nodes: &Nodes<P>,
        q: usize,
        at_nodes: &mut [f64],
        fine: &mut [f64],
        out: &mut [f64],
    ) {
        let coefficients = nodes.coefficients::<C>((&*at_nodes).try_into().expect("P nodes"));
        at_nodes.fill(0.0);
        let place = self.leaf_places(q);
        let grid = &self.grid[self.leaf(q)];
        // All leaves but the last are LEAF points.
        if let (Ok(grid), Ok(fine), Ok(out)) = (
            <&[f64; LEAF]>::try_from(grid),
            <&mut [f64; LEAF]>::try_from(&mut *fine),
            <&mut [f64; LEAF]>::try_from(&mut *out),
        ) {
            let t = grid.map(place);
            *out = *fine;
            *fine = [0.0; LEAF];
            add_polynomial::<C, P, LEAF>(&coefficients, &t, out);
            return;
        }
        for ((nu, fine), out) in grid.iter().zip(fine).zip(out) {
            let mut sum = [*fine];
            add_polynomial::<C, P, 1>(&coefficients, &[place(*nu)], &mut sum);
            (*out, *fine) = (sum[0], 0.0);
        }
    }

    /// The transpose of [`down`](Self::down), for the whole grid: the weights of every node, after
    /// those of the grid points at the start of `weights`, laid out by `layout`. Those of the nodes
    /// must be zero.
    pub fn up(&self, layout: &Layout, weights: &mut [f64]) {
        with_nodes!(self.p, |nodes| up(self, nodes, layout, weights))
    }

    #[inline(always)]
    fn up_with<C: Cpu, const P: usize>(
        &self,
        nodes: &Nodes<P>,
        layout: &Layout,
        weights: &mut [f64],
    ) {
        let (cells, base) = &layout.levels[0];
        let (fine, upper) = weights.split_at_mut(*base);
        let fine = &fine[..layout.fine.len()];
        let leaves = upper[..cells.len() * P].chunks_exact_mut(P);
        for ((q, out), g) in cells.clone().zip(leaves).zip(fine.chunks(LEAF)) {
            let place = self.leaf_places(q);
            let grid = &self.grid[self.leaf(q)];
            let mut moments = [0.0; P];
            for (grid, g) in grid.chunks(LEAF).zip(g.chunks(LEAF)) {
                let (mut t, mut weights) = ([0.0; LEAF], [0.0; LEAF]);
                for (i, (&nu, &g)) in grid.iter().zip(g).enumerate() {
                    t[i] = place(nu);
                    weights[i] = g;
                }
                add_moments::<C, P, LEAF>(&weights, &t, &mut moments);
            }
            nodes.add_transposed::<C>(&moments, out);
        }
        for level in 1..=self.top() {
            let (cells, base) = &layout.levels[level];
            let (children, below) = &layout.levels[level - 1];
            let (lower, upper) = weights.split_at_mut(*base);
            let lower = &lower[*below..*below + children.len() * P];
            let parents = upper[..cells.len() * P].chunks_exact_mut(P);
            for ((c, out), halves) in cells.clone().zip(parents).zip(lower.chunks(2 * P)) {
                let mut moments = [0.0; P];
                for (k, g) in halves.chunks_exact(P).enumerate() {
                    let t = self.places::<C, P>(nodes, level, c, 2 * c + k);
                    let g = g.try_into().expect("P nodes");
                    add_moments::<C, P, P>(g, &t, &mut moments);
                }
                nodes.add_transposed::<C>(&moments, out);
            }
        }
    }

    /// The places of the nodes of the cell `child` of level `level` − 1 in the cell `c` of `level`,
    /// −1 to 1.
    #[inline(always)]
    fn places<C: Cpu, const P: usize>(
        &self,
        nodes: &Nodes<P>,
        level: usize,
        c: usize,
        child: usize,
    ) -> [f64; P] {
        let (mid, half) = self.cell(level, c);
        let (child_mid, child_half) = self.cell(level - 1, child);
        // A cell above the leaves has two points at least, unless it is a leaf alone.
        let inverse = if half > 0.0 { 1.0 / half } else { 0.0 };
        let (at, scale) = ((child_mid - mid) * inverse, child_half * inverse);
        nodes.places::<C>(at, scale)
    }

    /// The place of a grid point in the leaf `q`, −1 to 1 (0 in a leaf of one point).
    #[inline(always)]
    fn leaf_places(&self, q: usize) -> impl Fn(f64) -> f64 + use<> {
        let (mid, half) = self.cell(0, q);
        let inverse = if half > 0.0 { 1.0 / half } else { 0.0 };
        move |nu| (nu - mid) * inverse
    }
}

cpu_fn! {
    /// Adds the polynomial of the cell `c` of `level`, whose sums at its nodes are `parent`, to the
    /// sums at the nodes of its halves, `out`. The parent's are zero then.
    fn cell_down<C>[const P: usize][P](
        cells: &Cells<'_>,
        nodes: &Nodes<P>,
        level: usize,
        c: usize,
        parent: &mut [f64],
        out: &mut [f64],
    ) {
        let coefficients = nodes.coefficients::<C>((&*parent).try_into().expect("P nodes"));
        parent.fill(0.0);
        for (k, out) in out.chunks_exact_mut(P).enumerate() {
            let t = cells.places::<C, P>(nodes, level, c, 2 * c + k);
            let out = out.try_into().expect("P nodes");
            add_polynomial::<C, P, P>(&coefficients, &t, out);
        }
    }
}

cpu_fn! {
    /// [`Cells::up`] for P nodes.
    fn up<C>[const P: usize][P](
        cells: &Cells<'_>,
        nodes: &Nodes<P>,
        layout: &Layout,
        weights: &mut [f64],
    ) {
        cells.up_with::<C, P>(nodes, layout, weights);
    }
}

cpu_fn! {
    /// Adds each of `from` to that of `to`.
    pub(super) fn add_all<C>(to: &mut [f64], from: &[f64]) {
        for (t, f) in to.iter_mut().zip(from) {
            *t += f;
        }
    }
}

/// Where the sums of a range of the grid are in one array: the grid points, then the nodes of each
/// level's cells. The range is a whole number of cells of the highest level.
#[derive(Clone, Debug, Default)]
pub(crate) struct Layout {
    /// The grid points.
    pub fine: Range<usize>,
    /// The cells of each level, and where their nodes start.
    pub levels: Vec<(Range<usize>, usize)>,
    p: usize,
    pub len: usize,
}

impl Layout {
    /// Where the nodes of the cell `c` of `level` are.
    #[inline(always)]
    pub fn cell(&self, level: usize, c: usize) -> usize {
        let (cells, base) = &self.levels[level];
        base + (c - cells.start) * self.p
    }

    /// Where each part of sums laid out by `from`, whose range is inside this one's, starts in them
    /// and in sums laid out by this: the grid points, then each level.
    fn parts(&self, from: &Layout) -> impl Iterator<Item = (Range<usize>, usize)> {
        let fine = (
            0..from.fine.len(),
            from.fine.start.max(self.fine.start) - self.fine.start,
        );
        let levels = from.levels.iter().zip(&self.levels);
        std::iter::once(fine).chain(levels.map(|((cells, base), (own, to))| {
            let len = cells.len() * self.p;
            (
                *base..*base + len,
                to + (cells.start.max(own.start) - own.start) * self.p,
            )
        }))
    }
}

/// The sums of some lines at the grid points and nodes of a layout: one array for σ and one for
/// each of its derivatives.
pub(crate) struct Sums {
    pub layout: Layout,
    /// Each at least as long as the layout.
    pub values: Vec<Vec<f64>>,
    /// The blocks of the arrays that can hold something else than zeros.
    written: Vec<bool>,
}

thread_local! {
    /// Arrays of zeros of finished sums. New ones for every condition would cost a page fault per
    /// 512 values, in all as much as the additions to them.
    static SPARE: RefCell<Vec<Vec<f64>>> = const { RefCell::new(Vec::new()) };
}

/// The most values that a thread keeps in [`SPARE`]: 64 MiB.
const SPARE_LEN: usize = 1 << 23;

/// `len` zeros or more: the shortest spare array that has them, or else the longest one made
/// longer. A thread so has as many arrays as it needed at once, however the lengths of its sums
/// differ.
fn zeros(len: usize) -> Vec<f64> {
    if len == 0 {
        return Vec::new();
    }
    let spare = SPARE.with_borrow_mut(|spare| {
        let lengths = spare.iter().map(Vec::len).enumerate();
        let enough = lengths.clone().filter(|(_, l)| *l >= len);
        let shortest = enough.min_by_key(|(_, l)| *l);
        let (i, _) = shortest.or_else(|| lengths.max_by_key(|(_, l)| *l))?;
        Some(spare.swap_remove(i))
    });
    match spare {
        Some(mut values) => {
            values.resize(len.max(values.len()), 0.0);
            values
        }
        None => vec![0.0; len],
    }
}

impl Drop for Sums {
    /// Keeps the arrays, if they are all zeros ([`is_zero_again`](Sums::is_zero_again),
    /// [`take`](Sums::take)).
    fn drop(&mut self) {
        if self.written.contains(&true) {
            return;
        }
        // The thread may be at its end.
        let _ = SPARE.try_with(|spare| {
            let mut spare = spare.borrow_mut();
            for values in self.values.drain(..) {
                let kept: usize = spare.iter().map(Vec::len).sum();
                if !values.is_empty() && kept + values.len() <= SPARE_LEN {
                    spare.push(values);
                }
            }
        });
    }
}

/// Blocks next to each other that a part of some sums wrote to: where they are in the part, and
/// where they start in the whole.
type Run = (Range<usize>, usize);

impl Sums {
    /// Zeros for `n` quantities, laid out by `layout`.
    pub fn new(layout: Layout, n: usize) -> Sums {
        Sums {
            values: (0..n).map(|_| zeros(layout.len)).collect(),
            written: vec![false; layout.len.div_ceil(BLOCK)],
            layout,
        }
    }

    /// Makes sums that are all zero those of `layout`.
    pub fn lay_out(&mut self, layout: Layout) {
        if self.written.len() * BLOCK < layout.len {
            *self = Sums::new(layout, self.values.len());
        } else {
            self.layout = layout;
        }
    }

    /// Forgets what was written: every sum must be zero again.
    pub fn is_zero_again(&mut self) {
        debug_assert!(self.values.iter().flatten().all(|v| *v == 0.0));
        self.written.fill(false);
    }

    /// Marks `len` values from `place` on as written.
    #[inline(always)]
    pub fn write(&mut self, place: usize, len: usize) {
        for b in &mut self.written[place / BLOCK..(place + len).div_ceil(BLOCK)] {
            *b = true;
        }
    }

    /// The runs of the blocks that were written, for sums laid out by `whole`, in order. Nothing is
    /// marked as written after it.
    fn runs(&mut self, whole: &Layout) -> Vec<Run> {
        let mut runs = Vec::new();
        for (from, to) in whole.parts(&self.layout) {
            let (mut b, end) = (from.start / BLOCK, from.end.div_ceil(BLOCK));
            while b < end {
                if !std::mem::take(&mut self.written[b]) {
                    b += 1;
                    continue;
                }
                let first = b;
                b += 1;
                while b < end && std::mem::take(&mut self.written[b]) {
                    b += 1;
                }
                let run = first * BLOCK..(b * BLOCK).min(from.end);
                runs.push((run.clone(), to + run.start - from.start));
            }
        }
        runs
    }

    /// Adds the sums `parts` of other lines, one after the other, and leaves zeros in them. Each
    /// one's range is inside this one's. On the threads of the pool that this runs in if
    /// `parallel`: the additions to each value are the same.
    pub fn take(&mut self, parts: &mut [Sums], parallel: bool) {
        let layout = &self.layout;
        if !parallel {
            for part in parts {
                let runs = part.runs(layout);
                for (whole, part) in self.values.iter_mut().zip(&mut part.values) {
                    for (run, to) in &runs {
                        let whole = &mut whole[*to..to + run.len()];
                        let part = &mut part[run.clone()];
                        add_all(whole, part);
                        part.fill(0.0);
                    }
                }
            }
            return;
        }
        let runs: Vec<Vec<Run>> = parts.iter_mut().map(|part| part.runs(layout)).collect();
        for (k, whole) in self.values.iter_mut().enumerate() {
            let pieces = whole.par_chunks_mut(256 * BLOCK).enumerate();
            pieces.for_each(|(i, piece)| {
                let (start, end) = (i * 256 * BLOCK, i * 256 * BLOCK + piece.len());
                for (part, runs) in parts.iter().zip(&runs) {
                    let first = runs.partition_point(|(run, to)| to + run.len() <= start);
                    for (run, to) in runs[first..].iter().take_while(|(_, to)| *to < end) {
                        let (a, b) = (start.max(*to), end.min(to + run.len()));
                        let from = &part.values[k][run.start + (a - to)..run.start + (b - to)];
                        add_all(&mut piece[a - start..b - start], from);
                    }
                }
            });
        }
        parts.par_iter_mut().zip(&runs).for_each(|(part, runs)| {
            for values in &mut part.values {
                for (run, _) in runs {
                    values[run.clone()].fill(0.0);
                }
            }
        });
    }
}
