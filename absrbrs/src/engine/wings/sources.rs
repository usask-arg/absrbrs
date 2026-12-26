//! Lines with their centres in one cell, seen from far away: one series for all of them.
//!
//! The *sources* are the cells of the grid again, now for the centres ν₀ of lines, and go on beyond
//! the ends of the grid. A source S has the sum of the series ([`crate::profile::Series`]) of its
//! lines about its middle. It serves the leaves that are at least [`FAR`] widths of S away and
//! inside the window of every line that S can hold, except those that its parent serves, whose
//! series holds the same lines. So each source has a stretch of leaves on each side beside those of
//! its parent, and a strip at the end of the windows, where the parent's lines no longer have all
//! their windows in common.
//!
//! A line belongs to the smallest source that is wide enough for its series
//! ([`Sources::level_of`]), and is evaluated by itself only at what that source does not serve.
//!
//! The lines come in the order of ν₀ (the mirror images in the opposite one). A source is therefore
//! complete when a line in the next one comes: its series is then evaluated where it serves, and
//! added to its parent's.

use std::ops::Range;

use super::cells::{Cells, Cover, LEAF, Layout, Nodes, Sums};
use super::list::Cursor;
use crate::cpu::{Cpu, cpu_fn};
use crate::faddeeva::Tier;
use crate::profile::{CONSTANT, LineProfile, Origin, Series};

/// The lines that a source of the lowest level holds, about: with fewer it costs more to evaluate
/// and shift its series than the lines save by it.
const LINES: f64 = 6.0;

/// The distance, in widths of a source, from which its series is used. With lines inside the
/// source, H/D is then at most 1/5.
const FAR: f64 = 2.0;

/// The interval of a source and the leaves that it and its ancestors serve.
#[derive(Clone, Debug)]
pub(super) struct Source {
    pub level: usize,
    /// Its index among the sources of its level: negative below the grid.
    pub cell: i64,
    low: f64,
    high: f64,
    /// The leaves that are far from it and in all windows: below it, and above it.
    pub far: [Range<usize>; 2],
}

impl Source {
    /// The origin of its series.
    pub fn origin(&self) -> Origin {
        let half = 0.5 * (self.high - self.low);
        Origin {
            at: self.low + half,
            length: half,
        }
    }

    /// Whether it serves any leaf.
    fn serves(&self) -> bool {
        self.far.iter().any(|f| !f.is_empty())
    }

    /// The leaves that it serves and its parent does not: up to two ranges on each side.
    fn served(&self, parent: Option<&Source>) -> [Range<usize>; 4] {
        let side = |k: usize| {
            let own = self.far[k].clone();
            match parent.map(|p| p.far[k].clone()).filter(|p| !p.is_empty()) {
                Some(p) => [own.start..p.start, p.end..own.end],
                None => [own.clone(), own.end..own.end],
            }
        };
        let [[a, b], [c, d]] = [side(0), side(1)];
        [a, b, c, d]
    }

    /// The parts of [`served`](Self::served): cells, and leaves near to the source.
    fn parts(&self, cells: &Cells<'_>, parent: Option<&Source>) -> impl Iterator<Item = Cover> {
        let ends = [self.low, self.high];
        let served = self.served(parent).into_iter();
        served.flat_map(move |leaves| cells.cover(leaves, ends, 0.0))
    }
}

/// The source of one level that the last line was in.
struct Level<const K: usize> {
    source: Option<Source>,
    cursors: [Cursor; 4],
    /// Forward, the series of its lines so far, one per output. Adjoint, one: the sums of the
    /// weights of what it serves times the powers of H/D.
    series: Vec<Series<K>>,
    /// Whether there is something in `series`.
    filled: bool,
}

/// The sources that the last line was in, one per level.
pub(super) struct Sources<'c, 'a, const K: usize> {
    cells: &'c Cells<'a>,
    cutoff: f64,
    /// The widths of the sources below and above the grid at level 0.
    beyond: [f64; 2],
    /// The lowest index of a series that can be other than 0.
    first: usize,
    /// The least width of a source, cm⁻¹, and the lowest level that has one so wide.
    least: f64,
    lowest: usize,
    levels: Vec<Level<K>>,
}

impl<'c, 'a, const K: usize> Sources<'c, 'a, K> {
    /// The sources on `cells` for lines with windows of `cutoff` on each side and `n_series`
    /// outputs, whose series are 0 below the index `first`. The lines are `spacing` apart, on
    /// average (cm⁻¹).
    pub fn new(
        cells: &'c Cells<'a>,
        cutoff: f64,
        n_series: usize,
        first: usize,
        spacing: f64,
    ) -> Self {
        let grid = cells.grid;
        let end = grid.len() - 1;
        let least = LINES * spacing;
        let mut lowest = 0;
        while lowest < cells.top() && cells.widest(lowest) < least {
            lowest += 1;
        }
        let beyond = [
            grid[LEAF.min(end)] - grid[0],
            grid[end] - grid[end - LEAF.min(end)],
        ];
        let level = |_| Level {
            source: None,
            cursors: [Cursor::new(grid); 4],
            series: vec![[0.0; K]; n_series],
            filled: false,
        };
        Sources {
            cells,
            cutoff,
            beyond,
            first,
            least,
            lowest,
            levels: (lowest..=cells.top()).map(level).collect(),
        }
    }

    /// The lower end of the source `q` of level 0: a grid point, or beyond the grid.
    fn edge(&self, q: i64) -> f64 {
        let grid = self.cells.grid;
        let n = self.cells.n_leaves() as i64;
        if q <= 0 {
            grid[0] + q as f64 * self.beyond[0]
        } else if q < n {
            grid[q as usize * LEAF - 1]
        } else {
            grid[grid.len() - 1] + (q - n) as f64 * self.beyond[1]
        }
    }

    /// The source of level 0 that holds ν₀ = `nu0`, whose index in the grid is `at` (the first
    /// point at or above it): from its lower end (not included, but for rounding) to its upper end.
    fn leaf(&self, nu0: f64, at: usize) -> i64 {
        let grid = self.cells.grid;
        let mut q = if at == grid.len() {
            let beyond = (nu0 - grid[at - 1]) / self.beyond[1];
            self.cells.n_leaves() as i64 + beyond as i64
        } else if nu0 < grid[0] {
            ((nu0 - grid[0]) / self.beyond[0]).floor() as i64
        } else {
            (at / LEAF) as i64
        };
        while nu0 < self.edge(q) {
            q -= 1;
        }
        while nu0 > self.edge(q + 1) {
            q += 1;
        }
        q
    }

    /// Goes to the sources that hold ν₀ = `nu0` (the index `at` in the grid), where the ν₀ of all
    /// calls are in order, up or down. `leave` is called for each level whose source is another one
    /// now, from the lowest up, before that.
    #[inline]
    pub fn advance(&mut self, nu0: f64, at: usize, mut leave: impl FnMut(&mut Self, usize)) {
        let q = self.leaf(nu0, at);
        for level in self.lowest..self.lowest + self.levels.len() {
            let cell = q >> level;
            if self.levels[level - self.lowest]
                .source
                .as_ref()
                .map(|s| s.cell)
                == Some(cell)
            {
                break;
            }
            leave(self, level);
            let source = self.source(level, cell);
            self.levels[level - self.lowest].source = Some(source);
        }
    }

    /// The source `cell` of `level`.
    fn source(&mut self, level: usize, cell: i64) -> Source {
        let (low, high) = (self.edge(cell << level), self.edge((cell + 1) << level));
        let away = FAR * (high - low);
        let grid = self.cells.grid;
        let [a, b, c, d] = &mut self.levels[level - self.lowest].cursors;
        // The leaves in all windows start with one whose first point is, and end before the first
        // with a point that is not. A leaf is far if all its points are.
        let whole = |n: usize| {
            if n == grid.len() {
                n.div_ceil(LEAF)
            } else {
                n / LEAF
            }
        };
        let below = {
            let start = a.seek(grid, high - self.cutoff).div_ceil(LEAF);
            start..whole(b.seek(grid, low - away)).max(start)
        };
        let above = {
            let start = c.seek(grid, high + away).div_ceil(LEAF);
            start..whole(d.seek(grid, low + self.cutoff)).max(start)
        };
        Source {
            level,
            cell,
            low,
            high,
            far: [below, above],
        }
    }

    /// The lowest level whose source is wide enough for the series of the line `p`, which is in the
    /// sources of the last
    /// [`advance`](Self::advance) and whose core radius is `radius`; or `None` if there is none, or
    /// if that source serves nothing.
    #[inline]
    pub fn level_of(&self, p: &LineProfile, radius: f64, tier: Tier) -> Option<&Source> {
        let sigma = 1.0 / p.inv_width;
        let gamma = p.y * sigma;
        // |s − c| stays near the half width H: γ ≤ H (H/2) and the shift ≤ H/8. The Gaussian does
        // not make the series
        // diverge before its last term: σ_D ≤ H/3 (H/4). What it serves is outside the core.
        let (gammas, sigmas) = match tier {
            Tier::Fast => (2.0, 6.0),
            Tier::Accurate => (4.0, 8.0),
        };
        let width = (gammas * gamma)
            .max(sigmas * sigma)
            .max(16.0 * p.shift.abs())
            .max(0.6 * radius)
            .max(self.least);
        self.levels
            .iter()
            .filter_map(|l| l.source.as_ref())
            .find(|s| s.high - s.low >= width)
            .filter(|s| s.serves())
    }

    /// The series of the last source of `level`, one per output, to add a line's to.
    #[inline(always)]
    pub fn series(&mut self, level: usize) -> &mut [Series<K>] {
        let level = &mut self.levels[level - self.lowest];
        level.filled = true;
        &mut level.series
    }

    /// Evaluates the series of the last source of `level` where it serves, into `sums`, and adds it
    /// to that of its parent. It is zero then.
    pub fn give<const P: usize>(&mut self, nodes: &Nodes<P>, level: usize, sums: &mut Sums) {
        give(self, nodes, level, sums);
    }

    #[inline(always)]
    fn give_with<C: Cpu, const P: usize>(
        &mut self,
        nodes: &Nodes<P>,
        level: usize,
        sums: &mut Sums,
    ) {
        let index = level - self.lowest;
        let (lower, upper) = self.levels.split_at_mut(index + 1);
        let own = &mut lower[index];
        let Some(source) = own.source.as_ref().filter(|_| own.filled) else {
            return;
        };
        let parent = upper.first_mut().and_then(|level| {
            let source = level.source.as_ref().filter(|s| s.serves())?.clone();
            Some((source, level))
        });
        let origin = source.origin();
        let first = self.first;
        for part in source.parts(self.cells, parent.as_ref().map(|p| &p.0)) {
            match part {
                Cover::Cell(level, c) => {
                    let d = self.cells.nodes_from::<C, P>(nodes, level, c, origin.at);
                    let place = sums.layout.cell(level, c);
                    sums.write(place, P);
                    for (series, to) in own.series.iter().zip(&mut sums.values) {
                        let to = (&mut to[place..place + P]).try_into().expect("P nodes");
                        evaluate_series::<C, K, P>(series, first, origin.length, &d, to);
                    }
                }
                Cover::Leaf(q) => {
                    let points = self.cells.leaf(q);
                    let place = points.start - sums.layout.fine.start;
                    sums.write(place, points.len());
                    for (i, nu) in self.cells.grid[points].iter().enumerate() {
                        let d = [nu - origin.at];
                        for (series, to) in own.series.iter().zip(&mut sums.values) {
                            let to = &mut to[place + i..place + i + 1];
                            let to = to.try_into().expect("one point");
                            evaluate_series::<C, K, 1>(series, first, origin.length, &d, to);
                        }
                    }
                }
            }
        }
        if let Some((source, level)) = parent {
            let shift = Shift::<K>::new(origin, source.origin(), first);
            for (from, to) in own.series.iter().zip(&mut level.series) {
                shift.add::<C>(from, to);
            }
            level.filled = true;
        }
        own.series.fill([0.0; K]);
        own.filled = false;
    }

    /// [`give`](Self::give) for every level, after the last line.
    pub fn finish<const P: usize>(&mut self, nodes: &Nodes<P>, sums: &mut Sums) {
        for level in self.lowest..self.lowest + self.levels.len() {
            self.give(nodes, level, sums);
        }
    }

    /// Forgets the sums of the last source of `level`: for [`advance`](Self::advance) in the
    /// adjoint.
    pub fn forget(&mut self, level: usize) {
        self.levels[level - self.lowest].filled = false;
    }

    /// The transpose of [`give`](Self::give): Σ g (H/D)ⁿ about the last source of `level`, over
    /// what it and those above it serve, with the weights `weights` laid out by `layout`.
    pub fn gather<const P: usize>(
        &mut self,
        nodes: &Nodes<P>,
        level: usize,
        layout: &Layout,
        weights: &[f64],
    ) -> &Series<K> {
        let index = level - self.lowest;
        if !self.levels[index].filled {
            gather(self, nodes, level, layout, weights);
        }
        &self.levels[index].series[0]
    }

    /// The sums of [`gather`](Self::gather), which are not there yet.
    #[inline(always)]
    fn gather_with<C: Cpu, const P: usize>(
        &mut self,
        nodes: &Nodes<P>,
        level: usize,
        layout: &Layout,
        weights: &[f64],
    ) {
        let index = level - self.lowest;
        {
            let mut sums = [0.0; K];
            let above = self.levels.get(index + 1).and_then(|l| l.source.as_ref());
            let parent = above.filter(|s| s.serves()).cloned();
            if let Some(source) = &self.levels[index].source {
                let origin = source.origin();
                let first = self.first;
                for part in source.parts(self.cells, parent.as_ref()) {
                    match part {
                        Cover::Cell(level, c) => {
                            let d = self.cells.nodes_from::<C, P>(nodes, level, c, origin.at);
                            let place = layout.cell(level, c);
                            let g = weights[place..place + P].try_into().expect("P nodes");
                            add_powers::<K, P>(g, first, origin.length, &d, &mut sums);
                        }
                        Cover::Leaf(q) => {
                            for i in self.cells.leaf(q) {
                                let d = [self.cells.grid[i] - origin.at];
                                let g = [weights[i - layout.fine.start]];
                                add_powers::<K, 1>(&g, first, origin.length, &d, &mut sums);
                            }
                        }
                    }
                }
                if let Some(parent) = &parent {
                    let shift = Shift::<K>::new(origin, parent.origin(), first);
                    let from = self.gather(nodes, level + 1, layout, weights);
                    shift.add_transposed::<C>(from, &mut sums);
                }
            }
            self.levels[index].series[0] = sums;
            self.levels[index].filled = true;
        }
    }
}

cpu_fn! {
    /// [`Sources::give`].
    fn give<C>[const K: usize, const P: usize][K, P](
        sources: &mut Sources<'_, '_, K>,
        nodes: &Nodes<P>,
        level: usize,
        sums: &mut Sums,
    ) {
        sources.give_with::<C, P>(nodes, level, sums);
    }
}

cpu_fn! {
    /// The sums of [`Sources::gather`], which are not there yet.
    fn gather<C>[const K: usize, const P: usize][K, P](
        sources: &mut Sources<'_, '_, K>,
        nodes: &Nodes<P>,
        level: usize,
        layout: &Layout,
        weights: &[f64],
    ) {
        sources.gather_with::<C, P>(nodes, level, layout, weights);
    }
}

/// Adds the series `s`, whose coefficients below `first` are 0, at the distances `d` from its
/// origin to `out`.
#[cfg_attr(absrbrs_check_vectorised, inline(never))]
#[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
fn evaluate_series<C: Cpu, const K: usize, const P: usize>(
    s: &Series<K>,
    first: usize,
    length: f64,
    d: &[f64; P],
    out: &mut [f64; P],
) {
    let mut r = [0.0; P];
    for k in 0..P {
        r[k] = length / d[k];
    }
    let mut sum = [s[K - 1]; P];
    // Down to (H/D)¹ for lines alone, and to (H/D)⁻³ otherwise.
    let last = if first > CONSTANT { CONSTANT + 1 } else { 0 };
    for i in (last..K - 1).rev() {
        for k in 0..P {
            sum[k] = C::fma(sum[k], r[k], s[i]);
        }
    }
    if last > 0 {
        for k in 0..P {
            out[k] = C::fma(sum[k], r[k], out[k]);
        }
    } else {
        for k in 0..P {
            let x = d[k] / length;
            out[k] = C::fma(sum[k], x * x * x, out[k]);
        }
    }
}

/// The transpose of [`evaluate_series`]: adds Σᵢ gᵢ (H/Dᵢ)ⁿ to `sums`, from the index `first` on.
#[cfg_attr(absrbrs_check_vectorised, inline(never))]
#[cfg_attr(not(absrbrs_check_vectorised), inline(always))]
fn add_powers<const K: usize, const P: usize>(
    g: &[f64; P],
    first: usize,
    length: f64,
    d: &[f64; P],
    sums: &mut Series<K>,
) {
    let mut r = [0.0; P];
    for k in 0..P {
        r[k] = length / d[k];
    }
    let last = if first > CONSTANT { CONSTANT + 1 } else { 0 };
    let mut power = [0.0; P];
    for k in 0..P {
        let x = d[k] / length;
        power[k] = g[k] * if last > 0 { r[k] } else { x * x * x };
    }
    for sum in &mut sums[last..] {
        for k in 0..P {
            *sum += power[k];
            power[k] *= r[k];
        }
    }
}

/// What takes a series about one origin to the one about another.
///
/// With δ = (c − c′)/H′ and D = D′ − δH′, H′ the new length: (H/D)ⁿ = (H/H′)ⁿ Σₖ C(n + k − 1, k) δᵏ
/// (H′/D′)ⁿ⁺ᵏ, and (D/H)ʲ = (H′/H)ʲ (D′/H′ − δ)ʲ. The sums over k are by Horner's rule in δ.
struct Shift<const K: usize> {
    delta: f64,
    /// (H/H′)ⁿ at the index of (H/D)ⁿ.
    scale: Series<K>,
    /// Whether there are powers up to (H/D)⁰.
    polynomial: bool,
}

/// `[k][i]`: C(m − 1, k) for the power m of the index i, 0 for m ≤ k.
const fn binomials<const K: usize>() -> [[f64; K]; K] {
    let mut table = [[0.0; K]; K];
    let mut i = CONSTANT + 1;
    while i < K {
        let row = i - CONSTANT - 1;
        table[0][i] = 1.0;
        let mut k = 1;
        while k <= row {
            table[k][i] = table[k - 1][i] * (row - k + 1) as f64 / k as f64;
            k += 1;
        }
        i += 1;
    }
    table
}

impl<const K: usize> Shift<K> {
    const BINOMIALS: [[f64; K]; K] = binomials();

    fn new(from: Origin, to: Origin, first: usize) -> Self {
        let ratio = from.length / to.length;
        let mut scale = [1.0; K];
        for i in CONSTANT + 1..K {
            scale[i] = scale[i - 1] * ratio;
        }
        for i in (0..CONSTANT).rev() {
            scale[i] = scale[i + 1] / ratio;
        }
        Shift {
            delta: (from.at - to.at) / to.length,
            scale,
            polynomial: first <= CONSTANT,
        }
    }

    /// Adds the series `from`, shifted, to `to`.
    #[inline(always)]
    fn add<C: Cpu>(&self, from: &Series<K>, to: &mut Series<K>) {
        let table = const { &Self::BINOMIALS };
        let mut from = *from;
        for (from, scale) in from.iter_mut().zip(&self.scale) {
            *from *= scale;
        }
        // At the index of m, C(m − 1, k) aₘ₋ₖ.
        let mut sum = [0.0; K];
        for k in (0..K - CONSTANT - 1).rev() {
            let row = &table[k][k..];
            for ((s, c), a) in sum[k..].iter_mut().zip(row).zip(&from) {
                *s = C::fma(*s, self.delta, c * a);
            }
        }
        for (t, s) in to.iter_mut().zip(&sum).skip(CONSTANT + 1) {
            *t += s;
        }
        if self.polynomial {
            let mut p = from;
            for i in (1..=CONSTANT).rev() {
                for j in 0..i {
                    p[j + 1] = C::fma(-self.delta, p[j], p[j + 1]);
                }
            }
            for (t, p) in to.iter_mut().zip(&p).take(CONSTANT + 1) {
                *t += p;
            }
        }
    }

    /// The transpose of [`add`](Self::add).
    #[inline(always)]
    fn add_transposed<C: Cpu>(&self, from: &Series<K>, to: &mut Series<K>) {
        let table = const { &Self::BINOMIALS };
        let mut sum = [0.0; K];
        for k in (0..K - CONSTANT - 1).rev() {
            for (i, s) in sum.iter_mut().enumerate().skip(CONSTANT + 1) {
                let term = if i + k < K {
                    table[k][i + k] * from[i + k]
                } else {
                    0.0
                };
                *s = C::fma(*s, self.delta, term);
            }
        }
        if self.polynomial {
            sum[..=CONSTANT].copy_from_slice(&from[..=CONSTANT]);
            for i in 1..=CONSTANT {
                for j in (0..i).rev() {
                    sum[j] = C::fma(-self.delta, sum[j + 1], sum[j]);
                }
            }
        }
        for ((t, s), scale) in to.iter_mut().zip(&sum).zip(&self.scale) {
            *t = C::fma(*scale, *s, *t);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::Target;

    const K: usize = 20;

    fn value(s: &Series<K>, origin: Origin, nu: f64) -> f64 {
        let mut out = [0.0];
        evaluate_series::<Target, K, 1>(s, 0, origin.length, &[nu - origin.at], &mut out);
        out[0]
    }

    #[test]
    fn a_shifted_series_has_the_same_values() {
        let (from, to) = (
            Origin {
                at: 10.4,
                length: 0.5,
            },
            Origin {
                at: 9.9,
                length: 1.0,
            },
        );
        // The powers up to (H/D)² of the first need 13 more to be right at H/D = 1/6.
        let series: Series<K> = std::array::from_fn(|i| if i < 6 { 1.0 + i as f64 } else { 0.0 });
        for first in [0, CONSTANT + 1] {
            let series: Series<K> =
                std::array::from_fn(|i| if i < first { 0.0 } else { series[i] });
            let mut shifted = [0.0; K];
            Shift::new(from, to, first).add::<Target>(&series, &mut shifted);
            for nu in [2.0, 3.5, 16.0, 40.0] {
                let (a, b) = (value(&series, from, nu), value(&shifted, to, nu));
                assert!((a - b).abs() <= 1e-10 * a.abs(), "{nu}: {a} {b}");
            }
        }
    }

    #[test]
    fn the_transposes_are_those() {
        let mut state = 7u64;
        let mut random = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let (from, to) = (
            Origin {
                at: 10.4,
                length: 0.5,
            },
            Origin {
                at: 9.9,
                length: 1.0,
            },
        );
        for first in [0, CONSTANT, CONSTANT + 1] {
            let a: Series<K> = std::array::from_fn(|i| if i < first { 0.0 } else { random() });
            let b: Series<K> = std::array::from_fn(|i| if i < first { 0.0 } else { random() });
            let shift = Shift::new(from, to, first);
            let (mut forward, mut back) = ([0.0; K], [0.0; K]);
            shift.add::<Target>(&a, &mut forward);
            shift.add_transposed::<Target>(&b, &mut back);
            let dot =
                |a: &Series<K>, b: &Series<K>| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
            let (x, y) = (dot(&forward, &b), dot(&a, &back));
            assert!(
                (x - y).abs() <= 1e-13 * dot(&a, &a).max(1.0),
                "shift from {first}: {x} {y}"
            );

            let g: [f64; 3] = std::array::from_fn(|_| random());
            let d = [2.5, -3.0, 7.0];
            let (mut values, mut sums) = ([0.0; 3], [0.0; K]);
            evaluate_series::<Target, K, 3>(&a, first, 0.5, &d, &mut values);
            add_powers::<K, 3>(&g, first, 0.5, &d, &mut sums);
            let (x, y) = (dot3(&values, &g), dot(&a, &sums));
            assert!((x - y).abs() <= 1e-10, "powers from {first}: {x} {y}");
        }
    }

    fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }
}
