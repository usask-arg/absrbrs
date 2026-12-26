//! The line wings by interpolation (docs/theory/cross-sections.md, "Interpolated wings").
//!
//! Away from its centre a line is smooth on the scale of its distance. The grid is cut into cells
//! ([`cells`]), and a line is evaluated at the grid points near its centre and, farther out, at a
//! few nodes of each cell: some hundreds of points ([`list`]) in place of the grid points of its
//! window. The profile layer evaluates them as it would a grid, so that every option and every path
//! has one implementation of the line. The sums at the nodes are polynomials, which one pass over
//! the cells adds to the grid points.
//!
//! **Determinism.** The lines are summed in chunks that depend on the lines of the call alone, and
//! the chunks' sums are added in order, so the results are bitwise the same for any thread count.

pub(crate) mod cells;
mod list;
mod sources;

use std::ops::Range;

use rayon::ThreadPool;
use rayon::iter::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
    IntoParallelRefMutIterator, ParallelIterator,
};

use super::adjoint::{Contribution, Part};
use super::line::LineCondition;
use super::tile::{Call, Task, pick};
use super::{LineByLine, State, run};
use crate::cpu::{Cpu, cpu_fn};
use crate::faddeeva::Tier;
use crate::profile::{CONSTANT, Coefficients, LineProfile};
use cells::{Cells, LEAF, Layout, Nodes, Sums, with_nodes};
use list::{Cursor, List, Place, core_radius};
use sources::Sources;

/// The shortest grid whose wings are interpolated.
const MIN_GRID: usize = 512;

/// The least and the most lines of a chunk, and the chunks of a call between them. A chunk's sums
/// are added to those of the chunks before it where its lines wrote to them: the more lines, the
/// less of that per line, and the fewer tasks.
const CHUNK: [usize; 2] = [256, 4096];
const CHUNKS: usize = 64;

/// The nodes per cell of a tier: the largest relative error on a far cell is about 5 × 10⁻⁸ with
/// 12, and at the rounding level with 24.
fn n_nodes(tier: Tier) -> usize {
    match tier {
        Tier::Fast => 12,
        Tier::Accurate => 24,
    }
}

/// What a call with interpolated wings costs per grid point and per line, about, in evaluations of
/// a line at a grid point by the direct sum: measured (i9-7920X, FMA) for 10 to 10⁴ lines on 1000
/// to 50 000 points.
fn cost(tier: Tier) -> [f64; 2] {
    match tier {
        Tier::Fast => [14.0, 1300.0],
        Tier::Accurate => [30.0, 2000.0],
    }
}

/// What a line costs the direct sum beside its evaluations, in the same unit.
const DIRECT_PER_LINE: f64 = 250.0;

/// Lines, or their mirror images, that are next to each other: indices into `LineByLine::lines`.
#[derive(Clone, Debug)]
struct Chunk {
    lines: Range<usize>,
    mirrored: bool,
}

/// The cells of a call and the chunks of its lines.
pub(super) struct Wings<'a> {
    pub cells: Cells<'a>,
    chunks: Vec<Chunk>,
    /// The mirror images of the call, the first lines of the list: 0 of them without
    /// `Options::van_vleck_huber`.
    images: usize,
    /// The lines of the call.
    lines: Range<usize>,
}

/// The sums of the lines of one list: a value per point of the list, for each output.
struct Dense(Vec<Vec<f64>>);

impl Dense {
    /// Adds the sums to `sums`, at the places of `list`, whose length they have. Most parts of a
    /// list are the P nodes of a cell.
    fn give<const P: usize>(&self, list: &List, sums: &mut Sums) {
        list.for_parts(|place, range| sums.write(place, range.len()));
        for (from, to) in self.0.iter().zip(&mut sums.values) {
            add_parts::<P>(&list.parts, from, to);
        }
    }

    /// Zeros for a list of `len` points.
    fn clear(&mut self, len: usize) {
        for v in &mut self.0 {
            v.clear();
            v.resize(len, 0.0);
        }
    }
}

cpu_fn! {
    /// Adds the sums `from` at the points of a list to those at the places of its parts in `to`.
    fn add_parts<C>[const P: usize][P](parts: &[(usize, usize)], from: &[f64], to: &mut [f64]) {
        let mut at = 0;
        for &(place, len) in parts {
            let (to, from) = (&mut to[place..place + len], &from[at..at + len]);
            at += len;
            if let (Ok(to), Ok(from)) = (
                <&mut [f64; P]>::try_from(&mut *to),
                <&[f64; P]>::try_from(from),
            ) {
                for k in 0..P {
                    to[k] += from[k];
                }
            } else {
                for (t, f) in to.iter_mut().zip(from) {
                    *t += f;
                }
            }
        }
    }
}

/// The sums of some leaves next to each other, for one output: at their grid points and at their
/// nodes, and the part of the call's row that they go to.
struct Leaves<'a> {
    at_points: &'a mut [f64],
    at_nodes: &'a mut [f64],
    to: &'a mut [f64],
}

/// Those for σ and its N derivatives.
struct Outputs<'a, const N: usize> {
    out: Leaves<'a>,
    jac: [Leaves<'a>; N],
}

impl<'a> Leaves<'a> {
    /// Those of `leaves` leaves at a time, with `p` nodes each.
    fn split(self, leaves: usize, p: usize) -> impl Iterator<Item = Leaves<'a>> {
        let points = self.at_points.chunks_mut(leaves * LEAF);
        let nodes = self.at_nodes.chunks_mut(leaves * p);
        let to = self.to.chunks_mut(leaves * LEAF);
        (points.zip(nodes).zip(to)).map(|((at_points, at_nodes), to)| Leaves {
            at_points,
            at_nodes,
            to,
        })
    }
}

impl<'a, const N: usize> Outputs<'a, N> {
    fn split(self, leaves: usize, p: usize) -> Vec<Outputs<'a, N>> {
        let mut jac = self.jac.map(|row| row.split(leaves, p));
        let out = self.out.split(leaves, p);
        out.map(|out| Outputs {
            out,
            jac: std::array::from_fn(|k| jac[k].next().expect("rows of one length")),
        })
        .collect()
    }
}

/// The window and the centre of each line of a chunk on the grid, in order: found from those of the
/// line before.
struct Seeker<'a> {
    grid: &'a [f64],
    cutoff: f64,
    ends: [Cursor; 2],
    centre: Cursor,
    unshifted: Cursor,
}

impl<'a> Seeker<'a> {
    fn new(grid: &'a [f64], cutoff: f64) -> Seeker<'a> {
        Seeker {
            grid,
            cutoff,
            ends: [Cursor::new(grid); 2],
            centre: Cursor::new(grid),
            unshifted: Cursor::new(grid),
        }
    }

    /// The window of a line at ν₀ = `nu0`: that of [`LineByLine::window`].
    #[inline]
    fn window(&mut self, nu0: f64) -> Range<usize> {
        let a = self.ends[0].seek(self.grid, nu0 - self.cutoff);
        let b = self.ends[1].seek(self.grid, nu0 + self.cutoff);
        a..b.max(a)
    }

    /// Where the line `p` with the window `window` is.
    #[inline]
    fn place(&mut self, window: Range<usize>, p: &LineProfile, tier: Tier) -> Place {
        let centre = p.nu0 + p.shift;
        Place {
            window,
            centre,
            at: self.centre.seek(self.grid, centre),
            radius: core_radius(p, tier),
            smooth: p.is_smooth(tier).then_some(p.y / p.inv_width),
        }
    }
}

impl LineByLine {
    /// The cells and chunks of a call on `grid`, or `None` if every line is to be evaluated at
    /// every grid point of its window: without
    /// [`Options::interpolate_wings`](super::Options::interpolate_wings), and where that is as
    /// fast. The choice depends on the grid and on the lines alone.
    pub(super) fn wings<'a>(&self, grid: &'a [f64]) -> Option<Wings<'a>> {
        if !self.options.interpolate_wings || grid.len() < MIN_GRID {
            return None;
        }
        let tier = self.options.tier;
        let lines = self.candidate_lines(grid);
        let images = self.images(grid);
        // The evaluations of the direct sum.
        let mut seeker = Seeker::new(grid, self.options.cutoff);
        let mut direct = 0;
        for &nu in &self.nu[lines.clone()] {
            direct += seeker.window(nu).len();
        }
        for &nu in &self.nu[..images] {
            direct += seeker.window(-nu).len();
        }
        let passes = lines.len() + images;
        if direct == 0 {
            return None;
        }
        let [per_point, per_line] = cost(tier);
        let interpolated = per_point * grid.len() as f64 + per_line * passes as f64;
        if interpolated > 0.8 * (direct as f64 + DIRECT_PER_LINE * passes as f64) {
            return None;
        }
        let size = passes.div_ceil(CHUNKS).clamp(CHUNK[0], CHUNK[1]);
        let split = |lines: Range<usize>, mirrored| {
            let end = lines.end;
            lines.step_by(size).map(move |first| Chunk {
                lines: first..end.min(first + size),
                mirrored,
            })
        };
        let chunks = split(lines.clone(), false).chain(split(0..images, true));
        Some(Wings {
            cells: Cells::new(grid, n_nodes(tier), self.options.cutoff),
            chunks: chunks.collect(),
            images,
            lines,
        })
    }

    /// σ and its derivatives in the N directions `states` for every condition of `call`, into `out`
    /// and `jac` (as in [`cross_section_state_jacobian`](Self::cross_section_state_jacobian)).
    pub(super) fn interpolated<const N: usize>(
        &self,
        call: &Call<'_>,
        wings: &Wings<'_>,
        states: &[State; N],
        out: &mut [f64],
        jac: &mut [f64],
        pool: Option<&ThreadPool>,
    ) {
        let n_grid = call.grid.len();
        // One task per condition: its row of `out`, and of each direction.
        let mut tasks = super::tile::split::<N>(out, jac, n_grid, n_grid);
        let threads = pool.map_or(1, ThreadPool::current_num_threads);
        // As many conditions as go evenly on the threads run one per thread; each of the others on
        // all of them.
        let shared = tasks.split_off(tasks.len() - tasks.len() % threads);
        run(pool, tasks, |task| {
            self.interpolate(call, wings, states, task, 1)
        });
        for task in shared {
            match pool {
                None => self.interpolate(call, wings, states, task, 1),
                Some(pool) => pool.install(|| self.interpolate(call, wings, states, task, threads)),
            }
        }
    }

    /// σ and its derivatives at one condition, on the `threads` threads of the pool that this runs
    /// in (or on this thread, for 1).
    fn interpolate<const N: usize>(
        &self,
        call: &Call<'_>,
        wings: &Wings<'_>,
        states: &[State; N],
        mut task: Task<'_, N>,
        threads: usize,
    ) {
        let at = self.condition(call, task.condition);
        let mut sums = Sums::new(self.layout(wings, &wings.chunks), 1 + N);
        if let [chunk] = &wings.chunks[..] {
            self.add_chunk(&at, &wings.cells, states, chunk, &mut sums);
        } else {
            // The sums of the chunks that are at work at the same time.
            let at_once = if threads == 1 { 1 } else { 4 * threads };
            let mut parts: Vec<Sums> = (0..at_once.min(wings.chunks.len()))
                .map(|_| Sums::new(Layout::default(), 1 + N))
                .collect();
            for chunks in wings.chunks.chunks(at_once) {
                let one = |(chunk, part): (&Chunk, &mut Sums)| {
                    part.lay_out(self.layout(wings, std::slice::from_ref(chunk)));
                    self.add_chunk(&at, &wings.cells, states, chunk, part);
                };
                if threads == 1 {
                    chunks.iter().zip(&mut parts).for_each(one);
                } else {
                    chunks.par_iter().zip(parts.par_iter_mut()).for_each(one);
                }
                sums.take(&mut parts[..chunks.len()], threads > 1);
            }
        }
        for values in &mut sums.values {
            wings.cells.down(&sums.layout, values, threads > 1);
        }
        // The rest leaf by leaf, all of it, while the leaf is in the cache.
        let fine = sums.layout.fine.clone();
        for row in std::iter::once(&mut *task.out).chain(task.jac.iter_mut().map(|r| &mut **r)) {
            row[..fine.start].fill(0.0);
            row[fine.end..].fill(0.0);
        }
        let Sums { layout, values, .. } = &mut sums;
        let (leaves, nodes_at) = (layout.levels[0].0.clone(), layout.levels[0].1);
        let mut rows = std::iter::once(task.out).chain(task.jac);
        let mut rows = values.iter_mut().map(|values| {
            let to = &mut rows.next().expect("a row for each output")[fine.clone()];
            let (at_points, at_nodes) = values.split_at_mut(nodes_at);
            Leaves {
                at_points,
                at_nodes,
                to,
            }
        });
        let rows = Outputs::<N> {
            out: rows.next().expect("σ"),
            jac: std::array::from_fn(|_| rows.next().expect("a row for each direction")),
        };
        with_nodes!(wings.cells.p, |nodes| {
            let one = |(first, mut rows): (usize, Outputs<'_, N>)| {
                finish(self, &at, &wings.cells, nodes, states, first, &mut rows)
            };
            if threads == 1 {
                one((leaves.start, rows));
            } else {
                let pieces = rows.split(64, wings.cells.p);
                let firsts = (0..pieces.len()).map(|i| leaves.start + 64 * i);
                let pieces: Vec<_> = firsts.zip(pieces).collect();
                pieces.into_par_iter().for_each(one);
            }
        });
        sums.is_zero_again();
    }

    /// Gives the sums of the leaves from `first` on, those of `rows`, to the rows of the call, with
    /// the radiation term.
    #[inline(always)]
    fn finish<C: Cpu, const N: usize, const P: usize>(
        &self,
        at: &LineCondition<'_>,
        (cells, nodes): (&Cells<'_>, &Nodes<P>),
        states: &[State; N],
        first: usize,
        rows: &mut Outputs<'_, N>,
    ) {
        let points = rows.out.to.len();
        for (i, start) in (0..points).step_by(LEAF).enumerate() {
            let leaf = start..points.min(start + LEAF);
            for row in std::iter::once(&mut rows.out).chain(&mut rows.jac) {
                cells.leaf_sums::<C, P>(
                    nodes,
                    first + i,
                    &mut row.at_nodes[i * P..(i + 1) * P],
                    &mut row.at_points[leaf.clone()],
                    &mut row.to[leaf.clone()],
                );
            }
            if let Some(radiation) = at.radiation {
                let grid = &cells.grid[cells.leaf(first + i)];
                let mut jac = rows.jac.each_mut().map(|row| &mut row.to[leaf.clone()]);
                radiation.multiply_in_runs(grid, states, &mut rows.out.to[leaf.clone()], &mut jac);
            }
        }
    }

    /// The layout of the sums of `chunks`.
    fn layout(&self, wings: &Wings<'_>, chunks: &[Chunk]) -> Layout {
        let grid = wings.cells.grid;
        let mut points = grid.len()..0;
        for chunk in chunks {
            let ends = [self.nu[chunk.lines.start], self.nu[chunk.lines.end - 1]];
            let [low, high] = if chunk.mirrored {
                [-ends[1], -ends[0]]
            } else {
                ends
            };
            points.start = points.start.min(self.window(grid, low).start);
            points.end = points.end.max(self.window(grid, high).end);
        }
        wings
            .cells
            .layout(&(points.start..points.end.max(points.start)))
    }

    /// The lowest index of a series that the lines' options need: [`sources`].
    fn first_power(&self) -> usize {
        let options = &self.options;
        if options.taper || (options.subtract_pedestal && options.line_mixing) {
            0
        } else if options.subtract_pedestal {
            CONSTANT
        } else {
            CONSTANT + 1
        }
    }

    /// The mean distance between the lines of `chunk`, cm⁻¹.
    fn spacing(&self, chunk: &Chunk) -> f64 {
        let nu = &self.nu[chunk.lines.clone()];
        (nu[nu.len() - 1] - nu[0]) / nu.len() as f64
    }

    /// Adds the lines of `chunk` to `sums`.
    fn add_chunk<const N: usize>(
        &self,
        at: &LineCondition<'_>,
        cells: &Cells<'_>,
        states: &[State; N],
        chunk: &Chunk,
        sums: &mut Sums,
    ) {
        with_nodes!(cells.p, |nodes, K, P| self.add_chunk_with::<N, K, P>(
            at,
            (cells, nodes),
            states,
            chunk,
            sums
        ));
    }

    fn add_chunk_with<const N: usize, const K: usize, const P: usize>(
        &self,
        at: &LineCondition<'_>,
        (cells, nodes): (&Cells<'_>, &Nodes<P>),
        states: &[State; N],
        chunk: &Chunk,
        sums: &mut Sums,
    ) {
        let tier = self.options.tier;
        let cutoff = self.options.cutoff;
        let mirrored = chunk.mirrored;
        let mut seeker = Seeker::new(cells.grid, cutoff);
        let first = self.first_power();
        let spacing = self.spacing(chunk);
        let mut sources = Sources::<K>::new(cells, cutoff, 1 + N, first, spacing);
        let layout = sums.layout.clone();
        // One list per level of source, and one for the lines without: lines of different widths
        // take turns.
        let mut lists: Vec<(List, Dense)> = (0..=cells.top() + 1)
            .map(|_| (List::new(), Dense(vec![Vec::new(); 1 + N])))
            .collect();
        for line in &self.lines[chunk.lines.clone()] {
            let nu0 = self.centre(line, mirrored);
            let window = seeker.window(nu0);
            if window.is_empty() {
                continue;
            }
            let (p, coefficients) = if N == 0 {
                let none = std::array::from_fn(|_| unreachable!("no directions"));
                (self.line_profile(at, line, mirrored), none)
            } else {
                let (p, q, dq) = self.line_state_jacobian(at, line, mirrored);
                (p, states.map(|s| Coefficients::new(&q, pick(&dq, s))))
            };
            let p = self.with_pedestal(p);
            let mixing = self.mixing(at, line, mirrored);
            let place = seeker.place(window, &p, tier);
            sources.advance(
                nu0,
                seeker.unshifted.seek(cells.grid, nu0),
                |sources, level| {
                    sources.give(nodes, level, sums);
                },
            );
            let source = sources.level_of(&p, place.radius, tier).cloned();
            let (list, dense) = &mut lists[source.as_ref().map_or(0, |s| s.level + 1)];
            let lists = (cells, nodes);
            let same = list.select(lists, &layout, &place, source.as_ref(), |old| {
                dense.give::<P>(old, sums);
            });
            if !same {
                dense.clear(list.nu.len());
            }
            // The points of `nu` and their place in the sums.
            let add = |p, nu: &[f64], at: usize, values: &mut [Vec<f64>]| {
                let range = at..at + nu.len();
                let Some((out, rows)) = values.split_first_mut() else {
                    return;
                };
                let out = &mut out[range.clone()];
                if N == 0 {
                    self.add_values(nu, p, mixing, out);
                    return;
                }
                let mut rows = rows.iter_mut();
                let mut rows: [&mut [f64]; N] = std::array::from_fn(|_| {
                    let row = rows.next().expect("an array for each direction");
                    &mut row[range.clone()]
                });
                let (targets, lines) = (&[], &mut []);
                self.add_derivatives(
                    nu,
                    p,
                    mixing,
                    states,
                    &coefficients,
                    targets,
                    out,
                    &mut rows,
                    lines,
                );
            };
            if let Some(source) = &source {
                let series = sources.series(source.level);
                self.add_series(&p, mixing, states, &coefficients, source.origin(), series);
            }
            let near = list.near(&place.window);
            if !near.is_empty() {
                let to = near.start - layout.fine.start;
                sums.write(to, near.len());
                add(p.near(), &cells.grid[near], to, &mut sums.values);
            }
            let (range, nearest) = list.range(cells, &place);
            if !range.is_empty() {
                let mut p = p.in_wings(nearest, 2.0 * cutoff);
                p.nu0 -= list.origin;
                let at = range.start;
                add(p, &list.nu[range], at, &mut dense.0);
            }
        }
        for (list, dense) in &lists {
            dense.give::<P>(list, sums);
        }
        sources.finish(nodes, sums);
    }

    /// The contributions of the lines of `call` to the adjoint at the conditions `batch`, into the
    /// rows of `out`: the transpose of [`interpolated`](Self::interpolated). `grad` has the weights
    /// of σ (times R(ν) with the Van Vleck–Huber shape) at every condition, and `weights` is
    /// scratch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn interpolated_adjoint(
        &self,
        call: &Call<'_>,
        wings: &Wings<'_>,
        batch: Range<usize>,
        grad: &[f64],
        weights: &mut Vec<Vec<f64>>,
        out: &mut [Contribution],
        pool: Option<&ThreadPool>,
    ) {
        let n_grid = call.grid.len();
        let layout = wings.cells.layout(&(0..n_grid));
        weights.resize_with(batch.len(), Vec::new);
        let up: Vec<_> = batch.clone().zip(&mut *weights).collect();
        run(pool, up, |(c, weights)| {
            weights.clear();
            weights.extend_from_slice(&grad[c * n_grid..(c + 1) * n_grid]);
            weights.resize(layout.len, 0.0);
            wings.cells.up(&layout, weights);
        });
        // The lines' and then the images' contributions at each condition.
        let zero: Contribution = [0.0; std::mem::size_of::<Contribution>() / 8];
        let mut images = vec![zero; batch.len() * wings.images];
        let n = wings.lines.len();
        let mut tasks = Vec::with_capacity(batch.len() * wings.chunks.len());
        let mut rest = (&mut *out, &mut images[..]);
        for (c, weights) in batch.zip(&*weights) {
            for chunk in &wings.chunks {
                let from = if chunk.mirrored {
                    &mut rest.1
                } else {
                    &mut rest.0
                };
                let (own, others) = std::mem::take(from).split_at_mut(chunk.lines.len());
                *from = others;
                tasks.push((c, &weights[..], chunk, own));
            }
        }
        run(pool, tasks, |(c, weights, chunk, out)| {
            let at = self.condition(call, c);
            with_nodes!(wings.cells.p, |nodes, K, P| self.adjoint_chunk::<K, P>(
                &at,
                (&wings.cells, nodes),
                (&layout, weights),
                chunk,
                out,
            ));
        });
        if wings.images > 0 {
            let first = wings.lines.start;
            for (out, images) in out.chunks_mut(n).zip(images.chunks(wings.images)) {
                for (l, image) in images.iter().enumerate() {
                    for (o, i) in out[l - first].iter_mut().zip(image) {
                        *o += i;
                    }
                }
            }
        }
    }

    /// The contributions of the lines of `chunk`, from the weights `weights` of the points and
    /// nodes of `layout`.
    fn adjoint_chunk<const K: usize, const P: usize>(
        &self,
        at: &LineCondition<'_>,
        (cells, nodes): (&Cells<'_>, &Nodes<P>),
        (layout, weights): (&Layout, &[f64]),
        chunk: &Chunk,
        out: &mut [Contribution],
    ) {
        let tier = self.options.tier;
        let cutoff = self.options.cutoff;
        let mirrored = chunk.mirrored;
        let mut seeker = Seeker::new(cells.grid, cutoff);
        let spacing = self.spacing(chunk);
        let mut sources = Sources::<K>::new(cells, cutoff, 1, self.first_power(), spacing);
        // As in `add_chunk_with`, with the weights of the lists' points.
        let mut lists: Vec<(List, Vec<f64>)> = (0..=cells.top() + 1)
            .map(|_| (List::new(), Vec::new()))
            .collect();
        for (line, out) in self.lines[chunk.lines.clone()].iter().zip(out) {
            let nu0 = self.centre(line, mirrored);
            let window = seeker.window(nu0);
            if window.is_empty() {
                continue;
            }
            let (p, j) = self.line_jacobians(at, line, mirrored);
            let p = self.with_pedestal(p);
            let mixing = self.mixing(at, line, mirrored);
            let place = seeker.place(window, &p, tier);
            let index = seeker.unshifted.seek(cells.grid, nu0);
            sources.advance(nu0, index, |sources, level| sources.forget(level));
            let source = sources.level_of(&p, place.radius, tier).cloned();
            let (list, g) = &mut lists[source.as_ref().map_or(0, |s| s.level + 1)];
            if !list.select((cells, nodes), layout, &place, source.as_ref(), |_| ()) {
                g.clear();
                list.for_parts(|place, range| {
                    g.extend_from_slice(&weights[place..place + range.len()]);
                });
            }
            let near = list.near(&place.window);
            let (range, nearest) = list.range(cells, &place);
            let mut far = p.in_wings(nearest, 2.0 * cutoff);
            far.nu0 -= list.origin;
            let parts = [
                Part {
                    grid: &cells.grid[near.clone()],
                    g: &weights[near],
                    p: p.near(),
                },
                Part {
                    grid: &list.nu[range.clone()],
                    g: &g[range],
                    p: far,
                },
            ];
            let series = source.map(|s| {
                let sums = sources.gather(nodes, s.level, layout, weights);
                (s.origin(), sums)
            });
            self.add_adjoint::<K>(&p, &j, mixing, &parts, series, out);
        }
    }

    /// The profile `p` of a line that is evaluated in parts, with what its pedestal needs.
    fn with_pedestal(&self, p: LineProfile) -> LineProfile {
        if self.options.subtract_pedestal {
            p.with_pedestal(self.options.cutoff, self.options.tier)
        } else {
            p
        }
    }
}

cpu_fn! {
    /// [`LineByLine::finish`].
    fn finish<C>[const N: usize, const P: usize][N, P](
        lines: &LineByLine,
        at: &LineCondition<'_>,
        cells: &Cells<'_>,
        nodes: &Nodes<P>,
        states: &[State; N],
        first: usize,
        rows: &mut Outputs<'_, N>,
    ) {
        lines.finish::<C, N, P>(at, (cells, nodes), states, first, rows);
    }
}
