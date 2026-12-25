//! The tasks of a call. Each task is one (condition, tile) pair: it selects its lines, computes
//! their line state and accumulates their profiles into the tile's slices of the outputs, in
//! sorted-ν₀ order. Every grid point therefore sums the same terms in the same order, whatever
//! the tiling and the thread count.

use std::ops::Range;

use super::{Condition, EngineLine, LineByLine, LineJacobianLayout, State};
use crate::lines::LineField;
use crate::profile::{
    self, Block, Coefficients, LineProfile, LineTerms, MixedCoefficients, MixedProfile, Pedestal,
    Point, WBlock,
};
use crate::state::{
    LineShape, Mixing, MixingCondition, PartitionRatio, StateCondition, StateJacobian, line_shape,
    line_shape_jacobians, line_shape_state_jacobian, line_shift,
};

/// The largest number of grid points in a tile: each task of a call is one (condition, tile)
/// pair, and each call chooses its tile size from the grid length, the condition count and
/// the pool's thread count (about 16 tasks per thread, at least 1024 points, at most `TILE`;
/// the last tile of each row may be shorter). The results do not depend on the tiling. 8192 since phase 1d (2048 before): fewer
/// (line, tile) pairs, each with its line state and region ranges, made the single-threaded
/// CO₂ benchmark about 15 % faster.
pub const TILE: usize = 8192;

/// The smallest tile of a call: below about a thousand points the per-(line, tile) costs
/// (the line state, the region ranges) outweigh the gain in parallelism.
pub(super) const MIN_TILE: usize = 1024;

/// The tasks per thread that [`tile_size`] aims at, enough to balance the load when the lines
/// are unevenly spread along the grid.
const TASKS_PER_THREAD: usize = 16;

/// The tile size of a call of `n_conditions` rows of `n_grid` points on `threads` threads:
/// about [`TASKS_PER_THREAD`] tasks per thread, rounded up to a multiple of 64 points, at
/// least [`MIN_TILE`] and at most [`TILE`]. One thread (or none, a serial call) gains nothing
/// from smaller tiles and gets [`TILE`]. The choice changes the work decomposition only, never
/// the results.
pub(super) fn tile_size(n_grid: usize, n_conditions: usize, threads: usize) -> usize {
    if threads <= 1 {
        return TILE;
    }
    let points = n_grid.saturating_mul(n_conditions);
    let per_task = points.div_ceil(TASKS_PER_THREAD.saturating_mul(threads));
    per_task.min(TILE).next_multiple_of(64).max(MIN_TILE)
}

/// The inputs shared by every task of one call.
pub(super) struct Call<'a> {
    pub grid: &'a [f64],
    pub conditions: &'a [Condition],
    /// ln(Q(T_ref)/Q(T)) and d ln Q/dT, `[condition][species]`, row-major.
    pub ratios: &'a [PartitionRatio],
}

/// One task: condition `condition`, grid points `start..start + out.len()`, and the matching
/// slices of the N Jacobian rows and of the line-parameter block.
pub(crate) struct Task<'a, const N: usize> {
    pub condition: usize,
    pub start: usize,
    pub out: &'a mut [f64],
    pub jac: [&'a mut [f64]; N],
    /// The task's parts of the line-parameter block, in parameter order, at most one per
    /// parameter (empty without line parameters; [`split_lines`]).
    pub(super) lines: Vec<LineSlice<'a>>,
}

/// The values of one line parameter at a task's condition and grid points: `values[i]` is the
/// parameter's value `start + i`, counted over its segments.
pub(super) struct LineSlice<'a> {
    pub param: usize,
    pub start: usize,
    pub values: &'a mut [f64],
}

/// Splits `out` (`[condition][point]`, rows of `n_grid` > 0 points) and `jac`
/// (`[direction][condition][point]`, N directions) into the tasks of a call, tiles of `tile`
/// > 0 points, in (condition, tile) order. The lengths must have been checked.
pub(crate) fn split<'a, const N: usize>(
    out: &'a mut [f64],
    jac: &'a mut [f64],
    n_grid: usize,
    tile: usize,
) -> Vec<Task<'a, N>> {
    let n_rows = out.len() / n_grid;
    let mut rows: Vec<_> = jac
        .chunks_mut(n_rows * n_grid)
        .map(|d| d.chunks_mut(n_grid).flat_map(|row| row.chunks_mut(tile)))
        .collect();
    let mut tasks = Vec::with_capacity(n_rows * n_grid.div_ceil(tile));
    for (condition, row) in out.chunks_mut(n_grid).enumerate() {
        for (t, out) in row.chunks_mut(tile).enumerate() {
            let jac = std::array::from_fn(|d| {
                rows[d]
                    .next()
                    .expect("the Jacobian has a tile for every tile of the values")
            });
            tasks.push(Task {
                condition,
                start: t * tile,
                out,
                jac,
                lines: Vec::new(),
            });
        }
    }
    tasks
}

/// Gives each task of `tasks` (from [`split`], in (condition, tile) order, for a grid of
/// `n_grid` > 0 points and tiles of `tile` points) its parts of the line-parameter block `line_jac`
/// (`[condition][parameter][value]`, laid out by `layout`; the length must have been checked).
/// A parameter's values on one tile are contiguous: its segments are in grid order and its
/// values follow them.
pub(super) fn split_lines<'a, const N: usize>(
    tasks: &mut [Task<'a, N>],
    line_jac: &'a mut [f64],
    layout: &LineJacobianLayout,
    n_grid: usize,
    tile: usize,
) {
    let n_tiles = n_grid.div_ceil(tile);
    let total = layout.total_nnz();
    if total == 0 {
        return;
    }
    for (condition, mut block) in line_jac.chunks_mut(total).enumerate() {
        let row = &mut tasks[condition * n_tiles..(condition + 1) * n_tiles];
        for param in 0..layout.n_params() {
            // (tile, first value, number of values) of the part being gathered.
            let mut part: Option<(usize, usize, usize)> = None;
            let mut k = 0;
            for segment in layout.segments(param) {
                let mut i = segment.start;
                while i < segment.end {
                    let t = i / tile;
                    let end = segment.end.min((t + 1) * tile);
                    match part.as_mut() {
                        Some((at, _, len)) if *at == t => *len += end - i,
                        _ => {
                            if let Some(done) = part {
                                block = give(row, param, done, block);
                            }
                            part = Some((t, k, end - i));
                        }
                    }
                    k += end - i;
                    i = end;
                }
            }
            if let Some(done) = part {
                block = give(row, param, done, block);
            }
        }
    }
}

/// Moves the first `len` values of `block` to the task of `tile` in `row` as parameter
/// `param`'s values from `start` on, and returns the rest of `block`.
fn give<'a, const N: usize>(
    row: &mut [Task<'a, N>],
    param: usize,
    (tile, start, len): (usize, usize, usize),
    block: &'a mut [f64],
) -> &'a mut [f64] {
    let (values, rest) = block.split_at_mut(len);
    row[tile].lines.push(LineSlice {
        param,
        start,
        values,
    });
    rest
}

/// Σ w·∂q/∂f over one line's (field, weight) entries of a parameter, in their order. The sum
/// starts from the first term itself, so one entry of weight 1 gives ∂q/∂f exactly.
pub(super) fn combine(
    dl: &[LineShape<f64>; LineField::COUNT],
    weights: &[(LineField, f64)],
) -> LineShape<f64> {
    let scaled = |&(field, w): &(LineField, f64)| {
        let d = dl[field as usize];
        LineShape {
            amplitude: w * d.amplitude,
            centre: w * d.centre,
            doppler_width: w * d.doppler_width,
            y: w * d.y,
        }
    };
    let mut terms = weights.iter().map(scaled);
    let first = terms.next().unwrap_or_default();
    terms.fold(first, |a, b| LineShape {
        amplitude: a.amplitude + b.amplitude,
        centre: a.centre + b.centre,
        doppler_width: a.doppler_width + b.doppler_width,
        y: a.y + b.y,
    })
}

/// The derivative of q with respect to `state`.
fn pick(jacobian: &StateJacobian, state: State) -> &LineShape<f64> {
    match state {
        State::Temperature => &jacobian.temperature,
        State::Pressure => &jacobian.pressure,
        State::Vmr => &jacobian.vmr,
    }
}

impl LineByLine {
    /// The lines whose window can reach a grid point in `grid` (sorted, non-empty): the line
    /// at ν₀ reaches ν when ν₀ − W ≤ ν < ν₀ + W.
    pub(super) fn candidate_lines(&self, grid: &[f64]) -> Range<usize> {
        let w = self.options.cutoff;
        let (first, last) = (grid[0], grid[grid.len() - 1]);
        let lo = self.nu.partition_point(|&nu| nu + w <= first);
        let hi = self.nu.partition_point(|&nu| nu - w <= last);
        lo..hi.max(lo)
    }

    /// The grid indices in a line's window: ν₀ − W ≤ ν < ν₀ + W.
    pub(super) fn window(&self, grid: &[f64], nu0: f64) -> Range<usize> {
        let w = self.options.cutoff;
        let a = grid.partition_point(|&nu| nu < nu0 - w);
        let b = grid.partition_point(|&nu| nu < nu0 + w);
        a..b.max(a)
    }

    /// The line-state input of condition `c`, its partition ratios by species, and its place
    /// between the nodes of the mixing coefficients (if a line has any).
    pub(super) fn condition<'a>(
        &self,
        call: &'a Call<'_>,
        c: usize,
    ) -> (
        StateCondition<f64>,
        &'a [PartitionRatio],
        Option<MixingCondition>,
    ) {
        let condition = call.conditions[c];
        let n = self.species.len();
        let sc = StateCondition {
            temperature: condition.temperature,
            pressure: condition.pressure,
            vmr: condition.vmr,
        };
        let mixing = self.mixing.as_ref();
        let mc = mixing.map(|m| MixingCondition::new(m.temperatures(), &sc));
        (sc, &call.ratios[c * n..(c + 1) * n], mc)
    }

    /// The mixing of `line` at the condition `mc` (from [`condition`](Self::condition)), or
    /// `None` for a line without mixing. If the lines are tapered, one without mixing gets a mixing of
    /// nothing: the paths of the mixed lines are the ones that taper.
    pub(super) fn mixing(&self, line: &EngineLine, mc: Option<&MixingCondition>) -> Option<Mixing> {
        let own = || Some(mc?.of(self.mixing.as_ref()?, line.mixing?));
        own().or(self.options.taper.then_some(Mixing::NONE))
    }

    /// The profile of the line `p` with the mixing `mixing`, tapered if the lines are.
    pub(super) fn mixed(&self, p: LineProfile, mixing: &Mixing) -> MixedProfile {
        let taper = self.options.taper.then_some(self.options.cutoff);
        MixedProfile::new(p, mixing, taper)
    }

    /// The pedestal of the line `p`, if the pedestals are subtracted.
    pub(super) fn pedestal(&self, p: &LineProfile) -> Option<Pedestal> {
        self.options
            .subtract_pedestal
            .then(|| Pedestal::new(p, self.options.cutoff, self.options.tier))
    }

    /// Subtracts the pedestal of the line `p` (if the pedestals are subtracted) from σ, `out`,
    /// and from its derivatives, `rows`, with the coefficients `coefficients`: each on the grid
    /// points of the line's window.
    fn subtract_pedestal<const N: usize>(
        &self,
        p: &LineProfile,
        coefficients: &[Coefficients; N],
        out: &mut [f64],
        rows: &mut [&mut [f64]; N],
    ) -> Option<Pedestal> {
        let pedestal = self.pedestal(p)?;
        profile::subtract(out, pedestal.value());
        for (row, c) in rows.iter_mut().zip(coefficients) {
            profile::subtract(row, pedestal.derivative(c));
        }
        Some(pedestal)
    }

    /// The values task: σ at the task's grid points. Its slice of `out` is overwritten.
    pub(super) fn values_task(&self, call: &Call<'_>, task: Task<'_, 0>) {
        let Task {
            condition,
            start,
            out,
            ..
        } = task;
        out.fill(0.0);
        if out.is_empty() {
            return;
        }
        let grid = &call.grid[start..start + out.len()];
        let (sc, ratios, mc) = self.condition(call, condition);
        for line in &self.lines[self.candidate_lines(grid)] {
            let window = self.window(grid, line.params.nu);
            if window.is_empty() {
                continue;
            }
            let lq = ratios[line.species].log_q_ratio;
            let q = line_shape(&sc, &line.params, &line.constants, lq);
            let p = LineProfile::new(line.params.nu, line_shift(&sc, &line.params), &q);
            let mixing = self.mixing(line, mc.as_ref());
            self.add_values(&grid[window.clone()], p, mixing, &mut out[window]);
        }
    }

    /// Adds the σ of the line `p`, with its mixing if it has any, to `out`, on the points `grid`
    /// of its window.
    fn add_values(&self, grid: &[f64], p: LineProfile, mixing: Option<Mixing>, out: &mut [f64]) {
        let tier = self.options.tier;
        match mixing {
            None => {
                profile::add_values(grid, &p, tier, out);
                self.subtract_pedestal(&p, &[], out, &mut []);
            }
            Some(m) => profile::add_mixed_values(grid, &self.mixed(p, &m), tier, out),
        }
    }

    /// Adds the σ and the state rows of the mixed line `p`, and what `more` adds, to `out` and
    /// `rows`, on the points `grid` of its window; `coefficients` are those of the directions
    /// `states` without mixing.
    #[allow(clippy::too_many_arguments)]
    fn add_mixed<const N: usize>(
        &self,
        grid: &[f64],
        p: &MixedProfile,
        mixing: &Mixing,
        states: &[State; N],
        coefficients: &[Coefficients; N],
        out: &mut [f64],
        rows: &mut [&mut [f64]; N],
        more: impl FnMut(usize, &WBlock),
    ) {
        let coefficients = std::array::from_fn(|k| {
            let d_mixing = match states[k] {
                State::Temperature => mixing.temperature,
                State::Pressure => mixing.pressure,
                State::Vmr => [0.0; 2],
            };
            p.coefficients(&coefficients[k], d_mixing)
        });
        let tier = self.options.tier;
        profile::add_mixed_values_and_derivatives(grid, p, &coefficients, tier, out, rows, more);
    }

    /// The Jacobian task: σ and ∂σ/∂θ for the N directions `states` at the task's grid
    /// points. Its slices of `out` and of the Jacobian are overwritten.
    pub(super) fn jacobian_task<const N: usize>(
        &self,
        call: &Call<'_>,
        states: &[State; N],
        task: Task<'_, N>,
    ) {
        let Task {
            condition,
            start,
            out,
            mut jac,
            ..
        } = task;
        out.fill(0.0);
        for row in &mut jac {
            row.fill(0.0);
        }
        if out.is_empty() {
            return;
        }
        let grid = &call.grid[start..start + out.len()];
        let (sc, ratios, mc) = self.condition(call, condition);
        for line in &self.lines[self.candidate_lines(grid)] {
            let window = self.window(grid, line.params.nu);
            if window.is_empty() {
                continue;
            }
            let ratio = ratios[line.species];
            let (q, dq) = line_shape_state_jacobian(&sc, &line.params, &line.constants, ratio);
            let coefficients = states.map(|s| Coefficients::new(&q, pick(&dq, s)));
            let p = LineProfile::new(line.params.nu, line_shift(&sc, &line.params), &q);
            let mut rows = jac.each_mut().map(|row| &mut row[window.clone()]);
            let (grid, out) = (&grid[window.clone()], &mut out[window]);
            if let Some(m) = self.mixing(line, mc.as_ref()) {
                let p = self.mixed(p, &m);
                self.add_mixed(
                    grid,
                    &p,
                    &m,
                    states,
                    &coefficients,
                    out,
                    &mut rows,
                    |_, _| (),
                );
                continue;
            }
            profile::add_values_and_derivatives(
                grid,
                &p,
                &coefficients,
                self.options.tier,
                out,
                &mut rows,
                (),
            );
            self.subtract_pedestal(&p, &coefficients, out, &mut rows);
        }
    }

    /// The combined task: σ, the N state directions `states` and the line parameters of
    /// `layout` at the task's grid points, from one kernel evaluation per point (the triplet, or
    /// the rational form's parts). Its slices of `out`, of the state rows and of the line block
    /// are overwritten. σ and the state rows equal those of
    /// [`jacobian_task`](Self::jacobian_task) bitwise.
    pub(super) fn combined_task<const N: usize>(
        &self,
        call: &Call<'_>,
        states: &[State; N],
        layout: &LineJacobianLayout,
        task: Task<'_, N>,
    ) {
        let Task {
            condition,
            start,
            out,
            mut jac,
            mut lines,
        } = task;
        out.fill(0.0);
        for row in &mut jac {
            row.fill(0.0);
        }
        for slice in &mut lines {
            slice.values.fill(0.0);
        }
        if out.is_empty() {
            return;
        }
        let grid = &call.grid[start..start + out.len()];
        let (sc, ratios, mc) = self.condition(call, condition);
        let candidates = self.candidate_lines(grid);
        let terms = &layout.terms;
        let mut t = terms.partition_point(|term| term.line < candidates.start);
        // (coefficients, slice of `lines`, offset of the window's first point in it).
        let mut targets: Vec<(Coefficients, usize, usize)> = Vec::new();
        // The same for a line with mixing.
        let mut mixed: Vec<(MixedCoefficients, usize, usize)> = Vec::new();
        for l in candidates {
            let line = &self.lines[l];
            let first = t;
            while t < terms.len() && terms[t].line == l {
                t += 1;
            }
            let window = self.window(grid, line.params.nu);
            if window.is_empty() {
                continue;
            }
            let ratio = ratios[line.species];
            let mixing = self.mixing(line, mc.as_ref());
            if N == 0 && first == t {
                // No state direction and no parameter term on this line: σ alone, as in
                // `values_task` (bitwise the same σ, without the derivative triplet).
                let q = line_shape(&sc, &line.params, &line.constants, ratio.log_q_ratio);
                let p = LineProfile::new(line.params.nu, line_shift(&sc, &line.params), &q);
                self.add_values(&grid[window.clone()], p, mixing, &mut out[window]);
                continue;
            }
            targets.clear();
            let (q, dq, p) = if first < t {
                // One evaluation of the line state for q, its shift and both Jacobians.
                let j = line_shape_jacobians(&sc, &line.params, &line.constants, ratio);
                let p = LineProfile::new(line.params.nu, j.shift, &j.q);
                for term in &terms[first..t] {
                    let dq = combine(&j.line, &layout.weights[term.weights.clone()]);
                    let slice = lines.partition_point(|s| s.param < term.param);
                    // The value index of the window's first point in this tile.
                    let k = term.k_start + (start + window.start - term.window_start);
                    let c = Coefficients::for_profile(&p, &dq);
                    targets.push((c, slice, k - lines[slice].start));
                }
                (j.q, j.state, p)
            } else {
                let (q, dq) = line_shape_state_jacobian(&sc, &line.params, &line.constants, ratio);
                let p = LineProfile::new(line.params.nu, line_shift(&sc, &line.params), &q);
                (q, dq, p)
            };
            let coefficients = states.map(|s| Coefficients::new(&q, pick(&dq, s)));
            let mut rows = jac.each_mut().map(|row| &mut row[window.clone()]);
            if let Some(m) = mixing {
                let p = self.mixed(p, &m);
                mixed.clear();
                mixed.extend(
                    targets
                        .iter()
                        .map(|(c, slice, offset)| (p.coefficients(c, [0.0; 2]), *slice, *offset)),
                );
                self.add_mixed(
                    &grid[window.clone()],
                    &p,
                    &m,
                    states,
                    &coefficients,
                    &mut out[window],
                    &mut rows,
                    |start, block| {
                        for (c, slice, offset) in &mixed {
                            block.add_terms(c, &mut lines[*slice].values[offset + start..]);
                        }
                    },
                );
                continue;
            }
            let n = window.len();
            let (grid, out, tier) = (&grid[window.clone()], &mut out[window], self.options.tier);
            match targets[..] {
                // No parameter term on this line: the state path of `jacobian_task`.
                [] => profile::add_values_and_derivatives(
                    grid,
                    &p,
                    &coefficients,
                    tier,
                    out,
                    &mut rows,
                    (),
                ),
                // One parameter term on this line (the common case): its slice directly, the
                // same arithmetic as below, without the loop over the targets.
                [(c, slice, offset)] => {
                    let values = &mut lines[slice].values[offset..];
                    profile::add_values_and_derivatives(
                        grid,
                        &p,
                        &coefficients,
                        tier,
                        out,
                        &mut rows,
                        OneTarget { c, values },
                    );
                }
                _ => profile::add_values_and_derivatives(
                    grid,
                    &p,
                    &coefficients,
                    tier,
                    out,
                    &mut rows,
                    EachTarget {
                        targets: &targets,
                        lines: &mut lines,
                    },
                ),
            }
            if let Some(pedestal) = self.subtract_pedestal(&p, &coefficients, out, &mut rows) {
                for (c, slice, offset) in &targets {
                    let values = &mut lines[*slice].values[*offset..offset + n];
                    profile::subtract(values, pedestal.derivative(c));
                }
            }
        }
    }
}

/// The parameter terms of a line with one target: its coefficients, and its values from the
/// window's first point on.
struct OneTarget<'a> {
    c: Coefficients,
    values: &'a mut [f64],
}

impl LineTerms for OneTarget<'_> {
    // σ, two rows and this slice are too many for the one loop to vectorise.
    const BLOCKS_FROM: usize = 2;

    #[inline(always)]
    fn add_at(&mut self, i: usize, x: f64, point: &Point) {
        self.values[i] += self.c.term_at(x, point);
    }

    fn add_block(&mut self, start: usize, block: &Block) {
        block.add_terms(&self.c, &mut self.values[start..]);
    }
}

/// The parameter terms of a line with several targets ((coefficients, slice of `lines`, offset
/// of the window's first point in it)).
struct EachTarget<'t, 'a> {
    targets: &'t [(Coefficients, usize, usize)],
    lines: &'t mut [LineSlice<'a>],
}

impl LineTerms for EachTarget<'_, '_> {
    const BLOCKS_FROM: usize = 0;

    #[inline(always)]
    fn add_at(&mut self, i: usize, x: f64, point: &Point) {
        for &(c, slice, offset) in self.targets {
            self.lines[slice].values[offset + i] += c.term_at(x, point);
        }
    }

    #[inline(always)]
    fn add_block(&mut self, start: usize, block: &Block) {
        for (c, slice, offset) in self.targets {
            block.add_terms(c, &mut self.lines[*slice].values[offset + start..]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_thread_or_none_gets_the_largest_tile() {
        for (n_grid, n_conditions) in [(1, 1), (10_000, 1), (200_000, 3)] {
            assert_eq!(tile_size(n_grid, n_conditions, 1), TILE);
            assert_eq!(tile_size(n_grid, n_conditions, 0), TILE);
        }
    }

    #[test]
    fn small_and_large_calls_are_clamped() {
        assert_eq!(tile_size(1, 1, 8), MIN_TILE);
        assert_eq!(tile_size(10_000, 1, 24), MIN_TILE);
        assert_eq!(tile_size(1_000_000, 10, 8), TILE);
        assert_eq!(tile_size(usize::MAX, usize::MAX, 2), TILE);
        assert_eq!(tile_size(usize::MAX, 1, usize::MAX), MIN_TILE);
    }

    #[test]
    fn typical_calls_get_about_sixteen_tasks_per_thread() {
        for (n_grid, n_conditions, threads) in [
            (200_000, 1, 8),
            (80_000, 3, 8),
            (100_000, 1, 4),
            (300_000, 2, 12),
            (500_000, 1, 24),
        ] {
            let tile = tile_size(n_grid, n_conditions, threads);
            assert!((MIN_TILE..TILE).contains(&tile), "{tile}");
            assert_eq!(tile % 64, 0);
            let tasks = n_conditions * n_grid.div_ceil(tile);
            let per_thread = tasks as f64 / threads as f64;
            assert!(
                (14.0..=16.0).contains(&per_thread),
                "{n_grid} × {n_conditions} on {threads}: {per_thread} tasks per thread"
            );
        }
    }
}
