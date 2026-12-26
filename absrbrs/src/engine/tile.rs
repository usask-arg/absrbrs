//! The tasks of a call. Each task is one (condition, tile) pair: it selects its lines, computes
//! their line state and accumulates their profiles into the tile's slices of the outputs, in
//! sorted-ν₀ order. Every grid point therefore sums the same terms in the same order, whatever
//! the tiling and the thread count.

use std::ops::Range;

use super::line::{Pass, Radiation};
use super::{Condition, LineByLine, LineJacobianLayout, State};
use crate::cpu::Cpu;
use crate::lines::LineField;
use crate::profile::{
    self, Block, CONSTANT, Coefficients, LineProfile, LineTerms, MixedCoefficients, MixedProfile,
    Origin, Pedestal, Point, Series, Taper,
};
use crate::state::{LineShape, Mixing, PartitionRatio, StateJacobian};

/// The largest number of grid points in a tile: each task of a call is one (condition, tile) pair,
/// and each call chooses its tile size from the grid length, the condition count and the pool's
/// thread count (about 16 tasks per thread, at least 1024 points, at most `TILE`; the last tile of
/// each row may be shorter). The results do not depend on the tiling. 8192 since phase 1d (2048
/// before): fewer (line, tile) pairs, each with its line state and region ranges, made the
/// single-threaded CO₂ benchmark about 15 % faster.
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
pub(super) fn pick(jacobian: &StateJacobian, state: State) -> &LineShape<f64> {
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

    /// The profile of the line `p` with the mixing `mixing`, tapered if the lines are.
    pub(super) fn mixed(&self, p: LineProfile, mixing: &Mixing) -> MixedProfile {
        let taper = self.options.taper;
        MixedProfile::new(
            p,
            mixing,
            taper.then_some(Taper::Squared(self.options.cutoff)),
        )
    }

    /// The part A m L (1 − u²) of the line `p` with the mixing `mixing`, if the pedestals are
    /// subtracted, and its mixing (r = 0). The other part is the line without mixing whose
    /// amplitude is A r, less its pedestal.
    pub(super) fn dispersion(&self, p: LineProfile, mixing: &Mixing) -> (MixedProfile, Mixing) {
        let mixing = mixing.dispersion();
        let taper = Taper::Linear(self.options.cutoff);
        (MixedProfile::new(p, &mixing, Some(taper)), mixing)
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
        let at = self.condition(call, condition);
        for Pass { line, mirrored } in self.passes(grid) {
            let line = &self.lines[line];
            let window = self.window(grid, self.centre(line, mirrored));
            if window.is_empty() {
                continue;
            }
            let p = self.line_profile(&at, line, mirrored);
            let mixing = self.mixing(&at, line, mirrored);
            self.add_values(&grid[window.clone()], p, mixing, &mut out[window]);
        }
        if let Some(radiation) = at.radiation {
            radiation.multiply(grid, &[], out, &mut []);
        }
    }

    /// Adds the σ of the line `p`, with its mixing if it has any, to `out`, on the points `grid`
    /// of its window.
    pub(super) fn add_values(
        &self,
        grid: &[f64],
        p: LineProfile,
        mixing: Option<Mixing>,
        out: &mut [f64],
    ) {
        let tier = self.options.tier;
        let unmixed = |p: &LineProfile, out: &mut [f64]| {
            profile::add_values(grid, p, tier, out);
            self.subtract_pedestal(p, &[], out, &mut []);
        };
        match mixing {
            None => unmixed(&p, out),
            Some(m) if self.options.subtract_pedestal => {
                unmixed(&p.scaled(m.r), out);
                profile::add_mixed_values(grid, &self.dispersion(p, &m).0, tier, out);
            }
            Some(m) => profile::add_mixed_values(grid, &self.mixed(p, &m), tier, out),
        }
    }

    /// Adds the σ of the line `p`, with its mixing if it has any, and its derivatives to `out`, to
    /// the state rows `rows` and to the values `lines` of the line parameters, on the points `grid`
    /// of its window. `coefficients` are those of the directions `states`, and `targets` the terms
    /// of the line parameters, without mixing.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn add_derivatives<const N: usize>(
        &self,
        grid: &[f64],
        p: LineProfile,
        mixing: Option<Mixing>,
        states: &[State; N],
        coefficients: &[Coefficients; N],
        targets: &[Target],
        out: &mut [f64],
        rows: &mut [&mut [f64]; N],
        lines: &mut [LineSlice<'_>],
    ) {
        let Some(m) = mixing else {
            self.add_unmixed(grid, &p, coefficients, targets, out, rows, lines);
            return;
        };
        let (mixed, m) = if self.options.subtract_pedestal {
            let own = std::array::from_fn(|k| {
                coefficients[k].scaled(&p, [m.r, d_mixing(&m, states[k])[0]])
            });
            let own_targets: Vec<Target> = targets
                .iter()
                .map(|&(c, slice, offset)| (c.scaled(&p, [m.r, 0.0]), slice, offset))
                .collect();
            self.add_unmixed(grid, &p.scaled(m.r), &own, &own_targets, out, rows, lines);
            self.dispersion(p, &m)
        } else {
            (self.mixed(p, &m), m)
        };
        let coefficients =
            std::array::from_fn(|k| mixed.coefficients(&coefficients[k], d_mixing(&m, states[k])));
        let targets: Vec<(MixedCoefficients, usize, usize)> = targets
            .iter()
            .map(|(c, slice, offset)| (mixed.coefficients(c, [0.0; 2]), *slice, *offset))
            .collect();
        profile::add_mixed_values_and_derivatives(
            grid,
            &mixed,
            &coefficients,
            self.options.tier,
            out,
            rows,
            |start, block| {
                for (c, slice, offset) in &targets {
                    block.add_terms(c, &mut lines[*slice].values[offset + start..]);
                }
            },
        );
    }

    /// Adds the series of the line `p`, with its mixing if it has any, about `origin` to `series`:
    /// that of σ and those of its derivatives, the same sums as in
    /// [`add_derivatives`](Self::add_derivatives).
    #[inline]
    pub(super) fn add_series<const N: usize, const K: usize>(
        &self,
        p: &LineProfile,
        mixing: Option<Mixing>,
        states: &[State; N],
        coefficients: &[Coefficients; N],
        origin: Origin,
        series: &mut [Series<K>],
    ) {
        let unmixed = |p: &LineProfile, c: &[Coefficients; N], series: &mut [Series<K>]| {
            profile::add_wing(p, c, origin, series);
            if let Some(pedestal) = self.pedestal(p) {
                series[0][CONSTANT] -= pedestal.value();
                for (row, c) in series[1..].iter_mut().zip(c) {
                    row[CONSTANT] -= pedestal.derivative(c);
                }
            }
        };
        let Some(m) = mixing else {
            unmixed(p, coefficients, series);
            return;
        };
        let (mixed, m) = if self.options.subtract_pedestal {
            let own = std::array::from_fn(|k| {
                coefficients[k].scaled(p, [m.r, d_mixing(&m, states[k])[0]])
            });
            unmixed(&p.scaled(m.r), &own, series);
            self.dispersion(*p, &m)
        } else {
            (self.mixed(*p, &m), m)
        };
        let coefficients: [_; N] =
            std::array::from_fn(|k| mixed.coefficients(&coefficients[k], d_mixing(&m, states[k])));
        profile::add_mixed_wing(&mixed, &coefficients, origin, series);
    }

    /// [`add_derivatives`](Self::add_derivatives) for the line `p` without mixing, less its
    /// pedestal if the pedestals are subtracted.
    #[allow(clippy::too_many_arguments)]
    fn add_unmixed<const N: usize>(
        &self,
        grid: &[f64],
        p: &LineProfile,
        coefficients: &[Coefficients; N],
        targets: &[Target],
        out: &mut [f64],
        rows: &mut [&mut [f64]; N],
        lines: &mut [LineSlice<'_>],
    ) {
        let tier = self.options.tier;
        match *targets {
            // No parameter term on this line: the state path.
            [] => {
                profile::add_values_and_derivatives(grid, p, coefficients, tier, out, rows, ());
            }
            // One parameter term on this line (the common case): its slice directly, the same
            // arithmetic as below, without the loop over the targets.
            [(c, slice, offset)] => {
                let values = &mut lines[slice].values[offset..];
                let more = OneTarget { c, values };
                profile::add_values_and_derivatives(grid, p, coefficients, tier, out, rows, more);
            }
            _ => {
                let more = EachTarget {
                    targets,
                    lines: &mut *lines,
                    start: 0,
                };
                profile::add_values_and_derivatives(grid, p, coefficients, tier, out, rows, more);
            }
        }
        if let Some(pedestal) = self.subtract_pedestal(p, coefficients, out, rows) {
            for (c, slice, offset) in targets {
                let values = &mut lines[*slice].values[*offset..offset + grid.len()];
                profile::subtract(values, pedestal.derivative(c));
            }
        }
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
        let at = self.condition(call, condition);
        for Pass { line, mirrored } in self.passes(grid) {
            let line = &self.lines[line];
            let window = self.window(grid, self.centre(line, mirrored));
            if window.is_empty() {
                continue;
            }
            let (p, q, dq) = self.line_state_jacobian(&at, line, mirrored);
            let coefficients = states.map(|s| Coefficients::new(&q, pick(&dq, s)));
            let mut rows = jac.each_mut().map(|row| &mut row[window.clone()]);
            self.add_derivatives(
                &grid[window.clone()],
                p,
                self.mixing(&at, line, mirrored),
                states,
                &coefficients,
                &[],
                &mut out[window],
                &mut rows,
                &mut [],
            );
        }
        if let Some(radiation) = at.radiation {
            radiation.multiply(grid, states, out, &mut jac);
        }
    }

    /// The task of the line parameters of `layout` alone: that of
    /// [`combined_task`](Self::combined_task) for their slices. `out` is left as it is.
    pub(super) fn lines_task(
        &self,
        call: &Call<'_>,
        layout: &LineJacobianLayout,
        task: Task<'_, 0>,
    ) {
        let mut sigma = vec![0.0; task.out.len()];
        let task = Task {
            out: &mut sigma,
            ..task
        };
        self.combined_task(call, &[], layout, task, true);
    }

    /// The combined task: σ, the N state directions `states` and the line parameters of
    /// `layout` at the task's grid points, from one kernel evaluation per point (the triplet, or
    /// the rational form's parts). Its slices of `out`, of the state rows and of the line block
    /// are overwritten. σ and the state rows equal those of
    /// [`jacobian_task`](Self::jacobian_task) bitwise. With `lines_only`, the lines without a
    /// parameter are left out, and only the line block is what it should be.
    pub(super) fn combined_task<const N: usize>(
        &self,
        call: &Call<'_>,
        states: &[State; N],
        layout: &LineJacobianLayout,
        task: Task<'_, N>,
        lines_only: bool,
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
        let at = self.condition(call, condition);
        let terms = &layout.terms;
        // The terms from `t` on are those of the passes to come. The mirror images start again from
        // the first line.
        let (mut t, mut images) = (0, None);
        let mut targets: Vec<Target> = Vec::new();
        for Pass { line: l, mirrored } in self.passes(grid) {
            if images != Some(mirrored) {
                t = terms.partition_point(|term| term.line < l);
                images = Some(mirrored);
            }
            let line = &self.lines[l];
            let first = t;
            while t < terms.len() && terms[t].line == l {
                t += 1;
            }
            if lines_only && first == t {
                continue;
            }
            let window = self.window(grid, self.centre(line, mirrored));
            if window.is_empty() {
                continue;
            }
            let mixing = self.mixing(&at, line, mirrored);
            if N == 0 && first == t {
                // No state direction and no parameter term on this line: σ alone, as in
                // `values_task` (bitwise the same σ, without the derivative triplet).
                let p = self.line_profile(&at, line, mirrored);
                self.add_values(&grid[window.clone()], p, mixing, &mut out[window]);
                continue;
            }
            targets.clear();
            let (p, q, dq) = if first < t {
                // One evaluation of the line state for q, its shift and both Jacobians.
                let (p, j) = self.line_jacobians(&at, line, mirrored);
                for term in &terms[first..t] {
                    let dq = combine(&j.line, &layout.weights[term.weights.clone()]);
                    let slice = lines.partition_point(|s| s.param < term.param);
                    // The value index of the window's first point in this tile.
                    let k = term.k_start + (start + window.start - term.window_start);
                    let c = Coefficients::for_profile(&p, &dq);
                    targets.push((c, slice, k - lines[slice].start));
                }
                (p, j.q, j.state)
            } else {
                self.line_state_jacobian(&at, line, mirrored)
            };
            let coefficients = states.map(|s| Coefficients::new(&q, pick(&dq, s)));
            let mut rows = jac.each_mut().map(|row| &mut row[window.clone()]);
            self.add_derivatives(
                &grid[window.clone()],
                p,
                mixing,
                states,
                &coefficients,
                &targets,
                &mut out[window],
                &mut rows,
                &mut lines,
            );
        }
        if let Some(radiation) = at.radiation {
            radiation.multiply(grid, states, out, &mut jac);
            for slice in &mut lines {
                radiation.multiply_line(call.grid, layout, start..start + grid.len(), slice);
            }
        }
    }
}

/// [∂r/∂θ, ∂m/∂θ] of a line's mixing for a state direction.
fn d_mixing(mixing: &Mixing, state: State) -> [f64; 2] {
    match state {
        State::Temperature => mixing.temperature,
        State::Pressure => mixing.pressure,
        State::Vmr => [0.0; 2],
    }
}

impl Radiation {
    /// Multiplies σ, `out`, and its derivatives in the directions `states`, `rows`, at the points
    /// `grid` by R(ν): with the derivative of R with respect to T in that direction.
    pub(super) fn multiply<const N: usize>(
        &self,
        grid: &[f64],
        states: &[State; N],
        out: &mut [f64],
        rows: &mut [&mut [f64]; N],
    ) {
        for (i, &nu) in grid.iter().enumerate() {
            let r = self.at(nu);
            out[i] *= r;
            for (row, state) in rows.iter_mut().zip(states) {
                row[i] *= r;
                if *state == State::Temperature {
                    row[i] += self.log_slope(nu) * out[i];
                }
            }
        }
    }

    /// [`multiply`](Self::multiply) in runs of [`RUN`] points from the first of `grid` on, each
    /// with one `tanh` ([`run`](Self::run)) where its points are near enough. The results depend on
    /// where the runs start.
    #[inline(always)]
    pub(super) fn multiply_in_runs<const N: usize>(
        &self,
        grid: &[f64],
        states: &[State; N],
        out: &mut [f64],
        rows: &mut [&mut [f64]; N],
    ) {
        for (r, grid) in grid.chunks(RUN).enumerate() {
            let points = r * RUN..r * RUN + grid.len();
            let out = &mut out[points.clone()];
            let mut rows = rows.each_mut().map(|row| &mut row[points.clone()]);
            let Some(run) = self.run(grid[0], grid[grid.len() - 1]) else {
                self.multiply(grid, states, out, &mut rows);
                continue;
            };
            for (o, nu) in out.iter_mut().zip(grid) {
                *o *= run.at(*nu);
            }
            for (row, state) in rows.iter_mut().zip(states) {
                for (v, nu) in row.iter_mut().zip(grid) {
                    *v *= run.at(*nu);
                }
                if *state == State::Temperature {
                    for ((v, nu), o) in row.iter_mut().zip(grid).zip(&*out) {
                        *v += run.log_slope(*nu) * o;
                    }
                }
            }
        }
    }

    /// Multiplies the weights `g` of σ, `sigma`, at the points `grid` by R(ν), and returns the sum
    /// of their products with σ ∂ln R/∂T before that, in order. R is that of
    /// [`multiply_in_runs`](Self::multiply_in_runs) if `in_runs`, and that of
    /// [`multiply`](Self::multiply) otherwise.
    pub(super) fn weigh(&self, grid: &[f64], sigma: &[f64], g: &mut [f64], in_runs: bool) -> f64 {
        let mut sum = 0.0;
        let mut terms = [0.0; RUN];
        for ((grid, sigma), g) in (grid.chunks(RUN).zip(sigma.chunks(RUN))).zip(g.chunks_mut(RUN)) {
            let points = terms.iter_mut().zip(g).zip(sigma).zip(grid);
            let run = in_runs.then(|| self.run(grid[0], grid[grid.len() - 1]));
            if let Some(run) = run.flatten() {
                for (((term, g), s), &nu) in points {
                    *term = *g * s * run.log_slope(nu);
                    *g *= run.at(nu);
                }
            } else {
                for (((term, g), s), &nu) in points {
                    *term = *g * s * self.log_slope(nu);
                    *g *= self.at(nu);
                }
            }
            for term in &terms[..grid.len()] {
                sum += term;
            }
        }
        sum
    }

    /// Multiplies the values `slice` of a line parameter on the points `tile` of `grid` by R(ν).
    fn multiply_line(
        &self,
        grid: &[f64],
        layout: &LineJacobianLayout,
        tile: Range<usize>,
        slice: &mut LineSlice<'_>,
    ) {
        let segments = layout.segments(slice.param).iter();
        let points = segments.flat_map(|s| s.start.max(tile.start)..s.end.min(tile.end));
        for (v, i) in slice.values.iter_mut().zip(points) {
            *v *= self.at(grid[i]);
        }
    }
}

/// The points of a run of [`Radiation::multiply_in_runs`].
const RUN: usize = 32;

/// A line parameter's term on a line: its coefficients, its slice of the task's `lines`, and the
/// offset of the window's first point in it.
pub(super) type Target = (Coefficients, usize, usize);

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
    fn part(&mut self, range: &Range<usize>) -> impl LineTerms {
        OneTarget {
            c: self.c,
            values: &mut self.values[range.clone()],
        }
    }

    #[inline(always)]
    fn add_at<C: Cpu>(&mut self, i: usize, x: f64, point: &Point) {
        self.values[i] += self.c.term_at::<C>(x, point);
    }

    #[inline(always)]
    fn add_block<C: Cpu>(&mut self, start: usize, block: &Block) {
        block.add_terms::<C>(&self.c, &mut self.values[start..]);
    }
}

/// The parameter terms of a line with several targets.
struct EachTarget<'t, 'a> {
    targets: &'t [Target],
    lines: &'t mut [LineSlice<'a>],
    /// The first point of the part of the window that the terms are added to.
    start: usize,
}

impl LineTerms for EachTarget<'_, '_> {
    const BLOCKS_FROM: usize = 0;

    #[inline(always)]
    fn part(&mut self, range: &Range<usize>) -> impl LineTerms {
        EachTarget {
            targets: self.targets,
            lines: &mut *self.lines,
            start: self.start + range.start,
        }
    }

    #[inline(always)]
    fn add_at<C: Cpu>(&mut self, i: usize, x: f64, point: &Point) {
        for &(c, slice, offset) in self.targets {
            self.lines[slice].values[offset + self.start + i] += c.term_at::<C>(x, point);
        }
    }

    #[inline(always)]
    fn add_block<C: Cpu>(&mut self, start: usize, block: &Block) {
        for (c, slice, offset) in self.targets {
            let first = offset + self.start + start;
            block.add_terms::<C>(c, &mut self.lines[*slice].values[first..]);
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
