//! The tasks of a call. Each task is one (condition, tile) pair: it selects its lines, computes
//! their line state and accumulates their profiles into the tile's slices of the outputs, in
//! sorted-ν₀ order. Every grid point therefore sums the same terms in the same order, whatever
//! the tiling and the thread count.

use std::ops::Range;

use super::{Condition, LineByLine, State};
use crate::profile::{self, Coefficients, LineProfile};
use crate::state::{
    LineShape, PartitionRatio, StateCondition, StateJacobian, line_shape,
    line_shape_state_jacobian, line_shift,
};

/// The number of grid points in a tile (the last tile of each row may be shorter): each task
/// of a call is one (condition, tile) pair. A constant, independent of the thread count, so the
/// work decomposition is fixed; the results do not depend on it.
pub const TILE: usize = 2048;

/// The inputs shared by every task of one call.
pub(super) struct Call<'a> {
    pub grid: &'a [f64],
    pub conditions: &'a [Condition],
    /// ln(Q(T_ref)/Q(T)) and d ln Q/dT, `[condition][species]`, row-major.
    pub ratios: &'a [PartitionRatio],
}

/// One task: condition `condition`, grid points `start..start + out.len()`, and the matching
/// slices of the N Jacobian rows.
pub(super) struct Task<'a, const N: usize> {
    pub condition: usize,
    pub start: usize,
    pub out: &'a mut [f64],
    pub jac: [&'a mut [f64]; N],
}

/// Splits `out` (`[condition][point]`, rows of `n_grid` > 0 points) and `jac`
/// (`[direction][condition][point]`, N directions) into the tasks of a call, in
/// (condition, tile) order. The lengths must have been checked.
pub(super) fn split<'a, const N: usize>(
    out: &'a mut [f64],
    jac: &'a mut [f64],
    n_grid: usize,
) -> Vec<Task<'a, N>> {
    let n_rows = out.len() / n_grid;
    let mut rows: Vec<_> = jac
        .chunks_mut(n_rows * n_grid)
        .map(|d| d.chunks_mut(n_grid).flat_map(|row| row.chunks_mut(TILE)))
        .collect();
    let mut tasks = Vec::with_capacity(n_rows * n_grid.div_ceil(TILE));
    for (condition, row) in out.chunks_mut(n_grid).enumerate() {
        for (t, out) in row.chunks_mut(TILE).enumerate() {
            let jac = std::array::from_fn(|d| {
                rows[d]
                    .next()
                    .expect("the Jacobian has a tile for every tile of the values")
            });
            tasks.push(Task {
                condition,
                start: t * TILE,
                out,
                jac,
            });
        }
    }
    tasks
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

    /// The line-state input of condition `c`, and its partition ratios by species.
    fn condition<'a>(
        &self,
        call: &'a Call<'_>,
        c: usize,
    ) -> (StateCondition<f64>, &'a [PartitionRatio]) {
        let condition = call.conditions[c];
        let n = self.species.len();
        let sc = StateCondition {
            temperature: condition.temperature,
            pressure: condition.pressure,
            vmr: condition.vmr,
        };
        (sc, &call.ratios[c * n..(c + 1) * n])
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
        let (sc, ratios) = self.condition(call, condition);
        for line in &self.lines[self.candidate_lines(grid)] {
            let window = self.window(grid, line.params.nu);
            if window.is_empty() {
                continue;
            }
            let lq = ratios[line.species].log_q_ratio;
            let q = line_shape(&sc, &line.params, &line.constants, lq);
            let p = LineProfile::new(line.params.nu, line_shift(&sc, &line.params), &q);
            profile::add_values(
                &grid[window.clone()],
                &p,
                self.options.tier,
                &mut out[window],
            );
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
        } = task;
        out.fill(0.0);
        for row in &mut jac {
            row.fill(0.0);
        }
        if out.is_empty() {
            return;
        }
        let grid = &call.grid[start..start + out.len()];
        let (sc, ratios) = self.condition(call, condition);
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
            profile::add_values_and_derivatives(
                &grid[window.clone()],
                &p,
                &coefficients,
                self.options.tier,
                &mut out[window],
                &mut rows,
            );
        }
    }
}
