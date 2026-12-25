//! Absorption that varies slowly with the wavenumber and does not come from a line list: the
//! continua of water vapour ([`WaterContinuum`]) and of carbon dioxide
//! ([`CarbonDioxideContinuum`]), and the collision-induced absorption by pairs of molecules
//! ([`CollisionInducedAbsorption`]).
//!
//! All give cross sections per molecule of the absorber with the signatures of
//! [`LineByLine`](crate::LineByLine), so that they can be added to those of its lines. Their data
//! are not part of this crate; [`crate::io`] has readers.

mod carbon_dioxide;
mod collision;
mod nodes;
pub(crate) mod piecewise;
mod water;

pub use carbon_dioxide::{CarbonDioxideCoefficients, CarbonDioxideContinuum};
pub use collision::{CiaDataSet, CollisionInducedAbsorption};
pub use water::{WaterCoefficients, WaterContinuum};

use rayon::ThreadPool;

use crate::engine::tile::split;
use crate::engine::{check_len, check_states, run, validate_conditions, validate_grid};
use crate::{Condition, Error, Result, State, TILE};

/// σ and its derivatives with respect to T, p and VMR at one point, m²/molecule.
pub(crate) type Sigma = [f64; 4];

/// Checks the arguments of a `cross_section_state_jacobian` and fills `out` and `jac` from
/// `evaluate`, which gives σ and its derivatives at the points of a tile for one condition, into
/// zeros. Every output of a point must depend on that point and the condition only.
pub(crate) fn cross_sections(
    grid: &[f64],
    conditions: &[Condition],
    states: &[State],
    (out, jac): (&mut [f64], &mut [f64]),
    pool: Option<&ThreadPool>,
    evaluate: impl Fn(&[f64], &Condition, &mut [Sigma]) + Send + Sync,
) -> Result<()> {
    check_states(states)?;
    let n = [states.len(), conditions.len(), grid.len()];
    check_len("jac", jac.len(), &n)?;
    validate_grid(grid)?;
    validate_conditions(conditions)?;
    check_len("out", out.len(), &n[1..])?;
    if grid.is_empty() || conditions.is_empty() {
        return Ok(());
    }
    // The columns of a `Sigma`.
    let columns: Vec<usize> = states
        .iter()
        .map(|s| match s {
            State::Temperature => 1,
            State::Pressure => 2,
            State::Vmr => 3,
        })
        .collect();
    let call = (grid, conditions);
    match columns[..] {
        [] => tasks(call, [], out, jac, pool, evaluate),
        [a] => tasks(call, [a], out, jac, pool, evaluate),
        [a, b] => tasks(call, [a, b], out, jac, pool, evaluate),
        [a, b, c] => tasks(call, [a, b, c], out, jac, pool, evaluate),
        // Unreachable: there are three directions, and `check_states` rejects a repeat.
        _ => {
            return Err(Error::InvalidInput(format!(
                "at most 3 state directions, not {}",
                states.len()
            )));
        }
    }
    Ok(())
}

/// Checks the arguments of a `cross_section_vjp` and returns the gradient with respect to the state,
/// row-major `[condition][T, p, VMR]`, of the scalar whose derivatives with respect to the values of
/// [`cross_sections`] are `grad`. It does not depend on the number of threads.
pub(crate) fn state_vjp(
    grid: &[f64],
    conditions: &[Condition],
    grad: &[f64],
    pool: Option<&ThreadPool>,
    evaluate: impl Fn(&[f64], &Condition, &mut [Sigma]) + Send + Sync,
) -> Result<Vec<f64>> {
    validate_grid(grid)?;
    validate_conditions(conditions)?;
    check_len("grad", grad.len(), &[conditions.len(), grid.len()])?;
    if let Some((i, g)) = grad.iter().enumerate().find(|(_, g)| !g.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "grad is not finite: {g} at index {i}"
        )));
    }
    let mut state = vec![0.0; 3 * conditions.len()];
    if grid.is_empty() || conditions.is_empty() {
        return Ok(state);
    }
    // The sums over each tile, which are then added in grid order.
    let n_tiles = grid.len().div_ceil(TILE);
    let mut sums = vec![[0.0; 3]; conditions.len() * n_tiles];
    let tasks: Vec<_> = sums.iter_mut().enumerate().collect();
    run(pool, tasks, |(task, sum)| {
        let (condition, tile) = (task / n_tiles, task % n_tiles);
        let points = tile * TILE..grid.len().min((tile + 1) * TILE);
        let mut sigma = vec![Sigma::default(); points.len()];
        evaluate(&grid[points.clone()], &conditions[condition], &mut sigma);
        let grad = &grad[condition * grid.len()..][points];
        for (g, point) in grad.iter().zip(&sigma) {
            for (sum, d) in sum.iter_mut().zip(&point[1..]) {
                *sum += g * d;
            }
        }
    });
    for (state, sums) in state.chunks_mut(3).zip(sums.chunks(n_tiles)) {
        for sum in sums {
            for (a, b) in state.iter_mut().zip(sum) {
                *a += b;
            }
        }
    }
    Ok(state)
}

/// Every (condition, tile) task of a call, for the N derivatives in the columns `columns` of a
/// [`Sigma`].
fn tasks<const N: usize>(
    (grid, conditions): (&[f64], &[Condition]),
    columns: [usize; N],
    out: &mut [f64],
    jac: &mut [f64],
    pool: Option<&ThreadPool>,
    evaluate: impl Fn(&[f64], &Condition, &mut [Sigma]) + Send + Sync,
) {
    let tasks = split::<N>(out, jac, grid.len(), TILE);
    run(pool, tasks, |mut task| {
        let mut sigma = vec![Sigma::default(); task.out.len()];
        let points = &grid[task.start..task.start + sigma.len()];
        evaluate(points, &conditions[task.condition], &mut sigma);
        for (i, point) in sigma.iter().enumerate() {
            task.out[i] = point[0];
            for (row, &column) in task.jac.iter_mut().zip(&columns) {
                row[i] = point[column];
            }
        }
    });
}
