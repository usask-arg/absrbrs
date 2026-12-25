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

use std::sync::{Arc, Mutex, PoisonError};

use rayon::ThreadPool;

use crate::engine::tile::split;
use crate::engine::{check_len, check_states, run, validate_conditions, validate_grid};
use crate::{Condition, Error, Result, State, TILE};

/// σ and its derivatives with respect to T, p and VMR at one point, m²/molecule.
pub(crate) type Sigma = [f64; 4];

/// Checks the arguments of a `cross_section_state_jacobian` and fills `out` and `jac` from
/// `evaluate`, which gives σ and its derivatives at the points of a tile for one condition, into
/// zeros, given what `prepare` made of the condition, once for all its tiles. Every output of a point
/// must depend on that point and the condition only.
pub(crate) fn cross_sections<P: Send + Sync>(
    grid: &[f64],
    conditions: &[Condition],
    states: &[State],
    (out, jac): (&mut [f64], &mut [f64]),
    pool: Option<&ThreadPool>,
    prepare: impl Fn(&Condition) -> P + Send + Sync,
    evaluate: impl Fn(&[f64], &P, &mut [Sigma]) + Send + Sync,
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
    let prepared = Prepared::new(conditions, grid.len().div_ceil(TILE), prepare);
    let evaluate = |start: usize, condition: usize, sigma: &mut [Sigma]| {
        let points = &grid[start..start + sigma.len()];
        prepared.with(condition, |p| evaluate(points, p, sigma));
    };
    let n_grid = grid.len();
    match columns[..] {
        [] => tasks(n_grid, [], out, jac, pool, evaluate),
        [a] => tasks(n_grid, [a], out, jac, pool, evaluate),
        [a, b] => tasks(n_grid, [a, b], out, jac, pool, evaluate),
        [a, b, c] => tasks(n_grid, [a, b, c], out, jac, pool, evaluate),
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
pub(crate) fn state_vjp<P: Send + Sync>(
    grid: &[f64],
    conditions: &[Condition],
    grad: &[f64],
    pool: Option<&ThreadPool>,
    prepare: impl Fn(&Condition) -> P + Send + Sync,
    evaluate: impl Fn(&[f64], &P, &mut [Sigma]) + Send + Sync,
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
    let prepared = Prepared::new(conditions, n_tiles, prepare);
    run(pool, tasks, |(task, sum)| {
        let (condition, tile) = (task / n_tiles, task % n_tiles);
        let points = tile * TILE..grid.len().min((tile + 1) * TILE);
        let mut sigma = vec![Sigma::default(); points.len()];
        prepared.with(condition, |p| {
            evaluate(&grid[points.clone()], p, &mut sigma);
        });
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

/// What `prepare` makes of each condition: for the first of its tiles, and dropped after the last, so
/// that a call with many conditions holds those of the ones in progress only.
struct Prepared<'a, P, F> {
    conditions: &'a [Condition],
    prepare: F,
    /// For each condition, how many tiles are left, and what they share once one has started.
    shared: Vec<Mutex<(usize, Option<Arc<P>>)>>,
}

impl<'a, P, F: Fn(&Condition) -> P> Prepared<'a, P, F> {
    fn new(conditions: &'a [Condition], n_tiles: usize, prepare: F) -> Self {
        let shared = conditions.iter().map(|_| Mutex::new((n_tiles, None)));
        Prepared {
            conditions,
            prepare,
            shared: shared.collect(),
        }
    }

    /// Does one of the tiles of the condition at the index `condition`.
    fn with(&self, condition: usize, tile: impl FnOnce(&P)) {
        let lock = || {
            let slot = self.shared[condition].lock();
            slot.unwrap_or_else(PoisonError::into_inner)
        };
        let make = || Arc::new((self.prepare)(&self.conditions[condition]));
        let prepared = Arc::clone(lock().1.get_or_insert_with(make));
        tile(&prepared);
        let mut slot = lock();
        slot.0 -= 1;
        if slot.0 == 0 {
            slot.1 = None;
        }
    }
}

/// Every (condition, tile) task of a call on a grid of `n_grid` points, for the N derivatives in the
/// columns `columns` of a [`Sigma`]. `evaluate` takes the tile's first point and the condition's index.
fn tasks<const N: usize>(
    n_grid: usize,
    columns: [usize; N],
    out: &mut [f64],
    jac: &mut [f64],
    pool: Option<&ThreadPool>,
    evaluate: impl Fn(usize, usize, &mut [Sigma]) + Send + Sync,
) {
    let tasks = split::<N>(out, jac, n_grid, TILE);
    run(pool, tasks, |mut task| {
        let mut sigma = vec![Sigma::default(); task.out.len()];
        evaluate(task.start, task.condition, &mut sigma);
        for (i, point) in sigma.iter().enumerate() {
            task.out[i] = point[0];
            for (row, &column) in task.jac.iter_mut().zip(&columns) {
                row[i] = point[column];
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    use super::*;

    /// What the tiles of a condition share is made once, and dropped before the next condition's is made
    /// when the tiles are done one after the other.
    #[test]
    fn conditions_are_prepared_once_and_dropped() {
        static MADE: AtomicUsize = AtomicUsize::new(0);
        static ALIVE: AtomicUsize = AtomicUsize::new(0);
        struct Counted(f64);
        impl Drop for Counted {
            fn drop(&mut self) {
                ALIVE.fetch_sub(1, SeqCst);
            }
        }
        let prepare = |c: &Condition| {
            MADE.fetch_add(1, SeqCst);
            ALIVE.fetch_add(1, SeqCst);
            Counted(c.temperature)
        };
        let grid: Vec<f64> = (0..2 * TILE + 5).map(|i| i as f64).collect();
        let conditions = [200.0, 220.0, 240.0, 260.0].map(|t| Condition::new(t, 1e4, 0.0));
        let mut expected = Vec::new();
        for c in &conditions {
            expected.extend(grid.iter().map(|nu| nu * c.temperature));
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build();
        for (pool, most) in [(None, 1), (Some(&pool.unwrap()), conditions.len())] {
            let evaluate = |points: &[f64], counted: &Counted, sigma: &mut [Sigma]| {
                assert!((1..=most).contains(&ALIVE.load(SeqCst)));
                for (nu, sigma) in points.iter().zip(sigma) {
                    *sigma = [nu * counted.0; 4];
                }
            };
            let mut out = vec![0.0; expected.len()];
            let output = (&mut out[..], &mut [][..]);
            cross_sections(&grid, &conditions, &[], output, pool, prepare, evaluate).unwrap();
            assert_eq!(out, expected);
            let grad = vec![1.0; out.len()];
            state_vjp(&grid, &conditions, &grad, pool, prepare, evaluate).unwrap();
            assert_eq!(MADE.swap(0, SeqCst), 2 * conditions.len());
            assert_eq!(ALIVE.load(SeqCst), 0);
        }
    }
}
