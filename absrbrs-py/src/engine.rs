//! Bindings of `absrbrs::engine`, for `absrbrs.LineByLine` and `absrbrs.cross_section`. The
//! arrays are 1-D and contiguous (the Python layer broadcasts the conditions, sorts the grid
//! and reshapes the results); values are validated by the core. The computation runs without
//! the GIL, on a thread pool from a small cache (see [`pool`]).

use std::sync::{Arc, Mutex};

use absrbrs::partition::{self, PartitionFunction, PartitionValue, TabulatedPartition};
use absrbrs::{Condition, LineByLine, Options, State};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use rayon::ThreadPool;

use crate::errors::{borrow, invalid, reserved, to_pyerr};
use crate::lines::PyLineList;
use crate::special::tier;

/// The most values (σ and every requested derivative together) one call may return: 2²⁸
/// (2 GiB of f64). Larger requests raise `InvalidInputError` before anything is allocated.
pub const MAX_CROSS_SECTION_VALUES: usize = 1 << 28;

/// The most threads a call may ask for.
pub const MAX_THREADS: usize = 1024;

/// The most thread pools kept between calls, so at most `MAX_POOLS * MAX_THREADS` idle threads.
const MAX_POOLS: usize = 4;

/// The user's tables for their isotopologues, TIPS-2021 for the others.
struct UserThenTips(TabulatedPartition);

impl PartitionFunction for UserThenTips {
    fn evaluate(
        &self,
        molecule: u16,
        isotopologue: u16,
        temperature: f64,
    ) -> absrbrs::Result<PartitionValue> {
        match self.0.evaluate(molecule, isotopologue, temperature) {
            Err(absrbrs::Error::MissingPartitionFunction { .. }) => {
                partition::tips2021().evaluate(molecule, isotopologue, temperature)
            }
            other => other,
        }
    }

    fn temperature_range(&self, molecule: u16, isotopologue: u16) -> Option<(f64, f64)> {
        self.0
            .temperature_range(molecule, isotopologue)
            .or_else(|| partition::tips2021().temperature_range(molecule, isotopologue))
    }
}

/// The pool for `threads` threads (`None` for one thread: the call runs serially).
///
/// The pools are kept between calls in a least-recently-used cache of at most [`MAX_POOLS`]
/// pools, one per thread count, so the cache holds at most `MAX_POOLS * MAX_THREADS` idle
/// threads. A pool is created on first use; using a thread count that is not cached when the
/// cache is full drops the least recently used pool. A call holds its own `Arc` of its pool,
/// so a pool evicted while a call is running ends its threads only when that call returns.
fn pool(py: Python<'_>, threads: usize) -> PyResult<Option<Arc<ThreadPool>>> {
    /// Most recently used last.
    static POOLS: Mutex<Vec<(usize, Arc<ThreadPool>)>> = Mutex::new(Vec::new());
    if threads == 0 || threads > MAX_THREADS {
        return Err(invalid(
            py,
            format!("num_threads must be 1 to {MAX_THREADS}, not {threads}"),
        ));
    }
    if threads == 1 {
        return Ok(None);
    }
    let mut pools = POOLS
        .lock()
        .map_err(|_| PyRuntimeError::new_err("the thread-pool cache is poisoned"))?;
    if let Some(k) = pools.iter().position(|(n, _)| *n == threads) {
        let entry = pools.remove(k);
        let pool = Arc::clone(&entry.1);
        pools.push(entry);
        return Ok(Some(pool));
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("absrbrs-{i}"))
        .build()
        .map_err(|e| PyRuntimeError::new_err(format!("cannot start {threads} threads: {e}")))?;
    let pool = Arc::new(pool);
    let evicted = if pools.len() >= MAX_POOLS {
        Some(pools.remove(0))
    } else {
        None
    };
    pools.push((threads, Arc::clone(&pool)));
    drop(pools);
    // Dropped outside the lock: the last `Arc` of a pool ends its threads.
    drop(evicted);
    Ok(Some(pool))
}

/// The state direction called `name`.
fn state(py: Python<'_>, name: &str) -> PyResult<State> {
    match name {
        "temperature" => Ok(State::Temperature),
        "pressure" => Ok(State::Pressure),
        "vmr" => Ok(State::Vmr),
        _ => Err(invalid(
            py,
            format!(
                "unknown derivative {name:?}: expected \"temperature\", \"pressure\" or \"vmr\""
            ),
        )),
    }
}

/// A user partition table: molecule, isotopologue, temperatures (K) and Q.
type Table<'py> = (
    u16,
    u16,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// A line-by-line calculator: a line list prepared for repeated evaluation.
#[pyclass(frozen, module = "absrbrs._absrbrs", name = "LineByLine")]
pub struct PyLineByLine {
    inner: LineByLine,
}

#[pymethods]
impl PyLineByLine {
    /// Prepares `lines` with the options and the user partition tables `partition` (TIPS-2021
    /// for the isotopologues without one).
    #[new]
    #[pyo3(signature = (lines, tier, cutoff, cull_below, partition))]
    fn new(
        py: Python<'_>,
        lines: &Bound<'_, PyLineList>,
        tier: &str,
        cutoff: f64,
        cull_below: Option<f64>,
        partition: Vec<Table<'_>>,
    ) -> PyResult<PyLineByLine> {
        let options = Options::default()
            .with_tier(self::tier(py, tier)?)
            .with_cutoff(cutoff)
            .with_cull_below(cull_below);
        let mut tables = TabulatedPartition::new();
        for (molecule, isotopologue, temperature, q) in &partition {
            let (temperature, q) = (borrow(temperature)?, borrow(q)?);
            tables
                .insert(
                    *molecule,
                    *isotopologue,
                    temperature.as_slice()?,
                    q.as_slice()?,
                )
                .map_err(|e| to_pyerr(py, e))?;
        }
        let user = !partition.is_empty();
        let list = lines.get().inner();
        let result = py.detach(|| {
            if user {
                LineByLine::new(list, UserThenTips(tables), options)
            } else {
                LineByLine::new(list, partition::tips2021(), options)
            }
        });
        let inner = result.map_err(|e| to_pyerr(py, e))?;
        Ok(PyLineByLine { inner })
    }

    /// The number of lines evaluated (after culling).
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// σ, `[condition][point]` (flattened), and the derivatives `[direction][condition][point]`
    /// (flattened; empty without derivatives), at the sorted grid `wavenumber` for the
    /// conditions (`temperature`, `pressure`, `vmr`, of equal lengths).
    #[pyo3(signature = (wavenumber, temperature, pressure, vmr, derivatives, num_threads))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn cross_section<'py>(
        &self,
        py: Python<'py>,
        wavenumber: Bound<'py, PyArray1<f64>>,
        temperature: Bound<'py, PyArray1<f64>>,
        pressure: Bound<'py, PyArray1<f64>>,
        vmr: Bound<'py, PyArray1<f64>>,
        derivatives: Vec<String>,
        num_threads: usize,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let states = derivatives
            .iter()
            .map(|name| state(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let grid = borrow(&wavenumber)?;
        let (t, p, x) = (borrow(&temperature)?, borrow(&pressure)?, borrow(&vmr)?);
        let (grid, t, p, x) = (
            grid.as_slice()?,
            t.as_slice()?,
            p.as_slice()?,
            x.as_slice()?,
        );
        if t.len() != p.len() || t.len() != x.len() {
            return Err(invalid(
                py,
                format!(
                    "temperature, pressure and vmr have {}, {} and {} values",
                    t.len(),
                    p.len(),
                    x.len()
                ),
            ));
        }
        let n = t.len().checked_mul(grid.len());
        let total = n.and_then(|n| n.checked_mul(1 + states.len()));
        let (Some(n), Some(total)) = (n, total) else {
            return Err(invalid(py, "the outputs are too large".to_owned()));
        };
        if total > MAX_CROSS_SECTION_VALUES {
            return Err(invalid(
                py,
                format!(
                    "the outputs would hold {total} values, more than \
                     MAX_CROSS_SECTION_VALUES = {MAX_CROSS_SECTION_VALUES}"
                ),
            ));
        }
        let pool = pool(py, num_threads)?;
        let conditions: Vec<Condition> = (0..t.len())
            .map(|k| Condition::new(t[k], p[k], x[k]))
            .collect();
        let mut out = reserved(n, "the cross sections")?;
        out.resize(n, 0.0);
        let mut jac = reserved(n * states.len(), "the derivatives")?;
        jac.resize(n * states.len(), 0.0);
        let result = py.detach(|| {
            let pool = pool.as_deref();
            if states.is_empty() {
                self.inner.cross_section(grid, &conditions, &mut out, pool)
            } else {
                self.inner.cross_section_state_jacobian(
                    grid,
                    &conditions,
                    &states,
                    &mut out,
                    &mut jac,
                    pool,
                )
            }
        });
        result.map_err(|e| to_pyerr(py, e))?;
        Ok((out.into_pyarray(py), jac.into_pyarray(py)))
    }
}
