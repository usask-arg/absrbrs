//! Bindings of `absrbrs::engine`, for `absrbrs.LineByLine`, `absrbrs.cross_section` and the
//! line derivatives. The arrays are 1-D and contiguous (the Python layer broadcasts the
//! conditions, sorts the grid, resolves line masks and reshapes the results); values are
//! validated by the core. The computation runs without the GIL, on a thread pool from a small
//! cache (see [`pool`]).

use std::sync::{Arc, Mutex};

use absrbrs::partition::{self, PartitionFunction, PartitionValue, TabulatedPartition};
use absrbrs::{Condition, Derivatives, LineByLine, LineParam, Options, State};
use numpy::{IntoPyArray, PyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use rayon::ThreadPool;

use crate::errors::{Fail, borrow, invalid, reserved, to_pyerr};
use crate::lines::{PyLineList, field};
use crate::special::tier;

/// The most values (σ and every requested derivative together, the line block counting
/// Σ nnz × max(1, conditions)) one call may return: 2²⁸ (2 GiB of f64). Larger requests raise
/// `InvalidInputError` before anything is allocated.
pub const MAX_CROSS_SECTION_VALUES: usize = 1 << 28;

/// The most (line, field) entries the line parameters of one call may have together: 2²⁴.
/// The core resolves them into a layout of about 100 bytes per entry, so this bounds that
/// memory (about 1.6 GiB) to the order of [`MAX_CROSS_SECTION_VALUES`]. Larger requests raise
/// `InvalidInputError` before the parameters are converted.
pub const MAX_LINE_PARAMETER_ENTRIES: usize = 1 << 24;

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
pub fn pool(py: Python<'_>, threads: usize) -> PyResult<Option<Arc<ThreadPool>>> {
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
pub fn state(py: Python<'_>, name: &str) -> PyResult<State> {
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

/// A line parameter: the kind (`"scale"`, `"offset"` or `"combination"`), the field names (one
/// for a scale or an offset, one per entry for a combination), the line indices, and the
/// weights (one per entry for a combination, empty otherwise).
type ParamSpec<'py> = (
    String,
    Vec<String>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<f64>>,
);

/// The core parameter of `spec`.
fn line_param(py: Python<'_>, spec: &ParamSpec<'_>) -> PyResult<LineParam> {
    let (kind, fields, lines, weights) = spec;
    let lines = borrow(lines)?;
    let lines = lines
        .as_slice()?
        .iter()
        .map(|&l| {
            usize::try_from(l).map_err(|_| invalid(py, format!("line index {l} is too large")))
        })
        .collect::<PyResult<Vec<usize>>>()?;
    let fields = fields
        .iter()
        .map(|name| field(py, name))
        .collect::<PyResult<Vec<_>>>()?;
    let weights = borrow(weights)?;
    let weights = weights.as_slice()?;
    match (kind.as_str(), fields.as_slice()) {
        ("scale", [f]) => Ok(LineParam::scale(*f, lines)),
        ("offset", [f]) => Ok(LineParam::offset(*f, lines)),
        ("combination", _) if fields.len() == lines.len() && weights.len() == lines.len() => {
            let entries = lines
                .iter()
                .zip(&fields)
                .zip(weights)
                .map(|((&l, &f), &w)| (l, f, w))
                .collect();
            Ok(LineParam::combination(entries))
        }
        _ => Err(invalid(
            py,
            format!(
                "malformed line parameter: kind {kind:?} with {} fields, {} lines and {} weights",
                fields.len(),
                lines.len(),
                weights.len()
            ),
        )),
    }
}

/// The conditions of the arrays `t`, `p` and `x`, which must have equal lengths.
pub fn conditions(py: Python<'_>, t: &[f64], p: &[f64], x: &[f64]) -> PyResult<Vec<Condition>> {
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
    Ok((0..t.len())
        .map(|k| Condition::new(t[k], p[k], x[k]))
        .collect())
}

/// The outputs of `cross_section`: σ, the state block, the line block, and the line block's
/// grid indices and pointers.
type Outputs<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<u64>>,
);

/// `len` zeros for the output `what`, or a `MemoryError`.
pub fn zeros(len: usize, what: &str) -> Result<Vec<f64>, Fail> {
    let mut v = reserved(len, what).map_err(Fail::Py)?;
    v.resize(len, 0.0);
    Ok(v)
}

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
    #[pyo3(signature = (
        lines, tier, cutoff, cull_below, line_mixing, subtract_pedestal, taper, van_vleck_huber,
        self_in_air, interpolate_wings, partition
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        lines: &Bound<'_, PyLineList>,
        tier: &str,
        cutoff: f64,
        cull_below: Option<f64>,
        line_mixing: bool,
        subtract_pedestal: bool,
        taper: bool,
        van_vleck_huber: bool,
        self_in_air: bool,
        interpolate_wings: bool,
        partition: Vec<Table<'_>>,
    ) -> PyResult<PyLineByLine> {
        let options = Options::default()
            .with_tier(self::tier(py, tier)?)
            .with_cutoff(cutoff)
            .with_cull_below(cull_below)
            .with_line_mixing(line_mixing)
            .with_subtract_pedestal(subtract_pedestal)
            .with_taper(taper)
            .with_van_vleck_huber(van_vleck_huber)
            .with_self_in_air(self_in_air)
            .with_interpolate_wings(interpolate_wings);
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

    /// The number of lines of the list the calculator was built from (before culling).
    fn list_len(&self) -> usize {
        self.inner.list_len()
    }

    /// σ, `[condition][point]` (flattened); the state derivatives
    /// `[direction][condition][point]` (flattened; empty without them); and the line block
    /// `[condition][parameter][value]` (flattened) with, for its values, the grid indices
    /// (over the parameters' segments, concatenated) and the pointers of each parameter's
    /// values (n_params + 1 of them), at the sorted grid `wavenumber` for the conditions
    /// (`temperature`, `pressure`, `vmr`, of equal lengths).
    #[pyo3(signature = (
        wavenumber, temperature, pressure, vmr, derivatives, line_derivatives, num_threads
    ))]
    #[allow(clippy::too_many_arguments)]
    fn cross_section<'py>(
        &self,
        py: Python<'py>,
        wavenumber: Bound<'py, PyArray1<f64>>,
        temperature: Bound<'py, PyArray1<f64>>,
        pressure: Bound<'py, PyArray1<f64>>,
        vmr: Bound<'py, PyArray1<f64>>,
        derivatives: Vec<String>,
        line_derivatives: Vec<ParamSpec<'py>>,
        num_threads: usize,
    ) -> PyResult<Outputs<'py>> {
        let states = derivatives
            .iter()
            .map(|name| state(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        // Bounded before the entries are copied, and the core's layout of them built.
        let entries = line_derivatives
            .iter()
            .map(|spec| spec.2.len())
            .fold(0usize, usize::saturating_add);
        if entries > MAX_LINE_PARAMETER_ENTRIES {
            return Err(invalid(
                py,
                format!(
                    "the line parameters have {entries} entries, more than \
                     MAX_LINE_PARAMETER_ENTRIES = {MAX_LINE_PARAMETER_ENTRIES}"
                ),
            ));
        }
        let params = line_derivatives
            .iter()
            .map(|spec| line_param(py, spec))
            .collect::<PyResult<Vec<_>>>()?;
        let grid = borrow(&wavenumber)?;
        let (t, p, x) = (borrow(&temperature)?, borrow(&pressure)?, borrow(&vmr)?);
        let (grid, t, p, x) = (
            grid.as_slice()?,
            t.as_slice()?,
            p.as_slice()?,
            x.as_slice()?,
        );
        let conditions = conditions(py, t, p, x)?;
        let n_conditions = conditions.len();
        // The layout, the size check and the line block's indices and pointers, without the
        // GIL; the layout is dropped here, before the core builds its own.
        let sized = py.detach(|| {
            let layout = self
                .inner
                .line_jacobian_layout(grid, &params)
                .map_err(Fail::Core)?;
            let nnz = layout.total_nnz();
            let n = n_conditions.checked_mul(grid.len());
            let n_lines = layout.values_len(n_conditions);
            let total = n
                .and_then(|n| n.checked_mul(1 + states.len()))
                .zip(nnz.checked_mul(n_conditions.max(1)))
                .and_then(|(a, b)| a.checked_add(b));
            let too_large = |message: String| Fail::Core(absrbrs::Error::InvalidInput(message));
            let (Some(n), Some(n_lines), Some(total)) = (n, n_lines, total) else {
                return Err(too_large("the outputs are too large".to_owned()));
            };
            if total > MAX_CROSS_SECTION_VALUES {
                return Err(too_large(format!(
                    "the outputs would hold {total} values, more than \
                     MAX_CROSS_SECTION_VALUES = {MAX_CROSS_SECTION_VALUES}"
                )));
            }
            let mut indices = reserved(nnz, "the line derivatives' indices").map_err(Fail::Py)?;
            for j in 0..layout.n_params() {
                for segment in layout.segments(j) {
                    indices.extend(segment.clone().map(|i| i as u64));
                }
            }
            let indptr: Vec<u64> = (0..=layout.n_params())
                .map(|j| layout.value_start(j) as u64)
                .collect();
            Ok((n, n_lines, indices, indptr))
        });
        let (n, n_lines, indices, indptr) = sized.map_err(|f: Fail| f.into_pyerr(py))?;
        let pool = pool(py, num_threads)?;
        let result = py.detach(|| {
            let mut out = zeros(n, "the cross sections")?;
            let mut jac = zeros(n * states.len(), "the derivatives")?;
            let mut line_jac = zeros(n_lines, "the line derivatives")?;
            let pool = pool.as_deref();
            if params.is_empty() && states.is_empty() {
                self.inner.cross_section(grid, &conditions, &mut out, pool)
            } else if params.is_empty() {
                self.inner.cross_section_state_jacobian(
                    grid,
                    &conditions,
                    &states,
                    &mut out,
                    &mut jac,
                    pool,
                )
            } else {
                self.inner.cross_section_jacobian(
                    grid,
                    &conditions,
                    Derivatives::new(&states, &params),
                    &mut out,
                    &mut jac,
                    &mut line_jac,
                    pool,
                )
            }
            .map_err(Fail::Core)?;
            Ok((out, jac, line_jac))
        });
        let (out, jac, line_jac) = result.map_err(|f: Fail| f.into_pyerr(py))?;
        Ok((
            out.into_pyarray(py),
            jac.into_pyarray(py),
            line_jac.into_pyarray(py),
            indices.into_pyarray(py),
            indptr.into_pyarray(py),
        ))
    }

    /// The vector–Jacobian product for ∂L/∂σ = `grad`, `[condition][point]` (flattened, the
    /// grid sorted), at the sorted grid `wavenumber` for the conditions: the gradient of every
    /// line field (one array per field, in the order of `absrbrs::lines::LineField::ALL`, each
    /// `list_len()` long) and of the state (`[condition][T, p, VMR]`, flattened).
    #[pyo3(signature = (grad, wavenumber, temperature, pressure, vmr, num_threads))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn vjp<'py>(
        &self,
        py: Python<'py>,
        grad: Bound<'py, PyArray1<f64>>,
        wavenumber: Bound<'py, PyArray1<f64>>,
        temperature: Bound<'py, PyArray1<f64>>,
        pressure: Bound<'py, PyArray1<f64>>,
        vmr: Bound<'py, PyArray1<f64>>,
        num_threads: usize,
    ) -> PyResult<(Vec<Bound<'py, PyArray1<f64>>>, Bound<'py, PyArray1<f64>>)> {
        let grad = borrow(&grad)?;
        let grid = borrow(&wavenumber)?;
        let (t, p, x) = (borrow(&temperature)?, borrow(&pressure)?, borrow(&vmr)?);
        let (grad, grid, t, p, x) = (
            grad.as_slice()?,
            grid.as_slice()?,
            t.as_slice()?,
            p.as_slice()?,
            x.as_slice()?,
        );
        let conditions = conditions(py, t, p, x)?;
        let pool = pool(py, num_threads)?;
        let result = py.detach(|| {
            self.inner
                .cross_section_vjp(grid, &conditions, grad, pool.as_deref())
        });
        let (fields, state) = result.map_err(|e| to_pyerr(py, e))?.into_parts();
        let fields = fields.into_iter().map(|f| f.into_pyarray(py)).collect();
        Ok((fields, state.into_pyarray(py)))
    }
}
