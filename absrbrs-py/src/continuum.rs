//! Bindings of `absrbrs::continuum`, for `absrbrs.WaterContinuum`. As in the other modules, the
//! arrays are 1-D and contiguous, the values are validated by the core, and every column returned
//! is a fresh copy.

use std::path::PathBuf;

use absrbrs::continuum::{WaterCoefficients, WaterContinuum};
use absrbrs::io::{ForeignContinuum, read_mt_ckd_water};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::engine::{conditions, pool, state, zeros};
use crate::errors::{Fail, borrow, copied, invalid, to_pyerr};

/// The water-vapour continuum of a set of coefficients.
#[pyclass(frozen, module = "absrbrs._absrbrs", name = "WaterContinuum")]
pub struct PyWaterContinuum {
    inner: WaterContinuum,
}

#[pymethods]
impl PyWaterContinuum {
    /// The continuum of AER's MT_CKD netCDF file, with its `"standard"` or its `"closure"`
    /// foreign coefficients.
    #[staticmethod]
    fn from_mt_ckd(py: Python<'_>, path: PathBuf, foreign: &str) -> PyResult<PyWaterContinuum> {
        let foreign = match foreign {
            "standard" => ForeignContinuum::Standard,
            "closure" => ForeignContinuum::Closure,
            _ => {
                return Err(invalid(
                    py,
                    format!(
                        "unknown foreign continuum {foreign:?}: expected \"standard\" or \
                         \"closure\""
                    ),
                ));
            }
        };
        let inner = py
            .detach(|| read_mt_ckd_water(&path, foreign))
            .map_err(|e| to_pyerr(py, e))?;
        Ok(PyWaterContinuum { inner })
    }

    /// The continuum with the given columns (one value per node), reference temperature (K) and
    /// reference pressure (Pa).
    #[staticmethod]
    fn from_columns(
        py: Python<'_>,
        wavenumber: Bound<'_, PyArray1<f64>>,
        self_coefficient: Bound<'_, PyArray1<f64>>,
        self_exponent: Bound<'_, PyArray1<f64>>,
        foreign_coefficient: Bound<'_, PyArray1<f64>>,
        reference_temperature: f64,
        reference_pressure: f64,
    ) -> PyResult<PyWaterContinuum> {
        let column =
            |array: &Bound<'_, PyArray1<f64>>, what: &str| copied(borrow(array)?.as_slice()?, what);
        let coefficients = WaterCoefficients {
            wavenumber: column(&wavenumber, "wavenumber")?,
            self_coefficient: column(&self_coefficient, "self_coefficient")?,
            self_exponent: column(&self_exponent, "self_exponent")?,
            foreign_coefficient: column(&foreign_coefficient, "foreign_coefficient")?,
            reference_temperature,
            reference_pressure,
        };
        let inner = py
            .detach(|| WaterContinuum::new(coefficients))
            .map_err(|e| to_pyerr(py, e))?;
        Ok(PyWaterContinuum { inner })
    }

    /// The title of the file, or the empty string.
    fn title(&self) -> &str {
        self.inner.title()
    }

    /// The reference temperature (K) and pressure (Pa).
    fn reference(&self) -> (f64, f64) {
        let c = self.inner.coefficients();
        (c.reference_temperature, c.reference_pressure)
    }

    /// A copy of the column `name`.
    fn column<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let c = self.inner.coefficients();
        let column = match name {
            "wavenumber" => &c.wavenumber,
            "self_coefficient" => &c.self_coefficient,
            "self_exponent" => &c.self_exponent,
            "foreign_coefficient" => &c.foreign_coefficient,
            _ => return Err(invalid(py, format!("unknown continuum column {name:?}"))),
        };
        Ok(copied(column, name)?.into_pyarray(py))
    }

    /// σ, `[condition][point]`, and its state derivatives, `[direction][condition][point]` (both
    /// flattened), at the sorted grid `wavenumber` for the conditions. The Python layer limits
    /// the size of the outputs.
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
        let grid = grid.as_slice()?;
        let conditions = conditions(py, t.as_slice()?, p.as_slice()?, x.as_slice()?)?;
        let n = conditions.len().saturating_mul(grid.len());
        let pool = pool(py, num_threads)?;
        let result = py.detach(|| {
            let mut out = zeros(n, "the cross sections")?;
            let mut jac = zeros(n.saturating_mul(states.len()), "the derivatives")?;
            self.inner
                .cross_section_state_jacobian(
                    grid,
                    &conditions,
                    &states,
                    &mut out,
                    &mut jac,
                    pool.as_deref(),
                )
                .map_err(Fail::Core)?;
            Ok((out, jac))
        });
        let (out, jac) = result.map_err(|f: Fail| f.into_pyerr(py))?;
        Ok((out.into_pyarray(py), jac.into_pyarray(py)))
    }
}
