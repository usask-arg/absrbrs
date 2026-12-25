//! Bindings of `absrbrs::tabulated`, for `absrbrs.CrossSectionTable`. As in the other modules, the
//! arrays are 1-D and contiguous, the values are validated by the core, and every column returned is
//! a fresh copy.

use std::path::PathBuf;

use absrbrs::io::{read_hitran_xsc, read_lblrtm_xs};
use absrbrs::tabulated::{CrossSectionDataSet, CrossSectionTable};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::continuum::{Arguments, Outputs};
use crate::engine::{conditions, pool};
use crate::errors::{borrow, copied, to_pyerr};

/// A data set: the temperature (K), the pressure (Pa), the wavenumbers and the cross sections.
type DataSet<'py> = (
    f64,
    f64,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// The tabulated cross sections of a molecule.
#[pyclass(frozen, module = "absrbrs._absrbrs", name = "CrossSectionTable")]
pub struct PyCrossSectionTable {
    inner: CrossSectionTable,
}

#[pymethods]
impl PyCrossSectionTable {
    /// The data sets of HITRAN `.xsc` files with one of `broadeners` and one of `references` (an
    /// empty list stands for no choice).
    #[staticmethod]
    fn from_hitran(
        py: Python<'_>,
        paths: Vec<PathBuf>,
        broadeners: Vec<String>,
        references: Vec<u32>,
    ) -> PyResult<PyCrossSectionTable> {
        let broadeners: Vec<&str> = broadeners.iter().map(String::as_str).collect();
        let inner = py
            .detach(|| read_hitran_xsc(&paths, &broadeners, &references))
            .map_err(|e| to_pyerr(py, e))?;
        Ok(PyCrossSectionTable { inner })
    }

    /// The tables of `molecule` in LBLRTM's index `path`.
    #[staticmethod]
    fn from_lblrtm(py: Python<'_>, path: PathBuf, molecule: &str) -> PyResult<PyCrossSectionTable> {
        let inner = py
            .detach(|| read_lblrtm_xs(&path, molecule))
            .map_err(|e| to_pyerr(py, e))?;
        Ok(PyCrossSectionTable { inner })
    }

    /// The cross sections in the given bands.
    #[staticmethod]
    fn from_bands(py: Python<'_>, bands: Vec<Vec<DataSet<'_>>>) -> PyResult<PyCrossSectionTable> {
        let set = |(temperature, pressure, wavenumber, cross_section): &DataSet<'_>| {
            Ok(CrossSectionDataSet {
                temperature: *temperature,
                pressure: *pressure,
                wavenumber: copied(borrow(wavenumber)?.as_slice()?, "wavenumber")?,
                cross_section: copied(borrow(cross_section)?.as_slice()?, "cross_section")?,
            })
        };
        let bands = bands
            .iter()
            .map(|band| band.iter().map(set).collect())
            .collect::<PyResult<Vec<Vec<CrossSectionDataSet>>>>()?;
        let inner = py
            .detach(|| CrossSectionTable::new(bands))
            .map_err(|e| to_pyerr(py, e))?;
        Ok(PyCrossSectionTable { inner })
    }

    /// The table with other widths for the broadening above the highest measured pressure.
    fn with_broadening(
        &self,
        py: Python<'_>,
        gamma_air: f64,
        n_air: f64,
    ) -> PyResult<PyCrossSectionTable> {
        let inner = py
            .detach(|| self.inner.clone().with_broadening(gamma_air, n_air))
            .map_err(|e| to_pyerr(py, e))?;
        Ok(PyCrossSectionTable { inner })
    }

    /// γ_air (cm⁻¹/atm at 296 K) and n_air of that broadening.
    fn broadening(&self) -> (f64, f64) {
        (self.inner.gamma_air(), self.inner.n_air())
    }

    /// The molecule that the files name, or the empty string.
    fn molecule(&self) -> &str {
        self.inner.molecule()
    }

    /// Copies of the data sets of each band, by temperature and pressure.
    fn bands<'py>(&self, py: Python<'py>) -> PyResult<Vec<Vec<DataSet<'py>>>> {
        let set = |s: &CrossSectionDataSet| {
            Ok((
                s.temperature,
                s.pressure,
                copied(&s.wavenumber, "wavenumber")?.into_pyarray(py),
                copied(&s.cross_section, "cross_section")?.into_pyarray(py),
            ))
        };
        let band = |band: &Vec<CrossSectionDataSet>| band.iter().map(set).collect();
        self.inner.bands().iter().map(band).collect()
    }

    /// The cross sections and derivatives at `wavenumber` for the conditions; see [`Arguments`].
    #[pyo3(signature = (wavenumber, temperature, pressure, vmr, derivatives, num_threads))]
    #[allow(clippy::too_many_arguments)]
    fn cross_section<'py>(
        &self,
        py: Python<'py>,
        wavenumber: Bound<'py, PyArray1<f64>>,
        temperature: Bound<'py, PyArray1<f64>>,
        pressure: Bound<'py, PyArray1<f64>>,
        vmr: Bound<'py, PyArray1<f64>>,
        derivatives: Vec<String>,
        num_threads: usize,
    ) -> PyResult<Outputs<'py>> {
        Arguments {
            wavenumber: &wavenumber,
            conditions: [&temperature, &pressure, &vmr],
            derivatives,
            num_threads,
        }
        .run(py, |grid, conditions, states, out, jac, pool| {
            self.inner
                .cross_section_state_jacobian(grid, conditions, states, out, jac, pool)
        })
    }

    /// The gradient with respect to the state, `[condition][T, p, VMR]` (flattened), of a scalar
    /// whose gradient with respect to the cross sections is `grad`, `[condition][point]` (flattened).
    #[pyo3(signature = (grad, wavenumber, temperature, pressure, vmr, num_threads))]
    #[allow(clippy::too_many_arguments)]
    fn vjp<'py>(
        &self,
        py: Python<'py>,
        grad: Bound<'py, PyArray1<f64>>,
        wavenumber: Bound<'py, PyArray1<f64>>,
        temperature: Bound<'py, PyArray1<f64>>,
        pressure: Bound<'py, PyArray1<f64>>,
        vmr: Bound<'py, PyArray1<f64>>,
        num_threads: usize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (grad, grid) = (borrow(&grad)?, borrow(&wavenumber)?);
        let (t, p, x) = (borrow(&temperature)?, borrow(&pressure)?, borrow(&vmr)?);
        let (grad, grid) = (grad.as_slice()?, grid.as_slice()?);
        let conditions = conditions(py, t.as_slice()?, p.as_slice()?, x.as_slice()?)?;
        let pool = pool(py, num_threads)?;
        let state = py
            .detach(|| {
                self.inner
                    .cross_section_vjp(grid, &conditions, grad, pool.as_deref())
            })
            .map_err(|e| to_pyerr(py, e))?;
        Ok(state.into_pyarray(py))
    }
}
