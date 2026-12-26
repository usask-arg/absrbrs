//! Bindings of `absrbrs::continuum`, for `absrbrs.WaterContinuum`,
//! `absrbrs.CarbonDioxideContinuum` and `absrbrs.CollisionInducedAbsorption`. As in the other
//! modules, the arrays are 1-D and contiguous, the values are validated by the core, and every
//! column returned is a fresh copy.

use std::path::PathBuf;

use absrbrs::continuum::{
    CarbonDioxideCoefficients, CarbonDioxideContinuum, CiaDataSet, CollisionInducedAbsorption,
    WaterCoefficients, WaterContinuum,
};
use absrbrs::io::{ForeignContinuum, read_hitran_cia, read_mt_ckd_water};
use absrbrs::{Condition, State};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use rayon::ThreadPool;

use crate::engine::{conditions, pool, state, zeros};
use crate::errors::{Fail, borrow, copied, invalid, to_pyerr};

/// σ, `[condition][point]`, and its state derivatives, `[direction][condition][point]` (both
/// flattened).
pub(crate) type Outputs<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

/// The arguments of a `cross_section` from Python: the sorted grid, the conditions (temperature,
/// pressure and VMR, of equal lengths), the names of the state derivatives and the number of
/// threads. The Python layer limits the size of the outputs.
pub(crate) struct Arguments<'a, 'py> {
    pub wavenumber: &'a Bound<'py, PyArray1<f64>>,
    pub conditions: [&'a Bound<'py, PyArray1<f64>>; 3],
    pub derivatives: Vec<String>,
    pub num_threads: usize,
}

impl Arguments<'_, '_> {
    /// Runs `compute`, a `cross_section_state_jacobian` of the core, without the GIL.
    pub fn run<'py>(
        self,
        py: Python<'py>,
        compute: impl Fn(
            &[f64],
            &[Condition],
            &[State],
            &mut [f64],
            &mut [f64],
            Option<&ThreadPool>,
        ) -> absrbrs::Result<()>
        + Sync,
    ) -> PyResult<Outputs<'py>> {
        let states = self
            .derivatives
            .iter()
            .map(|name| state(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let grid = borrow(self.wavenumber)?;
        let [t, p, x] = self.conditions;
        let (t, p, x) = (borrow(t)?, borrow(p)?, borrow(x)?);
        let grid = grid.as_slice()?;
        let conditions = conditions(py, t.as_slice()?, p.as_slice()?, x.as_slice()?)?;
        let n = conditions.len().saturating_mul(grid.len());
        let pool = pool(py, self.num_threads)?;
        let result = py.detach(|| {
            let mut out = zeros(n, "the cross sections")?;
            let mut jac = zeros(n.saturating_mul(states.len()), "the derivatives")?;
            compute(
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
}

/// The CO₂ continuum of a set of coefficients.
#[pyclass(frozen, module = "absrbrs._absrbrs", name = "CarbonDioxideContinuum")]
pub struct PyCarbonDioxideContinuum {
    inner: CarbonDioxideContinuum,
}

#[pymethods]
impl PyCarbonDioxideContinuum {
    /// The continuum with the given columns (one value per node), reference temperature (K) and
    /// reference pressure (Pa).
    #[staticmethod]
    fn from_columns(
        py: Python<'_>,
        wavenumber: Bound<'_, PyArray1<f64>>,
        coefficient: Bound<'_, PyArray1<f64>>,
        exponent: Bound<'_, PyArray1<f64>>,
        reference_temperature: f64,
        reference_pressure: f64,
    ) -> PyResult<PyCarbonDioxideContinuum> {
        let column =
            |array: &Bound<'_, PyArray1<f64>>, what: &str| copied(borrow(array)?.as_slice()?, what);
        let coefficients = CarbonDioxideCoefficients {
            wavenumber: column(&wavenumber, "wavenumber")?,
            coefficient: column(&coefficient, "coefficient")?,
            exponent: column(&exponent, "exponent")?,
            reference_temperature,
            reference_pressure,
        };
        let inner = py
            .detach(|| CarbonDioxideContinuum::new(coefficients))
            .map_err(|e| to_pyerr(py, e))?;
        Ok(PyCarbonDioxideContinuum { inner })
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
            "coefficient" => &c.coefficient,
            "exponent" => &c.exponent,
            _ => return Err(invalid(py, format!("unknown continuum column {name:?}"))),
        };
        Ok(copied(column, name)?.into_pyarray(py))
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
}

/// A data set: the temperature (K), the wavenumbers and the coefficients.
type DataSet<'py> = (f64, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

/// The collision-induced absorption by a pair of molecules.
#[pyclass(
    frozen,
    module = "absrbrs._absrbrs",
    name = "CollisionInducedAbsorption"
)]
pub struct PyCollisionInducedAbsorption {
    inner: CollisionInducedAbsorption,
}

#[pymethods]
impl PyCollisionInducedAbsorption {
    /// The absorption of a HITRAN `.cia` file.
    #[staticmethod]
    fn from_hitran(py: Python<'_>, path: PathBuf) -> PyResult<PyCollisionInducedAbsorption> {
        let inner = py
            .detach(|| read_hitran_cia(&path))
            .map_err(|e| to_pyerr(py, e))?;
        Ok(PyCollisionInducedAbsorption { inner })
    }

    /// The absorption in the given bands, by the pair that `pair` names (or the empty string).
    #[staticmethod]
    fn from_bands(
        py: Python<'_>,
        bands: Vec<Vec<DataSet<'_>>>,
        pair: String,
    ) -> PyResult<PyCollisionInducedAbsorption> {
        let set = |(temperature, wavenumber, coefficient): &DataSet<'_>| {
            Ok(CiaDataSet {
                temperature: *temperature,
                wavenumber: copied(borrow(wavenumber)?.as_slice()?, "wavenumber")?,
                coefficient: copied(borrow(coefficient)?.as_slice()?, "coefficient")?,
            })
        };
        let bands = bands
            .iter()
            .map(|band| band.iter().map(set).collect())
            .collect::<PyResult<Vec<Vec<CiaDataSet>>>>()?;
        let inner = py
            .detach(|| Ok(CollisionInducedAbsorption::new(bands)?.with_pair(pair)))
            .map_err(|e| to_pyerr(py, e))?;
        Ok(PyCollisionInducedAbsorption { inner })
    }

    /// The pair that the file names, or the empty string.
    fn pair(&self) -> &str {
        self.inner.pair()
    }

    /// Copies of the data sets of each band, by temperature.
    fn bands<'py>(&self, py: Python<'py>) -> PyResult<Vec<Vec<DataSet<'py>>>> {
        let set = |s: &CiaDataSet| {
            Ok((
                s.temperature,
                copied(&s.wavenumber, "wavenumber")?.into_pyarray(py),
                copied(&s.coefficient, "coefficient")?.into_pyarray(py),
            ))
        };
        let band = |band: &Vec<CiaDataSet>| band.iter().map(set).collect();
        self.inner.bands().iter().map(band).collect()
    }

    /// The cross sections and derivatives at `wavenumber` for the conditions, whose VMR is that of
    /// the partner; see [`Arguments`].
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
}
