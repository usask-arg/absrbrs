//! The continuum of carbon dioxide: the absorption by CO₂ that the sum over its lines, each tapered
//! to zero 25 cm⁻¹ from its centre, leaves out.
//!
//! With C and n given at the nodes of a uniform wavenumber grid, for a reference temperature T_ref
//! and pressure p_ref, and t = T_ref/T, the cross section per CO₂ molecule is
//!
//! σ(ν) = R(ν, T)·C(ν) t^n(ν)·t·p/p_ref, R(ν, T) = ν tanh(c₂ν/2T):
//!
//! it is proportional to the density of the air, whatever share of it is CO₂. As for water vapour, it
//! is evaluated at the nodes, and interpolated between them with the cubic of Catmull and Rom. σ
//! is zero outside the nodes.

use rayon::ThreadPool;

use super::nodes::{check, interpolate, radiation};
use super::{Sigma, cross_sections};
use crate::{Condition, Result, State};

/// The coefficients of a CO₂ continuum, for [`CarbonDioxideContinuum::new`]. The columns have one
/// value per node.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CarbonDioxideCoefficients {
    /// The nodes, cm⁻¹: at least two, increasing in equal steps.
    pub wavenumber: Vec<f64>,
    /// The coefficient C at T_ref, cm²/(molecule cm⁻¹); non-negative.
    pub coefficient: Vec<f64>,
    /// The temperature exponent n of the coefficient: C ∝ (T_ref/T)ⁿ.
    pub exponent: Vec<f64>,
    /// T_ref, K.
    pub reference_temperature: f64,
    /// p_ref, Pa.
    pub reference_pressure: f64,
}

/// A continuum of CO₂: its cross sections, per CO₂ molecule, and their derivatives with respect to
/// the state.
///
/// The one of the MT_CKD model goes with lines that are tapered
/// ([`Options::taper`](crate::Options::taper)), with the default cutoff of 25 cm⁻¹ and with
/// first-order line mixing: the total cross section of CO₂ is that of these lines plus this one.
/// Its coefficients are not part of this crate, and AER, whose model it is, does not publish them
/// as a data file; the Python package reads them from a file of another project.
#[derive(Clone, Debug, PartialEq)]
pub struct CarbonDioxideContinuum {
    coefficients: CarbonDioxideCoefficients,
    /// The step of the nodes, cm⁻¹.
    step: f64,
}

impl CarbonDioxideContinuum {
    /// A continuum with the coefficients `coefficients`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`](crate::Error::InvalidInput) if there are fewer than two nodes, the
    /// columns do not have the same length, the nodes are not in equal increasing steps, a value is
    /// not finite, a coefficient is negative, or the reference temperature or pressure is not
    /// finite and positive.
    pub fn new(coefficients: CarbonDioxideCoefficients) -> Result<CarbonDioxideContinuum> {
        let c = &coefficients;
        let step = check(
            &[
                ("wavenumber", &c.wavenumber, true),
                ("coefficient", &c.coefficient, false),
                ("exponent", &c.exponent, true),
            ],
            c.reference_temperature,
            c.reference_pressure,
        )?;
        Ok(CarbonDioxideContinuum { coefficients, step })
    }

    /// The coefficients.
    pub fn coefficients(&self) -> &CarbonDioxideCoefficients {
        &self.coefficients
    }

    /// Cross sections σ (m² per CO₂ molecule) at every grid point for every condition, into
    /// `out`, row-major `[condition][grid point]`, as
    /// [`LineByLine::cross_section`](crate::LineByLine::cross_section). They are zero outside the
    /// coefficients' nodes, and do not depend on the VMR.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`](crate::Error::InvalidInput) if the grid is not finite and strictly
    /// increasing, if a condition is invalid (see [`Condition`]), or if `out` has the wrong length;
    /// `out` is then left unchanged.
    pub fn cross_section(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        out: &mut [f64],
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        self.cross_section_state_jacobian(grid, conditions, &[], out, &mut [], pool)
    }

    /// Cross sections, as [`cross_section`](Self::cross_section), and their derivatives with
    /// respect to the state directions `states`, into `jac`, row-major
    /// `[direction][condition][grid point]`, as
    /// [`LineByLine::cross_section_state_jacobian`](crate::LineByLine::cross_section_state_jacobian).
    /// The derivative with respect to the VMR is zero. The values and each direction's row do not
    /// depend on the other directions requested, nor on the number of threads.
    ///
    /// # Errors
    ///
    /// Those of [`cross_section`](Self::cross_section), and
    /// [`Error::InvalidInput`](crate::Error::InvalidInput) if a direction is repeated or `jac` has
    /// the wrong length. On error, `out` and `jac` are left unchanged.
    pub fn cross_section_state_jacobian(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        states: &[State],
        out: &mut [f64],
        jac: &mut [f64],
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        let nodes = &self.coefficients.wavenumber;
        let evaluate = |grid: &[f64], condition: &Condition, sigma: &mut [Sigma]| {
            interpolate(nodes, self.step, grid, sigma, |j| self.node(j, condition));
        };
        let output = (out, jac);
        cross_sections(
            grid,
            conditions,
            states,
            output,
            pool,
            Condition::clone,
            evaluate,
        )
    }

    /// σ and its derivatives at the node `j`.
    fn node(&self, j: usize, condition: &Condition) -> Sigma {
        let c = &self.coefficients;
        let (temperature, p, exponent) = (condition.temperature, condition.pressure, c.exponent[j]);
        let t = c.reference_temperature / temperature;
        let [radiation, d_radiation] = radiation(c.wavenumber[j], temperature);
        // σ/(R p), m² cm per molecule and per Pa, and its derivative with respect to T.
        let sum = c.coefficient[j] * t.powf(exponent) * (1e-4 * t / c.reference_pressure);
        let d_sum = -sum * (exponent + 1.0) / temperature;
        [
            radiation * sum * p,
            (d_radiation * sum + radiation * d_sum) * p,
            radiation * sum,
            0.0,
        ]
    }
}
