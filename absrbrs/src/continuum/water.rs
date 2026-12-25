//! The water-vapour continuum: the absorption by H₂O that the sum over its lines, cut off 25 cm⁻¹
//! from each and without its pedestal, leaves out.
//!
//! With C_s, n and C_f given at the nodes of a uniform wavenumber grid, for a reference
//! temperature T_ref and pressure p_ref, and t = T_ref/T, the cross section per H₂O molecule is
//!
//! σ(ν) = R(ν, T)·\[C_s(ν) t^n(ν)·VMR + C_f(ν)·(1 − VMR)\]·t·p/p_ref, R(ν, T) = ν tanh(c₂ν/2T):
//!
//! the self and the foreign part are proportional to the densities of H₂O and of the rest of the
//! air. The product with R is evaluated at the nodes, and interpolated between them with the
//! cubic of Catmull and Rom, as the MT_CKD model does. σ is zero outside the nodes.

use rayon::ThreadPool;

use super::nodes::{check, interpolate, radiation};
use super::{Sigma, cross_sections};
use crate::{Condition, Result, State};

/// The coefficients of a water-vapour continuum, for [`WaterContinuum::new`]. The columns have
/// one value per node.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WaterCoefficients {
    /// The nodes, cm⁻¹: at least two, increasing in equal steps.
    pub wavenumber: Vec<f64>,
    /// The self coefficient C_s at T_ref, cm²/(molecule cm⁻¹); non-negative.
    pub self_coefficient: Vec<f64>,
    /// The temperature exponent n of the self coefficient: C_s ∝ (T_ref/T)ⁿ.
    pub self_exponent: Vec<f64>,
    /// The foreign coefficient C_f at T_ref, cm²/(molecule cm⁻¹); non-negative.
    pub foreign_coefficient: Vec<f64>,
    /// T_ref, K.
    pub reference_temperature: f64,
    /// p_ref, Pa.
    pub reference_pressure: f64,
}

/// A water-vapour continuum: its cross sections, per H₂O molecule, and their derivatives with
/// respect to the state.
///
/// [`read_mt_ckd_water`](crate::io::read_mt_ckd_water) makes one from AER's MT_CKD file, which is
/// not part of this crate. The total cross section of H₂O is that of its lines, without their
/// pedestals ([`Options::subtract_pedestal`](crate::Options::subtract_pedestal)) and with the
/// default cutoff of 25 cm⁻¹, plus this one.
#[derive(Clone, Debug, PartialEq)]
pub struct WaterContinuum {
    coefficients: WaterCoefficients,
    /// The step of the nodes, cm⁻¹.
    step: f64,
    title: String,
}

impl WaterContinuum {
    /// A continuum with the coefficients `coefficients`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`](crate::Error::InvalidInput) if there are fewer than two nodes, the
    /// columns do not have the same length, the nodes are not in equal increasing steps, a value is
    /// not finite, a coefficient is negative, or the reference temperature or pressure is not
    /// finite and positive.
    pub fn new(coefficients: WaterCoefficients) -> Result<WaterContinuum> {
        let c = &coefficients;
        let step = check(
            &[
                ("wavenumber", &c.wavenumber, true),
                ("self_coefficient", &c.self_coefficient, false),
                ("self_exponent", &c.self_exponent, true),
                ("foreign_coefficient", &c.foreign_coefficient, false),
            ],
            c.reference_temperature,
            c.reference_pressure,
        )?;
        Ok(WaterContinuum {
            coefficients,
            step,
            title: String::new(),
        })
    }

    pub(crate) fn with_title(mut self, title: String) -> WaterContinuum {
        self.title = title;
        self
    }

    /// The coefficients.
    pub fn coefficients(&self) -> &WaterCoefficients {
        &self.coefficients
    }

    /// The title of the file the coefficients come from, which names the model's version; empty
    /// for coefficients given to [`new`](Self::new).
    pub fn title(&self) -> &str {
        &self.title
    }

    /// Cross sections σ (m² per H₂O molecule) at every grid point for every condition, into
    /// `out`, row-major `[condition][grid point]`, as
    /// [`LineByLine::cross_section`](crate::LineByLine::cross_section). They are zero outside the
    /// coefficients' nodes.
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
    /// The values and each direction's row do not depend on the other directions requested, nor on
    /// the number of threads.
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
        let (nu, temperature, p, vmr) = (
            c.wavenumber[j],
            condition.temperature,
            condition.pressure,
            condition.vmr,
        );
        let t = c.reference_temperature / temperature;
        let [radiation, d_radiation] = radiation(nu, temperature);
        // σ/(R p) of pure H₂O and of traces of it, m² cm per molecule and per Pa.
        let density = 1e-4 * t / c.reference_pressure;
        let exponent = c.self_exponent[j];
        let own = c.self_coefficient[j] * t.powf(exponent) * density;
        let foreign = c.foreign_coefficient[j] * density;
        let sum = own * vmr + foreign * (1.0 - vmr);
        let d_sum = -(own * vmr * (exponent + 1.0) + foreign * (1.0 - vmr)) / temperature;
        [
            radiation * sum * p,
            (d_radiation * sum + radiation * d_sum) * p,
            radiation * sum,
            radiation * (own - foreign) * p,
        ]
    }
}
