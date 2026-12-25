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

use super::{Sigma, cross_sections};
use crate::state::C2;
use crate::{Condition, Error, Result, State};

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
    /// [`Error::InvalidInput`] if there are fewer than two nodes, the columns do not have the same
    /// length, the nodes are not in equal increasing steps, a value is not finite, a coefficient
    /// is negative, or the reference temperature or pressure is not finite and positive.
    pub fn new(coefficients: WaterCoefficients) -> Result<WaterContinuum> {
        let invalid = |message: String| Err(Error::InvalidInput(message));
        let c = &coefficients;
        let n = c.wavenumber.len();
        if n < 2 {
            return invalid(format!("a continuum needs at least 2 nodes, not {n}"));
        }
        for (name, column, signed) in [
            ("wavenumber", &c.wavenumber, true),
            ("self_coefficient", &c.self_coefficient, false),
            ("self_exponent", &c.self_exponent, true),
            ("foreign_coefficient", &c.foreign_coefficient, false),
        ] {
            if column.len() != n {
                return invalid(format!(
                    "{name} has {} values, but there are {n} nodes",
                    column.len()
                ));
            }
            let bad = |v: &f64| !v.is_finite() || (!signed && *v < 0.0);
            if let Some(i) = column.iter().position(bad) {
                let rule = if signed { "" } else { " and non-negative" };
                return invalid(format!(
                    "{name} must be finite{rule}, not {} at index {i}",
                    column[i]
                ));
            }
        }
        for (name, value) in [
            ("reference_temperature", c.reference_temperature),
            ("reference_pressure", c.reference_pressure),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return invalid(format!("{name} must be finite and positive, not {value}"));
            }
        }
        let first = c.wavenumber[0];
        let step = (c.wavenumber[n - 1] - first) / (n - 1) as f64;
        // Each step itself too, so that every interval has a positive width.
        let uneven = (1..n).find(|&i| {
            let (at, before) = (c.wavenumber[i], c.wavenumber[i - 1]);
            (at - (first + i as f64 * step)).abs() > 1e-6 * step || at <= before
        });
        if let Some(i) = uneven.or((step <= 0.0).then_some(1)) {
            return invalid(format!(
                "the nodes must increase in equal steps, but {} and {} at index {i} do not fit",
                c.wavenumber[i - 1],
                c.wavenumber[i]
            ));
        }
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
    /// [`Error::InvalidInput`] if the grid is not finite and strictly increasing, if a condition
    /// is invalid (see [`Condition`]), or if `out` has the wrong length; `out` is then left
    /// unchanged.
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
    /// Those of [`cross_section`](Self::cross_section), and [`Error::InvalidInput`] if a direction
    /// is repeated or `jac` has the wrong length. On error, `out` and `jac` are left unchanged.
    pub fn cross_section_state_jacobian(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        states: &[State],
        out: &mut [f64],
        jac: &mut [f64],
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        let evaluate = |grid: &[f64], condition: &Condition, sigma: &mut [Sigma]| {
            self.evaluate(grid, condition, sigma);
        };
        cross_sections(grid, conditions, states, (out, jac), pool, evaluate)
    }

    /// σ and its derivatives at the points `grid` for `condition`, into `sigma` (zeros).
    fn evaluate(&self, grid: &[f64], condition: &Condition, sigma: &mut [Sigma]) {
        let nodes = &self.coefficients.wavenumber;
        let last = nodes.len() - 1;
        // The interval of nodes that holds ν, for ν between the first node and the last.
        let interval = |nu: f64| (((nu - nodes[0]) / self.step) as usize).min(last - 1);
        let inside = |nu: f64| nodes[0] <= nu && nu <= nodes[last];
        let covered = grid.partition_point(|&nu| nu < nodes[0])
            ..grid.partition_point(|&nu| nu <= nodes[last]);
        // The nodes that the points read: those of their intervals, and one more on either side.
        let first = covered.clone().next().map_or(0, |i| interval(grid[i]));
        let end = covered.clone().next_back().map(|i| interval(grid[i]) + 1);
        let values: Vec<Sigma> = end.map_or(Vec::new(), |end| {
            let inner: Vec<Sigma> = (first..=end).map(|j| self.node(j, condition)).collect();
            // Beyond the ends, on the straight line through the last two nodes.
            let beyond = |a: Sigma, b: Sigma| std::array::from_fn(|k| 2.0 * a[k] - b[k]);
            let n = inner.len();
            let below = match first {
                0 => beyond(inner[0], inner[1]),
                j => self.node(j - 1, condition),
            };
            let above = if end == last {
                beyond(inner[n - 1], inner[n - 2])
            } else {
                self.node(end + 1, condition)
            };
            let mut all = Vec::with_capacity(n + 2);
            all.push(below);
            all.extend(inner);
            all.push(above);
            all
        });
        for (&nu, point) in grid.iter().zip(sigma) {
            if inside(nu) {
                let j = interval(nu);
                let weights = catmull_rom((nu - nodes[j]) / self.step);
                let around = &values[j - first..j - first + 4];
                for (weight, node) in weights.iter().zip(around) {
                    for (p, v) in point.iter_mut().zip(node) {
                        *p += weight * v;
                    }
                }
            }
        }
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
        // The radiation term (even in ν) and its derivative with respect to T.
        let u = 0.5 * C2 * nu / temperature;
        let radiation = nu * u.tanh();
        let d_radiation = -nu * u / (temperature * u.cosh() * u.cosh());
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

/// The weights of the values at −1, 0, 1 and 2 in their interpolation at `s` in 0..=1 with the
/// cubic of Catmull and Rom: through the values at 0 and 1, with the slopes of the chords across
/// them (the cubic convolution of Keys with a = −1/2; exact for a parabola).
fn catmull_rom(s: f64) -> [f64; 4] {
    let r = 1.0 - s;
    [
        -0.5 * s * r * r,
        r * (1.0 + s - 1.5 * s * s),
        s * (1.0 + r - 1.5 * r * r),
        -0.5 * r * s * s,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cubic_passes_through_the_values_and_keeps_parabolas() {
        assert_eq!(catmull_rom(0.0), [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(catmull_rom(1.0), [0.0, 0.0, 1.0, 0.0]);
        for i in 0..=20 {
            let s = f64::from(i) / 20.0;
            let w = catmull_rom(s);
            for (power, expected) in [(0, 1.0), (1, s), (2, s * s)] {
                let at = [-1.0f64, 0.0, 1.0, 2.0].map(|x| x.powi(power));
                let sum: f64 = w.iter().zip(at).map(|(w, v)| w * v).sum();
                assert!((sum - expected).abs() <= 1e-15, "s = {s}, power {power}");
            }
            // Keys' kernel, at the distances 1 + s, s, 1 − s and 2 − s.
            let near = |d: f64| 1.5 * d.powi(3) - 2.5 * d * d + 1.0;
            let far = |d: f64| -0.5 * d.powi(3) + 2.5 * d * d - 4.0 * d + 2.0;
            let keys = [far(1.0 + s), near(s), near(1.0 - s), far(2.0 - s)];
            for (a, b) in w.iter().zip(keys) {
                assert!((a - b).abs() <= 2e-15, "s = {s}");
            }
        }
    }
}
