//! The radiation term R(ν, T) = ν tanh(c₂ν/2T): what turns the squared dipole moments of the
//! transitions into absorption, stimulated emission included.

use super::C2;

/// R = ν tanh(c₂ν/2T), cm⁻¹ (even in ν, and never negative).
pub(crate) fn radiation(nu: f64, temperature: f64) -> f64 {
    nu * (0.5 * C2 * nu / temperature).tanh()
}

/// ∂ln R/∂T (K⁻¹) and ∂ln R/∂ν (cm): with u = c₂ν/T and h = u/sinh u, −h/T and (1 + h)/ν. The
/// second is infinite at ν = 0.
pub(crate) fn radiation_log_slopes(nu: f64, temperature: f64) -> [f64; 2] {
    let u = C2 * nu / temperature;
    // h → 1 at u = 0, and 0 where sinh u overflows to ∞.
    let h = if u == 0.0 { 1.0 } else { u / u.sinh() };
    [-h / temperature, (1.0 + h) / nu]
}

/// The largest c₂ (ν − ν_m)/2T of a run of points for [`RadiationRun`].
const SMALL: f64 = 1e-3;

/// R at points near each other: tanh(a + b) = (tanh a + tanh b)/(1 + tanh a tanh b) with one a for
/// all of them and a series for tanh b, as exact as `tanh` and without a call per point.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RadiationRun {
    middle: f64,
    /// c₂/2T.
    scale: f64,
    temperature: f64,
    /// tanh of `scale` × `middle`.
    tanh: f64,
}

impl RadiationRun {
    /// For the points from `low` to `high` (cm⁻¹); `None` if they are too far apart, or so near ν =
    /// 0 that the two parts of tanh cancel.
    pub(crate) fn new(low: f64, high: f64, temperature: f64) -> Option<RadiationRun> {
        let scale = 0.5 * C2 / temperature;
        let middle = low + 0.5 * (high - low);
        let is_one = (high - low) * scale <= SMALL && low >= high - low;
        is_one.then(|| RadiationRun {
            middle,
            scale,
            temperature,
            tanh: (scale * middle).tanh(),
        })
    }

    /// tanh(c₂ν/2T).
    #[inline(always)]
    fn tanh(&self, nu: f64) -> f64 {
        let b = (nu - self.middle) * self.scale;
        let bb = b * b;
        // The next term is 17/315 b⁷: less than 10⁻¹⁹ of b.
        let t = b * (1.0 + bb * (-1.0 / 3.0 + bb * (2.0 / 15.0)));
        (self.tanh + t) / (1.0 + self.tanh * t)
    }

    /// [`radiation`].
    #[inline(always)]
    pub(crate) fn at(&self, nu: f64) -> f64 {
        nu * self.tanh(nu)
    }

    /// The first of [`radiation_log_slopes`]: u/sinh u = u (1 − t²)/2t for u = c₂ν/T and t = tanh
    /// u/2.
    #[inline(always)]
    pub(crate) fn log_slope(&self, nu: f64) -> f64 {
        let t = self.tanh(nu);
        let u = self.scale * nu;
        let h = if u == 0.0 {
            1.0
        } else {
            u * ((1.0 - t) * (1.0 + t)) / t
        };
        -h / self.temperature
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_equals_the_points() {
        for first in [0.2, 0.4, 22.0, 667.0, 4300.0, 20000.0] {
            for t in [100.0, 296.0, 1000.0] {
                let points: Vec<f64> = (0..32).map(|i| first + 0.004 * f64::from(i)).collect();
                let run = RadiationRun::new(points[0], points[31], t).unwrap();
                for nu in points {
                    let (r, slope) = (radiation(nu, t), radiation_log_slopes(nu, t)[0]);
                    assert!((run.at(nu) - r).abs() <= 1e-15 * r, "R at {nu}, {t}");
                    let error = (run.log_slope(nu) - slope).abs();
                    // The rounding of 1 − t², times u/2.
                    let most = 1e-15 * (1.0 + 0.5 * C2 * nu / t) / t;
                    assert!(error <= most, "slope at {nu}, {t}: {error:e}");
                }
            }
        }
        assert!(RadiationRun::new(600.0, 601.0, 200.0).is_none());
        assert!(RadiationRun::new(0.0, 0.1, 200.0).is_none());
    }

    #[test]
    fn the_slopes_are_those_of_the_logarithm() {
        for nu in [1e-3, 0.7, 22.0, 667.0, 4300.0] {
            for t in [150.0, 296.0, 1000.0] {
                let [by_t, by_nu] = radiation_log_slopes(nu, t);
                let ln = |nu, t| radiation(nu, t).ln();
                let (dt, dnu) = (1e-4 * t, 1e-4 * nu);
                let expected_t = (ln(nu, t + dt) - ln(nu, t - dt)) / (2.0 * dt);
                let expected_nu = (ln(nu + dnu, t) - ln(nu - dnu, t)) / (2.0 * dnu);
                assert!((by_t - expected_t).abs() <= 1e-7 / t, "T at {nu}, {t}");
                assert!((by_nu - expected_nu).abs() <= 1e-7 / nu, "ν at {nu}, {t}");
            }
        }
    }

    #[test]
    fn the_limits_are_finite() {
        assert_eq!(radiation(0.0, 296.0), 0.0);
        assert_eq!(radiation(-3.0, 296.0), radiation(3.0, 296.0));
        assert_eq!(radiation_log_slopes(0.0, 200.0)[0], -1.0 / 200.0);
        // c₂ν/T = 14 400: sinh overflows, tanh is 1.
        assert_eq!(radiation(1e4, 1.0), 1e4);
        assert_eq!(radiation_log_slopes(1e4, 1.0), [-0.0, 1e-4]);
    }
}
