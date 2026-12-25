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

#[cfg(test)]
mod tests {
    use super::*;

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
