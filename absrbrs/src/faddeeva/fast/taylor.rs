//! The small-y Taylor series of w about the real axis, with the formula's own derivatives.

use num_complex::Complex64;

use crate::faddeeva::{FRAC_1_SQRT_PI, accurate};

/// Order of the series.
const ORDER: usize = 3;

/// w(x + iy) ≈ Σₖ (iy)ᵏ w⁽ᵏ⁾(x)/k!, k = 0 … ORDER, with w(x) = exp(−x²) + i w_im(x) and
/// w⁽ᵏ⁺¹⁾ = −2x w⁽ᵏ⁾ − 2k w⁽ᵏ⁻¹⁾, and (when `DERIVATIVE`; otherwise 0) the derivative of the
/// formula. The series is not analytic in z, so the derivative returned is K_x − i K_y of the
/// formula: K_x = Re Σₖ (iy)ᵏ w⁽ᵏ⁺¹⁾/k! and K_y = Re(i Σₖ₍ₖ<ORDER₎ (iy)ᵏ w⁽ᵏ⁺¹⁾/k!). The
/// value is the same arithmetic in both instantiations, so it is bitwise equal.
/// For |x| < 6 only: w′(x) comes from the identity −2xw + 2i/√π, which amplifies the error of
/// w_im by about 2x² (spec §6.1; accepted because w_im is accurate to about 1e-15).
#[inline]
pub(crate) fn w<const DERIVATIVE: bool>(x: f64, y: f64) -> (Complex64, Complex64) {
    let zero = Complex64::new(0.0, 0.0);
    let mut d = [zero; ORDER + 2];
    d[0] = Complex64::new((-x * x).exp(), accurate::w_im(x));
    d[1] = -2.0 * x * d[0] + Complex64::new(0.0, 2.0 * FRAC_1_SQRT_PI);
    // The value needs w⁽ᵏ⁾ up to k = ORDER, the derivative one order more.
    let top = if DERIVATIVE { ORDER } else { ORDER - 1 };
    for k in 1..=top {
        d[k + 1] = -2.0 * x * d[k] - 2.0 * k as f64 * d[k - 1];
    }
    let iy = Complex64::new(0.0, y);
    let (mut w, mut d_x, mut d_y) = (zero, zero, zero);
    let mut c = Complex64::new(1.0, 0.0); // (iy)ᵏ/k!
    for k in 0..=ORDER {
        w += c * d[k];
        if DERIVATIVE {
            d_x += c * d[k + 1];
            if k < ORDER {
                d_y += c * d[k + 1];
            }
        }
        c = c * iy / (k + 1) as f64;
    }
    if !DERIVATIVE {
        return (w, zero);
    }
    let k_x = d_x.re;
    let k_y = (Complex64::new(0.0, 1.0) * d_y).re;
    (w, Complex64::new(k_x, -k_y))
}
