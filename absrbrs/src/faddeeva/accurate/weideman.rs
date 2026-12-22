//! Weideman's (1994) N = 40 rational approximation of w(z), with the derivative of the formula.

use num_complex::Complex64;

use crate::faddeeva::FRAC_1_SQRT_PI;
use crate::faddeeva::weideman::weideman;

/// Number of terms.
pub(crate) const N: usize = 40;
/// L = √(N/√2).
pub(crate) const L: f64 = 5.3182958969449885;
/// a_N, …, a₁: highest power of Z first, for Horner's rule (reference/data/weideman.jsonl).
pub(crate) const A: [f64; N] = [
    -1.899694947394927e-15,
    1.128073562364402e-15,
    1.1357687198999241e-14,
    -5.409310282882142e-15,
    -7.074086260286855e-14,
    1.37256205867155e-14,
    4.5329666782606727e-13,
    1.2031458219387989e-13,
    -2.907688342182867e-12,
    -2.7276023158200452e-12,
    1.7714495214011192e-11,
    3.47272670930455e-11,
    -9.055124450928292e-11,
    -3.5632339865976533e-10,
    2.1086006347066517e-10,
    3.0177805400090707e-09,
    3.2497465180436973e-09,
    -1.8315616783040462e-08,
    -6.35177348504429e-08,
    1.4198642399935674e-08,
    5.912136951899494e-07,
    1.483566113220078e-06,
    -1.0660138984947143e-06,
    -1.8007447144750956e-05,
    -5.591309264248318e-05,
    -3.939363145489569e-05,
    0.0004398070159869668,
    0.0027054056330737914,
    0.010048186242783424,
    0.029202916471241867,
    0.07182361779074337,
    0.15504263802479495,
    0.29989437996150065,
    0.5266528988277086,
    0.8472174576593818,
    1.2563815675765133,
    1.7253830848179779,
    2.201513794878312,
    2.61605415276186,
    2.8996245093897053,
];

weideman!(2 4 6 8 10 12 14 16 18 20 22 24 26 28 30 32 34 36 38);

#[cfg(test)]
mod tests {
    use super::*;

    /// The coefficients agree with an f64 evaluation of the same discrete Fourier formula.
    #[test]
    fn coefficients_follow_from_the_formula() {
        let m = 2 * N;
        let f = |k: usize| {
            let t = L * (std::f64::consts::PI * k as f64 / (2 * m) as f64).tan();
            (-t * t).exp() * (L * L + t * t)
        };
        for n in 1..=N {
            let sum: f64 = (1..m)
                .map(|k| f(k) * (std::f64::consts::PI * (k * n) as f64 / m as f64).cos())
                .sum();
            let a = (f(0) + 2.0 * sum) / (2 * m) as f64;
            assert!((a - A[N - n]).abs() <= 1e-13, "a_{n}: {a} vs {}", A[N - n]);
        }
        assert!((L - (N as f64 / std::f64::consts::SQRT_2).sqrt()).abs() <= 1e-15 * L);
    }
}
