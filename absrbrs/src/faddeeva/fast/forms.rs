//! w(x + iy) at one y for many x, outside the bands of the continued fraction
//! (docs/theory/faddeeva.md, "The core" and "The strip"): what depends on y alone is done once per
//! line, and each point is a few short polynomials in x² and one division. Both forms are good at
//! every x of their y, far beyond the region that the composite uses them in
//! ([`Composite::ONE_FORM_TO`](super::Composite::ONE_FORM_TO)).

use num_complex::Complex64;

use super::form_coefficients::{B, K_1, K_3, L_0, L_2, P, Q};
use crate::cpu::Cpu;
use crate::faddeeva::composite::Form;

/// The powers of s = y − ix in Q, and their number in Q.
const N: usize = Q.len();

/// `[j][k]`: the coefficient C(j + k, k) cₙ, n = j + k, of yʲ in that of tᵏ in c(y + t) = Σ cₙ (y +
/// t)ⁿ.
const fn shifts<const M: usize>(c: &[f64; M]) -> [[f64; M]; M] {
    let mut table = [[0.0; M]; M];
    let mut k = 0;
    while k < M {
        // C(j + k, k) from that of j − 1.
        let mut binomial = 1;
        let mut j = 0;
        while j + k < M {
            table[j][k] = binomial as f64 * c[j + k];
            binomial = binomial * (j + k + 1) / (j + 1);
            j += 1;
        }
        k += 1;
    }
    table
}

static P_SHIFTS: [[f64; N - 1]; N - 1] = shifts(&P);
static Q_SHIFTS: [[f64; N]; N] = shifts(&Q);

/// The coefficients of c(y + t) in t, from the [`shifts`] of c.
#[inline(always)]
fn shift<C: Cpu, const M: usize>(table: &[[f64; M]; M], y: f64) -> [f64; M] {
    let mut c = table[M - 1];
    for row in table[..M - 1].iter().rev() {
        for (c, r) in c.iter_mut().zip(row) {
            *c = C::fma(*c, y, *r);
        }
    }
    c
}

/// The coefficients of the derivative of the polynomial `c` (the last one is 0).
#[inline(always)]
fn derivative<const M: usize>(c: &[f64; M]) -> [f64; M] {
    std::array::from_fn(|k| {
        if k + 1 < M {
            (k + 1) as f64 * c[k + 1]
        } else {
            0.0
        }
    })
}

/// (E, O) with Σ cₖ tᵏ = E + t O at t = −ix, from u = t² = −x²: both are real.
#[inline(always)]
fn halves<C: Cpu, const M: usize>(c: &[f64; M], u: f64) -> (f64, f64) {
    let (mut even, mut odd) = (0.0, 0.0);
    let mut k = M;
    while k > 0 {
        k -= 1;
        if k % 2 == 0 {
            even = if k + 2 < M {
                C::fma(even, u, c[k])
            } else {
                c[k]
            };
        } else {
            odd = if k + 2 < M {
                C::fma(odd, u, c[k])
            } else {
                c[k]
            };
        }
    }
    (even, odd)
}

/// The form for y ≥ 0.01: w = P(s)/Q(s) with s = y − ix and real P and Q of degree 9 and 10. Of all
/// such functions it is about the one with the smallest largest error relative to K, over y ≥ 0.01
/// and |z| ≤ 2000: 2.0 × 10⁻⁷ for K, and 1.7 × 10⁻⁶ of |w′| for w′, both at y = 0.01. w′ is the
/// derivative of the same formula.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Core {
    /// P and Q as polynomials in t = −ix.
    p: [f64; N - 1],
    q: [f64; N],
}

impl Core {
    #[inline(always)]
    pub(super) fn new<C: Cpu>(y: f64) -> Core {
        Core {
            p: shift::<C, { N - 1 }>(&P_SHIFTS, y),
            q: shift::<C, N>(&Q_SHIFTS, y),
        }
    }
}

/// (a − i x b) times the conjugate of qe − i x qo.
#[inline(always)]
fn times<C: Cpu>([a, b]: [f64; 2], [qe, qo]: [f64; 2], x: f64) -> (f64, f64) {
    (C::fma(a, qe, x * x * b * qo), x * (a * qo - b * qe))
}

impl Form for Core {
    #[inline(always)]
    fn w<C: Cpu, const DERIVATIVE: bool>(&self, x: f64) -> (Complex64, Complex64) {
        let xx = x * x;
        let (pe, po) = halves::<C, { N - 1 }>(&self.p, -xx);
        let (qe, qo) = halves::<C, N>(&self.q, -xx);
        let inverse = 1.0 / C::fma(qe, qe, xx * qo * qo);
        let (re, im) = times::<C>([pe, po], [qe, qo], x);
        let w = Complex64::new(re * inverse, im * inverse);
        if !DERIVATIVE {
            return (w, Complex64::new(0.0, 0.0));
        }
        // w′ = −i d(P/Q)/ds = −i (P′ − w Q′)/Q.
        let (dpe, dpo) = halves::<C, { N - 1 }>(&derivative(&self.p), -xx);
        let (dqe, dqo) = halves::<C, N>(&derivative(&self.q), -xx);
        // w Q′ = (K + i x l)(Q′ₑ − i x Q′ₒ), with Im w = x l.
        let l = (pe * qo - po * qe) * inverse;
        let a = dpe - C::fma(w.re, dqe, xx * l * dqo);
        let b = dpo - C::fma(w.re, dqo, -(l * dqe));
        let (re, im) = times::<C>([a, b], [qe, qo], x);
        (w, Complex64::new(im * inverse, -(re * inverse)))
    }
}

/// The form for 0 ≤ y ≤ 0.01: exp(−z²) plus the other part of w, (2i/√π) times Dawson's integral,
/// which is smooth and falls like 1/z:
///
/// K = exp(y² − x²) cos 2xy + (y K₁(X) + y³ K₃(X))/B(X),
/// Im w = −exp(y² − x²) sin 2xy + x (L₀(X) + y² L₂(X))/B(X)
///
/// to the order y³, with X = x² and polynomials of degree 9 over one of degree 10. The largest
/// error relative to K is 5 × 10⁻⁸. K_x and K_y are the derivatives of the formula of K.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Strip {
    y: f64,
    /// y K₁ + y³ K₃, its derivative with respect to y, and L₀ + y² L₂.
    k: [f64; N - 1],
    k_y: [f64; N - 1],
    l: [f64; N - 1],
}

impl Strip {
    #[inline(always)]
    pub(super) fn new<C: Cpu>(y: f64) -> Strip {
        let yy = y * y;
        let mut form = Strip {
            y,
            k: K_1,
            k_y: K_1,
            l: L_0,
        };
        for i in 0..N - 1 {
            form.k[i] = y * C::fma(yy, K_3[i], K_1[i]);
            form.k_y[i] = C::fma(3.0 * yy, K_3[i], K_1[i]);
            form.l[i] = C::fma(yy, L_2[i], L_0[i]);
        }
        form
    }
}

/// exp(a) for a ≤ 1, to 8 × 10⁻⁹ of it (and to the rounding of numbers below 2 × 10⁻³⁰⁸). In plain
/// arithmetic, so that the loops around it vectorise.
#[inline(always)]
fn exp<C: Cpu>(a: f64) -> f64 {
    // 3·2⁵¹: a sum with it has the nearest integer in its low bits.
    const SHIFT: f64 = 6_755_399_441_055_744.0;
    /// 2⁻⁶⁴.
    const SMALL: f64 = f64::from_bits((1023 - 64) << 52);
    // exp(−746) rounds to 0.
    let a = if a > -746.0 { a } else { -746.0 };
    let n = C::fma(a, std::f64::consts::LOG2_E, SHIFT);
    let r = C::fma(n - SHIFT, -std::f64::consts::LN_2, a);
    let series = [
        1.0,
        1.0,
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
    ];
    let p = C::horner(&series, r);
    // p 2ⁿ⁺⁶⁴ 2⁻⁶⁴: the first product, in the bits of p, stays a normal number.
    f64::from_bits(p.to_bits().wrapping_add(n.to_bits().wrapping_add(64) << 52)) * SMALL
}

impl Form for Strip {
    #[inline(always)]
    fn w<C: Cpu, const DERIVATIVE: bool>(&self, x: f64) -> (Complex64, Complex64) {
        let (xx, y) = (x * x, self.y);
        let g = exp::<C>(C::fma(y, y, -xx));
        // cos and sin of 2xy, at most 0.55 where exp(−x²) is not 0.
        let t = 2.0 * x * y;
        let tt = if t * t < 1.0 { t * t } else { 1.0 };
        let cos = C::horner(&[1.0, -1.0 / 2.0, 1.0 / 24.0, -1.0 / 720.0], tt);
        let sin = t * C::horner(&[1.0, -1.0 / 6.0, 1.0 / 120.0, -1.0 / 5040.0], tt);
        let (gc, gs) = (g * cos, g * sin);
        let inverse = 1.0 / C::horner(&B, xx);
        let k = C::horner(&self.k, xx) * inverse;
        let w = Complex64::new(gc + k, x * C::horner(&self.l, xx) * inverse - gs);
        if !DERIVATIVE {
            return (w, Complex64::new(0.0, 0.0));
        }
        // d(k/B)/dX = (k′ − (k/B) B′)/B.
        let slope = C::horner(&derivative(&self.k), xx) - k * C::horner(&derivative(&B), xx);
        let k_x = 2.0 * (x * slope * inverse - (x * gc + y * gs));
        let k_y = 2.0 * (y * gc - x * gs) + C::horner(&self.k_y, xx) * inverse;
        (w, Complex64::new(k_x, -k_y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::Target;
    use crate::faddeeva::{self, Tier};

    /// The largest errors of K, relative to it, and of w′, relative to |w′|, of the form `at(y)`
    /// against the Accurate tier, for |x| up to 1750 and the heights `ys`; and that K is the same
    /// without the derivative.
    fn errors<F: Form>(at: impl Fn(f64) -> F, ys: &[f64]) -> [(f64, f64, f64); 3] {
        let near = (0..=1600).map(|i| 0.005 * f64::from(i));
        let far = (0..=600).map(|i| 8.0 * (1750.0f64 / 8.0).powf(f64::from(i) / 600.0));
        let xs: Vec<f64> = near.chain(far).collect();
        let mut worst = [(0.0, 0.0, 0.0); 3];
        for &y in ys {
            let form = at(y);
            for &x in &xs {
                let (w, dw) = form.w::<Target, true>(x);
                assert_eq!(w.re, form.w::<Target, false>(x).0.re, "({x}, {y})");
                let (wa, dwa) = faddeeva::w(Complex64::new(x, y), Tier::Accurate);
                if wa.re < f64::MIN_POSITIVE {
                    continue;
                }
                let found = [
                    (w.re - wa.re).abs() / wa.re,
                    (w.im - wa.im).abs() / wa.norm(),
                    (dw - dwa).norm() / dwa.norm(),
                ];
                for (worst, e) in worst.iter_mut().zip(found) {
                    if e > worst.0 {
                        *worst = (e, x, y);
                    }
                }
            }
        }
        worst
    }

    /// The errors in the comment of [`Core`]: measured 2.0 × 10⁻⁷, 1.0 × 10⁻⁷ and 1.7 × 10⁻⁶.
    #[test]
    fn the_core_is_good_everywhere_above_the_strip() {
        let ys: Vec<f64> = (0..=60)
            .map(|i| 0.01 * 1.75e5f64.powf(f64::from(i) / 60.0))
            .collect();
        let [k, l, dw] = errors(Core::new::<Target>, &ys);
        eprintln!("core: K {k:?}, Im w {l:?}, w′ {dw:?}");
        assert!(k.0 <= 2.5e-7, "K: {k:?}");
        assert!(l.0 <= 2.5e-7, "Im w: {l:?}");
        assert!(dw.0 <= 2.5e-6, "w′: {dw:?}");
    }

    #[test]
    fn the_strip_is_good_everywhere() {
        let mut ys: Vec<f64> = (0..=60)
            .map(|i| 0.01 * 1e-12f64.powf(f64::from(i) / 60.0))
            .collect();
        ys.extend([0.0, 5e-324, 1e-300, 1e-30]);
        let [k, l, dw] = errors(Strip::new::<Target>, &ys);
        eprintln!("strip: K {k:?}, Im w {l:?}, w′ {dw:?}");
        assert!(k.0 <= 1e-7, "K: {k:?}");
        assert!(l.0 <= 1e-7, "Im w: {l:?}");
        assert!(dw.0 <= 1e-6, "w′: {dw:?}");
    }

    #[test]
    fn the_strip_is_exactly_1_at_the_origin() {
        let (w, dw) = Strip::new::<Target>(0.0).w::<Target, true>(0.0);
        assert_eq!(w, Complex64::new(1.0, 0.0));
        assert_eq!(dw.re, 0.0);
    }

    #[test]
    fn the_exponential_is_within_its_bound() {
        for i in 0..=70_900 {
            let a = 1.0 - 0.01 * f64::from(i);
            assert!((exp::<Target>(a) - a.exp()).abs() <= 8e-9 * a.exp(), "{a}");
        }
        for a in [-709.0f64, -720.5, -744.0, -745.9, -1e4, -1e300] {
            let e = a.exp();
            assert!((exp::<Target>(a) - e).abs() <= 8e-9 * e + 5e-324, "{a}");
        }
    }
}
