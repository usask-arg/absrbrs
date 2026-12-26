//! The Taylor patches of w along the real axis (docs/theory/faddeeva.md, "Taylor patches"): in the
//! near-axis strip of the Accurate tier, w(z) ≈ Σₙ cₖ,ₙ (z − xₖ)ⁿ about the patch centre xₖ = kH
//! nearest to x (H = 1/8), with cₖ,ₙ = w⁽ⁿ⁾(xₖ)/n!. `tools/taylor_patches.py` generates the table
//! (`accurate/taylor_coefficients.rs`: order 18 for x < 9.5 and y ≤ 0.25). The polynomial is
//! analytic in z, so w′ is its derivative and K_x = Re w′, K_y = −Im w′ hold exactly for the
//! formula (spec §6.1).

use num_complex::Complex64;

use crate::cpu::Cpu;

/// The spacing of the patch centres.
const H: f64 = super::accurate::taylor_coefficients::H;

/// w(x + iy) and (when `DERIVATIVE`; otherwise 0) w′(x + iy) from the patch of x in `table`, for
/// x and y in the table's strip. The value is the same arithmetic in both instantiations, so it
/// is bitwise equal.
#[inline(always)]
pub(crate) fn w<C: Cpu, const DERIVATIVE: bool, const TERMS: usize, const PATCHES: usize>(
    table: &[[[f64; 2]; TERMS]; PATCHES],
    x: f64,
    y: f64,
) -> (Complex64, Complex64) {
    // The nearest centre: x·(1/H) is exact (H is a power of two), and so is adding ½ for
    // x < 2⁴⁹; `as` truncates (and saturates). The `min` only guards x beyond the table.
    let k = ((x * (1.0 / H) + 0.5) as usize).min(PATCHES - 1);
    let c = &table[k];
    // The centre kH is exact, and so is x − kH (x itself for k = 0; Sterbenz for k ≥ 1, since
    // kH/2 ≤ x ≤ 2kH). At x = 0, t = 0 and w is the centre's value: w(0) = 1 exactly.
    let t = x - k as f64 * H;
    // Horner's rule in z − xₖ = t + iy: p ← p·(t + iy) + cₙ.
    let mut w = c[TERMS - 1];
    for n in (0..TERMS - 1).rev() {
        w = step::<C>(w, t, y, c[n]);
    }
    if !DERIVATIVE {
        return (Complex64::new(w[0], w[1]), Complex64::new(0.0, 0.0));
    }
    // w′ = Σₙ n cₖ,ₙ (z − xₖ)ⁿ⁻¹, n = 1 … TERMS − 1.
    let scaled = |n: usize| {
        let s = n as f64;
        [s * c[n][0], s * c[n][1]]
    };
    let mut dw = scaled(TERMS - 1);
    for n in (1..TERMS - 1).rev() {
        dw = step::<C>(dw, t, y, scaled(n));
    }
    (Complex64::new(w[0], w[1]), Complex64::new(dw[0], dw[1]))
}

/// p·(t + iy) + c.
#[inline(always)]
fn step<C: Cpu>([re, im]: [f64; 2], t: f64, y: f64, [c_re, c_im]: [f64; 2]) -> [f64; 2] {
    [
        C::fma(re, t, C::fma(-im, y, c_re)),
        C::fma(re, y, C::fma(im, t, c_im)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::Target;
    use crate::faddeeva::accurate;

    type Table<const TERMS: usize, const PATCHES: usize> = [[[f64; 2]; TERMS]; PATCHES];

    const ACCURATE: &Table<19, 77> = &accurate::taylor_coefficients::COEFFICIENTS;

    fn value(table: &Table<19, 77>, x: f64, y: f64) -> (Complex64, Complex64) {
        w::<Target, false, 19, 77>(table, x, y)
    }

    fn both(table: &Table<19, 77>, x: f64, y: f64) -> (Complex64, Complex64) {
        w::<Target, true, 19, 77>(table, x, y)
    }

    /// Neighbouring patches agree where they meet (x = (k − ½)H), so the kernel has no visible
    /// step: to |w| rather than K, since the parts of w are rounded separately.
    #[test]
    fn neighbouring_patches_agree_at_their_edge() {
        for k in 1..ACCURATE.len() {
            let x = (k as f64 - 0.5) * H;
            for y in [0.0, 1e-6, 1e-3, 0.01, 0.25] {
                let left = with_patch(ACCURATE, k - 1, x, y);
                let (right, _) = value(ACCURATE, x, y);
                assert!(
                    (left - right).norm() <= 2e-15 * right.norm(),
                    "x = {x}, y = {y}: {left} vs {right}"
                );
            }
        }
    }

    /// At the origin the patches give w(0) = 1 and w′(0) = 2i/√π (to the rounding of the
    /// coefficient) with no residue from a neighbouring centre: Im w and Re w′ are exactly 0.
    #[test]
    fn exact_at_the_origin() {
        let (w0, dw0) = both(ACCURATE, 0.0, 0.0);
        assert_eq!(w0, Complex64::new(1.0, 0.0));
        assert_eq!(dw0.re, 0.0);
        assert!((dw0.im - 2.0 * crate::faddeeva::FRAC_1_SQRT_PI).abs() <= 2e-16);
    }

    /// The value-only and the full instantiations give the same w, bitwise.
    #[test]
    fn value_is_the_same_in_both_instantiations() {
        for i in 0..9500 {
            let x = f64::from(i) * 1e-3;
            for y in [0.0, 5e-324, 1e-9, 0.01, 0.25] {
                let own = value(ACCURATE, x, y).0;
                assert_eq!(own, both(ACCURATE, x, y).0, "({x}, {y})");
            }
        }
    }

    /// [`w`]'s value with the patch `k` given instead of chosen from x.
    fn with_patch<const TERMS: usize, const PATCHES: usize>(
        table: &Table<TERMS, PATCHES>,
        k: usize,
        x: f64,
        y: f64,
    ) -> Complex64 {
        let c = &table[k];
        let z = Complex64::new(x - k as f64 * H, y);
        let mut p = Complex64::new(c[TERMS - 1][0], c[TERMS - 1][1]);
        for n in (0..TERMS - 1).rev() {
            p = p * z + Complex64::new(c[n][0], c[n][1]);
        }
        p
    }
}
