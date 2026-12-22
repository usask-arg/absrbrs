//! The Taylor patches of w along the real axis (docs/theory/faddeeva.md, "Taylor patches"): in the
//! near-axis strip of each tier, w(z) ≈ Σₙ cₖ,ₙ (z − xₖ)ⁿ about the patch centre xₖ = kH nearest to
//! x (H = 1/8), with cₖ,ₙ = w⁽ⁿ⁾(xₖ)/n!. `tools/fast_taylor.py` generates each tier's table
//! (`fast/taylor_coefficients.rs`: order 9 for x < 6 and y ≤ 0.01;
//! `accurate/taylor_coefficients.rs`: order 18 for x < 9.5 and y ≤ 0.25). The polynomial is
//! analytic in z, so w′ is its derivative and K_x = Re w′, K_y = −Im w′ hold exactly for the
//! formula (spec §6.1).

use num_complex::Complex64;

use super::composite::fma;

/// The spacing of the patch centres, in both tables.
const H: f64 = {
    let (fast, accurate) = (
        super::fast::taylor_coefficients::H,
        super::accurate::taylor_coefficients::H,
    );
    assert!(fast == accurate);
    fast
};

/// w(x + iy) and (when `DERIVATIVE`; otherwise 0) w′(x + iy) from the patch of x in `table`, for
/// x and y in the table's strip. The value is the same arithmetic in both instantiations, so it
/// is bitwise equal.
#[inline]
pub(crate) fn w<const DERIVATIVE: bool, const TERMS: usize, const PATCHES: usize>(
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
    let step = |(re, im): (f64, f64), [cr, ci]: [f64; 2]| {
        (fma(re, t, fma(-im, y, cr)), fma(re, y, fma(im, t, ci)))
    };
    let top = c[TERMS - 1];
    let w = c[..TERMS - 1]
        .iter()
        .rev()
        .fold((top[0], top[1]), |p, &cn| step(p, cn));
    if !DERIVATIVE {
        return (Complex64::new(w.0, w.1), Complex64::new(0.0, 0.0));
    }
    // w′ = Σₙ n cₖ,ₙ (z − xₖ)ⁿ⁻¹, n = 1 … TERMS − 1.
    let scaled = |n: usize| {
        let s = n as f64;
        [s * c[n][0], s * c[n][1]]
    };
    let top = scaled(TERMS - 1);
    let dw = (1..TERMS - 1)
        .rev()
        .fold((top[0], top[1]), |p, n| step(p, scaled(n)));
    (Complex64::new(w.0, w.1), Complex64::new(dw.0, dw.1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::faddeeva::{self as faddeeva, Tier, accurate, fast};

    type Table<const TERMS: usize, const PATCHES: usize> = [[[f64; 2]; TERMS]; PATCHES];

    const FAST: &Table<10, 49> = &fast::taylor_coefficients::COEFFICIENTS;
    const ACCURATE: &Table<19, 77> = &accurate::taylor_coefficients::COEFFICIENTS;

    /// Every Fast patch against the Accurate tier (itself within 2 × 10⁻¹⁴ of Arb) over its
    /// square [(k − ½)H, (k + ½)H) × [0, 0.01] within 0 ≤ x < 6, with the spec's metrics: K
    /// relative to K, w′ (both parts) relative to |w′|. Measured: K 1.17 × 10⁻⁸ (on the axis at
    /// the right edge of the last full patch, x → 5.9375: the truncation of order 9) and w′
    /// 1.23 × 10⁻¹², in both arms of the fused multiply-add.
    #[test]
    fn fast_patches_match_the_accurate_tier() {
        let (mut worst_k, mut worst_dw) = ((0.0f64, 0.0, 0.0), (0.0f64, 0.0, 0.0));
        let ys = (0..=40)
            .map(|j| {
                if j == 0 {
                    0.0
                } else {
                    0.01 * 10f64.powf(-12.0 * f64::from(40 - j) / 39.0)
                }
            })
            .chain([0.01]);
        let ys: Vec<f64> = ys.collect();
        for k in 0..FAST.len() {
            for i in 0..=64 {
                // From the patch's left edge to just below its right edge, within [0, 6).
                let x = (k as f64 - 0.5 + f64::from(i) / 64.0 * 0.999_999) * H;
                if !(0.0..6.0).contains(&x) {
                    continue;
                }
                for &y in &ys {
                    let (w, dw) = w::<true, _, _>(FAST, x, y);
                    let (wa, dwa) = faddeeva::w(Complex64::new(x, y), Tier::Accurate);
                    let ek = (w.re - wa.re).abs() / wa.re;
                    let ed = (dw.re - dwa.re).abs().max((dw.im - dwa.im).abs()) / dwa.norm();
                    if ek > worst_k.0 {
                        worst_k = (ek, x, y);
                    }
                    if ed > worst_dw.0 {
                        worst_dw = (ed, x, y);
                    }
                }
            }
        }
        eprintln!("Fast patches: K {worst_k:?}, w′ {worst_dw:?}");
        assert!(worst_k.0 <= 3e-8, "K: {worst_k:?}");
        assert!(worst_dw.0 <= 5e-12, "w′: {worst_dw:?}");
    }

    /// Neighbouring patches of `table` agree where they meet (x = (k − ½)H) to `tolerance` of K
    /// (at least 10⁻⁶ of |w|, for the K of large x at y = 0), so the kernel has no visible step.
    fn neighbours_agree<const TERMS: usize, const PATCHES: usize>(
        table: &Table<TERMS, PATCHES>,
        ys: &[f64],
        tolerance: f64,
    ) {
        for k in 1..PATCHES {
            let x = (k as f64 - 0.5) * H;
            for &y in ys {
                // Patch k − 1 evaluated at its right edge, by hand.
                let left = with_patch(table, k - 1, x, y);
                let (right, _) = w::<false, _, _>(table, x, y);
                assert!(
                    (left - right).norm() <= tolerance * right.re.max(right.norm() * 1e-6),
                    "x = {x}, y = {y}: {left} vs {right}"
                );
            }
        }
    }

    #[test]
    fn neighbouring_patches_agree_at_their_edge() {
        neighbours_agree(FAST, &[0.0, 1e-6, 1e-3, 0.01], 3e-8);
        // |w| rather than K: the parts of w are rounded separately.
        for k in 1..ACCURATE.len() {
            let x = (k as f64 - 0.5) * H;
            for y in [0.0, 1e-6, 1e-3, 0.01, 0.25] {
                let left = with_patch(ACCURATE, k - 1, x, y);
                let (right, _) = w::<false, _, _>(ACCURATE, x, y);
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
        for (w0, dw0) in [
            w::<true, _, _>(FAST, 0.0, 0.0),
            w::<true, _, _>(ACCURATE, 0.0, 0.0),
        ] {
            assert_eq!(w0, Complex64::new(1.0, 0.0));
            assert_eq!(dw0.re, 0.0);
            assert!((dw0.im - 2.0 * crate::faddeeva::FRAC_1_SQRT_PI).abs() <= 2e-16);
        }
    }

    /// The value-only and the full instantiations give the same w, bitwise.
    #[test]
    fn value_is_the_same_in_both_instantiations() {
        fn check<const TERMS: usize, const PATCHES: usize>(
            table: &Table<TERMS, PATCHES>,
            points: i32,
            ys: [f64; 5],
        ) {
            for i in 0..points {
                let x = f64::from(i) * 1e-3;
                for y in ys {
                    let value = w::<false, _, _>(table, x, y).0;
                    assert_eq!(value, w::<true, _, _>(table, x, y).0, "({x}, {y})");
                }
            }
        }
        check(FAST, 6000, [0.0, 5e-324, 1e-9, 0.004, 0.01]);
        check(ACCURATE, 9500, [0.0, 5e-324, 1e-9, 0.01, 0.25]);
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
