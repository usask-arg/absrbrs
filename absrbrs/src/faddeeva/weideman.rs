//! Weideman's (1994) N-term rational approximation of w(z), with the derivative of the formula:
//! the code shared by the tiers, for the N of each (`fast/weideman.rs`, `accurate/weideman.rs`).

/// Defines `w` in a module that has the constants `N`, `L` and `A` (a_N, …, a₁: highest power of Z
/// first) of an approximation with an even N. The arguments are the even numbers from 2 to
/// N − 2.
///
/// A macro, because the steps have to be spelled out: as a loop, the compiler did not unroll them
/// in the derivative's instantiation, and together with `#[inline(always)]` on `halves` and `w`
/// that lets the profile layer's loop over the grid points vectorise (phase 1d).
macro_rules! weideman {
    ($($j:literal)*) => {
        const I: Complex64 = Complex64::new(0.0, 1.0);

        /// The even/odd split of p(Z) = Σ aₙ Zⁿ⁻¹: p(Z) = E(Z²) + Z·O(Z²), with E and O each by
        /// Horner's rule in Z² (two independent chains of N/2 − 1 steps instead of one of N − 1),
        /// and their derivatives E′ and O′ with respect to Z², by the same Horner steps. `A` holds
        /// a_N, …, a₁, the coefficients of Zᴺ⁻¹, …, Z⁰, so the odd powers are at the even
        /// indices. Returns (E, O, E′, O′). The value-only [`w`] ignores E′ and O′ (the compiler
        /// drops their chains, which do not feed E or O).
        #[inline(always)]
        fn halves(big_z: Complex64) -> (Complex64, Complex64, Complex64, Complex64) {
            let zz = big_z * big_z;
            let zero = Complex64::new(0.0, 0.0);
            let (mut e, mut de) = (Complex64::new(A[1], 0.0), zero);
            let (mut o, mut d_o) = (Complex64::new(A[0], 0.0), zero);
            $(
                d_o = d_o * zz + o;
                o = o * zz + A[$j];
                de = de * zz + e;
                e = e * zz + A[$j + 1];
            )*
            (e, o, de, d_o)
        }

        /// w(z) ≈ 2 p(Z)/(L − iz)² + 1/(√π (L − iz)), Z = (L + iz)/(L − iz), p(Z) = Σ aₙ Zⁿ⁻¹, and
        /// (when `DERIVATIVE`; otherwise 0) its derivative. p and p′ use the even/odd split of
        /// [`halves`]: p′(Z) = O + 2Z (E′ + Z O′). The value is the same arithmetic in both
        /// instantiations, so it is bitwise equal.
        #[inline(always)]
        pub(crate) fn w<const DERIVATIVE: bool>(z: Complex64) -> (Complex64, Complex64) {
            const { assert!(N % 2 == 0 && [$($j),*].len() == N / 2 - 1) };
            let inv = (L - I * z).inv();
            let big_z = (L + I * z) * inv;
            let (e, o, de, d_o) = halves(big_z);
            let p = e + big_z * o;
            let inv2 = inv * inv;
            let w = 2.0 * p * inv2 + FRAC_1_SQRT_PI * inv;
            if !DERIVATIVE {
                return (w, Complex64::new(0.0, 0.0));
            }
            let dp = o + 2.0 * big_z * (de + big_z * d_o);
            let dz = 2.0 * I * L * inv2; // dZ/dz
            let dw = 2.0 * dp * dz * inv2 + 4.0 * I * p * inv2 * inv + I * FRAC_1_SQRT_PI * inv2;
            (w, dw)
        }
    };
}
pub(crate) use weideman;
