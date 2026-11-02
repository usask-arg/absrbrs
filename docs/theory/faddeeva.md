# The Faddeeva function and the Voigt kernel

Every Voigt line shape is K(x, y) = Re w(x + iy), the real part of the Faddeeva function
w(z) = exp(−z²) erfc(−iz), at x = (ν − ν₀′)/σ_D and y = γ_L/σ_D ≥ 0 in the line-shape model.
The Jacobians need its partial derivatives: K_x = Re w′ and K_y = −Im w′, since w is analytic.
absrbrs computes the triplet (K, K_x, K_y) at two accuracy tiers, chosen per calculation.

| Tier | Value error (relative to K) | Derivative error (relative to \|w′\|) |
|---|---|---|
| Fast (default) | ≤ 1 × 10⁻⁶ | ≤ 1 × 10⁻⁵ |
| Accurate | ≤ 2 × 10⁻¹³ | ≤ 2 × 10⁻¹² |

The bounds hold for y ∈ [0, 10⁶] and |x| ≤ 10⁸; points whose true K is below the smallest normal
double are exempt. Negative x follows from w(−x + iy) = conj(w(x + iy)) and
w′(−x + iy) = −conj(w′(x + iy)), applied exactly.

## Accurate tier

The value is a Rust port of Steven G. Johnson's Faddeeva Package (MIT licence; see
{doc}`/references`). The derivative is absrbrs's own, because the identity
w′ = −2zw + 2i/√π loses about |z|² in relative accuracy:

| Region | Derivative |
|---|---|
| \|z\| < 6 | the identity |
| x ≥ 6 and y ≤ 0.1 | derivative of exp(−z²) + continued fraction of depth 16 |
| \|z\| ≥ 6 otherwise | derivative of the continued fraction of depth 20 |

So for |z| ≥ 6 the value (Johnson's) and the derivative come from different formulas, a
deliberate exception to spec §6.1's "same formula": the value is accurate to about 1e-13 and
the derivative to a few 1e-13 for |z| ≥ 6, so they are consistent to that level.

## Fast tier

A region-switched composite, chosen by measurement in phase 0
({doc}`/validation/faddeeva-prototype`), with the continued-fraction bands of phase 1d
(depth 4 extended down from |z| = 8 to 6.5, and a depth-5 band from 5.75 to 6.5, both taken from
Weideman's region). The first matching row wins:

| Region | Method |
|---|---|
| y ≤ 0.01 and \|x\| < 6 | Taylor series in iy, order 3, with Dawson's integral |
| y ≤ 0.01 and 6 ≤ \|x\| < 27 | exp(−z²) + continued fraction, depth 5 |
| \|z\| ≥ 10⁵⁰ | continued fraction, depth 0 (Lorentzian), through `hypot` |
| 1750 ≤ \|z\| < 10⁵⁰ | continued fraction, depth 0 (Lorentzian) |
| 50 ≤ \|z\| < 1750 | continued fraction, depth 1 (Humlíček region I) |
| 15 ≤ \|z\| < 50 | continued fraction, depth 2 |
| 9 ≤ \|z\| < 15 | continued fraction, depth 3 |
| 6.5 ≤ \|z\| < 9 | continued fraction, depth 4 |
| 5.75 ≤ \|z\| < 6.5 | continued fraction, depth 5 |
| otherwise | Weideman's rational approximation, 24 terms |

The |z| bands are tested as x·x + y·y ≥ R², with each R² exact in f64: the comparison is
monotone in |x| at fixed y, so along a line's window each band is one range of grid points on
each side of the centre (see {doc}`cross-sections`).

Each method returns the derivative of its own formula, so values and derivatives are mutually
consistent. In the Taylor region, which is not analytic in z, K_x and K_y are the formula's
partial derivatives.

### Rational forms

The continued fraction of depth n, w = (i/√π)/(z − ½/(z − 1/(z − (3/2)/(z − …)))) with n levels,
is a rational function of z with real coefficients. Multiplying above and below by the
conjugate of its denominator writes it, with X = x², Y = y² and C = 1/√π, as

- K = C y A(X)/B(X) and Im w = C x Aᵢ(X)/B(X), where B = |P(z)|² is the squared modulus of the
  denominator, of degree n + 1 in X;
- K_x = 2 C x y Nₓ(X)/B(X)², with Nₓ = A′B − AB′ (′ = ∂/∂X);
- K_y = C N_y(X)/B(X)², with N_y = AB + 2Y(∂A/∂Y · B − A · ∂B/∂Y).

Every coefficient of A, B, Nₓ, N_y and Aᵢ is a polynomial in Y with dyadic rational coefficients,
exact in f64. Nₓ and N_y are polynomials of their own, so each derivative is the exact derivative
of the same formula (no w′ = −2zw + 2i/√π). For one line, y is fixed: the coefficients in X are
evaluated once per region range, and each grid point costs a few Horner steps in X and one
division. The forms take the signed x: K and K_y are even in x, K_x and Im w odd, in floating
point too. `tools/fast_rational.py` derives the coefficients with sympy and writes
`absrbrs/src/faddeeva/fast/rational_coefficients.rs`; unit tests check each form against the
complex continued fraction (to 1e-14, rounding only) and, in its band, against Arb.

Beyond |z| = 10⁵⁰ the Lorentzian is computed from r = `hypot(x, y)` instead of the depth-0
form, and is finite up to |z| = f64::MAX: in the form, 1/B² underflows (the derivative loses
precision) near |z| = 10⁷⁷, and X overflows near 10¹⁵⁴.

### Fused multiply-add

Where the target has a fused multiply-add instruction (every aarch64 target, and x86-64 built
with the `fma` target feature), the Horner steps of the rational forms, and the per-point
multiply-adds of the profile layer, use it (`f64::mul_add`); elsewhere they use a separate
multiplication and addition, because `mul_add` without the instruction is a slow library call.
The Fast tier's last bits therefore differ between platforms. On each platform the results are
deterministic (any thread count, any tiling), and the accuracy bounds hold on all of them. The
Accurate tier does not use it.
