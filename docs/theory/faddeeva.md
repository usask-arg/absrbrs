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
({doc}`/validation/faddeeva-prototype`), with the continued-fraction bands of phase 1d. Part 1
of phase 1d extended depth 4 down from |z| = 8 to 6.5 and added a depth-5 band from 5.75 to 6.5,
both taken from Weideman's region. Part 2 merged depths 3 to 5 into one depth-5 band from 5.75
to 15. It also confined the Gauss continued fraction, which calls `exp`, to y < 10⁻⁶, so the
bands now also serve the near-axis strip above that. The first matching row wins:

| Region | Method |
|---|---|
| y ≤ 0.01 and \|x\| < 6 | Taylor patches: complex Taylor polynomials of order 9 about the real axis |
| y < 10⁻⁶ and 6 ≤ \|x\| < 27 | exp(−z²) + continued fraction, depth 5 |
| \|z\| ≥ 10⁵⁰ | continued fraction, depth 0 (Lorentzian), through `hypot` |
| 1750 ≤ \|z\| < 10⁵⁰ | continued fraction, depth 0 (Lorentzian) |
| 50 ≤ \|z\| < 1750 | continued fraction, depth 1 (Humlíček region I) |
| 15 ≤ \|z\| < 50 | continued fraction, depth 2 |
| 5.75 ≤ \|z\| < 15 | continued fraction, depth 5 |
| otherwise | Weideman's rational approximation, 24 terms |

The |z| bands are tested as x·x + y·y ≥ R², with each R² exact in f64: the comparison is
monotone in |x| at fixed y, so along a line's window each band is one range of grid points on
each side of the centre (see {doc}`cross-sections`).

In the strip y ≤ 0.01, 6 ≤ |x| < 27, the bands lack w's exp(−x²) term, whose share of K grows as
y falls. At x = 6 their value error reaches 5 × 10⁻⁷ (half the bound) near y = 4 × 10⁻⁸ and the
bound near 1.5 × 10⁻⁸. The threshold y = 10⁻⁶ keeps a margin of more than 20, and a unit test
scans the strip from y = 10⁻⁷. The worst error of the bands there is 4.75 × 10⁻⁷, at the depth-2
edge |z| = 15, the same as off the strip.

Each method returns the derivative of its own formula, so values and derivatives are mutually
consistent. Every method is analytic in z, so K_x = Re w′ and K_y = −Im w′ everywhere.

### Taylor patches

Near the real axis, for 0 ≤ x < 6 and y ≤ 0.01, w is a polynomial in z − xₖ about the patch
centre xₖ = kh nearest to x, with h = 1/8 and k = 0, …, 48 (so w(0) = 1 exactly):

w(z) ≈ Σₙ cₖ,ₙ (z − xₖ)ⁿ, n = 0, …, 9, with cₖ,ₙ = w⁽ⁿ⁾(xₖ)/n!,

and w′ is the derivative of the same polynomial. The coefficients follow from
w(x) = exp(−x²) + (2i/√π) F(x), where F is Dawson's integral, and from the recurrence
w⁽ⁿ⁺¹⁾ = −2x w⁽ⁿ⁾ − 2n w⁽ⁿ⁻¹⁾. `tools/fast_taylor.py` computes them with mpmath at 60 digits and
rounds each once to the nearest double; they are committed in
`absrbrs/src/faddeeva/fast/taylor_coefficients.rs` (49 × 10 complex values, 7.8 KB). |z − xₖ| is
at most about 0.063, so the truncation error is about 1.2 × 10⁻⁸ of K at worst, near x = 6
on the axis. The error of w′ is about 10⁻¹² of |w′|. Phase 1d part 2 replaced the order-3 series in
iy used here before. That series called `exp` and Dawson's integral at every point, and its
derivative was not analytic in z.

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
