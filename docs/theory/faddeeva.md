# The Faddeeva function and the Voigt kernel

Every Voigt line shape is K(x, y) = Re w(x + iy), the real part of the Faddeeva function
w(z) = exp(−z²) erfc(−iz), at x = (ν − ν₀′)/σ_D and y = γ_L/σ_D ≥ 0 in the line-shape model.
The Jacobians need its partial derivatives: K_x = Re w′ and K_y = −Im w′, since w is analytic.
absrbrs computes the triplet (K, K_x, K_y) at two accuracy tiers, chosen per calculation.

| Tier | Value error (relative to K) | Derivative error (relative to \|w′\|) |
|---|---|---|
| Fast (default) | ≤ 1 × 10⁻⁶ | ≤ 1 × 10⁻⁵ |
| Accurate | ≤ 2 × 10⁻¹⁴ | ≤ 2 × 10⁻¹⁴ |

Im w, the dispersion that line mixing adds ({doc}`cross-sections`), meets the value bound of its
tier relative to |w|: every method computes it with K.

The bounds hold for y ∈ [0, 10⁶] and |x| ≤ 10⁸; points whose true K is below the smallest normal
double are exempt. Negative x follows from w(−x + iy) = conj(w(x + iy)) and
w′(−x + iy) = −conj(w′(x + iy)), applied exactly.

Both tiers are region-switched composites of the same methods, with different edges and numbers
of terms: Taylor patches near the real axis, the Laplace continued fraction in bands of |z|, and
Weideman's rational approximation in between. Each method returns the derivative of its own
formula, so values and derivatives are mutually consistent; the identity w′ = −2zw + 2i/√π, which
loses about |z|² in relative accuracy, is not used. Every method is analytic in z, so K_x = Re w′
and K_y = −Im w′ hold everywhere.

## Fast tier

The composite was chosen by measurement in phase 0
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

## Accurate tier

The first matching row wins:

| Region | Method |
|---|---|
| y ≤ 0.25 and \|x\| < 9.5 | Taylor patches of order 18 |
| y < 10⁻²² and 9.5 ≤ \|x\| < 27 | exp(−z²) + continued fraction, depth 9 |
| \|z\| ≥ 10²⁰ | continued fraction, depth 0 (Lorentzian), through `hypot` |
| 300 ≤ \|z\| < 10²⁰ | continued fraction, depth 2 |
| 80 ≤ \|z\| < 300 | continued fraction, depth 3 |
| 23 ≤ \|z\| < 80 | continued fraction, depth 5 |
| 9.5 ≤ \|z\| < 23 | continued fraction, depth 9 |
| otherwise | Weideman's rational approximation, 40 terms |

Each |z| edge is where the depth's truncation error has fallen to about 10⁻¹⁴ of K (at 284, 77.9,
22.3 and 9.13, from a scan against Arb over all angles), rounded up. What remains is mostly
rounding: against Arb the worst errors are 8.5 × 10⁻¹⁵ for K and 8.6 × 10⁻¹⁵ for w′ (see
{doc}`/validation/faddeeva-accuracy`).

The bands lack w's exp(−x²) term. At x = 9.5 it is 6.4 × 10⁻⁴⁰, which is 10⁻¹⁵ of K at y = 10⁻²²,
so in practice the second row serves zero pressure only. There K is exp(−x²) itself, and
rounding x² before the exponential would cost up to x² ulps, about 10⁻¹³. So x is split at x₀, its
value rounded to 1/16: exp(−x²) = exp(−x₀²) exp(−(x − x₀)(x + x₀)), where x₀² and x − x₀ are exact.

Until phase 1d part 3 the values of this tier came from a port of S. G. Johnson's Faddeeva Package,
and its derivatives from the identity above for |z| < 6. The composite replaced both.

## The methods

### Taylor patches

Near the real axis w is a polynomial in z − xₖ about the patch centre xₖ = kh nearest to x, with
h = 1/8 and k = 0, 1, … (so w(0) = 1 exactly):

w(z) ≈ Σₙ cₖ,ₙ (z − xₖ)ⁿ, n = 0, …, N, with cₖ,ₙ = w⁽ⁿ⁾(xₖ)/n!,

and w′ is the derivative of the same polynomial. The coefficients follow from
w(x) = exp(−x²) + (2i/√π) F(x), where F is Dawson's integral, and from the recurrence
w⁽ⁿ⁺¹⁾ = −2x w⁽ⁿ⁾ − 2n w⁽ⁿ⁻¹⁾. `tools/fast_taylor.py` computes them with mpmath at 60 digits and
rounds each once to the nearest double; they are committed in `taylor_coefficients.rs`, one file per
tier, in `absrbrs/src/faddeeva/fast/` and `absrbrs/src/faddeeva/accurate/`:

| Tier | Strip | Order N | Patches | Size | Truncation error of K |
|---|---|---|---|---|---|
| Fast | \|x\| < 6, y ≤ 0.01 | 9 | 49 | 7.8 KB | 1.2 × 10⁻⁸ at worst, near x = 6 on the axis |
| Accurate | \|x\| < 9.5, y ≤ 0.25 | 18 | 77 | 23 KB | below 10⁻¹⁵ of \|w\| |

The Fast patches' error of w′ is about 10⁻¹² of |w′|. Phase 1d part 2 replaced the order-3 series
in iy used here before. That series called `exp` and Dawson's integral at every point, and its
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
`absrbrs/src/faddeeva/rational_coefficients.rs` (depths 0, 1, 2, 3, 5 and 9); unit tests check each
form against the complex continued fraction (to 1e-14, rounding only) and, in its band of each
tier, against Arb.

For very large |z| the Lorentzian is computed from r = `hypot(x, y)` instead of a rational form,
and is finite up to |z| = f64::MAX. In the depth-0 form of the Fast tier, 1/B² underflows (the
derivative loses precision) near |z| = 10⁷⁷, and X overflows near 10¹⁵⁴; in the depth-2 form of the
Accurate tier, 1/B² underflows near 10²⁵. The switches, at 10⁵⁰ and 10²⁰, are well below.

### Weideman's approximation

w(z) ≈ 2 Σₙ aₙ Zⁿ⁻¹/(L − iz)² + 1/(√π (L − iz)), n = 1, …, N, with Z = (L + iz)/(L − iz) and
L = √(N/√2). The Fast tier uses N = 24 and the Accurate tier N = 40. L and the aₙ are Arb values
(`reference/data/weideman.jsonl`), rounded once to the nearest double. The polynomial in Z is
evaluated as two halves, its even and odd powers.

### Fused multiply-add

Where the target has a fused multiply-add instruction (every aarch64 target, and x86-64 built
with the `fma` target feature), the Horner steps of the rational forms and the Taylor patches, and
the per-point multiply-adds of the profile layer, use it (`f64::mul_add`); elsewhere they use a separate
multiplication and addition, because `mul_add` without the instruction is a slow library call.
The last bits of both tiers therefore differ between platforms. On each platform the results are
deterministic (any thread count, any tiling), and the accuracy bounds hold on all of them.
