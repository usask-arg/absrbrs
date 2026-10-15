# Cross sections

The engine sums the profiles of the lines of a line list on a wavenumber grid, for a set of
atmospheric conditions, and differentiates the sum with respect to the state. This page records
what it computes and how (`absrbrs/src/engine/` and `absrbrs/src/profile/`); the line-state
quantities come from {doc}`line-state` and the kernel from {doc}`faddeeva`.

## The sum

For a condition (T, p, VMR) and a grid point ν,

σ(ν) = Σ_lines A · K(x, y), x = (ν − ν₀′)/σ_D,

over the lines whose window holds ν:

ν₀ − W ≤ ν < ν₀ + W,

with ν₀ the catalogue (unshifted) centre and W the cutoff (25 cm⁻¹ by default). The window is
the one sasktran2 and HAPI use. It does not depend on the state, so σ is a smooth function of
T, p and VMR at every grid point, and the analytic derivatives are the limits of finite
differences. The profile is still centred on the shifted centre ν₀′, so a shifted line sits
slightly off-centre in its window (δ·p is about 0.01 cm⁻¹ against W = 25 cm⁻¹). There is no
pedestal subtraction (the spec's MT-CKD option is deferred).

σ is in m²/molecule, per molecule of the species with every isotopologue at its natural
abundance, because HITRAN intensities include the abundance.

**Culling.** With `cull_below = s`, the lines with S_ref < s are dropped when the calculator is
built, for every call. sasktran2's rule, S_ref · max p_self/(k_B · 10⁻⁷ · 296) < f, selects the
same lines with s = f · k_B · 10⁻⁷ · 296/max p_self. The cull does not depend on the state, so
the derivatives have no cull terms.

## x without the rounding of ν₀′

Far from the centre the profile is steep in relative terms: in the Lorentz wings
d ln K/d ln |x| ≈ −2, so a relative error ε in ν − ν₀′ becomes 2ε in K. Formed from a rounded
ν₀′, ν − ν₀′ carries an absolute error of up to ulp(ν₀)/2 (5.7 × 10⁻¹⁴ cm⁻¹ at 1000 cm⁻¹),
which is 1.1 × 10⁻¹² relative in ν − ν₀′ at 0.05 cm⁻¹ from the centre, about 2 × 10⁻¹² in K.
The engine therefore forms

x = ((ν − ν₀) − Δ)/σ_D,

with the shift Δ = (δ_air + δ′_air (T − T_ref)) p_air + δ_self p_self computed directly. ν − ν₀
is exact when ν and ν₀ are within a factor of two, so x keeps its relative accuracy everywhere
in the window. Against the Arb reference below, forming x as (ν − ν₀′)/σ_D instead gives the
Accurate tier a worst value error of 6.5 × 10⁻¹¹, against 7.8 × 10⁻¹⁴ with this form.

## State derivatives

For each requested direction θ ∈ {T, p, VMR}, each line adds

∂σ/∂θ = a_θ K + (b_θ + c_θ x) K_x + d_θ K_y,

with K_x = ∂K/∂x and K_y = ∂K/∂y from the kernel triplet, and the per-line coefficients

| Coefficient | Value |
|---|---|
| a_θ | ∂A/∂θ |
| b_θ | −A (∂ν₀′/∂θ)/σ_D |
| c_θ | −A (∂σ_D/∂θ)/σ_D |
| d_θ | A ∂y/∂θ |

from the closed-form ∂q/∂θ of {doc}`line-state`. The temperature derivative includes
−d ln Q/dT from the partition function's own interpolant. The VMR derivative includes the
self-broadening and self-shift terms. The path is compiled separately for 1, 2 and 3
directions, and the directions are independent, so the row of a direction does not depend on
which others were requested; the values of the Jacobian path equal those of the values path
bitwise.

## Work decomposition and determinism

- **Construction** (`LineByLine::new`) drops the culled lines and stores, per line, its
  parameters and the constants (ν₀/c)√(2k_B/m) and expm1(−c₂ν₀/T_ref), and per isotopologue
  ln Q(296 K). It fails for an isotopologue without a known mass, without a partition
  function, or whose partition function does not cover 296 K.
- **Per call**, ln(Q(296)/Q(T)) and d ln Q/dT are evaluated once per (condition, isotopologue),
  before any work starts; a temperature outside a table is an error.
- **Tasks.** The grid is cut into tiles of `TILE` = 2048 points, a constant. Each task is one
  (condition, tile) pair: it finds its lines by binary search over the sorted ν₀ for
  [first point − W, last point + W], computes their line state itself, and adds their
  profiles, in sorted-ν₀ order, into its own slice of the outputs. A line whose window spans
  k tiles therefore has its state computed k times (the design estimated about 30 ns per
  recomputation, against about 25 µs of kernel work per window; this was not measured
  separately). The tasks run on the caller's rayon pool, or in order on the calling thread
  without one.
- **Parallelism comes from the tasks only.** A call with one condition on a grid of at most
  `TILE` points is a single task and runs on one thread, whatever the pool.
- **Determinism.** Every grid point therefore sums the same terms in the same order whatever
  the tiling, the thread count and where the grid starts: the results are bitwise identical
  at 1, 2 or 8 threads, and for any slice of a grid.

## Kernel evaluation

- The values path uses a **value-only kernel** (`faddeeva::kernel_value`), which skips w′. In
  every Fast-tier region it uses the full kernel's arithmetic for the value, so its K is
  bitwise equal to the full kernel's; on the Accurate tier it is Johnson's value without the
  derivative.
- **Region ranges** (Fast tier). The Fast tier's region depends on |x| for the line's y only,
  and |x| falls, then rises, along a window. So each window splits into at most one range per
  region on each side of the centre, found by binary search with the kernel's own
  classification, and each range runs one formula in a loop without per-point classification.
  Each point uses the formula of the point-by-point kernel, so the results are bitwise equal
  to it. The Accurate tier runs point by point.

## Accuracy

Against brute-force Arb sums at 512 bits (`reference/data/cross_section.jsonl`: six lines of
CO₂ and H₂O with W = 5 cm⁻¹ and windows that straddle both grid edges, eight conditions
including p = 0, VMR = 0 and 1, 150 K, 1000 K and low pressures (10 Pa, 300 Pa), on 631
points with dense bands at the kernels' hard spots):

| Tier | Values (relative) | Derivatives (of the term scale S_θ) | Target |
|---|---|---|---|
| Accurate | 7.8 × 10⁻¹⁴ | 8.9 × 10⁻¹³ (margin about 1.1×) | 10⁻¹² |
| Fast | 3.9 × 10⁻⁷ | 4.2 × 10⁻⁷ | 10⁻⁶ (values), 10⁻⁵ (derivatives) |

Every line's contribution to σ is positive, so the kernel's value bound carries over to the
sum. The derivatives are measured against the term scale
S_θ = Σ_lines (|a K| + (|b + c x| + |d|)·|w′(z)|) at the point (with a floor of 10⁻³ of the
row's largest S_θ): the kernels bound the errors of K_x and K_y relative to |w′|, and the
derivative terms can cancel (∂σ/∂T near 296 K) or vanish (K_y crosses zero), so neither
|∂σ/∂θ| nor the per-term magnitudes bound the error a kernel meeting its spec can make. The
Accurate tier's worst derivative errors are where its kernel forms w′ = −2zw + 2i/√π
(3 < |z| < 6), which loses digits, most just inside |z| = 6 at small and moderate y on ∂σ/∂p
(8.9 × 10⁻¹³ at 260 K, 300 Pa; 9.2 × 10⁻¹³ at 220 K, 500 Pa in a finer review sweep, not in
the reference data): the margin to
the target is only about 1.1×. Its replacement is planned for phase 1d.
Richardson-extrapolated central differences of the Accurate values agree with the
analytic derivatives to 3.0 × 10⁻⁹ (relative to max(|∂σ/∂θ|, 10⁻³ of the row's largest);
target 10⁻⁸).
