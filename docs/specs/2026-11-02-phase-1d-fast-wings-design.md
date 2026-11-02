# absrbrs phase 1d, part 1: a faster Fast tier

- **Date:** 2026-11-02
- **Status:** approved design
- **Parent spec:** `docs/specs/2026-10-14-absrbrs-design.md` (§6, §10.2). Builds on phases 1c-i and
  1c-ii (`docs/plans/phase-1c-i-followups.md`, `phase-1c-ii-followups.md`).

## 1. Motivation

An ad hoc comparison with sasktran2's `LineAbsorber` (same HITRAN lines, grid, 51 conditions,
cutoff 25 cm⁻¹; shared machine, labelled loads) found absrbrs's Fast tier 1.9–5.6× slower
(spec §10.2 asks for at least parity). The investigation (prototype in
`target/p1d-proto`, diff saved in `target/p1d-save/`) found:

- **Occupancy:** O₂ A-band evaluations are 97 % in Humlíček region I (50 ≤ |z| < 1750); CO₂
  1.6 µm are 57 % in the Lorentzian (|z| ≥ 1750) and 42 % in Humlíček I.
- **The Lorentzian calls libm `hypot` per point** and does not vectorise (2.6× the cost of
  Humlíček I). Derivative loops duplicate the kernel for both signs of x (two divisions where
  one suffices). Weideman's derivative is an out-of-line call per point. The loops are bound by
  dependency-chain length rather than division throughput; the per-line constants applied after
  each kernel call lengthen the chain.
- **A prototype (v3)** with the design below gave, single-threaded against main: O₂ values
  2.1×, O₂ values + ∂T + ∂p 2.8×, CO₂ 4.2× (both); at 8 threads it matches or beats sasktran2 on
  O₂ and is 1.1–1.2× behind on CO₂. Accuracy unchanged: worst value error 4.9 × 10⁻⁷ (bound
  10⁻⁶), worst derivative error 1.8 × 10⁻⁶ (bound 10⁻⁵); the validation suite passes.

## 2. Design

1. **Rational wing forms.** For |z| ≥ 5.75, the Laplace continued fraction of depth n
   (n = 0…5) is written exactly as a rational function of X = x² with coefficients that depend
   only on Y = y², computed once per line range:
   K = C·y·A(X)/B(X), K_x = 2C·x·y·N_x(X)/B², K_y = C·N_y(X)/B² (and Im w where needed). N_x and
   N_y are their own polynomials, so each derivative is the exact derivative of the same formula
   (spec §6.1; no w′ = −2zw + 2i/√π). Bands: depth n for R[n] ≤ |z| < R[n−1] with
   R = 1750, 50, 15, 9, 6.5, 5.75 (depth 4 extended down from 8 to 6.5, a new depth-5 band
   5.75–6.5, both from Weideman). A `hypot` Lorentzian is kept only for |z|² ≥ 10¹⁰⁰ so results
   stay finite up to `f64::MAX`. The near-axis strip (Taylor3, Gauss + CF5) is unchanged and is
   tested before the |z| regions.
2. **Classification by r² = x·x + y·y** (exactly monotone in |x|), no `hypot`; formulas
   evaluated on the signed x (K, K_y even; K_x odd), no per-point branches.
3. **Fused profile loops.** Each line's amplitude and derivative coefficients are folded into the
   rational constants, so each point is a short multiply-add chain. All paths: values, the state
   Jacobian, the line block (`combined_task`) and the adjoint.
4. **Smaller items:** unroll Weideman in the derivative path; a larger `TILE` (8192 in the
   prototype, about 15 % on single-threaded CO₂; results are independent of `TILE` by design);
   analytic per-line region boundaries in place of binary searches (about 9 % of CO₂); x as one
   multiply-add, `fma(ν − ν₀, 1/σ_D, −Δ/σ_D)` (ν − ν₀ is exact).
5. **Fused multiply-add where the platform has it:** `mul_add` under
   `cfg(any(target_arch = "aarch64", target_feature = "fma"))`, separate multiply and add
   otherwise (a `mul_add` without hardware FMA is a slow libm call). Results stay bitwise
   deterministic for any thread count and tile placement on a platform; the bits differ between
   platforms. The kernel's accuracy bounds hold everywhere.

## 3. What changes

- **Unchanged:** the Fast-tier bounds (value ≤ 10⁻⁶ of K, derivatives ≤ 10⁻⁵ of |w′|), the
  Accurate tier, the determinism guarantees, the public API.
- **Tests:** the region table and real-form unit tests in `fast/mod.rs`; the region-range test
  switches from `hypot` to r² crossings (the `hypot` monotonicity assumption goes away); tests
  whose bitwise references are "kernel × amplitude" (`region_ranges_equal_pointwise_values`,
  `values_equal_a_naive_sum_bitwise`, `values_and_state_rows_equal_the_state_jacobian_bitwise`,
  and any line-block or adjoint equivalents) get fused references or compare all paths with each
  other; tile-placement fixtures are resized for the new `TILE`; boundary lists gain 6.5 and 5.75.
  The value-only and full kernels stay bitwise equal by construction.
- **Docs:** `docs/theory/faddeeva.md` region table, `faddeeva-accuracy.json` (last digits and
  location of the worst point), the phase-0 composite table, the spec §6.4 description (fused
  loop), executed example outputs (σ moves at the 10⁻⁷ level).

## 4. Measurement

Engine benchmarks (spec §10.1 workloads and the sasktran2 comparison workloads) before and after,
interleaved, with `black_box` on every output and the machine load recorded; the sasktran2
comparison rerun at the end. Expected: about 2.2–2.5× (O₂) and 4.5× (CO₂) single-threaded over
main.

## 5. Later (phase 1d, part 2)

A cheaper near-centre core (Weideman, Gauss + CF5 and Taylor are about 10 % of O₂ values), then,
if still needed, the optional `nightly` SIMD feature (spec §10.2).
