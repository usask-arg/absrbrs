# Phase 1c-ii follow-ups and decisions

Phase 1c-ii (line-parameter derivatives and the adjoint) follows
`docs/specs/2026-10-15-phase-1c-ii-derivatives-design.md`. This file records what was decided
and measured while implementing it: the spec changes of the design's §9 and those the
implementation added, the decisions (the first four resolve points the design left open or in
conflict; the maintainer confirmed them on 2026-10-16), the accuracy and benchmark measurements,
and what moves to phase 1d. The phase is complete; the theory is on
`docs/theory/cross-sections.md`.

## Spec changes (design §9)

These amend `docs/specs/2026-10-14-absrbrs-design.md`:

- **§7.2.** The line-parameter block of the Jacobian is window-sparse: each parameter is stored
  on the merged union of its lines' windows on the grid (its segments), row-major
  `[condition][parameter][value]` (per condition, the compressed-sparse-column form of the
  n_grid × n_params matrix), not a dense [n_line_params × n_cond × n_grid] block. States and
  line parameters share one forward call.
- **§7.1, API names.** `LineByLine::cross_section_jacobian(grid, conditions, derivatives, out,
  state_jac, line_jac, pool)` with `Derivatives { states, lines }` (`#[non_exhaustive]`, built
  with `Derivatives::new`); `LineByLine::line_jacobian_layout(grid, params) ->
  LineJacobianLayout` sizes and reads `line_jac`; `LineByLine::cross_section_vjp(grid,
  conditions, grad, pool) -> LineGradient` (the core allocates the gradient, the one exception
  to caller-supplied outputs: its size is that of the inputs, 10 values per line and 3 per
  condition); `LineByLine::list_len()`. `LineParam::{single, scale, offset, combination}`.
  `cross_section_state_jacobian` stays as the state-only path. Design §9 had
  `cross_section_jacobian` take a layout; it takes the line parameters and computes their
  layout itself (decision 13).
- **§6.4.** The ν₀ derivative excludes the jumps where a grid point crosses a window edge (the
  windows are fixed on the unshifted ν₀).
- **§7.3, the adjoint's sums (decision 1 below).** Each line's window is summed in one piece,
  in grid order, in (condition, chunk of lines) tasks; there are no per-tile partial sums
  combined in tile order.

## Decisions

1. **The adjoint sums each window in one piece** (confirmed by Daniel Zawada, 2026-10-16). The design's first draft (§4)
   combined per-tile partial sums in tile order, and also asked (§6) for the adjoint to be
   bitwise identical "for different tile placements", as the forward is for grids that cut the
   tiles differently. Per-tile partial sums restart at every tile boundary, so the two
   conflict. Summing each window in one piece keeps §4's aims (determinism for any thread
   count, sums in condition order, bounded memory) and meets §6; the design's §4 was updated
   to this scheme with the plan. `line_blocks_and_the_adjoint_do_not_depend_on_where_the_tiles_fall`
   checks it bitwise. The line state is computed once per (condition, line) here, not once per
   tile.
2. **Batches of conditions** (confirmed by Daniel Zawada, 2026-10-16; design §4, "a constant size"). A batch has at most
   64 conditions and at most 32 MiB of per-(condition, line) contributions (13 values each), so
   its size depends on the number of lines and never on the thread count. The contributions are
   added one term at a time, in condition order into each line's field gradients and in line
   order into each condition's state gradients, so the batch size changes no bit of the result
   (`the_adjoint_over_many_conditions_equals_one_call_per_condition`, 130 conditions, three
   batches, both tiers).
3. **The Arb reference of the line fields** (confirmed by Daniel Zawada, 2026-10-16). The first draft of the design asked
   the cross-section generator to gain ∂σ/∂(each field of each line); its §6 now names a second
   generator. With all 60 (line, field) pairs on the 631-point grid at 8 conditions the file
   would be about 32 MB (the 2.9 MB file scaled by 631 × 8 / (153 × 3); the plan estimated
   about 80 MB). The second generator `cross_section_lines` (in the same module) covers every
   field of every line on a 153-point grid (the uniform part every 0.1 cm⁻¹, the cluster around
   line 0's centre, the three points just inside |z| = 6 where the Accurate tier's derivative
   errors are largest, and the point beyond every window) at 3 conditions (p = 0 at 296 K;
   150 K, 1 atm, VMR 0.2; 260 K, 300 Pa, VMR 0.1): 2.9 MB, and `cross_section.jsonl` is
   unchanged. The components of q a field does not enter are exact zeros (a difference of
   equal Arb balls is only bounded by their radii, which broke the 100-bit tightness of the
   scale of ∂σ/∂S_ref in the far Gaussian tail). What it does not cover is under "Phase 1d".
4. **The Python size limit** (confirmed by Daniel Zawada, 2026-10-16) counts the line block as Σ nnz × max(1, n_cond), so
   that its index array is bounded when there is no condition; `LineJacobian.toarray()` checks
   its dense size against the same `MAX_CROSS_SECTION_VALUES`. `vjp` checks the limit on the
   broadcast views, before `grad` or the conditions are copied. The line block's size is
   checked in the binding only, after the bounded copy of T, p and VMR.
5. **One implementation per formula.** Each value-only/full pair of the Fast tier is one
   function generic over `const DERIVATIVE: bool`, and the value-only K equals the full kernel's
   by construction (kernel and engine fingerprints unchanged). The region loops stay two,
   `values_in_region` and `triplets_in_region`: one loop shared by both, generic over the
   derivative, made the O₂ values path 19% slower (2.21 s → 2.63 s, load average about 4).
6. **The intensity factor.** `line_shape_and_intensity` returns q and the f = S(T)/S_ref of A;
   the line-field Jacobian takes ∂A/∂S_ref from it (bitwise the same values as before).
7. **Validation of line parameters** happens against a calculator (`line_jacobian_layout`
   and the calls), not in the constructors, which cannot know the list length: line indices in
   range, finite weights, each (line, field) at most once, at least one entry. Python rejects
   negative indices and masks of the wrong length itself.
8. **Finite differences of a line field** perturb that line alone (`LineList::select` of its
   ν₀, then `with_column`): on the whole list, in planning, the rounding of a stronger
   neighbour's peak swamped the differences of a weak line's wing (2.3 × 10⁻⁶ for δ′_air of
   line 2 next to line 1's peak). They divide by the realised step (v + h) − (v − h):
   fl(ν₀ ± 2 × 10⁻⁶) is off by about 2.5 × 10⁻⁹ relative.
9. **Python.** `absrbrs.line_derivatives` holds the constructors, `LineParam`, `LineJacobian`
   and `LineGradient` (re-exported at the top level). Names are unique and not a state
   direction. `LineJacobian.indices` maps every stored value to the caller's grid order, so
   unsorted grids need no copy of the block; `vjp` permutes `grad` into the sorted order (one
   copy), and checks `grad` for non-finite values in Python, so that the error names the value
   by its index in the caller's order (the extension would give its index in the sorted
   grid). `to_scipy` returns a `scipy.sparse.csr_array`; `to_xarray` keeps the state
   derivatives only.
10. **The `scipy` extra** (usask-foundation:dependency-audit, 2026-10-16, Task 8; the record
    is in the body of commit b26cad5). scipy, an optional extra `scipy` (`scipy>=1.11`, also in
    the `dev` group), locked 1.17.1 (Python 3.11; numpy ≥ 1.26.4, < 2.7; released 2026-02-23)
    and 1.18.1 (Python 3.12 and later; numpy ≥ 2.0, < 2.8; released 2026-08-21).
    - Licence: BSD-3-Clause. The wheels bundle OpenBLAS (BSD-3-Clause), LAPACK
      (BSD-3-Clause-Open-MPI), libgfortran and libgcc (GPL-3.0-or-later WITH
      GCC-exception-3.1) and libquadmath (LGPL-2.1-or-later). All are compatible with MIT for
      an optional extra that the user installs and absrbrs does not redistribute.
    - No transitive package beyond numpy, which was already locked. osv.dev lists no advisory
      for 1.17.1 or 1.18.1 (queried with names and versions only). Maintained by SciPy
      (NumFOCUS), with regular releases. Approved by Daniel Zawada, 2026-10-16.
    - Imported lazily, by `LineJacobian.to_scipy` only. CI tests the wheels with
      `[test,xarray,scipy]`; the oldest-numpy job resolves a scipy that accepts numpy 1.26
      (1.17.x needs ≥ 1.26.4): recheck osv.dev for it if that job is kept past phase 1.
11. **`MAX_LINE_PARAMETER_ENTRIES` = 2²⁴** (new public Python constant,
    `absrbrs.MAX_LINE_PARAMETER_ENTRIES`, review fix a5b3410). The core's
    `line_jacobian_layout` costs about 100 B per (line, field) entry (a term of 48 B, the measured `size_of::<Term>()`,
    16 B of weights, and transient copies while resolving), so 2²⁴ entries bound it to about
    1.6 GiB, the order of `MAX_CROSS_SECTION_VALUES` (2²⁸ values, 2 GiB). The entries are
    counted in Python before a mask is resolved, and again in the binding before the parameters
    are converted; a larger request raises `InvalidInputError`. The binding builds its layout,
    `indices` and `indptr` without the GIL and drops the layout before the core call. Measured
    after the fix (80 all-True masks over 2 × 10⁵ lines, 1.6 × 10⁷ entries, a 1001-point grid):
    peak RSS 2.26 GiB, 7.8 s, the GIL free throughout.
12. **The fused line state, `line_shape_jacobians`** (review fix dd767a7). One evaluation of
    the line state gives q, the shift and both Jacobians of q (state and line fields); the
    adjoint and the forward line-block task use it, and `Coefficients::for_profile` reuses the
    profile's 1/σ_D. Each output is bitwise that of the separate functions (a dual-number unit
    test checks the fused against the separate), and every bitwise, dual and Arb figure was
    unchanged. `line_shape_line_jacobian` is now test-only. In the forward task a line without
    a parameter term takes the plain values path (no state direction) or the state path, not
    the per-parameter loop (8e99210; bitwise unchanged).
13. **`cross_section_jacobian` builds its layout itself**, from `derivatives.lines`, rather
    than taking a `LineJacobianLayout` (design §9 had it take one), so a layout that does not
    match the parameters or the grid cannot be passed. A caller that needs the layout (to size
    `line_jac` or read it) calls `line_jacobian_layout` too, so it is built twice; the Python
    binding does so. Reusing one layout is a phase 1d item.
14. **The adjoint's `CHUNK` = 16 lines per task** (review fix dd767a7), so that a call with few
    lines and few conditions still has tasks for every thread. Any chunk size gives the same
    bits.

## Measured

`ABSRBRS_REQUIRE_REFERENCE_DATA=1 cargo test --workspace -- --nocapture`, rerun at the close
of the phase on 2026-10-16 (the figures are those of 2026-10-15, unchanged):

- **Line-field derivatives against Arb** (`absrbrs/tests/cross_section_reference.rs`): Accurate
  9.15 × 10⁻¹³ of the term scale (condition 7, 260 K and 300 Pa, ∂σ/∂γ_air of line 0,
  ν = 1000.006216, |z| → 6⁻; target 10⁻¹², a margin of about 1.1×, as for the state
  derivatives; a finer 10⁻⁷ cm⁻¹ sweep in review found 9.29 × 10⁻¹³), Fast 4.8 × 10⁻⁷
  (condition 4, 150 K and 1 atm, ∂σ/∂E″ of line 2, ν = 999.7; target 10⁻⁵). Without the floor
  the Fast maximum is 1 (p = 0, ∂σ/∂S_ref of line 0, ν = 999.96983, x ≈ 27.05, just beyond
  the Fast tier's Gaussian continued fraction at `X_GAUSS_MAX` = 27: its K is 0 there, against
  about e^(−x²), far below 10⁻³ of the row's largest scale).
  The state results are unchanged: Accurate values 7.8 × 10⁻¹⁴ and derivatives 8.9 × 10⁻¹³
  (8.91 × 10⁻¹³, the margin of about 1.1×), Fast 3.9 × 10⁻⁷ and 4.2 × 10⁻⁷.
- **Finite differences** of every field of every line (Accurate, Richardson): 3.7 × 10⁻⁹
  (γ_self of line 4 at VMR 0.01; target 10⁻⁸); ν₀ 4.1 × 10⁻¹⁰. In Python
  (`tests/test_line_derivatives.py`, central differences through `with_column`): the `n_air`
  scale with its ties 1.5 × 10⁻¹¹ (bound 10⁻⁷), the single fields at worst 4.8 × 10⁻⁸
  (δ′_air; bound 10⁻⁶).
- **The adjoint against the forward derivatives** (dot products, design §6): 1.4 × 10⁻¹⁵ of
  Σ |g| × the term scale (target 10⁻¹²), for every state direction and line parameter, both
  tiers.
- **Bitwise checks.** The line block equals a naive dense sum bitwise and is zero outside its
  segments; the state block and the values equal `cross_section_state_jacobian` bitwise; the
  forward and the adjoint are bitwise identical at 1, 2 and 8 threads and for any tile
  placement.

## Benchmarks (`cargo bench -p absrbrs --bench engine`)

Measured on an Apple M4 Pro (8 performance and 4 efficiency cores), macOS 26.7.1, 2026-10-16,
release profile (fat LTO, one codegen unit), Fast tier, W = 25 cm⁻¹, with the workload of
phase 1c-i (`docs/plans/phase-1c-i-followups.md`, "Benchmarks"). Command:
`cargo bench -p absrbrs --bench engine -- --quick`. Times are criterion's estimates from one
quick run of every row (the maintainer asked for a single run; the protocol's second full run
and the interleaved reruns were skipped).

**Under load.** Other jobs ran throughout: the load averages (1, 5, 15 minutes) were
46.6, 36.0, 20.8 at the start of the run and 6.2, 22.0, 17.7 at its end, so the load fell
during the run and the later rows (the CO₂ list) ran on a less loaded machine than the first.
The 8-thread rows and the parallel efficiencies are the most affected; rerun on an idle machine
before relying on them.

| Row | O₂, 100 conditions, 1 thread | O₂, 8 threads | CO₂, 4 conditions, 1 thread | CO₂, 8 threads |
|---|---|---|---|---|
| `values` | 2.182 s | 0.287 s | 3.799 s | 0.504 s |
| `jacobian` (values + 3 state derivatives) | 8.323 s | 1.072 s | 11.34 s | 1.490 s |
| `vjp` (the adjoint: every line field and the state) | 7.649 s | 0.993 s | 9.148 s | 1.197 s |
| `gamma_air_scale` (values + one γ_air scale) | 7.865 s | 1.006 s | | |
| `jacobian_s_ref_sparse` (values + 3 state derivatives + 5 single S_ref parameters) | 8.220 s | 1.071 s | | |
| `s_ref_per_line` (values + 10³ S_ref parameters, 1 condition) | 82.7 ms | 11.9 ms | | |

- **The adjoint** costs 0.92 × the state Jacobian on O₂ (3.51 × the values) and 0.81 × on CO₂
  (2.41 × the values), for the gradient with respect to all ten fields of every line and the
  three state variables of every condition: one kernel triplet per (condition, line, point),
  as the state Jacobian, plus four multiply-adds per point. At 8 threads the ratios are the
  same (0.93 × and 0.80 ×).
- **The forward line block.** One γ_air scale costs 0.94 × the state Jacobian (3.60 × the
  values): the line block needs the full kernel triplet, as the state rows do, and one term per
  (line, point). With one S_ref parameter per line, a condition takes 82.7 ms, about the cost
  of one condition of the state Jacobian (83.2 ms; ratio 0.99) and 3.8 × that of the values
  (21.8 ms): each point sums about 210 line terms, one per line whose window holds it, and the
  block holds 2.1 × 10⁷ values (170 MB) per condition.
- **A sparse line block** (`jacobian_s_ref_sparse`: the three state derivatives and five
  single S_ref parameters on scattered lines, so that most lines have no line-block term) costs
  0.99 × the state Jacobian alone at 1 thread and 1.00 × at 8 threads: the per-line overhead
  of the line block, for lines without a term, is below what this run can resolve.
- **Parallel efficiency**, `1t ÷ (8 × 8t)`, under a falling load: O₂ values 95%, Jacobian 97%,
  adjoint 96%, γ_air scale 98%, sparse block 96%; CO₂ values 94%, Jacobian 95%, adjoint 96%.
  `s_ref_per_line` (one condition, 49 tasks) 87%.

## Later phases

### Phase 1d

- Everything listed for phase 1d in `docs/plans/phase-1c-i-followups.md` still stands, in
  particular the Accurate kernel's derivative for 3 < |z| < 6 (the identity
  w′ = −2zw + 2i/√π), which also limits the line-field derivatives' Accurate margin (about
  1.1×: 9.15 × 10⁻¹³, as for the state derivatives' 8.9 × 10⁻¹³), and the derivative-cost goal
  against the value-only path, now also for the adjoint (3.51 × the values on O₂) and the line
  block.
- Re-measure this phase's benchmarks on an idle machine (all of them ran under load, in one
  quick run).
- **The line block with many parameters.** Each point adds one term per (line, parameter),
  and the kernel triplet dominates; the derivative-path work of phase 1d (laned far-wing
  kernels, a structure-of-arrays layout of the triplets) applies to it as to the state rows.
  On the Task 3 reviewer's harness (Apple M4 Pro, load about 5 to 7, best of 3; not the
  benchmark workload), one γ_air scale over all lines added about 50% to the 3-state Jacobian
  (1.27 s against 0.83 s for the three states alone) and ten scales about 3.5× (2.89 s),
  probably the dynamic `targets` loop: try a specialisation for one target per line. The fused line state computes all ten field derivatives of a line whatever
  its parameters use (cost negligible in that review).
- **One layout per call.** The layout costs about 100 B per (line, field) entry and is built
  twice per Python `cross_section` call with line parameters: once in the binding (for the size
  check, `indices` and `indptr`) and once inside `cross_section_jacobian`. Reuse one, for
  example with a `cross_section_jacobian_with_layout`, or the layout returned alongside the
  block.
- **The Taylor loop.** `taylor::w::<false>` runs its loop over `1..=top`, which LLVM does not
  unroll; a loop `for k in 1..end` with `end` = ORDER (+ 1) should be. The doc of the generic
  `fast::w` lacks the Taylor caveat (its K_x − iK_y is that of the series). The const-generic
  refactor moved the public Fast kernel's derivative path by about ±6% per region (the engine
  is unaffected): keep it in mind when the kernel benchmarks are next recorded.
- **What the line reference does not cover.** `cross_section_lines.jsonl` has no VMR 0 or 1
  condition and none with y ≈ 0.006 (covered at the q level by the dual-number tests; a review
  probe of the generator at all 8 conditions passed). Line 2's upper window edge, 1002.55, is
  not on its grid. The records' `err` does not include the finite-difference truncation (about
  2⁻¹⁵⁵). The state test's own worst is probably slightly above 8.91 × 10⁻¹³, near
  ν = 1000.0062149 (not measured). Extend the grid and conditions with the Accurate kernel fix.
- `LineJacobian` in `to_xarray` (as a sparse variable, or dense on request), if users ask.
- A shorter f64 format in the engine's error messages, which print values with `{}` (a
  pressure of −1e-300 Pa is printed with all its 300 decimal zeros): the optional style item
  handed to phase 1c-ii in `docs/plans/phase-1c-i-followups.md` ("Later phases"), not done in
  this phase, and now also for its new messages, the weights in `engine/params.rs` ("the
  weight … is not finite") and `grad` in `engine/adjoint.rs` ("grad is not finite").
- **The published crate's tests.** `absrbrs/Cargo.toml`'s `exclude = ["/tests/"]` also drops
  the self-contained integration tests (`engine.rs`, `engine_lines.rs`, `engine_properties.rs`,
  `global_pool.rs`), which need no reference data, while its comment says only the
  reference-backed tests are left out. Either publish those tests or correct the comment.
- Minor: `line_offset(lines=[2**64])` raises `TypeError` (numpy makes an object array), not
  `InvalidInputError`.
