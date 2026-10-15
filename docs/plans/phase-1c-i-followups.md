# Phase 1c-i follow-ups and decisions

Phase 1c-i (the profile layer and the engine, for values and the state Jacobian) follows
`docs/specs/2026-10-14-phase-1c-i-engine-design.md`. This file records what was decided and
measured while implementing it: the spec changes of the design's §6, the decisions, the
accuracy and benchmark measurements against their targets, and what moves to phase 1c-ii and
phase 1d ("Later phases"). The phase is complete; the theory is on
`docs/theory/cross-sections.md`.

## Spec changes (design §6)

These amend `docs/specs/2026-10-14-absrbrs-design.md`:

- **§5.4, window.** A line contributes to ν₀ − W ≤ ν < ν₀ + W about the unshifted ν₀ (as
  sasktran2 and HAPI), so the window does not depend on the state; the pressure-shift margin Δ
  is dropped.
- **§5.4, culling.** Culling is a minimum S_ref per `LineByLine` (`Options::cull_below`), not a
  per-(condition, line) decision. sasktran2's `cull_factor` f converts to
  f · k_B · 10⁻⁷ · 296/max p_self.
- **§6.4 and §7.1, pedestal.** Pedestal subtraction (`Cutoff::pedestal`, the e_θ term and G₄)
  is deferred; `Options::cutoff` is a plain width. sasktran2's `subtract_pedestal` flag is
  never read by its code.
- **§7.3, line state.** Line state is computed inside each (condition, tile) task, so a line
  spanning k tiles is computed k times; there is no per-condition line-state buffer.
- **§8.1.** The Arb brute-force cross sections cover the pedestal-off case only. They are
  computed at 512 bits, not the 256 of the first design text: the state derivatives of q are
  central differences with a step of 2⁻⁸⁰, whose truncation error is about 2⁻¹⁶⁰ relative
  (the design's §8 was corrected in Task 3).
- **§10.2.** The Accurate-tier target (≤ 4 × Fast) moves to phase 1d.
- **§10.2, derivatives (accepted by the maintainer, 2026-10-14).** "Values + 3 state
  derivatives ≤ 1.5 × our own value path" conflicts with optimising the value path on its own
  (see "Targets"). For phase 1c-i the target is: the derivative path costs at most 1.5 × the
  values computed with the full kernel triplet, and both ratios are reported. Measured: 1.49
  (O₂) / 1.51 (CO₂, missed) after Task 6 (denominator: `faddeeva::kernel(..).k`, point by
  point); after Task 7, met: 1.27 (O₂) / 1.48 (CO₂) (denominator: the region loops with the
  full triplet kept alive by `black_box`; see "Targets after Task 7" for the method and why
  reading only `k.k` undercounts). Against the value-only path, 3.77 (O₂) / 2.97 (CO₂). Phase
  1d keeps ≤ 1.5 × the fast (value-only) path as a goal, with sasktran2's own ratio for
  context and the nightly SIMD option if needed.
- **§7.1, API names.** `LineByLine::new(&lines, partition, options)` takes the partition
  function by value (`P: PartitionFunction + 'static`), so that the calculator borrows
  nothing. `tips2021()` is passed as is: it is a `&'static Tips2021`, a `PartitionFunction`
  through the blanket impl for `&P`. The design's §5 example,
  `LineByLine::new(&lines, &absrbrs::partition::tips2021(), …)`, does not compile (the
  reference to a temporary is not `'static`); do not copy it. `Options` has public fields
  `tier`, `cutoff` (a plain width, f64) and `cull_below`, is `#[non_exhaustive]`, and is
  built from `Options::default()` with `with_tier`, `with_cutoff` and `with_cull_below`,
  instead of `Options::with_cutoff(Cutoff { .. })`. The state Jacobian is
  `cross_section_state_jacobian(grid, conditions, states, out, jac, pool)`; `Condition` has
  fields `temperature`, `pressure` and `vmr`.

## Decisions

- **x = ((ν − ν₀) − Δ)/σ_D**, with the shift Δ computed directly (`state::line_shift`): with
  (ν − ν₀′)/σ_D the rounding of ν₀′ limited the Accurate tier to 3.1e-12 against Task 3's
  first Arb data, against 1.1e-14 with this form. On the final reference data (Task 9,
  `LineProfile::x` temporarily changed back): 6.5e-11 against 7.8e-14. The module doc of
  `absrbrs/src/profile/mod.rs` states the form and points to `LineProfile::x`; Tasks 6 and 7
  kept it.
- **Per-line constants.** (ν₀/c)√(2k_B/m) and expm1(−c₂ν₀/T_ref) are computed once per line in
  `LineByLine::new` (`state::LineConstants`). The line-parameter Jacobian still recomputes the
  intensity factor; that half of the phase 1b follow-up moves to phase 1c-ii, its first
  production caller.
- **`state::Condition` is `state::StateCondition`**; the public `Condition` is f64-only.
- **Construction errors.** An isotopologue without a known mass is `InvalidInput` naming it;
  a partition function that does not cover 296 K is `InvalidInput` naming the isotopologue
  and the table's range (`PartitionFunction::temperature_range`, a new provided method). The
  checks cover the lines kept after culling.
- **Public trait changes** (Task 1; in the CHANGELOG, as they matter for semver before 1.0):
  the provided method `PartitionFunction::temperature_range` (default `None`; implemented by
  TIPS-2021 (through its existing inherent method) and `TabulatedPartition`), and blanket
  impls of
  `PartitionFunction` for `&P` and `Arc<P>`.
- **Error metrics of the Arb comparison** (maintainer decision, 2026-10-14; the design's
  wording for derivatives near zero): both tiers' derivatives are measured relative to
  max(S_θ, 10⁻³ × the row's largest S_θ), with the term scale
  S_θ = Σ_lines (|a K| + (|b + c x| + |d|)·|w′|) (design §8), because the kernel specs bound
  the errors of K_x and K_y relative to |w′|. Tolerances unchanged: 1e-12 (Accurate) and
  1e-5 (Fast). How the metric got there:
  - The first plan's max(|∂σ/∂θ|, 10⁻³ of the row's largest) failed on the extended reference
    without a defect: 1.3e-11 where the terms of ∂σ/∂T cancel at 296 K, an error of 1.9e-15
    of the terms.
  - Task 4 (commit 620c352) first added the per-term magnitude
    Σ|a K| + |(b + c x) K_x| + |d K_y| to that denominator on the Accurate tier (worst
    9.11e-13) and used it alone on the Fast tier (worst 4.75e-6, at 10 Pa near the centre).
    A per-term metric is not implied by the kernels' |w′| bound: with the dense band at the
    zero of K_y (|x| ≈ 0.92, y ≈ 0.006) it reached 1.3e-5 on the Fast tier.
  - Commit 2d887b9 replaced both with the |w′|-based scale (Accurate 5.1e-13, Fast 4.2e-7 on
    a 428-point grid). The band just inside |z| = 6 (commit 13d846a, 631 points) raised the
    Accurate worst to 8.9e-13, **a margin of only about 1.1× to 1e-12** ("Measured"). The
    Accurate kernel's 3 < |z| < 6 identity fix and the strict two-part bound are phase 1d
    (see "Later phases").
- **Value-only kernel.** Every Fast-tier region is of the bitwise kind: the value-only forms
  drop the derivative from the same arithmetic. No region needed a separate bound.
- **`TILE` = 2048**, public as `absrbrs::TILE` (the tile-size table under "Benchmarks").
- **Parallelism comes from the (condition, tile) tasks only**, by design: a call with one
  condition on a grid of at most `TILE` points is one task and runs on one thread. Documented
  on `docs/theory/cross-sections.md`.
- **rayon** came in with the values path (Task 2) rather than with the determinism tests, so
  that `cross_section` had its final signature from its first commit. Its dependency audit
  (usask-foundation:dependency-audit): rayon 1.12.0 (2026-04-14, the latest), rayon-core
  1.13.0, crossbeam-deque 0.8.8, crossbeam-epoch 0.9.21, crossbeam-utils 0.8.23 and either
  1.19.0 (already a dev dependency through criterion, now a runtime one): 5 new crates in
  `Cargo.lock`, all MIT OR Apache-2.0; MSRVs 1.80 (rayon, rayon-core), 1.60 to 1.61
  (crossbeam) and 1.63 (either), all within the crate's 1.85; osv.dev lists no advisory for
  any of them (checked twice); approved. The crates are in the wheel-notice follow-up of
  `docs/plans/phase-1a-followups.md`. The binding's use of rayon (Task 8) adds no crate; the
  `xarray` extra's audit is recorded under "Task 8" (the xarray extra's audit).
- **`LineList::value` and `has_value` panics** (phase 1b follow-up): kept, as a documented
  carve-out like slice indexing. An out-of-range index is a programming error, and the
  engine only ever indexes `0..len()`.
- **Python.** `absrbrs.engine` holds `cross_section`, `LineByLine` and `CrossSection`
  (`absrbrs.cross_section` is the function), and the limits `MAX_CROSS_SECTION_VALUES`
  (2²⁸ values, checked on the broadcast views, before any copy or allocation) and `MAX_THREADS` (1024).
  The thread pools are kept in a least-recently-used cache of at most 4 pools, one per
  thread count; `num_threads=1` runs serially, without a pool. The GIL is released for the
  computation. User partition tables replace TIPS-2021 only for their isotopologues.
  `xarray` is in the dev group and an optional extra, and CI tests the wheels with the
  `xarray` extra.
- **Phase 1a follow-ups.** `kernel_into` stays point by point (its contract allows a batched
  form later); the profile layer evaluates region ranges itself. In the region-range path only
  the Lorentzian loop calls `hypot`; the per-point classification, and its `hypot`, are gone.
- **`_absrbrs.isotopologue_info`** still has no public Python wrapper: nothing in 1c-i needs
  it.

## Measured

Accuracy (`ABSRBRS_REQUIRE_REFERENCE_DATA=1 cargo test --workspace -- --nocapture`, rerun at
the close of the phase, after Tasks 6 to 8; every number is unchanged since Task 4):

- **Accuracy against Arb** (`absrbrs/tests/cross_section_reference.rs`, 512-bit sums of
  `reference/data/cross_section.jsonl`: six lines, eight conditions, 631 points): Accurate
  values 7.8e-14 (condition 1, p = 0: the Gaussian tail), derivatives 8.9e-13 of the term
  scale (condition 7, 260 K, 300 Pa, ∂σ/∂p, ν = 1000.006216, |x| ≈ 5.9, just inside the
  |z| < 6 identity; a finer review sweep found 9.2e-13 at 220 K, 500 Pa, not in the
  reference data) (target 1e-12):
  **a margin of only about 1.1×.** Any kernel change must rerun
  `accurate_state_derivatives_match_arb`; the phase 1d kernel fix removes the limit. Fast
  values 3.9e-7 (target 1e-6), derivatives 4.2e-7 of the term scale (target 1e-5).
- **Finite differences** (Accurate, Richardson): 3.0e-9 (target 1e-8). At integer
  temperatures, which are TIPS-2021 nodes, the interpolant is only C¹ and the differences lose
  their order (3e-7 at 296 K).
- **The Faddeeva kernels** against Arb (`faddeeva_accuracy`): the Accurate kernel, untouched
  in this phase, value 1.8e-14 and derivative 6.7e-13; the Fast kernel as under "Task 7".

## Benchmarks (`cargo bench -p absrbrs --bench engine`)

Measured on an Apple M4 Pro (8 performance and 4 efficiency cores), macOS 26.7.1, 2026-10-14,
release profile (fat LTO, one codegen unit), Fast tier, W = 25 cm⁻¹. Times are criterion's
median estimates; each cell is the lower of two runs (`cargo bench -p absrbrs --bench engine --
--save-baseline task6`, then `cargo bench -p absrbrs --bench engine`). No other heavy work ran
during the runs, but the usual desktop background processes did. No 8-thread row of one run
was more than 10% above the other run (the largest gap: CO₂ values, 1.047 s against 0.980 s).

The workload (`absrbrs/benches/engine.rs`): a 10⁵-point grid; synthetic lists of 10³ O₂-like
lines over 12 950–13 170 cm⁻¹ with 100 conditions (T = 250 + 40 cos(z/15 km) K,
p = 101 325 exp(−z/7 km) Pa, z = 0–99 km), and of 3 × 10⁴ CO₂-like lines over
6 170–6 400 cm⁻¹ with every 25th of those conditions (4 conditions: after Task 6, one serial
100-condition CO₂ call took about 2.8 minutes for values and 6.6 minutes for the Jacobian,
25 times the 4-condition rows below, and the tasks are per condition, so the time per
condition is what compares; after Task 7, 25 times its rows gives estimates of about
1.6 and 4.8 minutes).

The 4-condition CO₂ list is a departure from spec §10.1 for the parallel-efficiency target:
a call has 4 × 49 = 196 (condition, tile) tasks instead of 100 × 49 = 4900, so the 8 threads
have far fewer tasks to balance, and its conditions are 4 levels (0, 25, 50 and 75 km) rather
than the whole profile, a different mix of line widths and so of Fast-tier regions. Its
1-thread rows and derivative ratio compare per condition; its 8-thread rows do not stand for
the spec workload. Phase 1d measures the 100-condition CO₂ list at 8 threads (one values call
would have taken about 25 s after Task 6; an estimate from the Task 7 rows is about 15 s, so
the row is affordable there).

After Task 6 (value-only kernel, point-by-point evaluation):

| List | Values, 1 thread | Values + 3 derivatives, 1 thread | Values, 8 threads | Values + 3 derivatives, 8 threads |
|---|---|---|---|---|
| O₂, 100 conditions | 6.72 s | 15.12 s | 0.935 s | 2.27 s |
| CO₂, 4 conditions | 6.73 s | 15.92 s | 0.980 s | 2.59 s |

### Targets

The derivative target was restated by the maintainer on 2026-10-14 (the §10.2, derivatives
deviation in `docs/plans/2026-10-14-phase-1c-i-engine.md`): for phase 1c-i the derivative path
costs at most 1.5 × the values computed with the full kernel triplet, and both ratios are
reported; phase 1d keeps ≤ 1.5 × the value-only path as its goal.

- Derivative cost, `jacobian/1t ÷ values/1t`, target ≤ 1.5 × the full kernel's value path.
  Against the value-only values path: O₂ 2.25×, CO₂ 2.37× (the phase 1d goal; missed).
  Against the values path with the full kernel's K: O₂ 1.49× (met), CO₂ 1.51× (missed, by
  0.7%). The full-kernel values were measured by changing `profile::add_values` to
  `faddeeva::kernel(…).k` for one run of
  `cargo bench -p absrbrs --bench engine -- --quick 'o2/values/1t'` and then reverting it.
  Criterion treats that filter as a regular expression matched anywhere in the row name, so it
  also selected `co2/values/1t` (its "o2/values/1t" is a substring); the one run gave both
  rows: O₂ 10.14 s, CO₂ 10.54 s. Both ratios sit at the threshold within the noise: each
  denominator is a single `--quick` run, and between runs the 1-thread rows spread by about
  0.4% (the 8-thread rows by about 7%). CO₂ is still recorded as a miss. The value-only kernel
  stays: it makes the values path 1.51× (O₂) and 1.57× (CO₂) faster, and the ratio against it
  misses only because its denominator got smaller.
- Parallel efficiency, `1t ÷ (8 × 8t)`, target ≥ 80% (here and after Task 7 the percentages
  are computed from criterion's unrounded estimates, so they can differ in the last digit from
  the rounded times in the tables):
  - O₂ values 89.8% and CO₂ values 85.8% (met).
  - O₂ Jacobian: marginal. 83.4% from the table, 81.9% with the 8-thread rerun below (2.31 s)
    and 79.1% in the final `task6` baseline run (15.16 s at 1 thread, 2.397 s at 8 threads):
    79–83% over three runs, with the last run missing.
  - CO₂ Jacobian 76.7% (missed). The 8-thread rows, rerun alone after two minutes idle
    (`cargo bench -p absrbrs --bench engine -- '/8t'`), gave 0.953, 2.31, 1.019 and 2.60 s
    (O₂ values, O₂ Jacobian, CO₂ values, CO₂ Jacobian): the miss is reproducible (76.6% on the
    rerun; 77.5% in the final baseline run).

  Not investigated in Task 6. Candidates for the misses:
  - the reduced CO₂ workload above (196 tasks, not 4900, and a different condition mix);
  - the clock: the performance cores run at a lower clock with all eight busy than with one
    busy, which lowers every 8-thread efficiency independently of the engine;
  - scheduling on 8 performance and 4 efficiency cores: rayon's 8 threads are not pinned, and
    macOS may move one onto an efficiency core while background processes occupy a
    performance core, so the slowest thread sets the call's time;
  - the Jacobian tasks' memory traffic (each CO₂ tile computes the state and its Jacobian for
    about 7 × 10³ lines).

### Decisions

The value-only kernel: on the line windows of `benches/faddeeva.rs`
(`cargo bench -p absrbrs --bench faddeeva -- 'line/'`) the Fast tier takes 2.58 to 2.94 ns
per point against 4.39 to 4.82 ns for the full kernel (39.0 to 42.0% less on every window:
O₂ 39.0, 39.3 and 39.0%, CO₂ 41.1, 41.9 and 42.0% at the surface, 30 km and 65 km). The
Accurate tier's value-only form takes 5.2 to 6.6 ns against 75 to 91 ns (its derivative
evaluates a depth-16 or depth-20 continued fraction beyond |z| = 6). On the engine, O₂
values at 1 thread take 6.72 s against 10.14 s with the full kernel's K. Kept: every Fast
window is more than 10% faster. The 39–42% overstates the gain: the `fast_value` row writes one
output array, while the `fast` row writes three through `kernel_into`, so part of the
difference is stores, not arithmetic. The engine numbers (6.72 s against 10.14 s for O₂
values at 1 thread, 34% less) are the real gain.

Every region of the value-only kernel is bitwise equal to the full kernel's K (none relies on
the Fast-tier error bound alone): the Lorentzian, Humlíček region I, the depth-2 to 4 Laplace
continued fractions, Gauss + continued fraction, the order-3 Taylor series, Weideman 24, and
the Accurate tier (`absrbrs/tests/faddeeva_accuracy.rs`: the Arb grid with both signs of x,
both sides of every region edge, and 4096 random points).

Tile size (`cargo bench -p absrbrs --bench engine -- --quick 'values'`, `TILE` edited in
`absrbrs/src/engine/tile.rs`):

| `TILE` | O₂ values 1t | O₂ values 8t | CO₂ values 1t | CO₂ values 8t |
|---|---|---|---|---|
| 1024 | 6.75 s | 0.877 s | 6.76 s | 0.891 s |
| 2048 | 6.70 s | 0.886 s | 6.73 s | 0.896 s |
| 4096 | 6.68 s | 0.864 s | 6.75 s | 0.892 s |
| 8192 | 6.67 s | 0.864 s | 6.78 s | 0.940 s |

(2048 was run twice, before and after the others: 6.70/6.70 s, 0.886/0.881 s, 6.73/6.73 s,
0.896/0.893 s.) No candidate is 5% faster on both 1-thread rows (the largest gain is 0.5%), so
2048 is kept.

The `task6` criterion baseline was saved last from the committed state of Task 6, for Task 7.

## Task 7 (region ranges and the Weideman even/odd split)

Same machine, OS and workload as above, 2026-10-14. Each candidate was measured against the
baseline before it and kept only on the gain the plan requires.

- **Region ranges: kept.** The Fast tier's region boundaries of each line become grid-index
  ranges (`profile::fast_ranges`, with the kernel's own `fast::region` on the reflected x),
  and each range runs one loop with that region's formula (`fast::values_in_region`,
  `fast::triplets_in_region`); the Accurate tier stays point by point. Each region loop calls
  the same per-point value and triplet functions as the point-by-point kernel (`gauss_cf_value`,
  `lorentzian_k`, `humlicek_1_k`, `laplace_cf_value`, `taylor::w`, `weideman::w` and their full
  forms); what it re-spells is the dispatch of `fast::k` and `fast::w_and_derivative` (the
  reflection to |x|, `a.hypot(y)` for the Lorentzian, and the sign of K_x for x < 0). The
  profile proptests (512 cases each) check the ranged values and derivatives against
  point-by-point evaluation bitwise, and the engine's naive-sum and determinism tests pass.
  `cargo bench -p absrbrs --bench engine -- --baseline task6` (one run; a single-threaded
  process of another project ran during the first 1.5 minutes, the O₂ 1-thread rows):

  | Row | Task 6 → Task 7 A | Change |
  |---|---|---|
  | `o2/values/1t` | 6.724 s → 2.207 s | −67.2% |
  | `o2/jacobian/1t` | 15.16 s → 8.408 s | −44.6% |
  | `o2/values/8t` | 0.973 s → 0.308 s | −68.3% |
  | `o2/jacobian/8t` | 2.397 s → 1.126 s | −53.3% |
  | `co2/values/1t` | 6.752 s → 3.869 s | −42.8% |
  | `co2/jacobian/1t` | 15.99 s → 11.53 s | −27.9% |
  | `co2/values/8t` | 0.996 s → 0.525 s | −47.2% |
  | `co2/jacobian/8t` | 2.580 s → 1.733 s | −32.6% |

  (The times are criterion's estimates. The before column is the `task6` baseline run, not
  the Task 6 table. The "Change" column is criterion's own change line against the baseline,
  not computed from the two times shown.) Both 1-thread
  value rows gain far more than 5% and no row is slower. The likely cause (not profiled): each
  range runs one formula without per-point classification and its `hypot`, so the loops over
  the far wings (depth 1 and depth 0) are straight-line code.
- **Weideman even/odd split: kept.** p(Z) = E(Z²) + Z·O(Z²), each half by Horner's rule in
  Z² (two independent chains of 11 steps instead of one of 23); the value-only `weideman::w`
  uses the same E and O arithmetic, so it stays bitwise equal to the full kernel's K.
  `cargo bench -p absrbrs --bench faddeeva -- --baseline task7a 'point/fast/weideman|line/fast'`,
  against `task7a` saved on an idle machine after the region ranges were committed
  (`point/fast/weideman` 44.81 ns):
  - `point/fast/weideman`: −7.5% in the first run and −10.0% in a rerun of that row alone,
    both with bimodal samples (the rerun's std dev 2.6 ns, against 0.7 ns in `task7a`). As the
    rerun sat on the threshold, the row was measured interleaved, three times each, without
    and with the split (`--measurement-time 10`, slopes): 46.21, 46.11, 46.74 ns against
    37.47, 39.37, 39.36 ns, means 46.35 against 38.73 ns: **−16.4%** (pairs −18.9%, −14.6%,
    −15.8%), every sample's std dev under 1 ns.
  - `line/fast*` (12 rows): +0.3% to +2.9% in the first run, none above 3%. A second run
    gave +0.4% to +2.0%, except `line/fast_value/o2_30km` at +7.2% with a wide interval
    (4.2% to 11.0%); rerun once, as the rule says, it gave +2.2%. The Weideman region holds
    under 0.5% of these windows' points, so the split cannot account for a few percent on
    them; the unchanged `line/jpole*` rows of the same run moved by −11.7% to +4.4%.
  - The engine (1 thread, the runs below against the region-ranges run above): O₂ values
    2.207 → 2.228 s, CO₂ values 3.869 → 3.878 s, O₂ Jacobian 8.408 → 8.397 s, CO₂ Jacobian
    11.53 → 11.57 s, all within 1%: the engine workloads rarely reach the Weideman region.
  - Accuracy against Arb (`cargo test -p absrbrs --release --test faddeeva_accuracy --test
    faddeeva_fast_vs_accurate -- --nocapture`): Fast value 4.75e-7 at (15, 0.0316) and
    derivative 1.79e-6 at (5.6e-7, 0.01), against 1e-6 and 1e-5. Both maxima lie outside
    the Weideman region, and they are bitwise the same without the split; the Weideman points
    of the grid stay below them. The Accurate tier's code (`faddeeva/accurate/`, `faddeeva/cf.rs`)
    is untouched: value 1.8e-14, derivative 6.7e-13, as before. The validation suite
    (`uv run --locked --directory validation python -m pytest -q`) passes: 293 tests.
  - The decision for B rests on the interleaved re-measurement above, not on the decision
    procedure's own rerun clause (which covers the `line/fast*` rows). On the first run and
    its rerun alone, `point/fast/weideman` had −7.5% and −10.0%, below and at the 10%
    threshold.
  - The Arb Faddeeva grid (`reference/data/faddeeva.jsonl`) undersamples the Weideman region
    just above y = 0.01. The review's dense sampling against the Accurate tier found a Fast
    value maximum of 2.4e-7 there, against 7.0e-8 on the grid's Weideman points. Both are
    within the 1e-6 bound. Phase 1d should add grid points there.
  - Refactor after review: one `#[inline]` `weideman::halves` returns (E, O, E′, O′), and `w`
    ignores E′ and O′, so the E/O loop exists once. It is bitwise identical to the split as
    first committed (2 × 10⁶ random points, a temporary test, as well as the bitwise
    value-only tests). `--quick`, three interleaved runs each:
    - `point/fast/weideman`: 36.80 → 36.76 ns (−0.1%);
    - `point/fast_value/weideman`: 15.97 → 16.05 ns (+0.5%). This row is not in the bench;
      it was added temporarily for the comparison.

After Task 7 (`cargo bench -p absrbrs --bench engine`, run twice on 2026-10-15; each cell the
lower of the two runs, criterion's estimate):

| List | Values, 1 thread | Values + 3 derivatives, 1 thread | Values, 8 threads | Values + 3 derivatives, 8 threads |
|---|---|---|---|---|
| O₂, 100 conditions | 2.228 s | 8.397 s | 0.305 s | 1.175 s |
| CO₂, 4 conditions | 3.878 s | 11.57 s | 0.591 s | 1.725 s |

Load during these runs: processes of another project ran throughout. In both full runs two
single-threaded jobs were busy, which slowed the 8-thread rows (O₂ values 0.348 s in both);
the 1-thread rows agree with the region-ranges run to within 1%. The 8-thread cells above are
therefore from two later runs of the 8-thread rows alone (`cargo bench -p absrbrs --bench
engine -- '/8t'`) with one such single-threaded job still running (it did not finish within
an hour): 0.305 and 0.326 s, 1.175 and 1.229 s, 0.591 and 0.603 s, 1.725 and 1.761 s. The
region-ranges run, with no other load after its first 1.5 minutes, gave 0.308, 1.126, 0.525
and 1.733 s.

### Targets after Task 7

- **Derivative cost (phase 1c-i target, ≤ 1.5 × the values computed with the full kernel
  triplet): met.** O₂ 1.27×, CO₂ 1.48× (the CO₂ margin is only about 1%). Against the
  value-only values path (the phase 1d goal, ≤ 1.5×): O₂ 3.77×, CO₂ 2.97× (2.25× and 2.37×
  after Task 6), missed. All six rows below come from one session on an idle machine
  (2026-10-15, `--quick`, 1 thread). They are 3 to 4% faster than the table above, whose
  runs shared the machine:

  | Row | O₂ | CO₂ |
  |---|---|---|
  | Values, value-only kernel (`values/1t`) | 2.146 s | 3.760 s |
  | Values with the full kernel triplet (the denominator) | 6.386 s | 7.516 s |
  | Values + 3 derivatives (`jacobian/1t`) | 8.082 s | 11.15 s |

  **How the denominator is measured.** In `profile::add_values`, the loop
  `fast::values_in_region(region, y, xs, |i, k| out[i] += p.amplitude * k)` is temporarily
  replaced by
  `fast::triplets_in_region(region, y, xs, |i, _, k| out[i] += p.amplitude * std::hint::black_box(k).k)`.
  Then `cargo bench -p absrbrs --bench engine -- --quick 'o2/values/1t'` is run once (the
  filter is a regular expression matched anywhere, so it also selects `co2/values/1t`), and
  the edit is reverted. The `black_box` is essential. Without it, only `k.k` is read: LLVM
  inlines `triplets_in_region` and the region formulas, finds K_x and K_y unused, and deletes
  the computation of w′. What gets measured is then close to the value-only kernel.
  - A first Task 7 measurement made exactly that mistake. It gave 2.791 s and 4.091 s, and
    from those the target was wrongly recorded as missed (3.01× and 2.83×). Code review
    caught it.
  - The review also measured the denominator a second way, folding the whole triplet into
    `out` instead of using `black_box`. That gave 1.28× (O₂) and 1.38× (CO₂), against 1.26×
    and 1.47× with `black_box` in the review's own session.
  - Phase 1d must keep every output of the kernel alive in such a measurement.

  Task 6's 1.49× and 1.51× stand as recorded. Their denominator was `faddeeva::kernel(..).k`,
  point by point, before the region ranges, so it measured something slightly different. It
  was not the value-only cost: 10.14 s against 6.72 s for O₂.

  **Where the Jacobian's time goes** (O₂, 1 thread; from the review's probe,
  `examples/jac_probe.rs`, scratch only):
  - w′: about 45%, about 1.65 ns per point;
  - the accumulation into the 3 Jacobian rows: about 22%, about 0.8 ns per point;
  - the value kernel and the line state: about 33%, about 0.97 ns per point for the values.

  The region ranges gained less on the derivative path (−45% for O₂) than on the values
  (−67%) because the derivative path still evaluates w′ at every point.
- **Parallel efficiency ≥ 80% at 8 threads, `1t ÷ (8 × 8t)`: met, with one background job
  present.** O₂ values 91.4%, O₂ Jacobian 89.3%, CO₂ values 82.0%, CO₂ Jacobian 83.8% (the
  table above). With the 8-thread rows of the region-ranges run instead (no other load): O₂
  values 90.4%, O₂ Jacobian 93.2%, CO₂ values 92.3%, CO₂ Jacobian 83.4%. The 8-thread rows
  vary by about 7% from run to run on this machine; re-measure on an idle desktop or CI
  runner in phase 1d.


## Task 8 (the Python engine API)

- **The xarray extra's audit** (usask-foundation:dependency-audit, from the Task 8 commit,
  5510409): xarray 2026.9.0, an optional extra under Apache-2.0, actively maintained
  (pydata/xarray, monthly releases). Its transitive dependencies are:
  - pandas 3.0.6 (BSD-3-Clause);
  - python-dateutil 2.9.0.post0 (Apache-2.0 or BSD);
  - packaging 26.3;
  - six 1.17.0 (MIT);
  - tzdata 2026.5, on Windows and Emscripten only. pandas 3 no longer needs pytz.

  osv.dev lists no advisory for any of the locked versions (`{}` for each). All the licences
  are compatible with MIT for an optional, user-installed extra that absrbrs does not
  redistribute. The extra is needed for the `to_xarray()` of spec §7 and design §7. It is
  imported lazily, by `CrossSection.to_xarray` only, so the core package keeps numpy as its
  only dependency. Added to the dev group and to CI's wheel tests (`[test,xarray]`).
  Approved.
- **The xarray extra's audit, on CI.** The audit in the Task 8 commit covers the versions in
  `uv.lock` (xarray 2026.9.0, pandas 3.0.6, python-dateutil 2.9.0.post0, packaging 26.3, six
  1.17.0, tzdata 2026.5 on Windows and Emscripten only; no pytz, which pandas 3 dropped).
  CI's wheel tests install `[test,xarray]` unlocked, so the job on Python 3.11 with numpy
  1.26 may resolve pandas 2.x, which also pulls in pytz (MIT; pandas 2.x is BSD-3-Clause).
  Both licences are compatible for an optional, user-installed extra; recheck osv.dev for
  that resolution if the oldest-numpy job is kept past phase 1.
- **`uv.lock` churn.** Relocking for Task 8 also rewrote one marker unrelated to xarray:
  `pexpect -> ptyprocess` gained `sys_platform != 'emscripten' and sys_platform != 'win32'`
  (written by `uv lock` with uv 0.6.8; the cause was not investigated). pexpect itself is
  locked with that same marker, so this does not change what is installed on any platform.
- **Peak memory of unsorted grids.** `LineByLine.cross_section` sorts an unsorted grid into
  a copy and puts each output back in the caller's order in a new array, so the call holds
  the outputs twice at its peak (documented in the docstring). If that matters, the binding
  could take the permutation and write each row in the caller's order itself, or the
  reordering could be done in place row by row; not done in Task 8.

## Later phases

### Phase 1c-ii

- Line-parameter derivatives and the adjoint reuse `profile::Coefficients` and the
  region ranges; `line_shape_line_jacobian` should reuse `line_shape`'s intensity factor (the
  other half of the phase 1b follow-up; see "Decisions", per-line constants).
- The adjoint's per-tile partial sums must be combined in tile order (spec §7.3).
- **One implementation per formula.** The value-only forms
  (`laplace_cf_value`, `gauss_cf_value`, `fast::k` with `lorentzian_k` and `humlicek_1_k`,
  `taylor::w`, `weideman::w`) duplicate the value arithmetic of the full forms in
  `faddeeva/cf.rs`, `fast/mod.rs`, `fast/taylor.rs` and `fast/weideman.rs`; the bitwise tests
  catch drift but nothing prevents it. Refactor each pair into one const-generic
  implementation (e.g. `<const DERIVATIVE: bool>`) whose value path is the same code in both
  instantiations, so the bitwise equality holds by construction. Not done in Task 6 because
  Task 7 replaced these files by exact text. (`weideman::halves` already shares the E/O loop
  between the two Weideman forms.)
- Optional style: the engine's error messages print f64 values with `{}`, which is long for
  extreme values (a pressure of −1e-300 Pa is printed with all its 300 decimal zeros); a
  shorter format could be chosen when the messages are next touched.

### Phase 1d

- The sasktran2 speed comparison on real bands; the derivative-cost and parallel-efficiency
  targets re-measured on an idle desktop or CI machine (see "Targets after Task 7"), and the
  100-condition CO₂ list at 8 threads (see "Benchmarks"). The goal for the derivative path
  is ≤ 1.5 × the fast value-only path (sasktran2's ratio for context; nightly SIMD if
  needed). Any such measurement must keep every output of the kernel alive (`black_box`).
- **The derivative path** (the review's recommendations, from the breakdown under
  "Targets after Task 7": w′ is about 45% of the Jacobian's time):
  - per-region laned kernels for Humlíček region I and the Lorentzian (the far-wing regions).
    A micro-kernel gave −23% on its own; expect about −15 to −20% on the O₂ Jacobian;
  - a blocked structure-of-arrays layout for the triplets and rows: about −9% on CO₂;
  - explicit lane code or `std::simd` for vectorisation, since LLVM vectorised neither the
    value loop nor the triplet loop;
  - small items:
    - hoist the reflection sign per range (the sign of x is fixed on each side of the
      centre): −1 to 2%;
    - one fdiv instead of two in the Humlíček-1 derivative. This changes the K_x and K_y
      bits, so the bitwise tests must be updated with it.
  - Tried without gain (in the plan's scratch replay of Task 7, on the derivative path):
    - pre-sliced Jacobian rows (reslicing the rows per range): 0%;
    - stack blocks of triplets before the accumulation: +10%, i.e. slower.
- The Accurate tier's cost (spec §10.2, now phase 1d).
- The Accurate kernel's derivative for 3 < |z| < 6 uses the cancelling identity
  w′ = −2zw + 2i/√π (spec §6.1 says not to); K_y loses digits there (2.4e-13 relative at
  x ≈ −3.0, y ≈ 4.49). Replace it, for example with the continued fraction or the Weideman
  form, or a compensated identity, together with the Accurate-cost work. Then tighten the
  cross-section derivative check to a strict two-part bound,
  1e-12 · max(|ref|, floor) + 64u · Σ|terms|. Check the fix also at the review sweep's
  worst point, 9.2e-13 at 220 K, 500 Pa, ν = 1000.00572 (line 0), which is not in the
  reference data.
- Add points to the Arb Faddeeva grid in the Weideman region just above y = 0.01, which it
  undersamples (see "Task 7").
- The wheel's notices for statically linked crates, now including rayon, rayon-core and the
  crossbeam crates: the `cargo-about` item under "Before the first release" in
  `docs/plans/phase-1a-followups.md`.
- From Task 8: the peak memory of unsorted grids in Python, and a recheck of osv.dev for
  pandas 2.x and pytz if the oldest-numpy CI job is kept past phase 1 (see "Task 8").
