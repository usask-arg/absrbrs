# Phase 1c-i follow-ups and decisions

Phase 1c-i (the profile layer and the engine, for values and the state Jacobian) follows
`docs/specs/2026-10-14-phase-1c-i-engine-design.md`. This file records what was decided and
measured while implementing it.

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
6 170–6 400 cm⁻¹ with every 25th of those conditions (4 conditions: one serial
100-condition CO₂ call takes about 2.8 minutes for values and 6.6 minutes for the Jacobian,
25 times the 4-condition rows below, and the tasks are per condition, so the time per
condition is what compares).

The 4-condition CO₂ list is a departure from spec §10.1 for the parallel-efficiency target:
a call has 4 × 49 = 196 (condition, tile) tasks instead of 100 × 49 = 4900, so the 8 threads
have far fewer tasks to balance, and its conditions are 4 levels (0, 25, 50 and 75 km) rather
than the whole profile, a different mix of line widths and so of Fast-tier regions. Its
1-thread rows and derivative ratio compare per condition; its 8-thread rows do not stand for
the spec workload. Phase 1d measures the 100-condition CO₂ list at 8 threads (one values call
should take about 25 s, so the row is affordable there).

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
- Parallel efficiency, `1t ÷ (8 × 8t)`, target ≥ 80%:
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

  (Medians; the before column is the `task6` baseline run, not the Task 6 table.) Both 1-thread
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

- **Phase 1d: the derivative path** (the review's recommendations, from the breakdown under
  "Targets after Task 7"):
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

- **Phase 1d or 1c-ii: one implementation per formula.** The value-only forms
  (`laplace_cf_value`, `gauss_cf_value`, `fast::k` with `lorentzian_k` and `humlicek_1_k`,
  `taylor::w`, `weideman::w`) duplicate the value arithmetic of the full forms in
  `faddeeva/cf.rs`, `fast/mod.rs`, `fast/taylor.rs` and `fast/weideman.rs`; the bitwise tests
  catch drift but nothing prevents it. Refactor each pair into one const-generic
  implementation (e.g. `<const DERIVATIVE: bool>`) whose value path is the same code in both
  instantiations, so the bitwise equality holds by construction. Not done in Task 6 because
  Task 7 replaces these files by exact text.
