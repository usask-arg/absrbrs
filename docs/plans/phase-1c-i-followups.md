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
  value rows gain far more than 5% and no row is slower. Without per-point classification
  (and its `hypot`), the depth-1 loop, which holds most of the O₂ points, runs one formula.

## Later phases

- **Phase 1d or 1c-ii: one implementation per formula.** The value-only forms
  (`laplace_cf_value`, `gauss_cf_value`, `fast::k` with `lorentzian_k` and `humlicek_1_k`,
  `taylor::w`, `weideman::w`) duplicate the value arithmetic of the full forms in
  `faddeeva/cf.rs`, `fast/mod.rs`, `fast/taylor.rs` and `fast/weideman.rs`; the bitwise tests
  catch drift but nothing prevents it. Refactor each pair into one const-generic
  implementation (e.g. `<const DERIVATIVE: bool>`) whose value path is the same code in both
  instantiations, so the bitwise equality holds by construction. Not done in Task 6 because
  Task 7 replaces these files by exact text.
