# Phase 1d follow-ups and decisions

Phase 1d, part 1 (a faster Fast tier) follows
`docs/specs/2026-11-02-phase-1d-fast-wings-design.md`. This file records what was decided and
measured while implementing it, and what moves to part 2. Part 2 (a faster Fast-tier core)
follows `docs/specs/2026-11-12-phase-1d-part2-design.md` and the plan
`docs/plans/2026-12-17-phase-1d-part2-fast-core.md`; its records are in "Part 2" below. Part 3 (a new
Accurate tier) follows `docs/specs/2026-12-22-phase-1d-part3-accurate-design.md`; its records are in
"Part 3" at the end.

## Benchmarks (`cargo bench -p absrbrs --bench engine`)

Measured on an Apple M4 Pro (8 performance and 4 efficiency cores), macOS 26.7.2, 2026-11-02,
release profile (fat LTO, one codegen unit), Fast tier, W = 25 cm⁻¹, with the workload of
phase 1c-i (`docs/plans/phase-1c-i-followups.md`, "Benchmarks"): O₂ 10³ lines and 100
conditions, CO₂ 3 × 10⁴ lines and 4 conditions, 10⁵ points. Before is `f6361dc` (the design
commit, the code of phase 1c-ii); after is this phase. Criterion's full estimates (the bench's
10 samples, flat sampling, 10 s measurement), from
`cargo bench -p absrbrs --bench engine -- --noplot '^engine/(o2|co2)/(values|jacobian|vjp)/(1|8)t$'`
in each tree. The two were run alternately, twice each (before, after, before, after, 13:50 to
14:18), and each cell is the lower of its two point estimates. **Measured under load:** the
1-minute load average was 3.8 to 6.9 throughout (other sessions' jobs on the shared machine).
The two runs of each cell agree to within 1 % (CO₂ `values/8t` before: 1.9 %).

| Row | O₂, before | O₂, after | O₂, ratio | CO₂, before | CO₂, after | CO₂, ratio |
|---|---|---|---|---|---|---|
| `values/1t` | 2.162 s | 0.946 s | 2.28× | 3.794 s | 0.797 s | 4.76× |
| `jacobian/1t` (values + 3 state derivatives) | 8.182 s | 3.313 s | 2.47× | 11.35 s | 2.857 s | 3.97× |
| `vjp/1t` (the adjoint) | 7.374 s | 3.054 s | 2.41× | 9.217 s | 2.781 s | 3.31× |
| `values/8t` | 0.282 s | 0.131 s | 2.14× | 0.520 s | 0.118 s | 4.40× |
| `jacobian/8t` | 1.106 s | 0.524 s | 2.11× | 1.615 s | 0.478 s | 3.38× |
| `vjp/8t` | 0.998 s | 0.446 s | 2.24× | 1.270 s | 0.404 s | 3.15× |

- **Against the design's expectation** (§4: about 2.2–2.5× for O₂ and 4.5× for CO₂,
  single-threaded): O₂ values 2.28×, CO₂ values 4.76×. The before figures match phase 1c-ii's
  (2.194 s and 3.847 s) to within 1.5 %.
- **The derivative-cost target** (spec §10.2: values and three state derivatives within 1.5×
  the values) is not met: the Jacobian costs 3.5× the values on O₂ and 3.6× on CO₂ (3.8× and
  3.0× before; the CO₂ ratio grew because the values path gained more than the Jacobian). The
  adjoint costs 3.2× (O₂) and 3.5× (CO₂) the values. Part 2 works on the near-centre core,
  where the derivative paths spend more of their time.
- **Parallel efficiency**, `1t ÷ (8 × 8t)`: O₂ values 90 % (96 % before), Jacobian 79 %
  (92 %), adjoint 86 % (92 %); CO₂ values 84 % (91 %), Jacobian 75 % (88 %), adjoint 86 %
  (91 %). The two Jacobian rows are **below the spec's 80 %** in this measurement; the others
  are above it. The 8-thread rows are the ones the load affects most (a 12-core machine at a
  load of 4 to 7): an extra interleaved run of the 8-thread rows only (14:18 to 14:24, load
  4.8 rising to 11.8) gave the same or slower times, and planning, at a load of 2.6 to 4.5,
  measured 90 % and 86 % for the two Jacobian rows. So the shortfall is not shown to be the
  code's, but it is not shown to be the load's either: re-measure the 8-thread rows on an idle
  machine before claiming the target (follow-up for part 2). Two candidate causes, neither
  measured: with `TILE` = 8192 the CO₂ workload has 52 tasks (4 conditions × 13 tiles) for 8
  threads, against 196 before; and the Jacobian writes four rows per point (σ and three
  derivatives, 320 MB per O₂ call), so with the cheaper kernel it is closer to the memory
  bandwidth.
- **By task**, from interleaved `--quick` runs of the single-threaded rows during planning
  (best of two or three): before the other jobs started (load about 1.5), Task 3's fused
  forward loops on top of Task 2's kernel took O₂ values from 2.16 s to 1.10 s and CO₂ values
  from 3.77 s to 0.96 s, and Task 4 the adjoint from 7.41 s to 3.96 s (O₂) and 9.14 s to
  3.67 s (CO₂, load about 7). Task 5 (x and `TILE`) was measured under a load of 30 to 40 only:
  O₂ values 1.63 s → 1.47 s and CO₂ values 1.43 s → 1.23 s in one interleaved session.

## The comparison with sasktran2 (`benchmarks/sasktran2_speed.py`)

The script's workloads with every O₂ and CO₂ line of sasktran2's own HAPI tables (29 793 and
545 084 lines; those within 25 cm⁻¹ of the bands are used): 2 × 10⁴ grid points, 51 levels,
the codes alternating in fresh processes. sasktran2 2026.10.0 (the pixi environment of a
checkout at `70d6bb8a`), its J-pole kernel and HAPI 1.3's `partitionSum` (TIPS-2025); absrbrs
with its Fast tier and TIPS-2021. Two passes of each tree, alternating: after 14:24 to 14:25
(load 4.6 to 9.4) and 14:27 to 14:28 (load 2.0 to 2.9); before (`f6361dc`, absrbrs only:
sasktran2 does not import in that tree's environment, so the script skipped it) 14:25 to 14:27
(load 2.2 to 4.6) and 14:28 to 14:30 (load 2.0 to 3.1). Each cell is the best over the two
passes (2 × 2 measurements of 2 calls each); the two passes of each cell agree to within 2 %.

```bash
uv run --locked python benchmarks/sasktran2_speed.py --hitran "$HOME/Library/Application Support/sasktran2/database/hitran_lines" \
    --sasktran2-python ~/dev/sasktran2/.pixi/envs/default/bin/python --points 20000 --levels 51 --repeats 2 --calls 2
uv run --locked --directory target/bench-before python "$PWD/benchmarks/sasktran2_speed.py" \
    --hitran "$HOME/Library/Application Support/sasktran2/database/hitran_lines" --points 20000 --levels 51 --repeats 2 --calls 2
```

| Band, threads | absrbrs before | absrbrs after | sasktran2 | after ÷ sasktran2 | absrbrs `values_tp` after (before) |
|---|---|---|---|---|---|
| O₂, 1 | 0.102 s | 0.0468 s | 0.0396 s | 1.18 | 0.130 s (0.334 s) |
| O₂, 8 | 0.0136 s | 0.00634 s | 0.00970 s | 0.65 | 0.0175 s (0.0437 s) |
| CO₂, 1 | 3.98 s | 0.949 s | 0.693 s | 1.37 | 2.56 s (10.2 s) |
| CO₂, 8 | 0.516 s | 0.125 s | 0.125 s | 1.00 | 0.342 s (1.33 s) |

- Before this phase absrbrs was 2.6× (O₂) and 5.7× (CO₂) slower than sasktran2
  single-threaded, close to the investigation's 1.9–5.6× (design §1, on its own grid). After
  it, absrbrs matches sasktran2 at 8 threads on CO₂ and is 1.5× faster on O₂, and is still
  1.18× (O₂) and 1.37× (CO₂) behind on one thread: spec §10.2's parity target is met at
  8 threads, not on one.
- The two codes' sums of σ agree to 6 × 10⁻⁶ (O₂) and 6 × 10⁻⁸ (CO₂) relative; their kernels
  and partition functions differ. absrbrs's sums before and after agree to 3 × 10⁻¹⁰.
- `values_tp` is values with ∂σ/∂T and ∂σ/∂p (absrbrs only: the sasktran2 side of the script
  measures values). This grid is a fifth of the spec §10.1 workload's 10⁵ points; the script's
  defaults (`--points 100000`) give that workload.
- **A sasktran2 issue seen while setting up the comparison** (not reported upstream from
  here; it affects only lines whose core crosses the top of the grid, so the sums above barely
  feel it). `Grid1DView::lower_bound` (`rust/sasktran2-rs/src/interpolation/grid1d.rs:87` at
  `70d6bb8a`) returns n − 1, not n, for a point past the end of a uniform grid. The line
  absorber (`optical/types/line_absorber.rs`) evaluates the J-pole kernel on `[left..right)`
  and the Lorentzian elsewhere, so when `line_center + split_x` lies past the grid top the last
  grid point gets the Lorentzian although it is inside the line core, possibly at the line
  centre. Relatedly, the uniform branch returns the floor (the last point at or below the
  value) where the non-uniform branch's binary search returns the first point at or above it,
  so on a uniform grid the point just inside each core's right edge also gets the Lorentzian.
  Any comparison of absrbrs's values with sasktran2's at the grid's top edge should allow for
  it.

## Spec changes

These amend `docs/specs/2026-10-14-absrbrs-design.md` (and the decided composite of
`docs/plans/phase-0-followups.md`):

- **§6.3, the Fast composite.** The |z| bands are depth n for R[n] ≤ |z| < R[n − 1] with
  R = 1750, 50, 15, 9, 6.5, 5.75: depth 4 now from 6.5 (was 8), and a depth-5 band for
  5.75 ≤ |z| < 6.5, both formerly Weideman's. The bands are tested as x·x + y·y ≥ R², after
  the near-axis strip; depth 0 goes through `hypot` only for |z| ≥ 10⁵⁰. The depths 0 to 5 are
  evaluated as rational functions of x² (`tools/fast_rational.py`). Where the platform has a
  fused multiply-add instruction the Fast tier uses it, so its last bits differ between
  platforms; it is deterministic on each, and its bounds hold on all.
- **§6.4, profile accumulation.** On the Fast tier's rational regions, σ[i] gets
  fma(A C y·A(X), 1/B(X), σ[i]) instead of σ[i] + A·K, and each derivative a multiply-add
  chain on the form's parts with the coefficients folded into its factors (a C y, b 2C y,
  c 2C y, d C), the accumulator fused for the state rows and added after the chain for the line
  parameters; the adjoint's G sums take the factors out of each rational range (summed with
  plain additions: a reduction accumulated with fma does not vectorise). The values are
  those of A·K and a K + (b + c x) K_x + d K_y to the last bits, within the kernel's bounds.
- **§6.4, x on the Fast tier** is fma(ν − ν₀, 1/σ_D, −Δ/σ_D); the Accurate tier keeps
  ((ν − ν₀) − Δ)/σ_D.

## Decisions

1. **The accumulator inside the chain** for σ and the state rows, after it for the line
   parameters (Task 3). Fused: O₂ values 1.39 s → 1.10 s, O₂ Jacobian 3.74 s → 3.47 s, CO₂
   values 1.16 s → 0.96 s, CO₂ Jacobian 3.38 s → 3.02 s (planning, interleaved, `--quick`,
   load 1.2 to 1.8). The line block keeps "an offset over lines is bitwise the sum of its single
   lines' terms"; σ and the state rows keep every bitwise equality between the paths. The
   bitwise reference tests that used A × `kernel_value` or `Coefficients::term` with the kernel
   triplet use the profile layer's one-point functions instead (`add_value`, `add_derivative`,
   `derivative_term`). The adjoint's range sums are the exception (Task 4 review): a reduction
   accumulated with fused multiply-adds does not vectorise (on aarch64 the rational loop's
   divisions ran one at a time, and the adjoint was 13 to 15 % slower than before Task 4), so
   the adjoint accumulates each range's sums with plain `+=` and multiplies the factors in
   once per range (18 to 24 % faster than the fused accumulation, interleaved, load 5 to 6).
   The lesson for later loops: fuse into a per-point output, never into a loop-carried
   reduction.
2. **The equalities between the paths hold by construction.** Every path adds σ's term with
   `LineProfile::add_value_at` in the rational regions (the values path's loop calls it since
   Task 5, `e005ef5`, instead of repeating its formula, a Task 3 review item; its fat-LTO
   assembly is unchanged up to scheduling, and it still vectorises) and with
   `LineProfile::add_k` (acc + A·K) elsewhere (Task 5 review, `af0e526`): the values path's σ
   equals the Jacobian's σ because both call the same functions, not only because a test
   checks it. The state rows use `Coefficients::add_term_at`, the line parameters
   `Coefficients::term_at`, in every path.
3. **The Accurate tier keeps its x** (Task 5), so that it is bitwise unchanged on every
   platform: its kernel, its x and all its engine paths. Checked by a temporary fingerprint
   (the Accurate kernel, the Fast kernel outside the rational bands, and every Accurate engine
   output) at the end of each of Tasks 2 to 5, never committed.
4. **No analytic region boundaries** (design §2.4 listed them, "about 9 % of CO₂", from the
   investigation at `TILE` = 2048). In planning, after the r² classification (Task 2) and with
   `TILE` = 8192 (Task 5), everything outside the profile loops (line selection, line state
   and region ranges together) took about 0.13 s of the 1.3–1.6 s O₂ and CO₂ values rows; an
   analytic version (the exact |x| of each region change for the line's y, placed on the grid
   by binary search on x, with a one-range fast path) did not reduce it, and measured 2 to 9 %
   slower in the full rows (interleaved, best of three, under a load of 30 to 40); a variant
   with the fast path alone measured the same as the binary search. The ranges keep the binary
   search with the kernel's own (now cheap) classification. Revisit in part 2 if the
   per-(line, tile) overhead grows in relative terms once the near-centre core is cheaper.
5. **Validation edges.** The validation suite's `X_EDGES` and the edge lists of the Rust tests
   drop 8 (no longer an edge) and gain 5.75, 6.5 and, where |z| is scanned, 10⁵⁰.
6. **The generator in CI.** `uv run --locked tools/fast_rational.py --check` runs in the lint
   job: it downloads the pinned sympy, and `--locked` fails if the script's lock
   (`tools/fast_rational.py.lock`, from `uv lock --script tools/fast_rational.py`) no longer
   matches its header, so the run uses the locked versions and hashes. The unit tests check
   the forms against the complex continued fraction and Arb on every platform. Dependency audit (Task 1, 2026-11-02): sympy 1.14.0
   (BSD-3-Clause, Python ≥ 3.9, needs mpmath < 1.4) and mpmath 1.3.0 (BSD-3-Clause); osv.dev:
   no advisory for either; generation time only, nothing shipped. Their `THIRD_PARTY.md` row
   (development tool only, not distributed) is **pending a maintainer's confirmation**.
7. **The sasktran2 comparison** is `benchmarks/sasktran2_speed.py` (spec §8.5), values only on
   the sasktran2 side. sasktran2 is an optional runtime comparison in `THIRD_PARTY.md`; that
   row is **pending a maintainer's confirmation**.
8. **The fused multiply-add gate** is `cfg(any(target_arch = "aarch64", target_feature =
   "fma"))`. It is conservative: other targets with a hardware fused multiply-add (s390x,
   riscv64 with its D extension) take the separate multiplication and addition, which is
   correct and deterministic there, only slower. Widening the gate would change those
   targets' Fast-tier bits, which nothing may assume anyway.
9. **Dead code removed and the crate's first `debug_assert`.** Once the forward loops and the
   adjoint used the rational parts, `fast::values_in_region` and `fast::triplets_in_region`
   were only called outside the regions Cf0 to Cf5: their rational arms, and `Rational::k`,
   were removed (Task 4, `97f0bad`), and both now `debug_assert!` that precondition (Task 4
   review, `e9b744f`). These are the first `debug_assert`s in the crate; the test profile keeps
   debug assertions on (`Cargo.toml`), and release builds do not check them (a wrong region
   there would be a bug in the profile layer, not an input error).
10. **Extreme adjoint weights.** In the adjoint's rational ranges a cotangent g above about
    10²⁹⁸ can overflow gᵢ·A(X) to ∞ before the division by B. This is allowed (extreme valid
    input may give ∞ or NaN, never a panic) and is not guarded.
11. **The prototype's cargo features** (`v3`, `bigtile`, `proto`, `occupancy`) are not in the
    crate: the fused loops and the larger `TILE` are the behaviour, and the per-region probes
    that needed `proto` are not kept (the engine rows and the comparison cover the design's
    claims).

## Measured

Kernel against Arb (`tests/faddeeva_accuracy.rs`, the committed grid; the validation suite,
348 050 points computed at run time, `docs/validation/data/faddeeva-accuracy.json`):

| Tier | Value error (at x, y) | Derivative error (at x, y) | Target |
|---|---|---|---|
| Fast, committed grid | 4.75 × 10⁻⁷ (15, 0.0316) | 1.79 × 10⁻⁶ (5.6 × 10⁻⁷, 0.01; Taylor) | 10⁻⁶, 10⁻⁵ |
| Fast, validation suite | 4.9 × 10⁻⁷ (1750, 3.2 × 10⁻⁴) | 1.8 × 10⁻⁶ (2.1 × 10⁻⁶, 0.01; Taylor) | 10⁻⁶, 10⁻⁵ |
| Accurate (unchanged), committed grid | 1.8 × 10⁻¹⁴ (9, 10⁻¹³) | 6.7 × 10⁻¹³ (5.62, 10⁻⁴) | 2 × 10⁻¹³, 2 × 10⁻¹² |
| Accurate (unchanged), validation suite | 9.6 × 10⁻¹⁴ (6.03, 0.1) | 8.8 × 10⁻¹³ (5.86, 5.8 × 10⁻⁴) | 2 × 10⁻¹³, 2 × 10⁻¹² |

Each rational form against Arb in its band (`fast::rational`'s unit test), worst value and
derivative errors: depth 0, 2104 points, 4.74 × 10⁻⁷; depth 1, 702 points, 2.5 × 10⁻⁷;
depth 2, 767 points, 4.75 × 10⁻⁷; depth 3, 119 points, 3.6 × 10⁻⁷; depth 4, 25 points,
4.74 × 10⁻⁷; depth 5, 7 points, 1.4 × 10⁻⁷. The committed Arb grid is thin in depths 4 and
5; the Task 1 review's dense probe of those bands (not committed) found about a 2× margin to
the bound. The new bands' tightest spots, from a scan against the Accurate tier in planning
(not committed): 4.74 × 10⁻⁷ at (6.5006, 0.0100), depth 4 at its lower edge just above the
near-axis strip, and 2.5 × 10⁻⁷ at (5.7501, 0.0226), depth 5: below the phase-0 half-target
of 5 × 10⁻⁷, as the depth-0 edge (4.9 × 10⁻⁷ at |z| = 1750). Each rational form equals the
complex continued fraction of its depth to 1.1 × 10⁻¹⁵ (bound 10⁻¹⁴). The depth-0 form stays
accurate up to about |z| = 10⁷⁷, where 1/B² underflows and the derivative loses precision
(Task 2 review), so the switch to `hypot` at 10⁵⁰ has a wide margin.

Cross sections against Arb (`tests/cross_section_reference.rs`, unchanged tolerances):

| Tier | Values | State derivatives (of the term scale) | Line-field derivatives | Target |
|---|---|---|---|---|
| Fast | 4.6 × 10⁻⁷ (was 3.9 × 10⁻⁷) | 4.2 × 10⁻⁷ (unchanged) | 4.8 × 10⁻⁷ (unchanged) | 10⁻⁶, 10⁻⁵ |
| Accurate | 7.8 × 10⁻¹⁴ | 8.9 × 10⁻¹³ | 9.15 × 10⁻¹³ | 10⁻¹² |

The adjoint against the forward derivatives in dot products: 8.1 × 10⁻¹⁶ of the term scale
(bound 10⁻¹²), both tiers (the engine's unit test; 1.4 × 10⁻¹⁵ before Task 5, whose Fast-tier
x changed the last bits). Richardson differences: 3.0 × 10⁻⁹ (state) and 3.7 × 10⁻⁹ (line
fields), target 10⁻⁸.

The documentation's examples, built before (`f6361dc`) and after this phase on the same day's
HITRAN downloads, print the same figures except one: the O₂ example's check of ∂σ/∂T (the Fast
tier's analytic derivative against a central difference of the Accurate tier) moved from
4.2 × 10⁻⁸ to 1.3 × 10⁻⁷ of the largest |∂σ/∂T|: the Fast tier's derivative moved at the
10⁻⁷ level, well within its accuracy.

**hitran.org revised its O₂ data.** The O₂ example's request (every isotopologue,
12 925 to 13 225 cm⁻¹) returned 1042 lines in the build of 2026-10-16 and 454 on 2026-11-02
(174, 140 and 140 for isotopologues 1, 2 and 3), with the code before and after this phase
alike: the examples follow the database's current contents. They now print the count per
isotopologue as well as the total, so that a revision shows in the built page.

Measurements from the task reviews (shared machine, under load; not the engine rows above):

- **Kernel, per point** (Task 2 review, a micro-benchmark, load about 12): depth 0 values
  1.94 → 0.50 ns, depths 4 and 5 (formerly Weideman's) about 11 → 0.8 ns; Weideman 11.9 →
  10.7 ns (noise: it did not change).
- **Fused forward loops** (Task 3 review, 1 thread, load 3 to 4, the review's own workload, so
  the absolute times are not comparable with the engine rows): O₂ values 0.283 → 0.214 s, O₂
  Jacobian 0.869 → 0.678 s, O₂ γ_air-scale line block 2.14 → 1.38 s; CO₂ values 0.690 →
  0.462 s, Jacobian 2.08 → 1.46 s, line block 6.44 → 3.56 s.

## Later phases

### Phase 1d, part 2

- **A cheaper near-centre core** (design §5): Weideman, Gauss + CF5 and the Taylor series are
  about 10 % of the O₂ values (the prototype's occupancy counts); Weideman costs about 11 ns
  a point, against 0.5 to 0.8 ns for the rational bands (Task 2 review). sasktran2 parity is
  met at 8 threads but missed on one (1.18× slower on O₂, 1.37× on CO₂; "The comparison with
  sasktran2" above); if it is still missed after the core, the optional `nightly` SIMD feature
  (spec §10.2).
- **The derivative-cost target** (spec §10.2, Jacobian ≤ 1.5 × values) is not met: 3.50× (O₂)
  and 3.59× (CO₂) single-threaded ("Benchmarks" above). The Jacobian's per-point chains (three
  directions) and the triplet regions near the centre dominate.
- **Re-measure on an idle machine**: every benchmark of this part ran under load. The
  Jacobian's 8-thread parallel efficiency measured 79 % (O₂) and 75 % (CO₂), below the spec's
  80 %, with two unmeasured candidate causes ("Benchmarks" above); the Task 5 review had
  measured the CO₂ Jacobian at 89 % → 82 % across `TILE` = 2048 → 8192, also under load.
  Re-measure the 8-thread rows before claiming or dismissing the target.
- **Small grids lose parallelism at `TILE` = 8192**: one condition on 10⁴ points is now 2
  tasks, so 8 threads reach only 1.22× of one, about 1.5× slower than at `TILE` = 2048
  (Task 5 review, under a load of about 7), and any single-condition call on ≤ 8192 points runs
  serially. This matters for single-condition work such as fits to laboratory spectra. The
  results do not depend on the tiling, so a per-call tile size (with `TILE` as its upper bound,
  chosen from the grid and the condition count) is allowed without changing any result.
- **The line block's per-point closure is scalar**: `add_values_and_derivatives`' `more`
  callback for the line parameters loops over each point's targets, so that instance does not
  vectorise, by its structure (Task 3 review). A loop that runs each parameter's terms over
  a range of points might.
- **`Table::at` is out of line**: its `[_; N].map` calls are not inlined and cost about 2 to
  11 ns per region range (Task 2 review). Negligible while ranges are long; inline it if part 2
  shortens them.
- **The rest of spec §8.5**: a scheduled job with pinned versions, the HAPI comparison, the
  sasktran2 derivative paths (through its `Atmosphere` API) and published results. Closed by
  part 4.
- **Tile coverage of one test**: `a_unit_cotangent_picks_one_point_of_the_forward_derivatives`
  (`tests/engine_lines.rs`) has its points 2047 and 2048 inside one tile now; the tile
  boundaries are covered by the `long_grid` tests.
- **x86-64 is not measured.** Every speed figure of this part is aarch64's (the Apple M4 Pro).
  The baseline x86-64 wheels of `release.yml` are built without the `fma` target feature, so
  they take the gate's separate multiply-and-add arm (Decision 8), whose speed nobody has
  measured. Measure a baseline x86-64 wheel; consider x86-64-v3 wheels or runtime dispatch.
  The gate's `target_feature = "fma"` arm on x86-64 is never compiled in CI either: a CI check
  with `RUSTFLAGS=-Ctarget-feature=+fma` would cover it.
- **Report the sasktran2 `Grid1DView::lower_bound` issue upstream** ("The comparison with
  sasktran2" above): the maintainer's call.
- **Pending confirmations**: the `THIRD_PARTY.md` rows of sympy with mpmath and of sasktran2
  (Decisions 6 and 7).

## Part 2: a faster Fast-tier core

Part 2 implements the seven items of its design (§2): Taylor patches of order 9 replace the
order-3 series (`7ab4082`); the near-axis strip uses the |z| bands down to y = 10⁻⁶, and depths
3 to 5 merge into one depth-5 band (`fc6f054`); leaner derivative chains (`e44c081`); region
ranges by galloping from the analytic edges (`52ad377`); a direct path for a line with one
parameter target (`55426d2`); a tile size chosen per call (`8330cbd`); and a CI check that the
hot loops stay vectorised (`739c5b4`). Two items that these left open followed: the adjoint's
rational loop vectorises on x86-64 (`dbc2200`), and so does the line block with several
parameters or with state rows (`32af693`). Every figure below is from an Intel i9-7920X
(Skylake-X, 12 cores, 24 threads; FMA, AVX2 and AVX-512), Ubuntu 22.04, a shared machine,
2026-12-17 (the adjoint and the line block: 2026-12-21): **the first x86-64 measurements of the
project.** Part 1's figures are an Apple M4 Pro's; aarch64 was not re-measured in part 2.

### Benchmarks

The engine benchmark's workloads (O₂ 10³ lines and 100 conditions, CO₂ 3 × 10⁴ lines and
4 conditions, 10⁵ points, W = 25 cm⁻¹, Fast tier), timed by a scratch harness that runs the
same calls as `benches/engine.rs` (best of 3 calls on 1 thread pinned to one core, best of 5 on
8 threads pinned to 8 cores; best of 3 interleaved rounds of before and after; load 2.4 to 4.7,
16:49 to 17:20). Before is `35a64e2` (part 1, merged); after is `739c5b4`, and for the adjoint
`32af693` (one round, load 3.2 to 5.8). "Default" is the
baseline x86-64 target (SSE2, no FMA: the gate's separate multiply-and-add arm, as the x86-64
wheels are built); "+fma" is `RUSTFLAGS="-C target-feature=+fma"` (the fused arm, as aarch64).
Every cell's bits were the same in all rounds.

| Row | Default before | Default after | Change | +fma before | +fma after | Change |
|---|---|---|---|---|---|---|
| O₂ values, 1 thread | 3.333 s | 2.819 s | −15 % | 2.152 s | 1.436 s | −33 % |
| O₂ Jacobian, 1 | 10.96 s | 10.52 s | −4 % | 5.690 s | 4.469 s | −21 % |
| O₂ adjoint, 1 | 14.17 s | 9.890 s | −30 % | 12.92 s | 5.770 s | −55 % |
| CO₂ values, 1 | 2.555 s | 2.318 s | −9 % | 1.822 s | 1.546 s | −15 % |
| CO₂ Jacobian, 1 | 10.57 s | 9.907 s | −6 % | 4.800 s | 4.187 s | −13 % |
| CO₂ adjoint, 1 | 12.59 s | 9.247 s | −27 % | 11.17 s | 5.754 s | −48 % |
| O₂ values, 8 threads | 0.473 s | 0.362 s | −23 % | 0.292 s | 0.204 s | −30 % |
| O₂ Jacobian, 8 | 1.566 s | 1.440 s | −8 % | 0.782 s | 0.622 s | −20 % |
| O₂ adjoint, 8 | 1.977 s | 1.302 s | −34 % | 1.707 s | 0.771 s | −55 % |
| CO₂ values, 8 | 0.383 s | 0.342 s | −11 % | 0.254 s | 0.224 s | −12 % |
| CO₂ Jacobian, 8 | 1.547 s | 1.437 s | −7 % | 0.689 s | 0.615 s | −11 % |
| CO₂ adjoint, 8 | 1.755 s | 1.207 s | −31 % | 1.525 s | 0.748 s | −51 % |

- **The FMA arm is about twice as fast** as the default one on this machine (O₂ values 1.44
  against 2.82 s, Jacobians 4.2 to 4.5 against 9.9 to 10.5 s): the default target has neither
  fused multiply-adds nor more than two lanes.
- **Jacobian ÷ values** (spec §10.2 as amended, ≤ 3.5): +fma 3.11 (O₂) and 2.71 (CO₂) on one
  thread, 3.06 and 2.74 on 8: met. Default 3.73 and 4.27 on one thread, 3.98 and 4.20 on 8: not
  met; without fusion every link of the derivative chains costs two operations.
- **Parallel efficiency** on 8 threads (values, 1-thread time ÷ 8-thread time): +fma 7.05× (O₂)
  and 6.89× (CO₂), default 7.79× and 6.77×, so 85 to 97 % (process CPU time ÷ wall time 7.6 to
  8.0): above spec §10.2's 80 %, at a load of 2.4 to 4.7.
- **The adjoint costs about as much as the state Jacobian** (default 9.9 and 9.2 s against 10.5
  and 9.9 s; +fma 5.8 s against 4.5 and 4.2 s), for the gradient with respect to every line
  field and the state. At `739c5b4` it cost about twice as much with FMA (9.7 and 9.2 s): its
  rational loop was scalar (Decision 8).

The line block (`32af693` against its parent `dbc2200`; 1 thread pinned, process CPU time, best of
3 interleaved rounds of 2 calls, load 2 to 3; O₂ with 10 of the 100 conditions, CO₂ with one;
the scales are over every line, the four those of S_ref, γ_air, n_air and δ_air):

| Row | Default before | Default after | Change | +fma before | +fma after | Change |
|---|---|---|---|---|---|---|
| O₂, γ_air scale | 0.960 s | 0.918 s | −4 % | 0.360 s | 0.353 s | −2 % |
| O₂, four scales | 3.618 s | 1.659 s | −54 % | 2.644 s | 0.835 s | −68 % |
| O₂, state rows and one scale | 2.671 s | 1.380 s | −48 % | 1.864 s | 0.681 s | −63 % |
| O₂, state rows and four scales (`jacobian_four_scales`) | 4.396 s | 1.941 s | −56 % | 3.114 s | 0.969 s | −69 % |
| O₂, state rows and S_ref of five lines (`jacobian_s_ref_sparse`) | 2.121 s | 1.063 s | −50 % | 1.421 s | 0.458 s | −68 % |
| CO₂, state rows and four scales | 11.90 s | 5.117 s | −57 % | 8.423 s | 2.563 s | −70 % |

The other paths' code did not change speed (values, state Jacobian, adjoint: within 4 %). On 8
threads the last three rows' CPU times fall by 50 to 69 % too. Five parameters on scattered
lines now cost what the state Jacobian alone does (1.063 against 1.056 s, +fma 0.458 against
0.456 s); before, they doubled or tripled it.

Single-condition grids, 8 threads on 8 cores, +fma (Task 6, best of 3 rounds against
`55426d2`): 10⁴ points, values 1.5 → 0.6 ms and Jacobian 4.6 → 1.4 ms; 2 × 10⁴ points, values
1.6 → 0.7 ms, Jacobian 4.6 → 2.0 ms and the γ_air-scale line block 3.4 → 1.8 ms; within the
design's 2 to 4.5×. One thread is unchanged (`TILE`).

The tasks' own measurements (10 O₂ and 2 to 4 CO₂ conditions, 1 thread pinned, process CPU
time, under the load noted; each against its parent): leaner chains, +fma Jacobians −9 %
(load 8 to 20); galloping ranges, +fma values −6 % and CO₂ adjoint −11 % (load 44 to 50);
the single-target line block, γ_air-scale row +fma 2.32 → 0.53 s and default 2.79 → 1.28 s
(load 34 to 37).

### The comparison with sasktran2 (`benchmarks/sasktran2_speed.py`)

O₂ first; CO₂, measured later, is below. Every O₂ line (29 793) of sasktran2's HAPI tables on this
machine (`~/.local/share/sasktran2/database/hitran_lines`),
2 × 10⁴ points, 51 levels, `--repeats 2 --calls 2`, two passes of each tree; sasktran2
2026.11.0 (its PyPI wheel, the release of the local checkout at `85147f2`) with HAPI 1.3, in a
scratch environment; absrbrs's extension built by `uv sync` (release profile) for the default
target, and once more with `+fma` (a separate session of two passes, sasktran2 alternating with
it again). Load 2.3 to 4.1. Each cell is the best of its passes; each ratio is against
sasktran2 in the same session.

| Threads | absrbrs before (`35a64e2`) | after | sasktran2 | after ÷ sasktran2 | after, +fma | sasktran2 | +fma ÷ sasktran2 |
|---|---|---|---|---|---|---|---|
| 1 | 0.175 s | 0.138 s | 0.108 s | 1.28 | 0.0766 s | 0.106 s | 0.72 |
| 8 | 0.0277 s | 0.0227 s | 0.0283 s | 0.80 | 0.0153 s | 0.0274 s | 0.56 |

- With the default target absrbrs is still 1.28× behind sasktran2 on one thread (on the M4 Pro,
  part 1 ended 1.18× behind) and 1.25× ahead on 8; built with FMA it is 1.4× ahead on one
  thread and 1.8× on 8.
  The wheels' x86-64 target decides which of these users get ("Later phases" below).
- `values_tp` (values with ∂σ/∂T and ∂σ/∂p) after: 0.427 s on one thread (0.464 s before),
  0.203 s with +fma; 0.0726 s on 8 (0.0818 s), 0.0367 s with +fma.
- The two codes' sums of σ agree to 6.1 × 10⁻⁶ relative, as in part 1; absrbrs before and after
  to 6.3 × 10⁻¹⁰.
- sasktran2's `Grid1DView::lower_bound` issue (part 1, above) is unchanged in 2026.11.0
  (`rust/sasktran2-rs/src/interpolation/grid1d.rs:83` at `85147f2`).

```bash
uv run --locked python benchmarks/sasktran2_speed.py --hitran ~/.local/share/sasktran2/database/hitran_lines \
    --sasktran2-python <venv with sasktran2[hapi]==2026.11.0>/bin/python --bands o2 \
    --points 20000 --levels 51 --repeats 2 --calls 2
```

CO₂ (2026-12-22): every line of the table that sasktran2's own `HITRANLineDatabase` downloaded that
day (544 002, 13 097 of them within the cutoff of the 1.6 µm band), the same points, levels and
sasktran2, two passes. absrbrs is two wheels of `8fa2841`, for the default target and for
x86-64-v3, as the released wheels are built. The load was 22 to 27, from other processes waiting
for the disk; right after the runs the processors were 90 % or more idle or waiting for it. The
repeats of a row agree within 6 % (sasktran2 on 8 threads, 10 %).

| Threads | absrbrs, default | sasktran2 | default ÷ sasktran2 | absrbrs, x86-64-v3 | sasktran2 | x86-64-v3 ÷ sasktran2 |
|---|---|---|---|---|---|---|
| 1 | 2.76 s | 1.78 s | 1.55 | 1.88 s | 1.80 s | 1.04 |
| 8 | 0.402 s | 0.338 s | 1.19 | 0.260 s | 0.345 s | 0.75 |

- With the wheels' target absrbrs is level with sasktran2 on one thread (4 % behind) and 1.3×
  ahead on 8, about what the design estimated (1.01 and 0.75); a default source build is behind
  on both.
- `values_tp`: 9.59 s on one thread and 1.35 s on 8 by default, 4.38 s and 0.607 s for x86-64-v3.
- The two codes' sums of σ agree to 5.6 × 10⁻⁸ relative, and absrbrs's two builds with each
  other in every printed digit of that figure.
- O₂ on one thread in the same session: 1.28 by default, as above, and 0.69 for x86-64-v3 (0.72
  above with only `+fma`). On 8 threads its calls of some 20 ms varied too much under that load.

### Spec changes

These amend `docs/specs/2026-10-14-absrbrs-design.md`, after part 1's above:

- **§6.1, the derivative in the Taylor region.** The Fast tier's near-axis region (y ≤ 0.01,
  x < 6) evaluates complex Taylor polynomials of w of order 9 about x_k = k/8, k = 0 to 48, and
  w′ is the derivative of the same polynomial: analytic, so K_x = Re w′ and K_y = −Im w′ hold
  there too (phase 0's note that the Taylor region's derivatives are the formula's partial
  derivatives no longer applies).
- **§6.3, the Fast composite.** In order: the near-axis strip (y ≤ 0.01) takes the Taylor
  patches for x < 6, and the Gauss continued fraction (CF5) for y < 10⁻⁶ and 6 ≤ x < 27;
  everywhere else the |z| bands, depth n for R[n] ≤ |z| < R[n − 1] with R = 1750, 50, 15, 5.75
  (depths 0, 1, 2 and 5; depths 3 and 4 are gone), tested as x·x + y·y ≥ R²; Weideman's
  24-term rational below |z| = 5.75 off the strip; depth 0 through `hypot` for |z| ≥ 10⁵⁰.
- **§10.2, the derivative cost.** "values + 3 state derivatives ≤ 1.5 × values" becomes
  **≤ 3.5 × values** (about 0.8 × values per extra direction), the operation-count floor being
  about 3.3× (maintainer decision, 2026-11-12, part 2 design §3). Speed work targets absolute
  time.

### Decisions

1. **Taylor patches centred on k/8** (Task 1), not on (k + ½)/8 as the design had: a centre at
   x = 0 makes w(0) = 1 and Im w(0) = 0 exact, as the test of known values expects; the worst
   distance to a centre is h/2 either way. The coefficients w⁽ⁿ⁾(x_k)/n! come from
   `tools/fast_taylor.py` (mpmath 1.3.0 at 60 digits, rounded once), with a `--check` in the
   lint job; mpmath was audited in part 1 (Decision 6), so no dependency is added.
2. **Gauss + CF5 below y = 10⁻⁶ only** (Task 2). The bands lack w's exp(−x²) term, so at
   x = 6 their value error grows as 1/y: 6.1 × 10⁻⁷ at y = 3 × 10⁻⁸, 1.6 × 10⁻⁶ at 10⁻⁸ (the
   bound is crossed near 1.5 × 10⁻⁸, half of it near 4 × 10⁻⁸). The unit test
   `strip_bands_have_a_margin_below_y_gauss` scans the strip from y = 10⁻⁷ to 0.01 against the
   Accurate tier with phase 0's half-targets.
3. **One depth-5 band for 5.75 ≤ |z| < 15** (Task 2): depths 3 and 4 add nothing the band's
   accuracy needs (worst 1.5 × 10⁻⁷ on the committed grid), and fewer bands mean fewer ranges.
   `tools/fast_rational.py` emits depths 0, 1, 2 and 5.
4. **Lean rows by their own coefficients** (Task 3): a direction with a = c = 0 exactly
   (pressure and VMR) keeps the last two links of the chain. Lean-ness is a property of the
   row, so a row's arithmetic does not depend on the other directions of the call. The line's
   factor A C y is folded into A's coefficients once per range (`Rational::with_factor`); a
   variant without the folding measured about 3 % slower.
5. **Ranges by galloping from the analytic edges** (Task 4): the guess is the grid index of
   the next region edge in |x| on the window's mean spacing; the predicate is the kernel's own
   classification, so the ranges are exactly the binary search's whatever the guess (a
   proptest of 2000 cases checks it against the binary search, kept as the reference). Part 1's
   analytic variant (its Decision 4) was slower; this one differs in guessing from the spacing
   and galloping instead of binary-searching on x.
6. **The tile size per call** (Task 6): about 16 tasks per thread, a multiple of 64 points,
   between 1024 and `TILE` = 8192. One thread, or a serial call, keeps `TILE` for any grid (the
   plan's formula would have cut small serial grids into tiles that only add per-tile costs).
   CO₂ on 8 threads (4 conditions) now gets tiles of 3136 points: the same wall time, about 3 %
   more CPU time from the extra (line, tile) pieces. The tests run every path at fixed sizes of
   1024, 1344, 2048 and `TILE` through a hidden `LineByLine::with_tile_size`, bitwise against
   the chosen size.
7. **The vectorisation check looks at named loops, where they are inlined** (Task 7,
   `32af693`). The plan's first form, packed divisions counted over each path's functions in
   the release binary, was too blunt: a de-vectorised values loop removed 4 of the 25 packed
   divisions under `add_values` and the check still passed. The rational-region loops are now
   functions of their own, `#[inline(always)]` as before. The second form (`739c5b4`) built
   them out of line (`--cfg absrbrs_check_vectorised`; in every build that would cost 10 to 15
   % on the default target's values and the +fma Jacobians) and counted by symbol. It missed
   that the copies inlined into `combined_task` with three state rows were scalar: out of line,
   the compiler knows that the loop's arguments do not overlap; inlined there, it read the
   line's constants again at every point. The present form counts per inlined copy, in the
   ordinary release build with line tables, by the chain of inlined calls that `addr2line`
   gives for each operation: 124 copies, none exempt. It also covers the loops that do not
   divide (`block_update`, by their multiplications). It fails on the code of `dbc2200` (23
   copies), on the line's constants read through references, and on two ways of writing
   `block_update`'s loop that LLVM unrolled into scalar steps. macOS has no `addr2line` and
   keeps the second form. LLVM's loop-vectorize remarks were tried too, and are not emitted
   through rustc 1.100.
8. **Two passes where one loop does not vectorise** (`dbc2200`, `32af693`). LLVM vectorises
   in-order floating-point reductions on aarch64 only, so on x86-64 the adjoint writes its
   terms into a buffer of 32 points and sums them in a second pass, in the same order; aarch64
   keeps the one loop, which vectorises there. The line block's one loop does not vectorise
   with several parameters (it loops over them at each point), nor with one parameter and two
   or more state rows (too many outputs). There the points' rational parts go into a buffer of
   32 points, and σ, each state row and each parameter read it in a loop of their own. Every
   output gets the same terms in the same order, by the same functions, so both are bitwise
   what they were. Where the one loop vectorises it stays, being up to 37 % faster (+fma): the
   state Jacobian, and one parameter with at most one state row. Blocks of 16 to 256 points
   were tried for the adjoint and 16 to 64 for the line block; 32 was the best or close to it.

### Measured

Kernel against Arb: the validation suite (350 224 points computed at run time,
`docs/validation/data/faddeeva-accuracy.json`): Fast 4.9 × 10⁻⁷ for values and derivatives
(at |z| = 1750, the depth-0 edge; the derivative was 1.8 × 10⁻⁶, in the Taylor region, before
part 2); Accurate unchanged, 9.6 × 10⁻¹⁴ and 8.8 × 10⁻¹³. The Taylor patches against the
Accurate tier over every patch: K 1.17 × 10⁻⁸ (on the axis near x = 6, the truncation) and w′
1.23 × 10⁻¹², in both arms of the fused multiply-add; neighbouring patches agree at their
common edge. The strip scan (Decision 2): worst 4.75 × 10⁻⁷ for K and w′, at the depth-2 edge
|z| = 15, as off the strip. The committed Arb grid has 313 points in the depth-5 band (worst
1.5 × 10⁻⁷) and 992 in depth 2 (worst 4.75 × 10⁻⁷).

Cross sections against Arb (`tests/cross_section_reference.rs`, unchanged tolerances):

| Tier | Values | State derivatives (of the term scale) | Line-field derivatives | Target |
|---|---|---|---|---|
| Fast | 3.9 × 10⁻⁷ (part 1: 4.6 × 10⁻⁷) | 3.9 × 10⁻⁷ (4.2 × 10⁻⁷) | 4.8 × 10⁻⁷ (unchanged) | 10⁻⁶, 10⁻⁵ |
| Accurate | 7.8 × 10⁻¹⁴ | 8.9 × 10⁻¹³ | 9.15 × 10⁻¹³ | 10⁻¹² |

The Accurate tier is bitwise unchanged: its kernel's code is not touched; a temporary
fingerprint of its values and state Jacobian (O₂ single condition and CO₂, never committed)
was the same before and after the leaner chains (Task 3); and the engine changes of Tasks 4
to 7 change no result by construction, which the bitwise path and tiling tests check on both
tiers.

### Part 1's items for part 2

- **A cheaper near-centre core**: done for the Taylor series and the strip (Decisions 1 and 2);
  Weideman is unchanged (design §5 deferred it, 2 to 4 %).
- **The derivative-cost target**: the target is now ≤ 3.5× (spec changes); met with FMA, not
  on the default x86-64 target ("Benchmarks").
- **Re-measure on an idle machine; 8-thread efficiency**: 85 to 97 % on x86-64 at a load of 2.4
  to 4.7 ("Benchmarks"); aarch64 not re-measured.
- **Small grids lose parallelism at `TILE` = 8192**: closed by the per-call tile size.
- **The line block's per-point closure is scalar**: closed (Decision 8).
- **`Table::at` is out of line**: unchanged (design §5 deferred it).
- **Tile coverage of one test**: closed; the tile-size tests run at 1024 points, where 2047 and
  2048 sit on either side of a tile boundary.
- **x86-64 is not measured**: closed ("Benchmarks"). The gate's `+fma` arm on x86-64 is now
  compiled in CI by the vectorisation job.
- **The rest of spec §8.5, the sasktran2 issue upstream, the pending `THIRD_PARTY.md`
  confirmations**: unchanged, below.

### Later phases

- **The x86-64 wheel target**: closed; the maintainer chose x86-64-v3 (AVX2 and FMA; Haswell,
  2013, and later) on 2026-12-22. An older CPU gets an ImportError instead of an illegal
  instruction (`python/absrbrs/_cpu.py`). Source builds stay on the baseline target.
- **CO₂ against sasktran2 on x86-64**: closed ("The comparison with sasktran2").
- **aarch64 re-measurement**: the engine rows and the sasktran2 comparison of this part on the
  M4 Pro. The line block with state rows was scalar there too, and now vectorises (from the
  assembly of a build for `aarch64-apple-darwin`; not timed).
- **The vectorisation check on macOS** does not see inlined copies (Decision 7): closed; CI runs
  it on aarch64 Linux, which does.
- **Deferred by the design (§5)**: a cheaper Weideman; `Table::at` once per region.
- **From part 1, unchanged**: the rest of spec §8.5 (closed by part 4); reporting the sasktran2
  `Grid1DView::lower_bound` issue upstream (the maintainer's call); the `THIRD_PARTY.md`
  confirmations of sympy with mpmath and of sasktran2.

## Part 3: a new Accurate tier

Part 3 replaces the Accurate kernel (a port of the Faddeeva Package, with derivatives of its own)
by the Fast tier's composite with more terms, and makes every loop of the profile layer generic over
the tier. The maintainer set no speed target (2026-12-22): "the accurate tier is whatever we can make it".

### Spec changes

These amend `docs/specs/2026-10-14-absrbrs-design.md`, after part 2's above:

- **§6.1** now holds without exception: no region of either tier uses w′ = −2zw + 2i/√π, and the
  value and the derivative come from the same formula everywhere.
- **§6.3, the Accurate tier**: value and derivative errors ≤ 2 × 10⁻¹⁴ (were 2 × 10⁻¹³ and
  2 × 10⁻¹²), by the composite in `docs/theory/faddeeva.md` instead of the Faddeeva Package port.
- **§6.3 and part 1, Decision 3**: the Accurate tier now uses fused multiply-adds where the target
  has them, so its last bits depend on the platform, as the Fast tier's do.
- **§10.2, "Accurate tier ≤ 4 × Fast tier"** is no longer a target. It is met: 1.2 to 1.6 times.
- **§9.3, abi3 wheels for Python 3.11 and later** becomes Python 3.12 and later (maintainer decision,
  2026-12-22). sasktran2 supports Python 3.10 and 3.11 today. That does not matter if it depends on
  the Rust crate, as planned (phase 6); to depend on the Python package, it would have to raise its
  own minimum.

### Decisions

1. **One composite, two tiers.** `faddeeva::composite::Composite` holds what differs: the edges, the
   depth of each band and the three methods outside the bands. A tier has exactly four bands.
2. **The edges** are where each depth's truncation error reaches 10⁻¹⁴ of K, rounded up (design §2).
3. **The strip is 0.25 high**, not 0.01: near the axis Weideman's formula loses digits of K, which is
   far smaller than |w| there, and the patches do not.
4. **The Gauss row serves y < 10⁻²² only**, in practice zero pressure. It splits x so that x² is not
   rounded before the exponential.
5. **The Accurate tier keeps its x**, ((ν − ν₀) − Δ)·(1/σ_D).
6. **Each tier's loops are functions of their own** (`#[inline(never)]` on the three per-tier
   functions of the profile layer). With both tiers inlined into one function, the Fast tier's CO₂
   values took about 3 % longer on the baseline x86-64 target; O₂ and x86-64-v3 did not change.
7. **The Taylor tables are `static`**, not `const` (clippy's `large_const_arrays`; same results).
8. **The bounds of the tests are tightened**: the kernel to 2 × 10⁻¹⁴; cross sections to 2 × 10⁻¹³
   (values) and 5 × 10⁻¹⁴ of the term scale (derivatives), from 10⁻¹².

### Measured

Kernel against Arb (the validation suite, 351 203 points computed at run time; it now includes both
sides of every |z| circle of both tiers):

| Tier | K | w′ | Bounds |
|---|---|---|---|
| Fast (unchanged) | 4.9 × 10⁻⁷ | 4.9 × 10⁻⁷ | 10⁻⁶, 10⁻⁵ |
| Accurate | 8.5 × 10⁻¹⁵ | 8.6 × 10⁻¹⁵ | 2 × 10⁻¹⁴ |
| Accurate before part 3 | 9.6 × 10⁻¹⁴ | 8.8 × 10⁻¹³ | 2 × 10⁻¹³, 2 × 10⁻¹² |

Cross sections against Arb (`tests/cross_section_reference.rs`):

| Tier | Values | State derivatives (of the term scale) | Line-field derivatives |
|---|---|---|---|
| Accurate | 7.5 × 10⁻¹⁴ | 5.3 × 10⁻¹⁵ | 4.2 × 10⁻¹⁵ |
| Accurate before part 3 | 7.8 × 10⁻¹⁴ | 8.9 × 10⁻¹³ | 9.15 × 10⁻¹³ |

The values' worst error is at p = 0, far out in the Gaussian wings, where K = exp(−x²) and the
rounding of x costs 2x² ulps; at the other seven conditions it is below 6 × 10⁻¹⁵.

Speed: one thread, 20 000 grid points, W = 25 cm⁻¹, O₂ at 12950 to 13170 cm⁻¹ (11 conditions) and CO₂
at 6170 to 6400 cm⁻¹ (4 conditions), CPU time, the best of several runs on an Intel i9-7920X
**loaded by other work** (load average about 30 on 24 threads), so the absolute times are not
comparable with part 2's:

| Build | Case | Path | Fast (ms) | Accurate (ms) | Accurate ÷ Fast | Before part 3 |
|---|---|---|---|---|---|---|
| baseline | O₂ | values | 30.0 | 43.5 | 1.45 | 17 |
| baseline | O₂ | values + 3 state derivatives | 106 | 148 | 1.39 | 40 |
| baseline | O₂ | adjoint | 92.5 | 140 | 1.52 | |
| baseline | CO₂ | values | 207 | 338 | 1.63 | 20 |
| baseline | CO₂ | values + 3 state derivatives | 810 | 1221 | 1.51 | 48 |
| baseline | CO₂ | adjoint | 734 | 1156 | 1.57 | |
| x86-64-v3 | O₂ | values | 15.9 | 19.5 | 1.23 | 33 |
| x86-64-v3 | O₂ | values + 3 state derivatives | 47.6 | 63.5 | 1.33 | 75 |
| x86-64-v3 | O₂ | adjoint | 58.2 | 77.5 | 1.33 | |
| x86-64-v3 | CO₂ | values | 136 | 162 | 1.19 | 27 |
| x86-64-v3 | CO₂ | values + 3 state derivatives | 368 | 530 | 1.44 | 96 |
| x86-64-v3 | CO₂ | adjoint | 467 | 642 | 1.37 | |

The last column is one run of the code before part 3, against its own Fast tier; an earlier run gave
18 to 32 for the values and 39 to 108 with the derivatives. The adjoint was not timed before.

The Fast tier is bitwise unchanged on every path (values, state Jacobian, line parameters with and
without state derivatives, and the adjoint, for O₂, CO₂ and H₂O), in the baseline and in the
x86-64-v3 build. Its speed, in runs alternating with the code before part 3: on x86-64-v3 (the
wheels' target) the same or up to 2 % faster; on the baseline target 1 to 2 % slower for the values
and about 4 % slower for the O₂ state Jacobian. The source of those loops did
not change; in the compiled values loop of depth 0, one more constant is read from memory.

### Later phases

- **aarch64** is not timed for either tier since part 1.
- **`tools/fast_rational.py` and `tools/fast_taylor.py`** now serve both tiers; their names are part
  1's and part 2's.
- **The Accurate tier outside the bands** (Taylor and Weideman) is evaluated one point at a time, as
  the Fast tier's is.

## Part 4: the comparison with HAPI and sasktran2 (spec §8.5)

`benchmarks/` is now a project of its own, with HAPI 1.3.0.0 and sasktran2 2026.11.0 pinned. It
compares both codes with absrbrs on three HITRAN bands at five conditions, and tells constants and
conventions from line shapes with an independent sum (SciPy's Faddeeva function) that can use any of
the three codes' constants. The results and their causes are in `docs/validation/comparison.md`.

### Spec changes

These amend §8.5 of `docs/specs/2026-10-14-absrbrs-design.md`:

- **Partition functions** are matched by giving absrbrs's TIPS-2021 to both codes, which accept a
  function. Their own default is TIPS-2025; its effect is reported.
- **HAPI's self shifts** are zero where a table has no δ_self, and absrbrs uses δ_air. The
  comparison is made both ways.
- **An independent sum** is added to the two codes.
- **"The VMR Jacobian"** is not compared as numbers: sasktran2 has no ∂σ/∂VMR. The term that its
  weighting function leaves out is computed with absrbrs.
- **"The results are published in the docs"**: the page has committed tables, from
  `python -m absrbrs_comparison --write`. The weekly job checks the bounds, and shows its own tables
  in its summary; it does not change the page.

### Decisions

1. **HITRAN's lines are fetched at run time**, into a temporary directory that is removed. The job
   uses no cache, and its artifact holds only differences and timings (`THIRD_PARTY.md`).
2. **CI runs the same comparison on made-up lines**, without network access, in the validation job.
3. **Bounds**: absrbrs is held to its tiers' targets, and the other codes to a few times the
   measured differences, because HITRAN's lines change (the A band's did in November 2026, and
   again between 16 and 22 December). Relative differences of sasktran2 have a bound only where σ
   is at least 10⁻³ of the band's peak.
4. **The speed has no bound**: a shared runner is too noisy.
5. **The grid is offset by 3.7 × 10⁻⁷ cm⁻¹**, so that no point falls on the end of a line's window:
   HAPI includes the upper end and not the lower one, absrbrs and sasktran2 the opposite.

### Measured

The tables are in `docs/validation/comparison.md`: the accuracy for the lines that HITRAN served on
2026-12-22 (the same run with the maintainer's tables gives the same CO₂ and H₂O results, and slightly
different O₂ ones, because that table is from 16 December), and the speed on the i9-7920X.

The speed was timed with the workloads of `benchmarks/sasktran2_speed.py` at `--points 20000 --levels
51 --calls 2`, two processes per case, for two wheels of `1f5930f` and sasktran2's PyPI wheel. A
separate script started a process only while other programs used fewer than two cores, and would have
discarded it if they used more during the run (none was). An earlier pass without this check had
cases up to four times too slow. sasktran2 ÷ absrbrs, above 1 where absrbrs is faster:

| Band, threads | σ, x86-64-v3 | σ, default | σ, ∂T, ∂p, x86-64-v3 | σ, ∂T, ∂p, default |
|---|---|---|---|---|
| O₂, 1 | 1.47 | 0.79 | 1.46 | 0.70 |
| O₂, 8 | 2.20 | 1.45 | 1.81 | 0.99 |
| CO₂, 1 | 0.91 | 0.60 | 1.36 | 0.61 |
| CO₂, 8 | 1.26 | 0.85 | 1.53 | 0.70 |

The scheduled job was run once on GitHub from this branch (run 51187429960, 2026-12-22, 7 minutes),
with a download from hitran.org: every difference is within its bound, and those checked against the
page (six per band) are the same to the digits shown. On that runner absrbrs, built for x86-64-v3,
was 1.4 to 2.5 times as fast as sasktran2 in every case, the CO₂ cross sections on one thread
included.

### Later phases

- **For sasktran2**, whether to report upstream (the maintainer's call): the last grid point
  (`Grid1DView::lower_bound`), the Gaussian branch that is never taken (spec Appendix A), and the
  self broadening missing from the VMR weighting function. All three go away when sasktran2 uses
  absrbrs. Closed on 2026-12-24: not reported (`phase-2-followups.md`, "Settled").
- **The default for a missing δ_self** (δ_air, as sasktran2) differs from HAPI's (zero), by up to 7 %
  on the flanks of the O₂ lines at the surface. It is the largest difference between the codes, and
  the maintainer may want to confirm it before 0.1.0. Closed on 2026-12-24: δ_air stays
  (`phase-2-followups.md`, "Settled").
- **CO₂ cross sections on one thread** are the one case where the wheels' build is slower than
  sasktran2 (by 5 to 10 %), and only on the i9-7920X.
