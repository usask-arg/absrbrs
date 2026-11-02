# Phase 1d follow-ups and decisions

Phase 1d, part 1 (a faster Fast tier) follows
`docs/specs/2026-11-02-phase-1d-fast-wings-design.md`. This file records what was decided and
measured while implementing it, and what moves to part 2.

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
  sasktran2 derivative paths (through its `Atmosphere` API) and published results.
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
