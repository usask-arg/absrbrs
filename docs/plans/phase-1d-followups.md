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
checkout at `70d6bb8a`), its J-pole kernel and HAPI partition sums; absrbrs with its Fast tier
and TIPS-2021. Two passes of each tree, alternating: after 14:24 to 14:25 (load 4.6 to 9.4)
and 14:27 to 14:28 (load 2.0 to 2.9); before (`f6361dc`, absrbrs only: sasktran2 does not
import in that tree's environment, so the script skipped it) 14:25 to 14:27 (load 2.2 to 4.6)
and 14:28 to 14:30 (load 2.0 to 3.1). Each cell is the best over the two passes (2 × 2
measurements of 2 calls each); the two passes of each cell agree to within 2 %.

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
