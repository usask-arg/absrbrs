# Phase 1c-ii follow-ups and decisions

Phase 1c-ii (line-parameter derivatives and the adjoint) follows
`docs/specs/2026-10-15-phase-1c-ii-derivatives-design.md`. This file records what was decided
and measured while implementing it.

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
