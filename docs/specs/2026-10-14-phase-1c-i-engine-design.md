# absrbrs phase 1c-i: profile layer and engine (values and state Jacobians)

- **Date:** 2026-10-14
- **Status:** approved design, for the phase 1c-i implementation plan
- **Parent spec:** `docs/specs/2026-10-14-absrbrs-design.md` (sections 4.2, 5.4, 6.4, 7, 8, 9.1, 10).
  This document narrows that spec for phase 1c-i and records where it departs from it. The
  decisions in `docs/plans/phase-0-followups.md`, `phase-1a-followups.md` and
  `phase-1b-followups.md` still apply.

## 1. Scope

Phase 1c is split in two, each with its own plan and review gate.

- **1c-i (this document):** the profile layer and the engine, for cross-section values and the
  state-only Jacobian (temperature, pressure, VMR); tiling, threading and determinism; the Python
  `cross_section` and `LineByLine`; criterion benchmarks of the spec §10.1 workload.
- **1c-ii (later):** forward line-parameter derivatives (`params`, spec §7.2) and the adjoint
  (`cross_section_vjp`, `LineGradient`), in Rust and Python.

Not in phase 1c:
- pedestal subtraction (deferred; see §6);
- the Accurate tier's ≤ 4 × Fast target (spec §10.2), which moves to phase 1d with the other
  benchmarks against targets;
- parity with sasktran2's speed, measured in phase 1d.

## 2. Line windows and selection

- A line contributes to the grid points ν with ν₀ − W ≤ ν < ν₀ + W, where ν₀ is the catalogue
  (unshifted) centre and W the cutoff width in cm⁻¹ (default 25). This is the window sasktran2
  and HAPI use.
- The window does not depend on the state, so σ is smooth in T, p and VMR at every grid point and
  the analytic state derivatives equal the limit of finite differences. The profile is still
  evaluated about the shifted centre ν₀′, so a shifted line sits slightly off-centre in its
  window (δ·p is about 0.01 cm⁻¹ against W = 25).
- Because the window is fixed, line selection needs no pressure-shift margin (spec §5.4's Δ is
  dropped).
- **Culling (opt-in):** `cull_below: Option<f64>` drops every line with S_ref below the given
  value (cm⁻¹/(molecule cm⁻²)) for the whole call. sasktran2's rule,
  S_ref · max p_self / (k_B · 10⁻⁷ · 296) < cull_factor, is the same as
  S_ref < cull_factor · k_B · 10⁻⁷ · 296 / max p_self, so sasktran2 converts its setting per call
  and selects identical lines. The cull does not depend on the state, so derivatives need no
  cull terms.

## 3. Work decomposition and determinism

- **Construction.** `LineByLine::new(lines, partition, options)` runs once and stores, per line,
  the condition-independent parameters (`LineParameters`) and constants: (ν₀/c)√(2k_B/m) and
  expm1(−c₂ν₀/T_ref). It checks, for every isotopologue present:
  - that its mass is known: otherwise `InvalidInput`, naming the isotopologue (35 TIPS-2021
    isotopologues have no mass in `hapi.ISO`);
  - that a partition function exists: otherwise `MissingPartitionFunction`;
  - that the partition function covers T_ref = 296 K: otherwise `InvalidInput`, naming the
    isotopologue and the table's range (instead of an `OutsideTable` at 296 K on every call).
- **Per call, per condition:** the partition ratio ln(Q(296)/Q(T)) and d ln Q/dT, once per
  (condition, isotopologue), before any tile runs. A temperature outside a table raises
  `OutsideTable`.
- **Tiles.** The grid is cut into tiles of a fixed number of points (a constant, independent of
  the thread count; about 2048, settled by benchmark in the plan). Each task is one
  (condition, tile) pair, run on the caller's pool.
  - A tile's lines are found by binary search over the sorted ν₀ for
    [first point − W, last point + W].
  - **Line state inside the task (departs from spec §7.3).** Each task computes q, and ∂q/∂(T, p,
    VMR) when requested, for each line it touches. A line whose window spans k tiles is computed
    k times. This costs about 30 ns per (line, condition, tile), against about 25 µs of kernel
    work for a typical window, under 0.3 %. It needs no shared per-condition state, no
    batching and no second pass, and stays bitwise deterministic because every task computes the
    same values.
  - Each grid point sums its lines in sorted-ν₀ order into the tile's output slice, so results
    are bitwise identical for any thread count.
- **Threading:** `Option<&rayon::ThreadPool>`; `None` runs serially (spec §4.3).

## 4. Profile layer

- For each line in a tile: x = (ν − ν₀′)/σ_D over the line's index range in the tile.
- **Region ranges.** The Fast tier's regions depend on y and |x| only. For a given line, its
  region boundaries in |x| are converted to grid-index ranges by binary search, and each range
  runs a branch-free loop with that region's formula (spec §6.4; the phase 1a follow-up on
  `kernel_into`). The Accurate tier runs point by point. Each point uses the same formula as the
  point-by-point kernel, so the results are bitwise equal to it. This is kept only if the
  benchmarks show a gain.
- **Value-only kernel.** The values path evaluates K = Re w only, without w′. Every Fast-tier
  region gets a value-only form. Where it uses the same arithmetic as the full kernel, its K is
  bitwise equal to the full kernel's; where it does not, it meets the Fast-tier value bound
  (≤ 1 × 10⁻⁶) against the Arb kernel grid. The plan states which regions are which.
- **State Jacobian.** For each requested direction θ ∈ {T, p, VMR}:

      ∂σ[i]/∂θ += a_θ K + (b_θ + c_θ xᵢ) K_x + d_θ K_y

  with a_θ = ∂A/∂θ, b_θ = −A (∂ν₀′/∂θ)/σ_D, c_θ = −A (∂σ_D/∂θ)/σ_D and d_θ = A ∂y/∂θ
  (spec §6.4, without the pedestal term). The path is monomorphized for 1, 2 and 3 directions;
  the 1- and 2-direction results equal the corresponding rows of the 3-direction result bitwise.
- **Weideman region speed** (phase 1a follow-up): an Estrin or even/odd Horner split of the
  Weideman-24 rational, kept only if the benchmarks show a gain and the Arb accuracy tests still
  pass.

## 5. Rust API

```rust
let lbl = LineByLine::new(&lines, &absrbrs::partition::tips2021(), Options::default()
    .with_tier(Tier::Fast)
    .with_cutoff(25.0)
    .with_cull_below(None))?;
lbl.cross_section(&grid, &conditions, out, pool)?;            // out [n_cond × n_grid], m²/molecule
lbl.cross_section_state_jacobian(&grid, &conditions, &[State::Temperature, State::Vmr],
                                 out, jac, pool)?;            // jac [n_dir × n_cond × n_grid]
```

- `Condition { temperature, pressure, vmr }` is public (K, Pa, dimensionless). The crate-private
  `state::Condition` is renamed so the two do not collide.
- `State` is a `#[non_exhaustive]` enum of `Temperature`, `Pressure`, `Vmr`; directions must be
  distinct.
- Outputs are caller-supplied, row-major and overwritten (not accumulated). Lengths are checked.
- **Validation** (spec §7.4): the grid is finite and strictly increasing; T > 0, p ≥ 0,
  0 ≤ VMR ≤ 1, all finite; buffer lengths match; `MAX_*` limits on output sizes are checked
  before any allocation in the binding.
- `LineByLine` borrows nothing from its inputs after `new` (it owns its per-line data), and is
  `Send + Sync`.
- Exact names are settled in the plan; the structure above is fixed.

## 6. Spec changes recorded by this design

- §5.4: the window is on the unshifted ν₀, and the pressure-shift margin Δ is dropped.
- §5.4: culling is a per-call minimum S_ref, not a per-(condition, line) decision.
- §6.4 and §7.1: pedestal subtraction (`Cutoff::pedestal`, the e_θ term, G₄) is deferred. The
  coefficient form leaves room to add the constant term without touching the other layers.
  sasktran2's `subtract_pedestal` flag is never read by its code, so no sasktran2 behaviour
  depends on it.
- §7.3: line state is computed inside each (condition, tile) task, so a line spanning k tiles is
  computed k times.
- §8.1: the Arb brute-force cross sections cover the pedestal-off case only.
- §10.2: the Accurate-tier target moves to phase 1d.

These go into `docs/plans/phase-1c-i-followups.md` when the phase closes.

## 7. Python API

```python
xs = ab.cross_section(
    lines, wavenumber=grid, temperature=T, pressure=p, vmr=x,
    tier="fast", cutoff=25.0, cull_below=None,
    derivatives=["temperature", "pressure", "vmr"],
    partition=None, num_threads=1,
)
xs.values              # broadcast(T, p, vmr).shape + (n_grid,), m²/molecule
xs.d("temperature")    # same shape; KeyError if not requested
xs.to_xarray()         # needs the optional `xarray` extra

lbl = ab.LineByLine(lines, tier="fast", cutoff=25.0, cull_below=None, partition=None)
xs = lbl.cross_section(wavenumber=grid, temperature=T, pressure=p, vmr=x,
                       derivatives=[...], num_threads=1)
```

- `ab.cross_section` is a thin wrapper that builds a `LineByLine` and calls it.
- `temperature`, `pressure` and `vmr` broadcast together; the conditions are the flattened
  broadcast, C order.
- **Unsorted grids** are sorted in Python, and results are returned in the caller's order.
  Duplicate grid values raise `InvalidInputError`.
- **`partition`:** `{(molecule, isotopologue): (T, Q)}` tables, which replace TIPS-2021 for those
  isotopologues only; the others still use TIPS-2021. This exposes `TabulatedPartition`.
- **`num_threads`** defaults to 1, as sasktran2's config does. Results are bitwise identical for
  any value. The binding keeps one cached rayon pool per requested thread count. The GIL is
  released for the whole computation.
- **`CrossSection`** holds `values`, the requested derivatives, the wavenumber grid in the
  caller's order, and the broadcast condition arrays. Its arrays are read-only.
- **`to_xarray()`** returns a Dataset with `cross_section` and `d_<name>` variables, dims
  `(*condition dims, "wavenumber")`. The `xarray` extra is added to `pyproject.toml` after a
  dependency audit.
- Binding conventions follow spec §9.2 and the phase 1a and 1b bindings; stubs are updated and
  checked by stubtest.

## 8. Validation

- **Arb brute-force cross sections** (`reference/`, new generator): small synthetic line lists
  (a few lines of two molecules, including an isotopologue with absent n_self and δ_self), several
  conditions (including p = 0, VMR = 0 and 1, low and high T), windows that straddle both grid
  edges, and lines just outside the window. Values and ∂σ/∂(T, p, VMR) are computed with
  python-flint Arb at 512 bits, from the same partition-function values (Q and d ln Q/dT are
  inputs to the reference, not recomputed in Arb).
  - Values: relative error ≤ 1 × 10⁻¹² (Accurate) and ≤ 1 × 10⁻⁶ (Fast) against the
    reference (every line contribution is positive, so the kernel bound carries over to the sum).
  - Derivatives, both tiers: the error is measured against the term scale
    S_θ = Σ_lines (|a_θ K| + (|b_θ + c_θ x| + |d_θ|)·|w′(z)|) at that point, with a floor of
    10⁻³ of the row's largest S_θ: |∂σ/∂θ − ref| ≤ tol · max(S_θ, 10⁻³ · max_row S_θ), with
    tol = 1 × 10⁻¹² (Accurate) and 1 × 10⁻⁵ (Fast). The kernel tiers bound the errors of K_x and
    K_y relative to |w′| (§6.2 of the spec), not to |K_x|, |K_y| or the cancelled sum, so S_θ is
    the scale a kernel meeting its spec guarantees: the per-line terms can cancel (∂σ/∂T near
    296 K), and K_y crosses zero. Where S_θ is exactly zero the derivative must be exactly zero.
  - The Accurate tier's derivative for 3 < |z| < 6 uses the cancelling identity
    w′ = −2zw + 2i/√π, which loses digits in K_y; it meets the bound above, and its replacement
    and a strict two-part bound, 1 × 10⁻¹² · max(|ref|, floor) + 64u · Σ|terms|, are phase 1d.
- **Finite differences:** every state direction against Richardson-extrapolated central
  differences on the Accurate tier, to about 1 × 10⁻⁸ relative.
- **Determinism:** bitwise-identical values and Jacobians at 1, 2 and 8 threads, and for grids
  that cut the tiles differently from the caller's view (results do not depend on where the grid
  starts within a tile).
- **Monomorphized paths:** 1- and 2-direction results equal the 3-direction rows bitwise.
- **Proptest:** σ is linear in S_ref; region-range evaluation equals point-by-point evaluation;
  no panics on finite input.
- **Value-only kernel:** agrees with the full kernel's K as specified per region.
- **Python:** broadcasting, unsorted grids returned in caller order, user partition tables,
  `num_threads` invariance, error mapping, `to_xarray`.

## 9. Benchmarks

Criterion benchmarks in `absrbrs/benches/`, on the spec §10.1 workload: 100 conditions sharing a
10⁵-point grid; synthetic line lists sized like the O₂ A-band (about 10³ lines) and the CO₂
1.6 µm bands (about 3 × 10⁴ lines); values only, and values plus 3 state derivatives; 1 and 8
threads.

Targets checked in 1c-i:
- values + 3 state derivatives ≤ 1.5 × values only;
- parallel efficiency ≥ 80 % at 8 threads.

The region-range loop, the value-only kernel and the Weideman split are kept only where these
benchmarks show a gain. Results are recorded in the phase follow-ups, with the machine.
