# absrbrs Phase 1c-ii (Line-Parameter Derivatives and the Adjoint) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use usask-foundation:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Differentiate the cross sections with respect to the spectroscopic line parameters:
- forward line-parameter derivatives, in one call together with the state derivatives, with the line-parameter block stored window-sparse;
- the adjoint (vector–Jacobian product) for every field of every line and for the state, `cross_section_vjp` → `LineGradient`;
- the Python API for both (`line_param`, `line_scale`, `line_offset`, `line_combination`, `line_derivatives=`, `LineJacobian` with `toarray()` and `to_scipy()`, `LineByLine.vjp`, `LineGradient`);
- two refactors carried over from phase 1c-i: one implementation per Faddeeva formula (const generics), and `line_shape_line_jacobian` reusing `line_shape`'s intensity factor.

This is phase 1c-ii of `docs/specs/2026-10-14-absrbrs-design.md`, as narrowed by the approved design `docs/specs/2026-10-15-phase-1c-ii-derivatives-design.md` (authoritative where the two differ). The phase 1c-i design and its follow-ups (`docs/plans/phase-1c-i-followups.md`) still apply.

**Architecture:** The line-state layer already gives ∂q/∂(every line field) (`line_shape_line_jacobian`); the profile layer already writes each line's derivative as a·K + (b + c·x)·K_x + d·K_y from one kernel triplet. This phase connects the two for line parameters, forward and adjoint.
- **Line parameters** (`absrbrs/src/engine/params.rs`): a `LineParam` is a sparse combination Σ w₍ₗ,f₎ ∂σ/∂p₍ₗ,f₎ (single, scale, offset or combination). `LineByLine::line_jacobian_layout(grid, params)` resolves the parameters against the calculator (line indices of the original `LineList`, culled lines dropped, scale weights from the fields' values) and stores each parameter's support, the merged union of its lines' windows on the grid, as sorted index segments.
- **Forward** (`cross_section_jacobian`): the existing (condition, tile) tasks get, besides their slices of σ and the state rows, the contiguous parts of each parameter's values that fall in their tile. Each line's kernel triplet feeds σ, the state rows (the existing arithmetic, so the state block equals `cross_section_state_jacobian` bitwise) and its line-parameter terms.
- **Adjoint** (`absrbrs/src/engine/adjoint.rs`): tasks are (condition, chunk of 16 lines); each line's window is summed in one piece, in grid order, into G₀ = Σ g K, G₁ = Σ g K_x, G₂ = Σ g x K_x, G₃ = Σ g K_y, and ∂L/∂θ = a G₀ + b G₁ + c G₂ + d G₃ for every field and state direction. Conditions run in batches whose contributions are summed in condition order (fields) and line order (states), so the gradient is bitwise identical for any thread count, any tiling and any batch.
- **Python**: `absrbrs.line_derivatives` holds the constructors, `LineJacobian` (CSC per condition, mapped to the caller's grid order) and `LineGradient`; `LineByLine.cross_section(line_derivatives=...)` and `LineByLine.vjp(...)` call the core without the GIL.

**Tech Stack:**
- Rust (stable, edition 2024, MSRV 1.85) with num-complex, rayon, serde_json and thiserror; no new crate.
- pyo3 and numpy 0.29 in the binding.
- python-flint 0.9.0 (Arb) for the line-field reference (`reference/`).
- criterion 0.7 (dev), proptest 1 (dev).
- Python: numpy; the optional extras `xarray` (existing) and **`scipy`** (new in Task 8, after a dependency audit), for `LineJacobian.to_scipy`.

## Global Constraints

These come from the spec, the phase 1c-ii design, the phase 1c-i design and `docs/plans/phase-0-followups.md` to `docs/plans/phase-1c-i-followups.md`. Every task implicitly includes them.

- **Core API rules:**
  - no pyo3 or ndarray in the core public API; outputs are caller-supplied, row-major `&mut [f64]` with checked lengths, overwritten (not accumulated); the one exception is the adjoint's `LineGradient`, which the core allocates (its size is that of the inputs: 10 values per line and 3 per condition);
  - threading only through `Option<&rayon::ThreadPool>` (`None` runs serially); no global pool in the core;
  - `#![forbid(unsafe_code)]` and `#![warn(missing_docs)]`;
  - no panics on finite input (invalid input is an `Err`; extreme valid input may give ∞ or NaN, never a panic);
  - one `#[non_exhaustive]` `Error` enum. **This phase adds no variant.** If one becomes necessary, it needs mappings in `absrbrs-py/src/errors.rs` (`to_pyerr`), `python/absrbrs/errors.py` and the `_testing.raise_core_error` hook, with a test in `tests/test_errors.py`.
- **Determinism:**
  - forward (values, state block and line block): bitwise identical for any thread count and for any position of the grid relative to the tiles (each grid point sums its lines in sorted-ν₀ order);
  - adjoint: bitwise identical for any thread count, and independent of the tiles and of the batch and chunk sizes (each window summed in one piece in grid order; contributions summed in condition order for the fields and in line order for the states).
- **Units in the core API:**
  - wavenumber cm⁻¹, temperature K, pressure Pa, VMR dimensionless; cross sections m²/molecule;
  - a line-parameter derivative is in m²/molecule per unit of its fields (HITRAN units: cm⁻¹ for ν₀ and E″, cm⁻¹/(molecule cm⁻²) for S_ref, cm⁻¹ atm⁻¹ for the widths and shifts, cm⁻¹ atm⁻¹ K⁻¹ for δ′_air, dimensionless exponents), times its weights; a scale is per unit relative change (dimensionless s);
  - the adjoint's gradients are in units of L per unit of the field or state variable.
- **Physical constants** are the exact SI values already in `absrbrs/src/state/mod.rs`. Do not introduce other values.
- **Window and conventions** (design §3): a line contributes to ν₀ − W ≤ ν < ν₀ + W about the unshifted ν₀ (f64 arithmetic exactly as written). The ν₀ derivative is that of the profile inside the window, without the jumps where a grid point crosses a window edge; tests use ν₀ steps that cross no grid point. Culling uses the catalogue S_ref and is fixed for a call: no cull term. A line is named by its index in the `LineList` given to `LineByLine::new`; culled lines contribute zero.
- **Optional fields** follow the phase 1b rule: with n_self absent, ∂/∂n_air includes the self term and ∂/∂n_self is the partial at the default (likewise δ_self → δ_air; δ′_air defaults to 0). A scale on an absent field uses its default value as the weight.
- **Accuracy metric** (phase 1c-i, maintainer decision): derivatives against Arb are measured relative to max(S, 10⁻³ × the row's largest S), with the |w′|-based term scale S = Σ_lines (|a K| + (|b + c x| + |d|)·|w′|); where S is exactly zero the derivative must be exactly zero. Bounds: Accurate 1 × 10⁻¹², Fast 1 × 10⁻⁵ (values 1 × 10⁻¹² and 1 × 10⁻⁶). Richardson-extrapolated finite differences (Accurate) to 1 × 10⁻⁸ relative to max(|∂σ/∂θ|, 10⁻³ of the row's largest). **The Accurate state-derivative margin is only about 1.1× (8.9 × 10⁻¹³):** any change to the kernels must rerun `accurate_state_derivatives_match_arb`.
- **Tolerances** are never loosened without a written justification in the test (CONTRIBUTING.md). If a bound cannot hold, stop and report it; do not hide it.
- **Licences** (`THIRD_PARTY.md`): HITRAN line data is **blocked**: never commit, ship or upload HITRAN records, including in CI artifacts, benchmark inputs and test fixtures. Tests and benchmarks use synthetic line lists generated in code.
- **Dependencies:** every new one needs the usask-foundation:dependency-audit skill, with the record in the commit body and the follow-ups; send only package names and versions to any service (osv.dev, PyPI). This phase adds no Rust crate and one optional Python extra, `scipy` (Task 8).
- **Copying from scatrs:** only with `git -C ~/dev/scat-rs show 4793160:<path>`; never touch its working tree. (Nothing in this plan needs it.)
- **Reference data** (`reference/data/`) is produced by the generator only (`uv run --directory reference python -m absrbrs_reference generate`), never edited by hand, and committed with its manifest. Run the Rust tests with `ABSRBRS_REQUIRE_REFERENCE_DATA=1`, as CI does, so a missing file fails instead of skipping.
- **Formatting:** run `cargo fmt --all` and `uv run ruff format .` before the checks.
- **Clippy on current stable:** lint with both `cargo clippy --workspace --all-targets -- -D warnings` and `cargo +1.99.0 clippy --workspace --all-targets -- -D warnings`. CI uses the latest stable; the local default (1.86) is older. `rust-version = "1.85"`, so no let-chains (`if let … && …`); check with `cargo +1.85.0 check --workspace --lib`.
- **Toolchains:** never run `rustup update`; use the installed `1.85.0` and `1.99.0` toolchains.
- **Network:** never put the user's email address in a request.
- **Commits:** stage files explicitly (no `git commit -a`, no `git add .`). Each commit message ends with `Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>`. Do not push.
- **Benchmarks:** the machine may be shared with other jobs: record the machine, OS, date, command and the load (`uptime`) with every number, and label any measurement made under load. Measure every derivative-path cost with every output kept alive (`black_box` on all outputs after the call): LLVM drops unused outputs, and a kernel loop whose K_x and K_y are unused measures the value-only kernel (phase 1c-i follow-ups, "Targets after Task 7").

## File Map

```
absrbrs/src/faddeeva/{cf.rs, fast/mod.rs, fast/taylor.rs, fast/weideman.rs, accurate/mod.rs}
                                 one const-generic implementation per formula                       Task 1
absrbrs/src/state/{mod.rs, jacobian.rs}   line_shape_and_intensity; line_shape_line_jacobian in use  Tasks 1, 3
absrbrs/src/engine/params.rs     LineParam, LineJacobianLayout, line_jacobian_layout, list_len       Tasks 2, 3
absrbrs/src/engine/mod.rs        Derivatives, cross_section_jacobian, list index of the kept lines,
                                 the line-block and dot-product unit tests                           Tasks 2, 3, 5
absrbrs/src/engine/tile.rs       Task::lines, LineSlice, split_lines, combine, combined_task         Tasks 2, 3, 5
absrbrs/src/engine/adjoint.rs    LineGradient, cross_section_vjp                                     Task 5
absrbrs/src/profile/mod.rs       for_each_triplet, Coefficients::{term, dot}, adjoint_sums           Tasks 3, 5
absrbrs/src/lib.rs               re-exports                                                          Tasks 2, 3, 5
absrbrs/tests/engine_lines.rs    layout, forward, finite differences, adjoint, determinism           Tasks 2–6
absrbrs/tests/cross_section_reference.rs, engine_properties.rs                                       Tasks 4, 6
reference/absrbrs_reference/generators/{cross_section.py, __init__.py}, reference/tests/test_cross_section.py,
reference/data/{cross_section_lines.jsonl, manifest.json}                                            Task 4
absrbrs/benches/engine.rs                                                                            Task 7
absrbrs-py/src/{engine.rs, lines.rs}, python/absrbrs/{line_derivatives.py, engine.py, __init__.py,
_absrbrs/__init__.pyi}, tests/test_line_derivatives.py, docs/api.md, pyproject.toml, uv.lock,
validation/uv.lock, .github/workflows/ci.yml                                                         Task 8
docs/theory/cross-sections.md, docs/theory/line-state.md, docs/index.md,
docs/plans/phase-1c-ii-followups.md, CHANGELOG.md, README.md, CONTRIBUTING.md                        Tasks 7, 9
```

Work on branch `phase-1c-ii-derivatives`, which already exists and is checked out. Tasks run in order: each builds on the previous one's code, and every task ends green (tests, both clippies, formatting) at its commit.

Edits are given as "replace this text with that text": the text to replace occurs exactly once in the file at that point of the plan. New files are given in full. "Append to" adds a blank line and then the text at the end of the file.

**Order.** The suggested order is kept: the refactors first (Task 1), so that the new paths are written against the final kernels; the parameters, the forward path and its validation (Tasks 2–4) before the adjoint (Task 5), whose dot-product test needs the forward block; the determinism of both (Task 6) once both exist; then benchmarks, Python and docs.

**Design points resolved in this plan** (record them in the follow-ups, Task 9; the reviewer should confirm them):
1. **The adjoint sums each line's window in one piece**, in (condition, chunk of lines) tasks, instead of per-tile partial sums combined in tile order (design §4). The design asks, in §6, for the adjoint to be bitwise identical "for different tile placements", as the forward is for grids that cut the tiles differently. With per-tile partial sums a line's G sums restart at every tile boundary, so the result would change wherever the tiles fall. Summing each window in one piece in grid order keeps every requirement of §4 (determinism for any thread count, sums in condition order, bounded memory) and meets §6 literally; Task 6 tests it.
2. **Batches of conditions** (design §4, "a constant size"): a batch holds at most 64 conditions and at most 32 MiB of per-(condition, line) contributions, so its size depends on the number of lines, never on the thread count; and because the reductions run one term at a time in condition and line order, the batch size does not change any bit of the result.
3. **The Arb line-field reference** is a second generator, `cross_section_lines`, in the same module as `cross_section`: every field of every line on a 153-point grid at 3 of the 8 conditions (2.9 MB). With all fields on the 631-point grid at 8 conditions the file would be about 80 MB.
4. **The Python size limit** counts the line block as Σ nnz × max(1, n_cond), so that the index array of a call with no condition is bounded too.
5. **API names** (design §9, §7.1): `LineByLine::cross_section_jacobian(grid, conditions, Derivatives { states, lines }, out, state_jac, line_jac, pool)`, `LineByLine::line_jacobian_layout(grid, params) -> LineJacobianLayout`, `LineByLine::cross_section_vjp(grid, conditions, grad, pool) -> LineGradient`, `LineByLine::list_len()`. The line block is row-major `[condition][parameter][value]` (per condition, the compressed-sparse-column form of the n_grid × n_params matrix).

---

### Task 1: One implementation per Faddeeva formula; the intensity factor reused

**Files:**
- Modify: `absrbrs/src/faddeeva/cf.rs`, `absrbrs/src/faddeeva/fast/mod.rs`, `absrbrs/src/faddeeva/fast/taylor.rs`, `absrbrs/src/faddeeva/fast/weideman.rs`, `absrbrs/src/faddeeva/accurate/mod.rs`, `absrbrs/src/state/mod.rs`, `absrbrs/src/state/jacobian.rs`
- Test (temporary, deleted before the commit): `absrbrs/tests/kernel_fingerprint.rs`
- Guard tests (unchanged, must keep passing): `absrbrs/tests/faddeeva_accuracy.rs` (the value-only kernel bitwise equal to the full kernel's K on the Arb grid, both signs of x, both sides of every region edge and 4096 random points), the profile proptests and `thresholds_are_monotone_and_ranges_bitwise_exact` in `absrbrs/src/profile/mod.rs`, `closed_forms_match_dual_numbers` in `absrbrs/src/state/mod.rs` (q of `line_shape` and of both Jacobians bitwise equal), and every Arb test

**Interfaces:**
- Consumes: the phase 1c-i code as merged (`6d05846`).
- Produces (crate-private; nothing public changes):
  - `faddeeva::cf::laplace_cf::<const DERIVATIVE: bool>(z: Complex64, depth: u32) -> (Complex64, Complex64)` and `faddeeva::cf::gauss_cf::<const DERIVATIVE: bool>(z: Complex64, depth: u32) -> (Complex64, Complex64)`: w and, when `DERIVATIVE`, w′ (0 otherwise);
  - `fast::taylor::w::<const DERIVATIVE: bool>(x: f64, y: f64) -> (Complex64, Complex64)`, `fast::weideman::w::<const DERIVATIVE: bool>(z: Complex64) -> (Complex64, Complex64)`, and the private `fast::lorentzian::<D>(x, y, r)`, `fast::humlicek_1::<D>(x, y)` and `fast::w::<D>(z)`;
  - unchanged signatures: `fast::k(x: f64, y: f64) -> f64`, `fast::w_and_derivative(z: Complex64) -> (Complex64, Complex64)`, `fast::values_in_region(region, y, xs, f: impl FnMut(usize, f64))`, `fast::triplets_in_region(region, y, xs, f: impl FnMut(usize, f64, Kernel))`;
  - removed: `laplace_cf_value`, `gauss_cf_value`, `taylor::w_and_derivative`, `weideman::w_and_derivative`, `lorentzian_k`, `humlicek_1_k`;
  - `state::line_shape_and_intensity<R: Real>(c: &StateCondition<R>, l: &LineParameters<R>, k: &LineConstants<R>, log_q_ratio: R) -> (LineShape<R>, R)` (q and the intensity factor f = S(T)/S_ref it used); `line_shape` returns its `.0`, and `line_shape_line_jacobian` takes ∂A/∂S_ref = 10⁻⁴ f/(√π σ_D) from this f instead of recomputing it.

Every value-only/full pair of the Fast tier becomes one implementation generic over `const DERIVATIVE: bool`. With `false`, the derivative's arithmetic is dead and the compiler drops it; the value is computed by the same code in both instantiations, so the bitwise equality of the value-only K and the full kernel's K holds by construction (the phase 1c-i follow-up; the Accurate tier's `accurate::k` and `accurate::w_and_derivative` already share Johnson's `w::w`). The dispatch over regions is kept as two loops, one in `values_in_region` and one in `triplets_in_region` (each calls the shared formulas): in planning, one loop shared by both and generic over the derivative made the engine's O₂ values path 19% slower (2.21 s → 2.63 s, one `--quick` run each, load average about 4), and splitting it back restored it.

The refactor must change no bit of any result. Step 1 records fingerprints of the kernels and of the engine before it, Step 4 checks them after it.

- [ ] **Step 1: Fingerprint the kernels and the engine, and save a benchmark baseline**

Create `absrbrs/tests/kernel_fingerprint.rs`:

````rust
//! TEMPORARY (Task 1 only; deleted before the commit): fingerprints of the kernels and the
//! engine, printed so that the refactor can be checked to change no bit.

use absrbrs::faddeeva::{Tier, kernel, kernel_value};
use absrbrs::lines::{LineColumns, LineList};
use absrbrs::partition::tips2021;
use absrbrs::{Condition, LineByLine, Options, State};

/// FNV-1a over the bit patterns.
fn fnv(hash: &mut u64, v: f64) {
    for byte in v.to_bits().to_le_bytes() {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
}

#[test]
fn fingerprint() {
    let mut xs = vec![0.0];
    for i in 0..=400 {
        let x = 10f64.powf(-8.0 + 16.0 * f64::from(i) / 400.0);
        xs.extend([x, -x]);
    }
    let mut ys = vec![0.0];
    ys.extend((0..=200).map(|i| 10f64.powf(-12.0 + 18.0 * f64::from(i) / 200.0)));
    for tier in [Tier::Fast, Tier::Accurate] {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &y in &ys {
            for &x in &xs {
                let k = kernel(x, y, tier);
                fnv(&mut hash, k.k);
                fnv(&mut hash, k.k_x);
                fnv(&mut hash, k.k_y);
                fnv(&mut hash, kernel_value(x, y, tier));
            }
        }
        eprintln!("kernel {tier:?}: {hash:016x}");
        let n = 40;
        let lines = LineList::from_columns(LineColumns {
            molecule: vec![2; n],
            isotopologue: (0..n).map(|k| [1, 2][k % 2]).collect(),
            nu: (0..n).map(|k| 990.0 + 0.53 * k as f64).collect(),
            s_ref: (0..n).map(|k| 1e-22 * (1.0 + (k % 7) as f64)).collect(),
            e_lower: (0..n).map(|k| 50.0 * (k % 5) as f64).collect(),
            gamma_air: vec![0.07; n],
            gamma_self: vec![0.09; n],
            n_air: vec![0.75; n],
            delta_air: vec![-0.002; n],
            ..Default::default()
        })
        .unwrap();
        let lbl = LineByLine::new(&lines, tips2021(), Options::default().with_tier(tier)).unwrap();
        let grid: Vec<f64> = (0..6000).map(|i| 985.0 + 0.006 * f64::from(i)).collect();
        let conditions = [
            Condition::new(296.0, 101_325.0, 0.01),
            Condition::new(220.0, 300.0, 0.3),
            Condition::new(250.0, 0.0, 0.0),
        ];
        let m = grid.len() * conditions.len();
        let states = [State::Temperature, State::Pressure, State::Vmr];
        let (mut out, mut jac) = (vec![0.0; m], vec![0.0; 3 * m]);
        lbl.cross_section(&grid, &conditions, &mut out, None)
            .unwrap();
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        out.iter().for_each(|&v| fnv(&mut hash, v));
        lbl.cross_section_state_jacobian(&grid, &conditions, &states, &mut out, &mut jac, None)
            .unwrap();
        out.iter().chain(&jac).for_each(|&v| fnv(&mut hash, v));
        eprintln!("engine {tier:?}: {hash:016x}");
    }
}
````

Run:
```bash
cargo test -p absrbrs --release --test kernel_fingerprint -- --nocapture 2>&1 | grep -E '^(kernel|engine) '
```
Expected: four lines; write them down. On the planning machine (Apple M4 Pro, macOS 26.7.1):
```
kernel Fast: 11ffd01ff41c5039
engine Fast: fed5bcc5471b50f6
kernel Accurate: e8816b0905e96f92
engine Accurate: d2c48dbad18563fc
```
(`exp` and `hypot` come from the platform's libm, so another platform may print other hashes; what counts is that Step 4 prints the same four as this step.)

Run (about 2 minutes; note `uptime` before and after):
```bash
cargo bench -p absrbrs --bench engine -- --quick --save-baseline task1-before '^engine/(o2|co2)/(values|jacobian)/1t$'
```
Expected: four rows. In planning, with a load average of about 4: O₂ values 2.137 s, O₂ Jacobian 8.179 s, CO₂ values 3.801 s, CO₂ Jacobian 11.31 s.

- [ ] **Step 2: One const-generic implementation per formula**

Replace the contents of `absrbrs/src/faddeeva/cf.rs` with:

````rust
//! The Laplace continued fraction for w(z), and exp(−z²) plus it, each with the derivative of
//! its own formula (forward differentiation of the recurrence).
//!
//! Each formula has one implementation, generic over `DERIVATIVE`: with `false` it returns w
//! and a zero derivative, and the compiler drops the derivative's arithmetic. The value is
//! computed by the same code in both instantiations, so the value-only K is bitwise equal to
//! the full kernel's by construction.

use num_complex::Complex64;

use super::FRAC_1_SQRT_PI;

const I: Complex64 = Complex64::new(0.0, 1.0);
const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// w(z) ≈ (i/√π) / (z − ½/(z − 1/(z − (3/2)/(z − …)))) truncated after `depth` levels, and
/// (when `DERIVATIVE`; otherwise 0) the derivative of that truncation. Depth 0 is the
/// Lorentzian i/(√π z); depth 1 is Humlíček's region-I formula. An asymptotic expansion: for
/// large |z| only (its truncations have poles on the real axis within |x| < 6 for depth ≤ 20).
#[inline]
pub(crate) fn laplace_cf<const DERIVATIVE: bool>(
    z: Complex64,
    depth: u32,
) -> (Complex64, Complex64) {
    let mut f = z;
    let mut fp = Complex64::new(1.0, 0.0);
    for k in (1..=depth).rev() {
        let a = 0.5 * f64::from(k);
        let inv = f.inv();
        if DERIVATIVE {
            fp = 1.0 + a * fp * inv * inv;
        }
        f = z - a * inv;
    }
    let inv = f.inv();
    let w = I * FRAC_1_SQRT_PI * inv;
    if !DERIVATIVE {
        return (w, ZERO);
    }
    (w, -I * FRAC_1_SQRT_PI * fp * inv * inv)
}

/// exp(−z²) plus the continued fraction, and (when `DERIVATIVE`; otherwise 0) its derivative:
/// keeps the Gaussian core that the asymptotic expansion lacks. exp(−z²) overflows for y above
/// about 26.6: small y only.
#[inline]
pub(crate) fn gauss_cf<const DERIVATIVE: bool>(z: Complex64, depth: u32) -> (Complex64, Complex64) {
    let g = (-(z * z)).exp();
    let (w, dw) = laplace_cf::<DERIVATIVE>(z, depth);
    if !DERIVATIVE {
        return (w + g, ZERO);
    }
    // z·g first: for |x| ≥ 2^1023, 2z overflows while g underflows to 0, and (2z)·g is ∞·0 = NaN.
    (w + g, dw - 2.0 * (z * g))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shallow_fractions_are_the_classical_formulas() {
        let z = Complex64::new(3.0, 2.0);
        let (w0, dw0) = laplace_cf::<true>(z, 0);
        assert!((w0 - I * FRAC_1_SQRT_PI / z).norm() <= 1e-16 * w0.norm());
        assert!((dw0 + I * FRAC_1_SQRT_PI / (z * z)).norm() <= 1e-16 * dw0.norm());
        let (w1, _) = laplace_cf::<true>(z, 1);
        let expected = I * FRAC_1_SQRT_PI * z / (z * z - 0.5);
        assert!((w1 - expected).norm() <= 1e-15 * w1.norm());
    }

    /// The derivative is that of the formula: central differences agree.
    #[test]
    fn derivative_is_that_of_the_formula() {
        for (depth, z) in [
            (20, Complex64::new(9.0, 3.0)),
            (16, Complex64::new(7.0, 0.01)),
        ] {
            let h = 1e-5 * z.norm();
            let fd = (laplace_cf::<true>(z + h, depth).0 - laplace_cf::<true>(z - h, depth).0)
                / (2.0 * h);
            let dw = laplace_cf::<true>(z, depth).1;
            assert!((fd - dw).norm() <= 1e-8 * dw.norm());
            let fd =
                (gauss_cf::<true>(z + h, depth).0 - gauss_cf::<true>(z - h, depth).0) / (2.0 * h);
            let dw = gauss_cf::<true>(z, depth).1;
            assert!((fd - dw).norm() <= 1e-8 * dw.norm());
        }
    }

    /// The derivative stays finite where 2z overflows and exp(−z²) underflows.
    #[test]
    fn gauss_cf_derivative_is_finite_for_huge_x() {
        let dw = gauss_cf::<true>(Complex64::new(1e308, 0.0), 16).1;
        assert!(dw.re.is_finite() && dw.im.is_finite(), "{dw}");
    }
}
````

Replace the contents of `absrbrs/src/faddeeva/fast/taylor.rs` with:

````rust
//! The small-y Taylor series of w about the real axis, with the formula's own derivatives.

use num_complex::Complex64;

use crate::faddeeva::{FRAC_1_SQRT_PI, accurate};

/// Order of the series.
const ORDER: usize = 3;

/// w(x + iy) ≈ Σₖ (iy)ᵏ w⁽ᵏ⁾(x)/k!, k = 0 … ORDER, with w(x) = exp(−x²) + i w_im(x) and
/// w⁽ᵏ⁺¹⁾ = −2x w⁽ᵏ⁾ − 2k w⁽ᵏ⁻¹⁾, and (when `DERIVATIVE`; otherwise 0) the derivative of the
/// formula. The series is not analytic in z, so the derivative returned is K_x − i K_y of the
/// formula: K_x = Re Σₖ (iy)ᵏ w⁽ᵏ⁺¹⁾/k! and K_y = Re(i Σₖ₍ₖ<ORDER₎ (iy)ᵏ w⁽ᵏ⁺¹⁾/k!). The
/// value is the same arithmetic in both instantiations, so it is bitwise equal.
/// For |x| < 6 only: w′(x) comes from the identity −2xw + 2i/√π, which amplifies the error of
/// w_im by about 2x² (spec §6.1; accepted because w_im is accurate to about 1e-15).
#[inline]
pub(crate) fn w<const DERIVATIVE: bool>(x: f64, y: f64) -> (Complex64, Complex64) {
    let zero = Complex64::new(0.0, 0.0);
    let mut d = [zero; ORDER + 2];
    d[0] = Complex64::new((-x * x).exp(), accurate::w_im(x));
    d[1] = -2.0 * x * d[0] + Complex64::new(0.0, 2.0 * FRAC_1_SQRT_PI);
    // The value needs w⁽ᵏ⁾ up to k = ORDER, the derivative one order more.
    let top = if DERIVATIVE { ORDER } else { ORDER - 1 };
    for k in 1..=top {
        d[k + 1] = -2.0 * x * d[k] - 2.0 * k as f64 * d[k - 1];
    }
    let iy = Complex64::new(0.0, y);
    let (mut w, mut d_x, mut d_y) = (zero, zero, zero);
    let mut c = Complex64::new(1.0, 0.0); // (iy)ᵏ/k!
    for k in 0..=ORDER {
        w += c * d[k];
        if DERIVATIVE {
            d_x += c * d[k + 1];
            if k < ORDER {
                d_y += c * d[k + 1];
            }
        }
        c = c * iy / (k + 1) as f64;
    }
    if !DERIVATIVE {
        return (w, zero);
    }
    let k_x = d_x.re;
    let k_y = (Complex64::new(0.0, 1.0) * d_y).re;
    (w, Complex64::new(k_x, -k_y))
}
````

Replace the contents of `absrbrs/src/faddeeva/fast/weideman.rs` with:

````rust
//! Weideman's (1994) N = 24 rational approximation of w(z), with the derivative of the formula.

use num_complex::Complex64;

use crate::faddeeva::FRAC_1_SQRT_PI;

/// Number of terms.
pub(crate) const N: usize = 24;
/// L = √(N/√2).
pub(crate) const L: f64 = 4.119534287814235;
/// a_N, …, a₁: highest power of Z first, for Horner's rule (reference/data/weideman.jsonl).
pub(crate) const A: [f64; N] = [
    -1.5137461285014412e-10,
    4.9048204900217325e-9,
    1.3310454420371002e-9,
    -3.008282348388502e-8,
    -1.9122258888735165e-8,
    1.8738343454069238e-7,
    2.5682641335791855e-7,
    -1.085647579569039e-6,
    -3.0388931842808516e-6,
    4.139461724333319e-6,
    3.0471066082991645e-5,
    2.4331415462260513e-5,
    -0.00020748431511424012,
    -0.0007816642995623505,
    -0.0004936426901285409,
    0.006215006362949199,
    0.033723366855315975,
    0.10838723484566723,
    0.26549639598807706,
    0.5361139535729115,
    0.9257087138588673,
    1.394819673379119,
    1.8562864992055401,
    2.1978589365315413,
];

const I: Complex64 = Complex64::new(0.0, 1.0);

/// The even/odd split of p(Z) = Σ aₙ Zⁿ⁻¹: p(Z) = E(Z²) + Z·O(Z²), with E and O each by
/// Horner's rule in Z² (two independent chains of 11 steps instead of one of 23), and their
/// derivatives E′ and O′ with respect to Z², by the same Horner steps. `A` holds a_N, …, a₁,
/// the coefficients of Z²³, …, Z⁰, so the odd powers are at the even indices. Returns
/// (E, O, E′, O′). The value-only [`w`] ignores E′ and O′ (the compiler drops their chains,
/// which do not feed E or O).
#[inline]
fn halves(big_z: Complex64) -> (Complex64, Complex64, Complex64, Complex64) {
    let zz = big_z * big_z;
    let zero = Complex64::new(0.0, 0.0);
    let (mut e, mut de) = (Complex64::new(A[1], 0.0), zero);
    let (mut o, mut d_o) = (Complex64::new(A[0], 0.0), zero);
    for j in (2..N).step_by(2) {
        d_o = d_o * zz + o;
        o = o * zz + A[j];
        de = de * zz + e;
        e = e * zz + A[j + 1];
    }
    (e, o, de, d_o)
}

/// w(z) ≈ 2 p(Z)/(L − iz)² + 1/(√π (L − iz)), Z = (L + iz)/(L − iz), p(Z) = Σ aₙ Zⁿ⁻¹, and
/// (when `DERIVATIVE`; otherwise 0) its derivative. p and p′ use the even/odd split of
/// [`halves`]: p′(Z) = O + 2Z (E′ + Z O′). The value is the same arithmetic in both
/// instantiations, so it is bitwise equal.
#[inline]
pub(crate) fn w<const DERIVATIVE: bool>(z: Complex64) -> (Complex64, Complex64) {
    let inv = (L - I * z).inv();
    let big_z = (L + I * z) * inv;
    let (e, o, de, d_o) = halves(big_z);
    let p = e + big_z * o;
    let inv2 = inv * inv;
    let w = 2.0 * p * inv2 + FRAC_1_SQRT_PI * inv;
    if !DERIVATIVE {
        return (w, Complex64::new(0.0, 0.0));
    }
    let dp = o + 2.0 * big_z * (de + big_z * d_o);
    let dz = 2.0 * I * L * inv2; // dZ/dz
    let dw = 2.0 * dp * dz * inv2 + 4.0 * I * p * inv2 * inv + I * FRAC_1_SQRT_PI * inv2;
    (w, dw)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The coefficients agree with an f64 evaluation of the same discrete Fourier formula.
    #[test]
    fn coefficients_follow_from_the_formula() {
        let m = 2 * N;
        let f = |k: usize| {
            let t = L * (std::f64::consts::PI * k as f64 / (2 * m) as f64).tan();
            (-t * t).exp() * (L * L + t * t)
        };
        for n in 1..=N {
            let sum: f64 = (1..m)
                .map(|k| f(k) * (std::f64::consts::PI * (k * n) as f64 / m as f64).cos())
                .sum();
            let a = (f(0) + 2.0 * sum) / (2 * m) as f64;
            assert!((a - A[N - n]).abs() <= 1e-13, "a_{n}: {a} vs {}", A[N - n]);
        }
        assert!((L - (N as f64 / std::f64::consts::SQRT_2).sqrt()).abs() <= 1e-15 * L);
    }
}
````

In `absrbrs/src/faddeeva/fast/mod.rs`, replace

````rust
use num_complex::Complex64;

use super::cf::{gauss_cf, gauss_cf_value, laplace_cf, laplace_cf_value};
use super::{FRAC_1_SQRT_PI, Kernel};

````

with

````rust
use num_complex::Complex64;

use super::cf::{gauss_cf, laplace_cf};
use super::{FRAC_1_SQRT_PI, Kernel};

````

In `absrbrs/src/faddeeva/fast/mod.rs`, replace

````rust
/// imaginary part is −K_y, not ∂ Im w/∂x.
pub(crate) fn w_and_derivative(z: Complex64) -> (Complex64, Complex64) {
    let (x, y) = (z.re, z.im);
    let (region, r) = region(x, y);
    match region {
        Region::GaussCf5 => gauss_cf(z, 5),
        Region::Lorentzian => lorentzian(x, y, r),
        Region::Humlicek1 => humlicek_1(x, y),
        Region::Cf2 => laplace_cf(z, 2),
        Region::Cf3 => laplace_cf(z, 3),
        Region::Cf4 => laplace_cf(z, 4),
        Region::Taylor3 => taylor::w_and_derivative(x, y),
        Region::Weideman24 => weideman::w_and_derivative(z),
    }
}

/// K = Re w for Re z ≥ 0 and Im z ≥ 0, without the derivative. Each region uses the
/// arithmetic of [`w_and_derivative`] for the value, so the result is bitwise equal to its
/// Re w (the value-only kernel of the phase 1c-i design: every region is of the bitwise kind).
pub(crate) fn k(x: f64, y: f64) -> f64 {
    let z = Complex64::new(x, y);
    let (region, r) = region(x, y);
    match region {
        Region::GaussCf5 => gauss_cf_value(z, 5).re,
        Region::Lorentzian => lorentzian_k(y, r),
        Region::Humlicek1 => humlicek_1_k(x, y),
        Region::Cf2 => laplace_cf_value(z, 2).re,
        Region::Cf3 => laplace_cf_value(z, 3).re,
        Region::Cf4 => laplace_cf_value(z, 4).re,
        Region::Taylor3 => taylor::w(x, y).re,
        Region::Weideman24 => weideman::w(z).re,
    }
}

/// Calls `f(i, K)` for each x = `xs[i]` (all in `region` at y once reflected to |x|), with K by
/// that region's arithmetic in [`k`]: bitwise equal to `faddeeva::kernel_value(x, y, Fast)` for
/// y ≥ 0 (already `+ 0.0`). The loop runs one formula, without per-point classification.
pub(crate) fn values_in_region(
    region: Region,
````

with

````rust
/// imaginary part is −K_y, not ∂ Im w/∂x.
pub(crate) fn w_and_derivative(z: Complex64) -> (Complex64, Complex64) {
    w::<true>(z)
}

/// K = Re w for Re z ≥ 0 and Im z ≥ 0, without the derivative: the value of the same code as
/// [`w_and_derivative`], so the result is bitwise equal to its Re w by construction (the
/// value-only kernel of the phase 1c-i design).
pub(crate) fn k(x: f64, y: f64) -> f64 {
    w::<false>(Complex64::new(x, y)).0.re
}

/// w(z) and (when `DERIVATIVE`; otherwise 0) w′(z) for Re z ≥ 0 and Im z ≥ 0, by the method of
/// [`region`]: the one implementation behind [`w_and_derivative`] and [`k`].
#[inline]
fn w<const DERIVATIVE: bool>(z: Complex64) -> (Complex64, Complex64) {
    let (x, y) = (z.re, z.im);
    let (region, r) = region(x, y);
    match region {
        Region::GaussCf5 => gauss_cf::<DERIVATIVE>(z, 5),
        Region::Lorentzian => lorentzian::<DERIVATIVE>(x, y, r),
        Region::Humlicek1 => humlicek_1::<DERIVATIVE>(x, y),
        Region::Cf2 => laplace_cf::<DERIVATIVE>(z, 2),
        Region::Cf3 => laplace_cf::<DERIVATIVE>(z, 3),
        Region::Cf4 => laplace_cf::<DERIVATIVE>(z, 4),
        Region::Taylor3 => taylor::w::<DERIVATIVE>(x, y),
        Region::Weideman24 => weideman::w::<DERIVATIVE>(z),
    }
}

/// Calls `f(i, K)` for each x = `xs[i]` (all in `region` at y once reflected to |x|), with K by
/// that region's formula without its derivative: bitwise equal to
/// `faddeeva::kernel_value(x, y, Fast)` for y ≥ 0 (already `+ 0.0`). The loop runs one formula,
/// without per-point classification.
///
/// The loop is spelled out here and in [`triplets_in_region`] (the formulas are not): one
/// loop shared by both, generic over the derivative, made the engine's O₂ values path 19%
/// slower (phase 1c-ii, Task 1).
pub(crate) fn values_in_region(
    region: Region,
````

In `absrbrs/src/faddeeva/fast/mod.rs`, replace

````rust
) {
    macro_rules! each {
        (|$a:ident| $k:expr) => {
            for (i, x) in xs.enumerate() {
                let $a = if x < 0.0 { -x } else { x };
                f(i, $k);
            }
        };
    }
    match region {
        Region::GaussCf5 => each!(|a| gauss_cf_value(Complex64::new(a, y), 5).re),
        Region::Lorentzian => each!(|a| lorentzian_k(y, a.hypot(y))),
        Region::Humlicek1 => each!(|a| humlicek_1_k(a, y)),
        Region::Cf2 => each!(|a| laplace_cf_value(Complex64::new(a, y), 2).re),
        Region::Cf3 => each!(|a| laplace_cf_value(Complex64::new(a, y), 3).re),
        Region::Cf4 => each!(|a| laplace_cf_value(Complex64::new(a, y), 4).re),
        Region::Taylor3 => each!(|a| taylor::w(a, y).re),
        Region::Weideman24 => each!(|a| weideman::w(Complex64::new(a, y)).re),
    }
}

/// Calls `f(i, x, triplet)` for each x = `xs[i]` (all in `region` at y once reflected to |x|),
/// with the triplet by that region's arithmetic in [`w_and_derivative`]: bitwise equal to
/// `faddeeva::kernel(x, y, Fast)` for y ≥ 0 (already `+ 0.0`).
pub(crate) fn triplets_in_region(
    region: Region,
````

with

````rust
) {
    macro_rules! each {
        (|$a:ident| $w:expr) => {
            for (i, x) in xs.enumerate() {
                let $a = if x < 0.0 { -x } else { x };
                let (w, _): (Complex64, Complex64) = $w;
                f(i, w.re);
            }
        };
    }
    match region {
        Region::GaussCf5 => each!(|a| gauss_cf::<false>(Complex64::new(a, y), 5)),
        Region::Lorentzian => each!(|a| lorentzian::<false>(a, y, a.hypot(y))),
        Region::Humlicek1 => each!(|a| humlicek_1::<false>(a, y)),
        Region::Cf2 => each!(|a| laplace_cf::<false>(Complex64::new(a, y), 2)),
        Region::Cf3 => each!(|a| laplace_cf::<false>(Complex64::new(a, y), 3)),
        Region::Cf4 => each!(|a| laplace_cf::<false>(Complex64::new(a, y), 4)),
        Region::Taylor3 => each!(|a| taylor::w::<false>(a, y)),
        Region::Weideman24 => each!(|a| weideman::w::<false>(Complex64::new(a, y))),
    }
}

/// Calls `f(i, x, triplet)` for each x = `xs[i]` (all in `region` at y once reflected to |x|),
/// with the triplet by that region's formula: bitwise equal to `faddeeva::kernel(x, y, Fast)`
/// for y ≥ 0 (already `+ 0.0`).
pub(crate) fn triplets_in_region(
    region: Region,
````

In `absrbrs/src/faddeeva/fast/mod.rs`, replace

````rust
    }
    match region {
        Region::GaussCf5 => each!(|a| gauss_cf(Complex64::new(a, y), 5)),
        Region::Lorentzian => each!(|a| lorentzian(a, y, a.hypot(y))),
        Region::Humlicek1 => each!(|a| humlicek_1(a, y)),
        Region::Cf2 => each!(|a| laplace_cf(Complex64::new(a, y), 2)),
        Region::Cf3 => each!(|a| laplace_cf(Complex64::new(a, y), 3)),
        Region::Cf4 => each!(|a| laplace_cf(Complex64::new(a, y), 4)),
        Region::Taylor3 => each!(|a| taylor::w_and_derivative(a, y)),
        Region::Weideman24 => each!(|a| weideman::w_and_derivative(Complex64::new(a, y))),
    }
}

/// Re w of [`lorentzian`]: (y/r)·(1/(√π r)).
fn lorentzian_k(y: f64, r: f64) -> f64 {
    (y / r) * (FRAC_1_SQRT_PI / r)
}

/// Re w of [`humlicek_1`]: y(x² + y² + ½)/(√π |D|²).
fn humlicek_1_k(x: f64, y: f64) -> f64 {
    let r2 = x * x + y * y;
    let a = (x - y) * (x + y) - 0.5;
    let b = 2.0 * x * y;
    let d2 = a * a + b * b;
    y * (r2 + 0.5) * (FRAC_1_SQRT_PI / d2)
}

/// Depth 0: w = i/(√π z), w′ = −i/(√π z²). With r = |z|, c = x/r and s = y/r:
/// w = (s + ic)/(√π r) and w′ = −(2cs + i(c − s)(c + s))/(√π r²), dividing by r twice so that
/// nothing overflows for |z| up to f64::MAX.
fn lorentzian(x: f64, y: f64, r: f64) -> (Complex64, Complex64) {
    let (c, s) = (x / r, y / r);
    let k = FRAC_1_SQRT_PI / r;
    let k2 = k / r;
    (
        Complex64::new(s * k, c * k),
        Complex64::new(-2.0 * c * s * k2, -(c - s) * (c + s) * k2),
    )
}

/// Depth 1 (Humlíček's region I): w = (i/√π) z/D with D = z² − ½, w′ = (i/√π)(−z² − ½)/D².
/// With a = (x − y)(x + y) − ½ and b = 2xy: Re w = y(x² + y² + ½)/(√π |D|²) and
/// Im w = x(x² + y² − ½)/(√π |D|²), without cancellation.
fn humlicek_1(x: f64, y: f64) -> (Complex64, Complex64) {
    let r2 = x * x + y * y;
    let a = (x - y) * (x + y) - 0.5;
````

with

````rust
    }
    match region {
        Region::GaussCf5 => each!(|a| gauss_cf::<true>(Complex64::new(a, y), 5)),
        Region::Lorentzian => each!(|a| lorentzian::<true>(a, y, a.hypot(y))),
        Region::Humlicek1 => each!(|a| humlicek_1::<true>(a, y)),
        Region::Cf2 => each!(|a| laplace_cf::<true>(Complex64::new(a, y), 2)),
        Region::Cf3 => each!(|a| laplace_cf::<true>(Complex64::new(a, y), 3)),
        Region::Cf4 => each!(|a| laplace_cf::<true>(Complex64::new(a, y), 4)),
        Region::Taylor3 => each!(|a| taylor::w::<true>(a, y)),
        Region::Weideman24 => each!(|a| weideman::w::<true>(Complex64::new(a, y))),
    }
}

/// Depth 0: w = i/(√π z), and (when `DERIVATIVE`; otherwise 0) w′ = −i/(√π z²). With r = |z|,
/// c = x/r and s = y/r: w = (s + ic)/(√π r) and w′ = −(2cs + i(c − s)(c + s))/(√π r²),
/// dividing by r twice so that nothing overflows for |z| up to f64::MAX.
#[inline]
fn lorentzian<const DERIVATIVE: bool>(x: f64, y: f64, r: f64) -> (Complex64, Complex64) {
    let (c, s) = (x / r, y / r);
    let k = FRAC_1_SQRT_PI / r;
    let w = Complex64::new(s * k, c * k);
    if !DERIVATIVE {
        return (w, Complex64::new(0.0, 0.0));
    }
    let k2 = k / r;
    (
        w,
        Complex64::new(-2.0 * c * s * k2, -(c - s) * (c + s) * k2),
    )
}

/// Depth 1 (Humlíček's region I): w = (i/√π) z/D with D = z² − ½, and (when `DERIVATIVE`;
/// otherwise 0) w′ = (i/√π)(−z² − ½)/D². With a = (x − y)(x + y) − ½ and b = 2xy:
/// Re w = y(x² + y² + ½)/(√π |D|²) and Im w = x(x² + y² − ½)/(√π |D|²), without cancellation.
#[inline]
fn humlicek_1<const DERIVATIVE: bool>(x: f64, y: f64) -> (Complex64, Complex64) {
    let r2 = x * x + y * y;
    let a = (x - y) * (x + y) - 0.5;
````

In `absrbrs/src/faddeeva/fast/mod.rs`, replace

````rust
    let s = FRAC_1_SQRT_PI / d2;
    let w = Complex64::new(y * (r2 + 0.5) * s, x * (r2 - 0.5) * s);
    // w′ = (i/√π) n conj(D)² / |D|⁴, n = −z² − ½ = (−a − 1, −b).
    let (nr, ni) = (-a - 1.0, -b);
````

with

````rust
    let s = FRAC_1_SQRT_PI / d2;
    let w = Complex64::new(y * (r2 + 0.5) * s, x * (r2 - 0.5) * s);
    if !DERIVATIVE {
        return (w, Complex64::new(0.0, 0.0));
    }
    // w′ = (i/√π) n conj(D)² / |D|⁴, n = −z² − ½ = (−a − 1, −b).
    let (nr, ni) = (-a - 1.0, -b);
````

In `absrbrs/src/faddeeva/fast/mod.rs`, replace

````rust
        ] {
            let z = Complex64::new(x, y);
            for (depth, (w, dw)) in [(0, lorentzian(x, y, x.hypot(y))), (1, humlicek_1(x, y))] {
                let (wc, dwc) = laplace_cf(z, depth);
                assert!(
                    (w.re - wc.re).abs() <= 1e-14 * wc.re.abs().max(f64::MIN_POSITIVE),
````

with

````rust
        ] {
            let z = Complex64::new(x, y);
            let real_forms = [
                (0, lorentzian::<true>(x, y, x.hypot(y))),
                (1, humlicek_1::<true>(x, y)),
            ];
            for (depth, (w, dw)) in real_forms {
                let (wc, dwc) = laplace_cf::<true>(z, depth);
                assert!(
                    (w.re - wc.re).abs() <= 1e-14 * wc.re.abs().max(f64::MIN_POSITIVE),
````

In `absrbrs/src/faddeeva/accurate/mod.rs`, replace

````rust
    let w = w::w(z);
    let dw = if z.re >= 6.0 && z.im <= 0.1 {
        gauss_cf(z, 16).1
    } else if z.norm() >= 6.0 {
        laplace_cf(z, 20).1
    } else {
        -2.0 * z * w + Complex64::new(0.0, 2.0 * FRAC_1_SQRT_PI)
````

with

````rust
    let w = w::w(z);
    let dw = if z.re >= 6.0 && z.im <= 0.1 {
        gauss_cf::<true>(z, 16).1
    } else if z.norm() >= 6.0 {
        laplace_cf::<true>(z, 20).1
    } else {
        -2.0 * z * w + Complex64::new(0.0, 2.0 * FRAC_1_SQRT_PI)
````

- [ ] **Step 3: Reuse the intensity factor in `line_shape_line_jacobian`**

In `absrbrs/src/state/mod.rs`, replace

````rust
}

/// The intensity factor f = S(T)/S_ref (see the module docs). Shared by [`line_shape`] and the
/// S_ref derivative, so the two agree bitwise.
fn intensity_factor<R: Real>(
    t: R,
````

with

````rust
}

/// The intensity factor f = S(T)/S_ref (see the module docs).
fn intensity_factor<R: Real>(
    t: R,
````

In `absrbrs/src/state/mod.rs`, replace

````rust
    log_q_ratio: R,
) -> LineShape<R> {
    let f = R::from_f64;
    let p = c.pressure / f(ATM);
````

with

````rust
    log_q_ratio: R,
) -> LineShape<R> {
    line_shape_and_intensity(c, l, k, log_q_ratio).0
}

/// [`line_shape`], and the intensity factor f = S(T)/S_ref it used: the S_ref derivative of
/// A is 10⁻⁴ f/(√π σ_D), computed from f itself so that S_ref = 0 works, and taking f from
/// here makes it the same f as in A.
pub(crate) fn line_shape_and_intensity<R: Real>(
    c: &StateCondition<R>,
    l: &LineParameters<R>,
    k: &LineConstants<R>,
    log_q_ratio: R,
) -> (LineShape<R>, R) {
    let f = R::from_f64;
    let p = c.pressure / f(ATM);
````

In `absrbrs/src/state/mod.rs`, replace

````rust
    let gamma =
        ratio.powf(l.n_air) * l.gamma_air * p_air + ratio.powf(n_self) * l.gamma_self * p_self;
    LineShape {
        amplitude: f(FRAC_1E4_SQRT_PI) * l.s_ref * intensity / sigma_d,
        centre: l.nu + line_shift(c, l),
        doppler_width: sigma_d,
        y: gamma / sigma_d,
    }
}

````

with

````rust
    let gamma =
        ratio.powf(l.n_air) * l.gamma_air * p_air + ratio.powf(n_self) * l.gamma_self * p_self;
    let q = LineShape {
        amplitude: f(FRAC_1E4_SQRT_PI) * l.s_ref * intensity / sigma_d,
        centre: l.nu + line_shift(c, l),
        doppler_width: sigma_d,
        y: gamma / sigma_d,
    };
    (q, intensity)
}

````

In `absrbrs/src/state/jacobian.rs`, replace

````rust
use super::{
    ATM, C2, FRAC_1E4_SQRT_PI, LineConstants, LineParameters, LineShape, StateCondition, T_REF,
    intensity_factor, line_shape,
};
use crate::lines::LineField;
````

with

````rust
use super::{
    ATM, C2, FRAC_1E4_SQRT_PI, LineConstants, LineParameters, LineShape, StateCondition, T_REF,
    line_shape_and_intensity,
};
use crate::lines::LineField;
````

In `absrbrs/src/state/jacobian.rs`, replace

````rust
struct Intermediates {
    q: LineShape<f64>,
    t: f64,
    p_atm: f64,
````

with

````rust
struct Intermediates {
    q: LineShape<f64>,
    /// The intensity factor f = S(T)/S_ref of `q`'s amplitude.
    intensity: f64,
    t: f64,
    p_atm: f64,
````

In `absrbrs/src/state/jacobian.rs`, replace

````rust
        p: PartitionRatio,
    ) -> Self {
        let q = line_shape(c, l, k, p.log_q_ratio);
        let t = c.temperature;
        let p_atm = c.pressure / ATM;
````

with

````rust
        p: PartitionRatio,
    ) -> Self {
        let (q, intensity) = line_shape_and_intensity(c, l, k, p.log_q_ratio);
        let t = c.temperature;
        let p_atm = c.pressure / ATM;
````

In `absrbrs/src/state/jacobian.rs`, replace

````rust
        Intermediates {
            q,
            t,
            p_atm,
````

with

````rust
        Intermediates {
            q,
            intensity,
            t,
            p_atm,
````

In `absrbrs/src/state/jacobian.rs`, replace

````rust
    let im = Intermediates::new(c, l, k, p);
    let (q, t) = (im.q, im.t);
    // The amplitude per unit S_ref, computed directly so that S_ref = 0 works.
    let intensity = intensity_factor(t, l, k, p.log_q_ratio);
    let unit_amplitude = FRAC_1E4_SQRT_PI * intensity / q.doppler_width;
    let n_self_tied = l.n_self.is_none();
    let delta_self_tied = l.delta_self.is_none();
````

with

````rust
    let im = Intermediates::new(c, l, k, p);
    let (q, t) = (im.q, im.t);
    // The amplitude per unit S_ref, from the intensity factor of A (so that S_ref = 0 works).
    let unit_amplitude = FRAC_1E4_SQRT_PI * im.intensity / q.doppler_width;
    let n_self_tied = l.n_self.is_none();
    let delta_self_tied = l.delta_self.is_none();
````

- [ ] **Step 4: Check that no bit changed**

Run:
```bash
cargo fmt --all -- --check
ABSRBRS_REQUIRE_REFERENCE_DATA=1 cargo test -p absrbrs
cargo test -p absrbrs --release --test kernel_fingerprint -- --nocapture 2>&1 | grep -E '^(kernel|engine) '
```
Expected: every test passes (the guard tests listed above included), and the four hashes are those of Step 1. If a hash differs, the refactor changed an operation or its order: compare the instantiation with `DERIVATIVE = false` with the removed value-only function line by line.

Then delete the temporary test:

Delete `absrbrs/tests/kernel_fingerprint.rs`.

- [ ] **Step 5: Check the value path's speed**

Run:
```bash
cargo bench -p absrbrs --bench engine -- --quick --baseline task1-before '^engine/(o2|co2)/(values|jacobian)/1t$'
```
Expected: every row within about ±3% of the baseline. In planning (load average about 4): O₂ values +1.6%, O₂ Jacobian +0.2%, CO₂ values −0.3%, CO₂ Jacobian −0.6%. If a row is more than 5% slower, rerun it on an idle machine; if it stays slower, look at the inlining of the region loops (`#[inline]` on the formulas) before committing, and record what you found in the commit message.

- [ ] **Step 6: Run every check**

Run:
```bash
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p absrbrs --no-deps --document-private-items
cargo +1.85.0 check --workspace --lib
```
Expected: all pass, with no warnings.

- [ ] **Step 7: Commit**

```bash
git add absrbrs/src/faddeeva/cf.rs absrbrs/src/faddeeva/fast/mod.rs absrbrs/src/faddeeva/fast/taylor.rs \
    absrbrs/src/faddeeva/fast/weideman.rs absrbrs/src/faddeeva/accurate/mod.rs \
    absrbrs/src/state/mod.rs absrbrs/src/state/jacobian.rs
git commit -m "refactor(faddeeva): one const-generic implementation per formula; reuse the intensity factor

Each value-only/full pair of the Fast tier (continued fractions, Lorentzian,
Humlicek I, Taylor, Weideman) is one function generic over DERIVATIVE, so the
value-only K equals the full kernel's K by construction. The region loops stay
two (a shared one cost 19% on the values path). line_shape_line_jacobian takes
the intensity factor of line_shape instead of recomputing it. Bitwise unchanged:
kernel and engine fingerprints identical before and after.

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 2: Line parameters and the layout of the line block

**Files:**
- Create: `absrbrs/src/engine/params.rs`, `absrbrs/tests/engine_lines.rs`
- Modify: `absrbrs/src/engine/mod.rs`, `absrbrs/src/engine/tile.rs`, `absrbrs/src/lib.rs`

**Interfaces:**
- Consumes: `LineByLine` (Task 1 unchanged), `tile`'s `window(&self, grid, nu0) -> Range<usize>` (made `pub(super)` here, with `candidate_lines`), `engine::validate_grid`, `crate::lines::LineField`, `crate::state::LineParameters`.
- Produces, public (re-exported at the crate root as `absrbrs::{LineParam, LineJacobianLayout}`):
  - `pub struct LineParam` (`Clone`, `Debug`, `PartialEq`) with `pub fn single(line: usize, field: LineField) -> LineParam`, `pub fn scale(field: LineField, lines: impl IntoIterator<Item = usize>) -> LineParam`, `pub fn offset(field: LineField, lines: impl IntoIterator<Item = usize>) -> LineParam` and `pub fn combination(entries: Vec<(usize, LineField, f64)>) -> LineParam`;
  - `pub struct LineJacobianLayout` (`Clone`, `PartialEq`, `Debug`) with `n_params(&self) -> usize`, `n_grid(&self) -> usize`, `segments(&self, param: usize) -> &[Range<usize>]`, `nnz(&self, param: usize) -> usize`, `total_nnz(&self) -> usize`, `value_start(&self, param: usize) -> usize` (for `param` ≤ `n_params()`), `value_range(&self, param: usize, condition: usize) -> Range<usize>` and `values_len(&self, n_conditions: usize) -> Option<usize>`;
  - `LineByLine::list_len(&self) -> usize` and `LineByLine::line_jacobian_layout(&self, grid: &[f64], params: &[LineParam]) -> Result<LineJacobianLayout>`.
- Produces, crate-private (read by Task 3): `LineJacobianLayout::terms: Vec<Term>` (sorted by (line, parameter)) and `LineJacobianLayout::weights: Vec<(LineField, f64)>`; `params::Term { line, param, window_start, k_start, weights: Range<usize> }`; the private `LineByLine::resolve(&self, j: usize, param: &LineParam) -> Result<Vec<(usize, LineField, f64)>>`; the fields `LineByLine::list_index: Vec<usize>` (the list index of each kept line) and `LineByLine::list_len: usize`.

Decisions made here:
- A parameter is resolved against the calculator: line indices are those of the `LineList` given to `LineByLine::new` (its sorted order), culled lines are dropped, a scale's weights are the fields' values (the defaults for absent optional fields), and the entries of one line are kept in field order. Checks, with the parameter named by its index in `params`: every line index below `list_len()`, every weight finite, each (line, field) at most once, at least one entry. The messages are `line parameter {j}: line {l} is out of range for a list of {n} lines`, `line parameter {j}: the weight {w} of line {l}, {field} is not finite`, `line parameter {j}: line {l}, {field} is given twice` and `line parameter {j}: it has no entries`.
- A parameter's segments are the merged union of its lines' windows on the grid (windows that overlap or touch merge). Because the windows start and end in line order, one pass merges them. The block is row-major `[condition][parameter][value]`: per condition it is the compressed-sparse-column form of the n_grid × n_params matrix, with the column pointers `value_start`.
- The size check of the layout step is the overflow of Σ nnz (`InvalidInput`, "the line-parameter block is too large") and of `values_len` (`None`); the binding's `MAX_CROSS_SECTION_VALUES` check comes in Task 8.

- [ ] **Step 1: Write the failing tests**

Create `absrbrs/tests/engine_lines.rs`:

````rust
//! Line-parameter derivatives through the public API: the layout of the line block and the
//! validation of the parameters.

use absrbrs::lines::{LineColumns, LineField, LineList};
use absrbrs::partition::tips2021;
use absrbrs::{Error, LineByLine, LineParam, Options};

/// Six CO₂ (molecule 2) and H₂O (molecule 1) lines near 1000 cm⁻¹, given unsorted. Sorted by ν₀
/// (the indices of a `LineParam`) they are 999.2, 1000.0, 1000.3, 1001.1, 1003.5 and 1012.0
/// cm⁻¹. n_self is absent for lines 2 and 4, δ_self for lines 1, 3 and 4, and δ′_air for lines
/// 2 and 4 (in sorted order).
fn columns() -> LineColumns {
    LineColumns {
        molecule: vec![2, 2, 1, 2, 1, 2],
        isotopologue: vec![1, 2, 1, 1, 2, 1],
        nu: vec![1000.0, 1000.3, 999.2, 1003.5, 1001.1, 1012.0],
        s_ref: vec![1e-20, 3e-22, 2e-21, 5e-21, 7e-23, 4e-20],
        e_lower: vec![100.0, 500.0, 300.0, 50.0, 1200.0, 0.0],
        gamma_air: vec![0.07, 0.065, 0.09, 0.072, 0.08, 0.06],
        gamma_self: vec![0.09, 0.085, 0.4, 0.093, 0.35, 0.08],
        n_air: vec![0.75, 0.7, 0.68, 0.74, 0.65, 0.72],
        delta_air: vec![-0.002, -0.003, -0.01, 0.0, -0.005, -0.001],
        n_self: Some(vec![0.7, f64::NAN, 0.6, f64::NAN, 0.55, 0.7]),
        delta_self: Some(vec![f64::NAN, -0.004, -0.02, f64::NAN, f64::NAN, -0.002]),
        deltap_air: Some(vec![1e-5, f64::NAN, 2e-5, f64::NAN, 0.0, -1e-5]),
    }
}

fn lines() -> LineList {
    LineList::from_columns(columns()).unwrap()
}

/// 2 800 points from 990.00317 cm⁻¹ every 0.0093 cm⁻¹: no point lies within 1e-4 cm⁻¹ of a
/// window edge ν₀ ± 5 of `lines()` (see `no_grid_point_is_near_a_window_edge`), so that small
/// steps in ν₀ move no point across an edge.
fn grid() -> Vec<f64> {
    (0..2800)
        .map(|i| 990.00317 + 0.0093 * f64::from(i))
        .collect()
}

const CUTOFF: f64 = 5.0;

fn calculator(options: Options) -> LineByLine {
    LineByLine::new(&lines(), tips2021(), options.with_cutoff(CUTOFF)).unwrap()
}

/// The grid indices of a window: ν₀ − W ≤ ν < ν₀ + W.
fn window(grid: &[f64], nu0: f64) -> std::ops::Range<usize> {
    let a = grid.iter().position(|&nu| nu >= nu0 - CUTOFF);
    let b = grid.iter().position(|&nu| nu >= nu0 + CUTOFF);
    let a = a.unwrap_or(grid.len());
    a..b.unwrap_or(grid.len()).max(a)
}

/// `f` must fail with `InvalidInput` whose message contains `needle`.
fn invalid<T: std::fmt::Debug>(result: absrbrs::Result<T>, needle: &str) {
    match result {
        Err(Error::InvalidInput(message)) => {
            assert!(message.contains(needle), "{message:?} lacks {needle:?}")
        }
        other => panic!("expected InvalidInput containing {needle:?}, got {other:?}"),
    }
}

#[test]
fn no_grid_point_is_near_a_window_edge() {
    let nu = lines().column(LineField::Nu).unwrap().to_vec();
    for g in grid() {
        for n in &nu {
            for edge in [n - CUTOFF, n + CUTOFF] {
                assert!((g - edge).abs() > 1e-4, "{g} is near the edge {edge}");
            }
        }
    }
}

#[test]
fn a_single_line_parameter_covers_its_window() {
    let lbl = calculator(Options::default());
    let grid = grid();
    let nu = lines().column(LineField::Nu).unwrap().to_vec();
    assert_eq!(lbl.list_len(), 6);
    for (k, &nu0) in nu.iter().enumerate() {
        let layout = lbl
            .line_jacobian_layout(&grid, &[LineParam::single(k, LineField::SRef)])
            .unwrap();
        let w = window(&grid, nu0);
        assert_eq!(layout.n_params(), 1);
        assert_eq!(layout.n_grid(), grid.len());
        assert_eq!(layout.segments(0), std::slice::from_ref(&w), "line {k}");
        assert_eq!(layout.nnz(0), w.len());
        assert_eq!(layout.total_nnz(), w.len());
        assert_eq!((layout.value_start(0), layout.value_start(1)), (0, w.len()));
    }
}

#[test]
fn overlapping_windows_merge_and_separate_ones_do_not() {
    let lbl = calculator(Options::default());
    let grid = grid();
    let nu = lines().column(LineField::Nu).unwrap().to_vec();
    // The windows of lines 0–4 (999.2 to 1003.5 cm⁻¹) overlap, and line 5's window (from 1007)
    // overlaps line 4's (to 1008.5): all six merge into one segment. Lines 0 and 5 alone
    // (windows to 1004.2 and from 1007) give two.
    let all = LineParam::scale(LineField::GammaAir, 0..6);
    let apart = LineParam::offset(LineField::Nu, [0, 5]);
    let layout = lbl.line_jacobian_layout(&grid, &[all, apart]).unwrap();
    let union = window(&grid, nu[0]).start..window(&grid, nu[5]).end;
    assert_eq!(layout.segments(0), std::slice::from_ref(&union));
    assert_eq!(
        layout.segments(1),
        [window(&grid, nu[0]), window(&grid, nu[5])]
    );
    let nnz = union.len() + window(&grid, nu[0]).len() + window(&grid, nu[5]).len();
    assert_eq!(layout.total_nnz(), nnz);
    assert_eq!(layout.value_start(1), union.len());
    // `[condition][parameter][value]`.
    assert_eq!(layout.value_range(1, 2), 2 * nnz + union.len()..3 * nnz);
    assert_eq!(layout.values_len(3), Some(3 * nnz));
    assert_eq!(layout.values_len(usize::MAX), None);
}

#[test]
fn culled_lines_and_lines_off_the_grid_have_no_segments() {
    // S_ref ≥ 2e-21 keeps 999.2, 1000.0, 1003.5 and 1012.0 (sorted 0, 1, 4, 5).
    let culled = calculator(Options::default().with_cull_below(Some(2e-21)));
    assert_eq!((culled.len(), culled.list_len()), (4, 6));
    let grid = grid();
    let layout = culled
        .line_jacobian_layout(&grid, &[LineParam::single(2, LineField::Nu)])
        .unwrap();
    assert!(layout.segments(0).is_empty() && layout.total_nnz() == 0);
    // A grid far from every line.
    let far: Vec<f64> = (0..100).map(|i| 2000.0 + f64::from(i)).collect();
    let lbl = calculator(Options::default());
    let layout = lbl
        .line_jacobian_layout(&far, &[LineParam::scale(LineField::SRef, 0..6)])
        .unwrap();
    assert!(layout.segments(0).is_empty());
    assert_eq!(layout.values_len(5), Some(0));
    // No parameters, and an empty grid.
    let layout = lbl.line_jacobian_layout(&grid, &[]).unwrap();
    assert_eq!((layout.n_params(), layout.total_nnz()), (0, 0));
    let layout = lbl
        .line_jacobian_layout(&[], &[LineParam::single(0, LineField::Nu)])
        .unwrap();
    assert_eq!((layout.n_grid(), layout.total_nnz()), (0, 0));
}

#[test]
fn invalid_parameters_and_grids_are_rejected() {
    let lbl = calculator(Options::default());
    let grid = grid();
    let ok = LineParam::single(0, LineField::Nu);
    let cases = [
        (
            LineParam::single(6, LineField::SRef),
            "line parameter 1: line 6 is out of range for a list of 6 lines",
        ),
        (
            LineParam::scale(LineField::SRef, [0, 9]),
            "line 9 is out of range",
        ),
        (
            LineParam::combination(vec![(0, LineField::NAir, f64::NAN)]),
            "the weight NaN of line 0, n_air is not finite",
        ),
        (
            LineParam::combination(vec![(1, LineField::NAir, f64::INFINITY)]),
            "is not finite",
        ),
        (
            LineParam::combination(vec![]),
            "line parameter 1: it has no entries",
        ),
        (LineParam::offset(LineField::Nu, []), "it has no entries"),
        (
            LineParam::offset(LineField::Nu, [3, 1, 3]),
            "line 3, nu is given twice",
        ),
        (
            LineParam::combination(vec![
                (2, LineField::NSelf, 1.0),
                (2, LineField::NAir, 1.0),
                (2, LineField::NSelf, -1.0),
            ]),
            "line 2, n_self is given twice",
        ),
    ];
    for (param, needle) in cases {
        invalid(
            lbl.line_jacobian_layout(&grid, &[ok.clone(), param]),
            needle,
        );
    }
    // One field of a line may be combined with other fields of it, and with the same field of
    // other lines.
    let mixed = LineParam::combination(vec![
        (2, LineField::NSelf, 1.0),
        (2, LineField::NAir, 1.0),
        (3, LineField::NSelf, -1.0),
    ]);
    assert!(lbl.line_jacobian_layout(&grid, &[mixed]).is_ok());
    invalid(
        lbl.line_jacobian_layout(&[1000.0, 999.0], std::slice::from_ref(&ok)),
        "not strictly increasing",
    );
    invalid(lbl.line_jacobian_layout(&[f64::NAN], &[ok]), "not finite");
}
````

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -p absrbrs --test engine_lines`
Expected: FAIL to compile: `unresolved import absrbrs::LineParam` (and `no method named line_jacobian_layout`, `list_len`).

- [ ] **Step 3: Implement the parameters and the layout**

Create `absrbrs/src/engine/params.rs`:

````rust
//! Line parameters (the phase 1c-ii design, §2) and the window-sparse layout of their Jacobian
//! block (§3).
//!
//! A line parameter θ is a sparse linear combination of per-line fields,
//! ∂σ/∂θ = Σ₍ₗ,f₎ w₍ₗ,f₎ ∂σ/∂p₍ₗ,f₎, with lines named by their index in the [`LineList`] the
//! calculator was built from. Its derivative is non-zero only on the windows of its lines, which
//! do not depend on the condition: the layout stores it on the merged union of those windows.
//!
//! [`LineList`]: crate::lines::LineList

use std::fmt;
use std::ops::Range;

use super::{LineByLine, validate_grid};
use crate::lines::LineField;
use crate::state::LineParameters;
use crate::{Error, Result};

/// A line parameter θ: a sparse linear combination of per-line fields,
/// ∂σ/∂θ = Σ₍ₗ,f₎ w₍ₗ,f₎ ∂σ/∂p₍ₗ,f₎.
///
/// A line is named by its index in the [`LineList`](crate::lines::LineList) given to
/// [`LineByLine::new`] (its sorted order); lines removed by culling contribute zero. Every
/// [`LineField`] can be differentiated. An optional field follows the defaults of the line
/// state: with n_self absent, ∂/∂n_air includes the self term and ∂/∂n_self is the partial at
/// n_self = n_air (likewise δ_self and δ_air; an absent δ′_air is 0).
///
/// The parameters are checked against a calculator when they are used
/// ([`LineByLine::line_jacobian_layout`], and `LineByLine::cross_section_jacobian`): every
/// line index must be in range, every weight finite, each (line, field) may appear once, and a
/// parameter needs at least one entry.
///
/// ```
/// use absrbrs::LineParam;
/// use absrbrs::lines::LineField;
/// let s = LineParam::single(10, LineField::SRef); // ∂σ/∂S_ref of line 10
/// let g = LineParam::scale(LineField::GammaAir, 0..100); // γ_air of lines 0–99 scaled by s, at s = 1
/// let d = LineParam::offset(LineField::Nu, [3, 4]); // ν₀ of lines 3 and 4 moved together
/// let c = LineParam::combination(vec![(10, LineField::NAir, 1.0), (11, LineField::NAir, 0.5)]);
/// # let _ = (s, g, d, c);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct LineParam {
    kind: Kind,
}

#[derive(Clone, Debug, PartialEq)]
enum Kind {
    /// Explicit (line, field, weight) entries.
    Combination(Vec<(usize, LineField, f64)>),
    /// A factor s on `field` of `lines`, at s = 1: the weights are the fields' values.
    Scale(LineField, Vec<usize>),
}

impl LineParam {
    /// One field of one line, with weight 1.
    pub fn single(line: usize, field: LineField) -> LineParam {
        LineParam::combination(vec![(line, field, 1.0)])
    }

    /// A multiplicative factor s on `field` over `lines`, evaluated at s = 1: the weights are
    /// the fields' values, those of the defaults for absent optional fields (n_air for n_self,
    /// δ_air for δ_self, 0 for δ′_air).
    pub fn scale(field: LineField, lines: impl IntoIterator<Item = usize>) -> LineParam {
        LineParam {
            kind: Kind::Scale(field, lines.into_iter().collect()),
        }
    }

    /// An additive offset on `field` over `lines`: weights 1.
    pub fn offset(field: LineField, lines: impl IntoIterator<Item = usize>) -> LineParam {
        LineParam::combination(lines.into_iter().map(|l| (l, field, 1.0)).collect())
    }

    /// Explicit (line, field, weight) entries.
    pub fn combination(entries: Vec<(usize, LineField, f64)>) -> LineParam {
        LineParam {
            kind: Kind::Combination(entries),
        }
    }
}

/// The value of `field` for a line, with the defaults of absent optional fields applied.
fn field_value(p: &LineParameters<f64>, field: LineField) -> f64 {
    match field {
        LineField::Nu => p.nu,
        LineField::SRef => p.s_ref,
        LineField::ELower => p.e_lower,
        LineField::GammaAir => p.gamma_air,
        LineField::GammaSelf => p.gamma_self,
        LineField::NAir => p.n_air,
        LineField::NSelf => p.n_self.unwrap_or(p.n_air),
        LineField::DeltaAir => p.delta_air,
        LineField::DeltapAir => p.deltap_air,
        LineField::DeltaSelf => p.delta_self.unwrap_or(p.delta_air),
    }
}

/// One line's part of one parameter: the line, the parameter, where the line's window starts
/// on the grid and in the parameter's values, and its (field, weight) entries.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Term {
    /// The line, an index into `LineByLine::lines` (after culling).
    pub line: usize,
    /// The parameter.
    pub param: usize,
    /// The first grid index of the line's window.
    pub window_start: usize,
    /// The index of `window_start` within the parameter's values (over its segments).
    pub k_start: usize,
    /// The line's (field, weight) entries, an index range into `LineJacobianLayout::weights`,
    /// in field order.
    pub weights: Range<usize>,
}

/// The window-sparse layout of the line-parameter block of a Jacobian on one grid
/// ([`LineByLine::line_jacobian_layout`]).
///
/// Parameter j is non-zero only on its *segments*: the merged union of its lines' windows
/// [ν₀ − W, ν₀ + W) on the grid, as sorted, disjoint ranges of grid indices. Its values for
/// one condition are stored contiguously over its segments (`nnz(j)` of them, in grid order),
/// and the block is row-major `[condition][parameter][value]`: the values of parameter j at
/// condition c are `line_jac[layout.value_range(j, c)]`, and the block holds
/// `values_len(n_conditions)` values. Per condition this is the compressed-sparse-column form
/// of the n_grid × n_params matrix, with the column pointers `value_start`.
#[derive(Clone, PartialEq)]
pub struct LineJacobianLayout {
    n_grid: usize,
    /// The segments of every parameter, in order: parameter j has
    /// `segments[segment_starts[j]..segment_starts[j + 1]]`.
    segments: Vec<Range<usize>>,
    segment_starts: Vec<usize>,
    /// Σ_{k<j} nnz(k), for j = 0 … n_params.
    value_starts: Vec<usize>,
    /// Sorted by (line, parameter).
    pub(crate) terms: Vec<Term>,
    pub(crate) weights: Vec<(LineField, f64)>,
}

impl fmt::Debug for LineJacobianLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LineJacobianLayout")
            .field("n_grid", &self.n_grid)
            .field("n_params", &self.n_params())
            .field("total_nnz", &self.total_nnz())
            .finish_non_exhaustive()
    }
}

impl LineJacobianLayout {
    /// The number of parameters.
    pub fn n_params(&self) -> usize {
        self.value_starts.len() - 1
    }

    /// The number of grid points of the grid the layout was built on.
    pub fn n_grid(&self) -> usize {
        self.n_grid
    }

    /// The segments of parameter `param`: sorted, disjoint ranges of grid indices (empty when
    /// none of its lines reaches the grid).
    ///
    /// # Panics
    ///
    /// If `param >= self.n_params()`.
    pub fn segments(&self, param: usize) -> &[Range<usize>] {
        &self.segments[self.segment_starts[param]..self.segment_starts[param + 1]]
    }

    /// The number of values of parameter `param` per condition: the total length of its
    /// segments.
    ///
    /// # Panics
    ///
    /// If `param >= self.n_params()`.
    pub fn nnz(&self, param: usize) -> usize {
        self.value_starts[param + 1] - self.value_starts[param]
    }

    /// Σⱼ nnz(j): the number of values per condition.
    pub fn total_nnz(&self) -> usize {
        self.value_starts[self.n_params()]
    }

    /// Where the values of parameter `param` start within a condition's values: Σ_{k<param}
    /// nnz(k), for `param` up to `n_params()` (the compressed-sparse-column pointers).
    ///
    /// # Panics
    ///
    /// If `param > self.n_params()`.
    pub fn value_start(&self, param: usize) -> usize {
        self.value_starts[param]
    }

    /// The values of parameter `param` at condition `condition` in the block:
    /// `condition · total_nnz() + value_start(param)`, `nnz(param)` long.
    ///
    /// # Panics
    ///
    /// If `param >= self.n_params()`, or if the start overflows `usize`.
    pub fn value_range(&self, param: usize, condition: usize) -> Range<usize> {
        let start = condition * self.total_nnz() + self.value_starts[param];
        start..start + self.nnz(param)
    }

    /// The length of the block for `n_conditions` conditions, `n_conditions · total_nnz()`, or
    /// `None` if it overflows `usize`.
    pub fn values_len(&self, n_conditions: usize) -> Option<usize> {
        n_conditions.checked_mul(self.total_nnz())
    }
}

/// The resolved entries of one parameter: (line after culling, field, weight), sorted by
/// (line, field).
type Resolved = Vec<(usize, LineField, f64)>;

impl LineByLine {
    /// The number of lines of the list the calculator was built from, before culling: the
    /// range of the line indices of a [`LineParam`], and the length of the arrays of a
    /// `LineGradient`.
    pub fn list_len(&self) -> usize {
        self.list_len
    }

    /// The layout of the line-parameter block of `cross_section_jacobian` on `grid` for the
    /// parameters `params` (see [`LineJacobianLayout`]): use it to size and read `line_jac`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if the grid is not finite and strictly increasing, or if a
    /// parameter is invalid: a line index out of range ([`list_len`](Self::list_len)), a
    /// weight that is not finite, a (line, field) given twice, or no entry at all. The message
    /// names the parameter by its index in `params`.
    pub fn line_jacobian_layout(
        &self,
        grid: &[f64],
        params: &[LineParam],
    ) -> Result<LineJacobianLayout> {
        validate_grid(grid)?;
        let resolved = params
            .iter()
            .enumerate()
            .map(|(j, p)| self.resolve(j, p))
            .collect::<Result<Vec<_>>>()?;
        let mut segments: Vec<Range<usize>> = Vec::new();
        let mut segment_starts = vec![0];
        let mut value_starts = vec![0usize];
        let mut terms = Vec::new();
        let mut weights = Vec::new();
        for (j, entries) in resolved.iter().enumerate() {
            let first = segments.len();
            // The lines of the parameter, each with its window and its entries.
            let mut lines: Vec<(usize, Range<usize>, Range<usize>)> = Vec::new();
            let mut e = 0;
            while e < entries.len() {
                let line = entries[e].0;
                let end = e + entries[e..].partition_point(|x| x.0 == line);
                let window = self.window(grid, self.lines[line].params.nu);
                if !window.is_empty() {
                    let w = weights.len();
                    weights.extend(entries[e..end].iter().map(|&(_, f, v)| (f, v)));
                    lines.push((line, window, w..weights.len()));
                }
                e = end;
            }
            // The windows start (and end) in line order, so merging needs one pass.
            for (_, window, _) in &lines {
                match segments[first..].last_mut() {
                    Some(last) if window.start <= last.end => last.end = last.end.max(window.end),
                    _ => segments.push(window.clone()),
                }
            }
            let mut k = 0usize;
            let mut seg = first;
            for (line, window, w) in lines {
                while segments[seg].end <= window.start {
                    k += segments[seg].len();
                    seg += 1;
                }
                terms.push(Term {
                    line,
                    param: j,
                    window_start: window.start,
                    k_start: k + (window.start - segments[seg].start),
                    weights: w,
                });
            }
            let nnz: usize = segments[first..].iter().map(Range::len).sum();
            let total = value_starts[j].checked_add(nnz).ok_or_else(|| {
                Error::InvalidInput("the line-parameter block is too large".to_owned())
            })?;
            segment_starts.push(segments.len());
            value_starts.push(total);
        }
        terms.sort_by_key(|t| (t.line, t.param));
        Ok(LineJacobianLayout {
            n_grid: grid.len(),
            segments,
            segment_starts,
            value_starts,
            terms,
            weights,
        })
    }

    /// The entries of parameter `j` on the kept lines, checked and sorted by (line, field).
    fn resolve(&self, j: usize, param: &LineParam) -> Result<Resolved> {
        let bad = |what: String| Error::InvalidInput(format!("line parameter {j}: {what}"));
        let entries: Vec<(usize, LineField, f64)> = match &param.kind {
            Kind::Combination(entries) => entries.clone(),
            Kind::Scale(field, lines) => lines.iter().map(|&l| (l, *field, f64::NAN)).collect(),
        };
        if entries.is_empty() {
            return Err(bad("it has no entries".to_owned()));
        }
        let mut seen = Vec::with_capacity(entries.len());
        let mut resolved = Vec::with_capacity(entries.len());
        for (line, field, weight) in entries {
            if line >= self.list_len {
                return Err(bad(format!(
                    "line {line} is out of range for a list of {} lines",
                    self.list_len
                )));
            }
            let scaled = matches!(param.kind, Kind::Scale(..));
            if !scaled && !weight.is_finite() {
                return Err(bad(format!(
                    "the weight {weight} of line {line}, {} is not finite",
                    field.name()
                )));
            }
            seen.push((line, field));
            // A culled line contributes nothing.
            let Ok(kept) = self.list_index.binary_search(&line) else {
                continue;
            };
            let weight = if scaled {
                field_value(&self.lines[kept].params, field)
            } else {
                weight
            };
            resolved.push((kept, field, weight));
        }
        seen.sort_unstable();
        if let Some(w) = seen.windows(2).find(|w| w[0] == w[1]) {
            return Err(bad(format!(
                "line {}, {} is given twice",
                w[0].0,
                w[0].1.name()
            )));
        }
        resolved.sort_by_key(|&(line, field, _)| (line, field));
        Ok(resolved)
    }
}
````

In `absrbrs/src/engine/mod.rs`, replace

````rust
//! ν₀′. The window does not depend on the state, so σ is smooth in T, p and VMR.

mod tile;

````

with

````rust
//! ν₀′. The window does not depend on the state, so σ is smooth in T, p and VMR.

mod params;
mod tile;

````

In `absrbrs/src/engine/mod.rs`, replace

````rust
use rayon::ThreadPool;

pub use tile::TILE;

````

with

````rust
use rayon::ThreadPool;

pub use params::{LineJacobianLayout, LineParam};
pub use tile::TILE;

````

In `absrbrs/src/engine/mod.rs`, replace

````rust
    nu: Vec<f64>,
    lines: Vec<EngineLine>,
}

````

with

````rust
    nu: Vec<f64>,
    lines: Vec<EngineLine>,
    /// The index of each of `lines` in the list it came from (increasing).
    list_index: Vec<usize>,
    /// The length of that list, before culling.
    list_len: usize,
}

````

In `absrbrs/src/engine/mod.rs`, replace

````rust
        let mut kept = Vec::new();
        let mut nu = Vec::new();
        for i in 0..lines.len() {
            if options
````

with

````rust
        let mut kept = Vec::new();
        let mut nu = Vec::new();
        let mut list_index = Vec::new();
        for i in 0..lines.len() {
            if options
````

In `absrbrs/src/engine/mod.rs`, replace

````rust
            };
            nu.push(params.nu);
            kept.push(EngineLine {
                params,
````

with

````rust
            };
            nu.push(params.nu);
            list_index.push(i);
            kept.push(EngineLine {
                params,
````

In `absrbrs/src/engine/mod.rs`, replace

````rust
            nu,
            lines: kept,
        })
    }
````

with

````rust
            nu,
            lines: kept,
            list_index,
            list_len: lines.len(),
        })
    }
````

In `absrbrs/src/engine/tile.rs`, replace

````rust
    /// The lines whose window can reach a grid point in `grid` (sorted, non-empty): the line
    /// at ν₀ reaches ν when ν₀ − W ≤ ν < ν₀ + W.
    fn candidate_lines(&self, grid: &[f64]) -> Range<usize> {
        let w = self.options.cutoff;
        let (first, last) = (grid[0], grid[grid.len() - 1]);
````

with

````rust
    /// The lines whose window can reach a grid point in `grid` (sorted, non-empty): the line
    /// at ν₀ reaches ν when ν₀ − W ≤ ν < ν₀ + W.
    pub(super) fn candidate_lines(&self, grid: &[f64]) -> Range<usize> {
        let w = self.options.cutoff;
        let (first, last) = (grid[0], grid[grid.len() - 1]);
````

In `absrbrs/src/engine/tile.rs`, replace

````rust

    /// The grid indices in a line's window: ν₀ − W ≤ ν < ν₀ + W.
    fn window(&self, grid: &[f64], nu0: f64) -> Range<usize> {
        let w = self.options.cutoff;
        let a = grid.partition_point(|&nu| nu < nu0 - w);
````

with

````rust

    /// The grid indices in a line's window: ν₀ − W ≤ ν < ν₀ + W.
    pub(super) fn window(&self, grid: &[f64], nu0: f64) -> Range<usize> {
        let w = self.options.cutoff;
        let a = grid.partition_point(|&nu| nu < nu0 - w);
````

In `absrbrs/src/lib.rs`, replace

````rust
mod test_data;

pub use engine::{Condition, LineByLine, Options, State, TILE};
pub use error::{Error, Result};
````

with

````rust
mod test_data;

pub use engine::{Condition, LineByLine, LineJacobianLayout, LineParam, Options, State, TILE};
pub use error::{Error, Result};
````

- [ ] **Step 4: Run the tests**

Run: `cargo test -p absrbrs --test engine_lines`
Expected: PASS, 5 tests (`no_grid_point_is_near_a_window_edge`, `a_single_line_parameter_covers_its_window`, `overlapping_windows_merge_and_separate_ones_do_not`, `culled_lines_and_lines_off_the_grid_have_no_segments`, `invalid_parameters_and_grids_are_rejected`).

- [ ] **Step 5: Run every check**

Run:
```bash
cargo fmt --all
ABSRBRS_REQUIRE_REFERENCE_DATA=1 cargo test -p absrbrs
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p absrbrs --no-deps --document-private-items
cargo +1.85.0 check --workspace --lib
```
Expected: all pass, with no warnings (the doc test of `LineParam` runs with the others).

- [ ] **Step 6: Commit**

```bash
git add absrbrs/src/engine/params.rs absrbrs/src/engine/mod.rs absrbrs/src/engine/tile.rs absrbrs/src/lib.rs \
    absrbrs/tests/engine_lines.rs
git commit -m "feat(engine): line parameters and the window-sparse layout of their Jacobian block

LineParam (single, scale, offset, combination of line fields), resolved against
the calculator: list indices, culled lines dropped, scale weights from the
fields' values. LineByLine::line_jacobian_layout gives each parameter's merged
windows on the grid; the block is [condition][parameter][value].

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 3: The forward derivatives: state and line parameters in one call

**Files:**
- Modify: `absrbrs/src/profile/mod.rs`, `absrbrs/src/state/mod.rs`, `absrbrs/src/state/jacobian.rs`, `absrbrs/src/engine/params.rs`, `absrbrs/src/engine/tile.rs`, `absrbrs/src/engine/mod.rs`, `absrbrs/src/lib.rs`
- Test: `absrbrs/src/engine/mod.rs` (unit test: the line block against a naive dense sum, bitwise), `absrbrs/tests/engine_lines.rs` (the state block against `cross_section_state_jacobian` bitwise, offsets and scales against single parameters, argument checks)

**Interfaces:**
- Consumes: Task 2's `LineParam`, `LineJacobianLayout` (with `terms` and `weights`), `line_jacobian_layout`, `LineByLine::resolve` (made `pub(super)` here, for the unit test); `tile::{Call, Task, split, pick}`, `engine::run`, `LineByLine::jacobian_task::<N>`; `state::line_shape_line_jacobian`, `state::line_shape_state_jacobian`.
- Produces, public:
  - `#[non_exhaustive] pub struct Derivatives<'a> { pub states: &'a [State], pub lines: &'a [LineParam] }` (`Clone`, `Copy`, `Debug`, `Default`) with `pub fn new(states: &'a [State], lines: &'a [LineParam]) -> Derivatives<'a>`, re-exported as `absrbrs::Derivatives`;
  - `pub fn LineByLine::cross_section_jacobian(&self, grid: &[f64], conditions: &[Condition], derivatives: Derivatives<'_>, out: &mut [f64], state_jac: &mut [f64], line_jac: &mut [f64], pool: Option<&ThreadPool>) -> Result<()>`: `state_jac` row-major `[direction][condition][grid point]`, `line_jac` row-major `[condition][parameter][value]` with the layout of `line_jacobian_layout(grid, derivatives.lines)`.
- Produces, crate-private:
  - `profile::for_each_triplet(grid: &[f64], p: &LineProfile, tier: Tier, f: impl FnMut(usize, f64, faddeeva::Kernel))` (the Fast tier's region ranges or the Accurate tier point by point);
  - `profile::Coefficients::term(&self, x: f64, k: faddeeva::Kernel) -> f64` = a·K + (b + c·x)·K_x + d·K_y (every path forms the term with it);
  - `profile::add_values_and_derivatives::<N>(grid, p, coefficients: &[Coefficients; N], tier, out, jac: &mut [&mut [f64]; N], more: impl FnMut(usize, f64, faddeeva::Kernel))` (new last argument; the state path passes `|_, _, _| {}`);
  - `tile::Task::lines: Vec<LineSlice<'a>>`, `tile::LineSlice { param: usize, start: usize, values: &mut [f64] }`, `tile::split_lines::<N>(tasks: &mut [Task<'a, N>], line_jac: &'a mut [f64], layout: &LineJacobianLayout, n_grid: usize)`, `tile::combine(dl: &[LineShape<f64>; LineField::COUNT], weights: &[(LineField, f64)]) -> LineShape<f64>`, `LineByLine::combined_task::<N>(&self, call: &Call<'_>, states: &[State; N], layout: &LineJacobianLayout, task: Task<'_, N>)`;
  - `engine::check_states(states: &[State]) -> Result<()>`, `LineByLine::state_tasks` (the state Jacobian's dispatch, shared by both calls) and `LineByLine::combined_tasks::<N>`;
  - `state::line_shape_line_jacobian` is now used outside the tests (its `cfg(test)` export and `dead_code` allowance go).

How a task works (design §3): `split` gives each (condition, tile) task its slices of σ and of the state rows, as before; `split_lines` then gives it, for each parameter whose segments meet its tile, the parameter's values at the tile's points, which are contiguous (the values follow the segments in grid order). For each line of the tile, the task computes q and ∂q/∂(T, p, VMR) (`line_shape_state_jacobian`, as the state path does) and, if the line has parameter terms, ∂q/∂(every field) (`line_shape_line_jacobian`, the same q); a parameter's ∂q on the line is Σ w·∂q/∂f over its entries of that line (`combine`, which starts from the first term itself so that one entry of weight 1 gives ∂q/∂f exactly). One kernel triplet per point then feeds σ, the state rows (the existing arithmetic, so they equal `cross_section_state_jacobian` bitwise) and the parameters' values. With no line parameter the call takes the state path itself.

- [ ] **Step 1: Write the failing tests**

In `absrbrs/src/engine/mod.rs`, replace

````rust
    use crate::lines::LineColumns;
    use crate::partition::tips2021;
    use crate::profile::LineProfile;
    use crate::state::{StateCondition, line_shape, line_shift};

    /// 40 lines of two CO₂ isotopologues and H₂O between 960 and 1040 cm⁻¹, on a grid from 980
````

with

````rust
    use crate::lines::LineColumns;
    use crate::partition::tips2021;
    use crate::profile::{Coefficients, LineProfile};
    use crate::state::{StateCondition, line_shape, line_shape_line_jacobian, line_shift};

    /// 40 lines of two CO₂ isotopologues and H₂O between 960 and 1040 cm⁻¹, on a grid from 980
````

In `absrbrs/src/engine/mod.rs`, replace

````rust
            }
        }
    }
}
````

with

````rust
            }
        }
    }

    /// The line parameters of the line-block tests: every field of line 9 (whose window is cut
    /// by the grid's start), line 15 (n_self and δ_self absent) and line 20 (whose window
    /// crosses the first tile boundary); a scale of γ_air over every line; an offset of ν₀
    /// over every third line; a combination of fields of lines 25 and 26 (across the second
    /// tile boundary); and line 0, whose window (955 to 965 cm⁻¹) misses the grid.
    fn line_params() -> Vec<LineParam> {
        let mut params: Vec<LineParam> = [9, 15, 20]
            .into_iter()
            .flat_map(|l| LineField::ALL.map(|f| LineParam::single(l, f)))
            .collect();
        params.push(LineParam::scale(LineField::GammaAir, 0..40));
        params.push(LineParam::offset(LineField::Nu, (0..40).step_by(3)));
        params.push(LineParam::combination(vec![
            (25, LineField::NAir, 0.5),
            (25, LineField::NSelf, -2.0),
            (26, LineField::SRef, 1e20),
        ]));
        params.push(LineParam::single(0, LineField::SRef));
        params
    }

    /// ∂σ/∂θ of every parameter at one point, by a naive sum over every line in sorted order,
    /// without tiles, line selection or segments (`resolved`: each parameter's entries).
    fn naive_lines(
        lbl: &LineByLine,
        c: &Condition,
        nu: f64,
        resolved: &[Vec<(usize, LineField, f64)>],
    ) -> Vec<f64> {
        let sc = StateCondition {
            temperature: c.temperature,
            pressure: c.pressure,
            vmr: c.vmr,
        };
        let w = lbl.options.cutoff;
        let mut d = vec![0.0; resolved.len()];
        for (l, line) in lbl.lines.iter().enumerate() {
            let nu0 = line.params.nu;
            if !(nu0 - w <= nu && nu < nu0 + w) {
                continue;
            }
            let s = lbl.species[line.species];
            let value = lbl
                .partition
                .evaluate(s.molecule, s.isotopologue, c.temperature)
                .unwrap();
            let ratio = PartitionRatio {
                log_q_ratio: s.ln_q_ref - value.q.ln(),
                dlnq_dt: value.dlnq_dt,
            };
            let (q, dl) = line_shape_line_jacobian(&sc, &line.params, &line.constants, ratio);
            let p = LineProfile::new(nu0, line_shift(&sc, &line.params), &q);
            let x = p.x(nu);
            let k = faddeeva::kernel(x, p.y, lbl.options.tier);
            for (j, entries) in resolved.iter().enumerate() {
                let weights: Vec<(LineField, f64)> = entries
                    .iter()
                    .filter(|e| e.0 == l)
                    .map(|e| (e.1, e.2))
                    .collect();
                if !weights.is_empty() {
                    let dq = tile::combine(&dl, &weights);
                    d[j] += Coefficients::new(&q, &dq).term(x, k);
                }
            }
        }
        d
    }

    /// The line block, made dense, equals a naive sum at every point bitwise, and is zero
    /// outside the segments: a check of the bookkeeping (resolution, segments, tiles, the
    /// split of the block, summation order) against the same per-term arithmetic. The
    /// derivatives themselves are checked against Arb and finite differences in
    /// `tests/cross_section_reference.rs` and `tests/engine_lines.rs`.
    #[test]
    fn line_block_equals_a_naive_dense_sum_bitwise() {
        let grid = grid();
        let params = line_params();
        let states = [State::Vmr, State::Temperature];
        for tier in [Tier::Fast, Tier::Accurate] {
            let options = Options::default().with_tier(tier).with_cutoff(5.0);
            let lbl = LineByLine::new(&list(), tips2021(), options).unwrap();
            let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
            let resolved: Vec<_> = params
                .iter()
                .enumerate()
                .map(|(j, p)| lbl.resolve(j, p).unwrap())
                .collect();
            let n = CONDITIONS.len() * grid.len();
            let (mut out, mut state_jac) = (vec![f64::NAN; n], vec![f64::NAN; 2 * n]);
            let mut line_jac = vec![f64::NAN; layout.values_len(CONDITIONS.len()).unwrap()];
            let derivatives = Derivatives::new(&states, &params);
            lbl.cross_section_jacobian(
                &grid,
                &CONDITIONS,
                derivatives,
                &mut out,
                &mut state_jac,
                &mut line_jac,
                None,
            )
            .unwrap();
            assert!(layout.segments(params.len() - 1).is_empty());
            for (c, condition) in CONDITIONS.iter().enumerate() {
                let mut dense = vec![vec![0.0; grid.len()]; params.len()];
                for (j, row) in dense.iter_mut().enumerate() {
                    let mut values = line_jac[layout.value_range(j, c)].iter();
                    for segment in layout.segments(j) {
                        for v in &mut row[segment.clone()] {
                            *v = *values.next().unwrap();
                        }
                    }
                }
                for (i, &nu) in grid.iter().enumerate() {
                    let expected = naive_lines(&lbl, condition, nu, &resolved);
                    for (j, e) in expected.iter().enumerate() {
                        assert_eq!(
                            dense[j][i].to_bits(),
                            e.to_bits(),
                            "{tier:?}, {condition:?}, parameter {j}, ν[{i}] = {nu}"
                        );
                    }
                }
            }
        }
    }
}
````

In `absrbrs/tests/engine_lines.rs`, replace

````rust
//! Line-parameter derivatives through the public API: the layout of the line block and the
//! validation of the parameters.

use absrbrs::lines::{LineColumns, LineField, LineList};
use absrbrs::partition::tips2021;
use absrbrs::{Error, LineByLine, LineParam, Options};

/// Six CO₂ (molecule 2) and H₂O (molecule 1) lines near 1000 cm⁻¹, given unsorted. Sorted by ν₀
````

with

````rust
//! Line-parameter derivatives through the public API: the layout of the line block, the
//! validation of the parameters, and the forward block against the state Jacobian and against
//! itself.

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList};
use absrbrs::partition::tips2021;
use absrbrs::{
    Condition, Derivatives, Error, LineByLine, LineJacobianLayout, LineParam, Options, State,
};

/// Six CO₂ (molecule 2) and H₂O (molecule 1) lines near 1000 cm⁻¹, given unsorted. Sorted by ν₀
````

Append to `absrbrs/tests/engine_lines.rs`:

````rust
const AIR: Condition = Condition::new(296.0, 101_325.0, 0.0);

/// Three conditions: T ≠ 296 K, so that every field acts (δ′_air and E″ through T − T_ref and
/// 1/T − 1/T_ref), with self broadening, and one at low pressure (a Doppler-dominated core).
const CONDITIONS: [Condition; 3] = [
    Condition::new(250.3, 30_000.0, 0.3),
    Condition::new(296.0, 101_325.0, 0.01),
    Condition::new(220.7, 300.0, 0.5),
];

/// σ, the state block, the line block and its layout.
type Blocks = (Vec<f64>, Vec<f64>, Vec<f64>, LineJacobianLayout);

/// σ, the state block and the line block of `cross_section_jacobian`, and the layout.
fn jacobian(
    lbl: &LineByLine,
    grid: &[f64],
    conditions: &[Condition],
    states: &[State],
    params: &[LineParam],
) -> absrbrs::Result<Blocks> {
    let layout = lbl.line_jacobian_layout(grid, params)?;
    let n = grid.len() * conditions.len();
    let (mut out, mut state_jac) = (vec![f64::NAN; n], vec![f64::NAN; n * states.len()]);
    let mut line_jac = vec![f64::NAN; layout.values_len(conditions.len()).unwrap()];
    lbl.cross_section_jacobian(
        grid,
        conditions,
        Derivatives::new(states, params),
        &mut out,
        &mut state_jac,
        &mut line_jac,
        None,
    )?;
    Ok((out, state_jac, line_jac, layout))
}

/// Parameter `param` at condition `c` as a dense row over the grid (zero off its segments).
fn dense(layout: &LineJacobianLayout, line_jac: &[f64], param: usize, c: usize) -> Vec<f64> {
    let mut row = vec![0.0; layout.n_grid()];
    let mut values = line_jac[layout.value_range(param, c)].iter();
    for segment in layout.segments(param) {
        for v in &mut row[segment.clone()] {
            *v = *values.next().unwrap();
        }
    }
    row
}

fn every_field_of_every_line() -> Vec<LineParam> {
    (0..6)
        .flat_map(|l| LineField::ALL.map(|f| LineParam::single(l, f)))
        .collect()
}

const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];

#[test]
fn values_and_state_rows_equal_the_state_jacobian_bitwise() {
    let grid = grid();
    let params = every_field_of_every_line();
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl = calculator(Options::default().with_tier(tier));
        let n = grid.len() * CONDITIONS.len();
        let subsets: [&[State]; 4] = [
            &[],
            &[State::Pressure],
            &[State::Vmr, State::Temperature],
            &STATES,
        ];
        for states in subsets {
            let (out, state_jac, _, _) =
                jacobian(&lbl, &grid, &CONDITIONS, states, &params).unwrap();
            let (mut o, mut j) = (vec![0.0; n], vec![0.0; n * states.len()]);
            lbl.cross_section_state_jacobian(&grid, &CONDITIONS, states, &mut o, &mut j, None)
                .unwrap();
            assert_eq!(bits(&out), bits(&o), "{tier:?}, {states:?}: values");
            assert_eq!(
                bits(&state_jac),
                bits(&j),
                "{tier:?}, {states:?}: state rows"
            );
        }
        // The line block does not depend on the states requested.
        let (_, _, alone, _) = jacobian(&lbl, &grid, &CONDITIONS, &[], &params).unwrap();
        let (_, _, with, _) = jacobian(&lbl, &grid, &CONDITIONS, &STATES, &params).unwrap();
        assert_eq!(bits(&alone), bits(&with), "{tier:?}: line block");
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// An offset over several lines is the sum of their single parameters in line order, bitwise
/// (each line's term is the same, and the sum runs in the same order); a scale is the sum of
/// the singles weighted by the fields' values (n_self of the lines without it: their n_air),
/// to rounding.
#[test]
fn offsets_and_scales_are_sums_of_single_parameters() {
    let grid = grid();
    let lbl = calculator(Options::default());
    let list = lines();
    for field in [
        LineField::Nu,
        LineField::NSelf,
        LineField::DeltaSelf,
        LineField::GammaAir,
    ] {
        let mut params: Vec<LineParam> = (0..6).map(|l| LineParam::single(l, field)).collect();
        params.push(LineParam::offset(field, 0..6));
        params.push(LineParam::scale(field, 0..6));
        let (_, _, line_jac, layout) = jacobian(&lbl, &grid, &CONDITIONS, &[], &params).unwrap();
        for c in 0..CONDITIONS.len() {
            let singles: Vec<Vec<f64>> = (0..6).map(|l| dense(&layout, &line_jac, l, c)).collect();
            let offset = dense(&layout, &line_jac, 6, c);
            let scale = dense(&layout, &line_jac, 7, c);
            for i in 0..grid.len() {
                let sum = singles.iter().fold(0.0, |s, row| s + row[i]);
                assert_eq!(
                    offset[i].to_bits(),
                    sum.to_bits(),
                    "{field:?}, c = {c}, i = {i}"
                );
                let (mut weighted, mut size) = (0.0, 0.0);
                for (l, row) in singles.iter().enumerate() {
                    let w = list.value(field, l);
                    weighted += w * row[i];
                    size += (w * row[i]).abs();
                }
                assert!(
                    (scale[i] - weighted).abs() <= 1e-14 * size,
                    "{field:?}, c = {c}, i = {i}: {} vs {weighted}",
                    scale[i]
                );
            }
        }
    }
}

#[test]
fn line_jacobian_arguments_are_checked_and_buffers_kept_on_error() {
    let lbl = calculator(Options::default());
    let grid = [1000.0, 1000.5, 1001.0];
    let params = [LineParam::single(1, LineField::SRef)];
    let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
    assert_eq!(layout.total_nnz(), 3);
    let call = |states: &[State],
                params: &[LineParam],
                lens: (usize, usize, usize),
                conditions: &[Condition]| {
        let (mut out, mut state_jac, mut line_jac) =
            (vec![7.0; lens.0], vec![7.0; lens.1], vec![7.0; lens.2]);
        let result = lbl.cross_section_jacobian(
            &grid,
            conditions,
            Derivatives::new(states, params),
            &mut out,
            &mut state_jac,
            &mut line_jac,
            None,
        );
        let kept = out
            .iter()
            .chain(&state_jac)
            .chain(&line_jac)
            .all(|&v| v == 7.0);
        (result, kept)
    };
    let hot = Condition::new(1e5, 1e5, 0.0);
    let bad = [LineParam::single(6, LineField::Nu)];
    for (states, params, lens, conditions, needle) in [
        (
            &[State::Vmr, State::Vmr][..],
            &params[..],
            (3, 6, 3),
            &[AIR][..],
            "requested twice",
        ),
        (
            &[State::Vmr][..],
            &params[..],
            (3, 2, 3),
            &[AIR][..],
            "state_jac has 2 values, but the shape 1 × 1 × 3 needs 3",
        ),
        (
            &[State::Vmr][..],
            &params[..],
            (3, 3, 4),
            &[AIR][..],
            "line_jac has 4 values, but the shape 1 × 3 needs 3",
        ),
        (
            &[][..],
            &params[..],
            (3, 0, 3),
            &[AIR, AIR][..],
            "line_jac has 3 values, but the shape 2 × 3 needs 6",
        ),
        (
            &[][..],
            &bad[..],
            (3, 0, 0),
            &[AIR][..],
            "line parameter 0: line 6 is out of range",
        ),
        (
            &[][..],
            &params[..],
            (2, 0, 3),
            &[AIR][..],
            "out has 2 values",
        ),
        (
            &[][..],
            &params[..],
            (3, 0, 3),
            &[hot][..],
            "temperature 100000 K",
        ),
    ] {
        let (result, kept) = call(states, params, lens, conditions);
        assert!(kept, "{needle}: a buffer was written");
        match result {
            Err(Error::InvalidInput(m)) => assert!(m.contains(needle), "{m:?} lacks {needle:?}"),
            Err(Error::OutsideTable { .. }) => assert!(needle.starts_with("temperature")),
            other => panic!("{needle}: {other:?}"),
        }
    }
    // Empty grids and condition lists.
    let (out, state_jac, line_jac, _) = jacobian(&lbl, &[], &[AIR], &STATES, &params).unwrap();
    assert!(out.is_empty() && state_jac.is_empty() && line_jac.is_empty());
    let (out, state_jac, line_jac, _) = jacobian(&lbl, &grid, &[], &STATES, &params).unwrap();
    assert!(out.is_empty() && state_jac.is_empty() && line_jac.is_empty());
}
````

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -p absrbrs --test engine_lines`
Expected: FAIL to compile: `unresolved import absrbrs::Derivatives`, `no method named cross_section_jacobian`. (`cargo test -p absrbrs --lib engine` fails likewise, on `Derivatives` and the private `resolve`.)

- [ ] **Step 3: Implement the combined call**

In `absrbrs/src/profile/mod.rs`, replace

````rust
        }
    }
}

/// Adds A·K(xᵢ, y) to `out[i]`, and a·K + (b + c·xᵢ)·K_x + d·K_y to `jac[k][i]` for each of the
/// N directions, at each grid point `grid[i]` (every slice has the length of `grid`). The
/// directions are independent, so the result for one direction does not depend on N. The
/// Fast tier runs one loop per region range, the Accurate tier point by point; both are
/// bitwise equal to `faddeeva::kernel` at each point.
pub(crate) fn add_values_and_derivatives<const N: usize>(
    grid: &[f64],
````

with

````rust
        }
    }

    /// The line's ∂σ/∂θ at x with the triplet `k`: a·K + (b + c·x)·K_x + d·K_y. Every path
    /// (state rows, line parameters, the tests' references) forms the term with this function.
    #[inline]
    pub(crate) fn term(&self, x: f64, k: faddeeva::Kernel) -> f64 {
        self.a * k.k + (self.b + self.c * x) * k.k_x + self.d * k.k_y
    }
}

/// Calls `f(i, xᵢ, triplet)` at each grid point `grid[i]` of a line's window, in order. The
/// Fast tier runs one loop per region range ([`fast_ranges`]), the Accurate tier point by
/// point; either way the triplet is bitwise equal to `faddeeva::kernel(xᵢ, y, tier)`.
pub(crate) fn for_each_triplet(
    grid: &[f64],
    p: &LineProfile,
    tier: Tier,
    mut f: impl FnMut(usize, f64, faddeeva::Kernel),
) {
    if tier != Tier::Fast {
        return for_each_triplet_pointwise(grid, p, tier, f);
    }
    let y = p.y + 0.0;
    fast_ranges(grid, p, y, |region, range| {
        let start = range.start;
        let xs = grid[range].iter().map(|&nu| p.x(nu));
        fast::triplets_in_region(region, y, xs, |i, x, k| f(start + i, x, k));
    });
}

/// [`for_each_triplet`], point by point with `faddeeva::kernel`.
fn for_each_triplet_pointwise(
    grid: &[f64],
    p: &LineProfile,
    tier: Tier,
    mut f: impl FnMut(usize, f64, faddeeva::Kernel),
) {
    for (i, &nu) in grid.iter().enumerate() {
        let x = p.x(nu);
        f(i, x, faddeeva::kernel(x, p.y, tier));
    }
}

/// Adds A·K(xᵢ, y) to `out[i]`, and a·K + (b + c·xᵢ)·K_x + d·K_y to `jac[k][i]` for each of the
/// N directions, at each grid point `grid[i]` (every slice has the length of `grid`), then
/// calls `more(i, xᵢ, triplet)` (the line parameters' terms, or nothing). The directions are
/// independent, so the result for one direction does not depend on N or on `more`. The
/// triplets are those of [`for_each_triplet`].
pub(crate) fn add_values_and_derivatives<const N: usize>(
    grid: &[f64],
````

In `absrbrs/src/profile/mod.rs`, replace

````rust
    out: &mut [f64],
    jac: &mut [&mut [f64]; N],
) {
    if tier != Tier::Fast {
        return add_values_and_derivatives_pointwise(grid, p, coefficients, tier, out, jac);
    }
    let y = p.y + 0.0;
    fast_ranges(grid, p, y, |region, range| {
        let start = range.start;
        let xs = grid[range.clone()].iter().map(|&nu| p.x(nu));
        fast::triplets_in_region(region, y, xs, |i, x, k| {
            accumulate(start + i, x, k, p, coefficients, out, jac);
        });
    });
}

/// [`add_values_and_derivatives`], point by point with `faddeeva::kernel`.
fn add_values_and_derivatives_pointwise<const N: usize>(
    grid: &[f64],
    p: &LineProfile,
    coefficients: &[Coefficients; N],
    tier: Tier,
    out: &mut [f64],
    jac: &mut [&mut [f64]; N],
) {
    for (i, &nu) in grid.iter().enumerate() {
        let x = p.x(nu);
        accumulate(
            i,
            x,
            faddeeva::kernel(x, p.y, tier),
            p,
            coefficients,
            out,
            jac,
        );
    }
}

/// Adds point `i`'s terms, with the triplet `k` at x.
#[inline]
fn accumulate<const N: usize>(
    i: usize,
    x: f64,
    k: faddeeva::Kernel,
    p: &LineProfile,
    coefficients: &[Coefficients; N],
    out: &mut [f64],
    jac: &mut [&mut [f64]; N],
) {
    out[i] += p.amplitude * k.k;
    for (row, c) in jac.iter_mut().zip(coefficients) {
        row[i] += c.a * k.k + (c.b + c.c * x) * k.k_x + c.d * k.k_y;
    }
}

````

with

````rust
    out: &mut [f64],
    jac: &mut [&mut [f64]; N],
    mut more: impl FnMut(usize, f64, faddeeva::Kernel),
) {
    for_each_triplet(grid, p, tier, |i, x, k| {
        out[i] += p.amplitude * k.k;
        for (row, c) in jac.iter_mut().zip(coefficients) {
            row[i] += c.term(x, k);
        }
        more(i, x, k);
    });
}

````

In `absrbrs/src/profile/mod.rs`, replace

````rust
            let (mut a1, mut b1, mut a2, mut b2) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let coefficients = [c, Coefficients { a: -1.0, ..c }];
            add_values_and_derivatives(&grid, &p, &coefficients, Tier::Fast, &mut o1, &mut [&mut a1, &mut b1]);
            add_values_and_derivatives_pointwise(&grid, &p, &coefficients, Tier::Fast, &mut o2, &mut [&mut a2, &mut b2]);
            prop_assert_eq!(o1, o2);
            prop_assert_eq!(a1, a2);
            prop_assert_eq!(b1, b2);
        }
    }

````

with

````rust
            let (mut a1, mut b1, mut a2, mut b2) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let coefficients = [c, Coefficients { a: -1.0, ..c }];
            add_values_and_derivatives(&grid, &p, &coefficients, Tier::Fast, &mut o1, &mut [&mut a1, &mut b1], |_, _, _| {});
            derivatives_pointwise(&grid, &p, &coefficients, &mut o2, &mut [&mut a2, &mut b2]);
            prop_assert_eq!(o1, o2);
            prop_assert_eq!(a1, a2);
            prop_assert_eq!(b1, b2);
        }
    }

    /// [`add_values_and_derivatives`] on the Fast tier, point by point.
    fn derivatives_pointwise<const N: usize>(
        grid: &[f64],
        p: &LineProfile,
        coefficients: &[Coefficients; N],
        out: &mut [f64],
        jac: &mut [&mut [f64]; N],
    ) {
        for_each_triplet_pointwise(grid, p, Tier::Fast, |i, x, k| {
            out[i] += p.amplitude * k.k;
            for (row, c) in jac.iter_mut().zip(coefficients) {
                row[i] += c.term(x, k);
            }
        });
    }

````

In `absrbrs/src/profile/mod.rs`, replace

````rust
                    &mut o1,
                    &mut [a, b, c],
                );
            }
            {
                let [a, b, c] = &mut j2;
                add_values_and_derivatives_pointwise(
                    &grid,
                    &p,
                    &coefficients,
                    Tier::Fast,
                    &mut o2,
                    &mut [a, b, c],
                );
            }
            assert_eq!(bits(&o1), bits(&o2), "Jacobian path values, y = {y:e}");
````

with

````rust
                    &mut o1,
                    &mut [a, b, c],
                    |_, _, _| {},
                );
            }
            {
                let [a, b, c] = &mut j2;
                derivatives_pointwise(&grid, &p, &coefficients, &mut o2, &mut [a, b, c]);
            }
            assert_eq!(bits(&o1), bits(&o2), "Jacobian path values, y = {y:e}");
````

In `absrbrs/src/state/mod.rs`, replace

````rust
mod real;

// The line-parameter Jacobian has no caller outside the tests until phase 1c-ii.
#[cfg(test)]
pub(crate) use jacobian::line_shape_line_jacobian;
pub(crate) use jacobian::{PartitionRatio, StateJacobian, line_shape_state_jacobian};
pub(crate) use real::Real;

````

with

````rust
mod real;

pub(crate) use jacobian::{
    PartitionRatio, StateJacobian, line_shape_line_jacobian, line_shape_state_jacobian,
};
pub(crate) use real::Real;

````

In `absrbrs/src/state/jacobian.rs`, replace

````rust

/// q and its derivatives with respect to every line field, indexed by `LineField as usize`.
#[cfg_attr(not(test), allow(dead_code))] // used by the line-parameter Jacobians (phase 1c-ii)
pub(crate) fn line_shape_line_jacobian(
    c: &StateCondition<f64>,
````

with

````rust

/// q and its derivatives with respect to every line field, indexed by `LineField as usize`.
pub(crate) fn line_shape_line_jacobian(
    c: &StateCondition<f64>,
````

In `absrbrs/src/engine/params.rs`, replace

````rust

    /// The entries of parameter `j` on the kept lines, checked and sorted by (line, field).
    fn resolve(&self, j: usize, param: &LineParam) -> Result<Resolved> {
        let bad = |what: String| Error::InvalidInput(format!("line parameter {j}: {what}"));
        let entries: Vec<(usize, LineField, f64)> = match &param.kind {
````

with

````rust

    /// The entries of parameter `j` on the kept lines, checked and sorted by (line, field).
    pub(super) fn resolve(&self, j: usize, param: &LineParam) -> Result<Resolved> {
        let bad = |what: String| Error::InvalidInput(format!("line parameter {j}: {what}"));
        let entries: Vec<(usize, LineField, f64)> = match &param.kind {
````

In `absrbrs/src/engine/tile.rs`, replace

````rust
use std::ops::Range;

use super::{Condition, LineByLine, State};
use crate::profile::{self, Coefficients, LineProfile};
use crate::state::{
    LineShape, PartitionRatio, StateCondition, StateJacobian, line_shape,
    line_shape_state_jacobian, line_shift,
};
````

with

````rust
use std::ops::Range;

use super::{Condition, LineByLine, LineJacobianLayout, State};
use crate::lines::LineField;
use crate::profile::{self, Coefficients, LineProfile};
use crate::state::{
    LineShape, PartitionRatio, StateCondition, StateJacobian, line_shape, line_shape_line_jacobian,
    line_shape_state_jacobian, line_shift,
};
````

In `absrbrs/src/engine/tile.rs`, replace

````rust

/// One task: condition `condition`, grid points `start..start + out.len()`, and the matching
/// slices of the N Jacobian rows.
pub(super) struct Task<'a, const N: usize> {
    pub condition: usize,
    pub start: usize,
    pub out: &'a mut [f64],
    pub jac: [&'a mut [f64]; N],
}

````

with

````rust

/// One task: condition `condition`, grid points `start..start + out.len()`, and the matching
/// slices of the N Jacobian rows and of the line-parameter block.
pub(super) struct Task<'a, const N: usize> {
    pub condition: usize,
    pub start: usize,
    pub out: &'a mut [f64],
    pub jac: [&'a mut [f64]; N],
    /// The task's parts of the line-parameter block, in parameter order, at most one per
    /// parameter (empty without line parameters; [`split_lines`]).
    pub lines: Vec<LineSlice<'a>>,
}

/// The values of one line parameter at a task's condition and grid points: `values[i]` is the
/// parameter's value `start + i`, counted over its segments.
pub(super) struct LineSlice<'a> {
    pub param: usize,
    pub start: usize,
    pub values: &'a mut [f64],
}

````

In `absrbrs/src/engine/tile.rs`, replace

````rust
                out,
                jac,
            });
        }
    }
    tasks
}

````

with

````rust
                out,
                jac,
                lines: Vec::new(),
            });
        }
    }
    tasks
}

/// Gives each task of `tasks` (from [`split`], in (condition, tile) order, for a grid of
/// `n_grid` > 0 points) its parts of the line-parameter block `line_jac`
/// (`[condition][parameter][value]`, laid out by `layout`; the length must have been checked).
/// A parameter's values on one tile are contiguous: its segments are in grid order and its
/// values follow them.
pub(super) fn split_lines<'a, const N: usize>(
    tasks: &mut [Task<'a, N>],
    line_jac: &'a mut [f64],
    layout: &LineJacobianLayout,
    n_grid: usize,
) {
    let n_tiles = n_grid.div_ceil(TILE);
    let total = layout.total_nnz();
    if total == 0 {
        return;
    }
    for (condition, mut block) in line_jac.chunks_mut(total).enumerate() {
        let row = &mut tasks[condition * n_tiles..(condition + 1) * n_tiles];
        for param in 0..layout.n_params() {
            // (tile, first value, number of values) of the part being gathered.
            let mut part: Option<(usize, usize, usize)> = None;
            let mut k = 0;
            for segment in layout.segments(param) {
                let mut i = segment.start;
                while i < segment.end {
                    let tile = i / TILE;
                    let end = segment.end.min((tile + 1) * TILE);
                    match part.as_mut() {
                        Some((t, _, len)) if *t == tile => *len += end - i,
                        _ => {
                            if let Some(done) = part {
                                block = give(row, param, done, block);
                            }
                            part = Some((tile, k, end - i));
                        }
                    }
                    k += end - i;
                    i = end;
                }
            }
            if let Some(done) = part {
                block = give(row, param, done, block);
            }
        }
    }
}

/// Moves the first `len` values of `block` to the task of `tile` in `row` as parameter
/// `param`'s values from `start` on, and returns the rest of `block`.
fn give<'a, const N: usize>(
    row: &mut [Task<'a, N>],
    param: usize,
    (tile, start, len): (usize, usize, usize),
    block: &'a mut [f64],
) -> &'a mut [f64] {
    let (values, rest) = block.split_at_mut(len);
    row[tile].lines.push(LineSlice {
        param,
        start,
        values,
    });
    rest
}

/// Σ w·∂q/∂f over one line's (field, weight) entries of a parameter, in their order. The sum
/// starts from the first term itself, so one entry of weight 1 gives ∂q/∂f exactly.
pub(super) fn combine(
    dl: &[LineShape<f64>; LineField::COUNT],
    weights: &[(LineField, f64)],
) -> LineShape<f64> {
    let scaled = |&(field, w): &(LineField, f64)| {
        let d = dl[field as usize];
        LineShape {
            amplitude: w * d.amplitude,
            centre: w * d.centre,
            doppler_width: w * d.doppler_width,
            y: w * d.y,
        }
    };
    let mut terms = weights.iter().map(scaled);
    let first = terms.next().unwrap_or_default();
    terms.fold(first, |a, b| LineShape {
        amplitude: a.amplitude + b.amplitude,
        centre: a.centre + b.centre,
        doppler_width: a.doppler_width + b.doppler_width,
        y: a.y + b.y,
    })
}

````

In `absrbrs/src/engine/tile.rs`, replace

````rust
            out,
            mut jac,
        } = task;
        out.fill(0.0);
````

with

````rust
            out,
            mut jac,
            ..
        } = task;
        out.fill(0.0);
````

In `absrbrs/src/engine/tile.rs`, replace

````rust
                &mut out[window],
                &mut rows,
            );
        }
````

with

````rust
                &mut out[window],
                &mut rows,
                |_, _, _| {},
            );
        }
    }

    /// The combined task: σ, the N state directions `states` and the line parameters of
    /// `layout` at the task's grid points, from one kernel triplet per point. Its slices of
    /// `out`, of the state rows and of the line block are overwritten. σ and the state rows
    /// equal those of [`jacobian_task`](Self::jacobian_task) bitwise.
    pub(super) fn combined_task<const N: usize>(
        &self,
        call: &Call<'_>,
        states: &[State; N],
        layout: &LineJacobianLayout,
        task: Task<'_, N>,
    ) {
        let Task {
            condition,
            start,
            out,
            mut jac,
            mut lines,
        } = task;
        out.fill(0.0);
        for row in &mut jac {
            row.fill(0.0);
        }
        for slice in &mut lines {
            slice.values.fill(0.0);
        }
        if out.is_empty() {
            return;
        }
        let grid = &call.grid[start..start + out.len()];
        let (sc, ratios) = self.condition(call, condition);
        let candidates = self.candidate_lines(grid);
        let terms = &layout.terms;
        let mut t = terms.partition_point(|term| term.line < candidates.start);
        // (coefficients, slice of `lines`, offset of the window's first point in it).
        let mut targets: Vec<(Coefficients, usize, usize)> = Vec::new();
        for l in candidates {
            let line = &self.lines[l];
            let first = t;
            while t < terms.len() && terms[t].line == l {
                t += 1;
            }
            let window = self.window(grid, line.params.nu);
            if window.is_empty() {
                continue;
            }
            let ratio = ratios[line.species];
            let (q, dq) = line_shape_state_jacobian(&sc, &line.params, &line.constants, ratio);
            let coefficients = states.map(|s| Coefficients::new(&q, pick(&dq, s)));
            targets.clear();
            if first < t {
                let (_, dl) = line_shape_line_jacobian(&sc, &line.params, &line.constants, ratio);
                for term in &terms[first..t] {
                    let dq = combine(&dl, &layout.weights[term.weights.clone()]);
                    let slice = lines.partition_point(|s| s.param < term.param);
                    // The value index of the window's first point in this tile.
                    let k = term.k_start + (start + window.start - term.window_start);
                    targets.push((Coefficients::new(&q, &dq), slice, k - lines[slice].start));
                }
            }
            let p = LineProfile::new(line.params.nu, line_shift(&sc, &line.params), &q);
            let mut rows = jac.each_mut().map(|row| &mut row[window.clone()]);
            profile::add_values_and_derivatives(
                &grid[window.clone()],
                &p,
                &coefficients,
                self.options.tier,
                &mut out[window],
                &mut rows,
                |i, x, k| {
                    for &(c, slice, offset) in &targets {
                        lines[slice].values[offset + i] += c.term(x, k);
                    }
                },
            );
        }
````

In `absrbrs/src/engine/mod.rs`, replace

````rust
//! The line-by-line engine (spec §7, the phase 1c-i design): cross sections and their state
//! Jacobians on a wavenumber grid, for a set of atmospheric conditions.
//!
//! A line contributes to the grid points ν with ν₀ − W ≤ ν < ν₀ + W, where ν₀ is its catalogue
````

with

````rust
//! The line-by-line engine (spec §7, the phase 1c-i and 1c-ii designs): cross sections and
//! their derivatives with respect to the state and to the line parameters, on a wavenumber grid
//! for a set of atmospheric conditions.
//!
//! A line contributes to the grid points ν with ν₀ − W ≤ ν < ν₀ + W, where ν₀ is its catalogue
````

In `absrbrs/src/engine/mod.rs`, replace

````rust
    /// self-shift terms.
    Vmr,
}

````

with

````rust
    /// self-shift terms.
    Vmr,
}

/// The derivatives requested from [`LineByLine::cross_section_jacobian`]: state directions and
/// line parameters.
///
/// ```
/// use absrbrs::{Derivatives, LineParam, State};
/// use absrbrs::lines::LineField;
/// let states = [State::Temperature];
/// let lines = [LineParam::single(0, LineField::SRef)];
/// let derivatives = Derivatives::new(&states, &lines);
/// assert_eq!(derivatives.lines.len(), 1);
/// ```
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct Derivatives<'a> {
    /// The state directions, each at most once: the rows of the state block, in this order.
    pub states: &'a [State],
    /// The line parameters: the parameters of the line block, in this order.
    pub lines: &'a [LineParam],
}

impl<'a> Derivatives<'a> {
    /// The state directions `states` and the line parameters `lines`.
    pub fn new(states: &'a [State], lines: &'a [LineParam]) -> Derivatives<'a> {
        Derivatives { states, lines }
    }
}

````

In `absrbrs/src/engine/mod.rs`, replace

````rust
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        for (k, s) in states.iter().enumerate() {
            if states[..k].contains(s) {
                return Err(Error::InvalidInput(format!(
                    "the state direction {s:?} is requested twice"
                )));
            }
        }
        let n = [states.len(), conditions.len(), grid.len()];
        check_len("jac", jac.len(), &n)?;
````

with

````rust
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        check_states(states)?;
        let n = [states.len(), conditions.len(), grid.len()];
        check_len("jac", jac.len(), &n)?;
````

In `absrbrs/src/engine/mod.rs`, replace

````rust
            ratios: &ratios,
        };
        match states {
            [] => {
                let tasks = tile::split::<0>(out, jac, grid.len());
                run(pool, tasks, |task| self.values_task(&call, task));
            }
            [a] => self.jacobian_tasks(&call, &[*a], out, jac, pool),
            [a, b] => self.jacobian_tasks(&call, &[*a, *b], out, jac, pool),
            [a, b, c] => self.jacobian_tasks(&call, &[*a, *b, *c], out, jac, pool),
            // Defensive and unreachable: there are three directions and a repeat is rejected
            // above, so `states` has at most 3 elements. An error rather than a panic, should
            // `State` ever gain a variant.
            _ => {
                return Err(Error::InvalidInput(format!(
````

with

````rust
            ratios: &ratios,
        };
        self.state_tasks(&call, states, out, jac, pool)
    }

    /// Cross sections, as [`cross_section`](Self::cross_section), with their derivatives with
    /// respect to the state directions and the line parameters of `derivatives`, in one pass
    /// (one kernel triplet per point feeds both blocks):
    ///
    /// - `state_jac`, row-major `[direction][condition][grid point]`, as in
    ///   [`cross_section_state_jacobian`](Self::cross_section_state_jacobian) (bitwise equal to
    ///   it, as are the values);
    /// - `line_jac`, the window-sparse line-parameter block, row-major
    ///   `[condition][parameter][value]` with the layout of
    ///   [`line_jacobian_layout`](Self::line_jacobian_layout)`(grid, derivatives.lines)`:
    ///   `line_jac.len()` = `layout.values_len(conditions.len())`. A parameter is in units of σ
    ///   per unit of its fields (∂σ/∂S_ref in m²/molecule per cm⁻¹/(molecule cm⁻²), say),
    ///   weighted; a scale is dimensionless.
    ///
    /// The window of a line sits on its unshifted ν₀ and does not move with it: the ν₀
    /// derivative is that of the profile inside the window, without the jumps where a grid
    /// point crosses a window edge as ν₀ changes (the convention for truncated profiles). The
    /// intensity cull uses the catalogue S_ref and is fixed for a call, so the S_ref derivative
    /// has no cull term. Every buffer is overwritten.
    ///
    /// # Errors
    ///
    /// Those of [`cross_section_state_jacobian`](Self::cross_section_state_jacobian) and of
    /// [`line_jacobian_layout`](Self::line_jacobian_layout), and [`Error::InvalidInput`] if
    /// `line_jac` has the wrong length. On error, the three buffers are left unchanged.
    #[allow(clippy::too_many_arguments)] // the values and the two blocks are separate buffers
    pub fn cross_section_jacobian(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        derivatives: Derivatives<'_>,
        out: &mut [f64],
        state_jac: &mut [f64],
        line_jac: &mut [f64],
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        let states = derivatives.states;
        check_states(states)?;
        let layout = self.line_jacobian_layout(grid, derivatives.lines)?;
        let n = [states.len(), conditions.len(), grid.len()];
        check_len("state_jac", state_jac.len(), &n)?;
        let n_lines = [conditions.len(), layout.total_nnz()];
        check_len("line_jac", line_jac.len(), &n_lines)?;
        let ratios = self.prepare(grid, conditions, out.len())?;
        if grid.is_empty() || conditions.is_empty() {
            return Ok(());
        }
        let call = tile::Call {
            grid,
            conditions,
            ratios: &ratios,
        };
        if layout.n_params() == 0 {
            return self.state_tasks(&call, states, out, state_jac, pool);
        }
        let buffers = (out, state_jac, line_jac);
        match states {
            [] => self.combined_tasks(&call, &[], &layout, buffers, pool),
            [a] => self.combined_tasks(&call, &[*a], &layout, buffers, pool),
            [a, b] => self.combined_tasks(&call, &[*a, *b], &layout, buffers, pool),
            [a, b, c] => self.combined_tasks(&call, &[*a, *b, *c], &layout, buffers, pool),
            // Unreachable, as in `state_tasks`.
            _ => {
                return Err(Error::InvalidInput(format!(
                    "at most 3 state directions, not {}",
                    states.len()
                )));
            }
        }
        Ok(())
    }

    /// Every combined task of a call, for N state directions: `buffers` holds `out`,
    /// `state_jac` and `line_jac`.
    fn combined_tasks<const N: usize>(
        &self,
        call: &tile::Call<'_>,
        states: &[State; N],
        layout: &LineJacobianLayout,
        (out, state_jac, line_jac): (&mut [f64], &mut [f64], &mut [f64]),
        pool: Option<&ThreadPool>,
    ) {
        let n_grid = call.grid.len();
        let mut tasks = tile::split::<N>(out, state_jac, n_grid);
        tile::split_lines(&mut tasks, line_jac, layout, n_grid);
        run(pool, tasks, |task| {
            self.combined_task(call, states, layout, task)
        });
    }

    /// The state Jacobian's tasks (σ alone for no direction), dispatched on the number of
    /// directions.
    fn state_tasks(
        &self,
        call: &tile::Call<'_>,
        states: &[State],
        out: &mut [f64],
        jac: &mut [f64],
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        match states {
            [] => {
                let tasks = tile::split::<0>(out, jac, call.grid.len());
                run(pool, tasks, |task| self.values_task(call, task));
            }
            [a] => self.jacobian_tasks(call, &[*a], out, jac, pool),
            [a, b] => self.jacobian_tasks(call, &[*a, *b], out, jac, pool),
            [a, b, c] => self.jacobian_tasks(call, &[*a, *b, *c], out, jac, pool),
            // Defensive and unreachable: there are three directions and the callers reject a
            // repeat (`check_states`), so `states` has at most 3 elements. An error rather than
            // a panic, should `State` ever gain a variant.
            _ => {
                return Err(Error::InvalidInput(format!(
````

In `absrbrs/src/engine/mod.rs`, replace

````rust
}

/// `InvalidInput` unless `grid` is finite and strictly increasing.
fn validate_grid(grid: &[f64]) -> Result<()> {
````

with

````rust
}

/// `InvalidInput` if a state direction is requested twice.
fn check_states(states: &[State]) -> Result<()> {
    for (k, s) in states.iter().enumerate() {
        if states[..k].contains(s) {
            return Err(Error::InvalidInput(format!(
                "the state direction {s:?} is requested twice"
            )));
        }
    }
    Ok(())
}

/// `InvalidInput` unless `grid` is finite and strictly increasing.
fn validate_grid(grid: &[f64]) -> Result<()> {
````

In `absrbrs/src/lib.rs`, replace

````rust
mod test_data;

pub use engine::{Condition, LineByLine, LineJacobianLayout, LineParam, Options, State, TILE};
pub use error::{Error, Result};
````

with

````rust
mod test_data;

pub use engine::{
    Condition, Derivatives, LineByLine, LineJacobianLayout, LineParam, Options, State, TILE,
};
pub use error::{Error, Result};
````

- [ ] **Step 4: Run the tests**

Run:
```bash
cargo test -p absrbrs --lib engine
cargo test -p absrbrs --lib profile
cargo test -p absrbrs --test engine_lines
```
Expected: PASS: `line_block_equals_a_naive_dense_sum_bitwise` and `values_equal_a_naive_sum_bitwise`; the three profile tests (ranged against point-by-point, now through `for_each_triplet`); 8 tests of `engine_lines`, including `values_and_state_rows_equal_the_state_jacobian_bitwise` and `offsets_and_scales_are_sums_of_single_parameters`.

The bitwise test against the naive sum also detects bookkeeping errors that stay in bounds: in planning, adding 1 to the value index of one parameter on tiles after the first made it fail.

- [ ] **Step 5: Check that the state path kept its speed**

`add_values_and_derivatives` now runs through `for_each_triplet` with a closure for the line terms (empty on the state path). Run:
```bash
cargo bench -p absrbrs --bench engine -- --quick --baseline task1-before '^engine/(o2|co2)/jacobian/1t$'
```
Expected: within about ±3%. In planning (load average about 12, against the Task 1 baseline): O₂ 8.382 s against 8.374 s, CO₂ 11.62 s against 11.47 s (+1.3%).

- [ ] **Step 6: Run every check**

Run:
```bash
cargo fmt --all
ABSRBRS_REQUIRE_REFERENCE_DATA=1 cargo test -p absrbrs
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p absrbrs --no-deps --document-private-items
cargo +1.85.0 check --workspace --lib
```
Expected: all pass, with no warnings.

- [ ] **Step 7: Commit**

```bash
git add absrbrs/src/profile/mod.rs absrbrs/src/state/mod.rs absrbrs/src/state/jacobian.rs \
    absrbrs/src/engine/params.rs absrbrs/src/engine/tile.rs absrbrs/src/engine/mod.rs absrbrs/src/lib.rs \
    absrbrs/tests/engine_lines.rs
git commit -m "feat(engine): cross_section_jacobian, state and line-parameter derivatives in one pass

Derivatives { states, lines }; one kernel triplet per point feeds sigma, the
dense state block (bitwise equal to cross_section_state_jacobian) and the
window-sparse line block, whose per-tile parts are contiguous. The line block
equals a naive dense sum bitwise.

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 4: The Arb reference for the line fields, and finite differences of every field

**Files:**
- Modify: `reference/absrbrs_reference/generators/cross_section.py`, `reference/absrbrs_reference/generators/__init__.py`, `reference/tests/test_cross_section.py`
- Create (generated): `reference/data/cross_section_lines.jsonl`; modify (generated): `reference/data/manifest.json`
- Test: `absrbrs/tests/cross_section_reference.rs` (every field of every line against Arb, both tiers), `absrbrs/tests/engine_lines.rs` (every field of every line against Richardson differences)

**Interfaces:**
- Consumes: Task 3's `cross_section_jacobian`, `Derivatives::new`, `line_jacobian_layout`, `LineParam::single`; the generator's `line_state.line_shape`, `kernel`, `lines`, `partition_values`, `CONDITIONS`, `CUTOFF`, `STEP`, `_UNIFORM`, `_CLUSTER`.
- Produces: the generator `cross_section_lines` (`cross_section.generate_lines`, with `LINE_GRID`, `LINE_CONDITIONS`, `FIELD_SCALES`, `DEFAULTS`, `ENTERS`, `perturbed` and `evaluate_lines`) and its file: one record per condition (cases `condition=1`, `condition=4`, `condition=7`, indices into `CONDITIONS`) with the inputs of the `cross_section` records (`grid` = `LINE_GRID`) and the outputs `d_<field>[<k>]` and `scale_<field>[<k>]` for every field and every line k in the generator's order (the Rust test maps k to the sorted list by ν₀).

The reference follows the state derivatives' (design §6): ∂q/∂p by central differences in Arb at 512 bits with a step of 2⁻⁸⁰ times the larger of |p| and a scale of the field, so the truncation error is about 2⁻¹⁶⁰ relative; the term scale S = Σ (|a K| + (|b + c x| + |d|)·|w′|) with the |w′| of the Arb kernel. An absent n_self or δ_self is perturbed from its default (the partial at the default), and perturbing n_air or δ_air leaves an absent n_self or δ_self following it. The components of q a field does not enter (spec §5.2, `ENTERS`) get an exact zero: a difference of two equal Arb balls is only bounded by their radii, which made the scale of ∂σ/∂S_ref a ball [0 ± 10⁻¹³²] where its true value is 10⁻²⁷⁰ (the far Gaussian tail at p = 0), and the record's 100-bit tightness check failed.

The grid is coarser than the state reference's (decision 3 above): 995 to 1005 cm⁻¹ every 0.1, the 48-point cluster around line 0's centre (|x| up to about 30 at p = 0), the three points of the state grid just inside |z| = 6 where the Accurate tier's derivative errors are largest (999.993472, 999.993778 and 1000.006216, added in review) and the point beyond every window, 153 points. The conditions: p = 0 at 296 K (only ν₀ and S_ref act; every width, shift, E″ and δ′_air derivative must be exactly zero), 150 K at 1 atm with VMR 0.2, and 260 K at 300 Pa with VMR 0.1 (a Doppler core, T ≠ 296 K). The file is 2.9 MB.

The finite differences (design §6) perturb one line at a time with `LineList::with_column`, on that line alone (the other lines do not depend on its fields; in planning their rounding swamped the differences of weak lines near strong ones, 2.3e-6 for δ′_air of line 2 next to line 1's peak), with steps that move no grid point across a window edge (no grid point lies within 1e-4 cm⁻¹ of one, and ν₀ moves by at most 2e-6 cm⁻¹).

- [ ] **Step 1: The generator and its tests**

In `reference/absrbrs_reference/generators/cross_section.py`, replace

````python
cutoff and the partition values as inputs, and ``values``, ``d_<state>`` and ``scale_<state>``
(state = temperature, pressure, vmr) as outputs over the grid.
"""

````

with

````python
cutoff and the partition values as inputs, and ``values``, ``d_<state>`` and ``scale_<state>``
(state = temperature, pressure, vmr) as outputs over the grid.

The line-field derivatives (`generate_lines`, file ``cross_section_lines.jsonl``) are made the
same way: ∂σ/∂p for every field p of every line k, with the derivatives of that line's q by
central differences in Arb with a step of 2^-80 times the larger of |p| and a scale of the
field (`FIELD_SCALES`). An absent n_self or δ_self is perturbed from its default (the partial
at the default), and perturbing n_air or δ_air leaves an absent n_self or δ_self following it,
so ∂/∂n_air and ∂/∂δ_air include the self terms there. The windows stay on the catalogue ν₀
(the engine's convention for ∂/∂ν₀). Outputs ``d_<field>[<k>]`` and ``scale_<field>[<k>]``, k
in the order of `LINES`, on the coarser `LINE_GRID` at the three `LINE_CONDITIONS`, one record
per condition (case ``condition=<k>``, k indexing `CONDITIONS`).
"""

````

In `reference/absrbrs_reference/generators/cross_section.py`, replace

````python
STATES = ("temperature", "pressure", "vmr")


def partition_values(temperature: float) -> list[dict]:
````

with

````python
STATES = ("temperature", "pressure", "vmr")

#: The grid of the line-field derivatives: 995 to 1005 cm⁻¹ every 0.1 (every other point of the
#: uniform part), the cluster around line 0's centre and the point beyond every window (150
#: points). It keeps the file small: 120 outputs per record.
LINE_GRID = [*sorted({*_UNIFORM[::2], *_CLUSTER}), 1020.0]
#: The conditions of the line-field derivatives (indices into `CONDITIONS`): p = 0 at 296 K, where
#: only ν₀ and S_ref act (every width, shift and E″ derivative vanishes); 150 K at 1 atm with
#: VMR 0.2 (pressure broadening, self terms); and 260 K at 300 Pa with VMR 0.1 (a Doppler core,
#: with T ≠ 296 K for E″ and δ′_air).
LINE_CONDITIONS = (1, 4, 7)
#: Each field's step is STEP times the larger of |value| and this.
FIELD_SCALES = {
    "nu": Fraction(1),
    "s_ref": Fraction(1e-25),
    "e_lower": Fraction(1),
    "gamma_air": Fraction(1, 100),
    "gamma_self": Fraction(1, 100),
    "n_air": Fraction(1),
    "n_self": Fraction(1),
    "delta_air": Fraction(1, 1000),
    "deltap_air": Fraction(1, 10**5),
    "delta_self": Fraction(1, 1000),
}
#: The fields an absent optional field defaults to.
DEFAULTS = {"n_self": "n_air", "delta_self": "delta_air"}
#: The components of q that each field enters (spec §5.2); the others have an exactly zero
#: derivative, which a difference of two equal Arb balls would only bound by their radii.
ENTERS = {
    "nu": ("amplitude", "centre", "doppler_width", "y"),
    "s_ref": ("amplitude",),
    "e_lower": ("amplitude",),
    "gamma_air": ("y",),
    "gamma_self": ("y",),
    "n_air": ("y",),
    "n_self": ("y",),
    "delta_air": ("centre",),
    "deltap_air": ("centre",),
    "delta_self": ("centre",),
}


def partition_values(temperature: float) -> list[dict]:
````

In `reference/absrbrs_reference/generators/cross_section.py`, replace

````python


def generate() -> tuple[int, list[dict]]:
    records = []
````

with

````python


def perturbed(line: dict, field: str, delta: Fraction) -> dict:
    """A copy of ``line`` with ``field`` moved by ``delta`` (from its default when absent)."""
    out = dict(line)
    value = out[field] if out[field] is not None else out[DEFAULTS[field]]
    out[field] = Fraction(value) + delta
    return out


def evaluate_lines(
    lines: list[dict], condition: tuple[float, float, float], partition: list[dict]
) -> dict[str, list[arb]]:
    """∂σ/∂p and its scale for every field p of every line, on LINE_GRID (see the module
    docs)."""
    t, p, vmr = (Fraction(v) for v in condition)
    n = len(LINE_GRID)
    out = {}
    with ctx.workprec(PRECISION_BITS):
        for k, line in enumerate(lines):
            key = (line["molecule"], line["isotopologue"])
            pv = next(v for v in partition if (v["molecule"], v["isotopologue"]) == key)
            lq = (line_state.exact(pv["q_ref"]) / line_state.exact(pv["q"])).log()
            mass = line["mass"]
            q = line_state.line_shape(t, p, vmr, line, lq, mass)
            dq = {}
            for field in line_state.FIELDS:
                value = line[field] if line[field] is not None else line[DEFAULTS[field]]
                h = STEP * max(abs(Fraction(value)), FIELD_SCALES[field])
                plus = line_state.line_shape(t, p, vmr, perturbed(line, field, h), lq, mass)
                minus = line_state.line_shape(t, p, vmr, perturbed(line, field, -h), lq, mass)
                two_h = 2 * line_state.exact(h)
                dq[field] = {
                    name: (plus[name] - minus[name]) / two_h if name in ENTERS[field] else arb(0)
                    for name in q
                }
            d = {f: [arb(0)] * n for f in line_state.FIELDS}
            scale = {f: [arb(0)] * n for f in line_state.FIELDS}
            for i, nu in enumerate(LINE_GRID):
                # The window test in double arithmetic, on the catalogue ν₀, as the engine.
                if not (line["nu"] - CUTOFF <= nu < line["nu"] + CUTOFF):
                    continue
                x = (line_state.exact(nu) - q["centre"]) / q["doppler_width"]
                kk, k_x, k_y = kernel(x, q["y"])
                dw = (k_x * k_x + k_y * k_y).sqrt()
                a = q["amplitude"]
                for f in line_state.FIELDS:
                    dd = dq[f]
                    dx = -(dd["centre"] + x * dd["doppler_width"]) / q["doppler_width"]
                    terms = (dd["amplitude"] * kk, a * k_x * dx, a * k_y * dd["y"])
                    d[f][i] = terms[0] + terms[1] + terms[2]
                    scale[f][i] = abs(terms[0]) + (abs(a * dx) + abs(a * dd["y"])) * dw
            for f in line_state.FIELDS:
                out[f"d_{f}[{k}]"] = d[f]
                out[f"scale_{f}[{k}]"] = scale[f]
    return out


def generate_lines() -> tuple[int, list[dict]]:
    records = []
    line_list = lines()
    for k in LINE_CONDITIONS:
        condition = CONDITIONS[k]
        partition = partition_values(condition[0])
        inputs = {
            "temperature": condition[0],
            "pressure": condition[1],
            "vmr": condition[2],
            "cutoff": CUTOFF,
            "grid": LINE_GRID,
            "lines": line_list,
            "partition": partition,
        }
        outputs = evaluate_lines(line_list, condition, partition)
        records.append(
            record("cross_section_lines", f"condition={k}", inputs, outputs, label="certified")
        )
    return PRECISION_BITS, records


def generate() -> tuple[int, list[dict]]:
    records = []
````

In `reference/absrbrs_reference/generators/__init__.py`, replace

````python
GENERATORS: dict[str, Generator] = {
    "cross_section": cross_section.generate,
    "faddeeva": faddeeva.generate,
    "line_state": line_state.generate,
````

with

````python
GENERATORS: dict[str, Generator] = {
    "cross_section": cross_section.generate,
    "cross_section_lines": cross_section.generate_lines,
    "faddeeva": faddeeva.generate,
    "line_state": line_state.generate,
````

In `reference/tests/test_cross_section.py`, replace

````python
"""The cross-section reference: tight balls, the windows, and identities of the derivatives."""

from itertools import pairwise

from flint import arb, ctx

from absrbrs_reference.generators import cross_section as cs


````

with

````python
"""The cross-section reference: tight balls, the windows, and identities of the derivatives."""

import sys
from itertools import pairwise

from flint import arb, ctx

from absrbrs_reference.generators import cross_section as cs
from absrbrs_reference.generators import line_state


````

Append to `reference/tests/test_cross_section.py`:

````python

def test_line_records_cover_every_field_of_every_line_and_are_tight():
    bits, records = cs.generate_lines()
    assert bits == 512
    assert [r["case"] for r in records] == ["condition=1", "condition=4", "condition=7"]
    n = len(cs.LINE_GRID)
    assert n == 150 and cs.LINE_GRID[-1] == 1020.0
    names = {
        f"{kind}_{f}[{k}]"
        for kind in ("d", "scale")
        for f in line_state.FIELDS
        for k in range(len(cs.LINES))
    }
    for r in records:
        assert set(r["outputs"]) == names
        for name, out in r["outputs"].items():
            assert len(out["hi"]) == n, name
            for hi, err in zip(out["hi"], out["err"], strict=True):
                # Below the smallest normal double (the far Gaussian tails at p = 0) a double
                # cannot hold 100 bits; a zero may carry the radius of the differences of q.
                tiny = abs(hi) < sys.float_info.min and err < 1e-100
                assert err <= 2.0**-100 * abs(hi) or tiny, name


def test_line_derivative_scales_bound_the_derivatives():
    _, records = cs.generate_lines()
    for r in records:
        for f in line_state.FIELDS:
            for k in range(len(cs.LINES)):
                d, scale = r["outputs"][f"d_{f}[{k}]"], r["outputs"][f"scale_{f}[{k}]"]
                assert all(abs(a) <= b for a, b in zip(d["hi"], scale["hi"], strict=True))


def test_only_nu_and_s_ref_act_at_zero_pressure_and_296_k():
    _, records = cs.generate_lines()
    at_zero = next(r for r in records if r["inputs"]["pressure"] == 0.0)
    assert at_zero["inputs"]["temperature"] == 296.0
    for f in line_state.FIELDS:
        for k in range(len(cs.LINES)):
            values = at_zero["outputs"][f"d_{f}[{k}]"]["hi"]
            if f in ("nu", "s_ref") and k in (0, 1):
                assert any(v != 0 for v in values), (f, k)
            else:
                assert all(v == 0 for v in values), (f, k)


def test_the_s_ref_derivative_is_the_line_profile_per_unit_s_ref():
    lines = cs.lines()
    condition = cs.CONDITIONS[7]
    partition = cs.partition_values(condition[0])
    d = cs.evaluate_lines(lines, condition, partition)
    with ctx.workprec(cs.PRECISION_BITS):
        for k in (0, 1, 2):
            # σ_k on LINE_GRID: σ is linear in S_ref.
            sigma = cs.evaluate([lines[k]], condition, partition)["values"]
            on_grid = [sigma[cs.GRID.index(nu)] for nu in cs.LINE_GRID]
            s_ref = line_state.exact(lines[k]["s_ref"])
            for v, dv in zip(on_grid, d[f"d_s_ref[{k}]"], strict=True):
                assert abs(v - s_ref * dv) <= arb(2) ** -150 * abs(v), k


def test_absent_self_fields_follow_their_defaults():
    # Line 1 has neither n_self nor δ_self. With them made present at their defaults, the tied
    # derivative is the sum of the two partials: ∂/∂n_air (tied) = ∂/∂n_air + ∂/∂n_self.
    lines = cs.lines()
    condition = cs.CONDITIONS[4]
    partition = cs.partition_values(condition[0])
    tied = cs.evaluate_lines([lines[1]], condition, partition)
    explicit = dict(lines[1], n_self=lines[1]["n_air"], delta_self=lines[1]["delta_air"])
    untied = cs.evaluate_lines([explicit], condition, partition)
    with ctx.workprec(cs.PRECISION_BITS):
        for own, other in (("n_air", "n_self"), ("delta_air", "delta_self")):
            for t, u, v in zip(
                tied[f"d_{own}[0]"], untied[f"d_{own}[0]"], untied[f"d_{other}[0]"], strict=True
            ):
                assert abs(t - (u + v)) <= arb(2) ** -150 * (abs(t) + abs(u) + abs(v)), own
            # The partial at the default is the same either way.
            for t, u in zip(tied[f"d_{other}[0]"], untied[f"d_{other}[0]"], strict=True):
                assert abs(t - u) <= arb(2) ** -150 * abs(u), other
````

Run: `uv run --directory reference python -m pytest -q tests/test_cross_section.py`
Expected: PASS, 12 tests (5 new), in a few seconds.

- [ ] **Step 2: Generate the data**

Run:
```bash
uv run --directory reference python -m absrbrs_reference generate --only cross_section_lines
shasum -a 256 reference/data/cross_section_lines.jsonl
git status --short reference/data
```
Expected: `cross_section_lines.jsonl: 3 records`, about 2.9 MB; SHA-256 `0f40a0c30ae5f0cd87f146d86d95b3644a8e426c1a350b1fb0ce47e78f72b1df` (the generator is portable: CI regenerates it on Linux and macOS and compares the bytes); the manifest gains the entry `cross_section_lines.jsonl` (generator `cross_section_lines`, 512 bits, 3 records, that SHA-256). Then regenerate everything and check that nothing else moves:
```bash
uv run --directory reference python -m absrbrs_reference generate
git status --short reference/data
```
Expected: only `cross_section_lines.jsonl` (new) and `manifest.json` (modified).

- [ ] **Step 3: The Rust tests**

In `absrbrs/tests/cross_section_reference.rs`, replace

````rust
//! Cross sections against brute-force Arb sums (reference/data/cross_section.jsonl): six
//! synthetic lines of CO₂ and H₂O on a 631-point grid with W = 5 cm⁻¹, at eight conditions.

mod common;

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineList, isotopologue};
use absrbrs::partition::{PartitionFunction, PartitionValue};
use absrbrs::{Condition, Error, LineByLine, Options, State};
use common::{Record, load};

````

with

````rust
//! Cross sections against brute-force Arb sums: six synthetic lines of CO₂ and H₂O with
//! W = 5 cm⁻¹; the values and state derivatives on a 631-point grid at eight conditions
//! (reference/data/cross_section.jsonl), and the derivatives with respect to every field of
//! every line on a 153-point grid at three of them (reference/data/cross_section_lines.jsonl).

mod common;

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList, isotopologue};
use absrbrs::partition::{PartitionFunction, PartitionValue};
use absrbrs::{Condition, Derivatives, Error, LineByLine, LineParam, Options, State};
use common::{Record, load};

````

Append to `absrbrs/tests/cross_section_reference.rs`:

````rust
/// The largest line-field derivative error of `tier` over every record, field and line, with
/// where it occurs, by the metric of [`worst_derivative_error`]: the error relative to
/// max(S, 10⁻³ × the row's largest S), with the reference's term scale S of that line and
/// field. Where S is exactly zero (every width, shift and E″ derivative at p = 0 and 296 K,
/// and beyond the line's window) the derivative must be exactly zero.
fn worst_line_derivative_error(tier: Tier) -> Worst {
    let records = load("cross_section_lines.jsonl");
    assert_eq!(records.len(), 3);
    let mut worst = Worst::default();
    for r in &records {
        let (list, partition, grid, condition) = setup(r);
        // The generator numbers the lines in its own order; the list sorts them by ν₀.
        let nu = list.column(LineField::Nu).unwrap();
        let index: Vec<usize> = r.inputs["lines"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| nu.iter().position(|&v| v == number(&l["nu"])).unwrap())
            .collect();
        let params: Vec<LineParam> = index
            .iter()
            .flat_map(|&i| LineField::ALL.map(|f| LineParam::single(i, f)))
            .collect();
        let options = Options::default()
            .with_tier(tier)
            .with_cutoff(r.input_f64("cutoff"));
        let lbl = LineByLine::new(&list, partition, options).unwrap();
        let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
        let n = grid.len();
        let mut out = vec![0.0; n];
        let mut line_jac = vec![0.0; layout.values_len(1).unwrap()];
        let derivatives = Derivatives::new(&[], &params);
        lbl.cross_section_jacobian(
            &grid,
            &[condition],
            derivatives,
            &mut out,
            &mut [],
            &mut line_jac,
            None,
        )
        .unwrap();
        let mut case = Worst::default();
        for j in 0..params.len() {
            let (k, field) = (j / LineField::COUNT, LineField::ALL[j % LineField::COUNT]);
            let mut row = vec![0.0; n];
            let mut values = line_jac[layout.value_range(j, 0)].iter();
            for segment in layout.segments(j) {
                for v in &mut row[segment.clone()] {
                    *v = *values.next().unwrap();
                }
            }
            let name = format!("{}[{k}]", field.name());
            let reference = r.output(&format!("d_{name}"));
            let scale = r.output(&format!("scale_{name}"));
            let largest = scale.hi.iter().fold(0.0f64, |m, &v| m.max(v));
            for i in 0..n {
                let v = row[i];
                if scale.hi[i] == 0.0 {
                    assert_eq!(v, 0.0, "{}: ∂σ/∂{name}[{i}]", r.case);
                    continue;
                }
                let err = ((v - reference.hi[i]) - reference.lo[i]).abs();
                let nan = |e: f64| if e.is_nan() { f64::INFINITY } else { e };
                let error = nan(err / scale.hi[i].max(1e-3 * largest));
                if error > case.error {
                    case.error = error;
                    case.at = format!("{}, ∂σ/∂{name}, ν = {}", r.case, grid[i]);
                }
                case.unfloored = case.unfloored.max(nan(err / scale.hi[i]));
            }
        }
        eprintln!(
            "  {tier:?}: worst {:e} at {} ({:e} without the floor)",
            case.error, case.at, case.unfloored
        );
        if case.error > worst.error {
            (worst.error, worst.at) = (case.error, case.at);
        }
        worst.unfloored = worst.unfloored.max(case.unfloored);
    }
    worst
}

/// The Accurate tier to 1e-12 of the term scale, as for the state derivatives (whose margin
/// to the bound is only about 1.1×; see `accurate_state_derivatives_match_arb`).
#[test]
fn accurate_line_derivatives_match_arb() {
    let w = worst_line_derivative_error(Tier::Accurate);
    eprintln!(
        "Accurate line derivatives vs Arb: worst {:e} at {} ({:e} without the floor)",
        w.error, w.at, w.unfloored
    );
    assert!(w.error <= 1e-12, "{:e} at {}", w.error, w.at);
}

/// The Fast tier to 1e-5 of the term scale, its kernel's derivative bound relative to |w′|.
#[test]
fn fast_line_derivatives_meet_the_kernel_bound() {
    let w = worst_line_derivative_error(Tier::Fast);
    eprintln!(
        "Fast line derivatives vs Arb: worst {:e} at {} ({:e} without the floor)",
        w.error, w.at, w.unfloored
    );
    assert!(w.error <= 1e-5, "{:e} at {}", w.error, w.at);
}
````

In `absrbrs/tests/engine_lines.rs`, replace

````rust
//! Line-parameter derivatives through the public API: the layout of the line block, the
//! validation of the parameters, and the forward block against the state Jacobian and against
//! itself.

use absrbrs::faddeeva::Tier;
````

with

````rust
//! Line-parameter derivatives through the public API: the layout of the line block, the
//! validation of the parameters, the forward block against the state Jacobian and against
//! itself, and every field against Richardson-extrapolated finite differences.

use absrbrs::faddeeva::Tier;
````

Append to `absrbrs/tests/engine_lines.rs`:

````rust
/// The step of the central differences in `field`, absolute: ν₀ moves by 2e-6 cm⁻¹ (x by about
/// 0.002 in the Doppler core at 300 Pa, and no grid point crosses a window edge: none lies
/// within 1e-4 cm⁻¹ of one), the shifts by 1e-4 and 1e-6 cm⁻¹ atm⁻¹ (K⁻¹), the exponents by
/// 1e-3, and the others by 1e-3 of their value (of 100 cm⁻¹ for E″ below 100 cm⁻¹).
fn step(field: LineField, value: f64) -> f64 {
    match field {
        LineField::Nu => 2e-6,
        LineField::NAir | LineField::NSelf => 1e-3,
        LineField::DeltaAir | LineField::DeltaSelf => 1e-4,
        LineField::DeltapAir => 1e-6,
        LineField::ELower => 1e-3 * value.max(100.0),
        _ => 1e-3 * value,
    }
}

/// Every field of every line against Richardson-extrapolated central differences of the values
/// on the Accurate tier, the list perturbed with `LineList::with_column`: perturbing an absent
/// n_self or δ_self makes it present at its default ± h (the partial at the default), and
/// perturbing n_air or δ_air leaves an absent n_self or δ_self following it (the tie rule).
/// The error at each point is measured relative to max(|∂σ/∂θ|, 10⁻³ × the row's largest
/// |∂σ/∂θ|), as for the state directions; a row that is exactly zero (E″ and δ′_air at 296 K)
/// must have exactly zero differences.
#[test]
fn every_field_matches_richardson_finite_differences() {
    let list = lines();
    let options = Options::default().with_tier(Tier::Accurate);
    let lbl = calculator(options);
    let grid = grid();
    let n = grid.len();
    let params = every_field_of_every_line();
    let (_, _, line_jac, layout) = jacobian(&lbl, &grid, &CONDITIONS, &[], &params).unwrap();
    let mut worst = (0.0f64, String::new());
    for (j, (l, field)) in (0..6)
        .flat_map(|l| LineField::ALL.map(|f| (l, f)))
        .enumerate()
    {
        // Line l alone: the other lines do not depend on its fields, and their rounding would
        // swamp its differences where they are stronger.
        let nu0 = list.value(LineField::Nu, l);
        let alone = list.select(None, None, Some((nu0, nu0)));
        assert_eq!(alone.len(), 1);
        let value = list.value(field, l);
        let h = step(field, value);
        let at = |h: f64| {
            let shifted = alone.with_column(field, vec![value + h]).unwrap();
            let lbl = LineByLine::new(&shifted, tips2021(), options.with_cutoff(CUTOFF)).unwrap();
            let mut out = vec![0.0; n * CONDITIONS.len()];
            lbl.cross_section(&grid, &CONDITIONS, &mut out, None)
                .unwrap();
            out
        };
        let central = |h: f64| -> Vec<f64> {
            let (p, m) = (at(h), at(-h));
            p.iter().zip(&m).map(|(p, m)| (p - m) / (2.0 * h)).collect()
        };
        let (d1, d2) = (central(h), central(h / 2.0));
        for (c, condition) in CONDITIONS.iter().enumerate() {
            let row = dense(&layout, &line_jac, j, c);
            let largest = row.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for i in 0..n {
                let fd = (4.0 * d2[c * n + i] - d1[c * n + i]) / 3.0;
                if largest == 0.0 {
                    assert_eq!(
                        fd, 0.0,
                        "line {l}, {field:?}, {condition:?}, ν = {}",
                        grid[i]
                    );
                    continue;
                }
                let err = (row[i] - fd).abs() / row[i].abs().max(1e-3 * largest);
                assert!(
                    err <= 1e-8,
                    "line {l}, {field:?}, {condition:?}, ν = {}: {err:e}",
                    grid[i]
                );
                if err > worst.0 {
                    worst = (
                        err,
                        format!("line {l}, {field:?}, {condition:?}, ν = {}", grid[i]),
                    );
                }
            }
        }
    }
    eprintln!(
        "line fields vs Richardson differences: worst {:e} at {}",
        worst.0, worst.1
    );
}
````

- [ ] **Step 4: Run them**

Run:
```bash
ABSRBRS_REQUIRE_REFERENCE_DATA=1 cargo test -p absrbrs --test cross_section_reference --test engine_lines -- --nocapture 2>&1 \
    | grep -E 'vs Arb|Richardson|test result'
```
Expected: PASS, with (planning values; yours should agree to about two digits)
```
Accurate line derivatives vs Arb: worst 9.150484186183936e-13 at condition=7, ∂σ/∂gamma_air[0], ν = 1000.006216 (9.150484186183936e-13 without the floor, at condition=7, ∂σ/∂gamma_air[0], ν = 1000.006216)
Fast line derivatives vs Arb: worst 4.778032598099119e-7 at condition=4, ∂σ/∂e_lower[2], ν = 999.7 (1e0 without the floor, at condition=1, ∂σ/∂s_ref[0], ν = 999.9698333333333)
line fields vs Richardson differences: worst 3.7011147776641847e-9 at line 4, GammaSelf, Condition { temperature: 296.0, pressure: 101325.0, vmr: 0.01 }, ν = 1003.57187
```
and the state results unchanged (Accurate 8.9e-13, Fast 4.2e-7, values 7.8e-14 and 3.9e-7). The bounds are those of the state derivatives: 1e-12 (Accurate, a margin of about 1.1×, as for the state derivatives; a finer 1e-7 cm⁻¹ sweep in review found 9.29e-13), 1e-5 (Fast) and 1e-8 (finite differences, a margin of about 2.7×). The Fast tier's "1e0 without the floor" is at p = 0, ∂σ/∂s_ref[0], ν = 999.96983 (x ≈ 27.05, just past X_GAUSS_MAX = 27), where the Fast tier's Lorentzian form returns exactly 0 against a subnormal reference (about 10⁻³¹⁸ of the row's largest scale); the floor (10⁻³ of the row's largest scale) is the metric's. (About 10⁻²⁷⁰ is the reference at the Accurate tier's unfloored worst at p = 0, ν = 999.97225.)

If a bound fails, do not loosen it: find the cause (systematic-debugging), and report it.

- [ ] **Step 5: Run every check**

Run:
```bash
cargo fmt --all
uv run ruff format . && uv run ruff check .
ABSRBRS_REQUIRE_REFERENCE_DATA=1 cargo test -p absrbrs
uv run --directory reference python -m pytest -q
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
```
Expected: all pass (the reference suite: 102 tests).

- [ ] **Step 6: Commit**

```bash
git add reference/absrbrs_reference/generators/cross_section.py reference/absrbrs_reference/generators/__init__.py \
    reference/tests/test_cross_section.py reference/data/cross_section_lines.jsonl reference/data/manifest.json \
    absrbrs/tests/cross_section_reference.rs absrbrs/tests/engine_lines.rs
git commit -m "test(engine): line-field derivatives against Arb and Richardson differences

A cross_section_lines generator: d sigma/d(every field of every line) by
512-bit central differences of q, with the |w'| term scale, on a 153-point grid
at three conditions. Accurate 9.2e-13, Fast 4.8e-7 of the term scale;
Richardson differences of every field 3.7e-9.

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 5: The adjoint: `cross_section_vjp` and `LineGradient`

**Files:**
- Create: `absrbrs/src/engine/adjoint.rs`
- Modify: `absrbrs/src/engine/mod.rs`, `absrbrs/src/engine/tile.rs`, `absrbrs/src/profile/mod.rs`, `absrbrs/src/lib.rs`
- Test: `absrbrs/src/engine/mod.rs` (unit test: dot products against the forward derivatives, relative to the term scale), `absrbrs/tests/engine_lines.rs` (unit cotangents, shapes and culled lines, argument checks)

**Interfaces:**
- Consumes: Task 3's `cross_section_jacobian`, `Coefficients`, `for_each_triplet`, `tile::{Call, combine}`, `LineByLine::{candidate_lines, window, partition_ratios, list_index, list_len}`, `engine::{check_len, run, validate_grid, validate_conditions}`; `tile`'s `condition` (made `pub(super)` here).
- Produces, public (re-exported as `absrbrs::LineGradient`):
  - `pub struct LineGradient` (`Clone`, `Debug`, `PartialEq`) with `pub fn field(&self, field: LineField) -> &[f64]` (one value per line of the original list, in its order; zero for culled lines), `pub fn state(&self) -> &[f64]` (`[condition][T, p, VMR]`), `pub fn n_conditions(&self) -> usize` and `pub fn into_parts(self) -> ([Vec<f64>; LineField::COUNT], Vec<f64>)`;
  - `pub fn LineByLine::cross_section_vjp(&self, grid: &[f64], conditions: &[Condition], grad: &[f64], pool: Option<&ThreadPool>) -> Result<LineGradient>`, with `grad` row-major `[condition][grid point]`.
- Produces, crate-private: `profile::adjoint_sums(grid: &[f64], g: &[f64], p: &LineProfile, tier: Tier) -> [f64; 4]` (G₀ = Σ gᵢ K, G₁ = Σ gᵢ K_x, G₂ = Σ gᵢ xᵢ K_x, G₃ = Σ gᵢ K_y, in grid order), `profile::Coefficients::dot(&self, g: &[f64; 4]) -> f64` (a·G₀ + b·G₁ + c·G₂ + d·G₃), and the test helper `#[cfg(test)] Coefficients::magnitude(&self, x: f64, k: Kernel) -> f64` (|a K| + |(b + c x) K_x| + |d K_y|).

How it works (design §4, with decisions 1 and 2 above): for each (condition, line) the window is summed in one piece, in grid order, into the four adjoint sums; then ∂L/∂(each field) and ∂L/∂(T, p, VMR) of that line at that condition are Coefficients::new(q, ∂q/∂θ)·G, with the forward coefficients. The tasks are (condition, chunk of `CHUNK` = 64 lines) pairs on the caller's pool; the conditions run in batches of at most `MAX_BATCH` = 64 conditions and `BATCH_BYTES` = 32 MiB of contributions (13 values per line and condition). After each batch, the contributions are added, one term at a time, into each line's field gradients in condition order and into each condition's state gradient in line order. Every bit of the result is therefore independent of the thread count, the tiles, `CHUNK` and the batch size; Task 6 tests that.

Errors are those of `cross_section` (with `grad` checked for its length as `out` is), and `InvalidInput` if a value of `grad` is not finite (`grad is not finite: {g} at index {i}`).

- [ ] **Step 1: Write the failing tests**

In `absrbrs/src/engine/mod.rs`, replace

````rust
    use crate::partition::tips2021;
    use crate::profile::{Coefficients, LineProfile};
    use crate::state::{StateCondition, line_shape, line_shape_line_jacobian, line_shift};

    /// 40 lines of two CO₂ isotopologues and H₂O between 960 and 1040 cm⁻¹, on a grid from 980
````

with

````rust
    use crate::partition::tips2021;
    use crate::profile::{Coefficients, LineProfile};
    use crate::state::{
        StateCondition, line_shape, line_shape_line_jacobian, line_shape_state_jacobian, line_shift,
    };

    /// 40 lines of two CO₂ isotopologues and H₂O between 960 and 1040 cm⁻¹, on a grid from 980
````

In `absrbrs/src/engine/mod.rs`, replace

````rust
            }
        }
    }
}
````

with

````rust
            }
        }
    }

    /// A deterministic pseudo-random cotangent in [−1, 1), one value per (condition, point).
    fn cotangent(n: usize) -> Vec<f64> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
            })
            .collect()
    }

    /// The term scales at one point: Σ over the lines of |a K| + |(b + c x) K_x| + |d K_y|, for
    /// each state direction (T, p, VMR) and each parameter (`resolved`: its entries).
    fn term_scales(
        lbl: &LineByLine,
        c: &Condition,
        nu: f64,
        resolved: &[Vec<(usize, LineField, f64)>],
    ) -> ([f64; 3], Vec<f64>) {
        let sc = StateCondition {
            temperature: c.temperature,
            pressure: c.pressure,
            vmr: c.vmr,
        };
        let w = lbl.options.cutoff;
        let (mut states, mut params) = ([0.0; 3], vec![0.0; resolved.len()]);
        for (l, line) in lbl.lines.iter().enumerate() {
            let nu0 = line.params.nu;
            if !(nu0 - w <= nu && nu < nu0 + w) {
                continue;
            }
            let s = lbl.species[line.species];
            let value = lbl
                .partition
                .evaluate(s.molecule, s.isotopologue, c.temperature)
                .unwrap();
            let ratio = PartitionRatio {
                log_q_ratio: s.ln_q_ref - value.q.ln(),
                dlnq_dt: value.dlnq_dt,
            };
            let (q, dq) = line_shape_state_jacobian(&sc, &line.params, &line.constants, ratio);
            let (_, dl) = line_shape_line_jacobian(&sc, &line.params, &line.constants, ratio);
            let p = LineProfile::new(nu0, line_shift(&sc, &line.params), &q);
            let x = p.x(nu);
            let k = faddeeva::kernel(x, p.y, lbl.options.tier);
            for (s, d) in states.iter_mut().zip([dq.temperature, dq.pressure, dq.vmr]) {
                *s += Coefficients::new(&q, &d).magnitude(x, k);
            }
            for (j, entries) in resolved.iter().enumerate() {
                let weights: Vec<(LineField, f64)> = entries
                    .iter()
                    .filter(|e| e.0 == l)
                    .map(|e| (e.1, e.2))
                    .collect();
                if !weights.is_empty() {
                    let dq = tile::combine(&dl, &weights);
                    params[j] += Coefficients::new(&q, &dq).magnitude(x, k);
                }
            }
        }
        (states, params)
    }

    /// The adjoint against the forward derivatives: ⟨g, J v⟩ = ⟨Jᵀ g, v⟩ for every state
    /// direction at every condition and every line parameter (v a unit vector), to 1e-12 of
    /// Σ |g| × the term scale (the sums run in different orders, so they differ by rounding).
    #[test]
    fn adjoint_equals_the_forward_derivatives_in_dot_products() {
        let grid = grid();
        let params = line_params();
        let states = [State::Temperature, State::Pressure, State::Vmr];
        let n = grid.len();
        let g = cotangent(CONDITIONS.len() * n);
        let mut worst = 0.0f64;
        // Where the scale is zero (∂σ/∂VMR at p = 0, a parameter off the grid) both are zero.
        let mut check = |forward: f64, adjoint: f64, scale: f64, what: &str| {
            if scale == 0.0 {
                assert_eq!((forward, adjoint), (0.0, 0.0), "{what}");
                return;
            }
            let err = (forward - adjoint).abs() / scale;
            assert!(err <= 1e-12, "{what}: {err:e}");
            worst = worst.max(err);
        };
        for tier in [Tier::Fast, Tier::Accurate] {
            let options = Options::default().with_tier(tier).with_cutoff(5.0);
            let lbl = LineByLine::new(&list(), tips2021(), options).unwrap();
            let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
            let resolved: Vec<_> = params
                .iter()
                .enumerate()
                .map(|(j, p)| lbl.resolve(j, p).unwrap())
                .collect();
            let m = CONDITIONS.len() * n;
            let (mut out, mut state_jac) = (vec![0.0; m], vec![0.0; 3 * m]);
            let mut line_jac = vec![0.0; layout.values_len(CONDITIONS.len()).unwrap()];
            lbl.cross_section_jacobian(
                &grid,
                &CONDITIONS,
                Derivatives::new(&states, &params),
                &mut out,
                &mut state_jac,
                &mut line_jac,
                None,
            )
            .unwrap();
            let gradient = lbl.cross_section_vjp(&grid, &CONDITIONS, &g, None).unwrap();
            let mut forward = vec![0.0; params.len()];
            let mut scale = vec![0.0; params.len()];
            for (c, condition) in CONDITIONS.iter().enumerate() {
                let gc = &g[c * n..(c + 1) * n];
                let mut state_scale = [0.0; 3];
                for (i, &nu) in grid.iter().enumerate() {
                    let (s, p) = term_scales(&lbl, condition, nu, &resolved);
                    for k in 0..3 {
                        state_scale[k] += gc[i].abs() * s[k];
                    }
                    for (a, b) in scale.iter_mut().zip(&p) {
                        *a += gc[i].abs() * b;
                    }
                }
                for k in 0..3 {
                    let row = &state_jac[(k * CONDITIONS.len() + c) * n..][..n];
                    let fwd: f64 = gc.iter().zip(row).map(|(a, b)| a * b).sum();
                    let adj = gradient.state()[3 * c + k];
                    check(
                        fwd,
                        adj,
                        state_scale[k],
                        &format!("{tier:?}, {condition:?}, state {k}"),
                    );
                }
                for (j, f) in forward.iter_mut().enumerate() {
                    let values = &line_jac[layout.value_range(j, c)];
                    let mut points = layout.segments(j).iter().flat_map(|s| s.clone());
                    *f += values
                        .iter()
                        .map(|v| v * gc[points.next().unwrap()])
                        .sum::<f64>();
                }
            }
            for (j, entries) in resolved.iter().enumerate() {
                let adj: f64 = entries
                    .iter()
                    .map(|&(l, field, w)| w * gradient.field(field)[lbl.list_index[l]])
                    .sum();
                check(
                    forward[j],
                    adj,
                    scale[j],
                    &format!("{tier:?}, parameter {j}"),
                );
            }
        }
        eprintln!("adjoint vs forward dot products: worst {worst:e} of the term scale");
    }
}
````

In `absrbrs/tests/engine_lines.rs`, replace

````rust
//! Line-parameter derivatives through the public API: the layout of the line block, the
//! validation of the parameters, the forward block against the state Jacobian and against
//! itself, and every field against Richardson-extrapolated finite differences.

use absrbrs::faddeeva::Tier;
````

with

````rust
//! Line-parameter derivatives and the adjoint through the public API: the layout of the line
//! block, the validation of the parameters, the forward block against the state Jacobian and
//! against itself, every field against Richardson-extrapolated finite differences, and the
//! adjoint against the forward block.

use absrbrs::faddeeva::Tier;
````

Append to `absrbrs/tests/engine_lines.rs`:

````rust
/// A cotangent that is 1 at one (condition, point) and 0 elsewhere picks that point out of the
/// forward derivatives: the gradient of every field of every line, and of every state
/// direction, equals the forward value there, to rounding (the adjoint sums a·G₀ + b·G₁ +
/// c·G₂ + d·G₃, the forward a·K + (b + c·x)·K_x + d·K_y).
#[test]
fn a_unit_cotangent_picks_one_point_of_the_forward_derivatives() {
    let grid = grid();
    let n = grid.len();
    let params = every_field_of_every_line();
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl = calculator(Options::default().with_tier(tier));
        let (_, state_jac, line_jac, layout) =
            jacobian(&lbl, &grid, &CONDITIONS, &STATES, &params).unwrap();
        for (c, i) in [(0, 1000), (1, 1075), (2, 1007), (2, 2047), (0, 2048)] {
            let mut g = vec![0.0; CONDITIONS.len() * n];
            g[c * n + i] = 1.0;
            let gradient = lbl.cross_section_vjp(&grid, &CONDITIONS, &g, None).unwrap();
            assert_eq!(gradient.n_conditions(), 3);
            for (j, (l, field)) in (0..6)
                .flat_map(|l| LineField::ALL.map(|f| (l, f)))
                .enumerate()
            {
                let row = dense(&layout, &line_jac, j, c);
                let largest = row.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let adjoint = gradient.field(field)[l];
                assert!(
                    (adjoint - row[i]).abs() <= 1e-13 * largest,
                    "{tier:?}, ({c}, {i}), line {l}, {field:?}: {adjoint:e} vs {:e}",
                    row[i]
                );
            }
            for k in 0..3 {
                let row = &state_jac[(k * CONDITIONS.len() + c) * n..][..n];
                let largest = row.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let adjoint = gradient.state()[3 * c + k];
                assert!(
                    (adjoint - row[i]).abs() <= 1e-13 * largest,
                    "{tier:?}, ({c}, {i}), state {k}: {adjoint:e} vs {:e}",
                    row[i]
                );
            }
            // Only condition c has a non-zero cotangent.
            for other in (0..3).filter(|&o| o != c) {
                assert_eq!(gradient.state()[3 * other..3 * other + 3], [0.0; 3]);
            }
        }
    }
}

#[test]
fn the_gradient_covers_every_line_of_the_list_and_every_condition() {
    // S_ref ≥ 2e-21 keeps lines 0, 1, 4 and 5 of the sorted list.
    let lbl = calculator(Options::default().with_cull_below(Some(2e-21)));
    let grid = grid();
    let g = vec![1.0; 2 * grid.len()];
    let gradient = lbl
        .cross_section_vjp(&grid, &CONDITIONS[..2], &g, None)
        .unwrap();
    for field in LineField::ALL {
        let v = gradient.field(field);
        assert_eq!(v.len(), 6);
        assert_eq!((v[2], v[3]), (0.0, 0.0), "{field:?}: culled lines");
    }
    assert!(gradient.field(LineField::SRef)[0] > 0.0);
    assert_eq!(gradient.state().len(), 6);
    let (fields, state) = gradient.clone().into_parts();
    assert_eq!(
        fields[LineField::GammaAir as usize],
        gradient.field(LineField::GammaAir)
    );
    assert_eq!(state, gradient.state());
    // An empty grid, no conditions, a grid beyond every window: zeros of the right shapes.
    for (grid, conditions) in [
        (&[][..], &CONDITIONS[..]),
        (&grid[..], &[][..]),
        (&[2000.0, 2001.0][..], &CONDITIONS[..1]),
    ] {
        let g = vec![1.0; grid.len() * conditions.len()];
        let gradient = lbl.cross_section_vjp(grid, conditions, &g, None).unwrap();
        assert_eq!(gradient.n_conditions(), conditions.len());
        assert!(gradient.state().iter().all(|&v| v == 0.0));
        for field in LineField::ALL {
            assert_eq!(gradient.field(field), [0.0; 6]);
        }
    }
}

#[test]
fn vjp_arguments_are_checked() {
    let lbl = calculator(Options::default());
    let grid = [1000.0, 1000.5, 1001.0];
    let ok = [0.5; 3];
    type Case<'a> = (&'a [f64], &'a [Condition], &'a [f64], &'a str);
    let cases: [Case; 6] = [
        (
            &grid,
            &[AIR],
            &[0.5; 2],
            "grad has 2 values, but the shape 1 × 3 needs 3",
        ),
        (
            &grid,
            &[AIR],
            &[0.5, f64::NAN, 0.5],
            "grad is not finite: NaN at index 1",
        ),
        (
            &grid,
            &[AIR],
            &[0.5, 0.5, f64::INFINITY],
            "grad is not finite: inf at index 2",
        ),
        (
            &[1000.0, 999.0, 1001.0],
            &[AIR],
            &ok,
            "not strictly increasing",
        ),
        (
            &grid,
            &[Condition::new(250.0, -1.0, 0.0)],
            &ok,
            "pressure -1 Pa",
        ),
        (&grid, &[Condition::new(250.0, 1.0, 2.0)], &ok, "vmr 2"),
    ];
    for (grid, conditions, g, needle) in cases {
        invalid(lbl.cross_section_vjp(grid, conditions, g, None), needle);
    }
    let hot = Condition::new(1e5, 1e5, 0.0);
    assert!(matches!(
        lbl.cross_section_vjp(&grid, &[hot], &ok, None),
        Err(Error::OutsideTable { .. })
    ));
}
````

- [ ] **Step 2: Run them to see them fail**

Run: `cargo test -p absrbrs --test engine_lines`
Expected: FAIL to compile: `no method named cross_section_vjp`.

- [ ] **Step 3: Implement the adjoint**

Create `absrbrs/src/engine/adjoint.rs`:

````rust
//! The adjoint (the phase 1c-ii design, §4): the vector–Jacobian product gᵀ ∂σ/∂θ for every
//! field of every line and for the state at every condition, given g = ∂L/∂σ.
//!
//! For each (condition, line) the profile layer sums over the line's window, in grid order,
//! G₀ = Σ g K, G₁ = Σ g K_x, G₂ = Σ g x K_x and G₃ = Σ g K_y; then ∂L/∂θ = a G₀ + b G₁ + c G₂ +
//! d G₃ for every θ, with the coefficients of the forward derivatives. Each window is summed in
//! one piece (not tile by tile), so the result does not depend on the tiles, the thread count or
//! the batch and chunk sizes below: the field gradients are summed over the conditions in
//! condition order, and each state gradient over the lines in sorted-ν₀ order, one term at a
//! time. (This departs from the design's per-tile partial sums combined in tile order, which
//! would make the adjoint depend on where the tiles fall; see the phase 1c-ii follow-ups.)

use rayon::ThreadPool;

use super::tile::Call;
use super::{Condition, LineByLine, check_len, run, validate_conditions, validate_grid};
use crate::lines::LineField;
use crate::profile::{self, Coefficients, LineProfile};
use crate::state::{line_shape_line_jacobian, line_shape_state_jacobian, line_shift};
use crate::{Error, Result};

/// The most memory, in bytes, for the contributions of one batch of conditions: the
/// per-(condition, line) contributions of a batch are held until they are summed, so a batch
/// has at most `MAX_BATCH` conditions and at most this many bytes of contributions (and at
/// least one condition). The batch size does not change the results.
const BATCH_BYTES: usize = 1 << 25;

/// The most conditions of one batch.
const MAX_BATCH: usize = 64;

/// The lines of one task, a (condition, chunk of lines) pair.
const CHUNK: usize = 64;

/// The contribution of one line at one condition: ∂L/∂(each field), then ∂L/∂(T, p, VMR).
type Contribution = [f64; LineField::COUNT + 3];

/// The gradient of a scalar L with respect to the line fields and the state, from
/// [`LineByLine::cross_section_vjp`].
#[derive(Clone, Debug, PartialEq)]
pub struct LineGradient {
    /// Indexed by `LineField as usize`, then by line.
    fields: [Vec<f64>; LineField::COUNT],
    /// `[condition][T, p, VMR]`.
    state: Vec<f64>,
}

impl LineGradient {
    /// ∂L/∂`field` of every line of the list given to [`LineByLine::new`], in its (sorted)
    /// order, summed over the conditions: zero for the lines removed by culling. Units: those
    /// of L per unit of the field (cm⁻¹ for ν₀, say). The tie rule of [`LineParam`] applies: with
    /// n_self absent, ∂L/∂n_air includes the self term and ∂L/∂n_self is the partial at the
    /// default (likewise δ_self and δ_air).
    ///
    /// [`LineParam`]: super::LineParam
    pub fn field(&self, field: LineField) -> &[f64] {
        &self.fields[field as usize]
    }

    /// ∂L/∂T (per K), ∂L/∂p (per Pa) and ∂L/∂VMR at each condition, row-major
    /// `[condition][T, p, VMR]`.
    pub fn state(&self) -> &[f64] {
        &self.state
    }

    /// The number of conditions.
    pub fn n_conditions(&self) -> usize {
        self.state.len() / 3
    }

    /// The arrays: the field gradients, indexed by `LineField as usize`, and the state
    /// gradient, `[condition][T, p, VMR]`.
    pub fn into_parts(self) -> ([Vec<f64>; LineField::COUNT], Vec<f64>) {
        (self.fields, self.state)
    }
}

impl LineByLine {
    /// The vector–Jacobian product of the cross sections: for a scalar L with
    /// `grad` = ∂L/∂σ, row-major `[condition][grid point]` (per m²/molecule), the gradient of L
    /// with respect to every field of every line and to the state of every condition.
    ///
    /// The derivatives are those of
    /// [`cross_section_jacobian`](Self::cross_section_jacobian) (the same windows, tie rule
    /// and conventions): for a line parameter θ with weights w₍ₗ,f₎,
    /// Σ w₍ₗ,f₎ · `field(f)[l]` = Σ_c Σ_i gᶜᵢ ∂σᶜᵢ/∂θ, with g = `grad`, and `state()[3c + k]`
    /// = Σ_i gᶜᵢ ∂σᶜᵢ/∂(T, p, VMR)ₖ. The result is bitwise identical for any thread count, and
    /// does not depend on where the tiles fall.
    ///
    /// # Errors
    ///
    /// Those of [`cross_section`](Self::cross_section), with `grad` in place of `out`, and
    /// [`Error::InvalidInput`] if a value of `grad` is not finite.
    pub fn cross_section_vjp(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        grad: &[f64],
        pool: Option<&ThreadPool>,
    ) -> Result<LineGradient> {
        validate_grid(grid)?;
        validate_conditions(conditions)?;
        check_len("grad", grad.len(), &[conditions.len(), grid.len()])?;
        if let Some((i, g)) = grad.iter().enumerate().find(|(_, g)| !g.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "grad is not finite: {g} at index {i}"
            )));
        }
        let ratios = self.partition_ratios(conditions)?;
        let mut fields: [Vec<f64>; LineField::COUNT] =
            std::array::from_fn(|_| vec![0.0; self.list_len]);
        let mut state = vec![0.0; 3 * conditions.len()];
        if grid.is_empty() || conditions.is_empty() {
            return Ok(LineGradient { fields, state });
        }
        let call = Call {
            grid,
            conditions,
            ratios: &ratios,
        };
        let lines = self.candidate_lines(grid);
        let (start, n) = (lines.start, lines.len());
        // ∂L/∂(fields) of the lines that reach the grid, summed in condition order.
        let mut sums = vec![[0.0; LineField::COUNT]; n];
        let size = n.max(1) * std::mem::size_of::<Contribution>();
        let batch_len = (BATCH_BYTES / size).clamp(1, MAX_BATCH);
        for first in (0..conditions.len()).step_by(batch_len) {
            let batch = first..conditions.len().min(first + batch_len);
            let mut contributions: Vec<Contribution> =
                vec![[0.0; LineField::COUNT + 3]; batch.len() * n];
            let tasks: Vec<_> = contributions
                .chunks_mut(n.max(1))
                .zip(batch.clone())
                .flat_map(|(row, c)| {
                    row.chunks_mut(CHUNK)
                        .enumerate()
                        .map(move |(k, chunk)| (c, start + k * CHUNK, chunk))
                })
                .collect();
            run(pool, tasks, |(c, line, chunk)| {
                let g = &grad[c * grid.len()..(c + 1) * grid.len()];
                self.adjoint_task(&call, c, g, line, chunk);
            });
            for (row, c) in contributions.chunks(n.max(1)).zip(batch) {
                let mut s = [0.0; 3];
                for (sum, contribution) in sums.iter_mut().zip(row) {
                    for (a, b) in sum.iter_mut().zip(contribution) {
                        *a += b;
                    }
                    for (a, b) in s.iter_mut().zip(&contribution[LineField::COUNT..]) {
                        *a += b;
                    }
                }
                state[3 * c..3 * c + 3].copy_from_slice(&s);
            }
        }
        for (sum, l) in sums.iter().zip(lines) {
            let i = self.list_index[l];
            for (field, v) in fields.iter_mut().zip(sum) {
                field[i] = *v;
            }
        }
        Ok(LineGradient { fields, state })
    }

    /// One adjoint task: the contributions of the lines `first..first + out.len()` at condition
    /// `condition`, with `g` = ∂L/∂σ on the grid at that condition. Each is computed over the
    /// line's whole window; a line whose window misses the grid contributes zero.
    fn adjoint_task(
        &self,
        call: &Call<'_>,
        condition: usize,
        g: &[f64],
        first: usize,
        out: &mut [Contribution],
    ) {
        let (sc, ratios) = self.condition(call, condition);
        for (l, out) in (first..).zip(out) {
            let line = &self.lines[l];
            let window = self.window(call.grid, line.params.nu);
            if window.is_empty() {
                continue;
            }
            let ratio = ratios[line.species];
            let (q, dq) = line_shape_state_jacobian(&sc, &line.params, &line.constants, ratio);
            let (_, dl) = line_shape_line_jacobian(&sc, &line.params, &line.constants, ratio);
            let p = LineProfile::new(line.params.nu, line_shift(&sc, &line.params), &q);
            let sums = profile::adjoint_sums(
                &call.grid[window.clone()],
                &g[window],
                &p,
                self.options.tier,
            );
            let states = [dq.temperature, dq.pressure, dq.vmr];
            for (o, d) in out.iter_mut().zip(dl.iter().chain(&states)) {
                *o = Coefficients::new(&q, d).dot(&sums);
            }
        }
    }
}
````

In `absrbrs/src/profile/mod.rs`, replace

````rust
        self.a * k.k + (self.b + self.c * x) * k.k_x + self.d * k.k_y
    }
}

````

with

````rust
        self.a * k.k + (self.b + self.c * x) * k.k_x + self.d * k.k_y
    }

    /// The size of [`term`](Self::term)'s terms, |a·K| + |(b + c·x)·K_x| + |d·K_y|: the scale of
    /// its rounding errors, for the tests.
    #[cfg(test)]
    pub(crate) fn magnitude(&self, x: f64, k: faddeeva::Kernel) -> f64 {
        (self.a * k.k).abs() + ((self.b + self.c * x) * k.k_x).abs() + (self.d * k.k_y).abs()
    }

    /// The line's gᵀ ∂σ/∂θ from its adjoint sums G ([`adjoint_sums`]): a·G₀ + b·G₁ + c·G₂ +
    /// d·G₃.
    pub(crate) fn dot(&self, g: &[f64; 4]) -> f64 {
        self.a * g[0] + self.b * g[1] + self.c * g[2] + self.d * g[3]
    }
}

````

In `absrbrs/src/profile/mod.rs`, replace

````rust
        fast::triplets_in_region(region, y, xs, |i, x, k| f(start + i, x, k));
    });
}

````

with

````rust
        fast::triplets_in_region(region, y, xs, |i, x, k| f(start + i, x, k));
    });
}

/// The adjoint sums of one line over the grid points `grid` of its window with the weights `g`
/// (spec §6.4; `g` has the length of `grid`): G₀ = Σ gᵢ K, G₁ = Σ gᵢ K_x, G₂ = Σ gᵢ xᵢ K_x and
/// G₃ = Σ gᵢ K_y, each summed in grid order, with the triplets of [`for_each_triplet`].
pub(crate) fn adjoint_sums(grid: &[f64], g: &[f64], p: &LineProfile, tier: Tier) -> [f64; 4] {
    let mut sums = [0.0; 4];
    for_each_triplet(grid, p, tier, |i, x, k| {
        let gi = g[i];
        sums[0] += gi * k.k;
        sums[1] += gi * k.k_x;
        sums[2] += gi * x * k.k_x;
        sums[3] += gi * k.k_y;
    });
    sums
}

````

In `absrbrs/src/engine/tile.rs`, replace

````rust

    /// The line-state input of condition `c`, and its partition ratios by species.
    fn condition<'a>(
        &self,
        call: &'a Call<'_>,
````

with

````rust

    /// The line-state input of condition `c`, and its partition ratios by species.
    pub(super) fn condition<'a>(
        &self,
        call: &'a Call<'_>,
````

In `absrbrs/src/engine/mod.rs`, replace

````rust
//! ν₀′. The window does not depend on the state, so σ is smooth in T, p and VMR.

mod params;
mod tile;
````

with

````rust
//! ν₀′. The window does not depend on the state, so σ is smooth in T, p and VMR.

mod adjoint;
mod params;
mod tile;
````

In `absrbrs/src/engine/mod.rs`, replace

````rust
use rayon::ThreadPool;

pub use params::{LineJacobianLayout, LineParam};
pub use tile::TILE;
````

with

````rust
use rayon::ThreadPool;

pub use adjoint::LineGradient;
pub use params::{LineJacobianLayout, LineParam};
pub use tile::TILE;
````

In `absrbrs/src/lib.rs`, replace

````rust

pub use engine::{
    Condition, Derivatives, LineByLine, LineJacobianLayout, LineParam, Options, State, TILE,
};
pub use error::{Error, Result};
````

with

````rust

pub use engine::{
    Condition, Derivatives, LineByLine, LineGradient, LineJacobianLayout, LineParam, Options,
    State, TILE,
};
pub use error::{Error, Result};
````

- [ ] **Step 4: Run the tests**

Run:
```bash
cargo test -p absrbrs --lib engine -- --nocapture 2>&1 | grep -E 'dot products|test result'
cargo test -p absrbrs --test engine_lines
```
Expected: PASS, with `adjoint vs forward dot products: worst 1.4297512385295974e-15 of the term scale` (planning value; the bound is 1e-12, design §6), and 12 tests of `engine_lines` (`a_unit_cotangent_picks_one_point_of_the_forward_derivatives`, `the_gradient_covers_every_line_of_the_list_and_every_condition` and `vjp_arguments_are_checked` new).

- [ ] **Step 5: Run every check**

Run:
```bash
cargo fmt --all
ABSRBRS_REQUIRE_REFERENCE_DATA=1 cargo test -p absrbrs
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p absrbrs --no-deps --document-private-items
cargo +1.85.0 check --workspace --lib
```
Expected: all pass, with no warnings.

- [ ] **Step 6: Commit**

```bash
git add absrbrs/src/engine/adjoint.rs absrbrs/src/engine/mod.rs absrbrs/src/engine/tile.rs \
    absrbrs/src/profile/mod.rs absrbrs/src/lib.rs absrbrs/tests/engine_lines.rs
git commit -m "feat(engine): the adjoint, cross_section_vjp and LineGradient

For each (condition, line) the window is summed in one piece into G0..G3, and
dL/d(every field, T, p, VMR) = a G0 + b G1 + c G2 + d G3. Batches of
conditions bound the memory; the sums run in condition and line order, so the
gradient does not depend on threads, tiles or batches. Dot products against
the forward derivatives agree to 1.4e-15 of the term scale.

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 6: Determinism and invariants of the line block and the adjoint

**Files:**
- Modify: `absrbrs/tests/engine_lines.rs`, `absrbrs/tests/engine_properties.rs`

**Interfaces:**
- Consumes: Tasks 3 and 5 (`cross_section_jacobian`, `line_jacobian_layout`, `cross_section_vjp`, `LineGradient::{field, state, into_parts}`), `absrbrs::TILE`, and in `engine_properties.rs` the existing `case()`, `mixed`, `pool2`, `STATES`.
- Produces: tests only.

The tests (design §6, "Determinism", and spec §8.3):
- forward and adjoint bitwise identical serially and at 1, 2 and 8 threads, both tiers, on a 10-tile grid;
- tile placement: on slices of the grid that start the tiles at other points, every point of the line block keeps its value bitwise, and the adjoint of a cotangent that is zero outside the slice equals that of the slice bitwise;
- more conditions than a batch: the adjoint over 130 conditions (three batches of at most 64) equals one call per condition (states bitwise; fields bitwise equal to the per-condition gradients summed in condition order);
- proptests: random line parameters (any kind, indices that may be out of range, weights that may be huge, zero or not finite, no entry), wrong buffer lengths and random cotangents never panic, and wrong lengths, repeated states and invalid parameters are errors; the extreme-input proptest also runs every field of every line and the adjoint.

These hold by construction, so the tests should pass at once; if one fails, the engine is wrong (systematic-debugging), not the test.

- [ ] **Step 1: Write the tests**

In `absrbrs/tests/engine_lines.rs`, replace

````rust
//! Line-parameter derivatives and the adjoint through the public API: the layout of the line
//! block, the validation of the parameters, the forward block against the state Jacobian and
//! against itself, every field against Richardson-extrapolated finite differences, and the
//! adjoint against the forward block.

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList};
use absrbrs::partition::tips2021;
use absrbrs::{
    Condition, Derivatives, Error, LineByLine, LineJacobianLayout, LineParam, Options, State,
};

````

with

````rust
//! Line-parameter derivatives and the adjoint through the public API: the layout of the line
//! block, the validation of the parameters, the forward block against the state Jacobian and
//! against itself, every field against Richardson-extrapolated finite differences, the
//! adjoint against the forward block, and the determinism of both.

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList};
use absrbrs::partition::tips2021;
use absrbrs::{
    Condition, Derivatives, Error, LineByLine, LineJacobianLayout, LineParam, Options, State, TILE,
};

````

Append to `absrbrs/tests/engine_lines.rs`:

````rust
fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

/// 20 000 points (10 tiles) from 985 to 1020 cm⁻¹.
fn long_grid() -> Vec<f64> {
    (0..20_000)
        .map(|i| 985.0 + 35.0 * f64::from(i) / 19_999.0)
        .collect()
}

/// Every field of every line, a scale over every line and an offset over three.
fn many_params() -> Vec<LineParam> {
    let mut params = every_field_of_every_line();
    params.push(LineParam::scale(LineField::GammaAir, 0..6));
    params.push(LineParam::offset(LineField::Nu, [0, 2, 5]));
    params
}

/// The forward blocks and the adjoint on `pool`, as bit patterns.
fn on_pool(
    lbl: &LineByLine,
    grid: &[f64],
    g: &[f64],
    pool: Option<&rayon::ThreadPool>,
) -> [Vec<u64>; 5] {
    let params = many_params();
    let layout = lbl.line_jacobian_layout(grid, &params).unwrap();
    let n = grid.len() * CONDITIONS.len();
    let (mut out, mut state_jac) = (vec![0.0; n], vec![0.0; 3 * n]);
    let mut line_jac = vec![0.0; layout.values_len(CONDITIONS.len()).unwrap()];
    lbl.cross_section_jacobian(
        grid,
        &CONDITIONS,
        Derivatives::new(&STATES, &params),
        &mut out,
        &mut state_jac,
        &mut line_jac,
        pool,
    )
    .unwrap();
    let gradient = lbl.cross_section_vjp(grid, &CONDITIONS, g, pool).unwrap();
    let (fields, state) = gradient.into_parts();
    let fields: Vec<f64> = fields.concat();
    [
        bits(&out),
        bits(&state_jac),
        bits(&line_jac),
        bits(&fields),
        bits(&state),
    ]
}

/// A cotangent with values of both signs, one per (condition, point).
fn cotangent(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i as f64) * 0.618_033_988_749_895).fract() - 0.4)
        .collect()
}

#[test]
fn line_blocks_and_the_adjoint_are_bitwise_identical_for_any_thread_count() {
    let grid = long_grid();
    let g = cotangent(grid.len() * CONDITIONS.len());
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl = calculator(Options::default().with_tier(tier));
        let serial = on_pool(&lbl, &grid, &g, None);
        for threads in [1, 2, 8] {
            let parallel = on_pool(&lbl, &grid, &g, Some(&pool(threads)));
            assert_eq!(parallel, serial, "{tier:?}, {threads} threads");
        }
    }
}

/// The tiles start at different grid points when the grid starts elsewhere. The line block
/// keeps its value at every point bitwise; so does the adjoint for a cotangent that is zero
/// outside the slice, since each line's window is summed in one piece, in grid order (adding
/// the zeros changes no bit).
#[test]
fn line_blocks_and_the_adjoint_do_not_depend_on_where_the_tiles_fall() {
    let grid = long_grid();
    let n = grid.len();
    let params = many_params();
    let lbl = calculator(Options::default());
    let full = lbl.line_jacobian_layout(&grid, &params).unwrap();
    let (_, _, line_jac, _) = jacobian(&lbl, &grid, &CONDITIONS, &[], &params).unwrap();
    for (start, end) in [
        (1, n),
        (777, n),
        (TILE - 1, n - 3),
        (TILE + 5, 3 * TILE / 2),
    ] {
        let slice = &grid[start..end];
        let (_, _, sliced, layout) = jacobian(&lbl, slice, &CONDITIONS, &[], &params).unwrap();
        for c in 0..CONDITIONS.len() {
            for j in 0..params.len() {
                let whole = dense(&full, &line_jac, j, c);
                let part = dense(&layout, &sliced, j, c);
                assert_eq!(
                    bits(&part),
                    bits(&whole[start..end]),
                    "{start}..{end}, c = {c}, j = {j}"
                );
            }
        }
        let g_slice = cotangent(slice.len() * CONDITIONS.len());
        let mut g_full = vec![0.0; n * CONDITIONS.len()];
        for c in 0..CONDITIONS.len() {
            g_full[c * n + start..c * n + end]
                .copy_from_slice(&g_slice[c * slice.len()..(c + 1) * slice.len()]);
        }
        let a = lbl
            .cross_section_vjp(slice, &CONDITIONS, &g_slice, None)
            .unwrap();
        let b = lbl
            .cross_section_vjp(&grid, &CONDITIONS, &g_full, None)
            .unwrap();
        for field in LineField::ALL {
            assert_eq!(
                bits(a.field(field)),
                bits(b.field(field)),
                "{start}..{end}, {field:?}"
            );
        }
        assert_eq!(bits(a.state()), bits(b.state()), "{start}..{end}: state");
    }
}

/// More conditions than one batch of the adjoint (130 > `MAX_BATCH` = 64: three batches):
/// each condition's state gradient equals that of a call with that condition alone, and the
/// field gradients equal the sum of those calls' in condition order, bitwise.
#[test]
fn the_adjoint_over_many_conditions_equals_one_call_per_condition() {
    let grid = grid();
    let n = grid.len();
    let conditions: Vec<Condition> = (0..130)
        .map(|k| {
            let k = f64::from(k);
            Condition::new(
                200.3 + 2.0 * k,
                101_325.0 * (-k / 8.0).exp(),
                0.01 * k / 40.0,
            )
        })
        .collect();
    let g = cotangent(n * conditions.len());
    let lbl = calculator(Options::default());
    let all = lbl.cross_section_vjp(&grid, &conditions, &g, None).unwrap();
    let mut sums = [[0.0; 6]; LineField::COUNT];
    for (c, condition) in conditions.iter().enumerate() {
        let one = lbl
            .cross_section_vjp(&grid, &[*condition], &g[c * n..(c + 1) * n], None)
            .unwrap();
        assert_eq!(
            bits(one.state()),
            bits(&all.state()[3 * c..3 * c + 3]),
            "condition {c}"
        );
        for field in LineField::ALL {
            for (s, v) in sums[field as usize].iter_mut().zip(one.field(field)) {
                *s += v;
            }
        }
    }
    for field in LineField::ALL {
        assert_eq!(
            bits(all.field(field)),
            bits(&sums[field as usize]),
            "{field:?}"
        );
    }
}
````

In `absrbrs/tests/engine_properties.rs`, replace

````rust
//! Invariants of the engine under random inputs (spec §8.3): σ is linear in S_ref, and no
//! finite input panics.

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList};
use absrbrs::partition::{TabulatedPartition, tips2021};
use absrbrs::{Condition, LineByLine, Options, State};
use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};
````

with

````rust
//! Invariants of the engine under random inputs (spec §8.3): σ is linear in S_ref, and no
//! finite input panics, with or without line parameters, nor in the adjoint.

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList};
use absrbrs::partition::{TabulatedPartition, tips2021};
use absrbrs::{Condition, Derivatives, LineByLine, LineParam, Options, State};
use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};
````

In `absrbrs/tests/engine_properties.rs`, replace

````rust
    /// of zero, two conditions with any temperature and pressure (including p = 0), any
    /// cutoff, with a partition table that covers every temperature) never panic: the results
    /// may overflow to ∞ or NaN, but the call returns.
    #[test]
    fn extreme_valid_inputs_never_panic(
````

with

````rust
    /// of zero, two conditions with any temperature and pressure (including p = 0), any
    /// cutoff, with a partition table that covers every temperature) never panic: the results
    /// may overflow to ∞ or NaN, but the call returns. Also with every field of every line
    /// as a parameter, and in the adjoint.
    #[test]
    fn extreme_valid_inputs_never_panic(
````

In `absrbrs/tests/engine_properties.rs`, replace

````rust
        lbl.cross_section_state_jacobian(&grid, &conditions, &STATES, &mut out, &mut jac, None)
            .unwrap();
    }
}
````

with

````rust
        lbl.cross_section_state_jacobian(&grid, &conditions, &STATES, &mut out, &mut jac, None)
            .unwrap();
        let params: Vec<LineParam> = (0..n)
            .flat_map(|l| LineField::ALL.map(|f| LineParam::single(l, f)))
            .collect();
        let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
        let mut line_jac = vec![0.0; layout.values_len(conditions.len()).unwrap()];
        let derivatives = Derivatives::new(&STATES, &params);
        lbl.cross_section_jacobian(
            &grid, &conditions, derivatives, &mut out, &mut jac, &mut line_jac, None,
        )
        .unwrap();
        lbl.cross_section_vjp(&grid, &conditions, &vec![1.0; m], None).unwrap();
    }
}

/// A random line parameter: any of the four kinds, with line indices that are mostly small
/// (the lists have up to 12 lines) but may be out of range, sometimes no entry, and weights
/// that may be huge, zero or not finite.
fn line_param() -> impl Strategy<Value = LineParam> {
    let line = prop_oneof![9 => 0usize..3, 1 => 0usize..14];
    let field = (0..LineField::COUNT).prop_map(|k| LineField::ALL[k]);
    let lines = prop_oneof![
        9 => prop::collection::btree_set(line.clone(), 1..4)
            .prop_map(|s| s.into_iter().collect::<Vec<_>>()),
        1 => Just(vec![]),
    ];
    let weight = prop_oneof![
        8 => -10.0..10.0f64,
        1 => mixed(-10.0..10.0f64),
        1 => prop_oneof![Just(f64::NAN), Just(f64::INFINITY)],
    ];
    let entries = prop::collection::btree_map((line.clone(), 0..LineField::COUNT), weight, 0..4)
        .prop_map(|m| {
            m.into_iter()
                .map(|((l, f), w)| (l, LineField::ALL[f], w))
                .collect()
        });
    prop_oneof![
        (line, field.clone()).prop_map(|(l, f)| LineParam::single(l, f)),
        (field.clone(), lines.clone()).prop_map(|(f, lines)| LineParam::scale(f, lines)),
        (field, lines).prop_map(|(f, lines)| LineParam::offset(f, lines)),
        entries.prop_map(LineParam::combination),
    ]
}

/// Runs a random call of `cross_section_jacobian` with line parameters, then of
/// `cross_section_vjp`. Returns whether the forward call gave `Ok` with a non-zero line block.
/// Wrong lengths, repeated states and invalid parameters must be errors.
fn exercise_lines(
    case: &Case,
    params: &[LineParam],
    line_delta: i64,
    cotangent: &[f64],
) -> Result<bool, TestCaseError> {
    let tier = if case.accurate {
        Tier::Accurate
    } else {
        Tier::Fast
    };
    let options = Options::default().with_tier(tier).with_cutoff(case.cutoff);
    let Ok(lbl) = LineByLine::new(&case.lines, tips2021(), options) else {
        return Ok(false);
    };
    let conditions: Vec<Condition> = case
        .conditions
        .iter()
        .map(|&(t, p, x)| Condition::new(t, p, x))
        .collect();
    let pool = case.pooled.then(pool2);
    let states: Vec<State> = case.states.iter().flatten().map(|&i| STATES[i]).collect();
    let n = case.grid.len() * conditions.len();
    let layout = lbl.line_jacobian_layout(&case.grid, params);
    let line_len = layout
        .as_ref()
        .ok()
        .and_then(|l| l.values_len(conditions.len()))
        .unwrap_or(0);
    let sized = |len: usize, delta: i64| {
        usize::try_from((i64::try_from(len).unwrap() + delta).max(0)).unwrap()
    };
    let (mut out, mut state_jac, mut line_jac) = (
        vec![0.0; sized(n, case.out_delta)],
        vec![0.0; sized(n * states.len(), case.jac_delta)],
        vec![0.0; sized(line_len, line_delta)],
    );
    let result = lbl.cross_section_jacobian(
        &case.grid,
        &conditions,
        Derivatives::new(&states, params),
        &mut out,
        &mut state_jac,
        &mut line_jac,
        pool,
    );
    let mut distinct = states.clone();
    distinct.sort_by_key(|s| *s as usize);
    distinct.dedup();
    let wrong = layout.is_err()
        || out.len() != n
        || state_jac.len() != n * states.len()
        || line_jac.len() != line_len
        || distinct.len() != states.len();
    if wrong {
        prop_assert!(result.is_err(), "gave Ok: {:?}, {:?}", case, params);
    }
    let mut g = cotangent.to_vec();
    g.resize(n, 0.5);
    let _ = lbl.cross_section_vjp(&case.grid, &conditions, &g, pool);
    Ok(result.is_ok() && line_jac.iter().any(|&v| v != 0.0))
}

/// Arbitrary finite inputs with random line parameters (valid or not), buffer lengths that may
/// be off and arbitrary cotangents give results or errors, never a panic, in the forward call
/// and in the adjoint. Over the run a meaningful fraction of the cases must reach the kernel
/// with line parameters (`Ok` with a non-zero line block).
#[test]
fn line_derivatives_and_the_adjoint_never_panic() {
    let cases = 512;
    let mut runner = TestRunner::new(Config::with_cases(cases));
    let reached = std::cell::Cell::new(0u32);
    let strategy = (
        case(),
        prop::collection::vec(line_param(), 1..4),
        prop_oneof![9 => Just(0i64), 1 => -2i64..=2],
        prop::collection::vec(mixed(-1.0..1.0f64), 0..200),
    );
    runner
        .run(&strategy, |(c, params, line_delta, cotangent)| {
            if exercise_lines(&c, &params, line_delta, &cotangent)? {
                reached.set(reached.get() + 1);
            }
            Ok(())
        })
        .unwrap();
    let fraction = f64::from(reached.get()) / f64::from(cases);
    println!("cases reaching the kernel with line parameters: {fraction:.3}");
    // 0.11 to 0.17 over seven runs (the seed is random): the bound is about 5 standard
    // deviations below.
    assert!(
        fraction >= 0.05,
        "only {fraction} of the cases reach the kernel"
    );
}
````

- [ ] **Step 2: Run them**

Run:
```bash
cargo test -p absrbrs --test engine_lines --test engine_properties -- --nocapture 2>&1 | grep -E 'cases reaching|test result'
```
Expected: PASS: 15 tests of `engine_lines` and 4 of `engine_properties`, with `cases reaching the kernel with line parameters:` between about 0.11 and 0.17 (the proptest seed is random; the bound is 0.05).

- [ ] **Step 3: Stress the proptests**

Run (release, a few times):
```bash
for i in 1 2 3; do cargo test -p absrbrs --release --test engine_properties 2>&1 | grep 'test result'; done
```
Expected: PASS each time. A failure prints a minimal case; fix the engine, and do not commit the `*.proptest-regressions` file (it is excluded from the package; delete it).

- [ ] **Step 4: Run every check**

Run:
```bash
cargo fmt --all
ABSRBRS_REQUIRE_REFERENCE_DATA=1 cargo test -p absrbrs
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
```
Expected: all pass, with no warnings.

- [ ] **Step 5: Commit**

```bash
git add absrbrs/tests/engine_lines.rs absrbrs/tests/engine_properties.rs
git commit -m "test(engine): determinism and invariants of the line block and the adjoint

Bitwise identical at 1, 2 and 8 threads and for any tile placement (forward
and adjoint), the adjoint over many conditions equal to one call per
condition, and no panic on random line parameters, buffers and cotangents.

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 7: Benchmarks of the adjoint and the forward line block

**Files:**
- Modify: `absrbrs/benches/engine.rs`, `CONTRIBUTING.md`
- Create: `docs/plans/phase-1c-ii-followups.md`

**Interfaces:**
- Consumes: `cross_section_jacobian`, `Derivatives::new`, `line_jacobian_layout`, `LineParam::{single, scale}`, `cross_section_vjp`.
- Produces: the benchmark rows `{o2,co2}/vjp/{1,8}t`, `o2/s_ref_per_line/{1,8}t` and `o2/gamma_air_scale/{1,8}t`, and the follow-ups file with its "Benchmarks" section (Task 9 adds the rest).

The rows (design §7, reported, not gated):
- `vjp`: the adjoint on the phase 1c-i workloads (O₂: 10³ lines, 100 conditions; CO₂: 3 × 10⁴ lines, 4 conditions), against `values` and `jacobian` (values and three state derivatives) of the same run;
- `s_ref_per_line`: values and one S_ref parameter per O₂ line (10³ parameters), at the first condition only: the block holds about 2.1 × 10⁷ values per condition (170 MB), so 100 conditions would not fit in memory; compare it with a hundredth of the 100-condition rows;
- `gamma_air_scale`: values and one γ_air scale over every O₂ line, at the 100 conditions.

Every output of every call is passed to `black_box` after it (σ, the blocks, the `LineGradient`), so no computation can be dropped (the measurement warning of the phase 1c-i follow-ups).

- [ ] **Step 1: The benchmark rows**

In `absrbrs/benches/engine.rs`, replace

````rust
//! 12 950–13 170 cm⁻¹) and the CO₂ 1.6 µm bands (3 × 10⁴ lines over 6 170–6 400 cm⁻¹), W = 25.
//!
//! Rows: `<list>/<path>/<threads>t`, with path `values` or `jacobian` (values and the three
//! state derivatives), at 1 and 8 threads. The O₂ list runs all 100 conditions. The CO₂ list
//! runs every 25th level (4 conditions), because one 100-condition serial call took about
//! 2.8 minutes for values and 6.6 minutes for the Jacobian after Task 6 of phase 1c-i (an
//! estimate after Task 7: about 1.6 and 4.8 minutes); the tasks are per condition, so the
//! time per condition is what compares (but see `docs/plans/phase-1c-i-followups.md`: fewer
//! tasks change the parallel efficiency).

use std::hint::black_box;
use std::time::Duration;

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineList};
use absrbrs::partition::tips2021;
use absrbrs::{Condition, LineByLine, Options, State};
use criterion::{Criterion, SamplingMode, Throughput, criterion_group, criterion_main};

````

with

````rust
//! 12 950–13 170 cm⁻¹) and the CO₂ 1.6 µm bands (3 × 10⁴ lines over 6 170–6 400 cm⁻¹), W = 25.
//!
//! Rows: `<list>/<path>/<threads>t`, at 1 and 8 threads, with path
//! - `values`;
//! - `jacobian`: values and the three state derivatives;
//! - `vjp`: the adjoint, the gradient with respect to every line field and the state;
//! - `s_ref_per_line` (O₂ only): values and one S_ref parameter per line (10³ parameters), at
//!   the first condition only: the line block holds about 2.1 × 10⁷ values per condition
//!   (170 MB), so the 100 conditions would not fit in memory;
//! - `gamma_air_scale` (O₂ only): values and one γ_air scale over every line.
//!
//! The O₂ list runs all 100 conditions. The CO₂ list runs every 25th level (4 conditions),
//! because one 100-condition serial call took about 2.8 minutes for values and 6.6 minutes for
//! the Jacobian after Task 6 of phase 1c-i (an estimate after Task 7: about 1.6 and 4.8
//! minutes); the tasks are per condition, so the time per condition is what compares (but see
//! `docs/plans/phase-1c-i-followups.md`: fewer tasks change the parallel efficiency).
//!
//! Every output of each call is passed to `black_box` after it, so the compiler cannot drop
//! the work of any of them (see "Targets after Task 7" in `docs/plans/phase-1c-i-followups.md`).

use std::hint::black_box;
use std::time::Duration;

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList};
use absrbrs::partition::tips2021;
use absrbrs::{Condition, Derivatives, LineByLine, LineParam, Options, State};
use criterion::{Criterion, SamplingMode, Throughput, criterion_group, criterion_main};

````

In `absrbrs/benches/engine.rs`, replace

````rust
                })
            });
        }
    }
````

with

````rust
                })
            });
            // ∂L/∂σ: any finite weights; their values do not change the work.
            let grad = vec![1e20; n];
            group.bench_function(format!("{name}/vjp/{threads}t"), |b| {
                b.iter(|| {
                    let gradient = lbl
                        .cross_section_vjp(&grid, conditions, &grad, Some(pool))
                        .unwrap();
                    black_box(gradient);
                })
            });
            if *name != "o2" {
                continue;
            }
            let per_line: Vec<LineParam> = (0..lines.len())
                .map(|l| LineParam::single(l, LineField::SRef))
                .collect();
            let scale = [LineParam::scale(LineField::GammaAir, 0..lines.len())];
            for (row, params, conditions) in [
                ("s_ref_per_line", &per_line[..], &conditions[..1]),
                ("gamma_air_scale", &scale[..], &conditions[..]),
            ] {
                let layout = lbl.line_jacobian_layout(&grid, params).unwrap();
                let mut line_jac = vec![0.0; layout.values_len(conditions.len()).unwrap()];
                let m = grid.len() * conditions.len();
                let derivatives = Derivatives::new(&[], params);
                group.bench_function(format!("{name}/{row}/{threads}t"), |b| {
                    b.iter(|| {
                        lbl.cross_section_jacobian(
                            &grid,
                            conditions,
                            derivatives,
                            &mut out[..m],
                            &mut [],
                            &mut line_jac,
                            Some(pool),
                        )
                        .unwrap();
                        black_box((&mut out, &mut line_jac));
                    })
                });
            }
        }
    }
````

Run: `cargo test -p absrbrs --release --bench engine`
Expected: every row runs once and prints `Success` (about 1.5 minutes).

- [ ] **Step 2: Measure**

Note `uptime`, then run the whole benchmark (about 15 minutes):
```bash
uptime; cargo bench -p absrbrs --bench engine 2>&1 | grep -E '^engine|time:'; uptime
```
Then run it a second time, and keep for each row the lower of the two. If other jobs ran (a load average above about 2), say so with the numbers, and rerun the 1-thread rows of one list together (`cargo bench -p absrbrs --bench engine -- '^engine/o2/(values|jacobian|vjp)/1t$'`) so that their ratios come from one session.

- [ ] **Step 3: Record the results**

Create the follow-ups file with the numbers of your runs. The values below are the planning measurements, under load; replace each with yours, keep the load note true, and keep the ratios consistent with the table.

Create `docs/plans/phase-1c-ii-followups.md`:

````markdown
# Phase 1c-ii follow-ups and decisions

Phase 1c-ii (line-parameter derivatives and the adjoint) follows
`docs/specs/2026-10-15-phase-1c-ii-derivatives-design.md`. This file records what was decided
and measured while implementing it.

## Benchmarks (`cargo bench -p absrbrs --bench engine`)

Measured on an Apple M4 Pro (8 performance and 4 efficiency cores), macOS 26.7.1, 2026-10-15,
release profile (fat LTO, one codegen unit), Fast tier, W = 25 cm⁻¹, with the workload of
phase 1c-i (`docs/plans/phase-1c-i-followups.md`, "Benchmarks"). Times are criterion's
estimates; each cell is the lower of two full runs, except the `vjp` rows, which come from the
second run only (the batching of the adjoint changed between the two).

**Under load.** Other jobs ran throughout: the load average was 7 to 25 during the first run
and 6 to 18 during the second (one single-threaded job of another project, a virus scanner and
the desktop). The 8-thread rows and the parallel efficiencies are the most affected; rerun on an
idle machine before relying on them.

| Row | O₂, 100 conditions, 1 thread | O₂, 8 threads | CO₂, 4 conditions, 1 thread | CO₂, 8 threads |
|---|---|---|---|---|
| `values` | 2.194 s | 0.321 s | 3.847 s | 0.600 s |
| `jacobian` (values + 3 state derivatives) | 8.332 s | 1.259 s | 11.44 s | 1.810 s |
| `vjp` (the adjoint: every line field and the state) | 7.564 s | 1.131 s | 9.391 s | 1.370 s |
| `gamma_air_scale` (values + one γ_air scale) | 7.784 s | 1.266 s | | |
| `s_ref_per_line` (values + 10³ S_ref parameters, 1 condition) | 81.4 ms | 14.5 ms | | |

- **The adjoint** costs 0.91 × the state Jacobian on O₂ (3.45 × the values) and 0.82 × on CO₂
  (2.44 × the values), for the gradient with respect to all ten fields of every line and the
  three state variables of every condition: one kernel triplet per (condition, line, point),
  as the state Jacobian, plus four multiply-adds per point.
- **The forward line block.** One γ_air scale costs 0.93 × the state Jacobian (3.55 × the
  values): the line block needs the full kernel triplet, as the state rows do, and one term per
  (line, point). With one S_ref parameter per line, a condition takes 81.4 ms, about the cost
  of one condition of the state Jacobian (83.3 ms) and 3.7 × that of the values (21.9 ms): each
  point sums about 210 line terms, one per line whose window holds it, and the block holds
  2.1 × 10⁷ values (170 MB) per condition.
- **Parallel efficiency**, `1t ÷ (8 × 8t)`, under load: O₂ values 85%, Jacobian 83%, adjoint
  84%, γ_air scale 77%; CO₂ adjoint 86%. `s_ref_per_line` (one condition, 49 tasks) 70%.
````

In `CONTRIBUTING.md`, replace

````markdown

Wall-clock benchmarks of the Faddeeva kernels: `cargo bench -p absrbrs --bench faddeeva`. Of the
engine on the spec §10.1 workload (about 15 minutes, on an idle machine):
`cargo bench -p absrbrs --bench engine`; see `docs/plans/phase-1c-i-followups.md` for the protocol.

CI also tests the packaged crate on its own, as `cargo test` on the crates.io sources would:
````

with

````markdown

Wall-clock benchmarks of the Faddeeva kernels: `cargo bench -p absrbrs --bench faddeeva`. Of the
engine on the spec §10.1 workload, with the adjoint and the line-parameter rows (about 15
minutes, on an idle machine): `cargo bench -p absrbrs --bench engine`; see
`docs/plans/phase-1c-i-followups.md` and `docs/plans/phase-1c-ii-followups.md` for the protocol.

CI also tests the packaged crate on its own, as `cargo test` on the crates.io sources would:
````

- [ ] **Step 4: Run every check**

Run:
```bash
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
cargo test -p absrbrs --bench engine --locked
```
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add absrbrs/benches/engine.rs CONTRIBUTING.md docs/plans/phase-1c-ii-followups.md
git commit -m "bench(engine): the adjoint and the forward line block on the spec 10.1 workload

Rows vjp (O2 and CO2), s_ref_per_line (10^3 parameters, one condition) and
gamma_air_scale, at 1 and 8 threads, every output kept alive with black_box.
Results in docs/plans/phase-1c-ii-followups.md.

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 8: Python: line parameters, `LineJacobian`, `LineByLine.vjp` and `LineGradient`

**Files:**
- Create: `python/absrbrs/line_derivatives.py`, `tests/test_line_derivatives.py`
- Modify: `absrbrs-py/src/engine.rs`, `absrbrs-py/src/lines.rs`, `python/absrbrs/engine.py`, `python/absrbrs/__init__.py`, `python/absrbrs/_absrbrs/__init__.pyi`, `docs/api.md`, `pyproject.toml`, `uv.lock`, `validation/uv.lock`, `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: Tasks 2–5 in Rust: `LineParam::{scale, offset, combination}`, `line_jacobian_layout`, `LineJacobianLayout::{n_params, segments, value_start, total_nnz, values_len}`, `cross_section_jacobian`, `Derivatives::new`, `cross_section_vjp`, `LineGradient::into_parts`, `LineByLine::list_len`; `absrbrs::lines::LineField::from_name` (through `absrbrs-py/src/lines.rs`'s `field`, made `pub`); the binding's `pool`, `state`, `borrow`, `invalid`, `reserved`, `to_pyerr`.
- Produces, the extension (`absrbrs._absrbrs.LineByLine`):
  - `list_len() -> int`;
  - `cross_section(wavenumber, temperature, pressure, vmr, derivatives: list[str], line_derivatives: list[tuple[str, list[str], NDArray[np.uint64], NDArray[np.float64]]], num_threads: int) -> tuple[values, state_jac, line_values, line_indices: NDArray[np.uint64], line_indptr: NDArray[np.uint64]]`, each parameter as (kind `"scale"`, `"offset"` or `"combination"`, field names, line indices, weights), the line block flattened `[condition][parameter][value]`, its sorted-grid indices and its column pointers;
  - `vjp(grad, wavenumber, temperature, pressure, vmr, num_threads) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]` (the ten field gradients in `LineField` order, and the state gradient `[condition][T, p, VMR]`, flattened).
- Produces, Python (`absrbrs.line_derivatives`, re-exported at the top level except `FIELDS`):
  - `FIELDS: tuple[str, ...]` (the ten field names, in `LineField` order);
  - `line_param(field: str, *, line: int, name: str | None = None) -> LineParam`, `line_scale(field: str, *, lines: ArrayLike, name: str | None = None) -> LineParam`, `line_offset(field: str, *, lines: ArrayLike, name: str | None = None) -> LineParam`, `line_combination(weights: Mapping[tuple[int, str], float], *, name: str | None = None) -> LineParam`, with default names `"<field>[<line>]"`, `"scale(<field>)"`, `"offset(<field>)"` and `"combination(<field>[<line>], ...)"`; `lines` takes indices or a boolean mask over the list;
  - `class LineParam` (property `name`; not constructible directly);
  - `class LineJacobian` with properties `names`, `values` (`condition_shape + (nnz,)`), `indices` (caller-order grid indices), `indptr`, `shape` (`condition_shape + (n_params, n_grid)`), and methods `d(name) -> NDArray`, `toarray() -> NDArray`, `to_scipy(condition: int | tuple[int, ...] | None = None) -> scipy.sparse.csr_array` (`n_grid × n_params`);
  - `class LineGradient` with `field(name) -> NDArray` and the properties `nu`, `s_ref`, `e_lower`, `gamma_air`, `gamma_self`, `n_air`, `n_self`, `delta_air`, `deltap_air`, `delta_self` (one value per line of the list) and `temperature`, `pressure`, `vmr` (condition-shaped);
  - `LineByLine.cross_section(..., line_derivatives: Sequence[LineParam] = (), num_threads=1)` and `absrbrs.cross_section(..., line_derivatives=())`; `CrossSection.line_jacobian`, `CrossSection.d(name)` for line parameters too (dense), `CrossSection.derivatives` = the states then the line parameters;
  - `LineByLine.vjp(grad: ArrayLike, *, wavenumber, temperature, pressure, vmr, num_threads: int = 1) -> LineGradient`.

Decisions made here (design §5):
- Python converts types and shapes and resolves masks (a mask must have one entry per line of the list, `list_len()`); the core validates the values (line ranges, finite weights, duplicates, empty parameters). A negative index is rejected in Python (it has no `uint64`).
- Names must be distinct and not a state direction (`InvalidInputError`), so that `CrossSection.d` is unambiguous.
- Unsorted grids: the core works on the sorted grid; `LineJacobian.indices` maps every value to the caller's grid order (so `toarray()`, `d()` and `to_scipy()` are in the caller's order), and `vjp` permutes `grad` into the sorted order.
- Size limit: the binding computes the layout first and checks σ, the state block and Σ nnz × max(1, n_cond) against `MAX_CROSS_SECTION_VALUES` before allocating (decision 4 above); `toarray()` checks its dense size against the same limit.
- `to_scipy` returns a `scipy.sparse.csr_array` (`n_grid × n_params`, built from the CSC form) and imports scipy lazily, so the core package keeps numpy as its only dependency; the extra is `scipy`. `to_xarray()` keeps the state derivatives only (the line block can be far larger dense).
- The GIL is released for the computation of both calls (`py.detach`), as for `cross_section`.

- [ ] **Step 1: Audit the `scipy` extra**

Use the usask-foundation:dependency-audit skill for scipy as an optional extra (`scipy>=1.11`), sending only package names and versions to any service. The planning audit (2026-10-15), to check and update:
- scipy 1.17.1 (released 2026-02-23; Python ≥ 3.11; numpy ≥ 1.26.4, < 2.7) and 1.18.1 (released 2026-08-21; Python ≥ 3.12; numpy ≥ 2.0, < 2.8): `uv lock` resolves 1.17.1 for Python 3.11 and 1.18.1 for 3.12 and later. Its only dependency is numpy, already locked: no new transitive package.
- Licence: BSD-3-Clause (PyPI classifier "License :: OSI Approved :: BSD License"); the wheels bundle OpenBLAS (BSD-3-Clause) and libgfortran (GPL-3.0 with the GCC Runtime Library Exception), listed in scipy's own licence file. Compatible with MIT for an optional extra that the user installs and absrbrs does not redistribute.
- osv.dev: no advisory for either version (`{}` from `POST https://api.osv.dev/v1/query` with `{"package": {"name": "scipy", "ecosystem": "PyPI"}, "version": "..."}`).
- Maintenance: SciPy (NumFOCUS), regular releases.
- Purpose: `LineJacobian.to_scipy` only, imported lazily.
- CI installs the wheels with `[test,xarray,scipy]` unlocked: the oldest-numpy job (`numpy==1.26.*`) resolves a scipy that accepts numpy 1.26 (1.17.x needs ≥ 1.26.4); recheck osv.dev for what it resolves if that job is kept past phase 1.

If the audit rejects scipy, drop `to_scipy` and the extra (keep `indices`/`indptr`/`values`, the CSC arrays) and record why.

- [ ] **Step 2: Write the failing tests**

Create `tests/test_line_derivatives.py`:

````python
import sys

import numpy as np
import pytest

import absrbrs
from absrbrs import (
    LineByLine,
    LineGradient,
    LineJacobian,
    LineList,
    LineParam,
    cross_section,
    line_combination,
    line_offset,
    line_param,
    line_scale,
)


def lines():
    """Four CO2 lines; n_self is absent for lines 1 and 3, delta_self for line 2."""
    return LineList.from_arrays(
        molecule=[2, 2, 2, 2],
        isotopologue=[1, 2, 1, 1],
        nu=[1000.0, 1000.6, 1003.1, 1004.0],
        s_ref=[1e-20, 3e-22, 5e-21, 2e-21],
        e_lower=[100.0, 500.0, 50.0, 300.0],
        gamma_air=[0.07, 0.065, 0.072, 0.068],
        gamma_self=[0.09, 0.085, 0.093, 0.08],
        n_air=[0.75, 0.7, 0.74, 0.69],
        delta_air=[-0.002, -0.003, 0.0, -0.001],
        n_self=[0.7, np.nan, 0.65, np.nan],
        delta_self=[-0.003, -0.004, np.nan, -0.002],
    )


# Every window (nu_0 +- 25 cm^-1) covers the whole grid, so moving nu_0 moves no window edge
# across a grid point.
GRID = np.linspace(990.0, 1014.0, 1201)
KW = dict(wavenumber=GRID, temperature=250.3, pressure=3e4, vmr=0.3)


def central(column, values, direction, h):
    """(sigma(values + h direction) - sigma(values - h direction)) / 2h, on the Accurate
    tier, with the line column ``column`` replaced."""

    def at(v):
        lbl = LineByLine(lines().with_column(column, v), tier="accurate")
        return lbl.cross_section(**KW).values

    return (at(values + h * direction) - at(values - h * direction)) / (2 * h)


def test_an_n_air_scale_matches_finite_differences_of_with_column():
    # Lines 1 and 3 have no n_self: n_self follows n_air, so the scale includes their self
    # terms, as replacing the n_air column does.
    mask = np.array([True, True, False, True])
    scale = [line_scale("n_air", lines=mask)]
    xs = LineByLine(lines(), tier="accurate").cross_section(**KW, line_derivatives=scale)
    n_air = lines().n_air
    # d/ds of sigma(n_air * (1 + s * mask)) at s = 0.
    fd = central("n_air", n_air, n_air * mask, 1e-4)
    d = xs.d("scale(n_air)")
    assert np.max(np.abs(d - fd)) <= 1e-7 * np.max(np.abs(d))
    # With n_self made present at n_air (no tie), the self terms are missing.
    n_self = np.where(np.isnan(lines().n_self), n_air, lines().n_self)
    untied = LineByLine(lines().with_column("n_self", n_self), tier="accurate")
    d_untied = untied.cross_section(**KW, line_derivatives=scale).d("scale(n_air)")
    assert np.max(np.abs(d_untied - fd)) > 1e-3 * np.max(np.abs(d))


@pytest.mark.parametrize(
    ("field", "line", "h"),
    [
        ("s_ref", 0, 1e-23),
        ("nu", 1, 1e-6),
        ("gamma_self", 2, 1e-5),
        ("n_self", 3, 1e-4),  # absent: the partial at n_self = n_air
        ("delta_self", 2, 1e-5),  # absent: the partial at delta_self = delta_air
        ("deltap_air", 0, 1e-6),
        ("e_lower", 3, 0.1),
    ],
)
def test_single_parameters_match_finite_differences(field, line, h):
    base = lines()
    lbl = LineByLine(base, tier="accurate")
    xs = lbl.cross_section(**KW, line_derivatives=[line_param(field, line=line)])
    column = getattr(base, field)
    values = np.full(4, np.nan) if column is None else column.copy()
    if np.isnan(values[line]):  # absent: perturbed from its default
        defaults = {"n_self": base.n_air, "delta_self": base.delta_air}
        values[line] = defaults[field][line] if field in defaults else 0.0
    fd = central(field, values, np.eye(4)[line], h)
    d = xs.d(f"{field}[{line}]")
    assert np.max(np.abs(d - fd)) <= 1e-6 * np.max(np.abs(d)), field


def test_the_line_jacobian_is_sparse_dense_and_scipy():
    params = [
        line_param("s_ref", line=0),
        line_offset("nu", lines=[1, 2], name="shift_12"),
        line_combination({(3, "n_air"): 1.0, (0, "gamma_air"): -0.5}),
    ]
    t = np.array([[250.0, 296.0, 220.0], [230.0, 260.0, 280.0]])
    kw = {**KW, "temperature": t}
    xs = cross_section(lines(), **kw, derivatives="vmr", line_derivatives=params)
    jac = xs.line_jacobian
    assert isinstance(jac, LineJacobian)
    assert jac.names == ("s_ref[0]", "shift_12", "combination(n_air[3], gamma_air[0])")
    assert xs.derivatives == ("vmr", *jac.names)
    assert jac.shape == (2, 3, 3, GRID.size)
    assert jac.values.shape == (2, 3, jac.indices.size)
    assert list(jac.indptr) == [0, GRID.size, 2 * GRID.size, 3 * GRID.size]
    dense = jac.toarray()
    assert dense.shape == jac.shape
    for j, name in enumerate(jac.names):
        np.testing.assert_array_equal(dense[..., j, :], xs.d(name))
        np.testing.assert_array_equal(dense[..., j, :], jac.d(name))
    for array in (jac.values, jac.indices, jac.indptr, dense, xs.d("shift_12")):
        assert not array.flags.writeable
    scipy = pytest.importorskip("scipy")
    for k, index in ((0, (0, 0)), (4, (1, 1))):
        for condition in (k, index):
            sparse = jac.to_scipy(condition=condition)
            assert isinstance(sparse, scipy.sparse.csr_array)
            assert sparse.shape == (GRID.size, 3)
            np.testing.assert_array_equal(sparse.toarray(), dense[index].T)
    with pytest.raises(TypeError, match="6 conditions"):
        jac.to_scipy()
    with pytest.raises(IndexError):
        jac.to_scipy(condition=6)
    one = cross_section(lines(), **KW, line_derivatives=params[:1]).line_jacobian
    np.testing.assert_array_equal(one.to_scipy().toarray()[:, 0], one.d("s_ref[0]"))
    with pytest.raises(KeyError, match="no line parameter 'gamma'"):
        jac.d("gamma")
    with pytest.raises(KeyError, match="'gamma' was not requested"):
        xs.d("gamma")


def test_a_narrow_window_gives_sparse_segments():
    lbl = LineByLine(lines(), cutoff=1.0)
    xs = lbl.cross_section(**KW, line_derivatives=[line_param("s_ref", line=0)])
    jac = xs.line_jacobian
    inside = np.flatnonzero((GRID >= 999.0) & (GRID < 1001.0))
    np.testing.assert_array_equal(jac.indices, inside)
    assert np.all(xs.d("s_ref[0]")[np.setdiff1d(np.arange(GRID.size), inside)] == 0)


def test_unsorted_grids_come_back_in_the_callers_order():
    rng = np.random.default_rng(3)
    order = rng.permutation(GRID.size)
    params = [line_param("nu", line=1), line_scale("gamma_air", lines=[0, 2])]
    kw = {**KW, "temperature": [250.0, 296.0]}
    lbl = LineByLine(lines())
    sorted_ = lbl.cross_section(**kw, line_derivatives=params)
    shuffled = lbl.cross_section(**{**kw, "wavenumber": GRID[order]}, line_derivatives=params)
    for name in ("nu[1]", "scale(gamma_air)"):
        np.testing.assert_array_equal(shuffled.d(name), sorted_.d(name)[:, order])
    np.testing.assert_array_equal(
        shuffled.line_jacobian.toarray(), sorted_.line_jacobian.toarray()[..., order]
    )
    g = rng.uniform(-1.0, 1.0, (2, GRID.size))
    a = lbl.vjp(g, **kw)
    b = lbl.vjp(g[:, order], **{**kw, "wavenumber": GRID[order]})
    for name in absrbrs.line_derivatives.FIELDS:
        np.testing.assert_allclose(b.field(name), a.field(name), rtol=1e-12, atol=0)
    np.testing.assert_allclose(b.temperature, a.temperature, rtol=1e-12)


def test_vjp_matches_the_forward_derivatives():
    rng = np.random.default_rng(4)
    t = np.array([250.0, 296.0, 220.0])
    kw = {**KW, "temperature": t}
    params = [line_param(f, line=k) for k in range(4) for f in absrbrs.line_derivatives.FIELDS]
    params.append(line_scale("gamma_air", lines=[True, False, True, True]))
    lbl = LineByLine(lines())
    xs = lbl.cross_section(
        **kw, derivatives=["temperature", "pressure", "vmr"], line_derivatives=params
    )
    g = rng.uniform(-1.0, 1.0, (3, GRID.size))
    gradient = lbl.vjp(g, **kw)
    assert isinstance(gradient, LineGradient)
    for k in range(4):
        for f in absrbrs.line_derivatives.FIELDS:
            d = xs.d(f"{f}[{k}]")
            forward = np.sum(g * d)
            scale = np.sum(np.abs(g * d)) + 1e-300
            assert abs(gradient.field(f)[k] - forward) <= 1e-10 * scale, (f, k)
    gamma = lines().gamma_air * [1, 0, 1, 1]
    forward = np.sum(g * xs.d("scale(gamma_air)"))
    assert np.sum(gamma * gradient.gamma_air) == pytest.approx(forward, rel=1e-10)
    for name in ("temperature", "pressure", "vmr"):
        forward = np.sum(g * xs.d(name), axis=-1)
        np.testing.assert_allclose(getattr(gradient, name), forward, rtol=1e-10)
        assert getattr(gradient, name).shape == (3,)


def test_line_gradient_attributes():
    lbl = LineByLine(lines(), cull_below=1e-21)  # drops line 1
    t = np.array([[250.0], [296.0]])
    g = np.ones((2, 1, GRID.size))
    gradient = lbl.vjp(g, **{**KW, "temperature": t})
    for name in absrbrs.line_derivatives.FIELDS:
        array = gradient.field(name)
        assert array is getattr(gradient, name)
        assert array.shape == (4,)
        assert array[1] == 0.0
        assert not array.flags.writeable
    assert gradient.s_ref[0] > 0
    assert gradient.temperature.shape == gradient.vmr.shape == (2, 1)
    assert not gradient.pressure.flags.writeable
    with pytest.raises(KeyError, match="no line field 'nu0'"):
        gradient.field("nu0")
    assert "4 lines" in repr(gradient)


def test_parameter_names_and_errors():
    assert line_param("s_ref", line=10).name == "s_ref[10]"
    assert line_scale("gamma_air", lines=[True, False]).name == "scale(gamma_air)"
    assert line_offset("nu", lines=[3, 4], name="shift_34").name == "shift_34"
    assert line_combination({(1, "n_air"): 1.0}).name == "combination(n_air[1])"
    assert repr(line_param("nu", line=2)) == "LineParam('nu[2]')"
    with pytest.raises(TypeError, match="line_param"):
        LineParam()
    with pytest.raises(absrbrs.InvalidInputError, match="unknown line field 'S'"):
        line_param("S", line=0)
    with pytest.raises(absrbrs.InvalidInputError, match="negative"):
        line_param("nu", line=-1)
    with pytest.raises(absrbrs.InvalidInputError, match="negative"):
        line_scale("nu", lines=[0, -2])
    with pytest.raises(TypeError):
        line_param("nu", line=1.5)
    with pytest.raises(TypeError):
        line_scale("nu", lines=[0.5])
    with pytest.raises(TypeError):
        line_combination([((1, "nu"), 1.0)])
    lbl = LineByLine(lines())
    cases = [
        ([line_param("nu", line=0), line_offset("nu", lines=[0])], None),
        ([line_param("nu", line=0), line_param("nu", line=0)], "used twice"),
        ([line_param("nu", line=0, name="vmr")], "is a state direction"),
        ([line_param("nu", line=4)], "line 4 is out of range for a list of 4 lines"),
        ([line_scale("nu", lines=[True, False])], "the mask has shape (2,), but the list has 4"),
        ([line_combination({(0, "nu"): float("nan")})], "is not finite"),
        ([line_combination({})], "it has no entries"),
        ([line_offset("nu", lines=[1, 1])], "line 1, nu is given twice"),
    ]
    for params, message in cases:
        if message is None:
            lbl.cross_section(**KW, line_derivatives=params)
            continue
        with pytest.raises(
            absrbrs.InvalidInputError, match=message.replace("(", r"\(").replace(")", r"\)")
        ):
            lbl.cross_section(**KW, line_derivatives=params)
    with pytest.raises(TypeError, match="LineParams"):
        lbl.cross_section(**KW, line_derivatives=["nu"])
    # One LineParam alone is accepted as well as a sequence.
    xs = lbl.cross_section(**KW, line_derivatives=line_param("nu", line=0))
    assert xs.line_jacobian.names == ("nu[0]",)
    # The line derivatives are not in to_xarray.
    pytest.importorskip("xarray")
    assert "d_nu[0]" not in xs.to_xarray()


def test_vjp_errors():
    lbl = LineByLine(lines())
    with pytest.raises(absrbrs.InvalidInputError, match=r"grad has shape \(3,\)"):
        lbl.vjp(np.ones(3), **KW)
    g = np.ones(GRID.size)
    g[5] = np.inf
    with pytest.raises(absrbrs.InvalidInputError, match="grad is not finite: inf at index 5"):
        lbl.vjp(g, **KW)
    with pytest.raises(TypeError):
        lbl.vjp(np.ones(GRID.size, dtype=complex), **KW)
    with pytest.raises(absrbrs.OutsideTableError):
        lbl.vjp(np.ones(GRID.size), **{**KW, "temperature": 6000.0})
    with pytest.raises(absrbrs.InvalidInputError, match="duplicate"):
        lbl.vjp(np.ones(3), **{**KW, "wavenumber": [1000.0, 999.0, 1000.0]})


def test_the_size_limit_counts_the_line_block():
    # 2 700 parameters over the whole grid of 10^5 points: 2.7e8 values, above 2^28, while
    # the cross sections alone are 10^5.
    grid = np.linspace(990.0, 1010.0, 10**5)
    params = [line_param("s_ref", line=k % 4, name=str(k)) for k in range(2700)]
    with pytest.raises(absrbrs.InvalidInputError, match="MAX_CROSS_SECTION_VALUES"):
        cross_section(lines(), **{**KW, "wavenumber": grid}, line_derivatives=params)
    jac = cross_section(lines(), **KW, line_derivatives=params[:2]).line_jacobian
    assert jac.values.size == 2 * GRID.size


def test_to_scipy_without_scipy(monkeypatch):
    jac = cross_section(lines(), **KW, line_derivatives=[line_param("s_ref", line=0)]).line_jacobian
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.sparse", None)
    with pytest.raises(ImportError, match=r"absrbrs\[scipy\]"):
        jac.to_scipy()


def test_num_threads_does_not_change_line_derivatives_or_the_gradient():
    lbl = LineByLine(lines())
    kw = {**KW, "wavenumber": np.linspace(985.0, 1015.0, 9000), "temperature": [200.0, 250.0]}
    params = [line_scale("gamma_air", lines=[0, 1, 2, 3]), line_param("nu", line=2)]
    g = np.random.default_rng(5).uniform(-1.0, 1.0, (2, 9000))
    one = lbl.cross_section(**kw, line_derivatives=params, num_threads=1).line_jacobian
    grad_one = lbl.vjp(g, **kw, num_threads=1)
    for n in (2, 4):
        many = lbl.cross_section(**kw, line_derivatives=params, num_threads=n).line_jacobian
        np.testing.assert_array_equal(many.values, one.values)
        grad_many = lbl.vjp(g, **kw, num_threads=n)
        for name in absrbrs.line_derivatives.FIELDS:
            np.testing.assert_array_equal(grad_many.field(name), grad_one.field(name))
        np.testing.assert_array_equal(grad_many.temperature, grad_one.temperature)
````

- [ ] **Step 3: Run them to see them fail**

Run: `uv run pytest -q tests/test_line_derivatives.py`
Expected: FAIL at collection: `ImportError: cannot import name 'LineGradient' from 'absrbrs'`.

- [ ] **Step 4: The binding**

In `absrbrs-py/src/lines.rs`, replace

````rust

/// The field called `name`, or `InvalidInputError`.
fn field(py: Python<'_>, name: &str) -> PyResult<LineField> {
    LineField::from_name(name).ok_or_else(|| invalid(py, format!("unknown line field {name:?}")))
}
````

with

````rust

/// The field called `name`, or `InvalidInputError`.
pub fn field(py: Python<'_>, name: &str) -> PyResult<LineField> {
    LineField::from_name(name).ok_or_else(|| invalid(py, format!("unknown line field {name:?}")))
}
````

In `absrbrs-py/src/engine.rs`, replace

````rust
//! Bindings of `absrbrs::engine`, for `absrbrs.LineByLine` and `absrbrs.cross_section`. The
//! arrays are 1-D and contiguous (the Python layer broadcasts the conditions, sorts the grid
//! and reshapes the results); values are validated by the core. The computation runs without
//! the GIL, on a thread pool from a small cache (see [`pool`]).

use std::sync::{Arc, Mutex};

use absrbrs::partition::{self, PartitionFunction, PartitionValue, TabulatedPartition};
use absrbrs::{Condition, LineByLine, Options, State};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyRuntimeError;
````

with

````rust
//! Bindings of `absrbrs::engine`, for `absrbrs.LineByLine`, `absrbrs.cross_section` and the
//! line derivatives. The arrays are 1-D and contiguous (the Python layer broadcasts the
//! conditions, sorts the grid, resolves line masks and reshapes the results); values are
//! validated by the core. The computation runs without the GIL, on a thread pool from a small
//! cache (see [`pool`]).

use std::sync::{Arc, Mutex};

use absrbrs::partition::{self, PartitionFunction, PartitionValue, TabulatedPartition};
use absrbrs::{Condition, Derivatives, LineByLine, LineParam, Options, State};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyRuntimeError;
````

In `absrbrs-py/src/engine.rs`, replace

````rust

use crate::errors::{borrow, invalid, reserved, to_pyerr};
use crate::lines::PyLineList;
use crate::special::tier;

/// The most values (σ and every requested derivative together) one call may return: 2²⁸
/// (2 GiB of f64). Larger requests raise `InvalidInputError` before anything is allocated.
pub const MAX_CROSS_SECTION_VALUES: usize = 1 << 28;

````

with

````rust

use crate::errors::{borrow, invalid, reserved, to_pyerr};
use crate::lines::{PyLineList, field};
use crate::special::tier;

/// The most values (σ and every requested derivative together, the line block counting
/// Σ nnz × max(1, conditions)) one call may return: 2²⁸ (2 GiB of f64). Larger requests raise
/// `InvalidInputError` before anything is allocated.
pub const MAX_CROSS_SECTION_VALUES: usize = 1 << 28;

````

In `absrbrs-py/src/engine.rs`, replace

````rust
);

/// A line-by-line calculator: a line list prepared for repeated evaluation.
#[pyclass(frozen, module = "absrbrs._absrbrs", name = "LineByLine")]
````

with

````rust
);

/// A line parameter: the kind (`"scale"`, `"offset"` or `"combination"`), the field names (one
/// for a scale or an offset, one per entry for a combination), the line indices, and the
/// weights (one per entry for a combination, empty otherwise).
type ParamSpec<'py> = (
    String,
    Vec<String>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<f64>>,
);

/// The core parameter of `spec`.
fn line_param(py: Python<'_>, spec: &ParamSpec<'_>) -> PyResult<LineParam> {
    let (kind, fields, lines, weights) = spec;
    let lines = borrow(lines)?;
    let lines = lines
        .as_slice()?
        .iter()
        .map(|&l| {
            usize::try_from(l).map_err(|_| invalid(py, format!("line index {l} is too large")))
        })
        .collect::<PyResult<Vec<usize>>>()?;
    let fields = fields
        .iter()
        .map(|name| field(py, name))
        .collect::<PyResult<Vec<_>>>()?;
    let weights = borrow(weights)?;
    let weights = weights.as_slice()?;
    match (kind.as_str(), fields.as_slice()) {
        ("scale", [f]) => Ok(LineParam::scale(*f, lines)),
        ("offset", [f]) => Ok(LineParam::offset(*f, lines)),
        ("combination", _) if fields.len() == lines.len() && weights.len() == lines.len() => {
            let entries = lines
                .iter()
                .zip(&fields)
                .zip(weights)
                .map(|((&l, &f), &w)| (l, f, w))
                .collect();
            Ok(LineParam::combination(entries))
        }
        _ => Err(invalid(
            py,
            format!(
                "malformed line parameter: kind {kind:?} with {} fields, {} lines and {} weights",
                fields.len(),
                lines.len(),
                weights.len()
            ),
        )),
    }
}

/// The conditions of the arrays `t`, `p` and `x`, which must have equal lengths.
fn conditions(py: Python<'_>, t: &[f64], p: &[f64], x: &[f64]) -> PyResult<Vec<Condition>> {
    if t.len() != p.len() || t.len() != x.len() {
        return Err(invalid(
            py,
            format!(
                "temperature, pressure and vmr have {}, {} and {} values",
                t.len(),
                p.len(),
                x.len()
            ),
        ));
    }
    Ok((0..t.len())
        .map(|k| Condition::new(t[k], p[k], x[k]))
        .collect())
}

/// The outputs of `cross_section`: σ, the state block, the line block, and the line block's
/// grid indices and pointers.
type Outputs<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u64>>,
    Bound<'py, PyArray1<u64>>,
);

/// A line-by-line calculator: a line list prepared for repeated evaluation.
#[pyclass(frozen, module = "absrbrs._absrbrs", name = "LineByLine")]
````

In `absrbrs-py/src/engine.rs`, replace

````rust
    }

    /// σ, `[condition][point]` (flattened), and the derivatives `[direction][condition][point]`
    /// (flattened; empty without derivatives), at the sorted grid `wavenumber` for the
    /// conditions (`temperature`, `pressure`, `vmr`, of equal lengths).
    #[pyo3(signature = (wavenumber, temperature, pressure, vmr, derivatives, num_threads))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn cross_section<'py>(
        &self,
````

with

````rust
    }

    /// The number of lines of the list the calculator was built from (before culling).
    fn list_len(&self) -> usize {
        self.inner.list_len()
    }

    /// σ, `[condition][point]` (flattened); the state derivatives
    /// `[direction][condition][point]` (flattened; empty without them); and the line block
    /// `[condition][parameter][value]` (flattened) with, for its values, the grid indices
    /// (over the parameters' segments, concatenated) and the pointers of each parameter's
    /// values (n_params + 1 of them), at the sorted grid `wavenumber` for the conditions
    /// (`temperature`, `pressure`, `vmr`, of equal lengths).
    #[pyo3(signature = (
        wavenumber, temperature, pressure, vmr, derivatives, line_derivatives, num_threads
    ))]
    #[allow(clippy::too_many_arguments)]
    fn cross_section<'py>(
        &self,
````

In `absrbrs-py/src/engine.rs`, replace

````rust
        vmr: Bound<'py, PyArray1<f64>>,
        derivatives: Vec<String>,
        num_threads: usize,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let states = derivatives
            .iter()
            .map(|name| state(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let grid = borrow(&wavenumber)?;
````

with

````rust
        vmr: Bound<'py, PyArray1<f64>>,
        derivatives: Vec<String>,
        line_derivatives: Vec<ParamSpec<'py>>,
        num_threads: usize,
    ) -> PyResult<Outputs<'py>> {
        let states = derivatives
            .iter()
            .map(|name| state(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let params = line_derivatives
            .iter()
            .map(|spec| line_param(py, spec))
            .collect::<PyResult<Vec<_>>>()?;
        let grid = borrow(&wavenumber)?;
````

In `absrbrs-py/src/engine.rs`, replace

````rust
            x.as_slice()?,
        );
        if t.len() != p.len() || t.len() != x.len() {
            return Err(invalid(
                py,
                format!(
                    "temperature, pressure and vmr have {}, {} and {} values",
                    t.len(),
                    p.len(),
                    x.len()
                ),
            ));
        }
        let n = t.len().checked_mul(grid.len());
        let total = n.and_then(|n| n.checked_mul(1 + states.len()));
        let (Some(n), Some(total)) = (n, total) else {
            return Err(invalid(py, "the outputs are too large".to_owned()));
        };
````

with

````rust
            x.as_slice()?,
        );
        let conditions = conditions(py, t, p, x)?;
        let layout = self
            .inner
            .line_jacobian_layout(grid, &params)
            .map_err(|e| to_pyerr(py, e))?;
        let nnz = layout.total_nnz();
        let n = t.len().checked_mul(grid.len());
        let n_lines = layout.values_len(t.len());
        let total = n
            .and_then(|n| n.checked_mul(1 + states.len()))
            .zip(nnz.checked_mul(t.len().max(1)))
            .and_then(|(a, b)| a.checked_add(b));
        let (Some(n), Some(n_lines), Some(total)) = (n, n_lines, total) else {
            return Err(invalid(py, "the outputs are too large".to_owned()));
        };
````

In `absrbrs-py/src/engine.rs`, replace

````rust
        }
        let pool = pool(py, num_threads)?;
        let conditions: Vec<Condition> = (0..t.len())
            .map(|k| Condition::new(t[k], p[k], x[k]))
            .collect();
        let mut out = reserved(n, "the cross sections")?;
        out.resize(n, 0.0);
        let mut jac = reserved(n * states.len(), "the derivatives")?;
        jac.resize(n * states.len(), 0.0);
        let result = py.detach(|| {
            let pool = pool.as_deref();
            if states.is_empty() {
                self.inner.cross_section(grid, &conditions, &mut out, pool)
            } else {
                self.inner.cross_section_state_jacobian(
                    grid,
````

with

````rust
        }
        let pool = pool(py, num_threads)?;
        let mut out = reserved(n, "the cross sections")?;
        out.resize(n, 0.0);
        let mut jac = reserved(n * states.len(), "the derivatives")?;
        jac.resize(n * states.len(), 0.0);
        let mut line_jac = reserved(n_lines, "the line derivatives")?;
        line_jac.resize(n_lines, 0.0);
        let mut indices = reserved(nnz, "the line derivatives' indices")?;
        for j in 0..layout.n_params() {
            for segment in layout.segments(j) {
                indices.extend(segment.clone().map(|i| i as u64));
            }
        }
        let indptr: Vec<u64> = (0..=layout.n_params())
            .map(|j| layout.value_start(j) as u64)
            .collect();
        let result = py.detach(|| {
            let pool = pool.as_deref();
            if params.is_empty() && states.is_empty() {
                self.inner.cross_section(grid, &conditions, &mut out, pool)
            } else if params.is_empty() {
                self.inner.cross_section_state_jacobian(
                    grid,
````

In `absrbrs-py/src/engine.rs`, replace

````rust
                    pool,
                )
            }
        });
        result.map_err(|e| to_pyerr(py, e))?;
        Ok((out.into_pyarray(py), jac.into_pyarray(py)))
    }
}
````

with

````rust
                    pool,
                )
            } else {
                self.inner.cross_section_jacobian(
                    grid,
                    &conditions,
                    Derivatives::new(&states, &params),
                    &mut out,
                    &mut jac,
                    &mut line_jac,
                    pool,
                )
            }
        });
        result.map_err(|e| to_pyerr(py, e))?;
        Ok((
            out.into_pyarray(py),
            jac.into_pyarray(py),
            line_jac.into_pyarray(py),
            indices.into_pyarray(py),
            indptr.into_pyarray(py),
        ))
    }

    /// The vector–Jacobian product for ∂L/∂σ = `grad`, `[condition][point]` (flattened, the
    /// grid sorted), at the sorted grid `wavenumber` for the conditions: the gradient of every
    /// line field (one array per field, in the order of `absrbrs::lines::LineField::ALL`, each
    /// `list_len()` long) and of the state (`[condition][T, p, VMR]`, flattened).
    #[pyo3(signature = (grad, wavenumber, temperature, pressure, vmr, num_threads))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn vjp<'py>(
        &self,
        py: Python<'py>,
        grad: Bound<'py, PyArray1<f64>>,
        wavenumber: Bound<'py, PyArray1<f64>>,
        temperature: Bound<'py, PyArray1<f64>>,
        pressure: Bound<'py, PyArray1<f64>>,
        vmr: Bound<'py, PyArray1<f64>>,
        num_threads: usize,
    ) -> PyResult<(Vec<Bound<'py, PyArray1<f64>>>, Bound<'py, PyArray1<f64>>)> {
        let grad = borrow(&grad)?;
        let grid = borrow(&wavenumber)?;
        let (t, p, x) = (borrow(&temperature)?, borrow(&pressure)?, borrow(&vmr)?);
        let (grad, grid, t, p, x) = (
            grad.as_slice()?,
            grid.as_slice()?,
            t.as_slice()?,
            p.as_slice()?,
            x.as_slice()?,
        );
        let conditions = conditions(py, t, p, x)?;
        let pool = pool(py, num_threads)?;
        let result = py.detach(|| {
            self.inner
                .cross_section_vjp(grid, &conditions, grad, pool.as_deref())
        });
        let (fields, state) = result.map_err(|e| to_pyerr(py, e))?.into_parts();
        let fields = fields.into_iter().map(|f| f.into_pyarray(py)).collect();
        Ok((fields, state.into_pyarray(py)))
    }
}
````

- [ ] **Step 5: The Python API, the stubs and the docs**

Create `python/absrbrs/line_derivatives.py`:

````python
"""Derivatives with respect to line parameters, and the gradient of the adjoint.

A line parameter is a sparse linear combination of per-line fields: its derivative is
``sum(w[l, f] * d(sigma)/d(field f of line l))``. Lines are named by their index in the
:class:`~absrbrs.LineList` the calculator was built from (its sorted order); lines removed by
culling contribute zero. With ``n_self`` absent, the derivative with respect to ``n_air``
includes the self-broadening term and the one with respect to ``n_self`` is the partial at
``n_self = n_air`` (likewise ``delta_self`` and ``delta_air``; an absent ``deltap_air`` is 0).

A line contributes on its window ``nu_0 - W <= nu < nu_0 + W`` about the unshifted ``nu_0``,
which does not move with it: the ``nu`` derivative is that of the profile inside the window,
without the jumps where a grid point crosses a window edge.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from absrbrs._convert import invalid_input, read_only

if TYPE_CHECKING:
    import scipy.sparse  # type: ignore[import-untyped]

__all__ = [
    "FIELDS",
    "LineGradient",
    "LineJacobian",
    "LineParam",
    "line_combination",
    "line_offset",
    "line_param",
    "line_scale",
]

#: The line fields, in the order of the extension's gradient arrays.
FIELDS = (
    "nu",
    "s_ref",
    "e_lower",
    "gamma_air",
    "gamma_self",
    "n_air",
    "n_self",
    "delta_air",
    "deltap_air",
    "delta_self",
)


def _field(field: str) -> str:
    if not isinstance(field, str):
        raise TypeError(f"a line field must be a str, not {type(field).__name__}")
    if field not in FIELDS:
        raise invalid_input(f"unknown line field {field!r}: expected one of {', '.join(FIELDS)}")
    return field


def _line(line: int) -> int:
    if isinstance(line, bool | np.bool_):
        raise TypeError("a line index must be an int, not a bool")
    index = operator.index(line)
    if index < 0:
        raise invalid_input(f"line index {index} is negative")
    return index


def _name(name: str | None, default: str) -> str:
    if name is None:
        return default
    if not isinstance(name, str):
        raise TypeError(f"name must be a str, not {type(name).__name__}")
    return name


class LineParam:
    """A line parameter, for ``line_derivatives=`` of :meth:`LineByLine.cross_section`.

    Build it with :func:`line_param`, :func:`line_scale`, :func:`line_offset` or
    :func:`line_combination`; the constructor is not public. Line indices are checked against
    the calculator when the parameter is used.

    Attributes
    ----------
    name : str
        The parameter's name, for :meth:`CrossSection.d` and :class:`LineJacobian`.
    """

    __slots__ = ("_fields", "_kind", "_lines", "_name", "_weights")

    _kind: str
    _fields: tuple[str, ...]
    _lines: NDArray[Any]
    _weights: NDArray[np.float64]
    _name: str

    def __init__(self) -> None:
        raise TypeError(
            "use line_param, line_scale, line_offset or line_combination to build a LineParam"
        )

    @classmethod
    def _new(
        cls,
        kind: str,
        fields: tuple[str, ...],
        lines: NDArray[Any],
        weights: NDArray[np.float64],
        name: str,
    ) -> LineParam:
        param = object.__new__(cls)
        param._kind = kind
        param._fields = fields
        param._lines = read_only(lines)
        param._weights = read_only(weights)
        param._name = name
        return param

    @property
    def name(self) -> str:
        """The parameter's name."""
        return self._name

    def _spec(self, n_lines: int) -> tuple[str, list[str], NDArray[np.uint64], NDArray[np.float64]]:
        """The parameter for the extension, its lines resolved for a list of ``n_lines``."""
        lines = self._lines
        if lines.dtype == np.bool_:
            if lines.shape != (n_lines,):
                raise invalid_input(
                    f"line parameter {self._name!r}: the mask has shape {lines.shape}, but the "
                    f"list has {n_lines} lines"
                )
            lines = np.flatnonzero(lines)
        return (
            self._kind,
            list(self._fields),
            np.ascontiguousarray(lines, dtype=np.uint64),
            np.ascontiguousarray(self._weights),
        )

    def __repr__(self) -> str:
        return f"LineParam({self._name!r})"


def _lines(name: str, lines: ArrayLike) -> NDArray[Any]:
    """Line indices (non-negative integers) or a boolean mask, as a 1-D array."""
    array = np.asarray(lines)
    if array.size == 0 and array.dtype.kind == "f":
        array = array.astype(np.int64)  # an empty list is float64 to numpy
    if array.dtype.kind not in "biu":
        raise TypeError(f"{name} must be line indices or a boolean mask, not {array.dtype}")
    if array.ndim != 1:
        raise invalid_input(f"{name} must be 1-D, not {array.ndim}-D")
    if array.dtype.kind == "i" and array.size and array.min() < 0:
        raise invalid_input(f"line index {int(array.min())} is negative")
    return array.copy()


def line_param(field: str, *, line: int, name: str | None = None) -> LineParam:
    """One field of one line.

    Parameters
    ----------
    field : str
        The field: ``"nu"``, ``"s_ref"``, ``"e_lower"``, ``"gamma_air"``, ``"gamma_self"``,
        ``"n_air"``, ``"n_self"``, ``"delta_air"``, ``"deltap_air"`` or ``"delta_self"``.
    line : int
        The line's index in the :class:`~absrbrs.LineList`.
    name : str, optional
        The name; default ``"<field>[<line>]"``, for example ``"s_ref[10]"``.

    Returns
    -------
    LineParam
    """
    field, index = _field(field), _line(line)
    lines = np.array([index], dtype=np.uint64)
    return LineParam._new(
        "combination", (field,), lines, np.ones(1), _name(name, f"{field}[{index}]")
    )


def line_scale(field: str, *, lines: ArrayLike, name: str | None = None) -> LineParam:
    """A factor s on one field of a set of lines, at s = 1.

    The derivative is ``sum(value[l] * d(sigma)/d(field of line l))``, with the fields'
    values (those of the defaults for absent optional fields): the change of the cross
    sections per unit relative change of the field.

    Parameters
    ----------
    field : str
        The field (see :func:`line_param`).
    lines : array_like of int or bool
        Line indices, or a boolean mask over the :class:`~absrbrs.LineList`.
    name : str, optional
        The name; default ``"scale(<field>)"``.

    Returns
    -------
    LineParam
    """
    field = _field(field)
    return LineParam._new(
        "scale", (field,), _lines("lines", lines), np.empty(0), _name(name, f"scale({field})")
    )


def line_offset(field: str, *, lines: ArrayLike, name: str | None = None) -> LineParam:
    """An offset added to one field of a set of lines: weights 1.

    Parameters
    ----------
    field : str
        The field (see :func:`line_param`).
    lines : array_like of int or bool
        Line indices, or a boolean mask over the :class:`~absrbrs.LineList`.
    name : str, optional
        The name; default ``"offset(<field>)"``.

    Returns
    -------
    LineParam
    """
    field = _field(field)
    return LineParam._new(
        "offset", (field,), _lines("lines", lines), np.empty(0), _name(name, f"offset({field})")
    )


def line_combination(
    weights: Mapping[tuple[int, str], float], *, name: str | None = None
) -> LineParam:
    """An explicit combination ``{(line, field): weight}``.

    Parameters
    ----------
    weights : dict
        ``{(line, field): weight}``, with finite weights.
    name : str, optional
        The name; default ``"combination(<field>[<line>], ...)"``.

    Returns
    -------
    LineParam
    """
    if not isinstance(weights, Mapping):
        raise TypeError("weights must map (line, field) to a weight")
    lines, fields, values = [], [], []
    for key, weight in weights.items():
        try:
            line, field = key
        except (TypeError, ValueError):
            raise TypeError(f"weights must map (line, field) to a weight, not {key!r}") from None
        lines.append(_line(line))
        fields.append(_field(field))
        values.append(float(weight))
    entries = ", ".join(f"{f}[{n}]" for n, f in zip(lines, fields, strict=True))
    return LineParam._new(
        "combination",
        tuple(fields),
        np.array(lines, dtype=np.uint64),
        np.array(values, dtype=np.float64),
        _name(name, f"combination({entries})"),
    )


class LineJacobian:
    """The derivatives of the cross sections with respect to line parameters, window-sparse.

    Parameter ``j`` is non-zero only on the merged windows of its lines. Its values at a
    condition are ``values[..., indptr[j]:indptr[j + 1]]``, at the grid points
    ``indices[indptr[j]:indptr[j + 1]]`` (indices into the caller's grid): per condition, the
    compressed-sparse-column form of the ``n_grid x n_params`` matrix. Every array is
    read-only.

    Attributes
    ----------
    names : tuple of str
        The parameters' names, in order.
    values : numpy.ndarray
        Shaped ``condition_shape + (nnz,)``.
    indices, indptr : numpy.ndarray
        The grid index of each value, and where each parameter's values start.
    """

    __slots__ = ("_indices", "_indptr", "_n_grid", "_names", "_values")

    def __init__(
        self,
        names: tuple[str, ...],
        values: NDArray[np.float64],
        indices: NDArray[np.intp],
        indptr: NDArray[np.intp],
        n_grid: int,
    ) -> None:
        self._names = names
        self._values = values
        self._indices = indices
        self._indptr = indptr
        self._n_grid = n_grid

    @property
    def names(self) -> tuple[str, ...]:
        """The parameters' names."""
        return self._names

    @property
    def values(self) -> NDArray[np.float64]:
        """The values, shaped ``condition_shape + (nnz,)``."""
        return self._values

    @property
    def indices(self) -> NDArray[np.intp]:
        """The grid index of each value (in the caller's order of the grid)."""
        return self._indices

    @property
    def indptr(self) -> NDArray[np.intp]:
        """Where each parameter's values start, ``n_params + 1`` of them."""
        return self._indptr

    @property
    def shape(self) -> tuple[int, ...]:
        """The dense shape, ``condition_shape + (n_params, n_grid)``."""
        return (*self._values.shape[:-1], len(self._names), self._n_grid)

    def _index(self, name: str) -> int:
        try:
            return self._names.index(name)
        except ValueError:
            raise KeyError(f"no line parameter {name!r}") from None

    def d(self, name: str) -> NDArray[np.float64]:
        """The derivative with respect to the parameter ``name``, dense.

        Returns
        -------
        numpy.ndarray
            Shaped ``condition_shape + (n_grid,)``, zero outside the parameter's windows.

        Raises
        ------
        KeyError
            If there is no parameter of that name.
        """
        j = self._index(name)
        a, b = self._indptr[j], self._indptr[j + 1]
        out = np.zeros((*self._values.shape[:-1], self._n_grid))
        out[..., self._indices[a:b]] = self._values[..., a:b]
        return read_only(out)

    def toarray(self) -> NDArray[np.float64]:
        """Every derivative, dense: ``condition_shape + (n_params, n_grid)``.

        Raises
        ------
        InvalidInputError
            If the array would hold more than :data:`absrbrs.MAX_CROSS_SECTION_VALUES` values.
        """
        from absrbrs.engine import MAX_CROSS_SECTION_VALUES

        shape = self.shape
        if math.prod(shape) > MAX_CROSS_SECTION_VALUES:
            raise invalid_input(
                f"the dense line Jacobian would hold {math.prod(shape)} values, more than "
                f"MAX_CROSS_SECTION_VALUES = {MAX_CROSS_SECTION_VALUES}"
            )
        n_params, n_grid = shape[-2:]
        flat = np.zeros((math.prod(shape[:-2]), n_params * n_grid))
        params = np.repeat(np.arange(n_params), np.diff(self._indptr))
        flat[:, params * n_grid + self._indices] = self._values.reshape(-1, self._indices.size)
        return read_only(flat.reshape(shape))

    def to_scipy(self, condition: int | tuple[int, ...] | None = None) -> scipy.sparse.csr_array:
        """The derivatives at one condition as a ``scipy.sparse.csr_array``,
        ``n_grid x n_params``.

        Parameters
        ----------
        condition : int or tuple of int, optional
            The condition: an index into ``condition_shape`` (a tuple), or the flat index in
            C order (an int). It may be left out when there is one condition.

        Raises
        ------
        ImportError
            If scipy is not installed (``pip install 'absrbrs[scipy]'``).
        IndexError
            If the condition is out of range.
        TypeError
            If ``condition`` is left out but there is not exactly one condition.
        """
        try:
            import scipy.sparse  # type: ignore[import-untyped]
        except ImportError as error:
            raise ImportError(
                "LineJacobian.to_scipy needs scipy: pip install 'absrbrs[scipy]'"
            ) from error
        values = self._values.reshape(-1, self._indices.size)
        if condition is None:
            if values.shape[0] != 1:
                raise TypeError(
                    f"there are {values.shape[0]} conditions: give the condition to convert"
                )
            k = 0
        elif isinstance(condition, tuple):
            k = int(np.ravel_multi_index(condition, self._values.shape[:-1]))
        else:
            k = operator.index(condition)
            if not -values.shape[0] <= k < values.shape[0]:
                raise IndexError(f"condition {k} is out of range for {values.shape[0]}")
        shape = (self._n_grid, len(self._names))
        csc = scipy.sparse.csc_array((values[k], self._indices, self._indptr), shape=shape)
        return csc.tocsr()

    def __repr__(self) -> str:
        return (
            f"LineJacobian({len(self._names)} parameters, conditions "
            f"{self._values.shape[:-1]}, {self._n_grid} wavenumbers, {self._indices.size} "
            "values per condition)"
        )


class LineGradient:
    """The gradient of a scalar L from :meth:`LineByLine.vjp`.

    One read-only array per line field (``nu``, ``s_ref``, ... as attributes, or
    :meth:`field`), each with one value per line of the :class:`~absrbrs.LineList` in its
    order (zero for culled lines), summed over the conditions; and ``temperature``,
    ``pressure`` and ``vmr``, shaped like the conditions. Units: those of L per unit of the
    field, per K, per Pa and per unit VMR.
    """

    __slots__ = ("_fields", "_pressure", "_temperature", "_vmr")

    def __init__(
        self,
        fields: dict[str, NDArray[np.float64]],
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
    ) -> None:
        self._fields = fields
        self._temperature = temperature
        self._pressure = pressure
        self._vmr = vmr

    def field(self, name: str) -> NDArray[np.float64]:
        """dL/d(``name``) of every line."""
        if name not in self._fields:
            raise KeyError(f"no line field {name!r}")
        return self._fields[name]

    @property
    def nu(self) -> NDArray[np.float64]:
        """dL/d(nu), per cm^-1."""
        return self._fields["nu"]

    @property
    def s_ref(self) -> NDArray[np.float64]:
        """dL/d(S_ref), per cm^-1/(molecule cm^-2)."""
        return self._fields["s_ref"]

    @property
    def e_lower(self) -> NDArray[np.float64]:
        """dL/d(E''), per cm^-1."""
        return self._fields["e_lower"]

    @property
    def gamma_air(self) -> NDArray[np.float64]:
        """dL/d(gamma_air), per cm^-1 atm^-1."""
        return self._fields["gamma_air"]

    @property
    def gamma_self(self) -> NDArray[np.float64]:
        """dL/d(gamma_self), per cm^-1 atm^-1."""
        return self._fields["gamma_self"]

    @property
    def n_air(self) -> NDArray[np.float64]:
        """dL/d(n_air) (including the self term where n_self is absent)."""
        return self._fields["n_air"]

    @property
    def n_self(self) -> NDArray[np.float64]:
        """dL/d(n_self) (the partial at n_self = n_air where it is absent)."""
        return self._fields["n_self"]

    @property
    def delta_air(self) -> NDArray[np.float64]:
        """dL/d(delta_air), per cm^-1 atm^-1 (including the self shift where delta_self is
        absent)."""
        return self._fields["delta_air"]

    @property
    def deltap_air(self) -> NDArray[np.float64]:
        """dL/d(deltap_air), per cm^-1 atm^-1 K^-1."""
        return self._fields["deltap_air"]

    @property
    def delta_self(self) -> NDArray[np.float64]:
        """dL/d(delta_self), per cm^-1 atm^-1 (the partial at delta_self = delta_air where it
        is absent)."""
        return self._fields["delta_self"]

    @property
    def temperature(self) -> NDArray[np.float64]:
        """dL/dT, per K, shaped like the conditions."""
        return self._temperature

    @property
    def pressure(self) -> NDArray[np.float64]:
        """dL/dp, per Pa, shaped like the conditions."""
        return self._pressure

    @property
    def vmr(self) -> NDArray[np.float64]:
        """dL/d(VMR), shaped like the conditions."""
        return self._vmr

    def __repr__(self) -> str:
        return (
            f"LineGradient({self._fields['nu'].size} lines, conditions {self._temperature.shape})"
        )
````

In `python/absrbrs/engine.py`, replace

````python
"""Line-by-line absorption cross sections and their derivatives with respect to the state.

A line at nu_0 contributes to the grid points nu with nu_0 - W <= nu < nu_0 + W, where W is the
cutoff (25 cm^-1 by default) and nu_0 the unshifted line centre; its Voigt profile is centred on
the pressure-shifted centre. Cross sections are in m^2/molecule, per molecule of the species
with every isotopologue at its natural abundance (HITRAN intensities include the abundance).
The derivatives are with respect to the temperature (K), the total pressure (Pa) and the volume
mixing ratio, each with the other two held fixed; the VMR derivative includes the
self-broadening and self-shift terms.
"""

````

with

````python
"""Line-by-line absorption cross sections and their derivatives.

A line at nu_0 contributes to the grid points nu with nu_0 - W <= nu < nu_0 + W, where W is the
cutoff (25 cm^-1 by default) and nu_0 the unshifted line centre; its Voigt profile is centred on
the pressure-shifted centre. Cross sections are in m^2/molecule, per molecule of the species
with every isotopologue at its natural abundance (HITRAN intensities include the abundance).
The state derivatives are with respect to the temperature (K), the total pressure (Pa) and the
volume mixing ratio, each with the other two held fixed; the VMR derivative includes the
self-broadening and self-shift terms. The line-parameter derivatives and the adjoint are
described in :mod:`absrbrs.line_derivatives`.
"""

````

In `python/absrbrs/engine.py`, replace

````python
from absrbrs._convert import invalid_input, number, numeric, read_only, real, reals
from absrbrs._convert import molecule as to_molecule
from absrbrs.lines import LineList

````

with

````python
from absrbrs._convert import invalid_input, number, numeric, read_only, real, reals
from absrbrs._convert import molecule as to_molecule
from absrbrs.line_derivatives import FIELDS, LineGradient, LineJacobian, LineParam
from absrbrs.lines import LineList

````

In `python/absrbrs/engine.py`, replace

````python
]

#: The most values (the cross sections and every requested derivative together) one call may
#: return: 2**28 (2 GiB of float64). Larger requests raise ``InvalidInputError`` before
#: anything is allocated.
MAX_CROSS_SECTION_VALUES: Final[int] = _absrbrs.MAX_CROSS_SECTION_VALUES

````

with

````python
]

#: The most values (the cross sections and every requested derivative together, the line
#: derivatives counting their stored values) one call may return: 2**28 (2 GiB of float64).
#: Larger requests raise ``InvalidInputError`` before anything is allocated.
MAX_CROSS_SECTION_VALUES: Final[int] = _absrbrs.MAX_CROSS_SECTION_VALUES

````

In `python/absrbrs/engine.py`, replace

````python
        The conditions, K, Pa and dimensionless, broadcast to ``condition_shape``.
    derivatives : tuple of str
        The names of the derivatives computed, for :meth:`d`.
    """

    __slots__ = ("_derivatives", "_pressure", "_temperature", "_values", "_vmr", "_wavenumber")

    def __init__(
````

with

````python
        The conditions, K, Pa and dimensionless, broadcast to ``condition_shape``.
    derivatives : tuple of str
        The names of the derivatives computed, for :meth:`d`: the state directions, then the
        line parameters.
    line_jacobian : LineJacobian or None
        The line-parameter derivatives, window-sparse (None without line parameters).
    """

    __slots__ = (
        "_derivatives",
        "_line_jacobian",
        "_pressure",
        "_temperature",
        "_values",
        "_vmr",
        "_wavenumber",
    )

    def __init__(
````

In `python/absrbrs/engine.py`, replace

````python
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
    ) -> None:
        self._values = values
````

with

````python
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
        line_jacobian: LineJacobian | None = None,
    ) -> None:
        self._values = values
````

In `python/absrbrs/engine.py`, replace

````python
        self._pressure = pressure
        self._vmr = vmr

    @property
````

with

````python
        self._pressure = pressure
        self._vmr = vmr
        self._line_jacobian = line_jacobian

    @property
````

In `python/absrbrs/engine.py`, replace

````python
    @property
    def derivatives(self) -> tuple[str, ...]:
        """The names of the derivatives computed, in the order requested."""
        return tuple(self._derivatives)

    def d(self, name: str) -> NDArray[np.float64]:
````

with

````python
    @property
    def derivatives(self) -> tuple[str, ...]:
        """The names of the derivatives computed, in the order requested: the state
        directions, then the line parameters."""
        lines = () if self._line_jacobian is None else self._line_jacobian.names
        return (*self._derivatives, *lines)

    @property
    def line_jacobian(self) -> LineJacobian | None:
        """The line-parameter derivatives (None if none was requested)."""
        return self._line_jacobian

    def d(self, name: str) -> NDArray[np.float64]:
````

In `python/absrbrs/engine.py`, replace

````python
        ----------
        name : str
            ``"temperature"`` (m^2/(molecule K)), ``"pressure"`` (m^2/(molecule Pa)) or
            ``"vmr"`` (m^2/molecule).

        Returns
````

with

````python
        ----------
        name : str
            ``"temperature"`` (m^2/(molecule K)), ``"pressure"`` (m^2/(molecule Pa)),
            ``"vmr"`` (m^2/molecule), or the name of a line parameter (m^2/molecule per unit
            of the parameter), made dense (see :meth:`LineJacobian.d`).

        Returns
````

In `python/absrbrs/engine.py`, replace

````python
            If the derivative was not requested.
        """
        try:
            return self._derivatives[name]
        except KeyError:
            requested = ", ".join(map(repr, self._derivatives)) or "none"
            message = f"derivative {name!r} was not requested (requested: {requested})"
            raise KeyError(message) from None

    def to_xarray(self) -> xarray.Dataset:
        """The cross sections as an ``xarray.Dataset``.

        The variables are ``cross_section`` and ``d_<name>`` for each derivative, with dims
        ``(*condition dims, "wavenumber")``: the condition dims are ``"condition"`` for 1-D
        conditions and ``"condition_0"``, ``"condition_1"``, ... otherwise (none for scalar
````

with

````python
            If the derivative was not requested.
        """
        if name in self._derivatives:
            return self._derivatives[name]
        if self._line_jacobian is not None and name in self._line_jacobian.names:
            return self._line_jacobian.d(name)
        requested = ", ".join(map(repr, self.derivatives)) or "none"
        message = f"derivative {name!r} was not requested (requested: {requested})"
        raise KeyError(message)

    def to_xarray(self) -> xarray.Dataset:
        """The cross sections as an ``xarray.Dataset``.

        The variables are ``cross_section`` and ``d_<name>`` for each state derivative (the
        line-parameter derivatives stay in :attr:`line_jacobian`), with dims
        ``(*condition dims, "wavenumber")``: the condition dims are ``"condition"`` for 1-D
        conditions and ``"condition_0"``, ``"condition_1"``, ... otherwise (none for scalar
````

In `python/absrbrs/engine.py`, replace

````python

    def __repr__(self) -> str:
        names = ", ".join(self._derivatives) or "none"
        return (
            f"CrossSection(conditions {self.temperature.shape}, {self.wavenumber.size} "
````

with

````python

    def __repr__(self) -> str:
        names = ", ".join(self.derivatives) or "none"
        return (
            f"CrossSection(conditions {self.temperature.shape}, {self.wavenumber.size} "
````

In `python/absrbrs/engine.py`, replace

````python


def _threads(num_threads: int) -> int:
    """``num_threads``, checked to be an int from 1 to :data:`absrbrs.MAX_THREADS`."""
````

with

````python


def _line_params(params: Sequence[LineParam]) -> list[LineParam]:
    """The requested line parameters, checked: LineParams with distinct names that are not
    those of the state directions."""
    if isinstance(params, LineParam):
        params = [params]
    params = list(params)
    names: set[str] = set()
    for param in params:
        if not isinstance(param, LineParam):
            raise TypeError(f"line derivatives must be LineParams, not {type(param).__name__}")
        if param.name in STATES:
            raise invalid_input(f"the line parameter name {param.name!r} is a state direction")
        if param.name in names:
            raise invalid_input(f"the line parameter name {param.name!r} is used twice")
        names.add(param.name)
    return params


def _sorted_grid(nu: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.intp] | None]:
    """The grid, finite and sorted, and the order that sorts it (None if it was sorted)."""
    bad = np.flatnonzero(~np.isfinite(nu))
    if bad.size:
        i = int(bad[0])
        raise invalid_input(f"the wavenumber grid is not finite: {nu[i]} at index {i}")
    order = None if np.all(nu[1:] > nu[:-1]) else np.argsort(nu, kind="stable")
    grid = nu if order is None else np.ascontiguousarray(nu[order])
    if order is not None and np.any(grid[1:] == grid[:-1]):
        raise invalid_input("the wavenumber grid has duplicate values")
    return grid, order


def _threads(num_threads: int) -> int:
    """``num_threads``, checked to be an int from 1 to :data:`absrbrs.MAX_THREADS`."""
````

In `python/absrbrs/engine.py`, replace

````python
        vmr: ArrayLike,
        derivatives: str | Sequence[str] = (),
        num_threads: int = 1,
    ) -> CrossSection:
        """Cross sections, and optionally their state derivatives, on a wavenumber grid.

        Parameters
````

with

````python
        vmr: ArrayLike,
        derivatives: str | Sequence[str] = (),
        line_derivatives: Sequence[LineParam] = (),
        num_threads: int = 1,
    ) -> CrossSection:
        """Cross sections, and optionally their derivatives, on a wavenumber grid.

        Parameters
````

In `python/absrbrs/engine.py`, replace

````python
        derivatives : str or sequence of str, optional
            Any of ``"temperature"``, ``"pressure"`` and ``"vmr"``, each at most once.
        num_threads : int, optional
            The number of threads, 1 to :data:`absrbrs.MAX_THREADS`. The results are bitwise
````

with

````python
        derivatives : str or sequence of str, optional
            Any of ``"temperature"``, ``"pressure"`` and ``"vmr"``, each at most once.
        line_derivatives : sequence of LineParam, optional
            Line parameters (:func:`absrbrs.line_param`, :func:`absrbrs.line_scale`, ...),
            with distinct names other than the state directions. Their derivatives are in
            :attr:`CrossSection.line_jacobian` and through :meth:`CrossSection.d`.
        num_threads : int, optional
            The number of threads, 1 to :data:`absrbrs.MAX_THREADS`. The results are bitwise
````

In `python/absrbrs/engine.py`, replace

````python
        InvalidInputError
            If the grid has duplicates or non-finite values, a condition is invalid, a
            derivative is unknown or repeated, ``num_threads`` is not 1 to
            :data:`absrbrs.MAX_THREADS`, or the outputs would exceed
            :data:`absrbrs.MAX_CROSS_SECTION_VALUES` values (checked before anything is
            allocated).
        OutsideTableError
````

with

````python
        InvalidInputError
            If the grid has duplicates or non-finite values, a condition is invalid, a
            derivative is unknown or repeated, a line parameter is invalid (a line index out
            of range, a mask of the wrong length, a weight that is not finite, a (line, field)
            given twice, no entry) or its name is repeated or a state direction,
            ``num_threads`` is not 1 to :data:`absrbrs.MAX_THREADS`, or the outputs would
            exceed :data:`absrbrs.MAX_CROSS_SECTION_VALUES` values (checked before anything is
            allocated).
        OutsideTableError
````

In `python/absrbrs/engine.py`, replace

````python
        t, p, x = _conditions(temperature, pressure, vmr)
        names = _derivative_names(derivatives)
        threads = _threads(num_threads)
        # Before anything is copied at the broadcast shape; max(..., 1) also bounds an empty
        # grid with very many conditions.
        total = math.prod(t.shape) * max(nu.size, 1) * (1 + len(names))
        if total > MAX_CROSS_SECTION_VALUES:
````

with

````python
        t, p, x = _conditions(temperature, pressure, vmr)
        names = _derivative_names(derivatives)
        params = _line_params(line_derivatives)
        threads = _threads(num_threads)
        # Before anything is copied at the broadcast shape; max(..., 1) also bounds an empty
        # grid with very many conditions. The line block is counted by the extension, once
        # its size is known.
        total = math.prod(t.shape) * max(nu.size, 1) * (1 + len(names))
        if total > MAX_CROSS_SECTION_VALUES:
````

In `python/absrbrs/engine.py`, replace

````python
                f"MAX_CROSS_SECTION_VALUES = {MAX_CROSS_SECTION_VALUES}"
            )
        bad = np.flatnonzero(~np.isfinite(nu))
        if bad.size:
            i = int(bad[0])
            raise invalid_input(f"the wavenumber grid is not finite: {nu[i]} at index {i}")
        t, p, x = np.array(t), np.array(p), np.array(x)
        order = None if np.all(nu[1:] > nu[:-1]) else np.argsort(nu, kind="stable")
        grid = nu if order is None else np.ascontiguousarray(nu[order])
        if order is not None and np.any(grid[1:] == grid[:-1]):
            raise invalid_input("the wavenumber grid has duplicate values")
        values, jac = self._inner.cross_section(
            grid, t.ravel(), p.ravel(), x.ravel(), names, threads
        )
        shape = (*t.shape, nu.size)
````

with

````python
                f"MAX_CROSS_SECTION_VALUES = {MAX_CROSS_SECTION_VALUES}"
            )
        grid, order = _sorted_grid(nu)
        n_lines = self._inner.list_len()
        specs = [param._spec(n_lines) for param in params]
        t, p, x = np.array(t), np.array(p), np.array(x)
        values, jac, line_values, indices, indptr = self._inner.cross_section(
            grid, t.ravel(), p.ravel(), x.ravel(), names, specs, threads
        )
        shape = (*t.shape, nu.size)
````

In `python/absrbrs/engine.py`, replace

````python
        jac = jac.reshape((len(names), *shape))
        derivative = {name: caller_order(jac[k]) for k, name in enumerate(names)}
        return CrossSection(
            values,
````

with

````python
        jac = jac.reshape((len(names), *shape))
        derivative = {name: caller_order(jac[k]) for k, name in enumerate(names)}
        line_jacobian = None
        if params:
            index = indices.astype(np.intp)
            line_jacobian = LineJacobian(
                tuple(param.name for param in params),
                read_only(line_values.reshape((*t.shape, index.size))),
                read_only(index if order is None else order[index]),
                read_only(indptr.astype(np.intp)),
                nu.size,
            )
        return CrossSection(
            values,
````

In `python/absrbrs/engine.py`, replace

````python
            read_only(p),
            read_only(x),
        )

````

with

````python
            read_only(p),
            read_only(x),
            line_jacobian,
        )

    def vjp(
        self,
        grad: ArrayLike,
        *,
        wavenumber: ArrayLike,
        temperature: ArrayLike,
        pressure: ArrayLike,
        vmr: ArrayLike,
        num_threads: int = 1,
    ) -> LineGradient:
        """The gradient of a scalar L with respect to every line field and the state.

        Given ``grad`` = dL/d(sigma) at the cross sections of :meth:`cross_section` for the
        same grid and conditions, the vector-Jacobian product: for a line parameter with
        weights w, ``sum(w * gradient.field(f)[l])`` equals
        ``sum(grad * cross_section.d(parameter))``, and ``gradient.temperature`` equals
        ``sum(grad * cross_section.d("temperature"), axis=-1)`` (likewise ``pressure`` and
        ``vmr``). It costs about one state Jacobian, whatever the number of lines.

        Parameters
        ----------
        grad : array_like
            dL/d(sigma), per m^2/molecule, shaped ``condition_shape + (n_grid,)`` with the grid
            in the caller's order; finite.
        wavenumber, temperature, pressure, vmr, num_threads
            As for :meth:`cross_section`.

        Returns
        -------
        LineGradient

        Raises
        ------
        TypeError
            If an argument has the wrong type.
        InvalidInputError
            If ``grad`` has the wrong shape or a value that is not finite, or as for
            :meth:`cross_section`.
        OutsideTableError
            If a temperature is outside an isotopologue's partition-function table.
        """
        nu = reals("wavenumber", "wavenumber", wavenumber)
        t, p, x = _conditions(temperature, pressure, vmr)
        threads = _threads(num_threads)
        g = np.asarray(numeric("grad", grad, "iuf", "real numbers"), dtype=np.float64)
        shape = (*t.shape, nu.size)
        if g.shape != shape:
            raise invalid_input(
                f"grad has shape {g.shape}, but the cross sections have shape {shape}"
            )
        grid, order = _sorted_grid(nu)
        if order is not None:
            g = g[..., order]
        t, p, x = np.array(t), np.array(p), np.array(x)
        fields, state = self._inner.vjp(
            np.ascontiguousarray(g.reshape(-1)), grid, t.ravel(), p.ravel(), x.ravel(), threads
        )
        state = state.reshape((*t.shape, 3))
        return LineGradient(
            {name: read_only(f) for name, f in zip(FIELDS, fields, strict=True)},
            read_only(state[..., 0].copy()),
            read_only(state[..., 1].copy()),
            read_only(state[..., 2].copy()),
        )

````

In `python/absrbrs/engine.py`, replace

````python
    cull_below: float | None = None,
    derivatives: str | Sequence[str] = (),
    partition: PartitionTables | None = None,
    num_threads: int = 1,
) -> CrossSection:
    """Cross sections of ``lines``, and optionally their state derivatives.

    A thin wrapper: ``LineByLine(lines, tier=..., cutoff=..., cull_below=...,
````

with

````python
    cull_below: float | None = None,
    derivatives: str | Sequence[str] = (),
    line_derivatives: Sequence[LineParam] = (),
    partition: PartitionTables | None = None,
    num_threads: int = 1,
) -> CrossSection:
    """Cross sections of ``lines``, and optionally their derivatives.

    A thin wrapper: ``LineByLine(lines, tier=..., cutoff=..., cull_below=...,
````

In `python/absrbrs/engine.py`, replace

````python
        vmr=vmr,
        derivatives=derivatives,
        num_threads=num_threads,
    )
````

with

````python
        vmr=vmr,
        derivatives=derivatives,
        line_derivatives=line_derivatives,
        num_threads=num_threads,
    )
````

In `python/absrbrs/__init__.py`, replace

````python
from importlib.metadata import version as _version

from absrbrs import _absrbrs, partition, special
from absrbrs.engine import (
    MAX_CROSS_SECTION_VALUES,
````

with

````python
from importlib.metadata import version as _version

from absrbrs import _absrbrs, line_derivatives, partition, special
from absrbrs.engine import (
    MAX_CROSS_SECTION_VALUES,
````

In `python/absrbrs/__init__.py`, replace

````python
    ParseError,
)
from absrbrs.lines import LineList

````

with

````python
    ParseError,
)
from absrbrs.line_derivatives import (
    LineGradient,
    LineJacobian,
    LineParam,
    line_combination,
    line_offset,
    line_param,
    line_scale,
)
from absrbrs.lines import LineList

````

In `python/absrbrs/__init__.py`, replace

````python
    "InvalidInputError",
    "LineByLine",
    "LineList",
    "MissingPartitionFunctionError",
    "OutsideTableError",
    "ParseError",
    "__version__",
    "cross_section",
    "partition",
    "special",
````

with

````python
    "InvalidInputError",
    "LineByLine",
    "LineGradient",
    "LineJacobian",
    "LineList",
    "LineParam",
    "MissingPartitionFunctionError",
    "OutsideTableError",
    "ParseError",
    "__version__",
    "cross_section",
    "line_combination",
    "line_derivatives",
    "line_offset",
    "line_param",
    "line_scale",
    "partition",
    "special",
````

In `python/absrbrs/_absrbrs/__init__.pyi`, replace

````python
    ) -> LineByLine: ...
    def __len__(self) -> int: ...
    def cross_section(
        self,
````

with

````python
    ) -> LineByLine: ...
    def __len__(self) -> int: ...
    def list_len(self) -> int: ...
    def cross_section(
        self,
````

In `python/absrbrs/_absrbrs/__init__.pyi`, replace

````python
        vmr: NDArray[np.float64],
        derivatives: list[str],
        num_threads: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
````

with

````python
        vmr: NDArray[np.float64],
        derivatives: list[str],
        line_derivatives: list[tuple[str, list[str], NDArray[np.uint64], NDArray[np.float64]]],
        num_threads: int,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.uint64],
        NDArray[np.uint64],
    ]: ...
    def vjp(
        self,
        grad: NDArray[np.float64],
        wavenumber: NDArray[np.float64],
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
        num_threads: int,
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]: ...
````

In `docs/api.md`, replace

````markdown
The package also re-exports {func}`absrbrs.cross_section`, {class}`absrbrs.LineByLine`,
{class}`absrbrs.CrossSection`, {data}`absrbrs.MAX_CROSS_SECTION_VALUES`,
{data}`absrbrs.MAX_THREADS`, {class}`absrbrs.LineList` and the exceptions of
{mod}`absrbrs.errors`, and provides {mod}`absrbrs.partition` and {mod}`absrbrs.special`.

## Cross sections
````

with

````markdown
The package also re-exports {func}`absrbrs.cross_section`, {class}`absrbrs.LineByLine`,
{class}`absrbrs.CrossSection`, {data}`absrbrs.MAX_CROSS_SECTION_VALUES`,
{data}`absrbrs.MAX_THREADS`, {class}`absrbrs.LineList`, the line-parameter constructors and
classes of {mod}`absrbrs.line_derivatives` and the exceptions of {mod}`absrbrs.errors`, and
provides {mod}`absrbrs.partition` and {mod}`absrbrs.special`.

## Cross sections
````

In `docs/api.md`, replace

````markdown

.. autoclass:: absrbrs.LineByLine
   :members: cross_section

.. autoclass:: absrbrs.CrossSection
   :members: values, wavenumber, temperature, pressure, vmr, derivatives, d, to_xarray

.. py:data:: MAX_CROSS_SECTION_VALUES
````

with

````markdown

.. autoclass:: absrbrs.LineByLine
   :members: cross_section, vjp

.. autoclass:: absrbrs.CrossSection
   :members: values, wavenumber, temperature, pressure, vmr, derivatives, line_jacobian, d,
      to_xarray

.. py:data:: MAX_CROSS_SECTION_VALUES
````

In `docs/api.md`, replace

````markdown
```

## `absrbrs.LineList`

````

with

````markdown
```

## Line-parameter derivatives and the adjoint

```{eval-rst}
.. automodule:: absrbrs.line_derivatives
   :no-members:

.. autofunction:: absrbrs.line_param

.. autofunction:: absrbrs.line_scale

.. autofunction:: absrbrs.line_offset

.. autofunction:: absrbrs.line_combination

.. autoclass:: absrbrs.LineParam
   :members: name

.. autoclass:: absrbrs.LineJacobian
   :members: names, values, indices, indptr, shape, d, toarray, to_scipy

.. autoclass:: absrbrs.LineGradient
   :members: field, nu, s_ref, e_lower, gamma_air, gamma_self, n_air, n_self, delta_air,
      deltap_air, delta_self, temperature, pressure, vmr
```

`LineJacobian.to_scipy` needs the optional `scipy` extra (`pip install 'absrbrs[scipy]'`).

## `absrbrs.LineList`

````

- [ ] **Step 6: The extra, the locks and CI**

In `pyproject.toml`, replace

````toml
[project.optional-dependencies]
xarray = ["xarray>=2024.7"]
test = ["pytest>=8", "packaging>=24"]
docs = [
````

with

````toml
[project.optional-dependencies]
xarray = ["xarray>=2024.7"]
scipy = ["scipy>=1.11"]
test = ["pytest>=8", "packaging>=24"]
docs = [
````

In `pyproject.toml`, replace

````toml
    "pre-commit>=4",
    "xarray>=2024.7",
]

````

with

````toml
    "pre-commit>=4",
    "xarray>=2024.7",
    "scipy>=1.11",
]

````

In `.github/workflows/ci.yml`, replace

````yaml
      - name: Test it with Python 3.11
        run: |
          python -m pip install --only-binary :all: "$(ls dist/*.whl)[test,xarray]" \
            ${NUMPY:+"numpy==$NUMPY"}
          python -m pytest -q
````

with

````yaml
      - name: Test it with Python 3.11
        run: |
          python -m pip install --only-binary :all: "$(ls dist/*.whl)[test,xarray,scipy]" \
            ${NUMPY:+"numpy==$NUMPY"}
          python -m pytest -q
````

In `.github/workflows/ci.yml`, replace

````yaml
        if: ${{ !matrix.numpy }}
        run: |
          python -m pip install --only-binary :all: "$(ls dist/*.whl)[test,xarray]"
          python -m pytest -q

````

with

````yaml
        if: ${{ !matrix.numpy }}
        run: |
          python -m pip install --only-binary :all: "$(ls dist/*.whl)[test,xarray,scipy]"
          python -m pytest -q

````

Run:
```bash
uv lock
uv lock --directory validation
git diff --stat uv.lock validation/uv.lock
```
Expected: `uv lock` reports `Added scipy v1.17.1, v1.18.1` (newer patch releases are fine if the audit covers them), and `uv.lock` changes only by scipy (two packages, the absrbrs metadata and the dev group); `validation/uv.lock` changes by 3 lines (the `scipy` extra in absrbrs's metadata and the dev group).

- [ ] **Step 7: Run the tests**

Run:
```bash
uv run pytest -q tests/test_line_derivatives.py
uv run pytest -q
uv run python -m mypy.stubtest absrbrs._absrbrs
uv run mypy python/absrbrs
```
Expected: 18 passed; the whole suite passes (110 tests); stubtest and mypy report no issues. In planning, the finite differences in these tests agreed to 1.5e-11 (the `n_air` scale, with its ties) and at worst 4.8e-8 (δ′_air of line 0) of the derivatives' largest value, against bounds of 1e-7 and 1e-6.

- [ ] **Step 8: Run every check**

Run:
```bash
cargo fmt --all
uv run ruff format . && uv run ruff check .
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
uv run --extra docs sphinx-build -E -W --keep-going -b html docs docs/_build/html
uv lock --check --directory validation
uvx --from actionlint-py==1.7.12.25 actionlint
```
Expected: all pass.

- [ ] **Step 9: Commit**

```bash
git add python/absrbrs/line_derivatives.py tests/test_line_derivatives.py absrbrs-py/src/engine.rs absrbrs-py/src/lines.rs \
    python/absrbrs/engine.py python/absrbrs/__init__.py python/absrbrs/_absrbrs/__init__.pyi docs/api.md \
    pyproject.toml uv.lock validation/uv.lock .github/workflows/ci.yml
git commit -m "feat(python): line_param/line_scale/line_offset/line_combination, LineJacobian, LineByLine.vjp

line_derivatives= on cross_section and LineByLine.cross_section; CrossSection
.line_jacobian (window-sparse, in the caller's grid order, with toarray() and
to_scipy()); LineByLine.vjp returns a LineGradient. The size limit counts the
line block; the GIL is released.

Dependency audit (usask-foundation:dependency-audit): scipy, optional extra
'scipy' (scipy>=1.11), locked 1.17.1 (Python 3.11) and 1.18.1 (3.12+);
BSD-3-Clause, wheels bundle OpenBLAS (BSD-3-Clause) and libgfortran (GPL-3.0
with the GCC Runtime Library Exception); no transitive package beyond numpy;
osv.dev: no advisories; imported lazily by LineJacobian.to_scipy only.

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 9: Documentation and close-out

**Files:**
- Modify: `docs/theory/cross-sections.md`, `docs/theory/line-state.md`, `docs/index.md`, `docs/plans/phase-1c-ii-followups.md`, `CHANGELOG.md`, `README.md`

**Interfaces:**
- Consumes: the test outputs of Tasks 3–8 and the measurements of Task 7.
- Produces: documentation only.

The theory page states what the engine computes, as implemented. Check every number in it, and in the follow-ups, against your own test output (Tasks 4, 5 and 8) and benchmarks (Task 7), and change any that differ.

- [ ] **Step 1: The theory pages**

In `docs/theory/cross-sections.md`, replace

````markdown

The engine sums the profiles of the lines of a line list on a wavenumber grid, for a set of
atmospheric conditions, and differentiates the sum with respect to the state. This page records
what it computes and how (`absrbrs/src/engine/` and `absrbrs/src/profile/`); the line-state
quantities come from {doc}`line-state` and the kernel from {doc}`faddeeva`.

## The sum
````

with

````markdown

The engine sums the profiles of the lines of a line list on a wavenumber grid, for a set of
atmospheric conditions, and differentiates the sum with respect to the state and to the line
parameters, forward and by the adjoint. This page records what it computes and how
(`absrbrs/src/engine/` and `absrbrs/src/profile/`); the line-state quantities come from
{doc}`line-state` and the kernel from {doc}`faddeeva`.

## The sum
````

In `docs/theory/cross-sections.md`, replace

````markdown
bitwise.

## Work decomposition and determinism

````

with

````markdown
bitwise.

## Line-parameter derivatives

A line parameter θ is a sparse linear combination of per-line fields,

∂σ/∂θ = Σ₍ₗ,f₎ w₍ₗ,f₎ ∂σ/∂p₍ₗ,f₎,

with the lines named by their index in the line list the calculator was built from (lines
removed by culling contribute zero). The constructors give one field of one line (w = 1), a
factor s on one field of a set of lines at s = 1 (w = the fields' values: the change per unit
relative change), an offset on one field of a set of lines (w = 1), or explicit weights. Each
line of θ adds a·K + (b + c·x)·K_x + d·K_y with the coefficients of the state derivatives,
computed from Σ_f w ∂q/∂f over the line's entries (the closed forms of {doc}`line-state`), so
a parameter costs one term per line and point, whatever its number of fields. The optional
fields follow the line state's rule: with n_self absent, ∂/∂n_air includes the self term and
∂/∂n_self is the partial at n_self = n_air (likewise δ_self and δ_air); a scale on an absent
field takes its default as the weight.

**Window-sparse storage.** The windows sit on the unshifted ν₀ and do not depend on the
condition, so a parameter is non-zero only on the merged union of its lines' windows on the
grid, the same at every condition: its segments. `LineByLine::line_jacobian_layout` computes
them before the call. The block is row-major [condition][parameter][value], each parameter's
values contiguous over its segments: per condition, the compressed-sparse-column form of the
n_grid × n_params matrix. One S_ref parameter per line of the O₂ benchmark list (10³ lines,
W = 25 cm⁻¹ on a 220 cm⁻¹ band, 10⁵ points) stores about 2.1 × 10⁷ values per condition,
against 10⁸ dense.

**ν₀ and the window.** Moving ν₀ moves the line's window, so σ jumps where a grid point crosses
a window edge. The ν₀ derivative is that of the profile inside the window and ignores those
jumps, the usual convention for truncated profiles; finite differences agree with it for steps
that move no grid point across an edge. The intensity cull uses the catalogue S_ref and is
fixed for a call, so the S_ref derivative has no cull term.

**One call.** `cross_section_jacobian` computes σ, the state derivatives and the line block in
one pass: each point's kernel triplet feeds all three. The (condition, tile) tasks below get the
contiguous part of each parameter's values that falls in their tile. The values and the state
block equal those of `cross_section_state_jacobian` bitwise, and the line block equals a naive
dense sum over the lines in sorted order bitwise.

## The adjoint

For a scalar L with g = ∂L/∂σ at every (condition, grid point), `cross_section_vjp` gives the
gradient with respect to every field of every line and to the state at every condition. For
each (condition, line) it sums over the line's window

G₀ = Σ g K, G₁ = Σ g K_x, G₂ = Σ g x K_x, G₃ = Σ g K_y,

and then, for every θ (each field, T, p and VMR),

∂L/∂θ = a_θ G₀ + b_θ G₁ + c_θ G₂ + d_θ G₃,

which is ∂L/∂q · ∂q/∂θ with ∂L/∂q = (G₀, −A G₁/σ_D, −A G₂/σ_D, A G₃) for q = (A, ν₀′, σ_D, y).
The field gradients are summed over the conditions; the state gradients are per condition. The
cost is that of one kernel triplet per (condition, line, point), like the state Jacobian,
whatever the number of lines differentiated.

**Work decomposition and determinism.** The tasks are (condition, chunk of 16 lines) pairs; each
sums every line's whole window in one piece, in grid order. The conditions run in batches (at
most 64 conditions and 32 MiB of per-(condition, line) contributions), and after each batch the
contributions are added one term at a time, in condition order into each line's field
gradients and in line order into each condition's state gradients. The gradient is therefore
bitwise identical for any thread count and any batch size, and does not depend on where the
tiles fall: summing per tile and combining the partial sums in tile order, as first designed,
would make it depend on the tiles.

## Work decomposition and determinism

````

Append to `docs/theory/cross-sections.md`:

````markdown
The line-parameter derivatives are checked the same way. Against Arb
(`reference/data/cross_section_lines.jsonl`: every field of the six lines on a 153-point grid at
three of the conditions, p = 0, 150 K at 1 atm and 260 K at 300 Pa), relative to the term
scale of each line and field:

| Tier | Line-field derivatives (of the term scale) | Target |
|---|---|---|
| Accurate | 9.2 × 10⁻¹³ (γ_air of line 0, 260 K, 300 Pa; a margin of about 1.1×, as for the state derivatives) | 10⁻¹² |
| Fast | 4.8 × 10⁻⁷ (E″ of line 2, 150 K, 1 atm) | 10⁻⁵ |

Richardson differences of every field of every line agree to 3.7 × 10⁻⁹ (target 10⁻⁸), each
line perturbed alone so that the rounding of the stronger lines does not swamp its
differences. The adjoint agrees with the forward derivatives in dot products,
⟨g, J v⟩ = ⟨Jᵀ g, v⟩, to 1.4 × 10⁻¹⁵ of Σ |g| times the term scale, for every state direction
and line parameter (target 10⁻¹²).
````

In `docs/theory/line-state.md`, replace

````markdown
| δ_self | 0 | p_self | 0 | 0 |

∂A/∂S_ref is computed from f directly rather than as A/S_ref, so it is right for S_ref = 0.

## Validation
````

with

````markdown
| δ_self | 0 | p_self | 0 | 0 |

∂A/∂S_ref is computed from f directly rather than as A/S_ref, so it is right for S_ref = 0; f
is the intensity factor computed for A itself (`line_shape_and_intensity`), not a second
evaluation.

## Validation
````

- [ ] **Step 2: Follow-ups, changelog, README and the docs' front page**

The follow-ups get the design §9 spec changes, the decisions of this plan and the measurements, before "Benchmarks", and the hand-offs to phase 1d after it:

In `docs/plans/phase-1c-ii-followups.md`, replace

````markdown
Phase 1c-ii (line-parameter derivatives and the adjoint) follows
`docs/specs/2026-10-15-phase-1c-ii-derivatives-design.md`. This file records what was decided
and measured while implementing it.

## Benchmarks (`cargo bench -p absrbrs --bench engine`)
````

with

````markdown
Phase 1c-ii (line-parameter derivatives and the adjoint) follows
`docs/specs/2026-10-15-phase-1c-ii-derivatives-design.md`. This file records what was decided
and measured while implementing it: the spec changes of the design's §9, the decisions (four of
them resolve points the design left open or in conflict, and need the maintainer's
confirmation), the accuracy and benchmark measurements, and what moves to phase 1d. The theory
is on `docs/theory/cross-sections.md`.

## Spec changes (design §9)

These amend `docs/specs/2026-10-14-absrbrs-design.md`:

- **§7.2.** The line-parameter block of the Jacobian is window-sparse: each parameter is stored
  on the merged union of its lines' windows on the grid (its segments), row-major
  `[condition][parameter][value]` (per condition, the compressed-sparse-column form of the
  n_grid × n_params matrix). States and line parameters share one forward call.
- **§7.1, API names.** `LineByLine::cross_section_jacobian(grid, conditions, derivatives, out,
  state_jac, line_jac, pool)` with `Derivatives { states, lines }` (`#[non_exhaustive]`, built
  with `Derivatives::new`); `LineByLine::line_jacobian_layout(grid, params) ->
  LineJacobianLayout` sizes and reads `line_jac`; `LineByLine::cross_section_vjp(grid,
  conditions, grad, pool) -> LineGradient`; `LineByLine::list_len()`. `LineParam::{single,
  scale, offset, combination}`. `cross_section_state_jacobian` stays as the state-only path.
- **§6.4.** The ν₀ derivative excludes the jumps where a grid point crosses a window edge (the
  windows are fixed on the unshifted ν₀).
- **§7.3, the adjoint's sums (decision 1 below).** Each line's window is summed in one piece,
  in grid order, in (condition, chunk of lines) tasks; there are no per-tile partial sums.

## Decisions

1. **The adjoint sums each window in one piece** (to confirm). The design (§4) combined
   per-tile partial sums in tile order, and also asked (§6) for the adjoint to be bitwise
   identical "for different tile placements", as the forward is for grids that cut the tiles
   differently. Per-tile partial sums restart at every tile boundary, so the two conflict.
   Summing each window in one piece keeps §4's aims (determinism for any thread count, sums in
   condition order, bounded memory) and meets §6: `line_blocks_and_the_adjoint_do_not_depend_on_where_the_tiles_fall`
   checks it bitwise. The line state is computed once per (condition, line) here, not once per
   tile.
2. **Batches of conditions** (to confirm; design §4, "a constant size"). A batch has at most
   64 conditions and at most 32 MiB of per-(condition, line) contributions (13 values each), so
   its size depends on the number of lines and never on the thread count. The contributions are
   added one term at a time, in condition order into each line's field gradients and in line
   order into each condition's state gradients, so the batch size changes no bit of the result
   (`the_adjoint_over_many_conditions_equals_one_call_per_condition`).
3. **The Arb reference of the line fields** (to confirm). The design asked the cross-section
   generator to gain ∂σ/∂(each field of each line). With all 60 (line, field) pairs on the
   631-point grid at 8 conditions the file would be about 80 MB; the second generator
   `cross_section_lines` (in the same module) covers every field of every line on a 153-point
   grid (the uniform part every 0.1 cm⁻¹, the cluster around line 0's centre, the three points
   just inside |z| = 6 where the Accurate tier's derivative errors are largest, and the point
   beyond every window) at 3 conditions (p = 0 at 296 K; 150 K, 1 atm, VMR 0.2; 260 K, 300 Pa,
   VMR 0.1): 2.9 MB. The components of q a field does not enter are exact zeros (a difference
   of equal Arb balls is only bounded by their radii, which broke the 100-bit tightness of the
   scale of ∂σ/∂S_ref in the far Gaussian tail).
4. **The Python size limit** (to confirm) counts the line block as Σ nnz × max(1, n_cond), so
   that its index array is bounded when there is no condition; `LineJacobian.toarray()` checks
   its dense size against the same `MAX_CROSS_SECTION_VALUES`.
5. **One implementation per formula.** Each value-only/full pair of the Fast tier is one
   function generic over `const DERIVATIVE: bool`, and the value-only K equals the full kernel's
   by construction (kernel and engine fingerprints unchanged). The region loops stay two,
   `values_in_region` and `triplets_in_region`: one loop shared by both, generic over the
   derivative, made the O₂ values path 19% slower (2.21 s → 2.63 s, load average about 4).
6. **The intensity factor.** `line_shape_and_intensity` returns q and the f = S(T)/S_ref of A;
   `line_shape_line_jacobian` takes ∂A/∂S_ref from it (bitwise the same values as before).
7. **Validation of line parameters** happens against a calculator (`line_jacobian_layout`
   and the calls), not in the constructors, which cannot know the list length: line indices in
   range, finite weights, each (line, field) at most once, at least one entry. Python rejects
   negative indices and masks of the wrong length itself.
8. **Finite differences of a line field** perturb that line alone (`LineList::select` of its
   ν₀, then `with_column`): on the whole list the rounding of a stronger neighbour's peak
   swamped the differences of a weak line's wing (2.3 × 10⁻⁶ for δ′_air of line 2 next to line
   1's peak).
9. **Python.** `absrbrs.line_derivatives` holds the constructors, `LineParam`, `LineJacobian`
   and `LineGradient` (re-exported at the top level). Names are unique and not a state
   direction. `LineJacobian.indices` maps every stored value to the caller's grid order, so
   unsorted grids need no copy of the block; `vjp` permutes `grad` into the sorted order (one
   copy). `to_scipy` returns a `scipy.sparse.csr_array`; `to_xarray` keeps the state
   derivatives only.
10. **The `scipy` extra** (usask-foundation:dependency-audit, Task 8): scipy, optional,
    `scipy>=1.11`, locked 1.17.1 (Python 3.11) and 1.18.1 (3.12 and later); BSD-3-Clause, the
    wheels bundle OpenBLAS (BSD-3-Clause) and libgfortran (GPL-3.0 with the GCC Runtime Library
    Exception); its only dependency, numpy, was already locked; osv.dev lists no advisory for
    either version; imported lazily by `LineJacobian.to_scipy` only. CI tests the wheels with
    `[test,xarray,scipy]`; the oldest-numpy job resolves a scipy that accepts numpy 1.26
    (1.17.x needs ≥ 1.26.4): recheck osv.dev for it if that job is kept past phase 1.

## Measured

`ABSRBRS_REQUIRE_REFERENCE_DATA=1 cargo test --workspace -- --nocapture`, 2026-10-15:

- **Line-field derivatives against Arb** (`absrbrs/tests/cross_section_reference.rs`): Accurate
  9.2 × 10⁻¹³ of the term scale (condition 7, 260 K and 300 Pa, ∂σ/∂γ_air of line 0,
  ν = 1000.006216, |z| → 6⁻; target 10⁻¹², a margin of about 1.1×, as for the state
  derivatives; a finer 10⁻⁷ cm⁻¹ sweep in review found 9.3 × 10⁻¹³), Fast 4.8 × 10⁻⁷ (condition 4, 150 K
  and 1 atm, ∂σ/∂E″ of line 2, ν = 999.7; target 10⁻⁵). The state results are unchanged:
  Accurate values 7.8 × 10⁻¹⁴ and derivatives 8.9 × 10⁻¹³ (the margin of about 1.1×), Fast
  3.9 × 10⁻⁷ and 4.2 × 10⁻⁷.
- **Finite differences** of every field of every line (Accurate, Richardson): 3.7 × 10⁻⁹
  (γ_self of line 4 at VMR 0.01; target 10⁻⁸). In Python (`tests/test_line_derivatives.py`,
  central differences through `with_column`): the `n_air` scale with its ties 1.5 × 10⁻¹¹, the
  single fields at worst 4.8 × 10⁻⁸ (δ′_air).
- **The adjoint against the forward derivatives** (dot products, design §6): 1.4 × 10⁻¹⁵ of
  Σ |g| × the term scale (target 10⁻¹²), for every state direction and line parameter, both
  tiers.
- **Bitwise checks.** The line block equals a naive dense sum bitwise and is zero outside its
  segments; the state block and the values equal `cross_section_state_jacobian` bitwise; the
  forward and the adjoint are bitwise identical at 1, 2 and 8 threads and for any tile
  placement.

## Benchmarks (`cargo bench -p absrbrs --bench engine`)
````

Append to `docs/plans/phase-1c-ii-followups.md`:

````markdown
## Later phases

### Phase 1d

- Everything listed for phase 1d in `docs/plans/phase-1c-i-followups.md` still stands, in
  particular the Accurate kernel's derivative for 3 < |z| < 6 (the identity
  w′ = −2zw + 2i/√π), which also limits the line-field derivatives' Accurate margin (about 1.1×, as for the state derivatives),
  and the derivative-cost goal against the value-only path, now also for the adjoint (3.45 ×
  the values on O₂) and the line block.
- Re-measure this phase's benchmarks on an idle machine (all of them ran under load).
- The line block with many parameters: each point adds one term per (line, parameter), and the
  kernel triplet dominates; the derivative-path work of phase 1d (laned far-wing kernels, a
  structure-of-arrays layout of the triplets) applies to it as to the state rows.
- `LineJacobian` in `to_xarray` (as a sparse variable, or dense on request), if users ask.
````

In `CHANGELOG.md`, replace

````markdown
- Brute-force Arb cross sections with state derivatives in `reference/`; criterion benchmarks
  of the spec §10.1 workload; a theory page on cross sections.

### Changed
````

with

````markdown
- Brute-force Arb cross sections with state derivatives in `reference/`; criterion benchmarks
  of the spec §10.1 workload; a theory page on cross sections.
- `absrbrs::LineParam` (one field of one line, a scale or an offset of a field over a set of
  lines, or explicit weights), `LineByLine::line_jacobian_layout` and `LineJacobianLayout` (the
  window-sparse layout of the line-parameter block), and `LineByLine::list_len`.
- `LineByLine::cross_section_jacobian` with `Derivatives`: the state and line-parameter
  derivatives in one pass, the line block stored on the merged windows of each parameter's
  lines.
- The adjoint: `LineByLine::cross_section_vjp` and `LineGradient`, the gradient of a scalar of
  the cross sections with respect to every line field and the state, bitwise identical for any
  thread count and tiling.
- `absrbrs.line_param`, `absrbrs.line_scale`, `absrbrs.line_offset`,
  `absrbrs.line_combination`, `line_derivatives=` on `cross_section`,
  `CrossSection.line_jacobian` (`absrbrs.LineJacobian`, with `toarray()` and `to_scipy()`),
  `LineByLine.vjp` and `absrbrs.LineGradient`; an optional `scipy` extra.
- Arb reference values of the line-field derivatives (`reference/data/cross_section_lines.jsonl`);
  benchmarks of the adjoint and of the line block.

### Changed
````

In `CHANGELOG.md`, replace

````markdown
  to `LineByLine::new` as is. A downstream impl of the trait for a reference or an `Arc` of
  its own type now conflicts with these blanket impls.
````

with

````markdown
  to `LineByLine::new` as is. A downstream impl of the trait for a reference or an `Arc` of
  its own type now conflicts with these blanket impls.
- `absrbrs.CrossSection.derivatives` lists the line parameters after the state directions, and
  `absrbrs.MAX_CROSS_SECTION_VALUES` counts the stored values of the line block.
````

In `README.md`, replace

````markdown

Every cross section comes with its Jacobian with respect to temperature, pressure and volume
mixing ratio, and is designed to come, on request, with its Jacobian with respect to the
spectroscopic line parameters (phase 1c-ii). The line-shape kernels have bounded, validated
accuracy. absrbrs will consolidate the absorption code of
[sasktran2](https://github.com/usask-arg/sasktran2), which will depend on it.

**Status:** pre-alpha. Phase 1c-i (cross sections and their temperature, pressure and VMR
derivatives, in Rust and Python) is complete; phase 1c-ii (line-parameter derivatives and the
adjoint) is next. See the
[design specification](https://github.com/usask-arg/absrbrs/blob/main/docs/specs/2026-10-14-absrbrs-design.md)
and [CONTRIBUTING.md](https://github.com/usask-arg/absrbrs/blob/main/CONTRIBUTING.md).
````

with

````markdown

Every cross section comes with its Jacobian with respect to temperature, pressure and volume
mixing ratio and, on request, with its Jacobian with respect to the spectroscopic line
parameters, or with the gradient of a scalar of the cross sections by the adjoint. The
line-shape kernels have bounded, validated accuracy. absrbrs will consolidate the absorption code of
[sasktran2](https://github.com/usask-arg/sasktran2), which will depend on it.

**Status:** pre-alpha. Phase 1c (cross sections and their state and line-parameter
derivatives, and the adjoint, in Rust and Python) is complete; phase 1d (validation against
HAPI and sasktran2, the performance targets and the 0.1.0 release) is next. See the
[design specification](https://github.com/usask-arg/absrbrs/blob/main/docs/specs/2026-10-14-absrbrs-design.md)
and [CONTRIBUTING.md](https://github.com/usask-arg/absrbrs/blob/main/CONTRIBUTING.md).
````

In `docs/index.md`, replace

````markdown

```{note}
absrbrs is in early development: phase 1c-i (cross sections and their temperature,
pressure and VMR derivatives, with `absrbrs.cross_section` and `absrbrs.LineByLine`) is
complete, and phase 1c-ii (line-parameter derivatives and the adjoint) is next. It is not
published on PyPI or crates.io; see {doc}`installation` to build it.
```

````

with

````markdown

```{note}
absrbrs is in early development: cross sections with their temperature, pressure and VMR
derivatives (phase 1c-i) and their line-parameter derivatives and adjoint (phase 1c-ii, with
`line_derivatives=` and `LineByLine.vjp`) are complete, and phase 1d (validation against HAPI
and sasktran2, the performance targets and the 0.1.0 release) is next. It is not published on
PyPI or crates.io; see {doc}`installation` to build it.
```

````

- [ ] **Step 3: Run every check**

Run the whole "Checks" block of `CONTRIBUTING.md` (both clippies, the MSRV check, the s390x check, `cargo package`, the reference suite and its regeneration, the validation suite, the strict docs build), plus:
```bash
ABSRBRS_REQUIRE_REFERENCE_DATA=1 cargo test --workspace
uv run --locked pre-commit run --all-files
git status --short reference/data
```
Expected: everything passes; the regeneration leaves `reference/data` unchanged.

- [ ] **Step 4: Commit**

```bash
git add docs/theory/cross-sections.md docs/theory/line-state.md docs/index.md docs/plans/phase-1c-ii-followups.md \
    CHANGELOG.md README.md
git commit -m "docs: line-parameter derivatives and the adjoint; phase 1c-ii follow-ups and spec changes

Theory sections on the line parameters, their window-sparse block and the
adjoint, with the measured accuracy; the design 9 spec changes, the decisions
of the plan (the adjoint's one-piece window sums, its batches, the reference's
grid) and the hand-offs to phase 1d in the follow-ups.

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

## Phase 1c-ii exit checklist (design §1–§9)

- [ ] One const-generic implementation per Faddeeva formula, bitwise unchanged (fingerprints), the value path's speed kept; `line_shape_line_jacobian` reuses the intensity factor: Task 1.
- [ ] `LineParam` (single, scale, offset, combination; list indices, culled lines zero, the tie rule, scale weights from the fields' values, validation) and `line_jacobian_layout` (merged windows as segments, `[condition][parameter][value]`, overflow checks): Task 2.
- [ ] `cross_section_jacobian` with `Derivatives`: one kernel triplet per point for σ, the state block (bitwise equal to `cross_section_state_jacobian`) and the window-sparse line block (bitwise equal to a dense naive sum, zero outside its segments); the ν₀ window convention; no cull term: Task 3.
- [ ] Arb reference of every field of every line (Accurate ≤ 1e-12, Fast ≤ 1e-5 of the |w′| term scale), Richardson differences of every field ≤ 1e-8: Task 4.
- [ ] `cross_section_vjp` and `LineGradient` (fields in list order summed over conditions in condition order, state per condition), dot products against the forward ≤ 1e-12 of the term scale, bounded memory: Task 5.
- [ ] Determinism of the forward and the adjoint at 1, 2 and 8 threads and for any tile placement; proptests without panics: Task 6.
- [ ] Benchmarks of the adjoint and the forward line block (10³ S_ref parameters, one γ_air scale), measured with `black_box`, the load recorded: Task 7.
- [ ] Python `line_param`/`line_scale`/`line_offset`/`line_combination`, `line_derivatives=`, `LineJacobian` (`toarray`, `to_scipy`), `LineByLine.vjp`, `LineGradient`; unsorted grids; the size limit; the `scipy` extra audited; stubs and API docs; the `with_column` finite-difference test of the tie rule: Task 8.
- [ ] No new `Error` variant; no new Rust crate; no HITRAN data committed: all tasks.
- [ ] Theory sections, the follow-ups with the design §9 spec changes and the decisions (to be confirmed by the maintainer: the adjoint's one-piece window sums, its batches, the reference's reduced grid, the size limit's max(1, n_cond)), CHANGELOG, README: Task 9.
