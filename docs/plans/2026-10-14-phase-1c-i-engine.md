# absrbrs Phase 1c-i (Profile Layer and Engine) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use usask-foundation:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn a line list into cross sections:
- `LineByLine`, which prepares a line list once (culling, masses, Q(296 K), per-line constants);
- cross-section values and the state-only Jacobian (∂σ/∂T, ∂σ/∂p, ∂σ/∂VMR) on a wavenumber grid, for many conditions;
- (condition, tile) tasks on the caller's rayon pool, bitwise deterministic for any thread count and tiling;
- the Python `absrbrs.cross_section`, `absrbrs.LineByLine` and `absrbrs.CrossSection`;
- criterion benchmarks of the spec §10.1 workload.

This is phase 1c-i of `docs/specs/2026-10-14-absrbrs-design.md`, as narrowed by the approved design `docs/specs/2026-10-14-phase-1c-i-engine-design.md` (authoritative where the two differ). Line-parameter derivatives and the adjoint are phase 1c-ii.

**Architecture:** Two new layers on top of `faddeeva` and `state`.
- **`absrbrs::engine`** (public): `Options`, `Condition`, `State`, `LineByLine` and the constant `TILE`.
  - `LineByLine::new` keeps the lines with S_ref ≥ `cull_below`, resolves each isotopologue's mass and ln Q(296 K), and stores per line its `LineParameters` and `LineConstants` (the per-line constants hoisted out of the line-state layer).
  - Each call validates its inputs, evaluates ln(Q(296)/Q(T)) and d ln Q/dT once per (condition, isotopologue), then splits the outputs into (condition, tile) tasks of `TILE` grid points. A task finds its lines by binary search over the sorted ν₀ (window [ν₀ − W, ν₀ + W) on the unshifted centre), computes their line state itself, and accumulates their profiles in sorted-ν₀ order into its own output slices.
- **`profile`** (crate-private): one line's contribution over its window, from q = (A, ν₀′, σ_D, y). x is formed as ((ν − ν₀) − shift)/σ_D, with the shift computed directly by the new `state::line_shift`, so x keeps its relative accuracy in the far wings. Values use the new value-only kernel `faddeeva::kernel_value`, which is bitwise equal to the full kernel's K; derivatives use the coefficient form a·K + (b + c·x)·K_x + d·K_y, monomorphized for 1, 2 and 3 directions.

**Tech Stack:**
- Rust (stable, edition 2024, MSRV 1.85) with num-complex, serde_json and thiserror; new: **rayon 1.12** (core).
- pyo3 and numpy 0.29; rayon in the binding too.
- python-flint 0.9.0 (Arb) for the new brute-force cross-section reference.
- criterion 0.7 (dev); proptest 1 (dev).
- xarray (the existing optional extra; audited in Task 8) for `CrossSection.to_xarray`.

## Global Constraints

These come from the spec, the phase 1c-i design, `docs/plans/phase-0-followups.md`, `docs/plans/phase-1a-followups.md` and `docs/plans/phase-1b-followups.md`. Every task implicitly includes them.

- **Core API rules:**
  - no pyo3 or ndarray in the core public API; outputs are caller-supplied, row-major `&mut [f64]` with checked lengths, overwritten (not accumulated);
  - threading only through `Option<&rayon::ThreadPool>` (`None` runs serially); no global pool in the core;
  - `#![forbid(unsafe_code)]` and `#![warn(missing_docs)]`;
  - no panics on finite input (invalid input is an `Err`; extreme valid input may give ∞ or NaN, never a panic);
  - one `#[non_exhaustive]` `Error` enum. **This phase adds no variant.** If one becomes necessary, it needs mappings in `absrbrs-py/src/errors.rs` (`to_pyerr`), `python/absrbrs/errors.py` and the `_testing.raise_core_error` hook, with a test in `tests/test_errors.py`.
- **Determinism:** values and Jacobians are bitwise identical for any thread count and for any position of the grid relative to the tiles: each grid point sums its lines in sorted-ν₀ order, and each task computes the line state it needs itself.
- **Units in the core API:**
  - wavenumber cm⁻¹, temperature K, pressure Pa, VMR dimensionless;
  - cross sections m²/molecule; ∂σ/∂T in m²/(molecule K), ∂σ/∂p in m²/(molecule Pa), ∂σ/∂VMR in m²/molecule;
  - line parameters in HITRAN units; T_ref = 296 K, 1 atm = 101 325 Pa; masses in g/mol.
- **Physical constants** are the exact SI values already in `absrbrs/src/state/mod.rs` (c = 299 792 458 m/s, k_B = 1.380649 × 10⁻²³ J/K, N_A = 6.02214076 × 10²³ mol⁻¹, c₂ = hc/k_B = 1.4387768775039338 cm K). Do not introduce other values.
- **Window:** a line contributes to ν with ν₀ − W ≤ ν < ν₀ + W in f64 arithmetic exactly as written (ν₀ the unshifted centre, W = `Options::cutoff`, default 25 cm⁻¹). No pressure-shift margin. Culling (`cull_below`) is a per-`LineByLine` minimum S_ref, not a per-condition decision.
- **Tolerances** are never loosened without a written justification in the test (CONTRIBUTING.md).
- **Licences** (`THIRD_PARTY.md`): HITRAN line data is **blocked**: never commit, ship or upload HITRAN records, including in CI artifacts, benchmark inputs and test fixtures. Tests and benchmarks use synthetic line lists generated in code.
- **Dependencies:** every new one needs the usask-foundation:dependency-audit skill, with the record in the commit body and the crate added to the wheel-notice follow-up (`docs/plans/phase-1a-followups.md`, "Before the first release"). This phase adds rayon (core in Task 2, binding in Task 8) and audits the `xarray` extra (Task 8).
- **Copying from scatrs:** only with `git -C ~/dev/scat-rs show 4793160:<path>`; never touch its working tree. (Nothing in this plan needs it.)
- **Formatting:** run `cargo fmt --all` and `uv run --locked ruff format .` before checks.
- **Clippy on current stable:** lint with both `cargo clippy --workspace --all-targets -- -D warnings` and `cargo +1.99.0 clippy --workspace --all-targets -- -D warnings`. CI uses the latest stable; the local default (1.86) is older. `rust-version = "1.85"`, so no let-chains (`if let … && …`).
- **Toolchains:** never run `rustup update`; use the installed `1.85.0` and `1.99.0` toolchains.
- **Network:** never put the user's email address in a request (dependency lookups such as osv.dev take package names only).
- **Commits:** stage files explicitly (no `git commit -a`, no `git add .`). Each commit message ends with `Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>`. Do not push.
- **Benchmarks:** run them on an otherwise idle machine; record the machine, OS, date and command with every number.


## File Map

```
absrbrs/src/engine/mod.rs        Options, Condition, State, LineByLine, validation, the public calls   Tasks 1, 2, 4
absrbrs/src/engine/tile.rs       TILE, Call, Task, split, line selection, the values and Jacobian tasks Tasks 2, 4
absrbrs/src/profile/mod.rs       LineProfile, add_values, Coefficients, add_values_and_derivatives,
                                 region ranges                                                          Tasks 2, 4, 6, 7
absrbrs/src/state/{mod,jacobian}.rs   StateCondition, LineConstants, line_shift                         Tasks 1, 2, 4
absrbrs/src/partition/{mod,tips2021,tabulated}.rs   temperature_range, blanket impls                     Task 1
absrbrs/src/faddeeva/{mod,cf}.rs, fast/{mod,taylor,weideman}.rs, accurate/mod.rs
                                 kernel_value and the value-only forms; region loops; Weideman split    Tasks 6, 7
absrbrs/tests/engine.rs, engine_properties.rs, cross_section_reference.rs, faddeeva_accuracy.rs         Tasks 1–7
absrbrs/benches/engine.rs, faddeeva.rs                                                                  Task 6
reference/absrbrs_reference/generators/cross_section.py, reference/data/cross_section.jsonl,
reference/tests/test_cross_section.py                                                                   Task 3
absrbrs-py/src/engine.rs, python/absrbrs/engine.py, stubs, tests/test_cross_section.py, docs/api.md     Task 8
docs/theory/cross-sections.md, docs/plans/phase-1c-i-followups.md, CHANGELOG.md, README.md               Tasks 6, 7, 9
```

Work on branch `phase-1c-engine`, which already exists and is checked out. Tasks run in order:
each builds on the previous one's code, and every task ends green (tests, both clippies,
formatting) at its commit.

Edits are given as "replace this text with that text": the text to replace occurs exactly once
in the file at that point of the plan. New files are given in full.

---

### Task 1: Engine types, `Options` and `LineByLine::new`

**Files:**
- Create: `absrbrs/src/engine/mod.rs`, `absrbrs/tests/engine.rs`
- Modify: `absrbrs/src/lib.rs`, `absrbrs/src/state/mod.rs`, `absrbrs/src/state/jacobian.rs`, `absrbrs/src/partition/mod.rs`, `absrbrs/src/partition/tips2021.rs`, `absrbrs/src/partition/tabulated.rs`
- Test: `absrbrs/tests/engine.rs`; the existing dual-number and Arb tests in `absrbrs/src/state/mod.rs` must keep passing

**Interfaces:**
- Consumes: `crate::lines::{LineList, isotopologue}`, `crate::partition::PartitionFunction`, `crate::state::{LineParameters, T_REF, C2, C_LIGHT, K_B, N_A}`.
- Produces, public (re-exported at the crate root as `absrbrs::{Condition, LineByLine, Options, State}`):
  - `#[non_exhaustive] pub struct Options { pub tier: Tier, pub cutoff: f64, pub cull_below: Option<f64> }` with `Default` (Fast, 25.0, None) and `fn with_tier(self, Tier) -> Options`, `fn with_cutoff(self, f64) -> Options`, `fn with_cull_below(self, Option<f64>) -> Options`;
  - `pub struct Condition { pub temperature: f64, pub pressure: f64, pub vmr: f64 }` and `pub const fn Condition::new(f64, f64, f64) -> Condition`;
  - `#[non_exhaustive] pub enum State { Temperature, Pressure, Vmr }`;
  - `pub struct LineByLine` (`Clone`, `Debug`, `Send + Sync`) with `pub fn new<P: PartitionFunction + 'static>(lines: &LineList, partition: P, options: Options) -> Result<LineByLine>`, `pub fn options(&self) -> Options`, `pub fn len(&self) -> usize`, `pub fn is_empty(&self) -> bool`;
  - `PartitionFunction::temperature_range(&self, molecule: u16, isotopologue: u16) -> Option<(f64, f64)>` (a provided method, default `None`; implemented by `Tips2021` and `TabulatedPartition`), and `impl PartitionFunction` for `&P` and `Arc<P>` (`P: PartitionFunction + ?Sized`), so `tips2021()` (a `&'static Tips2021`) can be passed by value.
- Produces, crate-private:
  - `state::StateCondition<R> { temperature, pressure, vmr }` (the renamed `state::Condition<R>`);
  - `state::LineConstants<R> { pub doppler: R, pub stim_ref: R }` with `LineConstants::new(l: &LineParameters<R>, mass: f64) -> LineConstants<R>`: (ν₀/c)√(2k_B/m) and expm1(−c₂ν₀/T_ref);
  - `state::line_shape(c: &StateCondition<R>, l: &LineParameters<R>, k: &LineConstants<R>, log_q_ratio: R) -> LineShape<R>` (mass is gone: it is in `k`);
  - `line_shape_state_jacobian(c, l, k: &LineConstants<f64>, p: PartitionRatio)` and `line_shape_line_jacobian(c, l, k, p)` likewise;
  - private fields of `LineByLine` that Task 2 reads: `options`, `partition: Arc<dyn PartitionFunction>`, `species: Vec<Species { molecule, isotopologue, ln_q_ref }>`, `nu: Vec<f64>` (sorted ν₀ of the kept lines) and `lines: Vec<EngineLine { params, constants, species }>`.

Decisions made here (record them in the follow-ups in Task 9):
- `LineByLine::new` takes the partition function **by value** (`P: PartitionFunction + 'static`) and keeps it in an `Arc<dyn PartitionFunction>`: the design requires that it borrow nothing after `new`, and partition functions are evaluated on every call. `tips2021()` is passed as is (`&'static Tips2021` implements the trait through the new blanket impl); a user table is moved in.
- The isotopologue checks cover the lines **kept after culling**: a culled line never needs a mass or a partition function.
- Errors: no known mass is `InvalidInput` naming the isotopologue; no partition function is `MissingPartitionFunction` (from the partition function itself); a partition function that does not cover 296 K is `InvalidInput` naming the isotopologue and the table's range when `temperature_range` knows it.
- The crate-private `state::Condition<R>` becomes `state::StateCondition<R>`; the public `Condition` is f64-only.
- The per-line constants move into `LineConstants`, computed once per line in `new`. σ_D becomes `doppler·√T` instead of `(ν₀/c)√(2k_B T/m)`, which changes its last bits: the Arb test (1e-13) and the dual-number tests (which build their constants from the dual line, so the ν₀ derivative flows through them) still pass. The line-parameter Jacobian's recomputation of the intensity factor (the other half of that phase 1b follow-up) is left to phase 1c-ii, which is the first production caller of `line_shape_line_jacobian`.

The engine's private structs are read only from Task 2 on, so this task marks them `#[allow(dead_code)]` with the comment `// read by the cross-section paths (Task 2)`; Task 2 removes those attributes. The state module keeps its existing module-level `allow(dead_code)` until Task 4.

- [ ] **Step 1: Write the failing tests**

Create `absrbrs/tests/engine.rs`:

````rust
//! The line-by-line engine through its public API: construction, validation, values against a
//! naive per-line sum, state Jacobians, and determinism.

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineList};
use absrbrs::partition::{TabulatedPartition, tips2021};
use absrbrs::{Condition, Error, LineByLine, Options};

/// A small synthetic list: CO₂ (molecule 2) and H₂O (molecule 1) lines near 1000 cm⁻¹, with
/// n_self and δ_self given for some lines and absent (NaN) for others.
fn lines() -> LineList {
    LineList::from_columns(LineColumns {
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
        deltap_air: None,
    })
    .unwrap()
}

/// `new` must fail with `InvalidInput` whose message contains `needle`.
fn invalid<T: std::fmt::Debug>(result: absrbrs::Result<T>, needle: &str) {
    match result {
        Err(Error::InvalidInput(message)) => {
            assert!(message.contains(needle), "{message:?} lacks {needle:?}")
        }
        other => panic!("expected InvalidInput containing {needle:?}, got {other:?}"),
    }
}

fn one_line(molecule: u16, isotopologue: u16) -> LineList {
    LineList::from_columns(LineColumns {
        molecule: vec![molecule],
        isotopologue: vec![isotopologue],
        nu: vec![1000.0],
        s_ref: vec![1e-21],
        e_lower: vec![100.0],
        gamma_air: vec![0.07],
        gamma_self: vec![0.09],
        n_air: vec![0.75],
        delta_air: vec![-0.002],
        ..Default::default()
    })
    .unwrap()
}

#[test]
fn options_default_and_builders() {
    let o = Options::default();
    assert_eq!((o.tier, o.cutoff, o.cull_below), (Tier::Fast, 25.0, None));
    let o = o
        .with_tier(Tier::Accurate)
        .with_cutoff(10.0)
        .with_cull_below(Some(1e-25));
    assert_eq!(
        (o.tier, o.cutoff, o.cull_below),
        (Tier::Accurate, 10.0, Some(1e-25))
    );
    assert_eq!(
        Condition::new(250.0, 1e4, 0.1),
        Condition {
            temperature: 250.0,
            pressure: 1e4,
            vmr: 0.1
        }
    );
}

#[test]
fn new_keeps_every_line_and_reports_options() {
    let lbl = LineByLine::new(&lines(), tips2021(), Options::default()).unwrap();
    assert_eq!(lbl.len(), 6);
    assert!(!lbl.is_empty());
    assert_eq!(lbl.options(), Options::default());
    let empty = LineList::from_columns(LineColumns::default()).unwrap();
    assert!(
        LineByLine::new(&empty, tips2021(), Options::default())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn cull_below_drops_weak_lines_at_construction() {
    let options = Options::default().with_cull_below(Some(2e-21));
    // S_ref ≥ 2e-21 is kept (1e-20, 2e-21, 5e-21, 4e-20); 3e-22 and 7e-23 are dropped.
    assert_eq!(
        LineByLine::new(&lines(), tips2021(), options)
            .unwrap()
            .len(),
        4
    );
}

#[test]
fn invalid_options_are_rejected() {
    for cutoff in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let options = Options::default().with_cutoff(cutoff);
        invalid(LineByLine::new(&lines(), tips2021(), options), "cutoff");
    }
    for cull in [-1e-30, f64::NAN, f64::INFINITY] {
        let options = Options::default().with_cull_below(Some(cull));
        invalid(LineByLine::new(&lines(), tips2021(), options), "cull_below");
    }
}

#[test]
fn isotopologue_without_a_mass_is_invalid_input() {
    // H₂O isotopologue 8 has a TIPS-2021 table but is not in HAPI's isotopologue table.
    assert!(absrbrs::lines::isotopologue(1, 8).is_none());
    assert!(tips2021().temperature_range(1, 8).is_some());
    invalid(
        LineByLine::new(&one_line(1, 8), tips2021(), Options::default()),
        "molecule 1, isotopologue 8 has no known mass",
    );
}

#[test]
fn missing_partition_function_is_reported() {
    let result = LineByLine::new(
        &one_line(2, 1),
        TabulatedPartition::new(),
        Options::default(),
    );
    assert!(matches!(
        result,
        Err(Error::MissingPartitionFunction {
            molecule: 2,
            isotopologue: 1
        })
    ));
}

#[test]
fn partition_table_must_cover_the_reference_temperature() {
    let mut table = TabulatedPartition::new();
    table
        .insert(2, 1, &[100.0, 200.0, 250.0], &[100.0, 200.0, 250.0])
        .unwrap();
    invalid(
        LineByLine::new(&one_line(2, 1), table, Options::default()),
        "molecule 2, isotopologue 1 covers 100 K to 250 K, which does not include the \
         reference temperature 296 K",
    );
}

#[test]
fn line_by_line_is_send_sync_and_owns_its_data() {
    fn check<T: Send + Sync + 'static>() {}
    check::<LineByLine>();
    // Built from a table that is then dropped: nothing is borrowed.
    let mut table = TabulatedPartition::new();
    table
        .insert(2, 1, &[100.0, 400.0], &[100.0, 400.0])
        .unwrap();
    let lbl = LineByLine::new(&one_line(2, 1), table, Options::default()).unwrap();
    assert_eq!(lbl.len(), 1);
}
````

Run: `cargo test -p absrbrs --test engine`
Expected: FAIL to compile (`unresolved imports absrbrs::Condition`, `LineByLine`, `Options`).

- [ ] **Step 2: Hoist the per-line constants and rename the state condition**

Apply these edits to the line-state layer (the formulas do not change, only where the constants are computed):

In `absrbrs/src/state/mod.rs`, replace (the rename)

````rust
/// An atmospheric condition.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Condition<R> {
````

with

````rust
/// An atmospheric condition, generic over the scalar so that the tests can seed dual numbers.
/// (The engine's public [`crate::Condition`] is its f64 counterpart.)
#[derive(Clone, Copy, Debug)]
pub(crate) struct StateCondition<R> {
````

In `absrbrs/src/state/mod.rs`, replace (add `LineConstants` before `LineShape`)

````rust
/// The shape quantities q of one line at one condition: σ(ν) = A·K(x, y) with
````

with

````rust
/// The per-line constants of [`line_shape`] that do not depend on the condition, computed once
/// per line by the engine (`LineByLine::new`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LineConstants<R> {
    /// (ν₀/c)√(2k_B/m), cm⁻¹ K^(−1/2): σ_D = `doppler`·√T.
    pub doppler: R,
    /// expm1(−c₂ν₀/T_ref), the stimulated-emission factor at T_ref (negative).
    pub stim_ref: R,
}

impl<R: Real> LineConstants<R> {
    /// The constants of line `l`, whose isotopologue has mass `mass` (g/mol).
    pub(crate) fn new(l: &LineParameters<R>, mass: f64) -> LineConstants<R> {
        let f = R::from_f64;
        // 2k_B/m with m = mass·10⁻³/N_A kg.
        LineConstants {
            doppler: l.nu / f(C_LIGHT) * f(2.0 * K_B * N_A * 1e3 / mass).sqrt(),
            stim_ref: (-(f(C2) * l.nu / f(T_REF))).exp_m1(),
        }
    }
}

/// The shape quantities q of one line at one condition: σ(ν) = A·K(x, y) with
````

In `absrbrs/src/state/mod.rs`, replace

````rust
fn intensity_factor<R: Real>(t: R, nu: R, e_lower: R, log_q_ratio: R) -> R {
    let f = R::from_f64;
    let tr = f(T_REF);
    let stim = (-(f(C2) * nu / t)).exp_m1() / (-(f(C2) * nu / tr)).exp_m1();
    (log_q_ratio - f(C2) * e_lower * (f(1.0) / t - f(1.0) / tr)).exp() * stim
}
````

with

````rust
fn intensity_factor<R: Real>(
    t: R,
    l: &LineParameters<R>,
    k: &LineConstants<R>,
    log_q_ratio: R,
) -> R {
    let f = R::from_f64;
    let stim = (-(f(C2) * l.nu / t)).exp_m1() / k.stim_ref;
    (log_q_ratio - f(C2) * l.e_lower * (f(1.0) / t - f(1.0) / f(T_REF))).exp() * stim
}
````

In `absrbrs/src/state/mod.rs`, replace (the doc of `line_shape`)

````rust
/// q for one line at one condition (see the module docs for the formulas). `log_q_ratio` is
/// ln(Q(T_ref)/Q(T)) and `mass` the isotopologue mass in g/mol.
````

with

````rust
/// q for one line at one condition (see the module docs for the formulas). `k` holds the line's
/// constants ([`LineConstants::new`]) and `log_q_ratio` is ln(Q(T_ref)/Q(T)).
````

In `absrbrs/src/state/mod.rs`, replace (the signature and start of `line_shape`)

````rust
    c: &Condition<R>,
    l: &LineParameters<R>,
    log_q_ratio: R,
    mass: f64,
) -> LineShape<R> {
    let f = R::from_f64;
    let p = c.pressure / f(ATM);
    let p_self = c.vmr * p;
    let p_air = (f(1.0) - c.vmr) * p;
    let t = c.temperature;
    let tr = f(T_REF);
    let intensity = intensity_factor(t, l.nu, l.e_lower, log_q_ratio);
    // 2k_B/m with m = mass·10⁻³/N_A kg.
    let sigma_d = l.nu / f(C_LIGHT) * (f(2.0 * K_B * N_A * 1e3 / mass) * t).sqrt();
````

with

````rust
    c: &StateCondition<R>,
    l: &LineParameters<R>,
    k: &LineConstants<R>,
    log_q_ratio: R,
) -> LineShape<R> {
    let f = R::from_f64;
    let p = c.pressure / f(ATM);
    let p_self = c.vmr * p;
    let p_air = (f(1.0) - c.vmr) * p;
    let t = c.temperature;
    let tr = f(T_REF);
    let intensity = intensity_factor(t, l, k, log_q_ratio);
    let sigma_d = k.doppler * t.sqrt();
````

In `absrbrs/src/state/mod.rs`, replace (in `closed_forms_match_dual_numbers`)

````rust
                        let c = Condition {
                            temperature: t,
````

with

````rust
                        let c = StateCondition {
                            temperature: t,
````

In `absrbrs/src/state/mod.rs`, replace

````rust
                        let cd = Condition {
````

with

````rust
                        let cd = StateCondition {
````

In `absrbrs/src/state/mod.rs`, replace

````rust
                        let q = line_shape(&c, &l, LOG_Q_RATIO, mass);
                        let qd = line_shape(&cd, &dual_line(&l, false), lq, mass);
                        let (qs, js): (_, StateJacobian) =
                            line_shape_state_jacobian(&c, &l, pr, mass);
                        let (ql, jl) = line_shape_line_jacobian(&c, &l, pr, mass);
````

with

````rust
                        // The dual run computes its constants from the dual line, so that the
                        // ν₀ derivative flows through them.
                        let k = LineConstants::new(&l, mass);
                        let ld = dual_line(&l, false);
                        let q = line_shape(&c, &l, &k, LOG_Q_RATIO);
                        let qd = line_shape(&cd, &ld, &LineConstants::new(&ld, mass), lq);
                        let (qs, js): (_, StateJacobian) =
                            line_shape_state_jacobian(&c, &l, &k, pr);
                        let (ql, jl) = line_shape_line_jacobian(&c, &l, &k, pr);
````

In `absrbrs/src/state/mod.rs`, replace

````rust
                        let qt = tied.then(|| line_shape(&cd, &dual_line(&l, true), lq, mass));
````

with

````rust
                        let qt = tied.then(|| {
                            let lt = dual_line(&l, true);
                            line_shape(&cd, &lt, &LineConstants::new(&lt, mass), lq)
                        });
````

In `absrbrs/src/state/mod.rs`, replace (in `matches_arb_reference`)

````rust
            let c = Condition {
                temperature: get("temperature"),
````

with

````rust
            let c = StateCondition {
                temperature: get("temperature"),
````

In `absrbrs/src/state/mod.rs`, replace

````rust
            let q = line_shape(&c, &l, get("log_q_ratio"), get("mass"));
````

with

````rust
            let k = LineConstants::new(&l, get("mass"));
            let q = line_shape(&c, &l, &k, get("log_q_ratio"));
````

In `absrbrs/src/state/jacobian.rs`, replace

````rust
use super::{
    ATM, C2, Condition, FRAC_1E4_SQRT_PI, LineParameters, LineShape, T_REF, intensity_factor,
    line_shape,
};
````

with

````rust
use super::{
    ATM, C2, FRAC_1E4_SQRT_PI, LineConstants, LineParameters, LineShape, StateCondition, T_REF,
    intensity_factor, line_shape,
};
````

In `absrbrs/src/state/jacobian.rs`, replace

````rust
    fn new(c: &Condition<f64>, l: &LineParameters<f64>, p: PartitionRatio, mass: f64) -> Self {
        let q = line_shape(c, l, p.log_q_ratio, mass);
````

with

````rust
    fn new(
        c: &StateCondition<f64>,
        l: &LineParameters<f64>,
        k: &LineConstants<f64>,
        p: PartitionRatio,
    ) -> Self {
        let q = line_shape(c, l, k, p.log_q_ratio);
````

In `absrbrs/src/state/jacobian.rs`, replace

````rust
    c: &Condition<f64>,
    l: &LineParameters<f64>,
    p: PartitionRatio,
    mass: f64,
) -> (LineShape<f64>, StateJacobian) {
    let im = Intermediates::new(c, l, p, mass);
````

with

````rust
    c: &StateCondition<f64>,
    l: &LineParameters<f64>,
    k: &LineConstants<f64>,
    p: PartitionRatio,
) -> (LineShape<f64>, StateJacobian) {
    let im = Intermediates::new(c, l, k, p);
````

In `absrbrs/src/state/jacobian.rs`, replace

````rust
    c: &Condition<f64>,
    l: &LineParameters<f64>,
    p: PartitionRatio,
    mass: f64,
) -> (LineShape<f64>, [LineShape<f64>; LineField::COUNT]) {
    let im = Intermediates::new(c, l, p, mass);
    let (q, t) = (im.q, im.t);
    // The amplitude per unit S_ref, computed directly so that S_ref = 0 works.
    let intensity = intensity_factor(t, l.nu, l.e_lower, p.log_q_ratio);
````

with

````rust
    c: &StateCondition<f64>,
    l: &LineParameters<f64>,
    k: &LineConstants<f64>,
    p: PartitionRatio,
) -> (LineShape<f64>, [LineShape<f64>; LineField::COUNT]) {
    let im = Intermediates::new(c, l, k, p);
    let (q, t) = (im.q, im.t);
    // The amplitude per unit S_ref, computed directly so that S_ref = 0 works.
    let intensity = intensity_factor(t, l, k, p.log_q_ratio);
````

Run: `cargo test -p absrbrs --lib state -- --nocapture`
Expected: PASS (the dual-number checks and `matches_arb_reference`; the Arb worst error is still about 4e-15 in A).

- [ ] **Step 3: Give partition functions a range for messages, and blanket impls**

In `absrbrs/src/partition/mod.rs`, replace

````rust
        temperature: f64,
    ) -> Result<PartitionValue>;
}
````

with

````rust
        temperature: f64,
    ) -> Result<PartitionValue>;

    /// The first and last temperatures (K) of an isotopologue's table, or `None` if there is
    /// none or the range is not known. Used in error messages only; the default is `None`.
    fn temperature_range(&self, molecule: u16, isotopologue: u16) -> Option<(f64, f64)> {
        let _ = (molecule, isotopologue);
        None
    }
}

impl<P: PartitionFunction + ?Sized> PartitionFunction for &P {
    fn evaluate(
        &self,
        molecule: u16,
        isotopologue: u16,
        temperature: f64,
    ) -> Result<PartitionValue> {
        (**self).evaluate(molecule, isotopologue, temperature)
    }

    fn temperature_range(&self, molecule: u16, isotopologue: u16) -> Option<(f64, f64)> {
        (**self).temperature_range(molecule, isotopologue)
    }
}

impl<P: PartitionFunction + ?Sized> PartitionFunction for std::sync::Arc<P> {
    fn evaluate(
        &self,
        molecule: u16,
        isotopologue: u16,
        temperature: f64,
    ) -> Result<PartitionValue> {
        (**self).evaluate(molecule, isotopologue, temperature)
    }

    fn temperature_range(&self, molecule: u16, isotopologue: u16) -> Option<(f64, f64)> {
        (**self).temperature_range(molecule, isotopologue)
    }
}
````

In `absrbrs/src/partition/tips2021.rs`, replace

````rust
            dlnq_dt,
        })
    }
}
````

with

````rust
            dlnq_dt,
        })
    }

    fn temperature_range(&self, molecule: u16, isotopologue: u16) -> Option<(f64, f64)> {
        Tips2021::temperature_range(self, molecule, isotopologue)
    }
}
````

In `absrbrs/src/partition/tabulated.rs`, replace

````rust
            dlnq_dt: dlnq_dlnt / temperature,
        })
    }
}
````

with

````rust
            dlnq_dt: dlnq_dlnt / temperature,
        })
    }

    fn temperature_range(&self, molecule: u16, isotopologue: u16) -> Option<(f64, f64)> {
        self.tables.get(&(molecule, isotopologue)).map(|t| t.range)
    }
}
````

- [ ] **Step 4: Write the engine types and `LineByLine::new`**

Create `absrbrs/src/engine/mod.rs`:

````rust
//! The line-by-line engine (spec §7, the phase 1c-i design): cross sections and their state
//! Jacobians on a wavenumber grid, for a set of atmospheric conditions.
//!
//! A line contributes to the grid points ν with ν₀ − W ≤ ν < ν₀ + W, where ν₀ is its catalogue
//! (unshifted) centre and W the cutoff width; the profile is evaluated about the shifted centre
//! ν₀′. The window does not depend on the state, so σ is smooth in T, p and VMR.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::faddeeva::Tier;
use crate::lines::{self, LineList};
use crate::partition::PartitionFunction;
use crate::state::{LineConstants, LineParameters, T_REF};
use crate::{Error, Result};

/// The options of a [`LineByLine`] calculator.
///
/// Build them from the default with the `with_*` methods:
///
/// ```
/// use absrbrs::{Options, faddeeva::Tier};
/// let options = Options::default().with_tier(Tier::Accurate).with_cutoff(10.0);
/// assert_eq!(options.cutoff, 10.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Options {
    /// The accuracy tier of the Faddeeva kernel. Default [`Tier::Fast`].
    pub tier: Tier,
    /// The cutoff width W, cm⁻¹: a line contributes to the grid points ν with
    /// ν₀ − W ≤ ν < ν₀ + W. Default 25.
    pub cutoff: f64,
    /// When `Some(s)`, the lines with S_ref < s (cm⁻¹/(molecule cm⁻²)) are dropped. Default
    /// `None` (no culling). sasktran2's `cull_factor` f selects the same lines with
    /// s = f · k_B · 10⁻⁷ · 296 / max p_self (k_B in J/K, p_self in Pa).
    pub cull_below: Option<f64>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            tier: Tier::Fast,
            cutoff: 25.0,
            cull_below: None,
        }
    }
}

impl Options {
    /// These options with the kernel tier `tier`.
    pub fn with_tier(mut self, tier: Tier) -> Options {
        self.tier = tier;
        self
    }

    /// These options with the cutoff width `cutoff`, cm⁻¹ (finite and positive; checked by
    /// [`LineByLine::new`]).
    pub fn with_cutoff(mut self, cutoff: f64) -> Options {
        self.cutoff = cutoff;
        self
    }

    /// These options with the intensity cull `cull_below` (finite and non-negative when
    /// `Some`; checked by [`LineByLine::new`]).
    pub fn with_cull_below(mut self, cull_below: Option<f64>) -> Options {
        self.cull_below = cull_below;
        self
    }

    fn validate(&self) -> Result<()> {
        if !(self.cutoff.is_finite() && self.cutoff > 0.0) {
            return Err(Error::InvalidInput(format!(
                "the cutoff must be finite and positive, not {}",
                self.cutoff
            )));
        }
        if let Some(s) = self.cull_below {
            if !(s.is_finite() && s >= 0.0) {
                return Err(Error::InvalidInput(format!(
                    "cull_below must be finite and non-negative, not {s}"
                )));
            }
        }
        Ok(())
    }
}

/// An atmospheric condition: temperature T (K), total pressure p (Pa) and the volume mixing
/// ratio of the absorber (dimensionless). Valid conditions have T > 0, p ≥ 0 and
/// 0 ≤ VMR ≤ 1, all finite; p_self = VMR·p and p_air = (1 − VMR)·p.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Condition {
    /// Temperature T, K.
    pub temperature: f64,
    /// Total pressure p, Pa.
    pub pressure: f64,
    /// Volume mixing ratio of the absorber (0 to 1).
    pub vmr: f64,
}

impl Condition {
    /// The condition (T, p, VMR).
    pub const fn new(temperature: f64, pressure: f64, vmr: f64) -> Condition {
        Condition {
            temperature,
            pressure,
            vmr,
        }
    }
}

/// A state direction of the Jacobian: ∂σ/∂T (per K), ∂σ/∂p (per Pa) or ∂σ/∂VMR, each with the
/// other two held fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum State {
    /// Temperature, K.
    Temperature,
    /// Total pressure, Pa.
    Pressure,
    /// Volume mixing ratio of the absorber. The derivative includes the self-broadening and
    /// self-shift terms.
    Vmr,
}

/// An isotopologue present in the line list (after culling).
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)] // read by the cross-section paths (Task 2)
struct Species {
    molecule: u16,
    isotopologue: u16,
    /// ln Q(T_ref).
    ln_q_ref: f64,
}

/// The condition-independent data of one line.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)] // read by the cross-section paths (Task 2)
struct EngineLine {
    params: LineParameters<f64>,
    constants: LineConstants<f64>,
    /// Index into `LineByLine::species`.
    species: usize,
}

/// A line-by-line cross-section calculator: a line list prepared for repeated evaluation.
///
/// It owns its data (it borrows nothing from the line list or the partition function it was
/// built from), and is `Send + Sync`, so one calculator can serve many threads.
#[derive(Clone)]
#[allow(dead_code)] // `partition` and `nu` are read by the cross-section paths (Task 2)
pub struct LineByLine {
    options: Options,
    partition: Arc<dyn PartitionFunction>,
    species: Vec<Species>,
    /// The line centres ν₀ of `lines`, sorted (for the binary searches).
    nu: Vec<f64>,
    lines: Vec<EngineLine>,
}

impl fmt::Debug for LineByLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LineByLine")
            .field("options", &self.options)
            .field("lines", &self.lines.len())
            .field("isotopologues", &self.species.len())
            .finish_non_exhaustive()
    }
}

/// The isotopologue data that `LineByLine::new` checks: its mass, and ln Q(T_ref).
fn resolve_species(
    partition: &dyn PartitionFunction,
    molecule: u16,
    isotopologue: u16,
) -> Result<(f64, Species)> {
    let mass = lines::isotopologue(molecule, isotopologue)
        .map(|iso| iso.mass)
        .filter(|m| m.is_finite() && *m > 0.0)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "molecule {molecule}, isotopologue {isotopologue} has no known mass (it is not \
                 in the isotopologue table), so its Doppler width is unknown"
            ))
        })?;
    let value = match partition.evaluate(molecule, isotopologue, T_REF) {
        Err(Error::OutsideTable { .. }) => {
            let coverage = match partition.temperature_range(molecule, isotopologue) {
                Some((lo, hi)) => format!("covers {lo} K to {hi} K, which does not include"),
                None => "does not cover".to_owned(),
            };
            return Err(Error::InvalidInput(format!(
                "the partition function of molecule {molecule}, isotopologue {isotopologue} \
                 {coverage} the reference temperature {T_REF} K"
            )));
        }
        other => other?,
    };
    if !(value.q.is_finite() && value.q > 0.0) {
        return Err(Error::InvalidInput(format!(
            "the partition function of molecule {molecule}, isotopologue {isotopologue} is \
             {} at {T_REF} K; it must be finite and positive",
            value.q
        )));
    }
    let species = Species {
        molecule,
        isotopologue,
        ln_q_ref: value.q.ln(),
    };
    Ok((mass, species))
}

impl LineByLine {
    /// Prepares `lines` for evaluation with the partition functions `partition` (for example
    /// `absrbrs::partition::tips2021()`, or an owned
    /// [`TabulatedPartition`](crate::partition::TabulatedPartition)).
    ///
    /// The lines with S_ref below `options.cull_below` are dropped here. For every
    /// isotopologue of the lines kept, `new` resolves its mass and Q(T_ref = 296 K).
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidInput`] if the options are invalid (a cutoff that is not finite and
    ///   positive, a `cull_below` that is not finite and non-negative), if an isotopologue has
    ///   no known mass (35 TIPS-2021 isotopologues are not in the isotopologue table), or if
    ///   its partition function does not cover 296 K or is not finite and positive there; the
    ///   message names the isotopologue (and the table's range, when known).
    /// - [`Error::MissingPartitionFunction`] if an isotopologue has no partition function.
    pub fn new<P: PartitionFunction + 'static>(
        lines: &LineList,
        partition: P,
        options: Options,
    ) -> Result<LineByLine> {
        options.validate()?;
        let partition: Arc<dyn PartitionFunction> = Arc::new(partition);
        let mut species = Vec::new();
        let mut masses = Vec::new();
        let mut index = BTreeMap::new();
        let mut kept = Vec::new();
        let mut nu = Vec::new();
        for i in 0..lines.len() {
            let params = LineParameters::from_list(lines, i);
            if options.cull_below.is_some_and(|s| params.s_ref < s) {
                continue;
            }
            let key = (lines.molecule()[i], lines.isotopologue()[i]);
            let s = match index.get(&key) {
                Some(&s) => s,
                None => {
                    let (mass, sp) = resolve_species(&*partition, key.0, key.1)?;
                    species.push(sp);
                    masses.push(mass);
                    index.insert(key, species.len() - 1);
                    species.len() - 1
                }
            };
            nu.push(params.nu);
            kept.push(EngineLine {
                params,
                constants: LineConstants::new(&params, masses[s]),
                species: s,
            });
        }
        Ok(LineByLine {
            options,
            partition,
            species,
            nu,
            lines: kept,
        })
    }

    /// The options the calculator was built with.
    pub fn options(&self) -> Options {
        self.options
    }

    /// The number of lines evaluated (after culling).
    pub fn len(&self) -> usize {
        self.lines.len()
    }

    /// Whether no line is evaluated (an empty list, or every line culled).
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }
}
````

In `absrbrs/src/lib.rs`, replace

````rust
pub mod error;
````

with

````rust
pub mod engine;
pub mod error;
````

In `absrbrs/src/lib.rs`, replace

````rust
pub use error::{Error, Result};
````

with

````rust
pub use engine::{Condition, LineByLine, Options, State};
pub use error::{Error, Result};
````

Run: `cargo test -p absrbrs --test engine && cargo test -p absrbrs --doc`
Expected: PASS, 8 tests (and the `Options` doctest).

- [ ] **Step 5: Run every check**

Run:
```bash
cargo fmt --all
cargo test -p absrbrs
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p absrbrs --no-deps --document-private-items
cargo +1.85.0 check --workspace --lib
```
Expected: all pass, with no warnings.

- [ ] **Step 6: Commit**

```bash
git add absrbrs/src/engine/mod.rs absrbrs/src/lib.rs absrbrs/src/state/mod.rs absrbrs/src/state/jacobian.rs \
    absrbrs/src/partition/mod.rs absrbrs/src/partition/tips2021.rs absrbrs/src/partition/tabulated.rs absrbrs/tests/engine.rs
git commit -m "feat(engine): Options, Condition, State and LineByLine::new; per-line constants hoisted

LineByLine::new culls, resolves masses and Q(296 K) per isotopologue and stores
per-line parameters and constants. state::Condition is renamed StateCondition.

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 2: The values path (windows, tiles, line state per task)

**Files:**
- Create: `absrbrs/src/engine/tile.rs`, `absrbrs/src/profile/mod.rs`
- Modify: `absrbrs/src/engine/mod.rs`, `absrbrs/src/lib.rs`, `absrbrs/src/state/mod.rs`, `Cargo.toml`, `absrbrs/Cargo.toml`, `Cargo.lock`, `docs/plans/phase-1a-followups.md`
- Test: the unit test `values_equal_a_naive_sum_bitwise` in `absrbrs/src/engine/mod.rs`; integration tests in `absrbrs/tests/engine.rs`

**Interfaces:**
- Consumes (Task 1): `LineByLine` and its private fields, `Condition`, `Options`, `state::{StateCondition, LineConstants, line_shape, PartitionRatio}`, `faddeeva::kernel`.
- Produces, public:
  - `pub fn LineByLine::cross_section(&self, grid: &[f64], conditions: &[Condition], out: &mut [f64], pool: Option<&rayon::ThreadPool>) -> Result<()>`, with `out` row-major `[condition][grid point]`;
  - `pub const TILE: usize = 2048` (in `engine`, re-exported as `absrbrs::TILE`).
- Produces, crate-private:
  - `state::line_shift(c: &StateCondition<R>, l: &LineParameters<R>) -> R`: ν₀′ − ν₀, computed directly; `line_shape`'s `centre` becomes `l.nu + line_shift(c, l)`;
  - `profile::LineProfile { nu0, shift, inv_width, amplitude, y }` with `LineProfile::new(nu0: f64, shift: f64, q: &LineShape<f64>)` and `fn x(&self, nu: f64) -> f64` = ((ν − ν₀) − shift)·(1/σ_D);
  - `profile::add_values(grid: &[f64], p: &LineProfile, tier: Tier, out: &mut [f64])`;
  - in `engine::tile`: `Call<'a> { grid, conditions, ratios }`, `Task<'a, const N: usize> { condition, start, out: &'a mut [f64], jac: [&'a mut [f64]; N] }`, `split::<N>(out, jac, n_grid) -> Vec<Task<N>>`, and `LineByLine::{candidate_lines, window, condition, values_task}`;
  - in `engine`: `LineByLine::{prepare, partition_ratios}`, and the free functions `run(pool, tasks, f)`, `validate_grid`, `validate_conditions`, `check_len`.

Decisions made here:
- **x is formed as ((ν − ν₀) − Δ)/σ_D**, with the shift Δ from the new `state::line_shift`, not as (ν − ν₀′)/σ_D. ν − ν₀ is exact (Sterbenz) when ν and ν₀ are within a factor of two, while a rounded ν₀′ puts an absolute error of up to ulp(ν₀)/2 into ν − ν₀′. In the Lorentz wings d ln K/d ln|x| ≈ −2, so that error reaches the values at ~2 ulp(ν₀)/|ν − ν₀′|: measured against the Task 3 Arb reference, the Accurate tier's worst value error is 3.1e-12 with ν − ν₀′ and 1.1e-14 with this form. The 1e-12 target of the design is not reachable otherwise.
- **The pool parameter and rayon arrive here**, not in Task 5: `cross_section` has its final signature from its first commit, so no later task has to touch every call site. Task 5 is then the determinism and invariant tests. This makes rayon a core dependency in this task, with its audit.
- **`TILE` is public** (`absrbrs::TILE`) so that tests can cut grids at tile boundaries; the results do not depend on it.
- The window is the f64 test `nu0 - w <= nu && nu < nu0 + w`, exactly as written: the tile's lines are found with `partition_point` on `nu + w <= first` and `nu - w <= last`, and each line's grid range with `partition_point` on `nu < nu0 - w` and `nu < nu0 + w`. Both predicates are monotone, so the ranges are exactly the per-point test.
- Every error is detected before any output is written, so on error `out` is unchanged.

- [ ] **Step 1: Write the failing tests**

Add the values tests to `absrbrs/tests/engine.rs`:

Append to `absrbrs/tests/engine.rs`:

````rust
/// σ at every grid point and condition (row-major `[condition][point]`).
fn values(lbl: &LineByLine, grid: &[f64], conditions: &[Condition]) -> absrbrs::Result<Vec<f64>> {
    let mut out = vec![f64::NAN; grid.len() * conditions.len()];
    lbl.cross_section(grid, conditions, &mut out, None)?;
    Ok(out)
}

const AIR: Condition = Condition::new(296.0, 101_325.0, 0.0);

#[test]
fn an_isolated_line_integrates_to_its_intensity() {
    // At T_ref, S(T) = S_ref, and ∫σ dν = 10⁻⁴ S_ref m² cm⁻¹/molecule. At 10 Pa the line is
    // Doppler-broadened (σ_D ≈ 1.1e-3 cm⁻¹, γ_L ≈ 7e-6 cm⁻¹); the Lorentz wings beyond ±1 cm⁻¹
    // carry (2/π)γ_L/1 ≈ 4.4e-6 of the area.
    let lbl = LineByLine::new(&one_line(2, 1), tips2021(), Options::default()).unwrap();
    let grid: Vec<f64> = (-5000..=5000)
        .map(|i| 1000.0 + f64::from(i) * 2e-4)
        .collect();
    let sigma = values(&lbl, &grid, &[Condition::new(296.0, 10.0, 0.0)]).unwrap();
    let integral: f64 = sigma.iter().sum::<f64>() * 2e-4;
    let expected = 1e-4 * 1e-21;
    assert!(
        (integral / expected - 1.0).abs() < 1e-5,
        "∫σ = {integral:e}, 10⁻⁴ S_ref = {expected:e}"
    );
}

#[test]
fn the_window_is_half_open_about_the_unshifted_centre() {
    // ν₀ = 1000, W = 5: 995 is inside the window, 1005 is not. The shift δ_air p moves the
    // profile, not the window.
    let options = Options::default().with_cutoff(5.0);
    let lbl = LineByLine::new(&one_line(2, 1), tips2021(), options).unwrap();
    let grid = [994.999_999_999, 995.0, 1_004.999_999_999, 1005.0];
    let sigma = values(&lbl, &grid, &[AIR]).unwrap();
    assert_eq!(sigma[0], 0.0);
    assert!(sigma[1] > 0.0);
    assert!(sigma[2] > 0.0);
    assert_eq!(sigma[3], 0.0);
}

#[test]
fn out_is_overwritten_and_rows_follow_the_conditions() {
    let lbl = LineByLine::new(&lines(), tips2021(), Options::default()).unwrap();
    let grid: Vec<f64> = (0..300).map(|i| 990.0 + 0.1 * f64::from(i)).collect();
    let cold = Condition::new(200.0, 5e4, 0.2);
    let both = values(&lbl, &grid, &[AIR, cold]).unwrap();
    let mut out = vec![1.0; grid.len()];
    lbl.cross_section(&grid, &[cold], &mut out, None).unwrap();
    assert_eq!(out, both[grid.len()..]);
    assert_eq!(values(&lbl, &grid, &[AIR]).unwrap(), both[..grid.len()]);
    assert!(both.iter().all(|v| *v > 0.0));
}

#[test]
fn empty_grids_and_condition_lists_are_valid() {
    let lbl = LineByLine::new(&lines(), tips2021(), Options::default()).unwrap();
    assert!(values(&lbl, &[], &[AIR]).unwrap().is_empty());
    assert!(values(&lbl, &[1000.0], &[]).unwrap().is_empty());
}

#[test]
fn invalid_grids_conditions_and_buffers_are_rejected() {
    let lbl = LineByLine::new(&lines(), tips2021(), Options::default()).unwrap();
    invalid(
        values(&lbl, &[1000.0, f64::NAN], &[AIR]),
        "not finite: NaN at index 1",
    );
    invalid(
        values(&lbl, &[1000.0, 1000.0], &[AIR]),
        "not strictly increasing",
    );
    invalid(
        values(&lbl, &[1001.0, 1000.0], &[AIR]),
        "not strictly increasing",
    );
    for (c, needle) in [
        (
            Condition::new(0.0, 1e5, 0.0),
            "condition 1: temperature 0 K",
        ),
        (Condition::new(f64::NAN, 1e5, 0.0), "temperature NaN K"),
        (Condition::new(250.0, -1.0, 0.0), "pressure -1 Pa"),
        (Condition::new(250.0, f64::INFINITY, 0.0), "pressure inf Pa"),
        (Condition::new(250.0, 1e5, 1.5), "vmr 1.5"),
        (Condition::new(250.0, 1e5, -0.1), "vmr -0.1"),
        (Condition::new(250.0, 1e5, f64::NAN), "vmr NaN"),
    ] {
        invalid(values(&lbl, &[1000.0], &[AIR, c]), needle);
    }
    let mut short = vec![0.0; 3];
    invalid(
        lbl.cross_section(&[1000.0, 1001.0], &[AIR, AIR], &mut short, None),
        "out has 3 values, but the shape 2 × 2 needs 4",
    );
}

#[test]
fn temperatures_outside_a_partition_table_are_reported() {
    // O₃ (molecule 3) is tabulated up to 1000 K.
    let lbl = LineByLine::new(&one_line(3, 1), tips2021(), Options::default()).unwrap();
    let hot = Condition::new(1500.0, 1e5, 0.0);
    let mut out = vec![7.0; 2];
    let result = lbl.cross_section(&[1000.0], &[AIR, hot], &mut out, None);
    assert!(matches!(
        result,
        Err(Error::OutsideTable {
            molecule: 3,
            isotopologue: 1,
            temperature: 1500.0
        })
    ));
    assert_eq!(out, [7.0, 7.0]); // unchanged on error
}
````

Run: `cargo test -p absrbrs --test engine`
Expected: FAIL to compile (`no method named cross_section`).

- [ ] **Step 2: Audit and add rayon**

Run the usask-foundation:dependency-audit skill for rayon 1.12. The facts to verify and record (checked while writing this plan, 2026-10-14):
- **CVE:** none. `cargo audit` is not installed locally; query osv.dev for each new crate at its locked version (package names only, no personal data in the request):
  ```bash
  for c in rayon:1.12.0 rayon-core:1.13.0 crossbeam-deque:0.8.8 crossbeam-epoch:0.9.21 crossbeam-utils:0.8.23 either:1.19.0; do
    curl -s -X POST https://api.osv.dev/v1/query -d "{\"package\":{\"name\":\"${c%%:*}\",\"ecosystem\":\"crates.io\"},\"version\":\"${c##*:}\"}"; echo " $c"
  done
  ```
  Expected: `{}` for every crate (no advisories). If the lockfile resolves other versions, query those.
- **Maintenance:** active (rust-lang/rayon; check the date of the latest release on crates.io).
- **Licence:** MIT OR Apache-2.0 for rayon, rayon-core, crossbeam-* and either.
- **Necessity:** spec §4.3 makes `Option<&rayon::ThreadPool>` the threading interface; std has no work-stealing pool. scatrs uses the same crate.
- **Transitive crates added:** rayon-core, crossbeam-deque, crossbeam-epoch, crossbeam-utils, either (5).

Then add rayon, and list its crates in the wheel-notice follow-up:

In `Cargo.toml`, replace

````toml
num-complex = "0.4.6"
````

with

````toml
num-complex = "0.4.6"
rayon = "1.12"
````

In `absrbrs/Cargo.toml`, replace

````toml
num-complex.workspace = true
````

with

````toml
num-complex.workspace = true
rayon.workspace = true
````

In `docs/plans/phase-1a-followups.md`, replace

````markdown
  (MIT). Their licences require reproducing the
````

with

````markdown
  (MIT). Phase 1c-i adds rayon and rayon-core, with crossbeam-deque, crossbeam-epoch,
  crossbeam-utils and either (all MIT or Apache-2.0), in the core and the binding. Their
  licences require reproducing the
````

Run: `cargo tree -p absrbrs -e normal | grep -E "rayon|crossbeam|either"`
Expected: rayon v1.12.x, rayon-core v1.13.x, crossbeam-deque, crossbeam-epoch, crossbeam-utils, either (resolved for Rust 1.85).

- [ ] **Step 3: Compute the shift directly**

In `absrbrs/src/state/mod.rs`, replace (in `line_shape`)

````rust
    let n_self = l.n_self.unwrap_or(l.n_air);
    let delta_self = l.delta_self.unwrap_or(l.delta_air);
    let gamma =
````

with

````rust
    let n_self = l.n_self.unwrap_or(l.n_air);
    let gamma =
````

In `absrbrs/src/state/mod.rs`, replace

````rust
        centre: l.nu + (l.delta_air + l.deltap_air * (t - tr)) * p_air + delta_self * p_self,
````

with

````rust
        centre: l.nu + line_shift(c, l),
````

In `absrbrs/src/state/mod.rs`, replace (add `line_shift` after `line_shape`)

````rust
#[cfg(test)]
mod dual_checks {
````

with

````rust
/// The pressure shift ν₀′ − ν₀ = (δ_air + δ′_air (T − T_ref)) p_air + δ_self p_self, cm⁻¹.
///
/// The profile layer forms ν − ν₀′ as (ν − ν₀) − shift: ν − ν₀ is exact when ν and ν₀ are
/// within a factor of two, so x keeps its relative accuracy far from the centre, where
/// ν − ν₀′ formed from a rounded ν₀′ would carry an error of up to ulp(ν₀)/2.
pub(crate) fn line_shift<R: Real>(c: &StateCondition<R>, l: &LineParameters<R>) -> R {
    let f = R::from_f64;
    let p = c.pressure / f(ATM);
    let p_self = c.vmr * p;
    let p_air = (f(1.0) - c.vmr) * p;
    let delta_self = l.delta_self.unwrap_or(l.delta_air);
    (l.delta_air + l.deltap_air * (c.temperature - f(T_REF))) * p_air + delta_self * p_self
}

#[cfg(test)]
mod dual_checks {
````

Run: `cargo test -p absrbrs --lib state`
Expected: PASS (ν₀′ = ν₀ + Δ now rounds once; the dual and Arb checks are unaffected).

- [ ] **Step 4: Write the profile layer and the tiles**

Create `absrbrs/src/profile/mod.rs`:

Create `absrbrs/src/profile/mod.rs`:

````rust
//! The profile layer (spec §6.4): one line's contribution over the grid points of its window,
//! from its shape quantities q = (A, ν₀′, σ_D, y), with x = (ν − ν₀′)/σ_D.

use crate::faddeeva::{self, Tier};
use crate::state::LineShape;

/// The inputs of one line's profile at one condition.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LineProfile {
    /// The unshifted centre ν₀, cm⁻¹.
    pub nu0: f64,
    /// The pressure shift ν₀′ − ν₀, cm⁻¹ (`state::line_shift`).
    pub shift: f64,
    /// 1/σ_D, cm.
    pub inv_width: f64,
    /// A, m²/molecule.
    pub amplitude: f64,
    /// y = γ_L/σ_D.
    pub y: f64,
}

impl LineProfile {
    /// The profile of a line at ν₀ = `nu0` with shift `shift` and shape `q`.
    pub(crate) fn new(nu0: f64, shift: f64, q: &LineShape<f64>) -> LineProfile {
        LineProfile {
            nu0,
            shift,
            inv_width: 1.0 / q.doppler_width,
            amplitude: q.amplitude,
            y: q.y,
        }
    }

    /// x = ((ν − ν₀) − shift)/σ_D at the grid point `nu`. Every path computes x with this
    /// function, so the values and the Jacobian see the same x.
    #[inline]
    pub(crate) fn x(&self, nu: f64) -> f64 {
        ((nu - self.nu0) - self.shift) * self.inv_width
    }
}

/// Adds A·K(xᵢ, y) to `out[i]` for each grid point `grid[i]` (the two slices have the same
/// length: the line's window within a tile).
pub(crate) fn add_values(grid: &[f64], p: &LineProfile, tier: Tier, out: &mut [f64]) {
    for (o, &nu) in out.iter_mut().zip(grid) {
        *o += p.amplitude * faddeeva::kernel(p.x(nu), p.y, tier).k;
    }
}
````

Create `absrbrs/src/engine/tile.rs`:

````rust
//! The tasks of a call. Each task is one (condition, tile) pair: it selects its lines, computes
//! their line state and accumulates their profiles into the tile's slices of the outputs, in
//! sorted-ν₀ order. Every grid point therefore sums the same terms in the same order, whatever
//! the tiling and the thread count.

use std::ops::Range;

use super::{Condition, LineByLine};
use crate::profile::{self, LineProfile};
use crate::state::{PartitionRatio, StateCondition, line_shape, line_shift};

/// The number of grid points in a tile (the last tile of each row may be shorter): each task
/// of a call is one (condition, tile) pair. A constant, independent of the thread count, so the
/// work decomposition is fixed; the results do not depend on it.
pub const TILE: usize = 2048;

/// The inputs shared by every task of one call.
pub(super) struct Call<'a> {
    pub grid: &'a [f64],
    pub conditions: &'a [Condition],
    /// ln(Q(T_ref)/Q(T)) and d ln Q/dT, `[condition][species]`, row-major.
    pub ratios: &'a [PartitionRatio],
}

/// One task: condition `condition`, grid points `start..start + out.len()`, and the matching
/// slices of the N Jacobian rows.
pub(super) struct Task<'a, const N: usize> {
    pub condition: usize,
    pub start: usize,
    pub out: &'a mut [f64],
    #[allow(dead_code)] // read by the Jacobian tasks (Task 4)
    pub jac: [&'a mut [f64]; N],
}

/// Splits `out` (`[condition][point]`, rows of `n_grid` > 0 points) and `jac`
/// (`[direction][condition][point]`, N directions) into the tasks of a call, in
/// (condition, tile) order. The lengths must have been checked.
pub(super) fn split<'a, const N: usize>(
    out: &'a mut [f64],
    jac: &'a mut [f64],
    n_grid: usize,
) -> Vec<Task<'a, N>> {
    let n_rows = out.len() / n_grid;
    let mut rows: Vec<_> = jac
        .chunks_mut(n_rows * n_grid)
        .map(|d| d.chunks_mut(n_grid).flat_map(|row| row.chunks_mut(TILE)))
        .collect();
    let mut tasks = Vec::with_capacity(n_rows * n_grid.div_ceil(TILE));
    for (condition, row) in out.chunks_mut(n_grid).enumerate() {
        for (t, out) in row.chunks_mut(TILE).enumerate() {
            let jac = std::array::from_fn(|d| {
                rows[d]
                    .next()
                    .expect("the Jacobian has a tile for every tile of the values")
            });
            tasks.push(Task {
                condition,
                start: t * TILE,
                out,
                jac,
            });
        }
    }
    tasks
}

impl LineByLine {
    /// The lines whose window can reach a grid point in `grid` (sorted, non-empty): the line
    /// at ν₀ reaches ν when ν₀ − W ≤ ν < ν₀ + W.
    fn candidate_lines(&self, grid: &[f64]) -> Range<usize> {
        let w = self.options.cutoff;
        let (first, last) = (grid[0], grid[grid.len() - 1]);
        let lo = self.nu.partition_point(|&nu| nu + w <= first);
        let hi = self.nu.partition_point(|&nu| nu - w <= last);
        lo..hi.max(lo)
    }

    /// The grid indices in a line's window: ν₀ − W ≤ ν < ν₀ + W.
    fn window(&self, grid: &[f64], nu0: f64) -> Range<usize> {
        let w = self.options.cutoff;
        let a = grid.partition_point(|&nu| nu < nu0 - w);
        let b = grid.partition_point(|&nu| nu < nu0 + w);
        a..b.max(a)
    }

    /// The line-state input of condition `c`, and its partition ratios by species.
    fn condition<'a>(
        &self,
        call: &'a Call<'_>,
        c: usize,
    ) -> (StateCondition<f64>, &'a [PartitionRatio]) {
        let condition = call.conditions[c];
        let n = self.species.len();
        let sc = StateCondition {
            temperature: condition.temperature,
            pressure: condition.pressure,
            vmr: condition.vmr,
        };
        (sc, &call.ratios[c * n..(c + 1) * n])
    }

    /// The values task: σ at the task's grid points. Its slice of `out` is overwritten.
    pub(super) fn values_task(&self, call: &Call<'_>, task: Task<'_, 0>) {
        let Task {
            condition,
            start,
            out,
            ..
        } = task;
        out.fill(0.0);
        if out.is_empty() {
            return;
        }
        let grid = &call.grid[start..start + out.len()];
        let (sc, ratios) = self.condition(call, condition);
        for line in &self.lines[self.candidate_lines(grid)] {
            let window = self.window(grid, line.params.nu);
            if window.is_empty() {
                continue;
            }
            let lq = ratios[line.species].log_q_ratio;
            let q = line_shape(&sc, &line.params, &line.constants, lq);
            let p = LineProfile::new(line.params.nu, line_shift(&sc, &line.params), &q);
            profile::add_values(
                &grid[window.clone()],
                &p,
                self.options.tier,
                &mut out[window],
            );
        }
    }
}
````

- [ ] **Step 5: Write `cross_section`, its validation and the naive-sum test**

The naive-sum unit test evaluates every line at every point with no tiles or line selection, in sorted order, with the same per-term arithmetic, and requires bitwise equality: it checks the selection, the windows at the grid edges, and the tiling (5 000 points, 3 tiles). Apply:

In `absrbrs/src/engine/mod.rs`, replace

````rust
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::faddeeva::Tier;
use crate::lines::{self, LineList};
use crate::partition::PartitionFunction;
use crate::state::{LineConstants, LineParameters, T_REF};
````

with

````rust
mod tile;

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use rayon::ThreadPool;
use rayon::prelude::*;

pub use tile::TILE;

use crate::faddeeva::Tier;
use crate::lines::{self, LineList};
use crate::partition::PartitionFunction;
use crate::state::{LineConstants, LineParameters, PartitionRatio, T_REF};
````

In `absrbrs/src/engine/mod.rs`, replace

````rust
#[allow(dead_code)] // read by the cross-section paths (Task 2)
struct Species
````

with

````rust
struct Species
````

In `absrbrs/src/engine/mod.rs`, replace

````rust
#[allow(dead_code)] // read by the cross-section paths (Task 2)
struct EngineLine
````

with

````rust
struct EngineLine
````

In `absrbrs/src/engine/mod.rs`, replace

````rust
#[allow(dead_code)] // `partition` and `nu` are read by the cross-section paths (Task 2)
pub struct LineByLine
````

with

````rust
pub struct LineByLine
````

In `absrbrs/src/engine/mod.rs`, replace (the end of the `impl LineByLine` block)

````rust
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }
}
````

with

````rust
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    /// Cross sections σ (m²/molecule) at every grid point for every condition, into `out`,
    /// row-major `[condition][grid point]` (`out.len()` = `conditions.len() · grid.len()`).
    /// `out` is overwritten.
    ///
    /// `grid` is in cm⁻¹, finite and strictly increasing (it need not be uniform).
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidInput`] if the grid is not finite and strictly increasing, if a
    ///   condition is invalid (see [`Condition`]), or if `out` has the wrong length.
    /// - [`Error::OutsideTable`] if a temperature is outside an isotopologue's partition
    ///   function (the first in condition order, then isotopologue order), and
    ///   [`Error::InvalidInput`] if a partition function returns a value that is not finite
    ///   (or a Q that is not positive).
    ///
    /// The (condition, tile) tasks run on `pool`, or serially for `None`; the results are
    /// bitwise identical either way, for any number of threads.
    ///
    /// On error, `out` is left unchanged.
    pub fn cross_section(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        out: &mut [f64],
        pool: Option<&ThreadPool>,
    ) -> Result<()> {
        let ratios = self.prepare(grid, conditions, out.len())?;
        if grid.is_empty() || conditions.is_empty() {
            return Ok(());
        }
        let call = tile::Call {
            grid,
            conditions,
            ratios: &ratios,
        };
        let tasks = tile::split::<0>(out, &mut [], grid.len());
        run(pool, tasks, |task| self.values_task(&call, task));
        Ok(())
    }

    /// Validates the inputs of a call (the grid, the conditions and the length of `out`) and
    /// returns the partition ratios of every (condition, isotopologue).
    fn prepare(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        out_len: usize,
    ) -> Result<Vec<PartitionRatio>> {
        validate_grid(grid)?;
        validate_conditions(conditions)?;
        check_len("out", out_len, &[conditions.len(), grid.len()])?;
        self.partition_ratios(conditions)
    }

    /// ln(Q(T_ref)/Q(T)) and d ln Q/dT for every (condition, isotopologue), row-major.
    fn partition_ratios(&self, conditions: &[Condition]) -> Result<Vec<PartitionRatio>> {
        let mut ratios = Vec::with_capacity(conditions.len() * self.species.len());
        for condition in conditions {
            let t = condition.temperature;
            for s in &self.species {
                let v = self.partition.evaluate(s.molecule, s.isotopologue, t)?;
                if !(v.q.is_finite() && v.q > 0.0 && v.dlnq_dt.is_finite()) {
                    return Err(Error::InvalidInput(format!(
                        "the partition function of molecule {}, isotopologue {} returned \
                         Q = {}, d ln Q/dT = {} at {t} K; they must be finite and Q positive",
                        s.molecule, s.isotopologue, v.q, v.dlnq_dt
                    )));
                }
                ratios.push(PartitionRatio {
                    log_q_ratio: s.ln_q_ref - v.q.ln(),
                    dlnq_dt: v.dlnq_dt,
                });
            }
        }
        Ok(ratios)
    }
}

/// Runs `f` on every task: on `pool`, or in order on this thread for `None`. Each task writes
/// only its own slices, so the order does not change the results.
fn run<T: Send>(pool: Option<&ThreadPool>, tasks: Vec<T>, f: impl Fn(T) + Send + Sync) {
    match pool {
        None => tasks.into_iter().for_each(f),
        Some(pool) => pool.install(|| tasks.into_par_iter().for_each(f)),
    }
}

/// `InvalidInput` unless `grid` is finite and strictly increasing.
fn validate_grid(grid: &[f64]) -> Result<()> {
    for (i, &nu) in grid.iter().enumerate() {
        if !nu.is_finite() {
            return Err(Error::InvalidInput(format!(
                "the wavenumber grid is not finite: {nu} at index {i}"
            )));
        }
        if i > 0 && grid[i - 1] >= nu {
            return Err(Error::InvalidInput(format!(
                "the wavenumber grid is not strictly increasing: {} then {nu} at index {i}",
                grid[i - 1]
            )));
        }
    }
    Ok(())
}

/// `InvalidInput` unless every condition has T > 0, p ≥ 0 and 0 ≤ VMR ≤ 1, all finite.
fn validate_conditions(conditions: &[Condition]) -> Result<()> {
    for (k, c) in conditions.iter().enumerate() {
        let problem = if !(c.temperature.is_finite() && c.temperature > 0.0) {
            format!(
                "temperature {} K must be finite and positive",
                c.temperature
            )
        } else if !(c.pressure.is_finite() && c.pressure >= 0.0) {
            format!("pressure {} Pa must be finite and non-negative", c.pressure)
        } else if !(0.0..=1.0).contains(&c.vmr) {
            format!("vmr {} must be between 0 and 1", c.vmr)
        } else {
            continue;
        };
        return Err(Error::InvalidInput(format!("condition {k}: {problem}")));
    }
    Ok(())
}

/// `InvalidInput` unless a buffer of `len` values matches the product of `dims`.
fn check_len(what: &str, len: usize, dims: &[usize]) -> Result<()> {
    let expected = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    if expected == Some(len) {
        return Ok(());
    }
    let shape = dims
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(" × ");
    Err(Error::InvalidInput(format!(
        "{what} has {len} values, but the shape {shape} needs {}",
        expected.map_or("more than usize::MAX".to_owned(), |n| n.to_string())
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::faddeeva;
    use crate::lines::LineColumns;
    use crate::partition::tips2021;
    use crate::profile::LineProfile;
    use crate::state::{StateCondition, line_shape, line_shift};

    /// 40 lines of two CO₂ isotopologues and H₂O between 960 and 1040 cm⁻¹, on a grid from 980
    /// to 1020 cm⁻¹: with W = 5 some windows straddle the grid's edges, and some lines lie
    /// outside the grid but within W of it, or just beyond W.
    fn list() -> LineList {
        let n = 40;
        let pick = |k: usize, v: &[f64]| v[k % v.len()];
        LineList::from_columns(LineColumns {
            molecule: (0..n).map(|k| [2, 2, 1][k % 3]).collect(),
            isotopologue: (0..n).map(|k| [1, 2, 1][k % 3]).collect(),
            nu: (0..n)
                .map(|k| 960.0 + 2.0 * k as f64 + 0.37 * (k % 3) as f64)
                .collect(),
            s_ref: (0..n)
                .map(|k| pick(k, &[1e-20, 3e-22, 2e-21, 5e-23]))
                .collect(),
            e_lower: (0..n)
                .map(|k| pick(k, &[100.0, 500.0, 0.0, 1500.0]))
                .collect(),
            gamma_air: (0..n).map(|k| pick(k, &[0.07, 0.065, 0.09])).collect(),
            gamma_self: (0..n).map(|k| pick(k, &[0.09, 0.4, 0.085])).collect(),
            n_air: (0..n).map(|k| pick(k, &[0.75, 0.7, 0.68])).collect(),
            delta_air: (0..n).map(|k| pick(k, &[-0.002, 0.0, -0.01])).collect(),
            n_self: Some((0..n).map(|k| pick(k, &[0.7, f64::NAN])).collect()),
            delta_self: Some(
                (0..n)
                    .map(|k| pick(k, &[f64::NAN, -0.004, -0.02]))
                    .collect(),
            ),
            deltap_air: Some((0..n).map(|k| pick(k, &[0.0, 1e-5])).collect()),
        })
        .unwrap()
    }

    /// 5 000 points from 980 to 1020 cm⁻¹, with a spacing that varies (so that the tiles
    /// cover different widths).
    fn grid() -> Vec<f64> {
        (0..5000)
            .map(|i| {
                let s = i as f64 / 4999.0;
                980.0 + 40.0 * (s + 0.05 * (std::f64::consts::PI * s).sin())
            })
            .collect()
    }

    const CONDITIONS: [Condition; 4] = [
        Condition::new(296.0, 101_325.0, 0.01),
        Condition::new(220.0, 5000.0, 0.0),
        Condition::new(1000.0, 0.0, 1.0),
        Condition::new(150.0, 2e5, 0.5),
    ];

    /// σ at one point by a naive sum over every line, in sorted order, without tiles or line
    /// selection.
    fn naive(lbl: &LineByLine, c: &Condition, nu: f64) -> f64 {
        let sc = StateCondition {
            temperature: c.temperature,
            pressure: c.pressure,
            vmr: c.vmr,
        };
        let w = lbl.options.cutoff;
        let mut sigma = 0.0;
        for line in &lbl.lines {
            let nu0 = line.params.nu;
            if !(nu0 - w <= nu && nu < nu0 + w) {
                continue;
            }
            let s = lbl.species[line.species];
            let value = lbl
                .partition
                .evaluate(s.molecule, s.isotopologue, c.temperature);
            let log_q_ratio = s.ln_q_ref - value.unwrap().q.ln();
            let q = line_shape(&sc, &line.params, &line.constants, log_q_ratio);
            let p = LineProfile::new(nu0, line_shift(&sc, &line.params), &q);
            sigma += p.amplitude * faddeeva::kernel(p.x(nu), p.y, lbl.options.tier).k;
        }
        sigma
    }

    #[test]
    fn values_equal_a_naive_sum_bitwise() {
        let grid = grid();
        for tier in [Tier::Fast, Tier::Accurate] {
            let options = Options::default().with_tier(tier).with_cutoff(5.0);
            let lbl = LineByLine::new(&list(), tips2021(), options).unwrap();
            let mut out = vec![f64::NAN; CONDITIONS.len() * grid.len()];
            lbl.cross_section(&grid, &CONDITIONS, &mut out, None)
                .unwrap();
            for (c, row) in CONDITIONS.iter().zip(out.chunks(grid.len())) {
                for (i, (&nu, &v)) in grid.iter().zip(row).enumerate() {
                    let expected = naive(&lbl, c, nu);
                    assert_eq!(
                        v.to_bits(),
                        expected.to_bits(),
                        "{tier:?}, {c:?}, ν[{i}] = {nu}"
                    );
                }
            }
        }
    }
}
````

In `absrbrs/src/lib.rs`, replace

````rust
pub mod partition;
mod state;
````

with

````rust
pub mod partition;
mod profile;
mod state;
````

In `absrbrs/src/lib.rs`, replace

````rust
pub use engine::{Condition, LineByLine, Options, State};
````

with

````rust
pub use engine::{Condition, LineByLine, Options, State, TILE};
````

Run: `cargo test -p absrbrs --lib engine && cargo test -p absrbrs --test engine`
Expected: PASS (1 unit test; 14 integration tests).

- [ ] **Step 6: Run every check**

Run:
```bash
cargo fmt --all
cargo test -p absrbrs
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p absrbrs --no-deps --document-private-items
cargo +1.85.0 check --workspace --lib
```
Expected: all pass, with no warnings. `cargo +1.85.0 check` confirms rayon resolves for the MSRV.

- [ ] **Step 7: Commit**

```bash
git add Cargo.toml Cargo.lock absrbrs/Cargo.toml absrbrs/src/lib.rs absrbrs/src/engine/mod.rs absrbrs/src/engine/tile.rs \
    absrbrs/src/profile/mod.rs absrbrs/src/state/mod.rs absrbrs/tests/engine.rs docs/plans/phase-1a-followups.md
git commit -m "feat(engine): cross-section values on (condition, tile) tasks

Windows [nu0 - W, nu0 + W) on the unshifted centre, binary-searched per tile;
line state computed inside each task; x formed as ((nu - nu0) - shift)/sigma_D.

Dependency audit: rayon 1.12 (MIT OR Apache-2.0), with rayon-core, crossbeam-deque,
crossbeam-epoch, crossbeam-utils and either. No advisories on osv.dev for the
locked versions; actively maintained; needed for the Option<&ThreadPool> API of
spec 4.3 (std has no work-stealing pool).

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 3: Arb brute-force cross sections

**Files:**
- Create: `reference/absrbrs_reference/generators/cross_section.py`, `reference/tests/test_cross_section.py`, `absrbrs/tests/cross_section_reference.rs`
- Modify: `reference/absrbrs_reference/generators/__init__.py`, `reference/absrbrs_reference/generators/line_state.py` (accept exact rationals and Arb balls)
- Generate: `reference/data/cross_section.jsonl` (6 records, about 0.9 MB) and the `cross_section.jsonl` entry of `reference/data/manifest.json`

**Interfaces:**
- Consumes: `absrbrs_reference.generators.line_state.{line_shape, exact, FIELDS}`, `absrbrs_reference.records.{record, nearest_double}`; in Rust, `LineByLine::{new, cross_section}` (Task 2), `absrbrs::partition::{PartitionFunction, PartitionValue}` and `tests/common::{load, Record}`.
- Produces:
  - `cross_section.generate() -> (512, records)`, one record per condition, case `condition=<k>`; inputs `temperature`, `pressure`, `vmr`, `cutoff` (5.0), `grid` (201 doubles, 995 to 1005), `lines` (each with `molecule`, `isotopologue`, the ten fields, `null` for absent, and `mass`) and `partition` (per isotopologue: `molecule`, `isotopologue`, `q_ref` = Q(296 K), `q` = Q(T), `dlnq_dt`); outputs `values`, `d_temperature`, `d_pressure`, `d_vmr`, `scale_temperature`, `scale_pressure`, `scale_vmr`;
  - `cross_section.lines()`, `cross_section.partition_values(T)`, `cross_section.evaluate(lines, condition, partition) -> dict[str, list[arb]]` and `cross_section.kernel(x, y) -> (K, K_x, K_y)` for the reference tests;
  - in `absrbrs/tests/cross_section_reference.rs`: `RecordPartition` (a `PartitionFunction` returning a record's Q values) and `setup(&Record) -> (LineList, RecordPartition, Vec<f64>, Condition)`, which Task 4 reuses.

The reference is independent of the Rust code in everything but the input doubles:
- q comes from the existing Arb `line_state.line_shape` (exact SI constants, exact rationals);
- the window test is made in Python float arithmetic, `nu0 - w <= nu < nu0 + w`, which is the same IEEE operation as the engine's, so both select the same terms (the generator places lines exactly at the edges: line 3's window ends at the first grid point and excludes it, line 4's starts at the last grid point and includes it);
- K, K_x and K_y come from w = exp(−z²) erfc(−iz) and w′ = −2zw + 2i/√π in Arb, at doubling precision until K is resolved to 2⁻¹²⁰ relative and w′ to 2⁻¹²⁰ of |w′|;
- the state derivatives of q are central differences in Arb at 512 bits with a step of 2⁻⁸⁰ (relative to T, to max(p, 1000 Pa), absolute for VMR): truncation about 2⁻¹⁶⁰, far below the stored precision; the derivative of ln(Q(296)/Q(T)) is −d ln Q/dT, from the record's input;
- the partition values are made up from Q(T) = Q(296)·(T/296)ⁿ (rounded to doubles), because the reference must not depend on TIPS: the Rust test serves them through `RecordPartition`.

This task checks the values only (Accurate ≤ 1e-12, Fast ≤ 1e-6 relative). Task 4 checks the derivatives against the same file.

- [ ] **Step 1: Let the Arb line state take perturbed states**

In `reference/absrbrs_reference/generators/line_state.py`, replace

````python
def line_shape(
    temperature: float,
    pressure: float,
    vmr: float,
    line: dict[str, float | None],
    log_q_ratio: float,
    mass: float,
) -> dict[str, arb]:
    """q as Arb balls at the current working precision."""
````

with

````python
def line_shape(
    temperature: float | Fraction,
    pressure: float | Fraction,
    vmr: float | Fraction,
    line: dict[str, float | None],
    log_q_ratio: float | arb,
    mass: float,
) -> dict[str, arb]:
    """q as Arb balls at the current working precision. The state and ``log_q_ratio`` may be
    exact rationals or Arb balls as well as doubles (the cross-section generator perturbs them).
    """
````

In `reference/absrbrs_reference/generators/line_state.py`, replace

````python
    intensity = exact(log_q_ratio).exp() * boltz * stim
````

with

````python
    lq = log_q_ratio if isinstance(log_q_ratio, arb) else exact(log_q_ratio)
    intensity = lq.exp() * boltz * stim
````

Run: `uv run --locked --directory reference python -m absrbrs_reference generate --only line_state && git status --short reference/data`
Expected: no change to `reference/data/line_state.jsonl` (the doubles path is unchanged).

- [ ] **Step 2: Write the reference tests**

Create `reference/tests/test_cross_section.py`:

````python
"""The cross-section reference: tight balls, the windows, and identities of the derivatives."""

from flint import arb, ctx

from absrbrs_reference.generators import cross_section as cs


def test_records_cover_the_conditions_and_are_tight():
    bits, records = cs.generate()
    assert bits == 512
    assert len(records) == len(cs.CONDITIONS) == 6
    for r in records:
        assert len(r["inputs"]["grid"]) == 201
        for name, out in r["outputs"].items():
            assert len(out["hi"]) == 201, name
            for hi, err in zip(out["hi"], out["err"], strict=True):
                assert err <= 2.0**-100 * abs(hi) or (hi == 0 and err < 1e-100), name


def test_windows_at_the_grid_edges():
    lines = cs.lines()
    partition = cs.partition_values(296.0)
    condition = cs.CONDITIONS[0]
    # Line 3's window [985, 995) ends at the first grid point, which it excludes; line 5's
    # starts beyond the grid.
    for k in (3, 5):
        values = cs.evaluate([lines[k]], condition, partition)["values"]
        assert all(v == 0 for v in values), k
    # Line 4's window [1005, 1015) starts at the last grid point, which it includes.
    values = cs.evaluate([lines[4]], condition, partition)["values"]
    assert all(v == 0 for v in values[:-1]) and values[-1] > 0
    # Line 0's window [995, 1005) holds every grid point but the last.
    values = cs.evaluate([lines[0]], condition, partition)["values"]
    assert all(v > 0 for v in values[:-1]) and values[-1] == 0


def test_derivative_scales_bound_the_derivatives_and_vanish_with_pressure():
    _, records = cs.generate()
    for r in records:
        for s in cs.STATES:
            d, scale = r["outputs"][f"d_{s}"], r["outputs"][f"scale_{s}"]
            assert all(abs(a) <= b for a, b in zip(d["hi"], scale["hi"], strict=True))
    # At p = 0 the line state does not depend on the VMR.
    at_zero_pressure = next(r for r in records if r["inputs"]["pressure"] == 0.0)
    assert all(v == 0 for v in at_zero_pressure["outputs"]["d_vmr"]["hi"])


def test_kernel_at_the_centre():
    with ctx.workprec(256):
        k, k_x, k_y = cs.kernel(arb(0), arb(0))
        assert abs(k - 1) < arb(2) ** -120
        assert k_x == 0 or abs(k_x) < arb(2) ** -120
        # K_y(0, 0) = −2/√π.
        assert abs(k_y + 2 / arb.pi().sqrt()) < arb(2) ** -120
````

Run: `uv run --locked --directory reference python -m pytest -q tests/test_cross_section.py`
Expected: FAIL (`cannot import name 'cross_section'`).

- [ ] **Step 3: Write the generator and register it**

Create `reference/absrbrs_reference/generators/cross_section.py`:

````python
"""Brute-force cross sections σ(ν) and their state derivatives for small synthetic line lists.

σ(ν) = Σ A·K(x, y) over the lines whose window holds ν (ν₀ − W ≤ ν < ν₀ + W, ν₀ the unshifted
centre), with q = (A, ν₀′, σ_D, y) from `line_state.line_shape`, x = (ν − ν₀′)/σ_D and
K = Re w(x + iy), w(z) = exp(−z²) erfc(−iz). The window test is made in double arithmetic, as
the engine makes it, so that both select the same terms.

The state derivatives are ∂σ/∂θ = Σ [∂A·K + A·K_x·∂x + A·K_y·∂y] with ∂x = −(∂ν₀′ + x·∂σ_D)/σ_D,
K_x = Re w′ and K_y = −Im w′ (w′ = −2zw + 2i/√π, formed in Arb). The derivatives of q are
central differences in Arb with a step of 2^-80 (relative to T, to max(p, 1000 Pa), and
absolute for VMR) at 512 bits: their truncation error is about 2^-160 relative, far below the
stored precision. The partition function enters through its values only: Q(296 K), Q(T) and
d ln Q/dT are inputs of each record (doubles), as the engine receives them; ln(Q(296)/Q(T)) at
T ± h is ln(Q(296)/Q(T)) ∓ h·d ln Q/dT.

For the Fast-tier derivative bound, each derivative also carries its scale, the sum over the
lines of |∂A·K| + |A·K_x·∂x| + |A·K_y·∂y| at each point.

One record per condition (case ``condition=<k>``), each with the whole grid, the lines, the
cutoff and the partition values as inputs, and ``values``, ``d_<state>`` and ``scale_<state>``
(state = temperature, pressure, vmr) as outputs over the grid.
"""

from __future__ import annotations

from fractions import Fraction

from flint import acb, arb, ctx

from absrbrs_reference.generators import line_state
from absrbrs_reference.records import nearest_double, record

PRECISION_BITS = 512
#: Every stored component is resolved to this many bits, relative to K for the values and to
#: |w′| for the kernel derivatives (the error metrics of spec §6.2).
TARGET_BITS = 120
MAX_BITS = 8192
STEP = Fraction(1, 2**80)

CUTOFF = 5.0
#: 995, 995.05, …, 1005 cm⁻¹ (201 points, both edges exact).
GRID = [995.0] + [995.0 + 0.05 * k for k in range(1, 200)] + [1005.0]

#: Isotopologue masses (g/mol) as in absrbrs's isotopologue table, and the partition model
#: Q(T) = Q(296 K)·(T/296 K)^n used to make up the partition values.
ISOTOPOLOGUES = {
    (2, 1): {"mass": 43.98983, "q_ref": 286.09382, "n": 1.0},
    (2, 2): {"mass": 44.993185, "q_ref": 576.64, "n": 1.0},
    (1, 1): {"mass": 18.010565, "q_ref": 174.5813, "n": 1.5},
}

#: (molecule, isotopologue, ν₀, S_ref, E″, γ_air, γ_self, n_air, n_self, δ_air, δ′_air, δ_self).
#: With W = 5 on the grid [995, 1005]: line 0 fills the grid but for its last point; lines 1
#: and 2 straddle the upper and lower edges; line 3's window ends exactly at the first point
#: (excluded) and line 4's starts exactly at the last point (included); line 5's starts just
#: beyond the grid. Line 1 has no n_self or δ_self, and line 2 has a δ′_air.
LINES = [
    (2, 1, 1000.0, 1e-20, 100.0, 0.07, 0.09, 0.75, 0.7, -0.002, 0.0, -0.003),
    (2, 2, 1001.3, 3e-22, 500.0, 0.065, 0.085, 0.7, None, -0.003, 0.0, None),
    (1, 1, 997.55, 2e-21, 300.0, 0.09, 0.4, 0.68, 0.6, -0.01, 2e-5, -0.02),
    (2, 1, 990.0, 5e-21, 50.0, 0.072, 0.093, 0.74, None, 0.0, 0.0, None),
    (1, 1, 1010.0, 7e-21, 1200.0, 0.08, 0.35, 0.65, 0.55, -0.005, 0.0, None),
    (2, 1, 1010.05, 4e-20, 0.0, 0.06, 0.08, 0.72, 0.7, -0.001, 0.0, -0.002),
]
COLUMNS = ("molecule", "isotopologue", *line_state.FIELDS)

#: (T K, p Pa, VMR): the reference temperature, p = 0, VMR = 0 and 1, low and high T.
CONDITIONS = [
    (296.0, 101325.0, 0.01),
    (296.0, 0.0, 0.5),
    (220.0, 5000.0, 0.0),
    (250.0, 30000.0, 1.0),
    (150.0, 101325.0, 0.2),
    (1000.0, 50000.0, 0.05),
]
STATES = ("temperature", "pressure", "vmr")


def partition_values(temperature: float) -> list[dict]:
    """Q(296 K), Q(T) and d ln Q/dT of every isotopologue, as doubles (the records' inputs)."""
    out = []
    with ctx.workprec(PRECISION_BITS):
        for (m, i), iso in sorted(ISOTOPOLOGUES.items()):
            ratio = line_state.exact(temperature) / 296
            q = line_state.exact(iso["q_ref"]) * ratio ** line_state.exact(iso["n"])
            out.append(
                {
                    "molecule": m,
                    "isotopologue": i,
                    "q_ref": iso["q_ref"],
                    "q": nearest_double(q),
                    "dlnq_dt": nearest_double(line_state.exact(iso["n"]) / temperature),
                }
            )
    return out


def kernel(x: arb, y: arb) -> tuple[arb, arb, arb]:
    """(K, K_x, K_y) at x + iy, each resolved to TARGET_BITS (see the module docs)."""
    bits = PRECISION_BITS
    while bits <= MAX_BITS:
        with ctx.workprec(bits):
            z = acb(x, y)
            w = (-(z * z)).exp() * (-acb(0, 1) * z).erfc()
            dw = -2 * z * w + 2 * acb(0, 1) / arb.pi().sqrt()
            k, k_x, k_y = w.real, dw.real, -dw.imag
            scale = abs(dw).mid()
            tol = arb(2) ** -TARGET_BITS
            if k.rad() <= abs(k.mid()) * tol and max(k_x.rad(), k_y.rad()) <= scale * tol:
                return k, k_x, k_y
        bits *= 2
    raise ArithmeticError(f"K({x.str(10)}, {y.str(10)}) not resolved by {MAX_BITS} bits")


def lines() -> list[dict]:
    """The line list, one dict per line (the columns, and the isotopologue's mass)."""
    out = [dict(zip(COLUMNS, values, strict=True)) for values in LINES]
    for line in out:
        line["mass"] = ISOTOPOLOGUES[(line["molecule"], line["isotopologue"])]["mass"]
    return out


def shape_at(
    t: Fraction,
    p: Fraction,
    vmr: Fraction,
    line: dict,
    lq: arb,
    dlq: arb,
    delta: tuple[Fraction, Fraction, Fraction],
) -> dict:
    """q at (T, p, VMR) + delta, where ln(Q(296)/Q(T)) is ``lq`` and d ln Q/dT is ``dlq``."""
    dt, dp, dx = delta
    lq_t = lq - dlq * line_state.exact(dt)
    return line_state.line_shape(t + dt, p + dp, vmr + dx, line, lq_t, line["mass"])


def evaluate(
    lines: list[dict], condition: tuple[float, float, float], partition: list[dict]
) -> dict[str, list[arb]]:
    """σ, ∂σ/∂θ and the derivative scales on GRID (see the module docs)."""
    t, p, vmr = (Fraction(v) for v in condition)
    n = len(GRID)
    out = {"values": [arb(0)] * n}
    out.update({f"d_{s}": [arb(0)] * n for s in STATES})
    out.update({f"scale_{s}": [arb(0)] * n for s in STATES})
    steps = {"temperature": t * STEP, "pressure": max(p, Fraction(1000)) * STEP, "vmr": STEP}
    with ctx.workprec(PRECISION_BITS):
        for line in lines:
            key = (line["molecule"], line["isotopologue"])
            pv = next(v for v in partition if (v["molecule"], v["isotopologue"]) == key)
            lq = (line_state.exact(pv["q_ref"]) / line_state.exact(pv["q"])).log()
            dlq = line_state.exact(pv["dlnq_dt"])

            q = shape_at(t, p, vmr, line, lq, dlq, (Fraction(0),) * 3)
            dq = {}
            for k, s in enumerate(STATES):
                h = steps[s]
                delta = tuple(h if j == k else Fraction(0) for j in range(3))
                plus = shape_at(t, p, vmr, line, lq, dlq, delta)
                minus = shape_at(t, p, vmr, line, lq, dlq, tuple(-d for d in delta))
                two_h = 2 * line_state.exact(h)
                dq[s] = {name: (plus[name] - minus[name]) / two_h for name in q}
            for i, nu in enumerate(GRID):
                # The window test in double arithmetic, as the engine makes it.
                if not (line["nu"] - CUTOFF <= nu < line["nu"] + CUTOFF):
                    continue
                x = (line_state.exact(nu) - q["centre"]) / q["doppler_width"]
                kk, k_x, k_y = kernel(x, q["y"])
                a = q["amplitude"]
                out["values"][i] += a * kk
                for s in STATES:
                    d = dq[s]
                    dx = -(d["centre"] + x * d["doppler_width"]) / q["doppler_width"]
                    terms = (d["amplitude"] * kk, a * k_x * dx, a * k_y * d["y"])
                    out[f"d_{s}"][i] += terms[0] + terms[1] + terms[2]
                    out[f"scale_{s}"][i] += abs(terms[0]) + abs(terms[1]) + abs(terms[2])
    return out


def generate() -> tuple[int, list[dict]]:
    records = []
    line_list = lines()
    for k, condition in enumerate(CONDITIONS):
        partition = partition_values(condition[0])
        inputs = {
            "temperature": condition[0],
            "pressure": condition[1],
            "vmr": condition[2],
            "cutoff": CUTOFF,
            "grid": GRID,
            "lines": line_list,
            "partition": partition,
        }
        outputs = evaluate(line_list, condition, partition)
        records.append(
            record("cross_section", f"condition={k}", inputs, outputs, label="certified")
        )
    return PRECISION_BITS, records
````

In `reference/absrbrs_reference/generators/__init__.py`, replace

````python
from absrbrs_reference.generators import faddeeva, line_state, weideman
````

with

````python
from absrbrs_reference.generators import cross_section, faddeeva, line_state, weideman
````

In `reference/absrbrs_reference/generators/__init__.py`, replace

````python
GENERATORS: dict[str, Generator] = {
````

with

````python
GENERATORS: dict[str, Generator] = {
    "cross_section": cross_section.generate,
````

Generate the data (a few seconds; prints `cross_section.jsonl: 6 records`):

```bash
uv run --locked --directory reference python -m absrbrs_reference generate --only cross_section
```

Run:
```bash
uv run --locked --directory reference python -m pytest -q
cp reference/data/cross_section.jsonl /tmp/cross_section.jsonl
uv run --locked --directory reference python -m absrbrs_reference generate --only cross_section
cmp /tmp/cross_section.jsonl reference/data/cross_section.jsonl && echo identical
```
Expected: 94 tests pass; the regeneration prints `identical` (the data are reproducible).

- [ ] **Step 4: Write the Rust test of the values**

Create `absrbrs/tests/cross_section_reference.rs`:

````rust
//! Cross sections against brute-force Arb sums (reference/data/cross_section.jsonl): six
//! synthetic lines of CO₂ and H₂O on a 201-point grid with W = 5 cm⁻¹, at six conditions.

mod common;

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineList, isotopologue};
use absrbrs::partition::{PartitionFunction, PartitionValue};
use absrbrs::{Condition, Error, LineByLine, Options};
use common::{Record, load};

/// The partition values of one record: Q(296 K), and Q and d ln Q/dT at its temperature.
struct RecordPartition {
    temperature: f64,
    /// (molecule, isotopologue, Q(296), Q(T), d ln Q/dT).
    values: Vec<(u16, u16, f64, f64, f64)>,
}

impl PartitionFunction for RecordPartition {
    fn evaluate(
        &self,
        molecule: u16,
        isotopologue: u16,
        temperature: f64,
    ) -> absrbrs::Result<PartitionValue> {
        let &(_, _, q_ref, q, dlnq_dt) = self
            .values
            .iter()
            .find(|v| (v.0, v.1) == (molecule, isotopologue))
            .ok_or(Error::MissingPartitionFunction {
                molecule,
                isotopologue,
            })?;
        if temperature == self.temperature {
            Ok(PartitionValue { q, dlnq_dt })
        } else if temperature == 296.0 {
            Ok(PartitionValue { q: q_ref, dlnq_dt })
        } else {
            Err(Error::OutsideTable {
                molecule,
                isotopologue,
                temperature,
            })
        }
    }
}

fn number(v: &serde_json::Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

/// A record's line list, partition values, grid and condition.
fn setup(r: &Record) -> (LineList, RecordPartition, Vec<f64>, Condition) {
    let lines = r.inputs["lines"].as_array().unwrap();
    let column = |name: &str| -> Vec<f64> { lines.iter().map(|l| number(&l[name])).collect() };
    // `null` is an absent optional field (NaN in a column).
    let optional = |name: &str| -> Option<Vec<f64>> {
        Some(
            lines
                .iter()
                .map(|l| l[name].as_f64().unwrap_or(f64::NAN))
                .collect(),
        )
    };
    let ids = |name: &str| -> Vec<u16> {
        lines
            .iter()
            .map(|l| l[name].as_u64().unwrap() as u16)
            .collect()
    };
    for l in lines {
        let (m, i) = (
            l["molecule"].as_u64().unwrap(),
            l["isotopologue"].as_u64().unwrap(),
        );
        let mass = isotopologue(m as u16, i as u16).unwrap().mass;
        assert_eq!(mass, number(&l["mass"]), "the generator's mass of {m}_{i}");
    }
    let list = LineList::from_columns(LineColumns {
        molecule: ids("molecule"),
        isotopologue: ids("isotopologue"),
        nu: column("nu"),
        s_ref: column("s_ref"),
        e_lower: column("e_lower"),
        gamma_air: column("gamma_air"),
        gamma_self: column("gamma_self"),
        n_air: column("n_air"),
        delta_air: column("delta_air"),
        n_self: optional("n_self"),
        delta_self: optional("delta_self"),
        deltap_air: Some(column("deltap_air")),
    })
    .unwrap();
    let temperature = r.input_f64("temperature");
    let partition = RecordPartition {
        temperature,
        values: r.inputs["partition"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| {
                (
                    v["molecule"].as_u64().unwrap() as u16,
                    v["isotopologue"].as_u64().unwrap() as u16,
                    number(&v["q_ref"]),
                    number(&v["q"]),
                    number(&v["dlnq_dt"]),
                )
            })
            .collect(),
    };
    let condition = Condition::new(temperature, r.input_f64("pressure"), r.input_f64("vmr"));
    (list, partition, r.input_f64s("grid"), condition)
}

/// The largest relative error of the values of `tier` over every record; points whose true σ
/// is below the smallest normal double must be non-negative and below 1e-300.
fn worst_value_error(tier: Tier) -> f64 {
    let records = load("cross_section.jsonl");
    assert_eq!(records.len(), 6);
    let mut worst = 0.0f64;
    for r in &records {
        let (list, partition, grid, condition) = setup(r);
        let options = Options::default()
            .with_tier(tier)
            .with_cutoff(r.input_f64("cutoff"));
        let lbl = LineByLine::new(&list, partition, options).unwrap();
        let mut sigma = vec![0.0; grid.len()];
        lbl.cross_section(&grid, &[condition], &mut sigma, None)
            .unwrap();
        let reference = r.output("values");
        for (i, &v) in sigma.iter().enumerate() {
            let (hi, lo) = (reference.hi[i], reference.lo[i]);
            if hi < f64::MIN_POSITIVE {
                assert!((0.0..1e-300).contains(&v), "{}: σ[{i}] = {v:e}", r.case);
                continue;
            }
            let err = ((v - hi) - lo).abs() / hi;
            worst = worst.max(if err.is_nan() { f64::INFINITY } else { err });
        }
    }
    worst
}

#[test]
fn accurate_values_match_arb() {
    let worst = worst_value_error(Tier::Accurate);
    eprintln!("Accurate values vs Arb: worst relative error {worst:e}");
    assert!(worst <= 1e-12, "{worst:e}");
}

/// Every line's contribution is positive, so the kernel's value bound carries over to the sum.
#[test]
fn fast_values_meet_the_kernel_bound() {
    let worst = worst_value_error(Tier::Fast);
    eprintln!("Fast values vs Arb: worst relative error {worst:e}");
    assert!(worst <= 1e-6, "{worst:e}");
}
````

Run: `cargo test -p absrbrs --test cross_section_reference -- --nocapture`
Expected: PASS, printing `Accurate values vs Arb: worst relative error 1.1e-14` and `Fast values vs Arb: worst relative error 3.9e-7` (or close). If the Accurate error is near 3e-12, x is being formed from ν₀′: check Task 2's `LineProfile::x`.

- [ ] **Step 5: Run every check**

Run:
```bash
cargo fmt --all && uv run --locked ruff format .
cargo test -p absrbrs
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
uv run --locked ruff check . && uv run --locked ruff format --check .
uv run --locked --directory reference python -m pytest -q
uv run --locked --directory reference python -m absrbrs_reference generate && git status --short reference/data
```
Expected: all pass; the full regeneration changes nothing beyond this task's new file and manifest entry.

- [ ] **Step 6: Commit**

```bash
git add reference/absrbrs_reference/generators/cross_section.py reference/absrbrs_reference/generators/__init__.py \
    reference/absrbrs_reference/generators/line_state.py reference/tests/test_cross_section.py \
    reference/data/cross_section.jsonl reference/data/manifest.json absrbrs/tests/cross_section_reference.rs
git commit -m "test(reference): brute-force Arb cross sections and their state derivatives

Six synthetic CO2 and H2O lines, windows at both grid edges, six conditions
(p = 0, VMR = 0 and 1, 150 K, 1000 K). The Rust test checks the values:
Accurate <= 1e-12, Fast <= 1e-6.

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 4: The state Jacobian

**Files:**
- Modify: `absrbrs/src/profile/mod.rs`, `absrbrs/src/engine/tile.rs`, `absrbrs/src/engine/mod.rs`, `absrbrs/src/state/mod.rs`, `absrbrs/src/state/jacobian.rs`
- Test: `absrbrs/tests/engine.rs` (finite differences, monomorphized rows, multi-condition calls, arguments and shapes, buffers unchanged on error), `absrbrs/tests/cross_section_reference.rs` (Arb derivatives)
- Modify (reference): `reference/absrbrs_reference/generators/cross_section.py` (the |w′|-based `scale_*` and the hard-spot bands), `reference/tests/test_cross_section.py`; regenerate `reference/data/cross_section.jsonl` and its manifest entry

**Interfaces:**
- Consumes: Task 2's `tile::{Call, Task, split}`, `LineProfile`, `run`, `prepare`, `check_len`; `state::{line_shape_state_jacobian, StateJacobian, LineShape}`; Task 3's `setup` and `RecordPartition`.
- Produces, public: `pub fn LineByLine::cross_section_state_jacobian(&self, grid: &[f64], conditions: &[Condition], states: &[State], out: &mut [f64], jac: &mut [f64], pool: Option<&rayon::ThreadPool>) -> Result<()>`, with `jac` row-major `[direction][condition][grid point]` in the order of `states`.
- Produces, crate-private: `profile::Coefficients` with `Coefficients::new(q: &LineShape<f64>, dq: &LineShape<f64>)`; `profile::add_values_and_derivatives::<N>(grid, p, &[Coefficients; N], tier, out, &mut [&mut [f64]; N])`; `LineByLine::jacobian_task::<N>(&self, call, states: &[State; N], task: Task<N>)` and `jacobian_tasks::<N>`; `tile::pick(&StateJacobian, State) -> &LineShape<f64>`.

- The coefficients follow the design: a = ∂A/∂θ, b = −A(∂ν₀′/∂θ)/σ_D, c = −A(∂σ_D/∂θ)/σ_D, d = A ∂y/∂θ, and each point adds a·K + (b + c·x)·K_x + d·K_y, with the same x as the value. The directions are independent loops over the same triplet, so a direction's row does not depend on which others are requested, and the values equal the values path's bitwise (both use the same K).
- Dispatch: `states` of length 1, 2 and 3 call `jacobian_tasks::<1>`, `<2>` and `<3>`; an empty `states` runs the values tasks (and `jac` must be empty); a repeated direction is `InvalidInput`.
- **Error metrics** (the design's "relative to the largest |value| of that row where the true value is near zero" is read as follows, and recorded in the follow-ups):
  - values: relative to σ at each point (σ > 0), 1e-12 (Accurate) and 1e-6 (Fast), as in Task 3;
  - derivatives, both tiers: |∂σ − ref| ≤ tol · max(S_θ, 10⁻³ · max over the row of S_θ), with the term scale S_θ = Σ_lines (|a K| + (|b + c x| + |d|)·|w′(z)|) at the point (the `scale_*` outputs) and tol = 1e-12 (Accurate), 1e-5 (Fast). The kernel tiers bound the errors of K_x and K_y relative to |w′| (spec §6.2), not to |K_x|, |K_y| or the sum, so S_θ is the scale their bounds imply: the per-line terms can cancel (∂σ/∂T near 296 K: there max(|ref|, 10⁻³ of the row's largest |ref|), the metric first planned, failed at 1.3e-11 for an error of 1.9e-15 of the terms), and K_y crosses zero (near |x| ≈ 0.92 at small y, where a per-term scale |d K_y| failed the Fast bound at 1.3e-5). The floor keeps the far wings from dividing by a vanishing scale;
  - where the scale is exactly zero (∂σ/∂VMR at p = 0, and beyond every window), the derivative must be exactly zero.
  - The Accurate kernel forms w′ = −2zw + 2i/√π for |z| < 6, which cancels for roughly 3 < |z| < 6 (spec §6.1 says not to) and loses digits in K_y (2.4e-13 relative to K_y at x ≈ −3.0, y ≈ 4.49). It meets the bound above; its replacement, and a strict two-part bound, are phase 1d (see the Task 9 follow-ups).
  - The reference grid (631 points) samples the hard spots: 5.5 ≲ |z| ≲ 6.5 for line 0 at 220 K and 5000 Pa (condition 2), every 2.5e-5 cm⁻¹; 0.85 ≲ |x| ≲ 1.0 at 10 Pa (condition 6), every 5e-6 cm⁻¹; and |ν − 1000| from 0.0058 to 0.0068 (|x| ≈ 5.2–6.1, just inside |z| = 6) for conditions 6 and 7, every 1e-5 cm⁻¹ — including the review's points ν = 1000.00365, 999.998965, 999.993472, 999.993778 and 1000.006216.
  Measured: Accurate 8.9e-13 (condition 7, ∂σ/∂p, ν = 1000.006216, |x| ≈ 5.9; 8.8e-13 at ν = 999.993472 in condition 6; a finer sweep in review found 9.2e-13 at 220 K, 500 Pa, ν = 1000.00572). **The margin to the 1e-12 bound is only about 1.1×:** any kernel change in Tasks 6–7 must rerun `accurate_state_derivatives_match_arb`, and the phase 1d kernel fix removes the limit. Fast 4.2e-7 (condition 6, ∂σ/∂p, ν = 1000).
- **Finite differences** (Accurate tier): Richardson extrapolation of central differences, (4D(h/2) − D(h))/3, with h = 0.01 K, 10⁻³·p and 10⁻³ in VMR; the same max(|∂σ|, 10⁻³ of the row) metric at 1e-8 (measured 3.0e-9). The temperatures are not integers: TIPS-2021 is a cubic Hermite interpolant on a 1 K grid, only C¹ at the nodes, and at a node the central differences lose their order (measured: 3e-7 at T = 296.0 against 8e-11 at 296.3). Do not move the conditions onto nodes.

- [ ] **Step 1: Write the failing tests**

In `absrbrs/tests/engine.rs`, replace

````rust
use absrbrs::{Condition, Error, LineByLine, Options};
````

with

````rust
use absrbrs::{Condition, Error, LineByLine, Options, State};
````

Append to `absrbrs/tests/engine.rs`:

````rust
/// σ and the Jacobian for `states` (rows `[direction][condition][point]`).
fn jacobian(
    lbl: &LineByLine,
    grid: &[f64],
    conditions: &[Condition],
    states: &[State],
) -> absrbrs::Result<(Vec<f64>, Vec<f64>)> {
    let n = grid.len() * conditions.len();
    let (mut out, mut jac) = (vec![f64::NAN; n], vec![f64::NAN; n * states.len()]);
    lbl.cross_section_state_jacobian(grid, conditions, states, &mut out, &mut jac, None)?;
    Ok((out, jac))
}

/// 3 000 points from 990 to 1015 cm⁻¹, nonuniform: the lines of `lines()` and their wings.
fn grid() -> Vec<f64> {
    (0..3000)
        .map(|i| {
            let s = f64::from(i) / 2999.0;
            990.0 + 25.0 * s + 0.4 * (3.0 * s).sin()
        })
        .collect()
}

const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];

/// Every direction against Richardson-extrapolated central differences of the values, on the
/// Accurate tier. The error at each point is measured relative to max(|∂σ/∂θ|, 10⁻³ × the
/// row's largest |∂σ/∂θ|), so that zero crossings of the derivative are not divided by zero.
#[test]
fn state_jacobian_matches_richardson_finite_differences() {
    let options = Options::default().with_tier(Tier::Accurate);
    let lbl = LineByLine::new(&lines(), tips2021(), options).unwrap();
    let grid = grid();
    // TIPS-2021 is a cubic Hermite interpolant on a 1 K grid, C¹ only: each temperature keeps
    // T ± 2h inside one interval, where the differences converge at their full order.
    let conditions = [
        Condition::new(296.3, 101_325.0, 0.3),
        Condition::new(220.7, 5000.0, 0.5),
        Condition::new(150.4, 2e5, 0.2),
        Condition::new(999.6, 1000.0, 0.7),
    ];
    let mut worst = 0.0f64;
    for c in conditions {
        let (_, jac) = jacobian(&lbl, &grid, &[c], &STATES).unwrap();
        for (k, state) in STATES.iter().enumerate() {
            let (h, step): (f64, fn(&mut Condition, f64)) = match state {
                State::Temperature => (0.01, |c, h| c.temperature += h),
                State::Pressure => (1e-3 * c.pressure, |c, h| c.pressure += h),
                _ => (1e-3, |c, h| c.vmr += h),
            };
            let at = |h: f64| {
                let mut shifted = c;
                step(&mut shifted, h);
                values(&lbl, &grid, &[shifted]).unwrap()
            };
            let central = |h: f64| -> Vec<f64> {
                let (p, m) = (at(h), at(-h));
                p.iter().zip(&m).map(|(p, m)| (p - m) / (2.0 * h)).collect()
            };
            let (d1, d2) = (central(h), central(h / 2.0));
            let row = &jac[k * grid.len()..(k + 1) * grid.len()];
            let largest = row.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for i in 0..grid.len() {
                let fd = (4.0 * d2[i] - d1[i]) / 3.0;
                let err = (row[i] - fd).abs() / row[i].abs().max(1e-3 * largest);
                assert!(err <= 1e-8, "{c:?}, {state:?}, ν = {}: {err:e}", grid[i]);
                worst = worst.max(err);
            }
        }
    }
    eprintln!("state Jacobian vs Richardson differences: worst {worst:e}");
}

#[test]
fn fewer_directions_give_the_same_rows_bitwise() {
    let grid = grid();
    let conditions = [AIR, Condition::new(230.0, 2e4, 0.4)];
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl =
            LineByLine::new(&lines(), tips2021(), Options::default().with_tier(tier)).unwrap();
        let n = grid.len() * conditions.len();
        let sigma = values(&lbl, &grid, &conditions).unwrap();
        let (out, all) = jacobian(&lbl, &grid, &conditions, &STATES).unwrap();
        assert_eq!(out, sigma, "{tier:?}: the values of the two paths");
        let row = |s: State| {
            let k = STATES.iter().position(|&t| t == s).unwrap();
            &all[k * n..(k + 1) * n]
        };
        let subsets: [&[State]; 7] = [
            &[State::Temperature],
            &[State::Pressure],
            &[State::Vmr],
            &[State::Vmr, State::Temperature],
            &[State::Pressure, State::Vmr],
            &[State::Temperature, State::Pressure],
            &[State::Vmr, State::Pressure, State::Temperature],
        ];
        for states in subsets {
            let (out, jac) = jacobian(&lbl, &grid, &conditions, states).unwrap();
            assert_eq!(out, sigma, "{tier:?}, {states:?}: values");
            for (k, &s) in states.iter().enumerate() {
                assert_eq!(
                    &jac[k * n..(k + 1) * n],
                    row(s),
                    "{tier:?}, {states:?}: {s:?}"
                );
            }
        }
        let (out, jac) = jacobian(&lbl, &grid, &conditions, &[]).unwrap();
        assert!(out == sigma && jac.is_empty());
    }
}

#[test]
fn jacobian_arguments_are_checked() {
    let lbl = LineByLine::new(&lines(), tips2021(), Options::default()).unwrap();
    let repeated = [State::Pressure, State::Temperature, State::Pressure];
    invalid(
        jacobian(&lbl, &[1000.0], &[AIR], &repeated),
        "Pressure is requested twice",
    );
    let (mut out, mut jac) = (vec![0.0; 2], vec![0.0; 3]);
    invalid(
        lbl.cross_section_state_jacobian(
            &[1000.0, 1001.0],
            &[AIR],
            &STATES,
            &mut out,
            &mut jac,
            None,
        ),
        "jac has 3 values, but the shape 3 × 1 × 2 needs 6",
    );
}

/// A call over several conditions gives, row for row, the results of one call per condition,
/// bitwise (the grid spans two tiles).
#[test]
fn a_multi_condition_jacobian_equals_per_condition_calls_bitwise() {
    let grid = grid();
    let conditions = [
        AIR,
        Condition::new(230.0, 2e4, 0.4),
        Condition::new(296.0, 0.0, 0.5),
        Condition::new(999.6, 1000.0, 0.7),
    ];
    let (n, m) = (grid.len(), conditions.len());
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl =
            LineByLine::new(&lines(), tips2021(), Options::default().with_tier(tier)).unwrap();
        for states in [&STATES[..], &[State::Vmr, State::Temperature]] {
            let (out, jac) = jacobian(&lbl, &grid, &conditions, states).unwrap();
            for (j, &c) in conditions.iter().enumerate() {
                let (one, one_jac) = jacobian(&lbl, &grid, &[c], states).unwrap();
                assert_eq!(
                    &out[j * n..(j + 1) * n],
                    one,
                    "{tier:?}, condition {j}: values"
                );
                for (k, s) in states.iter().enumerate() {
                    assert_eq!(
                        &jac[(k * m + j) * n..(k * m + j + 1) * n],
                        &one_jac[k * n..(k + 1) * n],
                        "{tier:?}, condition {j}: {s:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn jacobian_shapes_with_empty_states_grids_and_conditions() {
    let lbl = LineByLine::new(&lines(), tips2021(), Options::default()).unwrap();
    // No directions: `jac` must be empty.
    let (mut out, mut jac) = (vec![0.0; 1], vec![0.0; 1]);
    invalid(
        lbl.cross_section_state_jacobian(&[1000.0], &[AIR], &[], &mut out, &mut jac, None),
        "jac has 1 values, but the shape 0 × 1 × 1 needs 0",
    );
    // An empty grid, or no conditions, with directions: both buffers are empty.
    let (out, jac) = jacobian(&lbl, &[], &[AIR], &STATES).unwrap();
    assert!(out.is_empty() && jac.is_empty());
    let (out, jac) = jacobian(&lbl, &[1000.0], &[], &STATES).unwrap();
    assert!(out.is_empty() && jac.is_empty());
    let mut jac = vec![0.0; 3];
    invalid(
        lbl.cross_section_state_jacobian(&[], &[AIR], &STATES, &mut [], &mut jac, None),
        "jac has 3 values, but the shape 3 × 1 × 0 needs 0",
    );
}

#[test]
fn jacobian_buffers_are_unchanged_on_error() {
    // O₃ (molecule 3) is tabulated up to 1000 K.
    let lbl = LineByLine::new(&one_line(3, 1), tips2021(), Options::default()).unwrap();
    let hot = Condition::new(1500.0, 1e5, 0.0);
    // (grid, conditions, states, out.len(), jac.len()), one error each.
    type Case<'a> = (&'a [f64], &'a [Condition], &'a [State], usize, usize);
    let cases: [Case; 5] = [
        (&[1000.0], &[AIR], &[State::Vmr, State::Vmr], 1, 2),
        (&[1000.0], &[AIR], &STATES, 1, 2),
        (&[1000.0], &[AIR], &STATES, 2, 3),
        (&[1001.0, 1000.0], &[AIR], &STATES, 2, 6),
        (&[1000.0], &[AIR, hot], &STATES, 2, 6),
    ];
    for (grid, conditions, states, n_out, n_jac) in cases {
        let (mut out, mut jac) = (vec![7.0; n_out], vec![7.0; n_jac]);
        let result =
            lbl.cross_section_state_jacobian(grid, conditions, states, &mut out, &mut jac, None);
        assert!(result.is_err(), "{grid:?}, {conditions:?}, {states:?}");
        assert!(out.iter().chain(&jac).all(|&v| v == 7.0), "{result:?}");
    }
}
````

In `absrbrs/tests/cross_section_reference.rs`, replace

````rust
use absrbrs::{Condition, Error, LineByLine, Options};
````

with

````rust
use absrbrs::{Condition, Error, LineByLine, Options, State};
````

Append to `absrbrs/tests/cross_section_reference.rs`:

````rust
const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];
const NAMES: [&str; 3] = ["temperature", "pressure", "vmr"];

/// The largest derivative error of `tier` over every record and direction, with where it
/// occurs, measured against the reference's term scale
/// S_θ = Σ_lines |a·K| + (|b + c·x| + |d|)·|w′| (spec §6.4's coefficients):
/// |∂σ/∂θ − ref| / max(S_θ, 10⁻³ × the row's largest S_θ). Also the largest error against S_θ
/// alone, without the floor.
///
/// The kernel specs (spec §6.2) bound the error of K relative to K and the errors of K_x and
/// K_y relative to |w′|, not to |K_x| or |K_y| separately (K_y crosses zero, for example near
/// |x| ≈ 0.92 at small y). A kernel meeting its spec therefore errs in ∂σ/∂θ by at most about
/// its tolerance times S_θ, however much the terms cancel: S_θ is the scale the kernel bounds
/// imply, where max(|∂σ/∂θ|, a floor) is not. The floor, 10⁻³ of the row's largest S_θ, keeps
/// the far wings, where S_θ approaches the underflow range, from dividing by a vanishing scale.
///
/// Where S_θ is exactly zero (∂σ/∂VMR at p = 0, and every direction beyond every window) the
/// derivative must be exactly zero. The values of the Jacobian path must equal those of the
/// values path bitwise.
fn worst_derivative_error(tier: Tier) -> Worst {
    let mut worst = Worst::default();
    for r in &load("cross_section.jsonl") {
        let (list, partition, grid, condition) = setup(r);
        let options = Options::default()
            .with_tier(tier)
            .with_cutoff(r.input_f64("cutoff"));
        let lbl = LineByLine::new(&list, partition, options).unwrap();
        let n = grid.len();
        let (mut sigma, mut out, mut jac) = (vec![0.0; n], vec![0.0; n], vec![0.0; 3 * n]);
        lbl.cross_section(&grid, &[condition], &mut sigma, None)
            .unwrap();
        lbl.cross_section_state_jacobian(&grid, &[condition], &STATES, &mut out, &mut jac, None)
            .unwrap();
        assert_eq!(out, sigma, "{}: the values of the two paths", r.case);
        let mut case = Worst::default();
        for (k, name) in NAMES.iter().enumerate() {
            let reference = r.output(&format!("d_{name}"));
            let scale = r.output(&format!("scale_{name}"));
            let largest = scale.hi.iter().fold(0.0f64, |m, &v| m.max(v));
            for i in 0..n {
                let v = jac[k * n + i];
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

/// The worst error of [`worst_derivative_error`], where it occurs, and the worst without the
/// floor.
#[derive(Default)]
struct Worst {
    error: f64,
    at: String,
    unfloored: f64,
}

/// The Accurate tier to 1e-12 of the term scale. Its kernel meets 2e-12 of |w′| in the
/// derivatives (spec §6.2), but it forms w′ = −2zw + 2i/√π for |z| < 6, an identity that
/// cancels for roughly 3 < |z| < 6 (spec §6.1 says not to): there K_y loses digits (at x ≈ −3.0,
/// y ≈ 4.49, 2.4e-13 relative to K_y and 1e-13 of |w′|, where the Fast tier is at 2e-16). This
/// is the known limit of the tier, deferred to phase 1d.
///
/// The loss is largest just inside |z| = 6 at small and moderate y, on ∂σ/∂p: the worst here is
/// 8.9e-13 (condition 7, 260 K and 300 Pa, ν = 1000.006216, |x| ≈ 5.9), sampled by the grid's
/// band at |x| ≈ 5.2–6.1 of conditions 6 and 7; a finer sweep in review found 9.2e-13 at 220 K,
/// 500 Pa, ν = 1000.00572. The margin to the bound is therefore only about 1.1×. Any change to
/// the kernels (Tasks 6 and 7) must rerun this test; the phase 1d kernel fix removes the limit.
#[test]
fn accurate_state_derivatives_match_arb() {
    let w = worst_derivative_error(Tier::Accurate);
    eprintln!(
        "Accurate derivatives vs Arb: worst {:e} at {} ({:e} without the floor)",
        w.error, w.at, w.unfloored
    );
    assert!(w.error <= 1e-12, "{:e} at {}", w.error, w.at);
}

/// The Fast tier to 1e-5 of the term scale, its kernel's derivative bound relative to |w′|
/// (spec §6.2), sampled near the zero of K_y at |x| ≈ 0.92, y ≈ 0.006 in condition 6.
#[test]
fn fast_state_derivatives_meet_the_kernel_bound() {
    let w = worst_derivative_error(Tier::Fast);
    eprintln!(
        "Fast derivatives vs Arb: worst {:e} at {} ({:e} without the floor)",
        w.error, w.at, w.unfloored
    );
    assert!(w.error <= 1e-5, "{:e} at {}", w.error, w.at);
}
````

Run: `cargo test -p absrbrs --test engine --test cross_section_reference`
Expected: FAIL to compile (`no method named cross_section_state_jacobian`).

- [ ] **Step 2: The coefficient form in the profile layer**

Append to `absrbrs/src/profile/mod.rs`:

````rust
/// The coefficients of one line's derivative with respect to one state direction θ (spec
/// §6.4, without the pedestal term): ∂σ/∂θ = a·K + (b + c·x)·K_x + d·K_y, with a = ∂A/∂θ,
/// b = −A (∂ν₀′/∂θ)/σ_D, c = −A (∂σ_D/∂θ)/σ_D and d = A ∂y/∂θ.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Coefficients {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
}

impl Coefficients {
    /// The coefficients for q and its derivative `dq` with respect to θ.
    pub(crate) fn new(q: &LineShape<f64>, dq: &LineShape<f64>) -> Coefficients {
        let inv_width = 1.0 / q.doppler_width;
        Coefficients {
            a: dq.amplitude,
            b: -q.amplitude * dq.centre * inv_width,
            c: -q.amplitude * dq.doppler_width * inv_width,
            d: q.amplitude * dq.y,
        }
    }
}

/// Adds A·K(xᵢ, y) to `out[i]`, and a·K + (b + c·xᵢ)·K_x + d·K_y to `jac[k][i]` for each of the
/// N directions, at each grid point `grid[i]` (every slice has the length of `grid`). The
/// directions are independent, so the result for one direction does not depend on N.
pub(crate) fn add_values_and_derivatives<const N: usize>(
    grid: &[f64],
    p: &LineProfile,
    coefficients: &[Coefficients; N],
    tier: Tier,
    out: &mut [f64],
    jac: &mut [&mut [f64]; N],
) {
    for (i, (o, &nu)) in out.iter_mut().zip(grid).enumerate() {
        let x = p.x(nu);
        let k = faddeeva::kernel(x, p.y, tier);
        *o += p.amplitude * k.k;
        for (row, c) in jac.iter_mut().zip(coefficients) {
            row[i] += c.a * k.k + (c.b + c.c * x) * k.k_x + c.d * k.k_y;
        }
    }
}
````

- [ ] **Step 3: The Jacobian tasks and the public method**

Replace `absrbrs/src/engine/tile.rs` with (new: the `State` and Jacobian imports, `pick` and `jacobian_task`):

````rust
//! The tasks of a call. Each task is one (condition, tile) pair: it selects its lines, computes
//! their line state and accumulates their profiles into the tile's slices of the outputs, in
//! sorted-ν₀ order. Every grid point therefore sums the same terms in the same order, whatever
//! the tiling and the thread count.

use std::ops::Range;

use super::{Condition, LineByLine, State};
use crate::profile::{self, Coefficients, LineProfile};
use crate::state::{
    LineShape, PartitionRatio, StateCondition, StateJacobian, line_shape,
    line_shape_state_jacobian, line_shift,
};

/// The number of grid points in a tile (the last tile of each row may be shorter): each task
/// of a call is one (condition, tile) pair. A constant, independent of the thread count, so the
/// work decomposition is fixed; the results do not depend on it.
pub const TILE: usize = 2048;

/// The inputs shared by every task of one call.
pub(super) struct Call<'a> {
    pub grid: &'a [f64],
    pub conditions: &'a [Condition],
    /// ln(Q(T_ref)/Q(T)) and d ln Q/dT, `[condition][species]`, row-major.
    pub ratios: &'a [PartitionRatio],
}

/// One task: condition `condition`, grid points `start..start + out.len()`, and the matching
/// slices of the N Jacobian rows.
pub(super) struct Task<'a, const N: usize> {
    pub condition: usize,
    pub start: usize,
    pub out: &'a mut [f64],
    pub jac: [&'a mut [f64]; N],
}

/// Splits `out` (`[condition][point]`, rows of `n_grid` > 0 points) and `jac`
/// (`[direction][condition][point]`, N directions) into the tasks of a call, in
/// (condition, tile) order. The lengths must have been checked.
pub(super) fn split<'a, const N: usize>(
    out: &'a mut [f64],
    jac: &'a mut [f64],
    n_grid: usize,
) -> Vec<Task<'a, N>> {
    let n_rows = out.len() / n_grid;
    let mut rows: Vec<_> = jac
        .chunks_mut(n_rows * n_grid)
        .map(|d| d.chunks_mut(n_grid).flat_map(|row| row.chunks_mut(TILE)))
        .collect();
    let mut tasks = Vec::with_capacity(n_rows * n_grid.div_ceil(TILE));
    for (condition, row) in out.chunks_mut(n_grid).enumerate() {
        for (t, out) in row.chunks_mut(TILE).enumerate() {
            let jac = std::array::from_fn(|d| {
                rows[d]
                    .next()
                    .expect("the Jacobian has a tile for every tile of the values")
            });
            tasks.push(Task {
                condition,
                start: t * TILE,
                out,
                jac,
            });
        }
    }
    tasks
}

/// The derivative of q with respect to `state`.
fn pick(jacobian: &StateJacobian, state: State) -> &LineShape<f64> {
    match state {
        State::Temperature => &jacobian.temperature,
        State::Pressure => &jacobian.pressure,
        State::Vmr => &jacobian.vmr,
    }
}

impl LineByLine {
    /// The lines whose window can reach a grid point in `grid` (sorted, non-empty): the line
    /// at ν₀ reaches ν when ν₀ − W ≤ ν < ν₀ + W.
    fn candidate_lines(&self, grid: &[f64]) -> Range<usize> {
        let w = self.options.cutoff;
        let (first, last) = (grid[0], grid[grid.len() - 1]);
        let lo = self.nu.partition_point(|&nu| nu + w <= first);
        let hi = self.nu.partition_point(|&nu| nu - w <= last);
        lo..hi.max(lo)
    }

    /// The grid indices in a line's window: ν₀ − W ≤ ν < ν₀ + W.
    fn window(&self, grid: &[f64], nu0: f64) -> Range<usize> {
        let w = self.options.cutoff;
        let a = grid.partition_point(|&nu| nu < nu0 - w);
        let b = grid.partition_point(|&nu| nu < nu0 + w);
        a..b.max(a)
    }

    /// The line-state input of condition `c`, and its partition ratios by species.
    fn condition<'a>(
        &self,
        call: &'a Call<'_>,
        c: usize,
    ) -> (StateCondition<f64>, &'a [PartitionRatio]) {
        let condition = call.conditions[c];
        let n = self.species.len();
        let sc = StateCondition {
            temperature: condition.temperature,
            pressure: condition.pressure,
            vmr: condition.vmr,
        };
        (sc, &call.ratios[c * n..(c + 1) * n])
    }

    /// The values task: σ at the task's grid points. Its slice of `out` is overwritten.
    pub(super) fn values_task(&self, call: &Call<'_>, task: Task<'_, 0>) {
        let Task {
            condition,
            start,
            out,
            ..
        } = task;
        out.fill(0.0);
        if out.is_empty() {
            return;
        }
        let grid = &call.grid[start..start + out.len()];
        let (sc, ratios) = self.condition(call, condition);
        for line in &self.lines[self.candidate_lines(grid)] {
            let window = self.window(grid, line.params.nu);
            if window.is_empty() {
                continue;
            }
            let lq = ratios[line.species].log_q_ratio;
            let q = line_shape(&sc, &line.params, &line.constants, lq);
            let p = LineProfile::new(line.params.nu, line_shift(&sc, &line.params), &q);
            profile::add_values(
                &grid[window.clone()],
                &p,
                self.options.tier,
                &mut out[window],
            );
        }
    }

    /// The Jacobian task: σ and ∂σ/∂θ for the N directions `states` at the task's grid
    /// points. Its slices of `out` and of the Jacobian are overwritten.
    pub(super) fn jacobian_task<const N: usize>(
        &self,
        call: &Call<'_>,
        states: &[State; N],
        task: Task<'_, N>,
    ) {
        let Task {
            condition,
            start,
            out,
            mut jac,
        } = task;
        out.fill(0.0);
        for row in &mut jac {
            row.fill(0.0);
        }
        if out.is_empty() {
            return;
        }
        let grid = &call.grid[start..start + out.len()];
        let (sc, ratios) = self.condition(call, condition);
        for line in &self.lines[self.candidate_lines(grid)] {
            let window = self.window(grid, line.params.nu);
            if window.is_empty() {
                continue;
            }
            let ratio = ratios[line.species];
            let (q, dq) = line_shape_state_jacobian(&sc, &line.params, &line.constants, ratio);
            let coefficients = states.map(|s| Coefficients::new(&q, pick(&dq, s)));
            let p = LineProfile::new(line.params.nu, line_shift(&sc, &line.params), &q);
            let mut rows = jac.each_mut().map(|row| &mut row[window.clone()]);
            profile::add_values_and_derivatives(
                &grid[window.clone()],
                &p,
                &coefficients,
                self.options.tier,
                &mut out[window],
                &mut rows,
            );
        }
    }
}
````

In `absrbrs/src/engine/mod.rs`, replace (insert the Jacobian methods before `prepare`)

````rust
    /// Validates the inputs of a call (the grid, the conditions and the length of `out`) and
````

with

````rust
    /// Cross sections, as [`cross_section`](Self::cross_section), and their derivatives with
    /// respect to the state directions `states`, into `jac`, row-major
    /// `[direction][condition][grid point]` (`jac.len()` = `states.len() · conditions.len() ·
    /// grid.len()`): ∂σ/∂T in m²/(molecule K), ∂σ/∂p in m²/(molecule Pa) and ∂σ/∂VMR in
    /// m²/molecule. Both buffers are overwritten.
    ///
    /// The values equal those of [`cross_section`](Self::cross_section) bitwise, and the row
    /// of each direction does not depend on the other directions requested.
    ///
    /// # Errors
    ///
    /// Those of [`cross_section`](Self::cross_section), and [`Error::InvalidInput`] if a
    /// direction is repeated or `jac` has the wrong length. On error, `out` and `jac` are
    /// left unchanged.
    pub fn cross_section_state_jacobian(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        states: &[State],
        out: &mut [f64],
        jac: &mut [f64],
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
        let ratios = self.prepare(grid, conditions, out.len())?;
        if grid.is_empty() || conditions.is_empty() {
            return Ok(());
        }
        let call = tile::Call {
            grid,
            conditions,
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
                    "at most 3 state directions, not {}",
                    states.len()
                )));
            }
        }
        Ok(())
    }

    /// Every Jacobian task of a call, for N directions.
    fn jacobian_tasks<const N: usize>(
        &self,
        call: &tile::Call<'_>,
        states: &[State; N],
        out: &mut [f64],
        jac: &mut [f64],
        pool: Option<&ThreadPool>,
    ) {
        let tasks = tile::split::<N>(out, jac, call.grid.len());
        run(pool, tasks, |task| self.jacobian_task(call, states, task));
    }

    /// Validates the inputs of a call (the grid, the conditions and the length of `out`) and
````

In `absrbrs/src/state/mod.rs`, replace

````rust
// Nothing outside the tests calls into this module yet; test builds still lint dead code.
#![cfg_attr(not(test), allow(dead_code, unused_imports))] // used by the engine (phase 1c)
````

with

````rust

````

In `absrbrs/src/state/mod.rs`, replace

````rust
pub(crate) use jacobian::{
    PartitionRatio, StateJacobian, line_shape_line_jacobian, line_shape_state_jacobian,
};
````

with

````rust
// The line-parameter Jacobian has no caller outside the tests until phase 1c-ii.
#[cfg(test)]
pub(crate) use jacobian::line_shape_line_jacobian;
pub(crate) use jacobian::{PartitionRatio, StateJacobian, line_shape_state_jacobian};
````

In `absrbrs/src/state/jacobian.rs`, replace

````rust
/// q and its derivatives with respect to every line field, indexed by `LineField as usize`.
pub(crate) fn
````

with

````rust
/// q and its derivatives with respect to every line field, indexed by `LineField as usize`.
#[cfg_attr(not(test), allow(dead_code))] // used by the line-parameter Jacobians (phase 1c-ii)
pub(crate) fn
````

Run:
```bash
cargo test -p absrbrs --test engine --test cross_section_reference -- --nocapture
```
Expected: PASS. The output includes `state Jacobian vs Richardson differences: worst 3.0e-9`, `Accurate derivatives vs Arb: worst 8.9e-13 at condition=7, ∂σ/∂pressure, ν = 1000.006216` and `Fast derivatives vs Arb: worst 4.2e-7 at condition=6, ∂σ/∂pressure, ν = 1000` (or close).

- [ ] **Step 4: Run every check**

Run:
```bash
cargo fmt --all
cargo test -p absrbrs
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p absrbrs --no-deps --document-private-items
```
Expected: all pass, with no warnings.

- [ ] **Step 5: Commit**

```bash
git add absrbrs/src/profile/mod.rs absrbrs/src/engine/tile.rs absrbrs/src/engine/mod.rs absrbrs/src/state/mod.rs \
    absrbrs/src/state/jacobian.rs absrbrs/tests/engine.rs absrbrs/tests/cross_section_reference.rs \
    reference/absrbrs_reference/generators/cross_section.py reference/tests/test_cross_section.py \
    reference/data/cross_section.jsonl reference/data/manifest.json
git commit -m "feat(engine): state Jacobian (T, p, VMR), monomorphized for 1 to 3 directions

Per line: a K + (b + c x) K_x + d K_y. Checked against Richardson differences
(Accurate, 1e-8) and the Arb derivatives (Accurate 1e-12, Fast 1e-5, of the
per-point term scale with |w′|); fewer directions give the same rows bitwise.

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 5: Determinism and invariants

**Files:**
- Create: `absrbrs/tests/engine_properties.rs`
- Modify: `absrbrs/tests/engine.rs`

**Interfaces:**
- Consumes: `LineByLine::{cross_section, cross_section_state_jacobian}` with `Some(&pool)` (Tasks 2 and 4), `absrbrs::TILE`, `LineList::with_column`, `TabulatedPartition`.
- Produces: tests only.

This is the review gate for the determinism claims of the design (§3, §8): no production code changes unless a test fails. What is tested:
- **Thread counts:** values and the full Jacobian on 20 000 points (10 tiles) × 3 conditions, both tiers, at `None` and at 1, 2 and 8 threads: all bitwise equal.
- **Tile placement:** the same quantities on slices of the grid that start at 1, 777, `TILE` − 1 and `TILE` + 5 and end early, compared with the matching slice of the full result: bitwise equal (the tiles fall elsewhere relative to every point).
- **Proptests:** σ is linear in S_ref (exactly for a power of two, to 1e-13 relative otherwise; every term is positive); arbitrary finite inputs, valid or not, never panic; valid but extreme inputs (ν₀ and widths from 10⁻³⁰⁰ to 10³⁰⁰, any T, p and cutoff, with a partition table covering 10⁻³⁰⁰ to 10³⁰⁰ K) never panic. The region-range proptest belongs to Task 7.

If a determinism test fails, the cause is shared state between tasks or a summation order that depends on the tile: fix the code, do not relax the test.

- [ ] **Step 1: Write the determinism tests and the proptests**

In `absrbrs/tests/engine.rs`, replace

````rust
use absrbrs::{Condition, Error, LineByLine, Options, State};
````

with

````rust
use absrbrs::{Condition, Error, LineByLine, Options, State, TILE};
````

Append to `absrbrs/tests/engine.rs`:

````rust
fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

/// σ and the full Jacobian on `pool`.
fn on_pool(
    lbl: &LineByLine,
    grid: &[f64],
    conditions: &[Condition],
    pool: Option<&rayon::ThreadPool>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = grid.len() * conditions.len();
    let mut sigma = vec![f64::NAN; n];
    lbl.cross_section(grid, conditions, &mut sigma, pool)
        .unwrap();
    let (mut out, mut jac) = (vec![f64::NAN; n], vec![f64::NAN; 3 * n]);
    lbl.cross_section_state_jacobian(grid, conditions, &STATES, &mut out, &mut jac, pool)
        .unwrap();
    (sigma, out, jac)
}

/// 20 000 points (10 tiles) from 985 to 1020 cm⁻¹.
fn long_grid() -> Vec<f64> {
    (0..20_000)
        .map(|i| 985.0 + 35.0 * f64::from(i) / 19_999.0)
        .collect()
}

const CONDITIONS: [Condition; 3] = [
    AIR,
    Condition::new(230.0, 2e4, 0.4),
    Condition::new(180.0, 300.0, 1.0),
];

#[test]
fn results_are_bitwise_identical_for_any_thread_count() {
    let grid = long_grid();
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl =
            LineByLine::new(&lines(), tips2021(), Options::default().with_tier(tier)).unwrap();
        let serial = on_pool(&lbl, &grid, &CONDITIONS, None);
        for threads in [1, 2, 8] {
            let parallel = on_pool(&lbl, &grid, &CONDITIONS, Some(&pool(threads)));
            assert!(parallel == serial, "{tier:?}, {threads} threads");
        }
    }
}

/// The tiles start at different grid points when the grid starts elsewhere; every point keeps
/// its value bitwise.
#[test]
fn results_do_not_depend_on_where_the_tiles_fall() {
    let grid = long_grid();
    let lbl = LineByLine::new(&lines(), tips2021(), Options::default()).unwrap();
    let (sigma, _, jac) = on_pool(&lbl, &grid, &CONDITIONS, None);
    let n = grid.len();
    for (start, end) in [
        (1, n),
        (777, n),
        (TILE - 1, n),
        (TILE + 5, n - 3),
        (0, 3 * TILE / 2),
    ] {
        let part = &grid[start..end];
        let m = part.len();
        let (s, _, j) = on_pool(&lbl, part, &CONDITIONS, Some(&pool(2)));
        for c in 0..CONDITIONS.len() {
            assert_eq!(
                s[c * m..(c + 1) * m],
                sigma[c * n + start..c * n + end],
                "σ, {start}"
            );
            for k in 0..3 {
                let (row, full) = (
                    (k * CONDITIONS.len() + c) * m,
                    (k * CONDITIONS.len() + c) * n,
                );
                assert_eq!(
                    j[row..row + m],
                    jac[full + start..full + end],
                    "∂σ, {start}"
                );
            }
        }
    }
}
````

Create `absrbrs/tests/engine_properties.rs`:

````rust
//! Invariants of the engine under random inputs (spec §8.3): σ is linear in S_ref, and no
//! finite input panics.

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList};
use absrbrs::partition::{TabulatedPartition, tips2021};
use absrbrs::{Condition, LineByLine, Options, State};
use proptest::prelude::*;

/// A double of either sign with a magnitude spread over the decades 10^lo to 10^hi.
fn magnitude(lo: f64, hi: f64) -> impl Strategy<Value = f64> {
    (lo..hi).prop_map(|e: f64| 10f64.powf(e))
}

/// Up to 12 CO₂ and H₂O lines between 900 and 1100 cm⁻¹.
fn lines() -> impl Strategy<Value = LineList> {
    prop::collection::vec(
        (
            0usize..3,
            900.0..1100.0f64,
            magnitude(-30.0, -18.0),
            0.0..3000.0f64,
            0.0..0.2f64,
            0.0..0.5f64,
            0.3..1.0f64,
            -0.02..0.02f64,
        ),
        0..12,
    )
    .prop_map(|rows| {
        let iso = [(2, 1), (2, 2), (1, 1)];
        LineList::from_columns(LineColumns {
            molecule: rows.iter().map(|r| iso[r.0].0).collect(),
            isotopologue: rows.iter().map(|r| iso[r.0].1).collect(),
            nu: rows.iter().map(|r| r.1).collect(),
            s_ref: rows.iter().map(|r| r.2).collect(),
            e_lower: rows.iter().map(|r| r.3).collect(),
            gamma_air: rows.iter().map(|r| r.4).collect(),
            gamma_self: rows.iter().map(|r| r.5).collect(),
            n_air: rows.iter().map(|r| r.6).collect(),
            delta_air: rows.iter().map(|r| r.7).collect(),
            ..Default::default()
        })
        .unwrap()
    })
}

/// A sorted grid of up to 300 distinct points in 880 to 1120 cm⁻¹.
fn grid() -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(880.0..1120.0f64, 0..300).prop_map(|mut g| {
        g.sort_by(f64::total_cmp);
        g.dedup();
        g
    })
}

fn condition() -> impl Strategy<Value = Condition> {
    (100.0..1000.0f64, 0.0..2e5f64, 0.0..=1.0f64).prop_map(|(t, p, x)| Condition::new(t, p, x))
}

const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// σ(s·S_ref) = s·σ(S_ref): exactly for a power of two, to rounding otherwise (every term
    /// is positive, so the bound is relative at each point).
    #[test]
    fn values_are_linear_in_s_ref(
        lines in lines(),
        grid in grid(),
        conditions in prop::collection::vec(condition(), 1..4),
        scale in 1e-3..1e3f64,
        power in -20i32..20,
    ) {
        let lbl = LineByLine::new(&lines, tips2021(), Options::default()).unwrap();
        let n = grid.len() * conditions.len();
        let mut base = vec![0.0; n];
        lbl.cross_section(&grid, &conditions, &mut base, None).unwrap();
        let s_ref = lines.column(LineField::SRef).unwrap();
        for (s, exact) in [(scale, false), (2f64.powi(power), true)] {
            let scaled = lines.with_column(LineField::SRef, s_ref.iter().map(|v| v * s).collect())
                .unwrap();
            let lbl = LineByLine::new(&scaled, tips2021(), Options::default()).unwrap();
            let mut out = vec![0.0; n];
            lbl.cross_section(&grid, &conditions, &mut out, None).unwrap();
            for (o, b) in out.iter().zip(&base) {
                if exact {
                    prop_assert_eq!(*o, b * s);
                } else {
                    prop_assert!((o - b * s).abs() <= 1e-13 * b * s, "{} vs {}", o, b * s);
                }
            }
        }
    }

    /// Arbitrary finite inputs, valid or not, give results or errors, never a panic.
    #[test]
    fn finite_inputs_never_panic(
        lines in lines(),
        grid in prop::collection::vec(-1e300..1e300f64, 0..40),
        conditions in prop::collection::vec(
            (-1e300..1e300f64, -1e300..1e300f64, -2.0..2.0f64), 0..4
        ),
        cutoff in magnitude(-300.0, 300.0),
        accurate in any::<bool>(),
        sorted in any::<bool>(),
    ) {
        let mut grid = grid;
        if sorted {
            grid.sort_by(f64::total_cmp);
            grid.dedup();
        }
        let tier = if accurate { Tier::Accurate } else { Tier::Fast };
        let options = Options::default().with_tier(tier).with_cutoff(cutoff);
        let Ok(lbl) = LineByLine::new(&lines, tips2021(), options) else {
            return Ok(());
        };
        let conditions: Vec<Condition> =
            conditions.into_iter().map(|(t, p, x)| Condition::new(t, p, x)).collect();
        let n = grid.len() * conditions.len();
        let (mut out, mut jac) = (vec![0.0; n], vec![0.0; 3 * n]);
        let _ = lbl.cross_section(&grid, &conditions, &mut out, None);
        let _ = lbl.cross_section_state_jacobian(&grid, &conditions, &STATES, &mut out, &mut jac, None);
    }

    /// Valid but extreme inputs (lines anywhere from 10⁻³⁰⁰ to 10³⁰⁰ cm⁻¹, any temperature,
    /// pressure and cutoff, with a partition table that covers every temperature) never panic:
    /// the results may overflow to ∞ or NaN, but the call returns.
    #[test]
    fn extreme_valid_inputs_never_panic(
        nu in prop::collection::vec(magnitude(-300.0, 300.0), 1..6),
        s_ref in magnitude(-300.0, 300.0),
        widths in (magnitude(-300.0, 300.0), magnitude(-300.0, 300.0)),
        n_air in -5.0..5.0f64,
        delta_air in -1e10..1e10f64,
        grid in prop::collection::vec(magnitude(-300.0, 300.0), 1..30),
        t in magnitude(-300.0, 300.0),
        p in magnitude(-300.0, 300.0),
        vmr in 0.0..=1.0f64,
        cutoff in magnitude(-300.0, 300.0),
        accurate in any::<bool>(),
    ) {
        let n = nu.len();
        let lines = LineList::from_columns(LineColumns {
            molecule: vec![2; n],
            isotopologue: vec![1; n],
            nu,
            s_ref: vec![s_ref; n],
            e_lower: vec![100.0; n],
            gamma_air: vec![widths.0; n],
            gamma_self: vec![widths.1; n],
            n_air: vec![n_air; n],
            delta_air: vec![delta_air; n],
            ..Default::default()
        })
        .unwrap();
        let mut table = TabulatedPartition::new();
        table.insert(2, 1, &[1e-300, 1e300], &[1.0, 1e10]).unwrap();
        let tier = if accurate { Tier::Accurate } else { Tier::Fast };
        let options = Options::default().with_tier(tier).with_cutoff(cutoff);
        let lbl = LineByLine::new(&lines, table, options).unwrap();
        let mut grid = grid;
        grid.sort_by(f64::total_cmp);
        grid.dedup();
        let conditions = [Condition::new(t, p, vmr)];
        let m = grid.len();
        let (mut out, mut jac) = (vec![0.0; m], vec![0.0; 3 * m]);
        lbl.cross_section(&grid, &conditions, &mut out, None).unwrap();
        lbl.cross_section_state_jacobian(&grid, &conditions, &STATES, &mut out, &mut jac, None)
            .unwrap();
    }
}
````

Run:
```bash
cargo test -p absrbrs --test engine --test engine_properties
```
Expected: PASS: `results_are_bitwise_identical_for_any_thread_count`, `results_do_not_depend_on_where_the_tiles_fall`, and the three proptests (128 cases each).

- [ ] **Step 2: Run every check**

Run:
```bash
cargo fmt --all
cargo test -p absrbrs
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
```
Expected: all pass, with no warnings.

- [ ] **Step 3: Commit**

```bash
git add absrbrs/tests/engine.rs absrbrs/tests/engine_properties.rs
git commit -m "test(engine): bitwise determinism over thread counts and tile placement; proptests

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 6: The value-only kernel and the benchmarks

**Files:**
- Create: `absrbrs/benches/engine.rs`, `docs/plans/phase-1c-i-followups.md`
- Modify: `absrbrs/src/faddeeva/mod.rs`, `absrbrs/src/faddeeva/cf.rs`, `absrbrs/src/faddeeva/fast/mod.rs`, `absrbrs/src/faddeeva/fast/taylor.rs`, `absrbrs/src/faddeeva/fast/weideman.rs`, `absrbrs/src/faddeeva/accurate/mod.rs`, `absrbrs/src/profile/mod.rs`, `absrbrs/benches/faddeeva.rs`, `absrbrs/Cargo.toml`, `CONTRIBUTING.md`
- Test: `absrbrs/tests/faddeeva_accuracy.rs` (bitwise equality of the value-only kernel)

**Interfaces:**
- Consumes: the Fast-tier regions and formulas of `faddeeva::fast` (`region`, `Region`, `lorentzian`, `humlicek_1`, `cf::{laplace_cf, gauss_cf}`, `taylor::w_and_derivative`, `weideman::w_and_derivative`) and `accurate::w::w`.
- Produces:
  - public `pub fn faddeeva::kernel_value(x: f64, y: f64, tier: Tier) -> f64`: bitwise equal to `faddeeva::kernel(x, y, tier).k` (NaN for y < 0 or NaN);
  - crate-private `fast::k(x: f64, y: f64) -> f64` (x, y ≥ 0), `fast::lorentzian_k(y, r)`, `fast::humlicek_1_k(x, y)`, `cf::laplace_cf_value(z, depth) -> Complex64`, `cf::gauss_cf_value(z, depth) -> Complex64`, `taylor::w(x, y) -> Complex64`, `weideman::w(z) -> Complex64`, `accurate::k(z) -> f64`;
  - `profile::add_values` uses `kernel_value`;
  - the criterion bench `engine` (rows `engine/{o2,co2}/{values,jacobian}/{1,8}t`) and the bench rows `line/{fast,accurate}_value/<window>` in `faddeeva`.

**Which regions are bitwise.** Reading `absrbrs/src/faddeeva/fast/`, every region's value is computed by arithmetic that does not depend on the derivative, so dropping the derivative leaves the value's operations unchanged:
- Lorentzian (depth 0): K = (y/r)·(1/(√π r)), the `s * k` of `lorentzian`, with r = `hypot(x, y)` from `region`.
- Humlíček region I (depth 1): K = y(r² + ½)·(1/(√π|D|²)), the real part of `humlicek_1` with the same a, b and |D|².
- Depths 2, 3, 4: the recurrence for f in `laplace_cf` does not use f′, so `laplace_cf_value` runs it alone and returns the same (i/√π)·f⁻¹.
- Gauss + continued fraction (depth 5): `laplace_cf_value` + exp(−z²), as `gauss_cf`.
- Taylor (order 3): the value sum uses w⁽⁰⁾ … w⁽³⁾ only; `taylor::w` computes those with the same recurrence and sum.
- Weideman 24: the Horner recurrence for p does not use p′.
- Accurate tier: the value is `w::w(z)` in `accurate::w_and_derivative` already; `accurate::k` returns its real part without the derivative.

So every region is "bitwise equal"; none needs the Fast-tier value bound as its own guarantee (the Arb-grid test of the bitwise equality also covers the bound, since `kernel` meets it). Reflection follows `faddeeva::w` exactly: `x < 0 → −x` (so −0.0 stays −0.0) and `y + 0.0`.

**Measure, then decide** (on an otherwise idle machine; record every number in the follow-ups):
1. Value-only kernel: run `cargo bench -p absrbrs --bench faddeeva -- 'line/'` and compare `line/fast_value/<window>` with `line/fast/<window>` for the six windows. Keep the value-only path if every Fast window is at least 10% faster (measured while planning: 39 to 41% faster, 2.6–3.0 against 4.4–4.9 ns per point). Otherwise revert `profile::add_values` to `faddeeva::kernel(p.x(nu), p.y, tier).k` (keep `kernel_value` itself, which is tested and public), and record the numbers.
2. Tile size: run the engine values rows with `TILE` = 2048 (the default), 4096 and 8192 (edit the constant in `absrbrs/src/engine/tile.rs`): `cargo bench -p absrbrs --bench engine -- --quick 'values'`. Change `TILE` only if a candidate is at least 5% faster on both `values/1t` rows and no `values/8t` row is more than 5% slower; otherwise restore 2048. (Planning: all within ±5%; 2048 kept.)
3. The targets: run the whole engine bench twice (`cargo bench -p absrbrs --bench engine -- --save-baseline task6`, then again), take the lower of the two runs per row, and compute
   - the derivative ratio `jacobian/1t ÷ values/1t` per list (target ≤ 1.5);
   - the parallel efficiency `1t ÷ (8 × 8t)` per list and path (target ≥ 80%).
   If the ratio misses, measure the values with the full kernel for the comparison: temporarily change `profile::add_values` to `faddeeva::kernel(p.x(nu), p.y, tier).k`, run `cargo bench -p absrbrs --bench engine -- --quick 'o2/values/1t'` once, and revert. If the efficiency misses, rerun the 8-thread rows alone after two minutes idle (`-- '/8t'`) before recording a miss. Then save the `task6` baseline once more from the final state of this task (`-- --save-baseline task6`), for Task 7.

A missed target is recorded, not hidden: do not drop the value-only kernel to improve the ratio (it makes both paths faster in absolute terms). The planning measurements, which the follow-ups file below records as the expected values, missed the ratio (2.3× and 2.9×; 1.50× against the full-kernel values) and met the efficiency for O₂ (92%, 85%).

The engine bench takes about 15 minutes; it is not run in CI (`cargo clippy --all-targets` compiles it).

- [ ] **Step 1: Write the failing tests of the value-only kernel**

Append to `absrbrs/tests/faddeeva_accuracy.rs`:

````rust
/// `kernel_value` and `kernel(…).k` agree bitwise at (x, y), or are both NaN.
fn same_value(x: f64, y: f64) {
    for tier in [Tier::Fast, Tier::Accurate] {
        let (v, k) = (
            faddeeva::kernel_value(x, y, tier),
            faddeeva::kernel(x, y, tier).k,
        );
        assert!(
            v.to_bits() == k.to_bits() || (v.is_nan() && k.is_nan()),
            "({x}, {y}), {tier:?}: {v:e} vs {k:e}"
        );
    }
}

#[test]
fn kernel_value_equals_the_kernel_bitwise() {
    // The Arb grid (both signs of x), and both sides of every Fast-tier region edge.
    for r in load("faddeeva.jsonl") {
        let y = r.input_f64("y");
        for x in r.input_f64s("x") {
            same_value(x, y);
            same_value(-x, y);
        }
    }
    let next =
        |v: f64, up: bool| f64::from_bits(if up { v.to_bits() + 1 } else { v.to_bits() - 1 });
    for edge in [6.0, 8.0, 9.0, 15.0, 27.0, 50.0, 1750.0] {
        for y in [0.0, 1e-3, 0.01, next(0.01, true), 0.5, 3.0] {
            let x = (edge * edge - y * y).max(0.0).sqrt();
            for x in [next(x, false), x, next(x, true), edge] {
                same_value(x, y);
            }
        }
    }
    for (x, y) in [
        (0.0, 0.0),
        (-0.0, 1.0),
        (2.0, -0.0),
        (1.0, -1e-300),
        (1.0, f64::NAN),
    ] {
        same_value(x, y);
    }
}

proptest::proptest! {
    #![proptest_config(proptest::prelude::ProptestConfig::with_cases(4096))]

    /// Random points over the validated domain, |x| ≤ 10⁸ and y ≤ 10⁶ (with y = 0).
    #[test]
    fn kernel_value_equals_the_kernel_at_random_points(
        ex in -8.0..8.0f64,
        negative in proptest::bool::ANY,
        ey in -30.0..6.0f64,
        zero_y in proptest::bool::weighted(0.1),
    ) {
        let x = if negative { -(10f64.powf(ex)) } else { 10f64.powf(ex) };
        let y = if zero_y { 0.0 } else { 10f64.powf(ey) };
        same_value(x, y);
    }
}
````

Run: `cargo test -p absrbrs --test faddeeva_accuracy kernel_value`
Expected: FAIL to compile (`cannot find function kernel_value`).

- [ ] **Step 2: Write the value-only forms**

In `absrbrs/src/faddeeva/cf.rs`, replace

````rust
/// exp(−z²) plus the continued fraction, and its derivative:
````

with

````rust
/// The value of [`laplace_cf`] alone, with the same arithmetic (so bitwise equal to its w).
pub(crate) fn laplace_cf_value(z: Complex64, depth: u32) -> Complex64 {
    let mut f = z;
    for k in (1..=depth).rev() {
        let a = 0.5 * f64::from(k);
        f = z - a * f.inv();
    }
    I * FRAC_1_SQRT_PI * f.inv()
}

/// The value of [`gauss_cf`] alone, with the same arithmetic (so bitwise equal to its w).
pub(crate) fn gauss_cf_value(z: Complex64, depth: u32) -> Complex64 {
    laplace_cf_value(z, depth) + (-(z * z)).exp()
}

/// exp(−z²) plus the continued fraction, and its derivative:
````

Append to `absrbrs/src/faddeeva/fast/taylor.rs`:

````rust
/// The value w of [`w_and_derivative`] alone, with the same arithmetic (so bitwise equal).
pub(crate) fn w(x: f64, y: f64) -> Complex64 {
    let mut d = [Complex64::new(0.0, 0.0); ORDER + 1];
    d[0] = Complex64::new((-x * x).exp(), accurate::w_im(x));
    d[1] = -2.0 * x * d[0] + Complex64::new(0.0, 2.0 * FRAC_1_SQRT_PI);
    for k in 1..ORDER {
        d[k + 1] = -2.0 * x * d[k] - 2.0 * k as f64 * d[k - 1];
    }
    let iy = Complex64::new(0.0, y);
    let mut w = Complex64::new(0.0, 0.0);
    let mut c = Complex64::new(1.0, 0.0); // (iy)ᵏ/k!
    for (k, &dk) in d.iter().enumerate() {
        w += c * dk;
        c = c * iy / (k + 1) as f64;
    }
    w
}
````

In `absrbrs/src/faddeeva/fast/weideman.rs`, replace

````rust
#[cfg(test)]
mod tests {
````

with

````rust
/// The value w of [`w_and_derivative`] alone, with the same arithmetic (so bitwise equal).
pub(crate) fn w(z: Complex64) -> Complex64 {
    let inv = (L - I * z).inv();
    let big_z = (L + I * z) * inv;
    let mut p = Complex64::new(A[0], 0.0);
    for &a in &A[1..] {
        p = p * big_z + a;
    }
    let inv2 = inv * inv;
    2.0 * p * inv2 + FRAC_1_SQRT_PI * inv
}

#[cfg(test)]
mod tests {
````

In `absrbrs/src/faddeeva/fast/mod.rs`, replace

````rust
use super::cf::{gauss_cf, laplace_cf};
````

with

````rust
use super::cf::{gauss_cf, gauss_cf_value, laplace_cf, laplace_cf_value};
````

In `absrbrs/src/faddeeva/fast/mod.rs`, replace

````rust
/// Depth 0: w = i/(√π z)
````

with

````rust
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

/// Depth 0: w = i/(√π z)
````

In `absrbrs/src/faddeeva/accurate/mod.rs`, replace

````rust
/// w(z) and w′(z) for Re z ≥ 0 and Im z ≥ 0.
///
````

with

````rust
/// K = Re w(z) for Re z ≥ 0 and Im z ≥ 0: Johnson's value, as in [`w_and_derivative`],
/// without the derivative.
pub(crate) fn k(z: Complex64) -> f64 {
    w::w(z).re
}

/// w(z) and w′(z) for Re z ≥ 0 and Im z ≥ 0.
///
````

In `absrbrs/src/faddeeva/mod.rs`, replace

````rust
/// The kernel triplet at every x of `x` for one y,
````

with

````rust
/// K = Re w(x + iy) alone, for y ≥ 0: bitwise equal to `kernel(x, y, tier).k`, at a lower cost
/// (the derivative is not computed). For y < 0 or NaN, the result is NaN.
pub fn kernel_value(x: f64, y: f64, tier: Tier) -> f64 {
    if y.is_nan() || y < 0.0 {
        return f64::NAN;
    }
    // As in `w`: K is even in x, and `+ 0.0` turns y = −0.0 into +0.0.
    let x = if x < 0.0 { -x } else { x };
    let y = y + 0.0;
    match tier {
        Tier::Fast => fast::k(x, y),
        Tier::Accurate => accurate::k(Complex64::new(x, y)),
    }
}

/// The kernel triplet at every x of `x` for one y,
````

Run: `cargo test -p absrbrs --test faddeeva_accuracy`
Expected: PASS (11 tests, including `kernel_value_equals_the_kernel_bitwise` and the 4096-case proptest).

- [ ] **Step 3: Use it in the values path**

In `absrbrs/src/profile/mod.rs`, replace

````rust
/// Adds A·K(xᵢ, y) to `out[i]` for each grid point `grid[i]` (the two slices have the same
/// length: the line's window within a tile).
pub(crate) fn add_values(grid: &[f64], p: &LineProfile, tier: Tier, out: &mut [f64]) {
    for (o, &nu) in out.iter_mut().zip(grid) {
        *o += p.amplitude * faddeeva::kernel(p.x(nu), p.y, tier).k;
    }
}
````

with

````rust
/// Adds A·K(xᵢ, y) to `out[i]` for each grid point `grid[i]` (the two slices have the same
/// length: the line's window within a tile). The value-only kernel equals the full kernel's K
/// bitwise, so these values equal those of [`add_values_and_derivatives`].
pub(crate) fn add_values(grid: &[f64], p: &LineProfile, tier: Tier, out: &mut [f64]) {
    for (o, &nu) in out.iter_mut().zip(grid) {
        *o += p.amplitude * faddeeva::kernel_value(p.x(nu), p.y, tier);
    }
}
````

Run: `cargo test -p absrbrs`
Expected: PASS. `values_equal_a_naive_sum_bitwise` (which uses the full kernel) and `fewer_directions_give_the_same_rows_bitwise` (values path against the Jacobian path) confirm the bitwise equality at the engine level.

- [ ] **Step 4: Write the benchmarks**

In `absrbrs/benches/faddeeva.rs`, replace

````rust
use absrbrs::faddeeva::{Complex64, Tier, kernel, kernel_into};
````

with

````rust
use absrbrs::faddeeva::{Complex64, Tier, kernel, kernel_into, kernel_value};
````

In `absrbrs/benches/faddeeva.rs`, replace

````rust
            group.bench_function(format!("jpole/{line}_{cond}"), |b| {
````

with

````rust
            for (tier_name, tier) in [("fast", Tier::Fast), ("accurate", Tier::Accurate)] {
                group.bench_function(format!("{tier_name}_value/{line}_{cond}"), |b| {
                    b.iter(|| {
                        for (o, &xi) in k.iter_mut().zip(black_box(&x)) {
                            *o = kernel_value(xi, y, tier);
                        }
                        black_box(&mut k);
                    })
                });
            }
            group.bench_function(format!("jpole/{line}_{cond}"), |b| {
````

Create `absrbrs/benches/engine.rs`:

````rust
//! The engine on the spec §10.1 workload: a 10⁵-point grid shared by the conditions of an
//! atmospheric profile, with synthetic line lists sized like the O₂ A-band (10³ lines over
//! 12 950–13 170 cm⁻¹) and the CO₂ 1.6 µm bands (3 × 10⁴ lines over 6 170–6 400 cm⁻¹), W = 25.
//!
//! Rows: `<list>/<path>/<threads>t`, with path `values` or `jacobian` (values and the three
//! state derivatives), at 1 and 8 threads. The O₂ list runs all 100 conditions. The CO₂ list
//! runs every 25th level (4 conditions), because one 100-condition serial call takes about
//! 5 minutes; the tasks are per condition, so the time per condition is what compares.

use std::hint::black_box;
use std::time::Duration;

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineList};
use absrbrs::partition::tips2021;
use absrbrs::{Condition, LineByLine, Options, State};
use criterion::{Criterion, Throughput, criterion_group, criterion_main};

/// SplitMix64: a small deterministic generator, so the line lists are the same on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
}

/// `n` lines of (molecule, isotopologue 1) uniformly in [lo, hi), with intensities spread
/// log-uniformly over four decades and air widths and shifts typical of the band.
fn line_list(n: usize, molecule: u16, (lo, hi): (f64, f64), gamma: f64, seed: u64) -> LineList {
    let mut rng = Rng(seed);
    let mut columns = LineColumns {
        molecule: vec![molecule; n],
        isotopologue: vec![1; n],
        ..Default::default()
    };
    for _ in 0..n {
        columns.nu.push(rng.uniform(lo, hi));
        columns.s_ref.push(10f64.powf(rng.uniform(-27.0, -23.0)));
        columns.e_lower.push(rng.uniform(0.0, 2000.0));
        columns.gamma_air.push(gamma * rng.uniform(0.7, 1.3));
        columns.gamma_self.push(gamma * rng.uniform(1.0, 1.5));
        columns.n_air.push(rng.uniform(0.6, 0.8));
        columns.delta_air.push(rng.uniform(-0.01, 0.0));
    }
    LineList::from_columns(columns).unwrap()
}

/// 100 levels, 0 to 99 km: T = 250 + 40 cos(z/15 km) K, p = 101 325 exp(−z/7 km) Pa.
fn profile(vmr: f64) -> Vec<Condition> {
    (0..100)
        .map(|k| {
            let z = f64::from(k);
            Condition::new(
                250.0 + 40.0 * (z / 15.0).cos(),
                101_325.0 * (-z / 7.0).exp(),
                vmr,
            )
        })
        .collect()
}

fn grid((lo, hi): (f64, f64)) -> Vec<f64> {
    (0..100_000)
        .map(|i| lo + (hi - lo) * f64::from(i) / 99_999.0)
        .collect()
}

const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];

fn bench_engine(c: &mut Criterion) {
    let pools: Vec<(usize, rayon::ThreadPool)> = [1, 8]
        .into_iter()
        .map(|n| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap();
            (n, pool)
        })
        .collect();
    let o2_band = (12_950.0, 13_170.0);
    let co2_band = (6_170.0, 6_400.0);
    let cases = [
        (
            "o2",
            line_list(1_000, 7, o2_band, 0.045, 1),
            o2_band,
            profile(0.2095),
        ),
        (
            "co2",
            line_list(30_000, 2, co2_band, 0.07, 2),
            co2_band,
            profile(4e-4).into_iter().step_by(25).collect(),
        ),
    ];
    let mut group = c.benchmark_group("engine");
    group
        .sample_size(10)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(10));
    for (name, lines, band, conditions) in &cases {
        let grid = grid(*band);
        let lbl =
            LineByLine::new(lines, tips2021(), Options::default().with_tier(Tier::Fast)).unwrap();
        let n = grid.len() * conditions.len();
        let (mut out, mut jac) = (vec![0.0; n], vec![0.0; 3 * n]);
        group.throughput(Throughput::Elements(n as u64));
        for (threads, pool) in &pools {
            group.bench_function(format!("{name}/values/{threads}t"), |b| {
                b.iter(|| {
                    lbl.cross_section(&grid, conditions, &mut out, Some(pool))
                        .unwrap();
                    black_box(&mut out);
                })
            });
            group.bench_function(format!("{name}/jacobian/{threads}t"), |b| {
                b.iter(|| {
                    lbl.cross_section_state_jacobian(
                        &grid,
                        conditions,
                        &STATES,
                        &mut out,
                        &mut jac,
                        Some(pool),
                    )
                    .unwrap();
                    black_box((&mut out, &mut jac));
                })
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_engine);
criterion_main!(benches);
````

In `absrbrs/Cargo.toml`, replace

````toml
[[bench]]
name = "faddeeva"
harness = false
````

with

````toml
[[bench]]
name = "faddeeva"
harness = false

[[bench]]
name = "engine"
harness = false
````

In `CONTRIBUTING.md`, replace

````markdown
Wall-clock benchmarks of the Faddeeva kernels: `cargo bench -p absrbrs --bench faddeeva`.
````

with

````markdown
Wall-clock benchmarks of the Faddeeva kernels: `cargo bench -p absrbrs --bench faddeeva`. Of the
engine on the spec §10.1 workload (about 15 minutes, on an idle machine):
`cargo bench -p absrbrs --bench engine`; see `docs/plans/phase-1c-i-followups.md` for the protocol.
````

Run: `cargo bench -p absrbrs --bench engine -- --quick 'o2/values/8t'`
Expected: one row, about 0.9 s on an Apple M4 Pro.

- [ ] **Step 5: Measure, decide and record**

Follow the measure-then-decide procedure above. Then create the follow-ups file with the numbers of your runs (the values below are the planning measurements; replace each with yours, and keep the sentences that state a decision consistent with them):

Create `docs/plans/phase-1c-i-followups.md`:

````markdown
# Phase 1c-i follow-ups and decisions

Phase 1c-i (the profile layer and the engine, for values and the state Jacobian) follows
`docs/specs/2026-10-14-phase-1c-i-engine-design.md`. This file records what was decided and
measured while implementing it.

## Benchmarks (`cargo bench -p absrbrs --bench engine`)

Measured on an Apple M4 Pro (8 performance and 4 efficiency cores), macOS 26.7.1, 2026-10-14,
release profile (fat LTO, one codegen unit), Fast tier, W = 25 cm⁻¹. Times are criterion's
median estimates; each cell is the lower of two clean runs (an idle machine; rerun any row
whose 8-thread time is more than 10% above the other run).

The workload (`absrbrs/benches/engine.rs`): a 10⁵-point grid; synthetic lists of 10³ O₂-like
lines over 12 950–13 170 cm⁻¹ with 100 conditions (T = 250 + 40 cos(z/15 km) K,
p = 101 325 exp(−z/7 km) Pa, z = 0–99 km), and of 3 × 10⁴ CO₂-like lines over
6 170–6 400 cm⁻¹ with every 25th of those conditions (4 conditions: one serial
100-condition CO₂ call takes several minutes, and the tasks are per condition, so the time
per condition is what compares).

After Task 6 (value-only kernel, point-by-point evaluation):

| List | Values, 1 thread | Values + 3 derivatives, 1 thread | Values, 8 threads | Values + 3 derivatives, 8 threads |
|---|---|---|---|---|
| O₂, 100 conditions | 6.67 s | 15.08 s | 0.903 s | 2.23 s |
| CO₂, 4 conditions | 6.74 s | 19.5 s | 1.17 s | 2.85 s |

The value-only kernel: on the line windows of `benches/faddeeva.rs` it takes 2.6 to 3.0 ns
per point against 4.4 to 4.9 ns for the full kernel (39 to 41% less); on the engine, O₂ values
at 1 thread take 6.67 s against 10.07 s with the full kernel's K. Kept.

Tile size: 1024, 2048, 4096 and 8192 points are within ±5% of each other on every row; 2048 is
kept.
````

- [ ] **Step 6: Run every check**

Run:
```bash
cargo fmt --all
cargo test -p absrbrs
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p absrbrs --no-deps --document-private-items
cargo +1.85.0 check --workspace --lib
```
Expected: all pass, with no warnings.

- [ ] **Step 7: Commit**

```bash
git add absrbrs/src/faddeeva/mod.rs absrbrs/src/faddeeva/cf.rs absrbrs/src/faddeeva/fast/mod.rs \
    absrbrs/src/faddeeva/fast/taylor.rs absrbrs/src/faddeeva/fast/weideman.rs absrbrs/src/faddeeva/accurate/mod.rs \
    absrbrs/src/profile/mod.rs absrbrs/tests/faddeeva_accuracy.rs absrbrs/benches/faddeeva.rs absrbrs/benches/engine.rs \
    absrbrs/Cargo.toml CONTRIBUTING.md docs/plans/phase-1c-i-followups.md
git commit -m "perf(faddeeva): value-only kernel, bitwise equal to the full kernel's K; engine benchmarks

Every Fast-tier region keeps its value arithmetic without the derivative.
Benchmarks of the spec 10.1 workload, with the measured targets recorded in
docs/plans/phase-1c-i-followups.md.

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 7: Region ranges and the Weideman split (each kept only on a measured gain)

**Files:**
- Modify: `absrbrs/src/faddeeva/mod.rs` (`pub(crate) mod fast`), `absrbrs/src/faddeeva/fast/mod.rs`, `absrbrs/src/profile/mod.rs`, `absrbrs/src/faddeeva/fast/weideman.rs`, `docs/plans/phase-1c-i-followups.md`
- Test: proptests in `absrbrs/src/profile/mod.rs` (region ranges against point-by-point evaluation, bitwise); the existing Arb accuracy tests of the Fast tier (`absrbrs/tests/faddeeva_accuracy.rs`, `absrbrs/tests/faddeeva_fast_vs_accurate.rs`, `validation/`)

**Interfaces:**
- Consumes: Task 6's value-only forms and the `task6` criterion baselines of both benches.
- Produces, crate-private: `fast::values_in_region(region: Region, y: f64, xs: impl Iterator<Item = f64>, f: impl FnMut(usize, f64))` and `fast::triplets_in_region(region, y, xs, f: impl FnMut(usize, f64, Kernel))`; in `profile`, `fast_ranges(grid, p, y, f: impl FnMut(Region, Range<usize>))`, `add_values_pointwise` and `add_values_and_derivatives_pointwise` (the Accurate tier's path, and the reference of the proptests), and `accumulate`. The signatures of `add_values` and `add_values_and_derivatives` do not change.

Two independent candidates, each in its own commit, each kept only if the benchmark shows a gain.

**Candidate A: region ranges.** For a line with fixed y the Fast tier's region is a function of |x| only, and |x| falls, then rises, along the window. `fast_ranges` splits the window at the centre (x < 0 against x ≥ 0) and walks each side: the region at the first point, then `partition_point` for the end of that region, using the kernel's own `fast::region` on the reflected x, so the classification is identical to the point-by-point kernel's. Each range then runs one loop with that region's formula (`values_in_region`, `triplets_in_region`), in which every point uses exactly the arithmetic of `kernel_value` and `kernel` (the same reflection, the same `hypot` for the Lorentzian). The Accurate tier stays point by point. Bitwise equality is checked by the profile proptests and by the engine tests that compare with a naive point-by-point sum (`values_equal_a_naive_sum_bitwise`), so a misclassification would fail them.

**Candidate B: the Weideman even/odd split.** p(Z) = E(Z²) + Z·O(Z²), each half by Horner's rule in W = Z² (two independent chains of 11 steps instead of one of 23), p′(Z) = O(W) + 2Z(E′(W) + Z O′(W)). The value-only `weideman::w` uses the same E and O arithmetic, so it stays bitwise equal to the full kernel's value. It changes the Fast tier's arithmetic in the Weideman region, so the Arb accuracy tests must pass again.

**Decision procedure** (idle machine; the `task6` baselines were saved at the end of Task 6):
1. Apply candidate A. Run `cargo test -p absrbrs`; it must pass. Run `cargo bench -p absrbrs --bench engine -- --baseline task6`. Keep A if `o2/values/1t` and `co2/values/1t` are each at least 5% faster and no row is more than 3% slower (criterion's "change" line). Planning: −67%, −45%, −43%, −41% at 1 thread. If it does not qualify, revert: `git checkout -- absrbrs/src/faddeeva/mod.rs absrbrs/src/faddeeva/fast/mod.rs absrbrs/src/profile/mod.rs`, and record "not kept" with the numbers.
2. Commit A (if kept) with the follow-ups entry, then save new baselines: `cargo bench -p absrbrs --bench faddeeva -- --save-baseline task7a 'point/fast/weideman|line/fast'`.
3. Apply candidate B. Run `cargo test -p absrbrs` and `uv run --locked --directory validation python -m pytest -q`; both must pass (the Fast tier's Arb maxima stay below 1e-6 and 1e-5). Run `cargo bench -p absrbrs --bench faddeeva -- --baseline task7a 'point/fast/weideman|line/fast'`. Keep B if `point/fast/weideman` is at least 10% faster and no `line/fast*` row is more than 3% slower; if one is, rerun that row once and use the rerun. Planning (one run): −19% on the Weideman point; the line windows moved by −2.5% to +3.1%, the largest on `line/fast/co2_surface`, whose Weideman occupancy is under 0.5%, so the rule's rerun applies to it. If B does not qualify, revert with `git checkout -- absrbrs/src/faddeeva/fast/weideman.rs` and record it.
4. Rerun the whole engine bench twice and update the follow-ups tables and targets.

A gain is never bought with accuracy: if an Arb test fails with a candidate, the candidate is rejected; no tolerance changes.

- [ ] **Step 1: Write the failing proptests**

Append to `absrbrs/src/profile/mod.rs`:

````rust
#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// A line at 1000 cm⁻¹ with σ_D = 10^`width` cm⁻¹, y = 0 or 10^`y`, a small shift, and a
    /// sorted grid of up to 400 points within ±2000 σ_D of it (every Fast-tier region).
    fn case() -> impl Strategy<Value = (LineProfile, Vec<f64>)> {
        (
            -4.0..-1.0f64,
            prop::option::weighted(0.9, -8.0..4.0f64),
            -1e-3..1e-3f64,
            prop::collection::vec(-2000.0..2000.0f64, 1..400),
        )
            .prop_map(|(width, y, shift, xs)| {
                let sigma = 10f64.powf(width);
                let p = LineProfile {
                    nu0: 1000.0,
                    shift,
                    inv_width: 1.0 / sigma,
                    amplitude: 1.5e-23,
                    y: y.map_or(0.0, |y| 10f64.powf(y)),
                };
                let mut grid: Vec<f64> = xs.iter().map(|x| 1000.0 + x * sigma).collect();
                grid.sort_by(f64::total_cmp);
                grid.dedup();
                (p, grid)
            })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(512))]

        /// The region ranges give every point the value of point-by-point evaluation, bitwise.
        #[test]
        fn region_ranges_equal_pointwise_values((p, grid) in case()) {
            let (mut ranged, mut pointwise) = (vec![0.0; grid.len()], vec![0.0; grid.len()]);
            add_values(&grid, &p, Tier::Fast, &mut ranged);
            add_values_pointwise(&grid, &p, Tier::Fast, &mut pointwise);
            prop_assert_eq!(ranged, pointwise);
        }

        /// The same for the values and derivatives of the Jacobian path.
        #[test]
        fn region_ranges_equal_pointwise_derivatives((p, grid) in case()) {
            let c = Coefficients { a: 0.3, b: -1.7, c: 0.9, d: 2.2 };
            let n = grid.len();
            let (mut o1, mut o2) = (vec![0.0; n], vec![0.0; n]);
            let (mut a1, mut b1, mut a2, mut b2) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let coefficients = [c, Coefficients { a: -1.0, ..c }];
            add_values_and_derivatives(&grid, &p, &coefficients, Tier::Fast, &mut o1, &mut [&mut a1, &mut b1]);
            add_values_and_derivatives_pointwise(&grid, &p, &coefficients, Tier::Fast, &mut o2, &mut [&mut a2, &mut b2]);
            prop_assert_eq!(o1, o2);
            prop_assert_eq!(a1, a2);
            prop_assert_eq!(b1, b2);
        }
    }
}
````

Run: `cargo test -p absrbrs --lib profile`
Expected: FAIL to compile (`cannot find function add_values_pointwise`, `add_values_and_derivatives_pointwise`).

- [ ] **Step 2: Candidate A: region ranges**

The profile file below replaces the whole of `absrbrs/src/profile/mod.rs`, including the tests appended in step 1.

In `absrbrs/src/faddeeva/mod.rs`, replace

````rust
mod accurate;
mod cf;
mod fast;
````

with

````rust
mod accurate;
mod cf;
pub(crate) mod fast;
````

In `absrbrs/src/faddeeva/fast/mod.rs`, replace

````rust
use super::FRAC_1_SQRT_PI;
use super::cf::{gauss_cf, gauss_cf_value, laplace_cf, laplace_cf_value};
````

with

````rust
use super::cf::{gauss_cf, gauss_cf_value, laplace_cf, laplace_cf_value};
use super::{FRAC_1_SQRT_PI, Kernel};
````

In `absrbrs/src/faddeeva/fast/mod.rs`, replace

````rust
/// Re w of [`lorentzian`]: (y/r)·(1/(√π r)).
````

with

````rust
/// Calls `f(i, K)` for each x = `xs[i]` (all in `region` at y once reflected to |x|), with K by
/// that region's arithmetic in [`k`]: bitwise equal to `faddeeva::kernel_value(x, y, Fast)` for
/// y ≥ 0 (already `+ 0.0`). The loop runs one formula, without per-point classification.
pub(crate) fn values_in_region(
    region: Region,
    y: f64,
    xs: impl Iterator<Item = f64>,
    mut f: impl FnMut(usize, f64),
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
    y: f64,
    xs: impl Iterator<Item = f64>,
    mut f: impl FnMut(usize, f64, Kernel),
) {
    macro_rules! each {
        (|$a:ident| $w:expr) => {
            for (i, x) in xs.enumerate() {
                let $a = if x < 0.0 { -x } else { x };
                let (w, dw): (Complex64, Complex64) = $w;
                // As `faddeeva::w`: w′(−x + iy) = −conj(w′(x + iy)) negates Re w′ only.
                let k_x = if x < 0.0 { -dw.re } else { dw.re };
                f(
                    i,
                    x,
                    Kernel {
                        k: w.re,
                        k_x,
                        k_y: -dw.im,
                    },
                );
            }
        };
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
````

Replace `absrbrs/src/profile/mod.rs` with:

````rust
//! The profile layer (spec §6.4): one line's contribution over the grid points of its window,
//! from its shape quantities q = (A, ν₀′, σ_D, y), with x = (ν − ν₀′)/σ_D.

use std::ops::Range;

use crate::faddeeva::fast::{self, Region};
use crate::faddeeva::{self, Tier};
use crate::state::LineShape;

/// The inputs of one line's profile at one condition.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LineProfile {
    /// The unshifted centre ν₀, cm⁻¹.
    pub nu0: f64,
    /// The pressure shift ν₀′ − ν₀, cm⁻¹ (`state::line_shift`).
    pub shift: f64,
    /// 1/σ_D, cm.
    pub inv_width: f64,
    /// A, m²/molecule.
    pub amplitude: f64,
    /// y = γ_L/σ_D.
    pub y: f64,
}

impl LineProfile {
    /// The profile of a line at ν₀ = `nu0` with shift `shift` and shape `q`.
    pub(crate) fn new(nu0: f64, shift: f64, q: &LineShape<f64>) -> LineProfile {
        LineProfile {
            nu0,
            shift,
            inv_width: 1.0 / q.doppler_width,
            amplitude: q.amplitude,
            y: q.y,
        }
    }

    /// x = ((ν − ν₀) − shift)/σ_D at the grid point `nu`. Every path computes x with this
    /// function, so the values and the Jacobian see the same x.
    #[inline]
    pub(crate) fn x(&self, nu: f64) -> f64 {
        ((nu - self.nu0) - self.shift) * self.inv_width
    }
}

/// The ranges of `grid` (a line's window, in order) over which the Fast tier's region does not
/// change, with `f(region, range)` called for each. The region depends on |x| for the line's
/// y only, and |x| falls, then rises, along the window, so each region is one range on each
/// side of the centre, found by binary search with the kernel's own classification.
fn fast_ranges(grid: &[f64], p: &LineProfile, y: f64, mut f: impl FnMut(Region, Range<usize>)) {
    let region_at = |nu: f64| {
        let x = p.x(nu);
        fast::region(if x < 0.0 { -x } else { x }, y).0
    };
    let centre = grid.partition_point(|&nu| p.x(nu) < 0.0);
    for side in [0..centre, centre..grid.len()] {
        let mut i = side.start;
        while i < side.end {
            let region = region_at(grid[i]);
            let end = i + grid[i..side.end].partition_point(|&nu| region_at(nu) == region);
            f(region, i..end);
            i = end;
        }
    }
}

/// Adds A·K(xᵢ, y) to `out[i]` for each grid point `grid[i]` (the two slices have the same
/// length: the line's window within a tile). The Fast tier runs one loop per region range
/// ([`fast_ranges`]); the Accurate tier runs point by point. Either way each point uses the
/// value-only kernel's arithmetic, which equals the full kernel's K bitwise, so these values
/// equal those of [`add_values_and_derivatives`].
pub(crate) fn add_values(grid: &[f64], p: &LineProfile, tier: Tier, out: &mut [f64]) {
    if tier != Tier::Fast {
        return add_values_pointwise(grid, p, tier, out);
    }
    let y = p.y + 0.0;
    fast_ranges(grid, p, y, |region, range| {
        let (grid, out) = (&grid[range.clone()], &mut out[range]);
        let xs = grid.iter().map(|&nu| p.x(nu));
        fast::values_in_region(region, y, xs, |i, k| out[i] += p.amplitude * k);
    });
}

/// [`add_values`], point by point with `faddeeva::kernel_value`.
fn add_values_pointwise(grid: &[f64], p: &LineProfile, tier: Tier, out: &mut [f64]) {
    for (o, &nu) in out.iter_mut().zip(grid) {
        *o += p.amplitude * faddeeva::kernel_value(p.x(nu), p.y, tier);
    }
}

/// The coefficients of one line's derivative with respect to one state direction θ (spec
/// §6.4, without the pedestal term): ∂σ/∂θ = a·K + (b + c·x)·K_x + d·K_y, with a = ∂A/∂θ,
/// b = −A (∂ν₀′/∂θ)/σ_D, c = −A (∂σ_D/∂θ)/σ_D and d = A ∂y/∂θ.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Coefficients {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
}

impl Coefficients {
    /// The coefficients for q and its derivative `dq` with respect to θ.
    pub(crate) fn new(q: &LineShape<f64>, dq: &LineShape<f64>) -> Coefficients {
        let inv_width = 1.0 / q.doppler_width;
        Coefficients {
            a: dq.amplitude,
            b: -q.amplitude * dq.centre * inv_width,
            c: -q.amplitude * dq.doppler_width * inv_width,
            d: q.amplitude * dq.y,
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
    p: &LineProfile,
    coefficients: &[Coefficients; N],
    tier: Tier,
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

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// A line at 1000 cm⁻¹ with σ_D = 10^`width` cm⁻¹, y = 0 or 10^`y`, a small shift, and a
    /// sorted grid of up to 400 points within ±2000 σ_D of it (every Fast-tier region).
    fn case() -> impl Strategy<Value = (LineProfile, Vec<f64>)> {
        (
            -4.0..-1.0f64,
            prop::option::weighted(0.9, -8.0..4.0f64),
            -1e-3..1e-3f64,
            prop::collection::vec(-2000.0..2000.0f64, 1..400),
        )
            .prop_map(|(width, y, shift, xs)| {
                let sigma = 10f64.powf(width);
                let p = LineProfile {
                    nu0: 1000.0,
                    shift,
                    inv_width: 1.0 / sigma,
                    amplitude: 1.5e-23,
                    y: y.map_or(0.0, |y| 10f64.powf(y)),
                };
                let mut grid: Vec<f64> = xs.iter().map(|x| 1000.0 + x * sigma).collect();
                grid.sort_by(f64::total_cmp);
                grid.dedup();
                (p, grid)
            })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(512))]

        /// The region ranges give every point the value of point-by-point evaluation, bitwise.
        #[test]
        fn region_ranges_equal_pointwise_values((p, grid) in case()) {
            let (mut ranged, mut pointwise) = (vec![0.0; grid.len()], vec![0.0; grid.len()]);
            add_values(&grid, &p, Tier::Fast, &mut ranged);
            add_values_pointwise(&grid, &p, Tier::Fast, &mut pointwise);
            prop_assert_eq!(ranged, pointwise);
        }

        /// The same for the values and derivatives of the Jacobian path.
        #[test]
        fn region_ranges_equal_pointwise_derivatives((p, grid) in case()) {
            let c = Coefficients { a: 0.3, b: -1.7, c: 0.9, d: 2.2 };
            let n = grid.len();
            let (mut o1, mut o2) = (vec![0.0; n], vec![0.0; n]);
            let (mut a1, mut b1, mut a2, mut b2) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let coefficients = [c, Coefficients { a: -1.0, ..c }];
            add_values_and_derivatives(&grid, &p, &coefficients, Tier::Fast, &mut o1, &mut [&mut a1, &mut b1]);
            add_values_and_derivatives_pointwise(&grid, &p, &coefficients, Tier::Fast, &mut o2, &mut [&mut a2, &mut b2]);
            prop_assert_eq!(o1, o2);
            prop_assert_eq!(a1, a2);
            prop_assert_eq!(b1, b2);
        }
    }
}
````

Run: `cargo test -p absrbrs`
Expected: PASS, including `profile::tests::region_ranges_equal_pointwise_values` and `region_ranges_equal_pointwise_derivatives` (512 cases each). Then follow steps 1 and 2 of the decision procedure.

- [ ] **Step 3: Commit candidate A**

Append to the follow-ups the numbers of step 1 (planning values shown; replace them with yours):

Append to `docs/plans/phase-1c-i-followups.md`:

````markdown
After Task 7 (region ranges and the Weideman even/odd split):

| List | Values, 1 thread | Values + 3 derivatives, 1 thread | Values, 8 threads | Values + 3 derivatives, 8 threads |
|---|---|---|---|---|
| O₂, 100 conditions | 2.22 s | 8.30 s | 0.363 s | 1.44 s |
| CO₂, 4 conditions | 3.92 s | 11.53 s | 0.632 s | 1.87 s |

- **Region ranges: kept.** Against the Task 6 baseline (`--baseline task6`): O₂ values −67%,
  O₂ values + derivatives −45%, CO₂ values −43%, CO₂ values + derivatives −41% at 1 thread.
  Without per-point classification (and its `hypot`) the depth-1 loop, which holds 96 to 97%
  of the O₂ points, runs one formula.
- **Weideman even/odd split: kept.** `point/fast/weideman` 49.2 → 39.9 ns (−19%); the line
  windows moved by −2.5% to +3.1% (noise: the Weideman region holds at most 0.47% of their
  points). The Fast tier's accuracy against Arb is unchanged in kind: value 4.8e-7 and
  derivative 1.8e-6, against 1e-6 and 1e-5.

## Targets (design §9)

- **Values + 3 state derivatives ≤ 1.5 × values only: missed.** O₂ 3.7×, CO₂ 2.9× after
  Task 7 (2.3× and 2.9× after Task 6). The value path gained more than the derivative path
  from both optimisations: the value-only kernel skips w′ (−34% on the values, nothing on the
  derivatives), and the region ranges let the value loop vectorise (−67%) more than the
  triplet loop (−45%). Against values computed with the full kernel, the ratio was 1.50
  (15.08 s against 10.07 s, O₂, Task 6). The derivative path is bound by the full kernel:
  restructuring its accumulation (stack blocks of triplets, resliced rows) did not help
  (+10% and 0%). See "Spec changes" for the proposed restatement.
- **Parallel efficiency ≥ 80% at 8 threads: met on short runs, marginal on long ones.** After
  Task 6: O₂ 92% (values) and 85% (with derivatives), CO₂ 72% and 86%. After Task 7, in the
  full criterion run, O₂ 76% and 72%, CO₂ 77% and 77%; in short runs (`--quick`) the 8-thread
  values take 0.286 s (O₂) and 0.543 s (CO₂), 97% and 88%. The 8-thread rows of a long
  run are slower than in a short one: sustained all-core load lowers the clock (single-core
  boost against all-core frequency), so the efficiency on this laptop depends on the run
  length. Re-measure on a desktop or CI runner in phase 1d before treating it as missed.
````

```bash
git add absrbrs/src/faddeeva/mod.rs absrbrs/src/faddeeva/fast/mod.rs absrbrs/src/profile/mod.rs docs/plans/phase-1c-i-followups.md
git commit -m "perf(profile): Fast-tier region ranges, one formula per range, bitwise equal to the point-by-point kernel

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

- [ ] **Step 4: Candidate B: the Weideman even/odd split**

Replace `absrbrs/src/faddeeva/fast/weideman.rs` with:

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

/// p(Z) = Σ aₙ Zⁿ⁻¹ by an even/odd split, p(Z) = E(Z²) + Z·O(Z²), with E and O each by
/// Horner's rule in W = Z²: two independent chains of 11 steps instead of one of 23. `A` holds
/// a_N, …, a₁, the coefficients of Z²³, …, Z⁰, so the odd powers are at the even indices.
/// Returns (E, O, W) for [`w_and_derivative`]'s derivative.
#[inline]
fn halves(big_z: Complex64) -> (Complex64, Complex64, Complex64) {
    let w = big_z * big_z;
    let (mut e, mut o) = (Complex64::new(A[1], 0.0), Complex64::new(A[0], 0.0));
    for j in (2..N).step_by(2) {
        o = o * w + A[j];
        e = e * w + A[j + 1];
    }
    (e, o, w)
}

/// w(z) ≈ 2 p(Z)/(L − iz)² + 1/(√π (L − iz)), Z = (L + iz)/(L − iz), p(Z) = Σ aₙ Zⁿ⁻¹, and its
/// derivative. p and p′ use the even/odd split of [`halves`]: p′(Z) = O(W) + 2Z (E′(W) + Z O′(W)).
pub(crate) fn w_and_derivative(z: Complex64) -> (Complex64, Complex64) {
    let d = L - I * z;
    let inv = d.inv();
    let big_z = (L + I * z) * inv;
    let w2 = big_z * big_z;
    let zero = Complex64::new(0.0, 0.0);
    let (mut e, mut de) = (Complex64::new(A[1], 0.0), zero);
    let (mut o, mut d_o) = (Complex64::new(A[0], 0.0), zero);
    for j in (2..N).step_by(2) {
        d_o = d_o * w2 + o;
        o = o * w2 + A[j];
        de = de * w2 + e;
        e = e * w2 + A[j + 1];
    }
    let p = e + big_z * o;
    let dp = o + 2.0 * big_z * (de + big_z * d_o);
    let inv2 = inv * inv;
    let w = 2.0 * p * inv2 + FRAC_1_SQRT_PI * inv;
    let dz = 2.0 * I * L * inv2; // dZ/dz
    let dw = 2.0 * dp * dz * inv2 + 4.0 * I * p * inv2 * inv + I * FRAC_1_SQRT_PI * inv2;
    (w, dw)
}

/// The value w of [`w_and_derivative`] alone, with the same arithmetic (so bitwise equal).
pub(crate) fn w(z: Complex64) -> Complex64 {
    let inv = (L - I * z).inv();
    let big_z = (L + I * z) * inv;
    let (e, o, _) = halves(big_z);
    let p = e + big_z * o;
    let inv2 = inv * inv;
    2.0 * p * inv2 + FRAC_1_SQRT_PI * inv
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

Run:
```bash
cargo test -p absrbrs --release --test faddeeva_accuracy --test faddeeva_fast_vs_accurate -- --nocapture
uv run --locked --directory validation python -m pytest -q
```
Expected: PASS; `Fast: value 4.8e-7 …, derivative 1.8e-6 …` (or close). Then follow step 3 of the decision procedure, and step 4.

- [ ] **Step 5: Run every check**

Run:
```bash
cargo fmt --all
cargo test -p absrbrs
cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc -p absrbrs --no-deps --document-private-items
cargo +1.85.0 check --workspace --lib
```
Expected: all pass, with no warnings.

And: `uv run --locked --directory validation python -m pytest -q` (the Fast tier against Arb through the extension).

- [ ] **Step 6: Commit**

Update the follow-ups (`docs/plans/phase-1c-i-followups.md`): the "After Task 7" table and the "Targets" section, with the numbers of step 4.

```bash
git add absrbrs/src/faddeeva/fast/weideman.rs docs/plans/phase-1c-i-followups.md
git commit -m "perf(faddeeva): even/odd split of the Weideman-24 polynomial

Two Horner chains of 11 steps instead of one of 23; the Fast tier's Arb
accuracy tests pass unchanged.

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

### Task 8: Python: `cross_section`, `LineByLine` and `CrossSection`

**Files:**
- Create: `absrbrs-py/src/engine.rs`, `python/absrbrs/engine.py`, `tests/test_cross_section.py`
- Modify: `absrbrs-py/Cargo.toml`, `absrbrs-py/src/lib.rs`, `absrbrs-py/src/lines.rs`, `absrbrs-py/src/special.rs`, `python/absrbrs/__init__.py`, `python/absrbrs/_absrbrs/__init__.pyi`, `tests/test_package.py`, `pyproject.toml`, `uv.lock`, `validation/uv.lock`, `.github/workflows/ci.yml`, `docs/api.md`

**Interfaces:**
- Consumes: `absrbrs::{LineByLine, Options, Condition, State}`, `absrbrs::partition::{TabulatedPartition, tips2021, PartitionFunction}` (Tasks 1–4); `crate::errors::{borrow, invalid, reserved, to_pyerr}`; `absrbrs._convert.{invalid_input, molecule, number, numeric, read_only, real, reals}`.
- Produces in the extension:
  - `class LineByLine(lines: LineList, tier: str, cutoff: float, cull_below: float | None, partition: list[tuple[int, int, NDArray[float64], NDArray[float64]]])` with `__len__()` and `cross_section(wavenumber, temperature, pressure, vmr: NDArray[float64], derivatives: list[str], num_threads: int) -> tuple[NDArray[float64], NDArray[float64]]` (values `[condition][point]` and derivatives `[direction][condition][point]`, flattened);
  - `MAX_CROSS_SECTION_VALUES = 2**28` (values and derivatives together, checked before allocating);
  - `PyLineList::inner(&self) -> &absrbrs::lines::LineList` and `pub fn special::tier`, for the binding.
- Produces in Python (`absrbrs.engine`, re-exported from `absrbrs`):
  - `cross_section(lines, *, wavenumber, temperature, pressure, vmr, tier="fast", cutoff=25.0, cull_below=None, derivatives=(), partition=None, num_threads=1) -> CrossSection`;
  - `LineByLine(lines, *, tier="fast", cutoff=25.0, cull_below=None, partition=None)` with `len()` and `.cross_section(*, wavenumber, temperature, pressure, vmr, derivatives=(), num_threads=1)`;
  - `CrossSection` with read-only `values`, `wavenumber`, `temperature`, `pressure`, `vmr`, the property `derivatives`, `d(name)` and `to_xarray()`.

Binding conventions (spec §9.2, as in `absrbrs-py/src/special.rs` and `lines.rs`): Python converts types and shapes, Rust validates values; arrays arrive as `Bound<PyArray1<f64>>` borrowed with `try_readonly()`; outputs are reserved fallibly after the size check; the computation runs in `py.detach`.

Decisions:
- **The module is `absrbrs.engine`** (Python), because `absrbrs.cross_section` is the function.
- **`partition`** maps `(molecule, isotopologue)` to `(temperature, q)`; `molecule` may be a name. The tables go into a `TabulatedPartition`, and `UserThenTips` falls back to TIPS-2021 for the other isotopologues (on `MissingPartitionFunction` only).
- **`num_threads`**: 1 runs serially (`None`); 2 to 1024 use a pool kept in a process-wide cache, one per thread count, created on first use. 0 or more than 1024 is `InvalidInputError`.
- **Unsorted grids:** a grid that is already strictly increasing is passed as is; otherwise it is sorted (stable `argsort`), duplicates raise `InvalidInputError`, and every output's last axis is put back in the caller's order. NaN goes to the sorting path and is reported by the core.
- **Broadcasting:** `np.broadcast_arrays(temperature, pressure, vmr)`, copied to contiguous arrays; the conditions are the flattened broadcast in C order, and the outputs are shaped `broadcast_shape + (n_grid,)`. Shapes that do not broadcast are `InvalidInputError`.
- **`derivatives`** accepts a single string or a sequence of strings.
- **`to_xarray()`**: variables `cross_section` and `d_<name>` with `units`, dims `("condition", "wavenumber")` for 1-D conditions, `("condition_0", …, "wavenumber")` otherwise, `("wavenumber",)` for scalar conditions; coordinates `wavenumber`, `temperature`, `pressure`, `vmr`.

**Dependency audit of the `xarray` extra.** `pyproject.toml` has declared `xarray = ["xarray>=2024.7"]` since phase 0 without an audit record; this task makes it reachable (`to_xarray`) and adds xarray to the `dev` group (so the local tests and the stubs see it) and to CI's wheel tests (`[test,xarray]`). Run the usask-foundation:dependency-audit skill for xarray (it was resolved to xarray 2026.9.0 while planning) and record in the commit body:
- **CVE:** query osv.dev for the locked versions of `xarray`, `pandas` and `python-dateutil` (PyPI ecosystem), names and versions only:
  ```bash
  for p in xarray pandas python-dateutil; do v=$(uv pip show "$p" 2>/dev/null | sed -n 's/^Version: //p')
    curl -s -X POST https://api.osv.dev/v1/query -d "{\"package\":{\"name\":\"$p\",\"ecosystem\":\"PyPI\"},\"version\":\"$v\"}"; echo " $p $v"; done
  ```
  Expected: `{}` for each (no advisories).
- **Maintenance:** active (pydata/xarray, monthly releases).
- **Licence:** Apache-2.0 (xarray), BSD-3-Clause (pandas), Apache-2.0 or BSD (python-dateutil); compatible with MIT for an optional, user-installed extra that absrbrs does not redistribute.
- **Necessity:** the spec §7 and design §7 `to_xarray()`; it is imported lazily, only by `to_xarray`, so the core package keeps numpy as its only dependency.
- **Transitive:** pandas, packaging, python-dateutil, pytz/tzdata, six (as `uv lock` resolves them).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_cross_section.py`:

````python
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import absrbrs
from absrbrs import LineByLine, LineList, cross_section, partition


def lines(isotopologue=(1, 2, 1)):
    n = len(isotopologue)
    return LineList.from_arrays(
        molecule=[2] * n,
        isotopologue=list(isotopologue),
        nu=[1000.0, 1000.6, 1003.1][:n],
        s_ref=[1e-20, 3e-22, 5e-21][:n],
        e_lower=[100.0, 500.0, 50.0][:n],
        gamma_air=[0.07, 0.065, 0.072][:n],
        gamma_self=[0.09, 0.085, 0.093][:n],
        n_air=[0.75, 0.7, 0.74][:n],
        delta_air=[-0.002, -0.003, 0.0][:n],
    )


GRID = np.linspace(990.0, 1010.0, 801)


def test_values_shape_units_and_read_only():
    xs = cross_section(lines(), wavenumber=GRID, temperature=296.0, pressure=101325.0, vmr=0.0)
    assert xs.values.shape == (801,)
    assert xs.derivatives == ()
    assert np.all(xs.values > 0)
    # The peak of a pressure-broadened line: A K(0, y) is about S/(π γ) · 10⁻⁴ m²/molecule.
    assert 1e-4 * 1e-20 / (np.pi * 0.07) == pytest.approx(xs.values[400], rel=0.05)
    with pytest.raises(ValueError, match="read-only"):
        xs.values[0] = 0.0
    with pytest.raises(KeyError, match="'temperature' was not requested"):
        xs.d("temperature")


def test_conditions_broadcast_in_c_order():
    t = np.array([[220.0], [250.0], [296.0]])
    p = np.array([1e3, 1e4, 5e4, 1e5])
    xs = cross_section(
        lines(), wavenumber=GRID, temperature=t, pressure=p, vmr=0.1, derivatives=["vmr"]
    )
    assert xs.values.shape == xs.d("vmr").shape == (3, 4, 801)
    assert xs.temperature.shape == xs.pressure.shape == xs.vmr.shape == (3, 4)
    for i in range(3):
        for j in range(4):
            one = cross_section(
                lines(),
                wavenumber=GRID,
                temperature=t[i, 0],
                pressure=p[j],
                vmr=0.1,
                derivatives="vmr",
            )
            np.testing.assert_array_equal(xs.values[i, j], one.values)
            np.testing.assert_array_equal(xs.d("vmr")[i, j], one.d("vmr"))


def test_unsorted_grids_come_back_in_the_callers_order():
    rng = np.random.default_rng(1)
    order = rng.permutation(GRID.size)
    kw = dict(temperature=[250.0, 296.0], pressure=5e4, vmr=0.2, derivatives=("temperature",))
    lbl = LineByLine(lines())
    sorted_ = lbl.cross_section(wavenumber=GRID, **kw)
    shuffled = lbl.cross_section(wavenumber=GRID[order], **kw)
    np.testing.assert_array_equal(shuffled.wavenumber, GRID[order])
    np.testing.assert_array_equal(shuffled.values, sorted_.values[:, order])
    np.testing.assert_array_equal(shuffled.d("temperature"), sorted_.d("temperature")[:, order])
    with pytest.raises(absrbrs.InvalidInputError, match="duplicate"):
        lbl.cross_section(wavenumber=[1000.0, 999.0, 1000.0], **kw)


def test_derivatives_match_finite_differences():
    lbl = LineByLine(lines(), tier="accurate")
    kw = dict(wavenumber=GRID, temperature=250.3, pressure=3e4, vmr=0.3)
    xs = lbl.cross_section(**kw, derivatives=["temperature", "pressure", "vmr"])
    for name, h in [("temperature", 0.01), ("pressure", 30.0), ("vmr", 1e-4)]:
        up = lbl.cross_section(**{**kw, name: kw[name] + h}).values
        down = lbl.cross_section(**{**kw, name: kw[name] - h}).values
        fd = (up - down) / (2 * h)
        d = xs.d(name)
        assert np.max(np.abs(fd - d)) <= 1e-5 * np.max(np.abs(d)), name


def test_num_threads_does_not_change_the_results():
    lbl = LineByLine(lines())
    kw = dict(wavenumber=np.linspace(985.0, 1015.0, 9000), temperature=[200.0, 250.0, 296.0])
    kw.update(pressure=1e4, vmr=0.5, derivatives=STATES)
    one = lbl.cross_section(**kw, num_threads=1)
    for n in (2, 4):
        many = lbl.cross_section(**kw, num_threads=n)
        np.testing.assert_array_equal(many.values, one.values)
        for name in STATES:
            np.testing.assert_array_equal(many.d(name), one.d(name))


STATES = ("temperature", "pressure", "vmr")


def test_concurrent_calls_release_the_gil_and_agree():
    lbl = LineByLine(lines())
    kw = dict(wavenumber=GRID, temperature=250.0, pressure=1e4, vmr=0.0)
    expected = lbl.cross_section(**kw).values
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: lbl.cross_section(**kw).values, range(8)))
    for r in results:
        np.testing.assert_array_equal(r, expected)


def test_user_partition_tables_replace_tips_for_their_isotopologues_only():
    t = np.arange(100.0, 501.0)
    q, _ = partition.tips2021(2, 1, t)
    kw = dict(wavenumber=GRID, temperature=250.0, pressure=1e4, vmr=0.0)
    tips = cross_section(lines(), **kw).values
    user = cross_section(lines(), **kw, partition={("CO2", 1): (t, q)}).values
    np.testing.assert_allclose(user, tips, rtol=1e-12)
    # Scaling Q leaves Q(296)/Q(T) and every cross section unchanged.
    scaled = cross_section(lines(), **kw, partition={(2, 1): (t, 3.0 * q)}).values
    np.testing.assert_allclose(scaled, user, rtol=1e-14)
    # Isotopologue 2 still uses TIPS-2021.
    iso2 = lines((2,))
    np.testing.assert_array_equal(
        cross_section(iso2, **kw, partition={(2, 1): (t, 3.0 * q)}).values,
        cross_section(iso2, **kw).values,
    )
    with pytest.raises(absrbrs.InvalidInputError, match="296 K"):
        cross_section(lines(), **kw, partition={(2, 1): (t[:150], q[:150])})
    with pytest.raises(absrbrs.OutsideTableError):
        cross_section(lines(), **{**kw, "temperature": 600.0}, partition={(2, 1): (t, q)})
    with pytest.raises(TypeError):
        cross_section(lines(), **kw, partition={2: (t, q)})


def test_cull_below_and_len():
    assert len(LineByLine(lines())) == 3
    assert len(LineByLine(lines(), cull_below=1e-21)) == 2


def test_errors_map_to_the_exception_classes():
    kw = dict(wavenumber=GRID, temperature=296.0, pressure=1e5, vmr=0.0)
    with pytest.raises(absrbrs.InvalidInputError, match="tier"):
        cross_section(lines(), **kw, tier="exact")
    with pytest.raises(absrbrs.InvalidInputError, match="cutoff"):
        cross_section(lines(), **kw, cutoff=-1.0)
    with pytest.raises(absrbrs.InvalidInputError, match="unknown derivative"):
        cross_section(lines(), **kw, derivatives=["density"])
    with pytest.raises(absrbrs.InvalidInputError, match="twice"):
        cross_section(lines(), **kw, derivatives=["vmr", "vmr"])
    with pytest.raises(absrbrs.InvalidInputError, match="temperature"):
        cross_section(lines(), **{**kw, "temperature": -1.0})
    with pytest.raises(absrbrs.InvalidInputError, match="broadcast"):
        cross_section(lines(), **{**kw, "temperature": [1.0, 2.0], "pressure": [1.0, 2.0, 3.0]})
    with pytest.raises(absrbrs.InvalidInputError, match="num_threads"):
        cross_section(lines(), **kw, num_threads=0)
    with pytest.raises(absrbrs.InvalidInputError, match="MAX_CROSS_SECTION_VALUES"):
        big = {"temperature": np.full(3000, 296.0), "wavenumber": np.linspace(990, 1010, 10**5)}
        cross_section(lines(), **{**kw, **big})
    with pytest.raises(absrbrs.OutsideTableError):
        cross_section(lines(), **{**kw, "temperature": 6000.0})
    with pytest.raises(TypeError):
        cross_section(lines(), **{**kw, "vmr": 1j})
    with pytest.raises(TypeError):
        cross_section([1, 2, 3], **kw)
    no_mass = LineList.from_arrays(
        molecule=[1],
        isotopologue=[8],
        nu=[1000.0],
        s_ref=[1e-21],
        e_lower=[0.0],
        gamma_air=[0.07],
        gamma_self=[0.1],
        n_air=[0.7],
        delta_air=[0.0],
    )
    with pytest.raises(absrbrs.InvalidInputError, match="no known mass"):
        LineByLine(no_mass)


def test_to_xarray():
    xr = pytest.importorskip("xarray")
    xs = cross_section(
        lines(),
        wavenumber=GRID,
        temperature=[250.0, 296.0],
        pressure=1e4,
        vmr=0.0,
        derivatives=["pressure"],
    )
    ds = xs.to_xarray()
    assert isinstance(ds, xr.Dataset)
    assert ds["cross_section"].dims == ("condition", "wavenumber")
    np.testing.assert_array_equal(ds["cross_section"].values, xs.values)
    np.testing.assert_array_equal(ds["d_pressure"].values, xs.d("pressure"))
    np.testing.assert_array_equal(ds["temperature"].values, [250.0, 296.0])
    assert ds["d_pressure"].attrs["units"] == "m2 molecule-1 Pa-1"
    scalar = cross_section(lines(), wavenumber=GRID, temperature=296.0, pressure=1e4, vmr=0.0)
    assert scalar.to_xarray()["cross_section"].dims == ("wavenumber",)
    grid2d = cross_section(
        lines(), wavenumber=GRID, temperature=[[250.0], [296.0]], pressure=[1e3, 1e4], vmr=0.0
    )
    assert grid2d.to_xarray()["cross_section"].dims == ("condition_0", "condition_1", "wavenumber")
````

In `tests/test_package.py`, replace

````python
    assert set(_absrbrs.__all__) == {
        "LineList",
````

with

````python
    assert set(_absrbrs.__all__) == {
        "LineByLine",
        "LineList",
        "MAX_CROSS_SECTION_VALUES",
````

Run: `uv run --locked pytest -q tests/test_cross_section.py tests/test_package.py`
Expected: FAIL (`ImportError: cannot import name 'LineByLine' from 'absrbrs'`).

- [ ] **Step 2: Audit xarray and add it to the dev group and CI**

In `pyproject.toml`, replace

````toml
dev = ["maturin>=1.9.4,<2.0", "pytest>=8", "mypy>=1.13", "ruff>=0.8", "pre-commit>=4"]
````

with

````toml
dev = [
    "maturin>=1.9.4,<2.0",
    "pytest>=8",
    "mypy>=1.13",
    "ruff>=0.8",
    "pre-commit>=4",
    "xarray>=2024.7",
]
````

Update both lockfiles (the validation lock embeds absrbrs's metadata, including its dependency groups):

```bash
uv lock && uv lock --directory validation
```

In `.github/workflows/ci.yml`, replace

````yaml
          python -m pip install --only-binary :all: "$(ls dist/*.whl)[test]" \
            ${NUMPY:+"numpy==$NUMPY"}
````

with

````yaml
          python -m pip install --only-binary :all: "$(ls dist/*.whl)[test,xarray]" \
            ${NUMPY:+"numpy==$NUMPY"}
````

In `.github/workflows/ci.yml`, replace

````yaml
        if: ${{ !matrix.numpy }}
        run: |
          python -m pip install --only-binary :all: "$(ls dist/*.whl)[test]"
````

with

````yaml
        if: ${{ !matrix.numpy }}
        run: |
          python -m pip install --only-binary :all: "$(ls dist/*.whl)[test,xarray]"
````

Run: `uv run --locked python -c "import xarray; print(xarray.__version__)"`
Expected: a version ≥ 2024.7.

- [ ] **Step 3: The extension class**

In `absrbrs-py/Cargo.toml`, replace

````toml
numpy = "0.29"
````

with

````toml
numpy = "0.29"
rayon.workspace = true
````

Create `absrbrs-py/src/engine.rs`:

````rust
//! Bindings of `absrbrs::engine`, for `absrbrs.LineByLine` and `absrbrs.cross_section`. The
//! arrays are 1-D and contiguous (the Python layer broadcasts the conditions, sorts the grid
//! and reshapes the results); values are validated by the core. The computation runs without
//! the GIL, on a cached thread pool per thread count.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use absrbrs::partition::{self, PartitionFunction, PartitionValue, TabulatedPartition};
use absrbrs::{Condition, LineByLine, Options, State};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use rayon::ThreadPool;

use crate::errors::{borrow, invalid, reserved, to_pyerr};
use crate::lines::PyLineList;
use crate::special::tier;

/// The most values (σ and every requested derivative together) one call may return: 2²⁸
/// (2 GiB of f64). Larger requests raise `InvalidInputError` before anything is allocated.
pub const MAX_CROSS_SECTION_VALUES: usize = 1 << 28;

/// The most threads a call may ask for.
pub const MAX_THREADS: usize = 1024;

/// The user's tables for their isotopologues, TIPS-2021 for the others.
struct UserThenTips(TabulatedPartition);

impl PartitionFunction for UserThenTips {
    fn evaluate(
        &self,
        molecule: u16,
        isotopologue: u16,
        temperature: f64,
    ) -> absrbrs::Result<PartitionValue> {
        match self.0.evaluate(molecule, isotopologue, temperature) {
            Err(absrbrs::Error::MissingPartitionFunction { .. }) => {
                partition::tips2021().evaluate(molecule, isotopologue, temperature)
            }
            other => other,
        }
    }

    fn temperature_range(&self, molecule: u16, isotopologue: u16) -> Option<(f64, f64)> {
        self.0
            .temperature_range(molecule, isotopologue)
            .or_else(|| partition::tips2021().temperature_range(molecule, isotopologue))
    }
}

/// The pool for `threads` threads (`None` for one thread: the call runs serially), created on
/// first use and kept for the life of the process.
fn pool(py: Python<'_>, threads: usize) -> PyResult<Option<Arc<ThreadPool>>> {
    static POOLS: Mutex<BTreeMap<usize, Arc<ThreadPool>>> = Mutex::new(BTreeMap::new());
    if threads == 0 || threads > MAX_THREADS {
        return Err(invalid(
            py,
            format!("num_threads must be 1 to {MAX_THREADS}, not {threads}"),
        ));
    }
    if threads == 1 {
        return Ok(None);
    }
    let mut pools = POOLS
        .lock()
        .map_err(|_| PyRuntimeError::new_err("the thread-pool cache is poisoned"))?;
    if let Some(pool) = pools.get(&threads) {
        return Ok(Some(Arc::clone(pool)));
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("absrbrs-{i}"))
        .build()
        .map_err(|e| PyRuntimeError::new_err(format!("cannot start {threads} threads: {e}")))?;
    let pool = Arc::new(pool);
    pools.insert(threads, Arc::clone(&pool));
    Ok(Some(pool))
}

/// The state direction called `name`.
fn state(py: Python<'_>, name: &str) -> PyResult<State> {
    match name {
        "temperature" => Ok(State::Temperature),
        "pressure" => Ok(State::Pressure),
        "vmr" => Ok(State::Vmr),
        _ => Err(invalid(
            py,
            format!(
                "unknown derivative {name:?}: expected \"temperature\", \"pressure\" or \"vmr\""
            ),
        )),
    }
}

/// A user partition table: molecule, isotopologue, temperatures (K) and Q.
type Table<'py> = (
    u16,
    u16,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// A line-by-line calculator: a line list prepared for repeated evaluation.
#[pyclass(frozen, module = "absrbrs._absrbrs", name = "LineByLine")]
pub struct PyLineByLine {
    inner: LineByLine,
}

#[pymethods]
impl PyLineByLine {
    /// Prepares `lines` with the options and the user partition tables `partition` (TIPS-2021
    /// for the isotopologues without one).
    #[new]
    #[pyo3(signature = (lines, tier, cutoff, cull_below, partition))]
    fn new(
        py: Python<'_>,
        lines: &Bound<'_, PyLineList>,
        tier: &str,
        cutoff: f64,
        cull_below: Option<f64>,
        partition: Vec<Table<'_>>,
    ) -> PyResult<PyLineByLine> {
        let options = Options::default()
            .with_tier(self::tier(py, tier)?)
            .with_cutoff(cutoff)
            .with_cull_below(cull_below);
        let mut tables = TabulatedPartition::new();
        for (molecule, isotopologue, temperature, q) in &partition {
            let (temperature, q) = (borrow(temperature)?, borrow(q)?);
            tables
                .insert(
                    *molecule,
                    *isotopologue,
                    temperature.as_slice()?,
                    q.as_slice()?,
                )
                .map_err(|e| to_pyerr(py, e))?;
        }
        let user = !partition.is_empty();
        let list = lines.get().inner();
        let result = py.detach(|| {
            if user {
                LineByLine::new(list, UserThenTips(tables), options)
            } else {
                LineByLine::new(list, partition::tips2021(), options)
            }
        });
        let inner = result.map_err(|e| to_pyerr(py, e))?;
        Ok(PyLineByLine { inner })
    }

    /// The number of lines evaluated (after culling).
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// σ, `[condition][point]` (flattened), and the derivatives `[direction][condition][point]`
    /// (flattened; empty without derivatives), at the sorted grid `wavenumber` for the
    /// conditions (`temperature`, `pressure`, `vmr`, of equal lengths).
    #[pyo3(signature = (wavenumber, temperature, pressure, vmr, derivatives, num_threads))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn cross_section<'py>(
        &self,
        py: Python<'py>,
        wavenumber: Bound<'py, PyArray1<f64>>,
        temperature: Bound<'py, PyArray1<f64>>,
        pressure: Bound<'py, PyArray1<f64>>,
        vmr: Bound<'py, PyArray1<f64>>,
        derivatives: Vec<String>,
        num_threads: usize,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let states = derivatives
            .iter()
            .map(|name| state(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let grid = borrow(&wavenumber)?;
        let (t, p, x) = (borrow(&temperature)?, borrow(&pressure)?, borrow(&vmr)?);
        let (grid, t, p, x) = (
            grid.as_slice()?,
            t.as_slice()?,
            p.as_slice()?,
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
        if total > MAX_CROSS_SECTION_VALUES {
            return Err(invalid(
                py,
                format!(
                    "the outputs would hold {total} values, more than \
                     MAX_CROSS_SECTION_VALUES = {MAX_CROSS_SECTION_VALUES}"
                ),
            ));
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
                    &conditions,
                    &states,
                    &mut out,
                    &mut jac,
                    pool,
                )
            }
        });
        result.map_err(|e| to_pyerr(py, e))?;
        Ok((out.into_pyarray(py), jac.into_pyarray(py)))
    }
}
````

In `absrbrs-py/src/lib.rs`, replace

````rust
mod errors;
mod lines;
````

with

````rust
mod engine;
mod errors;
mod lines;
````

In `absrbrs-py/src/lib.rs`, replace

````rust
    m.add_function(wrap_pyfunction!(partition::tips2021, m)?)?;
````

with

````rust
    m.add_function(wrap_pyfunction!(partition::tips2021, m)?)?;
    m.add_class::<engine::PyLineByLine>()?;
    m.add("MAX_CROSS_SECTION_VALUES", engine::MAX_CROSS_SECTION_VALUES)?;
````

In `absrbrs-py/src/special.rs`, replace

````rust
fn tier(py: Python<'_>, name: &str) -> PyResult<Tier> {
````

with

````rust
/// The tier called `name` ("fast" or "accurate").
pub fn tier(py: Python<'_>, name: &str) -> PyResult<Tier> {
````

In `absrbrs-py/src/lines.rs`, replace

````rust
impl PyLineList {
    fn wrap(
````

with

````rust
impl PyLineList {
    /// The core line list.
    pub fn inner(&self) -> &lines::LineList {
        &self.inner
    }

    fn wrap(
````

Run: `cargo clippy --workspace --all-targets -- -D warnings && cargo +1.99.0 clippy --workspace --all-targets -- -D warnings`
Expected: no warnings.

- [ ] **Step 4: The Python layer, stubs and docs**

Create `python/absrbrs/engine.py`:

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

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from absrbrs import _absrbrs
from absrbrs._convert import invalid_input, number, numeric, read_only, real, reals
from absrbrs._convert import molecule as to_molecule
from absrbrs.lines import LineList

if TYPE_CHECKING:
    import xarray

__all__ = ["CrossSection", "LineByLine", "cross_section"]

#: The state directions, in the order the derivatives may be requested.
STATES = ("temperature", "pressure", "vmr")
_UNITS = {
    "temperature": "m2 molecule-1 K-1",
    "pressure": "m2 molecule-1 Pa-1",
    "vmr": "m2 molecule-1",
}

PartitionTables = Mapping[tuple[int | str, int], tuple[ArrayLike, ArrayLike]]


class CrossSection:
    """Cross sections on a wavenumber grid for a set of conditions, with their derivatives.

    Returned by :func:`cross_section` and :meth:`LineByLine.cross_section`; every array is
    read-only.

    Attributes
    ----------
    values : numpy.ndarray
        The cross sections, m^2/molecule, shaped ``condition_shape + (n_grid,)``, where
        ``condition_shape`` is the broadcast shape of the temperature, pressure and VMR.
    wavenumber : numpy.ndarray
        The grid, cm^-1, in the caller's order (the order of the last axis of ``values``).
    temperature, pressure, vmr : numpy.ndarray
        The conditions, K, Pa and dimensionless, broadcast to ``condition_shape``.
    derivatives : tuple of str
        The names of the derivatives computed, for :meth:`d`.
    """

    __slots__ = ("_derivatives", "pressure", "temperature", "values", "vmr", "wavenumber")

    def __init__(
        self,
        values: NDArray[np.float64],
        derivatives: dict[str, NDArray[np.float64]],
        wavenumber: NDArray[np.float64],
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
    ) -> None:
        self.values = values
        self._derivatives = derivatives
        self.wavenumber = wavenumber
        self.temperature = temperature
        self.pressure = pressure
        self.vmr = vmr

    @property
    def derivatives(self) -> tuple[str, ...]:
        """The names of the derivatives computed, in the order requested."""
        return tuple(self._derivatives)

    def d(self, name: str) -> NDArray[np.float64]:
        """The derivative of the cross sections with respect to ``name``.

        Parameters
        ----------
        name : str
            ``"temperature"`` (m^2/(molecule K)), ``"pressure"`` (m^2/(molecule Pa)) or
            ``"vmr"`` (m^2/molecule).

        Returns
        -------
        numpy.ndarray
            Shaped like :attr:`values`.

        Raises
        ------
        KeyError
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
        conditions). ``wavenumber``, ``temperature``, ``pressure`` and ``vmr`` are
        coordinates. Every variable carries its ``units``.

        Raises
        ------
        ImportError
            If xarray is not installed (``pip install 'absrbrs[xarray]'``).
        """
        try:
            import xarray
        except ImportError as error:
            raise ImportError(
                "CrossSection.to_xarray needs xarray: pip install 'absrbrs[xarray]'"
            ) from error
        ndim = self.temperature.ndim
        dims = ("condition",) if ndim == 1 else tuple(f"condition_{k}" for k in range(ndim))
        full = (*dims, "wavenumber")
        data: dict[str, Any] = {
            "cross_section": (full, self.values, {"units": "m2 molecule-1"}),
        }
        for name, d in self._derivatives.items():
            data[f"d_{name}"] = (full, d, {"units": _UNITS[name]})
        coords = {
            "wavenumber": ("wavenumber", self.wavenumber, {"units": "cm-1"}),
            "temperature": (dims, self.temperature, {"units": "K"}),
            "pressure": (dims, self.pressure, {"units": "Pa"}),
            "vmr": (dims, self.vmr, {"units": "1"}),
        }
        return xarray.Dataset(data, coords=coords)

    def __repr__(self) -> str:
        names = ", ".join(self._derivatives) or "none"
        return (
            f"CrossSection(conditions {self.temperature.shape}, {self.wavenumber.size} "
            f"wavenumbers, derivatives: {names})"
        )


def _tables(
    partition: PartitionTables | None,
) -> list[tuple[int, int, NDArray[np.float64], NDArray[np.float64]]]:
    """The user partition tables as (molecule, isotopologue, T, Q) for the extension."""
    if partition is None:
        return []
    if not isinstance(partition, Mapping):
        raise TypeError("partition must map (molecule, isotopologue) to (temperature, q)")
    tables = []
    for key, value in partition.items():
        try:
            molecule, isotopologue = key
            temperature, q = value
        except (TypeError, ValueError):
            raise TypeError(
                f"partition must map (molecule, isotopologue) to (temperature, q), not "
                f"{key!r} to {type(value).__name__}"
            ) from None
        what = f"the partition table of {key!r}"
        tables.append(
            (
                to_molecule(molecule),
                number("isotopologue", isotopologue),
                reals("temperature", f"{what}: temperature", temperature),
                reals("q", f"{what}: q", q),
            )
        )
    return tables


def _conditions(
    temperature: ArrayLike, pressure: ArrayLike, vmr: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The conditions broadcast together, as contiguous float64 copies."""
    arrays = [
        np.asarray(numeric(name, value, "iuf", "real numbers"), dtype=np.float64)
        for name, value in (("temperature", temperature), ("pressure", pressure), ("vmr", vmr))
    ]
    try:
        t, p, x = np.broadcast_arrays(*arrays)
    except ValueError:
        shapes = ", ".join(str(a.shape) for a in arrays)
        raise invalid_input(
            f"temperature, pressure and vmr do not broadcast together (shapes {shapes})"
        ) from None
    return np.array(t), np.array(p), np.array(x)


def _derivative_names(derivatives: str | Sequence[str]) -> list[str]:
    names = [derivatives] if isinstance(derivatives, str) else list(derivatives)
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"derivative names must be str, not {type(name).__name__}")
    return names


class LineByLine:
    """A line-by-line cross-section calculator: a line list prepared for repeated evaluation.

    Construction does the per-line work once (culling, isotopologue masses, the partition
    functions at 296 K); each :meth:`cross_section` call then evaluates the conditions.

    Parameters
    ----------
    lines : LineList
        The lines.
    tier : {"fast", "accurate"}, optional
        The accuracy tier of the Faddeeva kernel (see :mod:`absrbrs.special`).
    cutoff : float, optional
        The cutoff width W, cm^-1 (finite and positive).
    cull_below : float, optional
        If given, the lines with S_ref below it (cm^-1/(molecule cm^-2)) are dropped.
    partition : dict, optional
        User partition functions, ``{(molecule, isotopologue): (temperature, q)}``: Q at the
        temperatures (K) of a table, for the isotopologues it covers; the others use
        TIPS-2021. ``molecule`` may be a number or a name. Each table must cover 296 K and
        the temperatures of every call; it is interpolated in ln Q against ln T.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    InvalidInputError
        If an option or a table is invalid, an isotopologue of the lines has no known mass,
        or a partition function does not cover 296 K.
    MissingPartitionFunctionError
        If an isotopologue has no partition function.
    """

    __slots__ = ("_inner",)

    def __init__(
        self,
        lines: LineList,
        *,
        tier: str = "fast",
        cutoff: float = 25.0,
        cull_below: float | None = None,
        partition: PartitionTables | None = None,
    ) -> None:
        if not isinstance(lines, LineList):
            raise TypeError(f"lines must be a LineList, not {type(lines).__name__}")
        if not isinstance(tier, str):
            raise TypeError(f"tier must be a str, not {type(tier).__name__}")
        cull = None if cull_below is None else real("cull_below", cull_below)
        self._inner = _absrbrs.LineByLine(
            lines._inner, tier, real("cutoff", cutoff), cull, _tables(partition)
        )

    def __len__(self) -> int:
        """The number of lines evaluated (after culling)."""
        return len(self._inner)

    def cross_section(
        self,
        *,
        wavenumber: ArrayLike,
        temperature: ArrayLike,
        pressure: ArrayLike,
        vmr: ArrayLike,
        derivatives: str | Sequence[str] = (),
        num_threads: int = 1,
    ) -> CrossSection:
        """Cross sections, and optionally their state derivatives, on a wavenumber grid.

        Parameters
        ----------
        wavenumber : array_like
            The grid, cm^-1: 1-D, finite and without duplicates, in any order (the results
            follow it).
        temperature, pressure, vmr : array_like
            The conditions: temperatures (K, > 0), total pressures (Pa, >= 0) and volume
            mixing ratios (0 to 1), broadcast together; the conditions are the broadcast
            elements in C order.
        derivatives : str or sequence of str, optional
            Any of ``"temperature"``, ``"pressure"`` and ``"vmr"``, each at most once.
        num_threads : int, optional
            The number of threads. The results are bitwise identical for any value; each
            thread count uses a pool that is created on first use and kept.

        Returns
        -------
        CrossSection

        Raises
        ------
        TypeError
            If an argument has the wrong type.
        InvalidInputError
            If the grid has duplicates or non-finite values, a condition is invalid, a
            derivative is unknown or repeated, ``num_threads`` is not 1 to 1024, or the
            outputs would exceed ``MAX_CROSS_SECTION_VALUES`` values.
        OutsideTableError
            If a temperature is outside an isotopologue's partition-function table.
        MemoryError
            If the outputs cannot be allocated.
        """
        nu = reals("wavenumber", "wavenumber", wavenumber)
        t, p, x = _conditions(temperature, pressure, vmr)
        names = _derivative_names(derivatives)
        threads = operator.index(num_threads)
        if threads < 1:
            raise invalid_input(f"num_threads must be 1 to 1024, not {threads}")
        order = None if np.all(nu[1:] > nu[:-1]) else np.argsort(nu, kind="stable")
        grid = nu if order is None else np.ascontiguousarray(nu[order])
        if order is not None and np.any(grid[1:] == grid[:-1]):
            raise invalid_input("the wavenumber grid has duplicate values")
        values, jac = self._inner.cross_section(
            grid, t.ravel(), p.ravel(), x.ravel(), names, threads
        )
        shape = (*t.shape, nu.size)

        def caller_order(a: NDArray[np.float64]) -> NDArray[np.float64]:
            if order is None:
                return read_only(a)
            out = np.empty_like(a)
            out[..., order] = a
            return read_only(out)

        values = caller_order(values.reshape(shape))
        jac = jac.reshape((len(names), *shape))
        derivative = {name: caller_order(jac[k]) for k, name in enumerate(names)}
        return CrossSection(
            values,
            derivative,
            read_only(nu.copy()),
            read_only(t),
            read_only(p),
            read_only(x),
        )


def cross_section(
    lines: LineList,
    *,
    wavenumber: ArrayLike,
    temperature: ArrayLike,
    pressure: ArrayLike,
    vmr: ArrayLike,
    tier: str = "fast",
    cutoff: float = 25.0,
    cull_below: float | None = None,
    derivatives: str | Sequence[str] = (),
    partition: PartitionTables | None = None,
    num_threads: int = 1,
) -> CrossSection:
    """Cross sections of ``lines``, and optionally their state derivatives.

    A thin wrapper: ``LineByLine(lines, tier=..., cutoff=..., cull_below=...,
    partition=...).cross_section(wavenumber=..., ...)``. Build a :class:`LineByLine` once to
    evaluate the same lines repeatedly. See :class:`LineByLine` and
    :meth:`LineByLine.cross_section` for the parameters, the return value and the
    exceptions.
    """
    lbl = LineByLine(lines, tier=tier, cutoff=cutoff, cull_below=cull_below, partition=partition)
    return lbl.cross_section(
        wavenumber=wavenumber,
        temperature=temperature,
        pressure=pressure,
        vmr=vmr,
        derivatives=derivatives,
        num_threads=num_threads,
    )
````

In `python/absrbrs/__init__.py`, replace

````python
from absrbrs import _absrbrs, partition, special
````

with

````python
from absrbrs import _absrbrs, partition, special
from absrbrs.engine import CrossSection, LineByLine, cross_section
````

In `python/absrbrs/__init__.py`, replace

````python
__all__ = [
    "AbsrbrsError",
    "InvalidInputError",
    "LineList",
````

with

````python
__all__ = [
    "AbsrbrsError",
    "CrossSection",
    "InvalidInputError",
    "LineByLine",
    "LineList",
````

In `python/absrbrs/__init__.py`, replace

````python
    "__version__",
    "partition",
````

with

````python
    "__version__",
    "cross_section",
    "partition",
````

In `python/absrbrs/_absrbrs/__init__.pyi`, replace

````python
__all__ = [
    "LineList",
````

with

````python
__all__ = [
    "MAX_CROSS_SECTION_VALUES",
    "LineByLine",
    "LineList",
````

In `python/absrbrs/_absrbrs/__init__.pyi`, replace

````python
__version__: Final[str]
````

with

````python
__version__: Final[str]
MAX_CROSS_SECTION_VALUES: Final[int]
````

Append to `python/absrbrs/_absrbrs/__init__.pyi`:

````python
@final
class LineByLine:
    def __new__(
        cls,
        lines: LineList,
        tier: str,
        cutoff: float,
        cull_below: float | None,
        partition: list[tuple[int, int, NDArray[np.float64], NDArray[np.float64]]],
    ) -> LineByLine: ...
    def __len__(self) -> int: ...
    def cross_section(
        self,
        wavenumber: NDArray[np.float64],
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
        derivatives: list[str],
        num_threads: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
````

In `docs/api.md`, replace

````markdown
The package also re-exports {class}`absrbrs.LineList` and the exceptions of {mod}`absrbrs.errors`,
and provides {mod}`absrbrs.partition` and {mod}`absrbrs.special`.
````

with

````markdown
The package also re-exports {func}`absrbrs.cross_section`, {class}`absrbrs.LineByLine`,
{class}`absrbrs.CrossSection`, {class}`absrbrs.LineList` and the exceptions of
{mod}`absrbrs.errors`, and provides {mod}`absrbrs.partition` and {mod}`absrbrs.special`.

## Cross sections

```{eval-rst}
.. automodule:: absrbrs.engine
   :no-members:

.. autofunction:: absrbrs.cross_section

.. autoclass:: absrbrs.LineByLine
   :members: cross_section

.. autoclass:: absrbrs.CrossSection
   :members: derivatives, d, to_xarray
```
````

Run:
```bash
uv run --locked pytest -q
uv run --locked python -m mypy.stubtest absrbrs._absrbrs
uv run --locked mypy --strict python/absrbrs/engine.py
uv run --locked ruff check . && uv run --locked ruff format --check .
uv run --locked --extra docs sphinx-build -E -W --keep-going -b html docs docs/_build/html
```
Expected: 82 tests pass (10 new); stubtest and mypy report no issues; the docs build without warnings.

- [ ] **Step 5: Commit**

```bash
git add absrbrs-py/Cargo.toml absrbrs-py/src/engine.rs absrbrs-py/src/lib.rs absrbrs-py/src/lines.rs absrbrs-py/src/special.rs \
    python/absrbrs/engine.py python/absrbrs/__init__.py python/absrbrs/_absrbrs/__init__.pyi \
    tests/test_cross_section.py tests/test_package.py pyproject.toml uv.lock validation/uv.lock Cargo.lock \
    .github/workflows/ci.yml docs/api.md
git commit -m "feat(python): absrbrs.cross_section, LineByLine and CrossSection

Broadcast conditions, unsorted grids in the caller's order, user partition
tables, a cached pool per thread count, the GIL released, to_xarray.

Dependency audit: xarray (optional extra, Apache-2.0; pandas BSD-3-Clause),
<version from uv.lock>; no advisories on osv.dev for the locked versions;
actively maintained; imported lazily by CrossSection.to_xarray only.

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```
(Replace `<version from uv.lock>` with the locked version, e.g. `2026.9.0`.)

---

### Task 9: Documentation and close-out

**Files:**
- Create: `docs/theory/cross-sections.md`
- Modify: `docs/index.md`, `docs/theory/line-state.md`, `docs/plans/phase-1c-i-followups.md`, `CHANGELOG.md`, `README.md`, `CONTRIBUTING.md`

**Interfaces:**
- Consumes: the measured numbers in `docs/plans/phase-1c-i-followups.md` (Tasks 6 and 7) and the test outputs of Tasks 3 and 4.
- Produces: documentation only.

The theory page states what the engine computes as implemented. Check every number in it against your own test output (Tasks 3 and 4) and change any that differ.

- [ ] **Step 1: The theory page**

Create `docs/theory/cross-sections.md`:

````markdown
# Cross sections

The engine sums the profiles of the lines of a line list on a wavenumber grid, for a set of
atmospheric conditions, and differentiates the sum with respect to the state. This page records
what it computes and how (`absrbrs/src/engine/` and `absrbrs/src/profile/`); the line-state
quantities come from {doc}`line-state` and the kernel from {doc}`faddeeva`.

## The sum

For a condition (T, p, VMR) and a grid point ν,

σ(ν) = Σ_lines A · K(x, y), x = (ν − ν₀′)/σ_D,

over the lines whose window holds ν:

ν₀ − W ≤ ν < ν₀ + W,

with ν₀ the catalogue (unshifted) centre and W the cutoff (25 cm⁻¹ by default). The window is
the one sasktran2 and HAPI use. It does not depend on the state, so σ is a smooth function of
T, p and VMR at every grid point, and the analytic derivatives are the limits of finite
differences. The profile is still centred on the shifted centre ν₀′, so a shifted line sits
slightly off-centre in its window (δ·p is about 0.01 cm⁻¹ against W = 25 cm⁻¹). There is no
pedestal subtraction (the spec's MT-CKD option is deferred).

σ is in m²/molecule, per molecule of the species with every isotopologue at its natural
abundance, because HITRAN intensities include the abundance.

**Culling.** With `cull_below = s`, the lines with S_ref < s are dropped when the calculator is
built, for every call. sasktran2's rule, S_ref · max p_self/(k_B · 10⁻⁷ · 296) < f, selects the
same lines with s = f · k_B · 10⁻⁷ · 296/max p_self. The cull does not depend on the state, so
the derivatives have no cull terms.

## x without the rounding of ν₀′

Far from the centre the profile is steep in relative terms: in the Lorentz wings
d ln K/d ln |x| ≈ −2, so a relative error ε in ν − ν₀′ becomes 2ε in K. Formed from a rounded
ν₀′, ν − ν₀′ carries an absolute error of up to ulp(ν₀)/2 (5.7 × 10⁻¹⁴ cm⁻¹ at 1000 cm⁻¹),
which is 2 × 10⁻¹² relative at 0.05 cm⁻¹ from the centre. The engine therefore forms

x = ((ν − ν₀) − Δ)/σ_D,

with the shift Δ = (δ_air + δ′_air (T − T_ref)) p_air + δ_self p_self computed directly. ν − ν₀
is exact when ν and ν₀ are within a factor of two, so x keeps its relative accuracy everywhere
in the window. (Against the Arb reference the Accurate tier's values improved from 3 × 10⁻¹²
to 1 × 10⁻¹⁴ with this change.)

## State derivatives

For each requested direction θ ∈ {T, p, VMR}, each line adds

∂σ/∂θ = a_θ K + (b_θ + c_θ x) K_x + d_θ K_y,

with K_x = ∂K/∂x and K_y = ∂K/∂y from the kernel triplet, and the per-line coefficients

| Coefficient | Value |
|---|---|
| a_θ | ∂A/∂θ |
| b_θ | −A (∂ν₀′/∂θ)/σ_D |
| c_θ | −A (∂σ_D/∂θ)/σ_D |
| d_θ | A ∂y/∂θ |

from the closed-form ∂q/∂θ of {doc}`line-state`. The temperature derivative includes
−d ln Q/dT from the partition function's own interpolant. The VMR derivative includes the
self-broadening and self-shift terms. The path is compiled separately for 1, 2 and 3
directions, and the directions are independent, so the row of a direction does not depend on
which others were requested; the values of the Jacobian path equal those of the values path
bitwise.

## Work decomposition and determinism

- **Construction** (`LineByLine::new`) stores, per line, its parameters and the constants
  (ν₀/c)√(2k_B/m) and expm1(−c₂ν₀/T_ref), and per isotopologue ln Q(296 K). It fails for an
  isotopologue without a known mass, without a partition function, or whose partition function
  does not cover 296 K.
- **Per call**, ln(Q(296)/Q(T)) and d ln Q/dT are evaluated once per (condition, isotopologue),
  before any work starts; a temperature outside a table is an error.
- **Tasks.** The grid is cut into tiles of `TILE` = 2048 points, a constant. Each task is one
  (condition, tile) pair: it finds its lines by binary search over the sorted ν₀ for
  [first point − W, last point + W], computes their line state itself (a line whose window
  spans k tiles is computed k times, about 30 ns each against about 25 µs of kernel work per
  window), and adds their profiles, in sorted-ν₀ order, into its own slice of the outputs.
- **Determinism.** Every grid point therefore sums the same terms in the same order whatever
  the tiling, the thread count and where the grid starts: the results are bitwise identical
  at 1, 2 or 8 threads, and for any slice of a grid.

## Kernel evaluation

- The values path uses a **value-only kernel** (`faddeeva::kernel_value`), which skips w′. In
  every Fast-tier region it uses the full kernel's arithmetic for the value, so its K is
  bitwise equal to the full kernel's; on the Accurate tier it is Johnson's value without the
  derivative.
- **Region ranges** (Fast tier). The Fast tier's region depends on |x| for the line's y only,
  and |x| falls, then rises, along a window. So each window splits into at most one range per
  region on each side of the centre, found by binary search with the kernel's own
  classification, and each range runs one formula in a loop without per-point classification.
  Each point uses the formula of the point-by-point kernel, so the results are bitwise equal
  to it. The Accurate tier runs point by point.

## Accuracy

Against brute-force Arb sums (`reference/data/cross_section.jsonl`: six lines of CO₂ and H₂O
with windows that straddle both grid edges, eight conditions including p = 0, VMR = 0 and 1,
150 K, 1000 K and low pressures (10 Pa, 300 Pa), on 631 points with dense bands at the
kernels' hard spots):

| Tier | Values (relative) | Derivatives (of the term scale S_θ) | Target |
|---|---|---|---|
| Accurate | 7.8 × 10⁻¹⁴ | 8.9 × 10⁻¹³ (margin about 1.1×) | 10⁻¹² |
| Fast | 3.9 × 10⁻⁷ | 4.2 × 10⁻⁷ | 10⁻⁶ (values), 10⁻⁵ (derivatives) |

Every line's contribution to σ is positive, so the kernel's value bound carries over to the
sum. The derivatives are measured against the term scale
S_θ = Σ_lines (|a K| + (|b + c x| + |d|)·|w′(z)|) at the point (with a floor of 10⁻³ of the
row's largest S_θ): the kernels bound the errors of K_x and K_y relative to |w′|, and the
derivative terms can cancel (∂σ/∂T near 296 K) or vanish (K_y crosses zero), so neither
|∂σ/∂θ| nor the per-term magnitudes bound the error a kernel meeting its spec can make. The
Accurate tier's worst derivative errors are where its kernel forms w′ = −2zw + 2i/√π
(3 < |z| < 6), which loses digits, most just inside |z| = 6 at small and moderate y on ∂σ/∂p
(8.9 × 10⁻¹³ at 260 K, 300 Pa; 9.2 × 10⁻¹³ at 220 K, 500 Pa in a finer sweep): the margin to
the target is only about 1.1×. Its replacement is planned for phase 1d.
Richardson-extrapolated central differences of the Accurate values agree with the
analytic derivatives to 3 × 10⁻⁹ (relative to max(|∂σ/∂θ|, 10⁻³ of the row's largest)).
````

In `docs/index.md`, replace

````markdown
theory/partition-functions
theory/line-state
````

with

````markdown
theory/partition-functions
theory/line-state
theory/cross-sections
````

In `docs/index.md`, replace

````markdown
absrbrs is in early development: phase 1b (line lists, partition functions and the
line-state layer, with `absrbrs.LineList` and `absrbrs.partition`) is complete, and phase 1c,
the cross-section engine, is next; there is still no cross-section API. It is not published on
PyPI or crates.io; see {doc}`installation` to build it.
````

with

````markdown
absrbrs is in early development: phase 1c-i (cross sections and their temperature,
pressure and VMR derivatives, with `absrbrs.cross_section` and `absrbrs.LineByLine`) is
complete, and phase 1c-ii (line-parameter derivatives and the adjoint) is next. It is not
published on PyPI or crates.io; see {doc}`installation` to build it.
````

In `docs/theory/line-state.md`, replace

````markdown
respect to the state and to the line parameters. The layer is crate-private until the
cross-section engine of phase 1c uses it; this page records its formulas as implemented
(`absrbrs/src/state/`).
````

with

````markdown
respect to the state and to the line parameters. The layer is crate-private and used by the
cross-section engine ({doc}`cross-sections`); this page records its formulas as implemented
(`absrbrs/src/state/`).
````

In `docs/theory/line-state.md`, replace

````markdown
T > 0, ν₀ > 0, mass > 0 and 0 ≤ VMR ≤ 1. The layer does not check them; its caller, the
phase 1c engine, will.
````

with

````markdown
T > 0, ν₀ > 0, mass > 0 and 0 ≤ VMR ≤ 1. The layer does not check them; its caller, the
engine, does (`LineByLine::new` and every call). The engine computes the per-line constants
(ν₀/c)√(2k_B/m) and expm1(−c₂ν₀/T_ref) once per line, and the shift ν₀′ − ν₀ separately, so
that the profile can form ν − ν₀′ without the rounding of ν₀′ ({doc}`cross-sections`).
````

- [ ] **Step 2: Follow-ups, changelog, README, CONTRIBUTING**

Insert the spec changes, decisions and phase hand-offs after the title block of the follow-ups (before `## Benchmarks`):

In `docs/plans/phase-1c-i-followups.md`, replace

````markdown
## Benchmarks (`cargo bench -p absrbrs --bench engine`)
````

with

````markdown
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
- **§8.1.** The Arb brute-force cross sections cover the pedestal-off case only.
- **§10.2.** The Accurate-tier target (≤ 4 × Fast) moves to phase 1d.
- **§10.2, derivatives (accepted by the maintainer, 2026-10-14).** "Values + 3 state
  derivatives ≤ 1.5 × our own value path" conflicts with optimising the value path on its own
  (see "Targets"). For phase 1c-i the target is: the derivative path costs at most 1.5 × the
  values computed with the full kernel triplet, and both ratios are reported. Measured: 1.49 (O₂) /
  1.51 (CO₂, missed) after Task 6 (denominator: `faddeeva::kernel(..).k`, point by point); after
  Task 7, met: 1.27 (O₂) / 1.48 (CO₂) (denominator: the region loops with the full triplet
  kept alive by `black_box`; see the follow-ups for the method and why reading only `k.k`
  undercounts). Against the value-only path, 3.77 (O₂) / 2.97 (CO₂). Phase 1d keeps ≤ 1.5 × the fast (value-only) path as a goal, with sasktran2's own
  ratio for context and the nightly SIMD option if needed.
- **§7.1, API names.** `LineByLine::new(&lines, partition, options)` takes the partition
  function by value (`P: PartitionFunction + 'static`; `tips2021()` is passed as is), so that
  the calculator borrows nothing; `Options { tier, cutoff, cull_below }` replaces
  `Options::with_cutoff(Cutoff { .. })`; the state Jacobian is
  `cross_section_state_jacobian(grid, conditions, states, out, jac, pool)`; `Condition` has
  fields `temperature`, `pressure` and `vmr`.

## Decisions

- **x = ((ν − ν₀) − Δ)/σ_D**, with the shift Δ computed directly (`state::line_shift`): with
  (ν − ν₀′)/σ_D the rounding of ν₀′ limited the Accurate tier to 3.1e-12 against Arb; with
  this form it is 1.1e-14.
- **Per-line constants.** (ν₀/c)√(2k_B/m) and expm1(−c₂ν₀/T_ref) are computed once per line in
  `LineByLine::new` (`state::LineConstants`). The line-parameter Jacobian still recomputes the
  intensity factor; that half of the phase 1b follow-up moves to phase 1c-ii, its first
  production caller.
- **`state::Condition` is `state::StateCondition`**; the public `Condition` is f64-only.
- **Construction errors.** An isotopologue without a known mass is `InvalidInput` naming it;
  a partition function that does not cover 296 K is `InvalidInput` naming the isotopologue
  and the table's range (`PartitionFunction::temperature_range`, a new provided method). The
  checks cover the lines kept after culling.
- **Error metrics of the Arb comparison** (the design's wording for derivatives near zero):
  both tiers' derivatives are measured relative to max(S_θ, 10⁻³ × the row's largest S_θ),
  with the term scale S_θ = Σ_lines (|a K| + (|b + c x| + |d|)·|w′|) (design §8), because the
  kernel specs bound the errors of K_x and K_y relative to |w′|. The first plan's metrics
  failed on the extended reference without a defect: max(|∂σ/∂θ|, 10⁻³ of the row's largest)
  at 1.3e-11 where the terms of ∂σ/∂T cancel at 296 K (an error of 1.9e-15 of the terms), and
  the per-term Σ|a K| + |(b + c x) K_x| + |d K_y| at 1.3e-5 (Fast) near the zero of K_y at
  |x| ≈ 0.92, y ≈ 0.006.
- **Value-only kernel.** Every Fast-tier region is of the bitwise kind: the value-only forms
  drop the derivative from the same arithmetic. No region needed a separate bound.
- **`TILE` = 2048**, public as `absrbrs::TILE`.
- **rayon** came in with the values path (Task 2) rather than with the determinism tests, so
  that `cross_section` had its final signature from its first commit.
- **`LineList::value` and `has_value` panics** (phase 1b follow-up): kept, as a documented
  carve-out like slice indexing. An out-of-range index is a programming error, and the
  engine only ever indexes `0..len()`.
- **Python.** `absrbrs.engine` holds `cross_section`, `LineByLine` and `CrossSection`
  (`absrbrs.cross_section` is the function). One rayon pool per requested thread count is
  cached for the life of the process; `num_threads=1` runs serially. User partition tables
  replace TIPS-2021 only for their isotopologues. `xarray` is in the dev group, and CI tests
  the wheels with the `xarray` extra.

- **Phase 1a follow-ups.** `kernel_into` stays point by point (its contract allows a batched
  form later); the profile layer evaluates region ranges itself. In the region-range path only
  the Lorentzian loop calls `hypot`; the per-point classification, and its `hypot`, are gone.
- **`_absrbrs.isotopologue_info`** still has no public Python wrapper: nothing in 1c-i needs
  it.

## Measured

- **Accuracy against Arb** (`absrbrs/tests/cross_section_reference.rs`): Accurate values
  7.8e-14 (condition 1, p = 0: the Gaussian tail), derivatives 8.9e-13 of the term scale
  (condition 7, 260 K, 300 Pa, ∂σ/∂p, ν = 1000.006216, |x| ≈ 5.9, just inside the |z| < 6
  identity; a finer review sweep found 9.2e-13 at 220 K, 500 Pa) (target 1e-12): **a margin
  of only about 1.1×.** Any kernel change in Tasks 6–7 must rerun
  `accurate_state_derivatives_match_arb`; the phase 1d kernel fix removes the limit. Fast values 3.9e-7 (target 1e-6), derivatives 4.2e-7 of the term scale
  (target 1e-5).
- **Finite differences** (Accurate, Richardson): 3.0e-9 (target 1e-8). At integer
  temperatures, which are TIPS-2021 nodes, the interpolant is only C¹ and the differences lose
  their order (3e-7 at 296 K).

## For phase 1c-ii

- Line-parameter derivatives and the adjoint reuse `profile::Coefficients` and the
  region ranges; `line_shape_line_jacobian` should reuse `line_shape`'s intensity factor.
- The adjoint's per-tile partial sums must be combined in tile order (spec §7.3).

## For phase 1d

- The sasktran2 speed comparison on real bands; the derivative-cost and parallel-efficiency
  targets re-measured on a desktop or CI machine (see "Targets"). The goal for the derivative
  path is ≤ 1.5 × the fast value path (sasktran2's ratio for context; nightly SIMD if needed).
- The Accurate tier's cost (spec §10.2, now phase 1d).
- The Accurate kernel's derivative for 3 < |z| < 6 uses the cancelling identity
  w′ = −2zw + 2i/√π (spec §6.1 says not to); K_y loses digits there (2.4e-13 relative at
  x ≈ −3.0, y ≈ 4.49). Replace it, for example with the continued fraction or the Weideman
  form, or a compensated identity, together with the Accurate-cost work. Then tighten the
  cross-section derivative check to a strict two-part bound,
  1e-12 · max(|ref|, floor) + 64u · Σ|terms|.

## Benchmarks (`cargo bench -p absrbrs --bench engine`)
````

In `CHANGELOG.md`, replace

````markdown
- Validation of TIPS-2021 against HAPI's embedded tables, at and between HAPI's nodes, and a
  script measuring the interpolation figures; theory pages on partition functions and the line
  state.
````

with

````markdown
- Validation of TIPS-2021 against HAPI's embedded tables, at and between HAPI's nodes, and a
  script measuring the interpolation figures; theory pages on partition functions and the line
  state.
- `absrbrs::engine`: `LineByLine`, `Options`, `Condition` and `State`; cross sections and their
  derivatives with respect to temperature, pressure and VMR on a wavenumber grid for many
  conditions, on (condition, tile) tasks that run on the caller's rayon pool and give bitwise
  identical results for any thread count.
- `absrbrs::faddeeva::kernel_value`, the value-only Voigt kernel (bitwise equal to the full
  kernel's K); Fast-tier region ranges and an even/odd Weideman polynomial.
- `absrbrs.cross_section`, `absrbrs.LineByLine` and `absrbrs.CrossSection` (with `d()` and
  `to_xarray()`), with user partition tables and a `num_threads` option.
- Brute-force Arb cross sections with state derivatives in `reference/`; criterion benchmarks
  of the spec §10.1 workload; a theory page on cross sections.
````

In `README.md`, replace

````markdown
**Status:** pre-alpha. Phase 1b (line data, partition functions and the line-state layer) is
complete and phase 1c (the cross-section engine) is next; there is still no usable
cross-section API. See the
````

with

````markdown
**Status:** pre-alpha. Phase 1c-i (cross sections and their temperature, pressure and VMR
derivatives, in Rust and Python) is complete; phase 1c-ii (line-parameter derivatives and the
adjoint) is next. See the
````

In `CONTRIBUTING.md`, replace

````markdown
uv run --directory validation python -m pytest   # Faddeeva tiers against Arb; TIPS-2021 against HAPI
````

with

````markdown
uv run --directory validation python -m pytest   # Faddeeva tiers against Arb; TIPS-2021 against HAPI
cargo +1.99.0 clippy --workspace --all-targets -- -D warnings   # the newest lints, as CI's latest stable
````

- [ ] **Step 3: Run every check**

Run the whole "Checks" block of `CONTRIBUTING.md` (it now includes the 1.99 clippy), plus `uv run --locked pre-commit run --all-files`. Expected: everything passes; `uv run --directory reference python -m absrbrs_reference generate` leaves `reference/data` unchanged.

- [ ] **Step 4: Commit**

```bash
git add docs/theory/cross-sections.md docs/index.md docs/theory/line-state.md docs/plans/phase-1c-i-followups.md \
    CHANGELOG.md README.md CONTRIBUTING.md
git commit -m "docs: cross-section theory page; phase 1c-i follow-ups, spec changes and measured targets

Co-Authored-By: <the model that wrote it> <noreply@anthropic.com>"
```

---

## Phase 1c-i exit checklist (design §1–§9)

- [ ] Windows on the unshifted ν₀, culling by minimum S_ref, construction checks (mass, partition function, 296 K): Tasks 1, 2.
- [ ] Values and the state Jacobian (T, p, VMR), monomorphized for 1–3 directions, with the a/b/c/d coefficients: Tasks 2, 4.
- [ ] (condition, tile) tasks on `Option<&ThreadPool>`, line state per task, sorted-ν₀ summation; bitwise determinism at 1/2/8 threads and for any tile placement: Tasks 2, 5.
- [ ] Arb brute-force cross sections (Accurate ≤ 1e-12; Fast 1e-6 values, 1e-5 derivatives of the term magnitudes); Richardson differences ≤ 1e-8; proptests: Tasks 3, 4, 5, 7.
- [ ] Value-only kernel (every region bitwise), region ranges and the Weideman split, each kept on a measured gain: Tasks 6, 7.
- [ ] Criterion benchmarks of the §10.1 workload, the two targets measured and recorded (met or missed): Tasks 6, 7.
- [ ] Python `cross_section`, `LineByLine`, `CrossSection` (broadcasting, unsorted grids, user partition tables, cached pools, GIL released, `to_xarray`), stubs and API docs; xarray audited: Task 8.
- [ ] No new `Error` variant; no HITRAN data committed; rayon and xarray audited and recorded: Tasks 2, 8.
- [ ] Theory page, follow-ups with the design §6 spec changes, CHANGELOG, README: Task 9.
