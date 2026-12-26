# Contributing to absrbrs

## Setup

```bash
rustup update stable        # CI uses the latest stable Rust (rust-toolchain.toml: "stable")
uv sync                     # Python environment with the dev tools; builds the extension
uv run pre-commit install   # formatting and lint checks on every commit
```

`uv run` rebuilds the extension whenever the Rust sources change, so `uv run pytest` always
tests the current code. Keep stable Rust up to date: CI installs the latest, whose new clippy
lints an older local toolchain does not show.

Run cargo from inside the repository. `.cargo/config.toml` sets
`PYO3_BUILD_EXTENSION_MODULE=1`, which lets cargo build `absrbrs-py` without a suitable Python
interpreter, but cargo reads that file only from the directory it is started in and its
parents.

## Checks (the same ones CI runs)

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo build --workspace --lib
RUSTDOCFLAGS="-D warnings" cargo doc -p absrbrs --no-deps --document-private-items
cargo check --workspace --target s390x-unknown-linux-gnu   # rustup target add s390x-unknown-linux-gnu
cargo test --workspace
cargo test -p absrbrs --bench faddeeva   # runs each benchmark once; timing is not checked
cargo test -p absrbrs --bench engine --locked   # likewise, for the engine benchmarks
cargo +1.85.0 check --workspace --lib   # the MSRV: rustup toolchain install 1.85.0
cargo package -p absrbrs                # add --allow-dirty while changes are uncommitted
uv run ruff check .
uv run ruff format --check .
uv run --locked tools/fast_rational.py --check
uv run --locked tools/taylor_patches.py --check
uv run --locked tools/fast_forms.py   # the Fast tier's forms against w (about 40 s)
python3 tools/check_vectorised.py   # the hot loops keep their packed divisions (needs objdump)
uv run pytest
uv run python -m mypy.stubtest absrbrs._absrbrs
uv run --directory reference python -m pytest
uv run --directory reference python -m absrbrs_reference generate   # then: git status reference/data
uv run --directory prototypes/faddeeva python -m pytest
uv run --directory validation python -m pytest   # Faddeeva tiers against Arb; TIPS-2021 against HAPI
cargo +1.99.0 clippy --workspace --all-targets -- -D warnings   # the newest lints, as CI's latest stable
uv run --extra docs sphinx-build -E -W --keep-going -b html docs docs/_build/html
uvx --from actionlint-py==1.7.12.25 actionlint   # after changing .github/workflows
```

Wall-clock benchmarks of the Faddeeva kernels: `cargo bench -p absrbrs --bench faddeeva`. Of the
engine on the spec §10.1 workload, with the adjoint and the line-parameter rows (about 15
minutes, on an idle machine): `cargo bench -p absrbrs --bench engine`; see
`docs/plans/phase-1c-i-followups.md` and `docs/plans/phase-1c-ii-followups.md` for the protocol.

The comparison with HAPI and sasktran2 on real HITRAN bands (spec §8.5) is in `benchmarks/`, a
project of its own that pins both codes; `docs/validation/comparison.md` presents its results:

```bash
uv run --locked --directory benchmarks python -m pytest               # on made-up lines, as CI does
uv run --locked --directory benchmarks python -m absrbrs_comparison   # accuracy; add --write for the page's tables
uv run --locked --directory benchmarks python -m absrbrs_comparison --aer DIR   # line mixing, on your own AER files
uv run --locked --directory benchmarks python sasktran2_speed.py      # speed, on an idle machine
```

The last two download the lines from hitran.org into a temporary directory. With `--hitran
/path/to/hitran_lines` they take them from your own HAPI tables instead, which they only read. The
speed script's docstring describes its workloads and protocol (fresh processes, the codes
alternating, the load average recorded), and how to time another build of either code.

CI also tests the packaged crate on its own, as `cargo test` on the crates.io sources would:
extract `target/package/absrbrs-*.crate` outside the repository and run `cargo test --locked`
there (the reference-backed integration tests are not published). The pre-commit hooks
(whitespace, end-of-file, YAML and TOML checks) run locally only, not in CI.

The documentation build downloads the Python and numpy inventories; see
`docs/installation.md` for building it offline.

## Continuous integration

Every action is pinned to a commit SHA, with its version in a comment. Dependabot updates the
actions, `Cargo.lock` and the `uv.lock` files weekly, in one grouped pull request each, and
only to releases at least a week old.

- `.github/workflows/ci.yml`, on every pull request and push to `main`:
  - lint: rustfmt, clippy, rustdoc, `cargo check` for the big-endian wheel target (s390x;
    32-bit platforms are not supported), the crate package and its tests, ruff and actionlint,
    and the coefficients of the kernels (`tools/fast_rational.py --check`,
    `tools/taylor_patches.py --check`, `tools/fast_forms.py`);
  - the Rust tests on Linux, macOS and Windows, on Linux also built for x86-64-v3 (as the
    x86-64 wheels are) and with the loops of a CPU without AVX2, with one test file on such a CPU
    (emulated); and `cargo check` of the libraries with Rust 1.85.0 (the MSRV);
  - the vectorisation check (`tools/check_vectorised.py`, below) on Linux x86-64, for the
    baseline and for x86-64-v3, and on Linux aarch64;
  - on each of the three systems, one abi3 wheel built and tested with Python 3.12 and 3.14,
    and on Linux also with Python 3.12 and the oldest supported numpy (1.26);
  - the strict documentation build and the type stubs;
  - the reference generator's tests, a regeneration of every reference file, and the Faddeeva
    prototype's tests;
  - the accuracy of both Faddeeva tiers against Arb values computed at run time, and
    TIPS-2021 against HAPI's embedded tables at HAPI's nodes (`validation/`); and cross
    sections of made-up lines against HAPI, sasktran2 and an independent sum (`benchmarks/`);
  - "All checks passed", which succeeds only if every job above did: the one check to
    require.
- `.github/workflows/release.yml`, on pushes to `main`, tags `v*`, and pull requests that touch
  the packaging: wheels for every platform and the sdist, installed and tested on every
  platform with a GitHub runner. The x86-64 wheels are compiled for x86-64-v3 (AVX2 and FMA), and
  one job checks on an emulated older CPU that `import absrbrs` then raises an ImportError
  (`python/absrbrs/_cpu.py`). A tag also checks the tag against the Cargo version and publishes.
- `.github/workflows/docs.yml`: publishes the documentation from `main` to GitHub Pages.
- `.github/workflows/scheduled.yml`, every Monday: the Rust tests on Intel macOS; a regeneration
  of every reference file on Linux and macOS that fails on any difference from the committed
  data; and the comparison with HAPI and sasktran2 on HITRAN's current lines, which fails if a
  difference exceeds its bound (`BOUNDS` in `benchmarks/absrbrs_comparison/compare.py`).

## Keeping the hot loops vectorised

Both tiers' time goes mostly into the loops of the rational regions (Cf0 to Cf9): a few
multiply-adds and at most one division per point, which the compiler vectorises (two or four
points at a time). A change that stops one vectorising leaves every result bitwise the same and
makes its path 40 % slower or worse, up to three times, so `tools/check_vectorised.py` checks
the release build: it disassembles the engine benchmark and fails if a copy of one of the loops
has no packed operation. The loops are functions in `absrbrs/src/profile/mod.rs`:
`rational_values`, `rational_derivatives`, `rational_block`, `block_update`, `rational_terms`
(the adjoint) and `rational_sums` (the adjoint on aarch64); and in `absrbrs/src/profile/mixing.rs`,
for lines with line mixing, `rational_w`, `mixed_values` and `mixed_terms`. The Fast tier's forms near
the centre have `form_values` and `form_w` in `absrbrs/src/faddeeva/composite.rs`, and the interpolated
wings `add_polynomial`, `add_moments`, `evaluate_series` and `add_powers` in `absrbrs/src/engine/wings/`.

They are inlined into their paths, and a loop can vectorise in one place and not in another. On
Linux the check looks at each inlined copy, which it finds with `addr2line` in a build with line
tables. On macOS, which has no `addr2line`, it builds with `--cfg absrbrs_check_vectorised`, which
keeps the loops out of line, and checks one copy of each instantiation: run it on Linux before
relying on a change to these loops.

What phase 1d learned about keeping them vectorised:

- **Fuse into per-point outputs, never into loop-carried reductions.** σ[i] = fma(a, b, σ[i])
  vectorises; s = fma(gᵢ, kᵢ, s) summed over the points does not (on aarch64 the adjoint's
  divisions then ran one at a time, 13 to 15 % slower). Reductions use plain `+=` and
  multiply their factors in once per range.
- **Keep in-order sums out of the loop that divides.** LLVM vectorises a loop with an in-order
  floating-point sum on aarch64, not on x86-64. There the adjoint computes its terms into a
  small buffer (`rational_terms`, vectorised) and sums them in a second pass: the same
  additions in the same order, so the same bits, and about twice as fast.
- **Write one thing per loop when there are many outputs.** The one loop over σ, the state rows
  and a line parameter stops vectorising from two state rows. Then the points go through a
  buffer of 32 (`Block`): one loop evaluates the rational form, and one loop per output reads it.
- **Copy what a loop only reads.** Behind a reference, the line's constants may overlap the
  memory that the loop writes, as far as the compiler knows; `rational_derivatives` works on
  local copies, and gets the part of a line parameter's values that it writes by value
  (`LineTerms::part`). Whether it needs them depends on where it is inlined.
- **Keep range finding out of line.** `profile::region_ranges_on` is a function of its own, never
  inlined; otherwise its searches and branches end up in the functions of the loops around it. For
  the values, the loops of one range are a function too, `profile::add_values_in_region`.
- **Keep the results of a short loop in memory.** LLVM unrolls a loop over the 8 points of a block
  (`LANES`) completely, and then has to find the eight equal computations again. It starts from the
  array that they are written to. If it can do without the array, as when the next loop is unrolled
  too, the points are computed one at a time (on aarch64). `add_values_in_region_with` passes the
  array through `std::hint::black_box`.
- **Fill a block with whole vectors.** Points that are written one at a time and then read as a
  vector make the CPU wait until all of them are in the cache. So the last block of a range of
  values reaches back over points that are done, and only its new ones are added: 3 % of the time
  for CO₂ on a coarse grid, where the windows near the lines' centres are short.
- **Keep one loop per region.** Each region range gets its own loop with its form fixed
  (`with_rational!`, `with_form!`); a loop that picks the region or the form per point does not
  vectorise.

A plain `cargo` or `uv` build on x86-64 is for the baseline target, and has the hot loops twice:
for that target, and for AVX2 and FMA, which it uses if the CPU has them
(`absrbrs/src/cpu.rs`). For the code of the loops this means:

- **A loop runs inside a `cpu_fn!`**, the macro that defines a function in both versions and chooses
  between them. Its code is generic over the version, `C: Cpu`, and its multiply-adds are `C::fma`.
- **Every function between the `cpu_fn!` and the loop is `#[inline(always)]`.** One that is not
  inlined is compiled for the baseline, and a fused multiply-add there is a call of the C library:
  the same result, but several times slower.
- **Keep `C::fma` out of closures**, and so out of `array::map`, `array::from_fn` and `fold`: the
  compiler is free not to inline them. It does with a small one that is called in one place
  (`Block::block_update`), and did not with the others that were here. Write a loop.

`tools/check_vectorised.py` fails if a call of the C library's `fma` is left. The macro has the only
`unsafe` code of the crate; everywhere else it is an error.

To run what a CPU without AVX2 runs, set `RUSTFLAGS="--cfg absrbrs_target_only"`; for what the wheels
hold, `RUSTFLAGS="-C target-cpu=x86-64-v3"`; each with a `CARGO_TARGET_DIR` of its own. The last bits
of the first differ from those of the others.

If the check fails after a change, compare the timing of the affected path (the engine
benchmark) before and after, and restructure the loop. If a new loop is hot, give it a named
function with the same two `cfg_attr` inline attributes and add it to `LOOPS` in the script,
with the operation that it must have packed.

## Reference data

After changing dependencies in the root `pyproject.toml`, run `uv lock --directory validation`
and `uv lock --directory benchmarks`, and commit both `uv.lock` files: they embed absrbrs's
`requires-dist`, so CI's validation job fails until they are regenerated. The `validation-lock`
and `benchmarks-lock` pre-commit hooks check them.

Arb reference values live in `reference/data/` and are produced by `reference/` (python-flint,
pinned). Regenerate them with
`uv run --directory reference python -m absrbrs_reference generate [--only NAME]`
and commit the data together with the manifest. Never edit the data by hand. Tolerances in
tests are never loosened without a written justification in the test.

## Local line data (opt-in)

HITRAN line data is never committed, shipped or uploaded, including in CI artifacts, so the
tests use synthetic records. One opt-in test reads your own HAPI caches (for example
sasktran2's `database/hitran_lines`), checks every table and prints its line count, timing and
skipped records:

```bash
ABSRBRS_HITRAN_LINES_DIR=/path/to/hitran_lines cargo test -p absrbrs --release --test local_hitran -- --nocapture
```

The same holds for the AER line files (LBLRTM's line database), whose licence restricts their
use: another opt-in test reads your own copy (for example the `line_files_By_Molecule` that
sasktran2 downloads), checks every file against a count of its records and prints how many lines
have mixing coefficients:

```bash
ABSRBRS_AER_LINES_DIR=/path/to/line_files_By_Molecule cargo test -p absrbrs --release --test local_aer -- --nocapture
```

The coefficients of AER's MT_CKD continuum are under the same terms. Its opt-in test compares with the
sample output in your own checkout of <https://github.com/AER-RC/MT_CKD_H2O>:

```bash
ABSRBRS_MT_CKD_DIR=/path/to/MT_CKD_H2O cargo test -p absrbrs --lib sample_output -- --nocapture
```

The same terms apply to the coefficients of its CO₂, N₂ and O₂ continua. The opt-in tests read your own copy of the file
that has them, `pyLBL/mt_ckd/mt-ckd.nc` of <https://github.com/GRIPS-code/pyLBL>:

```bash
ABSRBRS_MT_CKD_CO2_FILE=/path/to/mt-ckd.nc uv run pytest tests/test_carbon_dioxide.py tests/test_collision.py
```

HITRAN states no licence for its collision-induced absorption files either. Their opt-in test reads the
`.cia` files in a directory of yours, checks that no data set is lost and prints the bands:

```bash
ABSRBRS_HITRAN_CIA_DIR=/path/to/cia cargo test -p absrbrs --test local_cia -- --nocapture
```

Nor does it for its absorption cross sections, and LBLRTM's are for research use only. Their opt-in tests read each of the
`.xsc` files in a directory of yours, and all of the molecules in your copy of LBLRTM's index `FSCDXS`
(<https://github.com/AER-RC/cross-sections>):

```bash
ABSRBRS_HITRAN_XSC_DIR=/path/to/xsc ABSRBRS_LBLRTM_XS=/path/to/FSCDXS \
    cargo test -p absrbrs --test local_xsc -- --nocapture
```

Without the variables they are skipped; CI never sets them. The continuum code is written from AER's user
guides and release notes, the attributes of the data files, the papers, and the results of AER's programs. AER's
licence covers its source code too, so don't port from it, nor from code that was ported from it (as pyLBL's and
sasktran2's continua were). Running LBLRTM to compare with is fine; its output stays out of the repository.

## Generated data (`tools/`)

These uv scripts generate committed data; run them only to regenerate it, and commit the
outputs together:

- `uv run tools/fast_rational.py` writes `absrbrs/src/faddeeva/rational_coefficients.rs`, both
  tiers' rational forms of the continued fraction (depths 0, 1, 2, 3, 5 and 9), with sympy
  (pinned in the script's header and locked in `tools/fast_rational.py.lock`).
  `uv run --locked tools/fast_rational.py --check` fails if the committed file differs from
  the output, or the lock from the header; CI runs it. After changing the header's pins, run
  `uv lock --script tools/fast_rational.py` and commit the lock. Never edit the generated
  file.
- `uv run tools/taylor_patches.py` writes `absrbrs/src/faddeeva/accurate/taylor_coefficients.rs`,
  the Accurate tier's Taylor patches along the real axis, with mpmath (pinned in the script's
  header and locked in `tools/taylor_patches.py.lock`). `--check`, the lock and CI work as for
  `tools/fast_rational.py`.
- `uv run tools/fast_forms.py --fit` writes `absrbrs/src/faddeeva/fast/form_coefficients.rs`, the
  Fast tier's two forms outside the continued fraction's bands, fitted with numpy and scipy.
  Without `--fit` it checks the committed coefficients against w at 30 digits (mpmath); CI runs
  that. The last digits of a fit depend on the linear algebra library, so the output is not
  compared. A new fit changes the Fast tier's bits: rerun the Rust tests and the validation.
- `uv run tools/isotopologues.py` writes `absrbrs/src/lines/isotopologue_table.rs` from HAPI's
  `hapi.ISO` (hitran-api, pinned in the script's header). Never edit the generated file.
- `uv run tools/tips2021.py` downloads the TIPS-2021 Zenodo record, checks each file's MD5,
  loads the `.QTpy` pickles with an unpickler that refuses all globals, cross-checks the
  result against the record's Fortran tables, and writes `absrbrs/data/tips2021.bin` and its
  manifest `absrbrs/data/tips2021.json`. `tests/test_data_files.py` checks the two against
  each other.

The interpolation figures quoted for TIPS-2021 (in `docs/theory/partition-functions.md` and the
`Tips2021` rustdoc) are printed by
`uv run --locked --directory validation python -m absrbrs_validation.tips_interpolation`.

## The Faddeeva prototype

`prototypes/faddeeva/` is the phase 0 study that chose the Fast-tier algorithm. Its report is
regenerated with `uv run --directory prototypes/faddeeva python -m faddeeva_prototype report`,
which writes `docs/validation/data/faddeeva_prototype.json` and
`docs/validation/faddeeva-prototype-table.md`. The dense Arb map it uses is cached in
`prototypes/faddeeva/.cache/` (not committed).

## Releasing

1. Set `version` in `[workspace.package]` of `Cargo.toml` (the only place it is set), move the
   `[Unreleased]` entries of `CHANGELOG.md` under the new version, and merge to `main`.
2. Tag the merge commit `v<version>` and push the tag. `release.yml` checks that the tag
   matches the Cargo version and is on `main`, builds and tests every wheel, then publishes to
   PyPI and crates.io with Trusted Publishing (environments `pypi` and `crates-io`, each with
   required reviewers).

One-time repository setup:

- GitHub Pages with source "GitHub Actions", before the first push to `main` (`docs.yml`
  deploys there).
- A tag ruleset that restricts `v*` tags to maintainers.
- Create the GitHub environments `pypi` and `crates-io`, each with required reviewers and a
  deployment rule allowing only `v*` tags, before the first tag: a workflow that references a
  missing environment creates it without protection.
- Trusted Publishers on PyPI and crates.io for this repository's `release.yml`.
- First-release order: Trusted Publishing needs an existing crate, so publish the first crate
  version to crates.io by hand and configure its Trusted Publisher before pushing the first
  tag. That first tag's crates.io job then fails with "already exists", which is expected
  (PyPI still publishes); later tags publish both.
