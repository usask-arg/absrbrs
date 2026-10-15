# Changelog

All notable changes to absrbrs are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Cargo workspace with the `absrbrs` core crate and its error type.
- The `absrbrs` Python package (extension module `absrbrs._absrbrs`) with its exception
  hierarchy.
- Arb reference values of the Faddeeva function and its derivative.
- The phase 0 Faddeeva prototype and its report, which chose the Fast-tier algorithm.
- Third-party licence register (`THIRD_PARTY.md`) with the outcome of each phase 0 licence check.
- Contributor tooling: pre-commit hooks, dependabot configuration and `CONTRIBUTING.md`.
- Documentation site, CI, release and scheduled workflows.
- `absrbrs::faddeeva`: w(z) and its derivative, and the Voigt kernel triplet, at the Fast and
  Accurate tiers (the Accurate tier ports the MIT-licensed Faddeeva Package).
- `absrbrs.special.faddeeva` and `absrbrs.special.voigt_kernel`.
- Validation of both tiers against Arb in CI; benchmarks against sasktran2's J-pole
  approximation.
- `absrbrs::lines`: `LineList`, a structure-of-arrays line list sorted by ν₀, with optional
  fields (n_self, δ_self, δ′_air) and their defaults, `select` and `with_column`; the HITRAN
  isotopologue table (masses and abundances, generated from HAPI's `hapi.ISO`).
- `absrbrs::io`: readers for HITRAN `.par` files and HAPI `.data`/`.header` caches.
- `absrbrs::partition`: the `PartitionFunction` trait; the built-in TIPS-2021 tables
  (181 isotopologues at 1 K steps, MIT-licensed, embedded as f32) and user tables
  (`TabulatedPartition`), both giving Q and a consistent d ln Q/dT by cubic Hermite
  interpolation of ln Q.
- The crate-private line-state layer: the line-shape quantities (A, ν₀′, σ_D, y) of a line at
  a condition, with closed-form derivatives with respect to T, p, VMR and every line field,
  checked against dual numbers and Arb.
- `absrbrs.LineList` (with `from_hitran`, `from_hapi` and `from_arrays`) and
  `absrbrs.partition.tips2021`.
- Validation of TIPS-2021 against HAPI's embedded tables, at and between HAPI's nodes, and a
  script measuring the interpolation figures; theory pages on partition functions and the line
  state.
- `absrbrs::engine`: `LineByLine`, `Options`, `Condition` and `State`; cross sections and their
  derivatives with respect to temperature, pressure and VMR on a wavenumber grid for many
  conditions, on (condition, tile) tasks (`absrbrs::TILE` = 2048 points) that run on the
  caller's rayon pool and give bitwise identical results for any thread count. rayon is a new
  dependency of the core and the binding.
- `absrbrs::faddeeva::kernel_value`, the value-only Voigt kernel (bitwise equal to the full
  kernel's K); Fast-tier region ranges and an even/odd Weideman polynomial.
- `PartitionFunction::temperature_range`, a provided method (default `None`) giving the
  temperatures a table covers, implemented by TIPS-2021 (also as the inherent
  `Tips2021::temperature_range`) and `TabulatedPartition`.
- `absrbrs.cross_section`, `absrbrs.LineByLine` and `absrbrs.CrossSection` (with `d()` and
  `to_xarray()`), with user partition tables and a `num_threads` option; the limits
  `absrbrs.MAX_CROSS_SECTION_VALUES` and `absrbrs.MAX_THREADS`. The GIL is released during the
  computation, and the thread pools are kept in a cache of the 4 most recently used. An
  optional `xarray` extra.
- Brute-force Arb cross sections with state derivatives in `reference/`; criterion benchmarks
  of the spec §10.1 workload; a theory page on cross sections.

### Changed

- `PartitionFunction` is implemented for `&P` and `Arc<P>` for every `P: PartitionFunction`
  (including `dyn PartitionFunction`), so `tips2021()` (a `&'static Tips2021`) can be passed
  to `LineByLine::new` as is. A downstream impl of the trait for a reference or an `Arc` of
  its own type now conflicts with these blanket impls.
