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
  Accurate tiers.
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
  conditions, on (condition, tile) tasks (`absrbrs::TILE` = 8192 points) that run on the
  caller's rayon pool and give bitwise identical results for any thread count. rayon is a new
  dependency of the core and the binding.
- `absrbrs::faddeeva::kernel_value`, the value-only Voigt kernel (bitwise equal to the full
  kernel's K); Fast-tier region ranges and an even/odd Weideman polynomial.
- `PartitionFunction::temperature_range`, a provided method (default `None`) giving the
  temperatures a table covers, implemented by TIPS-2021 (through its existing inherent method)
  and `TabulatedPartition`.
- `absrbrs.cross_section`, `absrbrs.LineByLine` and `absrbrs.CrossSection` (with `d()` and
  `to_xarray()`), with user partition tables and a `num_threads` option; the limits
  `absrbrs.MAX_CROSS_SECTION_VALUES` and `absrbrs.MAX_THREADS`. The GIL is released during the
  computation, and the thread pools are kept in a cache of the 4 most recently used. An
  optional `xarray` extra.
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
  `absrbrs.line_combination` (giving an `absrbrs.LineParam`), `line_derivatives=` on
  `cross_section` and `LineByLine.cross_section`, `CrossSection.line_jacobian`
  (`absrbrs.LineJacobian`, with `toarray()` and `to_scipy()`), `LineByLine.vjp` and
  `absrbrs.LineGradient`; the limit `absrbrs.MAX_LINE_PARAMETER_ENTRIES` (2**24 line-field
  entries per call, which bounds the memory of the line parameters' layout); an optional
  `scipy` extra.
- Arb reference values of the line-field derivatives (`reference/data/cross_section_lines.jsonl`);
  benchmarks of the adjoint and of the line block; theory sections on the line-parameter
  derivatives and the adjoint.
- An "Examples" section in the documentation: the O₂ A-band through a standard atmosphere (σ,
  ∂σ/∂T, Fast against Accurate, a vertical optical depth) and CO₂ at 1.6 µm and 2.0 µm (σ,
  ∂σ/∂p, ∂σ/∂VMR, `to_xarray()`), executed on every build with HITRAN lines downloaded with
  HAPI at build time (never stored in the repository or the site). The documentation build
  now needs network access to hitran.org; `ABSRBRS_DOCS_HITRAN_CACHE` reuses the downloads
  across local builds. `hitran-api==1.3.0.0` is added to the `docs` extra.
- `tools/check_vectorised.py` and a CI job (Linux x86-64, for the baseline and for x86-64-v3,
  and Linux aarch64): the Fast tier's hot loops keep their packed divisions in the release build
  (`CONTRIBUTING.md`, "Keeping the hot loops vectorised").
- The comparison with HAPI and sasktran2 on HITRAN lines (`benchmarks/`, spec §8.5): cross
  sections against both codes and against an independent sum with SciPy's Faddeeva function,
  temperature and pressure derivatives against sasktran2's, and the speed of both codes
  (`benchmarks/sasktran2_speed.py`, each measurement in a fresh process with the codes
  alternating and the machine load recorded). The documentation has the results and the reasons
  for the differences, CI runs the comparison on made-up lines, and a weekly job runs it on
  HITRAN's current lines, downloaded at run time.
- First-order line mixing (phase 2, part 1). A line list can hold the coefficients Y and G of its
  lines at any set of temperatures (`absrbrs::lines::LineMixing`; `mixing_temperature`, `mixing_y`
  and `mixing_g` in `LineList.from_arrays` and as properties). They are used in the cross
  sections, the state and line-parameter derivatives and the adjoint, unless
  `Options::line_mixing` (`line_mixing=` in Python) is off. Lists without coefficients give the
  same bits as before.
- `absrbrs::io::read_aer` and `LineList.from_aer`: AER's line files (LBLRTM's line database), with
  their mixing coefficients.
- Checks of line mixing: Arb reference values (`reference/data/cross_section_mixing.jsonl`), Im w in
  the accuracy tables of both tiers, and a comparison with sasktran2 and an independent sum on
  AER's lines (`python -m absrbrs_comparison --aer DIR`).
- Pedestal subtraction (phase 2, part 2): with `Options::subtract_pedestal` (`subtract_pedestal=` in
  Python) each line contributes its profile less its value at the cutoff, in the cross sections, every
  derivative and the adjoint. Off by default; the results without it are bitwise unchanged. Arb
  reference values in `reference/data/cross_section_pedestal.jsonl`.
- The water-vapour continuum: `absrbrs::continuum::WaterContinuum` and `absrbrs.WaterContinuum` evaluate
  one in the form of MT_CKD, with its temperature, pressure and VMR derivatives, from arrays or from
  AER's coefficient file (`absrbrs::io::read_mt_ckd_water`, `WaterContinuum.from_mt_ckd`). absrbrs does not
  include the file, which AER licenses for research use only.
- Collision-induced absorption (phase 2, part 3): `absrbrs::continuum::CollisionInducedAbsorption` and
  `absrbrs.CollisionInducedAbsorption` evaluate the absorption by a pair of molecules, such as O₂–O₂, O₂–N₂ or
  N₂–N₂, with its derivatives with respect to temperature, pressure and the partner's VMR, from arrays
  or from HITRAN's `.cia` files (`absrbrs::io::read_hitran_cia`, `CollisionInducedAbsorption.from_hitran`).
- The continuum of CO₂ (phase 2, part 4): `absrbrs::continuum::CarbonDioxideContinuum` and
  `absrbrs.CarbonDioxideContinuum` evaluate one in the form of MT_CKD, with its derivatives, from arrays or, in
  Python, from the file `mt-ckd.nc` of GFDL's pyLBL, which has AER's coefficients
  (`CarbonDioxideContinuum.from_mt_ckd`; it needs netCDF4, the new extra `netcdf`). absrbrs does not include
  them; AER's terms allow research use only.
- Tapered lines: with `Options::taper` (`taper=` in Python) each line's profile, mixing included, is multiplied by
  (1 − u²)², u = (ν − ν₀′)/W, in the cross sections, every derivative and the adjoint, as MT_CKD's continuum of
  CO₂ needs. Off by default; the results without it are bitwise unchanged. Arb reference values in
  `reference/data/cross_section_taper.jsonl`.
- The lines of LBLRTM (phase 2, part 5), as options, off by default; the results without them are bitwise unchanged. The
  documentation says which to use for each molecule and how close the results are (a median of 1 to 20 × 10⁻⁴ at 1 atm):
  - `Options::van_vleck_huber` (`van_vleck_huber=` in Python): the Van Vleck–Huber shape, each line times R(ν)/R(ν₀) with the
    radiation term R, and its mirror image at −ν₀.
  - `Options::self_in_air` (`self_in_air=`): the widths and shifts of O₂ and N₂ in air count the collisions of the absorber with itself
    once, not twice.
  - `subtract_pedestal` for lines with mixing, which was an error: the part of a line that comes from its mixing is multiplied by 1 − u²,
    u = (ν − ν₀′)/W.

  All of them are in the cross sections, every derivative and the adjoint. Arb reference values in
  `reference/data/cross_section_van_vleck_huber.jsonl`.
- Tabulated cross sections, for molecules with too many lines to list, such as the CFCs (phase 2, part 6):
  `absrbrs::tabulated::CrossSectionTable` with the T, p and VMR derivatives and the adjoint,
  `absrbrs::io::read_hitran_xsc` for HITRAN's `.xsc` files and `absrbrs::io::read_lblrtm_xs` for LBLRTM's tables, and
  `absrbrs.CrossSectionTable` with `from_hitran`, `from_lblrtm`, `from_arrays`, `cross_section` and `vjp`, which gives an
  `absrbrs.StateGradient`. Bands are kept apart, and different experiments are not mixed unasked. absrbrs contains no tables.
- Pressure broadening of the tabulated cross sections above the highest pressure that was measured at a temperature (phase 2, part 7), in the values, the
  derivatives and the adjoint: by γ_air = 0.08 cm⁻¹/atm at 296 K with n_air = 0.75, unless `CrossSectionTable::with_broadening`
  (`CrossSectionTable.with_broadening` in Python) gives other values, or 0 for none.
- The absorption by N₂ and O₂ of MT_CKD, which LBLRTM uses (phase 2, part 8): `CollisionInducedAbsorption.from_mt_ckd` in Python, for
  N₂ and O₂ with N₂, O₂, H₂O or dry air, from the file of `CarbonDioxideContinuum.from_mt_ckd` and on the same terms. It agrees
  with LBLRTM to a median of 2 × 10⁻⁴ or better. In Rust, `CollisionInducedAbsorption::with_pair` names the pair of given data.
- `Options::interpolate_wings` (`interpolate_wings=` in Python), on by default: see "Changed".
- `absrbrs::Error::Format`, for a data file that is not in the expected format (`ParseError` in Python, with
  `line_number` `None`).

### Changed

- A build for the baseline of x86-64, such as `pip install .` or a program with the crate, uses AVX2 and FMA where the CPU has them, and is then 1.5 times as fast as before for values and 1.7 times
  with the state derivatives (one thread, an Intel i9-7920X). Its last bits are then those of a build for x86-64-v3, and depend on the CPU. Builds for x86-64-v3 and for other
  architectures are bitwise unchanged. (Phase 2, part 11.)
- `absrbrs::Condition` is `#[non_exhaustive]`, so that fields can be added: use `Condition::new` in place of a struct literal.
- Interpolated wings (phase 2, part 10). Away from its centre, a line is evaluated at a few nodes of cells of the grid whose size grows with the
  distance, and lines that are close together share a series, instead of every line at every grid point within the cutoff. Values, state derivatives and the
  adjoint, on both tiers and with every option, within the same bounds. On one thread, 50 cm⁻¹ through a whole atmosphere on
  LBLRTM's grids are 23 to 54 times as fast as before, and LBLRTM takes 1.1 to 3.3 times as long as absrbrs.
  The engine benchmarks' values run 5.5 (O₂) and 16 times (CO₂) as fast as before, their state Jacobians 6 and 16 times, and their adjoints 11 and 24
  times (one thread, x86-64-v3, an Intel i9-7920X). The results are still bitwise the same for any
  number of threads, but a value now depends on the rest of the grid, within the bounds. `interpolate_wings=False` evaluates every line at every point,
  as before; short and coarse grids still do so by themselves. Derivatives with respect to line parameters are computed as before.
- The Fast tier has two new forms near the centre of a line, fitted by `tools/fast_forms.py`, in place of Weideman's approximation with 24 terms and the Taylor
  patches. Their loops vectorise. Its worst derivative error rises from 4.9 × 10⁻⁷ to 1.7 × 10⁻⁶ (bound: 10⁻⁵); that of the values stays at 4.9 × 10⁻⁷. The Accurate tier's kernel, and its direct
  sum, are bitwise unchanged. `tools/fast_taylor.py` is now `tools/taylor_patches.py`, for the Accurate tier only.
- The broadening of the tabulated cross sections is 5 to 9 times as fast (HFC-134a), and an object keeps the transforms of its tables for the next calls. The
  values change in the last bits.
- A faster Fast tier (phase 1d, part 1): the continued fraction of depths 0 to 5 in rational
  form, with coefficients generated by `tools/fast_rational.py`; depth 4 extended down to
  |z| = 6.5 and a depth-5 band for 5.75 ≤ |z| < 6.5 (formerly Weideman's); the |z| bands
  tested as x·x + y·y, without `hypot`; the line's constants folded into the forms in every
  profile loop (values, state Jacobian, line block, adjoint); x as one multiply-add; and fused
  multiply-adds where the platform has them, so the Fast tier's last bits now differ between
  platforms (aarch64 and x86-64 with `fma`, against other targets). Results stay bitwise
  deterministic for any thread count and tiling on each platform, and within the Fast tier's
  bounds everywhere; the Accurate tier is bitwise unchanged. Single-threaded on aarch64 (an
  Apple M4 Pro), the engine benchmarks' values run 2.3× (O₂) and 4.8× (CO₂) faster, their
  state Jacobians 2.5× and 4.0×, their adjoints 2.4× and 3.3×; other platforms are not
  measured yet.
- A faster Fast-tier core (phase 1d, part 2): complex Taylor polynomials of order 9 about
  x = k/8 replace the order-3 series near the real axis (generated by `tools/fast_taylor.py`;
  no `exp` or Dawson per point, and w′ is now the derivative of the same polynomial, so the
  derivatives are analytic there too); the Gauss continued fraction serves only y < 10⁻⁶
  within the near-axis strip, the |z| bands the rest; depths 3 to 5 merge into one depth-5
  band (5.75 ≤ |z| < 15); leaner derivative chains (the pressure and VMR rows two
  multiply-adds a point); region ranges found by galloping from the analytic edges; a direct
  path for a line with one parameter target; and the tile size chosen per call (about 16 tasks
  per thread, 1024 to `TILE` = 8192 points), so small single-condition grids run in parallel.
  `absrbrs::TILE` is now the largest tile. The Fast tier's worst derivative error against Arb
  falls from 1.8 × 10⁻⁶ to 4.9 × 10⁻⁷; values are within the same bounds as before; the Accurate
  tier is bitwise unchanged. On x86-64 (an Intel i9-7920X), the engine benchmarks' values and
  state Jacobians take 4 to 33 % less time than after part 1, single-condition grids of 10⁴ to
  2 × 10⁴ points run 2.3 to 3.2× faster on 8 threads, and a build with `+fma` is about twice as
  fast as the baseline x86-64 target.
- The adjoint, and line parameters together with state derivatives or with other parameters on
  the same line, now run vectorised throughout. On the same machine the adjoint takes 27 to
  34 % less time than after part 1 (48 to 55 % with `+fma`), and those calls 48 to 57 % less than
  before (63 to 70 % with `+fma`). The results are bitwise unchanged.
- A new Accurate tier (phase 1d, part 3): the Fast tier's composite with more terms (Taylor
  patches of order 18, continued fractions of depth 2 to 9, Weideman's approximation with 40
  terms) replaces the port of the Faddeeva Package and the derivative by w′ = −2zw + 2i/√π. Its
  worst errors against Arb fall from 9.6 × 10⁻¹⁴ to 8.5 × 10⁻¹⁵ for values and from 8.8 × 10⁻¹³ to
  8.6 × 10⁻¹⁵ for derivatives, and its bounds are now 2 × 10⁻¹⁴ for both. Its loops vectorise like the
  Fast tier's: it costs 1.2 to 1.6 times the Fast tier instead of 17 to 33 times for values and 39
  to 108 times with three state derivatives (single-threaded, O₂ and CO₂, on an Intel i9-7920X).
  Its last bits now differ between platforms, as the Fast tier's do. The Fast tier's results are
  bitwise unchanged.
- The Python package needs Python 3.12 or later (it was 3.11): numpy 2.5 does, and one minimum
  keeps a single numpy in the locked environments. The wheels are abi3 for 3.12.
- The x86-64 wheels are compiled for x86-64-v3 (AVX2 and FMA; Intel processors from about 2013,
  AMD from about 2015), about twice as fast as the baseline x86-64 target. On an older processor
  `import absrbrs` raises an `ImportError` that says how to build from source. Source builds
  still target the baseline (but see the first entry above).
- `PartitionFunction` is implemented for `&P` and `Arc<P>` for every `P: PartitionFunction`
  (including `dyn PartitionFunction`), so `tips2021()` (a `&'static Tips2021`) can be passed
  to `LineByLine::new` as is. A downstream impl of the trait for a reference or an `Arc` of
  its own type now conflicts with these blanket impls.
- `absrbrs.CrossSection.derivatives` lists the line parameters after the state directions, and
  `absrbrs.MAX_CROSS_SECTION_VALUES` counts the stored values of the line block.
