# Phase 2, part 4: the CO₂ continuum and tapered lines

Agreed with the maintainer on 2026-12-24, after collision-induced absorption (part 3) and before release 0.1.0.

## What MT_CKD's CO₂ continuum needs

Its lines must be computed as LBLRTM does. What LBLRTM does was measured by running version 12.17 (MT_CKD 4.3) on
made-up lines, one homogeneous layer at a time, since AER's source stays unread (`THIRD_PARTY.md`):

1. **CO₂'s lines are tapered**, not cut off with their pedestals subtracted as those of H₂O, O₂, CH₄ and O₃: the whole
   profile, mixing included, is multiplied by (1 − u²)², u = (ν − ν₀′)/25 cm⁻¹, about the shifted centre.
2. **No χ factor** (AER's release notes: 1 since LBLRTM 11.1, since the line mixing takes over its part).
3. **Line mixing is required** (release notes), from AER's line file, which `LineList.from_aer` reads.

## The continuum

σ = R(ν, T) · C(ν) t^n · t p/p_ref at nodes 2 cm⁻¹ apart, cubic between them: water's self part with the density of
the whole air for that of H₂O. The coefficients are in pyLBL's `mt-ckd.nc`; AER has no data file. How its three
variables combine, the reference temperature of the exponent (246 K) and the reference pressure (1013 hPa) come from fits
to LBLRTM's results.

## Code

- `Options::taper`, `taper=` in Python: in the values, the state and line-parameter derivatives and the adjoint; an error
  together with `subtract_pedestal`.
- `absrbrs::continuum::CarbonDioxideContinuum`, sharing the nodes' checks and the interpolation with `WaterContinuum`
  (`continuum/nodes.rs`).
- Python `absrbrs.CarbonDioxideContinuum` with `from_arrays` and `from_mt_ckd`; netCDF4 is an optional dependency (extra
  `netcdf`), since the file is HDF5.

## Checks

- Arb reference values for the taper with mixing, in every direction and for two lines' fields.
- The taper as a product, bitwise invariance to paths, tiles and threads, dot products of the adjoint.
- The continuum against its formula, against the water-vapour continuum, and the reader on made-up files.
- Lines plus continuum against LBLRTM, for CO₂ and, for the first time, H₂O. Not in CI: only the differences are published.
