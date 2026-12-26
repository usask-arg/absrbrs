# absrbrs

Molecular absorption cross sections, written in Rust with a Python interface. The name reads as
both "absorbers" and "absrb-rs".

Every cross section comes with its Jacobian with respect to temperature, pressure and volume
mixing ratio and, on request, with its Jacobian with respect to the spectroscopic line
parameters, or with the gradient of a scalar of the cross sections by the adjoint. The
line-shape kernels have bounded, validated accuracy, and the wings of the lines are interpolated within the same
bounds, which makes a line-by-line calculation as fast as LBLRTM's or faster. absrbrs will consolidate the absorption
code of [sasktran2](https://github.com/usask-arg/sasktran2), which will depend on it.

**Status:** pre-alpha. Phase 1c-ii (line-parameter derivatives and the adjoint, in Rust and
Python) is complete, after phase 1c-i (cross sections and their temperature, pressure and VMR
derivatives). Phase 1d is under way: a faster Fast tier, a cheaper line core, a faster, more
accurate Accurate tier and the
[comparison with HAPI and sasktran2](https://usask-arg.github.io/absrbrs/validation/comparison.html)
are complete, and so are parts 1 to 10 of phase 2: first-order line mixing with a reader for AER's line
files, the MT_CKD water-vapour continuum with a reader for AER's coefficients, collision-induced
absorption (O₂, N₂ and others) with a reader for HITRAN's files, the MT_CKD continua of CO₂, N₂ and O₂, the options that
[reproduce the lines of LBLRTM](https://usask-arg.github.io/absrbrs/theory/lblrtm.html),
[tabulated cross sections](https://usask-arg.github.io/absrbrs/theory/tabulated.html) (CFCs and other heavy
molecules) with readers for HITRAN's and LBLRTM's files, and interpolated line wings, for speed.
Release 0.1.0 is still to come. See the
[design specification](https://github.com/usask-arg/absrbrs/blob/main/docs/specs/2026-10-14-absrbrs-design.md)
and [CONTRIBUTING.md](https://github.com/usask-arg/absrbrs/blob/main/CONTRIBUTING.md).

## Licence and data

absrbrs is MIT-licensed. It comes without line data, continuum coefficients or tables of cross sections, and the terms of the data you use with it are its
source's. In particular, AER's line files (read by `LineList.from_aer`), its MT_CKD coefficients
(read by the `from_mt_ckd` of `WaterContinuum`, `CarbonDioxideContinuum` and `CollisionInducedAbsorption`) and LBLRTM's cross sections
(read by `CrossSectionTable.from_lblrtm`) are licensed for scientific and research purposes only. See
[Line and continuum data](https://usask-arg.github.io/absrbrs/line-data.html).
