# absrbrs

Molecular absorption cross sections with first-class linearization, written in Rust with a
Python interface.

```{note}
absrbrs is in early development: cross sections with their temperature, pressure and VMR
derivatives (phase 1c-i) and their line-parameter derivatives and adjoint (phase 1c-ii, with
`line_derivatives=` and `LineByLine.vjp`) are complete, and phase 1d is under way: a faster
Fast tier, a faster, more accurate Accurate tier and the comparison with HAPI and sasktran2
({doc}`validation/comparison`) are done, and so is first-order line mixing with AER's line files
(phase 2, part 1), the water-vapour continuum (part 2), collision-induced absorption (part 3),
the CO₂ continuum (part 4), the options that reproduce LBLRTM's lines (part 5, {doc}`theory/lblrtm`),
tabulated cross sections (parts 6 and 7), MT_CKD's N₂ and O₂ (part 8), the comparison of a whole atmosphere with
LBLRTM (part 9) and interpolated line wings (part 10).
It is not published on PyPI
or crates.io; see {doc}`installation` to build it.
```

absrbrs computes line-by-line absorption cross sections from spectroscopic line lists, with
first-order line mixing where a list has its coefficients, the MT_CKD continua of water vapour and
CO₂ from AER's coefficients, collision-induced absorption (O₂, N₂ and others) from HITRAN's tables or MT_CKD, and the
cross sections of heavy molecules such as the CFCs from HITRAN's and LBLRTM's.
Every cross section comes with its Jacobian: with respect to temperature, pressure and volume
mixing ratio and, on request, with respect to the line parameters, or with the gradient of a
scalar of the cross sections by the adjoint. The line-shape kernels have bounded accuracy,
validated against arbitrary-precision references, and the wings of the lines are interpolated within the same bounds
({doc}`theory/cross-sections`), so a whole atmosphere takes less time than with LBLRTM ({doc}`validation/comparison`).

```{toctree}
:maxdepth: 1
:caption: User guide

installation
line-data
conventions
```

```{toctree}
:maxdepth: 1
:caption: Examples

examples/o2-a-band
examples/co2-near-ir
```

```{toctree}
:maxdepth: 1
:caption: Theory

theory/faddeeva
theory/partition-functions
theory/line-state
theory/cross-sections
theory/continuum
theory/carbon-dioxide
theory/collision-induced
theory/tabulated
theory/lblrtm
```

```{toctree}
:maxdepth: 1
:caption: Validation

validation/faddeeva-accuracy
validation/comparison
validation/faddeeva-prototype
```

```{toctree}
:maxdepth: 1
:caption: Reference

api
references
```
