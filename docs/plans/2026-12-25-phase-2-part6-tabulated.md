# Phase 2, part 6: tabulated cross sections

Agreed with the maintainer on 2026-12-25, after a look at what sasktran2 has. CFCs and other heavy molecules have too many
lines to list: their absorption is measured at a set of temperatures and pressures and published as tables. LBLRTM reads such tables, and so
does sasktran2 (`XsecAbsorber`), with faults that this reader must not have (below).

## Sources

- **HITRAN's `.xsc` files**: a header of 100 characters (molecule, range, number of points, temperature, pressure in Torr, largest value,
  resolution, name, broadener, reference), then ten values per line in cm² per molecule. A file has one data set or several.
- **LBLRTM's tables**: an index, `FSCDXS`, and one file per data set in `xs/`, in a layout of its own (fields of ten characters).

HITRAN states no licence for the files, and LBLRTM's come under AER's terms: neither is committed, the tests use made-up ones, and users download
their own. The formats are from HITRAN's definitions page and LBLRTM's user instructions.

## What sasktran2's reader gets wrong

Measured with sasktran2 2026.11.0 on LBLRTM's tables:

1. **Bands are not told apart.** The two nearest temperatures are taken from all data sets of the gas, so with two bands at the same temperatures one
   band gets the weight of the colder table and the other that of the warmer. All 21 gases with several bands (of 43) are wrong, by factors
   or as NaN.
2. **Torr are compared with Pa**, so at 1000 Pa the table at 760 Torr is used rather than that at 7.5 Torr.
3. **Headers whose fields touch** (BrO, HCHO) are misread, and the result is zero.

## What the files need

From HITRAN's public list of the data sets of 31 gases:

1. **A series has 5 to 8 temperatures, 10 to 20 K apart, with up to 7 pressures each**, not the same ones at each temperature. The temperatures of
   one nominal temperature scatter, mostly by less than 1 K and by 2.5 K at most.
2. **Several experiments cover the same band** (CFC-11: three, with 88 data sets between 810 and 880 cm⁻¹), and one reference can have data for
   several broadeners (air, N₂, H₂, He, and none, for the pure gas). Mixing them is a choice that only the user can make.

## Interpolation

Chosen by an experiment: tables made from lines (SF₆, HNO₃, ClONO₂) at the temperatures and pressures of HITRAN's CFC-11 series, interpolated to
the levels of the US standard atmosphere, against the lines themselves.

- **To the pressure at the two nearest temperatures, then to the temperature**, rather than a triangulation of the (T, p) plane, which was worse.
- **Linear in T and in ln(p + 1 Torr).** The logarithm halves the error of a linear interpolation in p; the offset allows p = 0, which many tables
  have, and makes no difference elsewhere.
- **Beyond the first and last temperature, linear on** by at most the range that the tables span, then constant. Constant from the start is 4 to 20
  times worse. LBLRTM continues without limit.
- **Beyond the first and last pressure, constant.**

## Code

- `absrbrs::tabulated`: `CrossSectionTable`, `CrossSectionDataSet`, with the signatures of the continua, and `cross_section_vjp`.
- `io::read_hitran_xsc` and `io::read_lblrtm_xs`. If a band has data of several broadeners or references, the first is an error until the caller says
  which to use.
- Python: `absrbrs.CrossSectionTable` with `from_hitran`, `from_lblrtm` and `from_arrays`, `cross_section` and `vjp`.

## Checks

- An independent evaluation of made-up tables, finite differences, the adjoint against the Jacobian, bitwise invariance to threads, bad input.
- Files written by the tests in both layouts, with the irregularities that the real ones have.
- Opt-in local tests on the user's files, and a comparison with LBLRTM for all of its gases.
