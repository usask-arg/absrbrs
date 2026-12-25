# Tabulated cross sections

Heavy molecules, such as the CFCs, have too many lines to list. Their absorption is measured in the laboratory
instead, at a number of temperatures and pressures, and published as tables of the cross section. absrbrs reads
HITRAN's and LBLRTM's tables, interpolates them and gives the derivatives (`absrbrs/src/tabulated.rs`). The files do not
come with absrbrs: see {doc}`/line-data`.

## Use

```python
from pathlib import Path

import absrbrs

cfc_11 = absrbrs.CrossSectionTable.from_hitran(Path("cfc-11").glob("*.xsc"), reference=14)
where = dict(wavenumber=wavenumber, temperature=250.0, pressure=4e4, vmr=2.3e-10)
sigma = cfc_11.cross_section(derivatives=("temperature", "pressure"), **where)
gradient = cfc_11.vjp(grad, **where)
```

The result is in m² per molecule, as that of {meth}`absrbrs.LineByLine.cross_section`, and `vjp` is the adjoint, with
`temperature`, `pressure` and `vmr` as in {meth}`absrbrs.LineByLine.vjp`. The tables do not say how σ depends on the
VMR, so nothing does here; `vmr` only takes part in the shape of the result.

**The tables are the whole absorption in their range.** Some of the molecules have line lists as well (SF₆, HNO₃ and
ClONO₂, for example). Use one or the other in a band, not the sum.

From LBLRTM's tables, by the name in its index:

```python
cfc_11 = absrbrs.CrossSectionTable.from_lblrtm("cross-sections/FSCDXS", "F11")
```

## Which data to use

HITRAN has one file for each temperature and pressure, and often several experiments for one band. Their
temperatures and pressures differ, and so do their calibrations, resolutions and broadening gases. Interpolating between
two experiments would turn those differences into a dependence on the temperature or the pressure. So if a band has data
with more than one broadener or reference, `from_hitran` stops with an error that names them, and you choose:

- `broadener="air"`: for the atmosphere. `"N2"` is close to it. HITRAN leaves the broadener blank for the pure
  gas; here it is called `"self"`.
- `reference=14`: the number in the headers, which HITRAN's website lists with the publication.
- With several, such as `broadener=("self", "air")`, their data sets are used together, as one series. This is right for a
  series in air to which the same experiment adds the pure gas at a low pressure, listed at 0 torr.

To take one experiment inside its band and another, such as a survey of the whole infrared, elsewhere, read each by itself and
join the bands. Later ones replace earlier ones where they overlap:

```python
survey = absrbrs.CrossSectionTable.from_hitran(survey_files)
series = absrbrs.CrossSectionTable.from_hitran(series_files)
both = absrbrs.CrossSectionTable.from_arrays(survey.bands + series.bands)
```

## The interpolation

Each band is interpolated by itself. σ is linear

1. in ν, between the points of a table;
2. in ln(p + 1 torr), between the pressures at one temperature, for the nearest temperatures on either side of T;
3. in T, between the two results.

The pressures need not be the same at each temperature, and in HITRAN's series they are not. The offset of 1 torr
(133.3 Pa) allows data at p = 0.

Outside the data:

| | σ |
|---|---|
| Below the lowest, above the highest pressure of a temperature | constant |
| Beyond the first or the last temperature | linear on, by at most the range that the temperatures span; constant from there |
| A band with one temperature | does not depend on T |
| Outside the bands | zero |

The atmosphere is often colder than the coldest measurement, and the bands change by up to 8 % rms in 10 K. Going on
linearly is at least 3 times closer than a constant σ, and mostly 5 to 20 times: this was tried 3 to 58 K beyond pairs of temperatures
with tables made from line lists, as below, and σ did not become negative. The limit keeps an input such as 1000 K from giving nonsense. Still, look at `bands` for the
temperatures that your data have.

Measured cross sections scatter about zero where there is no absorption, and the negative ones are kept: replacing them
by zero would bias a sum over the band.

**Derivatives** with respect to T and p are exact for this σ, which has a kink at each temperature and pressure of the
data. There the derivatives are those of the interval above, except at the last temperature. ∂σ/∂p is zero below the
lowest pressure and from the highest on.

### Its error

SF₆, HNO₃ and ClONO₂ have line lists, so their tables can be computed at any temperature and pressure. This was
done for the 30 pairs of the largest of HITRAN's series for CFC-11, from 192 to 293 K and 7.5 to 760 torr. Interpolated to the
levels of the US standard atmosphere, the rms error in % of the rms of σ, for four windows of 4 to 6 cm⁻¹:

| Pressure, hPa | 1013 | 795 | 616 | 472 | 355 | 265 | 193 | 141 | 89 | 55 | 26 | 12 | 2.9 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Largest of the four | 0.4 | 1.7 | 1.0 | 0.8 | 1.2 | 0.2 | 1.0 | 0.3 | 1.1 | 3.7 | 11 | 3.6 | 35 |

The integral over the window is within 0.6 % down to 12 hPa and within 1.5 % at 2.9 hPa. In the stratosphere the lines of these
molecules are narrower than the steps between the pressures can follow, and no interpolation tried did much better. Interpolation in p
instead of ln(p + 1 torr) has 1.5 to 2 times the error in the median. Triangles in the (T, p) plane instead of steps 2 and 3
were no better.

These figures are for the interpolation alone. The error of the measurements comes on top; HITRAN's sources give it.

## How files are read

`from_hitran` and `from_lblrtm` sort the data sets in the same way, and `bands` shows the outcome:

1. Data sets that share at least half of the shorter one's range are of one band.
2. In a band, data sets less than 3 K from the next are taken as measured at one temperature, their mean, unless
   two of them have the same pressure. A series that is meant to be at 202 K has data at 202.3 and 202.4 K, or up to 2.5 K
   apart. Taken as different temperatures, the slope between them would be that of their pressures.
3. Two data sets of a band at one temperature and pressure are an error.

The files' pressures are in torr, and `bands` has them in Pa. The wavenumbers are evenly spaced between the two in the header.

LBLRTM's index gives BrO's two temperatures, whose tables cover slightly different ranges, a row each. Here they are one band.

## LBLRTM

LBLRTM uses the same tables in another way. Compared with AER's LBLRTM 12.17 at a low pressure, where it does not
broaden them, for all of its gases that it accepts (71 bands of 38 gases, in windows about the strongest feature, between the
two lowest temperatures):

- The integrals agree to 2 × 10⁻⁴ (median: 2 × 10⁻⁶) in all bands but BrO's. LBLRTM adds BrO's two rows, at 228 and at
  298 K, which doubles its absorption.
- The values agree to 0.4 % rms in the median and 4 % at most. **LBLRTM smooths the tables slightly**, over the neighbouring points,
  so it differs where a table resolves its features with few points. absrbrs gives the tables themselves.

It also does two things that absrbrs does not:

- **It broadens the tables with the pressure of the layer** above some 200 hPa, unless told not to: at 1 atm, with a Lorentzian of about
  0.08 cm⁻¹ half width. That changes the shape of CFC-11's band at 850 cm⁻¹ by 4 % rms and of CFC-12's at 920 cm⁻¹ by 18 %, and their integrals
  not at all.
- It goes on linearly beyond the temperatures without a limit.

### Tables measured at a low pressure

**Used at a higher pressure, such tables are too sharp.** Most of LBLRTM's are of this kind: one pressure per temperature, listed as 0 torr. The
broadening is physical, not a convention: a convolution with a Lorentzian turns a spectrum at a low pressure into that at a higher one, exactly if
all lines have one width and neither shift nor mix. absrbrs does not do it yet.

The size of the effect, for seven molecules with line lists (SF₆, HNO₃, ClONO₂, CF₄, COF₂, HCOOH and CH₃Br), seen at a resolution of
0.02 cm⁻¹ as the tables are: rms error in % of a table at p = 0 that is used at another pressure, at 296 and 220 K,

| Pressure, torr | 40 | 100 | 200 | 380 | 760 |
|---|---|---|---|---|---|
| As it is | 4–26 | 7–44 | 11–56 | 15–65 | 22–92 |
| Broadened by 0.08 cm⁻¹/atm | 0.1–8 | 0.2–13 | 0.2–16 | 0.3–17 | 0.4–18 |
| By the molecule's own mean width | ≤ 1.2 | ≤ 1.7 | ≤ 2.2 | ≤ 2.9 | ≤ 3.4 |

The last row is optimistic, since five of the lists give every line the same width, and none of this includes line mixing. The integral over a band does
not change, so the effect does not matter for weak absorption at a low spectral resolution. HITRAN's series in air do not need it between their pressures:
there, interpolation is closer than broadening by 0.08 cm⁻¹/atm.

## Checks

- With made-up tables: an independent evaluation of the interpolation, finite differences for the derivatives, the
  adjoint against the Jacobian, bitwise identical results for any thread count, and files with each of the irregularities that
  the real ones have.
- **LBLRTM's tables.** All of the 43 molecules in its index are read, with every data set in a band, and σ at a data set's
  temperature and pressure is the table's. The comparison with LBLRTM is above. This needs your own copy of the tables, so it is not
  part of CI (`CONTRIBUTING.md` has the test that reads them, and yours from HITRAN).
