# Tabulated cross sections

Heavy molecules, such as the CFCs, have too many lines to list. Their absorption is measured in the laboratory
instead, at a number of temperatures and pressures, and published as tables of the cross section. absrbrs reads
HITRAN's and LBLRTM's tables, interpolates them and gives the derivatives (`absrbrs/src/tabulated/`). The files do not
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
| Above the highest pressure of a temperature | the table at that pressure, broadened (below) |
| Below the lowest pressure of a temperature | constant |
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
lowest pressure, and that of the broadening from the highest on.

### Above the highest pressure

Many tables were measured at one low pressure for each temperature. Most of LBLRTM's are listed as 0 torr. **As they are, they are too sharp for
a higher pressure**, so absrbrs broadens them: from the highest pressure p′ that a temperature has to p, by a convolution with a Lorentzian of the half
width

w = γ_air (296 K/T)^n_air (p − p′).

This turns the spectrum at p′ into that at p, exactly if all lines have the width γ_air per atmosphere and neither shift nor mix. σ is continuous at p′. The integral over a
table stays, to about 10⁻³: the table is continued beyond its ends by its mirror image, since nothing is known there and zeros would take absorption out of it.
The convolution is a product of Fourier transforms. An object keeps the transforms of its tables, so the first call that needs one takes longer than the next.

**The width is a guess unless you give it.** By default γ_air = 0.08 cm⁻¹/atm (half width at half maximum, at 296 K) and n_air = 0.75, about those of many
heavy molecules. If you know the mean width of the molecule's lines, use that; 0 turns the broadening off, and σ is then constant above p′:

```python
sf6 = sf6.with_broadening(gamma_air=0.05, n_air=0.65)
sharp = sf6.with_broadening(0)
```

This shows what it is worth. Seven molecules have line lists: SF₆, HNO₃, ClONO₂, CF₄, COF₂, HCOOH and CH₃Br. Their tables at p = 0, seen at a resolution of
0.02 cm⁻¹ as measured ones are, were used at a higher pressure, and compared with the lines there. The rms error in % of the rms of σ over a band, at 296 and 220 K:

| Pressure, torr | 100 | 300 | 760 |
|---|---|---|---|
| Not broadened | 7–60 | 14–88 | 22–100 |
| By default | 0.2–8 | 0.3–11 | 0.5–12 |
| With the molecule's own mean γ_air and n_air | ≤ 2.0 | ≤ 2.7 | ≤ 3.5 |

The last row is optimistic, since five of the lists give every line the same width, and none of this includes line mixing. The mean widths of the seven are 0.05 (SF₆) to 0.14
(ClONO₂). γ_air = 0.1 would fit them slightly better than 0.08 (4.0 % in the mean of a similar test, against 5.2 %), but seven molecules do not settle that.

**A series is not broadened between its pressures.** There, the interpolation is closer than broadening the lower table by 0.08 cm⁻¹/atm. The pressures of
most of HITRAN's series in air follow the atmosphere: at 190 K they end at 75 to 210 torr, at 230 K at 340 to 400 torr, and only near room temperature at
760 torr. So they are broadened where the air is at a higher pressure than is usual for its temperature; `bands` shows what yours have.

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

Beyond the temperatures it goes on linearly without a limit.

**At higher pressures it broadens the tables, too**, unless told not to (`IXSBIN`): with a half width of about 0.08 cm⁻¹/atm, which grows somewhat faster towards
low temperatures than absrbrs's. The rms difference between the two in %, for LBLRTM's tables at 0 torr of CFC-11 (838–852 cm⁻¹), CFC-12 (913–932 cm⁻¹) and CCl₄
(791–801 cm⁻¹), at 203 to 273 K:

| Pressure, hPa | 200 | 500 | 1013 |
|---|---|---|---|
| absrbrs, broadening off | 0.1–1.4 | 2.0–21 | 3.0–29 |
| absrbrs | 0.4–11 | 0.5–1.9 | 0.8–2.6 |

At 200 hPa LBLRTM mostly leaves the tables as they are and absrbrs broadens them, which changes CFC-12's by up to 11 %.

## Checks

- With made-up tables: an independent evaluation of the interpolation and of the convolution, finite differences for the derivatives, the
  adjoint against the Jacobian, bitwise identical results for any thread count, and files with each of the irregularities that
  the real ones have.
- Tables of made-up lines that all have one width, broadened to a higher pressure: they are the lines at that pressure.
- **LBLRTM's tables.** All of the 43 molecules in its index are read, with every data set in a band, and σ at a data set's
  temperature and pressure is the table's. The comparison with LBLRTM is above. This needs your own copy of the tables, so it is not
  part of CI (`CONTRIBUTING.md` has the test that reads them, and yours from HITRAN).
