# The carbon dioxide continuum

The lines of CO₂, as the water-vapour lines ({doc}`continuum`), leave part of the absorption out: that far
from their centres, where the profiles used for them do not hold. In MT_CKD's CO₂ continuum it is
largest between and beyond the strong bands: up to 60 % of the total in the wings of the 15 µm band
at the surface, nearly all of it higher up, and all of it beyond the head of the 4.3 µm band.
absrbrs evaluates that continuum with its derivatives (`absrbrs/src/continuum/carbon_dioxide.rs`). The coefficients
are AER's and do not come with absrbrs: see "The coefficients" below and {doc}`/line-data` for **the terms,
which allow research use only**.

## Use

The continuum is defined for lines that are treated in a certain way, and **all three parts of it matter**:

1. the lines are *tapered* (`taper=True`), which takes each smoothly to zero 25 cm⁻¹ from its centre
   ({doc}`cross-sections`, "Tapered lines"). This is not the pedestal subtraction that goes with the
   water-vapour continuum;
2. they have first-order line mixing. AER's line file has its coefficients, and absrbrs uses them by default.
   HITRAN's `.par` files have none;
3. the cutoff is 25 cm⁻¹, the default.

```python
import absrbrs

where = dict(
    wavenumber=wavenumber,
    temperature=250.0,
    pressure=4e4,
    vmr=4.2e-4,
    derivatives=["temperature", "pressure"],
)
co2 = absrbrs.LineList.from_aer("line_files_By_Molecule/02_CO2/02_CO2")
lines = absrbrs.cross_section(co2, taper=True, van_vleck_huber=True, **where)
continuum = absrbrs.CarbonDioxideContinuum.from_mt_ckd("mt-ckd.nc").cross_section(**where)

sigma = lines.values + continuum.values
d_temperature = lines.d("temperature") + continuum.d("temperature")
```

(`van_vleck_huber=True` completes LBLRTM's treatment of the lines, {doc}`lblrtm`. It changes little for CO₂, whose bands are above
500 cm⁻¹, and the tables below are without it.)

Both are in m² per molecule of CO₂. Just beyond the head of the 4.3 µm band, up to about 2408 cm⁻¹, the tapered,
mixed lines alone give a small negative sum; with the continuum the total is positive.

**What it costs to leave one part out.** Differences from the total above, in percent of it (median / 95 % of
the points / largest), with AER's lines (v3.8.1), a VMR of 4 × 10⁻⁴ and a grid of 0.01 cm⁻¹:

| Range, cm⁻¹ | T, p | Lines not tapered | No line mixing | No continuum |
|---|---|---|---|---|
| 550–800 | 296 K, 1 atm | 0.6 / 4 / 200 | 2.5 / 24 / 260 | 2.2 / 9 / 23 |
| | 220 K, 200 hPa | 0.8 / 5 / 130 | 2.1 / 19 / 140 | 4.9 / 51 / 73 |
| 2200–2380 | 296 K, 1 atm | 0.6 / 2 / 6 | 1.2 / 4 / 11 | 1.3 / 19 / 61 |
| | 220 K, 200 hPa | 0.7 / 4 / 10 | 1.3 / 7 / 28 | 1.7 / 71 / 97 |
| 2380–2500 | 296 K, 1 atm | 0.04 / 350 / 520 | 0.07 / 99 / 180 | 96 / 140 / 190 |
| | 220 K, 200 hPa | 0.01 / 330 / 480 | 0.03 / 85 / 160 | 99 / 140 / 180 |
| 4800–5150 | 296 K, 1 atm | 0.8 / 5 / 35 | 0.4 / 5 / 280 | 1.6 / 8 / 32 |
| | 220 K, 200 hPa | 0.8 / 6 / 46 | 0.3 / 6 / 200 | 1.8 / 12 / 53 |
| 6150–6400 | 296 K, 1 atm | 1.0 / 9 / 30 | 0.06 / 2 / 15 | 1.7 / 11 / 34 |
| | 220 K, 200 hPa | 1.0 / 11 / 32 | 0.05 / 1 / 21 | 2.2 / 20 / 59 |

(More than 100 % without the continuum is where the lines' sum is negative.) The large errors are where the
absorption is weak, next to a band, and matter for long paths and for the emission of the lower atmosphere.
`CarbonDioxideContinuum` cannot see how the lines were computed, so absrbrs does not warn about it.

## The formula

The coefficient C is given at nodes 2 cm⁻¹ apart, in cm²/(molecule cm⁻¹), at the temperature T_ref (296 K)
and the pressure p_ref (1013 hPa), with the exponent n of its temperature dependence. With t = T_ref/T,

σ(ν) = R(ν, T) · C(ν) t^n(ν) · t p/p_ref,  R(ν, T) = ν tanh(c₂ν/2T).

t p/p_ref is the density of the air relative to that at T_ref and p_ref, and R is the radiation term, as for
water vapour. σ does not depend on the VMR of CO₂: the model has one coefficient, for CO₂ in air, and none for
collisions of CO₂ with itself. So it is not one for atmospheres that are mostly CO₂. Between the nodes σ is
interpolated with the same cubic as the water-vapour continuum ({doc}`continuum`, "Between the nodes"), and
beyond the first and last (10 000 cm⁻¹) it is zero. The derivatives with respect to T and p are those of the
σ returned; that with respect to the VMR is zero.

## The coefficients

AER publishes the coefficients of water vapour as a data file, but those of CO₂ only within the source code of
its models. They have been the same since MT_CKD 2.5 (January 2010). GFDL's
[pyLBL](https://github.com/GRIPS-code/pyLBL) has them in a netCDF file, `pyLBL/mt_ckd/mt-ckd.nc`, which
`CarbonDioxideContinuum.from_mt_ckd` reads (it needs netCDF4: `pip install 'absrbrs[netcdf]'`). MT_CKD's N₂ and O₂
are in the same file ({doc}`collision-induced`).

The file has three variables for CO₂: `bfco2`, the coefficient in 10⁻²⁰ cm²/(molecule cm⁻¹); `x_factor_co2`, a factor for
2000 to 2998 cm⁻¹; and `tdep_bandhead`, an exponent for 2386 to 2434 cm⁻¹. It does not say how they combine. That
was found from LBLRTM's results, without reading its source code:

C(ν) t^n(ν) = 10⁻²⁰ · `bfco2` · `x_factor_co2` · (T/246 K)^`tdep_bandhead`,

with the factor 1 and the exponent 0 outside their ranges. `from_mt_ckd` converts this to the form above (n is minus
the file's exponent). Everywhere else the coefficient does not depend on the temperature.
`CarbonDioxideContinuum.from_arrays` takes any other coefficients.

## Checks

**Against LBLRTM.** AER's line-by-line model LBLRTM 12.17, with MT_CKD 4.3, computed the optical depth of a
homogeneous layer with the same lines, from line file v3.8.1, and a VMR of 4 × 10⁻⁴.

- The continuum alone agrees at its nodes to a few 10⁻⁶ between 200 and 260 K, and to 7 × 10⁻⁵ at 330 K. Between
  the nodes the differences are up to 2.6 × 10⁻³ in a few places (5 × 10⁻⁴ of the nearest peak): LBLRTM
  interpolates twice, first to 1 cm⁻¹.
- A single tapered line agrees to about 10⁻⁶ at 100 hPa, away from the parts of the profile that LBLRTM
  interpolates itself.
- The total, lines and continuum, with the Accurate tier:

  | Range, cm⁻¹ | T, p | Median | 95 % | Largest | Largest, of the band's peak |
  |---|---|---|---|---|---|
  | 520–880 | 296 K, 1 atm | 3.6 × 10⁻⁴ | 2.5 × 10⁻³ | 8.2 × 10⁻² | 3.9 × 10⁻⁴ |
  | | 220 K, 200 hPa | 6.0 × 10⁻⁴ | 2.9 × 10⁻³ | 5.5 × 10⁻² | 1.7 × 10⁻³ |
  | | 200 K, 20 hPa | 1.8 × 10⁻³ | 1.4 × 10⁻² | 1.7 × 10⁻¹ | 3.0 × 10⁻³ |
  | 2200–2500 | 296 K, 1 atm | 1.6 × 10⁻⁴ | 1.6 × 10⁻³ | 6.0 × 10⁻³ | 5.7 × 10⁻⁴ |
  | | 220 K, 200 hPa | 1.0 × 10⁻³ | 9.6 × 10⁻³ | 2.1 × 10⁻² | 7.0 × 10⁻³ |
  | | 200 K, 20 hPa | 3.9 × 10⁻³ | 8.7 × 10⁻² | 3.6 × 10⁻¹ | 7.8 × 10⁻³ |
  | 4800–5150 | 296 K, 1 atm | 2.9 × 10⁻⁴ | 1.2 × 10⁻³ | 9.8 × 10⁻³ | 6.9 × 10⁻⁴ |
  | | 220 K, 200 hPa | 3.3 × 10⁻³ | 1.6 × 10⁻² | 1.2 × 10⁻¹ | 1.2 × 10⁻² |
  | 6150–6400 | 296 K, 1 atm | 2.9 × 10⁻⁴ | 1.2 × 10⁻³ | 6.1 × 10⁻³ | 7.0 × 10⁻⁴ |
  | | 220 K, 200 hPa | 3.5 × 10⁻³ | 1.7 × 10⁻² | 4.1 × 10⁻² | 1.4 × 10⁻² |

  With `van_vleck_huber=True` the median is 2.8 × 10⁻⁴ and the 95 % figure 1.8 × 10⁻³ from 520 to 880 cm⁻¹ at 1 atm, and the rest changes
  by less.

  Where they differ most, two things in LBLRTM explain it. Its Voigt profile is itself interpolated, which shows
  where strongly mixed lines nearly cancel (the largest difference at 1 atm is in the Q branch at 597.6 cm⁻¹).
  And **at low pressure it reduces the line mixing**: for an isolated line, its mixing term is that of
  the first-order formula within 0.2 % at 1 atm, about 1 % smaller at 200 hPa, 40 % at 20 hPa and 80 % at
  5 hPa. absrbrs uses the formula, with the exact Im w, at every pressure. Scaling the term by 0.6
  removes the difference at 20 hPa beyond the 4.3 µm band head (22 % to 0.1 %). The absorption there is 10⁻⁸ of the band's peak.

**With made-up coefficients** (in CI): the formula at the nodes, the agreement with the water-vapour
continuum's self part, which has the same form, finite differences, the reader, and bitwise identical
results for any thread count. The taper has its own checks ({doc}`cross-sections`, "Checks").

## What it does not cover

- **HITRAN's lines.** Without line mixing the total is wrong by the amounts in the first table ("No line mixing").
- **Other line-mixing models.** The continuum was derived for the coefficients in AER's file (from Niro et al., 2005,
  and later Lamouroux et al.; see {doc}`/references`). It is not the difference between measurements and any other treatment of the lines.
- **Sub-Lorentzian wings by a χ factor.** Models without line mixing often multiply the lines' wings by one. LBLRTM did
  until its version 11.1 (2007), and has not since: line mixing takes its place. absrbrs has none.
- **CO₂–CO₂ collision-induced absorption**, which matters where CO₂ is the main gas. HITRAN tabulates some bands
  ({doc}`collision-induced`).
