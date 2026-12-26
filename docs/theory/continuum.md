# The water-vapour continuum

The lines of H₂O, each cut off 25 cm⁻¹ from its centre, do not give all of its absorption. The rest
varies slowly with wavenumber and dominates in the windows between the bands. A continuum model
supplies it as smooth coefficients, fitted to measurements for a stated treatment of the lines.
absrbrs evaluates the one in general use, MT_CKD (see {doc}`/references`, Mlawer et al.), with its
derivatives (`absrbrs/src/continuum/water.rs`). The coefficients are AER's and do not come with absrbrs:
see {doc}`/line-data` for where to get them and **the terms, which allow research use only**.

## Use

MT_CKD is defined for a line cutoff of 25 cm⁻¹, and contains the lines' pedestals: each line's value at
its cutoff, over its whole window. The lines must then leave the pedestals out:

```python
import absrbrs

where = dict(
    wavenumber=wavenumber,
    temperature=280.0,
    pressure=9e4,
    vmr=0.01,
    derivatives=["temperature", "vmr"],
)
lines = absrbrs.cross_section(
    h2o, subtract_pedestal=True, van_vleck_huber=True, cutoff=25.0, **where
)
continuum = absrbrs.WaterContinuum.from_mt_ckd("absco-ref_wv-mt-ckd.nc").cross_section(**where)

sigma = lines.values + continuum.values
d_temperature = lines.d("temperature") + continuum.d("temperature")
```

Both are in m² per molecule of H₂O. The gradient of a scalar L of σ adds in the same way: that of the
lines comes from `LineByLine.vjp`, and the continuum's state derivatives, times ∂L/∂σ and summed over the
grid, are its share.

`van_vleck_huber=True` gives the lines the shape that they had when AER fitted the continuum ({doc}`cross-sections`, "The Van
Vleck–Huber shape"). It matters below about 600 cm⁻¹ (see "Checks").

**What it costs to forget the subtraction.** With AER's H₂O lines (v3.8.1) and MT_CKD 4.3, at 296 K and
1 atm, leaving the pedestals in counts too much, as a share of the total σ (on a grid of 0.01 cm⁻¹):

| Range, cm⁻¹ | VMR | Median | Largest |
|---|---|---|---|
| 300–600 | 0.02 | 1.3 % | 8.2 % |
| 300–600 | 0.001 | 1.8 % | 13 % |
| 800–1200 | 0.02 | 0.1 % | 2.8 % |
| 800–1200 | 0.001 | 0.5 % | 8.5 % |
| 2400–2800 | 0.02 | 0.2 % | 2.8 % |
| 2400–2800 | 0.001 | 0.4 % | 6.5 % |

## The formula

The coefficients are given at nodes 10 cm⁻¹ apart: the self coefficient C_s and the foreign one C_f,
in cm²/(molecule cm⁻¹), at the temperature T_ref (296 K) and the pressure p_ref (1013 hPa), and the
exponent n of the self coefficient's temperature dependence. With t = T_ref/T,

σ(ν) = R(ν, T) · [C_s(ν) t^n(ν) · VMR + C_f(ν) · (1 − VMR)] · t p/p_ref,

R(ν, T) = ν tanh(c₂ν/2T).

The self part is proportional to the density of H₂O and the foreign part to that of the rest of the
air: t p/p_ref is the total density relative to that at T_ref and p_ref. The foreign coefficient does not
depend on the temperature. R is the radiation term, which the coefficients leave out. The formula
is that of AER's user guide.

**Between the nodes** σ, with R in it, is interpolated by a cubic: through the values at the two nodes
around ν, with the slope at each of them that of the chord between its neighbours (Catmull and Rom's,
or Keys' cubic convolution with a = −1/2). The user guide does not say which quantity is
interpolated, or how; AER's sample output does. The order matters: interpolating the coefficients and
multiplying by R(ν) afterwards differs by up to 2.2 × 10⁻⁴ in the range of the sample. Beyond
the first and the last node σ is zero, as it is without a continuum.

**Derivatives** with respect to T, p and VMR are those of the formula at the nodes, interpolated with
the same weights, so they are the exact derivatives of the σ returned. There are none with respect to the
coefficients.

**The foreign continuum of the infrared window.** Since version 4.2 AER's file has a second set of foreign
coefficients, `for_closure_absco_ref`, that differs from 610 to 1380 cm⁻¹. It brings calculations
into agreement with surface radiance measurements, presumably because it includes the effect of aerosols
(the file's words). `foreign="closure"` selects it. The default is the model's own.

## Checks

- **AER's sample output** (300 K, 1013 hPa, H₂O fraction 0.0099, 497 to 603 cm⁻¹): the self and the foreign
  part both agree to 5.2 × 10⁻⁷ for versions 4.1 to 4.3. That is the difference between c₂ = 1.4387752 cm K, which
  AER's code uses, and the exact SI value here; with AER's value the agreement is at rounding error. The check
  needs your own copy of AER's files, so it is not part of CI (`CONTRIBUTING.md`).
- **LBLRTM's total.** Lines without their pedestals and in the Van Vleck–Huber shape plus the continuum, against AER's
  LBLRTM 12.17 with MT_CKD 4.3 and the same lines (v3.8.1), for a VMR of 0.01, as relative differences of σ. The last column is the
  median without `van_vleck_huber`:

  | Range, cm⁻¹ | T, p | Median | 95 % | Largest | Largest, of the peak | Median without |
  |---|---|---|---|---|---|---|
  | 10–200 | 296 K, 1 atm | 3.4 × 10⁻⁴ | 1.5 × 10⁻³ | 1.1 × 10⁻² | 5.3 × 10⁻⁴ | 7.4 × 10⁻³ |
  | | 250 K, 400 hPa | 6.5 × 10⁻⁴ | 5.2 × 10⁻³ | 4.8 × 10⁻² | 5.1 × 10⁻³ | 8.5 × 10⁻³ |
  | 400–600 | 296 K, 1 atm | 3.4 × 10⁻⁴ | 3.9 × 10⁻³ | 6.6 × 10⁻² | 2.4 × 10⁻³ | 1.4 × 10⁻³ |
  | | 250 K, 400 hPa | 4.2 × 10⁻⁴ | 9.1 × 10⁻³ | 1.4 × 10⁻¹ | 1.1 × 10⁻² | 1.6 × 10⁻³ |
  | 800–1200 | 296 K, 1 atm | 7.6 × 10⁻⁵ | 8.7 × 10⁻⁴ | 1.4 × 10⁻¹ | 5.8 × 10⁻⁴ | 1.3 × 10⁻⁴ |
  | | 250 K, 400 hPa | 3.8 × 10⁻⁵ | 4.4 × 10⁻³ | 4.9 × 10⁻² | 1.3 × 10⁻² | 5.4 × 10⁻⁵ |
  | 1400–1700 | 296 K, 1 atm | 3.5 × 10⁻⁴ | 1.3 × 10⁻³ | 1.6 × 10⁻² | 6.5 × 10⁻⁴ | 3.7 × 10⁻⁴ |
  | | 250 K, 400 hPa | 5.4 × 10⁻⁴ | 5.1 × 10⁻³ | 3.5 × 10⁻² | 6.9 × 10⁻³ | 7.8 × 10⁻⁴ |
  | 2000–2600 | 296 K, 1 atm | 2.0 × 10⁻⁴ | 2.3 × 10⁻³ | 7.4 × 10⁻² | 8.0 × 10⁻⁴ | 2.2 × 10⁻⁴ |
  | | 250 K, 400 hPa | 2.0 × 10⁻⁴ | 6.3 × 10⁻³ | 1.1 × 10⁻¹ | 2.1 × 10⁻² | 2.3 × 10⁻⁴ |

  The integrals over each range agree to 6 × 10⁻⁵. From 10 to 200 cm⁻¹, the largest difference without the option is 51 %.
- With made-up coefficients: an independent evaluation of the formula at and between the nodes, finite
  differences for the derivatives, and bitwise identical results for any thread count.

## What it does not cover

- **Other line treatments.** AER fits MT_CKD with its own line-by-line model, LBLRTM, so the continuum is for lines computed as LBLRTM
  does: with the options above. {doc}`lblrtm` has those for the other molecules.
- **Other molecules.** The continuum of CO₂ is a separate one ({doc}`carbon-dioxide`). Those of O₂ and N₂ are
  {doc}`collision-induced`, from MT_CKD or HITRAN. Absorption by N₂ in collisions with H₂O belongs there, not to this continuum. MT_CKD
  has a continuum of O₃ too, which absrbrs does not.
