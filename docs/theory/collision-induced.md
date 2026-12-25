# Collision-induced absorption

Two molecules in a collision absorb where neither does alone: the collision induces a dipole moment in
the pair. For O₂ and N₂, whose own lines are weak, this is a large part of the absorption in some bands.
HITRAN tabulates it, in one file per pair of molecules, and absrbrs evaluates those tables with their
derivatives (`absrbrs/src/continuum/collision.rs`). It reads the N₂ and O₂ of MT_CKD as well, which are those of
LBLRTM ([below](mt-ckd-n2-o2)). The files do not come with absrbrs: see {doc}`/line-data`.

| Band of O₂, cm⁻¹ | 296 K, 1 atm | 250 K, 500 hPa | 220 K, 100 hPa |
|---|---|---|---|
| 1300–1850 (6.4 µm) | 100 % | 100 % | 100 % |
| 7500–8300 (1.27 µm) | 57 % | 44 % | 15 % |
| 9100–9800 (1.06 µm) | 99 % | 99 % | 94 % |
| 12 850–13 250 (A band) | 0.2 % | 0.1 % | 0.03 % |
| 15 600–16 200 (630 nm) | 70 % | 59 % | 25 % |
| 17 000–17 700 (577 nm) | 99 % | 99 % | 96 % |

This is the share of collision-induced absorption in the integral over the band of the absorption by O₂ in
dry air, by HITRAN's lines and the files `O2-O2_2024.cia` and `O2-N2_2024.cia`. N₂ near 4.3 µm absorbs
1800 times as much in this way as by its lines, at 296 K and 1 atm. The A band's share is small, but it lies
between the lines and beyond the band's ends, where the lines absorb little.

## Use

```python
import absrbrs

where = dict(wavenumber=wavenumber, temperature=280.0, pressure=9e4, derivatives="temperature")
lines = absrbrs.cross_section(o2, vmr=0.2095, **where)
o2_o2 = absrbrs.CollisionInducedAbsorption.from_hitran("O2-O2_2024.cia")
o2_n2 = absrbrs.CollisionInducedAbsorption.from_hitran("O2-N2_2024.cia")
parts = [
    lines,
    o2_o2.cross_section(partner_vmr=0.2095, **where),
    o2_n2.cross_section(partner_vmr=0.7808, **where),
]
sigma = sum(part.values for part in parts)
d_temperature = sum(part.d("temperature") for part in parts)
```

All three are in m² per molecule of O₂, the first molecule of each pair. The absorption coefficient is σ times
the number density of O₂.

**`partner_vmr` is the VMR of the second molecule**, not of the absorber: that of N₂ for `O2-N2`, and that of O₂ for
`O2-O2`. The result's `vmr` and `d("vmr")` are the partner's too. For `O2-O2` the VMR of O₂ enters both the cross
section and the number density it is multiplied by. If you differentiate the absorption coefficient, both
count.

## Which files to add

Some of HITRAN's files contain others. For dry or moist air:

| | Files | Partner's VMR |
|---|---|---|
| Per molecule of O₂ | `O2-O2` | O₂ |
| | `O2-N2` | N₂ |
| Per molecule of N₂ | `N2-N2` | N₂ |
| | `N2-H2O`, in moist air | H₂O |

- **`O2-air` and `N2-air` replace pairs; do not add them to those.** `O2-air` is `O2-O2` and `O2-N2` for the
  composition of air, and its partner's VMR is that of O₂ and N₂ together. HITRAN's `O2-air` ends at 13 839 cm⁻¹, so
  it lacks the bands of O₂–O₂ in the visible and the ultraviolet, and `N2-air` lacks N₂'s band below 650 cm⁻¹. The
  pairs have both. Where they overlap, the pairs' sum and the mixtures agree to about 1 %.
- **`O2-N2` includes the absorption near 4.3 µm by N₂** in collisions with O₂, per molecule of O₂. `N2-air` includes it
  too, so do not add `O2-N2` to `N2-air` either.
- **`N2-H2O` is not in the water continuum.** MT_CKD's H₂O coefficients leave it out
  ({doc}`continuum`), so the two can be added.
- **Below 650 cm⁻¹ HITRAN has no data for N₂–O₂ collisions.** With `N2-N2` alone, the part due to O₂ is missing. In
  MT_CKD, which has it, it is 28 % of N₂'s absorption in dry air there.
- **In the A band the tables depend on the lines used with them.** They are what was left of measured spectra
  after subtracting lines with a particular shape and line mixing. HITRAN's description of the files
  (`CIA_Readme_2024.pdf`, on its website) says which.

(mt-ckd-n2-o2)=
## MT_CKD's N₂ and O₂

LBLRTM takes the collision-induced absorption by N₂ and O₂ from MT_CKD, not from HITRAN. To compute what LBLRTM does
({doc}`lblrtm`), read it from the file with MT_CKD's CO₂ continuum, `mt-ckd.nc` of pyLBL ({doc}`carbon-dioxide`):

```python
n2_air = absrbrs.CollisionInducedAbsorption.from_mt_ckd("mt-ckd.nc", "N2-air")
n2_h2o = absrbrs.CollisionInducedAbsorption.from_mt_ckd("mt-ckd.nc", "N2-H2O")
h2o = 0.01
sigma = (
    n2_air.cross_section(partner_vmr=1 - h2o, **where).values
    + n2_h2o.cross_section(partner_vmr=h2o, **where).values
)
```

This needs netCDF4 (`pip install 'absrbrs[netcdf]'`), and **AER's terms allow research use only**, see {doc}`/line-data`.

The pairs are N₂ and O₂, each with N₂, O₂, H₂O and `air`. MT_CKD counts argon as N₂, so its dry air is 79 % N₂ and 21 % O₂,
and the partner's VMR is that of the dry air. `N2-air` is the sum of `N2-N2` and `N2-O2` in these proportions, so
add it to `N2-H2O` only. LBLRTM counts argon as N₂ in the absorber's column too, so it multiplies these cross sections of N₂ by the number of all molecules
but H₂O and O₂. {doc}`lblrtm` has a complete example.

| Absorber | Band, cm⁻¹ | Partners | Dependence of k on T |
|---|---|---|---|
| N₂ | 0–350 | N₂, O₂, H₂O | yes |
| | 1998–2902 (4.3 µm) | N₂, O₂, H₂O | yes |
| | 4340–4910 (2.16 µm) | N₂, O₂, H₂O | none |
| O₂ | 1340–1850 (6.4 µm) | N₂, O₂, H₂O | yes |
| | 7536–8500 (1.27 µm) | N₂, O₂, H₂O | none |
| | 12 962–13 222 (A band) | N₂, O₂, H₂O | none |
| | 15 140–29 870 (visible, near ultraviolet) | O₂ | none |

**Use HITRAN's files or MT_CKD for a molecule, not both.** One more overlap: HITRAN's `O2-N2` contains the absorption by N₂ near
4.3 µm, so do not add it to MT_CKD's N₂ either.

**MT_CKD's band of O₂–O₂ from 9100 to 11 000 cm⁻¹ is not in the file.** LBLRTM has it. HITRAN's `O2-O2` has bands there, whose
integral is 16 % larger, and they can be taken alone:

```python
o2_o2 = absrbrs.CollisionInducedAbsorption.from_hitran("O2-O2_2024.cia")
near_infrared = absrbrs.CollisionInducedAbsorption.from_arrays(
    [band for band in o2_o2.bands if 9000 < band[0][1][0] < 11000]
)
```

**How they differ.** {doc}`lblrtm` compares the integrals. Between the bands above, MT_CKD has nothing, where HITRAN has another
band of O₂–O₂ (14 206–14 898 cm⁻¹). For N₂–N₂ below 350 cm⁻¹ the two agree within 7 % in the integral from 150 to
320 K. Above that they diverge, to 25 % at 400 K: MT_CKD extrapolates there from its coefficients at 220 and 296 K, and HITRAN has data. On a vertical path
through the atmosphere, each molecule's collision-induced absorption alone, the transmittances differ by less than 1 % but for two
bands: N₂ below 350 cm⁻¹, up to 12 %, for the N₂–O₂ that HITRAN lacks, and the A band, up to 2.5 %.

**How the coefficients are read.** The file has the coefficients, but not how they combine: the efficiencies of the
partners, the dependence on T, the radiation term tanh(hcν/2k_BT) and the units. We found these from the optical depths that
LBLRTM 12.17 computes for one layer with a single continuum, varying the composition, the pressure and the temperature. MT_CKD interpolates
its coefficients with cubics in ν and exponentials in T or 1/T. absrbrs evaluates that every 2 K from
100 to 400 K and at a tenth of the file's spacing, and uses the result as it uses HITRAN's tables, linearly in between. That
changes k by at most 4 × 10⁻⁴ of a band's peak, and its derivative with respect to T by 1 to 2 % of that derivative's largest value.

## The formula

The absorption coefficient is k(ν, T) ρ_A ρ_B, with ρ the number densities and k the binary coefficient, in
cm⁵ molecule⁻². Per molecule of A,

σ(ν) = k(ν, T) · VMR_B p/(k_B T).

There is no factor of ½ when A and B are the same: HITRAN's coefficients are defined without one.

k is linear in ν and in T between the data. Beyond the first and the last temperature it stays constant, and so
does that of a band measured at one temperature, as those of O₂ near 1.06 µm and in the A band are. σ still varies
with T there, by the density. Outside the bands σ is zero. Measured coefficients scatter about zero where there is
no absorption, and the negative ones are kept: replacing them by zero would bias a sum over the band.

**Derivatives** with respect to T, p and VMR_B are exact for this σ. Being linear between the temperatures, k has a
kink at each. At a temperature of the data the derivative is that of the interval above.

**The error of the interpolation in T** can be estimated by leaving out one temperature and interpolating it from
its neighbours. As a share of the band's peak, the difference is 0.3 % in the median for N₂–N₂ below 650 cm⁻¹ (at
most 5 %, at 70–90 K) and for O₂–O₂ at 1.27 µm, 1–2 % for the bands at 6.4 and 4.3 µm, and 1–5 % for O₂–O₂ in the
visible. That is for twice the spacing. With all the temperatures a smooth function has about a quarter of
it. These figures include the noise of the measurements.

## How a file is read

A `.cia` file is a list of data sets, each for one band and temperature, and does not say which belong
together. `from_hitran` decides as follows, and `bands` shows the outcome:

1. Data sets that share at least half of the shorter one's range are of one band. Different sources are joined
   if they complement each other in temperature, as for N₂–N₂ near 4.3 µm: one below 273 K and another
   above 300 K.
2. If two sources cover the same band and the same temperatures, the later one in the file replaces the earlier
   where both have data. O₂–O₂ above 20 000 cm⁻¹ is the only case in the files for O₂ and N₂, and HITRAN's
   description recommends the same choice.
3. Data sets of a band on the same grid less than 1 K apart are averaged. O₂–O₂ at 6.4 µm has two such pairs, 0.2 and
   0.3 K apart. The slope between the two is that of their noise, several per cent per kelvin, where the band's own
   is 0.1 to 0.3.

At a wavenumber that only some of a band's data sets cover, those are used. A file with two data sets for one band,
temperature and source is an error: some of the files for H₂ have variants for the ratio of ortho- to
para-hydrogen, and the reader cannot choose. `CollisionInducedAbsorption.from_arrays` takes any choice of data
sets.

## Checks

- **HITRAN's files.** 29 of them (HITRAN2024: 12 for O₂ and N₂, and those of other pairs) are read into the bands that
  HITRAN's own table lists. At eight temperatures from 60 to 900 K, the cross sections agree with a
  separate implementation in NumPy to 4 × 10⁻¹³ for O₂ and N₂. This needs your own copies of the files, so it is not
  part of CI (`CONTRIBUTING.md` has the test that reads them).
- **LBLRTM 12.17**, for MT_CKD's N₂ and O₂, in five layers that were not used to find how the coefficients combine: 208 to 303 K,
  150 to 1013 hPa, up to 4.5 % H₂O. The relative differences in the worst of the five:

  | | Band, cm⁻¹ | Median | 95 % | Integral | Largest, of the peak |
  |---|---|---|---|---|---|
  | N₂ | 1–350 | 4 × 10⁻⁵ | 1.2 × 10⁻⁴ | 1.3 × 10⁻⁵ | 1.5 × 10⁻³ |
  | | 2000–2900 | 3 × 10⁻⁵ | 8 × 10⁻⁵ | 2.6 × 10⁻⁵ | 1.5 × 10⁻⁴ |
  | | 4340–4910 | 4 × 10⁻⁶ | 8 × 10⁻⁵ | 4 × 10⁻⁶ | 2.5 × 10⁻⁴ |
  | O₂ | 1340–1850 | 3 × 10⁻⁵ | 1.1 × 10⁻⁴ | 3.6 × 10⁻⁵ | 1.6 × 10⁻⁴ |
  | | 7540–8495 | 1.1 × 10⁻⁴ | 1.4 × 10⁻³ | 7 × 10⁻⁸ | 8 × 10⁻⁴ |
  | | 12 965–13 220 | 1.6 × 10⁻⁴ | 3.4 × 10⁻³ | 2.5 × 10⁻⁵ | 5.6 × 10⁻³ |
  | | 15 140–29 870, in three windows | 1.1 × 10⁻⁵ | 3.0 × 10⁻⁴ | 7 × 10⁻⁷ | 7 × 10⁻⁵ |

  Most of the difference comes from LBLRTM, which first interpolates its continua to whole wavenumbers. AER's file and LBLRTM's
  results are not in the repository, so this is not part of CI.
- With made-up coefficients: an independent evaluation of the formula, finite differences for the derivatives, bitwise
  identical results for any thread count, files with each of the cases above, and MT_CKD's pairs from a made-up `mt-ckd.nc`.
