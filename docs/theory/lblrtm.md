# The lines as LBLRTM computes them

LBLRTM is AER's line-by-line model. Its line file is the source of the mixing coefficients that absrbrs reads, and the
MT_CKD continua were fitted with its lines. By default absrbrs computes HITRAN's cross sections, which differ from
LBLRTM's by a median of 0.3 to 3 % at 1 atm. This page says which options give LBLRTM's lines, molecule by
molecule, and how closely. Use them with the MT_CKD continua, or to compare with radiances computed by LBLRTM.

## The settings

| Molecule | Options | Continuum |
|---|---|---|
| H₂O | `subtract_pedestal=True, van_vleck_huber=True` | {class}`absrbrs.WaterContinuum` ({doc}`continuum`) |
| CO₂ | `taper=True, van_vleck_huber=True` | {class}`absrbrs.CarbonDioxideContinuum` ({doc}`carbon-dioxide`) |
| O₂, N₂ | `subtract_pedestal=True, van_vleck_huber=True, self_in_air=True` | {meth}`absrbrs.CollisionInducedAbsorption.from_mt_ckd` ({doc}`collision-induced`), without one band of O₂ (below) |
| O₃ | `subtract_pedestal=True, van_vleck_huber=True` | LBLRTM's is not in absrbrs (below) |
| CH₄, N₂O, CO and the others | `subtract_pedestal=True, van_vleck_huber=True` | none |

For all of them the cutoff is 25 cm⁻¹, the default, and the lines are AER's, with their mixing coefficients
({meth}`absrbrs.LineList.from_aer`; **AER's terms allow research use only**, see {doc}`/line-data`). For example, for O₂:

```python
import absrbrs

o2 = absrbrs.LineList.from_aer("line_files_By_Molecule/07_O2/07_O2")
lines = absrbrs.LineByLine(o2, subtract_pedestal=True, van_vleck_huber=True, self_in_air=True)
sigma = lines.cross_section(wavenumber=wavenumber, temperature=250.0, pressure=4e4, vmr=0.2095)
```

What each option does is in {doc}`cross-sections`:

- `subtract_pedestal`: each line less its value 25 cm⁻¹ from its centre. The part of a line that comes from its mixing is
  multiplied by 1 − (ν − ν₀′)²/W² instead.
- `taper`: for CO₂ only, each line times (1 − (ν − ν₀′)²/W²)².
- `van_vleck_huber`: each line times R(ν)/R(ν₀), with its mirror image at −ν₀ added. It matters below some 100 cm⁻¹, and
  little in the infrared.
- `self_in_air`: γ_air of O₂ and N₂ already holds the collisions of the molecule with itself in air. HITRAN's formula
  counts them once more.

**These are LBLRTM's conventions, not corrections**, but for the last two, which have a physical reason. Without
a continuum that holds them, the subtracted pedestals are missing from the total: use `subtract_pedestal` and `taper` for the
sake of the continuum, or to reproduce LBLRTM. LBLRTM subtracts them for molecules that have no continuum, too.

## How close it is

AER's LBLRTM 12.17 computed the optical depth of a homogeneous layer without continua, and absrbrs that of the same
lines (v3.8.1) with its Accurate tier. The Fast tier gives the same figures. The relative differences of σ at 296 K
and 1 atm, for the VMRs of the molecules in air (H₂O: 0.01):

| Molecule | Range, cm⁻¹ | Default: median | 95 % | Settings above: median | 95 % | Largest, of the peak |
|---|---|---|---|---|---|---|
| H₂O | 20–100 | 1.8 × 10⁻² | 1.7 × 10⁻¹ | 3.1 × 10⁻⁴ | 1.1 × 10⁻³ | 6.0 × 10⁻⁴ |
| | 1300–1400 | 1.9 × 10⁻² | 1.0 × 10⁻¹ | 6.6 × 10⁻⁴ | 6.9 × 10⁻³ | 5.0 × 10⁻⁴ |
| | 3700–3800 | 1.5 × 10⁻² | 1.2 × 10⁻¹ | 3.4 × 10⁻⁴ | 1.4 × 10⁻³ | 6.8 × 10⁻⁴ |
| CO₂ | 640–700 | 1.3 × 10⁻² | 6.0 × 10⁻² | 3.2 × 10⁻⁴ | 2.0 × 10⁻³ | 3.3 × 10⁻⁴ |
| | 2280–2380 | 5.2 × 10⁻³ | 2.3 × 10⁻² | 3.0 × 10⁻⁴ | 1.2 × 10⁻³ | 5.7 × 10⁻⁴ |
| O₃ | 10–60 | 3.6 × 10⁻³ | 1.3 × 10⁻² | 1.3 × 10⁻⁴ | 4.4 × 10⁻⁴ | 1.6 × 10⁻⁴ |
| | 980–1080 | 2.5 × 10⁻³ | 3.8 × 10⁻² | 1.1 × 10⁻⁴ | 3.3 × 10⁻⁴ | 4.1 × 10⁻⁴ |
| N₂O | 1240–1320 | 3.2 × 10⁻³ | 1.6 × 10⁻² | 3.0 × 10⁻⁴ | 1.2 × 10⁻³ | 6.2 × 10⁻⁴ |
| CO | 3–60 | 2.4 × 10⁻² | 5.0 × 10⁻¹ | 4.4 × 10⁻⁴ | 3.3 × 10⁻³ | 5.9 × 10⁻⁴ |
| | 2050–2200 | 1.4 × 10⁻² | 4.6 × 10⁻² | 4.5 × 10⁻⁴ | 3.6 × 10⁻³ | 6.0 × 10⁻⁴ |
| CH₄ | 1250–1350 | 7.8 × 10⁻³ | 7.9 × 10⁻² | 3.8 × 10⁻⁴ | 1.9 × 10⁻³ | 5.6 × 10⁻⁴ |
| | 2950–3100 | 2.4 × 10⁻² | 1.7 × 10⁻¹ | 3.0 × 10⁻⁴ | 1.6 × 10⁻³ | 4.7 × 10⁻⁴ |
| O₂ | 40–130 | 2.5 × 10⁻² | 8.3 × 10⁻² | 9.2 × 10⁻⁴ | 6.7 × 10⁻³ | 8.3 × 10⁻⁴ |
| | 1500–1620 | 2.5 × 10⁻² | 2.3 × 10⁻¹ | 5.6 × 10⁻⁴ | 4.1 × 10⁻³ | 1.1 × 10⁻³ |
| | 7800–7960 | 1.5 × 10⁻² | 6.7 × 10⁻² | 8.2 × 10⁻⁴ | 5.9 × 10⁻³ | 1.3 × 10⁻³ |
| | 13 000–13 180 | 1.7 × 10⁻² | 8.5 × 10⁻² | 2.0 × 10⁻³ | 1.5 × 10⁻² | 2.4 × 10⁻³ |
| N₂ | 2300–2400 | 2.9 × 10⁻² | 1.7 × 10⁻¹ | 5.8 × 10⁻⁴ | 5.1 × 10⁻³ | 5.3 × 10⁻⁴ |

The integrals over the ranges agree to 7 × 10⁻⁵. (By default they are 0.05 to 0.3 % larger.)

At 220 K and 200 hPa the medians are 2 × 10⁻⁴ to 3 × 10⁻³, with one exception below, the largest differences 0.02 to 1.7 % of
the peak, and the integrals agree to 9 × 10⁻⁴.

**What remains** is in LBLRTM, as far as we can tell: absrbrs agrees with an arbitrary-precision sum of the
same formulas to 8 × 10⁻¹⁵ ({doc}`cross-sections`, "Accuracy").

- Its Voigt profile is interpolated between tabulated ones, and on several grids.
- **It reduces the line mixing at low pressure**, as found for CO₂ ({doc}`carbon-dioxide`, "Checks"). The narrower a
  line is relative to its Doppler width, the larger the reduction, so it is largest in the O₂ A band: fitted
  to its results in the band's wings, the mixing is 0.86 to 0.90 of the first-order formula's at 296 K and 1 atm, about 0.5 at 220 K
  and 200 hPa and 0.06 to 0.08 at 20 hPa. This is the exception above, a median of 1.1 × 10⁻² there. Where the lines nearly cancel, beyond the band
  head at 13 165 cm⁻¹, σ itself can differ by more than its size, which is 10⁻⁵ of the band's peak. absrbrs has no option for this:
  it keeps the formula.

## What LBLRTM has that absrbrs does not

- **MT_CKD's band of O₂ from 9100 to 11 000 cm⁻¹**, which is not in the file that absrbrs reads the others from. Take HITRAN's there
  ({doc}`collision-induced`, "MT_CKD's N₂ and O₂").

  HITRAN's collision-induced absorption covers the other bands of O₂ and N₂ too, as another data set. The ratio of the integrals,
  HITRAN's to MT_CKD 4.3's, in air at 296 K, with `O2-O2` and `O2-N2` for O₂ and with `N2-N2` for N₂ (or `N2-air`):

  | Molecule | Range, cm⁻¹ | HITRAN/MT_CKD |
  |---|---|---|
  | O₂ | 1340–1850 | 0.99 |
  | | 7545–8491 | 1.03 |
  | | 9101–10 592 | 1.16 |
  | | 12 965–13 222 (A band) | 0.52 |
  | | 15 100–30 000 | 0.89 |
  | N₂ | 0–350 | 0.76 |
  | | 2044–2817 | 0.84 (`N2-air`: 1.03) |
  | | 4393–4854 | 0.73 (`N2-air`: 0.88) |

  0.76 for N₂ below 350 cm⁻¹ is mostly the N₂–O₂ that HITRAN lacks: for N₂–N₂ alone the ratio is 1.05.
- **MT_CKD's continua of O₃, and of O₂ above 36 000 cm⁻¹.** absrbrs does not read them. Measured
  cross sections in the visible and the ultraviolet can take their place, as a {class}`absrbrs.CrossSectionTable`.
- **Radiative transfer.** absrbrs computes cross sections only.

Both leave out the speed dependence of the widths, and species-specific broadening (by H₂O or CO₂, for example) is not in
absrbrs.
