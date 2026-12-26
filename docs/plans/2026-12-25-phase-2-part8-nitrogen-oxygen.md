# Phase 2, part 8: MT_CKD's nitrogen and oxygen

Agreed with the maintainer on 2026-12-25, for parity with LBLRTM in the infrared. absrbrs has HITRAN's collision-induced absorption by N₂ and O₂ (part 3), which
is another data set than the one in MT_CKD. The two agree within 1 % in transmittance on a vertical path, but for two bands: N₂ below 350 cm⁻¹, where HITRAN has no data for N₂–O₂ (up
to 12 % where nothing else absorbs), and the O₂ A band, where HITRAN's is five times smaller at its peak (2.5 %).

## Source

The coefficients are in pyLBL's `mt-ckd.nc`, the file from which `CarbonDioxideContinuum.from_mt_ckd` reads. AER's terms apply, as for those of CO₂: nothing of the file is
committed, and the source code of AER and pyLBL stays unread (`THIRD_PARTY.md`). How the variables combine was found from LBLRTM 12.17's results, one layer and one continuum at a
time, varying the composition, the pressure and the temperature.

## What it is

Absorption by pairs, in the sense of part 3: a coefficient for each pair times the two densities. So it needs no model of its own.

- **`CollisionInducedAbsorption.from_mt_ckd(path, pair)`** in Python, for N₂ and O₂ with N₂, O₂, H₂O and dry air, and used as `from_hitran`'s.
- **The coefficients are tabulated**, every 2 K from 100 to 400 K and at a tenth of the file's steps, for the class interpolates linearly, and MT_CKD with a cubic in ν and with exponentials in T
  or 1/T. That keeps one class with one set of derivatives. The error is 3 × 10⁻⁴ of a band's peak at most.
- **The band of O₂–O₂ at 9100 to 11 000 cm⁻¹ is not in the file.** HITRAN's stays the choice there (16 % larger in the integral, 0.3 % at most in transmittance).
- **The continua of O₃ and of O₂ in the ultraviolet**, which are in the file, are left out: they are not collision-induced, and sasktran2 has tables for them.

## Checks

- The reader on made-up files, against the formulas written out.
- LBLRTM as a black box, for each band at several temperatures and compositions. Not in CI; only differences are published.
