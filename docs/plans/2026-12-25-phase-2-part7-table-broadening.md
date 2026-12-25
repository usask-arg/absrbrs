# Phase 2, part 7: tabulated cross sections above their pressures

Agreed with the maintainer on 2026-12-25. Many tables of cross sections were measured at one low pressure per temperature; most of
LBLRTM's are of this kind. Part 6 uses them as they are at any higher pressure, where they are too sharp: by 7 to 44 % rms at 100 torr and 22 to 92 % at
760 torr for seven molecules whose lines are known. LBLRTM broadens them.

## What is right

A convolution with a Lorentzian of the half width γ (p − p′) turns the spectrum at p′ into that at p: exactly if all lines have the width γ per
unit of pressure and neither shift nor mix. So it is physical, and not a convention of LBLRTM's.

- **Above the highest pressure measured at a temperature only.** Between the pressures of a series, the interpolation of part 6 is closer than broadening
  the lower table by a width that is only roughly known.
- **At every such pressure**, from the first Pa on. LBLRTM starts at a few hundred hPa, although 100 torr matter.
- **On by default, with γ_air = 0.08 cm⁻¹/atm at 296 K and n_air = 0.75**, for the molecules with tables are those whose lines are not known. A caller who
  knows the molecule's own mean width gives it, and 0 turns the broadening off. The names and units are HITRAN's. LBLRTM's convolution, seen from outside, has about
  0.08 as well. For the seven molecules at 200 to 296 K, 0.08 with n = 0, 0.5, 0.75 and 1 leaves 7.5, 5.9, 5.2 and 4.6 % rms in the mean, and 0.1 with
  n = 0.75 leaves 4.0 %: the minimum is flat, and seven molecules do not settle the second digit.
- **In the derivatives and the adjoint.** The width depends on p and on T, so ∂σ/∂p is no longer zero there, and ∂σ/∂T has another term.

## Method

- **By Fourier transform.** The width depends on the condition only, so the convolution is a product with exp(−wκ). The table is continued beyond both ends by its mirror
  image: nothing is known there, zeros would take absorption out through the ends, and the integral stays. The transform of such a table is real, and that of the
  derivative with respect to w comes from the same inverse transform, as its imaginary part.
- **The change of the table is transformed back, not the table**, with expm1, so σ is continuous at p′ and exactly the data there.
- **An own transform**, radix 2, in 40 lines, rather than a dependency. The mirror at the upper end is followed by one at the next power of two.
- **Uneven tables** (`from_arrays`) are put on an even grid of their smallest step, and the change is interpolated back to their points.
- **The broadened table is then read as any other**, linear between its points.
- **Once per condition and data set**, on first use, shared by the tiles of the condition and dropped after its last one. So the memory does not grow with the number of
  conditions, and the results do not depend on the threads.

## Checks

- The convolution against a direct sum, with the kernel in closed form; tables of lines with one width against the lines at the higher pressure, on even
  and uneven points.
- Finite differences for the derivatives, the adjoint against the Jacobian, threads and tiles bitwise, continuity at the highest pressure.
- With the broadening off, everything as in part 6, bitwise.
- Lines of seven molecules, and LBLRTM as a black box.
