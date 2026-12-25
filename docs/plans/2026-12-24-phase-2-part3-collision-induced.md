# Phase 2, part 3: collision-induced absorption by O₂ and N₂

Agreed with the maintainer on 2026-12-24, after the water continuum (part 2) and before release 0.1.0.

## Source

HITRAN's collision-induced absorption (CIA) files, `.cia`: one ASCII file per pair of molecules, with data
sets (a header line, then wavenumber and coefficient k in cm⁵ molecule⁻²), each for one band and temperature.
HITRAN states no licence, as for its lines: the files are not committed, the tests use made-up ones, and users
download their own. The format and the definitions are from HITRAN's `CIA_Readme_2024.pdf`.

For O₂ and N₂: `O2-O2`, `O2-N2`, `N2-N2`, the mixtures `O2-air` and `N2-air`, and `N2-H2O`. The reader takes any
`.cia` file.

## Quantity

The absorption coefficient is α = k ρ_A ρ_B. The cross section per molecule of A, in the units and with the
signature of the line-by-line ones, is

σ(ν) = k(ν, T) · VMR_B p/(k_B T),

with VMR_B that of the *partner* B. In Python the argument is `partner_vmr`, not `vmr`, so that the VMR of O₂ given
to the lines cannot be passed on to `O2-N2` or `O2-air` by mistake. Derivatives with respect to T, p and VMR_B.

## What the files need

Checked on 29 files of HITRAN2024 (12 for O₂ and N₂):

1. **A band can be split into sets of different sources and ranges** that complement each other in temperature
   (N₂–N₂ fundamental: 228–272 K and 301–363 K). They are interpolated together. At a wavenumber that not all sets
   cover, those that do are used.
2. **Two sources can cover the same band and temperatures** (O₂–O₂ from 20 000 to 29 800 cm⁻¹). Adding them would count
   it twice, and interpolating between them would mix the experiments. The later one in the file replaces the
   earlier, which is what the table in HITRAN's readme says for this case.
3. **Sets of one experiment can be 0.2–0.3 K apart** (O₂–O₂ fundamental). The slope between them is noise: −3.6 %/K
   where the band's is about 0.2 %/K. Sets of one band less than 1 K apart on the same grid are averaged.
4. **Negative values** (noise about zero in the measurements) stay, as for line mixing: a clamp would bias the sum and
   break the derivatives.

k is linear in ν and in T between the data, and constant in T beyond the first and last temperature.

## Code

- `absrbrs::continuum` becomes a directory: `water.rs`, `collision.rs` (`CollisionInducedAbsorption`,
  `CiaDataSet`), and what they share (validation, tasks) in `mod.rs`.
- `io::read_hitran_cia`; Python `absrbrs.CollisionInducedAbsorption` with `from_hitran` and `from_arrays`.

## Checks

- An independent evaluation of made-up sets, finite differences, bitwise invariance to tiles and threads, bad input.
- An opt-in local test on real files, and a comparison with a separate implementation in numpy.
