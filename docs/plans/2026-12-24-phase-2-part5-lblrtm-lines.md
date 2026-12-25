# Phase 2, part 5: the lines of LBLRTM

Agreed with the maintainer on 2026-12-24, after the CO₂ continuum (part 4): the first step towards parity with LBLRTM, and
before release 0.1.0.

## What LBLRTM does to its lines

Measured by running version 12.17 on made-up lines, one homogeneous layer at a time, and then checked on AER's lines (v3.8.1).
The source stays unread (`THIRD_PARTY.md`).

1. **Every molecule but CO₂ loses its pedestals**, whether or not it has a continuum. For a line with mixing that is r (K − K_W) +
   m L (1 − u²), with r = 1 + p² G, m = p Y and u = (ν − ν₀′)/25 cm⁻¹ about the shifted centre. absrbrs refused such lines.
2. **R(ν)/R(ν₀)**, with R(ν) = ν tanh(c₂ν/2T) and the catalogue ν₀, multiplies every line.
3. **The mirror image** of the lines below 25 cm⁻¹: their profile at −ν, with the mixing. It was not in the plan. It showed in the
   comparison at low wavenumbers, where it is up to 66 % of the absorption by a line at 5 cm⁻¹.
4. **O₂ and N₂ in air**: the foreign width is (γ_air − s γ_self)/(1 − s), s = 0.21 and 0.79.

It ignores the speed-dependent parameters (AER's instructions for LNFL say so).

## Code

- `Options::van_vleck_huber` (2 and 3), `Options::self_in_air` (4), and 1 in `Options::subtract_pedestal`; the same names in
  Python. In the values, the state and line-parameter derivatives and the adjoint.
- `engine/line.rs`: a line at a condition as the options want it (its VMR, its amplitude over R(ν₀), its image), so that the profile
  layer and the loops do not know of 2, 3 and 4. `state/radiation.rs`: R, shared with the continua.

## Checks

- An Arb reference of its own, for lines from 0.6 to 8.5 cm⁻¹ on a grid from 0: values, state derivatives and two lines' fields.
- Results without the options bitwise those of `main`; with them, for any path, tile and thread count the same; dot products of
  the adjoint.
- LBLRTM on AER's lines for eight molecules, and lines plus continuum for H₂O and CO₂. Not in CI: only the differences are published.

## Documentation

`docs/theory/lblrtm.md`: which options each molecule needs, how close the results are, and what LBLRTM has that absrbrs does not.
