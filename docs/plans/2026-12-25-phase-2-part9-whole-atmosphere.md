# Phase 2, part 9: a whole atmosphere against LBLRTM

Agreed with the maintainer on 2026-12-25. Parts 1 to 8 compared one kind of absorption at a time with LBLRTM, for one layer. This part compares all of it together, for whole
atmospheres, to find what is still missing for parity in the infrared.

## How

- **The atmospheres** are LBLRTM's own (tropical, midlatitude summer, U.S. Standard, subarctic winter), with the layers that it chooses, up to 80 km, and with all the molecules for which it has a
  profile. CO₂, CH₄ and N₂O are scaled to today's amounts, and N₂ and O₂ get their fixed shares of dry air. Nine heavy molecules (CFCs and others) are added from LBLRTM's tables.
- **Both models get the same layers.** absrbrs computes σ at each layer's mean pressure and temperature, times the columns.
- **What is compared**: the optical depths of the layers and their sum, the transmittance, and the radiances and fluxes at the top and at the surface. The same small radiative transfer code
  computes these from both sets of optical depths, so they show differences in absorption alone.
- **10 to 3250 cm⁻¹** in this way, and the transmittance of one atmosphere from 3250 to 13 250 cm⁻¹.
- **What absrbrs leaves out on purpose** is measured with LBLRTM alone: broadening by H₂O and CO₂ on and off.

## What comes of it

Documentation: the results and a recipe that adds up a layer, in `docs/theory/lblrtm.md`. No change of the code is planned; what the comparison finds is listed in the follow-ups. AER's
files and LBLRTM's results stay out of the repository (`THIRD_PARTY.md`): only differences are published.
