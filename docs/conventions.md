# Conventions

These hold for the Rust core and the Python package alike.

## Units

| Quantity | Unit |
|---|---|
| Wavenumber | cm⁻¹ |
| Temperature | K |
| Pressure | Pa |
| Volume mixing ratio | dimensionless |
| Cross section | m² per molecule |

The Python package will offer cm² per molecule on request.

## Line parameters

Line parameters follow the HITRAN units and conventions (see {doc}`references`, Gordon et al.):

- the reference temperature is T_ref = 296 K;
- line intensities S_ref are in cm⁻¹/(molecule cm⁻²) and include the natural isotopic
  abundance, so cross sections are per molecule of the species, with every isotopologue at
  natural abundance;
- widths and shifts are in cm⁻¹ atm⁻¹ (1 atm = 101 325 Pa), and widths are half widths at half
  maximum.

HITRAN's 160-character records have no line-mixing coefficients; AER's line files do. The
coefficients of a line list are first-order (Rosenkranz) ones in LBLRTM's convention, Y in atm⁻¹ and
G in atm⁻², given at one or more temperatures and linear between them ({doc}`theory/cross-sections`,
"Line mixing"). They are used by default where a list has them. With line mixing a cross section can
be slightly negative, and is returned as it is.

## Cutoff, pedestals and continua

A line contributes within 25 cm⁻¹ of its centre by default, and up to that edge its whole profile
counts: its pedestal, the value at the edge, is left in. `subtract_pedestal=True` takes the
pedestals off, for use with a continuum that contains them. The MT_CKD water continuum is such a one,
defined for the 25 cm⁻¹ cutoff ({doc}`theory/continuum`). Its cross sections are per molecule of H₂O,
like the lines', and `vmr` is that of H₂O. No continuum is added unless you add it.

MT_CKD's continuum of CO₂ goes with another treatment of the lines, `taper=True`, which takes each smoothly to
zero at the cutoff, and with line mixing ({doc}`theory/carbon-dioxide`). Its cross sections are per molecule of
CO₂ and do not depend on its VMR.

By default a line is HITRAN's: its intensity is that at its centre over its whole profile, and it has no mirror image at
negative wavenumbers. `van_vleck_huber=True` gives both, as in LBLRTM, for which the MT_CKD continua were made.
{doc}`theory/lblrtm` lists the options that reproduce LBLRTM's lines, molecule by molecule.

The same holds for collision-induced absorption by a pair A–B ({doc}`theory/collision-induced`): its cross
sections are per molecule of A. Its VMR is that of the partner B, and the argument is called
`partner_vmr`.

Tabulated cross sections ({doc}`theory/tabulated`) are m² per molecule too. The tables given to `from_arrays` have the
unit of HITRAN's files, cm² per molecule, but their pressures are in Pa.

## Partial pressures

For an absorber with volume mixing ratio VMR at total pressure p, the self-broadening partial
pressure is p_self = VMR · p, and the air-broadening partial pressure is p_air = (1 − VMR) · p. For O₂ and N₂ this counts part of
the self-broadening twice, since γ_air already has the absorber's share of air; `self_in_air=True` counts it once
({doc}`theory/cross-sections`, "The absorber's share of air").

## Wavenumber grids

Grids passed to the Rust core must be strictly increasing; they need not be uniform. The Python
package will accept grids in any order and return results in that order.

By default the wings of the lines are interpolated on cells of the grid ({doc}`theory/cross-sections`, "Interpolated wings"). A line-by-line
cross section at a grid point then depends on the other points of the grid, within the bounds of the tier. Give the same grid
to get the same values, or set `interpolate_wings=False`.
