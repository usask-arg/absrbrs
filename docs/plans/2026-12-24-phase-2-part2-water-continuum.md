# Phase 2, part 2: pedestal subtraction and the water-vapour continuum

Agreed with the maintainer on 2026-12-24: the continuum comes before release 0.1.0, H₂O first. This part
adds the two halves that belong together: the lines without their pedestal, and the MT_CKD H₂O
continuum, which includes it. Continua of O₂ and N₂ (from HITRAN's collision-induced absorption) and of
CO₂ are later parts.

## Licence

AER's licence for MT_CKD covers its code *and* its coefficients: research use only, no commercial
product without consent. So:

- absrbrs's code is written from AER's user guide, the attributes of its data file and the papers. AER's
  continuum source (`contnm.f90`, `mt_ckd_h2o_module.f90`) is not opened, and nothing is ported from
  sasktran2's continuum branch.
- The coefficients are read from AER's own file at run time. They are not in the repository, the crate
  or the wheel; the tests use made-up coefficients.

## Pedestal

A line contributes A (K(x, y) − K_W) over its window, K_W = K(W/σ_D, y), when
`Options::subtract_pedestal` is on (default off). K_W depends on the state, but not on the shift:

∂σ/∂θ gets −(a K_W + c x_W K_x(x_W, y) + d K_y(x_W, y)), x_W = W/σ_D,

one constant per line, output and condition, subtracted after the line's own loop. So the loops do not
change, and without the option the results are bitwise what they were. The adjoint uses G₄ = Σ g:
G₀ − K_W G₄, G₂ − x_W K_x G₄ and G₃ − K_y G₄ in place of G₀, G₂ and G₃.

With line mixing in use, the option is an error: H₂O lines have no mixing coefficients (none of AER's
202 143), and LBLRTM's convention for mixed lines is another one.

## Continuum

With t = T_ref/T, p_s = VMR p and p_f = (1 − VMR) p,

σ(ν) = R(ν, T) [C_s(ν) t^n(ν) (p_s/p_ref) t + C_f(ν) (p_f/p_ref) t], R = ν tanh(c₂ ν/2T).

AER's sample output shows that the product with R, not C, is interpolated from the 10 cm⁻¹ nodes, with
a cubic (Catmull–Rom): the same here. Zero outside the nodes.

- `absrbrs::continuum::WaterContinuum`: from arrays, or from AER's netCDF file
  (`io::read_mt_ckd_water`, with a reader for the classic netCDF format, no new dependency); values and
  T, p and VMR derivatives, with the signatures of `LineByLine`.
- Python: `absrbrs.WaterContinuum`, `from_mt_ckd` and `from_arrays`; `cross_section` returns a
  `CrossSection`.

## Checks

- Arb reference with the pedestal: values, state and line-field derivatives; both tiers.
- Adjoint against forward; bitwise invariance to tiles and threads; no change without the option.
- Continuum: against an independent sum in the tests, finite differences, and AER's sample output (an
  opt-in local test).
- Timing with and without the option; `check_vectorised.py`.
