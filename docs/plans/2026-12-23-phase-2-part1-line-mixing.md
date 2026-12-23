# Phase 2, part 1: line mixing and the AER line files

**Goal:** First-order (Rosenkranz) line mixing in the values, the state derivatives, the
line-parameter derivatives and the adjoint, and a reader for the AER v3.8.1 line files that supply its
coefficients. This closes the last gap in physics to sasktran2's `LineAbsorber`
(`line_coupling`, `AERLineAbsorber`). Secondary broadeners, the rest of phase 2 of
`docs/specs/2026-10-14-absrbrs-design.md` §13, are not part of it.

## Physics

A line with the mixing coefficients Y(T) (atm⁻¹) and G(T) (atm⁻²) contributes, inside the same
window as before,

    σ_line(ν) = A · [(1 + p² G) K(x, y) + p Y L(x, y)],   K = Re w, L = Im w, w = w(x + iy),

with p the total pressure in atm, and A, x and y as for a line without mixing (spec §5.2). L > 0 for
x > 0, so Y > 0 moves absorption to the high-wavenumber side. This is LBLRTM's convention
(`oprop.f90`, `LNCOR1`: `SP = S(1 + G p²)`, `SPP = S Y p`) with the dispersion profile itself
where LBLRTM multiplies the Voigt profile by the reduced offset; sasktran2 uses the same formula.

- **Temperature.** Y and G are given at the nodes 200, 250, 296 and 340 K in the AER files (any
  strictly increasing nodes for lines from arrays), and are linear in T between them. Outside
  the nodes the end segments are **extrapolated**, as LBLRTM does; sasktran2 holds the end values. Both are
  approximations; at the pressures where the atmosphere is far below 200 K or above 340 K, p Y is
  small either way. One node gives constant coefficients.
- **At a node**, dY/dT and dG/dT are those of the segment above it (the last node: below), the
  derivative from the right.
- **Not clamped.** First-order mixing can make σ slightly negative between lines and beyond a
  band. σ is returned as it is, since a clamp would make it inconsistent with its derivatives.
  (sasktran2 clamps σ at 0; an adapter can do the same.)
- **Culling** drops a line with its mixing term, by S_ref alone, as for every line.

## The mixed kernel

With r = 1 + p²G and m = p Y, a mixed line is a line without mixing whose kernel K is replaced by
F = r K + m L. By the Cauchy–Riemann equations (L_x = −K_y, L_y = K_x):

    F_x = r K_x − m K_y,   F_y = r K_y + m K_x.

With the coefficients a, b, c and d of spec §6.4 for the line without mixing, and r′ and m′ the
derivatives of r and m (non-zero for T and p only):

    ∂σ/∂θ = a F + (b + c x) F_x + d F_y + A (r′ K + m′ L)
          = α K + β L + (b̃ + c̃ x) K_x + (d̃ + ẽ x) K_y,

    α = r a + A r′,  β = m a + A m′,  b̃ = r b + m d,  c̃ = r c,  d̃ = r d − m b,  ẽ = −m c.

The adjoint needs six sums per line and condition instead of four: Σ g times K, L, K_x, x K_x, K_y
and x K_y. No new kernel is needed: every region of both tiers computes w and w′ in full, and the rational
forms already carry Im w (`Aᵢ` in `rational_coefficients.rs`). Its accuracy relative to |w| on the
committed Arb grid is 1.6 × 10⁻⁷ (Fast) and 1.1 × 10⁻¹⁵ (Accurate), within each tier's bound on K.

## Data model and API

- `lines::LineMixing`: the nodes (K) and Y and G, `[line][node]`. A line whose row is zero has no
  mixing. `LineColumns::mixing: Option<LineMixing>` and `LineList::mixing()`. Sorting, `select` and
  `with_column` carry the rows along.
- `io::read_aer(path)`: one AER line file (a molecule's file, or the whole `line_file`).
- `Options::line_mixing` (default **true**) and `with_line_mixing`: whether the coefficients of the
  list are used. A list without coefficients is not affected, so no existing result changes.
- Python: `LineList.from_aer(path)`; `mixing_temperature`, `mixing_y` and `mixing_g` as arguments of
  `LineList.from_arrays` and as properties; `line_mixing=True` on `LineByLine` and `cross_section`.
- The derivatives with respect to Y and G themselves are not part of this phase. Every existing
  derivative (T, p, VMR, every `LineField`, the adjoint) includes the mixing term.

## The AER format

Records of 100 bytes with HITRAN's fields up to δ_air at HITRAN's positions (bytes 0 to 66) and a
flag in bytes 98 to 99. Lines that start with `>` or `%` are comments (and may not be ASCII). A
negative flag announces a second record of 100 bytes with four pairs of coefficients at 200, 250,
296 and 340 K: the first of each pair in 13 bytes and the second in 11, from byte 2 on.

- Flag −1: the pairs are Y and G.
- Flag −3 (one line, the O₂ "Debye" line at 10⁻⁵ cm⁻¹): the pairs scale the width. They are
  skipped and the line is read as an ordinary one, as in sasktran2.
- Any other negative flag is an error. None occurs in v3.8.1.
- LBLRTM takes E″ < −1.001 as −E″ (a flagged estimate), and so does the reader: 133 lines of H₂O
  have one. (E″ = −1, "unknown", stays: 4091 lines of PH₃ and 1393 of C₂H₄.)
- Some numbers of H₂ have the form `2.948-111`, which `parse_number` already accepts.

AER's licence allows research use and redistribution with its notice, not commercial use. Nothing
from the files is committed: the tests use made-up records.

## Tasks

1. `LineMixing` in `lines`, with its validation, sorting and selection.
2. The AER reader; an opt-in test on a local copy (`ABSRBRS_AER_LINES_DIR`).
3. `profile::mixing`: values, derivatives and adjoint sums of a mixed line. The engine: the option,
   Y and G at each condition, and the dispatch per line.
4. Checks in Rust: each point bitwise the formula on `faddeeva::w`; zero coefficients bitwise the
   unmixed result; values equal between the paths; thread and tile invariance; the
   adjoint against the forward derivatives.
5. Arb: mixed lines in `reference/` (values, state and line-field derivatives), and Im w in the
   accuracy checks of both tiers.
6. The Python API, its stubs and tests.
7. Speed: a benchmark row, the vectorisation check for the new loops, and no change for the lists
   without mixing.
8. The comparison with sasktran2 and the independent sum, on made-up AER records in CI and on a
   local copy of the AER files for the page.
9. Documentation, changelog, and the follow-ups file.
