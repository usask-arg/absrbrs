# Phase 2 follow-ups and decisions

## Part 1: line mixing and the AER line files

Follows `docs/plans/2026-12-23-phase-2-part1-line-mixing.md`. With it, absrbrs has all the physics of
sasktran2's `LineAbsorber`, line coupling and the AER database included. The formulas are in
`docs/theory/cross-sections.md`, "Line mixing".

### Spec changes

These amend `docs/specs/2026-10-14-absrbrs-design.md`:

- **§5.2 and §6.4, the shape term** of a line with mixing coefficients is (1 + p² G) K + p Y L, with
  L = Im w. Its derivatives need no kernel beyond w and w′, and its adjoint sums six quantities
  (four for the other lines).
- **§8.1**: Im w is now checked against Arb too, for both tiers, relative to |w|.
- **§13, phase 2**: line mixing and the AER reader are done; secondary broadeners are not started.

### Decisions

1. **On by default.** A list with coefficients uses them; `line_mixing=False` turns them off.
   sasktran2's `line_coupling` is off by default. No list could have coefficients before, so no
   existing result changes.
2. **Extrapolation** outside the coefficients' temperatures, as LBLRTM, where sasktran2 holds the end
   values. AER's nodes stop at 200 K, and the mesopause is colder; at its pressures mixing is
   negligible.
3. **No clamp at zero**, unlike sasktran2: it would break the derivatives. An adapter can clamp.
4. **One block primitive.** Values, derivatives and the adjoint of a mixed line all read blocks of 32
   points (x, w, w′) from one function, instead of a fused loop per output as for the other lines.
   This is slower per point (below), and keeps a single path to check.
5. **A line with zero coefficients takes the old path**, so lists without mixing are bitwise unchanged.
6. **Derivatives with respect to Y and G** are not offered. They are p A L and p² A K, so they would be
   cheap to add as two more fields per node if a fit needs them.
7. **AER's data stays out of the repository** (`THIRD_PARTY.md`): tests use made-up records, and the
   weekly job does not compare line mixing on real lines.
8. **The flag −3** (the O₂ "Debye" line's width factors) is read as an ordinary line, as in sasktran2.

### Measured

- **Lists without mixing are not slower.** `cargo bench -p absrbrs --bench engine`, rows `o2/…/1t` (10³
  lines, 100 conditions, 10⁵ points, Fast tier, one thread), on an Intel i9-7920X (2026-12-23), `main`
  (`a8f5e48`) and this branch alternating, the lowest estimate of two runs (values: of five, three of
  them on a quiet machine). `o2_mixing` is the same list with coefficients on every line, the worst
  case:

  | Row | Default build, `main` | this branch | `o2_mixing` | x86-64-v3, `main` | this branch | `o2_mixing` |
  |---|---|---|---|---|---|---|
  | `values` | 2.62 s | 2.60 s | 5.47 s | 1.39 s | 1.39 s | 2.46 s |
  | `jacobian` | 10.6 s | 10.8 s | 16.7 s | 4.39 s | 4.37 s | 7.11 s |
  | `vjp` | 9.37 s | 9.45 s | 11.3 s | 5.54 s | 5.57 s | 8.21 s |
  | `gamma_air_scale` | 9.05 s | 8.97 s | — | 3.49 s | 3.60 s | — |

  The rows without mixing are within 3 % of each other, and two runs of one binary differ by up to 15 %.
- **A mixed line costs** about 1.8 to 2.1 times one without mixing for cross sections, 1.6 times with the
  three state derivatives and 1.2 to 1.5 times in the adjoint. `tools/check_vectorised.py` checks its
  loops too.
- **The reader** takes 1.1 s for the CO₂ file of v3.8.1 (463 077 lines, 269 503 of them with
  coefficients). Every file of v3.8.1 and v3.9 reads (47 each), with the number of lines that a separate
  count of the records gives.
- **Accuracy**: `docs/theory/cross-sections.md` (Arb) and `docs/validation/comparison.md` (sasktran2 and the
  independent sum).

### Settled (2026-12-24)

- **The default for a missing δ_self stays δ_air** (the maintainer left the choice to the
  implementation). HITRAN's definition of the shifted position is ν + δ p with the total pressure, and
  it splits only the width between air and self. HAPI's zero shifts a line by δ (1 − VMR) p instead;
  `with_column("delta_self", zeros)` still gives that. An absent δ_self takes δ_air at 296 K: δ′_air
  stays with the air part, as before.
- **sasktran2's problems are not reported** (maintainer decision): sasktran2 will use absrbrs, which
  removes them. They are the three in `phase-1d-followups.md` and the AER sign below.
- **AER's data** (maintainer decision): absrbrs stays MIT-licensed and tells its users that AER's files
  are for research use only (`docs/line-data.md`, `README.md`, the documentation of the reader).

### Later phases

- **For sasktran2**, one more finding, which goes away when it uses absrbrs: its AER readers
  (`rust/sasktran2-rs/src/optical/line/aer_loader.rs`, `next_line[3..15]`, and
  `src/sasktran2/database/aer_line.py`) take the first field of the second record from byte 3, but it
  starts at byte 2, which holds the minus sign. Y at 200 K then has the wrong sign for every line
  where it is negative: 134 034 of 269 503 CO₂ lines with mixing, 463 of 930 CH₄ lines and 112 of
  233 O₂ lines (v3.8.1). Everything below 250 K is affected: by up to 22 % of the peak in the 60 GHz
  band at 220 K and 1 atm. Its clamp at zero hides the negative sums this causes.
- **sasktran2 cannot read AER's H₂ file** (intensities such as `2.948-111`, without the E); absrbrs can.
- **AER v3.9** (March 2026) is newer than the v3.8.1 that sasktran2 downloads.
- **AER's atomic O** has no partition function in absrbrs, so a calculator for that file fails unless
  the user gives a table.
- **Secondary broadeners** (H₂O, for example) are the rest of phase 2.
