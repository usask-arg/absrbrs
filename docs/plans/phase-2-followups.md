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

## Part 2: pedestal subtraction and the water-vapour continuum

Follows `docs/plans/2026-12-24-phase-2-part2-water-continuum.md`. The formulas are in
`docs/theory/cross-sections.md`, "Pedestal subtraction", and `docs/theory/continuum.md`. The maintainer put
the continuum before release 0.1.0.

### Spec changes

These amend `docs/specs/2026-10-14-absrbrs-design.md`:

- **§5.2, §6.4, §7.1 and §9.1**: the option is `Options::subtract_pedestal`, and `subtract_pedestal=` in Python, beside
  the plain width `cutoff`; not `Cutoff { width_cminv, pedestal }` and `pedestal=`. §6.4's e_θ and G₄ are as
  specified.
- **§8.1**: the Arb cross sections cover the pedestal too.
- **New**: `absrbrs::continuum`, `absrbrs.WaterContinuum` and `Error::Format`. The spec had no continuum.

### Decisions

1. **The continuum is a separate object**, not an option of `LineByLine`: its cost does not depend on the
   lines, it is for one molecule, and it needs a file. The user adds the two results. `WaterContinuum` does not
   check that the lines left their pedestals out; the documentation says so in each place.
2. **σ is interpolated between the nodes, with the radiation term in it**, not the coefficients: AER's sample
   output shows that this is what AER's code does.
3. **c₂ is the exact SI value**, as in the rest of absrbrs. It makes the difference of 5.2 × 10⁻⁷ from AER's sample.
4. **A reader for classic netCDF in the crate** (240 lines, no dependency) instead of the netCDF C library or a
   crate for it: the file has seven variables. netCDF-4 (HDF5) files are an error that says how to
   convert them.
5. **No derivatives with respect to the coefficients.** σ is linear in C_s and C_f, so they would be easy to add
   if a fit needs them.
6. **Pedestals with line mixing are an error**, not a guess.
7. **Clean-room rule**: AER's source, and code ported from it, stays unread (`THIRD_PARTY.md`,
   `CONTRIBUTING.md`).

### Measured

- **Without the option nothing is slower.** `cargo bench -p absrbrs --bench engine`, rows `o2/…/1t`, as in part 1, on
  an Intel i9-7920X (2026-12-24), `main` (`001b3f0`) and this branch alternating; `o2_pedestal` is the same list with
  the pedestals subtracted. The figures are the lowest estimate of two runs. The `o2_pedestal` `vjp` row is from
  a later single run, after its sum of g was vectorised (before: 11.9 s and 8.2 s).

  | Row | Default build, `main` | this branch | `o2_pedestal` | x86-64-v3, this branch | `o2_pedestal` |
  |---|---|---|---|---|---|
  | `values` | 2.83 s | 2.78 s | 3.24 s | 1.40 s | 1.73 s |
  | `jacobian` | 10.8 s | 10.8 s | 12.2 s | 4.52 s | 5.84 s |
  | `vjp` | 9.55 s | 9.52 s | 10.9 s | 5.74 s | 6.52 s |

- **Subtracting the pedestals costs** 17 to 23 % for values, 13 to 29 % with the three state derivatives and
  about 10 % in the adjoint: one more pass over the window per output.
- **Default results are bitwise those of `main`** (`001b3f0`): values, state and line-field derivatives and the
  adjoint, both tiers, on AER's H₂O (800–1200 cm⁻¹) and CO₂ lines (640–700 cm⁻¹) at three conditions.
- **What the pedestals amount to**: the table in `docs/theory/continuum.md`.

### Later

- **The other continua.** O₂ and N₂ are done, from HITRAN's files (part 3), and CO₂ is part 4. (This note said that
  CO₂'s lines need a χ factor and another form of the pedestal. Only the second is true: LBLRTM has not had
  a χ factor since version 11.1.)
- **LBLRTM's line factor R(ν, T)/R(ν₀, T)** is not in HITRAN's definition, nor in absrbrs by default. The
  continuum was fitted with it, so without it lines plus continuum differ from LBLRTM in the lines' wings, most at low
  wavenumbers (`docs/theory/continuum.md`, "Checks"). It is an option since part 5 (`van_vleck_huber`).
- **sasktran2's open pull request for MT_CKD** adds the continuum to lines whose pedestals are left in, because its
  `subtract_pedestal` flag has no effect. Using absrbrs settles it.

## Part 3: collision-induced absorption

Follows `docs/plans/2026-12-24-phase-2-part3-collision-induced.md`. The formula, the rules of the reader and which
files to add are in `docs/theory/collision-induced.md`.

### Spec changes

- **New** in `docs/specs/2026-10-14-absrbrs-design.md`'s terms: `absrbrs::continuum::CollisionInducedAbsorption` and
  `CiaDataSet`, `absrbrs::io::read_hitran_cia` and `absrbrs.CollisionInducedAbsorption`. The spec had no
  collision-induced absorption.

### Decisions

1. **Per molecule of A, with the partner's VMR.** The results have the units of the lines' and are added to
   them. In Python the argument is `partner_vmr`: with `vmr`, the VMR of O₂ given to the lines would be accepted for
   `O2-N2` and the result would be too small by a factor of 3.7. In Rust it is `Condition::vmr`, and the documentation says whose it is.
2. **The reader groups the data sets**, since the file does not. The rules reproduce HITRAN's table of bands
   for the 29 files tried. They are not HITRAN's, so a future file could need another; `bands` shows the
   outcome, and `from_arrays` takes any other choice.
3. **A later source replaces an earlier one** of the same band and temperatures; they are not averaged.
4. **Data sets less than 1 K apart are averaged**, for the sake of the temperature derivative.
5. **Linear in T, constant beyond the data**, and negative coefficients kept. An extrapolation is not safe with
   measured data, and an error outside the range (as for the partition functions) would make the bands
   measured at one temperature useless.
6. **The files for air are read like the others**, with a warning in the documentation. absrbrs does not check
   that a user does not add a mixture to its pairs.
7. **No derivatives with respect to the coefficients**, as for the water continuum.

### Measured

- **Speed**: 16 ns per value and 35 ns with the three state derivatives, on one thread (Python, default build,
  an Intel i9-7920X), for the nine bands of `O2-O2_2024.cia` on 3.3 million points from 1000 to 34 000 cm⁻¹ at ten
  conditions. Reading the file takes 20 to 40 ms.
- **Agreement** with a separate implementation in NumPy (reader and evaluation) on the 29 files, at eight
  temperatures: 4 × 10⁻¹³ relative for O₂ and N₂. The largest difference for any file is 9 × 10⁻¹¹, in `CO2-CO2`, where
  noisy coefficients of opposite signs nearly cancel.

### Later

- **Other models.** MT_CKD has its own continua of O₂ and N₂, which differ from HITRAN's tables: part 8.
- **N₂–O₂ below 650 cm⁻¹** is missing in HITRAN, so N₂'s absorption in air comes out too small there.
- **HITRAN's alternate files** (theoretical O₂ bands, the A band for a given line list) can be read; which one is
  better for a purpose is for the user to decide.

## Part 4: the CO₂ continuum and tapered lines

Follows `docs/plans/2026-12-24-phase-2-part4-carbon-dioxide.md`. The formulas, what each part is worth and the comparison
with LBLRTM are in `docs/theory/carbon-dioxide.md`; the taper is in `docs/theory/cross-sections.md`, "Tapered lines".

### Spec changes

- **§5.2, §6.4 and §7.1** of `docs/specs/2026-10-14-absrbrs-design.md`: a new option `Options::taper`, `taper=` in Python.
- **§8.1**: the Arb cross sections cover the taper with line mixing.
- **New**: `absrbrs::continuum::CarbonDioxideContinuum`, `CarbonDioxideCoefficients` and
  `absrbrs.CarbonDioxideContinuum`; the optional dependency netCDF4.

### Decisions

1. **The taper is an option of its own**, not something that a CO₂ list switches on, and `CarbonDioxideContinuum` does not
   check for it, as `WaterContinuum` does not for the pedestals: the two objects do not know of each other. The documentation
   says so in each place, with what an omission costs.
2. **Tapered lines take the path of the mixed ones**, also those without mixing: T is applied to the blocks of w and w′
   there. A first version added each line into a scratch array and multiplied that; it was slower for CO₂'s lines
   and needed a second evaluation of the kernel in the adjoint.
3. **The coefficients come from pyLBL's file**, read in Python only. A reader of HDF5 in the crate would need the C library or a
   large dependency for one file; Rust users give the arrays.
4. **The conversion is the reader's**: the class has C and n at 296 K, in the form of the water-vapour continuum.
5. **`vmr` stays an argument** of `cross_section`, although nothing depends on it, so that the arguments of the lines
   can be passed on.
6. **LBLRTM's weaker mixing at low pressure is not copied**: it is an approximation of its Voigt profile, not part of
   the model.

### Measured

- **The time.** CPU time of one thread, Fast tier, default build, from Python: HITRAN's O₂ lines of 12 950 to 13 170 cm⁻¹ on
  10⁵ points, and AER's CO₂ lines of 640 to 700 cm⁻¹, most of them mixed, on 6000 points from 655 to 685 cm⁻¹, at four
  conditions; the lowest of twelve calls in four runs, part 3 (`77fc808`) and this branch alternating, on an Intel i9-7920X
  (2026-12-24) that was **busy with other work**, so these are less certain than the tables of parts 1 and 2:

  | | O₂: part 3 | this branch | tapered | CO₂: part 3 | this branch | tapered |
  |---|---|---|---|---|---|---|
  | values | 0.054 s | 0.053 s | 0.114 s | 1.00 s | 1.02 s | 1.33 s |
  | with three derivatives | 0.206 s | 0.215 s | 0.405 s | 3.73 s | 3.78 s | 5.64 s |
  | adjoint | 0.177 s | 0.178 s | 0.263 s | 2.35 s | 2.31 s | 3.29 s |

  Without the option nothing is slower beyond the scatter. The taper costs 30 to 50 % on mixed lines, which is what it is for, and
  a factor of 1.5 to 2.1 on lines without mixing, which then take the mixed lines' path. `cargo bench` has the rows
  `o2_taper` for a quiet machine.
- **The continuum**: 20 ns per value and 35 ns with the three state derivatives, on one thread.
- **Results without the option are bitwise those of part 3**: values, state and line-field derivatives and the adjoint, both tiers,
  with mixing, with the pedestals subtracted and without either, on HITRAN's O₂, CO₂ and H₂O lines and AER's CO₂ lines; and
  so is the water-vapour continuum.

### Later

- **A warning for a CO₂ continuum added to lines that are not tapered** would need an object that holds both.
- **The Python reader** takes one file, of one project. If AER publishes CO₂'s coefficients as it does those of water vapour, read
  that instead.
- **MT_CKD's O₃, O₂ and N₂ continua** are in the same file. O₂ and N₂: part 8.

## Part 5: the lines of LBLRTM

Follows `docs/plans/2026-12-24-phase-2-part5-lblrtm-lines.md`. The formulas are in `docs/theory/cross-sections.md`; which options each
molecule needs, how close the results are to LBLRTM's and what is missing, in `docs/theory/lblrtm.md`.

### Spec changes

- **§5.2, §6.4 and §7.1** of `docs/specs/2026-10-14-absrbrs-design.md`: new options `Options::van_vleck_huber` and `Options::self_in_air`, with the
  same names in Python.
- **§6.4**: `subtract_pedestal` works with line mixing (part 2 made it an error, since the formula did not say what the pedestal
  of L is).
- **§8.1**: the Arb cross sections cover the three.

### Decisions

1. **The options stay separate**, one for each thing they change, and off by default. One switch for "LBLRTM" would have to know the
   molecules, and hide that CO₂'s lines are treated in another way. The documentation has the table.
2. **R(ν)/R(ν₀) and the mirror image are one option**, the Van Vleck–Huber shape: LBLRTM has both, and each alone is not a
   known line shape. The image was not in what was agreed; it is 66 % of a line's absorption at worst, so the comparison at low wavenumbers
   fails without it.
3. **Negative wavenumbers are an error with that option.** The shape is even in ν, so they have no use, and the default allows them.
4. **The share of air is given as other pressures** (p_self < 0 below the share) to an unchanged line state, instead of widths changed when the
   calculator is built: the derivatives with respect to γ_air and γ_self then stay those of the fields in the list.
5. **A negative width is an error, for the lines that reach the grid only.** O₂'s lines above 44 000 cm⁻¹ have γ_air = 0 in AER's file (0.04 in
   HITRAN's, with γ_self of 0.19 and more), and a user who loads the whole file for another band should not have to remove them.
6. **LBLRTM's weaker mixing at low pressure is still not copied** (part 4, decision 6). It is now known to be larger in the O₂ A band
   than for CO₂: about half at 200 hPa.
7. **Speed-dependent widths are left out**, as in LBLRTM.

### Measured

- **The time.** CPU time of one thread, Fast tier, default build, from Python, at four conditions, with AER's lines: O₂ from 12 950 to
  13 170 cm⁻¹ on 10⁵ points, CH₄ (partly mixed) from 1290 to 1310 cm⁻¹ on 4000 points, and O₂ from 0 to 100 cm⁻¹ on 2 × 10⁴; the lower of two runs of
  seven calls on an Intel i9-7920X (2026-12-24) that was busy with other work:

  | | O₂ A band: no option | pedestals | and Van Vleck–Huber | CH₄: no option | pedestals | and V.V.H. | O₂ 0–100: no option | pedestals | and V.V.H. |
  |---|---|---|---|---|---|---|---|---|---|
  | values | 0.071 s | 0.097 s | 0.098 s | 0.36 s | 0.39 s | 0.42 s | 0.23 s | 0.28 s | 0.40 s |
  | with three derivatives | 0.23 s | 0.36 s | 0.37 s | 1.40 s | 1.63 s | 1.70 s | 1.08 s | 1.31 s | 1.79 s |
  | adjoint | 0.17 s | 0.26 s | 0.35 s | 1.18 s | 1.25 s | 1.70 s | 0.86 s | 0.91 s | 1.65 s |

  The Van Vleck–Huber shape costs the images (the lines below 25 cm⁻¹, twice), nothing measurable otherwise in the forward calls, and about 40 % in the
  adjoint, which needs σ for the temperature. `self_in_air` costs nothing measurable. In the first column of the A band the pedestals cost more than in
  part 2's table because AER's lines there are mixed.
- **Results without the options are bitwise those of `main`** (`7e4d66c`): values, state and line-field derivatives and the adjoint, both tiers,
  plain, mixed, with the pedestals subtracted and tapered, on HITRAN's O₂, CO₂ and H₂O lines and AER's CO₂ lines; and so is the
  water-vapour continuum. The timings of `speed.py`'s cases of part 4 are within 2 % of `main`'s, or faster.
- **Against LBLRTM**: the tables in `docs/theory/lblrtm.md` and `docs/theory/continuum.md`.

### Later, for parity with LBLRTM

- **Tabulated cross sections** (`.xsc`) for the CFCs and other heavy molecules: part 6.
- **MT_CKD's O₃, O₂ and N₂ continua.** O₂ and N₂: part 8. O₃'s, and O₂'s above 36 000 cm⁻¹, are not in absrbrs in any form.
- **Species-specific broadening**, for example by H₂O, and **non-LTE** populations, if wanted.

## Part 6: tabulated cross sections

Follows `docs/plans/2026-12-25-phase-2-part6-tabulated.md`. The interpolation, its error, the rules of the readers and the comparison with
LBLRTM are in `docs/theory/tabulated.md`.

### Spec changes

- **New** in `docs/specs/2026-10-14-absrbrs-design.md`'s terms: `absrbrs::tabulated` (`CrossSectionTable`, `CrossSectionDataSet`),
  `absrbrs::io::read_hitran_xsc` and `read_lblrtm_xs`, `absrbrs.CrossSectionTable` and `absrbrs.StateGradient`. The spec had no tabulated
  cross sections.

### Decisions

1. **Different experiments are not mixed unasked.** HITRAN's website offers all of a molecule's files together, and for most of the CFCs they
   are of several experiments. The reader stops and names them. It does not choose: which one is best is not in the files.
2. **Pressures in Pa** in the API and the data sets, as everywhere in absrbrs, although the files have torr; the cross sections in the data sets
   keep the files' cm², as the coefficients of collision-induced absorption do.
3. **ln(p + 1 torr) and linear in T**, by the experiment in the plan. The offset is a constant, not an option.
4. **Linear beyond the temperatures, with a limit**, unlike collision-induced absorption, which is constant beyond its data. The hot bands of heavy molecules make σ
   change by up to 8 % in 10 K, and the atmosphere is often colder than the data.
5. **Temperatures less than 3 K apart are one**, if their pressures differ. The files have no nominal temperature.
6. **`vmr` stays an argument** although nothing depends on it, as for the CO₂ continuum.
7. **The adjoint is there from the start**, for the state only. The code for it takes any table (`continuum::state_vjp`), so the continua and
   collision-induced absorption can have it with a few lines each.
8. **LBLRTM's broadening of the tables is not copied**, nor its smoothing over neighbouring points. (The broadening came with part 7.)

### Measured

- **Speed**: 20 to 28 ns per value, 33 to 48 ns with the three state derivatives and 16 to 29 ns for the adjoint, in CPU time of one thread (Python, default
  build, an Intel i9-7920X that was busy with other work), for LBLRTM's CFC-11 and SF₆ and a made-up band of 30 data sets. LBLRTM's tables of
  CFC-11 (12 files) are read in 3 ms.
- **All 43 molecules of LBLRTM's index** are read. The tables have headers with fields that touch, are shifted or have a space inside a number, one with HITRAN's layout, and
  one file that ends with a DOS end-of-file mark.
- **Against LBLRTM 12.17**: the figures in `docs/theory/tabulated.md`. Of the 43 molecules it rejects five by name, and a sixth's band
  above 3881 cm⁻¹ (CH₃CN) for a shifted header.
- **Collision-induced absorption is bitwise unchanged** (values and derivatives, 29 files) by the code that it now shares with the tables
  (`continuum::piecewise`).
- **HITRAN's own files are little tested**: its downloads need an account, so only one real file was at hand (HCFC-124 at 287 K). The format of the
  others is from HITRAN's definition, and what a series contains from its public list of the data sets.

### Later

- **Broadening a table that was measured at a low pressure**: part 7.
- **The adjoint for the continua and collision-induced absorption** (decision 7).
- **For sasktran2**, which will use absrbrs: its reader takes the two nearest temperatures from all the bands of a gas together, so it is wrong
  for the 21 of LBLRTM's gases that have several bands, and it compares torr with Pa. Both go away with this one.
- **Species-specific broadening, MT_CKD's O₃ continuum, and non-LTE**: as in part 5. (Its O₂ and N₂: part 8.) Non-LTE stays in sasktran2.

## Part 7: tabulated cross sections above their pressures

Follows `docs/plans/2026-12-25-phase-2-part7-table-broadening.md`. What it does and what it is worth are in `docs/theory/tabulated.md`, "Above the highest
pressure".

### Spec changes

- **New**: `CrossSectionTable::with_broadening`, `gamma_air` and `n_air`, in Rust and Python. σ above the highest pressure of a temperature is no longer constant
  (part 6), unless `gamma_air` is 0.

### Decisions

1. **On by default**, although the width is a guess: without it the error is about ten times larger (46 % rms against 5 % in the mean over seven molecules, 100 to
   760 torr, 296 and 220 K).
2. **0.08 cm⁻¹/atm and n = 0.75.** 0.1 fits the seven molecules slightly better (4.0 % against 5.2 %). 0.08 is what LBLRTM's convolution amounts to near 296 K, so the two
   agree for the molecules that both have.
3. **From the highest pressure on, without a threshold**, unlike LBLRTM, which mostly starts between 200 and 500 hPa.
4. **One width for all bands of a table.** Bands that need different ones go into different tables.
5. **The width follows T without a limit**, also where σ itself stays constant beyond the temperatures of the data.
6. **An own Fourier transform** instead of `rustfft`: 40 lines, and the convolution is a small part of a call.
7. **What the tiles of a condition share** is made by `continuum::cross_sections` on first use and dropped after the last tile. The continua and collision-induced
   absorption pass their condition through it.

### Measured

- **Against LBLRTM 12.17** at 500 hPa and 1 atm, for CFC-11, CFC-12 and CCl₄ at 203 to 273 K: 0.5 to 2.6 % rms, against 2 to 29 % with the broadening off.
- **Speed**: 0.34 ms per condition more for LBLRTM's CFC-11 on a busy Intel i9-7920X (two data sets of 2023 points), once per condition whatever the
  grid. Where nothing is broadened, as in part 6.
- **The integral over a table** changes by at most 1.3 × 10⁻³ in the test with the seven molecules, when the table ends in the band's wings.

### Later

- **Broadening within a series by the molecule's own width**, if a caller gives it: closer than the interpolation in a test, but it needs a rule for how to join the
  two tables.
- **The mean width of molecules that are only in tables**, from the literature or from a fit to a series' own pressures.

## Part 8: MT_CKD's N₂ and O₂

Follows `docs/plans/2026-12-25-phase-2-part8-nitrogen-oxygen.md`. The use, the bands and the comparison are in `docs/theory/collision-induced.md`, "MT_CKD's N₂ and O₂".

### Spec changes

- **New**: `CollisionInducedAbsorption.from_mt_ckd` in Python, and `CollisionInducedAbsorption::with_pair` in Rust, public so that the binding can name the pair.

### Decisions

1. **No new kind of continuum.** Both are absorption by pairs, k(ν, T) ρ_A ρ_B, so the class of part 3 evaluates them, with its derivatives.
2. **Tabulated at 151 temperatures and a tenth of the file's spacing**, for the class is linear between its data. An exact evaluation would need cubics and exponentials in the core for at most
   4 × 10⁻⁴ of a peak, which is less than what LBLRTM's own interpolation does.
3. **A pair per call, or `air`.** H₂O is separate, because its VMR varies.
4. **Constants from LBLRTM's results, without attribution to papers.** Several look like published ones (the efficiency of O₂ at 4.3 µm, 1.294 − 0.4545 T/296, for example), but we could not
   confirm from which paper.
5. **O₂–O₂ from 9100 to 11 000 cm⁻¹ is left to HITRAN.** It is not in the file, and values read off LBLRTM's results would be AER's data.
6. **Only in Python**, like the CO₂ reader, whose file it is.

### Measured

- **Against LBLRTM 12.17**: the table in `docs/theory/collision-induced.md`.
- **Speed**: 18 to 82 ms to read a pair; 4 to 11 ms for 200 001 points at two conditions (an Intel i9-7920X, busy with other work).
- **HITRAN's collision-induced absorption and the water-vapour continuum are bitwise unchanged.**

### Later

- **The whole atmosphere against LBLRTM**, with all gases and continua together: part 9.
- **MT_CKD's O₃ continuum and O₂'s in the ultraviolet** are in the same file, and are not planned: sasktran2 has tables for them.

## Part 9: a whole atmosphere against LBLRTM

Follows `docs/plans/2026-12-25-phase-2-part9-whole-atmosphere.md`. The results are in `docs/theory/lblrtm.md`, "A whole atmosphere". No code changed.

### Found

- **Nothing is missing in the infrared.** From 10 to 3250 cm⁻¹ the fluxes at the top and at the surface agree with LBLRTM's to 0.004 W m⁻², and the brightness temperatures at
  the top to 0.013 to 0.026 K rms.
- **The largest differences, up to 1.1 K at 667 cm⁻¹, are LBLRTM's reduction of the line mixing at low pressure.** absrbrs keeps the first-order formula. This is a decision to look at again if results must
  match those of LBLRTM there.
- **LBLRTM counts argon as N₂** in the column of its N₂ continuum. Documented; it needs no code.
- **Atomic oxygen has no partition function** in TIPS-2021. Documented with a table that the user can pass.
- **HITRAN's tables for N₂ and O₂** are as good as MT_CKD's for the fluxes (0.05 W m⁻²), but not below 250 cm⁻¹ at the top (0.8 K).
- **Species-specific broadening is worth 0.003 K rms** in the most humid of the atmospheres, so it is not needed for parity.

### Later

- **MT_CKD's O₃ continuum** begins at 9000 cm⁻¹ and is what is missing in the near infrared. It is in the file that absrbrs reads MT_CKD's CO₂, N₂ and O₂ from.
- **A partition function for atomic oxygen** could be built in, for the thermosphere.
- **The comparison is not in the repository.** It needs LBLRTM, LNFL and AER's line file, and an hour or two of computing.

## Part 10: interpolated wings

Follows `docs/plans/2026-12-25-phase-2-part10-interpolated-wings.md`. The method and its errors are in
`docs/theory/cross-sections.md`, "Interpolated wings"; the Fast tier's new forms are in `docs/theory/faddeeva.md`.

### Spec changes

- **New**: `Options::interpolate_wings`, on by default, in Rust and Python.
- **A value depends on the rest of the grid**, within the tier's bounds. Until now a slice of a grid gave the same bits as the whole; now only `interpolate_wings=False` does. The bits still do not depend on the
  number of threads or on the entry point.
- **The reference data lose the 24-term coefficients of Weideman's approximation**, which no code uses any more.
- **The Fast tier's kernel** outside the bands of the continued fraction is no longer the one that phase 0 chose. The bounds are the same.

### Decisions

1. **An own method**, from the smoothness of the profile and the known ways to sum over many sources (cells, Chebyshev nodes, series about a common centre). LBLRTM's source was not read.
2. **On by default.** Its error is below that of the Fast kernel on the Fast tier, and at the rounding level on the Accurate one. Off, it would leave the default 5 to 20 times slower than it need be.
3. **The window stays sharp and the same**, line by line: the leaves that its ends cut are evaluated at their points.
4. **The profile layer evaluates a line's nodes as it would a grid**, so every option has one implementation. Only the series needed its own, checked against the profile.
5. **The adjoint is the transpose of the interpolated derivatives**, not of the direct ones, so that a gradient test closes to rounding.
6. **The line-parameter block stays direct**: its output has a value for each line and point.
7. **No SIMD intrinsics and no `unsafe`**: loops that the compiler vectorises, checked by `tools/check_vectorised.py`.

### Measured

One thread of an Intel i9-7920X without other work, x86-64-v3 build, unless noted.

- **Against LBLRTM 12.17**, the Fast tier, optical depths of 39 layers with all of LBLRTM's molecules, CPU seconds, both with the sum over the molecules and without reading the lines:

  | Band (cm⁻¹) | LBLRTM | absrbrs | Direct sum (main), σ only |
  |---|---|---|---|
  | 650–700 | 23.3 | 7.0 | 361.6 |
  | 1200–1250 | 6.4 | 5.9 | 204.9 |
  | 2200–2250 | 5.0 | 2.8 | 61.7 |

  With the derivatives with respect to T, p and VMR, which LBLRTM's run does not have, σ takes 16.8, 14.8 and 6.2 s.
- **The agreement with LBLRTM is that of the direct sum**: over four whole atmospheres, 10 to 3250 cm⁻¹, the interpolation changes the vertical optical depths by at most 7.4 × 10⁻⁷ of
  themselves, the fluxes at the top and at the surface by less than 10⁻⁶ W m⁻² and the brightness temperatures by at most 10⁻⁵ K.
- **Against main**, `benches/engine.rs`: 5.5 to 5.9 times as fast for O₂ and 15.6 times for CO₂ (values and forward derivatives), 11.5 and 23.6 times for the adjoint. On 8 threads 2.4 to 5.5
  times for O₂ and 11 to 22 times for CO₂.
- **Against sasktran2**: `docs/validation/comparison.md`.
- **Errors**: the tables in `docs/theory/cross-sections.md` and `docs/theory/faddeeva.md`. The Fast tier's derivatives are less accurate than before, within their bound of 10⁻⁵: 3.3 × 10⁻⁷ to
  1.5 × 10⁻⁶ of the peak in the comparison with HAPI's lines, where they were 0.5 to 3.1 × 10⁻⁷. Its σ is slightly better, 1.9 to 3.5 × 10⁻⁷ against 4.6 to 4.7 × 10⁻⁷.
- **Fuzzing**: 84 000 made-up cases with the interpolation forced on. Without mixing all are within the bounds. With mixing at high pressures or extrapolated coefficients the Fast tier's error reaches
  4 × 10⁻⁶, as that of the direct sum does, and the Accurate tier's 2.4 × 10⁻¹³. It also found that lines in a gap of the grid, or wider than the cells, lost up to two digits on the Accurate tier, because
  the places of the nodes were rounded relative to a far point or to ν. They are now relative to a grid point near the line.
- **The direct sum of the Accurate tier is bitwise that of main**, on the baseline and with x86-64-v3.

### Later

- **The derivatives of the combined call** (state and line parameters together) evaluate the lines with parameters twice, once for σ and once for their block.
- **Several conditions in one pass.** The cells and the lists of a call do not depend on the condition, except through the shift and the width of the core, and could be shared.
- **The continua and collision-induced absorption are now up to 6 % of a band's time**, and the tables up to 8 %.

## Part 11: the CPU's instructions, found at run time

Follows `docs/plans/2026-12-26-phase-2-part11-cpu-detection.md`. The rules for the code of the hot loops are in `CONTRIBUTING.md`, "Keeping the hot loops vectorised".

### Spec changes

- **§4, safety**: `#![deny(unsafe_code)]` instead of `#![forbid(unsafe_code)]`, with one exception: the macro `cpu_fn!`, which calls a function compiled for AVX2 and FMA after it has found that the CPU has them. This
  replaces decision 7 of part 10 where it says that there is no `unsafe`, and what `docs/specs/2026-11-12-phase-1d-part2-design.md` says about dispatch at run time. There are still no SIMD intrinsics.
- **The last bits of a plain x86-64 build depend on the CPU**: with AVX2 and FMA they are those of an x86-64-v3 build, without them those of the baseline, as before. On one machine they are the same from run
  to run, for any number of threads.
- **`Condition` is `#[non_exhaustive]`.** `Condition::new` makes one, and its fields stay public.

### Decisions

1. **FMA as well as AVX2.** AVX2 alone would have kept the baseline's bits, but is worth 1.4 times instead of 1.5 to 1.6.
2. **No AVX-512.** It would be a third copy of every loop. Not measured.
3. **The wheels stay x86-64-v3.** They are 6 to 8 % faster than a plain build for the values and 2 to 4 % with the derivatives. A plain wheel would run on older CPUs too, without the check at the import: possible now, if wanted.
4. **No choice for the user**, neither an option nor an environment variable: `--cfg absrbrs_target_only` is for tests.

### Measured

One thread of an Intel i9-7920X, the Fast tier, σ for 39 layers with all of LBLRTM's molecules, as in part 10, in s:

| Band (cm⁻¹) | Outputs | Plain build, before | Plain build, now | x86-64-v3 |
|---|---|---|---|---|
| 650–700 | σ | 9.9 | 6.5 | 6.0 |
| 1200–1250 | σ | 8.4 | 5.4 | 5.0 |
| 2200–2250 | σ | 3.9 | 2.5 | 2.3 |
| 650–700 | σ, ∂T, ∂p, ∂VMR | 27.7 | 16.4 | 15.9 |
| 1200–1250 | σ, ∂T, ∂p, ∂VMR | 23.4 | 13.8 | 13.4 |
| 2200–2250 | σ, ∂T, ∂p, ∂VMR | 10.3 | 5.9 | 5.8 |

- **The x86-64-v3 build is as fast as before**, and so is a plain build on a CPU without AVX2 (`--cfg absrbrs_target_only`).
- **On aarch64**, where nothing was to change, the loop for the values near a line's centre stopped vectorising when its closures became loops. `tools/check_vectorised.py` found it, and now also finds a form's loop
  that is missing altogether. Not timed on aarch64: its loops have the same number of packed divisions as before.
- **The values of an x86-64-v3 build on a coarse grid** (sasktran2's comparison, `benchmarks/sasktran2_speed.py`) had become up to 7 % slower, with the loops of all ranges in one function. The loops of one range are now a
  function by itself, and the last block of a range is a whole one. The times are again those of before.
- **Bits**: the kernel, σ, the state Jacobian, the line block and the adjoint, on both tiers, with and without interpolated wings, are those of main for the baseline and for x86-64-v3.

### Later

- **The exponentials of each line and layer** are scalar in every build. Several at a time would save about a tenth of the time.
