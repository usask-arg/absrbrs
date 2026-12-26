# Comparison with HAPI and sasktran2

This page compares absrbrs with two other line-by-line codes on real HITRAN lines:

- **HAPI** 1.3.0.0, HITRAN's own Python interface, with `absorptionCoefficient_Voigt`;
- **sasktran2** 2026.11.0, a radiative transfer model, with its line absorber.

With the same settings, the three codes agree to about 10⁻⁴ of the cross section, except
between the lines at very low pressure, where HAPI differs by up to 10⁻³ and sasktran2 by more.
These differences come from the other codes' approximations of the Voigt function and from
rounded physical constants: absrbrs itself agrees with an independent sum of the lines to its
own accuracy targets. With line mixing, on AER's lines, absrbrs and sasktran2 agree to 4 × 10⁻⁷ of the
peak or better above 250 K; below that, sasktran2 misreads some of the coefficients.

## What is compared

Three bands are computed at five conditions, from the surface (pressure broadening) to about
90 km (Doppler broadening), on 10 001 grid points each:

- the O₂ A band;
- the CO₂ bands at 1.6 µm;
- a part of the H₂O band at 1.4 µm, where self broadening is strong.

Every code reads the same lines and uses the same settings:

- a cutoff 25 cm⁻¹ from the line centre, with no other selection of the lines;
- absrbrs's partition functions (TIPS-2021), which HAPI and sasktran2 accept as an argument;
- the broadening of a mixture with the band's volume mixing ratio (VMR).

A fourth calculation tells the causes of a difference apart. It is a plain sum over the lines
with SciPy's Faddeeva function, and it can use the constants and conventions of any of the
three codes. A code against the sum with *its own* constants shows the error of its line shape;
two sums with *different* constants show the effect of the constants.

The tables give the largest difference over the grid, in one of two ways:

- **relative**: divided by the value at the same grid point;
- **of peak**: divided by the largest value in the band. It is used for the derivatives, which
  pass through zero.

## absrbrs

Both tiers against the independent sum, at the worst of the five conditions. The targets are
10⁻⁶ for the Fast tier's cross sections and 2 × 10⁻¹⁴ for the Accurate tier's Voigt function;
SciPy's own error is about 10⁻¹³. The derivatives are those with respect to temperature,
pressure and VMR, of peak.

```{include} comparison-absrbrs-table.md
```

The tables below compare the other codes with the Accurate tier.

## HAPI

Largest relative differences:

```{include} comparison-hapi-table.md
```

- **Self shifts.** HITRAN's standard tables have no pressure shift for collisions between the
  absorbing molecules (δ_self). HAPI then uses zero, while absrbrs and sasktran2 use the shift
  in air for the whole pressure, as HITRAN's
  [definition](https://hitran.org/docs/definitions-and-units/) of the shifted position does. This is the largest difference by far where the absorber is a
  large part of the air, as O₂ is: up to 7 % on the flanks of the lines. In absrbrs,
  `lines.with_column("delta_self", zeros)` gives HAPI's convention, and the "Same self shifts"
  column uses it.
- **Constants.** HAPI's second radiation constant, 1.43880 cm K, is 1.8 × 10⁻⁵ larger than the
  value from the exact SI constants. The effect on a line's strength grows with its lower-state
  energy and with the distance from 296 K, to about 10⁻⁴ here.
- **Line shape.** HAPI uses a simple rational form for |x| + y ≥ 15 (x and y are the distance
  from the line centre and the Lorentz width, in Doppler widths), with an error of 5 to
  8 × 10⁻⁵ where it starts. Below that it uses Weideman's method with 24 terms, whose relative
  error exceeds 10⁻³ in the far tails of a line at very low pressure.

## sasktran2

```{include} comparison-sasktran2-table.md
```

- **Line shape.** sasktran2 changes from its approximation of the Voigt function (J-pole) to a
  Lorentzian about 123 Doppler widths from the centre, where the Lorentzian is 10⁻⁴ too small.
  That sets most of the differences of about 7 × 10⁻⁵.
- **Low pressure.** The J-pole approximation has a small absolute error, so its relative error
  grows where the cross section is small. At 0.1 Pa it exceeds 1 % at 10 to 43 % of the grid
  points, all of them below about 2 × 10⁻⁶ of the band's peak, and it reaches about
  50 % in the weakest places. As a fraction of the peak, the differences stay below 10⁻⁷.
- **The last grid point.** On a uniform grid, sasktran2 always evaluates a Lorentzian at the
  last point. The value there is wrong when the point is within the core of a line, by up to
  100 % at low pressure. The other columns leave this point out.
- **The Gaussian branch.** sasktran2 has a branch for purely Doppler-broadened lines, but it is
  in practice never taken, because its test compares wavenumbers instead of distances from the line centre.
  The J-pole approximation is used instead.
- **Constants.** sasktran2's constants change the results by at most about 2 × 10⁻⁶.

## Differences that the settings hide

```{include} comparison-other-table.md
```

- **The derivative with respect to VMR.** An absorber's extinction is proportional to
  VMR · σ, so its derivative with respect to VMR is σ + VMR · ∂σ/∂VMR. The second term is the
  change of the line widths as self broadening replaces air broadening. sasktran2's weighting
  function has only the first term. The third column is the size of the second: up to 11 % for
  2 % of water vapour. absrbrs computes ∂σ/∂VMR.
- **Partition functions.** HAPI 1.3 and sasktran2 use the newer TIPS-2025 by default, and
  absrbrs uses TIPS-2021. The last column is the largest change of a line's strength between
  180 and 300 K when one replaces the other.

## Line mixing

HITRAN's 160-character records have no line-mixing coefficients, so this comparison uses AER's line
files (version 3.8.1), which absrbrs and sasktran2 read and HAPI does not. The three bands have
strong mixing: the 60 GHz band of O₂, two Q branches of CO₂ near 14 µm, and a Q branch of CH₄ at
7.7 µm. The independent sum has the mixing terms too. Every column is a fraction of the band's
peak, and "Effect of mixing" is the change of σ when the coefficients are used:

```{include} comparison-mixing-table.md
```

- **sasktran2** gives a line with coefficients the J-pole approximation at every distance, without the
  Lorentzian of the other lines. This is why the differences are smaller here than on HITRAN's
  lines.
- **Below 250 K, sasktran2 misreads the coefficient Y at 200 K.** Its reader starts one column too
  late and loses the minus sign, which affects half of the lines with mixing (134 034 of 269 503
  for CO₂). At 220 K and 1 atm its cross sections are then wrong by up to 22 % of the peak for O₂,
  15 % for CO₂ and 3 % for CH₄. When absrbrs is given the same wrong coefficients, the two agree to
  5 × 10⁻⁸. The table has no temperature below 250 K for this reason.
- **Outside the coefficients' temperatures** (200 to 340 K), sasktran2 keeps the end values, and absrbrs
  extends the last segment, as LBLRTM does.
- **Negative sums.** sasktran2 replaces them by zero, and absrbrs returns them. There is none in these
  three bands.

## Speed

### sasktran2

Seconds per call for 20 000 grid points and 51 atmospheric levels from 0 to 100 km, with
absrbrs's default (Fast) tier:

| Band (cm⁻¹) | Threads | Outputs | absrbrs, wheel | absrbrs, default build | sasktran2 |
|---|---|---|---|---|---|
| O₂ 12950–13170 | 1 | σ | 0.040 | 0.042 | 0.114 |
| O₂ 12950–13170 | 1 | σ, ∂T, ∂p | 0.092 | 0.094 | 0.293 |
| O₂ 12950–13170 | 1 | σ, ∂T, ∂p, ∂VMR | 0.109 | 0.111 | — |
| O₂ 12950–13170 | 8 | σ | 0.012 | 0.014 | 0.028 |
| O₂ 12950–13170 | 8 | σ, ∂T, ∂p | 0.034 | 0.036 | 0.071 |
| O₂ 12950–13170 | 8 | σ, ∂T, ∂p, ∂VMR | 0.042 | 0.040 | — |
| CO₂ 6170–6400 | 1 | σ | 0.65 | 0.67 | 1.68 |
| CO₂ 6170–6400 | 1 | σ, ∂T, ∂p | 1.24 | 1.25 | 5.58 |
| CO₂ 6170–6400 | 1 | σ, ∂T, ∂p, ∂VMR | 1.36 | 1.39 | — |
| CO₂ 6170–6400 | 8 | σ | 0.111 | 0.117 | 0.325 |
| CO₂ 6170–6400 | 8 | σ, ∂T, ∂p | 0.214 | 0.215 | 0.885 |
| CO₂ 6170–6400 | 8 | σ, ∂T, ∂p, ∂VMR | 0.237 | 0.233 | — |

- **Wheel** is a build for x86-64-v3 (AVX2 and FMA), as the wheels will be. It is 2.1 to 4.5 times
  as fast as sasktran2.
- **Default build** is what `pip install` makes from the source without options (see
  {doc}`/installation`). It finds AVX2 and FMA at run time, and is 2.0 to 4.5 times as fast as
  sasktran2 on a CPU that has them. Without them one thread takes 1.6 to 1.9 times as long.
- sasktran2 has no ∂σ/∂VMR to time.
- This grid is coarse (0.011 cm⁻¹), so the interpolated wings save little here compared with a grid that resolves the lines at
  low pressure, as LBLRTM's below.

The times are from an Intel i9-7920X (12 cores) on 2026-12-26, with sasktran2's wheel from PyPI.
Each is the faster of two processes (of four for sasktran2), which each time two calls after a warm-up call, run while
other programs used fewer than two cores.

### LBLRTM

CPU seconds of one thread for the monochromatic optical depths of a whole atmosphere (U.S. Standard, 0 to 80 km), in bands of 50 cm⁻¹, with the lines of 21 to 27 molecules, nine molecules from
LBLRTM's tables, and the continua. No radiances are computed. Both codes get the same 39 layers, each with its mean pressure and temperature and its columns, which LBLRTM had computed
beforehand. absrbrs computes σ of each molecule on the grid that LBLRTM chooses for the layer, with the options that reproduce LBLRTM
({doc}`/theory/lblrtm`), and the sum of σ times the columns:

| Band (cm⁻¹) | Lines | Points, all layers | LBLRTM | absrbrs | LBLRTM / absrbrs | absrbrs with ∂T, ∂p, ∂VMR |
|---|---|---|---|---|---|---|
| 650–700 | 156 718 | 6 052 757 | 23.3 | 7.0 | 3.3 | 17.1 |
| 1200–1250 | 151 211 | 3 611 347 | 6.4 | 5.9 | 1.1 | 15.0 |
| 2200–2250 | 62 506 | 2 163 677 | 5.0 | 2.8 | 1.8 | 6.3 |

- **Without interpolated wings**, absrbrs takes 362, 205 and 62 s.
- LBLRTM computes no derivatives here. absrbrs gives the three for the σ of every molecule; what it takes to sum them is not included.
- LBLRTM's times include reading its binary line file and writing 17 to 49 MB of optical depths. absrbrs's leave out reading the lines, which takes 2.4 s from AER's text files, once for all calls.
- LBLRTM 12.17 was built with its own makefile (`linuxGNUdbl`), in double precision, and ran without its rejection of weak lines. absrbrs's build is the wheel's. The times are from
  the same processor on 2026-12-25, each the faster of two runs, which differ by at most 2 %.

The interpolation does not change how well the two agree. For four atmospheres from 10 to 3250 cm⁻¹ (tropical, midlatitude summer, U.S. Standard, subarctic winter) it changes the vertical optical depths by at most
7.4 × 10⁻⁷ of themselves and the brightness temperatures at the top by at most 10⁻⁵ K.

LBLRTM is a black box here: absrbrs's method is its own ({doc}`/theory/cross-sections`, "Interpolated wings"), and LBLRTM's source was not read.

## Running it

The comparison is in `benchmarks/`, with the versions of both codes pinned. HITRAN's lines may
not be redistributed, so they are downloaded with HAPI at each run, or taken from HAPI tables
of your own with `--hitran DIR`:

```bash
cd benchmarks
uv run --locked python -m absrbrs_comparison      # accuracy, about 5 minutes
uv run --locked python sasktran2_speed.py         # speed
```

The comparison with line mixing needs your own copy of AER's line files, whose licence limits their
use (sasktran2 downloads one into its database directory):

```bash
uv run --locked python -m absrbrs_comparison --aer DIR   # DIR holds line_files_By_Molecule
```

A scheduled job runs the first two every week with HITRAN's current lines. It fails if a difference
exceeds its bound, and its summary shows the tables. The tables on this page are for the
lines that HITRAN served on 2026-12-25. {download}`comparison.json <data/comparison.json>` has every
number and the bounds, and {download}`comparison-mixing.json <data/comparison-mixing.json>` has
those of the line mixing.
