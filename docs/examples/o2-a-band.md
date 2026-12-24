---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# The O₂ A-band

The oxygen A-band near 760 nm (about 12 990 to 13 170 cm⁻¹) is the b¹Σg⁺ ← X³Σg⁻ (0, 0)
band of O₂. Oxygen is well mixed, so the band's absorption measures the path length through
the atmosphere and the surface pressure, which makes it a standard band for cloud heights and
surface pressure from orbit. This example computes its cross sections through a standard
atmosphere, from the surface to 40 km, and turns them into a vertical optical depth.

Cross sections σ are in m²/molecule and wavenumbers ν in cm⁻¹, as everywhere in absrbrs (see
{doc}`../conventions`).

```{code-cell} ipython3
:tags: [remove-cell]

# Not shown: sharper figures, and no stderr from matplotlib if it builds its font cache (the
# build fails on any stderr output).
import logging

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
%config InlineBackend.figure_format = "retina"
```

```{code-cell} ipython3
import os

import matplotlib.pyplot as plt
import numpy as np

import _hitran
import absrbrs as ab

THREADS = min(os.cpu_count() or 1, ab.MAX_THREADS)
```

## The lines

The lines come from [HITRAN](https://hitran.org), downloaded with HAPI when this page was
built: every O₂ isotopologue, from 25 cm⁻¹ below to 25 cm⁻¹ above the window plotted here, so
that the lines just outside it contribute their wings (25 cm⁻¹ is the default cutoff). The
helper `_hitran.lines` (`docs/examples/_hitran.py`) fetches them and reads them with
{meth}`absrbrs.LineList.from_hapi`. The page shows the database as it was when the page was
built, and the counts per isotopologue make HITRAN's revisions visible: for this window,
hitran.org returned 1042 lines in October 2026 and 454 in November 2026, after a revision of
its O₂ data.

```{code-cell} ipython3
lines = _hitran.lines("O2", 12925, 13225)
isotopologues, counts = np.unique(lines.isotopologue, return_counts=True)
per_isotopologue = ", ".join(
    f"{i}: {n}" for i, n in zip(isotopologues.tolist(), counts.tolist())
)
print(f"{len(lines)} lines; per isotopologue {per_isotopologue}")
```

## A standard atmosphere

Temperatures and pressures from the U.S. Standard Atmosphere, 1976 (NOAA, NASA and USAF,
1976), at geometric altitudes every 2 km from the surface to 40 km. O₂ makes up 0.2095 of dry
air by volume.

```{code-cell} ipython3
# U.S. Standard Atmosphere, 1976: geometric altitude (km), temperature (K), pressure (Pa).
US_STANDARD_1976 = np.array(
    [
        (0, 288.15, 101325),
        (2, 275.15, 79501),
        (4, 262.17, 61660),
        (6, 249.19, 47218),
        (8, 236.22, 35652),
        (10, 223.25, 26500),
        (12, 216.65, 19399),
        (14, 216.65, 14170),
        (16, 216.65, 10353),
        (18, 216.65, 7565.2),
        (20, 216.65, 5529.3),
        (22, 218.57, 4047.5),
        (24, 220.56, 2971.7),
        (26, 222.54, 2188.4),
        (28, 224.53, 1616.2),
        (30, 226.51, 1197.0),
        (32, 228.49, 889.06),
        (34, 233.74, 663.41),
        (36, 239.28, 498.52),
        (38, 244.82, 377.14),
        (40, 250.35, 287.14),
    ]
)
altitude, temperature, pressure = US_STANDARD_1976.T
VMR_O2 = 0.2095
```

{class}`absrbrs.LineByLine` prepares the lines once; one call then evaluates every level. The
grid spacing, 0.002 cm⁻¹, resolves the narrowest lines: at 40 km their Doppler half-width is
about 0.013 cm⁻¹.

```{code-cell} ipython3
wavenumber = np.linspace(12950, 13200, 125_001)
fast = ab.LineByLine(lines)  # the Fast tier, the default
sigma = fast.cross_section(
    wavenumber=wavenumber,
    temperature=temperature,
    pressure=pressure,
    vmr=VMR_O2,
    num_threads=THREADS,
)
sigma
```

```{code-cell} ipython3
def wavelength_axis(ax):
    """Add a top axis in vacuum wavelength, nm (10⁷/ν)."""

    def convert(x):
        with np.errstate(divide="ignore"):
            return 1e7 / np.asarray(x, dtype=float)

    ax.secondary_xaxis("top", functions=(convert, convert)).set_xlabel(
        "Vacuum wavelength (nm)"
    )


shown = [0, 10, 20, 30, 40]  # km
levels = [int(np.flatnonzero(altitude == z)[0]) for z in shown]
colours = plt.cm.viridis(np.linspace(0, 0.9, len(levels)))

fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
# The highest level first, so that the broader lines of the lower levels are drawn over it.
for k, colour in reversed(list(zip(levels, colours, strict=True))):
    ax.semilogy(
        wavenumber,
        sigma.values[k],
        lw=0.5,
        color=colour,
        label=f"{altitude[k]:.0f} km ({temperature[k]:.0f} K, {pressure[k]:.4g} Pa)",
    )
ax.set_ylim(1e-31, 1e-25)
ax.set_xlim(wavenumber[0], wavenumber[-1])
ax.set_xlabel("Wavenumber (cm⁻¹)")
ax.set_ylabel("σ (m²/molecule)")
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[::-1], labels[::-1], loc="upper left", fontsize="small")
wavelength_axis(ax)
```

The P branch lies below the band origin near 13 122 cm⁻¹ and the R branch, with its head near
13 165 cm⁻¹, above it. Between the lines, the cross section falls by orders of magnitude from
the surface to 40 km: the wings come from pressure broadening, which scales with pressure.

## Pressure broadening

A zoom on two of the P-branch doublets. At the surface the Lorentz half-width (about
0.05 cm⁻¹, proportional to the pressure) dominates the Doppler half-width (about 0.014 cm⁻¹);
at 40 km the Lorentz half-width is about 1.6 × 10⁻⁴ cm⁻¹ and the lines are Doppler profiles,
narrower and taller for the same integrated intensity.

```{code-cell} ipython3
zoom = (wavenumber >= 13089) & (wavenumber <= 13103)

fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
for k, colour in zip(levels, colours, strict=True):
    label = f"{altitude[k]:.0f} km"
    top.plot(wavenumber[zoom], sigma.values[k, zoom], lw=1, color=colour, label=label)
    bottom.semilogy(wavenumber[zoom], sigma.values[k, zoom], lw=1, color=colour)
top.set_ylabel("σ (m²/molecule)")
top.legend(fontsize="small")
bottom.set_ylabel("σ (m²/molecule), log scale")
bottom.set_ylim(1e-30, None)
bottom.set_xlabel("Wavenumber (cm⁻¹)")
bottom.set_xlim(13089, 13103);
```

## The temperature derivative

Each cross section comes with its derivatives, here ∂σ/∂T at the surface, in
m²/(molecule K). The lines of low rotational quantum number weaken as the temperature rises
(their lower states empty), and those of high quantum number strengthen.

```{code-cell} ipython3
surface = fast.cross_section(
    wavenumber=wavenumber,
    temperature=temperature[0],
    pressure=pressure[0],
    vmr=VMR_O2,
    derivatives="temperature",
    num_threads=THREADS,
)
dsigma_dt = surface.d("temperature")

fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
top.plot(wavenumber, surface.values, lw=0.6, color="C0")
top.set_ylabel("σ (m²/molecule)")
top.set_title(f"Surface: {temperature[0]} K, {pressure[0]:.0f} Pa")
bottom.plot(wavenumber, dsigma_dt, lw=0.6, color="C3")
bottom.axhline(0, color="0.5", lw=0.5)
bottom.set_ylabel("∂σ/∂T (m²/(molecule K))")
bottom.set_xlabel("Wavenumber (cm⁻¹)")
bottom.set_xlim(wavenumber[0], wavenumber[-1]);
```

The derivative is analytic, not a finite difference. As a check, a central difference of the
Accurate tier, whose values are accurate enough for a step of 0.01 K (the Fast tier's errors of
up to 10⁻⁶ would dominate so small a difference), agrees with it to within the Fast tier's
accuracy:

```{code-cell} ipython3
accurate_tier = ab.LineByLine(lines, tier="accurate")
step = 0.01  # K
plus, minus = (
    accurate_tier.cross_section(
        wavenumber=wavenumber,
        temperature=temperature[0] + sign * step,
        pressure=pressure[0],
        vmr=VMR_O2,
        num_threads=THREADS,
    ).values
    for sign in (1, -1)
)
difference = (plus - minus) / (2 * step)
error = np.max(np.abs(difference - dsigma_dt)) / np.max(np.abs(dsigma_dt))
print(f"largest difference, relative to the largest |∂σ/∂T|: {error:.1e}")
```

## The Fast and Accurate tiers

The Fast tier (the default) evaluates the Faddeeva function to within 10⁻⁶ relative, and the
Accurate tier to near double precision (see {doc}`../theory/faddeeva`). Their cross sections
differ by less than 10⁻⁶ relative at every level and wavenumber. The figure shows the
largest difference over the five levels of the first figure.

```{code-cell} ipython3
accurate = accurate_tier.cross_section(
    wavenumber=wavenumber,
    temperature=temperature[levels],
    pressure=pressure[levels],
    vmr=VMR_O2,
    num_threads=THREADS,
)
relative = np.abs(sigma.values[levels] / accurate.values - 1).max(axis=0)
print(f"largest relative difference: {relative.max():.1e}")

fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
ax.semilogy(wavenumber, relative, lw=0.4, color="C0", label="largest over the levels")
ax.axhline(1e-6, color="k", ls="--", lw=1, label="10⁻⁶")
ax.set_ylim(1e-12, 1e-5)
ax.set_xlim(wavenumber[0], wavenumber[-1])
ax.set_xlabel("Wavenumber (cm⁻¹)")
ax.set_ylabel("|σ_Fast / σ_Accurate − 1|")
ax.legend(loc="lower left", fontsize="small")
wavelength_axis(ax)
```

## From cross sections to absorption

The absorption coefficient of a level is k = n · VMR · σ (m⁻¹), with the number density of air
n = p/(k_B T) (m⁻³). Summing k Δz over the 20 layers between the levels (the mean of each
layer's two levels, Δz = 2 km) gives the vertical optical depth τ(ν) from the surface to 40 km,
and exp(−τ) the transmittance of that path. The air above 40 km holds about 0.3 % of the
column (p/p₀ at 40 km) and is left out.

```{code-cell} ipython3
BOLTZMANN = 1.380649e-23  # J/K
number_density = pressure / (BOLTZMANN * temperature)  # m^-3
k = number_density[:, None] * VMR_O2 * sigma.values  # m^-1
dz = np.diff(altitude * 1e3)  # m
tau = np.sum(0.5 * (k[1:] + k[:-1]) * dz[:, None], axis=0)
print(f"largest optical depth: {tau.max():.0f}")

fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
top.semilogy(wavenumber, tau, lw=0.6, color="C0")
top.set_ylabel("Vertical optical depth τ")
top.set_ylim(1e-4, None)
bottom.plot(wavenumber, np.exp(-tau), lw=0.6, color="C0")
bottom.set_ylabel("Transmittance exp(−τ)")
bottom.set_xlabel("Wavenumber (cm⁻¹)")
bottom.set_xlim(wavenumber[0], wavenumber[-1])
wavelength_axis(top)
```

The strongest lines are saturated: no light passes vertically through the atmosphere at their
centres. This is a monochromatic, vertical path; a real instrument sees a slant path through
its instrument line shape. The lines used here have no line-mixing coefficients, and absrbrs has no
collision-induced absorption; both effects matter in the A-band at retrieval accuracy.

## References

The line data are from the HITRAN database, which asks its users to cite it: I. E. Gordon et
al. (2022), "The HITRAN2020 molecular spectroscopic database", or the paper of the edition
current at [hitran.org](https://hitran.org/cite/), and HAPI, R. V. Kochanov et al. (2016) (see
{doc}`../references`). The partition functions are TIPS-2021 (Gamache et al. 2021), built into
absrbrs. The atmosphere is the *U.S. Standard Atmosphere, 1976* (NOAA, NASA and USAF,
Washington, DC, 1976).
