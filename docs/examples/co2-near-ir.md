---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# CO₂ at 1.6 µm and 2.0 µm

The CO₂ bands near 1.6 µm (the 30012 ← 00001 band, around 6 150 to 6 300 cm⁻¹) and 2.0 µm (the
20013 ← 00001 band, around 4 800 to 4 900 cm⁻¹) are the bands that satellites such as OCO-2
and GOSAT measure CO₂ columns in. This example computes their cross sections at the surface and
in the upper troposphere, their derivatives with respect to pressure and the CO₂ volume mixing
ratio (VMR), and the same results as an `xarray.Dataset`.

Cross sections σ are in m²/molecule and wavenumbers ν in cm⁻¹ (see {doc}`../conventions`).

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

## The lines and the conditions

The lines come from [HITRAN](https://hitran.org), downloaded with HAPI when this page was
built: every CO₂ isotopologue, from 25 cm⁻¹ (the default cutoff) below each band's window to
25 cm⁻¹ above it.

```{code-cell} ipython3
BANDS = {"1.6 µm": (6150, 6300), "2.0 µm": (4800, 4900)}
CUTOFF = 25  # cm^-1, the default
lines = {
    band: _hitran.lines("CO2", low - CUTOFF, high + CUTOFF) for band, (low, high) in BANDS.items()
}
for band, band_lines in lines.items():
    isotopologues, counts = np.unique(band_lines.isotopologue, return_counts=True)
    per_isotopologue = ", ".join(
        f"{i}: {n}" for i, n in zip(isotopologues.tolist(), counts.tolist())
    )
    print(f"{band}: {len(band_lines)} lines; per isotopologue {per_isotopologue}")
```

Two levels of the U.S. Standard Atmosphere, 1976 (NOAA, NASA and USAF, 1976): the surface and
10 km, in the upper troposphere. The CO₂ VMR is 420 ppm at both.

```{code-cell} ipython3
LEVELS = ["surface", "10 km"]
TEMPERATURE = np.array([288.15, 223.25])  # K
PRESSURE = np.array([101325.0, 26500.0])  # Pa
VMR_CO2 = 420e-6

STEP = 0.002  # cm^-1
grids = {
    band: np.linspace(low, high, round((high - low) / STEP) + 1)
    for band, (low, high) in BANDS.items()
}
sigma = {
    band: ab.cross_section(
        lines[band],
        wavenumber=grids[band],
        temperature=TEMPERATURE,
        pressure=PRESSURE,
        vmr=VMR_CO2,
        derivatives=["pressure", "vmr"],
        num_threads=THREADS,
    )
    for band in BANDS
}
sigma
```

## The two bands

```{code-cell} ipython3
def wavelength_axis(ax):
    """Add a top axis in vacuum wavelength, µm (10⁴/ν)."""

    def convert(x):
        with np.errstate(divide="ignore"):
            return 1e4 / np.asarray(x, dtype=float)

    ax.secondary_xaxis("top", functions=(convert, convert)).set_xlabel(
        "Vacuum wavelength (µm)"
    )


LEGEND = {"1.6 µm": "upper right", "2.0 µm": "lower right"}  # clear of the lines
fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), layout="constrained")
for ax, (band, cs) in zip(axes, sigma.items(), strict=True):
    for k, level in enumerate(LEVELS):
        ax.semilogy(
            cs.wavenumber,
            cs.values[k],
            lw=0.5,
            color=f"C{k}",
            label=f"{level} ({TEMPERATURE[k]:.0f} K, {PRESSURE[k]:.0f} Pa)",
        )
    ax.set_xlim(*BANDS[band])
    ax.set_ylim(1e-30, None)
    ax.set_xlabel("Wavenumber (cm⁻¹)")
    ax.set_ylabel("σ (m²/molecule)")
    ax.set_title(f"{band} band", loc="left")
    ax.legend(loc=LEGEND[band], fontsize="small")
    wavelength_axis(ax)
```

Each band is a P and an R branch of evenly spaced lines either side of a gap at the band centre.
The 2.0 µm band is about 15 times stronger than the 1.6 µm band. At 10 km, at a quarter of the
surface pressure, the lines are narrower and taller, and the cross section between them falls
severalfold.

## The pressure and VMR derivatives

{meth}`absrbrs.CrossSection.d` gives each derivative requested. With the VMR held fixed, ∂σ/∂p
(m²/(molecule Pa)) is the change of the line shapes with the pressure: the lines broaden, so
their centres fall and their wings rise. The cross section is per molecule of CO₂, so the VMR
enters only through the collision partners: the Lorentz width is
γ = (p/p_ref)[(1 − x) γ_air + x γ_self], and ∂σ/∂x (m²/molecule) comes from the self-broadening
coefficient γ_self differing from γ_air. (The line data have no self shift, so it defaults to
the air shift and contributes nothing.)

To compare the two on the same footing, the figure shows p ∂σ/∂p and x ∂σ/∂x, the changes in σ
for a relative change in p or in x, at the surface, over four lines of the 1.6 µm R branch.

```{code-cell} ipython3
cs = sigma["1.6 µm"]
zoom = (cs.wavenumber >= 6236.8) & (cs.wavenumber <= 6242)
nu = cs.wavenumber[zoom]
surface = 0
p_dsigma_dp = PRESSURE[surface] * cs.d("pressure")[surface, zoom]
x_dsigma_dx = VMR_CO2 * cs.d("vmr")[surface, zoom]

fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, layout="constrained")
axes[0].plot(nu, cs.values[surface, zoom], color="C0")
axes[0].set_ylabel("σ (m²/molecule)")
axes[1].plot(nu, p_dsigma_dp, color="C1")
axes[1].set_ylabel("p ∂σ/∂p (m²/molecule)")
axes[2].plot(nu, x_dsigma_dx, color="C2")
axes[2].set_ylabel("x ∂σ/∂x (m²/molecule)")
for ax in axes[1:]:
    ax.axhline(0, color="0.5", lw=0.5)
axes[2].set_xlabel("Wavenumber (cm⁻¹)")
axes[2].set_xlim(nu[0], nu[-1])
axes[0].set_title("1.6 µm band, surface", loc="left");
```

At the line centres p ∂σ/∂p is close to −σ: a pressure-broadened peak is inversely
proportional to its width, which is proportional to the pressure. The two derivatives have the
same shape, because both act through the width, and the VMR term is about 10⁻⁴ of the pressure
term: x (γ_self − γ_air)/γ, for x = 420 ppm and γ_self about 1.35 γ_air.

```{code-cell} ipython3
for band, cs in sigma.items():
    for k, level in enumerate(LEVELS):
        vmr_term = np.max(np.abs(VMR_CO2 * cs.d("vmr")[k]))
        pressure_term = np.max(np.abs(PRESSURE[k] * cs.d("pressure")[k]))
        ratio = vmr_term / pressure_term
        print(f"{band}, {level}: max |x ∂σ/∂x| / max |p ∂σ/∂p| = {ratio:.1e}")
```

## As an xarray Dataset

{meth}`absrbrs.CrossSection.to_xarray` returns the cross sections and the state derivatives as
an `xarray.Dataset`, with the wavenumber, temperature, pressure and VMR as coordinates and the
units as attributes (it needs the `xarray` extra, `pip install 'absrbrs[xarray]'`).

```{code-cell} ipython3
ds = sigma["1.6 µm"].to_xarray().assign_coords(level=("condition", LEVELS))
print(ds)
```

xarray's plotting labels the axes from the coordinates and their units:

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
ds.cross_section.sel(wavenumber=slice(6230, 6250)).plot.line(
    ax=ax, x="wavenumber", hue="level", yscale="log", lw=0.8
)
ax.set_title("1.6 µm band, from the Dataset");
```

## References

The line data are from the HITRAN database, which asks its users to cite it: I. E. Gordon et
al. (2022), "The HITRAN2020 molecular spectroscopic database", or the paper of the edition
current at [hitran.org](https://hitran.org/cite/), and HAPI, R. V. Kochanov et al. (2016) (see
{doc}`../references`). The partition functions are TIPS-2021 (Gamache et al. 2021), built into
absrbrs. The atmosphere is the *U.S. Standard Atmosphere, 1976* (NOAA, NASA and USAF,
Washington, DC, 1976).
