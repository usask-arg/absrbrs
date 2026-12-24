"""Line mixing: absrbrs against the independent sum and sasktran2, on AER's line files.

AER's line files (https://github.com/AER-RC/AER_Line_File) come with first-order mixing
coefficients, which HITRAN's 160-character records do not have. Their licence limits their use and
redistribution, so they are never committed or downloaded here: the comparison reads the
user's own copy, and the tests use made-up records in the same format.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import absrbrs as ab

from . import codes, direct
from .bands import Band
from .codes import STATE
from .compare import of_peak, strong_relative
from .hitran import MARGIN

BANDS = (
    Band("O2", 1.6, 2.4, 0.2095),  # the 60 GHz band
    Band("CO2", 715.0, 745.0, 4e-4),  # Q branches near 14 µm
    Band("CH4", 1_300.0, 1_310.0, 1.9e-6),  # the Q branch of the ν₄ band
)

# Off the coefficients' nodes (200, 250, 296 and 340 K), where ∂σ/∂T has a step and each code
# takes one side of it. Above 250 K, because sasktran2 loses the sign of Y at 200 K.
TEMPERATURE = np.array([290.0, 270.0, 255.0, 265.0])  # K
PRESSURE = np.array([101_325.0, 30_000.0, 5_000.0, 100.0])  # Pa

BOUNDS = {
    # absrbrs against the independent sum, of peak: σ can pass through zero with mixing.
    "accurate_of_peak": 1e-12,
    "fast_of_peak": 1e-6,
    "accurate_derivatives_of_peak": 1e-11,
    "fast_derivatives_of_peak": 1e-5,
    # sasktran2: a few times the differences explained in docs/validation/comparison.md. At
    # 1 atm its Lorentzian (1e-4 too small) reaches the peak of a line without mixing.
    "sasktran2_of_peak": 1e-4,
    "sasktran2_strong_relative": 3e-3,
    "sasktran2_temperature_of_peak": 2e-4,
    "sasktran2_pressure_of_peak": 2e-4,
}
"""The largest allowed value of each metric, for every band and condition."""


def line_file(directory: Path, molecule: str) -> Path:
    """The file of ``molecule`` in an AER release: ``line_files_By_Molecule/02_CO2/02_CO2``."""
    folders = sorted((directory / "line_files_By_Molecule").glob(f"[0-9][0-9]_{molecule}"))
    if len(folders) != 1:
        raise FileNotFoundError(f"no line file of {molecule} in {directory}")
    return folders[0] / folders[0].name


def measure(directory: Path, band: Band, points: int) -> dict:
    """Every metric of one band: a list with one number per condition."""
    grid = band.grid(points)
    t, p = TEMPERATURE, PRESSURE
    vmr = np.full(len(t), band.vmr)
    lines = ab.LineList.from_aer(line_file(directory, band.molecule)).select(
        wavenumber=(band.low - MARGIN, band.high + MARGIN)
    )
    mixed = np.any((lines.mixing_y != 0.0) | (lines.mixing_g != 0.0), axis=1)

    exact, exact_jacobian = codes.direct_sum(lines, grid, t, p, vmr, direct.ABSRBRS)
    accurate = codes.absrbrs(lines, grid, t, p, vmr, tier="accurate", derivatives=STATE)
    fast = codes.absrbrs(lines, grid, t, p, vmr, tier="fast", derivatives=STATE)
    unmixed = codes.absrbrs(lines, grid, t, p, vmr, tier="accurate", line_mixing=False).values
    metrics = {"mixing_of_peak": of_peak(accurate.values, unmixed)}
    for tier, result in (("accurate", accurate), ("fast", fast)):
        metrics[f"{tier}_of_peak"] = of_peak(result.values, exact)
        metrics[f"{tier}_derivatives_of_peak"] = np.max(
            [of_peak(result.d(name), exact_jacobian[name]) for name in STATE], axis=0
        )

    # The last point is left out, as in the comparison on HITRAN's lines. sasktran2 replaces a
    # negative sum by zero, with zero derivatives.
    sasktran2, jacobian = codes.sasktran2(directory, band.molecule, grid, t, p, vmr, database="AER")
    positive = accurate.values[:, :-1] > 0.0
    exact_values = np.where(positive, accurate.values[:, :-1], 0.0)
    metrics |= {
        "sasktran2_of_peak": of_peak(sasktran2[:, :-1], exact_values),
        "sasktran2_strong_relative": strong_relative(sasktran2[:, :-1], exact_values),
        "negative_fraction": np.mean(~positive, axis=1),
    }
    for name in ("temperature", "pressure"):
        metrics[f"sasktran2_{name}_of_peak"] = of_peak(
            jacobian[name][:, :-1], np.where(positive, accurate.d(name)[:, :-1], 0.0)
        )
    return {
        "band": band.title,
        "vmr": band.vmr,
        "lines": len(lines),
        "mixed_lines": int(np.count_nonzero(mixed)),
        "points": points,
        "metrics": {name: [float(v) for v in values] for name, values in metrics.items()},
    }
