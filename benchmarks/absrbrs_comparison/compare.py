"""The measured differences of one band, and the bounds they must stay within.

absrbrs's Accurate tier is the side of absrbrs that HAPI and sasktran2 are compared with, so
that the differences are theirs; the error of the Fast tier is measured against the
independent sum, like that of the Accurate tier.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import absrbrs as ab

from . import codes, direct
from .bands import PRESSURE, TEMPERATURE, Band
from .codes import STATE
from .hitran import import_hapi

STRONG = 1e-3
"""The part of the spectrum called strong: σ of at least this fraction of the band's peak."""

BOUNDS = {
    # absrbrs against the independent sum: its tiers' targets, with room for SciPy's error.
    "accurate_relative": 1e-12,
    "fast_relative": 1e-6,
    "accurate_derivatives_of_peak": 1e-11,
    "fast_derivatives_of_peak": 1e-5,
    # The other codes: a few times the differences explained in docs/validation/comparison.md.
    "hapi_matched_relative": 3e-3,
    "hapi_matched_of_peak": 1e-4,
    "hapi_line_shape_relative": 3e-3,
    "hapi_constants_relative": 5e-4,
    "sasktran2_strong_relative": 3e-4,
    "sasktran2_of_peak": 1e-5,
    "sasktran2_constants_relative": 1e-5,
    "sasktran2_temperature_of_peak": 1e-5,
    "sasktran2_pressure_of_peak": 1e-5,
}
"""The largest allowed value of each metric, for every band and condition. The lines are
HITRAN's at run time, so the other codes' bounds leave room for a revision of its data. A
metric without a bound is only reported."""


def relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """max |a - b|/|b| over the grid, for each condition."""
    return np.max(np.abs(a - b) / np.abs(b), axis=1)


def of_peak(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """max |a - b| / max |b| over the grid, for each condition."""
    return np.max(np.abs(a - b), axis=1) / np.max(np.abs(b), axis=1)


def strong_relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """max |a - b|/|b| over the points where b is at least ``STRONG`` times its maximum."""
    strong = b >= STRONG * np.max(b, axis=1, keepdims=True)
    ratio = np.divide(np.abs(a - b), np.abs(b), out=np.zeros_like(b), where=strong)
    return np.max(ratio, axis=1)


def measure(directory: Path, band: Band, points: int) -> dict:
    """Every metric of one band: a list with one number per condition."""
    grid = band.grid(points)
    t, p = TEMPERATURE, PRESSURE
    vmr = np.full(len(t), band.vmr)
    lines = ab.LineList.from_hapi(directory, band.molecule)

    accurate = codes.absrbrs(lines, grid, t, p, vmr, tier="accurate", derivatives=STATE)
    fast = codes.absrbrs(lines, grid, t, p, vmr, tier="fast", derivatives=STATE)
    exact, exact_jacobian = codes.direct_sum(lines, grid, t, p, vmr, direct.ABSRBRS)
    metrics = {
        "accurate_relative": relative(accurate.values, exact),
        "fast_relative": relative(fast.values, exact),
    }
    for tier, result in (("accurate", accurate), ("fast", fast)):
        metrics[f"{tier}_derivatives_of_peak"] = np.max(
            [of_peak(result.d(name), exact_jacobian[name]) for name in STATE], axis=0
        )

    # HAPI has no self shift without a δ_self column: compared as it is, then with δ_self = 0
    # in absrbrs, which is the same convention.
    hapi = codes.hapi(directory, band.molecule, grid, t, p, vmr)
    no_self_shift = lines.with_column("delta_self", np.zeros(len(lines)))
    matched = codes.absrbrs(no_self_shift, grid, t, p, vmr, tier="accurate").values
    hapi_model, _ = codes.direct_sum(lines, grid, t, p, vmr, direct.HAPI)
    metrics |= {
        "hapi_relative": relative(hapi, accurate.values),
        "hapi_of_peak": of_peak(hapi, accurate.values),
        "hapi_matched_relative": relative(hapi, matched),
        "hapi_matched_of_peak": of_peak(hapi, matched),
        "hapi_line_shape_relative": relative(hapi, hapi_model),
        "hapi_constants_relative": relative(hapi_model, matched),
    }

    # sasktran2 evaluates a Lorentzian at the last point of the grid, whatever is there: that
    # point is reported on its own, and left out of the other metrics.
    sasktran2, jacobian = codes.sasktran2(directory, band.molecule, grid, t, p, vmr)
    sasktran2_model, _ = codes.direct_sum(lines, grid, t, p, vmr, direct.SASKTRAN2)
    values, exact_values = sasktran2[:, :-1], accurate.values[:, :-1]
    metrics |= {
        "sasktran2_relative": relative(values, exact_values),
        "sasktran2_strong_relative": strong_relative(values, exact_values),
        "sasktran2_of_peak": of_peak(values, exact_values),
        "sasktran2_line_shape_relative": relative(values, sasktran2_model[:, :-1]),
        "sasktran2_constants_relative": relative(sasktran2_model, accurate.values),
        "sasktran2_temperature_of_peak": of_peak(
            jacobian["temperature"][:, :-1], accurate.d("temperature")[:, :-1]
        ),
        "sasktran2_pressure_of_peak": of_peak(
            jacobian["pressure"][:, :-1], accurate.d("pressure")[:, :-1]
        ),
        "sasktran2_last_point_relative": relative(sasktran2[:, -1:], accurate.values[:, -1:]),
        # d(VMR σ)/dVMR = σ + VMR ∂σ/∂VMR; sasktran2's weighting function has the first term.
        "vmr_term_relative": np.max(
            np.abs(vmr[:, None] * accurate.d("vmr")) / accurate.values, axis=1
        ),
    }
    return {
        "band": band.title,
        "vmr": band.vmr,
        "lines": len(lines),
        "points": points,
        "partition_functions": partition_effect(lines),
        "metrics": {name: [float(v) for v in values] for name, values in metrics.items()},
    }


def partition_effect(lines: ab.LineList) -> float:
    """The largest relative change of a line strength, over 180-300 K and the isotopologues
    of ``lines``, from HAPI's default partition functions (TIPS-2025) in place of TIPS-2021.

    Each code is compared with TIPS-2021 here; HAPI and sasktran2 use HAPI's default.
    """
    q_hapi = import_hapi().partitionSum
    molecule = int(lines.molecule[0])
    largest = 0.0
    for isotopologue in np.unique(lines.isotopologue).tolist():
        ratios = [
            codes.partition(molecule, isotopologue, temperature)[0]
            / q_hapi(molecule, isotopologue, temperature)
            for temperature in (296.0, *np.arange(180.0, 301.0, 10.0).tolist())
        ]
        largest = max(largest, *(abs(r / ratios[0] - 1.0) for r in ratios))
    return largest


def failures(
    results: list[dict],
    bounds: dict[str, float] = BOUNDS,
    temperature: np.ndarray = TEMPERATURE,
    pressure: np.ndarray = PRESSURE,
) -> list[str]:
    """A message for every metric above its bound (or not a number)."""
    return [
        f"{result['band']}, T = {temperature[k]:g} K, p = {pressure[k]:g} Pa: "
        f"{name} = {value:.2e}, above {bound:.0e}"
        for result in results
        for name, bound in bounds.items()
        for k, value in enumerate(result["metrics"][name])
        if not value <= bound
    ]
