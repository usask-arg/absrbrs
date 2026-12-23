"""The comparison's tables, in Markdown."""

from __future__ import annotations

import numpy as np

from . import aer
from .bands import PRESSURE, TEMPERATURE


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in lines) + "\n"


def _worst(result: dict, metric: str) -> str:
    return f"{max(result['metrics'][metric]):.1e}"


def _by_condition(
    results: list[dict],
    columns: dict[str, str],
    temperature: np.ndarray = TEMPERATURE,
    pressure: np.ndarray = PRESSURE,
) -> str:
    """One row per band and condition, one column per metric."""
    rows = [
        [result["band"], f"{t:g}", f"{p:,g}".replace(",", " ")]
        + [f"{result['metrics'][metric][k]:.1e}" for metric in columns.values()]
        for result in results
        for k, (t, p) in enumerate(zip(temperature.tolist(), pressure.tolist(), strict=True))
    ]
    return _table(["Band (cm⁻¹)", "T (K)", "p (Pa)", *columns], rows)


def absrbrs(results: list[dict]) -> str:
    """Both tiers against the independent sum: the worst condition of each band."""
    columns = {
        "Fast, σ": "fast_relative",
        "Fast, derivatives": "fast_derivatives_of_peak",
        "Accurate, σ": "accurate_relative",
        "Accurate, derivatives": "accurate_derivatives_of_peak",
    }
    rows = [
        [result["band"], str(result["lines"]), f"{result['vmr']:g}"]
        + [_worst(result, metric) for metric in columns.values()]
        for result in results
    ]
    return _table(["Band (cm⁻¹)", "Lines", "VMR", *columns], rows)


def hapi(results: list[dict]) -> str:
    return _by_condition(
        results,
        {
            "Default self shifts": "hapi_relative",
            "Same self shifts": "hapi_matched_relative",
            "of which constants": "hapi_constants_relative",
            "of which line shape": "hapi_line_shape_relative",
        },
    )


def sasktran2(results: list[dict]) -> str:
    return _by_condition(
        results,
        {
            "σ, relative": "sasktran2_relative",
            "σ ≥ 10⁻³ of peak, relative": "sasktran2_strong_relative",
            "σ, of peak": "sasktran2_of_peak",
            "∂σ/∂T, of peak": "sasktran2_temperature_of_peak",
            "∂σ/∂p, of peak": "sasktran2_pressure_of_peak",
            "Last grid point, relative": "sasktran2_last_point_relative",
        },
    )


def other(results: list[dict]) -> str:
    """The effects that the matched settings hide: one row per band."""
    rows = [
        [
            result["band"],
            f"{result['vmr']:g}",
            _worst(result, "vmr_term_relative"),
            f"{result['partition_functions']:.1e}",
        ]
        for result in results
    ]
    return _table(
        ["Band (cm⁻¹)", "VMR", "VMR · ∂σ/∂VMR, relative to σ", "TIPS-2025 for TIPS-2021"], rows
    )


def mixing(results: list[dict]) -> str:
    """Line mixing on AER's lines (:mod:`.aer`): every difference is a fraction of the peak."""
    return _by_condition(
        results,
        {
            "Effect of mixing": "mixing_of_peak",
            "Accurate, σ": "accurate_of_peak",
            "Fast, σ": "fast_of_peak",
            "sasktran2, σ": "sasktran2_of_peak",
            "sasktran2, ∂σ/∂T": "sasktran2_temperature_of_peak",
            "sasktran2, ∂σ/∂p": "sasktran2_pressure_of_peak",
        },
        aer.TEMPERATURE,
        aer.PRESSURE,
    )


TABLES = {
    "comparison-absrbrs-table.md": ("absrbrs against the independent sum", absrbrs),
    "comparison-hapi-table.md": ("HAPI against absrbrs", hapi),
    "comparison-sasktran2-table.md": ("sasktran2 against absrbrs", sasktran2),
    "comparison-other-table.md": ("Effects outside the matched settings", other),
}
"""The file of each table in ``docs/validation/``, its title and its writer."""

AER_TABLES = {"comparison-mixing-table.md": ("Line mixing on AER's lines", mixing)}
"""The same for the comparison on AER's lines."""


def summary(
    results: list[dict], versions: dict[str, str], failed: list[str], tables: dict = TABLES
) -> str:
    """Every table in one page, for the scheduled job's summary."""
    parts = ["# absrbrs against HAPI and sasktran2\n"]
    parts.append(", ".join(f"{name} {version}" for name, version in versions.items()) + "\n")
    if failed:
        parts.append("**Above the bounds:**\n")
        parts.append("\n".join(f"- {message}" for message in failed) + "\n")
    for title, write in tables.values():
        parts.append(f"## {title}\n")
        parts.append(write(results))
    return "\n".join(parts)
