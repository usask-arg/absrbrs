"""The reader of MT_CKD's CO2 coefficients in pyLBL's file (private).

The names of the variables and their wavenumbers are the file's; the constants below are the
model's, which the file does not state. They were found by comparing with the CO2 continuum that
AER's LBLRTM computes (docs/theory/carbon-dioxide.md).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from numpy.typing import NDArray

from absrbrs.errors import ParseError

#: The unit of ``bfco2``, cm^2/(molecule cm^-1).
UNIT = 1e-20
#: The temperature (K) that ``tdep_bandhead``, a power of T, refers to.
BANDHEAD_TEMPERATURE = 246.0
#: The reference temperature (K) and pressure (Pa) of the density.
REFERENCE_TEMPERATURE = 296.0
REFERENCE_PRESSURE = 101300.0

Column = NDArray[np.float64]


def _column(data: Any, name: str) -> tuple[Column, Column]:
    """The wavenumbers and the values of the variable ``name``; ValueError if it has none."""
    if name not in data.variables:
        raise ValueError(f"it has no variable {name!r}")
    variable = data.variables[name]
    values = np.asarray(variable[...], dtype=np.float64)
    first, last, step = (
        float(getattr(variable, f"wavenumber_{key}", np.nan))
        for key in ("lower_bound", "upper_bound", "resolution")
    )
    wavenumber = first + step * np.arange(values.size)
    if values.ndim != 1 or not values.size or not abs(wavenumber[-1] - last) <= 1e-6 * step:
        raise ValueError(f"the shape and the wavenumber attributes of {name!r} do not agree")
    if not (np.isfinite(values) & (values >= 0)).all():
        raise ValueError(f"{name!r} has values that are not finite and non-negative")
    return wavenumber, values


def _on(nodes: Column, wavenumber: Column, values: Column, name: str, rest: float) -> Column:
    """``values`` at the ``nodes`` that are at ``wavenumber``, and ``rest`` at the others."""
    start = int(np.searchsorted(nodes, wavenumber[0] - 1e-6))
    part = slice(start, start + values.size)
    if nodes[part].shape != wavenumber.shape or np.abs(nodes[part] - wavenumber).max() > 1e-6:
        raise ValueError(f"{name!r} is not at the wavenumbers of 'bfco2'")
    out = np.full_like(nodes, rest)
    out[part] = values
    return out


def _coefficients(data: Any) -> tuple[Column, Column, Column]:
    nodes, base = _column(data, "bfco2")
    factor = _on(nodes, *_column(data, "x_factor_co2"), "x_factor_co2", 1.0)
    power = _on(nodes, *_column(data, "tdep_bandhead"), "tdep_bandhead", 0.0)
    # C ∝ T^power, from its reference temperature to that of the density.
    to_reference = (REFERENCE_TEMPERATURE / BANDHEAD_TEMPERATURE) ** power
    return nodes, UNIT * base * factor * to_reference, 0.0 - power


def read_carbon_dioxide(path: str | os.PathLike[str]) -> tuple[Column, Column, Column]:
    """The nodes (cm^-1), the coefficient C (cm^2/(molecule cm^-1)) at `REFERENCE_TEMPERATURE` and
    `REFERENCE_PRESSURE`, and its exponent n, from the file ``path``."""
    try:
        import netCDF4
    except ImportError as error:
        raise ImportError(
            "CarbonDioxideContinuum.from_mt_ckd needs netCDF4: pip install 'absrbrs[netcdf]'"
        ) from error
    path = os.fspath(path)
    with open(path, "rb"):  # so that a missing or unreadable file is the usual OSError
        pass
    try:
        with netCDF4.Dataset(path) as data:
            data.set_auto_mask(False)
            return _coefficients(data)
    except (OSError, RuntimeError, ValueError) as error:
        raise ParseError(f"{path}: not pyLBL's file mt-ckd.nc: {error}", path) from error
