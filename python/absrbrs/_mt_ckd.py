"""The reader of MT_CKD's coefficients in pyLBL's file (private).

The names of the variables and their wavenumbers are the file's; the constants below and the way
the variables combine are the model's, which the file does not state. They were found by comparing
with the continua that AER's LBLRTM computes (docs/theory/carbon-dioxide.md and
docs/theory/collision-induced.md).
"""

from __future__ import annotations

import os
from collections.abc import Callable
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

#: The second radiation constant, cm K.
C2 = 1.438776877
#: Those of N2 and O2 are per cm and amagat^2. MT_CKD's amagat: this number of molecules per cm^3
#: for the absorber, and for its partner the density of an ideal gas at 273 K and 1013 hPa.
AMAGAT = 2.68675e19
PARTNER_AMAGAT = 1e-6 * REFERENCE_PRESSURE / (1.380649e-23 * 273.0)
#: The composition of dry air in MT_CKD, which counts argon as N2.
AIR = {"N2": 0.79, "O2": 0.21}
#: The unit of ``o2_invis``, cm^-1 amagat^-2 (the file says cm^-1).
VISIBLE = 4.342199e-6

#: The temperatures (K) at which the coefficients of N2 and O2 are tabulated, and the number of
#: points for one of the file's: the tables are linear between them, and MT_CKD is not.
TEMPERATURES = np.linspace(100.0, 400.0, 151)
PARTS = 10

Column = NDArray[np.float64]
#: The temperatures (K), the wavenumbers (cm^-1) and k (cm^5/molecule^2), ``[temperature][point]``.
Band = tuple[Column, Column, Column]


def _column(data: Any, name: str, *, signed: bool = False) -> tuple[Column, Column]:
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
    if not (np.isfinite(values) & (signed | (values >= 0))).all():
        rule = "" if signed else " and non-negative"
        raise ValueError(f"{name!r} has values that are not finite{rule}")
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


def _together(data: Any, *names: str) -> tuple[Column, list[Column]]:
    """The wavenumbers that the variables ``names`` share, and their values."""
    columns = [_column(data, name, signed=name == "o2_t") for name in names]
    nodes = columns[0][0]
    for name, (wavenumber, _) in zip(names, columns, strict=True):
        if not np.array_equal(wavenumber, nodes):
            raise ValueError(f"{name!r} is not at the wavenumbers of {names[0]!r}")
    return nodes, [values for _, values in columns]


def _refined(values: Column) -> Column:
    """``values`` at evenly spaced nodes (the last axis), and at `PARTS` - 1 points between each
    two, by the cubic of Catmull and Rom: that of the continua of H2O and CO2."""
    before = 2 * values[..., :1] - values[..., 1:2]
    after = 2 * values[..., -1:] - values[..., -2:-1]
    v = np.concatenate([before, values, after], axis=-1)
    s = np.arange(PARTS) / PARTS
    r = 1.0 - s
    weights = (
        -0.5 * s * r * r,
        r * (1.0 + s - 1.5 * s * s),
        s * (1.0 + r - 1.5 * r * r),
        -0.5 * r * s * s,
    )
    n = values.shape[-1] - 1
    parts = [v[..., k : k + n, None] * w for k, w in enumerate(weights)]
    fine = sum(parts[1:], parts[0]).reshape(*values.shape[:-1], n * PARTS)
    return np.concatenate([fine, values[..., -1:]], axis=-1)


def _band(nodes: Column, values: Column, *, radiation: bool = False) -> Band:
    """The band with the coefficients ``values`` (cm^-1 amagat^-2) at the ``nodes``, one row for
    each of `TEMPERATURES` or a single one for all; with ``radiation``, they are still to be
    multiplied by the wavenumber."""
    wavenumber = np.linspace(nodes[0], nodes[-1], (nodes.size - 1) * PARTS + 1)
    k = _refined(values) / (AMAGAT * PARTNER_AMAGAT)
    here = wavenumber >= 0
    wavenumber, k = wavenumber[here], k[..., here]
    if radiation:
        k = k * wavenumber
    if k.ndim == 1:
        # The bands that do not depend on T are above 4000 cm^-1, where the factor below is 1.
        return np.array([296.0]), wavenumber, k[None]
    return TEMPERATURES, wavenumber, k * np.tanh(0.5 * C2 * wavenumber / TEMPERATURES[:, None])


def _nitrogen(data: Any, partner: dict[str, float]) -> list[Band]:
    """The bands of N2 with a partner of the given composition: the rotational one, the fundamental
    and the first overtone."""
    n2, o2, h2o = (partner.get(name, 0.0) for name in ("N2", "O2", "H2O"))
    t = TEMPERATURES[:, None]

    # Exponential in T. sf is the factor of the whole air over that of its N2 alone.
    nodes, (c296, c220, sf296, sf220) = _together(data, "ct_296", "ct_220", "sf_296", "sf_220")
    s = (t - 296.0) / (220.0 - 296.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        c, sf = (
            np.where((a > 0) & (b > 0), a * (b / a) ** s, 0.0)
            for a, b in ((c296, c220), (sf296, sf220))
        )
    of_o2 = (sf - 1.0) * AIR["N2"] / AIR["O2"]
    rotational = _band(nodes, c * (n2 + h2o + o2 * of_o2), radiation=True)

    # Exponential in 1/T.
    nodes, (k272, k228, of_h2o) = _together(data, "xn2_272", "xn2_228", "a_h2o")
    s = (1.0 / t - 1.0 / 272.0) / (1.0 / 228.0 - 1.0 / 272.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where((k272 > 0) & (k228 > 0), k272 * (k228 / k272) ** s, 0.0)
    # The efficiencies of O2 and H2O; the file has the shape of the latter.
    of_o2 = 1.294 - 0.4545 * t / 296.0
    fundamental = _band(nodes, k * (n2 + o2 * of_o2 + h2o * (9.0 / 7.0) * of_h2o))

    nodes, k = _column(data, "xn2")
    return [rotational, fundamental, _band(nodes, k * (n2 + o2 + h2o))]


def _oxygen(data: Any, partner: dict[str, float]) -> list[Band]:
    """The bands of O2 with a partner of the given composition: the fundamental, those at 1.27 and
    0.76 um, and with O2 those in the visible."""
    n2, o2, h2o = (partner.get(name, 0.0) for name in ("N2", "O2", "H2O"))
    t = TEMPERATURES[:, None]
    nodes, (k296, slope) = _together(data, "o2_f", "o2_t")
    k = k296 * np.exp(slope * (1.0 / 296.0 - 1.0 / t))
    bands = [_band(nodes, k * (n2 + o2 + h2o))]
    nodes, k = _column(data, "o2_inf1")
    bands.append(_band(nodes, k * ((o2 + 0.3 * n2) / 0.446 + h2o)))
    nodes, k = _column(data, "o2_inf3")
    bands.append(_band(nodes, k * (n2 + o2 + h2o)))
    if o2 > 0:
        nodes, k = _column(data, "o2_invis")
        bands.append(_band(nodes, VISIBLE * k * o2))
    return bands


#: The pairs of MT_CKD: the function for the absorber, and the composition of the partner.
PAIRS: dict[str, tuple[Callable[[Any, dict[str, float]], list[Band]], dict[str, float]]] = {
    f"{name}-{partner}": (function, composition)
    for name, function in (("N2", _nitrogen), ("O2", _oxygen))
    for partner, composition in (
        ("N2", {"N2": 1.0}),
        ("O2", {"O2": 1.0}),
        ("H2O", {"H2O": 1.0}),
        ("air", AIR),
    )
}


def _read[T](path: str | os.PathLike[str], reader: str, function: Callable[[Any], T]) -> T:
    """What ``function`` makes of the file ``path``, for the public method ``reader``."""
    try:
        import netCDF4
    except ImportError as error:
        raise ImportError(f"{reader} needs netCDF4: pip install 'absrbrs[netcdf]'") from error
    path = os.fspath(path)
    with open(path, "rb"):  # so that a missing or unreadable file is the usual OSError
        pass
    try:
        with netCDF4.Dataset(path) as data:
            data.set_auto_mask(False)
            return function(data)
    except (OSError, RuntimeError, ValueError) as error:
        raise ParseError(f"{path}: not pyLBL's file mt-ckd.nc: {error}", path) from error


def read_carbon_dioxide(path: str | os.PathLike[str]) -> tuple[Column, Column, Column]:
    """The nodes (cm^-1), the coefficient C (cm^2/(molecule cm^-1)) at `REFERENCE_TEMPERATURE` and
    `REFERENCE_PRESSURE`, and its exponent n, from the file ``path``."""
    return _read(path, "CarbonDioxideContinuum.from_mt_ckd", _coefficients)


def read_pair(path: str | os.PathLike[str], pair: str) -> list[Band]:
    """The bands of the pair ``pair``, one of `PAIRS`, from the file ``path``."""
    function, partner = PAIRS[pair]
    return _read(
        path,
        "CollisionInducedAbsorption.from_mt_ckd",
        lambda data: function(data, partner),
    )
