"""sasktran2's line absorber (without absrbrs, which its interpreter may not have)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from .bands import CUTOFF
from .hitran import import_hapi


def absorber(
    directory: Path,
    table: str,
    partition_function: Callable[[int, int, float], float],
    *,
    database: str = "HITRAN",
):
    """The line absorber of one table: no culling, HAPI's molecular masses.

    ``database`` names the kind of ``directory``: "HITRAN" for a HAPI table directory, or "AER"
    for a directory of AER's line files, whose line mixing (sasktran2's "line coupling") is on.

    This is the private extension class: the public absorbers find their tables through
    sasktran2's database directory, and can download data there.
    """
    from sasktran2._core_rust import LineDatabaseType, PyLineAbsorber

    return PyLineAbsorber(
        getattr(LineDatabaseType, database),
        table,
        str(directory),
        0.0,  # the culling factor
        database == "AER",  # line coupling
        partition_function,
        import_hapi().molecularMass,
        CUTOFF,
    )


def atmosphere(grid: np.ndarray, t: np.ndarray, p: np.ndarray, num_threads: int = 1):
    """An atmosphere with one level per condition, which asks for the T and p derivatives.

    sasktran2 computes the derivatives of a cross section only for an atmosphere. Creating its
    ``Config`` also sets the number of threads of sasktran2's pool.
    """
    import sasktran2 as sk

    config = sk.Config()
    config.num_threads = num_threads
    config.num_streams = 2  # the smallest storage: nothing is scattered here
    geometry = sk.Geometry1D(
        0.6,
        0.0,
        6_372_000.0,
        1000.0 * np.arange(len(t), dtype=float),
        sk.InterpolationMethod.LinearInterpolation,
        sk.GeometryType.Spherical,
    )
    result = sk.Atmosphere(
        geometry,
        config,
        wavenumber_cminv=grid,
        calculate_derivatives=True,
        temperature_derivative=True,
        pressure_derivative=True,
        specific_humidity_derivative=False,
        legendre_derivative=False,
    )
    result.temperature_k = t
    result.pressure_pa = p
    return result
