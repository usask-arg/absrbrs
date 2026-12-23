"""One interface to absrbrs, HAPI and sasktran2, with matched settings.

Every code reads the same table, uses the same cutoff width and takes its partition functions
from absrbrs (TIPS-2021), so that what remains is the difference of the codes themselves.
Results are in m^2/molecule, one row per condition.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np

import absrbrs as ab

from . import direct, sasktran2_lines
from .bands import CUTOFF
from .hitran import import_hapi

STATE = ("temperature", "pressure", "vmr")


def partition(molecule: int, isotopologue: int, temperature: float) -> tuple[float, float]:
    """TIPS-2021 as absrbrs interpolates it: Q and d ln Q/dT."""
    q, dlnq_dt = ab.partition.tips2021(int(molecule), int(isotopologue), float(temperature))
    return float(q), float(dlnq_dt)


def _q(molecule: int, isotopologue: int, temperature: float) -> float:
    return partition(molecule, isotopologue, temperature)[0]


def absrbrs(
    lines: ab.LineList, grid, t, p, vmr, *, tier: str, derivatives=(), line_mixing: bool = True
) -> ab.CrossSection:
    engine = ab.LineByLine(lines, cutoff=CUTOFF, tier=tier, line_mixing=line_mixing)
    return engine.cross_section(
        wavenumber=grid, temperature=t, pressure=p, vmr=vmr, derivatives=derivatives
    )


def direct_sum(
    lines: ab.LineList, grid, t, p, vmr, model: direct.Model
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """:func:`direct.cross_section` for every condition; the masses are HAPI's."""
    mass = import_hapi().molecularMass
    columns = direct.Lines(
        molecule=lines.molecule,
        isotopologue=lines.isotopologue,
        mass=np.array(
            [mass(int(m), int(i)) for m, i in zip(lines.molecule, lines.isotopologue, strict=True)]
        ),
        **{
            name: getattr(lines, name)
            for name in (
                "nu",
                "s_ref",
                "e_lower",
                "gamma_air",
                "gamma_self",
                "n_air",
                "delta_air",
                "mixing_temperature",
                "mixing_y",
                "mixing_g",
            )
        },
    )
    results = [
        direct.cross_section(
            columns, grid, *condition, model=model, partition=partition, cutoff=CUTOFF
        )
        for condition in zip(t, p, vmr, strict=True)
    ]
    values = np.array([sigma for sigma, _ in results])
    return values, {name: np.array([jac[name] for _, jac in results]) for name in STATE}


def hapi(directory: Path, table: str, grid, t, p, vmr) -> np.ndarray:
    """HAPI's ``absorptionCoefficient_Voigt``, its half-width cutoff and threshold off."""
    module = import_hapi()
    with contextlib.redirect_stdout(io.StringIO()):
        module.db_begin(str(directory))
        rows = [
            module.absorptionCoefficient_Voigt(
                SourceTables=table,
                partitionFunction=_q,
                Environment={"T": ti, "p": pi / direct.ATM},
                WavenumberGrid=grid,
                WavenumberWing=CUTOFF,
                WavenumberWingHW=0.0,
                IntensityThreshold=0.0,
                Diluent={"air": 1.0 - xi, "self": xi},
                HITRAN_units=True,
            )[1]
            for ti, pi, xi in zip(t, p, vmr, strict=True)
        ]
    return 1e-4 * np.array(rows)


def sasktran2(
    directory: Path, table: str, grid, t, p, vmr, *, database: str = "HITRAN"
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """sasktran2's values, and its T and p derivatives (it has none for the VMR).

    ``database`` is "HITRAN" or "AER"; the AER lines are used with their line mixing.
    """
    absorber = sasktran2_lines.absorber(directory, table, _q, database=database)
    values = np.array(absorber.cross_section(grid, t, p, vmr * p))
    _, jacobian = absorber.atmosphere_quantities_and_derivatives(
        sasktran2_lines.atmosphere(grid, t, p), vmr=vmr
    )
    return values, {
        "temperature": np.array(jacobian["temperature_k"].cross_section),
        "pressure": np.array(jacobian["pressure_pa"].cross_section),
    }
