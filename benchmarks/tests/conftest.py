"""Synthetic line files: HITRAN and AER records are never committed (``THIRD_PARTY.md``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from absrbrs_comparison import aer
from absrbrs_comparison.bands import Band
from absrbrs_comparison.hitran import import_hapi

BANDS = (Band("O2", 13_000.0, 13_010.0, 0.2095), Band("H2O", 7_180.0, 7_190.0, 0.02))
NUMBER = {"O2": 7, "H2O": 1}


def fields(molecule: int, isotopologue: int, nu: float, rng: np.random.Generator) -> str:
    """The first 67 columns of a made-up line's record, which HITRAN and AER share."""
    gamma_air, n_air = rng.uniform(0.02, 0.09), rng.uniform(0.4, 0.8)
    result = (
        f"{molecule:2d}{isotopologue:1d}{nu:12.6f}{10 ** rng.uniform(-27, -23):10.3E}"
        f"{0.02:10.3E}"
        + f"{gamma_air:.4f}"[1:]  # HITRAN's F5.4: no leading zero
        + f"{gamma_air * rng.uniform(1.0, 5.0):5.3f}{rng.uniform(0.0, 2000.0):10.4f}"
        f"{n_air:4.2f}{rng.uniform(-0.009, 0.003):8.5f}"
    )
    assert len(result) == 67
    return result


def record(molecule: int, isotopologue: int, nu: float, rng: np.random.Generator) -> str:
    """One 160-column HITRAN record of a made-up line."""
    return fields(molecule, isotopologue, nu, rng) + " " * 79 + f"{1.0:7.1f}{1.0:7.1f}"


@pytest.fixture(scope="session")
def tables(tmp_path_factory) -> Path:
    """A HAPI table directory with 60 lines per band, some of them outside every cutoff."""
    directory = tmp_path_factory.mktemp("tables")
    header = import_hapi().HITRAN_DEFAULT_HEADER
    rng = np.random.default_rng(20261222)
    for band in BANDS:
        nu = np.sort(rng.uniform(band.low - 40.0, band.high + 40.0, 60))
        records = [
            record(NUMBER[band.molecule], 1 + k % 3, center, rng) + "\n"
            for k, center in enumerate(nu.tolist())
        ]
        (directory / f"{band.molecule}.data").write_text("".join(records), encoding="ascii")
        (directory / f"{band.molecule}.header").write_text(
            json.dumps({**header, "table_name": band.molecule}), encoding="ascii"
        )
    return directory


@pytest.fixture(scope="session")
def aer_release(tmp_path_factory) -> Path:
    """AER line files with 40 lines per band, two of three with mixing coefficients."""
    directory = tmp_path_factory.mktemp("aer")
    rng = np.random.default_rng(20261223)
    for band, number in zip(aer.BANDS, (7, 2, 6), strict=True):
        records = ["> made-up lines"]
        # In increasing order, as in AER's files: sasktran2 relies on it.
        centers = np.sort(rng.uniform(max(0.1, band.low - 5.0), band.high + 5.0, 40))
        for k, nu in enumerate(centers.tolist()):
            mixed = k % 3 != 0
            line = fields(number, 1 + k % 3, nu, rng)
            records.append(f"{line:<98}{'-1' if mixed else ' 0'}")
            if mixed:
                y = rng.uniform(-0.3, 0.3) * np.array([1.4, 1.2, 1.0, 0.9])
                g = rng.uniform(-0.05, 0.05) * np.array([1.5, 1.2, 1.0, 0.8])
                pairs = "".join(f"{a:13.6E}{b:11.4E}" for a, b in zip(y, g, strict=True))
                records.append(f"{number:2d}{pairs}-1")
        name = f"{number:02d}_{band.molecule}"
        folder = directory / "line_files_By_Molecule" / name
        folder.mkdir(parents=True)
        (folder / name).write_text("\n".join(records) + "\n", encoding="ascii")
    return directory
