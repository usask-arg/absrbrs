"""HITRAN lines for the examples, fetched from hitran.org when the documentation is built.

HITRAN records are never committed, shipped or published (``THIRD_PARTY.md``), so the examples
download the lines they need with HAPI: every isotopologue of one molecule, in one wavenumber
window. Only the isotopologue ids and the window are sent to hitran.org.

The tables are written to a fresh temporary directory, outside the repository and the built
site, and removed when the notebook's kernel exits. Set ``ABSRBRS_DOCS_HITRAN_CACHE=<dir>`` (a
directory outside the repository) to keep them there and reuse them across local builds.
"""

from __future__ import annotations

import atexit
import contextlib
import io
import os
import shutil
import tempfile
import warnings
from pathlib import Path

import absrbrs as ab

__all__ = ["lines"]

_REPOSITORY = Path(__file__).resolve().parents[2]
_scratch: Path | None = None


def _directory() -> Path:
    """The directory the tables are kept in: the cache, or this kernel's scratch directory."""
    global _scratch
    cache = os.environ.get("ABSRBRS_DOCS_HITRAN_CACHE", "")
    if cache:
        directory = Path(cache).expanduser().resolve()
        if directory.is_relative_to(_REPOSITORY):
            raise ValueError(
                f"ABSRBRS_DOCS_HITRAN_CACHE ({directory}) must be outside the repository: "
                "HITRAN records are never committed or published"
            )
        directory.mkdir(parents=True, exist_ok=True)
        return directory
    if _scratch is None:
        _scratch = Path(tempfile.mkdtemp(prefix="absrbrs-docs-hitran-"))
        atexit.register(shutil.rmtree, _scratch, ignore_errors=True)
    return _scratch


def _hapi():
    """HAPI, imported without its banner on stdout or its warnings on stderr."""
    with (
        contextlib.redirect_stdout(io.StringIO()),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        import hapi
    return hapi


def lines(molecule: str, numin: float, numax: float) -> ab.LineList:
    """The HITRAN lines of every isotopologue of ``molecule`` from ``numin`` to ``numax``.

    Parameters
    ----------
    molecule : str
        The molecule's HITRAN name, such as ``"O2"`` or ``"CO2"``.
    numin, numax : float
        The wavenumber window, cm^-1.

    Returns
    -------
    absrbrs.LineList
    """
    directory = _directory()
    table = f"{molecule}_{numin:g}_{numax:g}"
    files = [directory / f"{table}{suffix}" for suffix in (".header", ".data")]
    if not all(f.is_file() for f in files):
        hapi = _hapi()
        index = hapi.ISO_ID_INDEX
        ids = sorted(
            global_id
            for global_id, entry in hapi.ISO_ID.items()
            if entry[index["mol_name"]] == molecule
        )
        if not ids:
            raise ValueError(f"HAPI knows no isotopologue of {molecule!r}")
        # Fetch into a directory of its own (db_begin loads every table it finds), then move
        # the complete table into place.
        with tempfile.TemporaryDirectory(dir=directory) as fetch:
            with contextlib.redirect_stdout(io.StringIO()):
                hapi.VARIABLES["GLOBAL_HOST"] = "https://hitran.org"
                hapi.db_begin(fetch)
                hapi.fetch_by_ids(table, ids, numin, numax)
            for f in files:
                os.replace(Path(fetch) / f.name, f)
    return ab.LineList.from_hapi(directory, table)
