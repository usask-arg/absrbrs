"""The HITRAN tables of the comparison, in a temporary directory.

HITRAN records are never committed, shipped or published (``THIRD_PARTY.md``), including in CI
artifacts and caches. They are either downloaded with HAPI when the comparison runs (only the
isotopologue ids and the window are sent to hitran.org) or copied from a HAPI table directory
of the user's own, and the temporary directory is removed at the end.
"""

from __future__ import annotations

import contextlib
import io
import shutil
import tempfile
import warnings
from collections.abc import Iterable, Iterator
from pathlib import Path

from .bands import CUTOFF, Band

MARGIN = CUTOFF + 1.0
"""How far beyond the band the lines are kept, cm^-1: past every code's cutoff."""


def import_hapi():
    """HAPI, without its banner on stdout or its warnings on stderr."""
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import hapi
    return hapi


def _copy(source: Path, target: Path, band: Band) -> None:
    """The records of ``band`` in the user's table, which is only read."""
    shutil.copyfile(source / f"{band.molecule}.header", target / f"{band.molecule}.header")
    low, high = band.low - MARGIN, band.high + MARGIN
    with (
        open(source / f"{band.molecule}.data", encoding="ascii") as records,
        open(target / f"{band.molecule}.data", "w", encoding="ascii") as kept,
    ):
        # Columns 4-15 of a HITRAN record are the line centre.
        kept.writelines(record for record in records if low <= float(record[3:15]) <= high)


def _fetch(target: Path, band: Band) -> None:
    hapi = import_hapi()
    name = hapi.ISO_ID_INDEX["mol_name"]
    ids = sorted(key for key, entry in hapi.ISO_ID.items() if entry[name] == band.molecule)
    with contextlib.redirect_stdout(io.StringIO()):
        hapi.VARIABLES["GLOBAL_HOST"] = "https://hitran.org"
        hapi.db_begin(str(target))
        hapi.fetch_by_ids(band.molecule, ids, band.low - MARGIN, band.high + MARGIN)


@contextlib.contextmanager
def tables(bands: Iterable[Band], source: str | Path | None = None) -> Iterator[Path]:
    """A temporary HAPI table directory with one table per band, named after its molecule.

    Parameters
    ----------
    bands : iterable of Band
        The bands, of different molecules.
    source : path, optional
        A HAPI table directory with a table per molecule, to copy the lines from. By default
        they are downloaded from hitran.org.
    """
    with tempfile.TemporaryDirectory(prefix="absrbrs-comparison-") as directory:
        target = Path(directory)
        for band in bands:
            if source is None:
                _fetch(target, band)
            else:
                _copy(Path(source).expanduser(), target, band)
        yield target
