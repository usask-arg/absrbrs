"""``python -m absrbrs_comparison``: compare the codes, print the tables, check the bounds."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

from . import aer, compare, hitran, report
from .bands import BANDS, Band

DOCS = Path(__file__).resolve().parents[2] / "docs" / "validation"
CODES = ("absrbrs", "hitran-api", "sasktran2")


def _measure(measure: Callable, directory: Path, band: Band, points: int) -> dict:
    print(f"{band.title} cm⁻¹ ...", file=sys.stderr)
    return measure(directory, band, points)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="absrbrs_comparison", description=__doc__)
    parser.add_argument(
        "--hitran",
        metavar="DIR",
        help="a HAPI table directory with O2, CO2 and H2O tables to take the lines from "
        "(only read); without it, HAPI downloads them from hitran.org",
    )
    parser.add_argument(
        "--aer",
        metavar="DIR",
        help="compare line mixing instead, on the lines of a local AER release: the directory "
        "that holds line_files_By_Molecule (only read)",
    )
    parser.add_argument("--points", type=int, default=10_001, help="grid points per band")
    parser.add_argument("--summary", metavar="FILE", help="also append the tables to FILE")
    parser.add_argument("--json", metavar="FILE", help="also write the measurements to FILE")
    parser.add_argument("--write", action="store_true", help="write the tables of docs/validation/")
    args = parser.parse_args(argv)

    if args.aer:
        directory = Path(args.aer).expanduser()
        results = [_measure(aer.measure, directory, band, args.points) for band in aer.BANDS]
        bounds, tables, data = aer.BOUNDS, report.AER_TABLES, "comparison-mixing.json"
        failed = compare.failures(results, bounds, aer.TEMPERATURE, aer.PRESSURE)
    else:
        with hitran.tables(BANDS, args.hitran) as directory:
            results = [_measure(compare.measure, directory, band, args.points) for band in BANDS]
        bounds, tables, data = compare.BOUNDS, report.TABLES, "comparison.json"
        failed = compare.failures(results)
    versions = {name: version(name) for name in CODES}

    page = report.summary(results, versions, failed, tables)
    print(page)
    measurements = json.dumps(
        {"versions": versions, "bounds": bounds, "results": results}, indent=2
    )
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as summary:
            summary.write(page)
    if args.json:
        Path(args.json).write_text(measurements + "\n", encoding="utf-8")
    if args.write:
        for name, (_, write) in tables.items():
            (DOCS / name).write_text(write(results), encoding="utf-8")
        (DOCS / "data" / data).write_text(measurements + "\n", encoding="utf-8")
    for message in failed:
        print(message, file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
