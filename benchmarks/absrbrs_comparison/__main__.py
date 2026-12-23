"""``python -m absrbrs_comparison``: compare the codes, print the tables, check the bounds."""

from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

from . import compare, hitran, report
from .bands import BANDS

DOCS = Path(__file__).resolve().parents[2] / "docs" / "validation"
CODES = ("absrbrs", "hitran-api", "sasktran2")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="absrbrs_comparison", description=__doc__)
    parser.add_argument(
        "--hitran",
        metavar="DIR",
        help="a HAPI table directory with O2, CO2 and H2O tables to take the lines from "
        "(only read); without it, HAPI downloads them from hitran.org",
    )
    parser.add_argument("--points", type=int, default=10_001, help="grid points per band")
    parser.add_argument("--summary", metavar="FILE", help="also append the tables to FILE")
    parser.add_argument("--json", metavar="FILE", help="also write the measurements to FILE")
    parser.add_argument("--write", action="store_true", help="write the tables of docs/validation/")
    args = parser.parse_args(argv)

    results = []
    with hitran.tables(BANDS, args.hitran) as directory:
        for band in BANDS:
            print(f"{band.title} cm⁻¹ ...", file=sys.stderr)
            results.append(compare.measure(directory, band, args.points))
    versions = {name: version(name) for name in CODES}
    failed = compare.failures(results)

    page = report.summary(results, versions, failed)
    print(page)
    measurements = json.dumps(
        {"versions": versions, "bounds": compare.BOUNDS, "results": results}, indent=2
    )
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as summary:
            summary.write(page)
    if args.json:
        Path(args.json).write_text(measurements + "\n", encoding="utf-8")
    if args.write:
        for name, (_, write) in report.TABLES.items():
            (DOCS / name).write_text(write(results), encoding="utf-8")
        (DOCS / "data" / "comparison.json").write_text(measurements + "\n", encoding="utf-8")
    for message in failed:
        print(message, file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
