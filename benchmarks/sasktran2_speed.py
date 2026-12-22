"""Speed of absrbrs against sasktran2's ``LineAbsorber`` on real HITRAN bands (spec §8.5, §10.2).

Workloads: the HITRAN lines of the O₂ A band and of the CO₂ bands at 1.6 µm
(``absrbrs_comparison.bands``), a grid of ``--points`` points over the band, and ``--levels``
atmospheric levels from 0 to 100 km (T = 250 + 40 cos(z/15 km) K, p = 101 325 exp(−z/7 km) Pa;
p_self = VMR × p), with a 25 cm⁻¹ cutoff and no culling in both codes. absrbrs runs its default
(Fast) tier, with TIPS-2021; sasktran2 runs its J-pole kernel, with HAPI's partition sums, as
its ``HITRANAbsorber`` does. The modes:

- ``values``: the cross sections;
- ``values_tp``: with ∂σ/∂T and ∂σ/∂p, in one call;
- ``values_tpv``: with ∂σ/∂VMR too, for absrbrs only. sasktran2 has no such derivative: its VMR
  weighting function is the cross section, without the change of the self broadening.

Run from ``benchmarks/``, whose environment has both codes at pinned versions:

    uv run --locked python sasktran2_speed.py [--hitran DIR] [--threads 1 8] [--repeats 3]

The lines are downloaded with HAPI into a temporary directory, or taken from the HAPI tables
``O2`` and ``CO2`` of ``--hitran DIR``, which is only read (HITRAN data is never committed:
THIRD_PARTY.md). ``--absrbrs-python`` and ``--sasktran2-python`` name other interpreters for
either code, such as one with another build of it.

Each measurement runs in a fresh process, with the thread count given to each code
(``num_threads`` for absrbrs, ``sasktran2.Config().num_threads`` for sasktran2, whose pool has
one thread by default) and in ``RAYON_NUM_THREADS``. It loads the lines, makes one untimed
call, then times ``--calls`` calls and reports the fastest. The codes alternate, ``--repeats``
times for each (band, threads, mode), so that both see the same machine load; the load average
(``os.getloadavg``) is recorded before and after each measurement. The outputs are kept alive
and summed after the timed calls, so no call can be skipped. Results: one JSON object per
measurement on stdout (with the versions of absrbrs and sasktran2 in the measuring interpreter
and the git commit of this checkout, each null where unavailable), a summary table on stderr,
and in the file that ``--summary`` names (appended). A failed measurement prints its process's
stderr before the error.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version

from absrbrs_comparison import bands

BANDS = {band.molecule.lower(): band for band in bands.BANDS if band.molecule != "H2O"}
MODES = {
    "values": (),
    "values_tp": ("temperature", "pressure"),
    "values_tpv": ("temperature", "pressure", "vmr"),
}
SASKTRAN2_MODES = ("values", "values_tp")


def workload(band: str, points: int, levels: int):
    """The grid (cm⁻¹, increasing) and the levels' T (K), p (Pa) and VMR."""
    import numpy as np

    z = np.linspace(0.0, 100.0, levels)
    temperature = 250.0 + 40.0 * np.cos(z / 15.0)
    pressure = 101_325.0 * np.exp(-z / 7.0)
    vmr = np.full(levels, BANDS[band].vmr)
    return BANDS[band].grid(points), temperature, pressure, vmr


def run_absrbrs(args) -> dict:
    import numpy as np

    import absrbrs as ab

    grid, t, p, vmr = workload(args.band, args.points, args.levels)
    started = time.perf_counter()
    lines = ab.LineList.from_hapi(args.hitran, BANDS[args.band].molecule)
    lbl = ab.LineByLine(lines, cutoff=bands.CUTOFF)
    setup = time.perf_counter() - started
    derivatives = MODES[args.mode]

    def call():
        return lbl.cross_section(
            wavenumber=grid,
            temperature=t,
            pressure=p,
            vmr=vmr,
            derivatives=derivatives,
            num_threads=args.threads,
        )

    def checksum(xs) -> float:
        return float(np.sum(xs.values) + sum(np.sum(xs.d(name)) for name in derivatives))

    return {"lines": len(lines), "setup_s": setup} | timed(call, checksum, args.calls)


def run_sasktran2(args) -> dict:
    import numpy as np

    from absrbrs_comparison import sasktran2_lines
    from absrbrs_comparison.hitran import import_hapi

    grid, t, p, vmr = workload(args.band, args.points, args.levels)
    # Also sets the number of threads of sasktran2's pool, for both modes.
    atmosphere = sasktran2_lines.atmosphere(grid, t, p, args.threads)
    started = time.perf_counter()
    absorber = sasktran2_lines.absorber(
        args.hitran, BANDS[args.band].molecule, import_hapi().partitionSum
    )
    setup = time.perf_counter() - started
    p_self = vmr * p

    if args.mode == "values":

        def call():
            return absorber.cross_section(grid, t, p, p_self)

        def checksum(xs) -> float:
            return float(np.sum(xs))

    else:

        def call():
            return absorber.atmosphere_quantities_and_derivatives(atmosphere, vmr=vmr)

        def checksum(result) -> float:
            quantities, derivatives = result
            assert set(derivatives) == {"temperature_k", "pressure_pa"}
            return float(
                np.sum(quantities.cross_section)
                + sum(np.sum(d.cross_section) for d in derivatives.values())
            )

    return {"lines": None, "setup_s": setup} | timed(call, checksum, args.calls)


def timed(call, checksum, calls: int) -> dict:
    """The times of ``calls`` calls after one untimed call, and the sum of their results."""
    call()
    times, kept = [], []
    for _ in range(calls):
        start = time.perf_counter()
        kept.append(call())
        times.append(time.perf_counter() - start)
    return {"times_s": times, "checksum": sum(checksum(result) for result in kept)}


def version(package: str) -> str | None:
    """The version of an installed package, or None where it is not installed."""
    try:
        return installed_version(package)
    except PackageNotFoundError:
        return None


def git_commit() -> str | None:
    """The commit of the checkout holding this script, or None outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def cpu_name() -> str:
    """The processor's model name where Linux gives it, or the architecture."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as info:
            for line in info:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def worker(args) -> int:
    before = os.getloadavg()
    result = run_absrbrs(args) if args.worker == "absrbrs" else run_sasktran2(args)
    result.update(
        absrbrs_version=version("absrbrs"),
        sasktran2_version=version("sasktran2"),
        git_commit=git_commit(),
        code=args.worker,
        band=args.band,
        mode=args.mode,
        threads=args.threads,
        points=args.points,
        levels=args.levels,
        best_s=min(result["times_s"]),
        load_before=before,
        load_after=os.getloadavg(),
    )
    print(json.dumps(result))
    return 0


def measure(args, hitran, code: str, python: str, band: str, threads: int, mode: str) -> dict:
    command = [
        python,
        os.path.abspath(__file__),
        "--worker",
        code,
        "--band",
        band,
        "--mode",
        mode,
        "--threads",
        str(threads),
        "--hitran",
        str(hitran),
        "--points",
        str(args.points),
        "--levels",
        str(args.levels),
        "--calls",
        str(args.calls),
    ]
    env = {**os.environ, "RAYON_NUM_THREADS": str(threads)}
    out = subprocess.run(command, env=env, capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stderr, file=sys.stderr, end="")
        out.check_returncode()
    return json.loads(out.stdout.strip().splitlines()[-1])


def table(runs: list[dict]) -> str:
    """The best time of each measurement, sasktran2's beside absrbrs's."""
    names = {"values": "σ", "values_tp": "σ, ∂T, ∂p", "values_tpv": "σ, ∂T, ∂p, ∂VMR"}
    rows = [
        "| Band (cm⁻¹) | Threads | Outputs | absrbrs (s) | sasktran2 (s) | sasktran2 / absrbrs |",
        "|---|---|---|---|---|---|",
    ]
    best = {}
    for r in runs:
        key = (r["band"], r["threads"], r["mode"], r["code"])
        best[key] = min(best.get(key, float("inf")), r["best_s"])
    for band, threads, mode in dict.fromkeys((b, n, m) for b, n, m, _ in best):
        ours = best.get((band, threads, mode, "absrbrs"))
        theirs = best.get((band, threads, mode, "sasktran2"))
        cells = [BANDS[band].title, str(threads), names[mode], f"{ours:.3g}"]
        cells += [f"{theirs:.3g}", f"{theirs / ours:.2f}"] if theirs else ["—", "—"]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hitran", help="HAPI table directory (O2, CO2); default: download")
    parser.add_argument("--absrbrs-python", default=sys.executable, help="its interpreter")
    parser.add_argument("--sasktran2-python", default=sys.executable, help="its interpreter")
    parser.add_argument("--bands", nargs="+", default=list(BANDS), choices=list(BANDS))
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--calls", type=int, default=3)
    parser.add_argument("--points", type=int, default=100_000)
    parser.add_argument("--levels", type=int, default=51)
    parser.add_argument("--summary", metavar="FILE", help="also append the table to FILE")
    # Internal: one measurement, in its own process.
    parser.add_argument("--worker", choices=["absrbrs", "sasktran2"], help=argparse.SUPPRESS)
    parser.add_argument("--band", choices=list(BANDS), help=argparse.SUPPRESS)
    parser.add_argument("--mode", default="values", choices=list(MODES), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        args.threads = args.threads[0]
        return worker(args)

    from absrbrs_comparison import hitran

    machine = f"{cpu_name()}, {os.cpu_count()} CPUs, {time.strftime('%Y-%m-%d')}"
    runs = []
    with hitran.tables([BANDS[band] for band in args.bands], args.hitran) as directory:
        for band in args.bands:
            for threads in args.threads:
                for mode in args.modes:
                    plan = [("absrbrs", args.absrbrs_python)]
                    if mode in SASKTRAN2_MODES:
                        plan.append(("sasktran2", args.sasktran2_python))
                    for _ in range(args.repeats):
                        for code, python in plan:
                            result = measure(args, directory, code, python, band, threads, mode)
                            print(json.dumps(result), flush=True)
                            runs.append(result)
    loads = [r[key][0] for r in runs for key in ("load_before", "load_after")]
    page = (
        f"{machine}; load average {min(loads):.1f} to {max(loads):.1f}; "
        f"{args.points} points, {args.levels} levels.\n\n{table(runs)}"
    )
    print(page, file=sys.stderr)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as summary:
            summary.write(f"## Speed\n\n{page}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
