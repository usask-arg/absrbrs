"""Speed of absrbrs against sasktran2's ``LineAbsorber`` on real HITRAN bands (spec §8.5, §10.2).

Workloads: every line of one HITRAN molecule (O₂ for the A band, CO₂ for the 1.6 µm bands), a
grid of ``--points`` points over the band (12 950-13 170 and 6 170-6 400 cm⁻¹), and
``--levels`` atmospheric levels from 0 to 100 km (T = 250 + 40 cos(z/15 km) K,
p = 101 325 exp(−z/7 km) Pa; VMR 0.2095 for O₂, 4 × 10⁻⁴ for CO₂, p_self = VMR × p), with a
25 cm⁻¹ cutoff and no culling in both codes. absrbrs runs its default (Fast) tier, with
TIPS-2021; sasktran2 runs its J-pole kernel, with HAPI's partition sums, as its
``HITRANAbsorber`` does. The modes are ``values`` (both codes) and ``values_tp`` (absrbrs only:
values with ∂σ/∂T and ∂σ/∂p in the same call).

HITRAN data is never committed (THIRD_PARTY.md): ``--hitran`` names a HAPI table directory of
your own that holds ``O2`` and ``CO2`` (``.data`` and ``.header``), for example sasktran2's
``database/hitran_lines``. Nothing is downloaded.

sasktran2 is optional. With ``--sasktran2-python PATH`` (an interpreter in which sasktran2 and
its HAPI import), its runs use that interpreter; without it, they use this one if sasktran2
imports here, and are skipped otherwise. Run from the repository root:

    uv run --locked python benchmarks/sasktran2_speed.py --hitran DIR \\
        [--sasktran2-python PATH] [--threads 1 8] [--repeats 3] [--calls 3]

Each measurement runs in a fresh process, with the thread count given to each code
(``num_threads`` for absrbrs, ``sasktran2.Config().num_threads`` for sasktran2, whose pool has
one thread by default) and in ``RAYON_NUM_THREADS``. It loads the lines, makes one untimed
call, then times ``--calls`` calls and reports the fastest. The codes alternate, ``--repeats``
times for each (band, threads, mode), so that both see the same machine load; the load average
(``os.getloadavg``) is recorded before and after each measurement. The outputs are kept alive
and summed after the timed calls, so no call can be skipped. Results: one JSON object per
measurement on stdout (with the versions of absrbrs and sasktran2 in the measuring interpreter
and the git commit of this checkout, each null where unavailable), a summary table on stderr.
A failed measurement prints its process's stderr before the error.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time

BANDS = {
    "o2": {"table": "O2", "range": (12_950.0, 13_170.0), "vmr": 0.2095},
    "co2": {"table": "CO2", "range": (6_170.0, 6_400.0), "vmr": 4e-4},
}
CUTOFF = 25.0


def workload(band: str, points: int, levels: int):
    """The grid (cm⁻¹, increasing) and the levels' T (K), p (Pa) and VMR."""
    import numpy as np

    lo, hi = BANDS[band]["range"]
    grid = np.linspace(lo, hi, points)
    z = np.linspace(0.0, 100.0, levels)
    temperature = 250.0 + 40.0 * np.cos(z / 15.0)
    pressure = 101_325.0 * np.exp(-z / 7.0)
    vmr = np.full(levels, BANDS[band]["vmr"])
    return grid, temperature, pressure, vmr


def run_absrbrs(args) -> dict:
    import numpy as np

    import absrbrs as ab

    grid, t, p, vmr = workload(args.band, args.points, args.levels)
    started = time.perf_counter()
    lines = ab.LineList.from_hapi(args.hitran, BANDS[args.band]["table"])
    lbl = ab.LineByLine(lines, cutoff=CUTOFF)
    setup = time.perf_counter() - started
    derivatives = ("temperature", "pressure") if args.mode == "values_tp" else ()

    def call():
        return lbl.cross_section(
            wavenumber=grid,
            temperature=t,
            pressure=p,
            vmr=vmr,
            derivatives=derivatives,
            num_threads=args.threads,
        )

    call()
    times, kept = [], []
    for _ in range(args.calls):
        start = time.perf_counter()
        kept.append(call())
        times.append(time.perf_counter() - start)
    checksum = float(sum(np.sum(xs.values) for xs in kept))
    checksum += float(sum(np.sum(xs.d(name)) for xs in kept for name in derivatives))
    return {"lines": len(lines), "setup_s": setup, "times_s": times, "checksum": checksum}


def run_sasktran2(args) -> dict:
    import numpy as np
    import sasktran2

    # The private extension module, not the public `HITRANAbsorber`: that one finds its tables
    # through `HITRANLineDatabase.path()`, which can download HITRAN data. This one reads the
    # user's own `--hitran` directory and nothing else.
    from sasktran2._core_rust import LineDatabaseType, PyLineAbsorber
    from sasktran2.util import get_hapi

    if args.mode != "values":
        raise SystemExit("sasktran2 runs the values mode only")
    grid, t, p, vmr = workload(args.band, args.points, args.levels)
    # sasktran2's thread pool has one thread unless its Config sets another number.
    config = sasktran2.Config()
    config.num_threads = args.threads
    hapi = get_hapi()
    started = time.perf_counter()
    absorber = PyLineAbsorber(
        LineDatabaseType.HITRAN,
        BANDS[args.band]["table"],
        str(args.hitran),
        0.0,
        False,
        hapi.partitionSum,
        hapi.molecularMass,
        CUTOFF,
    )
    setup = time.perf_counter() - started
    p_self = vmr * p

    def call():
        return absorber.cross_section(grid, t, p, p_self)

    call()
    times, kept = [], []
    for _ in range(args.calls):
        start = time.perf_counter()
        kept.append(call())
        times.append(time.perf_counter() - start)
    checksum = float(sum(np.sum(xs) for xs in kept))
    return {"lines": None, "setup_s": setup, "times_s": times, "checksum": checksum}


def version(module: str) -> str | None:
    """`module.__version__` in this interpreter, or None where it does not import."""
    try:
        return __import__(module).__version__
    except Exception:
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


def sasktran2_here() -> bool:
    try:
        import sasktran2  # noqa: F401
    except ImportError:
        return False
    return True


def measure(args, code: str, python: str, band: str, threads: int, mode: str) -> dict:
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
        str(args.hitran),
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hitran", required=True, help="HAPI table directory (O2, CO2)")
    parser.add_argument("--sasktran2-python", help="an interpreter where sasktran2 imports")
    parser.add_argument("--bands", nargs="+", default=list(BANDS), choices=list(BANDS))
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--calls", type=int, default=3)
    parser.add_argument("--points", type=int, default=100_000)
    parser.add_argument("--levels", type=int, default=51)
    # Internal: one measurement, in its own process.
    parser.add_argument("--worker", choices=["absrbrs", "sasktran2"], help=argparse.SUPPRESS)
    parser.add_argument("--band", choices=list(BANDS), help=argparse.SUPPRESS)
    parser.add_argument("--mode", default="values", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        args.threads = args.threads[0]
        return worker(args)

    sasktran2_python = args.sasktran2_python or (sys.executable if sasktran2_here() else None)
    print(
        f"# {platform.platform()}, {platform.processor() or platform.machine()}, "
        f"{os.cpu_count()} CPUs, {time.strftime('%Y-%m-%d %H:%M')}; sasktran2: "
        f"{sasktran2_python or 'skipped (not importable)'}",
        file=sys.stderr,
    )
    runs = []
    for band in args.bands:
        for threads in args.threads:
            plan = [("absrbrs", sys.executable, "values"), ("absrbrs", sys.executable, "values_tp")]
            if sasktran2_python:
                plan.insert(1, ("sasktran2", sasktran2_python, "values"))
            for _ in range(args.repeats):
                for code, python, mode in plan:
                    result = measure(args, code, python, band, threads, mode)
                    print(json.dumps(result), flush=True)
                    runs.append(result)
    print(
        "| Band | Threads | Code | Mode | Best (s) | Median of bests (s) | Load |", file=sys.stderr
    )
    print("|---|---|---|---|---|---|---|", file=sys.stderr)
    keys = sorted({(r["band"], r["threads"], r["code"], r["mode"]) for r in runs})
    for band, threads, code, mode in keys:
        sel = [
            r
            for r in runs
            if (r["band"], r["threads"], r["code"], r["mode"]) == (band, threads, code, mode)
        ]
        bests = [r["best_s"] for r in sel]
        loads = [v for r in sel for v in (r["load_before"][0], r["load_after"][0])]
        print(
            f"| {band} | {threads} | {code} | {mode} | {min(bests):.4g} | "
            f"{statistics.median(bests):.4g} | {min(loads):.1f}-{max(loads):.1f} |",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
