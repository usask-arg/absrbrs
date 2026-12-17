"""Check that the Fast tier's hot loops keep their packed (SIMD) divisions.

The loops of the rational regions (`rational_values`, `rational_derivatives` and
`rational_adjoint` in absrbrs/src/profile/mod.rs) are a few multiply-adds and one division per
point; vectorised, they run two (or four) points per division. A change that stops one
vectorising makes its path 40 to 100 % slower (phase 1d: a reduction accumulated with fused
multiply-adds), and nothing else notices: the results are bitwise the same.

The check builds the engine benchmark (`cargo bench --no-run`: the release profile, fat LTO,
the calls of the public API), disassembles it with `objdump`, and counts the packed
double-precision divisions (`divpd`/`vdivpd` on x86-64, `fdiv` on `.2d` vectors on aarch64) in
every instantiation of each loop. The loops are inlined into their paths in other builds; the
check builds with `--cfg absrbrs_check_vectorised` (added to `RUSTFLAGS`), which keeps them out
of line, so that each keeps its symbol. It therefore checks the loops themselves, not their
inlined copies, which is what source changes break (out of line in every build, they would cost
10 to 15 % on some paths). It fails if an instantiation has none, or if a loop has no
instantiation at all (renamed, or inlined), and prints the counts.

`rational_adjoint` is checked on aarch64 only: LLVM vectorises its in-order floating-point
reductions there but not on x86-64, where the loop is scalar whatever the code.

Run `python3 tools/check_vectorised.py` from the repository root; cargo's environment applies
to the build (`RUSTFLAGS`, with the cfg added; `CARGO_TARGET_DIR`, by default
`target/check-vectorised`, since the cfg changes every build hash). `--binary PATH` checks a
binary that is already built (with the cfg) instead. Standard library only.
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys

# The loops, by function name: the architectures (`platform.machine()`, lower case) on which
# each must vectorise (None: every architecture), and the instantiations that need not (their
# symbols contain this name). The names are in the mangled symbols too, so the matching does not
# depend on `objdump -C` demangling them.
LOOPS = {
    "rational_values": (None, None),
    # With the closure of `engine::tile::each_target` (a line with several parameter targets)
    # the loop runs over the targets at every point, and does not vectorise.
    "rational_derivatives": (None, "each_target"),
    "rational_adjoint": ({"aarch64", "arm64"}, None),
}

# A function's first line in `objdump -d` (GNU and LLVM): `0000000000012340 <symbol>:`.
SYMBOL = re.compile(r"^[0-9a-f]+ <(.+)>:$")
# x86-64: divpd, vdivpd (VEX or EVEX). aarch64: `fdiv v0.2d, v1.2d, v2.2d` (GNU and LLVM
# syntax) or `fdiv.2d v0, v1, v2` (Apple syntax).
PACKED = re.compile(r"\s(v?divpd\s|fdiv\.2d\s|fdiv\s+v\d+\.2d)")


def build() -> str:
    """Builds the engine benchmark and returns the path of its executable."""
    command = [
        "cargo",
        "bench",
        "--no-run",
        "--locked",
        "-p",
        "absrbrs",
        "--bench",
        "engine",
        "--message-format=json-render-diagnostics",
    ]
    env = dict(os.environ)
    env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " --cfg absrbrs_check_vectorised").strip()
    env.setdefault("CARGO_TARGET_DIR", os.path.join("target", "check-vectorised"))
    output = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True, env=env).stdout
    for line in output.splitlines():
        message = json.loads(line)
        target = message.get("target", {})
        if (
            message.get("reason") == "compiler-artifact"
            and target.get("name") == "engine"
            and "bench" in target.get("kind", [])
            and message.get("executable")
        ):
            return message["executable"]
    sys.exit("check_vectorised: cargo built no engine benchmark")


def packed_divisions(binary: str) -> dict[str, int]:
    """The number of packed divisions in each function of `binary`."""
    command = ["objdump", "-d", "-C", "--no-show-raw-insn", binary]
    output = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout
    counts: dict[str, int] = {}
    symbol = None
    for line in output.splitlines():
        match = SYMBOL.match(line)
        if match:
            symbol = match.group(1)
            counts.setdefault(symbol, 0)
        elif symbol is not None and PACKED.search(line):
            counts[symbol] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--binary", help="check this binary instead of building the benchmark")
    args = parser.parse_args()
    binary = args.binary or build()
    counts = packed_divisions(binary)
    machine = platform.machine().lower()
    print(f"Packed divisions per instantiation in {binary} ({machine}):")
    failed = []
    for name, (machines, exempt) in LOOPS.items():
        found = sorted((symbol, n) for symbol, n in counts.items() if name in symbol)
        if not found:
            print(f"  {name}: no instantiation found")
            failed.append(f"{name}: no instantiation found (renamed, or inlined?)")
            continue
        for symbol, n in found:
            checked = (machines is None or machine in machines) and not (
                exempt and exempt in symbol
            )
            verdict = "ok" if n > 0 else ("NONE" if checked else "none (not checked)")
            print(f"  {n:3}  {verdict:18}  {symbol}")
            if checked and n == 0:
                failed.append(symbol)
    if failed:
        print(
            "\nThese loops lost their packed divisions, and no longer vectorise (see "
            "CONTRIBUTING.md, 'Keeping the hot loops vectorised'):\n  " + "\n  ".join(failed),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
