"""Check that the hot loops of both tiers keep their packed (SIMD) operations.

The loops of the rational regions (`LOOPS` below, in absrbrs/src/profile/) are a few
multiply-adds and at most one division per point; vectorised, they run two or four points at a
time. A change that stops one vectorising makes its path 40 % slower or worse (phase 1d: up to
three times), and nothing else notices: the results are bitwise the same.

The check builds the engine benchmark (`cargo bench --no-run`: the release profile, fat LTO,
the calls of the public API), disassembles it with `objdump`, and counts the packed and the
scalar double-precision operations of every copy of each loop: divisions in the loops that
divide, multiplications (fused or not) in the others. It fails if a copy has no packed one, or
if a loop has no copy at all (renamed, or never called), and prints the counts.

The loops are inlined into their paths, and whether one vectorises depends on what it is inlined
into. On Linux the check therefore looks at the inlined copies themselves: it builds with line
tables (which do not change the code), and `addr2line` gives the chain of inlined calls that
each operation comes from; a copy is a loop in one such chain. macOS has no `addr2line`. There
the check builds with `--cfg absrbrs_check_vectorised` (added to `RUSTFLAGS`), which keeps the
loops out of line, and counts by symbol: one copy per instantiation. That misses a loop that
stops vectorising in some of the places it is inlined into only.

A build for x86-64 without AVX2 and FMA has every loop twice, for the target and for AVX2 and FMA
(absrbrs/src/cpu.rs), and each copy is checked. In the second, a multiply-add that was not inlined
into the function compiled for them is a call of the C library's `fma`: the same result, many times
slower. So on x86-64 the check also fails if the binary calls `fma` at all.

The adjoint's loop depends on the target: LLVM vectorises a loop with in-order floating-point
sums on aarch64 only, so aarch64 runs `rational_sums`, and the others `rational_terms` and a
second pass that sums its terms. Each is checked where it runs.

Run `python3 tools/check_vectorised.py` from the repository root; cargo's environment applies
to the build (`RUSTFLAGS`; `CARGO_TARGET_DIR`, by default `target/check-vectorised`, since the
settings change every build hash). `--binary PATH` checks a binary that is already built (with
the same settings) instead. Standard library only.
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys

ARM64 = {"aarch64", "arm64"}
X86_64 = {"x86_64", "amd64"}

# The loops, by function name: the architectures (`platform.machine()`, lower case) that run
# each, and the operation that every copy must have packed.
LOOPS = {
    "rational_values": (ARM64 | X86_64, "division"),
    "rational_derivatives": (ARM64 | X86_64, "division"),
    "rational_block": (ARM64 | X86_64, "division"),
    "block_update": (ARM64 | X86_64, "multiplication"),
    "rational_sums": (ARM64, "division"),
    "rational_terms": (X86_64, "division"),
    # The lines with mixing, and the taper (absrbrs/src/profile/mixing.rs).
    "rational_w": (ARM64 | X86_64, "division"),
    "apply_taper": (ARM64 | X86_64, "multiplication"),
    "mixed_values": (ARM64 | X86_64, "multiplication"),
    "mixed_terms": (ARM64 | X86_64, "multiplication"),
    # The Fast tier's forms outside the bands (absrbrs/src/faddeeva/composite.rs).
    "form_values": (ARM64 | X86_64, "division"),
    "form_w": (ARM64 | X86_64, "division"),
    # The interpolated wings (absrbrs/src/engine/wings/): the polynomials of the cells and their
    # transposes, and the series of the sources.
    "add_polynomial": (ARM64 | X86_64, "multiplication"),
    "add_moments": (ARM64 | X86_64, "multiplication"),
    # (The divisions of `evaluate_series` are the same for every row, and move out of it.)
    "evaluate_series": (ARM64 | X86_64, "multiplication"),
    "add_powers": (ARM64 | X86_64, "division"),
}
LOOP = re.compile(rf"\b({'|'.join(LOOPS)})\b")
# The copies of the wings' loops for one point at a time (the ends of a grid): nothing to pack.
# (`add_polynomial<absrbrs::cpu::Avx2, 12, 1>`: the instructions, the coefficients, the points.)
ONE_POINT = re.compile(
    r"\b(add_polynomial|add_moments|evaluate_series|add_powers)(::)?<([\w:]+, )?\d+, 1>"
)

# The copies for |z| of 10²⁰ and more (`Region::Lorentzian`, through `hypot`), which no line of an
# atmosphere reaches: whether they are packed does not matter.
UNUSED = re.compile(r"\bform_(values|w)(::)?<[^<>]*\bLorentzian\b")

# Loops that are generic over a form, and the forms that they must be found with, for each kind of
# instructions (`absrbrs::cpu`). One that was unrolled into its caller may have lost its name.
FORMS = {name: ("fast::forms::Core", "fast::forms::Strip") for name in ("form_values", "form_w")}
INSTRUCTIONS = re.compile(r"\bcpu::(?:choice::)?(\w+)")

# A function's first line in `objdump -d` (GNU and LLVM): `0000000000012340 <symbol>:`.
SYMBOL = re.compile(r"^[0-9a-f]+ <(.+)>:$")
# The double-precision operations: (packed, scalar). x86-64: divpd, mulpd and vfmadd213pd, or
# with `v` (VEX or EVEX), and the same with `sd`. aarch64: `fdiv v0.2d, v1.2d, v2.2d` (GNU and
# LLVM syntax) or `fdiv.2d v0, v1, v2` (Apple syntax), and the same with `d` registers.
OPERATIONS = {
    "division": (
        re.compile(r"\s(v?divpd|fdiv\.2d|fdiv\s+v\d+\.2d)\b"),
        re.compile(r"\s(v?divsd|fdiv\s+d\d+)\b"),
    ),
    "multiplication": (
        re.compile(
            r"\s(v?mulpd|vfn?m(add|sub)\d+pd|(fmul|fmla|fmls)\.2d|(fmul|fmla|fmls)\s+v\d+\.2d)\b"
        ),
        re.compile(r"\s(v?mulsd|vfn?m(add|sub)\d+sd|(fmul|fn?madd|fn?msub)\s+d\d+)\b"),
    ),
}

# One double-precision operation: its address, symbol, kind (a key of OPERATIONS), and whether
# it is packed.
Operation = tuple[str, str, str, bool]


def build(inlined: bool) -> str:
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
    if inlined:
        env["CARGO_PROFILE_BENCH_DEBUG"] = "line-tables-only"
    else:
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


def operations(binary: str) -> list[Operation]:
    """The double-precision divisions and multiplications of `binary`."""
    command = ["objdump", "-d", "-C", "--no-show-raw-insn", binary]
    output = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout
    found = []
    symbol = ""
    for line in output.splitlines():
        match = SYMBOL.match(line)
        if match:
            symbol = match.group(1)
            continue
        for kind, (packed, scalar) in OPERATIONS.items():
            if packed.search(line) or scalar.search(line):
                address = line.split(":", 1)[0].strip()
                found.append((address, symbol, kind, bool(packed.search(line))))
    return found


def calls_fma(binary: str) -> bool:
    """Whether `binary` uses the C library's `fma`."""
    output = subprocess.run(["nm", binary], check=True, stdout=subprocess.PIPE, text=True).stdout
    return any(re.search(r" _?fma(@|$)", line) for line in output.splitlines())


def call_chains(binary: str, addresses: list[str]) -> list[list[tuple[str, str]]]:
    """For each address, the (function, place) pairs of its line table, from the innermost
    inlined call outwards; a function's place is the line inside it."""
    command = ["addr2line", "-a", "-i", "-f", "-C", "-e", binary]
    output = subprocess.run(
        command, input="\n".join(addresses), check=True, stdout=subprocess.PIPE, text=True
    ).stdout
    chains: list[list[str]] = []
    for line in output.splitlines():
        if re.fullmatch(r"0x[0-9a-f]+", line):
            chains.append([])
        else:
            chains[-1].append(re.sub(r" \(discriminator \d+\)$", "", line))
    if len(chains) != len(addresses):
        sys.exit("check_vectorised: addr2line did not answer for every address")
    return [list(zip(chain[::2], chain[1::2], strict=True)) for chain in chains]


def copies(binary: str, inlined: bool) -> dict[str, dict[tuple[str, ...], list[int]]]:
    """Per loop, the [packed, scalar] operations of each copy: a copy is the symbol that holds
    it and, if `inlined`, the calls through which the loop came there."""
    found = operations(binary)
    counts: dict[str, dict[tuple[str, ...], list[int]]] = {name: {} for name in LOOPS}
    chains = call_chains(binary, [address for address, *_ in found]) if inlined else None
    for i, (_, symbol, kind, packed) in enumerate(found):
        if chains is None:
            if ONE_POINT.search(symbol) or UNUSED.search(symbol):
                continue
            match, copy = LOOP.search(symbol), (symbol,)
        else:
            # The outermost loop function of the chain, and the calls around it.
            chain = chains[i]
            at = max((k for k, (name, _) in enumerate(chain) if LOOP.match(name)), default=None)
            if at is None:
                continue
            if ONE_POINT.search(chain[at][0]) or UNUSED.search(chain[at][0]):
                continue
            match = LOOP.match(chain[at][0])
            calls = (f"{name} at {place}" for name, place in chain[at + 1 :])
            copy = (symbol, chain[at][0], *calls)
        if match and LOOPS[match.group(1)][1] == kind:
            count = counts[match.group(1)].setdefault(copy, [0, 0])
            count[0 if packed else 1] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--binary", help="check this binary instead of building the benchmark")
    args = parser.parse_args()
    machine = platform.machine().lower()
    if machine not in ARM64 | X86_64:
        sys.exit(f"check_vectorised: no packed operations known for {machine}")
    inlined = platform.system() == "Linux"
    binary = args.binary or build(inlined)
    counts = copies(binary, inlined)
    print(f"Packed and scalar operations per copy of each loop in {binary} ({machine}):")
    failed = []
    for name, (machines, kind) in LOOPS.items():
        if machine not in machines:
            continue
        print(f"{name} ({kind}s):")
        if not counts[name]:
            print("  no copy found")
            failed.append(f"{name}: no copy found (renamed, or never called?)")
        for copy, (packed, scalar) in sorted(counts[name].items()):
            print(
                f"  {packed:3} {scalar:3}  {'ok' if packed else 'NONE':4}  {' < '.join(copy[:2])}"
            )
            if not packed:
                failed.append("\n    < ".join(copy))
    loops = {copy[1] if inlined else copy[0] for name in FORMS for copy in counts[name]}
    for kind in sorted({kind for loop in loops for kind in INSTRUCTIONS.findall(loop)}):
        for name, forms in FORMS.items():
            for form in forms:
                wanted = re.compile(rf"\b{name}\b.*\b{form}\b.*\b{kind}\b")
                if not any(wanted.search(loop) for loop in loops):
                    failed.append(f"{name}: no copy found for {form} and {kind} (unrolled?)")
    library_fma = machine in X86_64 and calls_fma(binary)
    if library_fma:
        print(
            "\nThe binary calls the C library's fma: a multiply-add of the loops for AVX2 and FMA "
            "is outside the function compiled for them (absrbrs/src/cpu.rs; see CONTRIBUTING.md, "
            "'Keeping the hot loops vectorised').",
            file=sys.stderr,
        )
    if failed:
        print(
            "\nThese copies have no packed operation, and no longer vectorise (see "
            "CONTRIBUTING.md, 'Keeping the hot loops vectorised'):\n  " + "\n  ".join(failed),
            file=sys.stderr,
        )
    return 1 if failed or library_fma else 0


if __name__ == "__main__":
    sys.exit(main())
