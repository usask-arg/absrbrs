"""Brute-force cross sections with first-order line mixing, and their derivatives.

σ(ν) = Σ A·[(1 + p²G) Re w + p Y Im w] over the lines whose window holds ν, with p the total
pressure in atm, Y and G linear in T between `NODES` (the end segments extended beyond them),
and the lines, windows, A, x and y of `cross_section`. In complex form σ = Σ Re[c w] with
c = A (r − i m), r = 1 + p²G and m = p Y, so that ∂σ/∂θ = Σ Re[∂c·w + c·w′·(∂x + i ∂y)], with
∂c = ∂A (r − i m) + A (∂r − i ∂m). It is evaluated in this form, without the Cauchy–Riemann
equations that the engine's coefficients use.

The derivatives of q = (A, ν₀′, σ_D, y) are those of `cross_section`, and those of r and m the
same kind of central difference, along the segment of the condition's own temperature: at a
node, the segment above it.

Scales, for the error bounds: with a kernel whose error in K is relative to K, in Im w relative
to |w| and in w′ relative to |w′|, σ's is Σ A (|r| K + |m| |w|), and a derivative's is
Σ (|∂A r| + |A ∂r|) K + (|∂A m| + |A ∂m|) |w| + A (|r| + |m|)(|∂x| + |∂y|) |w′|.

One record per condition (case ``condition=<k>``), on `cross_section.LINE_GRID`: ``values``,
``scale_values``, ``d_<state>`` and ``scale_<state>``, and at `FIELD_CONDITIONS` also
``d_<field>[<k>]`` and ``scale_<field>[<k>]`` for the lines k of `FIELD_LINES`.
"""

from __future__ import annotations

from fractions import Fraction

from flint import acb, arb, ctx

from absrbrs_reference.generators import cross_section as cs
from absrbrs_reference.generators import line_state
from absrbrs_reference.records import record

NODES = (200.0, 250.0, 296.0, 340.0)
#: Y (atm⁻¹) and G (atm⁻²) at the nodes, for each of `cross_section.LINES`: of the size and the
#: signs of those of strong bands, and none for the third and the last line.
Y = (
    (0.31, 0.22, 0.17, 0.15),
    (-0.52, -0.41, -0.33, -0.3),
    (0.0, 0.0, 0.0, 0.0),
    (0.05, 0.04, 0.045, 0.03),
    (-0.08, 0.02, 0.05, 0.06),
    (0.0, 0.0, 0.0, 0.0),
)
G = (
    (-0.06, -0.035, -0.02, -0.015),
    (0.11, 0.08, 0.05, 0.04),
    (0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0),
    (0.01, 0.0, -0.02, -0.01),
    (0.0, 0.0, 0.0, 0.0),
)

#: (T K, p Pa, VMR): at a node and 1 atm; at a node with pure absorber; p = 0 (r = 1 and m = 0,
#: but not their derivatives with respect to p); below and above the nodes; and a low pressure
#: (a Doppler core).
CONDITIONS = [
    (296.0, 101325.0, 0.01),
    (250.0, 30000.0, 1.0),
    (296.0, 0.0, 0.5),
    (170.0, 101325.0, 0.2),
    (380.0, 200000.0, 0.05),
    (260.0, 300.0, 0.1),
]
#: The conditions (indices into `CONDITIONS`) and the lines of the line-field derivatives: a line
#: with every field, and one without n_self and δ_self.
FIELD_CONDITIONS = (3, 5)
FIELD_LINES = (0, 1)


def lines() -> list[dict]:
    """The lines of `cross_section.lines`, with their coefficients."""
    return [
        dict(line, mixing_y=list(y), mixing_g=list(g))
        for line, y, g in zip(cs.lines(), Y, G, strict=True)
    ]


def segment(t: Fraction) -> int:
    """The lower node of the segment of T: the first or the last segment outside the nodes, and
    at a node the segment above it."""
    below = sum(1 for node in NODES if Fraction(node) <= t)
    return min(max(below - 1, 0), len(NODES) - 2)


def on_segment(values: list[float], i: int, t: Fraction) -> Fraction:
    """The coefficient at T on the straight line through the nodes i and i + 1 (exact)."""
    t0, t1 = Fraction(NODES[i]), Fraction(NODES[i + 1])
    v0, v1 = Fraction(values[i]), Fraction(values[i + 1])
    return v0 + (v1 - v0) * (t - t0) / (t1 - t0)


def mixing_at(line: dict, i: int, t: Fraction, p: Fraction) -> tuple[Fraction, Fraction]:
    """(r, m) of a line at (T, p Pa) on the segment i (exact)."""
    p_atm = p / 101325
    y, g = (on_segment(line[name], i, t) for name in ("mixing_y", "mixing_g"))
    return 1 + p_atm * p_atm * g, p_atm * y


def mixing(line: dict, condition: tuple[float, float, float]) -> tuple[tuple, dict]:
    """(r, m) of a line, and their derivatives with respect to each of STATES."""
    t, p, _ = (Fraction(v) for v in condition)
    i = segment(t)
    dt, dp = t * cs.STEP, max(p, Fraction(1000)) * cs.STEP

    def difference(plus: tuple, minus: tuple, h: Fraction) -> tuple:
        return tuple(line_state.exact((a - b) / (2 * h)) for a, b in zip(plus, minus, strict=True))

    d = {
        "temperature": difference(mixing_at(line, i, t + dt, p), mixing_at(line, i, t - dt, p), dt),
        "pressure": difference(mixing_at(line, i, t, p + dp), mixing_at(line, i, t, p - dp), dp),
        "vmr": (arb(0), arb(0)),
    }
    return tuple(line_state.exact(v) for v in mixing_at(line, i, t, p)), d


def kernel(x: arb, y: arb) -> tuple[acb, acb]:
    """w and w′ at x + iy: Re w resolved to `cross_section.TARGET_BITS` relative to itself, Im w
    relative to |w|, and w′ relative to |w′|."""
    bits = cs.PRECISION_BITS
    while bits <= cs.MAX_BITS:
        with ctx.workprec(bits):
            z = acb(x, y)
            w = (-(z * z)).exp() * (-acb(0, 1) * z).erfc()
            dw = -2 * z * w + 2 * acb(0, 1) / arb.pi().sqrt()
            tol = arb(2) ** -cs.TARGET_BITS
            if (
                w.real.rad() <= abs(w.real.mid()) * tol
                and w.imag.rad() <= abs(w).mid() * tol
                and max(dw.real.rad(), dw.imag.rad()) <= abs(dw).mid() * tol
            ):
                return w, dw
        bits *= 2
    raise ArithmeticError(f"w({x.str(10)}, {y.str(10)}) not resolved by {cs.MAX_BITS} bits")


def evaluate(
    lines: list[dict],
    condition: tuple[float, float, float],
    partition: list[dict],
    field_lines: tuple[int, ...] = (),
) -> dict[str, list[arb]]:
    """σ and its state derivatives, and the derivatives with respect to the fields of the lines
    `field_lines`, with their scales, on `cross_section.LINE_GRID`."""
    n = len(cs.LINE_GRID)
    names = ["values", *(f"d_{s}" for s in cs.STATES)]
    names += [f"d_{f}[{k}]" for k in field_lines for f in line_state.FIELDS]
    out = {name: [arb(0)] * n for name in names}
    out.update({name.replace("d_", "scale_", 1): [arb(0)] * n for name in names[1:]})
    out["scale_values"] = [arb(0)] * n
    zero = (arb(0), arb(0))
    with ctx.workprec(cs.PRECISION_BITS):
        for k, line in enumerate(lines):
            q, dq = cs.state_derivatives(line, condition, partition)
            (r, m), d_mixing = mixing(line, condition)
            directions = [(s, dq[s], d_mixing[s]) for s in cs.STATES]
            if k in field_lines:
                _, dq = cs.field_derivatives(line, condition, partition)
                directions += [(f"{f}[{k}]", dq[f], zero) for f in line_state.FIELDS]
            a = q["amplitude"]
            c = a * acb(r, -m)
            for i, nu in enumerate(cs.LINE_GRID):
                # The window test in double arithmetic, as the engine makes it.
                if not (line["nu"] - cs.CUTOFF <= nu < line["nu"] + cs.CUTOFF):
                    continue
                x = (line_state.exact(nu) - q["centre"]) / q["doppler_width"]
                w, dw = kernel(x, q["y"])
                size = abs(w)
                out["values"][i] += (c * w).real
                out["scale_values"][i] += a * (abs(r) * w.real + abs(m) * size)
                for name, d, (dr, dm) in directions:
                    dx = -(d["centre"] + x * d["doppler_width"]) / q["doppler_width"]
                    da, dy = d["amplitude"], d["y"]
                    dc = da * acb(r, -m) + a * acb(dr, -dm)
                    out[f"d_{name}"][i] += (dc * w + c * dw * acb(dx, dy)).real
                    out[f"scale_{name}"][i] += (
                        (abs(da * r) + abs(a * dr)) * w.real
                        + (abs(da * m) + abs(a * dm)) * size
                        + a * (abs(r) + abs(m)) * (abs(dx) + abs(dy)) * abs(dw)
                    )
    return out


def generate() -> tuple[int, list[dict]]:
    records = []
    line_list = lines()
    for k, condition in enumerate(CONDITIONS):
        partition = cs.partition_values(condition[0])
        inputs = {
            "temperature": condition[0],
            "pressure": condition[1],
            "vmr": condition[2],
            "cutoff": cs.CUTOFF,
            "grid": cs.LINE_GRID,
            "lines": line_list,
            "partition": partition,
            "mixing_temperature": list(NODES),
        }
        field_lines = FIELD_LINES if k in FIELD_CONDITIONS else ()
        outputs = evaluate(line_list, condition, partition, field_lines)
        records.append(
            record("cross_section_mixing", f"condition={k}", inputs, outputs, label="certified")
        )
    return cs.PRECISION_BITS, records
