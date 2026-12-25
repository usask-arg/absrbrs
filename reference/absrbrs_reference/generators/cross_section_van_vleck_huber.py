"""Brute-force cross sections in the Van Vleck–Huber shape, with widths in air that already count
the absorber's own share of air, and their derivatives.

σ(ν) = R(ν) Σ [P(ν) + P(−ν)]/R(ν₀), with R(ν) = ν tanh(c₂ν/2T) and P the profile of a line within
its window: the mirror image P(−ν) is evaluated as it is written, at −ν. With x = (ν − ν₀′)/σ_D,
u = (ν − ν₀′)/W and x_W = W/σ_D, P is one of `FORMS`:

* ``plain``: A (r Re w + m Im w);
* ``subtract_pedestal``: A r [Re w(x + iy) − Re w(x_W + iy)] + A m (1 − u²) Im w;
* ``taper``: A (1 − u²)² (r Re w + m Im w).

Air holds a share s of the absorber (`SHARES`), and γ_air and δ_air are those of air, the
absorber's own part included. At the VMR v, y and ν₀′ − ν₀ are then
(1 − v)(q_air − s q_self)/(1 − s) + v q_self, with q_air and q_self their values in air alone and
in the absorber alone.

The derivatives of (A/R(ν₀), ν₀′, σ_D, y, r, m), and that of R(ν) with respect to T, are central
differences of these formulas, and that of P is in complex form, as in `cross_section_mixing`: none
of the engine's formulas for them is used.

Scales, for the error bounds, are those of `cross_section_mixing` with the pedestal's as in
`cross_section_pedestal` and the tapers' as in `cross_section_taper`, times R(ν), and for the
derivative with respect to T also |∂R(ν)/∂T| times that of σ.

One record per condition (case ``condition=<k>``), on `GRID`: ``values``, ``scale_values``,
``d_<state>`` and ``scale_<state>``, and at `FIELD_CONDITIONS` also ``d_<field>[<k>]`` and
``scale_<field>[<k>]`` for the lines k of `FIELD_LINES`.
"""

from __future__ import annotations

from fractions import Fraction

from flint import acb, arb, ctx

from absrbrs_reference.generators import cross_section as cs
from absrbrs_reference.generators import cross_section_mixing as mixing
from absrbrs_reference.generators import line_state
from absrbrs_reference.records import record

#: As `cross_section.ISOTOPOLOGUES`, for molecules in air and one that is not.
ISOTOPOLOGUES = {
    (7, 1): {"mass": 31.98983, "q_ref": 215.77347, "n": 1.0},
    (22, 1): {"mass": 28.006148, "q_ref": 467.10376, "n": 1.0},
    (1, 1): {"mass": 18.010565, "q_ref": 174.5813, "n": 1.5},
}
#: The shares of O₂ and N₂ in air.
SHARES = {7: Fraction(0.21), 22: Fraction(0.79)}

#: The columns of `cross_section.LINES`. With W = 5 and ν ≥ 0, the windows of the images of lines
#: 0, 1 and 2 end at 2.75, 1.3 and 4.4 cm⁻¹; that of line 3's image ends exactly at 0 (excluded),
#: where its own starts (included); and line 4 has no image. Line 1 has no n_self or δ_self.
LINES = [
    (7, 1, 2.25, 1e-25, 100.0, 0.048, 0.05, 0.75, 0.7, -0.002, 0.0, -0.003),
    (22, 1, 3.7, 3e-26, 500.0, 0.046, 0.048, 0.7, None, 0.003, 0.0, None),
    (1, 1, 0.6, 2e-25, 300.0, 0.09, 0.4, 0.68, 0.6, -0.01, 2e-5, -0.02),
    (7, 1, 5.0, 5e-26, 50.0, 0.045, 0.047, 0.74, None, 0.005, 0.0, None),
    (7, 1, 8.5, 7e-26, 1200.0, 0.04, 0.044, 0.65, 0.55, -0.005, 1e-5, 0.004),
]
#: Y (atm⁻¹) and G (atm⁻²) at `cross_section_mixing.NODES`; none for lines 2 and 3.
Y = (
    (0.31, 0.22, 0.17, 0.15),
    (-0.52, -0.41, -0.33, -0.3),
    (0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0),
    (-0.08, 0.02, 0.05, 0.06),
)
G = (
    (-0.06, -0.035, -0.02, -0.015),
    (0.11, 0.08, 0.05, 0.04),
    (0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0),
    (0.01, 0.0, -0.02, -0.01),
)

FORMS = ("plain", "subtract_pedestal", "taper")
#: (T K, p Pa, VMR) and the form: the VMR of O₂ in air, where its width is γ_air; pure absorber;
#: p = 0; no absorber, below and above the nodes of the mixing; and a low pressure (Doppler cores).
CONDITIONS = [
    ((296.0, 101325.0, 0.21), "subtract_pedestal"),
    ((250.0, 30000.0, 1.0), "subtract_pedestal"),
    ((296.0, 0.0, 0.5), "taper"),
    ((170.0, 101325.0, 0.0), "subtract_pedestal"),
    ((380.0, 200000.0, 0.0), "taper"),
    ((260.0, 10.0, 0.1), "plain"),
]
#: The conditions (indices into `CONDITIONS`), one of each form, and the lines of the line-field
#: derivatives: a line with every field, and one without n_self and δ_self.
FIELD_CONDITIONS = (3, 4, 5)
FIELD_LINES = (0, 1)

#: 0 to 14 cm⁻¹ every 0.1 (every window's edges but line 2's image's are on it), and points around
#: the centres of lines 0 and 1, whose σ_D are about 3e-6 and 5e-6 cm⁻¹: within the Gaussians at
#: p = 0, the Lorentzians at 10 Pa (γ_L ≈ 5e-6), and those at 1 atm.
_OFFSETS = [0.0, 1e-6, 2.5e-6, 6e-6, 1.5e-5, 4e-5, 1e-3, 0.01, 0.03]
_CLUSTERS = [nu + s * d for nu in (2.25, 3.7) for d in _OFFSETS for s in (-1.0, 1.0)]
GRID = sorted({*(k / 10 for k in range(141)), *_CLUSTERS})


def lines() -> list[dict]:
    """The line list, one dict per line, with the isotopologue's mass and the coefficients."""
    out = []
    for values, y, g in zip(LINES, Y, G, strict=True):
        line = dict(zip(cs.COLUMNS, values, strict=True))
        line["mass"] = ISOTOPOLOGUES[(line["molecule"], line["isotopologue"])]["mass"]
        out.append(line | {"mixing_y": list(y), "mixing_g": list(g)})
    return out


def partition_values(temperature: float) -> list[dict]:
    """`cross_section.partition_values` for `ISOTOPOLOGUES`."""
    return cs.partition_values(temperature, ISOTOPOLOGUES)


def radiation(nu: arb, t: arb) -> arb:
    """R = ν tanh(c₂ν/2T)."""
    return nu * (line_state.exact(line_state.C2) * nu / (2 * t)).tanh()


def shape(
    line: dict, t: Fraction, p: Fraction, vmr: Fraction, log_ratio: arb, node: int
) -> dict[str, arb]:
    """(A/R(ν₀), ν₀′, σ_D, y, r, m) of a line, with its mixing on the segment ``node``."""
    in_air, in_self = (
        line_state.line_shape(t, p, x, line, log_ratio, line["mass"]) for x in (0, 1)
    )
    s = SHARES.get(line["molecule"], Fraction(0))
    v, share = line_state.exact(vmr), line_state.exact(s)

    def mix(name: str) -> arb:
        # Air is the share s of the absorber and 1 − s of the rest.
        rest = (in_air[name] - share * in_self[name]) / (1 - share)
        return (1 - v) * rest + v * in_self[name]

    r, m = mixing.mixing_at(line, node, t, p)
    return {
        "amplitude": in_air["amplitude"]
        / radiation(line_state.exact(line["nu"]), line_state.exact(t)),
        "centre": mix("centre"),
        "doppler_width": in_air["doppler_width"],
        "y": mix("y"),
        "r": line_state.exact(r),
        "m": line_state.exact(m),
    }


def directions(
    line: dict, condition: tuple, partition: list[dict], fields: bool
) -> tuple[dict, dict[str, dict]]:
    """`shape` of a line, and its derivatives with respect to each of `cross_section.STATES` and,
    with ``fields``, each of the line's fields."""
    t, p, vmr = (Fraction(v) for v in condition)
    log_ratio, slope = cs.log_ratio(line, partition)
    node = mixing.segment(t)

    def difference(plus: dict, minus: dict, h: Fraction) -> dict:
        two_h = 2 * line_state.exact(h)
        return {name: (plus[name] - minus[name]) / two_h for name in plus}

    def moved(dt: Fraction, dp: Fraction, dx: Fraction) -> dict:
        ratio = log_ratio - slope * line_state.exact(dt)
        return shape(line, t + dt, p + dp, vmr + dx, ratio, node)

    zero = Fraction(0)
    steps = (t * cs.STEP, max(p, Fraction(1000)) * cs.STEP, cs.STEP)
    out = {}
    for k, state in enumerate(cs.STATES):
        delta = [steps[k] if j == k else zero for j in range(3)]
        out[state] = difference(moved(*delta), moved(*(-d for d in delta)), steps[k])
    for field in line_state.FIELDS if fields else ():
        value = line[field] if line[field] is not None else line[cs.DEFAULTS[field]]
        h = cs.STEP * max(abs(Fraction(value)), cs.FIELD_SCALES[field])
        plus, minus = (
            shape(cs.perturbed(line, field, d), t, p, vmr, log_ratio, node) for d in (h, -h)
        )
        d = difference(plus, minus, h)
        out[field] = {name: v if name in cs.ENTERS[field] else arb(0) for name, v in d.items()}
    return moved(zero, zero, zero), out


def profile(nu: arb, q: dict, dq: dict[str, dict], form: str, edge: tuple) -> dict[str, tuple]:
    """P(ν) and its derivatives in the directions ``dq``, each with its scale. ``edge`` is w and w′
    at x_W + iy."""
    cutoff = line_state.exact(cs.CUTOFF)
    a, width, r, m = q["amplitude"], q["doppler_width"], q["r"], q["m"]
    offset = nu - q["centre"]
    x = offset / width
    w, dw = mixing.kernel(x, q["y"])
    w_w, dw_w = edge
    inside = 1 - (offset / cutoff) ** 2
    # The factors of r Re w and of m Im w, their slopes in ν₀′ and the sizes of both.
    one, none = arb(1), arb(0)
    linear = (inside, 2 * offset / cutoff**2, abs(inside), 2 * abs(offset) / cutoff**2)
    squared = (
        inside**2,
        4 * offset * inside / cutoff**2,
        abs(inside),
        4 * abs(offset) / cutoff**2,
    )
    plain = (one, none, one, none)
    on_even, on_odd = {
        "plain": (plain, plain),
        "subtract_pedestal": (plain, linear),
        "taper": (squared, squared),
    }[form]
    pedestal = 1 if form == "subtract_pedestal" else 0
    even, odd = w.real - pedestal * w_w.real, w.imag
    even_size, odd_size = w.real + pedestal * w_w.real, abs(w)
    out = {
        "values": (
            a * (r * on_even[0] * even + m * on_odd[0] * odd),
            a * (abs(r) * on_even[2] * even_size + abs(m) * on_odd[2] * odd_size),
        )
    }
    x_w = cutoff / width
    for name, d in dq.items():
        da, dy, dr, dm = d["amplitude"], d["y"], d["r"], d["m"]
        dx = -(d["centre"] + x * d["doppler_width"]) / width
        dx_w = -x_w * d["doppler_width"] / width
        along = dw * acb(dx, dy)
        d_even = along.real - pedestal * (dw_w * acb(dx_w, dy)).real
        d_odd = along.imag
        moved = (abs(dx) + abs(dy)) * abs(dw)
        moved_even = moved + pedestal * (abs(dx_w) + abs(dy)) * abs(dw_w)
        shift = d["centre"]
        out[name] = (
            on_even[0] * ((da * r + a * dr) * even + a * r * d_even)
            + on_odd[0] * ((da * m + a * dm) * odd + a * m * d_odd)
            + shift * a * (on_even[1] * r * even + on_odd[1] * m * odd),
            on_even[2] * ((abs(da * r) + abs(a * dr)) * even_size + a * abs(r) * moved_even)
            + on_odd[2] * ((abs(da * m) + abs(a * dm)) * odd_size + a * abs(m) * moved)
            + abs(shift) * a * (on_even[3] * abs(r) * even_size + on_odd[3] * abs(m) * odd_size),
        )
    return out


def evaluate(
    lines: list[dict],
    condition: tuple,
    partition: list[dict],
    form: str,
    field_lines: tuple[int, ...] = (),
    grid: list[float] = GRID,
) -> dict[str, list[arb]]:
    """σ and its state derivatives, and the derivatives with respect to the fields of the lines
    `field_lines`, with their scales, on ``grid``."""
    names = ["values", *(f"d_{s}" for s in cs.STATES)]
    names += [f"d_{f}[{k}]" for k in field_lines for f in line_state.FIELDS]
    out = {name: [arb(0)] * len(grid) for name in names}
    out.update({f"scale_{name.removeprefix('d_')}": [arb(0)] * len(grid) for name in names})
    with ctx.workprec(cs.PRECISION_BITS):
        for k, line in enumerate(lines):
            q, dq = directions(line, condition, partition, k in field_lines)
            dq = {name if name in cs.STATES else f"{name}[{k}]": d for name, d in dq.items()}
            edge = mixing.kernel(line_state.exact(cs.CUTOFF) / q["doppler_width"], q["y"])
            for i, nu in enumerate(grid):
                # The window tests in double arithmetic, as the engine makes them.
                for centre, at in ((line["nu"], nu), (-line["nu"], -nu)):
                    if not (centre - cs.CUTOFF <= nu < centre + cs.CUTOFF):
                        continue
                    parts = profile(line_state.exact(at), q, dq, form, edge)
                    for name, (value, scale) in parts.items():
                        out[name if name == "values" else f"d_{name}"][i] += value
                        out[f"scale_{name}"][i] += scale
        t = Fraction(condition[0])
        h = t * cs.STEP
        for i, nu in enumerate(grid):
            at, plus, minus = (
                radiation(line_state.exact(nu), line_state.exact(v)) for v in (t, t + h, t - h)
            )
            slope = (plus - minus) / (2 * line_state.exact(h))
            sigma, scale = out["values"][i], out["scale_values"][i]
            for row in out.values():
                row[i] *= at
            out["d_temperature"][i] += slope * sigma
            out["scale_temperature"][i] += abs(slope) * scale
    return out


def generate() -> tuple[int, list[dict]]:
    records = []
    line_list = lines()
    for k, (condition, form) in enumerate(CONDITIONS):
        partition = partition_values(condition[0])
        inputs = {
            "temperature": condition[0],
            "pressure": condition[1],
            "vmr": condition[2],
            "cutoff": cs.CUTOFF,
            "grid": GRID,
            "lines": line_list,
            "partition": partition,
            "mixing_temperature": list(mixing.NODES),
            "van_vleck_huber": True,
            "self_in_air": True,
        }
        if form != "plain":
            inputs[form] = True
        field_lines = FIELD_LINES if k in FIELD_CONDITIONS else ()
        outputs = evaluate(line_list, condition, partition, form, field_lines)
        records.append(
            record(
                "cross_section_van_vleck_huber",
                f"condition={k}",
                inputs,
                outputs,
                label="certified",
            )
        )
    return cs.PRECISION_BITS, records
