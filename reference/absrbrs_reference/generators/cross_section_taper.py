"""Brute-force cross sections with line mixing and each line tapered, and their derivatives.

σ(ν) = Σ T·Re[c w] over the lines whose window holds ν, with T = (1 − (ν − ν₀′)²/W²)² and the
lines, their mixing, c, w and the windows of `cross_section_mixing`. In complex form
∂σ/∂θ = Σ T·Re[∂c·w + c·w′·(∂x + i ∂y)] + ∂T·Re[c w], with ∂T = 4 (ν − ν₀′) (1 − (ν − ν₀′)²/W²)/W²
times ∂ν₀′.

Scales, for the error bounds: those of `cross_section_mixing` times |t|, t = 1 − (ν − ν₀′)²/W²,
and for a derivative also 4 |(ν − ν₀′) ∂ν₀′|/W² times that of σ. T = t², and its slope 4 (ν − ν₀′)
t/W², vanish at the cutoff by the cancellation in t: with an error of t relative to 1, theirs are
relative to |t| and to 4 |ν − ν₀′|/W².

One record per condition (case ``condition=<k>``), on `cross_section.LINE_GRID`: ``values``,
``scale_values``, ``d_<state>`` and ``scale_<state>``, and at `FIELD_CONDITIONS` also
``d_<field>[<k>]`` and ``scale_<field>[<k>]`` for the lines k of `FIELD_LINES`.
"""

from __future__ import annotations

from flint import acb, arb, ctx

from absrbrs_reference.generators import cross_section as cs
from absrbrs_reference.generators import cross_section_mixing as mixing
from absrbrs_reference.generators import line_state
from absrbrs_reference.records import record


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
        cutoff = line_state.exact(cs.CUTOFF)
        for k, line in enumerate(lines):
            q, dq = cs.state_derivatives(line, condition, partition)
            (r, m), d_mixing = mixing.mixing(line, condition)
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
                offset = line_state.exact(nu) - q["centre"]
                inside = 1 - (offset / cutoff) ** 2
                taper, slope = inside**2, 4 * offset * inside / cutoff**2
                taper_size, slope_size = abs(inside), 4 * abs(offset) / cutoff**2
                x = offset / q["doppler_width"]
                w, dw = mixing.kernel(x, q["y"])
                sigma = (c * w).real
                scale = a * (abs(r) * w.real + abs(m) * abs(w))
                out["values"][i] += taper * sigma
                out["scale_values"][i] += taper_size * scale
                for name, d, (dr, dm) in directions:
                    dx = -(d["centre"] + x * d["doppler_width"]) / q["doppler_width"]
                    da, dy = d["amplitude"], d["y"]
                    dc = da * acb(r, -m) + a * acb(dr, -dm)
                    line_term = (dc * w + c * dw * acb(dx, dy)).real
                    out[f"d_{name}"][i] += taper * line_term + slope * d["centre"] * sigma
                    out[f"scale_{name}"][i] += (
                        taper_size
                        * (
                            (abs(da * r) + abs(a * dr)) * w.real
                            + (abs(da * m) + abs(a * dm)) * abs(w)
                            + a * (abs(r) + abs(m)) * (abs(dx) + abs(dy)) * abs(dw)
                        )
                        + slope_size * abs(d["centre"]) * scale
                    )
    return out


def generate() -> tuple[int, list[dict]]:
    records = []
    line_list = mixing.lines()
    for k, condition in enumerate(mixing.CONDITIONS):
        partition = cs.partition_values(condition[0])
        inputs = {
            "temperature": condition[0],
            "pressure": condition[1],
            "vmr": condition[2],
            "cutoff": cs.CUTOFF,
            "grid": cs.LINE_GRID,
            "lines": line_list,
            "partition": partition,
            "mixing_temperature": list(mixing.NODES),
            "taper": True,
        }
        field_lines = mixing.FIELD_LINES if k in mixing.FIELD_CONDITIONS else ()
        outputs = evaluate(line_list, condition, partition, field_lines)
        records.append(
            record("cross_section_taper", f"condition={k}", inputs, outputs, label="certified")
        )
    return cs.PRECISION_BITS, records
