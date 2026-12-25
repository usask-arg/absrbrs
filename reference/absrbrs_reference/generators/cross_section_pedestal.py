"""Brute-force cross sections with each line's pedestal subtracted, and their derivatives.

σ(ν) = Σ A·[Re w(x + iy) − Re w(x_W + iy)] over the lines whose window holds ν, with
x_W = W/σ_D and the lines, windows, W, A, x and y of `cross_section`. The derivative with respect
to θ is Σ (Re[∂A·w + A·w′·(∂x + i ∂y)] − Re[∂A·w_W + A·w′_W·(∂x_W + i ∂y)]), with
∂x_W = −x_W ∂σ_D/σ_D: both parts in complex form, without the coefficients of the engine. The
derivatives of q = (A, ν₀′, σ_D, y) are those of `cross_section`.

Scales, for the error bounds: σ's is Σ A (K + K_W), and a derivative's
Σ |∂A| (K + K_W) + A [(|∂x| + |∂y|)·|w′| + (|∂x_W| + |∂y|)·|w′_W|], the sizes of the terms before
the two parts cancel.

One record per condition (case ``condition=<k>``), on `cross_section.LINE_GRID`: ``values``,
``scale_values``, ``d_<state>`` and ``scale_<state>``, and at `FIELD_CONDITIONS` also
``d_<field>[<k>]`` and ``scale_<field>[<k>]`` for the lines k of `FIELD_LINES`.
"""

from __future__ import annotations

from flint import acb, arb, ctx

from absrbrs_reference.generators import cross_section as cs
from absrbrs_reference.generators import line_state
from absrbrs_reference.generators.cross_section_mixing import kernel
from absrbrs_reference.records import record

#: (T K, p Pa, VMR): 1 atm; p = 0, where the pedestals of the Gaussians vanish; pure absorber;
#: low and high T; and a low pressure (a Doppler core).
CONDITIONS = [
    (296.0, 101325.0, 0.01),
    (296.0, 0.0, 0.5),
    (250.0, 30000.0, 1.0),
    (150.0, 101325.0, 0.2),
    (1000.0, 50000.0, 0.05),
    (260.0, 300.0, 0.1),
]
#: The conditions (indices into `CONDITIONS`) and the lines of the line-field derivatives: a line
#: with every field, and one without n_self and δ_self.
FIELD_CONDITIONS = (3, 5)
FIELD_LINES = (0, 1)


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
    with ctx.workprec(cs.PRECISION_BITS):
        for k, line in enumerate(lines):
            q, directions = cs.state_derivatives(line, condition, partition)
            directions = {s: directions[s] for s in cs.STATES}
            if k in field_lines:
                _, fields = cs.field_derivatives(line, condition, partition)
                directions |= {f"{f}[{k}]": fields[f] for f in line_state.FIELDS}
            a, width = q["amplitude"], q["doppler_width"]
            x_w = line_state.exact(cs.CUTOFF) / width
            w_w, dw_w = kernel(x_w, q["y"])
            for i, nu in enumerate(cs.LINE_GRID):
                # The window test in double arithmetic, as the engine makes it.
                if not (line["nu"] - cs.CUTOFF <= nu < line["nu"] + cs.CUTOFF):
                    continue
                x = (line_state.exact(nu) - q["centre"]) / width
                w, dw = kernel(x, q["y"])
                out["values"][i] += a * (w.real - w_w.real)
                out["scale_values"][i] += a * (w.real + w_w.real)
                for name, d in directions.items():
                    da, dy = d["amplitude"], d["y"]
                    dx = -(d["centre"] + x * d["doppler_width"]) / width
                    dx_w = -x_w * d["doppler_width"] / width
                    line_term = da * w + a * dw * acb(dx, dy)
                    pedestal = da * w_w + a * dw_w * acb(dx_w, dy)
                    out[f"d_{name}"][i] += line_term.real - pedestal.real
                    out[f"scale_{name}"][i] += abs(da) * (w.real + w_w.real) + a * (
                        (abs(dx) + abs(dy)) * abs(dw) + (abs(dx_w) + abs(dy)) * abs(dw_w)
                    )
    return out


def generate() -> tuple[int, list[dict]]:
    records = []
    lines = cs.lines()
    for k, condition in enumerate(CONDITIONS):
        partition = cs.partition_values(condition[0])
        inputs = {
            "temperature": condition[0],
            "pressure": condition[1],
            "vmr": condition[2],
            "cutoff": cs.CUTOFF,
            "grid": cs.LINE_GRID,
            "lines": lines,
            "partition": partition,
            "subtract_pedestal": True,
        }
        field_lines = FIELD_LINES if k in FIELD_CONDITIONS else ()
        outputs = evaluate(lines, condition, partition, field_lines)
        records.append(
            record("cross_section_pedestal", f"condition={k}", inputs, outputs, label="certified")
        )
    return cs.PRECISION_BITS, records
