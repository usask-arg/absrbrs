"""The reference with line mixing: tight balls, the coefficients at a condition, and the limits
and identities that tie it to the reference without mixing."""

import sys
from fractions import Fraction

from flint import arb, ctx

from absrbrs_reference.generators import cross_section as cs
from absrbrs_reference.generators import cross_section_mixing as mix
from absrbrs_reference.generators import line_state


def test_records_are_tight():
    bits, records = mix.generate()
    assert bits == 512
    assert [r["case"] for r in records] == [f"condition={k}" for k in range(6)]
    for k, r in enumerate(records):
        n = 8 + (2 * 2 * len(line_state.FIELDS) if k in mix.FIELD_CONDITIONS else 0)
        assert len(r["outputs"]) == n
        for name, out in r["outputs"].items():
            assert len(out["hi"]) == len(cs.LINE_GRID), name
            for hi, err in zip(out["hi"], out["err"], strict=True):
                tiny = abs(hi) < sys.float_info.min and err < 1e-100
                assert err <= 2.0**-90 * abs(hi) or tiny, name


def test_scales_bound_the_values_and_the_derivatives():
    _, records = mix.generate()
    for r in records:
        for name, out in r["outputs"].items():
            if name.startswith("scale_"):
                continue
            scale = r["outputs"][f"scale_{name.removeprefix('d_')}"]
            assert all(abs(v) <= s for v, s in zip(out["hi"], scale["hi"], strict=True)), name


def test_coefficients_are_linear_between_the_nodes_and_beyond():
    line = {"mixing_y": [1.0, 2.0, 8.0, 7.0], "mixing_g": [4.0, 3.0, 3.0, 0.0]}
    atm = 101325.0
    for t, y, dy, g, dg in [
        (200.0, 1, Fraction(1, 50), 4, Fraction(-1, 50)),
        (225.0, Fraction(3, 2), Fraction(1, 50), Fraction(7, 2), Fraction(-1, 50)),
        (250.0, 2, Fraction(6, 46), 3, 0),
        (296.0, 8, Fraction(-1, 44), 3, Fraction(-3, 44)),
        (340.0, 7, Fraction(-1, 44), 0, Fraction(-3, 44)),
        (150.0, 0, Fraction(1, 50), 5, Fraction(-1, 50)),
        (384.0, 6, Fraction(-1, 44), -3, Fraction(-3, 44)),
    ]:
        for p in (1, 2):
            with ctx.workprec(cs.PRECISION_BITS):
                (r, m), d = mix.mixing(line, (t, p * atm, 0.1))
                exact = line_state.exact
                assert r == 1 + p * p * exact(g) and m == p * exact(y), t
                expected = {
                    "temperature": (p * p * exact(dg), p * exact(dy)),
                    "pressure": (2 * p * exact(g) / 101325, exact(y) / 101325),
                    "vmr": (0, 0),
                }
                for state, values in expected.items():
                    for got, want in zip(d[state], values, strict=True):
                        assert abs(got - want) <= arb(2) ** -150, (t, state)


def test_without_coefficients_it_is_the_reference_without_mixing():
    condition = cs.CONDITIONS[4]
    partition = cs.partition_values(condition[0])
    zero = [dict(line, mixing_y=[0.0] * 4, mixing_g=[0.0] * 4) for line in cs.lines()]
    out = mix.evaluate(zero, condition, partition, (0,))
    plain = cs.evaluate(cs.lines(), condition, partition)
    fields = cs.evaluate_lines(cs.lines(), condition, partition)
    at = [cs.GRID.index(nu) for nu in cs.LINE_GRID]
    expected = {name: [plain[name][i] for i in at] for name in ("values", "d_temperature")}
    expected |= {f"d_{f}[0]": fields[f"d_{f}[0]"] for f in line_state.FIELDS}
    with ctx.workprec(cs.PRECISION_BITS):
        for name, row in expected.items():
            scale = out[f"scale_{name.removeprefix('d_')}"]
            for v, want, s in zip(out[name], row, scale, strict=True):
                assert abs(v - want) <= arb(2) ** -115 * s, name


def test_positive_y_moves_absorption_to_the_high_wavenumber_side():
    line = dict(cs.lines()[0], mixing_y=[0.3] * 4, mixing_g=[0.0] * 4, delta_air=0.0)
    line["delta_self"] = 0.0
    condition = (296.0, 101325.0, 0.0)
    values = mix.evaluate([line], condition, cs.partition_values(296.0))["values"]
    by_nu = dict(zip(cs.LINE_GRID, values, strict=True))
    assert by_nu[1001.0] > by_nu[999.0] and by_nu[1004.0] > by_nu[996.0]


def test_the_derivatives_are_those_of_the_values():
    """Central differences of σ itself, at fixed T (the partition values belong to a T)."""
    t, p, vmr = (Fraction(v) for v in mix.CONDITIONS[4])
    partition = cs.partition_values(float(t))
    lines = mix.lines()
    out = mix.evaluate(lines, (t, p, vmr), partition)
    h = Fraction(1, 2**60)
    steps = {"pressure": (0, p * h, 0), "vmr": (0, 0, h)}
    with ctx.workprec(cs.PRECISION_BITS):
        for state, (dt, dp, dx) in steps.items():
            plus, minus = (
                mix.evaluate(lines, (t + s * dt, p + s * dp, vmr + s * dx), partition)
                for s in (1, -1)
            )
            two_h = 2 * line_state.exact(dt + dp + dx)
            for a, b, d, scale in zip(
                plus["values"],
                minus["values"],
                out[f"d_{state}"],
                out[f"scale_{state}"],
                strict=True,
            ):
                # The kernel is resolved to 2^-120, so the difference to about 2^-60 of σ/θ.
                assert abs((a - b) / two_h - d) <= arb(2) ** -50 * (scale + abs(d)), state
