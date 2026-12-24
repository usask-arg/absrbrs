"""The reference with the pedestals subtracted: tight balls, bounding scales, and the identities
that tie it to the reference with them."""

import sys
from fractions import Fraction

from flint import arb, ctx

from absrbrs_reference.generators import cross_section as cs
from absrbrs_reference.generators import cross_section_pedestal as ped
from absrbrs_reference.generators import line_state


def test_records_are_tight_and_bounded_by_their_scales():
    bits, records = ped.generate()
    assert bits == 512
    assert [r["case"] for r in records] == [f"condition={k}" for k in range(6)]
    for k, r in enumerate(records):
        n = 8 + (2 * 2 * len(line_state.FIELDS) if k in ped.FIELD_CONDITIONS else 0)
        assert len(r["outputs"]) == n
        for name, out in r["outputs"].items():
            scale = r["outputs"][f"scale_{name.removeprefix('d_').removeprefix('scale_')}"]
            assert len(out["hi"]) == len(cs.LINE_GRID), name
            for hi, err, size in zip(out["hi"], out["err"], scale["hi"], strict=True):
                # Relative to the terms, which may cancel.
                assert err <= 2.0**-90 * size or (size < sys.float_info.min and err < 1e-100), name
                assert abs(hi) <= size, name


def test_it_is_the_plain_sum_less_a_constant_per_line():
    condition = ped.CONDITIONS[3]
    partition = cs.partition_values(condition[0])
    line = [cs.lines()[0]]
    less = ped.evaluate(line, condition, partition)
    plain = cs.evaluate(line, condition, partition)
    at = [cs.GRID.index(nu) for nu in cs.LINE_GRID]
    with ctx.workprec(cs.PRECISION_BITS):
        for name in ("values", *(f"d_{s}" for s in cs.STATES)):
            taken = [plain[name][i] - v for i, v in zip(at, less[name], strict=True)]
            for nu, v in zip(cs.LINE_GRID, taken, strict=True):
                if nu < line[0]["nu"] + cs.CUTOFF:
                    assert abs(v - taken[0]) <= arb(2) ** -110 * abs(taken[0]), name
                else:
                    assert v == 0, name


def test_a_line_without_a_shift_vanishes_at_its_cutoff():
    line = dict(cs.lines()[0], delta_air=0.0, delta_self=0.0)
    condition = (296.0, 101325.0, 0.0)
    out = ped.evaluate([line], condition, cs.partition_values(296.0))
    by_nu = dict(zip(cs.LINE_GRID, out["values"], strict=True))
    value, scale = by_nu[995.0], out["scale_values"][cs.LINE_GRID.index(995.0)]
    assert line["nu"] - cs.CUTOFF == 995.0
    assert abs(value) <= arb(2) ** -110 * scale
    assert all(v > 0 for nu, v in by_nu.items() if 995.0 < nu < 1005.0)


def test_the_derivatives_are_those_of_the_values():
    """Central differences of σ itself, at fixed T (the partition values belong to a T)."""
    t, p, vmr = (Fraction(v) for v in ped.CONDITIONS[3])
    partition = cs.partition_values(float(t))
    lines = cs.lines()
    out = ped.evaluate(lines, (t, p, vmr), partition)
    h = Fraction(1, 2**60)
    steps = {"pressure": (p * h, 0), "vmr": (0, h)}
    with ctx.workprec(cs.PRECISION_BITS):
        for state, (dp, dx) in steps.items():
            plus, minus = (
                ped.evaluate(lines, (t, p + s * dp, vmr + s * dx), partition) for s in (1, -1)
            )
            two_h = 2 * line_state.exact(dp + dx)
            rows = (plus["values"], minus["values"], out[f"d_{state}"], out[f"scale_{state}"])
            for a, b, d, scale in zip(*rows, strict=True):
                assert abs((a - b) / two_h - d) <= arb(2) ** -50 * (scale + abs(d)), state
