"""The reference with the lines tapered: tight balls, bounding scales, and the identities that tie
it to the reference with mixing."""

import sys
from fractions import Fraction

from flint import arb, ctx

from absrbrs_reference.generators import cross_section as cs
from absrbrs_reference.generators import cross_section_mixing as mix
from absrbrs_reference.generators import cross_section_taper as tap
from absrbrs_reference.generators import line_state


def test_records_are_tight_and_bounded_by_their_scales():
    bits, records = tap.generate()
    assert bits == 512
    assert [r["case"] for r in records] == [f"condition={k}" for k in range(6)]
    for k, r in enumerate(records):
        n = 8 + (2 * 2 * len(line_state.FIELDS) if k in mix.FIELD_CONDITIONS else 0)
        assert len(r["outputs"]) == n
        for name, out in r["outputs"].items():
            scale = r["outputs"][f"scale_{name.removeprefix('d_').removeprefix('scale_')}"]
            assert len(out["hi"]) == len(cs.LINE_GRID), name
            for hi, err, size in zip(out["hi"], out["err"], scale["hi"], strict=True):
                assert err <= 2.0**-90 * size or (size < sys.float_info.min and err < 1e-100), name
                assert abs(hi) <= size, name


def test_it_is_the_mixed_line_times_the_taper_about_the_shifted_centre():
    condition = mix.CONDITIONS[3]
    partition = cs.partition_values(condition[0])
    line = mix.lines()[0]
    tapered = tap.evaluate([line], condition, partition)["values"]
    plain = mix.evaluate([line], condition, partition)
    with ctx.workprec(cs.PRECISION_BITS):
        q, _ = cs.state_derivatives(line, condition, partition)
        rows = (cs.LINE_GRID, tapered, plain["values"], plain["scale_values"])
        for nu, t, v, scale in zip(*rows, strict=True):
            u = (line_state.exact(nu) - q["centre"]) / line_state.exact(cs.CUTOFF)
            assert abs(t - v * (1 - u * u) ** 2) <= arb(2) ** -110 * scale, nu


def test_a_line_without_a_shift_vanishes_at_its_cutoff():
    line = dict(mix.lines()[0], delta_air=0.0, delta_self=0.0)
    line |= {"mixing_y": [0.0] * 4, "mixing_g": [0.0] * 4}
    out = tap.evaluate([line], (296.0, 101325.0, 0.0), cs.partition_values(296.0))
    values = dict(zip(cs.LINE_GRID, out["values"], strict=True))
    assert line["nu"] - cs.CUTOFF == 995.0
    assert values[995.0] == 0
    assert all(v > 0 for nu, v in values.items() if 995.0 < nu < 1005.0)


def test_the_derivatives_are_those_of_the_values():
    """Central differences of σ itself, at fixed T (the partition values belong to a T)."""
    t, p, vmr = (Fraction(v) for v in mix.CONDITIONS[4])
    partition = cs.partition_values(float(t))
    lines = mix.lines()
    out = tap.evaluate(lines, (t, p, vmr), partition)
    h = Fraction(1, 2**60)
    steps = {"pressure": (p * h, 0), "vmr": (0, h)}
    with ctx.workprec(cs.PRECISION_BITS):
        for state, (dp, dx) in steps.items():
            plus, minus = (
                tap.evaluate(lines, (t, p + s * dp, vmr + s * dx), partition) for s in (1, -1)
            )
            two_h = 2 * line_state.exact(dp + dx)
            rows = (plus["values"], minus["values"], out[f"d_{state}"], out[f"scale_{state}"])
            for a, b, d, scale in zip(*rows, strict=True):
                assert abs((a - b) / two_h - d) <= arb(2) ** -50 * (scale + abs(d)), state
