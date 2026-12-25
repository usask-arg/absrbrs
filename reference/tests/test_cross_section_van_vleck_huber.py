"""The reference in the Van Vleck–Huber shape: tight balls, bounding scales, and the identities that
tie it to the references of the other shapes."""

import sys
from fractions import Fraction

import pytest
from flint import arb, ctx

from absrbrs_reference.generators import cross_section as cs
from absrbrs_reference.generators import cross_section_mixing as mix
from absrbrs_reference.generators import cross_section_pedestal as ped
from absrbrs_reference.generators import cross_section_taper as tap
from absrbrs_reference.generators import cross_section_van_vleck_huber as vvh
from absrbrs_reference.generators import line_state


def test_records_are_tight_and_bounded_by_their_scales():
    bits, records = vvh.generate()
    assert bits == 512
    assert [r["case"] for r in records] == [f"condition={k}" for k in range(6)]
    for k, r in enumerate(records):
        n = 8 + (2 * 2 * len(line_state.FIELDS) if k in vvh.FIELD_CONDITIONS else 0)
        assert len(r["outputs"]) == n
        for name, out in r["outputs"].items():
            scale = r["outputs"][f"scale_{name.removeprefix('d_').removeprefix('scale_')}"]
            assert len(out["hi"]) == len(vvh.GRID), name
            for hi, err, size in zip(out["hi"], out["err"], scale["hi"], strict=True):
                assert err <= 2.0**-90 * size or (size < sys.float_info.min and err < 1e-100), name
                assert abs(hi) <= size * (1 + 1e-15), name


@pytest.mark.parametrize("form", vvh.FORMS)
def test_far_from_zero_it_is_the_plain_line_times_the_ratio_of_the_radiation_terms(form):
    """Lines at 1000 cm⁻¹ have no images, and those of CO₂ and H₂O no share of air."""
    condition = mix.CONDITIONS[3]
    partition = cs.partition_values(condition[0])
    line = mix.lines()[0]
    if form == "subtract_pedestal":
        # The reference of the pedestals has no mixing.
        line |= {"mixing_y": [0.0] * 4, "mixing_g": [0.0] * 4}
    plain = {"plain": mix, "subtract_pedestal": ped, "taper": tap}[form]
    expected = plain.evaluate([line], condition, partition)
    out = vvh.evaluate([line], condition, partition, form, grid=cs.LINE_GRID)
    with ctx.workprec(cs.PRECISION_BITS):
        t = line_state.exact(condition[0])
        for i, nu in enumerate(cs.LINE_GRID):
            ratio = vvh.radiation(line_state.exact(nu), t)
            ratio /= vvh.radiation(line_state.exact(line["nu"]), t)
            tolerance = arb(2) ** -110 * ratio * expected["scale_values"][i]
            assert abs(out["values"][i] - ratio * expected["values"][i]) <= tolerance, nu
            # Of the derivatives, R(ν)/R(ν₀) depends on T alone.
            for state in ("pressure", "vmr"):
                tolerance = arb(2) ** -80 * ratio * expected[f"scale_{state}"][i]
                difference = out[f"d_{state}"][i] - ratio * expected[f"d_{state}"][i]
                assert abs(difference) <= tolerance, (state, nu)


def test_the_width_at_the_vmr_of_air_is_the_width_in_air():
    t, p = Fraction(250), Fraction(80000)
    with ctx.workprec(cs.PRECISION_BITS):
        for line in vvh.lines():
            share = vvh.SHARES.get(line["molecule"], Fraction(0))
            assert (share > 0) == (line["molecule"] in (7, 22))
            q = vvh.shape(line, t, p, share, arb(0), 1)
            air = line_state.line_shape(t, p, 0, line, arb(0), line["mass"])
            pure = vvh.shape(line, t, p, Fraction(1), arb(0), 1)
            alone = line_state.line_shape(t, p, 1, line, arb(0), line["mass"])
            for name in ("y", "centre"):
                assert abs(q[name] - air[name]) <= arb(2) ** -450 * abs(air[name])
                assert abs(pure[name] - alone[name]) <= arb(2) ** -450 * abs(alone[name])


def test_with_the_mirror_image_the_shape_is_even():
    """P(ν) + P(−ν) is even in ν, with mixing too, so σ is proportional to ν² (1 + O(ν²)) near 0."""
    line = vvh.lines()[0]
    grid = [0.0, 1e-6, 1e-3, 2e-3]
    condition = (296.0, 101325.0, 0.21)
    out = vvh.evaluate([line], condition, vvh.partition_values(296.0), "plain", grid=grid)["values"]
    assert out[0] == 0
    with ctx.workprec(cs.PRECISION_BITS):
        first, *others = (
            v / line_state.exact(nu) ** 2 for v, nu in zip(out[1:], grid[1:], strict=True)
        )
        # The line alone would change by about 2 ν/ν₀, 1e-3 of itself.
        for value, nu in zip(others, grid[2:], strict=True):
            assert 0 < abs(value / first - 1) <= 3 * nu**2


@pytest.mark.parametrize("form", vvh.FORMS)
def test_the_derivatives_are_those_of_the_values(form):
    """Central differences of σ itself, at fixed T (the partition values belong to a T), and with
    respect to two of the fields."""
    condition = (Fraction(380), Fraction(200000), Fraction(0.3))
    t, p, vmr = condition
    partition = vvh.partition_values(380.0)
    lines = vvh.lines()
    out = vvh.evaluate(lines, condition, partition, form, field_lines=(0,))
    h = Fraction(1, 2**60)

    def moved(field: str, d: Fraction) -> list[arb]:
        changed = [cs.perturbed(lines[0], field, d), *lines[1:]]
        return vvh.evaluate(changed, condition, partition, form)["values"]

    def at(dp: Fraction, dx: Fraction) -> list[arb]:
        return vvh.evaluate(lines, (t, p + dp, vmr + dx), partition, form)["values"]

    pairs = {
        "pressure": (at(p * h, 0), at(-p * h, 0), p * h),
        "vmr": (at(0, h), at(0, -h), h),
        "gamma_self[0]": (moved("gamma_self", h), moved("gamma_self", -h), h),
        "delta_air[0]": (moved("delta_air", h), moved("delta_air", -h), h),
    }
    with ctx.workprec(cs.PRECISION_BITS):
        for name, (plus, minus, step) in pairs.items():
            two_h = 2 * line_state.exact(step)
            rows = (plus, minus, out[f"d_{name}"], out[f"scale_{name}"])
            for a, b, d, scale in zip(*rows, strict=True):
                # (Beyond the line's window both are 0, the difference only to its precision.)
                tolerance = arb(2) ** -50 * scale + arb(2) ** -400
                assert abs((a - b) / two_h - d) <= tolerance, name


def test_the_derivative_with_respect_to_the_temperature_has_that_of_the_radiation_term():
    """σ/R(ν) and R(ν) apart: ∂σ/∂T − σ ∂ln R/∂T is R(ν) times the derivative of a sum of lines,
    which has no term in ν alone; at two points about a line without shift and width it is even."""
    line = dict(vvh.lines()[4], delta_air=0.0, delta_self=0.0, deltap_air=0.0)
    line |= {"mixing_y": [0.0] * 4, "mixing_g": [0.0] * 4}
    condition = (250.0, 50000.0, 0.1)
    out = vvh.evaluate([line], condition, vvh.partition_values(250.0), "plain", grid=[8.25, 8.75])
    with ctx.workprec(cs.PRECISION_BITS):
        t = line_state.exact(250)
        sides = []
        for i, nu in enumerate((8.25, 8.75)):
            u = line_state.exact(line_state.C2) * line_state.exact(nu) / t
            slope = -(u / u.sinh()) / t
            r = vvh.radiation(line_state.exact(nu), t)
            sides.append((out["d_temperature"][i] - slope * out["values"][i]) / r)
        assert abs(sides[0] - sides[1]) <= arb(2) ** -60 * abs(sides[0])
