"""The cross-section reference: tight balls, the windows, and identities of the derivatives."""

from flint import arb, ctx

from absrbrs_reference.generators import cross_section as cs


def test_records_cover_the_conditions_and_are_tight():
    bits, records = cs.generate()
    assert bits == 512
    assert len(records) == len(cs.CONDITIONS) == 6
    for r in records:
        assert len(r["inputs"]["grid"]) == 201
        for name, out in r["outputs"].items():
            assert len(out["hi"]) == 201, name
            for hi, err in zip(out["hi"], out["err"], strict=True):
                assert err <= 2.0**-100 * abs(hi) or (hi == 0 and err < 1e-100), name


def test_windows_at_the_grid_edges():
    lines = cs.lines()
    partition = cs.partition_values(296.0)
    condition = cs.CONDITIONS[0]
    # Line 3's window [985, 995) ends at the first grid point, which it excludes; line 5's
    # starts beyond the grid.
    for k in (3, 5):
        values = cs.evaluate([lines[k]], condition, partition)["values"]
        assert all(v == 0 for v in values), k
    # Line 4's window [1005, 1015) starts at the last grid point, which it includes.
    values = cs.evaluate([lines[4]], condition, partition)["values"]
    assert all(v == 0 for v in values[:-1]) and values[-1] > 0
    # Line 0's window [995, 1005) holds every grid point but the last.
    values = cs.evaluate([lines[0]], condition, partition)["values"]
    assert all(v > 0 for v in values[:-1]) and values[-1] == 0


def test_derivative_scales_bound_the_derivatives_and_vanish_with_pressure():
    _, records = cs.generate()
    for r in records:
        for s in cs.STATES:
            d, scale = r["outputs"][f"d_{s}"], r["outputs"][f"scale_{s}"]
            assert all(abs(a) <= b for a, b in zip(d["hi"], scale["hi"], strict=True))
    # At p = 0 the line state does not depend on the VMR.
    at_zero_pressure = next(r for r in records if r["inputs"]["pressure"] == 0.0)
    assert all(v == 0 for v in at_zero_pressure["outputs"]["d_vmr"]["hi"])


def test_kernel_at_the_centre():
    with ctx.workprec(256):
        k, k_x, k_y = cs.kernel(arb(0), arb(0))
        assert abs(k - 1) < arb(2) ** -120
        assert k_x == 0 or abs(k_x) < arb(2) ** -120
        # K_y(0, 0) = −2/√π.
        assert abs(k_y + 2 / arb.pi().sqrt()) < arb(2) ** -120
