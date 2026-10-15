"""The cross-section reference: tight balls, the windows, and identities of the derivatives."""

from itertools import pairwise

from flint import arb, ctx

from absrbrs_reference.generators import cross_section as cs


def test_records_cover_the_conditions_and_are_tight():
    bits, records = cs.generate()
    assert bits == 512
    assert len(records) == len(cs.CONDITIONS) == 8
    n = len(cs.GRID)
    for r in records:
        assert len(r["inputs"]["grid"]) == n
        for name, out in r["outputs"].items():
            assert len(out["hi"]) == n, name
            for hi, err in zip(out["hi"], out["err"], strict=True):
                assert err <= 2.0**-100 * abs(hi) or (hi == 0 and err < 1e-100), name


def test_grid_is_increasing_and_covers_the_gaussian():
    grid = cs.GRID
    assert all(a < b for a, b in pairwise(grid))
    assert len(grid) == 631
    assert grid[0] == 995.0 and grid[-2] == 1005.0 and grid[-1] == 1020.0
    # 430 points within 0.035 cm⁻¹ of line 0's centre: the 49 of the cluster, as close as 5e-4
    # apart, and the 381 of the three hard-spot bands not already in it.
    cluster = [nu for nu in grid if abs(nu - 1000.0) <= 0.035]
    assert len(cluster) == 430


def test_grid_samples_the_hard_spots_of_the_kernel_derivatives():
    grid = cs.GRID
    # The points where the review found the largest derivative errors against the old scale.
    assert 1000.00365 in grid and 999.998965 in grid
    # Condition 2, line 0 (ν₀′ ≈ 999.9999013, σ_D ≈ 9.62e-4, y ≈ 4.49): 5.5 ≲ |z| ≲ 6.5.
    z = [nu for nu in grid if 0.00305 <= abs(nu - 999.9999013) <= 0.00455]
    assert len(z) >= 2 * 57
    # Condition 6, line 0 (ν₀′ ≈ 1000, σ_D ≈ 1.116e-3): 0.85 ≲ |x| ≲ 1.0, near K_y's zero.
    x = [nu for nu in grid if 0.000949 <= abs(nu - 1000.0) <= 0.001121]
    assert len(x) >= 2 * 34
    # Conditions 6 and 7, line 0: |x| ≈ 5.2 to 6.1, just inside |z| = 6, every 1e-5 cm⁻¹, with
    # the review's worst points of that region.
    edge = [nu for nu in grid if 0.0057999 <= abs(nu - 1000.0) <= 0.0068001]
    assert len(edge) >= 2 * 101
    assert all(nu in grid for nu in (999.993472, 999.993778, 1000.006216))


def test_windows_at_the_grid_edges():
    lines = cs.lines()
    partition = cs.partition_values(296.0)
    condition = cs.CONDITIONS[0]
    grid = cs.GRID
    last, beyond = grid.index(1005.0), len(grid) - 1
    # Line 3's window [985, 995) ends at the first grid point, which it excludes; line 5's
    # starts beyond 1005. Line 3 (δ_air = +0.005) would include the point if its window were
    # centred on the shifted ν₀′.
    for k in (3, 5):
        values = cs.evaluate([lines[k]], condition, partition)["values"]
        assert all(v == 0 for v in values), k
    # Line 4's window [1005, 1015) starts at 1005, which it includes (a window centred on the
    # shifted ν₀′ = 1010.005 would exclude it); the point at 1020 is beyond every window.
    values = cs.evaluate([lines[4]], condition, partition)["values"]
    assert all(v == 0 for v in values[:last]) and values[last] > 0 and values[beyond] == 0
    # Line 0's window [995, 1005) holds every grid point up to but excluding 1005.
    values = cs.evaluate([lines[0]], condition, partition)["values"]
    assert all(v > 0 for v in values[:last]) and all(v == 0 for v in values[last:])
    # No line contributes at 1020.
    everything = cs.evaluate(lines, condition, partition)["values"]
    assert everything[beyond] == 0


def test_interior_window_edges():
    lines = cs.lines()
    partition = cs.partition_values(296.0)
    condition = cs.CONDITIONS[0]
    grid = cs.GRID
    # Line 1's window [996.3, 1006.3) starts at a grid point, which it includes.
    i = grid.index(1001.3 - 5.0)
    values = cs.evaluate([lines[1]], condition, partition)["values"]
    assert all(v == 0 for v in values[:i]) and values[i] > 0
    # Line 2's window [992.55, 1002.55) ends at a grid point, which it excludes.
    j = grid.index(997.55 + 5.0)
    values = cs.evaluate([lines[2]], condition, partition)["values"]
    assert values[j - 1] > 0 and all(v == 0 for v in values[j:])


def test_derivative_scales_bound_the_derivatives_and_vanish_with_pressure():
    # The scales are Σ |a·K| + (|b + c·x| + |d|)·|w′| ≥ |∂σ/∂θ|, since |K_x|, |K_y| ≤ |w′|.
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
