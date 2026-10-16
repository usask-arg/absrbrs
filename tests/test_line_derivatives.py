import sys
import time

import numpy as np
import pytest

import absrbrs
from absrbrs import (
    LineByLine,
    LineGradient,
    LineJacobian,
    LineList,
    LineParam,
    cross_section,
    line_combination,
    line_offset,
    line_param,
    line_scale,
)


def lines():
    """Four CO2 lines; n_self is absent for lines 1 and 3, delta_self for line 2."""
    return LineList.from_arrays(
        molecule=[2, 2, 2, 2],
        isotopologue=[1, 2, 1, 1],
        nu=[1000.0, 1000.6, 1003.1, 1004.0],
        s_ref=[1e-20, 3e-22, 5e-21, 2e-21],
        e_lower=[100.0, 500.0, 50.0, 300.0],
        gamma_air=[0.07, 0.065, 0.072, 0.068],
        gamma_self=[0.09, 0.085, 0.093, 0.08],
        n_air=[0.75, 0.7, 0.74, 0.69],
        delta_air=[-0.002, -0.003, 0.0, -0.001],
        n_self=[0.7, np.nan, 0.65, np.nan],
        delta_self=[-0.003, -0.004, np.nan, -0.002],
    )


# Every window (nu_0 +- 25 cm^-1) covers the whole grid, so moving nu_0 moves no window edge
# across a grid point.
GRID = np.linspace(990.0, 1014.0, 1201)
KW = dict(wavenumber=GRID, temperature=250.3, pressure=3e4, vmr=0.3)


def central(column, values, direction, h):
    """(sigma(values + h direction) - sigma(values - h direction)) / 2h, on the Accurate
    tier, with the line column ``column`` replaced."""

    def at(v):
        lbl = LineByLine(lines().with_column(column, v), tier="accurate")
        return lbl.cross_section(**KW).values

    return (at(values + h * direction) - at(values - h * direction)) / (2 * h)


def test_an_n_air_scale_matches_finite_differences_of_with_column():
    # Lines 1 and 3 have no n_self: n_self follows n_air, so the scale includes their self
    # terms, as replacing the n_air column does.
    mask = np.array([True, True, False, True])
    scale = [line_scale("n_air", lines=mask)]
    xs = LineByLine(lines(), tier="accurate").cross_section(**KW, line_derivatives=scale)
    n_air = lines().n_air
    # d/ds of sigma(n_air * (1 + s * mask)) at s = 0.
    fd = central("n_air", n_air, n_air * mask, 1e-4)
    d = xs.d("scale(n_air)")
    assert np.max(np.abs(d - fd)) <= 1e-7 * np.max(np.abs(d))
    # With n_self made present at n_air (no tie), the self terms are missing.
    n_self = np.where(np.isnan(lines().n_self), n_air, lines().n_self)
    untied = LineByLine(lines().with_column("n_self", n_self), tier="accurate")
    d_untied = untied.cross_section(**KW, line_derivatives=scale).d("scale(n_air)")
    assert np.max(np.abs(d_untied - fd)) > 1e-3 * np.max(np.abs(d))


@pytest.mark.parametrize(
    ("field", "line", "h"),
    [
        ("s_ref", 0, 1e-23),
        ("nu", 1, 1e-6),
        ("gamma_self", 2, 1e-5),
        ("n_self", 3, 1e-4),  # absent: the partial at n_self = n_air
        ("delta_self", 2, 1e-5),  # absent: the partial at delta_self = delta_air
        ("deltap_air", 0, 1e-6),
        ("e_lower", 3, 0.1),
    ],
)
def test_single_parameters_match_finite_differences(field, line, h):
    base = lines()
    lbl = LineByLine(base, tier="accurate")
    xs = lbl.cross_section(**KW, line_derivatives=[line_param(field, line=line)])
    column = getattr(base, field)
    values = np.full(4, np.nan) if column is None else column.copy()
    if np.isnan(values[line]):  # absent: perturbed from its default
        defaults = {"n_self": base.n_air, "delta_self": base.delta_air}
        values[line] = defaults[field][line] if field in defaults else 0.0
    fd = central(field, values, np.eye(4)[line], h)
    d = xs.d(f"{field}[{line}]")
    assert np.max(np.abs(d - fd)) <= 1e-6 * np.max(np.abs(d)), field


def test_the_line_jacobian_is_sparse_dense_and_scipy():
    params = [
        line_param("s_ref", line=0),
        line_offset("nu", lines=[1, 2], name="shift_12"),
        line_combination({(3, "n_air"): 1.0, (0, "gamma_air"): -0.5}),
    ]
    t = np.array([[250.0, 296.0, 220.0], [230.0, 260.0, 280.0]])
    kw = {**KW, "temperature": t}
    xs = cross_section(lines(), **kw, derivatives="vmr", line_derivatives=params)
    jac = xs.line_jacobian
    assert isinstance(jac, LineJacobian)
    assert jac.names == ("s_ref[0]", "shift_12", "combination(n_air[3], gamma_air[0])")
    assert xs.derivatives == ("vmr", *jac.names)
    assert jac.shape == (2, 3, 3, GRID.size)
    assert jac.values.shape == (2, 3, jac.indices.size)
    assert list(jac.indptr) == [0, GRID.size, 2 * GRID.size, 3 * GRID.size]
    dense = jac.toarray()
    assert dense.shape == jac.shape
    for j, name in enumerate(jac.names):
        np.testing.assert_array_equal(dense[..., j, :], xs.d(name))
        np.testing.assert_array_equal(dense[..., j, :], jac.d(name))
    for array in (jac.values, jac.indices, jac.indptr, dense, xs.d("shift_12")):
        assert not array.flags.writeable
    with pytest.raises(KeyError, match="no line parameter 'gamma'"):
        jac.d("gamma")
    with pytest.raises(KeyError, match="'gamma' was not requested"):
        xs.d("gamma")
    scipy = pytest.importorskip("scipy")
    for k, index in ((0, (0, 0)), (4, (1, 1))):
        for condition in (k, index):
            sparse = jac.to_scipy(condition=condition)
            assert isinstance(sparse, scipy.sparse.csr_array)
            assert sparse.shape == (GRID.size, 3)
            np.testing.assert_array_equal(sparse.toarray(), dense[index].T)
    with pytest.raises(TypeError, match="6 conditions"):
        jac.to_scipy()
    np.testing.assert_array_equal(jac.to_scipy(condition=(-1, -2)).toarray(), dense[1, 1].T)
    np.testing.assert_array_equal(jac.to_scipy(condition=-1).toarray(), dense[1, 2].T)
    for condition in (6, -7, (2, 0), (0, 3), (0, -4), (0,), (0, 0, 0)):
        with pytest.raises(IndexError):
            jac.to_scipy(condition=condition)
    for condition in (True, np.bool_(False), (0, True), 1.0, (0, 1.0)):
        with pytest.raises(TypeError):
            jac.to_scipy(condition=condition)
    one = cross_section(lines(), **KW, line_derivatives=params[:1]).line_jacobian
    np.testing.assert_array_equal(one.to_scipy().toarray()[:, 0], one.d("s_ref[0]"))
    np.testing.assert_array_equal(one.to_scipy(condition=()).toarray()[:, 0], one.d("s_ref[0]"))


def test_a_narrow_window_gives_sparse_segments():
    lbl = LineByLine(lines(), cutoff=1.0)
    xs = lbl.cross_section(**KW, line_derivatives=[line_param("s_ref", line=0)])
    jac = xs.line_jacobian
    inside = np.flatnonzero((GRID >= 999.0) & (GRID < 1001.0))
    np.testing.assert_array_equal(jac.indices, inside)
    assert np.all(xs.d("s_ref[0]")[np.setdiff1d(np.arange(GRID.size), inside)] == 0)


@pytest.mark.parametrize(
    ("label", "kw", "param"),
    [
        ("all culled", {"temperature": [250.0, 260.0]}, line_offset("e_lower", lines=[1])),
        ("far grid", {"wavenumber": np.linspace(2000.0, 2010.0, 11)}, line_param("nu", line=0)),
        ("empty grid", {"wavenumber": [], "temperature": [250.0, 260.0]}, line_param("nu", line=0)),
    ],
)
def test_a_parameter_without_values(label, kw, param):
    lbl = LineByLine(lines(), cull_below=1e-21)  # drops line 1
    kw = {**KW, **kw}
    xs = lbl.cross_section(**kw, line_derivatives=[param, line_param("s_ref", line=1)])
    jac = xs.line_jacobian
    n_grid = np.asarray(kw["wavenumber"]).size
    condition_shape = np.shape(kw["temperature"])
    assert jac.indices.size == 0, label
    assert list(jac.indptr) == [0, 0, 0]
    assert jac.values.shape == (*condition_shape, 0)
    dense = jac.toarray()
    assert dense.shape == (*condition_shape, 2, n_grid)
    assert not dense.any()
    np.testing.assert_array_equal(xs.d(param.name), np.zeros((*condition_shape, n_grid)))
    scipy = pytest.importorskip("scipy")
    sparse = jac.to_scipy(condition=0)
    assert isinstance(sparse, scipy.sparse.csr_array)
    assert sparse.shape == (n_grid, 2)
    assert sparse.nnz == 0


def test_unsorted_grids_come_back_in_the_callers_order():
    rng = np.random.default_rng(3)
    order = rng.permutation(GRID.size)
    params = [line_param("nu", line=1), line_scale("gamma_air", lines=[0, 2])]
    kw = {**KW, "temperature": [250.0, 296.0]}
    lbl = LineByLine(lines())
    sorted_ = lbl.cross_section(**kw, line_derivatives=params)
    shuffled = lbl.cross_section(**{**kw, "wavenumber": GRID[order]}, line_derivatives=params)
    for name in ("nu[1]", "scale(gamma_air)"):
        np.testing.assert_array_equal(shuffled.d(name), sorted_.d(name)[:, order])
    np.testing.assert_array_equal(
        shuffled.line_jacobian.toarray(), sorted_.line_jacobian.toarray()[..., order]
    )
    g = rng.uniform(-1.0, 1.0, (2, GRID.size))
    a = lbl.vjp(g, **kw)
    b = lbl.vjp(g[:, order], **{**kw, "wavenumber": GRID[order]})
    for name in absrbrs.line_derivatives.FIELDS:
        np.testing.assert_allclose(b.field(name), a.field(name), rtol=1e-12, atol=0)
    np.testing.assert_allclose(b.temperature, a.temperature, rtol=1e-12)


def test_vjp_matches_the_forward_derivatives():
    rng = np.random.default_rng(4)
    t = np.array([250.0, 296.0, 220.0])
    kw = {**KW, "temperature": t}
    params = [line_param(f, line=k) for k in range(4) for f in absrbrs.line_derivatives.FIELDS]
    params.append(line_scale("gamma_air", lines=[True, False, True, True]))
    lbl = LineByLine(lines())
    xs = lbl.cross_section(
        **kw, derivatives=["temperature", "pressure", "vmr"], line_derivatives=params
    )
    g = rng.uniform(-1.0, 1.0, (3, GRID.size))
    gradient = lbl.vjp(g, **kw)
    assert isinstance(gradient, LineGradient)
    for k in range(4):
        for f in absrbrs.line_derivatives.FIELDS:
            d = xs.d(f"{f}[{k}]")
            forward = np.sum(g * d)
            scale = np.sum(np.abs(g * d)) + 1e-300
            assert abs(gradient.field(f)[k] - forward) <= 1e-10 * scale, (f, k)
    gamma = lines().gamma_air * [1, 0, 1, 1]
    forward = np.sum(g * xs.d("scale(gamma_air)"))
    assert np.sum(gamma * gradient.gamma_air) == pytest.approx(forward, rel=1e-10)
    for name in ("temperature", "pressure", "vmr"):
        forward = np.sum(g * xs.d(name), axis=-1)
        np.testing.assert_allclose(getattr(gradient, name), forward, rtol=1e-10)
        assert getattr(gradient, name).shape == (3,)


def test_line_gradient_attributes():
    lbl = LineByLine(lines(), cull_below=1e-21)  # drops line 1
    t = np.array([[250.0], [296.0]])
    g = np.ones((2, 1, GRID.size))
    gradient = lbl.vjp(g, **{**KW, "temperature": t})
    for name in absrbrs.line_derivatives.FIELDS:
        array = gradient.field(name)
        assert array is getattr(gradient, name)
        assert array.shape == (4,)
        assert array[1] == 0.0
        assert not array.flags.writeable
    assert gradient.s_ref[0] > 0
    assert gradient.temperature.shape == gradient.vmr.shape == (2, 1)
    assert not gradient.pressure.flags.writeable
    with pytest.raises(KeyError, match="no line field 'nu0'"):
        gradient.field("nu0")
    assert "4 lines" in repr(gradient)


def test_parameter_names_and_errors():
    assert line_param("s_ref", line=10).name == "s_ref[10]"
    assert line_scale("gamma_air", lines=[True, False]).name == "scale(gamma_air)"
    assert line_offset("nu", lines=[3, 4], name="shift_34").name == "shift_34"
    assert line_combination({(1, "n_air"): 1.0}).name == "combination(n_air[1])"
    assert repr(line_param("nu", line=2)) == "LineParam('nu[2]')"
    with pytest.raises(TypeError, match="line_param"):
        LineParam()
    with pytest.raises(absrbrs.InvalidInputError, match="unknown line field 'S'"):
        line_param("S", line=0)
    with pytest.raises(absrbrs.InvalidInputError, match="negative"):
        line_param("nu", line=-1)
    with pytest.raises(absrbrs.InvalidInputError, match="negative"):
        line_scale("nu", lines=[0, -2])
    with pytest.raises(TypeError):
        line_param("nu", line=1.5)
    with pytest.raises(TypeError):
        line_scale("nu", lines=[0.5])
    with pytest.raises(TypeError):
        line_combination([((1, "nu"), 1.0)])
    for weight in ("1.5", True, [1.0]):
        with pytest.raises(TypeError):
            line_combination({(0, "nu"): weight})
    with pytest.raises(absrbrs.InvalidInputError, match="too large"):
        line_param("nu", line=2**70)
    with pytest.raises(absrbrs.InvalidInputError, match="too large"):
        line_combination({(2**64, "nu"): 1.0})
    lbl = LineByLine(lines())
    cases = [
        ([line_param("nu", line=0), line_offset("nu", lines=[0])], None),
        ([line_param("nu", line=0), line_param("nu", line=0)], "used twice"),
        ([line_param("nu", line=0, name="vmr")], "is a state direction"),
        ([line_param("nu", line=4)], "line 4 is out of range for a list of 4 lines"),
        ([line_scale("nu", lines=[True, False])], "the mask has shape (2,), but the list has 4"),
        ([line_combination({(0, "nu"): float("nan")})], "is not finite"),
        ([line_combination({})], "it has no entries"),
        ([line_offset("nu", lines=[1, 1])], "line 1, nu is given twice"),
    ]
    for params, message in cases:
        if message is None:
            lbl.cross_section(**KW, line_derivatives=params)
            continue
        with pytest.raises(
            absrbrs.InvalidInputError, match=message.replace("(", r"\(").replace(")", r"\)")
        ):
            lbl.cross_section(**KW, line_derivatives=params)
    with pytest.raises(TypeError, match="LineParams"):
        lbl.cross_section(**KW, line_derivatives=["nu"])
    # One LineParam alone is accepted as well as a sequence.
    xs = lbl.cross_section(**KW, line_derivatives=line_param("nu", line=0))
    assert xs.line_jacobian.names == ("nu[0]",)
    # The line derivatives are not in to_xarray.
    pytest.importorskip("xarray")
    assert "d_nu[0]" not in xs.to_xarray()


def test_vjp_errors():
    lbl = LineByLine(lines())
    with pytest.raises(absrbrs.InvalidInputError, match=r"grad has shape \(3,\)"):
        lbl.vjp(np.ones(3), **KW)
    g = np.ones(GRID.size)
    g[5] = np.inf
    with pytest.raises(absrbrs.InvalidInputError, match="grad is not finite: inf at index 5"):
        lbl.vjp(g, **KW)
    # Named in the caller's order, not the sorted grid's.
    reverse = {**KW, "wavenumber": GRID[::-1], "temperature": [250.0, 296.0]}
    g = np.ones((2, GRID.size))
    g[1, 3] = np.nan
    with pytest.raises(absrbrs.InvalidInputError, match=f"nan at index {GRID.size + 3}$"):
        lbl.vjp(g, **reverse)
    with pytest.raises(TypeError):
        lbl.vjp(np.ones(GRID.size, dtype=complex), **KW)
    with pytest.raises(absrbrs.OutsideTableError):
        lbl.vjp(np.ones(GRID.size), **{**KW, "temperature": 6000.0})
    with pytest.raises(absrbrs.InvalidInputError, match="duplicate"):
        lbl.vjp(np.ones(3), **{**KW, "wavenumber": [1000.0, 999.0, 1000.0]})


def test_the_size_limit_counts_the_line_block():
    # 2 700 parameters over the whole grid of 10^5 points: 2.7e8 values, above 2^28, while
    # the cross sections alone are 10^5.
    grid = np.linspace(990.0, 1010.0, 10**5)
    params = [line_param("s_ref", line=k % 4, name=str(k)) for k in range(2700)]
    with pytest.raises(absrbrs.InvalidInputError, match="MAX_CROSS_SECTION_VALUES"):
        cross_section(lines(), **{**KW, "wavenumber": grid}, line_derivatives=params)
    jac = cross_section(lines(), **KW, line_derivatives=params[:2]).line_jacobian
    assert jac.values.size == 2 * GRID.size


def test_vjp_checks_the_size_limit_before_copying():
    # 2^15 x 2^15 conditions broadcast from two small arrays, with a broadcast grad: 2^30
    # cross sections, rejected before anything is copied at that shape.
    n = 2**15
    kw = {"temperature": np.full((n, 1), 250.0), "pressure": np.full((1, n), 3e4), "vmr": 0.3}
    lbl = LineByLine(lines())
    start = time.perf_counter()
    for grid in (np.linspace(990.0, 1014.0, 4), []):
        g = np.broadcast_to(1.0, (n, n, len(grid)))
        with pytest.raises(absrbrs.InvalidInputError, match="MAX_CROSS_SECTION_VALUES"):
            lbl.vjp(g, wavenumber=grid, **kw)
    assert time.perf_counter() - start < 1.0


def test_the_parameters_entries_are_bounded():
    limit = absrbrs.MAX_LINE_PARAMETER_ENTRIES
    assert limit == 2**24
    lbl = LineByLine(lines())
    half = np.zeros(limit // 2 + 1, dtype=np.uint64)
    start = time.perf_counter()
    # The entries of every parameter add up, ...
    params = [line_offset("nu", lines=half, name="a"), line_offset("nu", lines=half, name="b")]
    with pytest.raises(absrbrs.InvalidInputError, match="MAX_LINE_PARAMETER_ENTRIES"):
        lbl.cross_section(**KW, line_derivatives=params)
    # ... and a mask is counted before it is resolved (or its shape checked): its True values.
    mask = np.ones(limit + 1, dtype=bool)
    with pytest.raises(absrbrs.InvalidInputError, match="MAX_LINE_PARAMETER_ENTRIES"):
        lbl.cross_section(**KW, line_derivatives=[line_scale("s_ref", lines=mask)])
    assert time.perf_counter() - start < 5.0
    with pytest.raises(absrbrs.InvalidInputError, match="the mask has shape"):
        lbl.cross_section(**KW, line_derivatives=[line_scale("s_ref", lines=~mask)])
    # The extension checks the count again, before it converts the parameters.
    spec = ("offset", ["nu"], np.zeros(limit + 1, dtype=np.uint64), np.empty(0))
    one = np.array([1.0])
    with pytest.raises(absrbrs.InvalidInputError, match="MAX_LINE_PARAMETER_ENTRIES"):
        lbl._inner.cross_section(GRID, 250.0 * one, 3e4 * one, 0.3 * one, [], [spec], 1)


def test_to_scipy_without_scipy(monkeypatch):
    jac = cross_section(lines(), **KW, line_derivatives=[line_param("s_ref", line=0)]).line_jacobian
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.sparse", None)
    with pytest.raises(ImportError, match=r"absrbrs\[scipy\]"):
        jac.to_scipy()


def test_num_threads_does_not_change_line_derivatives_or_the_gradient():
    lbl = LineByLine(lines())
    kw = {**KW, "wavenumber": np.linspace(985.0, 1015.0, 9000), "temperature": [200.0, 250.0]}
    params = [line_scale("gamma_air", lines=[0, 1, 2, 3]), line_param("nu", line=2)]
    g = np.random.default_rng(5).uniform(-1.0, 1.0, (2, 9000))
    one = lbl.cross_section(**kw, line_derivatives=params, num_threads=1).line_jacobian
    grad_one = lbl.vjp(g, **kw, num_threads=1)
    for n in (2, 4):
        many = lbl.cross_section(**kw, line_derivatives=params, num_threads=n).line_jacobian
        np.testing.assert_array_equal(many.values, one.values)
        grad_many = lbl.vjp(g, **kw, num_threads=n)
        for name in absrbrs.line_derivatives.FIELDS:
            np.testing.assert_array_equal(grad_many.field(name), grad_one.field(name))
        np.testing.assert_array_equal(grad_many.temperature, grad_one.temperature)
