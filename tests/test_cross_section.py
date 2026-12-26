import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import absrbrs
from absrbrs import LineByLine, LineList, cross_section, partition


def lines(isotopologue=(1, 2, 1)):
    n = len(isotopologue)
    return LineList.from_arrays(
        molecule=[2] * n,
        isotopologue=list(isotopologue),
        nu=[1000.0, 1000.6, 1003.1][:n],
        s_ref=[1e-20, 3e-22, 5e-21][:n],
        e_lower=[100.0, 500.0, 50.0][:n],
        gamma_air=[0.07, 0.065, 0.072][:n],
        gamma_self=[0.09, 0.085, 0.093][:n],
        n_air=[0.75, 0.7, 0.74][:n],
        delta_air=[-0.002, -0.003, 0.0][:n],
    )


GRID = np.linspace(990.0, 1010.0, 801)


def test_values_shape_units_and_read_only():
    xs = cross_section(lines(), wavenumber=GRID, temperature=296.0, pressure=101325.0, vmr=0.0)
    assert xs.values.shape == (801,)
    assert xs.derivatives == ()
    assert np.all(xs.values > 0)
    # The peak of a pressure-broadened line: A K(0, y) is about S/(π γ) · 10⁻⁴ m²/molecule.
    assert 1e-4 * 1e-20 / (np.pi * 0.07) == pytest.approx(xs.values[400], rel=0.05)
    with pytest.raises(ValueError, match="read-only"):
        xs.values[0] = 0.0
    with pytest.raises(KeyError, match="'temperature' was not requested"):
        xs.d("temperature")


def test_conditions_broadcast_in_c_order():
    t = np.array([[220.0], [250.0], [296.0]])
    p = np.array([1e3, 1e4, 5e4, 1e5])
    xs = cross_section(
        lines(), wavenumber=GRID, temperature=t, pressure=p, vmr=0.1, derivatives=["vmr"]
    )
    assert xs.values.shape == xs.d("vmr").shape == (3, 4, 801)
    assert xs.temperature.shape == xs.pressure.shape == xs.vmr.shape == (3, 4)
    for i in range(3):
        for j in range(4):
            one = cross_section(
                lines(),
                wavenumber=GRID,
                temperature=t[i, 0],
                pressure=p[j],
                vmr=0.1,
                derivatives="vmr",
            )
            np.testing.assert_array_equal(xs.values[i, j], one.values)
            np.testing.assert_array_equal(xs.d("vmr")[i, j], one.d("vmr"))


def test_unsorted_grids_come_back_in_the_callers_order():
    rng = np.random.default_rng(1)
    order = rng.permutation(GRID.size)
    kw = dict(temperature=[250.0, 296.0], pressure=5e4, vmr=0.2, derivatives=("temperature",))
    lbl = LineByLine(lines())
    sorted_ = lbl.cross_section(wavenumber=GRID, **kw)
    shuffled = lbl.cross_section(wavenumber=GRID[order], **kw)
    np.testing.assert_array_equal(shuffled.wavenumber, GRID[order])
    np.testing.assert_array_equal(shuffled.values, sorted_.values[:, order])
    np.testing.assert_array_equal(shuffled.d("temperature"), sorted_.d("temperature")[:, order])
    with pytest.raises(absrbrs.InvalidInputError, match="duplicate"):
        lbl.cross_section(wavenumber=[1000.0, 999.0, 1000.0], **kw)


def test_derivatives_match_finite_differences():
    lbl = LineByLine(lines(), tier="accurate")
    kw = dict(wavenumber=GRID, temperature=250.3, pressure=3e4, vmr=0.3)
    xs = lbl.cross_section(**kw, derivatives=["temperature", "pressure", "vmr"])
    for name, h in [("temperature", 0.01), ("pressure", 30.0), ("vmr", 1e-4)]:
        up = lbl.cross_section(**{**kw, name: kw[name] + h}).values
        down = lbl.cross_section(**{**kw, name: kw[name] - h}).values
        fd = (up - down) / (2 * h)
        d = xs.d(name)
        assert np.max(np.abs(fd - d)) <= 1e-5 * np.max(np.abs(d)), name


def test_num_threads_does_not_change_the_results():
    lbl = LineByLine(lines())
    kw = dict(wavenumber=np.linspace(985.0, 1015.0, 20_000), temperature=[200.0, 250.0, 296.0])
    kw.update(pressure=1e4, vmr=0.5, derivatives=STATES)
    one = lbl.cross_section(**kw, num_threads=1)
    for n in (2, 4):
        many = lbl.cross_section(**kw, num_threads=n)
        np.testing.assert_array_equal(many.values, one.values)
        for name in STATES:
            np.testing.assert_array_equal(many.d(name), one.d(name))


STATES = ("temperature", "pressure", "vmr")


def test_concurrent_calls_agree():
    lbl = LineByLine(lines())
    kw = dict(wavenumber=GRID, temperature=250.0, pressure=1e4, vmr=0.0)
    expected = lbl.cross_section(**kw).values
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: lbl.cross_section(**kw).values, range(8)))
    for r in results:
        np.testing.assert_array_equal(r, expected)


def test_user_partition_tables_replace_tips_for_their_isotopologues_only():
    t = np.arange(100.0, 501.0)
    q, _ = partition.tips2021(2, 1, t)
    kw = dict(wavenumber=GRID, temperature=250.0, pressure=1e4, vmr=0.0)
    tips = cross_section(lines(), **kw).values
    user = cross_section(lines(), **kw, partition={("CO2", 1): (t, q)}).values
    np.testing.assert_allclose(user, tips, rtol=1e-12)
    # Scaling Q leaves Q(296)/Q(T) and every cross section unchanged.
    scaled = cross_section(lines(), **kw, partition={(2, 1): (t, 3.0 * q)}).values
    np.testing.assert_allclose(scaled, user, rtol=1e-14)
    # Isotopologue 2 still uses TIPS-2021.
    iso2 = lines((2,))
    np.testing.assert_array_equal(
        cross_section(iso2, **kw, partition={(2, 1): (t, 3.0 * q)}).values,
        cross_section(iso2, **kw).values,
    )
    with pytest.raises(absrbrs.InvalidInputError, match="296 K"):
        cross_section(lines(), **kw, partition={(2, 1): (t[:150], q[:150])})
    with pytest.raises(absrbrs.OutsideTableError):
        cross_section(lines(), **{**kw, "temperature": 600.0}, partition={(2, 1): (t, q)})
    with pytest.raises(TypeError):
        cross_section(lines(), **kw, partition={2: (t, q)})


def test_cull_below_and_len():
    assert len(LineByLine(lines())) == 3
    assert len(LineByLine(lines(), cull_below=1e-21)) == 2


def random_lines(n=300):
    rng = np.random.default_rng(3)
    return LineList.from_arrays(
        molecule=[2] * n,
        isotopologue=[1] * n,
        nu=rng.uniform(980.0, 1060.0, n),
        s_ref=10 ** rng.uniform(-26.0, -20.0, n),
        e_lower=rng.uniform(0.0, 2000.0, n),
        gamma_air=rng.uniform(0.05, 0.1, n),
        gamma_self=rng.uniform(0.06, 0.12, n),
        n_air=rng.uniform(0.5, 0.8, n),
        delta_air=rng.uniform(-0.005, 0.005, n),
    )


@pytest.mark.parametrize(
    ("tier", "rtol", "rtol_derivatives"), [("fast", 1e-6, 1e-5), ("accurate", 1e-13, 1e-12)]
)
def test_interpolated_wings_are_within_the_bounds_of_the_tier(tier, rtol, rtol_derivatives):
    nu = np.linspace(1000.0, 1040.0, 20_001)
    kw = dict(wavenumber=nu, temperature=[210.0, 290.0], pressure=[50.0, 9e4], vmr=0.01)
    exact = cross_section(
        random_lines(), tier="accurate", interpolate_wings=False, derivatives=STATES, **kw
    )
    default = LineByLine(random_lines(), tier=tier)
    on = LineByLine(random_lines(), tier=tier, interpolate_wings=True)
    result = default.cross_section(derivatives=STATES, **kw)
    np.testing.assert_array_equal(result.values, on.cross_section(**kw).values)
    assert np.any(result.values != exact.values)
    np.testing.assert_allclose(result.values, exact.values, rtol=rtol, atol=0)
    for name in STATES:
        # The derivatives change sign: an error is relative to the largest near it.
        size = np.abs(exact.d(name)).reshape(2, -1)[:, :20_000].reshape(2, 100, -1).max(-1)
        error = np.abs(result.d(name) - exact.d(name))[:, :20_000].reshape(2, 100, -1).max(-1)
        assert np.all(error <= rtol_derivatives * size), name
    # The adjoint is the transpose of these derivatives.
    g = np.cos(np.arange(result.values.size)).reshape(result.values.shape) / result.values.max()
    gradient = default.vjp(g, **kw)
    for name in STATES:
        terms = g * result.d(name)
        error = np.abs(getattr(gradient, name) - terms.sum(-1))
        assert np.all(error <= 1e-12 * np.abs(terms).sum(-1)), name


def test_interpolate_wings_is_a_bool():
    with pytest.raises(TypeError, match="interpolate_wings must be a bool"):
        LineByLine(lines(), interpolate_wings=1)


def test_errors_map_to_the_exception_classes():
    kw = dict(wavenumber=GRID, temperature=296.0, pressure=1e5, vmr=0.0)
    with pytest.raises(absrbrs.InvalidInputError, match="tier"):
        cross_section(lines(), **kw, tier="exact")
    with pytest.raises(absrbrs.InvalidInputError, match="cutoff"):
        cross_section(lines(), **kw, cutoff=-1.0)
    with pytest.raises(absrbrs.InvalidInputError, match="unknown derivative"):
        cross_section(lines(), **kw, derivatives=["density"])
    with pytest.raises(absrbrs.InvalidInputError, match="twice"):
        cross_section(lines(), **kw, derivatives=["vmr", "vmr"])
    with pytest.raises(absrbrs.InvalidInputError, match="temperature"):
        cross_section(lines(), **{**kw, "temperature": -1.0})
    with pytest.raises(absrbrs.InvalidInputError, match="broadcast"):
        cross_section(lines(), **{**kw, "temperature": [1.0, 2.0], "pressure": [1.0, 2.0, 3.0]})
    with pytest.raises(absrbrs.InvalidInputError, match="num_threads"):
        cross_section(lines(), **kw, num_threads=0)
    with pytest.raises(absrbrs.InvalidInputError, match="MAX_CROSS_SECTION_VALUES"):
        big = {"temperature": np.full(3000, 296.0), "wavenumber": np.linspace(990, 1010, 10**5)}
        cross_section(lines(), **{**kw, **big})
    with pytest.raises(absrbrs.OutsideTableError):
        cross_section(lines(), **{**kw, "temperature": 6000.0})
    with pytest.raises(TypeError):
        cross_section(lines(), **{**kw, "vmr": 1j})
    with pytest.raises(TypeError):
        cross_section([1, 2, 3], **kw)
    no_mass = LineList.from_arrays(
        molecule=[1],
        isotopologue=[8],
        nu=[1000.0],
        s_ref=[1e-21],
        e_lower=[0.0],
        gamma_air=[0.07],
        gamma_self=[0.1],
        n_air=[0.7],
        delta_air=[0.0],
    )
    with pytest.raises(absrbrs.InvalidInputError, match="no known mass"):
        LineByLine(no_mass)


def test_to_xarray():
    xr = pytest.importorskip("xarray")
    xs = cross_section(
        lines(),
        wavenumber=GRID,
        temperature=[250.0, 296.0],
        pressure=1e4,
        vmr=0.0,
        derivatives=["pressure"],
    )
    ds = xs.to_xarray()
    assert isinstance(ds, xr.Dataset)
    assert ds["cross_section"].dims == ("condition", "wavenumber")
    np.testing.assert_array_equal(ds["cross_section"].values, xs.values)
    np.testing.assert_array_equal(ds["d_pressure"].values, xs.d("pressure"))
    np.testing.assert_array_equal(ds["temperature"].values, [250.0, 296.0])
    assert ds["d_pressure"].attrs["units"] == "m2 molecule-1 Pa-1"
    scalar = cross_section(lines(), wavenumber=GRID, temperature=296.0, pressure=1e4, vmr=0.0)
    assert scalar.to_xarray()["cross_section"].dims == ("wavenumber",)
    grid2d = cross_section(
        lines(), wavenumber=GRID, temperature=[[250.0], [296.0]], pressure=[1e3, 1e4], vmr=0.0
    )
    assert grid2d.to_xarray()["cross_section"].dims == ("condition_0", "condition_1", "wavenumber")


def many_lines(n=2000):
    rng = np.random.default_rng(0)
    return LineList.from_arrays(
        molecule=[2] * n,
        isotopologue=rng.integers(1, 4, n),
        nu=np.sort(rng.uniform(900.0, 1100.0, n)),
        s_ref=10 ** rng.uniform(-24.0, -20.0, n),
        e_lower=rng.uniform(0.0, 2000.0, n),
        gamma_air=rng.uniform(0.05, 0.1, n),
        gamma_self=rng.uniform(0.07, 0.12, n),
        n_air=rng.uniform(0.6, 0.8, n),
        delta_air=rng.uniform(-0.005, 0.005, n),
    )


def test_a_call_releases_the_gil():
    lbl = LineByLine(many_lines())
    kw = dict(temperature=250.0, pressure=5e4, vmr=0.3, derivatives=STATES)
    # A call of at least 0.3 s: grow the grid until one is that slow. The faster of two calls
    # counts, since the first one on a grid can be much slower than the next.
    n = 10_000
    while True:
        times = []
        for _ in range(2):
            start = time.perf_counter()
            lbl.cross_section(wavenumber=np.linspace(900.0, 1100.0, n), **kw)
            times.append(time.perf_counter() - start)
        elapsed = min(times)
        if elapsed >= 0.3 or n >= 10**7:
            break
        n = min(10**7, int(n * min(10.0, 0.45 / max(elapsed, 1e-3))))
    grid = np.linspace(900.0, 1100.0, n)
    ticks = []
    stop = threading.Event()

    def ticker():
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(1e-3)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-3)
    try:
        thread = threading.Thread(target=ticker)
        thread.start()
        try:
            start = time.perf_counter()
            lbl.cross_section(wavenumber=grid, **kw)
            end = time.perf_counter()
        finally:
            stop.set()
            thread.join()
    finally:
        sys.setswitchinterval(interval)
    inside = [t for t in ticks if start < t < end]
    gaps = np.diff([start, *inside, end])
    # With the GIL held, the ticker would stop for the whole call.
    assert end - start >= 0.15
    assert gaps.max() < 0.5 * (end - start), (gaps.max(), end - start)


def test_the_size_limit_is_checked_before_broadcasting():
    t = np.full((200_000, 1), 296.0)
    p = np.full(200_000, 1e5)
    start = time.perf_counter()
    with pytest.raises(absrbrs.InvalidInputError, match="MAX_CROSS_SECTION_VALUES"):
        cross_section(lines(), wavenumber=GRID, temperature=t, pressure=p, vmr=0.0)
    # An empty grid with as many conditions is bounded as if it had one point.
    with pytest.raises(absrbrs.InvalidInputError, match="MAX_CROSS_SECTION_VALUES"):
        cross_section(lines(), wavenumber=[], temperature=t, pressure=p, vmr=0.0)
    assert time.perf_counter() - start < 1.0
    assert absrbrs.MAX_CROSS_SECTION_VALUES == 2**28


def test_empty_grid_and_empty_conditions():
    xs = cross_section(lines(), wavenumber=[], temperature=[250.0, 296.0], pressure=1e4, vmr=0.0)
    assert xs.values.shape == (2, 0)
    xs = cross_section(
        lines(), wavenumber=GRID, temperature=[], pressure=1e4, vmr=0.0, derivatives="vmr"
    )
    assert xs.values.shape == xs.d("vmr").shape == (0, 801)


def test_grid_errors_report_the_callers_index():
    kw = dict(temperature=296.0, pressure=1e5, vmr=0.0)
    grid = GRID[::-1].copy()
    grid[7] = np.nan
    with pytest.raises(absrbrs.InvalidInputError, match=r"^invalid input: .*not finite.* index 7$"):
        cross_section(lines(), wavenumber=grid, **kw)
    with pytest.raises(absrbrs.InvalidInputError, match="not finite: inf at index 0"):
        cross_section(lines(), wavenumber=[np.inf, 999.0, np.inf], **kw)


def test_num_threads_is_checked():
    kw = dict(wavenumber=GRID, temperature=296.0, pressure=1e5, vmr=0.0)
    assert absrbrs.MAX_THREADS == 1024
    for n in (absrbrs.MAX_THREADS + 1, 2**70, -1):
        with pytest.raises(absrbrs.InvalidInputError, match="num_threads must be 1 to 1024"):
            cross_section(lines(), **kw, num_threads=n)
    with pytest.raises(TypeError):
        cross_section(lines(), **kw, num_threads=True)
    with pytest.raises(TypeError):
        cross_section(lines(), **kw, num_threads=2.0)


def test_pools_beyond_the_cache_still_agree():
    lbl = LineByLine(lines())
    kw = dict(wavenumber=GRID, temperature=[250.0, 296.0], pressure=1e4, vmr=0.1)
    expected = lbl.cross_section(**kw).values
    for n in (2, 3, 5, 6, 7, 2, 3):
        np.testing.assert_array_equal(lbl.cross_section(**kw, num_threads=n).values, expected)


def test_two_keys_for_one_isotopologue_are_rejected():
    t = np.arange(100.0, 501.0)
    q, _ = partition.tips2021(2, 1, t)
    with pytest.raises(absrbrs.InvalidInputError, match="both molecule 2, isotopologue 1"):
        LineByLine(lines(), partition={("CO2", 1): (t, q), (2, 1): (t, q)})


def test_outside_table_error_fields():
    with pytest.raises(absrbrs.OutsideTableError) as info:
        cross_section(lines(), wavenumber=GRID, temperature=6000.0, pressure=1e5, vmr=0.0)
    assert info.value.molecule == 2
    assert info.value.isotopologue in (1, 2)
    assert info.value.temperature == 6000.0


def test_cross_section_attributes_are_read_only():
    xs = cross_section(lines(), wavenumber=GRID, temperature=296.0, pressure=1e5, vmr=0.0)
    for name in ("values", "wavenumber", "temperature", "pressure", "vmr", "derivatives"):
        with pytest.raises(AttributeError):
            setattr(xs, name, None)
        array = getattr(xs, name)
        if isinstance(array, np.ndarray):
            assert not array.flags.writeable


def test_to_xarray_without_xarray(monkeypatch):
    xs = cross_section(lines(), wavenumber=GRID, temperature=296.0, pressure=1e5, vmr=0.0)
    monkeypatch.setitem(sys.modules, "xarray", None)
    with pytest.raises(ImportError, match=r"absrbrs\[xarray\]"):
        xs.to_xarray()
