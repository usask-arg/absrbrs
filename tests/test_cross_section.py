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
    kw = dict(wavenumber=np.linspace(985.0, 1015.0, 9000), temperature=[200.0, 250.0, 296.0])
    kw.update(pressure=1e4, vmr=0.5, derivatives=STATES)
    one = lbl.cross_section(**kw, num_threads=1)
    for n in (2, 4):
        many = lbl.cross_section(**kw, num_threads=n)
        np.testing.assert_array_equal(many.values, one.values)
        for name in STATES:
            np.testing.assert_array_equal(many.d(name), one.d(name))


STATES = ("temperature", "pressure", "vmr")


def test_concurrent_calls_release_the_gil_and_agree():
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
