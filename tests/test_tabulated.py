"""Tabulated cross sections and their file readers through the Python API (made-up tables: HITRAN's
and AER's are never committed)."""

import numpy as np
import pytest

import absrbrs
from absrbrs import CrossSectionTable, LineByLine, LineList

TORR = 101325 / 760
STATES = ("temperature", "pressure", "vmr")
WIDE = np.linspace(810.0, 880.0, 141)
FINE = np.linspace(1050.0, 1120.0, 211)
STATE = {"temperature": 241.7, "pressure": 3e4, "vmr": 2.3e-10}


def table(nu, temperature, torr):
    middle, width = (nu[0] + nu[-1]) / 2, (nu[-1] - nu[0]) / 6
    shape = np.exp(-(((nu - middle) / width) ** 2)) * (1 + (0.2 - 1e-4 * torr) * np.sin(3 * nu))
    return 1e-18 * (300 / temperature) ** 0.5 * shape


def data_set(nu, temperature, torr):
    return (temperature, torr * TORR, nu, table(nu, temperature, torr))


STATES_WIDE = [(203.0, 7.5), (203.0, 100.0), (253.0, 40.0), (253.0, 760.0), (293.0, 760.0)]
BANDS = [
    [data_set(WIDE, *state) for state in STATES_WIDE],
    [data_set(FINE, 293.0, 760.0), data_set(FINE, 213.0, 50.0)],
]


def make(bands=BANDS):
    return CrossSectionTable.from_arrays(bands)


def expected(sets, nu, temperature, pressure):
    """The cross section inside the temperatures, written independently of the extension."""
    temperatures = sorted({s[0] for s in sets})
    at_p = []
    for t in temperatures:
        one = sorted((p, np.interp(nu, x, y, left=0, right=0)) for u, p, x, y in sets if u == t)
        x = np.log([p + TORR for p, _ in one])
        columns = np.array([values for _, values in one]).T
        at_p.append([np.interp(np.log(pressure + TORR), x, column) for column in columns])
    return 1e-4 * np.array([np.interp(temperature, temperatures, c) for c in np.array(at_p).T])


def test_values_follow_the_tables():
    temperature = np.array([[213.0], [241.7], [253.0], [280.0]])
    pressure = np.array([0.0, 3e3, 3e4, 1.1e5])
    nu = np.concatenate([np.linspace(800.0, 890.0, 777), np.linspace(1040.0, 1130.0, 555)])
    tables = make().with_broadening(0)
    result = tables.cross_section(
        wavenumber=nu, temperature=temperature, pressure=pressure, vmr=1e-10
    )
    assert result.values.shape == (4, 4, nu.size)
    np.testing.assert_array_equal(result.pressure, np.broadcast_to(pressure, (4, 4)))
    for i, j in np.ndindex(4, 4):
        both = sum(expected(band, nu, temperature[i, 0], pressure[j]) for band in BANDS)
        np.testing.assert_allclose(result.values[i, j], both, rtol=1e-12, atol=0)
    outside = (nu < 810) | ((nu > 880) & (nu < 1050)) | (nu > 1120)
    assert (result.values[..., outside] == 0).all()
    assert (result.values[..., ~outside] > 0).all()


def test_it_goes_on_linearly_beyond_the_temperatures_and_stops():
    def at(temperature):
        where = {"wavenumber": FINE, "pressure": 0.0, "vmr": 0.0}
        return make().cross_section(temperature=temperature, **where).values

    cold, warm = (1e-4 * table(FINE, *state) for state in ((213.0, 50.0), (293.0, 760.0)))
    slope = (warm - cold) / 80
    for t, reached in ((203.0, 203.0), (133.5, 133.5), (90.0, 133.0), (370.0, 370.0), (500, 373)):
        np.testing.assert_allclose(at(t), cold + slope * (reached - 213), rtol=1e-12)


def test_tables_are_broadened_above_the_highest_pressure():
    """A line, and with it the table, gets the half width of the higher pressure."""

    def line(nu, half_width):
        return 1e-20 * half_width / (np.pi * ((nu - 850.0) ** 2 + half_width**2))

    nu = np.linspace(800.0, 900.0, 20001)
    low, high = 4e4, 9e4
    inside = nu[8000:12001]

    def tables(gamma_air, n_air):
        width = gamma_air * (296 / 230.0) ** n_air * low / 101325
        return CrossSectionTable.from_arrays([[(230.0, low, nu, line(nu, width))]])

    def at(table, pressure):
        where = {"wavenumber": inside, "temperature": 230.0, "vmr": 0.0}
        return table.cross_section(pressure=pressure, **where).values

    first = tables(0.08, 0.75)
    assert (first.gamma_air, first.n_air) == (0.08, 0.75)
    other = tables(0.11, 0.6).with_broadening(0.11, n_air=0.6)
    assert (other.gamma_air, other.n_air) == (0.11, 0.6)
    for table in (first, other):
        width = table.gamma_air * (296 / 230.0) ** table.n_air * high / 101325
        wider = 1e-4 * line(inside, width)
        np.testing.assert_allclose(at(table, high), wider, rtol=0, atol=2e-4 * wider.max())
        np.testing.assert_array_equal(at(table, low), 1e-4 * table.bands[0][0][3][8000:12001])
    off = first.with_broadening(0.0)
    assert (off.gamma_air, off.n_air) == (0.0, 0.75)
    np.testing.assert_array_equal(at(off, high), at(first, low))
    # The table itself is not changed.
    assert first.gamma_air == 0.08


@pytest.mark.parametrize(
    ("arguments", "error", "match"),
    [
        ((-0.1,), ValueError, "gamma_air -0.1"),
        ((np.nan,), ValueError, "gamma_air NaN"),
        ((0.1, np.inf), ValueError, "n_air inf"),
        (("0.1",), TypeError, "gamma_air"),
        ((0.1, None), TypeError, "n_air"),
    ],
)
def test_invalid_broadening(arguments, error, match):
    with pytest.raises(error, match=match) as info:
        make().with_broadening(*arguments)
    if error is ValueError:
        assert isinstance(info.value, absrbrs.InvalidInputError)


@pytest.mark.parametrize("pressure", [3e4, 1.2e5])
def test_derivatives_match_finite_differences(pressure):
    tables = make()
    nu = np.linspace(800.0, 1130.0, 3301)
    state = STATE | {"pressure": pressure}
    result = tables.cross_section(wavenumber=nu, derivatives=STATES, **state)
    assert result.derivatives == STATES
    for name, h in (("temperature", 0.02), ("pressure", 10.0)):
        above, below = (
            tables.cross_section(wavenumber=nu, **(state | {name: state[name] + d})).values
            for d in (h, -h)
        )
        scale = np.abs(result.d(name)).max()
        assert scale > 0
        np.testing.assert_allclose(
            result.d(name), (above - below) / (2 * h), rtol=0, atol=1e-6 * scale
        )
    assert (result.d("vmr") == 0).all()


def test_the_vjp_is_that_of_the_jacobian():
    tables = make()
    rng = np.random.default_rng(3)
    nu = rng.permutation(np.linspace(800.0, 1130.0, 9001))
    kw = dict(wavenumber=nu, temperature=[[230.0], [270.0]], pressure=[0.0, 2e4, 9e4], vmr=1e-9)
    result = tables.cross_section(derivatives=STATES, **kw)
    grad = rng.normal(size=result.values.shape) * 1e22
    gradient = tables.vjp(grad, **kw)
    for name in STATES:
        value = getattr(gradient, name)
        assert value.shape == (2, 3)
        assert not value.flags.writeable
        np.testing.assert_allclose(value, (grad * result.d(name)).sum(axis=-1), rtol=1e-11, atol=0)
        threaded = getattr(tables.vjp(grad, num_threads=3, **kw), name)
        np.testing.assert_array_equal(threaded, value)
    assert repr(gradient) == "StateGradient(conditions (2, 3))"
    scalar = tables.vjp(np.ones(5), wavenumber=np.arange(820.0, 825.0), **STATE)
    assert scalar.temperature.shape == ()


def test_the_grid_may_have_any_order():
    nu = np.random.default_rng(5).permutation(np.linspace(800.0, 1130.0, 9001))
    kw = dict(temperature=[250.0, 300.0], pressure=1e4, vmr=0.0, derivatives=STATES)
    result = make().cross_section(wavenumber=nu, **kw)
    order = np.argsort(nu)
    ordered = make().cross_section(wavenumber=nu[order], num_threads=3, **kw)
    np.testing.assert_array_equal(result.values[:, order], ordered.values)
    for name in STATES:
        np.testing.assert_array_equal(result.d(name)[:, order], ordered.d(name))
        assert not result.d(name).flags.writeable
    np.testing.assert_array_equal(result.wavenumber, nu)


def test_it_has_the_shape_of_the_cross_sections_of_lines():
    lines = LineList.from_arrays(
        molecule=[2],
        isotopologue=[1],
        nu=[850.0],
        s_ref=[1e-22],
        e_lower=[100.0],
        gamma_air=[0.05],
        gamma_self=[0.05],
        n_air=[0.7],
        delta_air=[0.0],
    )
    where = {"wavenumber": WIDE, "temperature": [250.0, 270.0], "pressure": 9e4}
    own = LineByLine(lines).cross_section(vmr=[[4e-4], [5e-4], [6e-4]], **where)
    assert make().cross_section(vmr=np.zeros((3, 1)), **where).values.shape == own.values.shape


def test_the_data_sets_are_kept():
    tables = make()
    assert tables.molecule == ""
    given = (BANDS[0], BANDS[1][::-1])
    assert [len(band) for band in tables.bands] == [5, 2]
    for band, sets in zip(tables.bands, given, strict=True):
        for (t, p, nu, sigma), (t_given, p_given, nu_given, sigma_given) in zip(
            band, sets, strict=True
        ):
            assert (t, p) == (t_given, p_given)
            np.testing.assert_array_equal(nu, nu_given)
            np.testing.assert_array_equal(sigma, sigma_given)
            assert not nu.flags.writeable
            assert not sigma.flags.writeable
    np.testing.assert_array_equal(
        make(tables.bands).cross_section(wavenumber=WIDE, **STATE).values,
        tables.cross_section(wavenumber=WIDE, **STATE).values,
    )
    assert repr(tables) == "CrossSectionTable(2 bands, 810 to 1120 cm^-1)"
    assert repr(make(BANDS[:1])) == "CrossSectionTable(1 band, 810 to 880 cm^-1)"
    with pytest.raises(TypeError, match="from_lblrtm"):
        CrossSectionTable()


@pytest.mark.parametrize(
    ("bands", "error", "match"),
    [
        ([], ValueError, "there are no bands"),
        ([[]], ValueError, "band 0 has no data sets"),
        (
            [[(250.0, [1.0, 2.0], [1.0, 1.0])]],
            ValueError,
            r"bands\[0\]\[0\] must be \(temperature, pressure, wavenumber",
        ),
        ([[(250.0, 0.0, [1.0, 2.0], [1.0])]], ValueError, "2 wavenumbers, but 1 cross sections"),
        ([[(250.0, 0.0, [2.0, 1.0], [1.0, 1.0])]], ValueError, "must increase"),
        ([[(0.0, 0.0, [1.0, 2.0], [1.0, 1.0])]], ValueError, "temperature 0 K"),
        ([[(250.0, -1.0, [1.0, 2.0], [1.0, 1.0])]], ValueError, "pressure -1 Pa"),
        (
            [[(250.0, 5.0, [1.0, 2.0], [1.0, 1.0])] * 2],
            ValueError,
            "two data sets at 250 K and 5 Pa",
        ),
        ([[("250", 0.0, [1.0, 2.0], [1.0, 1.0])]], TypeError, r"temperature of bands\[0\]\[0\]"),
        ([[(250.0, None, [1.0, 2.0], [1.0, 1.0])]], TypeError, r"pressure of bands\[0\]\[0\]"),
        ([[(250.0, 0.0, [1.0, 2.0], ["a", "b"])]], TypeError, "cross_section of bands"),
        ([[(250.0, 0.0, [[1.0, 2.0]], [1.0, 1.0])]], ValueError, "wavenumber of bands"),
        ([250.0], TypeError, "float"),
    ],
)
def test_invalid_data(bands, error, match):
    with pytest.raises(error, match=match) as info:
        make(bands)
    if error is ValueError:
        assert isinstance(info.value, absrbrs.InvalidInputError)


@pytest.mark.parametrize(
    ("changes", "error", "match"),
    [
        ({"wavenumber": [1.0, 1.0]}, ValueError, "duplicate"),
        ({"temperature": -1.0}, ValueError, "temperature"),
        ({"vmr": 1.5}, ValueError, "vmr 1.5"),
        ({"pressure": "1"}, TypeError, "pressure"),
        ({"temperature": [250.0] * 2, "vmr": [0.1] * 3}, ValueError, "do not broadcast"),
        ({"num_threads": 0}, ValueError, "num_threads"),
        ({"pressure": np.broadcast_to(1.0, 2**28)}, ValueError, "MAX_CROSS_SECTION_VALUES"),
        ({"derivatives": "p"}, ValueError, "unknown derivative"),
        ({"grad": [1.0, 2.0, 3.0]}, ValueError, r"shape \(3,\), but the cross sections have"),
        ({"grad": [1.0, np.nan]}, ValueError, "grad is not finite: nan at index 1"),
        ({"grad": ["a", "b"]}, TypeError, "grad"),
    ],
)
def test_invalid_calls(changes, error, match):
    arguments = {"wavenumber": [2.0, 1.0]} | STATE | changes
    if "grad" not in changes:
        with pytest.raises(error, match=match):
            make().cross_section(**arguments)
    if "derivatives" not in changes:
        grad = arguments.pop("grad", [1.0, 1.0])
        with pytest.raises(error, match=match):
            make().vjp(grad, **arguments)


def values(sigma):
    lines = (sigma[i : i + 10] for i in range(0, sigma.size, 10))
    return "".join("".join(f"{v:10.3E}" for v in line) + "\n" for line in lines)


def write_xsc(path, nu, temperature, torr, broadener="air", reference=14):
    """A data set in HITRAN's format."""
    sigma = table(nu, temperature, torr)
    header = (
        f"{'CX3Y':>20}{nu[0]:10.4f}{nu[-1]:10.4f}{nu.size:7d}{temperature:7.1f}{torr:6.1f}"
        f"{sigma.max():10.3E}{0.03:5.2f}{'CFC-0':>15}    {broadener:>3}{reference:3d}"
    )
    assert len(header) == 100
    path.write_text(header + "\n" + values(sigma))
    return path


def test_from_hitran(tmp_path):
    states = [(202.8, 7.5), (203.2, 100.0), (253.0, 40.0), (253.0, 760.0)]
    files = [write_xsc(tmp_path / f"a{i}.xsc", WIDE, *s) for i, s in enumerate(states)]
    files += [write_xsc(tmp_path / f"b{i}.xsc", FINE, *s) for i, s in enumerate(states[2:])]
    tables = CrossSectionTable.from_hitran(files)
    assert tables.molecule == "CX3Y"
    assert repr(tables) == "CrossSectionTable('CX3Y', 2 bands, 810 to 1120 cm^-1)"
    assert [[round(t, 6) for t, *_ in band] for band in tables.bands] == [
        [203.0, 203.0, 253.0, 253.0],
        [253.0, 253.0],
    ]
    for (_, p, nu, sigma), (t, torr) in zip(tables.bands[0], states, strict=True):
        assert p == pytest.approx(torr * TORR, rel=1e-12)
        np.testing.assert_allclose(nu, WIDE, rtol=1e-12)
        np.testing.assert_allclose(sigma, table(WIDE, t, torr), rtol=6e-4)
    assert CrossSectionTable.from_hitran(str(files[0])).bands[0][0][0] == 202.8
    assert len(CrossSectionTable.from_hitran(map(str, files)).bands) == 2


def test_the_source_is_chosen(tmp_path):
    files = [
        write_xsc(tmp_path / "air.xsc", WIDE, 253.0, 760.0),
        write_xsc(tmp_path / "pure.xsc", WIDE, 253.0, 0.0, broadener=""),
        write_xsc(tmp_path / "n2.xsc", WIDE, 278.0, 760.0, broadener="N2", reference=27),
    ]
    with pytest.raises(absrbrs.InvalidInputError, match=r"more than one broadener .*air, self, N2"):
        CrossSectionTable.from_hitran(files)
    with pytest.raises(absrbrs.InvalidInputError, match="no data set has the broadener"):
        CrossSectionTable.from_hitran(files, broadener="air", reference=27)
    for kw, pressures in (
        ({"broadener": "air"}, [760.0]),
        ({"broadener": ("self", "AIR")}, [0.0, 760.0]),
        ({"reference": 27}, [760.0]),
        ({"broadener": ["air", "n2"], "reference": np.array([14, 27])}, [760.0, 760.0]),
    ):
        (band,) = CrossSectionTable.from_hitran(files, **kw).bands
        assert [round(p / TORR, 6) for _, p, _, _ in band] == pressures
    with pytest.raises(absrbrs.InvalidInputError, match="no files"):
        CrossSectionTable.from_hitran([])
    for kw in ({"reference": "14"}, {"reference": 1.5}, {"reference": True}, {"broadener": 1}):
        with pytest.raises(TypeError):
            CrossSectionTable.from_hitran(files, **kw)
    with pytest.raises(TypeError, match="broadener must be a str, not int"):
        CrossSectionTable.from_hitran(files, broadener=["air", 1])
    with pytest.raises(absrbrs.InvalidInputError, match="reference -1"):
        CrossSectionTable.from_hitran(files, reference=-1)


def test_files_that_are_not_hitran(tmp_path):
    path = write_xsc(tmp_path / "short.xsc", WIDE, 253.0, 760.0)
    path.write_text("\n".join(path.read_text().splitlines()[:-3]))
    with pytest.raises(absrbrs.ParseError, match="120 of the 141 values") as info:
        CrossSectionTable.from_hitran(path)
    assert info.value.path == str(path)
    assert info.value.line_number == 1
    text = tmp_path / "text.xsc"
    text.write_text("not a .xsc file\n")
    with pytest.raises(absrbrs.ParseError, match="header"):
        CrossSectionTable.from_hitran(text)
    with pytest.raises(FileNotFoundError):
        CrossSectionTable.from_hitran(tmp_path / "missing.xsc")


def test_from_lblrtm(tmp_path):
    (tmp_path / "xs").mkdir()
    rows = "MOLECULE       V1        V2        DV     NTEMP    FORMAT    FILE1     FILE2\n\n"
    for band, nu in (("A", WIDE), ("B", FINE)):
        names = [f"xs/F0{band}T{i}" for i in (2, 1)]
        for name, state in zip(names, ((293.0, 0.0), (203.0, 40.0)), strict=True):
            sigma = table(nu, *state)
            header = (
                f"{'CX3Y':>10}{nu[0]:10.4f}{nu[-1]:10.4f}{nu.size:10d}{state[0]:10.4f}"
                f"{state[1]:10.4f}{sigma.max():10.3E}  MADE UP CFC-0\n"
            )
            (tmp_path / name).write_text(header + values(sigma))
        rows += f"{'F0':10}{nu[0]:10.4f}{nu[-1]:10.4f}{0.01:10.7f}    2          N    "
        rows += "".join(f"{name:10}" for name in names) + "\n"
    index = tmp_path / "FSCDXS"
    index.write_text(rows)
    tables = CrossSectionTable.from_lblrtm(index, "f0")
    assert repr(tables) == "CrossSectionTable('CX3Y', 2 bands, 810 to 1120 cm^-1)"
    for band, nu in zip(tables.bands, (WIDE, FINE), strict=True):
        assert [t for t, *_ in band] == [203.0, 293.0]
        np.testing.assert_allclose(band[0][3], table(nu, 203.0, 40.0), rtol=6e-4)
    with pytest.raises(absrbrs.InvalidInputError, match=r'molecule "F1": it has F0$'):
        CrossSectionTable.from_lblrtm(index, "F1")
    with pytest.raises(TypeError, match="molecule must be a str"):
        CrossSectionTable.from_lblrtm(index, 11)
    (tmp_path / "xs" / "F0BT1").unlink()
    with pytest.raises(FileNotFoundError):
        CrossSectionTable.from_lblrtm(index, "F0")
