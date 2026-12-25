"""Collision-induced absorption and its file reader through the Python API (made-up coefficients:
HITRAN's files are never committed)."""

import numpy as np
import pytest

import absrbrs
from absrbrs import CollisionInducedAbsorption, LineByLine, LineList

K_B = 1.380649e-23
STATES = ("temperature", "pressure", "vmr")
WIDE = np.linspace(1000.0, 1200.0, 81)
FINE = np.linspace(5000.0, 5050.0, 101)
STATE = {"temperature": 251.7, "pressure": 8e4, "partner_vmr": 0.21}


def coefficient(nu, temperature):
    middle, width = (nu[0] + nu[-1]) / 2, (nu[-1] - nu[0]) / 6
    shape = np.exp(-(((nu - middle) / width) ** 2)) * (1 + 0.1 * np.sin(nu))
    return 1e-45 * (300 / temperature) ** 1.5 * shape


BANDS = [
    [(t, WIDE, coefficient(WIDE, t)) for t in (200.0, 240.0, 296.0)],
    [(t, FINE, coefficient(FINE, t)) for t in (296.0, 230.0)],
]


def make(bands=BANDS):
    return CollisionInducedAbsorption.from_arrays(bands)


def expected(sets, nu, temperature, pressure, vmr):
    """The cross section, written independently of the extension."""
    sets = sorted(sets, key=lambda s: s[0])
    k = np.array([np.interp(nu, grid, values, left=0, right=0) for _, grid, values in sets])
    at_t = [np.interp(temperature, [t for t, _, _ in sets], column) for column in k.T]
    return 1e-10 * np.array(at_t) * vmr * pressure / (K_B * temperature)


def test_values_follow_the_tables():
    temperature = np.array([[150.0], [200.0], [251.7], [296.0], [330.0]])
    vmr = np.array([0.0, 0.21, 1.0])
    nu = np.concatenate([np.linspace(990.0, 1210.0, 777), np.linspace(4990.0, 5060.0, 555)])
    result = make().cross_section(
        wavenumber=nu, temperature=temperature, pressure=9e4, partner_vmr=vmr
    )
    assert result.values.shape == (5, 3, nu.size)
    np.testing.assert_array_equal(result.vmr, np.broadcast_to(vmr, (5, 3)))
    for i, j in np.ndindex(5, 3):
        both = sum(expected(band, nu, temperature[i, 0], 9e4, vmr[j]) for band in BANDS)
        np.testing.assert_allclose(result.values[i, j], both, rtol=1e-12, atol=0)
    outside = (nu < 1000) | ((nu > 1200) & (nu < 5000)) | (nu > 5050)
    assert (result.values[..., outside] == 0).all()
    assert (result.values[:, 1:, ~outside] > 0).all()


def test_derivatives_match_finite_differences():
    cia = make()
    nu = np.linspace(990.0, 5100.0, 4111)
    result = cia.cross_section(wavenumber=nu, derivatives=STATES, **STATE)
    assert result.derivatives == STATES
    for name, key, h in (
        ("temperature", "temperature", 0.02),
        ("pressure", "pressure", 10.0),
        ("vmr", "partner_vmr", 1e-3),
    ):
        above, below = (
            cia.cross_section(wavenumber=nu, **(STATE | {key: STATE[key] + d})).values
            for d in (h, -h)
        )
        scale = np.abs(result.d(name)).max()
        assert scale > 0
        np.testing.assert_allclose(
            result.d(name), (above - below) / (2 * h), rtol=0, atol=1e-7 * scale
        )


def test_the_grid_may_have_any_order():
    nu = np.random.default_rng(5).permutation(np.linspace(900.0, 5100.0, 9001))
    kw = dict(temperature=[250.0, 300.0], pressure=1e5, partner_vmr=0.2, derivatives=STATES)
    result = make().cross_section(wavenumber=nu, **kw)
    order = np.argsort(nu)
    ordered = make().cross_section(wavenumber=nu[order], num_threads=3, **kw)
    np.testing.assert_array_equal(result.values[:, order], ordered.values)
    for name in STATES:
        np.testing.assert_array_equal(result.d(name)[:, order], ordered.d(name))
        assert not result.d(name).flags.writeable
    np.testing.assert_array_equal(result.wavenumber, nu)


def test_it_adds_to_the_cross_sections_of_lines():
    lines = LineList.from_arrays(
        molecule=[7],
        isotopologue=[1],
        nu=[5020.0],
        s_ref=[1e-26],
        e_lower=[100.0],
        gamma_air=[0.05],
        gamma_self=[0.05],
        n_air=[0.7],
        delta_air=[0.0],
    )
    where = {"wavenumber": FINE, "temperature": [250.0, 270.0], "pressure": 9e4}
    own = LineByLine(lines).cross_section(vmr=0.21, derivatives="temperature", **where)
    cia = make().cross_section(partner_vmr=0.21, derivatives="temperature", **where)
    assert (own.values + cia.values).shape == (2, FINE.size)
    assert (own.d("temperature") + cia.d("temperature")).shape == (2, FINE.size)
    # The VMR of the absorber is not taken for that of the partner by mistake.
    with pytest.raises(TypeError, match="vmr"):
        make().cross_section(vmr=0.21, **where)


def test_the_data_sets_are_kept():
    cia = make()
    assert cia.pair == ""
    assert [[t for t, _, _ in band] for band in cia.bands] == [
        [200.0, 240.0, 296.0],
        [230.0, 296.0],
    ]
    for band, given in zip(cia.bands, (BANDS[0], BANDS[1][::-1]), strict=True):
        for (_, nu, k), (_, nu_given, k_given) in zip(band, given, strict=True):
            np.testing.assert_array_equal(nu, nu_given)
            np.testing.assert_array_equal(k, k_given)
            assert not nu.flags.writeable
            assert not k.flags.writeable
    again = make(cia.bands)
    np.testing.assert_array_equal(
        again.cross_section(wavenumber=WIDE, **STATE).values,
        cia.cross_section(wavenumber=WIDE, **STATE).values,
    )
    assert repr(cia) == "CollisionInducedAbsorption(2 bands, 1000 to 5050 cm^-1)"
    assert repr(make(BANDS[:1])) == "CollisionInducedAbsorption(1 band, 1000 to 1200 cm^-1)"
    with pytest.raises(TypeError, match="from_hitran"):
        CollisionInducedAbsorption()


def test_a_later_band_replaces_an_earlier_one():
    part = np.linspace(1050.0, 1100.0, 11)
    flat = make([BANDS[0], [(296.0, part, np.full(11, 7e-45))]])
    nu = np.array([1049.9, 1050.0, 1077.7, 1100.0, 1100.1])
    result = flat.cross_section(wavenumber=nu, **STATE).values
    first = expected(BANDS[0], nu, 251.7, 8e4, 0.21)
    second = 1e-10 * 7e-45 * 0.21 * 8e4 / (K_B * 251.7)
    np.testing.assert_allclose(result, [first[0], second, second, second, first[4]], rtol=1e-12)


@pytest.mark.parametrize(
    ("bands", "error", "match"),
    [
        ([], ValueError, "there are no bands"),
        ([[]], ValueError, "band 0 has no data sets"),
        ([[(250.0, [1.0, 2.0])]], ValueError, r"bands\[0\]\[0\] must be \(temperature, wavenumber"),
        ([[(250.0, [1.0, 2.0], [1.0])]], ValueError, "2 wavenumbers, but 1 coefficients"),
        ([[(250.0, [2.0, 1.0], [1.0, 1.0])]], ValueError, "must increase"),
        ([[(0.0, [1.0, 2.0], [1.0, 1.0])]], ValueError, "temperature 0 K"),
        ([[(250.0, [1.0, 2.0], [1.0, 1.0])] * 2], ValueError, "two data sets at 250 K"),
        ([[(250.0, [[1.0, 2.0]], [1.0, 1.0])]], ValueError, r"wavenumber of bands\[0\]\[0\] must"),
        ([[("250", [1.0, 2.0], [1.0, 1.0])]], TypeError, r"temperature of bands\[0\]\[0\]"),
        ([[(250.0, [1.0, 2.0], ["a", "b"])]], TypeError, r"coefficient of bands\[0\]\[0\]"),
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
        ({"partner_vmr": 1.5}, ValueError, "vmr 1.5"),
        ({"partner_vmr": "1"}, TypeError, "partner_vmr"),
        (
            {"temperature": [250.0] * 2, "partner_vmr": [0.1] * 3},
            ValueError,
            "temperature, pressure and partner_vmr do not broadcast",
        ),
        ({"derivatives": "partner_vmr"}, ValueError, "unknown derivative"),
        ({"num_threads": 0}, ValueError, "num_threads"),
        ({"pressure": np.broadcast_to(1.0, 2**28)}, ValueError, "MAX_CROSS_SECTION_VALUES"),
    ],
)
def test_invalid_calls(changes, error, match):
    with pytest.raises(error, match=match):
        make().cross_section(**({"wavenumber": [1.0, 2.0]} | STATE | changes))


def data_set(pair, temperature, nu, k, reference):
    """A data set in HITRAN's format."""
    header = (
        f"{pair:>20}{nu[0]:10.3f}{nu[-1]:10.3f}{nu.size:7d}{temperature:7.1f}"
        f"{k.max():10.3E}{0.5:6.3f}{'made up':>27}{reference:3d}"
    )
    assert len(header) == 100
    return [header, *(f"{a:10.4f} {b:10.3E}" for a, b in zip(nu, k, strict=True))]


def write_cia(path, sets):
    path.write_text("\n".join(line for s in sets for line in data_set(*s)) + "\n")
    return path


def test_from_hitran(tmp_path):
    sets = [
        ("O2-N2", t, nu, coefficient(nu, t), 7)
        for nu, temperatures in ((WIDE, (200.0, 296.0)), (FINE, (230.0, 296.0)))
        for t in temperatures
    ]
    path = write_cia(tmp_path / "O2-N2.cia", sets)
    cia = CollisionInducedAbsorption.from_hitran(path)
    assert cia.pair == "O2-N2"
    assert repr(cia) == "CollisionInducedAbsorption('O2-N2', 2 bands, 1000 to 5050 cm^-1)"
    read = [data for band in cia.bands for data in band]
    assert [t for t, _, _ in read] == [200.0, 296.0, 230.0, 296.0]
    for (_, nu, k), (_, _, nu_given, k_given, _) in zip(read, sets, strict=True):
        np.testing.assert_allclose(nu, nu_given, atol=6e-5)
        np.testing.assert_allclose(k, k_given, rtol=6e-4)
    assert CollisionInducedAbsorption.from_hitran(str(path)).pair == "O2-N2"


def test_files_that_are_not_hitran(tmp_path):
    path = write_cia(tmp_path / "short.cia", [("O2-O2", 296.0, WIDE, coefficient(WIDE, 296.0), 7)])
    path.write_text("\n".join(path.read_text().splitlines()[:-3]))
    with pytest.raises(absrbrs.ParseError, match="78 of the 81 points") as info:
        CollisionInducedAbsorption.from_hitran(path)
    assert info.value.path == str(path)
    assert info.value.line_number == 1
    text = tmp_path / "text.cia"
    text.write_text("not a .cia file\n")
    with pytest.raises(absrbrs.ParseError, match="header"):
        CollisionInducedAbsorption.from_hitran(text)
    with pytest.raises(FileNotFoundError):
        CollisionInducedAbsorption.from_hitran(tmp_path / "missing.cia")
