"""Collision-induced absorption and its file reader through the Python API (made-up coefficients:
HITRAN's files are never committed)."""

import os
import sys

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


# MT_CKD's variables in pyLBL's file, with their first wavenumber, step and number of values.
MT_CKD = {
    "ct_296": (-10.0, 5.0, 73),
    "ct_220": (-10.0, 5.0, 73),
    "sf_296": (-10.0, 5.0, 73),
    "sf_220": (-10.0, 5.0, 73),
    "xn2_272": (2000.0, 4.0, 30),
    "xn2_228": (2000.0, 4.0, 30),
    "a_h2o": (2000.0, 4.0, 30),
    "xn2": (4340.0, 3.0, 25),
    "o2_f": (1340.0, 5.0, 21),
    "o2_t": (1340.0, 5.0, 21),
    "o2_inf1": (7536.0, 2.0, 31),
    "o2_inf3": (12961.5, 1.0, 41),
    "o2_invis": (15140.0, 10.0, 51),
}


def mt_ckd_contents():
    rng = np.random.default_rng(11)
    contents = {name: rng.uniform(0.5, 1.5, n) for name, (_, _, n) in MT_CKD.items()}
    contents["o2_t"] = rng.uniform(-200.0, 500.0, 21)
    for name in ("xn2_272", "xn2_228"):
        contents[name][0] = 0.0
    return contents


def write_mt_ckd(path, contents, *, leave_out=(), **first):
    """A file with the names and attributes of pyLBL's."""
    netcdf = pytest.importorskip("netCDF4")
    with netcdf.Dataset(path, "w") as f:
        for name in contents.keys() - set(leave_out):
            start, step, n = MT_CKD[name]
            start = first.get(name, start)
            f.createDimension(f"n_{name}", n)
            variable = f.createVariable(name, "f8", (f"n_{name}",))
            variable[:] = contents[name]
            variable.wavenumber_lower_bound = start
            variable.wavenumber_upper_bound = start + (n - 1) * step
            variable.wavenumber_resolution = step
    return path


def mt_ckd_coefficients(c, pair, temperature):
    """k (cm^-1 amagat^-2) at the nodes of each band, written independently of the reader."""
    absorber, partner = pair.split("-")
    x = {"N2": 0.79, "O2": 0.21} if partner == "air" else {partner: 1.0}
    n2, o2, h2o = (x.get(name, 0.0) for name in ("N2", "O2", "H2O"))

    def nodes(name):
        first, step, n = MT_CKD[name]
        return first + step * np.arange(n)

    def thermal(nu):
        return np.tanh(1.438776877 * nu / (2 * temperature))

    if absorber == "N2":
        cold = (296 - temperature) / 76
        nu = nodes("ct_296")
        n2_n2 = nu * c["ct_296"] ** (1 - cold) * c["ct_220"] ** cold
        air = c["sf_296"] ** (1 - cold) * c["sf_220"] ** cold
        yield nu, n2_n2 * (n2 + h2o + o2 * (air * 0.79 - 0.79) / 0.21) * thermal(nu)
        nu = nodes("xn2_272")
        cold = (1 / temperature - 1 / 272) / (1 / 228 - 1 / 272)
        n2_n2 = np.append(0.0, c["xn2_272"][1:] ** (1 - cold) * c["xn2_228"][1:] ** cold)
        sum_ = n2 + o2 * (1.294 - 0.4545 * temperature / 296) + h2o * c["a_h2o"] * 9 / 7
        yield nu, n2_n2 * sum_ * thermal(nu)
        yield nodes("xn2"), c["xn2"] * (n2 + o2 + h2o)
    else:
        nu = nodes("o2_f")
        k = c["o2_f"] * np.exp(c["o2_t"] / 296 - c["o2_t"] / temperature)
        yield nu, k * (n2 + o2 + h2o) * thermal(nu)
        yield nodes("o2_inf1"), c["o2_inf1"] * (o2 / 0.446 + n2 * 0.3 / 0.446 + h2o)
        yield nodes("o2_inf3"), c["o2_inf3"] * (n2 + o2 + h2o)
        if o2:
            yield nodes("o2_invis"), c["o2_invis"] * o2 * 4.342199e-6


@pytest.mark.parametrize("absorber", ["N2", "O2"])
@pytest.mark.parametrize("partner", ["N2", "O2", "H2O", "air"])
def test_from_mt_ckd(tmp_path, absorber, partner):
    contents = mt_ckd_contents()
    path = write_mt_ckd(tmp_path / "mt-ckd.nc", contents)
    pair = f"{absorber}-{partner}"
    cia = CollisionInducedAbsorption.from_mt_ckd(path, pair)
    assert cia.pair == pair
    temperature, pressure = np.array([100.0, 208.0, 296.0, 400.0]), 7e4
    for t in temperature:
        for nu, k in mt_ckd_coefficients(contents, pair, t):
            nu, k = nu[nu > 0], k[nu > 0]
            values = cia.cross_section(
                wavenumber=nu, temperature=t, pressure=pressure, partner_vmr=0.6
            ).values
            density = 0.6 * (273.0 / t) * (pressure / 101300.0)
            expected = 1e-4 * k * density / 2.68675e19
            np.testing.assert_allclose(values, expected, rtol=1e-6, atol=1e-13 * expected.max())
    outside = [351.0, 1300.0, 1990.0, 4300.0, 7500.0, 12900.0, 15000.0, 30000.0]
    beyond = cia.cross_section(wavenumber=outside, temperature=250.0, pressure=1e5, partner_vmr=1)
    assert (beyond.values == 0).all()


def test_mt_ckd_is_smooth_between_its_nodes_and_temperatures(tmp_path):
    contents = mt_ckd_contents()
    x = np.arange(21) / 20
    contents["o2_f"] = 1 + x - 2 * x**2  # which the cubic keeps, but for the first and last step
    contents["o2_t"][:] = 400.0
    path = write_mt_ckd(tmp_path / "mt-ckd.nc", contents)
    cia = CollisionInducedAbsorption.from_mt_ckd(path, "O2-air")
    nu, temperature = np.linspace(1345.0, 1435.0, 901), np.array([[181.0], [247.3], [333.0]])
    x = (nu - 1340.0) / 100
    result = cia.cross_section(
        wavenumber=nu,
        temperature=temperature[:, 0],
        pressure=101300.0,
        partner_vmr=1.0,
        derivatives="temperature",
    )

    def expected(t):
        k = (1 + x - 2 * x**2) * np.exp(400 / 296 - 400 / t) * np.tanh(1.438776877 * nu / (2 * t))
        return 1e-4 * k * 273 / t / 2.68675e19

    np.testing.assert_allclose(result.values, expected(temperature), rtol=2e-4)
    slope = (expected(temperature + 0.01) - expected(temperature - 0.01)) / 0.02
    np.testing.assert_allclose(result.d("temperature"), slope, atol=0.02 * np.abs(slope).max())


def test_mt_ckd_files_and_pairs_that_do_not_fit(tmp_path, monkeypatch):
    contents = mt_ckd_contents()
    path = tmp_path / "mt-ckd.nc"

    def message(pair, **kw):
        with pytest.raises(absrbrs.ParseError) as info:
            CollisionInducedAbsorption.from_mt_ckd(write_mt_ckd(path, contents, **kw), pair)
        assert info.value.path == str(path)
        return str(info.value)

    assert "no variable 'xn2'" in message("N2-N2", leave_out=["xn2"])
    assert "no variable 'o2_t'" in message("O2-air", leave_out=["o2_t"])
    assert "'sf_220' is not at the wavenumbers of 'ct_296'" in message("N2-air", sf_220=-5.0)
    contents["o2_inf1"][3] = -1.0
    assert "'o2_inf1' has values that are not finite and non-negative" in message("O2-N2")
    contents["o2_t"][3] = np.nan
    assert "'o2_t' has values that are not finite" in message("O2-N2")
    # A file needs the variables of the absorber only, and those in the visible for O2-O2 only.
    CollisionInducedAbsorption.from_mt_ckd(path, "N2-air")
    for pair in ("O2", "N2-Ar", "n2-n2", ""):
        with pytest.raises(absrbrs.InvalidInputError, match="pair must be one of N2-N2, N2-O2"):
            CollisionInducedAbsorption.from_mt_ckd(path, pair)
    with pytest.raises(TypeError, match="pair must be a str, not NoneType"):
        CollisionInducedAbsorption.from_mt_ckd(path, None)
    with pytest.raises(FileNotFoundError):
        CollisionInducedAbsorption.from_mt_ckd(tmp_path / "missing.nc", "N2-N2")
    path.write_text("not a netCDF file")
    with pytest.raises(absrbrs.ParseError, match="not pyLBL's file"):
        CollisionInducedAbsorption.from_mt_ckd(path, "N2-N2")
    monkeypatch.setitem(sys.modules, "netCDF4", None)
    with pytest.raises(ImportError, match=r"CollisionInducedAbsorption.*absrbrs\[netcdf\]"):
        CollisionInducedAbsorption.from_mt_ckd(path, "N2-N2")


def test_the_real_mt_ckd_file():
    """Opt-in: the user's own copy of pyLBL's ``mt-ckd.nc``."""
    path = os.environ.get("ABSRBRS_MT_CKD_CO2_FILE")
    if path is None:
        pytest.skip("set ABSRBRS_MT_CKD_CO2_FILE to pyLBL's mt-ckd.nc")
    bands = {
        "N2": [(0.0, 350.0), (1997.784896, 2901.576661), (4340.0, 4910.0)],
        "O2": [(1340.0, 1850.0), (7536.0, 8500.0), (12961.5, 13221.5), (15140.0, 29870.0)],
    }
    # Where each band is strongest, at the temperatures of the atmosphere.
    peaks = {"N2": [(90, 112), (2320, 2360), (4600, 4700)]}
    peaks["O2"] = [(1540, 1600), (7850, 7920), (13100, 13200), (17200, 17400)]
    for absorber, ranges in bands.items():
        cia = CollisionInducedAbsorption.from_mt_ckd(path, f"{absorber}-air")
        found = [(band[0][1][0], band[0][1][-1]) for band in cia.bands]
        np.testing.assert_allclose(found, ranges, rtol=0, atol=1e-5)
        for band, (first, last) in zip(cia.bands, peaks[absorber], strict=True):
            for temperature, nu, k in band:
                if 200 <= temperature <= 300:
                    assert first < nu[k.argmax()] < last
