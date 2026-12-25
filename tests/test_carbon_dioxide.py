"""The CO2 continuum, the reader of its file and the taper of the lines through the Python API
(made-up coefficients: AER data is never committed)."""

import os
import sys

import numpy as np
import pytest

import absrbrs
from absrbrs import CarbonDioxideContinuum, LineByLine, LineList, cross_section

C2 = 1.438776877503933  # cm K, from the exact SI constants
STATES = ("temperature", "pressure", "vmr")
NODES = np.arange(-4.0, 101.0, 2.0)
REFERENCE = {"reference_temperature": 296.0, "reference_pressure": 101300.0}
COLUMNS = {
    "wavenumber": NODES,
    "coefficient": 1e-26 * np.exp(-(((NODES - 60) / 25) ** 2)) * (1.3 + np.sin(NODES / 5)),
    "exponent": np.where((NODES > 40) & (NODES < 60), -0.6, 0.0),
}
STATE = {"temperature": 231.7, "pressure": 4e4, "vmr": 4e-4}


def make(**changes):
    return CarbonDioxideContinuum.from_arrays(**(COLUMNS | REFERENCE | changes))


def test_values_follow_the_formula_at_the_nodes():
    temperature = np.array([210.0, 296.0, 330.0])
    result = make().cross_section(
        wavenumber=NODES, temperature=temperature, pressure=9e4, vmr=[0.0, 4e-4, 1.0]
    )
    t = (296.0 / temperature)[:, None]
    radiation = NODES * np.tanh(C2 * NODES / (2 * temperature[:, None]))
    coefficient = COLUMNS["coefficient"] * t ** COLUMNS["exponent"]
    expected = 1e-4 * radiation * coefficient * t * 9e4 / 101300.0
    np.testing.assert_allclose(result.values, expected, rtol=1e-13)


def test_between_the_nodes_a_parabola_is_kept():
    # At high temperatures R is c2 nu^2/(2 T): with a constant coefficient, a parabola.
    nu = np.linspace(2.0, 98.0, 777)
    continuum = make(coefficient=np.full(NODES.size, 1e-26), exponent=0 * NODES)
    values = continuum.cross_section(wavenumber=nu, temperature=1e6, pressure=1e5, vmr=0).values
    expected = 1e-30 * C2 * nu**2 / 2e6 * 296e-6 * 1e5 / 101300.0
    np.testing.assert_allclose(values, expected, rtol=1e-8)


def test_derivatives_match_finite_differences():
    continuum = make()
    nu = np.linspace(-4.0, 100.0, 333)
    result = continuum.cross_section(wavenumber=nu, derivatives=STATES, **STATE)
    assert result.derivatives == STATES
    for name, h in (("temperature", 0.02), ("pressure", 10.0)):
        above, below = (
            continuum.cross_section(wavenumber=nu, **(STATE | {name: STATE[name] + d})).values
            for d in (h, -h)
        )
        scale = np.abs(result.d(name)).max()
        np.testing.assert_allclose(
            result.d(name), (above - below) / (2 * h), rtol=0, atol=1e-7 * scale
        )
    assert (result.d("vmr") == 0).all()


def test_the_grid_may_have_any_order_and_reach_beyond_the_nodes():
    nu = np.random.default_rng(3).permutation(np.linspace(-20.0, 200.0, 9001))
    kw = dict(temperature=[250.0, 300.0], pressure=1e5, vmr=0.01, derivatives="temperature")
    result = make().cross_section(wavenumber=nu, **kw)
    order = np.argsort(nu)
    ordered = make().cross_section(wavenumber=nu[order], num_threads=3, **kw)
    np.testing.assert_array_equal(result.values[:, order], ordered.values)
    np.testing.assert_array_equal(result.d("temperature")[:, order], ordered.d("temperature"))
    outside = (nu < NODES[0]) | (nu > NODES[-1])
    assert outside.any()
    assert (result.values[:, outside] == 0).all()
    assert (result.values[:, (nu > 1) & (nu < 100)] > 0).all()


def test_the_coefficients_are_kept():
    continuum = make()
    for name, values in COLUMNS.items():
        column = getattr(continuum, name)
        np.testing.assert_array_equal(column, values)
        assert not column.flags.writeable
    assert continuum.reference_temperature == 296.0
    assert continuum.reference_pressure == 101300.0
    assert repr(continuum) == "CarbonDioxideContinuum(53 nodes, -4 to 100 cm^-1)"
    with pytest.raises(TypeError, match="from_mt_ckd"):
        CarbonDioxideContinuum()


@pytest.mark.parametrize(
    ("changes", "error", "match"),
    [
        ({"exponent": [1.0]}, ValueError, "exponent has 1 values"),
        ({"coefficient": -NODES}, ValueError, "coefficient must be finite and non"),
        ({"wavenumber": NODES**2}, ValueError, "equal steps"),
        ({"wavenumber": [NODES]}, ValueError, "must be 1-D"),
        ({"reference_pressure": 0}, ValueError, "reference_pressure"),
        ({"reference_temperature": "296"}, TypeError, "reference_temperature"),
    ],
)
def test_invalid_coefficients(changes, error, match):
    with pytest.raises(error, match=match) as info:
        make(**changes)
    if error is ValueError:
        assert isinstance(info.value, absrbrs.InvalidInputError)


# The variables of the file with their first and last wavenumber, 2 cm^-1 apart.
FILE = {"bfco2": (-4.0, 100.0), "x_factor_co2": (20.0, 60.0), "tdep_bandhead": (44.0, 52.0)}


def contents():
    rng = np.random.default_rng(8)
    return {
        name: rng.uniform(0.5, 1.5, round((last - first) / 2) + 1)
        for name, (first, last) in FILE.items()
    }


def write(path, values, *, leave_out=(), **changes):
    """A file with the names and attributes of pyLBL's."""
    netcdf = pytest.importorskip("netCDF4")
    with netcdf.Dataset(path, "w") as f:
        for name in values.keys() - set(leave_out):
            f.createDimension(f"n_{name}", values[name].size)
            variable = f.createVariable(name, "f8", (f"n_{name}",))
            variable[:] = values[name]
            first, last = changes.get(name, FILE[name])
            variable.wavenumber_lower_bound = first
            variable.wavenumber_upper_bound = last
            variable.wavenumber_resolution = 2.0
    return path


def test_from_mt_ckd(tmp_path):
    values = contents()
    continuum = CarbonDioxideContinuum.from_mt_ckd(write(tmp_path / "mt-ckd.nc", values))
    np.testing.assert_array_equal(continuum.wavenumber, NODES)
    assert (continuum.reference_temperature, continuum.reference_pressure) == (296.0, 101300.0)
    # With the model's own form: 1e-20 bfco2 x_factor (T/246)^tdep, whatever the temperature.
    factor, power = np.ones(NODES.size), np.zeros(NODES.size)
    factor[12:33], power[24:29] = values["x_factor_co2"], values["tdep_bandhead"]
    assert (NODES[12], NODES[32], NODES[24], NODES[28]) == (20.0, 60.0, 44.0, 52.0)
    for temperature in (200.0, 296.0):
        own = continuum.coefficient * (296.0 / temperature) ** continuum.exponent
        expected = 1e-20 * values["bfco2"] * factor * (temperature / 246.0) ** power
        np.testing.assert_allclose(own, expected, rtol=1e-14)


def test_files_that_do_not_have_the_continuum(tmp_path):
    path = tmp_path / "mt-ckd.nc"

    def message(values, **kw):
        with pytest.raises(absrbrs.ParseError) as info:
            CarbonDioxideContinuum.from_mt_ckd(write(path, values, **kw))
        assert info.value.path == str(path)
        assert info.value.line_number is None
        return str(info.value)

    values = contents()
    assert "no variable 'tdep_bandhead'" in message(values, leave_out=["tdep_bandhead"])
    assert "attributes of 'bfco2' do not agree" in message(values, bfco2=(-4.0, 110.0))
    assert "'x_factor_co2' is not at the wavenumbers" in message(values, x_factor_co2=(21.0, 61.0))
    assert "'x_factor_co2' is not at the wavenumbers" in message(values, x_factor_co2=(80.0, 120.0))
    values["bfco2"][7] = np.nan
    assert "'bfco2' has values that are not finite" in message(values)
    path.write_text("not a netCDF file")
    with pytest.raises(absrbrs.ParseError, match="not pyLBL's file"):
        CarbonDioxideContinuum.from_mt_ckd(path)
    with pytest.raises(FileNotFoundError):
        CarbonDioxideContinuum.from_mt_ckd(tmp_path / "missing.nc")


def test_the_real_file():
    """Opt-in: the user's own copy of pyLBL's ``mt-ckd.nc``."""
    path = os.environ.get("ABSRBRS_MT_CKD_CO2_FILE")
    if path is None:
        pytest.skip("set ABSRBRS_MT_CKD_CO2_FILE to pyLBL's mt-ckd.nc")
    continuum = CarbonDioxideContinuum.from_mt_ckd(path)
    nu = continuum.wavenumber
    assert repr(continuum) == "CarbonDioxideContinuum(5003 nodes, -4 to 10000 cm^-1)"
    at = nu[continuum.exponent != 0]
    assert (at[0], at[-1]) == (2386.0, 2434.0)
    # Strongest at the two fundamentals.
    strongest = nu[np.argsort(continuum.coefficient)[-2:]]
    assert all(((600 < strongest) & (strongest < 740)) | ((2250 < strongest) & (strongest < 2400)))


def test_without_netcdf4(monkeypatch):
    monkeypatch.setitem(sys.modules, "netCDF4", None)
    with pytest.raises(ImportError, match=r"absrbrs\[netcdf\]"):
        CarbonDioxideContinuum.from_mt_ckd("mt-ckd.nc")


def lines(**extra):
    return LineList.from_arrays(
        **{
            "molecule": [2, 2],
            "isotopologue": [1, 1],
            "nu": [60.0, 70.0],
            "s_ref": [1e-20, 3e-20],
            "e_lower": [100.0, 300.0],
            "gamma_air": [0.07, 0.09],
            "gamma_self": [0.1, 0.12],
            "n_air": [0.7, 0.6],
            "delta_air": [-0.004, 0.02],
            "mixing_temperature": [200.0, 296.0],
            "mixing_y": [[0.1, 0.08], [-0.04, -0.03]],
        }
        | extra
    )


@pytest.mark.parametrize("tier", ["fast", "accurate"])
def test_the_taper_multiplies_the_line(tier):
    line = lines().select(wavenumber=(65.0, 75.0))
    nu = np.linspace(40.0, 100.0, 1201)
    kw = dict(wavenumber=nu, tier=tier, derivatives=STATES, **STATE)
    plain, tapered = cross_section(line, **kw), cross_section(line, taper=True, **kw)
    # delta_air = 0.02 cm^-1/atm, and none known for the pure gas: delta_air again.
    offset = nu - 70.0 - 0.02 * STATE["pressure"] / 101325
    t = 1 - (offset / 25.0) ** 2
    np.testing.assert_allclose(tapered.values, plain.values * t**2, rtol=1e-9, atol=0)
    slope = 4 * offset * t / 25.0**2
    shift = {"temperature": 0.0, "pressure": 0.02 / 101325, "vmr": 0.0}
    for name in STATES:
        expected = plain.d(name) * t**2 + plain.values * slope * shift[name]
        scale = np.abs(expected).max()
        np.testing.assert_allclose(tapered.d(name), expected, rtol=1e-9, atol=1e-13 * scale)


def test_the_taper_in_line_derivatives_and_the_adjoint():
    lbl = LineByLine(lines(), tier="accurate", taper=True)
    nu = np.linspace(30.0, 100.0, 701)
    params = [absrbrs.line_param(name, line=1) for name in ("nu", "delta_air", "gamma_air")]
    kw = dict(wavenumber=nu, **STATE)
    result = lbl.cross_section(derivatives=STATES, line_derivatives=params, **kw)
    g = np.cos(np.arange(nu.size)) / result.values.max()
    gradient = lbl.vjp(g, **kw)
    pairs = [(getattr(gradient, name), result.d(name)) for name in STATES]
    fields = ("nu", "delta_air", "gamma_air")
    pairs += [
        (getattr(gradient, f)[1], result.d(p.name)) for f, p in zip(fields, params, strict=True)
    ]
    for adjoint, row in pairs:
        terms = g * row
        assert abs(adjoint - terms.sum()) <= 1e-12 * np.abs(terms).sum()


def test_the_taper_is_off_by_default_and_not_with_the_pedestals():
    kw = dict(wavenumber=np.linspace(30.0, 100.0, 701), **STATE)
    off, default = (cross_section(lines(), **kw, **o).values for o in ({"taper": False}, {}))
    np.testing.assert_array_equal(off, default)
    with pytest.raises(absrbrs.InvalidInputError, match="choose one"):
        LineByLine(lines(), taper=True, subtract_pedestal=True)
    with pytest.raises(TypeError, match="taper must be a bool"):
        LineByLine(lines(), taper=1)
