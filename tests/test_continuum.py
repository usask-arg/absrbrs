"""The water-vapour continuum, its file reader and the lines' pedestals through the Python API
(made-up coefficients: AER data is never committed)."""

import numpy as np
import pytest

import absrbrs
from absrbrs import LineByLine, LineList, WaterContinuum, cross_section

C2 = 1.438776877503933  # cm K, from the exact SI constants
STATES = ("temperature", "pressure", "vmr")
NODES = np.arange(-20.0, 501.0, 10.0)
REFERENCE = {"reference_temperature": 296.0, "reference_pressure": 101300.0}
COLUMNS = {
    "wavenumber": NODES,
    "self_coefficient": 1e-22 * np.exp(-NODES / 150) * (1.2 + np.sin(NODES / 40)),
    "self_exponent": 4.0 + 2 * np.cos(NODES / 90),
    "foreign_coefficient": 1e-24 * np.exp(-NODES / 200) * (1.5 + np.cos(NODES / 60)),
}
STATE = {"temperature": 262.3, "pressure": 8e4, "vmr": 0.012}


def make(**changes):
    return WaterContinuum.from_arrays(**(COLUMNS | REFERENCE | changes))


def at_nodes(temperature, pressure, vmr):
    """The formula at the nodes, m^2/molecule, written independently of the extension."""
    t = REFERENCE["reference_temperature"] / temperature
    radiation = NODES * np.tanh(C2 * NODES / (2 * temperature))
    own = COLUMNS["self_coefficient"] * t ** COLUMNS["self_exponent"] * vmr
    foreign = COLUMNS["foreign_coefficient"] * (1 - vmr)
    density = t * pressure / REFERENCE["reference_pressure"]
    return 1e-4 * radiation * (own + foreign) * density


def catmull_rom(y, s):
    """Between y[1] (s = 0) and y[2] (s = 1): the Hermite cubic with the chords' slopes."""
    a, b = (y[2] - y[0]) / 2, (y[3] - y[1]) / 2
    h = 2 * s**3 - 3 * s**2 + 1
    return h * y[1] + (1 - h) * y[2] + (s**3 - 2 * s**2 + s) * a + (s**3 - s**2) * b


def test_values_follow_the_formula_at_and_between_the_nodes():
    temperature = np.array([[210.0], [296.0], [330.0]])
    vmr = np.array([0.0, 0.01, 1.0])
    s = np.array([0.0, 0.25, 0.7])
    inner = np.arange(1, NODES.size - 2)
    nu = (NODES[inner, None] + 10 * s).ravel()
    result = make().cross_section(wavenumber=nu, temperature=temperature, pressure=9e4, vmr=vmr)
    assert result.values.shape == (3, 3, nu.size)
    for i, j in np.ndindex(3, 3):
        y = at_nodes(temperature[i, 0], 9e4, vmr[j])
        expected = np.array(
            [[catmull_rom(y[k - 1 : k + 3], at) for at in s] for k in inner]
        ).ravel()
        np.testing.assert_allclose(
            result.values[i, j], expected, rtol=1e-12, atol=1e-13 * expected.max()
        )


def test_derivatives_match_finite_differences():
    continuum = make()
    nu = np.linspace(-20.0, 500.0, 333)
    result = continuum.cross_section(wavenumber=nu, derivatives=STATES, **STATE)
    assert result.derivatives == STATES
    for name, h in (("temperature", 0.02), ("pressure", 10.0), ("vmr", 1e-4)):
        above, below = (
            continuum.cross_section(wavenumber=nu, **(STATE | {name: STATE[name] + d})).values
            for d in (h, -h)
        )
        scale = np.abs(result.d(name)).max()
        np.testing.assert_allclose(
            result.d(name), (above - below) / (2 * h), rtol=0, atol=1e-7 * scale
        )


def test_the_grid_may_have_any_order_and_reach_beyond_the_nodes():
    nu = np.random.default_rng(3).permutation(np.linspace(-60.0, 700.0, 9001))
    continuum = make()
    kw = dict(temperature=[250.0, 300.0], pressure=1e5, vmr=0.01, derivatives="vmr")
    result = continuum.cross_section(wavenumber=nu, **kw)
    order = np.argsort(nu)
    ordered = continuum.cross_section(wavenumber=nu[order], num_threads=3, **kw)
    np.testing.assert_array_equal(result.values[:, order], ordered.values)
    np.testing.assert_array_equal(result.d("vmr")[:, order], ordered.d("vmr"))
    np.testing.assert_array_equal(result.wavenumber, nu)
    outside = (nu < NODES[0]) | (nu > NODES[-1])
    assert outside.any()
    assert (result.values[:, outside] == 0).all()
    assert (result.values[:, (nu > 1) & (nu < 500)] > 0).all()
    for array in (result.values, result.d("vmr"), result.wavenumber):
        assert not array.flags.writeable


def test_the_coefficients_are_kept():
    continuum = make()
    for name, values in COLUMNS.items():
        column = getattr(continuum, name)
        np.testing.assert_array_equal(column, values)
        assert not column.flags.writeable
    assert continuum.reference_temperature == 296.0
    assert continuum.reference_pressure == 101300.0
    assert continuum.title == ""
    assert repr(continuum) == "WaterContinuum(53 nodes, -20 to 500 cm^-1)"
    with pytest.raises(TypeError, match="from_mt_ckd"):
        WaterContinuum()


@pytest.mark.parametrize(
    ("changes", "error", "match"),
    [
        ({"self_exponent": [1.0]}, ValueError, "self_exponent has 1 values"),
        ({"foreign_coefficient": -NODES}, ValueError, "foreign_coefficient must be finite and non"),
        ({"wavenumber": NODES**2}, ValueError, "equal steps"),
        ({"wavenumber": [NODES]}, ValueError, "must be 1-D"),
        ({"reference_pressure": 0}, ValueError, "reference_pressure"),
        ({"reference_temperature": "296"}, TypeError, "reference_temperature"),
        ({"self_coefficient": NODES.astype(str)}, TypeError, "self_coefficient"),
    ],
)
def test_invalid_coefficients(changes, error, match):
    with pytest.raises(error, match=match) as info:
        make(**changes)
    if error is ValueError:
        assert isinstance(info.value, absrbrs.InvalidInputError)


@pytest.mark.parametrize(
    ("changes", "error", "match"),
    [
        ({"wavenumber": [1.0, 1.0]}, ValueError, "duplicate"),
        ({"temperature": -1.0}, ValueError, "temperature"),
        ({"vmr": 1.5}, ValueError, "vmr"),
        ({"derivatives": "nu"}, ValueError, "unknown derivative"),
        ({"derivatives": ("vmr", "vmr")}, ValueError, "twice"),
        ({"num_threads": 0}, ValueError, "num_threads"),
        ({"num_threads": True}, TypeError, "num_threads"),
        ({"pressure": np.broadcast_to(1.0, 2**28)}, ValueError, "MAX_CROSS_SECTION_VALUES"),
    ],
)
def test_invalid_calls(changes, error, match):
    with pytest.raises(error, match=match):
        make().cross_section(**({"wavenumber": [1.0, 2.0]} | STATE | changes))


def write_mt_ckd(path, *, leave_out=(), **attributes):
    """A file with the names and units of AER's, made by another netCDF implementation."""
    netcdf_file = pytest.importorskip("scipy.io").netcdf_file
    with netcdf_file(path, "w") as f:
        for name, value in attributes.items():
            setattr(f, name, value)
        f.createDimension("wavenumbers", NODES.size)
        columns = {
            "wavenumbers": NODES,
            "self_absco_ref": COLUMNS["self_coefficient"],
            "for_absco_ref": COLUMNS["foreign_coefficient"],
            "for_closure_absco_ref": 2 * COLUMNS["foreign_coefficient"],
            "self_texp": COLUMNS["self_exponent"],
        }
        for name in columns.keys() - set(leave_out):
            variable = f.createVariable(name, "f8", ("wavenumbers",))
            variable[:] = columns[name]
            variable.units = "made up"
        for name, value in (("ref_press", 1013.0), ("ref_temp", 296.0)):
            f.createVariable(name, "f8", ()).data[...] = value
    return path


def test_from_mt_ckd(tmp_path):
    path = write_mt_ckd(tmp_path / "absco.nc", Title="A made-up continuum", Contact="nobody")
    continuum = WaterContinuum.from_mt_ckd(path)
    for name, values in COLUMNS.items():
        np.testing.assert_array_equal(getattr(continuum, name), values)
    assert (continuum.reference_temperature, continuum.reference_pressure) == (296.0, 101300.0)
    assert continuum.title == "A made-up continuum"
    assert repr(continuum).startswith("WaterContinuum('A made-up continuum', 53 nodes")
    closure = WaterContinuum.from_mt_ckd(str(path), foreign="closure")
    np.testing.assert_array_equal(closure.foreign_coefficient, 2 * COLUMNS["foreign_coefficient"])
    with pytest.raises(absrbrs.InvalidInputError, match='expected "standard" or "closure"'):
        WaterContinuum.from_mt_ckd(path, foreign="self")
    with pytest.raises(TypeError, match="foreign must be a str"):
        WaterContinuum.from_mt_ckd(path, foreign=None)


def test_files_that_are_not_mt_ckd(tmp_path):
    old = write_mt_ckd(tmp_path / "old.nc", leave_out=["for_closure_absco_ref"])
    assert WaterContinuum.from_mt_ckd(old).title == ""
    with pytest.raises(absrbrs.ParseError, match="for_closure_absco_ref") as info:
        WaterContinuum.from_mt_ckd(old, foreign="closure")
    assert info.value.path == str(old)
    assert info.value.line_number is None
    text = tmp_path / "text.nc"
    text.write_text("not a netCDF file")
    with pytest.raises(absrbrs.ParseError, match="netCDF"):
        WaterContinuum.from_mt_ckd(text)
    with pytest.raises(FileNotFoundError):
        WaterContinuum.from_mt_ckd(tmp_path / "missing.nc")


def water_lines(**extra):
    return LineList.from_arrays(
        **{
            "molecule": [1, 1],
            "isotopologue": [1, 1],
            "nu": [100.0, 110.0],
            "s_ref": [1e-20, 3e-20],
            "e_lower": [100.0, 300.0],
            "gamma_air": [0.07, 0.09],
            "gamma_self": [0.4, 0.45],
            "n_air": [0.7, 0.6],
            "delta_air": [0.0, 0.0],
        }
        | extra
    )


@pytest.mark.parametrize("tier", ["fast", "accurate"])
def test_the_pedestal_is_the_value_at_the_cutoff(tier):
    """One line's profile less its value 25 cm^-1 from the centre, which a wider cutoff shows;
    likewise each derivative."""
    line = water_lines().select(wavenumber=(105.0, 115.0))
    nu = np.linspace(85.5, 134.5, 981)
    kw = dict(tier=tier, derivatives=STATES, **STATE)
    plain = cross_section(line, wavenumber=nu, **kw)
    without = cross_section(line, wavenumber=nu, subtract_pedestal=True, **kw)
    edge = cross_section(line, wavenumber=[135.0], cutoff=30.0, **kw)
    rtol = 1e-12 if tier == "accurate" else 2e-6
    for a, b, c in [
        (without.values, plain.values, edge.values),
        *((without.d(name), plain.d(name), edge.d(name)) for name in STATES),
    ]:
        assert abs(c[0]) > 0
        np.testing.assert_allclose(b - a, c[0], rtol=rtol, atol=1e-14 * np.abs(b).max())


def test_pedestals_line_derivatives_and_the_adjoint():
    lbl = LineByLine(water_lines(), tier="accurate", subtract_pedestal=True)
    nu = np.linspace(80.0, 130.0, 501)
    param = absrbrs.line_param("gamma_air", line=1)
    result = lbl.cross_section(wavenumber=nu, derivatives=STATES, line_derivatives=param, **STATE)
    g = np.cos(np.arange(nu.size)) / result.values.max()
    gradient = lbl.vjp(g, wavenumber=nu, **STATE)
    for name in STATES:
        terms = g * result.d(name)
        assert abs(getattr(gradient, name) - terms.sum()) <= 1e-12 * np.abs(terms).sum()
    terms = g * result.d(param.name)
    assert abs(gradient.gamma_air[1] - terms.sum()) <= 1e-12 * np.abs(terms).sum()


def test_the_part_from_the_mixing_is_tapered_and_the_rest_loses_its_pedestal():
    """A mixed line: r (K - K_W) + m L (1 - u^2), from calls without the option."""
    nu0, kw = 110.0, dict(tier="accurate", temperature=262.3, pressure=8e4, vmr=0.0)
    nu = np.linspace(85.5, 134.5, 981)

    def line(y, g):
        return water_lines(
            mixing_temperature=[296.0], mixing_y=[[0.0], [y]], mixing_g=[[0.0], [g]]
        ).select(wavenumber=(105.0, 115.0))

    def without(*mixing):
        return cross_section(line(*mixing), wavenumber=nu, subtract_pedestal=True, **kw).values

    # Y alone adds p Y L, and G alone multiplies K, in the lines with their pedestals in.
    mixed, plain = (cross_section(line(y, 0.0), wavenumber=nu, **kw).values for y in (0.3, 0.0))
    u = (nu - nu0) / 25.0
    scale = np.abs(mixed - plain) + plain
    difference = without(0.3, 0.0) - without(0.0, 0.0) - (mixed - plain) * (1 - u**2)
    assert np.all(np.abs(difference) <= 1e-13 * scale)
    r = 1 + 0.2 * (8e4 / 101325) ** 2
    np.testing.assert_allclose(without(0.0, 0.2), r * without(0.0, 0.0), rtol=1e-10)


def test_the_option_is_off_by_default():
    mixed = water_lines(mixing_temperature=[296.0], mixing_y=[[0.1], [0.0]])
    nu = np.linspace(80.0, 130.0, 501)
    kw = dict(wavenumber=nu, line_mixing=False, **STATE)
    off, default, on = (
        cross_section(mixed, **kw, **option).values
        for option in ({"subtract_pedestal": False}, {}, {"subtract_pedestal": True})
    )
    np.testing.assert_array_equal(off, default)
    assert (on < off).all()
    with pytest.raises(TypeError, match="subtract_pedestal must be a bool"):
        LineByLine(mixed, subtract_pedestal=1)
