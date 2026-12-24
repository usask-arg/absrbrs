"""First-order line mixing and the AER line files through the Python API (made-up records: AER
data is never committed)."""

import numpy as np
import pytest

import absrbrs
from absrbrs import LineByLine, LineList, cross_section, line_param

NODES = [200.0, 250.0, 296.0, 340.0]
Y = np.array([[0.3, 0.2, 0.15, 0.1], [0.0, 0.0, 0.0, 0.0], [-0.2, -0.15, -0.1, -0.1]])
G = np.array([[-0.02, -0.01, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.01, 0.01, 0.02, 0.02]])
GRID = np.linspace(660.0, 675.0, 1501)
STATE = {"temperature": 262.3, "pressure": 8e4, "vmr": 0.1}


def make(**extra):
    kw = dict(
        molecule=[2] * 3,
        isotopologue=[1] * 3,
        nu=[668.0, 667.0, 669.5],
        s_ref=[1e-19, 2e-19, 5e-20],
        e_lower=[100.0, 50.0, 300.0],
        gamma_air=[0.07, 0.072, 0.068],
        gamma_self=[0.1, 0.09, 0.11],
        n_air=[0.7, 0.71, 0.69],
        delta_air=[0.0, 0.0, 0.0],
    )
    kw.update(extra)
    return LineList.from_arrays(**kw)


def mixed(**extra):
    return make(mixing_temperature=NODES, mixing_y=Y, mixing_g=G, **extra)


def test_coefficients_stay_with_their_lines():
    lines = mixed()
    np.testing.assert_array_equal(lines.nu, [667.0, 668.0, 669.5])
    np.testing.assert_array_equal(lines.mixing_temperature, NODES)
    np.testing.assert_array_equal(lines.mixing_y, Y[[1, 0, 2]])
    np.testing.assert_array_equal(lines.mixing_g, G[[1, 0, 2]])
    for array in (lines.mixing_temperature, lines.mixing_y, lines.mixing_g):
        assert not array.flags.writeable
    some = lines.select(wavenumber=(667.5, 700.0))
    np.testing.assert_array_equal(some.mixing_y, Y[[0, 2]])
    moved = lines.with_column("nu", [667.0, 670.0, 669.5])
    np.testing.assert_array_equal(moved.mixing_y, Y[[1, 2, 0]])
    assert "with mixing coefficients" in repr(lines)
    plain = make()
    assert plain.mixing_temperature is None and plain.mixing_y is None and plain.mixing_g is None
    assert "mixing" not in repr(plain)


def test_one_coefficient_may_be_left_out():
    only_y = make(mixing_temperature=[296], mixing_y=[[1], [0], [2]])
    np.testing.assert_array_equal(only_y.mixing_y, [[0.0], [1.0], [2.0]])
    np.testing.assert_array_equal(only_y.mixing_g, np.zeros((3, 1)))
    only_g = make(mixing_temperature=NODES, mixing_g=np.asfortranarray(G))
    np.testing.assert_array_equal(only_g.mixing_y, np.zeros((3, 4)))
    np.testing.assert_array_equal(only_g.mixing_g, G[[1, 0, 2]])


@pytest.mark.parametrize(
    ("extra", "error", "match"),
    [
        ({"mixing_y": Y}, ValueError, "need mixing_temperature"),
        ({"mixing_temperature": NODES}, ValueError, "without mixing_y or mixing_g"),
        (
            {"mixing_temperature": NODES, "mixing_y": Y[:2]},
            ValueError,
            r"\(2, 4\), expected \(3, 4",
        ),
        ({"mixing_temperature": NODES, "mixing_y": Y.T}, ValueError, "mixing_y has shape"),
        ({"mixing_temperature": NODES, "mixing_g": Y[0]}, ValueError, "mixing_g has shape"),
        ({"mixing_temperature": [NODES], "mixing_y": Y}, ValueError, "must be 1-D"),
        ({"mixing_temperature": NODES[::-1], "mixing_y": Y}, ValueError, "strictly increasing"),
        ({"mixing_temperature": [], "mixing_y": np.zeros((3, 0))}, ValueError, "at least one"),
        ({"mixing_temperature": NODES, "mixing_y": Y * np.nan}, ValueError, "Y is not finite"),
        ({"mixing_temperature": NODES, "mixing_y": Y.astype(str)}, TypeError, "mixing_y"),
    ],
)
def test_invalid_coefficients(extra, error, match):
    with pytest.raises(error, match=match) as info:
        make(**extra)
    if error is ValueError:
        assert isinstance(info.value, absrbrs.InvalidInputError)


@pytest.mark.parametrize("tier", ["fast", "accurate"])
def test_the_option_and_zero_coefficients_give_the_plain_result(tier):
    kw = dict(wavenumber=GRID, tier=tier, derivatives=("temperature", "pressure", "vmr"), **STATE)
    plain = cross_section(make(), **kw)
    zero = make(mixing_temperature=NODES, mixing_y=0 * Y)
    for lines, line_mixing in ((mixed(), False), (zero, True)):
        other = cross_section(lines, line_mixing=line_mixing, **kw)
        np.testing.assert_array_equal(other.values, plain.values)
        for name in plain.derivatives:
            np.testing.assert_array_equal(other.d(name), plain.d(name))
    changed = cross_section(mixed(), **kw)
    assert np.abs(changed.values - plain.values).max() > 1e-3 * plain.values.max()
    with pytest.raises(TypeError, match="line_mixing must be a bool"):
        LineByLine(mixed(), line_mixing=1)


def test_a_single_line_has_the_even_and_the_odd_part_of_the_formula():
    """About the centre of one unshifted line, the even part of sigma is (1 + p^2 G) times the
    plain one, and the odd part is positive above the centre for Y > 0."""
    line = {k: [0] for k in ("delta_air",)}
    line |= dict(molecule=[2], isotopologue=[1], nu=[668.0], s_ref=[1e-19], e_lower=[0.0])
    line |= dict(gamma_air=[0.07], gamma_self=[0.1], n_air=[0.7])
    y, g = 0.25, -0.03
    with_mixing = LineList.from_arrays(
        **line, mixing_temperature=[296.0], mixing_y=[[y]], mixing_g=[[g]]
    )
    offsets = np.arange(1, 257) / 256
    grid = np.concatenate([668.0 - offsets[::-1], 668.0 + offsets])
    kw = dict(wavenumber=grid, temperature=250.0, pressure=2 * 101325.0, vmr=0.0, tier="accurate")
    values = cross_section(with_mixing, **kw).values
    plain = cross_section(LineList.from_arrays(**line), **kw).values
    below, above = values[:256][::-1], values[256:]
    np.testing.assert_allclose((above + below) / 2, (1 + 4 * g) * plain[256:], rtol=1e-12)
    odd = (above - below) / 2
    assert (odd > 0).all()
    # Far from the centre, K / L -> y / x, that is gamma / offset, and L is p Y's factor.
    gamma = 2 * 0.07 * (296.0 / 250.0) ** 0.7
    np.testing.assert_allclose(odd[-1] / plain[-1], 2 * y * offsets[-1] / gamma, rtol=1e-3)


def test_derivatives_and_the_adjoint_include_mixing():
    lbl = LineByLine(mixed(), tier="accurate")
    params = [line_param("nu", line=1), line_param("gamma_air", line=2)]
    result = lbl.cross_section(
        wavenumber=GRID, derivatives=("temperature", "pressure"), line_derivatives=params, **STATE
    )
    for name, h in (("temperature", 0.05), ("pressure", 50.0)):
        shifted = [
            lbl.cross_section(wavenumber=GRID, **(STATE | {name: STATE[name] + s * h})).values
            for s in (1, -1)
        ]
        difference = (shifted[0] - shifted[1]) / (2 * h)
        scale = np.abs(result.d(name)).max()
        np.testing.assert_allclose(result.d(name), difference, rtol=0, atol=1e-6 * scale)
    g = np.cos(np.arange(GRID.size)) / result.values.max()
    gradient = lbl.vjp(g, wavenumber=GRID, **STATE)
    for name in ("temperature", "pressure"):
        expected = (g * result.d(name)).sum()
        size = np.abs(g * result.d(name)).sum()
        assert abs(getattr(gradient, name) - expected) <= 1e-12 * size
    for param, (field, line) in zip(params, (("nu", 1), ("gamma_air", 2)), strict=True):
        d = result.d(param.name)
        assert abs(gradient.field(field)[line] - (g * d).sum()) <= 1e-12 * np.abs(g * d).sum()


def aer_record(nu, s_ref, flag):
    fields = f" 21{nu:12.6f}{s_ref:10.3E}{0:10.3E}.07120.095{120.5:10.4f}0.71-.004500"
    assert len(fields) == 67
    return f"{fields:<98}{flag:>2}"


def aer_coefficients(y, g):
    pairs = "".join(f"{a:13.6E}{b:11.4E}" for a, b in zip(y, g, strict=True))
    return f" 2{pairs}-1"


def test_from_aer(tmp_path):
    path = tmp_path / "02_CO2"
    y, g = [-0.12345, 0.05, 0.01, -2.5e-3], [0.02, -0.01, 0.0, 1e-4]
    records = [
        "> made-up lines",
        aer_record(667.5, 3e-19, "-1"),
        aer_coefficients(y, g),
        aer_record(666.0, 1e-20, "0"),
        aer_record(669.0, 0.0, "0"),
    ]
    path.write_text("\n".join(records) + "\n")
    lines = LineList.from_aer(path)
    np.testing.assert_array_equal(lines.nu, [666.0, 667.5])
    np.testing.assert_array_equal(lines.gamma_air, [0.0712] * 2)
    np.testing.assert_array_equal(lines.mixing_temperature, NODES)
    np.testing.assert_array_equal(lines.mixing_y, [[0.0] * 4, y])
    np.testing.assert_array_equal(lines.mixing_g, [[0.0] * 4, g])
    assert lines.n_self is None
    path.write_text("\n".join(records[:2]))
    with pytest.raises(absrbrs.ParseError, match="second record") as info:
        LineList.from_aer(str(path))
    assert info.value.line_number == 2
    with pytest.raises(FileNotFoundError):
        LineList.from_aer(tmp_path / "missing")
