"""The Van Vleck–Huber shape of the lines, and the widths of O2 and N2 in air, through the Python
API."""

import numpy as np
import pytest

import absrbrs
from absrbrs import LineByLine, LineList, cross_section

C2 = 1.438776877503933  # cm K, from the exact SI constants
STATES = ("temperature", "pressure", "vmr")
STATE = {"temperature": 262.3, "pressure": 8e4, "vmr": 0.1}
OPTIONS = {"van_vleck_huber": True, "self_in_air": True}


def lines(**extra):
    """O2, N2 and CO at 4 to 60 cm^-1."""
    return LineList.from_arrays(
        **{
            "molecule": [7, 22, 5],
            "isotopologue": [1, 1, 1],
            "nu": [4.0, 11.5, 60.0],
            "s_ref": [1e-24, 3e-24, 2e-23],
            "e_lower": [100.0, 300.0, 50.0],
            "gamma_air": [0.05, 0.047, 0.07],
            "gamma_self": [0.052, 0.048, 0.08],
            "n_air": [0.7, 0.72, 0.6],
            "delta_air": [-0.004, 0.0, 0.003],
        }
        | extra
    )


def radiation(nu, temperature):
    return nu * np.tanh(C2 * nu / (2 * temperature))


@pytest.mark.parametrize("tier", ["fast", "accurate"])
def test_the_shape_is_the_line_and_its_mirror_image_times_the_radiation_term(tier):
    """The image of one line from its values at negative wavenumbers, without the option."""
    nu, nu0, t = np.linspace(0.0, 45.0, 901), 4.0, STATE["temperature"]
    kw = dict(tier=tier, **STATE)
    line = lines().select(wavenumber=(0.0, 5.0))
    result = cross_section(line, wavenumber=nu, van_vleck_huber=True, **kw)
    mirrored = cross_section(line, wavenumber=-nu, **kw).values
    # The window of the image is that of the line at the mirrored point, but for its end.
    expected = cross_section(line, wavenumber=nu, **kw).values + mirrored
    expected *= radiation(nu, t) / radiation(nu0, t)
    rtol = 1e-12 if tier == "accurate" else 2e-6
    inside = nu != 25.0 - nu0
    np.testing.assert_allclose(result.values[inside], expected[inside], rtol=rtol, atol=0)
    assert result.values[0] == 0
    assert (mirrored > 0).sum() > 400
    # Half of the absorption near 0 is the image's.
    assert mirrored[1] == pytest.approx(
        expected[1] / 2 / (radiation(nu[1], t) / radiation(nu0, t)), rel=0.05
    )


def test_the_width_in_air_counts_the_absorber_once():
    """At the VMR that the absorber has in air, its width is gamma_air, HITRAN's at VMR 0."""
    nu = np.linspace(0.0, 90.0, 1801)
    kw = dict(wavenumber=nu, tier="accurate", temperature=262.3, pressure=8e4)
    for molecule, share in ((7, 0.21), (22, 0.79), (5, 0.0)):
        line = lines().select(molecule=molecule)
        for option in ({}, {"van_vleck_huber": True, "subtract_pedestal": True}):
            in_air = cross_section(line, vmr=share, self_in_air=True, **option, **kw).values
            trace = cross_section(line, vmr=0.0, **option, **kw).values
            np.testing.assert_allclose(in_air, trace, rtol=1e-12)
            pure, plain = (
                cross_section(line, vmr=1.0, self_in_air=on, **option, **kw).values
                for on in (True, False)
            )
            np.testing.assert_allclose(pure, plain, rtol=1e-12)
        below, hitran = (
            cross_section(line, vmr=0.0, self_in_air=on, **kw).values for on in (True, False)
        )
        assert np.array_equal(below, hitran) == (molecule == 5)


@pytest.mark.parametrize("wings", [{}, {"subtract_pedestal": True}, {"taper": True}])
def test_derivatives_match_finite_differences_and_the_adjoint(wings):
    mixed = lines(mixing_temperature=[200.0, 296.0], mixing_y=[[0.2, 0.1], [0, 0], [-0.1, -0.2]])
    lbl = LineByLine(mixed, tier="accurate", **OPTIONS, **wings)
    nu = np.linspace(0.0, 90.0, 901)
    fields = ("nu", "gamma_air", "gamma_self", "delta_air")
    params = [absrbrs.line_param(name, line=0) for name in fields]
    result = lbl.cross_section(wavenumber=nu, derivatives=STATES, line_derivatives=params, **STATE)
    for name, h in (("temperature", 0.02), ("pressure", 10.0), ("vmr", 1e-4)):
        above, below = (
            lbl.cross_section(wavenumber=nu, **(STATE | {name: STATE[name] + d})).values
            for d in (h, -h)
        )
        scale = np.abs(result.d(name)).max()
        np.testing.assert_allclose(result.d(name), (above - below) / (2 * h), atol=1e-6 * scale)
    g = np.cos(np.arange(nu.size)) / np.abs(result.values).max()
    gradient = lbl.vjp(g, wavenumber=nu, **STATE)
    pairs = [(getattr(gradient, name), result.d(name)) for name in STATES]
    pairs += [(gradient.field(f)[0], result.d(p.name)) for f, p in zip(fields, params, strict=True)]
    for adjoint, row in pairs:
        terms = g * row
        assert abs(adjoint - terms.sum()) <= 1e-12 * np.abs(terms).sum()


def test_the_options_are_off_by_default_and_checked():
    kw = dict(wavenumber=np.linspace(0.0, 90.0, 901), **STATE)
    off, default = (
        cross_section(lines(), **kw, **o).values for o in (dict.fromkeys(OPTIONS, False), {})
    )
    np.testing.assert_array_equal(off, default)
    for name in OPTIONS:
        with pytest.raises(TypeError, match=f"{name} must be a bool"):
            LineByLine(lines(), **{name: 1})
    with pytest.raises(absrbrs.InvalidInputError, match="must not be negative with van_vleck"):
        cross_section(lines(), van_vleck_huber=True, **(kw | {"wavenumber": [3.0, -1.0]}))
    with pytest.raises(absrbrs.InvalidInputError, match=r"self_in_air.*gamma_air is less than"):
        wide = lines(gamma_self=[0.052, 0.1, 0.08])
        cross_section(wide, self_in_air=True, **(kw | {"vmr": 0.0}))
