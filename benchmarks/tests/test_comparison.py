"""The whole comparison on synthetic lines, and its parts."""

from __future__ import annotations

import numpy as np
import pytest

import absrbrs as ab
from absrbrs_comparison import __main__ as cli
from absrbrs_comparison import aer, compare, direct, hitran, report
from absrbrs_comparison.codes import partition

from .conftest import BANDS

MIXING = {
    "mixing_temperature": np.array([200.0, 250.0, 296.0, 340.0]),
    "mixing_y": np.array([[0.4, 0.3, 0.25, 0.2], [-0.3, -0.35, -0.3, -0.2]]),
    "mixing_g": np.array([[-0.03, -0.02, 0.0, 0.01], [0.05, 0.04, 0.02, 0.02]]),
}


def example_lines(**mixing) -> direct.Lines:
    return direct.Lines(
        molecule=np.array([7, 7]),
        isotopologue=np.array([1, 2]),
        mass=np.array([31.98983, 33.994076]),
        nu=np.array([13_000.2, 13_000.9]),
        s_ref=np.array([5e-24, 2e-24]),
        e_lower=np.array([130.0, 900.0]),
        gamma_air=np.array([0.05, 0.03]),
        gamma_self=np.array([0.055, 0.02]),
        n_air=np.array([0.7, 0.6]),
        delta_air=np.array([-0.008, 0.004]),
        **mixing,
    )


@pytest.mark.parametrize("model", [direct.ABSRBRS, direct.HAPI], ids=lambda m: m.name)
@pytest.mark.parametrize("pressure", [90_000.0, 50.0])
@pytest.mark.parametrize("mixing", [{}, MIXING], ids=["unmixed", "mixed"])
def test_direct_derivatives_match_central_differences(model, pressure, mixing):
    grid = np.linspace(12_999.5, 13_001.5, 200) + 1e-7
    state = np.array([260.0, pressure, 0.2])

    def sigma(condition):
        return direct.cross_section(
            example_lines(**mixing), grid, *condition, model=model, partition=partition, cutoff=25.0
        )

    _, jacobian = sigma(state)
    # absrbrs's d ln Q/dT is the derivative of the interpolated Q: exact to the step's error.
    for k, name in enumerate(("temperature", "pressure", "vmr")):
        step = np.zeros(3)
        step[k] = (1e-3, 1e-3 * pressure, 1e-3)[k]
        difference = (sigma(state + step)[0] - sigma(state - step)[0]) / (2.0 * step[k])
        error = np.max(np.abs(jacobian[name] - difference))
        assert error <= 1e-5 * np.max(np.abs(difference)), name


def test_direct_faddeeva_derivative_agrees_with_absrbrs():
    # Both sides of |z| = 12, below which 2i/√π - 2 z w loses up to |z|² of SciPy's precision.
    for y in (1e-6, 1e-2, 1.0, 9.0):
        x = np.linspace(0.0, 40.0, 4001)
        _, dw = direct.faddeeva(x, y)
        _, expected = ab.special.faddeeva(x + 1j * y, tier="accurate")
        np.testing.assert_allclose(dw, expected, rtol=1e-11)


def test_the_codes_agree_within_the_bounds(tables):
    results = [compare.measure(tables, band, 2001) for band in BANDS]
    assert compare.failures(results) == []
    # The two documented exceptions are there: HAPI's missing self shift, and the self
    # broadening that sasktran2's VMR weighting function leaves out.
    for result in results:
        metrics = result["metrics"]
        assert max(metrics["hapi_relative"]) > 10.0 * max(metrics["hapi_matched_relative"][:3])
        assert max(metrics["vmr_term_relative"]) > 1e-3
    page = report.summary(results, {"absrbrs": ab.__version__}, [])
    assert page.count("| O₂ 13000–13010 |") == 12  # 1 + 5 + 5 + 1 rows


def test_the_codes_agree_with_line_mixing(aer_release, capsys):
    assert cli.main(["--aer", str(aer_release), "--points", "1001"]) == 0
    page = capsys.readouterr().out
    for band in aer.BANDS:
        assert page.count(f"| {band.title} |") == len(aer.TEMPERATURE)
    result = aer.measure(aer_release, aer.BANDS[1], 1001)
    assert result["mixed_lines"] == 26
    assert result["metrics"]["mixing_of_peak"][0] > 0.05


def test_failures_name_the_metric_and_reject_nan():
    metrics = {name: [0.0] * 5 for name in compare.BOUNDS}
    metrics["sasktran2_of_peak"][2] = 1.0
    metrics["fast_relative"][0] = float("nan")
    failed = compare.failures([{"band": "X", "metrics": metrics}])
    assert len(failed) == 2
    assert "fast_relative" in failed[0]
    assert "p = 5000 Pa: sasktran2_of_peak" in failed[1]


def test_tables_are_a_copy_of_the_lines_near_the_band_and_are_removed(tables):
    before = {path.name: path.read_bytes() for path in tables.iterdir()}
    with hitran.tables(BANDS, tables) as directory:
        for band in BANDS:
            nu = ab.LineList.from_hapi(directory, band.molecule).nu
            everything = ab.LineList.from_hapi(tables, band.molecule).nu
            near = (everything >= band.low - 26.0) & (everything <= band.high + 26.0)
            assert 0 < near.sum() < len(everything)
            np.testing.assert_array_equal(nu, everything[near])
    assert not directory.exists()
    assert {path.name: path.read_bytes() for path in tables.iterdir()} == before
