import importlib
import importlib.metadata
import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest
from packaging.version import Version

import absrbrs
from absrbrs import _absrbrs, _cpu

ROOT = Path(__file__).parents[1]


def test_version_matches_distribution_metadata():
    assert absrbrs.__version__ == version("absrbrs")


def test_version_matches_cargo_workspace():
    # The single version source: [workspace.package] version in the root Cargo.toml. It is
    # SemVer; maturin writes it in normalised PEP 440 form (0.1.0-alpha.1 becomes 0.1.0a1).
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text("utf-8"))
    assert absrbrs.__version__ == str(Version(cargo["workspace"]["package"]["version"]))


def test_extension_is_built_from_the_installed_version():
    assert Version(_absrbrs.__version__) == Version(absrbrs.__version__)


def test_version_falls_back_to_the_extension_without_metadata(monkeypatch):
    def not_installed(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", not_installed)
    try:
        assert importlib.reload(absrbrs).__version__ == _absrbrs.__version__
    finally:
        monkeypatch.undo()
        importlib.reload(absrbrs)
    assert absrbrs.__version__ == version("absrbrs")


def test_crate_license_is_the_repository_license():
    # absrbrs/LICENSE is a copy, so that the published crate ships the license text.
    assert (ROOT / "absrbrs" / "LICENSE").read_text("utf-8") == (ROOT / "LICENSE").read_text(
        "utf-8"
    )


def test_public_names():
    for name in absrbrs.__all__:
        assert hasattr(absrbrs, name)


def test_test_hooks_live_outside_the_extension_namespace():
    assert set(_absrbrs.__all__) == {
        "CarbonDioxideContinuum",
        "CollisionInducedAbsorption",
        "CrossSectionTable",
        "LineByLine",
        "LineList",
        "MAX_CROSS_SECTION_VALUES",
        "MAX_LINE_PARAMETER_ENTRIES",
        "MAX_THREADS",
        "WaterContinuum",
        "__version__",
        "faddeeva_w",
        "isotopologue_info",
        "molecule_id",
        "tips2021",
        "voigt_kernel",
    }
    testing = importlib.import_module("absrbrs._absrbrs._testing")
    assert testing is _absrbrs._testing
    assert set(testing.__all__) == {"raise_core_error"}


OLD_X86_64 = {"SSE2": True, "AVX2": False, "FMA3": False}


def test_the_v3_marker_is_in_the_extension_file_exactly_when_it_is_built_for_v3():
    # What `_cpu.check` relies on: the file is searched because an old CPU cannot import it.
    built_for_v3 = getattr(_absrbrs, "_requires_x86_64_v3", False)
    assert (_cpu._MARKER in Path(_absrbrs.__file__).read_bytes()) == built_for_v3


def test_an_old_cpu_refuses_an_extension_built_for_v3_only(tmp_path):
    v3, baseline = tmp_path / "v3.so", tmp_path / "baseline.so"
    v3.write_bytes(b"\x7fELF" + _cpu._MARKER + b"\0")
    baseline.write_bytes(b"\x7fELF")
    with pytest.raises(ImportError, match=r"x86-64-v3.*--no-binary absrbrs"):
        _cpu.check(OLD_X86_64, v3)
    _cpu.check(OLD_X86_64, baseline)


@pytest.mark.parametrize(
    "features",
    [
        {"SSE2": True, "AVX2": True, "FMA3": True},
        {"SSE2": False, "AVX2": False, "FMA3": False, "NEON": True},  # aarch64
        {},  # a numpy that reports nothing
    ],
)
def test_other_cpus_do_not_read_the_extension(features, tmp_path):
    _cpu.check(features, tmp_path / "missing.so")


def test_features_disabled_in_numpy_are_not_taken_as_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("NPY_DISABLE_CPU_FEATURES", "AVX2 FMA3")
    monkeypatch.setattr(_cpu._multiarray_umath, "__cpu_features__", OLD_X86_64)
    _cpu.check(extension=tmp_path / "missing.so")
