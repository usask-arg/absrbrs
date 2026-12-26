# Stubs for the extension module absrbrs._absrbrs (a stub package, for its _testing submodule).
import os
from typing import Final, TypedDict, final

import numpy as np
from numpy.typing import NDArray

from . import _testing as _testing

__all__ = [
    "MAX_CROSS_SECTION_VALUES",
    "MAX_LINE_PARAMETER_ENTRIES",
    "MAX_THREADS",
    "CarbonDioxideContinuum",
    "CollisionInducedAbsorption",
    "CrossSectionTable",
    "LineByLine",
    "LineList",
    "WaterContinuum",
    "__version__",
    "faddeeva_w",
    "isotopologue_info",
    "molecule_id",
    "tips2021",
    "voigt_kernel",
]

__version__: Final[str]
MAX_CROSS_SECTION_VALUES: Final[int]
MAX_LINE_PARAMETER_ENTRIES: Final[int]
MAX_THREADS: Final[int]

def faddeeva_w(
    z: NDArray[np.complex128], tier: str
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]: ...
def voigt_kernel(
    x: NDArray[np.float64], y: NDArray[np.float64], tier: str
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...

@final
class LineList:
    @staticmethod
    def from_hitran(path: str | os.PathLike[str]) -> LineList: ...
    @staticmethod
    def from_hapi(directory: str | os.PathLike[str], table: str) -> LineList: ...
    @staticmethod
    def from_aer(path: str | os.PathLike[str]) -> LineList: ...
    @staticmethod
    def from_columns(
        molecule: NDArray[np.uint16],
        isotopologue: NDArray[np.uint16],
        nu: NDArray[np.float64],
        s_ref: NDArray[np.float64],
        e_lower: NDArray[np.float64],
        gamma_air: NDArray[np.float64],
        gamma_self: NDArray[np.float64],
        n_air: NDArray[np.float64],
        delta_air: NDArray[np.float64],
        n_self: NDArray[np.float64] | None,
        delta_self: NDArray[np.float64] | None,
        deltap_air: NDArray[np.float64] | None,
        mixing: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None,
    ) -> LineList: ...
    def __len__(self) -> int: ...
    def column(self, name: str) -> NDArray[np.float64] | None: ...
    def has_mixing(self) -> bool: ...
    def mixing(self, name: str) -> NDArray[np.float64] | None: ...
    def molecule(self) -> NDArray[np.uint16]: ...
    def isotopologue(self) -> NDArray[np.uint16]: ...
    def select(
        self,
        molecule: int | None,
        isotopologues: NDArray[np.uint16] | None,
        wavenumber: tuple[float, float] | None,
    ) -> LineList: ...
    def with_column(self, name: str, values: NDArray[np.float64]) -> LineList: ...

class _IsotopologueInfo(TypedDict):
    formula: str
    molecule_name: str
    abundance: float
    mass: float
    global_id: int

def molecule_id(name: str) -> int: ...
def isotopologue_info(molecule: int, isotopologue: int) -> _IsotopologueInfo: ...
def tips2021(
    molecule: int, isotopologue: int, temperature: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

@final
class LineByLine:
    def __new__(
        cls,
        lines: LineList,
        tier: str,
        cutoff: float,
        cull_below: float | None,
        line_mixing: bool,
        subtract_pedestal: bool,
        taper: bool,
        van_vleck_huber: bool,
        self_in_air: bool,
        interpolate_wings: bool,
        partition: list[tuple[int, int, NDArray[np.float64], NDArray[np.float64]]],
    ) -> LineByLine: ...
    def __len__(self) -> int: ...
    def list_len(self) -> int: ...
    def cross_section(
        self,
        wavenumber: NDArray[np.float64],
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
        derivatives: list[str],
        line_derivatives: list[tuple[str, list[str], NDArray[np.uint64], NDArray[np.float64]]],
        num_threads: int,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.uint64],
        NDArray[np.uint64],
    ]: ...
    def vjp(
        self,
        grad: NDArray[np.float64],
        wavenumber: NDArray[np.float64],
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
        num_threads: int,
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]: ...

@final
class CarbonDioxideContinuum:
    @staticmethod
    def from_columns(
        wavenumber: NDArray[np.float64],
        coefficient: NDArray[np.float64],
        exponent: NDArray[np.float64],
        reference_temperature: float,
        reference_pressure: float,
    ) -> CarbonDioxideContinuum: ...
    def reference(self) -> tuple[float, float]: ...
    def column(self, name: str) -> NDArray[np.float64]: ...
    def cross_section(
        self,
        wavenumber: NDArray[np.float64],
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
        derivatives: list[str],
        num_threads: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

@final
class CollisionInducedAbsorption:
    @staticmethod
    def from_hitran(path: str | os.PathLike[str]) -> CollisionInducedAbsorption: ...
    @staticmethod
    def from_bands(
        bands: list[list[tuple[float, NDArray[np.float64], NDArray[np.float64]]]],
        pair: str,
    ) -> CollisionInducedAbsorption: ...
    def pair(self) -> str: ...
    def bands(self) -> list[list[tuple[float, NDArray[np.float64], NDArray[np.float64]]]]: ...
    def cross_section(
        self,
        wavenumber: NDArray[np.float64],
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
        derivatives: list[str],
        num_threads: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

@final
class CrossSectionTable:
    @staticmethod
    def from_hitran(
        paths: list[str | os.PathLike[str]], broadeners: list[str], references: list[int]
    ) -> CrossSectionTable: ...
    @staticmethod
    def from_lblrtm(path: str | os.PathLike[str], molecule: str) -> CrossSectionTable: ...
    @staticmethod
    def from_bands(
        bands: list[list[tuple[float, float, NDArray[np.float64], NDArray[np.float64]]]],
    ) -> CrossSectionTable: ...
    def with_broadening(self, gamma_air: float, n_air: float) -> CrossSectionTable: ...
    def broadening(self) -> tuple[float, float]: ...
    def molecule(self) -> str: ...
    def bands(
        self,
    ) -> list[list[tuple[float, float, NDArray[np.float64], NDArray[np.float64]]]]: ...
    def cross_section(
        self,
        wavenumber: NDArray[np.float64],
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
        derivatives: list[str],
        num_threads: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def vjp(
        self,
        grad: NDArray[np.float64],
        wavenumber: NDArray[np.float64],
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
        num_threads: int,
    ) -> NDArray[np.float64]: ...

@final
class WaterContinuum:
    @staticmethod
    def from_mt_ckd(path: str | os.PathLike[str], foreign: str) -> WaterContinuum: ...
    @staticmethod
    def from_columns(
        wavenumber: NDArray[np.float64],
        self_coefficient: NDArray[np.float64],
        self_exponent: NDArray[np.float64],
        foreign_coefficient: NDArray[np.float64],
        reference_temperature: float,
        reference_pressure: float,
    ) -> WaterContinuum: ...
    def title(self) -> str: ...
    def reference(self) -> tuple[float, float]: ...
    def column(self, name: str) -> NDArray[np.float64]: ...
    def cross_section(
        self,
        wavenumber: NDArray[np.float64],
        temperature: NDArray[np.float64],
        pressure: NDArray[np.float64],
        vmr: NDArray[np.float64],
        derivatives: list[str],
        num_threads: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
