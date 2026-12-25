"""absrbrs: molecular absorption cross sections with first-class linearization."""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

# First: on a CPU that the extension is not built for, importing the extension ends the process.
import absrbrs._cpu as _cpu  # noqa: F401
from absrbrs import _absrbrs, line_derivatives, partition, special
from absrbrs.continuum import (
    CarbonDioxideContinuum,
    CollisionInducedAbsorption,
    WaterContinuum,
)
from absrbrs.engine import (
    MAX_CROSS_SECTION_VALUES,
    MAX_LINE_PARAMETER_ENTRIES,
    MAX_THREADS,
    CrossSection,
    LineByLine,
    cross_section,
)
from absrbrs.errors import (
    AbsrbrsError,
    InvalidInputError,
    MissingPartitionFunctionError,
    OutsideTableError,
    ParseError,
)
from absrbrs.line_derivatives import (
    LineGradient,
    LineJacobian,
    LineParam,
    line_combination,
    line_offset,
    line_param,
    line_scale,
)
from absrbrs.lines import LineList
from absrbrs.tabulated import CrossSectionTable, StateGradient

__all__ = [
    "MAX_CROSS_SECTION_VALUES",
    "MAX_LINE_PARAMETER_ENTRIES",
    "MAX_THREADS",
    "AbsrbrsError",
    "CarbonDioxideContinuum",
    "CollisionInducedAbsorption",
    "CrossSection",
    "CrossSectionTable",
    "InvalidInputError",
    "LineByLine",
    "LineGradient",
    "LineJacobian",
    "LineList",
    "LineParam",
    "MissingPartitionFunctionError",
    "OutsideTableError",
    "ParseError",
    "StateGradient",
    "WaterContinuum",
    "__version__",
    "cross_section",
    "line_combination",
    "line_derivatives",
    "line_offset",
    "line_param",
    "line_scale",
    "partition",
    "special",
]

# The distribution's version, in PEP 440 form: maturin derives it from the Cargo workspace
# version, which the extension reports as `absrbrs._absrbrs.__version__` in SemVer form (a
# pre-release 0.1.0-alpha.1 there is 0.1.0a1 here). Without distribution metadata (the package
# imported from a source tree with a built extension), the extension's version is used.
try:
    __version__: str = _version("absrbrs")
except _PackageNotFoundError:
    __version__ = _absrbrs.__version__
