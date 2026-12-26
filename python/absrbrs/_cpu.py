"""Refuses to load a build for x86-64-v3 on an x86-64 CPU without AVX2 and FMA.

The x86-64 wheels are compiled for x86-64-v3 only. On an older CPU the first such instruction would
end the process ("Illegal instruction"), so `check` runs before the extension is imported. Builds
from source target the baseline and run anywhere: they look for AVX2 and FMA at run time, and are a
few percent slower.
"""

import os
from collections.abc import Mapping
from importlib.util import find_spec
from pathlib import Path

from numpy._core import _multiarray_umath

# The attribute that `absrbrs-py/src/lib.rs` sets in such a build, and in no other. The extension
# cannot be asked for it on the CPUs that matter here, so its file is searched for the name.
_MARKER = b"_requires_x86_64_v3"


def check(features: Mapping[str, bool] | None = None, extension: Path | None = None) -> None:
    """Raise ImportError if the extension needs AVX2 and FMA and the CPU lacks them.

    `features` defaults to numpy's report of this CPU, and `extension` to the installed one.
    """
    if features is None:
        if "NPY_DISABLE_CPU_FEATURES" in os.environ:
            return  # numpy's report may then leave out what the CPU has
        features = getattr(_multiarray_umath, "__cpu_features__", {})
    # Every x86-64 CPU has SSE2; other architectures report it as absent.
    if not features.get("SSE2") or (features.get("AVX2") and features.get("FMA3")):
        return
    if extension is None:
        spec = find_spec("absrbrs._absrbrs")
        if spec is None or spec.origin is None:
            return  # the import that follows reports it
        extension = Path(spec.origin)
    if _MARKER in extension.read_bytes():
        raise ImportError(
            "this build of absrbrs is compiled for x86-64-v3 CPUs (with AVX2 and FMA, from about "
            "2013 on), and this CPU lacks them. Build absrbrs from source instead, which needs a "
            "Rust toolchain: pip install --no-binary absrbrs absrbrs"
        )


check()
