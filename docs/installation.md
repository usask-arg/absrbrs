# Installation

absrbrs is not yet published. To build it from a clone of the repository you need a stable
Rust toolchain (1.85 or later), Python 3.11 or later, and [uv](https://docs.astral.sh/uv/):

```bash
uv sync          # builds the extension and installs absrbrs into .venv
uv run pytest    # the Python tests
```

`pip install .` also works; it builds the extension with maturin.

## Building the documentation

```bash
uv run --extra docs sphinx-build -E -W --keep-going -b html docs docs/_build/html
```

The build downloads the Python and numpy inventories for cross-references. Without network
access, set `ABSRBRS_DOCS_OFFLINE=1`: references to Python and numpy objects are then rendered
as plain text.

The examples download their HITRAN line data from [hitran.org](https://hitran.org) with HAPI
while the build runs, so the build needs network access to hitran.org, and fails without it
(`ABSRBRS_DOCS_OFFLINE` does not skip the examples). Only HITRAN isotopologue ids and the
wavenumber ranges are sent. The lines are written to a fresh temporary directory, outside
the repository and the built site, and deleted after each example. To download them once and
reuse them across local builds, set `ABSRBRS_DOCS_HITRAN_CACHE` to a directory outside the
repository:

```bash
ABSRBRS_DOCS_HITRAN_CACHE=~/.cache/absrbrs-docs-hitran \
    uv run --extra docs sphinx-build -E -W --keep-going -b html docs docs/_build/html
```

HITRAN records must never be committed or published (see `THIRD_PARTY.md`): keep the cache out
of the repository.
