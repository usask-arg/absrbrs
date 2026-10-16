# absrbrs docs examples: spectra of real absorbers

- **Date:** 2026-10-16
- **Status:** approved design

## Scope

An "Examples" section in the documentation with executed notebooks (myst-nb, the existing
`nb_execution_mode = "force"`) that compute spectra of real absorbers from HITRAN lines:

1. **O₂ A-band** (about 12 950–13 200 cm⁻¹): σ at several levels of a standard atmosphere
   (surface to about 40 km) showing pressure broadening; a zoom on a few lines; ∂σ/∂T at one
   level; the Fast tier against the Accurate tier (relative difference); a layered vertical
   optical depth and transmittance (number density × VMR × σ) to show how cross sections become
   absorption.
2. **CO₂ at 1.6 µm and 2.0 µm** (about 6 150–6 300 and 4 800–4 900 cm⁻¹): σ for both bands at the
   surface and in the upper troposphere; ∂σ/∂p and the small ∂σ/∂VMR from self-broadening;
   `to_xarray()` and a plot from it.

Not included: H₂O, CH₄, a lab-fit demonstration, continua.

## Line data

- HITRAN records are never committed, shipped, published, or kept in CI artifacts or caches
  (`THIRD_PARTY.md`). The notebooks download them at build time with `hapi.fetch_by_ids`
  (all isotopologues of the molecule, only the band's window), which the HITRAN row permits as
  runtime use; the row is amended to name the docs examples (maintainer approval, 2026-10-16).
- A helper, `docs/examples/_hitran.py`, fetches into a scratch directory outside
  `docs/_build/html` (a fresh temporary directory per build by default) and returns a
  `LineList` via `LineList.from_hapi`. `ABSRBRS_DOCS_HITRAN_CACHE=<dir>` reuses a directory
  across local builds. No CI cache step.
- `hitran-api==1.3.0.0` (already audited and pinned for `validation/` in phase 1b) is added to
  the `docs` extra; the root lock and `validation/uv.lock` are regenerated.
- Only molecule ids and wavenumber ranges are sent to hitran.org.

## Builds and CI

- The docs build (CI docs job, Pages deploy, local) needs network access to hitran.org; if it is
  unreachable the build fails (maintainer's choice). `docs/installation.md` says so.
- Each notebook runs well within the 300 s execution timeout.
