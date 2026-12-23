"""Both Faddeeva tiers against Arb: a dense grid (with every region boundary of both tiers, and
the double on the other side of each), both sides of every |z| circle, and random points, computed
at run time (spec §6.2 metrics)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from absrbrs import special

# The largest errors allowed: of K and Im w, and of w′.
TARGETS = {"fast": (1e-6, 1e-5), "accurate": (2e-14, 2e-14)}
# The |z| at which each tier changes the depth of its continued fraction (docs/theory/faddeeva.md).
RADII = np.array([5.75, 15.0, 50.0, 1750.0, 9.5, 23.0, 80.0, 300.0])
# On the real axis, those and the ends of the near-axis regions (6 and 9.5, and 27).
X_EDGES = np.unique([*RADII, 6.0, 27.0])
# The tops of the near-axis regions: 0.01 and 1e-6 (Fast), 0.25 and 1e-22 (Accurate).
Y_EDGES = np.array([1e-22, 1e-6, 0.01, 0.25])
CIRCLE_ANGLES = np.linspace(0.0, np.pi / 2, 129)
RANDOM_POINTS = 200_000
SEED = 20261015


def points() -> NDArray[np.complex128]:
    """The dense grid, the circles and the random points, x ≥ 0 and y ≥ 0."""
    xs = np.unique(
        np.concatenate(
            [
                np.arange(385) / 32.0,
                10.0 ** (np.arange(-128, 129) / 16),
                X_EDGES,
                np.nextafter(X_EDGES, -np.inf),
            ]
        )
    )
    ys = np.unique(
        np.concatenate(
            [
                [0.0],
                10.0 ** (np.arange(-180, 37) / 6),
                Y_EDGES,
                np.nextafter(Y_EDGES, np.inf),
                np.nextafter(Y_EDGES, -np.inf),
            ]
        )
    )
    gx, gy = np.meshgrid(xs, ys)
    radii = np.concatenate([RADII * (1.0 - 1e-15), RADII * (1.0 + 1e-15)])
    cx, cy = np.outer(radii, np.cos(CIRCLE_ANGLES)), np.outer(radii, np.sin(CIRCLE_ANGLES))
    rng = np.random.default_rng(SEED)
    rx = np.where(
        rng.integers(0, 2, RANDOM_POINTS) == 0,
        rng.uniform(0, 30, RANDOM_POINTS),
        10.0 ** rng.uniform(-8, 8, RANDOM_POINTS),
    )
    ry = np.where(
        rng.integers(0, 10, RANDOM_POINTS) == 0, 0.0, 10.0 ** rng.uniform(-30, 6, RANDOM_POINTS)
    )
    x = np.concatenate([gx.ravel(), cx.ravel(), rx])
    y = np.concatenate([gy.ravel(), cy.ravel(), ry])
    z = np.empty(x.shape, dtype=np.complex128)
    z.real, z.imag = x, y
    return z


def measure(z: NDArray[np.complex128], w_ref, dw_ref, tier: str) -> dict:
    """The largest errors of ``tier`` and where they occur: of K relative to K, of Im w relative to
    |w| (which line mixing uses) and of w′ relative to |w′|, and how many points were exempt from
    the first (true K below the smallest normal double)."""
    w, dw = special.faddeeva(z, tier=tier)
    k = w_ref.real
    tiny = np.finfo(np.float64).tiny
    with np.errstate(all="ignore"):
        ve = np.where(k < tiny, np.where(np.isfinite(w.real), 0.0, np.inf), np.abs(w.real - k) / k)
        de = np.maximum(np.abs(dw.real - dw_ref.real), np.abs(dw.imag - dw_ref.imag)) / np.abs(
            dw_ref
        )
        ie = np.abs(w.imag - w_ref.imag) / np.abs(w_ref)
    ve, ie, de = (np.where(np.isnan(e), np.inf, e) for e in (ve, ie, de))
    iv, ii, idv = (int(np.argmax(e)) for e in (ve, ie, de))
    return {
        "tier": tier,
        "points": int(z.size),
        "exempt": int(np.count_nonzero(k < tiny)),
        "max_value_error": float(ve[iv]),
        "at_value": [float(z[iv].real), float(z[iv].imag)],
        "max_imaginary_error": float(ie[ii]),
        "at_imaginary": [float(z[ii].real), float(z[ii].imag)],
        "max_derivative_error": float(de[idv]),
        "at_derivative": [float(z[idv].real), float(z[idv].imag)],
        "value_target": TARGETS[tier][0],
        "derivative_target": TARGETS[tier][1],
    }
