# /// script
# requires-python = ">=3.12"
# dependencies = ["mpmath==1.3.0", "numpy==2.3.5", "scipy==1.16.3"]
# ///
"""The coefficients of the Fast tier's two forms of w(z), z = x + iy, x ≥ 0
(absrbrs/src/faddeeva/fast/form_coefficients.rs; docs/theory/faddeeva.md, "The core" and "The
strip"):

- the core, y ≥ 0.01: w = P(s)/Q(s), s = y − ix, with P and Q real of degree 9 and 10. P/Q is
  fitted to w on the boundary of the region y ≥ 0.01, |z| ≤ 2000 (inside it, the error of an
  analytic function is no larger), to the smallest largest error relative to K = Re w;
- the strip, 0 ≤ y ≤ 0.01: w = exp(−z²) + (y K₁ + y³ K₃ + i x (L₀ + y² L₂))/B, with polynomials
  of X = x²: the terms up to y³ of w − exp(−z²) = (2i/√π) F(z), F Dawson's integral. K₁ and L₀
  are fitted over a common B of degree 10; K₃ and L₂, which are small, over the same B.

Both fits solve the linearised least-squares problem p − w q ≈ 0 in polynomials orthogonal on
the points (Arnoldi's method), with the weights of the last q and Lawson's update of the weights
for the largest error (Nakatsukasa, Sète and Trefethen's AAA–Lawson iteration, on polynomials).

    uv run --locked tools/fast_forms.py

checks the committed coefficients: the forms, evaluated with mpmath at 30 digits, against w and
w′ at 30 digits, to the bounds below. `--fit` finds the coefficients again and writes the file.
The last digits of a fit depend on the linear algebra library, so CI runs the check and does not
compare a new fit with the committed one. The coefficients carry no licence: they are fitted to
values of w. mpmath, numpy and scipy (all BSD-3-Clause) are used here only: nothing of them is
shipped. The dependencies are locked in `tools/fast_forms.py.lock` (`uv lock --script
tools/fast_forms.py` updates it).
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

import mpmath
import numpy as np
from scipy.special import dawsn, wofz

Y_STRIP = 0.01  # the forms' common height (`Fast::Y_STRIP`)
RADIUS = 2000.0  # beyond `Fast::ONE_FORM_TO`
CORE_DEGREE = 10
STRIP_DEGREE = 10
SCALE = 4.0  # of s and X in the fits
ITERATIONS = 150
C = 1 / np.sqrt(np.pi)
OUT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "absrbrs"
    / "src"
    / "faddeeva"
    / "fast"
    / "form_coefficients.rs"
)
# The largest errors that the check accepts: of K relative to K, and of w′ relative to |w′|.
BOUNDS = {"core": (2.1e-7, 1.8e-6), "strip": (5.5e-8, 6e-7)}
COMMENTS = {
    "P": "P(s) of the core.",
    "Q": "Q(s) of the core.",
    "B": "B(X) of the strip.",
    "K_1": "The part of K of order y in the strip, times B.",
    "K_3": "The part of K of order y³, times B.",
    "L_0": "The part of Im w of order 1, over x and times B.",
    "L_2": "The part of Im w of order y², over x and times B.",
}


def basis(t: np.ndarray, weights: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Real polynomials of t orthonormal with the weights Σ gᵢ Re(āᵢ bᵢ): their values at the
    points, and their coefficients in powers of t."""

    def dot(a: np.ndarray, b: np.ndarray) -> float:
        return np.sum(weights * (a.real * b.real + a.imag * b.imag))

    v, c = np.ones_like(t), np.eye(degree + 1)[0]
    values, powers = [], []
    for k in range(degree + 1):
        for _ in range(2 if k else 0):  # twice, for orthogonality to rounding
            for q, p in zip(values, powers, strict=True):
                h = dot(q, v)
                v, c = v - h * q, c - h * p
        norm = np.sqrt(dot(v, v))
        values.append(v / norm)
        powers.append(c / norm)
        v, c = t * values[-1], np.roll(powers[-1], 1)
    return np.array(values).T, np.array(powers).T


def fit(
    t: np.ndarray, targets: list[np.ndarray], sizes: list[np.ndarray], degree: int, start
) -> tuple[list[np.ndarray], np.ndarray, float]:
    """Polynomials pₖ of degree `degree` − 1 and q of degree `degree`, q monic, in t, with the
    smallest largest |pₖ/q − targetₖ|/sizeₖ over the points; and that error. `start`: the first
    values of |q|."""
    n = len(targets)
    q, best = start, None
    lawson = np.ones((n, len(t)))
    for _ in range(ITERATIONS):
        g = lawson / (np.array(sizes) * np.abs(q)) ** 2
        g /= g.max()
        bottom, bottom_powers = basis(t, g.sum(axis=0), degree)
        tops = [basis(t, g_k, degree - 1) for g_k in g]
        rows = []
        for k, (target, g_k) in enumerate(zip(targets, g, strict=True)):
            row = [np.zeros((len(t), degree), dtype=t.dtype) for _ in range(n)]
            row[k] = tops[k][0]
            row.append(-target[:, None] * bottom)
            rows.append(np.concatenate(row, axis=1) * np.sqrt(g_k)[:, None])
        matrix = np.concatenate(rows)
        if np.iscomplexobj(matrix):
            matrix = np.concatenate([matrix.real, matrix.imag])
        c = np.linalg.svd(matrix, full_matrices=False)[2][-1]
        p_c, q_c = c[: n * degree].reshape(n, degree), c[n * degree :]
        q = bottom @ q_c
        errors = np.array(
            [
                np.abs(top[0] @ p / q - target) / size
                for top, p, target, size in zip(tops, p_c, targets, sizes, strict=True)
            ]
        )
        worst = errors.max()
        if best is None or worst < best[2]:
            q_powers = bottom_powers @ q_c
            p_powers = [top[1] @ p / q_powers[-1] for top, p in zip(tops, p_c, strict=True)]
            best = (p_powers, q_powers / q_powers[-1], worst)
        lawson *= errors / worst + 1e-3
        lawson /= lawson.max()
    return best


def unscaled(c: np.ndarray, degree: int) -> np.ndarray:
    """Σ cₖ (t/SCALE)ᵏ in powers of t, for a denominator that is monic in t/SCALE."""
    return c * SCALE ** (degree - np.arange(len(c), dtype=float))


def fit_core() -> dict[str, np.ndarray]:
    x = np.concatenate([np.linspace(0, 7, 600), np.geomspace(7, RADIUS, 500)])
    angle = np.linspace(np.arcsin(Y_STRIP / RADIUS), np.pi / 2, 60)
    z = np.concatenate([x + 1j * Y_STRIP, RADIUS * np.exp(1j * angle)])
    w, s = wofz(z), -1j * z
    start = np.abs(s + SCALE) ** CORE_DEGREE
    [p], q, error = fit(s / SCALE, [w], [w.real], CORE_DEGREE, start)
    print(f"core: {error:.2e} of K on the boundary")
    return {"P": unscaled(p, CORE_DEGREE), "Q": unscaled(q, CORE_DEGREE)}


def dawson_part(x: np.ndarray) -> list[np.ndarray]:
    """r = Im w on the real axis (2/√π times Dawson's integral) and its first three derivatives:
    from r′ = 2/√π − 2x r, and from the asymptotic series for x > 12, where that cancels."""
    r = 2 * C * dawsn(x)
    r1 = 2 * C - 2 * x * r
    r2 = -2 * r - 2 * x * r1
    r3 = -4 * r1 - 2 * x * r2
    far = np.maximum(x, 1.0)
    out = []
    for order, near in enumerate((r, r1, r2, r3)):
        total, c, n = np.zeros_like(x), C, 1
        for j in range(8):
            term = c
            for i in range(order):
                term *= -(n + i)
            total += term / far ** (n + order)
            c *= (2 * j + 1) / 2
            n += 2
        out.append(np.where(x > 12, total, near))
    return out


def fit_strip() -> dict[str, np.ndarray]:
    x = np.concatenate([np.linspace(0, 8, 1200), np.geomspace(8, RADIUS, 300)])
    big_x, over_x = x * x, 1 / np.maximum(x, 1e-30)
    k, w0 = wofz(x + 1j * Y_STRIP).real, np.abs(wofz(x + 0j))
    r, r1, r2, r3 = dawson_part(x)
    # w − exp(−z²) = i r(x + iy) = i r − y r′ − i y² r″/2 + y³ r‴/6. The even functions of x that
    # are divided by x have the limits r′(0) and r‴(0) at 0.
    k_1, k_3 = -r1, r3 / 6
    l_0 = np.where(x > 0, r * over_x, r1)
    l_2 = np.where(x > 0, -r2 / 2 * over_x, -r3 / 2)
    size_k = 1 / (Y_STRIP / k + 0.05)  # K, y at the top of the strip; and K₁ itself, for w′
    size_l = w0 / np.maximum(x, 1e-3)
    start = (big_x + SCALE) ** STRIP_DEGREE
    [n_1, m_0], b, error = fit(big_x / SCALE, [k_1, l_0], [size_k, size_l], STRIP_DEGREE, start)
    print(f"strip: {error:.2e} for the terms of order 1 and y")
    b = unscaled(b, STRIP_DEGREE)
    powers = np.arange(STRIP_DEGREE)

    def numerator(target: np.ndarray, size: np.ndarray) -> np.ndarray:
        """The least-squares numerator of `target` over B."""
        a = (big_x[:, None] / 16) ** powers / np.polyval(b[::-1], big_x)[:, None]
        a /= size[:, None]
        scale = np.abs(a).max(axis=0)
        c = np.linalg.lstsq(a / scale, target / size, rcond=1e-13)[0] / scale
        return c / 16.0**powers

    return {
        "B": b,
        "K_1": unscaled(n_1, STRIP_DEGREE),
        "K_3": numerator(k_3, k),
        "L_0": unscaled(m_0, STRIP_DEGREE),
        "L_2": numerator(l_2, size_l),
    }


def render(tables: dict[str, np.ndarray]) -> str:
    lines = [
        "// The coefficients of the Fast tier's forms (`forms.rs`), lowest power first. Found by",
        "// `tools/fast_forms.py --fit`; without `--fit`, as in CI, it checks this file against w",
        "// at 30 digits. Do not edit by hand.",
    ]
    for name, comment in COMMENTS.items():
        values = [repr(float(v)) for v in tables[name]]
        lines += [
            "",
            f"/// {comment}",
            "#[rustfmt::skip]",
            f"pub(super) const {name}: [f64; {len(values)}] = [",
            *(f"    {v}," for v in values),
            "];",
        ]
    return "\n".join(lines) + "\n"


def committed() -> dict[str, list[mpmath.mpf]]:
    text = OUT.read_text(encoding="utf-8")
    tables = {
        name: [mpmath.mpf(float(v)) for v in body.replace("\n", "").split(",") if v.strip()]
        for name, body in re.findall(r"const (\w+): \[f64; \d+\] = \[(.*?)\];", text, re.S)
    }
    assert tables.keys() == COMMENTS.keys(), tables.keys()
    return tables


def polynomial(c: list[mpmath.mpf], t) -> tuple:
    """Σ cₖ tᵏ and its derivative."""
    return mpmath.polyval(c[::-1], t, derivative=True)


def core(t: dict[str, list[mpmath.mpf]], x: mpmath.mpf, y: mpmath.mpf) -> tuple:
    """K, K_x and K_y of the core's formula."""
    s = mpmath.mpc(y, -x)
    (p, dp), (q, dq) = polynomial(t["P"], s), polynomial(t["Q"], s)
    dw = -1j * (dp * q - p * dq) / q**2
    return (p / q).real, dw.real, -dw.imag


def strip(t: dict[str, list[mpmath.mpf]], x: mpmath.mpf, y: mpmath.mpf) -> tuple:
    """K, K_x and K_y of the strip's formula."""
    b, db = polynomial(t["B"], x * x)
    (k1, dk1), (k3, dk3) = polynomial(t["K_1"], x * x), polynomial(t["K_3"], x * x)
    z = mpmath.mpc(x, y)
    g = mpmath.exp(-z * z)
    dg = -2 * z * g
    top, dtop = y * k1 + y**3 * k3, y * dk1 + y**3 * dk3
    return (
        g.real + top / b,
        dg.real + 2 * x * (dtop * b - top * db) / b**2,
        -dg.imag + (k1 + 3 * y * y * k3) / b,
    )


def exact(x: mpmath.mpf, y: mpmath.mpf) -> tuple:
    """K, K_x and K_y of w; w = exp(−z²) erfc(−iz) from Laplace's continued fraction for large
    |z|, where the product cancels."""
    z = mpmath.mpc(x, y)
    if abs(z) > 12:
        f = z
        for k in range(200, 0, -1):
            f = z - mpmath.mpf(k) / 2 / f
        w = 1j / (mpmath.sqrt(mpmath.pi) * f)
        if y < 1:  # the term that the fraction lacks next to the axis
            w += mpmath.exp(-z * z)
    else:
        w = mpmath.exp(-z * z) * mpmath.erfc(-1j * z)
    dw = -2 * z * w + 2j / mpmath.sqrt(mpmath.pi)
    return w.real, dw.real, -dw.imag


def check() -> int:
    mpmath.mp.dps = 30
    tables = committed()
    xs = [mpmath.mpf(i) / 40 for i in range(321)]
    xs += [8 * mpmath.mpf(RADIUS / 8) ** (mpmath.mpf(i) / 60) for i in range(1, 60)]
    heights = {
        "core": [mpmath.mpf(Y_STRIP) * mpmath.mpf(10) ** (mpmath.mpf(i) / 4) for i in range(21)],
        "strip": [mpmath.mpf(Y_STRIP) / 10 ** (mpmath.mpf(i) / 2) for i in range(17)] + [0],
    }
    failed = False
    for name, form in (("core", core), ("strip", strip)):
        worst = [0.0, 0.0]
        for y in map(mpmath.mpf, heights[name]):
            for x in xs:
                k, k_x, k_y = form(tables, x, y)
                e, e_x, e_y = exact(x, y)
                if e == 0 or e < 1e-300:
                    continue
                errors = abs(k - e) / e, mpmath.hypot(k_x - e_x, k_y - e_y) / mpmath.hypot(e_x, e_y)
                worst = [max(a, float(b)) for a, b in zip(worst, errors, strict=True)]
        good = all(e <= bound for e, bound in zip(worst, BOUNDS[name], strict=True))
        failed |= not good
        print(
            f"{name}: K to {worst[0]:.2e}, w′ to {worst[1]:.2e} "
            f"({'within' if good else 'ABOVE'} {BOUNDS[name][0]:.1e} and {BOUNDS[name][1]:.1e})",
            file=sys.stdout if good else sys.stderr,
        )
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fit", action="store_true", help="find the coefficients again")
    if parser.parse_args().fit:
        OUT.write_text(render(fit_core() | fit_strip()), encoding="utf-8")
        print(f"wrote {OUT}")
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
