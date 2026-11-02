# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy==1.14.0", "mpmath==1.3.0"]
# ///
"""Generate absrbrs/src/faddeeva/fast/rational_coefficients.rs: the Laplace continued fraction
of depth n = 0, ..., 5 as rational functions of X = x² whose coefficients are polynomials in
Y = y² (docs/theory/faddeeva.md, "Rational forms").

The depth-n fraction is w = (i/√π) / (z − ½/(z − 1/(z − (3/2)/(z − ...)))), with the n
coefficients k/2 (k = n, ..., 1) of `laplace_cf` in absrbrs/src/faddeeva/cf.rs. Written as
w = (i/√π) Q(z)/P(z) with real polynomials P (degree n + 1) and Q (degree n), and multiplied
above and below by P(z̄):

    K = Re w = C y A(X)/B(X),   Im w = C x Aᵢ(X)/B(X),   B = |P(z)|²,   C = 1/√π,

    A = −Im(Q(z) P(z̄))/y,   Aᵢ = Re(Q(z) P(z̄))/x,

and, differentiating the same formula (spec §6.1),

    K_x = 2 C x y Nₓ(X)/B²,   Nₓ = A′B − AB′                (′: ∂/∂X),
    K_y = C N_y(X)/B²,        N_y = AB + 2Y (∂A/∂Y·B − A ∂B/∂Y).

Every coefficient is a dyadic rational small enough to be exact in f64; the script checks it.
sympy (BSD-3-Clause) is used at generation time only: nothing of it is shipped. Run with
`uv run tools/fast_rational.py`; the output is committed. `--check` compares the committed
file with the output instead of writing it, and fails if they differ.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from fractions import Fraction

import sympy

DEPTHS = range(6)
OUT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "absrbrs"
    / "src"
    / "faddeeva"
    / "fast"
    / "rational_coefficients.rs"
)

x, y, big_x, big_y = sympy.symbols("x y X Y", real=True)


def fraction(depth: int) -> tuple[sympy.Expr, sympy.Expr]:
    """P and Q of the depth-`depth` fraction: 1/(z − a_1/(z − ... a_n/z)) = Q/P."""
    z = sympy.Symbol("z")
    p, q = z, sympy.Integer(1)  # the innermost level, f = z
    for k in range(depth, 0, -1):
        a = sympy.Rational(k, 2)
        # f = z − a/(p/q) = (z p − a q)/p
        p, q = sympy.expand(z * p - a * q), p
    return p, q


def in_x_and_y(expr: sympy.Expr) -> sympy.Poly:
    """A polynomial in x and y, even in both, as a polynomial in X = x² and Y = y²."""
    poly = sympy.Poly(sympy.expand(expr), x, y)
    terms = {}
    for (i, j), c in poly.terms():
        assert i % 2 == 0 and j % 2 == 0, (i, j)
        terms[(i // 2, j // 2)] = c
    return sympy.Poly.from_dict(terms, big_x, big_y)


def forms(depth: int) -> dict[str, sympy.Poly]:
    """A, B, Nₓ, N_y and Aᵢ of one depth, as polynomials in X and Y."""
    z = sympy.Symbol("z")
    p, q = fraction(depth)
    zz, zc = x + sympy.I * y, x - sympy.I * y
    p_z, p_conj, q_z = p.subs(z, zz), p.subs(z, zc), q.subs(z, zz)
    numerator = sympy.expand(q_z * p_conj)
    re, im = numerator.as_real_imag()
    b = in_x_and_y(p_z * p_conj)
    a = in_x_and_y(sympy.cancel(-im / y))
    ai = in_x_and_y(sympy.cancel(re / x))
    a_e, b_e = a.as_expr(), b.as_expr()
    nx = sympy.Poly(
        sympy.expand(sympy.diff(a_e, big_x) * b_e - a_e * sympy.diff(b_e, big_x)), big_x, big_y
    )
    ny = sympy.Poly(
        sympy.expand(
            a_e * b_e + 2 * big_y * (sympy.diff(a_e, big_y) * b_e - a_e * sympy.diff(b_e, big_y))
        ),
        big_x,
        big_y,
    )
    assert b.degree(big_x) == depth + 1 and b.coeff_monomial(big_x ** (depth + 1)) == 1
    return {"a": a, "b": b, "nx": nx, "ny": ny, "ai": ai}


def check(depth: int, f: dict[str, sympy.Poly]) -> None:
    """The forms reproduce the complex fraction at a few exact rational points."""
    z = sympy.Symbol("z")
    p, q = fraction(depth)
    w = sympy.I * q / p  # without the factor C = 1/√π
    dw = sympy.diff(w, z)
    for xv, yv in [(sympy.Rational(7), sympy.Rational(3, 2)), (sympy.Rational(-13, 4), 5)]:
        zv = xv + sympy.I * yv
        sub = {big_x: xv**2, big_y: yv**2}
        bv = f["b"].as_expr().subs(sub)
        k = yv * f["a"].as_expr().subs(sub) / bv
        im = xv * f["ai"].as_expr().subs(sub) / bv
        k_x = 2 * xv * yv * f["nx"].as_expr().subs(sub) / bv**2
        k_y = f["ny"].as_expr().subs(sub) / bv**2
        wv, dwv = sympy.nsimplify(w.subs(z, zv)), sympy.nsimplify(dw.subs(z, zv))
        assert sympy.simplify(k - sympy.re(wv)) == 0
        assert sympy.simplify(im - sympy.im(wv)) == 0
        assert sympy.simplify(k_x - sympy.re(dwv)) == 0
        assert sympy.simplify(k_y + sympy.im(dwv)) == 0


def rust_float(c: sympy.Rational) -> str:
    """The exact f64 literal of the dyadic rational c."""
    value = Fraction(int(c.p), int(c.q))
    assert value.denominator & (value.denominator - 1) == 0, value  # a power of two
    assert abs(value.numerator) < 2**53, value
    f = float(value)
    assert Fraction(f) == value
    text = repr(f)
    assert "e" not in text, text
    return text


def coefficient_lists(poly: sympy.Poly) -> list[list[str]]:
    """The coefficients in X, lowest power first, each as its coefficients in Y, lowest first."""
    out = []
    for i in range(poly.degree(big_x) + 1):
        in_y = sympy.Poly(poly.as_expr().coeff(big_x, i), big_y)
        coefficients = list(reversed(in_y.all_coeffs())) if not in_y.is_zero else [0]
        out.append([rust_float(sympy.Rational(c)) for c in coefficients])
    return out


def render() -> str:
    lines = [
        "// Generated by tools/fast_rational.py (sympy 1.14.0): the Laplace continued fraction of",
        "// depth n as rational functions of X = x², with coefficients that are polynomials in",
        "// Y = y² (see the script and `rational.rs`). Do not edit by hand.",
        "",
        "use super::rational::Table;",
    ]
    names = {"a": "A", "b": "B", "nx": "Nₓ", "ny": "N_y", "ai": "Aᵢ"}
    for depth in DEPTHS:
        f = forms(depth)
        check(depth, f)
        sizes = [f[k].degree(big_x) + 1 for k in ("a", "b", "nx", "ny")]
        lines += [
            "",
            f"/// Depth {depth}: the coefficients of A, B, Nₓ, N_y and Aᵢ in X, lowest power "
            "first,",
            "/// each by its coefficients in Y, lowest power first.",
            "#[rustfmt::skip]",
            f"pub(crate) const DEPTH_{depth}: Table<{', '.join(map(str, sizes))}> = Table {{",
        ]
        for key in ("a", "b", "nx", "ny", "ai"):
            lists = coefficient_lists(f[key])
            body = ", ".join("&[" + ", ".join(c) + "]" for c in lists)
            lines.append(f"    // {names[key]}")
            lines.append(f"    {key}: [{body}],")
        lines.append("};")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    args = parser.parse_args()
    text = render()
    if args.check:
        if OUT.read_text(encoding="utf-8") != text:
            print(f"{OUT} differs from the generator's output", file=sys.stderr)
            return 1
        print(f"{OUT}: up to date")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"{OUT}: depths 0 to {DEPTHS[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
