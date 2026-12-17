# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy==1.14.0", "mpmath==1.3.0"]
# ///
"""Generate absrbrs/src/faddeeva/fast/rational_coefficients.rs: the Laplace continued fraction
of depth n = 0, 1, 2 and 5 (the depths of the Fast tier's |z| bands) as rational functions of
X = x² whose coefficients are polynomials in Y = y² (docs/theory/faddeeva.md, "Rational forms").

The depth-n fraction is w = (i/√π) / (z − ½/(z − 1/(z − (3/2)/(z − ...)))), with the n
coefficients k/2 (k = n, ..., 1) of `laplace_cf` in absrbrs/src/faddeeva/cf.rs. Written as
w = (i/√π) Q(z)/P(z) with real polynomials P (degree n + 1) and Q (degree n), and multiplied
above and below by P(z̄):

    K = Re w = C y A(X)/B(X),   Im w = C x Aᵢ(X)/B(X),   B = |P(z)|²,   C = 1/√π,

    A = −Im(Q(z) P(z̄))/y,   Aᵢ = Re(Q(z) P(z̄))/x,

and, differentiating the same formula (spec §6.1),

    K_x = 2 C x y Nₓ(X)/B²,   Nₓ = A′B − AB′                (′: ∂/∂X),
    K_y = C N_y(X)/B²,        N_y = AB + 2Y (∂A/∂Y·B − A ∂B/∂Y).

Every coefficient is a dyadic rational small enough to be exact in f64; the script checks it,
and checks each form against the complex fraction and its derivative identically (`check`).
sympy (BSD-3-Clause) is used at generation time only: nothing of it is shipped. Run with
`uv run --locked tools/fast_rational.py` (the dependencies are locked in
`tools/fast_rational.py.lock`; `uv lock --script tools/fast_rational.py` updates it); the output
is committed. `--check` compares the committed file with the output instead of writing it, and
fails if they differ.
"""

from __future__ import annotations

import argparse
import difflib
import pathlib
import sys
from fractions import Fraction

import sympy

DEPTHS = (0, 1, 2, 5)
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
    """The forms equal the complex fraction identically, as rational functions of x and y:
    y A/B = Re w, x Aᵢ/B = Im w, 2 x y Nₓ/B² = Re w′ and N_y/B² = −Im w′ (w without the factor
    C = 1/√π), with w = i Q/P checked against the nested fraction and w′ its complex derivative
    (Cauchy-Riemann: K_x = Re w′, K_y = −Im w′)."""
    z = sympy.Symbol("z")
    p, q = fraction(depth)
    nested = z
    for k in range(depth, 0, -1):
        nested = z - sympy.Rational(k, 2) / nested
    assert sympy.cancel(1 / nested - q / p) == 0
    w = sympy.I * q / p
    dw = sympy.cancel(sympy.diff(w, z))
    zz = x + sympy.I * y

    def re_im(expr: sympy.Expr) -> tuple[sympy.Expr, sympy.Expr]:
        """Re and Im of a rational function of z at z = x + iy, as rational functions."""
        num, den = sympy.fraction(sympy.cancel(expr))
        assert all(c.is_real for c in sympy.Poly(den, z).all_coeffs()), den
        num, den = sympy.expand(num.subs(z, zz)), sympy.expand(den.subs(z, zz))
        den_conj = sympy.expand(den.subs(y, -y))  # x and y are real
        re, im = sympy.expand(num * den_conj).as_real_imag()
        mod2 = sympy.expand(den * den_conj)
        return re / mod2, im / mod2

    def in_xy(poly: sympy.Poly) -> sympy.Expr:
        return poly.as_expr().subs({big_x: x**2, big_y: y**2})

    a, b, nx, ny, ai = (in_xy(f[k]) for k in ("a", "b", "nx", "ny", "ai"))
    w_re, w_im = re_im(w)
    dw_re, dw_im = re_im(dw)
    assert sympy.cancel(y * a / b - w_re) == 0, "K"
    assert sympy.cancel(x * ai / b - w_im) == 0, "Im w"
    assert sympy.cancel(2 * x * y * nx / b**2 - dw_re) == 0, "K_x"
    assert sympy.cancel(ny / b**2 + dw_im) == 0, "K_y"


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
        f"// Generated by tools/fast_rational.py (sympy {sympy.__version__}): the Laplace"
        " continued fraction of",
        "// depth n as rational functions of X = x², with coefficients that are polynomials in",
        "// Y = y² (see the script and `rational.rs`). Do not edit by hand.",
        "// Regenerate with `uv run tools/fast_rational.py`; CI checks it with `--check`.",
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
        committed = OUT.read_text(encoding="utf-8")
        if committed != text:
            print(f"{OUT} differs from the generator's output", file=sys.stderr)
            sys.stderr.writelines(
                difflib.unified_diff(
                    committed.splitlines(keepends=True),
                    text.splitlines(keepends=True),
                    fromfile=f"{OUT.name} (committed)",
                    tofile=f"{OUT.name} (generated)",
                )
            )
            return 1
        print(f"{OUT}: up to date")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"{OUT}: depths {', '.join(map(str, DEPTHS))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
