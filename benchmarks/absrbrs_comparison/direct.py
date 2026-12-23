"""An independent line-by-line sum with interchangeable constants and rules.

The codes compared here differ in their line shapes, and also in a few physical constants and
conventions. This module sums the lines with SciPy's Faddeeva function (relative error about
1e-13) under the constants and conventions of one code at a time (a :class:`Model`), so the two
kinds of difference can be told apart: a code against the sum with its own model shows the
error of its line shape, and the sums of two models show the effect of their constants.

Nothing here is shared with absrbrs, HAPI or sasktran2 except the partition function, which is
an argument.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.special import wofz

ATM = 101_325.0  # Pa
T_REF = 296.0  # K
SQRT_PI = np.sqrt(np.pi)

Partition = Callable[[int, int, float], tuple[float, float]]
"""``(molecule, isotopologue, T) -> (Q, d ln Q/dT)``."""


@dataclass(frozen=True)
class Model:
    """The constants and conventions of one code.

    Attributes
    ----------
    c2 : float
        The second radiation constant h c/k_B, cm K.
    k_over_u : float
        The ratio of the Boltzmann constant to the atomic mass constant, J K^-1 kg^-1.
    self_shift : bool
        Whether the pressure shift of a line without a self shift is δ_air p (True) or
        δ_air (p - p_self) (False).
    closed_right : bool
        The grid points a line of centre ν₀ contributes to: ν₀ - W < ν <= ν₀ + W (True) or
        ν₀ - W <= ν < ν₀ + W (False).
    """

    name: str
    c2: float
    k_over_u: float
    self_shift: bool
    closed_right: bool = False


# The SI's exact h, c, k_B and N_A, as in absrbrs (`state/mod.rs`): masses are molar masses, so
# the atomic mass constant is 1 g/mol / N_A.
ABSRBRS = Model(
    "absrbrs",
    c2=100.0 * 6.626_070_15e-34 * 299_792_458.0 / 1.380_649e-23,
    k_over_u=6.022_140_76e23 * 1.380_649e-23 * 1e3,
    self_shift=True,
)
# `EnvironmentDependency_Intensity` and `calculate_parameter_GammaD` of HAPI 1.3.0.0. A HITRAN
# table without δ_self gives no self shift; `bisect` gives the window its closed right end.
HAPI = Model(
    "HAPI",
    c2=1.438_802_849_664_225_7,
    k_over_u=1.380_648_813e-23 / 1.660_538_73e-27,
    self_shift=False,
    closed_right=True,
)
# `optical/line/db.rs` of sasktran2 2026.11.0.
SASKTRAN2 = Model(
    "sasktran2",
    c2=1.438_776_9,
    k_over_u=6.022_141_79e23 * 1.380_648_52e-23 * 1e3,
    self_shift=True,
)


@dataclass(frozen=True)
class Lines:
    """The line parameters, one array element per line, in HITRAN's units."""

    molecule: np.ndarray
    isotopologue: np.ndarray
    mass: np.ndarray
    nu: np.ndarray
    s_ref: np.ndarray
    e_lower: np.ndarray
    gamma_air: np.ndarray
    gamma_self: np.ndarray
    n_air: np.ndarray
    delta_air: np.ndarray

    def __len__(self) -> int:
        return len(self.nu)


def faddeeva(x: np.ndarray, y: float) -> tuple[np.ndarray, np.ndarray]:
    """w(z) and w'(z) at z = x + iy.

    w' = 2i/√π - 2 z w loses about |z|² of its precision for large |z|, where the asymptotic
    series of w' is used instead (Abramowitz and Stegun 7.1.23, differentiated).
    """
    z = x + 1j * y
    w = wofz(z)
    dw = 2j / SQRT_PI - 2.0 * z * w
    far = np.abs(z) > 12.0
    inv2 = 1.0 / z[far] ** 2
    # w ~ (i/√π) Σ_k (2k-1)!!/(2^k z^(2k+1)), so w' ~ -(i/√π) Σ_k (2k+1)!!/(2^k z^(2k+2)).
    total = np.zeros_like(inv2)
    for k in range(16, -1, -1):
        coefficient = np.prod(np.arange(1.0, 2 * k + 2, 2.0)) / 2.0**k
        total = total * inv2 + coefficient
    dw[far] = -1j / SQRT_PI * inv2 * total
    return w, dw


def cross_section(
    lines: Lines,
    grid: np.ndarray,
    temperature: float,
    pressure: float,
    vmr: float,
    *,
    model: Model,
    partition: Partition,
    cutoff: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """σ (m^2/molecule) on ``grid`` for one condition, and ∂σ/∂T, ∂σ/∂p and ∂σ/∂VMR."""
    t, p = temperature, pressure / ATM
    q_ratio, dlnq = {}, {}
    for key in {(int(m), int(i)) for m, i in zip(lines.molecule, lines.isotopologue, strict=True)}:
        q_ref, _ = partition(*key, T_REF)
        q, dlnq[key] = partition(*key, t)
        q_ratio[key] = q_ref / q
    keys = [(int(m), int(i)) for m, i in zip(lines.molecule, lines.isotopologue, strict=True)]
    qr = np.array([q_ratio[k] for k in keys])
    dq = np.array([dlnq[k] for k in keys])

    c2, nu, e = model.c2, lines.nu, lines.e_lower
    sigma_d = nu * np.sqrt(2.0 * model.k_over_u * t / lines.mass) / 299_792_458.0
    x = c2 * nu / t
    # The stimulated-emission factor by expm1, and the two exponentials as one.
    strength = (
        1e-4
        * lines.s_ref
        * qr
        * np.exp(-c2 * e * (1.0 / t - 1.0 / T_REF))
        * np.expm1(-x)
        / np.expm1(-c2 * nu / T_REF)
    )
    amplitude = strength / (SQRT_PI * sigma_d)
    broadening = lines.gamma_air * (1.0 - vmr) + lines.gamma_self * vmr
    scale = (T_REF / t) ** lines.n_air
    gamma = scale * broadening * p
    air = 1.0 if model.self_shift else 1.0 - vmr
    shift = lines.delta_air * p * air
    y = gamma / sigma_d

    # Per line: d ln A, d ln σ_D, d y and d ν₀' for each state direction.
    dln_a = {"temperature": c2 * e / t**2 - x / t / np.expm1(x) - dq - 0.5 / t}
    dln_d = {"temperature": 0.5 / t}
    dy = {
        "temperature": -(lines.n_air + 0.5) * y / t,
        "pressure": scale * broadening / (ATM * sigma_d),
        "vmr": scale * (lines.gamma_self - lines.gamma_air) * p / sigma_d,
    }
    dshift = {
        "pressure": lines.delta_air * air / ATM,
        "vmr": np.zeros(len(lines)) if model.self_shift else -lines.delta_air * p,
    }
    side = "right" if model.closed_right else "left"
    first = np.searchsorted(grid, nu - cutoff, side=side)
    last = np.searchsorted(grid, nu + cutoff, side=side)

    sigma = np.zeros(grid.size)
    jacobian = {name: np.zeros(grid.size) for name in ("temperature", "pressure", "vmr")}
    for k in range(len(lines)):
        window = slice(first[k], last[k])
        if window.start == window.stop:
            continue
        xs = ((grid[window] - nu[k]) - shift[k]) / sigma_d[k]
        w, dw = faddeeva(xs, y[k])
        a = amplitude[k]
        sigma[window] += a * w.real
        # K_x = Re w', K_y = -Im w'.
        kx, ky = dw.real, -dw.imag
        t_out = dln_a["temperature"][k] * w.real - dln_d["temperature"] * xs * kx
        jacobian["temperature"][window] += a * (t_out + dy["temperature"][k] * ky)
        for name in ("pressure", "vmr"):
            jacobian[name][window] += a * (dy[name][k] * ky - dshift[name][k] / sigma_d[k] * kx)
    return sigma, jacobian
