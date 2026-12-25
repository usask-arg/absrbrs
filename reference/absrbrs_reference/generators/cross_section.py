"""Brute-force cross sections σ(ν) and their state derivatives for small synthetic line lists.

σ(ν) = Σ A·K(x, y) over the lines whose window holds ν (ν₀ − W ≤ ν < ν₀ + W, ν₀ the unshifted
centre), with q = (A, ν₀′, σ_D, y) from `line_state.line_shape`, x = (ν − ν₀′)/σ_D and
K = Re w(x + iy), w(z) = exp(−z²) erfc(−iz). The window test is made in double arithmetic, as
the engine makes it, so that both select the same terms.

The state derivatives are ∂σ/∂θ = Σ [∂A·K + A·K_x·∂x + A·K_y·∂y] with ∂x = −(∂ν₀′ + x·∂σ_D)/σ_D,
K_x = Re w′ and K_y = −Im w′ (w′ = −2zw + 2i/√π, formed in Arb). The derivatives of q are
central differences in Arb with a step of 2^-80 (relative to T, to max(p, 1000 Pa), and
absolute for VMR) at 512 bits: their truncation error is about 2^-160 relative, far below the
stored precision. The partition function enters through its values only: Q(296 K), Q(T) and
d ln Q/dT are inputs of each record (doubles), as the engine receives them; ln(Q(296)/Q(T)) at
T ± h is ln(Q(296)/Q(T)) ∓ h·d ln Q/dT.

For the derivative bounds, each derivative also carries its scale, the sum over the lines of
|∂A·K| + (|A·∂x| + |A·∂y|)·|w′| at each point: in the coefficients of spec §6.4,
|a·K| + (|b + c·x| + |d|)·|w′|. The kernel tiers bound the errors of K_x and K_y relative to
|w′| (spec §6.2), not to |K_x| and |K_y| separately, so this is the magnitude that bounds the
error a kernel meeting its spec can put into ∂σ/∂θ.

One record per condition (case ``condition=<k>``), each with the whole grid, the lines, the
cutoff and the partition values as inputs, and ``values``, ``d_<state>`` and ``scale_<state>``
(state = temperature, pressure, vmr) as outputs over the grid.

The line-field derivatives (`generate_lines`, file ``cross_section_lines.jsonl``) are made the
same way: ∂σ/∂p for every field p of every line k, with the derivatives of that line's q by
central differences in Arb with a step of 2^-80 times the larger of |p| and a scale of the
field (`FIELD_SCALES`). An absent n_self or δ_self is perturbed from its default (the partial
at the default), and perturbing n_air or δ_air leaves an absent n_self or δ_self following it,
so ∂/∂n_air and ∂/∂δ_air include the self terms there. The windows stay on the catalogue ν₀
(the engine's convention for ∂/∂ν₀). Outputs ``d_<field>[<k>]`` and ``scale_<field>[<k>]``, k
in the order of `LINES`, on the coarser `LINE_GRID` at the three `LINE_CONDITIONS`, one record
per condition (case ``condition=<k>``, k indexing `CONDITIONS`).
"""

from __future__ import annotations

from fractions import Fraction

from flint import acb, arb, ctx

from absrbrs_reference.generators import line_state
from absrbrs_reference.records import nearest_double, record

PRECISION_BITS = 512
#: Every stored component is resolved to this many bits, relative to K for the values and to
#: |w′| for the kernel derivatives (the error metrics of spec §6.2).
TARGET_BITS = 120
MAX_BITS = 8192
STEP = Fraction(1, 2**80)

CUTOFF = 5.0
#: 995, 995.05, …, 1005 cm⁻¹ (201 points, both edges exact), a dense cluster around line 0's
#: centre (1000 ± 5e-4·j for j ≤ 12, then ± 0.006 to 0.035 in 12 steps: |x| from 0 to about 30
#: at p = 0, where σ_D ≈ 1.1e-3 cm⁻¹), the hard spots of the kernels' derivatives (below)
#: and one point beyond every window (above 1010.05 + 5).
_UNIFORM = [995.0] + [995.0 + 0.05 * k for k in range(1, 200)] + [1005.0]
_OFFSETS = [5e-4 * j for j in range(1, 13)] + [0.006 + 0.029 * k / 12 for k in range(1, 13)]
_CLUSTER = [1000.0 + s * d for d in _OFFSETS for s in (-1.0, 1.0)]


def _band(first: str, last: str, step: str) -> list[float]:
    """The doubles nearest to the decimals first, first + step, …, last."""
    a, b, h = Fraction(first), Fraction(last), Fraction(step)
    return [float(a + k * h) for k in range(int((b - a) / h) + 1)]


#: Line 0 at 220 K and 5000 Pa (condition 2: ν₀′ ≈ 999.9999013, σ_D ≈ 9.62e-4 cm⁻¹, y ≈ 4.49),
#: 5.5 ≲ |z| ≲ 6.5 on both sides, every 2.5e-5 cm⁻¹: the Accurate kernel's derivative is formed
#: there by the cancelling identity w′ = −2zw + 2i/√π (|z| < 6), its known weak spot.
_BAND_Z = _band("999.99545", "999.99685", "0.000025") + _band(
    "1000.00300", "1000.00445", "0.000025"
)
#: Line 0 at 296 K and 10 Pa (condition 6: ν₀′ ≈ 999.9999998, σ_D ≈ 1.116e-3 cm⁻¹, y ≈ 6.2e-3),
#: 0.85 ≲ |x| ≲ 1.0 on both sides, every 5e-6 cm⁻¹: K_y crosses zero near |x| ≈ 0.92, so the
#: K_y error of the Fast tier is large there relative to |K_y| (but not to |w′|).
_BAND_X = _band("999.99888", "999.99905", "0.000005") + _band(
    "1000.00095", "1000.00112", "0.000005"
)
#: Three points of the review's finer sweep just inside |z| = 6 (|z| → 6⁻ of line 0 at
#: conditions 6 and 7), where the Accurate kernel's derivatives have their largest errors.
_Z_EDGE = [999.993472, 999.993778, 1000.006216]
#: Line 0 just inside |z| = 6 at small and moderate y (conditions 6 and 7: σ_D ≈ 1.116e-3 and
#: 1.046e-3 cm⁻¹), |ν − 1000| from 0.0058 to 0.0068 on both sides every 1e-5 cm⁻¹ (|x| from
#: about 5.2 to 6.1), and the three points of `_Z_EDGE`: the Accurate kernel's identity
#: w′ = −2zw + 2i/√π cancels most there, and ∂σ/∂p has its largest errors.
_BAND_EDGE = [
    *_band("999.99320", "999.99420", "0.00001"),
    *_band("1000.00580", "1000.00680", "0.00001"),
    *_Z_EDGE,
]
GRID = [*sorted({*_UNIFORM, *_CLUSTER, *_BAND_Z, *_BAND_X, *_BAND_EDGE}), 1020.0]

#: Isotopologue masses (g/mol) as in absrbrs's isotopologue table, and the partition model
#: Q(T) = Q(296 K)·(T/296 K)^n used to make up the partition values.
ISOTOPOLOGUES = {
    (2, 1): {"mass": 43.98983, "q_ref": 286.09382, "n": 1.0},
    (2, 2): {"mass": 44.993185, "q_ref": 576.64, "n": 1.0},
    (1, 1): {"mass": 18.010565, "q_ref": 174.5813, "n": 1.5},
}

#: (molecule, isotopologue, ν₀, S_ref, E″, γ_air, γ_self, n_air, n_self, δ_air, δ′_air, δ_self).
#: With W = 5 on the grid [995, 1005]: line 0 fills the grid but for its last point; lines 1
#: and 2 straddle the upper and lower edges; line 3's window ends exactly at the first point
#: (excluded) and line 4's starts exactly at the last point (included); line 5's starts just
#: beyond the grid. Line 1 has no n_self or δ_self, and line 2 has a δ′_air. Lines 3 and 4 have
#: δ_air = +0.005, so that a window wrongly centred on the shifted ν₀′ would include line 3's
#: excluded edge point and exclude line 4's included one at every p > 0.
LINES = [
    (2, 1, 1000.0, 1e-20, 100.0, 0.07, 0.09, 0.75, 0.7, -0.002, 0.0, -0.003),
    (2, 2, 1001.3, 3e-22, 500.0, 0.065, 0.085, 0.7, None, -0.003, 0.0, None),
    (1, 1, 997.55, 2e-21, 300.0, 0.09, 0.4, 0.68, 0.6, -0.01, 2e-5, -0.02),
    (2, 1, 990.0, 5e-21, 50.0, 0.072, 0.093, 0.74, None, 0.005, 0.0, None),
    (1, 1, 1010.0, 7e-21, 1200.0, 0.08, 0.35, 0.65, 0.55, 0.005, 0.0, None),
    (2, 1, 1010.05, 4e-20, 0.0, 0.06, 0.08, 0.72, 0.7, -0.001, 0.0, -0.002),
]
COLUMNS = ("molecule", "isotopologue", *line_state.FIELDS)

#: (T K, p Pa, VMR): the reference temperature, p = 0, VMR = 0 and 1, low and high T, and low
#: pressures (y ≈ 0.006 and ≈ 0.2 for line 0) for the Gaussian shape and the Fast tier's
#: small-y region.
CONDITIONS = [
    (296.0, 101325.0, 0.01),
    (296.0, 0.0, 0.5),
    (220.0, 5000.0, 0.0),
    (250.0, 30000.0, 1.0),
    (150.0, 101325.0, 0.2),
    (1000.0, 50000.0, 0.05),
    (296.0, 10.0, 0.01),
    (260.0, 300.0, 0.1),
]
STATES = ("temperature", "pressure", "vmr")

#: The grid of the line-field derivatives: 995 to 1005 cm⁻¹ every 0.1 (every other point of the
#: uniform part), the cluster around line 0's centre, the three points of `_Z_EDGE` (|z| → 6⁻,
#: where the Accurate tier's derivative errors are largest) and the point beyond every window
#: (153 points). It keeps the file small: 120 outputs per record.
LINE_GRID = [*sorted({*_UNIFORM[::2], *_CLUSTER, *_Z_EDGE}), 1020.0]
#: The conditions of the line-field derivatives (indices into `CONDITIONS`): p = 0 at 296 K, where
#: only ν₀ and S_ref act (every width, shift and E″ derivative vanishes); 150 K at 1 atm with
#: VMR 0.2 (pressure broadening, self terms); and 260 K at 300 Pa with VMR 0.1 (a Doppler core,
#: with T ≠ 296 K for E″ and δ′_air).
LINE_CONDITIONS = (1, 4, 7)
#: Each field's step is STEP times the larger of |value| and this.
FIELD_SCALES = {
    "nu": Fraction(1),
    "s_ref": Fraction(1e-25),
    "e_lower": Fraction(1),
    "gamma_air": Fraction(1, 100),
    "gamma_self": Fraction(1, 100),
    "n_air": Fraction(1),
    "n_self": Fraction(1),
    "delta_air": Fraction(1, 1000),
    "deltap_air": Fraction(1, 10**5),
    "delta_self": Fraction(1, 1000),
}
#: The fields an absent optional field defaults to.
DEFAULTS = {"n_self": "n_air", "delta_self": "delta_air"}
#: The components of q that each field enters (spec §5.2); the others have an exactly zero
#: derivative, which a difference of two equal Arb balls would only bound by their radii.
ENTERS = {
    "nu": ("amplitude", "centre", "doppler_width", "y"),
    "s_ref": ("amplitude",),
    "e_lower": ("amplitude",),
    "gamma_air": ("y",),
    "gamma_self": ("y",),
    "n_air": ("y",),
    "n_self": ("y",),
    "delta_air": ("centre",),
    "deltap_air": ("centre",),
    "delta_self": ("centre",),
}


def partition_values(temperature: float, isotopologues: dict = ISOTOPOLOGUES) -> list[dict]:
    """Q(296 K), Q(T) and d ln Q/dT of every isotopologue, as doubles (the records' inputs)."""
    out = []
    with ctx.workprec(PRECISION_BITS):
        for (m, i), iso in sorted(isotopologues.items()):
            ratio = line_state.exact(temperature) / 296
            q = line_state.exact(iso["q_ref"]) * ratio ** line_state.exact(iso["n"])
            out.append(
                {
                    "molecule": m,
                    "isotopologue": i,
                    "q_ref": iso["q_ref"],
                    "q": nearest_double(q),
                    "dlnq_dt": nearest_double(line_state.exact(iso["n"]) / temperature),
                }
            )
    return out


def kernel(x: arb, y: arb) -> tuple[arb, arb, arb]:
    """(K, K_x, K_y) at x + iy, each resolved to TARGET_BITS (see the module docs)."""
    bits = PRECISION_BITS
    while bits <= MAX_BITS:
        with ctx.workprec(bits):
            z = acb(x, y)
            w = (-(z * z)).exp() * (-acb(0, 1) * z).erfc()
            dw = -2 * z * w + 2 * acb(0, 1) / arb.pi().sqrt()
            k, k_x, k_y = w.real, dw.real, -dw.imag
            scale = abs(dw).mid()
            tol = arb(2) ** -TARGET_BITS
            if k.rad() <= abs(k.mid()) * tol and max(k_x.rad(), k_y.rad()) <= scale * tol:
                return k, k_x, k_y
        bits *= 2
    raise ArithmeticError(f"K({x.str(10)}, {y.str(10)}) not resolved by {MAX_BITS} bits")


def lines() -> list[dict]:
    """The line list, one dict per line (the columns, and the isotopologue's mass)."""
    out = [dict(zip(COLUMNS, values, strict=True)) for values in LINES]
    for line in out:
        line["mass"] = ISOTOPOLOGUES[(line["molecule"], line["isotopologue"])]["mass"]
    return out


def shape_at(
    t: Fraction,
    p: Fraction,
    vmr: Fraction,
    line: dict,
    lq: arb,
    dlq: arb,
    delta: tuple[Fraction, Fraction, Fraction],
) -> dict:
    """q at (T, p, VMR) + delta, where ln(Q(296)/Q(T)) is ``lq`` and d ln Q/dT is ``dlq``."""
    dt, dp, dx = delta
    lq_t = lq - dlq * line_state.exact(dt)
    return line_state.line_shape(t + dt, p + dp, vmr + dx, line, lq_t, line["mass"])


def log_ratio(line: dict, partition: list[dict]) -> tuple[arb, arb]:
    """ln(Q(296)/Q(T)) and d ln Q/dT of the line's isotopologue, from the partition values."""
    key = (line["molecule"], line["isotopologue"])
    pv = next(v for v in partition if (v["molecule"], v["isotopologue"]) == key)
    lq = (line_state.exact(pv["q_ref"]) / line_state.exact(pv["q"])).log()
    return lq, line_state.exact(pv["dlnq_dt"])


def state_derivatives(
    line: dict, condition: tuple[float, float, float], partition: list[dict]
) -> tuple[dict, dict]:
    """q of one line, and its derivatives with respect to each of STATES (see the module docs).
    Call it at PRECISION_BITS."""
    t, p, vmr = (Fraction(v) for v in condition)
    steps = {"temperature": t * STEP, "pressure": max(p, Fraction(1000)) * STEP, "vmr": STEP}
    lq, dlq = log_ratio(line, partition)
    q = shape_at(t, p, vmr, line, lq, dlq, (Fraction(0),) * 3)
    dq = {}
    for k, s in enumerate(STATES):
        h = steps[s]
        delta = tuple(h if j == k else Fraction(0) for j in range(3))
        plus = shape_at(t, p, vmr, line, lq, dlq, delta)
        minus = shape_at(t, p, vmr, line, lq, dlq, tuple(-d for d in delta))
        two_h = 2 * line_state.exact(h)
        dq[s] = {name: (plus[name] - minus[name]) / two_h for name in q}
    return q, dq


def field_derivatives(
    line: dict, condition: tuple[float, float, float], partition: list[dict]
) -> tuple[dict, dict]:
    """q of one line, and its derivatives with respect to each of its fields (see the module
    docs). Call it at PRECISION_BITS."""
    t, p, vmr = (Fraction(v) for v in condition)
    lq, _ = log_ratio(line, partition)
    mass = line["mass"]
    q = line_state.line_shape(t, p, vmr, line, lq, mass)
    dq = {}
    for field in line_state.FIELDS:
        value = line[field] if line[field] is not None else line[DEFAULTS[field]]
        h = STEP * max(abs(Fraction(value)), FIELD_SCALES[field])
        plus = line_state.line_shape(t, p, vmr, perturbed(line, field, h), lq, mass)
        minus = line_state.line_shape(t, p, vmr, perturbed(line, field, -h), lq, mass)
        two_h = 2 * line_state.exact(h)
        dq[field] = {
            name: (plus[name] - minus[name]) / two_h if name in ENTERS[field] else arb(0)
            for name in q
        }
    return q, dq


def evaluate(
    lines: list[dict], condition: tuple[float, float, float], partition: list[dict]
) -> dict[str, list[arb]]:
    """σ, ∂σ/∂θ and the derivative scales on GRID (see the module docs)."""
    n = len(GRID)
    out = {"values": [arb(0)] * n}
    out.update({f"d_{s}": [arb(0)] * n for s in STATES})
    out.update({f"scale_{s}": [arb(0)] * n for s in STATES})
    with ctx.workprec(PRECISION_BITS):
        for line in lines:
            q, dq = state_derivatives(line, condition, partition)
            for i, nu in enumerate(GRID):
                # The window test in double arithmetic, as the engine makes it.
                if not (line["nu"] - CUTOFF <= nu < line["nu"] + CUTOFF):
                    continue
                x = (line_state.exact(nu) - q["centre"]) / q["doppler_width"]
                kk, k_x, k_y = kernel(x, q["y"])
                dw = (k_x * k_x + k_y * k_y).sqrt()
                a = q["amplitude"]
                out["values"][i] += a * kk
                for s in STATES:
                    d = dq[s]
                    dx = -(d["centre"] + x * d["doppler_width"]) / q["doppler_width"]
                    terms = (d["amplitude"] * kk, a * k_x * dx, a * k_y * d["y"])
                    out[f"d_{s}"][i] += terms[0] + terms[1] + terms[2]
                    out[f"scale_{s}"][i] += abs(terms[0]) + (abs(a * dx) + abs(a * d["y"])) * dw
    return out


def perturbed(line: dict, field: str, delta: Fraction) -> dict:
    """A copy of ``line`` with ``field`` moved by ``delta`` (from its default when absent)."""
    out = dict(line)
    value = out[field] if out[field] is not None else out[DEFAULTS[field]]
    out[field] = Fraction(value) + delta
    return out


def evaluate_lines(
    lines: list[dict], condition: tuple[float, float, float], partition: list[dict]
) -> dict[str, list[arb]]:
    """∂σ/∂p and its scale for every field p of every line, on LINE_GRID (see the module
    docs)."""
    n = len(LINE_GRID)
    out = {}
    with ctx.workprec(PRECISION_BITS):
        for k, line in enumerate(lines):
            q, dq = field_derivatives(line, condition, partition)
            d = {f: [arb(0)] * n for f in line_state.FIELDS}
            scale = {f: [arb(0)] * n for f in line_state.FIELDS}
            for i, nu in enumerate(LINE_GRID):
                # The window test in double arithmetic, on the catalogue ν₀, as the engine.
                if not (line["nu"] - CUTOFF <= nu < line["nu"] + CUTOFF):
                    continue
                x = (line_state.exact(nu) - q["centre"]) / q["doppler_width"]
                kk, k_x, k_y = kernel(x, q["y"])
                dw = (k_x * k_x + k_y * k_y).sqrt()
                a = q["amplitude"]
                for f in line_state.FIELDS:
                    dd = dq[f]
                    dx = -(dd["centre"] + x * dd["doppler_width"]) / q["doppler_width"]
                    terms = (dd["amplitude"] * kk, a * k_x * dx, a * k_y * dd["y"])
                    d[f][i] = terms[0] + terms[1] + terms[2]
                    scale[f][i] = abs(terms[0]) + (abs(a * dx) + abs(a * dd["y"])) * dw
            for f in line_state.FIELDS:
                out[f"d_{f}[{k}]"] = d[f]
                out[f"scale_{f}[{k}]"] = scale[f]
    return out


def generate_lines() -> tuple[int, list[dict]]:
    records = []
    line_list = lines()
    for k in LINE_CONDITIONS:
        condition = CONDITIONS[k]
        partition = partition_values(condition[0])
        inputs = {
            "temperature": condition[0],
            "pressure": condition[1],
            "vmr": condition[2],
            "cutoff": CUTOFF,
            "grid": LINE_GRID,
            "lines": line_list,
            "partition": partition,
        }
        outputs = evaluate_lines(line_list, condition, partition)
        records.append(
            record("cross_section_lines", f"condition={k}", inputs, outputs, label="certified")
        )
    return PRECISION_BITS, records


def generate() -> tuple[int, list[dict]]:
    records = []
    line_list = lines()
    for k, condition in enumerate(CONDITIONS):
        partition = partition_values(condition[0])
        inputs = {
            "temperature": condition[0],
            "pressure": condition[1],
            "vmr": condition[2],
            "cutoff": CUTOFF,
            "grid": GRID,
            "lines": line_list,
            "partition": partition,
        }
        outputs = evaluate(line_list, condition, partition)
        records.append(
            record("cross_section", f"condition={k}", inputs, outputs, label="certified")
        )
    return PRECISION_BITS, records
