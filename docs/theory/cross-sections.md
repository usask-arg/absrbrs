# Cross sections

The engine sums the profiles of the lines of a line list on a wavenumber grid, for a set of
atmospheric conditions, and differentiates the sum with respect to the state and to the line
parameters, forward and by the adjoint. This page records what it computes and how
(`absrbrs/src/engine/` and `absrbrs/src/profile/`); the line-state quantities come from
{doc}`line-state` and the kernel from {doc}`faddeeva`.

## The sum

For a condition (T, p, VMR) and a grid point ν,

σ(ν) = Σ_lines A · K(x, y), x = (ν − ν₀′)/σ_D,

over the lines whose window holds ν:

ν₀ − W ≤ ν < ν₀ + W,

with ν₀ the catalogue (unshifted) centre and W the cutoff (25 cm⁻¹ by default). The window is
the one sasktran2 and HAPI use. It does not depend on the state, so σ is a smooth function of
T, p and VMR at every grid point, and the analytic derivatives are the limits of finite
differences. The profile is still centred on the shifted centre ν₀′, so a shifted line sits
slightly off-centre in its window (δ·p is about 0.01 cm⁻¹ against W = 25 cm⁻¹). A line's
profile is not zero at the edge of its window; the option `subtract_pedestal` takes that value off
(see "Pedestal subtraction"), and the option `taper` brings the profile to zero smoothly (see
"Tapered lines"). Two more options change the shape at low wavenumbers ("The Van Vleck–Huber shape") and the
widths of O₂ and N₂ ("The absorber's share of air"). All four are off by default, and {doc}`lblrtm` says which
of them give the lines of LBLRTM.

σ is in m²/molecule, per molecule of the species with every isotopologue at its natural
abundance, because HITRAN intensities include the abundance.

**Culling.** With `cull_below = s`, the lines with S_ref < s are dropped when the calculator is
built, for every call. sasktran2's rule, S_ref · max p_self/(k_B · 10⁻⁷ · 296) < f, selects the
same lines with s = f · k_B · 10⁻⁷ · 296/max p_self. The cull does not depend on the state, so
the derivatives have no cull terms.

## x without the rounding of ν₀′

Far from the centre the profile is steep in relative terms: in the Lorentz wings
d ln K/d ln |x| ≈ −2, so a relative error ε in ν − ν₀′ becomes 2ε in K. Formed from a rounded
ν₀′, ν − ν₀′ carries an absolute error of up to ulp(ν₀)/2 (5.7 × 10⁻¹⁴ cm⁻¹ at 1000 cm⁻¹),
which is 1.1 × 10⁻¹² relative in ν − ν₀′ at 0.05 cm⁻¹ from the centre, about 2 × 10⁻¹² in K.
The engine therefore forms

x = ((ν − ν₀) − Δ)/σ_D,

with the shift Δ = (δ_air + δ′_air (T − T_ref)) p_air + δ_self p_self computed directly. ν − ν₀
is exact when ν and ν₀ are within a factor of two, so x keeps its relative accuracy everywhere
in the window. Against the Arb reference below, forming x as (ν − ν₀′)/σ_D instead gives the
Accurate tier a worst value error of 6.5 × 10⁻¹¹, against 7.5 × 10⁻¹⁴ with this form.

The Fast tier forms the same x as one multiply-add, x = fma(ν − ν₀, 1/σ_D, −Δ/σ_D), fused
where the platform has the instruction (see {doc}`faddeeva`): one rounding fewer in the
loops, with the same ν − ν₀, exact when ν and ν₀ are within a factor of two (as in every
window of a line with ν₀ ≥ 2W) and correctly rounded otherwise. The error in x is then about
ε(|x| + |Δ/σ_D|), with ε = 2⁻⁵³, far below the Fast tier's bound. Both forms are
non-decreasing in ν, which the region ranges of the profile layer rely on.

## State derivatives

For each requested direction θ ∈ {T, p, VMR}, each line adds

∂σ/∂θ = a_θ K + (b_θ + c_θ x) K_x + d_θ K_y,

with K_x = ∂K/∂x and K_y = ∂K/∂y from the kernel triplet, and the per-line coefficients

| Coefficient | Value |
|---|---|
| a_θ | ∂A/∂θ |
| b_θ | −A (∂ν₀′/∂θ)/σ_D |
| c_θ | −A (∂σ_D/∂θ)/σ_D |
| d_θ | A ∂y/∂θ |

from the closed-form ∂q/∂θ of {doc}`line-state`. The temperature derivative includes
−d ln Q/dT from the partition function's own interpolant. The VMR derivative includes the
self-broadening and self-shift terms. The path is compiled separately for 1, 2 and 3
directions, and the directions are independent, so the row of a direction does not depend on
which others were requested; the values of the Jacobian path equal those of the values path
bitwise.

**Fused loops (Fast tier).** In the continued-fraction regions of the Fast tier (|z| ≥ 5.75
outside the Taylor patches and the Gauss continued fraction, where most of a window's points
lie), the kernel is a rational function of X = x² whose coefficients depend on y only
({doc}`faddeeva`, "Rational forms"), and the line's constants are folded into its factors once per line and range: A·C y into A's
coefficients for σ, and a·C y, b·2C y, c·2C y and d·C for each direction. Each grid point then
costs the form's parts, (A C y)·A(X), 1/B(X), k = A(X)/B(X), x Nₓ(X)/B² and x² Nₓ(X)/B² (k and
the last two computed once for all directions) and N_y(X)/B², and a short chain of
multiply-adds that ends in the accumulator:

σ ← fma((A C y)·A, 1/B, σ), ∂σ/∂θ ← fma(a C y, k, fma(c 2C y, x² Nₓ/B², fma(b 2C y, x Nₓ/B²,
fma(d C, N_y/B², ∂σ/∂θ)))),

and for the pressure and VMR directions, where a = c = 0 exactly (neither A nor σ_D depends on
them), the last two links only. The multiply-adds are fused where the platform has the
instruction. The values path, the state Jacobian and the
combined call evaluate every point with the same functions, so σ and the state rows still
agree bitwise across them. A line parameter's term is the same chain without the accumulator,
then added, so that an offset over several lines stays bitwise the sum of the single lines'
terms. These terms differ from A·K and a·K + (b + c·x)·K_x + d·K_y in the last bits only;
the accuracy bounds of the kernel hold for them (see "Accuracy" below). Elsewhere each point
adds A·K and the coefficients' terms from the kernel triplet, as above. Both tiers work this way,
each with its own bands.

## Line-parameter derivatives

A line parameter θ is a sparse linear combination of per-line fields,

∂σ/∂θ = Σ₍ₗ,f₎ w₍ₗ,f₎ ∂σ/∂p₍ₗ,f₎,

with the lines named by their index in the line list the calculator was built from (lines
removed by culling contribute zero). The constructors give one field of one line (w = 1), a
factor s on one field of a set of lines at s = 1 (w = the fields' values: the change per unit
relative change), an offset on one field of a set of lines (w = 1), or explicit weights. Each
line of θ adds a·K + (b + c·x)·K_x + d·K_y with the coefficients of the state derivatives,
computed from Σ_f w ∂q/∂f over the line's entries (the closed forms of {doc}`line-state`), so
a parameter costs one term per line and point, whatever its number of fields. The optional
fields follow the line state's rule: with n_self absent, ∂/∂n_air includes the self term and
∂/∂n_self is the partial at n_self = n_air (likewise δ_self and δ_air); a scale on an absent
field takes its default as the weight.

**Window-sparse storage.** The windows sit on the unshifted ν₀ and do not depend on the
condition, so a parameter is non-zero only on the merged union of its lines' windows on the
grid, the same at every condition: its segments. `LineByLine::line_jacobian_layout` computes
them before the call. The block is row-major [condition][parameter][value], each parameter's
values contiguous over its segments: per condition, the compressed-sparse-column form of the
n_grid × n_params matrix. One S_ref parameter per line of the O₂ benchmark list (10³ lines,
W = 25 cm⁻¹ on a 220 cm⁻¹ band, 10⁵ points) stores about 2.1 × 10⁷ values per condition,
against 10⁸ dense.

**ν₀ and the window.** Moving ν₀ moves the line's window, so σ jumps where a grid point crosses
a window edge. The ν₀ derivative is that of the profile inside the window and ignores those
jumps, the usual convention for truncated profiles; finite differences agree with it for steps
that move no grid point across an edge. The intensity cull uses the catalogue S_ref and is
fixed for a call, so the S_ref derivative has no cull term.

**One call.** `cross_section_jacobian` computes σ, the state derivatives and the line block in
one pass: each point's kernel evaluation (the triplet, or the parts of the rational form)
feeds all three. It computes the layout of its
parameters itself, as `line_jacobian_layout` does. The (condition, tile) tasks below get the
contiguous part of each parameter's values that falls in their tile, and the line state of a
line with parameter terms is evaluated once per task for q, the state derivatives and the
line-field derivatives together. The values and the state block equal those of
`cross_section_state_jacobian` bitwise, and the line block equals a naive dense sum over the
lines in sorted order bitwise.

## The adjoint

For a scalar L with g = ∂L/∂σ at every (condition, grid point), `cross_section_vjp` gives the
gradient with respect to every field of every line and to the state at every condition. For
each (condition, line) it sums over the line's window

G₀ = Σ g K, G₁ = Σ g K_x, G₂ = Σ g x K_x, G₃ = Σ g K_y,

(region range by region range: in the rational regions with the factors C y,
2C y and C taken out of each range's sums, then multiplied in),

and then, for every θ (each field, T, p and VMR),

∂L/∂θ = a_θ G₀ + b_θ G₁ + c_θ G₂ + d_θ G₃,

which is ∂L/∂q · ∂q/∂θ with ∂L/∂q = (G₀, −A G₁/σ_D, −A G₂/σ_D, A G₃) for q = (A, ν₀′, σ_D, y).
The field gradients are summed over the conditions; the state gradients are per condition. The
cost is that of one kernel triplet per (condition, line, point), like the state Jacobian,
whatever the number of lines differentiated. With interpolated wings, "the line's window" is its few hundred points and nodes
instead ("Interpolated wings").

**Work decomposition and determinism.** The tasks are (condition, chunk of 16 lines) pairs; each
evaluates the line state of its lines once (q and both Jacobians of q together) and sums every
line's whole window in one piece, in grid order. The conditions run in batches (at most 64
conditions and 32 MiB of per-(condition, line) contributions), and after each batch the
contributions are added one term at a time, in condition order into each line's field
gradients and in line order into each condition's state gradients. The gradient is therefore
bitwise identical for any thread count and any batch or chunk size, and does not depend on
where the tiles fall: summing per tile and combining the partial sums in tile order, as first
designed, would make it depend on the tiles.

## Line mixing

Where the lines of a band overlap, collisions transfer absorption between them, and the band is not
the sum of independent Voigt profiles. First-order (Rosenkranz) theory keeps the sum and gives each
line two coefficients, Y(T) in atm⁻¹ and G(T) in atm⁻². A line that has them contributes

A · [(1 + p² G) K(x, y) + p Y L(x, y)], L = Im w(x + iy), K = Re w(x + iy),

with p the total pressure in atm, over the same window as any line. L is positive for x > 0, so a
positive Y moves absorption to the high-wavenumber side. The coefficients come with the line
list ({class}`absrbrs.LineList`: `from_aer`, or the `mixing_` arguments of `from_arrays`), and
`line_mixing=False` ignores them. The convention is that of LBLRTM, AER's line-by-line model, and of
sasktran2.

- **Temperature.** Y and G are given at a few temperatures (200, 250, 296 and 340 K in AER's files)
  and are linear between them. Outside, the first and last segments are extended, as in
  LBLRTM. At a node, the temperature derivative is that of the segment above it.
- **Negative values.** Far from the centre L falls as 1/x, more slowly than K (as 1/x²), and it has
  the sign of x. In a real band the terms p Y L of the lines nearly cancel far away, but not
  exactly, so σ can be slightly negative there. It is returned as it is: a clamp at zero would not match the derivatives.
- **The window and the cull** are those of a line without mixing.

**Derivatives.** Write r = 1 + p² G and m = p Y. The line has the kernel F = r K + m L in place of
K. The Cauchy–Riemann equations (L_x = −K_y and L_y = K_x) give its derivatives without any new
function,

F_x = r K_x − m K_y, F_y = r K_y + m K_x,

and so, with the coefficients a, b, c and d of the state derivatives above,

∂σ/∂θ = α K + β L + (b̃ + c̃ x) K_x + (d̃ + ẽ x) K_y,

| Coefficient | Value |
|---|---|
| α | r a_θ + A ∂r/∂θ |
| β | m a_θ + A ∂m/∂θ |
| b̃ | r b_θ + m d_θ |
| c̃ | r c_θ |
| d̃ | r d_θ − m b_θ |
| ẽ | −m c_θ |

∂r/∂θ and ∂m/∂θ are non-zero for temperature and pressure only. The derivatives with respect to the
line parameters use the same formula with ∂r/∂θ = ∂m/∂θ = 0, and the adjoint sums g times K, L,
K_x, x K_x, K_y and x K_y: six sums instead of four. Derivatives with respect to Y and G are
not available.

**Evaluation.** The points of a mixed line go through a buffer of 32. One loop per region evaluates
w and w′ with the formulas of {doc}`faddeeva`, and a second loop combines them, so K is bitwise
the kernel of a line without mixing. A line whose coefficients are all zero takes the path of
a line without mixing, and gives the same bits.

## Pedestal subtraction

With `subtract_pedestal=True` a line contributes its profile less its pedestal, the value at the
cutoff:

A · [K(x, y) − K_W], K_W = K(x_W, y), x_W = W/σ_D,

over the same window. It is for use with a continuum that contains the pedestals, as MT_CKD's does
({doc}`continuum`), and is off by default. The pedestal sits at the distance W from the *shifted*
centre, so the profile falls to zero there, and a shifted line can contribute slightly less than
zero over the last |ν₀′ − ν₀| of its window.

**Derivatives.** With the coefficients a, b, c and d of the state derivatives above, the pedestal
adds one constant per line to ∂σ/∂θ,

−(a K_W + c x_W K_x(x_W, y) + d K_y(x_W, y)).

There is no term in b: a shift moves the pedestal with the line. The line-parameter
derivatives have the same constant with their own coefficients. In the adjoint, with G₄ = Σ g over the
window, G₀ − K_W G₄, G₂ − x_W K_x(x_W, y) G₄ and G₃ − K_y(x_W, y) G₄ replace G₀, G₂ and G₃.

**Evaluation.** The constants are subtracted after a line's own loop, so without the option the results
are bitwise what they are in a version without it. K_W comes from the tier in use.

**Line mixing.** L changes its sign at the centre, so it has no pedestal in this sense: its values at the two edges are
opposite. A mixed line contributes

A · {r [K(x, y) − K_W] + m (1 − u²) L(x, y)}, u = (ν − ν₀′)/W,

with r = 1 + p² G and m = p Y (above). Both parts are then zero at the cutoff. This is what LBLRTM does, found from its results
for made-up lines and checked on AER's lines of CH₄ and O₂ ({doc}`lblrtm`). The derivatives of the first part are those above, with r A
in place of A, and the second part's are those of a mixed line with r = 0, tapered as below but with 1 − u² for T, whose
slope is ∂(1 − u²)/∂ν₀′ = 2u/W. The two parts are two passes over the line.

## Tapered lines

With `taper=True` a line contributes its profile F, with its mixing (F = K without), times T:

A · F(x, y) · T,  T = (1 − u²)²,  u = (ν − ν₀′)/W.

T is 1 at the shifted centre and falls to zero at the cutoff, with a slope of zero there. It is for use with
MT_CKD's continuum of CO₂ ({doc}`carbon-dioxide`), which is defined for lines treated in this way, and is off by
default. It is an alternative to the pedestal subtraction, so the two together are an error. (T is written for |u| < 1. A
shifted line's window reaches to u = 1 + |ν₀′ − ν₀|/W on one side, where T, at most 10⁻⁵ for a shift of 0.03 cm⁻¹, is left as it is.)

**Derivatives.** At a fixed ν, T depends on the parameters through ν₀′ only:

∂(σT)/∂θ = T · ∂σ/∂θ + A F · ∂T/∂ν₀′ · ∂ν₀′/∂θ,  ∂T/∂ν₀′ = 4u (1 − u²)/W.

With u = x σ_D/W the second term is b · F · ∂T/∂x, where b is the coefficient of the derivatives above that a shift
of the line enters by. The adjoint has one more sum, Σ g F ∂T/∂x, and T in the others.

**Evaluation.** The loops of the lines with mixing evaluate w and w′ in blocks of 32 points; the taper is applied to
each block before its outputs are added. A line without mixing takes the same path when it is tapered, with Y = G = 0.

## The Van Vleck–Huber shape

With `van_vleck_huber=True` the sum over the lines becomes

σ(ν) = R(ν) Σ_lines [P(ν) + P(−ν)]/R(ν₀),  R(ν) = ν tanh(c₂ν/2T),

where P is a line's profile as above, with its amplitude, mixing, pedestal or taper, and zero outside its window. R is the radiation term:
the squared dipole moments of the transitions times R give the absorption, stimulated emission included.

- **R(ν)/R(ν₀).** A line's intensity holds R at its centre, and the default, like HITRAN's definition of the cross section, keeps
  that value over the whole line. The ratio is 1 at the catalogue ν₀. For c₂ν ≫ 2T it is ν/ν₀, and for c₂ν ≪ 2T (ν/ν₀)²:
  25 cm⁻¹ from a line at 1000 cm⁻¹ it is 2 to 3 % from 1, and at 100 cm⁻¹ up to 60 %.
- **P(−ν), the mirror image**, is the response at negative frequencies, which a line has too: the profile of a line at −ν₀ with the
  shift reversed. K is even about its centre and L odd, so L is reversed. It reaches ν ≥ 0 where ν₀ + ν < W, so only lines below W have one, and at
  ν = 0 it is as large as the line.

σ is then zero at ν = 0 and grows as ν². The option needs ν ≥ 0. LBLRTM has this shape, and the continua of MT_CKD
were fitted with it. It matters in the far infrared and the microwave, and little elsewhere: with it the total of H₂O from 10 to
200 cm⁻¹ agrees with LBLRTM's to a median of 3 × 10⁻⁴, and without it to 7 × 10⁻³ ({doc}`continuum`).

**Derivatives.** 1/R(ν₀) is a factor of A, so ∂A/∂T gets the term −A ∂ln R(ν₀)/∂T, and ∂A/∂ν₀ the term −A ∂ln R(ν₀)/∂ν₀. With h = u/sinh u and
u = c₂ν/T, ∂ln R/∂T = −h/T and ∂ln R/∂ν = (1 + h)/ν. The image has the derivatives of a line at −ν₀ with ∂ν₀′/∂θ reversed. R(ν) multiplies
every sum at the end, and ∂σ/∂T gets σ ∂ln R(ν)/∂T.

**Evaluation.** The images are a second pass over the lines below W, after the lines themselves. The adjoint gives R(ν) g to the lines in place of g, and
adds Σ g σ ∂ln R(ν)/∂T to the gradient with respect to T, for which it computes σ once more.

## The absorber's share of air

HITRAN's γ_air is the width in air, of which the absorber can be a large part: 21 % for O₂ and 79 % for N₂. The usual
formula, γ_air (1 − VMR) p + γ_self VMR p ({doc}`line-state`), takes γ_air for collisions with everything else, so in air it
counts the collisions of O₂ with O₂ (or N₂ with N₂) twice in part. With `self_in_air=True`, γ_air = s γ_self + (1 − s) γ_rest with the share s,
and the width is

(1 − VMR) p γ_rest + VMR p γ_self,

which is γ_air p in air (VMR = s) and γ_self p in the pure gas, each with its own temperature exponent. The shift is treated in the same way. It
is the usual formula with p_air = (1 − VMR) p/(1 − s) and p_self = p − p_air, which is negative for VMR < s. In air, the widths of O₂'s
lines change by 0.21 (γ_self − γ_air) p. That is small, 0.4 to 0.8 % of the width on average (weighted by intensity, in AER's
file), but shows at the lines' centres. The other molecules are not affected.

**The ultraviolet lines of O₂** (above 44 000 cm⁻¹) are not for this option: their γ_air (0 in AER's file and 0.04 in HITRAN's) is
less than 0.21 γ_self, which leaves a negative γ_rest. A call whose grid reaches a line with a negative width is an error.

## Interpolated wings

Within a window of 50 cm⁻¹ nearly every grid point is far from the line, and there the profile is smooth on the scale
of its distance from the line. So a line is not evaluated at every point of its window (at 2 × 10⁻⁴ cm⁻¹, 250 000 of them), but at a few hundred
points that depend little on the grid, and the rest is interpolated. This is the default; `interpolate_wings=False` evaluates every line at every point (the
*direct sum*). The code is in `absrbrs/src/engine/wings/`.

**Cells.** The grid is cut into leaves of 32 points, pairs of leaves are cells of 64 points, pairs of these cells of 128, and so on. The cells are ranges of grid
indices, so the grid need not be uniform.

**The far cells of a line** are the largest ones that lie inside its window and are at least their own width away from it, and outside its Gaussian
core. On each of them the line is evaluated at P Chebyshev nodes: 12 for the Fast tier, 24 for the Accurate one. The polynomial through them has a relative error of about
5 × 10⁻⁸ on the Fast tier, whose kernel's bound is 10⁻⁶, and at the rounding level on the Accurate one. Around the centre, in about three leaves, and in the two that the ends of the window
cut, the line is evaluated at the grid points themselves. So the windows have the same sharp ends as in the direct sum, exactly.

**Groups of lines.** Seen from far away, lines that are close together share one series in 1/(ν − c), with c the middle of the cell that holds their centres:

Σ_lines A K = Σₙ aₙ (H/(ν − c))ⁿ, for |ν − c| ≥ 5 H,

with H half the width of that cell. A line adds its moments to the coefficients aₙ by a recurrence of a few ns per term, and the series is evaluated once for all lines of the cell,
at the nodes that are at least twice the cell's width from it and inside the windows of all its lines. The series follows from

w(z) = (i/√π) ⟨1/(z − t)⟩, t normal with variance 1/2,

which holds up to a term that falls like exp(−x²). It is cut after (H/D)¹⁶ on the Fast tier and (H/D)³² on the Accurate one. A pedestal
is a constant in it and a taper a polynomial that multiplies it, so all options have it.

**Down to the grid.** The sums at the nodes of a cell are the values of one polynomial. It is evaluated at the nodes of the cell's two halves and added to theirs, from the
largest cells down to the leaves, and there at the grid points. This costs a few ns per grid point, whatever the number of lines.

**The derivatives** with respect to the state take the same way, with K_x and K_y in place of K: they are the derivatives of the interpolated σ. **The adjoint** is the exact transpose of these steps: the
weights g go from the grid points up to the nodes and to the series' coefficients, and each line then sums the terms of "The adjoint" over its few hundred points. So the state gradient equals the products of g with the
forward derivatives, to rounding. The derivatives with respect to line parameters (`line_derivatives=`) are one line's values at every point of its window, and are always computed directly.

**The choice.** The direct sum is used where it costs about as much or less: on grids of fewer than 512 points, for a few lines, and on coarse grids. The choice depends only on
the grid and on the lines, not on the state or on the number of threads.

**What it changes.** Within the tier's bounds, σ at a grid point depends on the rest of the grid, since the cells do: a slice of a grid does not give exactly the same values
as the whole. Everything else that holds for the direct sum still does: the results are bitwise the same for any number of threads, and σ from every entry point.

The largest errors in the tests (`absrbrs/tests/engine_interpolation.rs`), for made-up lines with every option, on uniform and other grids, from 0 to 3 MPa, relative to the sum of the |σ| of the single lines, with
those of the kernel included. The derivatives are per 0.1 T, per p and per unit of VMR:

| Tier | σ | Derivatives with respect to T, p and VMR |
|---|---|---|
| Fast | 2.8 × 10⁻⁷ | 3.5 × 10⁻⁶ |
| Accurate | 8.1 × 10⁻¹⁵ | 1.9 × 10⁻¹⁴ |

Beyond these cases, 84 000 random ones were compared (up to 30 MPa, 120 to 900 K, uneven grids and grids with gaps). Without line mixing the errors stay below 10⁻⁶ on the Fast tier and
2.3 × 10⁻¹⁴ on the Accurate one. With mixing at more than about 0.4 MPa, or with its coefficients extrapolated far beyond their temperatures, the mixing terms can be many times the profile and
nearly cancel. The errors then reach 4 × 10⁻⁶ and 2.4 × 10⁻¹³. On the Fast tier the direct sum has the same error in the worst cases: it is that of the kernel.

With many lines the Accurate tier is closer to the exact sum with the interpolation than without, because the direct sum adds the lines one after the other and rounds each time. For 34 684 lines of
CH₄ around 1305 cm⁻¹ (10 001 points, 100 Pa to 1 atm), against a sum of blocks of at most 98 lines with compensated addition, the largest errors relative to the largest σ are 2.2 × 10⁻¹⁵ with
the interpolation and 4.1 × 10⁻¹⁴ without. So a difference of this size between the two is the rounding of the direct sum.

## Work decomposition and determinism

- **Construction** (`LineByLine::new`) drops the culled lines and stores, per line, its
  parameters and the constants (ν₀/c)√(2k_B/m) and expm1(−c₂ν₀/T_ref), and per isotopologue
  ln Q(296 K). It fails for an isotopologue without a known mass, without a partition
  function, or whose partition function does not cover 296 K.
- **Per call**, ln(Q(296)/Q(T)) and d ln Q/dT are evaluated once per (condition, isotopologue),
  before any work starts; a temperature outside a table is an error.
- **With interpolated wings**, the lines of a condition are cut into at most 64 chunks of 256 to 4096 lines (fewer if there are not so many). The chunks depend on the lines of the call
  only. Each chunk has its own sums at the nodes and points, and these are added in the order of the chunks. As many conditions as divide evenly among
  the threads run one per thread; the others run one after the other, each with its chunks on all threads.
- **Tasks of the direct sum.** The grid is cut into tiles, chosen per call: about 16 tasks per thread of the
  pool (⌈grid points × conditions / (16 × threads)⌉, rounded up to a multiple of 64), at
  least 1024 and at most `TILE` = 8192 points; a serial call, or a pool of one thread, gets
  `TILE`. Each task is one (condition, tile) pair: it finds its lines by binary search over
  the sorted ν₀ for [first point − W, last point + W], computes their line state itself, and
  adds their profiles, in sorted-ν₀ order, into its own slice of the outputs. A line whose
  window spans k tiles therefore has its state computed k times (the design estimated about
  30 ns per recomputation, against about 25 µs of kernel work per window; this was not
  measured separately). The tasks run on the caller's rayon pool, or in order on the calling
  thread without one.
- **Parallelism comes from the tasks only.** In the direct sum, a call with one condition on a grid of at most
  1024 points is a single task and runs on one thread, whatever the pool; a grid of 10⁴
  points has 10 tasks.
- **Determinism.** The results are bitwise identical at 1, 2 or 8 threads. In the direct sum every
  grid point sums the same terms in the same order whatever the tiling and where the grid starts,
  so they are the same for any slice of a grid too.

## Kernel evaluation

- The values path uses a **value-only kernel** (`faddeeva::kernel_value`), which skips w′. It
  uses the full kernel's arithmetic for the value in every region of both tiers, so its K is
  bitwise equal to the full kernel's. In the rational regions the values path uses only (A C y)·A(X) and 1/B(X) of
  the form's parts, with the fused chain above.
- **Region ranges.** A tier's region depends on |x| for the line's y only,
  and |x| falls, then rises, along a window. So each window splits into at most one range per
  region on each side of the centre. Each range's end is guessed from the analytic edge in |x|
  (√(R² − y²), or an x edge of the near-axis strip) on the window's mean spacing, then found
  exactly by galloping from the guess with the kernel's own classification (x·x + y·y against
  the exact squares of the band edges, monotone in |x|). The ranges are therefore those of a
  binary search, and on a uniform grid a range usually costs two classifications. Each range
  runs one formula in a loop without per-point classification. Each point gets what
  point-by-point evaluation gives it, bitwise.

## Accuracy

These figures are for the direct sum; "Interpolated wings" has those of the interpolation.

Against brute-force Arb sums at 512 bits (`reference/data/cross_section.jsonl`: six lines of
CO₂ and H₂O with W = 5 cm⁻¹ and windows that straddle both grid edges, eight conditions
including p = 0, VMR = 0 and 1, 150 K, 1000 K and low pressures (10 Pa, 300 Pa), on 631
points with dense bands at the kernels' hard spots):

| Tier | Values (relative) | Derivatives (of the term scale S_θ) | Target |
|---|---|---|---|
| Accurate | 7.5 × 10⁻¹⁴ | 5.3 × 10⁻¹⁵ | 2 × 10⁻¹³ (values), 5 × 10⁻¹⁴ (derivatives) |
| Fast | 3.9 × 10⁻⁷ | 3.9 × 10⁻⁷ | 10⁻⁶ (values), 10⁻⁵ (derivatives) |

Without mixing, every line's contribution to σ is positive, so the kernel's value bound carries over
to the sum. The derivatives are measured against the term scale
S_θ = Σ_lines (|a K| + (|b + c x| + |d|)·|w′(z)|) at the point (with a floor of 10⁻³ of the
row's largest S_θ): the kernels bound the errors of K_x and K_y relative to |w′|, and the
derivative terms can cancel (∂σ/∂T near 296 K) or vanish (K_y crosses zero), so neither
|∂σ/∂θ| nor the per-term magnitudes bound the error a kernel meeting its spec can make. The
Accurate tier's worst value error is at p = 0, far out in the Gaussian wings, where K = exp(−x²)
and the rounding of x costs 2x² ulps; at the other seven conditions it is below 6 × 10⁻¹⁵.
Richardson-extrapolated central differences of the Accurate values agree with the
analytic derivatives to 3.0 × 10⁻⁹ (relative to max(|∂σ/∂θ|, 10⁻³ of the row's largest);
target 10⁻⁸).

The line-parameter derivatives are checked the same way. Against Arb
(`reference/data/cross_section_lines.jsonl`: every field of the six lines on a 153-point grid at
three of the conditions, p = 0, 150 K at 1 atm and 260 K at 300 Pa), relative to the term
scale of each line and field:

| Tier | Line-field derivatives (of the term scale) | Target |
|---|---|---|
| Accurate | 4.2 × 10⁻¹⁵ (n_self of line 2, 260 K, 300 Pa) | 5 × 10⁻¹⁴ |
| Fast | 4.8 × 10⁻⁷ (E″ of line 2, 150 K, 1 atm) | 10⁻⁵ |

Richardson differences of every field of every line agree to 3.7 × 10⁻⁹ (target 10⁻⁸), each
line perturbed alone so that the rounding of the stronger lines does not swamp its
differences. With line mixing on four of the six lines
(`reference/data/cross_section_mixing.jsonl`, at six conditions, two of them outside the
coefficients' temperatures), where the terms of a value can cancel, the values are measured against
Σ_lines A (|r| K + |m| |w|):

| Tier | Values | State and line-field derivatives | Target |
|---|---|---|---|
| Accurate | 7.5 × 10⁻¹⁴ | 4.8 × 10⁻¹⁵ | 2 × 10⁻¹³ (values), 5 × 10⁻¹⁴ (derivatives) |
| Fast | 2.0 × 10⁻⁷ | 3.8 × 10⁻⁷ | 10⁻⁶ (values), 10⁻⁵ (derivatives) |

With the pedestals subtracted (`reference/data/cross_section_pedestal.jsonl`, at six conditions,
p = 0 among them), a value is measured against Σ_lines A (K + K_W), and a derivative against the
term scale with the pedestals' terms added, the sizes before the two parts cancel:

| Tier | Values | State and line-field derivatives | Target |
|---|---|---|---|
| Accurate | 7.5 × 10⁻¹⁴ | 4.7 × 10⁻¹⁵ | 2 × 10⁻¹³ (values), 5 × 10⁻¹⁴ (derivatives) |
| Fast | 3.4 × 10⁻⁷ | 4.4 × 10⁻⁷ | 10⁻⁶ (values), 10⁻⁵ (derivatives) |

With line mixing and the lines tapered (`reference/data/cross_section_taper.jsonl`, at the conditions of the
mixing), the scales are those of the mixing times |1 − u²|, since 1 − u² is a difference that vanishes at the
cutoff:

| Tier | Values | State and line-field derivatives | Target |
|---|---|---|---|
| Accurate | 7.5 × 10⁻¹⁴ | 4.8 × 10⁻¹⁵ | 2 × 10⁻¹³ (values), 5 × 10⁻¹⁴ (derivatives) |
| Fast | 2.9 × 10⁻⁷ | 3.3 × 10⁻⁷ | 10⁻⁶ (values), 10⁻⁵ (derivatives) |

In the Van Vleck–Huber shape and with the absorber's share of air (`reference/data/cross_section_van_vleck_huber.jsonl`: five lines of
O₂, N₂ and H₂O from 0.6 to 8.5 cm⁻¹, three of them with mixing, on a grid from 0; six conditions, with the pedestals subtracted,
with the taper and with neither). The scales are those of each form, times R(ν):

| Tier | Values | State and line-field derivatives | Target |
|---|---|---|---|
| Accurate | 8.3 × 10⁻¹⁵ | 3.0 × 10⁻¹⁵ | 2 × 10⁻¹³ (values), 5 × 10⁻¹⁴ (derivatives) |
| Fast | 3.3 × 10⁻⁷ | 1.8 × 10⁻⁷ | 10⁻⁶ (values), 10⁻⁵ (derivatives) |

The adjoint agrees with the forward derivatives in dot products,
⟨g, J v⟩ = ⟨Jᵀ g, v⟩, to 8.1 × 10⁻¹⁶ of Σ |g| times the term scale, for every state direction
and line parameter, on both tiers (target 10⁻¹²).
