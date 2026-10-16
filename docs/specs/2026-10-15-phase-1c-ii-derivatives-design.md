# absrbrs phase 1c-ii: line-parameter derivatives and the adjoint

- **Date:** 2026-10-15
- **Status:** approved design, for the phase 1c-ii implementation plan
- **Parent spec:** `docs/specs/2026-10-14-absrbrs-design.md` (sections 4.2, 6.4, 7.2, 7.3, 8.4,
  9.1). Phase 1c-i is `docs/specs/2026-10-14-phase-1c-i-engine-design.md`; its follow-ups
  (`docs/plans/phase-1c-i-followups.md`) still apply. This document narrows the parent spec for
  phase 1c-ii and records where it departs from it.

## 1. Scope

- Forward line-parameter derivatives, in one call together with the state derivatives, with the
  line-parameter block stored window-sparse.
- The adjoint (vector–Jacobian product) for every line field and the state.
- The Python API for both, including a sparse `LineJacobian` with `toarray()` and `to_scipy()`.
- Two phase 1c-i follow-ups: one implementation per Faddeeva formula (const generic), and reuse of
  the intensity factor in `line_shape_line_jacobian`.

Not in phase 1c-ii: sasktran2 integration and benchmarks, the Accurate-kernel derivative fix for
3 < |z| < 6, and the derivative-cost goal against the value-only path (all phase 1d).

## 2. Line parameters

- A line parameter θⱼ is a sparse linear combination of per-line fields:
  ∂σ/∂θⱼ = Σ₍ₗ,f₎ w₍ₗ,f,ⱼ₎ ∂σ/∂p₍ₗ,f₎.
- A line is identified by its index in the `LineList` given to `LineByLine::new`. Lines removed
  by culling contribute zero.
- Constructors:
  - **single:** one field of one line, weight 1;
  - **scale:** a multiplicative factor s on one field over a set of lines, evaluated at s = 1;
    the weights are the fields' effective values;
  - **offset:** an additive offset on one field over a set of lines, weights 1;
  - **combination:** an explicit list of (line, field, weight).
- Every `LineField` can be differentiated. Optional fields follow the phase 1b rule: with n_self
  absent, ∂/∂n_air includes the self term, and ∂/∂n_self is the partial at the default (likewise
  δ_self → δ_air, and δ′_air defaulting to 0). A scale on an absent field uses its effective
  (default) value as the weight.
- Validation: line indices in range, finite weights, at least one entry per parameter.

## 3. Forward derivatives

- One call, `cross_section_jacobian(grid, conditions, derivatives, out, state_jac, line_jac,
  pool)`, where `derivatives` holds the requested states and line parameters. The kernel triplet
  is evaluated once per point and feeds both blocks.
  - The state block is dense, [n_state × n_cond × n_grid], bitwise equal to
    `cross_section_state_jacobian` (which stays as the state-only fast path).
  - The line-parameter block is window-sparse (below).
- **Layout.** Windows sit on the unshifted ν₀ (phase 1c-i), so the grid points a line touches do
  not depend on the condition. A parameter's support is the merged union of its lines' windows
  [ν₀ − W, ν₀ + W) on the grid, stored as sorted, disjoint index segments.
  `LineByLine::line_jacobian_layout(grid, &params)` computes the segments before the call, so
  the caller sizes `line_jac` as Σⱼ nnzⱼ × n_cond. The values for parameter j and condition c
  are stored contiguously over j's segments. Size limits are checked in the layout step.
- **The ν₀ window convention.** Changing ν₀ moves that line's window, so σ jumps where a grid
  point crosses a window edge. The analytic ∂/∂ν₀ is the derivative of the profile inside the
  window and ignores those jumps (the usual convention for truncated profiles). Tests use
  ν₀ steps that cross no grid point. Culling uses the catalogue S_ref and is fixed for a call,
  so ∂/∂S_ref adds no cull term.

## 4. The adjoint

- `cross_section_vjp(grid, conditions, grad, pool) -> LineGradient`, with `grad` as
  [n_cond × n_grid] (∂L/∂σ).
- For each (condition, line), over the line's window:
  G₀ = Σ g K, G₁ = Σ g K_x, G₂ = Σ g x K_x, G₃ = Σ g K_y, giving
  ∂L/∂q = (G₀, −A G₁/σ_D, −A G₂/σ_D, A G₃) for q = (A, ν₀′, σ_D, y).
  ∂L/∂(line fields) follows from `line_shape_line_jacobian`, and ∂L/∂(T, p, VMR) from the state
  Jacobian of q.
- `LineGradient` holds one length-n_lines array per field (in `LineList` order, summed over
  conditions in condition order) and an [n_cond × 3] array of state gradients.
- **Determinism and memory (as planned; supersedes the tile-order wording of the first draft).**
  Each line's window is summed in one piece, in grid order, in (condition, chunk of lines)
  tasks, so the result does not depend on the thread count or on tile placement (per-tile
  partial sums would restart at tile boundaries and could not be placement-independent). The
  line state is computed once per (condition, line). Contributions to the line fields are summed
  in condition order, then line order. Conditions run in batches bounded by a count and a memory
  budget that depend on the number of lines, never on the thread count; because the sums run one
  term at a time in that fixed order, the batch size changes no bit.

## 5. Python API

```python
params = [ab.line_param("s_ref", line=10),
          ab.line_scale("gamma_air", lines=mask),
          ab.line_offset("nu", lines=[3, 4], name="shift_34"),
          ab.line_combination({(10, "n_air"): 1.0, (11, "n_air"): 0.5})]
xs = lbl.cross_section(wavenumber=grid, temperature=T, pressure=p, vmr=x,
                       derivatives=["temperature"], line_derivatives=params)
xs.d("shift_34")             # one parameter, dense: cond_shape + (n_grid,)
J = xs.line_jacobian         # LineJacobian (segments + values), caller's grid order
J.toarray()                  # cond_shape + (n_params, n_grid)
J.to_scipy(condition=k)      # scipy.sparse CSR, (n_grid × n_params)
g = lbl.vjp(grad, wavenumber=grid, temperature=T, pressure=p, vmr=x)
g.s_ref, g.gamma_air         # length n_lines, LineList order
g.temperature                # condition-shaped
```

- `lines` accepts indices or a boolean mask over the `LineList`. Parameter names default to a
  readable form (`s_ref[10]`, `scale(gamma_air)`); duplicate names are rejected.
- `ab.cross_section(...)` accepts `line_derivatives` as well.
- Unsorted grids: the layout is built on the sorted grid; `LineJacobian` maps indices back to the
  caller's order, and `vjp` permutes `grad` into sorted order.
- `to_scipy` imports scipy lazily; a new optional `scipy` extra, with a dependency audit.
- The output-size limit covers Σ nnz × n_cond and is checked before allocation.

## 6. Validation

- **Arb:** a second generator (`cross_section_lines`, a smaller grid and fewer conditions, to keep
  the data small) gives ∂σ/∂(each field of each line) by 512-bit central differences, as for the state derivatives, with the same |w′|-based term-scale metric and
  bounds (Accurate 1 × 10⁻¹², Fast 1 × 10⁻⁵).
- **Finite differences:** Richardson-extrapolated, Accurate tier, every field (ν₀ steps crossing
  no grid point).
- **Forward against adjoint:** ⟨g, J v⟩ = ⟨Jᵀ g, v⟩ to about 1 × 10⁻¹² relative to the term
  scale, for state and line parameters.
- **Sparse against dense:** the line block equals a dense evaluation bitwise and is zero outside
  its segments; the combined call's state block equals `cross_section_state_jacobian` bitwise.
- **Determinism:** forward and adjoint bitwise identical at 1, 2 and 8 threads and for different
  tile placements.
- **Python:** `line_scale("n_air", …)` agrees with finite differences of `with_column("n_air", …)`
  including lines with n_self absent; unsorted grids; `to_scipy`; error mapping.

## 7. Benchmarks (reported, not gated)

- The adjoint on the phase 1c-i O₂ and CO₂ workloads, against values and the state Jacobian.
- The forward Jacobian with one S_ref parameter per O₂ line (about 10³ parameters), and with one
  global γ_air scale.

## 8. Refactors carried from phase 1c-i

- **One implementation per formula:** each value-only/full Faddeeva pair (`cf.rs`, `fast/mod.rs`,
  `fast/taylor.rs`, `fast/weideman.rs`) becomes one const-generic implementation whose value
  arithmetic is shared, so bitwise equality holds by construction. Results bitwise unchanged.
- `line_shape_line_jacobian` reuses `line_shape`'s intensity factor.

## 9. Spec changes recorded by this design

- §7.2: the line-parameter Jacobian block is window-sparse (segments + values), not dense;
  states and line parameters share one forward call.
- §7.1: `cross_section_jacobian` takes a `derivatives` description and a layout; the names are
  settled in the plan.
- §6.4: ∂/∂ν₀ excludes window-edge jumps (fixed windows on the unshifted ν₀).
