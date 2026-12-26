# Phase 2, part 10: interpolated wings

**Goal.** Line-by-line cross sections faster than LBLRTM's on one thread, with an error that is bounded and far
below the Fast tier's, on every path: values, state derivatives and the adjoint.

**Why.** On the whole atmosphere of part 9, absrbrs took 11 to 23 times as long as LBLRTM on one thread. Every line is evaluated at
every grid point within 25 cm⁻¹ of it: up to 300 000 points on LBLRTM's own grids. Nearly all of them are in the wings,
where the profile is smooth on the scale of the distance to the line.

The method is our own; LBLRTM's source has not been read (the clean-room rule of the earlier parts).

## Method

1. **Cells.** The grid is cut into leaves of 32 points, pairs of leaves into cells of 64, and so on. A cell is a range of
   grid *indices*, so any increasing grid works. The cells depend on the grid only.
2. **A line's cells.** Within the window of a line, a cell is *far* if its distance from the line centre is at least its own width, and
   at least X(y) Doppler widths (outside the Gaussian core). The line is evaluated
   - at P Chebyshev nodes in each largest far cell that lies inside the window;
   - at the grid points themselves in the other leaves: about three around the centre, and the two that the window cuts.
   This is 500 to 700 evaluations on any grid, and the window's edge stays sharp and exact.
3. **One list per line.** These points, in order, are a grid like any other to the profile layer: every path and option
   (tiers, mixing, pedestals, taper, Van Vleck–Huber, derivatives) runs on them unchanged. Lines whose centres are in
   the same leaf share their list, and add to one dense array.
4. **Down the tree.** The sums at the nodes of a cell are a polynomial. It is evaluated at the nodes of the two halves, and at
   last at the grid points. This costs a few nanoseconds per grid point and does not depend on the number of lines.
5. **The adjoint** is the exact transpose: the weights go up the tree, and each line reads them at its list.
6. **The line-parameter block** stays direct (its output is itself one value per line and point).

**Error.** For a function with a pole at the line centre, P nodes on a cell at its own width from the pole converge as 5.83⁻ᴾ. Over all y and
cell sizes the largest error relative to the line's own K is about 5 × 10⁻⁸ for P = 12 (Fast; its kernel's bound is 10⁻⁶) and at the
rounding level for P = 24 (Accurate). Both are from a prototype; the tests are to pin them.

**Determinism.** The result must stay bitwise independent of the thread count. Every node and point sums its lines in
chunks of a size fixed by the call's grid and lines, and the chunks are added in a fixed binary tree.

**Option.** `interpolate_wings` (default on). Off, every line is evaluated at every point, as before. On, the direct sum is
still used where it is as cheap (short grids, coarse grids).

## Tasks

1. The cells, their nodes, and the passes down and up the tree, with unit tests against polynomials.
2. The lists, and values and state derivatives on them; the choice between the two methods.
3. The adjoint and the combined path.
4. Tests: against the direct sum for every option and both tiers, on uniform and other grids; bitwise for 1, 2 and 8 threads; the
   transpose; against Arb.
5. Then what is left per line: profile and shorten it.
6. Time against LBLRTM and `main`; repeat the whole-atmosphere comparison; benchmarks; docs.

## Not in this part

- Leaving out weak lines (`cull_below` exists).

## What changed on the way

- **Groups of lines have a series after all.** The first plan left them out because each line has its own window. But most of a window is common to all lines of a
  cell; only strips at its ends are not, and those a line serves itself.
- **The chunks are added in order**, not in a binary tree. It needs memory for the chunks at work only.
- **The Fast tier's kernel near the centre is new** (`faddeeva::fast::forms`). With the wings gone, much of the time went into Weideman's approximation at the
  hundred points around each centre. The Accurate tier keeps its kernel.
- **The tables were next**: their broadening took 1.3 s of the band at 1200 cm⁻¹, against 6.4 s for all of LBLRTM. The transform is faster and kept between calls.
- **The choice between the two methods** has a cost per grid point and per line for each tier, measured.
- The result, the errors and the timings are in `docs/plans/phase-2-followups.md`, part 10.
