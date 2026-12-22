# Phase 1d, part 3: a new Accurate tier — design

Date: 2026-12-22. Status: implemented; results in `docs/plans/phase-1d-followups.md`, "Part 3".

## 1. Why

After part 2 the Accurate tier cost 17 to 33 times the Fast tier for values and 39 to 108 times with
the three state derivatives, against the target of at most 4 times (design specification §10.2).
The causes, and what else was wrong:

- its values came from a port of the Faddeeva Package, which branches at every point and does not
  vectorise, so the profile layer ran the tier point by point;
- its derivatives came from the identity w′ = −2zw + 2i/√π for |z| < 6, which cancels (spec §6.1
  says not to use it there), and from continued fractions of depth 16 to 20 beyond;
- so its derivative error, 8.8 × 10⁻¹³, was nine times its value error, 9.6 × 10⁻¹⁴.

The maintainer set no number for the new tier: as accurate and as fast as it can reasonably be made.

## 2. The composite

The Fast tier's structure with more terms. One formula per region gives both the value and its
derivative, and the continued fraction, which serves almost every point of a line's window, is
evaluated in the rational forms that already vectorise. The first matching row wins:

| Region | Method |
|---|---|
| y ≤ 0.25 and \|x\| < 9.5 | Taylor patches of order 18, spacing 1/8 |
| y < 10⁻²² and 9.5 ≤ \|x\| < 27 | exp(−z²) + continued fraction, depth 9 |
| \|z\| ≥ 10²⁰ | Lorentzian through `hypot` |
| 300 ≤ \|z\| < 10²⁰ | depth 2 |
| 80 ≤ \|z\| < 300 | depth 3 |
| 23 ≤ \|z\| < 80 | depth 5 |
| 9.5 ≤ \|z\| < 23 | depth 9 |
| otherwise | Weideman, N = 40 |

- **Edges.** A scan of each depth's truncation error against Arb over all angles gives 10⁻¹⁴ of K at
  |z| = 284, 77.9, 22.3 and 9.13. The edges are those, rounded up. Each one's square is exact in f64.
- **The strip's height, 0.25.** Weideman's formula loses digits of K near the real axis, where K is
  far smaller than |w|. The patches do not: their coefficients carry exp(−x²) in the real part. With
  spacing 1/8, |z − xₖ| is at most about 0.26, and order 18 truncates below 10⁻¹⁵ of |w|.
- **The Gauss row.** The bands lack exp(−x²), which at x = 9.5 is 10⁻¹⁵ of K at y = 10⁻²². Below that
  (in practice, at zero pressure) x is split so that x² is not rounded before the exponential.

## 3. The code

- `faddeeva/composite.rs`: the regions, the trait `Composite` (edges, bands, and the three methods
  outside the bands) and everything generic over it: the classification, the kernel and the loops
  over the non-rational regions. `Fast` and `Accurate` implement it.
- `faddeeva/{rational,rational_coefficients,taylor,weideman}.rs`: the methods, shared.
- `profile/mod.rs`: every loop is generic over the composite; the tier is matched once per line.
- Each tier keeps its own x (part 1, Decision 3).
- The Fast tier's results are bitwise unchanged on every path.

## 4. Not done

- Fast stays the default tier.
- A cheaper Weideman evaluation, deferred in part 2 (§5 there), stays deferred for both tiers.
