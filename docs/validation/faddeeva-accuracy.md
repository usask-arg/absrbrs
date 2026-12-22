# Accuracy of the Faddeeva kernels

Every CI run checks both tiers against Arb values computed during the run (`validation/`): about
149 000 grid points, which include both sides of every region boundary of both tiers along and
near the real axis, 2064 points on both sides of the |z| circles where the methods change, and
200 000 random points over the validated domain. The errors use the metrics of
{doc}`/theory/faddeeva`. The Rust tests also check both tiers against the committed Arb grid,
and the Fast tier against the Accurate tier on 20 000 random points and around every region
boundary.

The latest measurement, written by `uv run --directory validation python -m absrbrs_validation
faddeeva`:

```{include} faddeeva-accuracy-table.md
```

The full report, with where each maximum occurs, is
{download}`faddeeva-accuracy.json <data/faddeeva-accuracy.json>`.
