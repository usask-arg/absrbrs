//! What the continua given at the nodes of a uniform wavenumber grid share: the checks of their
//! columns, the radiation term, and the interpolation between the nodes.

use super::Sigma;
use crate::state::{self, C2};
use crate::{Error, Result};

/// Checks the columns of a continuum, the nodes first, and its reference temperature (K) and
/// pressure (Pa), and gives the step of the nodes, cm⁻¹. A column is its name, its values, and
/// whether they may be negative.
pub(super) fn check(
    columns: &[(&str, &[f64], bool)],
    reference_temperature: f64,
    reference_pressure: f64,
) -> Result<f64> {
    let invalid = |message: String| Err(Error::InvalidInput(message));
    let nodes = columns[0].1;
    let n = nodes.len();
    if n < 2 {
        return invalid(format!("a continuum needs at least 2 nodes, not {n}"));
    }
    for &(name, column, signed) in columns {
        if column.len() != n {
            return invalid(format!(
                "{name} has {} values, but there are {n} nodes",
                column.len()
            ));
        }
        let bad = |v: &f64| !v.is_finite() || (!signed && *v < 0.0);
        if let Some(i) = column.iter().position(bad) {
            let rule = if signed { "" } else { " and non-negative" };
            return invalid(format!(
                "{name} must be finite{rule}, not {} at index {i}",
                column[i]
            ));
        }
    }
    for (name, value) in [
        ("reference_temperature", reference_temperature),
        ("reference_pressure", reference_pressure),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return invalid(format!("{name} must be finite and positive, not {value}"));
        }
    }
    let first = nodes[0];
    let step = (nodes[n - 1] - first) / (n - 1) as f64;
    // Each step itself too, so that every interval has a positive width.
    let uneven = (1..n).find(|&i| {
        let (at, before) = (nodes[i], nodes[i - 1]);
        (at - (first + i as f64 * step)).abs() > 1e-6 * step || at <= before
    });
    if let Some(i) = uneven.or((step <= 0.0).then_some(1)) {
        return invalid(format!(
            "the nodes must increase in equal steps, but {} and {} at index {i} do not fit",
            nodes[i - 1],
            nodes[i]
        ));
    }
    Ok(step)
}

/// The radiation term R = ν tanh(c₂ν/2T) (cm⁻¹; even in ν) and its derivative with respect to T.
pub(super) fn radiation(nu: f64, temperature: f64) -> [f64; 2] {
    let u = 0.5 * C2 * nu / temperature;
    let slope = -nu * u / (temperature * u.cosh() * u.cosh());
    [state::radiation(nu, temperature), slope]
}

/// Fills `sigma` (zeros) at the points `grid`, increasing, from the values `node` at the nodes
/// `nodes`, `step` apart: interpolated with the cubic of Catmull and Rom, and zero outside the
/// nodes.
pub(super) fn interpolate(
    nodes: &[f64],
    step: f64,
    grid: &[f64],
    sigma: &mut [Sigma],
    node: impl Fn(usize) -> Sigma,
) {
    let last = nodes.len() - 1;
    // The interval of nodes that holds ν, for ν between the first node and the last.
    let interval = |nu: f64| (((nu - nodes[0]) / step) as usize).min(last - 1);
    let inside = |nu: f64| nodes[0] <= nu && nu <= nodes[last];
    let covered =
        grid.partition_point(|&nu| nu < nodes[0])..grid.partition_point(|&nu| nu <= nodes[last]);
    // The nodes that the points read: those of their intervals, and one more on either side.
    let first = covered.clone().next().map_or(0, |i| interval(grid[i]));
    let end = covered.clone().next_back().map(|i| interval(grid[i]) + 1);
    let values: Vec<Sigma> = end.map_or(Vec::new(), |end| {
        let inner: Vec<Sigma> = (first..=end).map(&node).collect();
        // Beyond the ends, on the straight line through the last two nodes.
        let beyond = |a: Sigma, b: Sigma| std::array::from_fn(|k| 2.0 * a[k] - b[k]);
        let n = inner.len();
        let below = match first {
            0 => beyond(inner[0], inner[1]),
            j => node(j - 1),
        };
        let above = if end == last {
            beyond(inner[n - 1], inner[n - 2])
        } else {
            node(end + 1)
        };
        let mut all = Vec::with_capacity(n + 2);
        all.push(below);
        all.extend(inner);
        all.push(above);
        all
    });
    for (&nu, point) in grid.iter().zip(sigma) {
        if inside(nu) {
            let j = interval(nu);
            let weights = catmull_rom((nu - nodes[j]) / step);
            let around = &values[j - first..j - first + 4];
            for (weight, node) in weights.iter().zip(around) {
                for (p, v) in point.iter_mut().zip(node) {
                    *p += weight * v;
                }
            }
        }
    }
}

/// The weights of the values at −1, 0, 1 and 2 in their interpolation at `s` in 0..=1 with the
/// cubic of Catmull and Rom: through the values at 0 and 1, with the slopes of the chords across
/// them (the cubic convolution of Keys with a = −1/2; exact for a parabola).
fn catmull_rom(s: f64) -> [f64; 4] {
    let r = 1.0 - s;
    [
        -0.5 * s * r * r,
        r * (1.0 + s - 1.5 * s * s),
        s * (1.0 + r - 1.5 * r * r),
        -0.5 * r * s * s,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cubic_passes_through_the_values_and_keeps_parabolas() {
        assert_eq!(catmull_rom(0.0), [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(catmull_rom(1.0), [0.0, 0.0, 1.0, 0.0]);
        for i in 0..=20 {
            let s = f64::from(i) / 20.0;
            let w = catmull_rom(s);
            for (power, expected) in [(0, 1.0), (1, s), (2, s * s)] {
                let at = [-1.0f64, 0.0, 1.0, 2.0].map(|x| x.powi(power));
                let sum: f64 = w.iter().zip(at).map(|(w, v)| w * v).sum();
                assert!((sum - expected).abs() <= 1e-15, "s = {s}, power {power}");
            }
            // Keys' kernel, at the distances 1 + s, s, 1 − s and 2 − s.
            let near = |d: f64| 1.5 * d.powi(3) - 2.5 * d * d + 1.0;
            let far = |d: f64| -0.5 * d.powi(3) + 2.5 * d * d - 4.0 * d + 2.0;
            let keys = [far(1.0 + s), near(s), near(1.0 - s), far(2.0 - s)];
            for (a, b) in w.iter().zip(keys) {
                assert!((a - b).abs() <= 2e-15, "s = {s}");
            }
        }
    }
}
