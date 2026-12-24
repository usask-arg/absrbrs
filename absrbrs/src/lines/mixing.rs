//! First-order (Rosenkranz) line-mixing coefficients of a line list.

use super::list::gather;
use crate::{Error, Result};

/// First-order (Rosenkranz) line-mixing coefficients Y(T) and G(T) of the lines of a
/// [`LineList`](super::LineList), given at nodes in temperature.
///
/// A line with coefficients Y (atm⁻¹) and G (atm⁻²) contributes
/// A·((1 + p²G) Re w + p Y Im w) to the cross section, with p the total pressure in atm
/// and w = w(x + iy) the Faddeeva function, in place of A·Re w. Y and G are linear in T between the nodes,
/// and the first and the last segment are extended beyond them (as in LBLRTM); with one node
/// they do not depend on T. A line whose coefficients are all zero has no mixing.
///
/// ```
/// use absrbrs::lines::LineMixing;
/// // Two lines, three temperatures: the second line has no mixing.
/// let mixing = LineMixing::new(
///     vec![200.0, 250.0, 296.0],
///     vec![0.12, 0.09, 0.07, 0.0, 0.0, 0.0],
///     vec![0.0; 6],
/// )?;
/// assert_eq!(mixing.n_lines(), 2);
/// assert_eq!(mixing.y(0), &[0.12, 0.09, 0.07]);
/// assert!(mixing.is_mixed(0) && !mixing.is_mixed(1));
/// # Ok::<(), absrbrs::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct LineMixing {
    temperatures: Vec<f64>,
    /// `[line][node]`.
    y: Vec<f64>,
    /// `[line][node]`.
    g: Vec<f64>,
}

impl LineMixing {
    /// The coefficients of n lines at the nodes `temperatures` (K): `y` (atm⁻¹) and `g` (atm⁻²),
    /// both row-major `[line][node]`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if there is no node, if the nodes are not finite, positive and
    /// strictly increasing, if the length of `y` is not a multiple of the number of nodes, if
    /// `g` differs in length from `y`, or if a coefficient is not finite.
    pub fn new(temperatures: Vec<f64>, y: Vec<f64>, g: Vec<f64>) -> Result<LineMixing> {
        let bad = |what: String| Err(Error::InvalidInput(format!("line mixing: {what}")));
        if temperatures.is_empty() {
            return bad("it needs at least one temperature".to_owned());
        }
        for (i, &t) in temperatures.iter().enumerate() {
            if !(t.is_finite() && t > 0.0) {
                return bad(format!(
                    "temperature {t} at index {i} is not finite and positive"
                ));
            }
            if i > 0 && temperatures[i - 1] >= t {
                return bad(format!(
                    "the temperatures are not strictly increasing: {} then {t} at index {i}",
                    temperatures[i - 1]
                ));
            }
        }
        let n = temperatures.len();
        if y.len() % n != 0 {
            return bad(format!(
                "Y has {} values, not a multiple of the {n} temperatures",
                y.len()
            ));
        }
        if g.len() != y.len() {
            return bad(format!("G has {} values, but Y has {}", g.len(), y.len()));
        }
        for (name, values) in [("Y", &y), ("G", &g)] {
            if let Some(i) = values.iter().position(|v| !v.is_finite()) {
                return bad(format!(
                    "{name} is not finite: {} for line {} at temperature {}",
                    values[i],
                    i / n,
                    temperatures[i % n]
                ));
            }
        }
        Ok(LineMixing { temperatures, y, g })
    }

    /// The nodes, K, strictly increasing.
    pub fn temperatures(&self) -> &[f64] {
        &self.temperatures
    }

    /// The number of lines.
    pub fn n_lines(&self) -> usize {
        self.y.len() / self.temperatures.len()
    }

    /// Y of line `line` at each node, atm⁻¹.
    ///
    /// # Panics
    ///
    /// If `line >= self.n_lines()`.
    pub fn y(&self, line: usize) -> &[f64] {
        let n = self.temperatures.len();
        &self.y[line * n..(line + 1) * n]
    }

    /// G of line `line` at each node, atm⁻².
    ///
    /// # Panics
    ///
    /// If `line >= self.n_lines()`.
    pub fn g(&self, line: usize) -> &[f64] {
        let n = self.temperatures.len();
        &self.g[line * n..(line + 1) * n]
    }

    /// Y of every line, row-major `[line][node]`, atm⁻¹.
    pub fn y_values(&self) -> &[f64] {
        &self.y
    }

    /// G of every line, row-major `[line][node]`, atm⁻².
    pub fn g_values(&self) -> &[f64] {
        &self.g
    }

    /// Whether line `line` has a coefficient other than zero.
    ///
    /// # Panics
    ///
    /// If `line >= self.n_lines()`.
    pub fn is_mixed(&self, line: usize) -> bool {
        self.y(line).iter().chain(self.g(line)).any(|&v| v != 0.0)
    }

    /// The coefficients of the lines `indices`, in that order.
    pub(crate) fn take(&self, indices: &[usize]) -> LineMixing {
        let n = self.temperatures.len();
        let entries: Vec<usize> = indices.iter().flat_map(|&i| i * n..(i + 1) * n).collect();
        LineMixing {
            temperatures: self.temperatures.clone(),
            y: gather(&self.y, &entries),
            g: gather(&self.g, &entries),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_per_line() {
        let m = LineMixing::new(
            vec![200.0, 250.0],
            vec![1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
        )
        .unwrap();
        assert_eq!(m.n_lines(), 3);
        assert_eq!((m.y(0), m.g(2)), (&[1.0, 2.0][..], &[0.0, 3.0][..]));
        assert_eq!([0, 1, 2].map(|i| m.is_mixed(i)), [true, false, true]);
        let t = m.take(&[2, 0]);
        assert_eq!(t.y_values(), &[0.0, 0.0, 1.0, 2.0]);
        assert_eq!(t.g_values(), &[0.0, 3.0, 0.0, 0.0]);
        assert_eq!(t.temperatures(), m.temperatures());
        assert_eq!(m.take(&[]).n_lines(), 0);
    }

    #[test]
    fn rejects_bad_input() {
        let message = |t: &[f64], y: &[f64], g: &[f64]| match LineMixing::new(
            t.to_vec(),
            y.to_vec(),
            g.to_vec(),
        ) {
            Err(Error::InvalidInput(m)) => m,
            other => panic!("{other:?}"),
        };
        assert!(message(&[], &[], &[]).contains("at least one temperature"));
        assert!(message(&[200.0, 200.0], &[], &[]).contains("strictly increasing"));
        assert!(message(&[-1.0], &[], &[]).contains("finite and positive"));
        assert!(message(&[f64::NAN], &[], &[]).contains("finite and positive"));
        assert!(message(&[200.0, 250.0], &[1.0; 3], &[1.0; 3]).contains("not a multiple"));
        assert!(message(&[200.0], &[1.0; 3], &[1.0; 2]).contains("G has 2 values"));
        assert_eq!(
            message(&[200.0, 250.0], &[0.0; 4], &[0.0, 0.0, 0.0, f64::INFINITY]),
            "line mixing: G is not finite: inf for line 1 at temperature 250"
        );
    }
}
