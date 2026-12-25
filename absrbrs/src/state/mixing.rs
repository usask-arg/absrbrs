//! First-order line mixing at a condition: r = 1 + p²G(T) and m = p Y(T) of a line, with p the
//! total pressure in atm, from its coefficients Y and G at nodes in temperature
//! ([`LineMixing`]), and their derivatives.

use super::{ATM, StateCondition};
use crate::lines::LineMixing;

/// Where a condition falls between the nodes of a [`LineMixing`], and its pressure: what the
/// lines of the list share.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MixingCondition {
    /// The nodes of the segment: the one that holds T, or the first or the last one for a T
    /// outside the nodes. At a node, the segment above it (for the last node, the one below).
    lower: usize,
    upper: usize,
    /// (T − T_lower)/(T_upper − T_lower), outside 0..1 for a T outside the nodes.
    fraction: f64,
    /// 1/(T_upper − T_lower), K⁻¹; 0 with one node.
    per_kelvin: f64,
    p_atm: f64,
}

/// r = 1 + p²G(T) and m = p Y(T) of one line at one condition, so that its contribution is
/// A·(r K + m L) with K + iL = w(x + iy); and [r, m]'s derivatives with respect to T (per K) and
/// to p (per Pa). (They do not depend on the VMR.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Mixing {
    pub r: f64,
    pub m: f64,
    pub temperature: [f64; 2],
    pub pressure: [f64; 2],
}

impl Mixing {
    /// That of a line without coefficients: A·K.
    pub(crate) const NONE: Mixing = Mixing {
        r: 1.0,
        m: 0.0,
        temperature: [0.0; 2],
        pressure: [0.0; 2],
    };

    /// The part m L alone (r = 0).
    pub(crate) fn dispersion(&self) -> Mixing {
        Mixing {
            r: 0.0,
            m: self.m,
            temperature: [0.0, self.temperature[1]],
            pressure: [0.0, self.pressure[1]],
        }
    }

    /// The mixing about −ν₀ of the mirror image of the line: L is odd in x, so that m changes its
    /// sign.
    pub(crate) fn mirrored(&self) -> Mixing {
        let flip = |[r, m]: [f64; 2]| [r, -m];
        Mixing {
            r: self.r,
            m: -self.m,
            temperature: flip(self.temperature),
            pressure: flip(self.pressure),
        }
    }
}

impl MixingCondition {
    /// The condition `c` between the nodes `nodes` (at least one, strictly increasing).
    pub(crate) fn new(nodes: &[f64], c: &StateCondition<f64>) -> MixingCondition {
        let p_atm = c.pressure / ATM;
        if nodes.len() < 2 {
            return MixingCondition {
                lower: 0,
                upper: 0,
                fraction: 0.0,
                per_kelvin: 0.0,
                p_atm,
            };
        }
        let above = nodes.partition_point(|&t| t <= c.temperature);
        let upper = above.clamp(1, nodes.len() - 1);
        let lower = upper - 1;
        let width = nodes[upper] - nodes[lower];
        MixingCondition {
            lower,
            upper,
            fraction: (c.temperature - nodes[lower]) / width,
            per_kelvin: 1.0 / width,
            p_atm,
        }
    }

    /// The mixing of the line of row `row` of `mixing` (whose nodes this was made with).
    pub(crate) fn of(&self, mixing: &LineMixing, row: usize) -> Mixing {
        // (1 − t) v₀ + t v₁ is exactly the node's value at either end.
        let at = |v: &[f64]| {
            let (lo, hi) = (v[self.lower], v[self.upper]);
            (
                (1.0 - self.fraction) * lo + self.fraction * hi,
                (hi - lo) * self.per_kelvin,
            )
        };
        let ((y, dy), (g, dg)) = (at(mixing.y(row)), at(mixing.g(row)));
        let p = self.p_atm;
        Mixing {
            r: 1.0 + p * p * g,
            m: p * y,
            temperature: [p * p * dg, p * dy],
            pressure: [2.0 * p * g / ATM, y / ATM],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NODES: [f64; 3] = [200.0, 250.0, 300.0];

    fn at(nodes: &[f64], y: &[f64], g: &[f64], t: f64, p_atm: f64) -> Mixing {
        let c = StateCondition {
            temperature: t,
            pressure: p_atm * ATM,
            vmr: 0.1,
        };
        let mixing = LineMixing::new(nodes.to_vec(), y.to_vec(), g.to_vec()).unwrap();
        MixingCondition::new(nodes, &c).of(&mixing, 0)
    }

    /// Y and G at `t` and 1 atm, with their temperature derivatives.
    fn y_and_g(t: f64) -> [f64; 4] {
        let m = at(&NODES, &[1.0, 2.0, 8.0], &[4.0, 3.0, 3.0], t, 1.0);
        [m.m, m.temperature[1], m.r - 1.0, m.temperature[0]]
    }

    #[test]
    fn linear_between_the_nodes_and_beyond_them() {
        // The nodes, with the derivative of the segment above (the last node: below).
        assert_eq!(y_and_g(200.0), [1.0, 0.02, 4.0, -0.02]);
        assert_eq!(y_and_g(250.0), [2.0, 0.12, 3.0, 0.0]);
        assert_eq!(y_and_g(300.0), [8.0, 0.12, 3.0, 0.0]);
        // Between them, and the end segments extended.
        assert_eq!(y_and_g(225.0), [1.5, 0.02, 3.5, -0.02]);
        assert_eq!(y_and_g(275.0), [5.0, 0.12, 3.0, 0.0]);
        assert_eq!(y_and_g(150.0), [0.0, 0.02, 5.0, -0.02]);
        assert_eq!(y_and_g(350.0), [14.0, 0.12, 3.0, 0.0]);
    }

    #[test]
    fn one_node_does_not_depend_on_the_temperature() {
        for t in [100.0, 296.0, 1000.0] {
            let m = at(&[296.0], &[0.25], &[-0.5], t, 2.0);
            assert_eq!((m.r, m.m, m.temperature), (-1.0, 0.5, [0.0, 0.0]));
        }
    }

    #[test]
    fn pressure_enters_as_p_y_and_p_squared_g() {
        let y = [1.0, 2.0, 8.0];
        let g = [4.0, 3.0, 2.0];
        let m = at(&NODES, &y, &g, 225.0, 0.5);
        assert_eq!((m.r, m.m), (1.0 + 0.25 * 3.5, 0.75));
        assert_eq!(m.pressure, [3.5 / ATM, 1.5 / ATM]);
        assert_eq!(m.temperature, [-0.25 * 0.02, 0.5 * 0.02]);
        let zero = at(&NODES, &y, &g, 225.0, 0.0);
        assert_eq!((zero.r, zero.m), (1.0, 0.0));
        assert_eq!(zero.pressure, [0.0, 1.5 / ATM]);
    }
}
