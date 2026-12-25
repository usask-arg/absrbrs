//! Tables that are linear between their points.

/// A table y(x) read at increasing x.
pub(crate) struct Piecewise<'a> {
    x: &'a [f64],
    y: &'a [f64],
    /// The interval of the last x read: it starts at this index.
    at: Option<usize>,
}

impl<'a> Piecewise<'a> {
    /// The table with the values `y` at `x`, which [`check_table`] accepts.
    pub fn new(x: &'a [f64], y: &'a [f64]) -> Piecewise<'a> {
        Piecewise { x, y, at: None }
    }

    /// The first and the last x of the table.
    pub fn range(&self) -> (f64, f64) {
        (self.x[0], self.x[self.x.len() - 1])
    }

    pub fn covers(&self, x: f64) -> bool {
        let (first, last) = self.range();
        first <= x && x <= last
    }

    /// y at `x`, which the table covers and which is not below the last one read. The result does
    /// not depend on what was read before.
    pub fn read(&mut self, x: f64) -> f64 {
        let table = self.x;
        // The interval whose upper end is the first point not below `x`.
        let mut i = self
            .at
            .unwrap_or_else(|| table.partition_point(|&v| v < x).saturating_sub(1));
        while table[i + 1] < x {
            i += 1;
        }
        self.at = Some(i);
        let s = (x - table[i]) / (table[i + 1] - table[i]);
        (1.0 - s) * self.y[i] + s * self.y[i + 1]
    }
}

/// What is wrong with a table over the wavenumbers `x` of the quantity `name`, if anything.
pub(crate) fn check_table(x: &[f64], y: &[f64], name: &str) -> Result<(), String> {
    if x.len() != y.len() {
        let (n, m) = (x.len(), y.len());
        return Err(format!("{n} wavenumbers, but {m} {name}s"));
    }
    if x.len() < 2 {
        let n = x.len();
        return Err(format!("at least 2 wavenumbers are needed, not {n}"));
    }
    for (name, column) in [("wavenumber", x), (name, y)] {
        if let Some(i) = column.iter().position(|v| !v.is_finite()) {
            let v = column[i];
            return Err(format!("the {name} at index {i} is not finite: {v}"));
        }
    }
    if let Some(i) = (1..x.len()).find(|&i| x[i] <= x[i - 1]) {
        let (a, b) = (x[i - 1], x[i]);
        return Err(format!(
            "the wavenumbers must increase, but {b} at index {i} follows {a}"
        ));
    }
    Ok(())
}
