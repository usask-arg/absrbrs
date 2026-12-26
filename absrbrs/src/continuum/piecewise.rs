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
        self.interval(i)(x)
    }

    /// y in the interval that starts at the index `i`.
    #[inline(always)]
    fn interval(&self, i: usize) -> impl Fn(f64) -> f64 + use<> {
        let (a, b) = (self.x[i], self.x[i + 1]);
        let (y_a, y_b) = (self.y[i], self.y[i + 1]);
        move |x| {
            let s = (x - a) / (b - a);
            (1.0 - s) * y_a + s * y_b
        }
    }

    /// [`read`](Self::read) at each of `xs`, which increase, into `ys` (as long): bitwise the same,
    /// in one loop per interval, which vectorises where the table is coarser than `xs`.
    pub fn read_all(&mut self, xs: &[f64], ys: &mut [f64]) {
        let mut done = 0;
        while let Some(&x) = xs.get(done) {
            ys[done] = self.read(x);
            done += 1;
            let i = self.at.unwrap_or(0);
            let end = self.x[i + 1];
            let n = xs[done..].iter().take_while(|&&x| x <= end).count();
            let y = self.interval(i);
            for (to, x) in ys[done..done + n].iter_mut().zip(&xs[done..done + n]) {
                *to = y(*x);
            }
            done += n;
        }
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
