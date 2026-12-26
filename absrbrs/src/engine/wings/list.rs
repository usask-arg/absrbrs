//! The points at which a line is evaluated by itself when its wings are interpolated, in place of
//! the grid points of its window. Its source ([`super::sources`]) serves the part of the window
//! that is far from the line; the rest is
//!
//! - *near* its centre, the grid points themselves: those of the leaf that holds the centre and of
//!   the next one on each side, and of all leaves within [`core_radius`];
//! - elsewhere the *list*: the nodes of the largest cells that are at least their own width from
//!   the centre (or narrower than the line, if it is so wide that it has no core), and the grid
//!   points of the leaves that are in none, which are the two that the window cuts.
//!
//! The distance is measured from the leaf that holds the centre, so that the lines with their
//! centres in one leaf share a list, except where their windows end in other leaves.

use std::ops::Range;

use super::cells::{Cells, Cover, LEAF, Layout, Nodes};
use super::sources::Source;
use crate::cpu::{Cpu, cpu_fn};
use crate::faddeeva::Tier;
use crate::profile::LineProfile;

/// The distance from the centre of the line `p`, cm⁻¹, from which its profile is its smooth wing:
/// where the Gaussian exp(−x²) is less than δ of the Lorentzian wing y/(√π x²), with δ about 10⁻¹⁰
/// on the Fast tier and 10⁻¹⁷ on the Accurate one. Without a wing (y → 0) it is where exp(−x²)
/// underflows.
pub(super) fn core_radius(p: &LineProfile, tier: Tier) -> f64 {
    let offset = match tier {
        Tier::Fast => 28.0,
        Tier::Accurate => 44.0,
    };
    // The exponent of y in place of its logarithm: up to 0.7 more in x².
    let exponent = (p.y.to_bits() >> 52) as i32 - 1023;
    let x2 = offset - std::f64::consts::LN_2 * f64::from(exponent);
    // The continued fraction covers |z| ≥ 5.75 and 9.5.
    let least = match tier {
        Tier::Fast => 34.0,
        Tier::Accurate => 91.0,
    };
    x2.clamp(least, 745.0).sqrt() / p.inv_width
}

/// The search for the first index i of a grid with `grid[i]` ≥ ν: from where it is if the grid is
/// uniform, or else from the last one found, which is a step or two away for the lines of a list in
/// the order of their centres.
#[derive(Clone, Copy, Debug)]
pub(super) struct Cursor {
    first: f64,
    /// The points per cm⁻¹, on average.
    density: f64,
    last: usize,
}

impl Cursor {
    pub fn new(grid: &[f64]) -> Cursor {
        let n = grid.len();
        let width = grid[n - 1] - grid[0];
        Cursor {
            first: grid[0],
            density: if width > 0.0 {
                (n - 1) as f64 / width
            } else {
                0.0
            },
            last: 0,
        }
    }

    #[inline]
    pub fn seek(&mut self, grid: &[f64], nu: f64) -> usize {
        let n = grid.len();
        // The answer for a uniform grid, but for rounding. The cast saturates.
        let guess = (((nu - self.first) * self.density).ceil() as usize).min(n);
        for i in [guess, guess + 1, guess.max(1) - 1] {
            if i <= n && (i == 0 || grid[i - 1] < nu) && (i == n || grid[i] >= nu) {
                self.last = i;
                return i;
            }
        }
        self.last = gallop(grid, nu, self.last.min(n));
        self.last
    }
}

/// The first index i of `grid` with `grid[i]` ≥ `nu`, found from the index `i`.
#[inline(never)]
fn gallop(grid: &[f64], nu: f64, i: usize) -> usize {
    let n = grid.len();
    // The answer is in lo..=hi: below lo every point is < ν, from hi on none is.
    let (mut lo, mut hi) = (0, n);
    let mut step = 1;
    if i < n && grid[i] < nu {
        lo = i + 1;
        while lo + step <= n {
            if grid[lo + step - 1] < nu {
                lo += step;
                step *= 2;
            } else {
                hi = lo + step - 1;
                break;
            }
        }
    } else {
        hi = i;
        while hi >= step {
            if grid[hi - step] < nu {
                lo = hi - step + 1;
                break;
            }
            hi -= step;
            step *= 2;
        }
    }
    lo + grid[lo..hi].partition_point(|&g| g < nu)
}

/// Where a line centre is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Centre {
    /// Between the last point of the leaf before (not included) and the last point of this leaf.
    Leaf(usize),
    /// Below the first grid point by at least this distance (a power of two) and less than twice
    /// that.
    Below(f64),
    /// Above the last grid point, likewise.
    Above(f64),
}

/// What a list depends on.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Key {
    /// The leaves of the window's first and last points.
    first: usize,
    last: usize,
    /// Whether the window has a part only of each of these leaves.
    cut: [bool; 2],
    centre: Centre,
    /// The leaves near the centre, from the first to before the second. None if the line is
    /// `smooth`.
    near: (usize, usize),
    /// The width of the cells that are narrower than the line (a power of two, cm⁻¹), or 0 for a
    /// line with a core.
    smooth: f64,
    /// The level and the index of the line's source, if it has one.
    source: Option<(usize, i64)>,
    /// The grid point that the points are relative to, if any: [`origin`].
    origin: Option<usize>,
}

impl Key {
    /// The leaf that the window cuts at each end, unless it is a near one.
    #[inline(always)]
    fn cut_leaves(&self) -> [Option<usize>; 2] {
        let far = |q: usize| q < self.near.0 || q >= self.near.1;
        let at = |cut: bool, q: usize| (cut && far(q)).then_some(q);
        [at(self.cut[0], self.first), at(self.cut[1], self.last)]
    }
}

/// The largest power of two that is at most `d` > 0.
fn power_of_two(d: f64) -> f64 {
    f64::from_bits(d.to_bits() & (0x7ff << 52)).max(f64::MIN_POSITIVE)
}

/// A line on the grid.
#[derive(Clone, Debug)]
pub(super) struct Place {
    /// Its window (not empty).
    pub window: Range<usize>,
    /// Its centre, shift included, cm⁻¹.
    pub centre: f64,
    /// The first grid point at or above the centre.
    pub at: usize,
    /// Its core radius, cm⁻¹.
    pub radius: f64,
    /// Its Lorentz width γ, cm⁻¹, if it has no core: if |z| ≥ y is in the bands of the continued
    /// fraction.
    pub smooth: Option<f64>,
}

/// A list of points, and where each belongs in the sums.
pub(super) struct List {
    key: Option<Key>,
    /// The points are relative to this grid point: ν − origin, exact near the centre.
    pub origin: f64,
    pub nu: Vec<f64>,
    /// The number of points below the centre.
    below: usize,
    /// Where each run of points is in the sums (as the layout has it), and its length.
    pub parts: Vec<(usize, usize)>,
}

impl List {
    pub fn new() -> List {
        List {
            key: None,
            origin: 0.0,
            nu: Vec::new(),
            below: 0,
            parts: Vec::new(),
        }
    }

    /// The key of the line at `place` whose source is `source`.
    #[inline]
    fn key(cells: &Cells<'_>, place: &Place, source: Option<&Source>) -> Key {
        let grid = cells.grid;
        let n = grid.len();
        let n_leaves = cells.n_leaves();
        let Place {
            window,
            centre,
            at,
            radius,
            smooth,
        } = place;
        let (centre_at, mut near) = if *at == n {
            let gap = power_of_two(centre - grid[n - 1]);
            (Centre::Above(gap), (n_leaves, n_leaves))
        } else if *centre < grid[0] {
            (Centre::Below(power_of_two(grid[0] - centre)), (0, 0))
        } else {
            let q = at / LEAF;
            (Centre::Leaf(q), (q.max(1) - 1, (q + 2).min(n_leaves)))
        };
        while near.0 > 0 && grid[(near.0 * LEAF).min(n) - 1] > centre - radius {
            near.0 -= 1;
        }
        while near.1 < n_leaves && grid[near.1 * LEAF] < centre + radius {
            near.1 += 1;
        }
        if let Some(Source { far, .. }) = source {
            // On a grid of uneven spacing the source can serve a leaf next to that of the centre.
            if !far[0].is_empty() {
                near.0 = near.0.max(far[0].end);
            }
            if !far[1].is_empty() {
                near.1 = near.1.min(far[1].start);
            }
        }
        let smooth = smooth
            .map(power_of_two)
            .filter(|s| *s >= cells.narrowest)
            .unwrap_or(0.0);
        if smooth > 0.0 {
            near = (0, 0);
        }
        let origin = origin(cells, centre_at, *centre, *at);
        Key {
            first: window.start / LEAF,
            last: (window.end - 1) / LEAF,
            cut: [
                window.start % LEAF != 0,
                window.end < n && window.end % LEAF != 0,
            ],
            centre: centre_at,
            near,
            smooth,
            source: source.map(|s| (s.level, s.cell)),
            origin,
        }
    }

    /// Whether the list is that of the line at `place` whose source is `source`. If not,
    /// `leave(self)` is called, for what was summed on the list, and the list becomes the line's,
    /// with its places in `layout`.
    #[inline]
    pub fn select<const P: usize>(
        &mut self,
        (cells, nodes): (&Cells<'_>, &Nodes<P>),
        layout: &Layout,
        place: &Place,
        source: Option<&Source>,
        leave: impl FnOnce(&List),
    ) -> bool {
        let key = List::key(cells, place, source);
        if self.key == Some(key) {
            return true;
        }
        leave(self);
        self.key = Some(key);
        fill(self, cells, nodes, layout, &key, source);
        false
    }

    /// The grid points of the window `window` near the centre.
    #[inline]
    pub fn near(&self, window: &Range<usize>) -> Range<usize> {
        let near = self.key.map_or((0, 0), |key| key.near);
        let end = window.end.min(near.1 * LEAF);
        window.start.max(near.0 * LEAF).min(end)..end
    }

    /// The part of the list that is in the window of the line at `place`, all but the points of the
    /// cut leaves outside it, and the least distance of its points from the centre.
    #[inline]
    pub fn range(&self, cells: &Cells<'_>, place: &Place) -> (Range<usize>, f64) {
        let Some(key) = self.key else {
            return (0..0, 0.0);
        };
        let Place { window, centre, .. } = place;
        let [low, high] = key.cut_leaves();
        let start = low.map_or(0, |q| window.start - q * LEAF);
        let after = high.map_or(0, |q| cells.leaf(q).end - window.end);
        let end = self.nu.len() - after;
        let end = end.max(start);
        if key.smooth > 0.0 {
            return (start..end, 0.0);
        }
        let centre = centre - self.origin;
        let mut nearest = f64::INFINITY;
        if self.below > start {
            nearest = centre - self.nu[self.below - 1];
        }
        if self.below < end {
            nearest = nearest.min(self.nu[self.below] - centre);
        }
        (start..end, nearest)
    }

    /// Calls `f(place, range)` for each run of the list's points: its first place in the sums, and
    /// its range in the list.
    #[inline(always)]
    pub fn for_parts(&self, mut f: impl FnMut(usize, Range<usize>)) {
        let mut at = 0;
        for &(place, len) in &self.parts {
            f(place, at..at + len);
            at += len;
        }
    }

    /// Fills the list for `key` and its source.
    #[inline(always)]
    fn fill<C: Cpu, const P: usize>(
        &mut self,
        (cells, nodes): (&Cells<'_>, &Nodes<P>),
        layout: &Layout,
        key: &Key,
        source: Option<&Source>,
    ) {
        self.nu.clear();
        self.parts.clear();
        // The interval that holds the centre.
        let grid = cells.grid;
        let end = grid.len() - 1;
        let interval = match key.centre {
            Centre::Leaf(q) => [grid[(q * LEAF).max(1) - 1], grid[cells.leaf(q).end - 1]],
            Centre::Below(gap) => [grid[0] - 2.0 * gap, grid[0] - gap],
            Centre::Above(gap) => [grid[end] + gap, grid[end] + 2.0 * gap],
        };
        self.origin = key.origin.map_or(0.0, |i| grid[i]);
        let [low, high] = key.cut_leaves();
        if let Some(q) = low {
            self.push_leaf(cells, layout, q);
        }
        // The whole leaves of the window, without those of the source and the near ones.
        let mut start = key.first + usize::from(key.cut[0]);
        let end = key.last + usize::from(!key.cut[1]);
        let [below, above] = source.map_or([0..0, 0..0], |s| s.far.clone());
        for skip in [below, key.near.0..key.near.1, above, end..end + 1] {
            if skip.is_empty() {
                continue;
            }
            let leaves = start..skip.start.min(end);
            for part in cells.cover(leaves, interval, key.smooth) {
                match part {
                    Cover::Cell(level, c) => {
                        let nu = cells.nodes_from::<C, P>(nodes, level, c, self.origin);
                        self.parts.push((layout.cell(level, c), P));
                        self.nu.extend_from_slice(&nu);
                    }
                    Cover::Leaf(q) => self.push_leaf(cells, layout, q),
                }
            }
            start = start.max(skip.end);
        }
        if let Some(q) = high.filter(|q| low != Some(*q)) {
            self.push_leaf(cells, layout, q);
        }
        let centre = 0.5 * (interval[0] + interval[1]) - self.origin;
        self.below = self.nu.partition_point(|nu| *nu < centre);
    }

    /// Adds the points of the leaf `q`.
    fn push_leaf(&mut self, cells: &Cells<'_>, layout: &Layout, q: usize) {
        let points = cells.leaf(q);
        let origin = self.origin;
        self.parts
            .push((points.start - layout.fine.start, points.len()));
        self.nu
            .extend(cells.grid[points].iter().map(|nu| nu - origin));
    }
}

cpu_fn! {
    /// [`List::fill`].
    fn fill<C>[const P: usize][P](
        list: &mut List,
        cells: &Cells<'_>,
        nodes: &Nodes<P>,
        layout: &Layout,
        key: &Key,
        source: Option<&Source>,
    ) {
        list.fill::<C, P>((cells, nodes), layout, key, source);
    }
}

/// The grid point that a list is relative to, for a line with its centre at `centre` and the first
/// grid point at or above it at `at`: the middle one of the centre's leaf, so that the lines of a
/// leaf share it. The nodes are then rounded relative to their distance from there, not to ν.
///
/// If the grid has a gap in that leaf, the middle can be much farther from the line than the nodes
/// of the next leaves are. Then it is the point nearest to the centre.
///
/// None if the centre is far from it relative to ν (at low wavenumbers, in wide gaps, and for the
/// mirror images of lines). Otherwise ν₀ − origin is exact, since a − b is for a/2 ≤ b ≤ 2a, and so
/// is ν − origin for the points about the centre: their ν − ν₀ is the same as without an origin. A
/// point beyond a factor of two is at least half as far from the centre as from the origin, so
/// that its ν − ν₀ is good to rounding.
#[inline]
fn origin(cells: &Cells<'_>, leaf: Centre, centre: f64, at: usize) -> Option<usize> {
    let grid = cells.grid;
    let n_leaves = cells.n_leaves();
    let middle = |q: usize| {
        let points = cells.leaf(q);
        points.start + points.len() / 2
    };
    let origin = match leaf {
        Centre::Below(_) => middle(0),
        Centre::Above(_) => middle(n_leaves - 1),
        Centre::Leaf(q) => {
            let points = cells.leaf(q);
            let width = grid[points.end - 1] - grid[points.start.max(1) - 1];
            let narrow = |q: usize| {
                let points = cells.leaf(q);
                8.0 * (grid[points.end - 1] - grid[points.start]) < width
            };
            if (q > 0 && narrow(q - 1)) || (q + 1 < n_leaves && narrow(q + 1)) {
                let below = at.max(1) - 1;
                if centre - grid[below] < grid[at] - centre {
                    below
                } else {
                    at
                }
            } else {
                middle(q)
            }
        }
    };
    (0.75 * grid[origin] <= centre && centre <= 1.5 * grid[origin]).then_some(origin)
}
