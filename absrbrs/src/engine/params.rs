//! Line parameters (the phase 1c-ii design, §2) and the window-sparse layout of their Jacobian
//! block (§3).
//!
//! A line parameter θ is a sparse linear combination of per-line fields,
//! ∂σ/∂θ = Σ₍ₗ,f₎ w₍ₗ,f₎ ∂σ/∂p₍ₗ,f₎, with lines named by their index in the [`LineList`] the
//! calculator was built from. Its derivative is non-zero only on the windows of its lines, which
//! do not depend on the condition: the layout stores it on the merged union of those windows.
//!
//! [`LineList`]: crate::lines::LineList

use std::fmt;
use std::ops::Range;

use super::{LineByLine, validate_grid};
use crate::lines::LineField;
use crate::state::LineParameters;
use crate::{Error, Result};

/// A line parameter θ: a sparse linear combination of per-line fields,
/// ∂σ/∂θ = Σ₍ₗ,f₎ w₍ₗ,f₎ ∂σ/∂p₍ₗ,f₎.
///
/// A line is named by its index in the [`LineList`](crate::lines::LineList) given to
/// [`LineByLine::new`] (its sorted order); lines removed by culling contribute zero. Every
/// [`LineField`] can be differentiated. An optional field follows the defaults of the line
/// state: with n_self absent, ∂/∂n_air includes the self term and ∂/∂n_self is the partial at
/// n_self = n_air (likewise δ_self and δ_air; an absent δ′_air is 0).
///
/// The parameters are checked against a calculator when they are used
/// ([`LineByLine::line_jacobian_layout`], and `LineByLine::cross_section_jacobian`): every
/// line index must be in range, every weight finite, each (line, field) may appear once, and a
/// parameter needs at least one entry.
///
/// ```
/// use absrbrs::LineParam;
/// use absrbrs::lines::LineField;
/// let s = LineParam::single(10, LineField::SRef); // ∂σ/∂S_ref of line 10
/// let g = LineParam::scale(LineField::GammaAir, 0..100); // γ_air of lines 0–99 scaled by s, at s = 1
/// let d = LineParam::offset(LineField::Nu, [3, 4]); // ν₀ of lines 3 and 4 moved together
/// let c = LineParam::combination(vec![(10, LineField::NAir, 1.0), (11, LineField::NAir, 0.5)]);
/// # let _ = (s, g, d, c);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct LineParam {
    kind: Kind,
}

#[derive(Clone, Debug, PartialEq)]
enum Kind {
    /// Explicit (line, field, weight) entries.
    Combination(Vec<(usize, LineField, f64)>),
    /// A factor s on `field` of `lines`, at s = 1: the weights are the fields' values.
    Scale(LineField, Vec<usize>),
}

impl LineParam {
    /// One field of one line, with weight 1.
    pub fn single(line: usize, field: LineField) -> LineParam {
        LineParam::combination(vec![(line, field, 1.0)])
    }

    /// A multiplicative factor s on `field` over `lines`, evaluated at s = 1: the weights are
    /// the fields' values, those of the defaults for absent optional fields (n_air for n_self,
    /// δ_air for δ_self, 0 for δ′_air).
    pub fn scale(field: LineField, lines: impl IntoIterator<Item = usize>) -> LineParam {
        LineParam {
            kind: Kind::Scale(field, lines.into_iter().collect()),
        }
    }

    /// An additive offset on `field` over `lines`: weights 1.
    pub fn offset(field: LineField, lines: impl IntoIterator<Item = usize>) -> LineParam {
        LineParam::combination(lines.into_iter().map(|l| (l, field, 1.0)).collect())
    }

    /// Explicit (line, field, weight) entries.
    pub fn combination(entries: Vec<(usize, LineField, f64)>) -> LineParam {
        LineParam {
            kind: Kind::Combination(entries),
        }
    }
}

/// The value of `field` for a line, with the defaults of absent optional fields applied.
fn field_value(p: &LineParameters<f64>, field: LineField) -> f64 {
    match field {
        LineField::Nu => p.nu,
        LineField::SRef => p.s_ref,
        LineField::ELower => p.e_lower,
        LineField::GammaAir => p.gamma_air,
        LineField::GammaSelf => p.gamma_self,
        LineField::NAir => p.n_air,
        LineField::NSelf => p.n_self.unwrap_or(p.n_air),
        LineField::DeltaAir => p.delta_air,
        LineField::DeltapAir => p.deltap_air,
        LineField::DeltaSelf => p.delta_self.unwrap_or(p.delta_air),
    }
}

/// One line's part of one parameter: the line, the parameter, where the line's window starts
/// on the grid and in the parameter's values, and its (field, weight) entries.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Term {
    /// The line, an index into `LineByLine::lines` (after culling).
    pub line: usize,
    /// The parameter.
    pub param: usize,
    /// The first grid index of the line's window.
    pub window_start: usize,
    /// The index of `window_start` within the parameter's values (over its segments).
    pub k_start: usize,
    /// The line's (field, weight) entries, an index range into `LineJacobianLayout::weights`,
    /// in field order.
    pub weights: Range<usize>,
}

/// The window-sparse layout of the line-parameter block of a Jacobian on one grid
/// ([`LineByLine::line_jacobian_layout`]).
///
/// Parameter j is non-zero only on its *segments*: the merged union of its lines' windows
/// [ν₀ − W, ν₀ + W) on the grid, as sorted, disjoint ranges of grid indices. Its values for
/// one condition are stored contiguously over its segments (`nnz(j)` of them, in grid order),
/// and the block is row-major `[condition][parameter][value]`: the values of parameter j at
/// condition c are `line_jac[layout.value_range(j, c)]`, and the block holds
/// `values_len(n_conditions)` values. Per condition this is the compressed-sparse-column form
/// of the n_grid × n_params matrix, with the column pointers `value_start`.
#[derive(Clone, PartialEq)]
pub struct LineJacobianLayout {
    n_grid: usize,
    /// The segments of every parameter, in order: parameter j has
    /// `segments[segment_starts[j]..segment_starts[j + 1]]`.
    segments: Vec<Range<usize>>,
    segment_starts: Vec<usize>,
    /// Σ_{k<j} nnz(k), for j = 0 … n_params.
    value_starts: Vec<usize>,
    /// Sorted by (line, parameter).
    pub(crate) terms: Vec<Term>,
    pub(crate) weights: Vec<(LineField, f64)>,
}

impl fmt::Debug for LineJacobianLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LineJacobianLayout")
            .field("n_grid", &self.n_grid)
            .field("n_params", &self.n_params())
            .field("total_nnz", &self.total_nnz())
            .finish_non_exhaustive()
    }
}

impl LineJacobianLayout {
    /// The number of parameters.
    pub fn n_params(&self) -> usize {
        self.value_starts.len() - 1
    }

    /// The number of grid points of the grid the layout was built on.
    pub fn n_grid(&self) -> usize {
        self.n_grid
    }

    /// The segments of parameter `param`: sorted, disjoint ranges of grid indices (empty when
    /// none of its lines reaches the grid).
    ///
    /// # Panics
    ///
    /// If `param >= self.n_params()`.
    pub fn segments(&self, param: usize) -> &[Range<usize>] {
        &self.segments[self.segment_starts[param]..self.segment_starts[param + 1]]
    }

    /// The number of values of parameter `param` per condition: the total length of its
    /// segments.
    ///
    /// # Panics
    ///
    /// If `param >= self.n_params()`.
    pub fn nnz(&self, param: usize) -> usize {
        self.value_starts[param + 1] - self.value_starts[param]
    }

    /// Σⱼ nnz(j): the number of values per condition.
    pub fn total_nnz(&self) -> usize {
        self.value_starts[self.n_params()]
    }

    /// Where the values of parameter `param` start within a condition's values: Σ_{k<param}
    /// nnz(k), for `param` up to `n_params()` (the compressed-sparse-column pointers).
    ///
    /// # Panics
    ///
    /// If `param > self.n_params()`.
    pub fn value_start(&self, param: usize) -> usize {
        self.value_starts[param]
    }

    /// The values of parameter `param` at condition `condition` in the block:
    /// `condition · total_nnz() + value_start(param)`, `nnz(param)` long.
    ///
    /// # Panics
    ///
    /// If `param >= self.n_params()`, or if the start overflows `usize`.
    pub fn value_range(&self, param: usize, condition: usize) -> Range<usize> {
        let start = condition * self.total_nnz() + self.value_starts[param];
        start..start + self.nnz(param)
    }

    /// The length of the block for `n_conditions` conditions, `n_conditions · total_nnz()`, or
    /// `None` if it overflows `usize`.
    pub fn values_len(&self, n_conditions: usize) -> Option<usize> {
        n_conditions.checked_mul(self.total_nnz())
    }
}

/// The resolved entries of one parameter: (line after culling, field, weight), sorted by
/// (line, field).
type Resolved = Vec<(usize, LineField, f64)>;

impl LineByLine {
    /// The number of lines of the list the calculator was built from, before culling: the
    /// range of the line indices of a [`LineParam`], and the length of the arrays of a
    /// `LineGradient`.
    pub fn list_len(&self) -> usize {
        self.list_len
    }

    /// The layout of the line-parameter block of `cross_section_jacobian` on `grid` for the
    /// parameters `params` (see [`LineJacobianLayout`]): use it to size and read `line_jac`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if the grid is not finite and strictly increasing, or if a
    /// parameter is invalid: a line index out of range ([`list_len`](Self::list_len)), a
    /// weight that is not finite, a (line, field) given twice, or no entry at all. The message
    /// names the parameter by its index in `params`.
    pub fn line_jacobian_layout(
        &self,
        grid: &[f64],
        params: &[LineParam],
    ) -> Result<LineJacobianLayout> {
        validate_grid(grid)?;
        let resolved = params
            .iter()
            .enumerate()
            .map(|(j, p)| self.resolve(j, p))
            .collect::<Result<Vec<_>>>()?;
        let mut segments: Vec<Range<usize>> = Vec::new();
        let mut segment_starts = vec![0];
        let mut value_starts = vec![0usize];
        let mut terms = Vec::new();
        let mut weights = Vec::new();
        for (j, entries) in resolved.iter().enumerate() {
            let first = segments.len();
            // The lines of the parameter, each with its window and its entries.
            let mut lines: Vec<(usize, Range<usize>, Range<usize>)> = Vec::new();
            let mut e = 0;
            while e < entries.len() {
                let line = entries[e].0;
                let end = e + entries[e..].partition_point(|x| x.0 == line);
                let window = self.window(grid, self.lines[line].params.nu);
                if !window.is_empty() {
                    let w = weights.len();
                    weights.extend(entries[e..end].iter().map(|&(_, f, v)| (f, v)));
                    lines.push((line, window, w..weights.len()));
                }
                e = end;
            }
            // The windows start (and end) in line order, so merging needs one pass.
            for (_, window, _) in &lines {
                match segments[first..].last_mut() {
                    Some(last) if window.start <= last.end => last.end = last.end.max(window.end),
                    _ => segments.push(window.clone()),
                }
            }
            let mut k = 0usize;
            let mut seg = first;
            for (line, window, w) in lines {
                while segments[seg].end <= window.start {
                    k += segments[seg].len();
                    seg += 1;
                }
                terms.push(Term {
                    line,
                    param: j,
                    window_start: window.start,
                    k_start: k + (window.start - segments[seg].start),
                    weights: w,
                });
            }
            let nnz: usize = segments[first..].iter().map(Range::len).sum();
            let total = value_starts[j].checked_add(nnz).ok_or_else(|| {
                Error::InvalidInput("the line-parameter block is too large".to_owned())
            })?;
            segment_starts.push(segments.len());
            value_starts.push(total);
        }
        terms.sort_by_key(|t| (t.line, t.param));
        Ok(LineJacobianLayout {
            n_grid: grid.len(),
            segments,
            segment_starts,
            value_starts,
            terms,
            weights,
        })
    }

    /// The entries of parameter `j` on the kept lines, checked and sorted by (line, field).
    fn resolve(&self, j: usize, param: &LineParam) -> Result<Resolved> {
        let bad = |what: String| Error::InvalidInput(format!("line parameter {j}: {what}"));
        let entries: Vec<(usize, LineField, f64)> = match &param.kind {
            Kind::Combination(entries) => entries.clone(),
            Kind::Scale(field, lines) => lines.iter().map(|&l| (l, *field, f64::NAN)).collect(),
        };
        if entries.is_empty() {
            return Err(bad("it has no entries".to_owned()));
        }
        let mut seen = Vec::with_capacity(entries.len());
        let mut resolved = Vec::with_capacity(entries.len());
        for (line, field, weight) in entries {
            if line >= self.list_len {
                return Err(bad(format!(
                    "line {line} is out of range for a list of {} lines",
                    self.list_len
                )));
            }
            let scaled = matches!(param.kind, Kind::Scale(..));
            if !scaled && !weight.is_finite() {
                return Err(bad(format!(
                    "the weight {weight} of line {line}, {} is not finite",
                    field.name()
                )));
            }
            seen.push((line, field));
            // A culled line contributes nothing.
            let Ok(kept) = self.list_index.binary_search(&line) else {
                continue;
            };
            let weight = if scaled {
                field_value(&self.lines[kept].params, field)
            } else {
                weight
            };
            resolved.push((kept, field, weight));
        }
        seen.sort_unstable();
        if let Some(w) = seen.windows(2).find(|w| w[0] == w[1]) {
            return Err(bad(format!(
                "line {}, {} is given twice",
                w[0].0,
                w[0].1.name()
            )));
        }
        resolved.sort_by_key(|&(line, field, _)| (line, field));
        Ok(resolved)
    }
}
