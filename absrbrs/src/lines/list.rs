//! Line lists as sorted structure-of-arrays columns (spec §5.1).

use super::LineMixing;
use crate::{Error, Result};

/// A per-line floating-point parameter of a spectral line.
///
/// The discriminants index the column storage of a [`LineList`], so the declaration order is
/// part of the contract: use `field as usize` to index per-field arrays of length
/// [`COUNT`](Self::COUNT). The set of fields will grow in later phases, hence `non_exhaustive`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum LineField {
    /// Line centre ν₀, cm⁻¹.
    Nu,
    /// Intensity at 296 K, cm⁻¹/(molecule cm⁻²).
    SRef,
    /// Lower-state energy, cm⁻¹.
    ELower,
    /// Air-broadened half-width at 296 K and 1 atm, cm⁻¹ atm⁻¹.
    GammaAir,
    /// Self-broadened half-width at 296 K and 1 atm, cm⁻¹ atm⁻¹.
    GammaSelf,
    /// Temperature exponent of the air-broadened half-width (dimensionless).
    NAir,
    /// Temperature exponent of the self-broadened half-width (optional; default n_air).
    NSelf,
    /// Air pressure shift at 296 K and 1 atm, cm⁻¹ atm⁻¹.
    DeltaAir,
    /// Temperature coefficient of the air shift, cm⁻¹ atm⁻¹ K⁻¹ (optional; default 0).
    DeltapAir,
    /// Self pressure shift at 296 K and 1 atm, cm⁻¹ atm⁻¹ (optional; default δ_air).
    DeltaSelf,
}

impl LineField {
    /// The number of fields. It will grow in later phases, so use it rather than a literal.
    pub const COUNT: usize = 10;

    /// Every field, in declaration (storage) order.
    pub const ALL: [LineField; Self::COUNT] = [
        LineField::Nu,
        LineField::SRef,
        LineField::ELower,
        LineField::GammaAir,
        LineField::GammaSelf,
        LineField::NAir,
        LineField::NSelf,
        LineField::DeltaAir,
        LineField::DeltapAir,
        LineField::DeltaSelf,
    ];

    /// The field's name, as used in the Python API and in error messages.
    pub fn name(self) -> &'static str {
        match self {
            LineField::Nu => "nu",
            LineField::SRef => "s_ref",
            LineField::ELower => "e_lower",
            LineField::GammaAir => "gamma_air",
            LineField::GammaSelf => "gamma_self",
            LineField::NAir => "n_air",
            LineField::NSelf => "n_self",
            LineField::DeltaAir => "delta_air",
            LineField::DeltapAir => "deltap_air",
            LineField::DeltaSelf => "delta_self",
        }
    }

    /// The field with the given [`name`](Self::name), if there is one.
    pub fn from_name(name: &str) -> Option<LineField> {
        LineField::ALL.into_iter().find(|f| f.name() == name)
    }

    /// Whether the field may be absent for a line (n_self, δ′_air, δ_self).
    pub fn is_optional(self) -> bool {
        matches!(
            self,
            LineField::NSelf | LineField::DeltapAir | LineField::DeltaSelf
        )
    }

    /// Checks one value of this field; the error says what is wrong with it.
    fn check_value(self, value: f64) -> std::result::Result<(), &'static str> {
        if self.is_optional() {
            // NaN means "absent for this line".
            return if value.is_infinite() {
                Err("is infinite")
            } else {
                Ok(())
            };
        }
        if !value.is_finite() {
            return Err("is not finite");
        }
        match self {
            LineField::Nu if value <= 0.0 => Err("is not positive"),
            LineField::SRef | LineField::GammaAir | LineField::GammaSelf if value < 0.0 => {
                Err("is negative")
            }
            _ => Ok(()),
        }
    }
}

/// Unsorted input columns for [`LineList::from_columns`].
///
/// All columns must have the same length. In the optional columns a NaN entry means "absent for
/// this line", and a `None` column means "absent for every line".
///
/// Equality treats NaN entries as equal to each other, so that a value equals its clone. A
/// `None` column and an all-NaN column are not equal, although they resolve to the same values.
///
/// Build it with a struct literal, leaving the optional columns out with
/// `..Default::default()`:
///
/// ```
/// use absrbrs::lines::{LineColumns, LineList};
///
/// let lines = LineList::from_columns(LineColumns {
///     molecule: vec![2],
///     isotopologue: vec![1],
///     nu: vec![2300.0],
///     s_ref: vec![1e-20],
///     e_lower: vec![100.0],
///     gamma_air: vec![0.07],
///     gamma_self: vec![0.09],
///     n_air: vec![0.75],
///     delta_air: vec![-0.002],
///     ..Default::default() // n_self, delta_self and deltap_air absent for every line
/// })?;
/// assert_eq!(lines.len(), 1);
/// # Ok::<(), absrbrs::Error>(())
/// ```
#[derive(Clone, Debug, Default)]
pub struct LineColumns {
    /// HITRAN molecule number of each line.
    pub molecule: Vec<u16>,
    /// HITRAN local isotopologue number of each line (1 is the most abundant).
    pub isotopologue: Vec<u16>,
    /// Line centres ν₀, cm⁻¹.
    pub nu: Vec<f64>,
    /// Intensities at 296 K, cm⁻¹/(molecule cm⁻²).
    pub s_ref: Vec<f64>,
    /// Lower-state energies, cm⁻¹.
    pub e_lower: Vec<f64>,
    /// Air-broadened half-widths, cm⁻¹ atm⁻¹.
    pub gamma_air: Vec<f64>,
    /// Self-broadened half-widths, cm⁻¹ atm⁻¹.
    pub gamma_self: Vec<f64>,
    /// Temperature exponents of the air-broadened half-widths.
    pub n_air: Vec<f64>,
    /// Air pressure shifts, cm⁻¹ atm⁻¹.
    pub delta_air: Vec<f64>,
    /// Temperature exponents of the self-broadened half-widths (default n_air).
    pub n_self: Option<Vec<f64>>,
    /// Self pressure shifts, cm⁻¹ atm⁻¹ (default δ_air).
    pub delta_self: Option<Vec<f64>>,
    /// Temperature coefficients of the air shifts, cm⁻¹ atm⁻¹ K⁻¹ (default 0).
    pub deltap_air: Option<Vec<f64>>,
    /// Line-mixing coefficients, one row per line in the order of the columns (default: no line
    /// has mixing).
    pub mixing: Option<LineMixing>,
}

impl PartialEq for LineColumns {
    fn eq(&self, other: &Self) -> bool {
        self.molecule == other.molecule
            && self.isotopologue == other.isotopologue
            && [
                (&self.nu, &other.nu),
                (&self.s_ref, &other.s_ref),
                (&self.e_lower, &other.e_lower),
                (&self.gamma_air, &other.gamma_air),
                (&self.gamma_self, &other.gamma_self),
                (&self.n_air, &other.n_air),
                (&self.delta_air, &other.delta_air),
            ]
            .into_iter()
            .all(|(a, b)| same_values(a, b))
            && [
                (&self.n_self, &other.n_self),
                (&self.delta_self, &other.delta_self),
                (&self.deltap_air, &other.deltap_air),
            ]
            .into_iter()
            .all(|(a, b)| same_optional_values(a.as_deref(), b.as_deref()))
            && self.mixing == other.mixing
    }
}

/// Whether two columns have the same length and entries, NaN equalling NaN.
fn same_values(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x == y || (x.is_nan() && y.is_nan()))
}

/// [`same_values`] for optional columns: an absent column only equals an absent column.
fn same_optional_values(a: Option<&[f64]>, b: Option<&[f64]>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => same_values(a, b),
        _ => false,
    }
}

/// An immutable list of spectral lines, stored as columns and sorted by wavenumber.
///
/// Every line index (in [`value`](Self::value), [`has_value`](Self::has_value) and the
/// positions within [`column`](Self::column)) refers to this sorted order. The seven required
/// fields are always present; the optional ones resolve to their defaults, see
/// [`value`](Self::value).
///
/// Equality treats NaN entries as equal to each other, so that a list equals its clone. An
/// optional column that is absent and one whose entries are all NaN are not equal, although
/// they resolve to the same values.
#[derive(Clone, Debug)]
pub struct LineList {
    molecule: Vec<u16>,
    isotopologue: Vec<u16>,
    /// Indexed by `LineField as usize`; the required fields are always `Some`.
    columns: [Option<Vec<f64>>; LineField::COUNT],
    /// One row per line.
    mixing: Option<LineMixing>,
}

impl PartialEq for LineList {
    fn eq(&self, other: &Self) -> bool {
        self.molecule == other.molecule
            && self.isotopologue == other.isotopologue
            && self
                .columns
                .iter()
                .zip(&other.columns)
                .all(|(a, b)| same_optional_values(a.as_deref(), b.as_deref()))
            && self.mixing == other.mixing
    }
}

/// Checks that a column has `expected` entries and that every entry is valid for `field`.
fn validate_column(field: LineField, values: &[f64], expected: usize) -> Result<()> {
    let name = field.name();
    if values.len() != expected {
        return Err(Error::InvalidInput(format!(
            "line column `{name}` has {} entries, expected {expected}",
            values.len()
        )));
    }
    for (i, &v) in values.iter().enumerate() {
        if let Err(why) = field.check_value(v) {
            return Err(Error::InvalidInput(format!(
                "line column `{name}`: value {v} at index {i} {why}"
            )));
        }
    }
    Ok(())
}

/// Gathers `values[i]` for each `i` in `indices`.
pub(super) fn gather<T: Copy>(values: &[T], indices: &[usize]) -> Vec<T> {
    indices.iter().map(|&i| values[i]).collect()
}

impl LineList {
    /// Builds a list from unsorted columns, sorting the lines by wavenumber (stable).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if the columns differ in length, if a required value is not
    /// finite, if ν₀ ≤ 0, if S_ref or a half-width is negative, if an optional value is
    /// infinite, or if the mixing coefficients are not those of as many lines. The message
    /// names the column and the first offending index.
    pub fn from_columns(columns: LineColumns) -> Result<LineList> {
        let n = columns.nu.len();
        for (name, len) in [
            ("molecule", columns.molecule.len()),
            ("isotopologue", columns.isotopologue.len()),
        ] {
            if len != n {
                return Err(Error::InvalidInput(format!(
                    "line column `{name}` has {len} entries, expected {n}"
                )));
            }
        }
        let LineColumns {
            molecule,
            isotopologue,
            nu,
            s_ref,
            e_lower,
            gamma_air,
            gamma_self,
            n_air,
            delta_air,
            n_self,
            delta_self,
            deltap_air,
            mixing,
        } = columns;
        if let Some(m) = mixing.as_ref().filter(|m| m.n_lines() != n) {
            return Err(Error::InvalidInput(format!(
                "line mixing: it has {} lines, expected {n}",
                m.n_lines()
            )));
        }
        let mut storage: [Option<Vec<f64>>; LineField::COUNT] = std::array::from_fn(|_| None);
        let fields = [
            (LineField::Nu, Some(nu)),
            (LineField::SRef, Some(s_ref)),
            (LineField::ELower, Some(e_lower)),
            (LineField::GammaAir, Some(gamma_air)),
            (LineField::GammaSelf, Some(gamma_self)),
            (LineField::NAir, Some(n_air)),
            (LineField::NSelf, n_self),
            (LineField::DeltaAir, Some(delta_air)),
            (LineField::DeltapAir, deltap_air),
            (LineField::DeltaSelf, delta_self),
        ];
        for (field, values) in fields {
            if let Some(values) = &values {
                validate_column(field, values, n)?;
            }
            storage[field as usize] = values;
        }
        let mut list = LineList {
            molecule,
            isotopologue,
            columns: storage,
            mixing,
        };
        list.sort_by_nu();
        Ok(list)
    }

    /// Stably sorts every column by wavenumber.
    fn sort_by_nu(&mut self) {
        let nu = self.nu();
        if nu.is_sorted_by(|a, b| a.total_cmp(b).is_le()) {
            return;
        }
        let mut order: Vec<usize> = (0..nu.len()).collect();
        order.sort_by(|&a, &b| nu[a].total_cmp(&nu[b]));
        *self = self.take(&order);
    }

    /// A new list made of the rows listed in `indices`, in that order.
    fn take(&self, indices: &[usize]) -> LineList {
        LineList {
            molecule: gather(&self.molecule, indices),
            isotopologue: gather(&self.isotopologue, indices),
            columns: std::array::from_fn(|i| {
                self.columns[i].as_deref().map(|c| gather(c, indices))
            }),
            mixing: self.mixing.as_ref().map(|m| m.take(indices)),
        }
    }

    /// The wavenumbers, which are always present.
    fn nu(&self) -> &[f64] {
        self.columns[LineField::Nu as usize]
            .as_deref()
            .unwrap_or_default()
    }

    /// The number of lines.
    pub fn len(&self) -> usize {
        self.molecule.len()
    }

    /// Whether the list has no lines.
    pub fn is_empty(&self) -> bool {
        self.molecule.is_empty()
    }

    /// The HITRAN molecule number of each line.
    pub fn molecule(&self) -> &[u16] {
        &self.molecule
    }

    /// The HITRAN local isotopologue number of each line.
    pub fn isotopologue(&self) -> &[u16] {
        &self.isotopologue
    }

    /// The stored column for a field, or `None` for an optional field that is absent for every
    /// line. Individual NaN entries of an optional column mean "absent for this line".
    pub fn column(&self, field: LineField) -> Option<&[f64]> {
        self.columns[field as usize].as_deref()
    }

    /// The line-mixing coefficients, one row per line, or `None` if the list has none.
    pub fn mixing(&self) -> Option<&LineMixing> {
        self.mixing.as_ref()
    }

    /// The value of a field for line `i`, with the defaults of absent optional fields applied:
    /// n_self is n_air, δ_self is δ_air and δ′_air is 0.
    ///
    /// # Panics
    ///
    /// If `i >= self.len()`.
    pub fn value(&self, field: LineField, i: usize) -> f64 {
        if let Some(v) = self.stored(field, i) {
            return v;
        }
        match field {
            LineField::NSelf => self.value(LineField::NAir, i),
            LineField::DeltaSelf => self.value(LineField::DeltaAir, i),
            // δ′_air; the required fields are always stored.
            _ => 0.0,
        }
    }

    /// Whether line `i` has its own value for a field, rather than the default of
    /// [`value`](Self::value). Always true for the required fields.
    ///
    /// # Panics
    ///
    /// If `i >= self.len()`.
    pub fn has_value(&self, field: LineField, i: usize) -> bool {
        self.stored(field, i).is_some()
    }

    /// The stored, non-NaN value of a field for line `i`.
    fn stored(&self, field: LineField, i: usize) -> Option<f64> {
        assert!(
            i < self.len(),
            "line index {i} out of range for a list of {} lines",
            self.len()
        );
        self.column(field).map(|c| c[i]).filter(|v| !v.is_nan())
    }

    /// The lines that match every given filter: the molecule number, one of the isotopologue
    /// numbers, and a wavenumber in the inclusive range. `None` places no constraint. The
    /// result is sorted, like the list itself.
    ///
    /// Edge cases: `Some(&[])` for the isotopologues selects nothing, and so does a wavenumber
    /// range with `lo > hi` or a NaN bound.
    pub fn select(
        &self,
        molecule: Option<u16>,
        isotopologues: Option<&[u16]>,
        wavenumber: Option<(f64, f64)>,
    ) -> LineList {
        // The list is sorted, so the wavenumber range is a contiguous block of rows.
        let rows = match wavenumber {
            None => 0..self.len(),
            Some((lo, hi)) if lo <= hi => {
                let nu = self.nu();
                nu.partition_point(|&x| x < lo)..nu.partition_point(|&x| x <= hi)
            }
            // `lo > hi`, or a NaN bound.
            Some(_) => 0..0,
        };
        let keep: Vec<usize> = rows
            .filter(|&i| {
                molecule.is_none_or(|m| self.molecule[i] == m)
                    && isotopologues.is_none_or(|iso| iso.contains(&self.isotopologue[i]))
            })
            .collect();
        self.take(&keep)
    }

    /// A copy of the list with one field replaced. Replacing an optional field makes its
    /// column present (NaN entries still mean "absent for this line").
    ///
    /// **Replacing `Nu` re-sorts the list**, so per-line arrays held in the old order no longer
    /// line up with it; re-read the columns afterwards.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] if `values` has the wrong length or an invalid entry, by the same
    /// rules as [`from_columns`](Self::from_columns).
    pub fn with_column(&self, field: LineField, values: Vec<f64>) -> Result<LineList> {
        validate_column(field, &values, self.len())?;
        // Clone the columns that are kept; the new one is moved in.
        let mut values = Some(values);
        let mut list = LineList {
            molecule: self.molecule.clone(),
            isotopologue: self.isotopologue.clone(),
            columns: std::array::from_fn(|i| {
                if i == field as usize {
                    values.take()
                } else {
                    self.columns[i].clone()
                }
            }),
            mixing: self.mixing.clone(),
        };
        if field == LineField::Nu {
            list.sort_by_nu();
        }
        Ok(list)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn columns(nu: Vec<f64>) -> LineColumns {
        let n = nu.len();
        LineColumns {
            molecule: vec![2; n],
            isotopologue: (1..=n as u16).collect(),
            s_ref: (0..n).map(|i| 1e-21 * (i + 1) as f64).collect(),
            e_lower: vec![100.0; n],
            gamma_air: vec![0.07; n],
            gamma_self: vec![0.09; n],
            n_air: vec![0.75; n],
            delta_air: vec![-0.004; n],
            nu,
            ..Default::default()
        }
    }

    #[test]
    fn sorts_by_wavenumber_keeping_rows_together() {
        let lines = LineList::from_columns(columns(vec![3.0, 1.0, 2.0])).unwrap();
        assert_eq!(lines.column(LineField::Nu).unwrap(), &[1.0, 2.0, 3.0]);
        assert_eq!(lines.isotopologue(), &[2, 3, 1]);
        assert_eq!(
            lines.column(LineField::SRef).unwrap(),
            // As `columns()` computes them: 3.0 * 1e-21 is not the literal 3e-21.
            &[2.0 * 1e-21, 3.0 * 1e-21, 1e-21]
        );
        assert_eq!(lines.len(), 3);
    }

    #[test]
    fn optional_fields_default_per_line() {
        let mut c = columns(vec![1.0, 2.0]);
        c.n_self = Some(vec![0.6, f64::NAN]);
        let lines = LineList::from_columns(c).unwrap();
        assert_eq!(lines.value(LineField::NSelf, 0), 0.6);
        assert_eq!(lines.value(LineField::NSelf, 1), 0.75); // NaN: absent, so n_air
        assert!(lines.has_value(LineField::NSelf, 0) && !lines.has_value(LineField::NSelf, 1));
        assert_eq!(lines.value(LineField::DeltaSelf, 0), -0.004); // column absent: delta_air
        assert_eq!(lines.value(LineField::DeltapAir, 1), 0.0);
        assert!(lines.column(LineField::DeltaSelf).is_none());
    }

    #[test]
    fn rejects_bad_columns() {
        let mut c = columns(vec![1.0, 2.0]);
        c.gamma_air.pop();
        assert!(matches!(
            LineList::from_columns(c),
            Err(Error::InvalidInput(_))
        ));
        let mut c = columns(vec![1.0, 2.0]);
        c.s_ref[1] = f64::NAN;
        assert!(matches!(
            LineList::from_columns(c),
            Err(Error::InvalidInput(_))
        ));
        let mut c = columns(vec![1.0, 0.0]);
        c.nu[1] = 0.0;
        assert!(matches!(
            LineList::from_columns(c),
            Err(Error::InvalidInput(_))
        ));
        let mut c = columns(vec![1.0, 2.0]);
        c.n_self = Some(vec![0.5, f64::INFINITY]);
        assert!(matches!(
            LineList::from_columns(c),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn select_filters() {
        let mut c = columns(vec![1.0, 2.0, 3.0, 4.0]);
        c.molecule = vec![1, 2, 2, 2];
        let lines = LineList::from_columns(c).unwrap();
        let s = lines.select(Some(2), Some(&[3, 4]), Some((2.5, 4.0)));
        assert_eq!(s.column(LineField::Nu).unwrap(), &[3.0, 4.0]);
        assert_eq!(lines.select(None, None, None), lines);
        assert!(lines.select(Some(9), None, None).is_empty());
    }

    #[test]
    fn with_column_replaces_and_resorts() {
        let lines = LineList::from_columns(columns(vec![1.0, 2.0])).unwrap();
        let g = lines
            .with_column(LineField::GammaAir, vec![0.01, 0.02])
            .unwrap();
        assert_eq!(g.column(LineField::GammaAir).unwrap(), &[0.01, 0.02]);
        let r = lines.with_column(LineField::Nu, vec![5.0, 4.0]).unwrap();
        assert_eq!(r.column(LineField::Nu).unwrap(), &[4.0, 5.0]);
        assert_eq!(r.isotopologue(), &[2, 1]);
        let s = lines
            .with_column(LineField::NSelf, vec![0.5, f64::NAN])
            .unwrap();
        assert_eq!(s.value(LineField::NSelf, 1), 0.75);
        assert!(lines.with_column(LineField::NAir, vec![1.0]).is_err());
    }

    #[test]
    fn replacing_nu_reorders_every_column() {
        let mut c = columns(vec![1.0, 2.0]);
        c.n_self = Some(vec![0.6, 0.7]);
        c.molecule = vec![1, 2];
        let lines = LineList::from_columns(c).unwrap();
        let r = lines.with_column(LineField::Nu, vec![5.0, 4.0]).unwrap();
        assert_eq!(r.molecule(), &[2, 1]);
        assert_eq!(r.isotopologue(), &[2, 1]);
        assert_eq!(r.column(LineField::NSelf).unwrap(), &[0.7, 0.6]);
        assert_eq!(r.column(LineField::SRef).unwrap(), &[2.0 * 1e-21, 1e-21]);
    }

    #[test]
    fn mixing_follows_its_line() {
        let mut c = columns(vec![3.0, 1.0, 2.0]);
        let mixing = LineMixing::new(vec![250.0], vec![0.3, 0.1, 0.2], vec![3.0, 1.0, 2.0]);
        c.mixing = Some(mixing.unwrap());
        assert_eq!(c, c.clone());
        let lines = LineList::from_columns(c.clone()).unwrap();
        assert_eq!(lines.mixing().unwrap().y_values(), &[0.1, 0.2, 0.3]);
        assert_eq!(lines.mixing().unwrap().g_values(), &[1.0, 2.0, 3.0]);
        let s = lines.select(None, None, Some((1.5, 9.0)));
        assert_eq!(s.mixing().unwrap().y_values(), &[0.2, 0.3]);
        let s = lines
            .with_column(LineField::GammaAir, vec![0.05; 3])
            .unwrap();
        assert_eq!(s.mixing(), lines.mixing());
        let r = lines
            .with_column(LineField::Nu, vec![6.0, 5.0, 4.0])
            .unwrap();
        assert_eq!(r.mixing().unwrap().y_values(), &[0.3, 0.2, 0.1]);
        let mut unmixed = c.clone();
        unmixed.mixing = None;
        assert_ne!(lines, LineList::from_columns(unmixed).unwrap());
        c.mixing = Some(LineMixing::new(vec![250.0], vec![0.0; 2], vec![0.0; 2]).unwrap());
        let e = LineList::from_columns(c).unwrap_err().to_string();
        assert!(e.contains("it has 2 lines, expected 3"), "{e}");
    }

    #[test]
    fn select_edge_cases_select_nothing() {
        let lines = LineList::from_columns(columns(vec![1.0, 2.0, 3.0])).unwrap();
        assert!(lines.select(None, Some(&[]), None).is_empty());
        assert!(lines.select(None, None, Some((3.0, 1.0))).is_empty());
        assert!(lines.select(None, None, Some((f64::NAN, 3.0))).is_empty());
        assert!(lines.select(None, None, Some((1.0, f64::NAN))).is_empty());
        assert_eq!(lines.select(None, None, Some((2.0, 2.0))).len(), 1);
    }

    #[test]
    fn equality_treats_nan_as_equal_but_absent_differently() {
        let mut c = columns(vec![1.0, 2.0]);
        c.n_self = Some(vec![0.6, f64::NAN]);
        let lines = LineList::from_columns(c.clone()).unwrap();
        assert_eq!(lines, lines.clone());
        assert_eq!(c, c.clone());
        // A present all-NaN column is not an absent one.
        let mut all_nan = columns(vec![1.0, 2.0]);
        all_nan.n_self = Some(vec![f64::NAN; 2]);
        let absent = columns(vec![1.0, 2.0]);
        assert_ne!(all_nan, absent);
        assert_ne!(
            LineList::from_columns(all_nan).unwrap(),
            LineList::from_columns(absent).unwrap()
        );
        assert_ne!(
            lines,
            lines.with_column(LineField::NSelf, vec![0.6, 0.5]).unwrap()
        );
    }

    #[test]
    fn field_names_round_trip() {
        for f in LineField::ALL {
            assert_eq!(LineField::from_name(f.name()), Some(f));
        }
        assert_eq!(LineField::from_name("sw"), None);
        assert_eq!(LineField::ALL.iter().filter(|f| f.is_optional()).count(), 3);
    }
}
