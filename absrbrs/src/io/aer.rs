//! AER line files (the line database of LBLRTM, v3.8.1 and v3.9): HITRAN's fields in 100-byte records,
//! with first-order line-mixing coefficients in a second record for the lines that have them.

use std::ops::Range;
use std::path::Path;

use super::hitran::{FixedLayout, FixedRecord, float, parse_fixed};
use super::{Builder, Lines, parse_error};
use crate::Result;
use crate::lines::{LineList, LineMixing};

/// The length of a record, and of the coefficients' record after it.
const RECORD_LEN: usize = 100;

/// Where a record holds its flag; a negative one announces a second record.
const FLAG: Range<usize> = 98..100;

/// The temperatures of the coefficients, K.
const TEMPERATURES: [f64; 4] = [200.0, 250.0, 296.0, 340.0];

/// Where the second record holds Y and G at each of [`TEMPERATURES`]. The first field starts at
/// byte 2: its first byte is the sign.
const COEFFICIENTS: [(Range<usize>, Range<usize>); 4] = [
    (2..15, 15..26),
    (26..39, 39..50),
    (50..63, 63..74),
    (74..87, 87..98),
];

/// Below this, E″ is an estimate that AER marks with a minus sign (−1 itself means "unknown").
const ESTIMATED_BELOW: f64 = -1.001;

/// What the second record of a line holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Second {
    /// Y and G (flag −1).
    Mixing,
    /// Coefficients that scale the width (flag −3), which are not used.
    WidthScaling,
}

fn check_length(record: &str) -> std::result::Result<(), String> {
    if record.len() < RECORD_LEN {
        return Err(format!(
            "record is {} bytes; AER records are {RECORD_LEN}",
            record.len()
        ));
    }
    Ok(())
}

/// The fields of a line's first record, and what its second one holds (if it has one).
fn parse_record(record: &str) -> std::result::Result<(FixedRecord, Option<Second>), String> {
    check_length(record)?;
    let mut fields = parse_fixed(record, &FixedLayout::HITRAN)?;
    if fields.e_lower < ESTIMATED_BELOW {
        fields.e_lower = -fields.e_lower;
    }
    let second = match record[FLAG].trim() {
        "-1" => Some(Second::Mixing),
        "-3" => Some(Second::WidthScaling),
        flag if flag.starts_with('-') => {
            return Err(format!("unknown flag {flag:?} (expected -1 or -3)"));
        }
        _ => None,
    };
    Ok((fields, second))
}

/// Y and G at each of [`TEMPERATURES`] from a line's second record.
fn parse_coefficients(record: &str) -> std::result::Result<([f64; 4], [f64; 4]), String> {
    let (mut y, mut g) = ([0.0; 4], [0.0; 4]);
    for (i, (y_at, g_at)) in COEFFICIENTS.iter().enumerate() {
        let t = TEMPERATURES[i];
        y[i] = float(record, y_at, &format!("Y at {t} K"))?;
        g[i] = float(record, g_at, &format!("G at {t} K"))?;
    }
    Ok((y, g))
}

/// Reads an AER line file, such as `line_files_By_Molecule/02_CO2/02_CO2` of the AER line
/// database, v3.8.1 and v3.9 (`doi:10.5281/zenodo.3837549`), with its first-order line-mixing
/// coefficients ([`LineList::mixing`], `None` if no line of the file has any).
///
/// - Records with S_ref = 0 or ν₀ ≤ 0 are skipped, with their coefficients. Lines that start
///   with `>` or `%` are comments. The optional fields (n_self, δ_self, δ′_air) are absent.
/// - A lower-state energy below −1.001 cm⁻¹ is an estimate marked by its sign: it is read as
///   −E″, as LBLRTM does. (−1 means "unknown", and is kept.)
/// - The coefficients of a line with the flag −3 scale its width instead of mixing it (one O₂
///   line at 10⁻⁵ cm⁻¹, for the microwave). They are ignored, and the line is an ordinary one.
///
/// AER licenses these files for scientific and research purposes only, and not for use in a
/// commercial product without its written consent: see the `LICENSE` file that comes with them.
/// This crate's licence does not cover them.
///
/// # Errors
///
/// - [`Error::Io`](crate::Error::Io) if the file cannot be read;
/// - [`Error::Parse`](crate::Error::Parse), with the line number, if a record is not ASCII,
///   holds a stray carriage return, is shorter than 100 bytes, has a field that does not parse
///   (or is not finite), has a negative S_ref or half-width, or has a negative flag other than
///   −1 and −3, or if the record with a line's coefficients is missing.
///
/// Numbers may also take the Fortran forms `1.5D-03` and `1.234-123` (for `1.234E-123`).
pub fn read_aer(path: impl AsRef<Path>) -> Result<LineList> {
    let mut lines = Lines::open(path.as_ref())?.with_comments(b">%");
    let path = lines.path.clone();
    let mut builder = Builder::new([false; 3]);
    let (mut y, mut g) = (Vec::new(), Vec::new());
    let mut any = false;
    while let Some((line_number, record)) = lines.next_line()? {
        let bad = |message| parse_error(&path, line_number, message);
        let (fields, second) = parse_record(record).map_err(bad)?;
        let keep = fields.keep().map_err(bad)?;
        let (mut yi, mut gi) = ([0.0; 4], [0.0; 4]);
        if let Some(second) = second {
            let Some((line_number, record)) = lines.next_line()? else {
                return Err(bad(
                    "its flag announces a second record, but the file ends".to_owned()
                ));
            };
            let bad = |message| parse_error(&path, line_number, message);
            check_length(record).map_err(bad)?;
            if second == Second::Mixing {
                any = true;
                (yi, gi) = parse_coefficients(record).map_err(bad)?;
            }
        }
        if keep {
            builder.push(&fields, [f64::NAN; 3]);
            y.extend(yi);
            g.extend(gi);
        }
    }
    if any {
        builder.columns.mixing = Some(LineMixing::new(TEMPERATURES.to_vec(), y, g)?);
    }
    builder.finish()
}
