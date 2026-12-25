//! The readers for tabulated cross sections: HITRAN's `.xsc` files and LBLRTM's tables.

use std::path::Path;

use super::{Lines, parse_error};
use crate::tabulated::{CrossSectionDataSet, CrossSectionTable, TORR};
use crate::{Error, Result};

/// Data sets whose temperatures are closer than this (K) are taken as measured at the same one.
const SAME_TEMPERATURE: f64 = 3.0;

/// The broadener of a data set whose header leaves it blank.
const PURE: &str = "self";

/// Reads the cross sections of a molecule from HITRAN `.xsc` files (<https://hitran.org/xsc/>).
///
/// A file has one data set or several, each at a temperature and a pressure: a header of 100
/// characters (molecule, first and last wavenumber, number of points, temperature, pressure in torr,
/// largest cross section, resolution, common name, broadener and number of the reference), then the
/// cross sections (cm² per molecule) at evenly spaced wavenumbers, ten per line. HITRANonline gives
/// one file per data set, so `paths` are usually those of a whole series.
///
/// The data sets of all files are sorted into bands: two are of one band if they share at least half
/// of the shorter one's range. In a band, data sets whose temperatures are less than 3 K from the
/// next are taken as measured at the same temperature, their mean, since a series that is meant to be
/// at 202 K has data at 202.3 and 202.4 K; but not if two of them have the same pressure.
///
/// # Choosing the data
///
/// HITRAN can have several experiments for a band, and several broadeners. The data sets used
/// together are interpolated as one series, so absrbrs does not mix them unasked: if a band has more
/// than one broadener or reference, reading it is an error, whose message names them. `broadeners`
/// (`"air"`, `"N2"`, ..., and `"self"` where the header is blank, which HITRAN has for the pure gas)
/// and `references` (the numbers in the headers; 0 where it is blank) then say which data sets to
/// use. Those with any of the given ones are used together, and the others are left out. An empty
/// slice stands for no choice. For example, `["self", "air"]` joins a series in air with one of the
/// pure gas at a low pressure, listed at 0 torr.
///
/// To use one experiment inside its band and another elsewhere, read each by itself and join the
/// [`bands`](CrossSectionTable::bands) with [`CrossSectionTable::new`], in which later bands replace
/// earlier ones.
///
/// HITRAN states no licence for the files. This crate does not contain them; cite HITRAN and the
/// sources that it names when you use them.
///
/// # Errors
///
/// - [`Error::Io`] if a file cannot be read;
/// - [`Error::Parse`], with the line number, if a header or a value does not parse, a data set is
///   incomplete or invalid ([`CrossSectionTable::new`]), or it is of another molecule than the first;
/// - [`Error::InvalidInput`] if `paths` is empty, no data set has the broadeners and references
///   asked for, a band has several and none was asked for, or two data sets of a band have the same
///   temperature and pressure.
pub fn read_hitran_xsc<P: AsRef<Path>>(
    paths: &[P],
    broadeners: &[&str],
    references: &[u32],
) -> Result<CrossSectionTable> {
    let mut sets: Vec<Measured> = Vec::new();
    for path in paths {
        let mut lines = Lines::open(path.as_ref())?;
        let before = sets.len();
        while let Some(set) = data_set(&mut lines, Header::hitran)? {
            if let Some(first) = sets.first().filter(|s| s.molecule != set.molecule) {
                let message = format!(
                    "a data set of {:?}, after those of {:?}",
                    set.molecule, first.molecule
                );
                return Err(parse_error(&lines.path, set.line, message));
            }
            sets.push(set);
        }
        if sets.len() == before {
            return Err(parse_error(
                &lines.path,
                lines.line_number,
                "no data sets".into(),
            ));
        }
    }
    let Some(molecule) = sets.first().map(|s| s.molecule.clone()) else {
        return Err(Error::InvalidInput("there are no files".into()));
    };
    let found = [listed(&sets, broadener), listed(&sets, reference)];
    sets.retain(|s| {
        let named = |b: &&str| b.eq_ignore_ascii_case(&s.broadener);
        (broadeners.is_empty() || broadeners.iter().any(named))
            && (references.is_empty() || references.contains(&s.reference))
    });
    if sets.is_empty() {
        let [broadeners, references] = found;
        return Err(Error::InvalidInput(format!(
            "no data set has the broadener and the reference asked for: the files have the \
             broadeners {broadeners} and the references {references}"
        )));
    }
    let bands = bands(sets);
    for band in &bands {
        let several: [(&str, bool, String); 2] = [
            (
                "broadener",
                broadeners.is_empty() && band.iter().any(|s| s.broadener != band[0].broadener),
                listed(band, broadener),
            ),
            (
                "reference",
                references.is_empty() && band.iter().any(|s| s.reference != band[0].reference),
                listed(band, reference),
            ),
        ];
        for (what, several, all) in several {
            if several {
                let (first, last) = range_of(band);
                return Err(Error::InvalidInput(format!(
                    "the files have data sets with more than one {what} from {first} to {last} \
                     cm⁻¹: {all}. Say which to use; those named are used together"
                )));
            }
        }
    }
    table(bands, molecule)
}

/// Reads the cross sections of a molecule from LBLRTM's tables: `index` is the file `FSCDXS`, and
/// the tables are where it says, relative to its own directory (`xs/`). `molecule` is the name in the
/// index, such as `"F11"` or `"CCL4"`, in either case.
///
/// The index has a row for each band of a molecule and names one file for each temperature. The
/// data sets are read as [`read_hitran_xsc`] does, with the ranges in the files' headers, and
/// sorted into bands in the same way.
///
/// The tables are a part of LBLRTM, which AER licenses for scientific and research purposes only, and not
/// for use in a commercial product without its written consent. This crate does not contain them, and its
/// licence does not cover them. Most were measured at a low pressure, and are broadened for a higher one,
/// as LBLRTM does; see [`CrossSectionTable::with_broadening`].
///
/// # Errors
///
/// - [`Error::Io`] if the index or a table cannot be read;
/// - [`Error::Parse`] if the index has a row for the molecule without files, or as for
///   [`read_hitran_xsc`];
/// - [`Error::InvalidInput`] if the index does not have the molecule, or two data sets of a band
///   have the same temperature and pressure.
pub fn read_lblrtm_xs(index: impl AsRef<Path>, molecule: &str) -> Result<CrossSectionTable> {
    let index = index.as_ref();
    let mut lines = Lines::open(index)?;
    let directory = index.parent().unwrap_or(Path::new(""));
    let mut sets: Vec<Measured> = Vec::new();
    let mut known: Vec<String> = Vec::new();
    // The first line has the titles of the columns.
    lines.next_line()?;
    while let Some((line_number, line)) = lines.next_line()? {
        let name = line.split_ascii_whitespace().next().unwrap_or("");
        if !name.eq_ignore_ascii_case(molecule) {
            if !known.iter().any(|k| k == name) {
                known.push(name.to_owned());
            }
            continue;
        }
        let names = files(line);
        if names.is_empty() {
            let message = format!("no files for {name}");
            return Err(parse_error(&lines.path, line_number, message));
        }
        for name in names {
            let mut table = Lines::open(&directory.join(name))?;
            // LBLRTM uses the first data set of a file only.
            let Some(set) = data_set(&mut table, Header::lblrtm)? else {
                return Err(parse_error(&table.path, 0, "no data sets".into()));
            };
            sets.push(set);
        }
    }
    let Some(first) = sets.first() else {
        return Err(Error::InvalidInput(format!(
            "{} does not have the molecule {molecule:?}: it has {}",
            index.display(),
            known.join(", ")
        )));
    };
    let molecule = first.molecule.clone();
    table(bands(sets), molecule)
}

/// The files of a row of `FSCDXS`: up to six names of up to ten characters after column 60, which
/// may touch.
fn files(line: &str) -> Vec<String> {
    let n = line.get(40..45).and_then(|n| n.trim().parse().ok());
    let names = (0..n.unwrap_or(0)).map_while(|i| {
        let start = 60 + 10 * i;
        line.get(start..line.len().min(start + 10))
    });
    names
        .map(|name| name.trim().to_owned())
        .filter(|name| !name.is_empty())
        .collect()
}

/// The table with the data sets `bands`.
fn table(bands: Vec<Vec<Measured>>, molecule: String) -> Result<CrossSectionTable> {
    let bands = bands.into_iter().map(same_temperatures).collect();
    CrossSectionTable::new(bands).map(|table| table.with_molecule(molecule))
}

/// A data set, with what its header says about it.
struct Measured {
    molecule: String,
    broadener: String,
    reference: u32,
    /// The line of its header.
    line: usize,
    data: CrossSectionDataSet,
}

fn broadener(set: &Measured) -> String {
    set.broadener.clone()
}

fn reference(set: &Measured) -> String {
    set.reference.to_string()
}

/// The different values of `of` in `sets`, in the order of their first appearance.
fn listed(sets: &[Measured], of: impl Fn(&Measured) -> String) -> String {
    let mut values: Vec<String> = Vec::new();
    for value in sets.iter().map(of) {
        if !values.contains(&value) {
            values.push(value);
        }
    }
    values.join(", ")
}

/// The first and the last wavenumber of `sets`.
fn range_of(sets: &[Measured]) -> (f64, f64) {
    sets.iter()
        .map(|s| {
            (
                s.data.wavenumber[0],
                s.data.wavenumber[s.data.wavenumber.len() - 1],
            )
        })
        .fold((f64::INFINITY, f64::NEG_INFINITY), |a, b| {
            (a.0.min(b.0), a.1.max(b.1))
        })
}

/// Sorts data sets into bands, by increasing wavenumber: each is added to a band with which it shares
/// at least half of the shorter range, or is a new one. The widest come first, so that the result does
/// not depend on the order of the files.
fn bands(mut sets: Vec<Measured>) -> Vec<Vec<Measured>> {
    let ends = |s: &Measured| range_of(std::slice::from_ref(s));
    sets.sort_by(|a, b| {
        let (a, b) = (ends(a), ends(b));
        (b.1 - b.0)
            .total_cmp(&(a.1 - a.0))
            .then_with(|| a.0.total_cmp(&b.0))
    });
    let mut bands: Vec<Vec<Measured>> = Vec::new();
    for set in sets {
        let b = ends(&set);
        let band = bands.iter_mut().find(|band| {
            let a = range_of(band);
            let shared = a.1.min(b.1) - a.0.max(b.0);
            shared >= 0.5 * (a.1 - a.0).min(b.1 - b.0)
        });
        match band {
            Some(band) => band.push(set),
            None => bands.push(vec![set]),
        }
    }
    bands.sort_by(|a, b| range_of(a).0.total_cmp(&range_of(b).0));
    bands
}

/// The data sets of a band, with their mean temperature for those that are close to each other and
/// have different pressures.
fn same_temperatures(band: Vec<Measured>) -> Vec<CrossSectionDataSet> {
    let mut sets: Vec<CrossSectionDataSet> = band.into_iter().map(|s| s.data).collect();
    sets.sort_by(|a, b| a.temperature.total_cmp(&b.temperature));
    let close = |a: &CrossSectionDataSet, b: &CrossSectionDataSet| {
        b.temperature - a.temperature < SAME_TEMPERATURE
    };
    for group in sets.chunk_by_mut(close) {
        let mut pressures: Vec<f64> = group.iter().map(|s| s.pressure).collect();
        pressures.sort_by(f64::total_cmp);
        if group[0].temperature == group[group.len() - 1].temperature
            || pressures.windows(2).any(|w| w[0] == w[1])
        {
            continue;
        }
        let mean = group.iter().map(|s| s.temperature).sum::<f64>() / group.len() as f64;
        for set in group {
            set.temperature = mean;
        }
    }
    sets
}

/// The header of a data set.
#[derive(Debug, PartialEq)]
struct Header {
    molecule: String,
    first: f64,
    last: f64,
    n: usize,
    temperature: f64,
    /// In torr.
    pressure: f64,
    broadener: String,
    reference: u32,
}

impl Header {
    /// HITRAN's header: fields of 20 (molecule), 10 and 10 (range), 7 (points), 7 (temperature), 6
    /// (pressure), 10 (largest cross section), 5 (resolution), 15 (common name), 4 (not used), 3
    /// (broadener) and 3 (reference) characters.
    fn hitran(line: &str) -> std::result::Result<Header, String> {
        if line.len() < 60 {
            return Err(format!(
                "expected the header of a data set, of 100 characters, not {}",
                line.len()
            ));
        }
        let (broadener, reference) = source(line);
        Ok(Header {
            molecule: line[..20].trim().to_owned(),
            first: number("first wavenumber in the header", &line[20..30])?,
            last: number("last wavenumber in the header", &line[30..40])?,
            n: number("number of points in the header", &line[40..47])?,
            temperature: number("temperature in the header", &line[47..54])?,
            pressure: number("pressure in the header", &line[54..60])?,
            broadener,
            reference,
        })
    }

    /// The header of LBLRTM's tables, or HITRAN's, which a few of them have. LBLRTM's has 10
    /// characters each for the molecule and the range, which can touch; the number of points, the
    /// temperature and the pressure follow, not always in the same columns.
    fn lblrtm(line: &str) -> std::result::Result<Header, String> {
        let own = || {
            // A name of more than ten characters takes some of the next field's.
            let (name, first) = match line.get(10..20)?.trim().rsplit_once(' ') {
                Some((_, first)) => (line[..20].trim_end().strip_suffix(first)?, first),
                None => (&line[..10], line[10..20].trim()),
            };
            let mut rest = line.get(30..)?.split_ascii_whitespace();
            Some(Header {
                molecule: name.trim().to_owned(),
                first: first.parse().ok()?,
                last: line.get(20..30)?.trim().parse().ok()?,
                n: rest.next()?.parse().ok()?,
                temperature: rest.next()?.parse().ok()?,
                pressure: rest.next()?.parse().ok()?,
                broadener: String::new(),
                reference: 0,
            })
        };
        match own() {
            Some(header) => Ok(header),
            None => Header::hitran(line)
                .map_err(|_| "expected the header of a data set, of LBLRTM or HITRAN".to_owned()),
        }
    }
}

/// The broadener and the reference at the end of HITRAN's header, counted from its end, since a
/// resolution with too many digits shifts them.
fn source(line: &str) -> (String, u32) {
    let line = line.trim_end();
    // The header ends with the common name.
    if line.len() <= 94 {
        return (PURE.to_owned(), 0);
    }
    let end = line.len();
    let (broadener, reference) = match line[end - 3..].trim().parse() {
        Ok(reference) => (line[end - 6..end - 3].trim(), reference),
        Err(_) => (line[end - 3..].trim(), 0),
    };
    let broadener = if broadener.is_empty() {
        PURE
    } else {
        broadener
    };
    (broadener.to_owned(), reference)
}

fn number<T: std::str::FromStr>(name: &str, field: &str) -> std::result::Result<T, String> {
    let field = field.trim();
    field
        .parse()
        .map_err(|_| format!("the {name}, {field:?}, is not a number"))
}

/// The next data set of a file, or `None` at its end.
fn data_set(
    lines: &mut Lines,
    parse: impl Fn(&str) -> std::result::Result<Header, String>,
) -> Result<Option<Measured>> {
    let path = lines.path.clone();
    let Some((at, line)) = lines.next_line()? else {
        return Ok(None);
    };
    if line.trim() == "\u{1a}" {
        // The mark that DOS puts at the end of a text file.
        return Ok(None);
    }
    let error = |message: String| parse_error(&path, at, message);
    let header = parse(line).map_err(error)?;
    let (n, first, last) = (header.n, header.first, header.last);
    let mut cross_section = Vec::new();
    while cross_section.len() < n {
        let read = cross_section.len();
        let Some((at, line)) = lines.next_line()? else {
            return Err(error(format!(
                "the file ends after {read} of the {n} values of this data set"
            )));
        };
        // Ten values of ten characters, which can touch. What follows the last one is no data.
        for i in 0..(n - read).min(10) {
            let field = line.get(10 * i..line.len().min(10 * i + 10)).unwrap_or("");
            let value = number("cross section", field).map_err(|e| parse_error(&path, at, e))?;
            cross_section.push(value);
        }
    }
    let step = (last - first) / (n.max(2) - 1) as f64;
    let mut wavenumber: Vec<f64> = (0..n).map(|i| first + i as f64 * step).collect();
    if let Some(end) = wavenumber.last_mut() {
        *end = last;
    }
    let data = CrossSectionDataSet {
        temperature: header.temperature,
        pressure: header.pressure * TORR,
        wavenumber,
        cross_section,
    };
    // One data set at a time, so that an error has its line.
    CrossSectionTable::new(vec![vec![data.clone()]]).map_err(|e| {
        let text = e.to_string();
        let message = text.strip_prefix("invalid input: band 0, data set 0: ");
        error(message.unwrap_or(&text).to_owned())
    })?;
    Ok(Some(Measured {
        molecule: header.molecule,
        broadener: header.broadener,
        reference: header.reference,
        line: at,
        data,
    }))
}
