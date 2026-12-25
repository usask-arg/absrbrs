//! The reader for HITRAN's collision-induced absorption files.

use std::path::Path;

use super::{Lines, parse_error};
use crate::Result;
use crate::continuum::{CiaDataSet, CollisionInducedAbsorption};

/// Data sets of one band on the same grid whose temperatures are closer than this (K) are averaged.
const SAME_TEMPERATURE: f64 = 1.0;

/// Reads the collision-induced absorption by a pair of molecules from a HITRAN `.cia` file
/// (<https://hitran.org/cia/>), such as `O2-O2_2024.cia`.
///
/// The file is a list of data sets, each for a band and a temperature: a header of 100 characters
/// (the pair, the first and last wavenumber, the number of points, the temperature, the largest
/// coefficient, the resolution, a comment and the number of the reference), then one line per
/// point with the wavenumber (cm⁻¹) and the coefficient (cm⁵ molecule⁻²); further columns are ignored.
///
/// The file does not say which data sets belong together, so:
///
/// - Data sets are of one band if they share at least half of the shorter one's range. Those from
///   different references are combined if their temperatures do not interleave, as for N₂–N₂ from
///   1850 to 3000 cm⁻¹ (one source below 273 K, another above 300 K).
/// - If they do interleave, they are two measurements of the same absorption, and where both have
///   data the later one in the file is used, as for O₂–O₂ above 20 000 cm⁻¹. HITRAN's description of
///   the files (`CIA_Readme_2024.pdf`, table 1) recommends the same.
/// - Data sets of a band on the same grid less than 1 K apart are replaced by their mean, at the
///   mean temperature. (O₂–O₂ has two pairs 0.2 and 0.3 K apart from 1150 to 1950 cm⁻¹; the
///   temperature derivative between them would be that of their noise.)
///
/// HITRAN's files `*-air` hold the absorption with air as the partner, with the VMR of O₂ and N₂
/// together, and must not be added to those of the same molecule with O₂ or N₂.
///
/// HITRAN states no licence for the files. This crate does not contain them; cite HITRAN and the
/// sources that it names when you use them.
///
/// # Errors
///
/// - [`Error::Io`](crate::Error::Io) if the file cannot be read;
/// - [`Error::Parse`](crate::Error::Parse), with the line number, if a header or a point does not
///   parse, a data set is incomplete or invalid ([`CollisionInducedAbsorption::new`]), the pairs of the
///   headers differ, or a band has two data sets for one temperature from the same reference (as in
///   some H₂ files, for different ratios of ortho- to para-hydrogen).
pub fn read_hitran_cia(path: impl AsRef<Path>) -> Result<CollisionInducedAbsorption> {
    let mut lines = Lines::open(path.as_ref())?;
    let path = lines.path.clone();
    let mut pair: Option<String> = None;
    let mut bands: Vec<Band> = Vec::new();
    while let Some((line_number, line)) = lines.next_line()? {
        let error = |message: String| parse_error(&path, line_number, message);
        let header = Header::parse(line).map_err(error)?;
        match &pair {
            None => pair = Some(header.pair.clone()),
            Some(pair) if *pair == header.pair => (),
            Some(pair) => {
                return Err(error(format!(
                    "a data set of {:?} in a file of {pair:?}",
                    header.pair
                )));
            }
        }
        let set = points(&mut lines, &path, line_number, &header)?;
        // One data set at a time, so that an error has its line.
        CollisionInducedAbsorption::new(vec![vec![set.clone()]]).map_err(|e| error(invalid(&e)))?;
        add(&mut bands, header.reference, set).map_err(error)?;
    }
    let Some(pair) = pair else {
        return Err(parse_error(&path, lines.line_number, "no data sets".into()));
    };
    let bands = bands.into_iter().map(Band::merged).collect();
    CollisionInducedAbsorption::new(bands)
        .map(|cia| cia.with_pair(pair))
        .map_err(|e| parse_error(&path, lines.line_number, invalid(&e)))
}

/// The message of an [`Error::InvalidInput`](crate::Error::InvalidInput) about a data set, without
/// the numbers that `new` gave it.
fn invalid(error: &crate::Error) -> String {
    let text = error.to_string();
    let message = text.strip_prefix("invalid input: ").unwrap_or(&text);
    let message = message.strip_prefix("band 0, data set 0: ");
    message.unwrap_or(&text).to_owned()
}

/// The parts of a header that are used.
struct Header {
    pair: String,
    n: usize,
    temperature: f64,
    /// The number of the reference (empty if the header ends before it).
    reference: String,
}

impl Header {
    fn parse(line: &str) -> std::result::Result<Header, String> {
        // The widths: 20 (pair), 10 and 10 (range), 7 (points), 7 (temperature), 10 (largest
        // coefficient), 6 (resolution), 27 (comment) and 3 (reference).
        if line.len() < 54 {
            return Err(format!(
                "expected the header of a data set, of 100 characters, not {}",
                line.len()
            ));
        }
        let (n, temperature) = (line[40..47].trim(), line[47..54].trim());
        Ok(Header {
            pair: line[..20].trim().to_owned(),
            n: n.parse()
                .map_err(|_| format!("the number of points {n:?} is not a number"))?,
            temperature: temperature
                .parse()
                .map_err(|_| format!("the temperature {temperature:?} is not a number"))?,
            reference: line.get(97..).unwrap_or("").trim().to_owned(),
        })
    }
}

/// The points of the data set whose header is at `line_number`.
fn points(
    lines: &mut Lines,
    path: &str,
    line_number: usize,
    header: &Header,
) -> Result<CiaDataSet> {
    let mut set = CiaDataSet {
        temperature: header.temperature,
        ..CiaDataSet::default()
    };
    for i in 0..header.n {
        let Some((at, line)) = lines.next_line()? else {
            let n = header.n;
            let message = format!("the file ends after {i} of the {n} points of this data set");
            return Err(parse_error(path, line_number, message));
        };
        let mut fields = line.split_ascii_whitespace();
        for (name, column) in [
            ("wavenumber", &mut set.wavenumber),
            ("coefficient", &mut set.coefficient),
        ] {
            let field = fields.next().unwrap_or("");
            let value = field.parse().map_err(|_| {
                parse_error(path, at, format!("the {name} {field:?} is not a number"))
            })?;
            column.push(value);
        }
    }
    Ok(set)
}

/// Data sets of one band, with their references.
struct Band(Vec<(String, CiaDataSet)>);

impl Band {
    /// The first and the last wavenumber of the data sets.
    fn range(&self) -> (f64, f64) {
        self.0
            .iter()
            .map(|(_, s)| range(s))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |a, b| {
                (a.0.min(b.0), a.1.max(b.1))
            })
    }

    /// Whether `set` covers at least half of this band, or lies in it by at least half.
    fn overlaps(&self, set: &CiaDataSet) -> bool {
        let (a, b) = (self.range(), range(set));
        let shared = a.1.min(b.1) - a.0.max(b.0);
        shared >= 0.5 * (a.1 - a.0).min(b.1 - b.0)
    }

    /// Whether the temperature `t` is between those of the data sets of another reference than
    /// `reference`.
    fn interleaves(&self, reference: &str, t: f64) -> bool {
        self.0.iter().any(|(r, a)| {
            r != reference
                && a.temperature <= t
                && self.0.iter().any(|(s, b)| s == r && t <= b.temperature)
        })
    }

    /// The data sets by temperature, those that are closely spaced on the same grid averaged.
    fn merged(self) -> Vec<CiaDataSet> {
        let mut sets: Vec<CiaDataSet> = self.0.into_iter().map(|(_, set)| set).collect();
        sets.sort_by(|a, b| a.temperature.total_cmp(&b.temperature));
        let same = |a: &CiaDataSet, b: &CiaDataSet| {
            b.temperature - a.temperature < SAME_TEMPERATURE && a.wavenumber == b.wavenumber
        };
        sets.chunk_by(same)
            .map(|group| {
                let mean = |of: &dyn Fn(&CiaDataSet) -> f64| {
                    group.iter().map(of).sum::<f64>() / group.len() as f64
                };
                let n = group[0].wavenumber.len();
                CiaDataSet {
                    temperature: mean(&|s| s.temperature),
                    wavenumber: group[0].wavenumber.clone(),
                    coefficient: (0..n).map(|i| mean(&|s| s.coefficient[i])).collect(),
                }
            })
            .collect()
    }
}

fn range(set: &CiaDataSet) -> (f64, f64) {
    let nu = &set.wavenumber;
    (nu[0], nu[nu.len() - 1])
}

/// Adds a data set to the last band that it belongs to, or as a new band.
fn add(
    bands: &mut Vec<Band>,
    reference: String,
    set: CiaDataSet,
) -> std::result::Result<(), String> {
    let t = set.temperature;
    let band = bands
        .iter_mut()
        .rev()
        .find(|b| b.overlaps(&set) && !b.interleaves(&reference, t));
    match band {
        None => bands.push(Band(vec![(reference, set)])),
        Some(band) if band.0.iter().any(|(_, s)| s.temperature == t) => {
            return Err(format!(
                "a second data set at {t} K for the same band and from the same reference: the file has \
                 variants of the band, and this reader cannot choose between them"
            ));
        }
        Some(band) => band.0.push((reference, set)),
    }
    Ok(())
}
