//! A reader for the numeric variables and text attributes of small netCDF files in the classic
//! format (CDF-1, and CDF-2 with 64-bit offsets), as the netCDF User's Guide specifies it: a
//! big-endian header with the dimensions, the attributes and the variables, then the data.
//!
//! netCDF-4 files are HDF5 files, which this does not read; `nccopy -k classic` converts them.

use std::path::Path;

use super::io_error;
use crate::{Error, Result};

/// The tags of the header's lists.
const DIMENSIONS: u32 = 0x0A;
const VARIABLES: u32 = 0x0B;
const ATTRIBUTES: u32 = 0x0C;
/// The types that [`Dataset::values`] reads, and that of text.
const CHAR: u32 = 2;
const FLOAT: u32 = 5;
const DOUBLE: u32 = 6;

/// The size in bytes of a value of the type `kind`, if it is one of the classic format's.
fn size_of(kind: u32) -> Option<usize> {
    match kind {
        1 | CHAR => Some(1),
        3 => Some(2),
        4 | FLOAT => Some(4),
        DOUBLE => Some(8),
        _ => None,
    }
}

/// One variable of the header.
struct Variable {
    name: String,
    /// The lengths of its dimensions (none for a scalar).
    shape: Vec<usize>,
    kind: u32,
    /// The offset of its data in the file.
    begin: usize,
}

/// Attributes that are text, with their names.
type Texts = Vec<(String, String)>;

/// The contents of a classic netCDF file.
pub(super) struct Dataset {
    path: String,
    bytes: Vec<u8>,
    /// The global attributes that are text.
    attributes: Texts,
    variables: Vec<Variable>,
}

/// A position in the header.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

/// What is wrong with a file, without its path.
type Parsed<T> = std::result::Result<T, String>;

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Parsed<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len());
        let end = end.ok_or("the file ends inside its header")?;
        let taken = &self.bytes[self.at..end];
        self.at = end;
        Ok(taken)
    }

    /// `n` bytes, and the padding to a multiple of 4.
    fn padded(&mut self, n: usize) -> Parsed<&'a [u8]> {
        let taken = self.take(n)?;
        self.take(n.wrapping_neg() % 4)?;
        Ok(taken)
    }

    fn u32(&mut self) -> Parsed<u32> {
        let b = self.take(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn length(&mut self) -> Parsed<usize> {
        usize::try_from(self.u32()?).map_err(|_| "a length is too large".to_owned())
    }

    fn name(&mut self) -> Parsed<String> {
        let n = self.length()?;
        Ok(String::from_utf8_lossy(self.padded(n)?).into_owned())
    }

    /// The number of items of the list `tag` that starts here (0 if it is absent).
    fn list(&mut self, tag: u32) -> Parsed<usize> {
        match (self.u32()?, self.length()?) {
            (0, 0) => Ok(0),
            (found, n) if found == tag => Ok(n),
            (found, _) => Err(format!("unexpected tag {found:#x} in its header")),
        }
    }

    /// The text attributes of the list that starts here.
    fn attributes(&mut self) -> Parsed<Texts> {
        let mut out = Vec::new();
        for _ in 0..self.list(ATTRIBUTES)? {
            let name = self.name()?;
            let (kind, n) = (self.u32()?, self.length()?);
            let size = size_of(kind).ok_or_else(|| format!("unknown type {kind}"))?;
            let value = self.padded(n.checked_mul(size).ok_or("an attribute is too long")?)?;
            if kind == CHAR {
                let text = String::from_utf8_lossy(value);
                out.push((name, text.trim_matches(['\0', ' ']).to_owned()));
            }
        }
        Ok(out)
    }
}

/// The global text attributes and the variables of the header of `bytes`.
fn header(bytes: &[u8]) -> Parsed<(Texts, Vec<Variable>)> {
    let mut c = Cursor { bytes, at: 0 };
    let wide = match bytes {
        [b'C', b'D', b'F', 1, ..] => false,
        [b'C', b'D', b'F', 2, ..] => true,
        [0x89, b'H', b'D', b'F', ..] => {
            return Err(
                "a netCDF-4 (HDF5) file, but only the classic netCDF format is read: \
                        convert it with `nccopy -k classic`"
                    .to_owned(),
            );
        }
        _ => return Err("not a netCDF file in the classic format".to_owned()),
    };
    c.at = 4;
    c.u32()?; // the number of records
    let mut dimensions = Vec::new();
    for _ in 0..c.list(DIMENSIONS)? {
        c.name()?;
        dimensions.push(c.length()?);
    }
    let attributes = c.attributes()?;
    let mut variables = Vec::new();
    for _ in 0..c.list(VARIABLES)? {
        let name = c.name()?;
        let mut shape = Vec::new();
        for _ in 0..c.length()? {
            let id = c.length()?;
            let n = dimensions
                .get(id)
                .ok_or("a variable has no such dimension")?;
            shape.push(*n);
        }
        c.attributes()?;
        let kind = c.u32()?;
        c.u32()?; // the size, which follows from the shape
        let begin = if wide {
            (u64::from(c.u32()?) << 32) | u64::from(c.u32()?)
        } else {
            u64::from(c.u32()?)
        };
        variables.push(Variable {
            name,
            shape,
            kind,
            begin: usize::try_from(begin).map_err(|_| "an offset is too large")?,
        });
    }
    Ok((attributes, variables))
}

impl Dataset {
    /// Reads the file `path`.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if the file cannot be read, and [`Error::Format`] if it is not a classic
    /// netCDF file, or its header is damaged.
    pub(super) fn read(path: &Path) -> Result<Dataset> {
        let shown = path.display().to_string();
        let bytes = std::fs::read(path).map_err(|e| io_error(&shown, &e))?;
        match header(&bytes) {
            Ok((attributes, variables)) => Ok(Dataset {
                path: shown,
                bytes,
                attributes,
                variables,
            }),
            Err(message) => Err(Error::Format {
                path: shown,
                message,
            }),
        }
    }

    /// The [`Error::Format`] for this file.
    pub(super) fn error(&self, message: String) -> Error {
        Error::Format {
            path: self.path.clone(),
            message,
        }
    }

    /// The global text attribute `name`.
    pub(super) fn text(&self, name: &str) -> Option<&str> {
        let found = self.attributes.iter().find(|(n, _)| n == name);
        found.map(|(_, text)| text.as_str())
    }

    /// The values of the floating-point variable `name` (one value for a scalar), in C order.
    ///
    /// # Errors
    ///
    /// [`Error::Format`] if there is no such variable, it is not of a floating-point type, it has
    /// the unlimited dimension (which this does not read), or the file ends before its data.
    pub(super) fn values(&self, name: &str) -> Result<Vec<f64>> {
        let v = self.variables.iter().find(|v| v.name == name);
        let v = v.ok_or_else(|| self.error(format!("no variable {name:?}")))?;
        if !matches!(v.kind, FLOAT | DOUBLE) {
            return Err(self.error(format!("the variable {name:?} is not floating-point")));
        }
        // The unlimited dimension has length 0 in the header.
        if v.shape.contains(&0) {
            return Err(self.error(format!("the variable {name:?} has the unlimited dimension")));
        }
        let size = if v.kind == FLOAT { 4 } else { 8 };
        let length = v
            .shape
            .iter()
            .try_fold(size, |n: usize, &d| n.checked_mul(d));
        let data = length
            .and_then(|n| v.begin.checked_add(n))
            .and_then(|end| self.bytes.get(v.begin..end))
            .ok_or_else(|| self.error(format!("the file ends before the end of {name:?}")))?;
        let value = |b: &[u8]| match *b {
            [a, b, c, d] => f64::from(f32::from_be_bytes([a, b, c, d])),
            [a, b, c, d, e, f, g, h] => f64::from_be_bytes([a, b, c, d, e, f, g, h]),
            _ => f64::NAN, // unreachable: the chunks have the size of the type
        };
        Ok(data.chunks_exact(size).map(value).collect())
    }
}
