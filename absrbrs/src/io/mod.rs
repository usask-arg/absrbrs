//! Readers for line files (HITRAN `.par` records, HAPI `.data`/`.header` caches, spec §5.6, and AER
//! line files), for the coefficients of the MT_CKD water-vapour continuum, for HITRAN's
//! collision-induced absorption and for the tabulated cross sections of HITRAN and LBLRTM.
//!
//! The readers of line files skip records with S_ref = 0 (as sasktran2 does) and records with ν₀ ≤ 0, which
//! a [`LineList`] cannot hold.

mod aer;
mod cia;
mod hapi;
mod hitran;
mod mt_ckd;
mod netcdf;
mod xsc;

pub use aer::read_aer;
pub use cia::read_hitran_cia;
pub use hapi::read_hapi;
pub use hitran::read_hitran_par;
pub use mt_ckd::{ForeignContinuum, read_mt_ckd_water};
pub use xsc::{read_hitran_xsc, read_lblrtm_xs};

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::lines::{LineColumns, LineList};
use crate::{Error, Result};
use hitran::FixedRecord;

/// The [`Error::Io`] for a failure on `path`.
fn io_error(path: &str, e: &std::io::Error) -> Error {
    Error::Io {
        path: path.to_owned(),
        kind: e.kind(),
        message: e.to_string(),
    }
}

/// Reads the non-blank lines of a text file one at a time into a reused buffer, without its
/// comments (if [`with_comments`](Self::with_comments) says what starts one).
struct Lines {
    reader: BufReader<File>,
    buffer: Vec<u8>,
    line_number: usize,
    path: String,
    comments: &'static [u8],
}

impl Lines {
    fn open(path: &Path) -> Result<Lines> {
        let shown = path.display().to_string();
        let file = File::open(path).map_err(|e| io_error(&shown, &e))?;
        Ok(Lines {
            reader: BufReader::with_capacity(1 << 16, file),
            buffer: Vec::with_capacity(512),
            line_number: 0,
            path: shown,
            comments: b"",
        })
    }

    /// Also skips the lines that start with one of the bytes `comments`, whatever else they
    /// hold.
    fn with_comments(mut self, comments: &'static [u8]) -> Lines {
        self.comments = comments;
        self
    }

    /// The next line that is not blank and not a comment, without its line ending (`\n` or
    /// `\r\n`), and its one-based line number.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if reading fails, and [`Error::Parse`] if the line is not ASCII or holds
    /// a carriage return that is not part of its line ending.
    fn next_line(&mut self) -> Result<Option<(usize, &str)>> {
        let len = loop {
            self.buffer.clear();
            let n = self
                .reader
                .read_until(b'\n', &mut self.buffer)
                .map_err(|e| io_error(&self.path, &e))?;
            if n == 0 {
                return Ok(None);
            }
            self.line_number += 1;
            let mut line = self.buffer.as_slice();
            if let Some(l) = line.strip_suffix(b"\n") {
                line = l.strip_suffix(b"\r").unwrap_or(l);
            }
            // Lines that are blank (or a lone `\r` at the end of the file) are skipped.
            let comment = line.first().is_some_and(|c| self.comments.contains(c));
            if !comment && !line.trim_ascii_end().is_empty() {
                break line.len();
            }
        };
        let line = &self.buffer[..len];
        if line.contains(&b'\r') {
            // Old Mac (CR-only) line endings would otherwise hide records inside one line.
            return Err(parse_error(
                &self.path,
                self.line_number,
                "contains a carriage return inside the line".into(),
            ));
        }
        if !line.is_ascii() {
            return Err(parse_error(
                &self.path,
                self.line_number,
                "contains non-ASCII bytes".into(),
            ));
        }
        // ASCII is valid UTF-8, so this cannot fail.
        let line = std::str::from_utf8(line)
            .map_err(|e| parse_error(&self.path, self.line_number, e.to_string()))?;
        Ok(Some((self.line_number, line)))
    }
}

/// The [`Error::Parse`] for line `line_number` of `path`.
fn parse_error(path: &str, line_number: usize, message: String) -> Error {
    Error::Parse {
        path: path.to_owned(),
        line_number,
        message,
    }
}

/// Collects kept records into [`LineColumns`].
struct Builder {
    columns: LineColumns,
}

impl Builder {
    /// `optional` says which of n_self, δ_self and δ′_air have columns.
    fn new(optional: [bool; 3]) -> Builder {
        let column = |present: bool| present.then(Vec::new);
        Builder {
            columns: LineColumns {
                n_self: column(optional[0]),
                delta_self: column(optional[1]),
                deltap_air: column(optional[2]),
                ..LineColumns::default()
            },
        }
    }

    /// Appends a record and its n_self, δ_self and δ′_air (NaN when absent; ignored for a
    /// field without a column).
    fn push(&mut self, r: &FixedRecord, optional: [f64; 3]) {
        let c = &mut self.columns;
        c.molecule.push(r.molecule);
        c.isotopologue.push(r.isotopologue);
        c.nu.push(r.nu);
        c.s_ref.push(r.s_ref);
        c.e_lower.push(r.e_lower);
        c.gamma_air.push(r.gamma_air);
        c.gamma_self.push(r.gamma_self);
        c.n_air.push(r.n_air);
        c.delta_air.push(r.delta_air);
        for (column, value) in [&mut c.n_self, &mut c.delta_self, &mut c.deltap_air]
            .into_iter()
            .zip(optional)
        {
            if let Some(column) = column {
                column.push(value);
            }
        }
    }

    fn finish(self) -> Result<LineList> {
        LineList::from_columns(self.columns)
    }
}
