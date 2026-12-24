//! Opt-in: read the user's own copy of the AER line files (e.g. sasktran2's
//! `database/aer_lines/aer_v_3.8.1/line_files_By_Molecule`). Set ABSRBRS_AER_LINES_DIR to that
//! directory; skipped otherwise (and never run in CI, since AER data is not redistributed).

use std::path::Path;

use absrbrs::io::read_aer;
use absrbrs::lines::LineField;

/// The records of a file, from its bytes: (those with S_ref = 0 or ν₀ ≤ 0, those kept, the kept
/// ones with mixing coefficients).
fn count(path: &Path) -> (usize, usize, usize) {
    let text = std::fs::read(path).unwrap();
    let mut records = text.split(|&b| b == b'\n').filter(|r| {
        let r = r.trim_ascii_end();
        !(r.is_empty() || r.starts_with(b">") || r.starts_with(b"%"))
    });
    let (mut skipped, mut kept, mut mixed) = (0, 0, 0);
    while let Some(r) = records.next() {
        let number = |at: std::ops::Range<usize>| -> f64 {
            let text = std::str::from_utf8(&r[at]).unwrap().trim();
            // Some of H₂'s have the form 1.234-123: not 0 in any case.
            text.parse().unwrap_or(1.0)
        };
        let flag = std::str::from_utf8(&r[98..100]).unwrap().trim().to_owned();
        let keep = number(15..25) != 0.0 && number(3..15) > 0.0;
        if flag.starts_with('-') {
            records.next().unwrap();
        }
        if keep {
            kept += 1;
            mixed += usize::from(flag == "-1");
        } else {
            skipped += 1;
        }
    }
    (skipped, kept, mixed)
}

#[test]
fn reads_local_aer_files() {
    let Ok(dir) = std::env::var("ABSRBRS_AER_LINES_DIR") else {
        eprintln!("skipped: set ABSRBRS_AER_LINES_DIR to AER's line_files_By_Molecule");
        return;
    };
    // <NN_MOL>/<NN_MOL>
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|name| Path::new(&dir).join(name).join(name).is_file())
        .collect();
    names.sort();
    assert!(!names.is_empty(), "no line files in {dir}");
    for name in names {
        let path = Path::new(&dir).join(&name).join(&name);
        let t = std::time::Instant::now();
        let lines = read_aer(&path).unwrap();
        let elapsed = t.elapsed();
        let nu = lines.column(LineField::Nu).unwrap();
        assert!(nu.windows(2).all(|w| w[0] <= w[1]));
        let (skipped, kept, flagged) = count(&path);
        let mixed = lines
            .mixing()
            .map_or(0, |m| (0..lines.len()).filter(|&i| m.is_mixed(i)).count());
        assert_eq!(lines.len(), kept, "{name}");
        assert!(mixed <= flagged, "{name}: {mixed} {flagged}");
        eprintln!(
            "{name}: {kept} lines in {elapsed:.2?}; skipped {skipped}; {flagged} with mixing \
             coefficients ({} of them zero)",
            flagged - mixed
        );
    }
}
