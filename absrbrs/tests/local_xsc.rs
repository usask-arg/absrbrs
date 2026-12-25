//! Opt-in: read the user's own copies of the tabulated cross sections of HITRAN
//! (<https://hitran.org/xsc/>) and LBLRTM. Set ABSRBRS_HITRAN_XSC_DIR to a directory with `.xsc` files
//! and ABSRBRS_LBLRTM_XS to LBLRTM's index `FSCDXS`; skipped otherwise (and never run in CI: HITRAN
//! states no licence for its files, and LBLRTM's are for research use only).

use absrbrs::Condition;
use absrbrs::io::{read_hitran_xsc, read_lblrtm_xs};
use absrbrs::tabulated::CrossSectionTable;

/// Prints the bands, and checks that σ at the data sets of the last one, which is nowhere replaced, is
/// theirs.
fn check(table: &CrossSectionTable) {
    for band in table.bands() {
        let first = band.iter().map(|s| s.wavenumber[0]);
        let last = band.iter().map(|s| s.wavenumber[s.wavenumber.len() - 1]);
        println!(
            "  {:10.3} to {:10.3} cm⁻¹: {:3} data sets, {:.1} to {:.1} K",
            first.fold(f64::INFINITY, f64::min),
            last.fold(0.0, f64::max),
            band.len(),
            band[0].temperature,
            band[band.len() - 1].temperature
        );
    }
    for set in table.bands().last().unwrap() {
        let condition = [Condition::new(set.temperature, set.pressure, 0.0)];
        let mut sigma = vec![0.0; set.wavenumber.len()];
        table
            .cross_section(&set.wavenumber, &condition, &mut sigma, None)
            .unwrap();
        for (s, k) in sigma.iter().zip(&set.cross_section) {
            assert!((s - 1e-4 * k).abs() <= 1e-15 * 1e-4 * k.abs());
        }
    }
}

#[test]
fn reads_local_hitran_files() {
    let Ok(dir) = std::env::var("ABSRBRS_HITRAN_XSC_DIR") else {
        eprintln!("skipped: set ABSRBRS_HITRAN_XSC_DIR to a directory with HITRAN's .xsc files");
        return;
    };
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "xsc"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no .xsc files in {dir}");
    for path in paths {
        let table = read_hitran_xsc(&[&path], &[], &[]).unwrap();
        println!("{} ({})", path.display(), table.molecule());
        check(&table);
    }
}

#[test]
fn reads_local_lblrtm_tables() {
    let Ok(index) = std::env::var("ABSRBRS_LBLRTM_XS") else {
        eprintln!("skipped: set ABSRBRS_LBLRTM_XS to LBLRTM's FSCDXS");
        return;
    };
    let text = std::fs::read_to_string(&index).unwrap();
    let mut names: Vec<&str> = text
        .lines()
        .skip(1)
        .filter_map(|l| l.split_ascii_whitespace().next())
        .collect();
    names.dedup();
    assert!(!names.is_empty(), "no molecules in {index}");
    for name in names {
        let table = read_lblrtm_xs(&index, name).unwrap();
        println!("{name} ({})", table.molecule());
        check(&table);
        // No data set is lost.
        let files: usize = text
            .lines()
            .filter(|l| l.split_ascii_whitespace().next() == Some(name))
            .map(|l| l.matches("xs/").count())
            .sum();
        assert_eq!(table.bands().iter().map(Vec::len).sum::<usize>(), files);
    }
}
