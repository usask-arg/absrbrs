//! Opt-in: read the user's own copies of HITRAN's collision-induced absorption files
//! (<https://hitran.org/cia/>). Set ABSRBRS_HITRAN_CIA_DIR to a directory with `.cia` files; skipped
//! otherwise (and never run in CI: HITRAN states no licence for its files).

use absrbrs::Condition;
use absrbrs::io::read_hitran_cia;

const K_B: f64 = 1.380_649e-23;

/// The temperatures of the data sets of a file, whose headers are its long lines.
fn headers(text: &str) -> Vec<f64> {
    text.lines()
        .filter(|l| l.len() >= 100)
        .map(|l| l[47..54].trim().parse().unwrap())
        .collect()
}

#[test]
fn reads_local_cia_files() {
    let Ok(dir) = std::env::var("ABSRBRS_HITRAN_CIA_DIR") else {
        eprintln!("skipped: set ABSRBRS_HITRAN_CIA_DIR to a directory with HITRAN's .cia files");
        return;
    };
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "cia"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no .cia files in {dir}");
    for path in paths {
        let cia = read_hitran_cia(&path).unwrap();
        println!("{} ({})", path.display(), cia.pair());
        let temperatures = headers(&std::fs::read_to_string(&path).unwrap());
        for band in cia.bands() {
            let first = band.iter().map(|s| s.wavenumber[0]);
            let last = band.iter().map(|s| s.wavenumber[s.wavenumber.len() - 1]);
            println!(
                "  {:9.2} to {:9.2} cm⁻¹: {:3} temperatures, {} to {} K",
                first.fold(f64::INFINITY, f64::min),
                last.fold(0.0, f64::max),
                band.len(),
                band[0].temperature,
                band[band.len() - 1].temperature
            );
        }
        // No data set is lost: each is in a band, or in a mean of some less than 1 K apart.
        let sets: Vec<f64> = cia
            .bands()
            .iter()
            .flatten()
            .map(|s| s.temperature)
            .collect();
        assert!(sets.len() <= temperatures.len());
        for t in temperatures {
            assert!(sets.iter().any(|s| (s - t).abs() < 1.0), "no data at {t} K");
        }
        // The last band is nowhere replaced: at its temperatures and wavenumbers, σ k_B T/p is k.
        for set in cia.bands().last().unwrap() {
            let t = set.temperature;
            let condition = [Condition::new(t, 1e5, 1.0)];
            let mut sigma = vec![0.0; set.wavenumber.len()];
            cia.cross_section(&set.wavenumber, &condition, &mut sigma, None)
                .unwrap();
            for (s, k) in sigma.iter().zip(&set.coefficient) {
                let k_m5 = 1e-10 * k;
                assert!((s * K_B * t / 1e5 - k_m5).abs() <= 1e-14 * k_m5.abs());
            }
        }
    }
}
