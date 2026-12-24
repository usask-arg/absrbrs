//! Collision-induced absorption through the public API: σ against the interpolation written out, its
//! derivatives against finite differences, the paths and threads, and the reader of HITRAN's `.cia`
//! files, on made-up data sets.

use std::path::PathBuf;

use absrbrs::continuum::{CiaDataSet, CollisionInducedAbsorption};
use absrbrs::io::read_hitran_cia;
use absrbrs::{Condition, Error, State};

const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];
const K_B: f64 = 1.380_649e-23;

/// A made-up data set from `first` to `last`, on an uneven grid, negative in places as measured
/// ones are.
fn set(temperature: f64, first: f64, last: f64, n: usize) -> CiaDataSet {
    let at = |i: usize| {
        let s = i as f64 / (n - 1) as f64;
        first + (last - first) * s * (0.8 + 0.2 * s)
    };
    let k = |nu: f64| {
        let x = (nu - 1500.0) / (40.0 + 0.1 * temperature);
        1e-45 * (300.0 / temperature) * ((-x * x).exp() + 0.02 * (0.9 * nu + temperature).sin())
    };
    let wavenumber: Vec<f64> = (0..n).map(at).collect();
    CiaDataSet {
        temperature,
        coefficient: wavenumber.iter().map(|&nu| k(nu)).collect(),
        wavenumber,
    }
}

/// A band whose data sets cover different ranges, given out of order; one at a single
/// temperature; and one that replaces the upper part of the first.
fn bands() -> Vec<Vec<CiaDataSet>> {
    vec![
        vec![
            set(320.0, 1350.0, 1650.0, 151),
            set(200.0, 1300.0, 1700.0, 90),
            set(230.0, 1380.0, 1720.0, 200),
            set(275.0, 1300.0, 1700.0, 90),
        ],
        vec![set(293.0, 2000.0, 2100.0, 40)],
        vec![
            set(210.0, 1600.0, 1800.0, 70),
            set(290.0, 1600.0, 1810.0, 71),
        ],
    ]
}

fn cia() -> CollisionInducedAbsorption {
    CollisionInducedAbsorption::new(bands()).unwrap()
}

/// On and off the tables' wavenumbers, before, between and beyond the bands.
fn grid() -> Vec<f64> {
    let mut grid: Vec<f64> = (0..8600).map(|i| 1280.0 + 0.1 * f64::from(i)).collect();
    grid.extend(bands().iter().flatten().flat_map(|s| s.wavenumber.clone()));
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    grid
}

/// Between the temperatures, at one, below the first and above the last.
const CONDITIONS: [Condition; 6] = [
    Condition::new(250.0, 101_325.0, 0.21),
    Condition::new(300.0, 5e4, 1.0),
    Condition::new(230.0, 9e4, 0.79),
    Condition::new(150.0, 1e3, 0.5),
    Condition::new(400.0, 3e5, 0.01),
    Condition::new(281.0, 0.0, 0.3),
];

fn everything(conditions: &[Condition], pool: Option<&rayon::ThreadPool>) -> Vec<f64> {
    let grid = grid();
    let n = grid.len() * conditions.len();
    let mut all = vec![f64::NAN; 4 * n];
    let (out, jac) = all.split_at_mut(n);
    cia()
        .cross_section_state_jacobian(&grid, conditions, &STATES, out, jac, pool)
        .unwrap();
    all
}

/// k at `nu` from one data set, or `None` outside it.
fn at(set: &CiaDataSet, nu: f64) -> Option<f64> {
    let i = (1..set.wavenumber.len())
        .find(|&i| set.wavenumber[i - 1] <= nu && nu <= set.wavenumber[i])?;
    let (a, b) = (set.wavenumber[i - 1], set.wavenumber[i]);
    let (p, q) = (set.coefficient[i - 1], set.coefficient[i]);
    Some(p + (q - p) * (nu - a) / (b - a))
}

/// k at `nu` and `temperature`: from the last band that has it, linear between the temperatures of
/// the data sets that do, and constant beyond.
fn coefficient(nu: f64, temperature: f64) -> f64 {
    for band in bands().iter().rev() {
        let mut points: Vec<(f64, f64)> = band
            .iter()
            .filter_map(|s| Some((s.temperature, at(s, nu)?)))
            .collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (Some(&first), Some(&last)) = (points.first(), points.last()) else {
            continue;
        };
        if temperature <= first.0 {
            return first.1;
        }
        for w in points.windows(2) {
            if temperature <= w[1].0 {
                let s = (temperature - w[0].0) / (w[1].0 - w[0].0);
                return w[0].1 + s * (w[1].1 - w[0].1);
            }
        }
        return last.1;
    }
    0.0
}

#[test]
fn values_follow_the_interpolated_coefficient() {
    let (grid, all) = (grid(), everything(&CONDITIONS, None));
    let mut nonzero = 0;
    for (j, c) in CONDITIONS.iter().enumerate() {
        // The number density of the partner, cm⁻³, and cm² to m².
        let density = 1e-6 * c.vmr * c.pressure / (K_B * c.temperature);
        for (i, &nu) in grid.iter().enumerate() {
            let expected = 1e-4 * coefficient(nu, c.temperature) * density;
            let got = all[j * grid.len() + i];
            nonzero += usize::from(got != 0.0);
            assert!(
                (got - expected).abs() <= 1e-15 * 1e-45 * density,
                "{c:?}, ν = {nu}: {got:e} vs {expected:e}"
            );
        }
    }
    // The bands cover about 70 % of the grid, and p = 0 at one of the conditions.
    assert!(nonzero > 3 * grid.len());
}

/// The coefficient is piecewise linear in T, so the differences are taken inside an interval of
/// every band: σ T is then linear in T, and σ is linear in p and in the VMR.
#[test]
fn derivatives_match_finite_differences() {
    let n = grid().len();
    for condition in &CONDITIONS[..5] {
        // 230 K is a temperature of the data: the interval above it.
        let t = condition.temperature
            + if condition.temperature == 230.0 {
                0.5
            } else {
                0.0
            };
        let c = Condition::new(t, condition.pressure, condition.vmr * 0.9);
        let all = everything(&[c], None);
        for (k, state) in STATES.iter().enumerate() {
            let shifted = |sign: f64| {
                let mut c = c;
                let h = match state {
                    State::Temperature => 0.25,
                    State::Pressure => 0.1 * c.pressure,
                    _ => 0.1 * c.vmr,
                };
                match state {
                    State::Temperature => c.temperature += sign * h,
                    State::Pressure => c.pressure += sign * h,
                    _ => c.vmr += sign * h,
                }
                let mut values = everything(&[c], None)[..n].to_vec();
                if matches!(state, State::Temperature) {
                    values.iter_mut().for_each(|v| *v *= c.temperature);
                }
                (values, h)
            };
            let ((above, h), (below, _)) = (shifted(1.0), shifted(-1.0));
            let size = above.iter().fold(0.0f64, |m, v| m.max(v.abs())) / h;
            for i in 0..n {
                let mut expected = (above[i] - below[i]) / (2.0 * h);
                if matches!(state, State::Temperature) {
                    // d(σ T)/dT = T dσ/dT + σ
                    expected = (expected - all[i]) / t;
                }
                let got = all[(k + 1) * n + i];
                let scale = if k == 0 { size / t } else { size };
                assert!(
                    (got - expected).abs() <= 1e-13 * scale,
                    "{c:?}, {state:?}, point {i}: {got:e} vs {expected:e}"
                );
            }
        }
    }
}

/// At a temperature of the data σ is that data set's, and the derivative that of the interval above;
/// beyond the last temperature only the density depends on T.
#[test]
fn the_temperature_derivative_is_that_of_the_interval_above() {
    let [a, b] = [
        set(210.0, 1500.0, 1600.0, 11),
        set(260.0, 1500.0, 1600.0, 11),
    ];
    let cia = CollisionInducedAbsorption::new(vec![vec![a.clone(), b.clone()]]).unwrap();
    let grid = &a.wavenumber;
    for (t, slope) in [(200.0, 0.0), (210.0, 1.0), (260.0, 0.0), (300.0, 0.0)] {
        let (mut out, mut jac) = ([0.0; 11], [0.0; 11]);
        // p/(k_B T) = 1 per cm³ × 10⁶.
        let c = [Condition::new(t, 1e6 * K_B * t, 1.0)];
        cia.cross_section_state_jacobian(grid, &c, &[State::Temperature], &mut out, &mut jac, None)
            .unwrap();
        for i in 0..11 {
            let k = if t < 250.0 {
                a.coefficient[i]
            } else {
                b.coefficient[i]
            };
            let d = slope * (b.coefficient[i] - a.coefficient[i]) / 50.0 - k / t;
            assert!(
                (out[i] - 1e-4 * k).abs() <= 1e-15 * 1e-49,
                "{t} K, point {i}"
            );
            assert!(
                (jac[i] - 1e-4 * d).abs() <= 1e-15 * 1e-49,
                "{t} K, point {i}"
            );
        }
    }
}

/// The values and each row are bitwise the same alone, with others, on a pool and on a part of the
/// grid (here longer than one tile).
#[test]
fn paths_and_threads_agree_bitwise() {
    let c = cia();
    let grid: Vec<f64> = (0..20_000).map(|i| 1290.0 + 0.042 * f64::from(i)).collect();
    let n = grid.len() * CONDITIONS.len();
    let run = |states: &[State], pool: Option<&rayon::ThreadPool>| {
        let (mut out, mut jac) = (vec![f64::NAN; n], vec![f64::NAN; states.len() * n]);
        c.cross_section_state_jacobian(&grid, &CONDITIONS, states, &mut out, &mut jac, pool)
            .unwrap();
        (out, jac)
    };
    let (out, jac) = run(&STATES, None);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    assert_eq!(run(&STATES, Some(&pool)), (out.clone(), jac.clone()));
    for (k, &state) in STATES.iter().enumerate() {
        let row = jac[k * n..(k + 1) * n].to_vec();
        assert_eq!(run(&[state], None), (out.clone(), row));
    }
    let part = &grid[4321..17_000];
    let mut values = vec![f64::NAN; part.len()];
    c.cross_section(part, &CONDITIONS[..1], &mut values, Some(&pool))
        .unwrap();
    assert_eq!(values, out[4321..17_000]);
}

fn message<T: std::fmt::Debug>(result: Result<T, Error>) -> String {
    match result {
        Err(Error::InvalidInput(message)) => message,
        other => panic!("{other:?}"),
    }
}

#[test]
fn invalid_data_sets_are_errors() {
    type Change = fn(&mut Vec<Vec<CiaDataSet>>);
    let cases: [(Change, &str); 11] = [
        (|b| b.clear(), "no bands"),
        (|b| b[1].clear(), "band 1 has no data sets"),
        (
            |b| b[0][2].temperature = 200.0,
            "band 0 has two data sets at 200 K",
        ),
        (
            |b| b[0][1].temperature = 0.0,
            "band 0, data set 1: temperature 0 K",
        ),
        (|b| b[0][1].temperature = f64::NAN, "finite and positive"),
        (
            |b| b[1][0].coefficient.truncate(7),
            "40 wavenumbers, but 7 coefficients",
        ),
        (
            |b| {
                b[1][0] = CiaDataSet {
                    temperature: 1.0,
                    ..CiaDataSet::default()
                }
            },
            "at least 2",
        ),
        (
            |b| b[0][0].wavenumber[3] = f64::INFINITY,
            "wavenumber at index 3 is not finite",
        ),
        (
            |b| b[0][0].coefficient[4] = f64::NAN,
            "coefficient at index 4 is not finite",
        ),
        (
            |b| b[2][1].wavenumber[5] = 1600.0,
            "band 2, data set 1: the wavenumbers must increase",
        ),
        (|b| b[2][1].wavenumber.reverse(), "must increase"),
    ];
    for (change, expected) in cases {
        let mut b = bands();
        change(&mut b);
        let message = message(CollisionInducedAbsorption::new(b));
        assert!(message.contains(expected), "{message:?}, not {expected:?}");
    }
    let (mut out, mut jac) = ([7.0; 2], [7.0; 2]);
    let good = [Condition::new(280.0, 1e5, 0.01)];
    for (grid, condition, expected) in [
        ([1.0, 1.0], good[0], "not strictly increasing"),
        ([1.0, 2.0], Condition::new(280.0, -1.0, 0.01), "pressure"),
        ([1.0, 2.0], Condition::new(280.0, 1e5, 1.5), "vmr"),
    ] {
        let result = cia().cross_section_state_jacobian(
            &grid,
            &[condition],
            &[State::Vmr],
            &mut out,
            &mut jac,
            None,
        );
        assert!(message(result).contains(expected));
        assert_eq!((out, jac), ([7.0; 2], [7.0; 2]));
    }
}

/// A data set in HITRAN's format; `extra` is appended to every point.
fn record(pair: &str, reference: &str, set: &CiaDataSet, extra: &str) -> String {
    let (nu, k) = (&set.wavenumber, &set.coefficient);
    let largest = k.iter().fold(f64::MIN, |m, &v| m.max(v));
    let header = format!(
        "{pair:>20}{:>10.3}{:>10.3}{:>7}{:>7.1}{largest:>10.3e}{:>6}{:>27}{reference:>3}\n",
        nu[0],
        nu[nu.len() - 1],
        nu.len(),
        set.temperature,
        "0.500",
        "made up"
    );
    assert_eq!(header.len(), 101);
    let points = nu.iter().zip(k);
    header
        + &points
            .map(|(nu, k)| format!("{nu:10.4} {k:10.3E}{extra}\n"))
            .collect::<String>()
}

fn file(name: &str, text: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("collision");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path
}

/// The data sets of `sets` (reference, temperature, first and last wavenumber, points) as a file.
fn made_up(name: &str, sets: &[(&str, f64, f64, f64, usize)]) -> PathBuf {
    let text: String = sets
        .iter()
        .map(|&(reference, t, first, last, n)| {
            record("O2-O2", reference, &set(t, first, last, n), "")
        })
        .collect();
    file(name, &text)
}

/// The range of each band's data sets, and their temperatures.
fn summary(cia: &CollisionInducedAbsorption) -> Vec<(f64, f64, Vec<f64>)> {
    let one = |band: &Vec<CiaDataSet>| {
        let first = band.iter().map(|s| s.wavenumber[0]);
        let last = band.iter().map(|s| *s.wavenumber.last().unwrap());
        (
            first.fold(f64::INFINITY, f64::min),
            last.fold(0.0, f64::max),
            band.iter().map(|s| s.temperature).collect(),
        )
    };
    cia.bands().iter().map(one).collect()
}

#[test]
fn reads_the_points_and_the_pair() {
    let (a, b) = (
        set(228.2, 2000.0, 2700.0, 30),
        set(250.0, 2000.0, 2700.0, 31),
    );
    let text = record("N2-Air", "3", &a, "") + &record("N2-Air", "3", &b, "  1.234E-47");
    for (name, text) in [
        ("unix.cia", text.clone()),
        ("dos.cia", text.replace('\n', "\r\n")),
    ] {
        let cia = read_hitran_cia(file(name, &text)).unwrap();
        assert_eq!(cia.pair(), "N2-Air");
        let [band] = cia.bands() else {
            panic!("{} bands", cia.bands().len());
        };
        for (read, expected) in band.iter().zip([&a, &b]) {
            assert_eq!(read.temperature, expected.temperature);
            assert_eq!(read.wavenumber.len(), expected.wavenumber.len());
            for (x, y) in read.wavenumber.iter().zip(&expected.wavenumber) {
                assert!((x - y).abs() <= 5.1e-5);
            }
            for (x, y) in read.coefficient.iter().zip(&expected.coefficient) {
                assert!((x - y).abs() <= 5.1e-4 * y.abs());
            }
        }
    }
}

/// As HITRAN's N₂–N₂ file: two sources that complement each other in temperature, the warm one
/// first, are one band; a neighbouring band that only shares its edge is another.
#[test]
fn sources_at_different_temperatures_are_one_band() {
    let path = made_up(
        "complement.cia",
        &[
            ("2", 300.9, 1850.0, 3000.0, 50),
            ("2", 323.6, 1850.0, 3000.0, 50),
            ("3", 228.2, 2000.0, 2700.0, 40),
            ("3", 253.2, 2000.0, 2700.0, 40),
            ("3", 272.1, 2010.0, 2690.0, 39),
            ("4", 250.0, 2990.0, 3500.0, 40),
        ],
    );
    assert_eq!(
        summary(&read_hitran_cia(path).unwrap()),
        [
            (1850.0, 3000.0, vec![228.2, 253.2, 272.1, 300.9, 323.6]),
            (2990.0, 3500.0, vec![250.0]),
        ]
    );
}

/// As HITRAN's O₂–O₂ file above 16 000 cm⁻¹: a source that repeats part of the temperatures of an
/// earlier one replaces it where it has data.
#[test]
fn a_second_measurement_replaces_the_first() {
    let sets = [
        ("32", 203.0, 1400.0, 1900.0, 60),
        ("32", 233.0, 1410.0, 1905.0, 60),
        ("32", 293.0, 1390.0, 1910.0, 60),
        ("54", 223.0, 1600.0, 2200.0, 70),
        ("54", 263.0, 1600.0, 2200.0, 70),
        ("54", 293.0, 1600.0, 2200.0, 70),
    ];
    let cia = read_hitran_cia(made_up("both.cia", &sets)).unwrap();
    assert_eq!(
        summary(&cia),
        [
            (1390.0, 1910.0, vec![203.0, 233.0, 293.0]),
            (1600.0, 2200.0, vec![223.0, 263.0, 293.0]),
        ]
    );
    let alone = |part: std::ops::Range<usize>, name: &str| {
        read_hitran_cia(made_up(name, &sets[part])).unwrap()
    };
    let (first, second) = (alone(0..3, "first.cia"), alone(3..6, "second.cia"));
    let grid: Vec<f64> = (0..900).map(|i| 1380.5 + f64::from(i)).collect();
    let sigma = |cia: &CollisionInducedAbsorption| {
        let mut out = vec![0.0; grid.len()];
        let condition = [Condition::new(240.0, 1e5, 0.21)];
        cia.cross_section(&grid, &condition, &mut out, None)
            .unwrap();
        out
    };
    let (both, first, second) = (sigma(&cia), sigma(&first), sigma(&second));
    for (i, &nu) in grid.iter().enumerate() {
        let expected = if nu < 1600.0 { first[i] } else { second[i] };
        assert_eq!(both[i], expected, "ν = {nu}");
    }
}

/// Data sets of one band less than 1 K apart on one grid become their mean; on different grids, or
/// further apart, they stay.
#[test]
fn close_temperatures_are_averaged() {
    let path = made_up(
        "close.cia",
        &[
            ("2", 270.7, 1400.0, 1600.0, 30),
            ("2", 297.8, 1400.0, 1600.0, 30),
            ("2", 297.5, 1400.0, 1600.0, 30),
            ("2", 298.6, 1400.0, 1600.0, 30),
            ("2", 298.9, 1400.0, 1600.0, 31),
            ("2", 300.0, 1400.0, 1600.0, 31),
        ],
    );
    let cia = read_hitran_cia(path).unwrap();
    let mean = (297.8 + 297.5 + 298.6) / 3.0;
    let [(_, _, temperatures)] = &summary(&cia)[..] else {
        panic!("one band");
    };
    assert_eq!(temperatures.len(), 4);
    for (t, expected) in temperatures.iter().zip([270.7, mean, 298.9, 300.0]) {
        assert!((t - expected).abs() < 1e-12);
    }
    let k = |t| set(t, 1400.0, 1600.0, 30).coefficient[14];
    let expected = (k(297.8) + k(297.5) + k(298.6)) / 3.0;
    let got = cia.bands()[0][1].coefficient[14];
    assert!((got - expected).abs() <= 1e-3 * expected.abs());
}

#[test]
fn malformed_files_are_errors_with_the_line() {
    let good = record("O2-O2", "2", &set(200.0, 1400.0, 1600.0, 5), "");
    let other = record("O2-O2", "2", &set(210.0, 1400.0, 1600.0, 5), "");
    let lines: Vec<&str> = good.lines().collect();
    let cut = |n: usize| lines[..n].join("\n");
    let changed = |from: &str, to: &str| good.clone() + &other.replacen(from, to, 1);
    let backwards = {
        let mut l = lines.clone();
        l.swap(2, 3);
        l.join("\n")
    };
    let cases = [
        (String::new(), 0, "no data sets"),
        (cut(4), 1, "ends after 3 of the 5 points"),
        (cut(1), 1, "ends after 0 of the 5 points"),
        (good.clone() + lines[2], 7, "expected the header"),
        (changed("210.0", "2l0.0"), 7, "temperature \"2l0.0\""),
        (changed("210.0", "-10.0"), 7, "temperature -10 K"),
        (changed("      5", "    5.0"), 7, "number of points \"5.0\""),
        (changed("      5", "      1"), 7, "at least 2 wavenumbers"),
        (
            changed("O2-O2", "O2-N2"),
            7,
            "\"O2-N2\" in a file of \"O2-O2\"",
        ),
        (changed("210.0", "200.0"), 7, "a second data set at 200 K"),
        (
            changed(" 1400.0000", " 14OO.0000"),
            8,
            "wavenumber \"14OO.0000\"",
        ),
        (format!("{}\n 1600.0000\n", cut(5)), 6, "coefficient \"\""),
        (backwards, 1, "must increase"),
        (good.replace("made up", "m\u{e4}de up"), 1, "ASCII"),
    ];
    for (i, (text, line, expected)) in cases.into_iter().enumerate() {
        let path = file(&format!("bad{i}.cia"), &text);
        match read_hitran_cia(&path) {
            Err(Error::Parse {
                path: shown,
                line_number,
                message,
            }) => {
                assert_eq!(shown, path.display().to_string());
                assert!(message.contains(expected), "{i}: {message:?}");
                assert_eq!(line_number, line, "{i}: {message:?}");
            }
            other => panic!("{i}: {other:?}"),
        }
    }
    let missing = read_hitran_cia(file("x.cia", "").with_file_name("missing.cia"));
    assert!(matches!(missing, Err(Error::Io { .. })), "{missing:?}");
}
