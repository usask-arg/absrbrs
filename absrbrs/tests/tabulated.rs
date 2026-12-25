//! Tabulated cross sections through the public API: σ against the interpolation written out, its
//! derivatives against finite differences, the vector–Jacobian product against the Jacobian, the paths
//! and threads, and the readers of HITRAN's and LBLRTM's files, on made-up data sets.

use std::path::PathBuf;

use absrbrs::io::{read_hitran_xsc, read_lblrtm_xs};
use absrbrs::tabulated::{CrossSectionDataSet, CrossSectionTable};
use absrbrs::{Condition, Error, State};

const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];
/// Pa.
const TORR: f64 = 101_325.0 / 760.0;

/// A made-up data set at `torr`, evenly spaced from `first` to `last`; negative in places, as measured
/// ones are.
fn set(temperature: f64, torr: f64, first: f64, last: f64, n: usize) -> CrossSectionDataSet {
    let step = (last - first) / (n - 1) as f64;
    let sigma = |nu: f64| {
        let x = (nu - 850.0) / (15.0 + 0.05 * temperature);
        let structure = 0.3 * (1.0 - torr / 1000.0) * (1.7 * nu + 0.01 * temperature).sin();
        1e-18 * (300.0 / temperature) * ((-x * x).exp() * (1.0 + structure) + 0.01 * nu.cos())
    };
    let mut wavenumber: Vec<f64> = (0..n).map(|i| first + i as f64 * step).collect();
    wavenumber[n - 1] = last;
    CrossSectionDataSet {
        temperature,
        pressure: torr * TORR,
        cross_section: wavenumber.iter().map(|&nu| sigma(nu)).collect(),
        wavenumber,
    }
}

/// A band with different pressures at each temperature, given out of order, one data set shorter than
/// the others; a band with one data set; and one that replaces the upper part of the first.
fn bands() -> Vec<Vec<CrossSectionDataSet>> {
    vec![
        vec![
            set(293.0, 760.0, 800.0, 900.0, 301),
            set(203.0, 7.5, 800.0, 900.0, 401),
            set(203.0, 170.0, 802.0, 898.0, 201),
            set(253.0, 40.0, 800.0, 900.0, 201),
            set(253.0, 0.0, 800.0, 900.0, 211),
            set(253.0, 600.0, 830.0, 870.0, 101),
        ],
        vec![set(287.0, 0.0, 950.0, 970.0, 40)],
        vec![
            set(210.0, 100.0, 890.0, 930.0, 70),
            set(290.0, 200.0, 890.0, 931.0, 71),
            set(290.0, 700.0, 890.0, 931.0, 71),
        ],
    ]
}

fn table() -> CrossSectionTable {
    CrossSectionTable::new(bands()).unwrap()
}

/// On and off the tables' wavenumbers, before, between and beyond the bands.
fn grid() -> Vec<f64> {
    let mut grid: Vec<f64> = (0..3800).map(|i| 790.0 + 0.05 * f64::from(i)).collect();
    grid.extend(bands().iter().flatten().flat_map(|s| s.wavenumber.clone()));
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    grid
}

/// Between the temperatures and the pressures, at some of them, and beyond them; the last two are
/// further from the temperatures than their range.
const CONDITIONS: [Condition; 9] = [
    Condition::new(230.0, 2e4, 0.0),
    Condition::new(270.0, 6e3, 1e-9),
    Condition::new(253.0, 40.0 * TORR, 0.5),
    Condition::new(262.0, 0.0, 1.0),
    Condition::new(190.0, 3e3, 1e-6),
    Condition::new(310.0, 1.2e5, 1e-6),
    Condition::new(291.0, 50.0, 1e-6),
    Condition::new(100.0, 2e4, 1e-6),
    Condition::new(400.0, 5e4, 1e-6),
];

/// The made-up table without broadening: σ is constant above the highest pressures.
fn not_broadened() -> CrossSectionTable {
    table().with_broadening(0.0, 0.0).unwrap()
}

/// σ and its three derivatives on `grid`, one after the other.
fn everything(table: &CrossSectionTable, grid: &[f64], conditions: &[Condition]) -> Vec<f64> {
    let n = grid.len() * conditions.len();
    let mut all = vec![f64::NAN; 4 * n];
    let (out, jac) = all.split_at_mut(n);
    table
        .cross_section_state_jacobian(grid, conditions, &STATES, out, jac, None)
        .unwrap();
    all
}

/// The half width, cm⁻¹, by which `table` broadens a data set at `pressure`.
fn width(table: &CrossSectionTable, pressure: f64, condition: &Condition) -> f64 {
    let at_t = table.gamma_air() * (296.0 / condition.temperature).powf(table.n_air());
    at_t * (condition.pressure - pressure) / 101_325.0
}

/// The evenly spaced data set `set` after the convolution with a Lorentzian of half width `width`, as a
/// sum: over the table, its mirror image about the next power of two of steps and those of both about
/// the two ends, all repeated without end. The images of the Lorentzian add up to `kernel`, which has
/// no waves shorter than two steps.
fn convolved(set: &CrossSectionDataSet, width: f64) -> CrossSectionDataSet {
    let (y, last) = (&set.cross_section, set.cross_section.len() - 1);
    let step = (set.wavenumber[last] - set.wavenumber[0]) / last as f64;
    let m = last.next_power_of_two();
    let per_wave = -std::f64::consts::PI * width / (step * m as f64);
    let kernel: Vec<f64> = (0..2 * m)
        .map(|d| {
            let sin = (std::f64::consts::PI * d as f64 / (2 * m) as f64).sin();
            let shortest = if d % 2 == 0 { 1.0 } else { -1.0 } * (per_wave * m as f64).exp();
            let denominator = per_wave.exp_m1().powi(2) + 4.0 * per_wave.exp() * sin * sin;
            -(2.0 * per_wave).exp_m1() * (1.0 - shortest) / (2.0 * m as f64 * denominator)
        })
        .collect();
    let at = |j: usize| {
        let j = j.min(2 * m - j);
        y[if j <= last { j } else { 2 * last - j }]
    };
    let sum = |i: usize| (0..2 * m).map(|j| at(j) * kernel[i.abs_diff(j)]).sum();
    CrossSectionDataSet {
        cross_section: (0..=last).map(sum).collect(),
        ..set.clone()
    }
}

/// The cross section at `nu` from one data set, or `None` outside it.
fn at(set: &CrossSectionDataSet, nu: f64) -> Option<f64> {
    let i = (1..set.wavenumber.len())
        .find(|&i| set.wavenumber[i - 1] <= nu && nu <= set.wavenumber[i])?;
    let (a, b) = (set.wavenumber[i - 1], set.wavenumber[i]);
    let (p, q) = (set.cross_section[i - 1], set.cross_section[i]);
    Some(p + (q - p) * (nu - a) / (b - a))
}

/// y at `x` on the line through two points.
fn line(x: f64, a: (f64, f64), b: (f64, f64)) -> f64 {
    a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0)
}

/// σ (cm²) at `nu`, from the last of `bands` that has it. Each data set comes with itself at the pressure
/// of the condition, for the case that this is above all others.
fn expected(bands: &[Vec<[CrossSectionDataSet; 2]>], nu: f64, condition: &Condition) -> f64 {
    for band in bands.iter().rev() {
        let mut points: Vec<(f64, f64, f64, f64)> = band
            .iter()
            .filter_map(|[s, broadened]| {
                let x = (s.pressure + TORR).ln();
                Some((s.temperature, x, at(s, nu)?, at(broadened, nu)?))
            })
            .collect();
        if points.is_empty() {
            continue;
        }
        points.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        // At each temperature, σ at the pressure.
        let x = (condition.pressure + TORR).ln();
        let mut at_p: Vec<(f64, f64)> = Vec::new();
        while let Some(&(t, ..)) = points.first() {
            let same = || points.iter().filter(|q| q.0 == t);
            let one: Vec<(f64, f64)> = same().map(|q| (q.1, q.2)).collect();
            let above = same().next_back().unwrap().3;
            points.retain(|q| q.0 != t);
            let first = one[0];
            let inside = one.windows(2).find(|w| w[0].0 <= x && x <= w[1].0);
            let sigma = match inside {
                Some(w) => line(x, w[0], w[1]),
                None if x < first.0 => first.1,
                None => above,
            };
            at_p.push((t, sigma));
        }
        let n = at_p.len();
        if n == 1 {
            return at_p[0].1;
        }
        let (first, last) = (at_p[0].0, at_p[n - 1].0);
        let t = condition
            .temperature
            .clamp(2.0 * first - last, 2.0 * last - first);
        let inside = at_p.windows(2).find(|w| w[0].0 <= t && t <= w[1].0);
        return match inside {
            Some(w) => line(t, w[0], w[1]),
            None if t < first => line(t, at_p[0], at_p[1]),
            None => line(t, at_p[n - 2], at_p[n - 1]),
        };
    }
    0.0
}

#[test]
fn values_follow_the_interpolation() {
    let grid = grid();
    // The sums of the convolution have up to 1024 terms, hence more rounding.
    for (table, tolerance) in [(not_broadened(), 2e-15), (table(), 1e-14)] {
        let all = everything(&table, &grid, &CONDITIONS);
        let mut nonzero = 0;
        for (j, c) in CONDITIONS.iter().enumerate() {
            let at_condition = |s: &CrossSectionDataSet| {
                let width = width(&table, s.pressure, c);
                let above = if width > 0.0 {
                    convolved(s, width)
                } else {
                    s.clone()
                };
                [s.clone(), above]
            };
            let bands: Vec<Vec<_>> = (bands().iter())
                .map(|band| band.iter().map(at_condition).collect())
                .collect();
            for (i, &nu) in grid.iter().enumerate() {
                let expected = 1e-4 * expected(&bands, nu, c);
                let got = all[j * grid.len() + i];
                nonzero += usize::from(got != 0.0);
                assert!(
                    (got - expected).abs() <= tolerance * 1e-22,
                    "{c:?}, ν = {nu}: {got:e} vs {expected:e}"
                );
            }
        }
        // The bands cover about 80 % of the grid.
        assert!(nonzero > 7 * grid.len());
    }
}

/// Without broadening, σ is linear in T and in ln(p + 1 torr) between the data, so central differences
/// in those are exact but for rounding.
#[test]
fn derivatives_match_finite_differences() {
    let (table, grid) = (not_broadened(), grid());
    let n = grid.len();
    for condition in &CONDITIONS {
        // Off the temperatures and pressures of the data, where the slope changes.
        let mut c = *condition;
        if c.temperature == 253.0 {
            c.temperature += 1.0;
            c.pressure += 100.0;
        }
        if c.pressure == 0.0 {
            c.pressure = 10.0;
        }
        let all = everything(&table, &grid, &[c]);
        let (h, du) = (0.5, 0.01);
        let shifted = |t: f64, u: f64| {
            let p = (c.pressure + TORR) * u.exp() - TORR;
            let c = Condition::new(c.temperature + t, p, c.vmr);
            everything(&table, &grid, &[c])[..n].to_vec()
        };
        let (warm, cold) = (shifted(h, 0.0), shifted(-h, 0.0));
        let (high, low) = (shifted(0.0, du), shifted(0.0, -du));
        for i in 0..n {
            let by_t = (warm[i] - cold[i]) / (2.0 * h);
            let by_p = (high[i] - low[i]) / (2.0 * du) / (c.pressure + TORR);
            for (row, expected, scale) in [
                (1, by_t, 1e-22 / h),
                (2, by_p, 1e-22 / du / (c.pressure + TORR)),
                (3, 0.0, 0.0),
            ] {
                let got = all[row * n + i];
                assert!(
                    (got - expected).abs() <= 1e-14 * scale,
                    "{c:?}, row {row}, point {i}: {got:e} vs {expected:e}"
                );
            }
        }
    }
}

/// With broadening, σ is a smooth function of T and p above the highest pressures: fourth-order
/// differences.
#[test]
fn derivatives_of_the_broadening_match_finite_differences() {
    let (table, grid) = (table(), grid());
    let n = grid.len();
    for c in [
        Condition::new(230.0, 9e4, 0.0),
        Condition::new(270.0, 1.05e5, 0.0),
        Condition::new(195.0, 3e4, 0.0),
        Condition::new(320.0, 2e5, 0.0),
        Condition::new(420.0, 1.2e5, 0.0),
    ] {
        let all = everything(&table, &grid, &[c]);
        let shifted = |t: f64, p: f64| {
            let c = Condition::new(c.temperature + t, c.pressure + p, c.vmr);
            everything(&table, &grid, &[c])[..n].to_vec()
        };
        for (row, h) in [(1, [0.2, 0.0]), (2, [0.0, 200.0])] {
            let at = |k: f64| shifted(k * h[0], k * h[1]);
            let (a, b, c2, d) = (at(-2.0), at(-1.0), at(1.0), at(2.0));
            let step = h[0] + h[1];
            let largest = all[row * n..(row + 1) * n]
                .iter()
                .fold(0.0, |m: f64, v| m.max(v.abs()));
            assert!(largest > 0.0);
            for i in 0..n {
                let expected = (a[i] - 8.0 * b[i] + 8.0 * c2[i] - d[i]) / (12.0 * step);
                let got = all[row * n + i];
                assert!(
                    (got - expected).abs() <= 1e-7 * largest,
                    "{c:?}, row {row}, point {i}: {got:e} vs {expected:e} ({largest:e})"
                );
            }
        }
        assert!(all[3 * n..].iter().all(|&v| v == 0.0));
    }
}

/// σ of lines that all have the half width γ_air (296/T)^n_air p, tabulated at one pressure, at a higher
/// one: that of the lines there. The table is an evenly spaced one and one that is not.
#[test]
fn a_broadened_table_is_that_of_the_lines_at_the_pressure() {
    let lines: Vec<(f64, f64)> = (0..60)
        .map(f64::from)
        .map(|i| {
            (
                848.0 + 0.07 * i + 0.03 * (2.3 * i).sin(),
                1.0 + (1.9 * i).cos(),
            )
        })
        .collect();
    let (gamma, n, temperature) = (0.1, 0.6, 220.0);
    let sigma = |nu: f64, pressure: f64| {
        let w = gamma * (296.0f64 / temperature).powf(n) * pressure / 101_325.0;
        let lorentz = |x: f64| w / (std::f64::consts::PI * (x * x + w * w));
        1e-20
            * (lines.iter())
                .map(|(at, s)| s * lorentz(nu - at))
                .sum::<f64>()
    };
    let even: Vec<f64> = (0..=80_000)
        .map(|i| 750.0 + 0.0025 * f64::from(i))
        .collect();
    // Steps from 0.002 to 0.014.
    let uneven: Vec<f64> = (0..=40_000)
        .map(|i| f64::from(i - 20_000) / 2e4)
        .map(|s| 850.0 + 40.0 * s + 60.0 * s * s * s + s * s * s * s * s)
        .collect();
    let grid: Vec<f64> = (0..5000).map(|i| 845.0 + 0.0021 * f64::from(i)).collect();
    let low = 5e4;
    for wavenumber in [even, uneven] {
        let set = CrossSectionDataSet {
            temperature,
            pressure: low,
            cross_section: wavenumber.iter().map(|&nu| sigma(nu, low)).collect(),
            wavenumber,
        };
        let table = CrossSectionTable::new(vec![vec![set]]).unwrap();
        let table = table.with_broadening(gamma, n).unwrap();
        for pressure in [low, 5.1e4, 7e4, 1.013e5] {
            let c = Condition::new(temperature, pressure, 0.0);
            let mut out = vec![0.0; grid.len()];
            table.cross_section(&grid, &[c], &mut out, None).unwrap();
            let expected: Vec<f64> = grid.iter().map(|&nu| 1e-4 * sigma(nu, pressure)).collect();
            let largest = expected.iter().fold(0.0, |m: f64, v| m.max(*v));
            for ((nu, got), expected) in grid.iter().zip(&out).zip(&expected) {
                assert!(
                    (got - expected).abs() <= 1e-3 * largest,
                    "{pressure} Pa, ν = {nu}: {got:e} vs {expected:e}"
                );
            }
        }
    }
}

/// At the highest pressure σ is the data, whatever the broadening, and ∂σ/∂p that of the broadening
/// above it.
#[test]
fn the_broadening_starts_at_the_highest_pressure() {
    let data = set(250.0, 100.0, 840.0, 860.0, 65);
    let table = CrossSectionTable::new(vec![vec![data.clone()]]).unwrap();
    let (n, grid) = (data.wavenumber.len(), &data.wavenumber);
    let at = |p: f64| everything(&table, grid, &[Condition::new(250.0, p, 0.0)]);
    let p = data.pressure;
    let (here, low, above) = (at(p), at(0.5 * p), at(p + 1.0));
    for i in 0..n {
        assert_eq!(here[i], 1e-4 * data.cross_section[i]);
        assert_eq!(here[i], low[i]);
        assert_eq!([low[n + i], low[2 * n + i], here[n + i]], [0.0; 3]);
        let (by_p, slope) = (here[2 * n + i], above[i] - here[i]);
        assert!(
            (by_p - slope).abs() < 1e-3 * by_p.abs().max(1e-29),
            "{by_p:e}, {slope:e}"
        );
    }
    assert!(here[2 * n..3 * n].iter().any(|v| v.abs() > 1e-29));
}

#[test]
fn broadening_is_checked() {
    let table = table();
    assert_eq!((table.gamma_air(), table.n_air()), (0.08, 0.75));
    let other = table.clone().with_broadening(0.1, -0.2).unwrap();
    assert_eq!((other.gamma_air(), other.n_air()), (0.1, -0.2));
    assert_eq!(other.bands(), table.bands());
    for (gamma, n, expected) in [
        (-0.1, 0.7, "gamma_air -0.1"),
        (f64::NAN, 0.7, "gamma_air NaN"),
        (f64::INFINITY, 0.7, "gamma_air inf"),
        (0.1, f64::NAN, "n_air NaN"),
    ] {
        let message = message(table.clone().with_broadening(gamma, n));
        assert!(message.contains(expected), "{message:?}, not {expected:?}");
    }
}

/// Without broadening: at a temperature or a pressure of the data, the derivatives are those of the
/// interval above, except at the last temperature; beyond the limits they are zero.
#[test]
fn derivatives_at_the_data_and_beyond() {
    let sets = [(200.0, 10.0), (200.0, 100.0), (250.0, 10.0), (250.0, 100.0)]
        .map(|(t, torr)| set(t, torr, 840.0, 860.0, 11));
    let table = CrossSectionTable::new(vec![sets.to_vec()]).unwrap();
    let table = table.with_broadening(0.0, 0.0).unwrap();
    let grid = &sets[0].wavenumber;
    let interval = (101.0f64 / 11.0).ln();
    // (T, p in torr, whether σ depends on T, on p)
    for (t, torr, by_t, by_p) in [
        (200.0, 10.0, 1.0, 1.0),
        (250.0, 10.0, 1.0, 1.0),
        (200.0, 100.0, 1.0, 0.0),
        (150.5, 100.0, 1.0, 0.0),
        (149.5, 10.0, 0.0, 1.0),
        (299.5, 5.0, 1.0, 0.0),
        (300.5, 100.0, 0.0, 0.0),
    ] {
        let (mut out, mut jac) = ([0.0; 11], [0.0; 22]);
        let c = [Condition::new(t, torr * TORR, 0.1)];
        table
            .cross_section_state_jacobian(grid, &c, &STATES[..2], &mut out, &mut jac, None)
            .unwrap();
        let w = (f64::clamp(t, 150.0, 300.0) - 200.0) / 50.0;
        for i in 0..11 {
            let y = |s: usize| 1e-4 * sets[s].cross_section[i];
            let (low, high) = ([y(0), y(2)], [y(1), y(3)]);
            let at_p = if torr > 10.0 { high } else { low };
            let mix = |v: [f64; 2]| (1.0 - w) * v[0] + w * v[1];
            let expected = [
                mix(at_p),
                by_t * (at_p[1] - at_p[0]) / 50.0,
                by_p * (mix(high) - mix(low)) / interval / (11.0 * TORR),
            ];
            for (got, expected) in [out[i], jac[i], jac[11 + i]].into_iter().zip(expected) {
                assert!(
                    (got - expected).abs() <= 1e-14 * expected.abs().max(1e-25),
                    "{t} K, {torr} torr, point {i}: {got:e} vs {expected:e}"
                );
            }
        }
    }
}

/// The values and each row are bitwise the same alone, with others, on a pool and on a part of the
/// grid (here longer than one tile), and so is the vector–Jacobian product, which is the Jacobian's.
#[test]
fn paths_and_threads_agree() {
    let table = table();
    let grid: Vec<f64> = (0..20_000).map(|i| 795.0 + 0.009 * f64::from(i)).collect();
    let n = grid.len() * CONDITIONS.len();
    let run = |states: &[State], pool: Option<&rayon::ThreadPool>| {
        let (mut out, mut jac) = (vec![f64::NAN; n], vec![f64::NAN; states.len() * n]);
        table
            .cross_section_state_jacobian(&grid, &CONDITIONS, states, &mut out, &mut jac, pool)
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
    table
        .cross_section(part, &CONDITIONS[..1], &mut values, Some(&pool))
        .unwrap();
    assert_eq!(values, out[4321..17_000]);

    let grad: Vec<f64> = (0..n).map(|i| (0.37 * i as f64).sin() * 1e20).collect();
    let vjp = |pool| {
        table
            .cross_section_vjp(&grid, &CONDITIONS, &grad, pool)
            .unwrap()
    };
    let state = vjp(None);
    assert_eq!(vjp(Some(&pool)), state);
    assert_eq!(state.len(), 3 * CONDITIONS.len());
    for j in 0..CONDITIONS.len() {
        for k in 0..3 {
            let at = |row: &[f64], i: usize| row[j * grid.len() + i];
            let row = &jac[k * n..(k + 1) * n];
            let terms = (0..grid.len()).map(|i| at(&grad, i) * at(row, i));
            let (sum, size) = terms.fold((0.0, 0.0), |s, v| (s.0 + v, s.1 + v.abs()));
            let got = state[3 * j + k];
            assert!(
                (got - sum).abs() <= 1e-13 * size,
                "condition {j}, state {k}: {got:e} vs {sum:e}"
            );
        }
    }
}

fn message<T: std::fmt::Debug>(result: Result<T, Error>) -> String {
    match result {
        Err(Error::InvalidInput(message)) => message,
        other => panic!("{other:?}"),
    }
}

#[test]
fn invalid_input_is_an_error() {
    type Change = fn(&mut Vec<Vec<CrossSectionDataSet>>);
    let cases: [(Change, &str); 11] = [
        (|b| b.clear(), "no bands"),
        (|b| b[1].clear(), "band 1 has no data sets"),
        (
            |b| b[2][1].pressure = b[2][2].pressure,
            "band 2 has two data sets at 290 K and 93",
        ),
        (
            |b| b[0][1].temperature = 0.0,
            "band 0, data set 1: temperature 0 K",
        ),
        (|b| b[0][1].temperature = f64::NAN, "finite and positive"),
        (
            |b| b[0][1].pressure = -1.0,
            "band 0, data set 1: pressure -1 Pa",
        ),
        (
            |b| b[0][1].pressure = f64::INFINITY,
            "finite and non-negative",
        ),
        (
            |b| b[1][0].cross_section.truncate(7),
            "40 wavenumbers, but 7 cross sections",
        ),
        (
            |b| b[0][0].cross_section[4] = f64::NAN,
            "cross section at index 4 is not finite",
        ),
        (
            |b| {
                b[1][0].wavenumber.truncate(1);
                b[1][0].cross_section.truncate(1);
            },
            "at least 2",
        ),
        (|b| b[2][1].wavenumber.reverse(), "must increase"),
    ];
    for (change, expected) in cases {
        let mut b = bands();
        change(&mut b);
        let message = message(CrossSectionTable::new(b));
        assert!(message.contains(expected), "{message:?}, not {expected:?}");
    }
    let (table, mut out) = (table(), [7.0; 2]);
    let good = Condition::new(280.0, 1e5, 0.01);
    for (grid, condition, grad, expected) in [
        ([1.0, 1.0], good, [1.0; 2], "not strictly increasing"),
        (
            [1.0, 2.0],
            Condition::new(280.0, -1.0, 0.01),
            [1.0; 2],
            "pressure",
        ),
        ([1.0, 2.0], Condition::new(280.0, 1e5, 1.5), [1.0; 2], "vmr"),
        ([1.0, 2.0], good, [1.0, f64::NAN], "grad"),
    ] {
        let vjp = table.cross_section_vjp(&grid, &[condition], &grad, None);
        let message_of_vjp = message(vjp);
        assert!(message_of_vjp.contains(expected), "{message_of_vjp:?}");
        if expected != "grad" {
            let values = table.cross_section(&grid, &[condition], &mut out, None);
            assert_eq!(message(values), message_of_vjp);
        }
        assert_eq!(out, [7.0; 2]);
    }
    let short = table.cross_section_vjp(&[1.0, 2.0], &[good], &[1.0; 3], None);
    assert!(message(short).contains('3'));
}

fn file(name: &str, text: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("tabulated")
        .join(name);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, text).unwrap();
    path
}

/// The values of a data set, ten per line; what fills the last one is no data.
fn values(set: &CrossSectionDataSet, filling: &str) -> String {
    let lines = set.cross_section.chunks(10).map(|ten| {
        let line: String = ten.iter().map(|v| format!("{v:>10.3E}")).collect();
        line + &filling.repeat(10 - ten.len()) + "\n"
    });
    lines.collect()
}

/// A data set in HITRAN's format.
fn hitran(
    molecule: &str,
    source: (&str, &str),
    set: &CrossSectionDataSet,
    resolution: &str,
) -> String {
    let largest = set.cross_section.iter().fold(f64::MIN, |m, &v| m.max(v));
    let header = format!(
        "{molecule:>20}{:>10.4}{:>10.4}{:>7}{:>7.1}{:>6.1}{largest:>10.3E}{resolution:>5}{:>15}    \
         {:>3}{:>3}\n",
        set.wavenumber[0],
        set.wavenumber[set.wavenumber.len() - 1],
        set.wavenumber.len(),
        set.temperature,
        set.pressure / TORR,
        "CFC-0 made up",
        source.0,
        source.1,
    );
    header + &values(set, " 0.000E+00")
}

/// Files of one data set each, as HITRANonline gives them: (broadener, reference, T, p in torr, first
/// and last wavenumber).
type Series<'a> = &'a [(&'a str, &'a str, f64, f64, f64, f64)];

fn files(name: &str, series: Series) -> Vec<PathBuf> {
    let one = |(i, &(broadener, reference, t, torr, first, last))| {
        let set = set(t, torr, first, last, 57);
        let text = hitran("CX4", (broadener, reference), &set, "0.01");
        file(&format!("{name}/{i}.xsc"), &text)
    };
    series.iter().enumerate().map(one).collect()
}

/// The first and the last wavenumber of a band, and the temperatures and pressures (torr) of its data
/// sets.
type Summary = (f64, f64, Vec<(f64, f64)>);

fn summary(table: &CrossSectionTable) -> Vec<Summary> {
    let one = |band: &Vec<CrossSectionDataSet>| {
        let first = band.iter().map(|s| s.wavenumber[0]);
        let last = band.iter().map(|s| *s.wavenumber.last().unwrap());
        let state = |s: &CrossSectionDataSet| (s.temperature, (s.pressure / TORR * 1e6).round());
        (
            first.fold(f64::INFINITY, f64::min),
            last.fold(0.0, f64::max),
            band.iter().map(state).map(|(t, p)| (t, p / 1e6)).collect(),
        )
    };
    table.bands().iter().map(one).collect()
}

fn assert_close(read: &CrossSectionDataSet, expected: &CrossSectionDataSet) {
    assert_eq!(read.temperature, expected.temperature);
    assert!((read.pressure - expected.pressure).abs() <= 1e-12 * expected.pressure);
    assert_eq!(read.wavenumber.len(), expected.wavenumber.len());
    for (x, y) in read.wavenumber.iter().zip(&expected.wavenumber) {
        assert!((x - y).abs() <= 1e-12 * y, "{x} vs {y}");
    }
    assert_eq!(read.wavenumber.last(), expected.wavenumber.last());
    for (x, y) in read.cross_section.iter().zip(&expected.cross_section) {
        assert!((x - y).abs() <= 5.1e-4 * y.abs(), "{x:e} vs {y:e}");
    }
}

/// Several data sets in a file or a file for each, with either line ending, filled or short last
/// lines, and a resolution that needs more than its five columns.
#[test]
fn reads_hitran_files() {
    let (a, b) = (
        set(228.2, 7.5, 800.0, 900.0, 40),
        set(250.0, 160.0, 800.0, 900.0, 33),
    );
    let one = hitran("CX4", ("air", "3"), &a, "0.03");
    let two = hitran("CX4", ("air", "3"), &b, "0.0225");
    let both = one.clone() + &two;
    let blank = " 0.000E+00";
    for paths in [
        vec![file("both.xsc", &both)],
        vec![file("one.xsc", &one), file("two.xsc", &two)],
        vec![file("dos.xsc", &both.replace('\n', "\r\n"))],
        vec![file("short.xsc", &both.replace(blank, ""))],
        vec![file("junk.xsc", &both.replace(blank, "      ****"))],
        vec![file("eof.xsc", &(both.clone() + " \u{1a}\n"))],
    ] {
        let table = read_hitran_xsc(&paths, &["AIR"], &[3]).unwrap();
        assert_eq!(table, read_hitran_xsc(&paths, &[], &[]).unwrap());
        assert_eq!(table.molecule(), "CX4");
        let [band] = table.bands() else {
            panic!("{} bands", table.bands().len());
        };
        assert_eq!(band.len(), 2);
        assert_close(&band[0], &a);
        assert_close(&band[1], &b);
    }
}

/// Bands by their ranges, in order whatever that of the files; temperatures that scatter around the
/// same one, unless they have the same pressure.
#[test]
fn data_sets_are_sorted_into_bands_and_temperatures() {
    let series: Series = &[
        ("air", "1", 202.4, 100.0, 1050.0, 1120.0),
        ("air", "1", 216.3, 100.0, 1050.0, 1120.0),
        ("air", "1", 201.8, 7.5, 810.0, 880.0),
        ("air", "1", 202.3, 50.0, 812.0, 878.0),
        ("air", "1", 204.3, 200.0, 810.0, 880.0),
        ("air", "1", 216.0, 50.0, 810.0, 880.0),
        ("air", "1", 217.0, 50.0, 810.0, 880.0),
        ("air", "1", 875.0, 50.0, 875.0, 905.0),
    ];
    let mut paths = files("bands", series);
    let table = read_hitran_xsc(&paths, &[], &[]).unwrap();
    let mean = (201.8 + 202.3 + 204.3) / 3.0;
    assert_eq!(
        summary(&table),
        [
            (
                810.0,
                880.0,
                vec![
                    (mean, 7.5),
                    (mean, 50.0),
                    (mean, 200.0),
                    (216.0, 50.0),
                    (217.0, 50.0)
                ]
            ),
            (875.0, 905.0, vec![(875.0, 50.0)]),
            (1050.0, 1120.0, vec![(202.4, 100.0), (216.3, 100.0)]),
        ]
    );
    paths.reverse();
    assert_eq!(
        summary(&read_hitran_xsc(&paths, &[], &[]).unwrap()),
        summary(&table)
    );
    // Joined with another table, its bands replace those before them.
    let other = files("other", &[("air", "9", 250.0, 80.0, 700.0, 1200.0)]);
    let mut all = read_hitran_xsc(&other, &[], &[]).unwrap().bands().to_vec();
    all.extend_from_slice(table.bands());
    let joined = CrossSectionTable::new(all).unwrap();
    let sigma = |table: &CrossSectionTable| {
        let mut out = [0.0; 2];
        let c = [Condition::new(230.0, 1e4, 0.0)];
        table
            .cross_section(&[850.0, 950.0], &c, &mut out, None)
            .unwrap();
        out
    };
    let (joined, table) = (sigma(&joined), sigma(&table));
    assert_eq!(joined[0], table[0]);
    assert!(joined[1] != 0.0 && table[1] == 0.0);
}

/// Different sources of a band are not mixed unless they are asked for.
#[test]
fn sources_are_chosen() {
    let series: Series = &[
        ("air", "14", 210.0, 100.0, 810.0, 880.0),
        ("air", "14", 270.0, 100.0, 810.0, 880.0),
        ("", "14", 270.0, 0.0, 810.0, 880.0),
        ("N2", "27", 230.0, 760.0, 800.0, 890.0),
        ("N2", "27", 290.0, 760.0, 1000.0, 1100.0),
        ("air", "14", 290.0, 100.0, 1200.0, 1300.0),
    ];
    let paths = files("sources", series);
    let read = |broadeners: &[&str], references: &[u32]| {
        read_hitran_xsc(&paths, broadeners, references).map(|t| {
            let bands = summary(&t).into_iter();
            bands
                .map(|b| (b.0, b.2.iter().map(|s| s.0).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
        })
    };
    for (broadeners, references, expected) in [
        (
            &[][..],
            &[][..],
            "more than one broadener from 800 to 890 cm⁻¹: N2, air, self",
        ),
        (&[], &[14], "more than one broadener from 810 to 880 cm⁻¹"),
        (
            &["self", "N2"],
            &[],
            "more than one reference from 800 to 890 cm⁻¹: 27, 14",
        ),
        (
            &["He"],
            &[],
            "the broadeners air, self, N2 and the references 14, 27",
        ),
        (&["air"], &[27], "no data set has"),
    ] {
        let message = message(read(broadeners, references));
        assert!(message.contains(expected), "{message:?}, not {expected:?}");
    }
    assert_eq!(
        read(&["air"], &[]).unwrap(),
        [(810.0, vec![210.0, 270.0]), (1200.0, vec![290.0])]
    );
    assert_eq!(
        read(&["Self", "air"], &[]).unwrap(),
        [(810.0, vec![210.0, 270.0, 270.0]), (1200.0, vec![290.0])]
    );
    assert_eq!(
        read(&[], &[27]).unwrap(),
        [(800.0, vec![230.0]), (1000.0, vec![290.0])]
    );
    assert_eq!(
        read(&["N2", "air"], &[14, 27]).unwrap()[0],
        (800.0, vec![210.0, 230.0, 270.0])
    );
    // A header can end before both; no choice is then needed.
    let set = set(250.0, 0.0, 810.0, 880.0, 20);
    let text = hitran("CX4", ("", ""), &set, "0.0225");
    let bare = [file("bare.xsc", &text)];
    let table = read_hitran_xsc(&bare, &[], &[]).unwrap();
    assert_eq!(table, read_hitran_xsc(&bare, &["self"], &[0]).unwrap());
    assert!(message(read_hitran_xsc(&bare, &["air"], &[])).contains("self and the references 0"));
}

#[test]
fn hitran_series_that_do_not_fit_are_errors() {
    let twice: Series = &[
        ("air", "1", 210.0, 100.0, 810.0, 880.0),
        ("air", "1", 210.0, 100.0, 811.0, 879.0),
    ];
    let error = message(read_hitran_xsc(&files("twice", twice), &[], &[]));
    assert!(error.contains("two data sets at 210 K"), "{error:?}");
    let none: [PathBuf; 0] = [];
    assert!(message(read_hitran_xsc(&none, &[], &[])).contains("no files"));
    let good = hitran(
        "CX4",
        ("air", "1"),
        &set(200.0, 100.0, 800.0, 900.0, 25),
        "0.01",
    );
    let other = good.replace("CX4", "CY4").replace("200.0", "210.0");
    let paths = [file("cx4.xsc", &good), file("cy4.xsc", &other)];
    match read_hitran_xsc(&paths, &[], &[]) {
        Err(Error::Parse {
            path, line_number, ..
        }) => assert_eq!((path, line_number), (paths[1].display().to_string(), 1)),
        other => panic!("{other:?}"),
    }
}

#[test]
fn malformed_files_are_errors_with_the_line() {
    let one = |t| {
        hitran(
            "CX4",
            ("air", "1"),
            &set(t, 100.0, 800.0, 900.0, 25),
            "0.01",
        )
    };
    let (good, other) = (one(200.0), one(210.0));
    let lines: Vec<&str> = good.lines().collect();
    let cut = |n: usize| lines[..n].join("\n");
    let changed = |from: &str, to: &str| {
        assert!(other.contains(from), "{from:?}");
        good.clone() + &other.replacen(from, to, 1)
    };
    let first = &other.lines().nth(1).unwrap()[..10];
    let cases = [
        (String::new(), 0, "no data sets"),
        (cut(3), 1, "ends after 20 of the 25 values"),
        (cut(1), 1, "ends after 0 of the 25 values"),
        (
            cut(3) + "\n" + &lines[3][..40],
            4,
            "the cross section, \"\", is not",
        ),
        (good.clone() + &lines[1][..50], 5, "expected the header"),
        (good.clone() + lines[1], 5, "in the header, "),
        (
            changed("  210.0", "  2l0.0"),
            5,
            "temperature in the header, \"2l0.0\"",
        ),
        (changed("  210.0", "  -10.0"), 5, "temperature -10 K"),
        (
            changed(" 100.0", " l00.0"),
            5,
            "pressure in the header, \"l00.0\"",
        ),
        (changed(" 100.0", "-100.0"), 5, "pressure -1"),
        (
            changed("     25", "   25.0"),
            5,
            "number of points in the header, \"25.0\"",
        ),
        (changed("     25", "      1"), 5, "at least 2 wavenumbers"),
        (changed("     25", "      0"), 5, "at least 2 wavenumbers"),
        (changed("     25", "99999999"), 5, "is not a number"),
        (changed("  900.0000", "  700.0000"), 5, "must increase"),
        (changed("  900.0000", "       NaN"), 5, "not finite"),
        (changed("CX4", "CY4"), 5, "\"CY4\", after those of \"CX4\""),
        (
            changed(first, " l.000E-18"),
            6,
            "cross section, \"l.000E-18\"",
        ),
        (changed(first, "       NaN"), 5, "not finite"),
        (good.replace("made up", "m\u{e4}de up"), 1, "ASCII"),
    ];
    for (i, (text, line, expected)) in cases.into_iter().enumerate() {
        let path = file(&format!("bad{i}.xsc"), &text);
        match read_hitran_xsc(&[&path], &[], &[]) {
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
    let missing = read_hitran_xsc(&[file("x.xsc", "").with_file_name("no.xsc")], &[], &[]);
    assert!(matches!(missing, Err(Error::Io { .. })), "{missing:?}");
}

/// The header of LBLRTM's tables, and the values.
fn lblrtm(header: &str, set: &CrossSectionDataSet) -> String {
    header.to_owned() + "\n" + &values(set, "")
}

/// An index as LBLRTM's `FSCDXS`: (name, files).
fn index(name: &str, rows: &[(&str, &[&str])]) -> PathBuf {
    let mut text =
        "MOLECULE       V1        V2        DV     NTEMP    FORMAT    FILE1     FILE2\n\n"
            .to_owned();
    for (molecule, files) in rows {
        let names: String = files.iter().map(|f| format!("{f:<10}")).collect();
        let n = files.len();
        text += &format!("{molecule:<10}  800.0000  900.0000 .10000000{n:5}          N    ");
        text += &format!("{names:<60}    0\n");
    }
    file(name, &text)
}

/// The irregularities that LBLRTM's tables have.
#[test]
fn reads_lblrtm_tables() {
    let sets: Vec<CrossSectionDataSet> = [203.0, 233.0, 293.0]
        .iter()
        .zip([40.0, 170.5, 760.0])
        .map(|(&t, torr)| set(t, torr, 800.0, 900.0, 28))
        .collect();
    // The number of points and what follows it are not always in the same columns.
    let headers = [
        "       CX4  800.0000  900.0000        28  203.0000   40.0000 1.000E-18  NCAR    CFC-0  ",
        "       CX4  800.0000  900.0000         28    233.00   170.500 1.000 E-18  HITRAN  air 31",
        "       CX4  800.0000  900.0000        28      293.      760.  1.00E-18   LBLRTM",
    ];
    for (i, (header, set)) in headers.iter().zip(&sets).enumerate() {
        let mut text = lblrtm(header, set);
        if i == 1 {
            text = text.replace('\n', "\r\n") + " \u{1a}";
        }
        file(&format!("xs/CX4AT{}", i + 1), &text);
    }
    // HITRAN's layout, a range that touches the name, and a name of more than ten characters.
    let far = set(270.0, 5.0, 1200.0, 1300.0, 31);
    file("xs/HITRAN", &hitran("CX4", ("N2", "88"), &far, "0.112"));
    let uv = set(270.0, 5.0, 26106.467, 34918.692, 31);
    let touching = "        XO26106.467034918.6920        31     270.0    5.0000 1.000E-18";
    file("xs/TOUCHES", &lblrtm(touching, &uv));
    let long = "C2HX2Y3CX2Z 800.0000  900.0000         28    203.00    40.000 1.000E-18";
    file("xs/LONGAT1", &lblrtm(long, &sets[0]));
    let long = "C2HX2Y3CX2Z 800.0000  900.0000         28    293.00   760.000 1.000E-18";
    file("xs/LONGAT2", &lblrtm(long, &sets[2]));
    // Only the first data set of a file is used.
    let two = lblrtm(headers[0], &sets[0]) + &lblrtm(headers[1], &sets[1]);
    file("xs/TWO", &two);
    let path = index(
        "FSCDXS",
        &[
            ("F0", &["xs/CX4AT3", "xs/CX4AT2", "xs/CX4AT1"]),
            ("F0", &["xs/HITRAN"]),
            ("XO", &["xs/TOUCHES"]),
            ("C2HX2", &["xs/LONGAT1", "xs/LONGAT2"]),
            ("TWO", &["xs/TWO"]),
            ("NOFILES", &[]),
            ("GONE", &["xs/GONE"]),
        ],
    );
    let text = std::fs::read_to_string(&path).unwrap();
    // Names of ten characters touch, and tabs can follow them.
    assert!(text.contains("xs/LONGAT1xs/LONGAT2"));
    file("FSCDXS", &text.replace("xs/TWO    ", "xs/TWO\t\t\t\t"));
    for name in ["F0", "f0"] {
        let table = read_lblrtm_xs(&path, name).unwrap();
        assert_eq!(table.molecule(), "CX4");
        let [near, last] = table.bands() else {
            panic!("{} bands", table.bands().len());
        };
        assert_eq!((near.len(), last.len()), (3, 1));
        for (read, expected) in near.iter().zip(&sets) {
            assert_close(read, expected);
        }
        assert_close(&last[0], &far);
    }
    for (name, molecule, expected) in [
        ("XO", "XO", &[&uv][..]),
        ("C2HX2", "C2HX2Y3CX2Z", &[&sets[0], &sets[2]]),
        ("TWO", "CX4", &[&sets[0]]),
    ] {
        let table = read_lblrtm_xs(&path, name).unwrap();
        assert_eq!(table.molecule(), molecule);
        assert_eq!(
            (table.bands().len(), table.bands()[0].len()),
            (1, expected.len())
        );
        for (read, expected) in table.bands()[0].iter().zip(expected) {
            assert_close(read, expected);
        }
    }

    let unknown = message(read_lblrtm_xs(&path, "F1"));
    assert!(
        unknown.ends_with("it has F0, XO, C2HX2, TWO, NOFILES, GONE"),
        "{unknown:?}"
    );
    match read_lblrtm_xs(&path, "NOFILES") {
        Err(Error::Parse { line_number, .. }) => assert_eq!(line_number, 8),
        other => panic!("{other:?}"),
    }
    let gone = read_lblrtm_xs(&path, "GONE");
    assert!(
        matches!(&gone, Err(Error::Io { path, .. }) if path.ends_with("GONE")),
        "{gone:?}"
    );
}
