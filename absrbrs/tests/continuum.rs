//! The water-vapour continuum through the public API: σ against the formulas written out, its
//! derivatives against finite differences, the paths and threads, and the reader of AER's netCDF
//! file, on made-up coefficients and files built byte by byte.

use std::path::PathBuf;

use absrbrs::continuum::{WaterCoefficients, WaterContinuum};
use absrbrs::io::{ForeignContinuum, read_mt_ckd_water};
use absrbrs::{Condition, Error, State};

const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];
const NODES: usize = 24;

/// Made-up coefficients at −20, −10, …, 210 cm⁻¹, falling as those of a real continuum do.
fn coefficients() -> WaterCoefficients {
    let each = |f: &dyn Fn(f64) -> f64| (0..NODES).map(|i| f(i as f64)).collect();
    WaterCoefficients {
        wavenumber: each(&|i| 10.0 * i - 20.0),
        self_coefficient: each(&|i| 3e-21 * (-0.12 * i).exp() * (1.2 + (1.7 * i).sin())),
        self_exponent: each(&|i| 6.0 - 0.1 * i + (0.9 * i).cos()),
        foreign_coefficient: each(&|i| 9e-23 * (-0.15 * i).exp() * (1.3 + (2.3 * i).cos())),
        reference_temperature: 296.0,
        reference_pressure: 101_300.0,
    }
}

fn continuum() -> WaterContinuum {
    WaterContinuum::new(coefficients()).unwrap()
}

/// Off the nodes and on them, before the first and beyond the last.
fn grid() -> Vec<f64> {
    (0..2601).map(|i| -30.0 + 0.1 * f64::from(i)).collect()
}

const CONDITIONS: [Condition; 5] = [
    Condition::new(296.0, 101_325.0, 0.01),
    Condition::new(260.0, 5e4, 1.0),
    Condition::new(210.0, 2e3, 0.0),
    Condition::new(1000.0, 3e5, 0.4),
    Condition::new(280.0, 0.0, 0.1),
];

/// σ and the three derivatives, `[σ, T, p, VMR][condition][point]`.
fn everything(conditions: &[Condition], pool: Option<&rayon::ThreadPool>) -> Vec<f64> {
    let grid = grid();
    let n = grid.len() * conditions.len();
    let mut all = vec![f64::NAN; 4 * n];
    let (out, jac) = all.split_at_mut(n);
    continuum()
        .cross_section_state_jacobian(&grid, conditions, &STATES, out, jac, pool)
        .unwrap();
    all
}

/// σ at a node: R (C_s tⁿ p_self + C_f p_air) t/p_ref, with the exponentials of the radiation term
/// written out.
fn at_node(c: &WaterCoefficients, i: usize, k: &Condition) -> f64 {
    let nu = c.wavenumber[i];
    let q = (-1.438_776_877_503_933_8 * nu / k.temperature).exp();
    let radiation = nu * (1.0 - q) / (1.0 + q);
    let t = 296.0 / k.temperature;
    let (own, air) = (k.vmr * k.pressure, (1.0 - k.vmr) * k.pressure);
    let sum = c.self_coefficient[i] * (c.self_exponent[i] * t.ln()).exp() * own
        + c.foreign_coefficient[i] * air;
    1e-4 * radiation * sum * t / 101_300.0
}

/// σ is the formula at the nodes, the cubic with the slopes of the chords between them (straight
/// lines beyond the ends for the outer slopes), and zero outside.
#[test]
fn values_follow_the_formula() {
    let c = coefficients();
    let (grid, all) = (grid(), everything(&CONDITIONS, None));
    for (j, condition) in CONDITIONS.iter().enumerate() {
        let mut v: Vec<f64> = (0..NODES).map(|i| at_node(&c, i, condition)).collect();
        v.insert(0, 2.0 * v[0] - v[1]);
        v.push(2.0 * v[NODES] - v[NODES - 1]);
        for (i, &nu) in grid.iter().enumerate() {
            let got = all[j * grid.len() + i];
            if !(-20.0..=210.0).contains(&nu) {
                assert_eq!(got, 0.0, "ν = {nu}");
                continue;
            }
            let k = (((nu + 20.0) / 10.0).floor() as usize).min(NODES - 2);
            let s = (nu - c.wavenumber[k]) / 10.0;
            let [a, b, c, d] = [v[k], v[k + 1], v[k + 2], v[k + 3]];
            // Hermite's cubic through b and c with the slopes (c − a)/2 and (d − b)/2.
            let (m0, m1) = (0.5 * (c - a), 0.5 * (d - b));
            let expected = b
                + s * m0
                + s * s * (3.0 * (c - b) - 2.0 * m0 - m1)
                + s * s * s * (2.0 * (b - c) + m0 + m1);
            let size = a.abs() + b.abs() + c.abs() + d.abs();
            assert!(
                (got - expected).abs() <= 1e-13 * size,
                "{condition:?}, ν = {nu}: {got:e} vs {expected:e}"
            );
        }
    }
}

/// Each derivative against Richardson-extrapolated central differences, relative to the largest
/// value of the row nearby (the row falls by orders of magnitude and crosses zero).
#[test]
fn derivatives_match_finite_differences() {
    let grid = grid();
    let n = grid.len();
    for condition in &CONDITIONS[..4] {
        let all = everything(&[*condition], None);
        for (k, state) in STATES.iter().enumerate() {
            let (h, step): (f64, fn(&mut Condition, f64)) = match state {
                State::Temperature => (1e-3 * condition.temperature, |c, h| c.temperature += h),
                State::Pressure => (1e-2 * condition.pressure, |c, h| c.pressure += h),
                // σ is linear in the VMR: a one-sided difference does at its ends.
                _ => (0.01, |c, h| c.vmr += h),
            };
            let at = |h: f64| {
                let mut c = *condition;
                step(&mut c, h);
                everything(&[c], None)[..n].to_vec()
            };
            let slope = |a: f64, b: f64| -> Vec<f64> {
                let (a, b, h) = (at(a), at(b), b - a);
                a.iter().zip(&b).map(|(a, b)| (b - a) / h).collect()
            };
            let one_sided = !matches!(state, State::Temperature | State::Pressure);
            let (d1, d2) = match condition.vmr {
                v if one_sided && v >= 0.5 => (slope(-h, 0.0), slope(-h, 0.0)),
                _ if one_sided => (slope(0.0, h), slope(0.0, h)),
                _ => (slope(-h, h), slope(-h / 2.0, h / 2.0)),
            };
            let row = &all[(k + 1) * n..(k + 2) * n];
            for i in 0..n {
                let near = &row[i.saturating_sub(100)..(i + 101).min(n)];
                let size = near.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let expected = (4.0 * d2[i] - d1[i]) / 3.0;
                assert!(
                    (row[i] - expected).abs() <= 1e-9 * size,
                    "{condition:?}, {state:?}, ν = {}: {:e} vs {expected:e}",
                    grid[i],
                    row[i]
                );
            }
        }
    }
}

/// The values and each row are bitwise the same alone, with others, on a pool and on a part of
/// the grid (here longer than one tile).
#[test]
fn paths_and_threads_agree_bitwise() {
    let c = continuum();
    let grid: Vec<f64> = (0..20_000).map(|i| -25.0 + 0.012 * f64::from(i)).collect();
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
        assert_eq!(run(&[state], None), (out.clone(), row.clone()));
        let other = STATES[(k + 1) % 3];
        let two = run(&[other, state], None);
        assert_eq!((&two.0, &two.1[n..]), (&out, &row[..]));
    }
    let mut values = vec![f64::NAN; n];
    c.cross_section(&grid, &CONDITIONS, &mut values, Some(&pool))
        .unwrap();
    assert_eq!(values, out);
    let part = &grid[7000..17_000];
    let mut values = vec![f64::NAN; part.len()];
    c.cross_section(part, &CONDITIONS[..1], &mut values, None)
        .unwrap();
    assert_eq!(values, out[7000..17_000]);
    // Entirely outside the nodes, and nothing at all.
    let mut values = [f64::NAN; 2];
    c.cross_section(&[211.0, 5e3], &CONDITIONS[..1], &mut values, None)
        .unwrap();
    assert_eq!(values, [0.0; 2]);
    c.cross_section(&[], &CONDITIONS, &mut [], None).unwrap();
    c.cross_section(part, &[], &mut [], None).unwrap();
}

fn message<T: std::fmt::Debug>(result: Result<T, Error>) -> String {
    match result {
        Err(Error::InvalidInput(message)) => message,
        other => panic!("{other:?}"),
    }
}

#[test]
fn invalid_coefficients_are_errors() {
    type Change = fn(&mut WaterCoefficients);
    let cases: [(Change, &str); 11] = [
        (|c| *c = WaterCoefficients::default(), "at least 2 nodes"),
        (|c| c.self_exponent.truncate(23), "self_exponent has 23"),
        (|c| c.wavenumber[3] = f64::NAN, "wavenumber must be finite"),
        (|c| c.self_coefficient[5] = -1e-30, "non-negative"),
        (|c| c.foreign_coefficient[0] = f64::INFINITY, "at index 0"),
        (|c| c.wavenumber[4] += 0.1, "equal steps"),
        (|c| c.wavenumber.reverse(), "equal steps"),
        (|c| c.wavenumber.fill(5.0), "equal steps"),
        (|c| c.reference_temperature = 0.0, "reference_temperature"),
        (|c| c.reference_pressure = f64::NAN, "reference_pressure"),
        (|c| c.reference_pressure = -1.0, "positive"),
    ];
    for (change, expected) in cases {
        let mut c = coefficients();
        change(&mut c);
        let message = message(WaterContinuum::new(c));
        assert!(message.contains(expected), "{message:?}, not {expected:?}");
    }
}

#[test]
fn invalid_calls_are_errors_and_leave_the_buffers() {
    let c = continuum();
    let good = [Condition::new(280.0, 1e5, 0.01)];
    let mut out = [7.0; 2];
    let mut jac = [7.0; 4];
    for (grid, condition, expected) in [
        ([1.0, 1.0], good[0], "not strictly increasing"),
        ([1.0, f64::NAN], good[0], "not finite"),
        ([1.0, 2.0], Condition::new(0.0, 1e5, 0.01), "temperature"),
        ([1.0, 2.0], Condition::new(280.0, 1e5, 1.5), "vmr"),
    ] {
        let m = message(c.cross_section(&grid, &[condition], &mut out, None));
        assert!(m.contains(expected), "{m}");
    }
    let grid = [1.0, 2.0];
    let m = message(c.cross_section(&grid, &good, &mut out[..1], None));
    assert!(m.contains("out has 1"), "{m}");
    let twice = [State::Pressure; 2];
    let m = message(c.cross_section_state_jacobian(&grid, &good, &twice, &mut out, &mut jac, None));
    assert!(m.contains("twice"), "{m}");
    let m = message(c.cross_section_state_jacobian(
        &grid,
        &good,
        &STATES[..1],
        &mut out,
        &mut jac,
        None,
    ));
    assert!(m.contains("jac has 4"), "{m}");
    assert_eq!((out, jac), ([7.0; 2], [7.0; 4]));
}

/// A netCDF file in the classic format, built by the format's specification.
struct Builder {
    version: u8,
    dimensions: Vec<(&'static str, u32)>,
    /// Name, dimensions, type (5 or 6) and values.
    variables: Vec<(&'static str, Vec<u32>, u32, Vec<f64>)>,
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u32).to_be_bytes());
    out.extend(s.as_bytes());
    out.resize(out.len().next_multiple_of(4), 0);
}

fn attributes(out: &mut Vec<u8>, texts: &[(&str, &str)]) {
    out.extend(0x0Cu32.to_be_bytes());
    out.extend((texts.len() as u32 + 1).to_be_bytes());
    // One that is not text: three shorts, padded.
    string(out, "numbers");
    out.extend(3u32.to_be_bytes());
    out.extend(3u32.to_be_bytes());
    out.extend([0, 1, 0, 2, 0, 3, 0, 0]);
    for (name, text) in texts {
        string(out, name);
        out.extend(2u32.to_be_bytes());
        string(out, text);
    }
}

impl Builder {
    /// AER's variables, with `coefficients()`.
    fn mt_ckd() -> Builder {
        let c = coefficients();
        let closure = c.foreign_coefficient.iter().map(|v| 2.0 * v).collect();
        Builder {
            version: 1,
            dimensions: vec![("unused", 3), ("wavenumbers", NODES as u32)],
            variables: vec![
                ("wavenumbers", vec![1], 6, c.wavenumber),
                ("self_absco_ref", vec![1], 6, c.self_coefficient),
                ("for_absco_ref", vec![1], 6, c.foreign_coefficient),
                ("for_closure_absco_ref", vec![1], 6, closure),
                ("self_texp", vec![1], 6, c.self_exponent),
                ("ref_press", vec![], 6, vec![1013.0]),
                ("ref_temp", vec![], 5, vec![296.0]),
            ],
        }
    }

    fn header(&self, begins: &[u64]) -> Vec<u8> {
        let mut out = vec![b'C', b'D', b'F', self.version, 0, 0, 0, 0];
        out.extend(0x0Au32.to_be_bytes());
        out.extend((self.dimensions.len() as u32).to_be_bytes());
        for (name, n) in &self.dimensions {
            string(&mut out, name);
            out.extend(n.to_be_bytes());
        }
        attributes(&mut out, &[("Title", "Made-up continuum - 0.0   ")]);
        out.extend(0x0Bu32.to_be_bytes());
        out.extend((self.variables.len() as u32).to_be_bytes());
        for ((name, dims, kind, values), begin) in self.variables.iter().zip(begins) {
            string(&mut out, name);
            out.extend((dims.len() as u32).to_be_bytes());
            for d in dims {
                out.extend(d.to_be_bytes());
            }
            attributes(&mut out, &[("units", "cm-1")]);
            out.extend(kind.to_be_bytes());
            let size = if *kind == 5 { 4 } else { 8 };
            out.extend((size * values.len() as u32).to_be_bytes());
            if self.version == 2 {
                out.extend(begin.to_be_bytes());
            } else {
                out.extend((*begin as u32).to_be_bytes());
            }
        }
        out
    }

    fn bytes(&self) -> Vec<u8> {
        let mut at = self.header(&vec![0; self.variables.len()]).len() as u64;
        let mut begins = Vec::new();
        let mut data = Vec::new();
        for (_, _, kind, values) in &self.variables {
            begins.push(at);
            for v in values {
                match kind {
                    5 => data.extend((*v as f32).to_be_bytes()),
                    _ => data.extend(v.to_be_bytes()),
                }
            }
            data.resize(data.len().next_multiple_of(4), 0);
            at = begins[0] + data.len() as u64;
        }
        let mut out = self.header(&begins);
        out.extend(data);
        out
    }
}

/// `bytes` in a file of its own, in a directory that `drop` removes.
struct TestFile(PathBuf);

impl TestFile {
    fn new(name: &str, bytes: &[u8]) -> TestFile {
        let dir = std::env::temp_dir().join(format!("absrbrs-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("continuum.nc"), bytes).unwrap();
        TestFile(dir)
    }

    fn read(&self, foreign: ForeignContinuum) -> absrbrs::Result<WaterContinuum> {
        read_mt_ckd_water(self.0.join("continuum.nc"), foreign)
    }
}

impl Drop for TestFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn reads_both_classic_formats() {
    for version in [1, 2] {
        let mut builder = Builder::mt_ckd();
        builder.version = version;
        let file = TestFile::new(&format!("cdf{version}"), &builder.bytes());
        let c = file.read(ForeignContinuum::default()).unwrap();
        assert_eq!(c.coefficients(), &coefficients());
        assert_eq!(c.title(), "Made-up continuum - 0.0");
        let closure = file.read(ForeignContinuum::Closure).unwrap();
        let mut expected = coefficients();
        for v in &mut expected.foreign_coefficient {
            *v *= 2.0;
        }
        assert_eq!(closure.coefficients(), &expected);
    }
}

#[test]
fn damaged_files_are_errors_with_the_path() {
    let good = Builder::mt_ckd().bytes();
    let format = |name: &str, bytes: &[u8]| match TestFile::new(name, bytes)
        .read(ForeignContinuum::Standard)
    {
        Err(Error::Format { path, message }) => {
            assert!(path.ends_with("continuum.nc"), "{path}");
            message
        }
        other => panic!("{name}: {other:?}"),
    };
    assert!(format("empty", b"").contains("not a netCDF file"));
    assert!(format("text", b"wavenumber,self\n").contains("not a netCDF file"));
    assert!(format("hdf5", b"\x89HDF\r\n\x1a\n0000").contains("nccopy"));
    // Cut anywhere, the file is an error (never a panic, nor other values).
    for n in (4..good.len()).step_by(37) {
        let message = format("cut", &good[..n]);
        assert!(message.contains("ends"), "{n}: {message}");
    }
    type Change = fn(&mut Builder);
    let cases: [(&str, Change, &str); 6] = [
        ("missing", |b| drop(b.variables.remove(4)), "\"self_texp\""),
        ("vector", |b| b.variables[6].1 = vec![0], "not a scalar"),
        ("unlimited", |b| b.dimensions[1].1 = 0, "unlimited"),
        ("dimension", |b| b.variables[0].1 = vec![9], "dimension"),
        ("negative", |b| b.variables[1].3[2] = -1.0, "non-negative"),
        ("type", |b| b.variables[0].2 = 4, "not floating-point"),
    ];
    for (name, change, expected) in cases {
        let mut builder = Builder::mt_ckd();
        change(&mut builder);
        if name == "vector" {
            builder.variables[6].3 = vec![296.0; 3];
        }
        let message = format(name, &builder.bytes());
        assert!(message.contains(expected), "{name}: {message}");
    }
    let missing = read_mt_ckd_water("/nonexistent/continuum.nc", ForeignContinuum::Standard);
    assert!(matches!(missing, Err(Error::Io { .. })), "{missing:?}");
}

/// Any byte of the header may be wrong: an error or a result, never a panic or an allocation of a
/// size that the file claims.
#[test]
fn a_wrong_byte_never_panics() {
    let good = Builder::mt_ckd().bytes();
    let header = good.len() - Builder::mt_ckd().variables.len() * 8;
    let file = TestFile::new("byte", &good);
    for at in 0..header.min(1200) {
        for value in [0u8, 0x7F, 0xFF] {
            let mut bytes = good.clone();
            bytes[at] = value;
            std::fs::write(file.0.join("continuum.nc"), &bytes).unwrap();
            let _ = file.read(ForeignContinuum::Standard);
        }
    }
}
