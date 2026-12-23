//! Line mixing through the public API: σ against a sum over the lines written with the public
//! kernel, the lines and lists without mixing, and the state Jacobian against finite
//! differences. (`engine_lines.rs` has mixing on some of its lines, so its checks of the line
//! parameters, the adjoint, the tiles and the threads cover it too.)

use absrbrs::faddeeva::{self, Complex64, Tier};
use absrbrs::lines::{LineColumns, LineList, LineMixing};
use absrbrs::partition::tips2021;
use absrbrs::{Condition, Derivatives, LineByLine, LineParam, Options, State, lines::LineField};

const TIERS: [Tier; 2] = [Tier::Fast, Tier::Accurate];
const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];
const NODES: [f64; 4] = [200.0, 250.0, 296.0, 340.0];

/// Y and G of the four lines at the nodes; the third line has none.
const Y: [[f64; 4]; 4] = [
    [0.31, 0.22, 0.18, 0.15],
    [-0.12, -0.17, -0.19, -0.2],
    [0.0; 4],
    [-0.4, -0.31, -0.26, -0.24],
];
const G: [[f64; 4]; 4] = [
    [-0.05, -0.03, -0.02, -0.015],
    [0.02, 0.015, 0.011, 0.01],
    [0.0; 4],
    [0.0, 0.0, 0.04, 0.05],
];

fn columns() -> LineColumns {
    LineColumns {
        molecule: vec![2; 4],
        isotopologue: vec![1; 4],
        nu: vec![667.2, 668.1, 669.4, 671.0],
        s_ref: vec![3e-19, 1e-19, 2e-19, 4e-20],
        e_lower: vec![100.0, 230.0, 50.0, 700.0],
        gamma_air: vec![0.07, 0.075, 0.066, 0.08],
        gamma_self: vec![0.1, 0.095, 0.11, 0.09],
        n_air: vec![0.7, 0.72, 0.69, 0.75],
        delta_air: vec![-0.002, -0.001, 0.0, -0.003],
        ..Default::default()
    }
}

/// The list with the coefficients scaled by `scale`.
fn mixed(scale: f64) -> LineList {
    let flat = |v: [[f64; 4]; 4]| v.iter().flatten().map(|c| scale * c).collect();
    let mut columns = columns();
    columns.mixing = Some(LineMixing::new(NODES.to_vec(), flat(Y), flat(G)).unwrap());
    LineList::from_columns(columns).unwrap()
}

fn unmixed() -> LineList {
    LineList::from_columns(columns()).unwrap()
}

/// 3000 points from 655 to 685 cm⁻¹.
fn grid() -> Vec<f64> {
    (0..3000).map(|i| 655.0 + 0.01 * f64::from(i)).collect()
}

/// At a node, between nodes, below the first one and above the last one.
const CONDITIONS: [Condition; 5] = [
    Condition::new(250.0, 101_325.0, 4e-4),
    Condition::new(270.3, 5e4, 0.2),
    Condition::new(180.6, 1e4, 0.5),
    Condition::new(400.4, 2e5, 0.0),
    Condition::new(230.2, 0.0, 0.0),
];

fn values(list: &LineList, options: Options, conditions: &[Condition]) -> Vec<f64> {
    let lbl = LineByLine::new(list, tips2021(), options).unwrap();
    let grid = grid();
    let mut out = vec![f64::NAN; grid.len() * conditions.len()];
    lbl.cross_section(&grid, conditions, &mut out, None)
        .unwrap();
    out
}

/// Y or G at `t`, written out: linear between the nodes, with the end segments extended.
fn at(v: &[f64; 4], t: f64) -> f64 {
    let i = match t {
        t if t < NODES[1] => 0,
        t if t < NODES[2] => 1,
        _ => 2,
    };
    v[i] + (v[i + 1] - v[i]) * (t - NODES[i]) / (NODES[i + 1] - NODES[i])
}

/// σ with mixing is σ without it plus Σ A (p²G K + p Y L), with A, x and y of each line from the
/// formulas of spec §5 and w from the public kernel: to 1e-12 of the sum of the terms' sizes.
#[test]
fn values_equal_the_formula_line_by_line() {
    const C2: f64 = 1.438_776_877_503_933_8;
    let c = columns();
    let mass = absrbrs::lines::isotopologue(2, 1).unwrap().mass * 1e-3 / 6.022_140_76e23;
    for tier in TIERS {
        let options = Options::default().with_tier(tier).with_cutoff(10.0);
        let (with, without) = (
            values(&mixed(1.0), options, &CONDITIONS),
            values(&unmixed(), options, &CONDITIONS),
        );
        let n = grid().len();
        for (j, condition) in CONDITIONS.iter().enumerate() {
            let (t, p) = (condition.temperature, condition.pressure / 101_325.0);
            let q = |t: f64| {
                use absrbrs::partition::PartitionFunction;
                tips2021().evaluate(2, 1, t).unwrap().q
            };
            for (i, &nu) in grid().iter().enumerate() {
                let (mut term, mut size) = (0.0, without[j * n + i]);
                for l in 0..4 {
                    let nu0 = c.nu[l];
                    if !(nu0 - 10.0 <= nu && nu < nu0 + 10.0) {
                        continue;
                    }
                    let width = nu0 / 299_792_458.0 * (2.0 * 1.380_649e-23 * t / mass).sqrt();
                    let intensity = c.s_ref[l] * q(296.0) / q(t)
                        * (-C2 * c.e_lower[l] * (1.0 / t - 1.0 / 296.0)).exp()
                        * (-C2 * nu0 / t).exp_m1()
                        / (-C2 * nu0 / 296.0).exp_m1();
                    let amplitude = 1e-4 * intensity / (std::f64::consts::PI.sqrt() * width);
                    let gamma = (296.0 / t).powf(c.n_air[l])
                        * p
                        * (c.gamma_air[l] * (1.0 - condition.vmr)
                            + c.gamma_self[l] * condition.vmr);
                    let x = (nu - nu0 - c.delta_air[l] * p) / width;
                    let (w, _) = faddeeva::w(Complex64::new(x, gamma / width), tier);
                    let (y, g) = (at(&Y[l], t), at(&G[l], t));
                    for part in [amplitude * p * p * g * w.re, amplitude * p * y * w.im] {
                        term += part;
                        size += part.abs();
                    }
                }
                let (got, expected) = (with[j * n + i], without[j * n + i] + term);
                assert!(
                    (got - expected).abs() <= 1e-12 * size,
                    "{tier:?}, {condition:?}, ν = {nu}: {got:e} vs {expected:e}"
                );
            }
        }
    }
}

/// Zero coefficients, and the option turned off, give bitwise the results of a list without
/// mixing, for every output; the coefficients of the test change σ, except at p = 0.
#[test]
fn no_mixing_is_bitwise_the_plain_result() {
    let grid = grid();
    let params = [
        LineParam::scale(LineField::GammaAir, 0..4),
        LineParam::single(1, LineField::Nu),
    ];
    let everything = |list: &LineList, options: Options| {
        let lbl = LineByLine::new(list, tips2021(), options).unwrap();
        let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
        let n = grid.len() * CONDITIONS.len();
        let (mut out, mut jac) = (vec![f64::NAN; n], vec![f64::NAN; 3 * n]);
        let mut line_jac = vec![f64::NAN; layout.values_len(CONDITIONS.len()).unwrap()];
        lbl.cross_section_jacobian(
            &grid,
            &CONDITIONS,
            Derivatives::new(&STATES, &params),
            &mut out,
            &mut jac,
            &mut line_jac,
            None,
        )
        .unwrap();
        let g: Vec<f64> = (0..n).map(|i| ((i * 31) % 17) as f64 - 8.3).collect();
        let gradient = lbl.cross_section_vjp(&grid, &CONDITIONS, &g, None).unwrap();
        (out, jac, line_jac, gradient)
    };
    for tier in TIERS {
        let on = Options::default().with_tier(tier);
        assert!(on.line_mixing);
        let off = on.with_line_mixing(false);
        assert!(!off.line_mixing);
        let plain = everything(&unmixed(), on);
        assert_eq!(everything(&mixed(0.0), on), plain, "{tier:?}");
        assert_eq!(everything(&mixed(1.0), off), plain, "{tier:?}");
        let with = values(&mixed(1.0), on, &CONDITIONS);
        let n = grid.len();
        for (j, condition) in CONDITIONS.iter().enumerate() {
            let largest = |v: &mut dyn Iterator<Item = f64>| v.fold(0.0f64, |m, v| m.max(v.abs()));
            let row = j * n..(j + 1) * n;
            let peak = largest(&mut plain.0[row.clone()].iter().copied());
            let change = largest(&mut row.map(|i| with[i] - plain.0[i])) / peak;
            if condition.pressure == 0.0 {
                assert!(change <= 1e-15, "{change:e}");
            } else {
                assert!(change >= 1e-3, "{condition:?}: {change:e}");
            }
        }
    }
}

/// The state Jacobian of the list with mixing against Richardson-extrapolated central
/// differences, on the Accurate tier, with the error measured as in `engine.rs`. The
/// temperatures lie inside one interval of TIPS-2021 (1 K) and away from the nodes of Y and G,
/// where their derivatives jump. (The step in T is ten times that of `engine.rs`: more terms
/// cancel here where ∂σ/∂T crosses zero, and with 0.01 K the rounding of the differences shows.)
#[test]
fn state_jacobian_with_mixing_matches_finite_differences() {
    let options = Options::default().with_tier(Tier::Accurate);
    let lbl = LineByLine::new(&mixed(1.0), tips2021(), options).unwrap();
    let grid = grid();
    let mut worst = 0.0f64;
    for c in [
        Condition::new(296.3, 101_325.0, 0.3),
        Condition::new(220.7, 5000.0, 0.5),
        Condition::new(150.4, 2e5, 0.2),
        Condition::new(400.4, 3e4, 0.0),
    ] {
        let n = grid.len();
        let (mut out, mut jac) = (vec![0.0; n], vec![0.0; 3 * n]);
        lbl.cross_section_state_jacobian(&grid, &[c], &STATES, &mut out, &mut jac, None)
            .unwrap();
        for (k, state) in STATES.iter().enumerate() {
            let (h, step): (f64, fn(&mut Condition, f64)) = match state {
                State::Temperature => (0.1, |c, h| c.temperature += h),
                State::Pressure => (1e-3 * c.pressure, |c, h| c.pressure += h),
                // One-sided at VMR = 0: skipped.
                _ if c.vmr == 0.0 => continue,
                _ => (1e-3, |c, h| c.vmr += h),
            };
            let at = |h: f64| {
                let mut shifted = c;
                step(&mut shifted, h);
                let mut out = vec![0.0; n];
                lbl.cross_section(&grid, &[shifted], &mut out, None)
                    .unwrap();
                out
            };
            let central = |h: f64| -> Vec<f64> {
                let (p, m) = (at(h), at(-h));
                p.iter().zip(&m).map(|(p, m)| (p - m) / (2.0 * h)).collect()
            };
            let (d1, d2) = (central(h), central(h / 2.0));
            let row = &jac[k * n..(k + 1) * n];
            let largest = row.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for i in 0..n {
                let fd = (4.0 * d2[i] - d1[i]) / 3.0;
                let err = (row[i] - fd).abs() / row[i].abs().max(1e-3 * largest);
                assert!(err <= 1e-8, "{c:?}, {state:?}, ν = {}: {err:e}", grid[i]);
                worst = worst.max(err);
            }
        }
    }
    eprintln!("state Jacobian with mixing vs Richardson differences: worst {worst:e}");
}

/// At a node, ∂σ/∂T is that of the segment above it: the limit from the right.
#[test]
fn the_derivative_at_a_node_is_the_one_from_the_right() {
    let options = Options::default().with_tier(Tier::Accurate);
    let lbl = LineByLine::new(&mixed(1.0), tips2021(), options).unwrap();
    let grid = grid();
    let row = |t: f64| {
        let (mut out, mut jac) = (vec![0.0; grid.len()], vec![0.0; grid.len()]);
        let c = [Condition::new(t, 101_325.0, 0.0)];
        let states = [State::Temperature];
        lbl.cross_section_state_jacobian(&grid, &c, &states, &mut out, &mut jac, None)
            .unwrap();
        jac
    };
    let distance = |a: &[f64], b: &[f64]| {
        let largest = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let apart = a
            .iter()
            .zip(b)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        apart / largest
    };
    let at = row(250.0);
    assert!(distance(&at, &row(250.0 + 1e-6)) <= 1e-6);
    assert!(distance(&at, &row(250.0 - 1e-6)) >= 1e-4);
}
