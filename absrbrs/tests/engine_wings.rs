//! The two treatments of the line wings, pedestal subtraction and the taper, through the public
//! API: what they do to σ, the agreement of the paths, tiles and threads, the adjoint against the
//! forward derivatives, and their errors. (`cross_section_reference.rs` checks σ and the
//! derivatives against Arb.)

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList, LineMixing};
use absrbrs::partition::tips2021;
use absrbrs::{Condition, Derivatives, Error, LineByLine, LineParam, Options, State};

const TIERS: [Tier; 2] = [Tier::Fast, Tier::Accurate];
const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];

/// 24 H₂O lines from 990 to 1036 cm⁻¹, every third one without n_self and δ_self.
fn columns() -> LineColumns {
    let n = 24;
    let each = |f: &dyn Fn(usize) -> f64| (0..n).map(f).collect::<Vec<f64>>();
    LineColumns {
        molecule: vec![1; n],
        isotopologue: vec![1; n],
        nu: each(&|i| 990.0 + 2.0 * i as f64 + 0.31 * (i % 4) as f64),
        s_ref: each(&|i| 1e-24 * 10f64.powi((i % 5) as i32)),
        e_lower: each(&|i| 100.0 + 170.0 * (i % 7) as f64),
        gamma_air: each(&|i| 0.05 + 0.01 * (i % 5) as f64),
        gamma_self: each(&|i| 0.3 + 0.02 * (i % 6) as f64),
        n_air: each(&|i| 0.6 + 0.03 * (i % 4) as f64),
        delta_air: each(&|i| -0.004 + 0.002 * (i % 4) as f64),
        n_self: Some(each(&|i| if i % 3 == 0 { f64::NAN } else { 0.7 })),
        delta_self: Some(each(&|i| if i % 3 == 0 { f64::NAN } else { -0.02 })),
        ..Default::default()
    }
}

fn list() -> LineList {
    LineList::from_columns(columns()).unwrap()
}

/// The same lines, two of three of them with mixing coefficients.
fn mixed_list() -> LineList {
    let mut columns = columns();
    let each = |f: &dyn Fn(usize) -> f64| (0..48).map(f).collect::<Vec<f64>>();
    let on = |i: usize| if (i / 2) % 3 == 1 { 0.0 } else { 1.0 };
    let y = each(&|i| on(i) * (0.3 - 0.05 * (i % 11) as f64));
    let g = each(&|i| on(i) * (-0.06 + 0.02 * (i % 7) as f64));
    columns.mixing = Some(LineMixing::new(vec![230.0, 300.0], y, g).unwrap());
    LineList::from_columns(columns).unwrap()
}

fn grid() -> Vec<f64> {
    (0..4001).map(|i| 1000.0 + 0.005 * f64::from(i)).collect()
}

const CONDITIONS: [Condition; 4] = [
    Condition::new(296.0, 101_325.0, 0.01),
    Condition::new(250.0, 3e4, 1.0),
    Condition::new(220.0, 50.0, 1e-3),
    Condition::new(320.0, 0.0, 0.2),
];

fn plain(tier: Tier) -> Options {
    Options::default().with_tier(tier).with_cutoff(10.0)
}

fn options(tier: Tier) -> Options {
    plain(tier).with_subtract_pedestal(true)
}

/// Both treatments, and the taper with line mixing, in both tiers.
fn cases() -> Vec<(LineList, Options)> {
    TIERS
        .into_iter()
        .flat_map(|tier| {
            [
                (list(), options(tier)),
                (list(), plain(tier).with_taper(true)),
                (mixed_list(), plain(tier).with_taper(true)),
            ]
        })
        .collect()
}

/// Every line in one parameter (several terms per line with the others), and single fields.
fn params() -> Vec<LineParam> {
    vec![
        LineParam::scale(LineField::GammaAir, 0..24),
        LineParam::single(7, LineField::Nu),
        LineParam::single(7, LineField::SRef),
        LineParam::offset(LineField::ELower, 10..14),
    ]
}

/// σ, the state block and the line block of one call.
type Outputs = (Vec<f64>, Vec<f64>, Vec<f64>);

fn combined(
    lbl: &LineByLine,
    grid: &[f64],
    states: &[State],
    params: &[LineParam],
    pool: Option<&rayon::ThreadPool>,
) -> Outputs {
    let layout = lbl.line_jacobian_layout(grid, params).unwrap();
    let n = grid.len() * CONDITIONS.len();
    let mut out = vec![f64::NAN; n];
    let mut jac = vec![f64::NAN; states.len() * n];
    let mut line_jac = vec![f64::NAN; layout.values_len(CONDITIONS.len()).unwrap()];
    let derivatives = Derivatives::new(states, params);
    lbl.cross_section_jacobian(
        grid,
        &CONDITIONS,
        derivatives,
        &mut out,
        &mut jac,
        &mut line_jac,
        pool,
    )
    .unwrap();
    (out, jac, line_jac)
}

fn values(options: Options, grid: &[f64]) -> Vec<f64> {
    values_of(&list(), options, grid)
}

fn values_of(list: &LineList, options: Options, grid: &[f64]) -> Vec<f64> {
    let lbl = LineByLine::new(list, tips2021(), options).unwrap();
    let mut out = vec![f64::NAN; grid.len() * CONDITIONS.len()];
    lbl.cross_section(grid, &CONDITIONS, &mut out, None)
        .unwrap();
    out
}

/// It is off by default. What it takes from σ is constant between two window edges and never
/// negative, and at 1 atm it is most of σ far from the lines; at p = 0 (Gaussian lines) it is
/// nothing.
#[test]
fn the_pedestals_are_constant_between_the_window_edges() {
    assert!(!Options::default().subtract_pedestal);
    let grid = grid();
    let nu = columns().nu;
    // The number of windows below and above: the set of lines that reach each point.
    let reach: Vec<(usize, usize)> = grid
        .iter()
        .map(|&v| {
            let below = nu.iter().filter(|&&c| v < c - 10.0).count();
            let above = nu.iter().filter(|&&c| v >= c + 10.0).count();
            (below, above)
        })
        .collect();
    let n = grid.len();
    for tier in TIERS {
        let with = values(plain(tier), &grid);
        let less = values(options(tier), &grid);
        for (j, condition) in CONDITIONS.iter().enumerate() {
            let row = |v: &[f64]| v[j * n..(j + 1) * n].to_vec();
            let (with, less) = (row(&with), row(&less));
            let taken: Vec<f64> = with.iter().zip(&less).map(|(a, b)| a - b).collect();
            if condition.pressure == 0.0 {
                assert_eq!(with, less);
                continue;
            }
            for i in 1..n {
                assert!(taken[i] >= 0.0);
                if reach[i] == reach[i - 1] {
                    let size = with[i].max(with[i - 1]);
                    assert!(
                        (taken[i] - taken[i - 1]).abs() <= 1e-13 * size,
                        "{}",
                        grid[i]
                    );
                }
            }
            let share = taken.iter().zip(&with).map(|(t, w)| t / w);
            let largest = share.fold(0.0f64, f64::max);
            assert!((0.05..1.0).contains(&largest), "{condition:?}: {largest}");
        }
    }
}

/// A tapered line is the line times (1 − u²)², with u = (ν − ν₀′)/W: with and without mixing, for
/// any window.
#[test]
fn the_taper_multiplies_the_whole_profile() {
    assert!(!Options::default().taper);
    let grid = grid();
    let n = grid.len();
    for list in [list(), mixed_list()] {
        let column = |f| list.column(f).unwrap()[11];
        let (nu0, delta) = (column(LineField::Nu), column(LineField::DeltaAir));
        let own = list.column(LineField::DeltaSelf).unwrap()[11];
        for tier in TIERS {
            let one = list.select(None, None, Some((nu0, nu0)));
            assert_eq!(one.len(), 1);
            let with = values_of(&one, plain(tier), &grid);
            let tapered = values_of(&one, plain(tier).with_taper(true), &grid);
            let unmixed = values_of(&one, plain(tier).with_line_mixing(false), &grid);
            for (j, c) in CONDITIONS.iter().enumerate() {
                let shift = (delta * (1.0 - c.vmr) + own * c.vmr) * c.pressure / 101_325.0;
                for i in 0..n {
                    let u = (grid[i] - nu0 - shift) / 10.0;
                    let (value, alone) = (with[j * n + i], unmixed[j * n + i]);
                    let error = (tapered[j * n + i] - value * (1.0 - u * u).powi(2)).abs();
                    // Relative to the parts of the line, which can cancel.
                    let size = alone + (value - alone).abs();
                    assert!(error <= 1e-13 * size, "{tier:?}, {c:?}, ν = {}", grid[i]);
                }
            }
        }
    }
}

/// σ and the state rows are bitwise the same on every path, for any tile size and thread count
/// and any part of the grid; so is the line block for any tile size and thread count.
#[test]
fn paths_tiles_and_threads_agree_bitwise() {
    let (grid, params) = (grid(), params());
    let n = grid.len() * CONDITIONS.len();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for (list, options) in cases() {
        let lbl = LineByLine::new(&list, tips2021(), options).unwrap();
        let reference = combined(&lbl, &grid, &STATES, &params, None);
        assert_eq!(values_of(&list, options, &grid), reference.0);
        for (k, &state) in STATES.iter().enumerate() {
            let (mut out, mut jac) = (vec![f64::NAN; n], vec![f64::NAN; n]);
            lbl.cross_section_state_jacobian(
                &grid,
                &CONDITIONS,
                &[state],
                &mut out,
                &mut jac,
                None,
            )
            .unwrap();
            assert_eq!(out, reference.0);
            assert_eq!(jac, reference.1[k * n..(k + 1) * n], "{state:?}");
        }
        // Without state directions, with one parameter per line, and with one line's fields.
        for some in [&params[..], &params[..1], &params[1..3]] {
            let (out, _, line_jac) = combined(&lbl, &grid, &[], some, None);
            assert_eq!(out, reference.0);
            let (_, _, with_states) = combined(&lbl, &grid, &STATES, some, None);
            assert_eq!(line_jac, with_states);
        }
        for tile in [64, 640] {
            let tiled = lbl.clone().with_tile_size(tile);
            assert_eq!(combined(&tiled, &grid, &STATES, &params, None), reference);
            assert_eq!(
                combined(&tiled, &grid, &STATES, &params, Some(&pool)),
                reference
            );
        }
        let part = values_of(&list, options, &grid[1234..3000]);
        for j in 0..CONDITIONS.len() {
            let row = &reference.0[j * grid.len()..];
            assert_eq!(part[j * 1766..(j + 1) * 1766], row[1234..3000]);
        }
    }
}

/// ⟨g, J v⟩ = ⟨Jᵀ g, v⟩ for the state and the line parameters, to 1e-12 of Σ |g J v|; and the
/// adjoint does not depend on the threads.
#[test]
fn the_adjoint_matches_the_forward_derivatives() {
    let (grid, params) = (grid(), params());
    let n = grid.len();
    let g: Vec<f64> = (0..n * CONDITIONS.len())
        .map(|i| 1e20 * (((i * 31) % 17) as f64 - 6.3))
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for (list, options) in cases() {
        let lbl = LineByLine::new(&list, tips2021(), options).unwrap();
        let gradient = lbl.cross_section_vjp(&grid, &CONDITIONS, &g, None).unwrap();
        let parallel = lbl.cross_section_vjp(&grid, &CONDITIONS, &g, Some(&pool));
        assert_eq!(gradient, parallel.unwrap());
        let (_, jac, line_jac) = combined(&lbl, &grid, &STATES, &params, None);
        let dot = |a: &mut dyn Iterator<Item = (f64, f64)>| {
            a.fold((0.0, 0.0), |(s, size), (a, b)| {
                (s + a * b, size + (a * b).abs())
            })
        };
        for (k, state) in STATES.iter().enumerate() {
            for j in 0..CONDITIONS.len() {
                let row = &jac[(k * CONDITIONS.len() + j) * n..][..n];
                let pairs = &mut row.iter().copied().zip(g[j * n..].iter().copied());
                let (forward, size) = dot(pairs);
                let adjoint = gradient.state()[3 * j + k];
                assert!(
                    (forward - adjoint).abs() <= 1e-12 * size,
                    "{options:?}, {state:?}, condition {j}: {forward:e} vs {adjoint:e}"
                );
            }
        }
        let gamma = list.column(LineField::GammaAir).unwrap().to_vec();
        let expected = [
            gradient
                .field(LineField::GammaAir)
                .iter()
                .zip(&gamma)
                .map(|(d, v)| d * v)
                .sum::<f64>(),
            gradient.field(LineField::Nu)[7],
            gradient.field(LineField::SRef)[7],
            gradient.field(LineField::ELower)[10..14].iter().sum(),
        ];
        let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
        for (k, adjoint) in expected.into_iter().enumerate() {
            let (mut forward, mut size) = (0.0, 0.0);
            for j in 0..CONDITIONS.len() {
                let points = layout.segments(k).iter().cloned().flatten();
                let weights = points.map(|i| g[j * n + i]);
                let row = line_jac[layout.value_range(k, j)].iter().copied();
                let (s, z) = dot(&mut row.zip(weights));
                (forward, size) = (forward + s, size + z);
            }
            assert!(
                (forward - adjoint).abs() <= 1e-12 * size,
                "{options:?}, parameter {k}: {forward:e} vs {adjoint:e}"
            );
        }
    }
}

#[test]
fn the_two_treatments_exclude_each_other() {
    let both = options(Tier::Fast).with_taper(true);
    match LineByLine::new(&list(), tips2021(), both) {
        Err(Error::InvalidInput(message)) => assert!(message.contains("choose one"), "{message}"),
        other => panic!("{other:?}"),
    }
}

/// With line mixing in use pedestal subtraction is an error; not if the mixing is off, or if the
/// lines with coefficients are culled.
#[test]
fn pedestal_subtraction_is_an_error_with_line_mixing() {
    let mut columns = columns();
    let y: Vec<f64> = (0..24).map(|i| if i == 5 { 0.2 } else { 0.0 }).collect();
    let strength = columns.s_ref[5];
    assert!(strength == columns.s_ref.iter().copied().fold(f64::MAX, f64::min));
    columns.mixing = Some(LineMixing::new(vec![296.0], y, vec![0.0; 24]).unwrap());
    let mixed = LineList::from_columns(columns).unwrap();
    let new = |options| LineByLine::new(&mixed, tips2021(), options);
    match new(options(Tier::Fast)) {
        Err(Error::InvalidInput(message)) => {
            assert!(message.contains("subtract_pedestal"), "{message}");
            assert!(message.contains("1 of the lines"), "{message}");
        }
        other => panic!("{other:?}"),
    }
    assert!(new(options(Tier::Fast).with_line_mixing(false)).is_ok());
    assert!(new(options(Tier::Fast).with_cull_below(Some(2.0 * strength))).is_ok());
}
