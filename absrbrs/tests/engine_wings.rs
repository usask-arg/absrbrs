//! The options that change the shape of the lines, through the public API: pedestal subtraction and the
//! taper, with and without mixing, the Van Vleck–Huber shape, and the widths of O₂ in air. What they
//! do to σ, the agreement of the paths, tiles and threads, the adjoint against the forward
//! derivatives, and their errors. (`cross_section_reference.rs` checks σ and the derivatives
//! against Arb.)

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

/// The mixed lines moved to 0.4 to 46.4 cm⁻¹, as lines of O₂: some have a mirror image in reach.
fn low_list() -> LineList {
    let mixed = mixed_list();
    let own = columns();
    LineList::from_columns(LineColumns {
        molecule: vec![7; 24],
        nu: own.nu.iter().map(|nu| nu - 989.6).collect(),
        gamma_self: own.gamma_air.iter().map(|g| 1.3 * g).collect(),
        mixing: mixed.mixing().cloned(),
        ..own
    })
    .unwrap()
}

fn grid() -> Vec<f64> {
    (0..4001).map(|i| 1000.0 + 0.005 * f64::from(i)).collect()
}

/// From 0 to 20 cm⁻¹.
fn low_grid() -> Vec<f64> {
    (0..4001).map(|i| 0.005 * f64::from(i)).collect()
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

/// Both treatments of the wings with and without line mixing, and the two other options with either
/// treatment and with none, in both tiers; with the grid.
fn cases() -> Vec<(LineList, Options, Vec<f64>)> {
    TIERS
        .into_iter()
        .flat_map(|tier| {
            let low = |options: Options| {
                let options = options.with_van_vleck_huber(true).with_self_in_air(true);
                (low_list(), options, low_grid())
            };
            [
                (list(), options(tier), grid()),
                (mixed_list(), options(tier), grid()),
                (list(), plain(tier).with_taper(true), grid()),
                (mixed_list(), plain(tier).with_taper(true), grid()),
                low(plain(tier)),
                low(plain(tier).with_line_mixing(false)),
                low(options(tier)),
                low(plain(tier).with_taper(true)),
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
    let params = params();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for (list, options, grid) in cases() {
        let n = grid.len() * CONDITIONS.len();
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
    let params = params();
    let n = grid().len();
    let g: Vec<f64> = (0..n * CONDITIONS.len())
        .map(|i| 1e20 * (((i * 31) % 17) as f64 - 6.3))
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for (list, options, grid) in cases() {
        assert_eq!(grid.len(), n);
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

/// Line `i` of `list`, alone.
fn alone(list: &LineList, i: usize) -> LineList {
    let nu = list.column(LineField::Nu).unwrap()[i];
    let one = list.select(None, None, Some((nu, nu)));
    assert_eq!(one.len(), 1);
    one
}

/// The shifted centres of the one line of `list`, by condition: `share` is the absorber's part of air.
fn centres(list: &LineList, share: f64) -> Vec<f64> {
    let column = |f| list.column(f).map(|c| c[0]);
    let nu0 = column(LineField::Nu).unwrap();
    let air = column(LineField::DeltaAir).unwrap();
    let own = column(LineField::DeltaSelf)
        .filter(|d| !d.is_nan())
        .unwrap_or(air);
    let shift = |c: &Condition| {
        let of_air = (1.0 - c.vmr) / (1.0 - share);
        (air * of_air + own * (1.0 - of_air)) * c.pressure / 101_325.0
    };
    CONDITIONS.iter().map(|c| nu0 + shift(c)).collect()
}

/// With line mixing a line without its pedestal is A r (K − K_W) + A m L (1 − u²): the line without
/// mixing times r, and the part of Y times 1 − u².
#[test]
fn the_pedestal_of_a_mixed_line_is_that_of_its_symmetric_part() {
    let grid = grid();
    let n = grid.len();
    let (y, g) = (0.2, -0.07);
    for tier in TIERS {
        let list = |y: f64, g: f64| {
            let mut columns = columns();
            columns.mixing = Some(LineMixing::new(vec![296.0], vec![y; 24], vec![g; 24]).unwrap());
            alone(&LineList::from_columns(columns).unwrap(), 10)
        };
        let mixed = values_of(&list(y, g), options(tier), &grid);
        let less = values_of(&list(0.0, 0.0), options(tier), &grid);
        let with = values_of(&list(0.0, 0.0), plain(tier), &grid);
        let only_y = values_of(&list(y, 0.0), plain(tier), &grid);
        let centres = centres(&list(y, g), 0.0);
        for (j, c) in CONDITIONS.iter().enumerate() {
            let r = 1.0 + g * (c.pressure / 101_325.0).powi(2);
            for (i, nu) in grid.iter().enumerate() {
                let k = j * n + i;
                let u = (nu - centres[j]) / 10.0;
                let l = only_y[k] - with[k];
                let expected = r * less[k] + l * (1.0 - u * u);
                let size = with[k] + l.abs();
                assert!(
                    (mixed[k] - expected).abs() <= 1e-13 * size,
                    "{tier:?}, {c:?}, ν = {nu}: {:e} vs {expected:e}",
                    mixed[k]
                );
            }
        }
    }
}

/// With the Van Vleck–Huber shape each line is (F(ν) + F(−ν)) R(ν)/R(ν₀), F being the line without it,
/// which has values at −ν too: with any treatment of the wings, and mixing.
#[test]
fn the_van_vleck_huber_shape_has_the_mirror_image_and_the_radiation_term() {
    assert!(!Options::default().van_vleck_huber);
    let grid = low_grid();
    let negative: Vec<f64> = grid.iter().rev().map(|nu| -nu).collect();
    let n = grid.len();
    let mut images = 0;
    for tier in TIERS {
        for treatment in [plain(tier), options(tier), plain(tier).with_taper(true)] {
            for i in [0, 1, 4, 7, 12] {
                let one = alone(&low_list(), i);
                let nu0 = one.column(LineField::Nu).unwrap()[0];
                let line = values_of(&one, treatment, &grid);
                let image = values_of(&one, treatment, &negative);
                // The parts of the line that can cancel: that without mixing, and that of the mixing.
                let parts = |grid: &[f64]| -> Vec<f64> {
                    let with = values_of(&one, plain(tier), grid);
                    let without = values_of(&one, plain(tier).with_line_mixing(false), grid);
                    let sizes = with.iter().zip(&without).map(|(a, b)| b + (a - b).abs());
                    sizes.collect()
                };
                let (size, image_size) = (parts(&grid), parts(&negative));
                let sigma = values_of(&one, treatment.with_van_vleck_huber(true), &grid);
                for (j, c) in CONDITIONS.iter().enumerate() {
                    let r = |nu: f64| nu * (0.719_388_438_751_966_9 * nu / c.temperature).tanh();
                    let row = |v: &[f64]| v[j * n..(j + 1) * n].to_vec();
                    let (line, image, sigma) = (row(&line), row(&image), row(&sigma));
                    let (size, image_size) = (row(&size), row(&image_size));
                    for i in 0..n {
                        let (own, other) = (line[i], image[n - 1 - i]);
                        images += usize::from(other != 0.0);
                        let factor = r(grid[i]) / r(nu0);
                        let expected = (own + other) * factor;
                        let size = (size[i] + image_size[n - 1 - i]) * factor;
                        assert!(
                            (sigma[i] - expected).abs() <= 1e-13 * size,
                            "{treatment:?}, {c:?}, ν₀ = {nu0}, ν = {}: {:e} vs {expected:e}",
                            grid[i],
                            sigma[i]
                        );
                    }
                }
            }
        }
    }
    assert!(images > 10_000, "{images}");
}

/// With the absorber's own part of air in γ_air and δ_air, σ at a VMR is the default one at
/// (VMR − s)/(1 − s): γ_air alone at VMR = s, and at 0 the width of the collisions with the rest of air.
/// Other molecules do not change.
#[test]
fn the_widths_in_air_count_the_absorber_once() {
    assert!(!Options::default().self_in_air);
    let grid = low_grid();
    let run = |list: &LineList, options: Options, vmr: f64| {
        let lbl = LineByLine::new(list, tips2021(), options).unwrap();
        let mut out = vec![f64::NAN; grid.len()];
        let condition = [Condition::new(240.0, 6e4, vmr)];
        lbl.cross_section(&grid, &condition, &mut out, None)
            .unwrap();
        out
    };
    let close = |a: &[f64], b: &[f64]| {
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() <= 1e-12 * b.abs(), "{a:e} vs {b:e}");
        }
    };
    let gamma = |i: usize| 0.05 + 0.01 * (i % 5) as f64;
    for (molecule, share) in [(7, 0.21), (22, 0.79), (1, 0.0)] {
        let list = |gamma_air: &dyn Fn(usize) -> f64| {
            let low = low_list();
            let mut columns = LineColumns {
                molecule: vec![molecule; 24],
                nu: low.column(LineField::Nu).unwrap().to_vec(),
                gamma_self: (0..24).map(|i| 1.1 * gamma(i)).collect(),
                n_self: None,
                delta_self: None,
                ..columns()
            };
            columns.gamma_air = (0..24).map(gamma_air).collect();
            LineList::from_columns(columns).unwrap()
        };
        let given = list(&gamma);
        for tier in TIERS {
            // With mixing the parts of a line can cancel; there is none here.
            let (default, option) = (plain(tier), plain(tier).with_self_in_air(true));
            if share == 0.0 {
                assert_eq!(run(&given, option, 0.3), run(&given, default, 0.3));
                continue;
            }
            for vmr in [share, 0.85, 1.0f64] {
                let beyond = ((vmr - share) / (1.0 - share)).clamp(0.0, 1.0);
                close(&run(&given, option, vmr), &run(&given, default, beyond));
            }
            // The same widths at any VMR, from γ of the collisions with the rest of air.
            let own = given.column(LineField::GammaSelf).unwrap();
            let rest = list(&|i| (gamma(i) - share * own[i]) / (1.0 - share));
            for vmr in [0.0, 0.1, 0.5] {
                close(&run(&given, option, vmr), &run(&rest, default, vmr));
            }
        }
    }
}

/// A γ_air that is less than the absorber's own part of it leaves a negative width for the other
/// collisions: an error where the width of the line is negative, and only with the option.
#[test]
fn a_negative_width_is_an_error() {
    let mut columns = columns();
    columns.molecule = vec![7; 24];
    columns.gamma_air = vec![0.05; 24];
    columns.gamma_self = vec![0.05; 24];
    columns.gamma_self[3] = 0.3;
    let list = LineList::from_columns(columns).unwrap();
    let run = |options, vmr| {
        let lbl = LineByLine::new(&list, tips2021(), options).unwrap();
        let mut out = [7.0];
        let condition = [Condition::new(296.0, 1e5, vmr)];
        let result = lbl.cross_section(&[1000.0], &condition, &mut out, None);
        assert_eq!(result.is_err(), out == [7.0]);
        let gradient = lbl.cross_section_vjp(&[1000.0], &condition, &[1.0], None);
        assert_eq!(result.is_err(), gradient.is_err());
        result
    };
    let option = plain(Tier::Fast).with_self_in_air(true);
    match run(option, 0.0) {
        Err(Error::InvalidInput(message)) => assert!(message.contains("gamma_air"), "{message}"),
        other => panic!("{other:?}"),
    }
    assert!(run(option, 0.2).is_ok());
    assert!(run(plain(Tier::Fast), 0.0).is_ok());
    // A line that reaches no point of the grid does not matter.
    let nu = list.column(LineField::Nu).unwrap();
    let wide = list.column(LineField::GammaSelf).unwrap();
    let bad = nu[wide.iter().position(|&g| g == 0.3).unwrap()];
    let lbl = LineByLine::new(&list, tips2021(), option).unwrap();
    let condition = [Condition::new(296.0, 1e5, 0.0)];
    let run = |grid: &[f64]| {
        let mut out = vec![0.0; grid.len()];
        lbl.cross_section(grid, &condition, &mut out, None)
    };
    let w = option.cutoff;
    assert!(run(&[bad - w - 0.1, bad + w + 0.1]).is_ok());
    assert!(run(&[bad - w - 0.1, bad + w - 0.1]).is_err());
    assert!(run(&[]).is_ok());
}

/// The Van Vleck–Huber shape is even in ν, so that negative wavenumbers have no use; without it they
/// are allowed, as before.
#[test]
fn negative_wavenumbers_are_an_error_with_the_van_vleck_huber_shape() {
    let run = |options| {
        let lbl = LineByLine::new(&low_list(), tips2021(), options).unwrap();
        lbl.cross_section(&[-0.5, 0.5], &CONDITIONS[..1], &mut [0.0; 2], None)
    };
    assert!(run(plain(Tier::Fast)).is_ok());
    match run(plain(Tier::Fast).with_van_vleck_huber(true)) {
        Err(Error::InvalidInput(message)) => {
            assert!(message.contains("van_vleck_huber"), "{message}")
        }
        other => panic!("{other:?}"),
    }
}
