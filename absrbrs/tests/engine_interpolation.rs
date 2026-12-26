//! Interpolated wings (`Options::interpolate_wings`) against the direct sum, in which every line is
//! evaluated at every grid point of its window: every option that changes the lines, both tiers,
//! all pressures and grids of several kinds. And what has to hold exactly: the same bits for any
//! number of threads and from every entry point, and an adjoint that is the transpose of the
//! derivatives.

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList, LineMixing};
use absrbrs::partition::tips2021;
use absrbrs::{Condition, Derivatives, LineByLine, LineParam, Options, State};

const TIERS: [Tier; 2] = [Tier::Fast, Tier::Accurate];
const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];

/// From the Doppler limit to lines wider than many cells.
const CONDITIONS: [Condition; 6] = [
    Condition::new(210.0, 0.0, 0.0),
    Condition::new(180.0, 0.03, 1e-3),
    Condition::new(270.0, 120.0, 1e-3),
    Condition::new(220.0, 1.2e4, 0.0),
    Condition::new(296.0, 101_325.0, 0.4),
    Condition::new(500.0, 3e6, 1.0),
];

/// Uniform in 0..1 (SplitMix64).
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
}

/// `n` made-up lines of `molecule` from `low` to `high` cm⁻¹: half of them anywhere, and the others
/// in ten clusters 0.3 cm⁻¹ wide. Two of three have mixing coefficients if `mixed`.
fn lines(n: usize, molecule: u16, [low, high]: [f64; 2], mixed: bool) -> LineList {
    let mut r = Random(n as u64);
    let mut c = LineColumns {
        molecule: vec![molecule; n],
        isotopologue: vec![1; n],
        ..Default::default()
    };
    let (mut y, mut g) = (Vec::new(), Vec::new());
    for i in 0..n {
        let cluster = low + (high - low) * (f64::from((i % 10) as u8) + 0.5) / 10.0;
        c.nu.push(if i % 2 == 0 {
            r.between(low, high)
        } else {
            cluster + r.between(0.0, 0.3)
        });
        c.s_ref.push(10f64.powf(r.between(-26.0, -20.0)));
        c.e_lower.push(r.between(0.0, 2500.0));
        c.gamma_air.push(r.between(0.03, 0.1));
        c.gamma_self.push(r.between(0.06, 0.14));
        c.n_air.push(r.between(0.5, 0.8));
        c.delta_air.push(r.between(-0.01, 0.005));
        for _ in 0..2 {
            let on = if i % 3 == 0 { 0.0 } else { 1.0 };
            y.push(on * r.between(-0.3, 0.3));
            g.push(on * r.between(-0.05, 0.05));
        }
    }
    if mixed {
        c.mixing = Some(LineMixing::new(vec![230.0, 300.0], y, g).unwrap());
    }
    LineList::from_columns(c).unwrap()
}

/// Grids of `n` points from `low` to about `high`.
fn grids(n: usize, [low, high]: [f64; 2]) -> Vec<(&'static str, Vec<f64>)> {
    let at = |f: &dyn Fn(f64) -> f64| -> Vec<f64> {
        (0..n)
            .map(|i| low + (high - low) * f(i as f64 / (n - 1) as f64))
            .collect()
    };
    let mut r = Random(5);
    let mut sum = 0.0;
    let steps: Vec<f64> = (0..n)
        .map(|_| {
            sum += 10f64.powf(r.between(-1.5, 0.5));
            sum
        })
        .collect();
    vec![
        ("uniform", at(&|s| s)),
        // Steps from 0.4 to 1.6 times the mean.
        ("smooth", at(&|s| s + 0.6 / 9.0 * (9.0 * s).sin())),
        // Steps up to 100 times as large as others.
        (
            "random",
            steps.iter().map(|s| low + (high - low) * s / sum).collect(),
        ),
        (
            "two parts",
            at(&|s| if s < 0.5 { 0.6 * s } else { 0.6 * s + 0.4 }),
        ),
    ]
}

struct Case {
    name: &'static str,
    lines: LineList,
    options: Options,
    band: [f64; 2],
    points: usize,
}

/// Every option that changes the lines or what they are multiplied by, with and without mixing.
fn cases(tier: Tier) -> Vec<Case> {
    let options = Options::default().with_tier(tier);
    let high = [980.0, 1060.0];
    let case = |name, mixed, options| Case {
        name,
        lines: lines(200, 2, high, mixed),
        options,
        band: [1000.0, 1040.0],
        points: 6000,
    };
    vec![
        case("plain", false, options),
        case("mixing", true, options),
        case("pedestal", false, options.with_subtract_pedestal(true)),
        case(
            "pedestal, mixing",
            true,
            options.with_subtract_pedestal(true),
        ),
        case("taper", false, options.with_taper(true)),
        case("taper, mixing", true, options.with_taper(true)),
        Case {
            lines: lines(500, 2, high, true),
            points: 12_000,
            ..case("short windows", true, options.with_cutoff(9.0))
        },
        Case {
            // With mirror images, and O₂'s share of air.
            name: "low wavenumbers",
            lines: lines(200, 7, [0.3, 40.0], true),
            options: options
                .with_van_vleck_huber(true)
                .with_self_in_air(true)
                .with_subtract_pedestal(true),
            band: [0.0, 40.0],
            points: 6000,
        },
    ]
}

fn direct(options: Options) -> Options {
    options.with_interpolate_wings(false)
}

fn values(lbl: &LineByLine, grid: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; grid.len() * CONDITIONS.len()];
    lbl.cross_section(grid, &CONDITIONS, &mut out, None)
        .unwrap();
    out
}

fn jacobian(
    lbl: &LineByLine,
    grid: &[f64],
    states: &[State],
    pool: Option<&rayon::ThreadPool>,
) -> (Vec<f64>, Vec<f64>) {
    let n = grid.len() * CONDITIONS.len();
    let (mut out, mut jac) = (vec![f64::NAN; n], vec![f64::NAN; n * states.len()]);
    lbl.cross_section_state_jacobian(grid, &CONDITIONS, states, &mut out, &mut jac, pool)
        .unwrap();
    (out, jac)
}

/// Σ of the |σ| of the single lines, with and without what makes them negative: what the errors are
/// relative to. (A sum with pedestals, tapers or mixing can be zero.)
fn scale(case: &Case, grid: &[f64]) -> Vec<f64> {
    let options = direct(case.options)
        .with_subtract_pedestal(false)
        .with_taper(false);
    let mut sum = vec![0.0; grid.len() * CONDITIONS.len()];
    for mixing in [false, true] {
        let options = options.with_line_mixing(mixing);
        for &nu in case.lines.column(LineField::Nu).unwrap() {
            let one = case.lines.select(None, None, Some((nu, nu)));
            let lbl = LineByLine::new(&one, tips2021(), options).unwrap();
            for (s, v) in sum.iter_mut().zip(values(&lbl, grid)) {
                *s += v.abs();
            }
        }
    }
    sum
}

/// σ and its derivatives, against the direct sum with the Accurate kernel.
#[test]
fn the_error_is_that_of_the_tier() {
    for tier in TIERS {
        // Of σ and of its derivatives.
        let tolerances = if tier == Tier::Fast {
            [1e-6, 1e-5]
        } else {
            [1e-13, 5e-13]
        };
        let mut worst = [0.0f64; 2];
        for case in cases(tier) {
            for (kind, grid) in grids(case.points, case.band) {
                let what = format!("{tier:?}, {}, {kind}", case.name);
                let own = LineByLine::new(&case.lines, tips2021(), case.options).unwrap();
                let exact = direct(case.options).with_tier(Tier::Accurate);
                let exact = LineByLine::new(&case.lines, tips2021(), exact).unwrap();
                let (sigma, jac) = jacobian(&own, &grid, &STATES, None);
                let (sigma_0, jac_0) = jacobian(&exact, &grid, &STATES, None);
                assert!(sigma != sigma_0, "{what}: not interpolated");
                let scale = scale(&case, &grid);
                // The Doppler profile underflows far from the lines.
                let of = |i: usize| scale[i].max(f64::MIN_POSITIVE);
                let n = grid.len();
                for i in 0..sigma.len() {
                    let error = (sigma[i] - sigma_0[i]).abs() / of(i);
                    assert!(
                        error <= tolerances[0],
                        "{what}, {:?}, ν = {}: {error:e}",
                        CONDITIONS[i / n],
                        grid[i % n]
                    );
                    worst[0] = worst[0].max(error);
                    // A change of T by 1/10, of p by p, and of the VMR by 1 changes σ by about σ.
                    let c = CONDITIONS[i / n];
                    let units = [0.1 * c.temperature, c.pressure, 1.0];
                    for (k, unit) in units.into_iter().enumerate() {
                        let k = k * sigma.len() + i;
                        let error = (jac[k] - jac_0[k]).abs() * unit / of(i);
                        assert!(
                            error <= tolerances[1],
                            "{what}, {c:?}, ν = {}: {error:e} of the derivative {}",
                            grid[i % n],
                            k / sigma.len()
                        );
                        worst[1] = worst[1].max(error);
                    }
                }
            }
        }
        eprintln!("{tier:?}: worst {worst:?}");
    }
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

/// Every path gives the same bits for any number of threads, and σ and its derivatives are the same
/// from all of them. The lines are enough for several chunks, and the conditions both a multiple of
/// the threads and not.
#[test]
fn results_are_bitwise_identical_for_any_thread_count_and_path() {
    for tier in TIERS {
        let list = lines(1500, 2, [980.0, 1060.0], true);
        let options = Options::default()
            .with_tier(tier)
            .with_van_vleck_huber(true)
            .with_taper(true);
        let lbl = LineByLine::new(&list, tips2021(), options).unwrap();
        let (_, grid) = grids(20_011, [1000.0, 1040.0]).swap_remove(1);
        let weights: Vec<f64> = (0..grid.len() * CONDITIONS.len())
            .map(|i| (0.37 * i as f64).sin())
            .collect();
        let params = [LineParam::scale(LineField::SRef, 100..104)];
        let on = |pool: Option<&rayon::ThreadPool>| {
            let mut sigma = vec![f64::NAN; weights.len()];
            lbl.cross_section(&grid, &CONDITIONS, &mut sigma, pool)
                .unwrap();
            let (out, jac) = jacobian(&lbl, &grid, &STATES, pool);
            assert!(out == sigma, "{tier:?}: σ of the two paths");
            let vjp = lbl
                .cross_section_vjp(&grid, &CONDITIONS, &weights, pool)
                .unwrap();
            let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
            let mut line_jac = vec![f64::NAN; layout.values_len(CONDITIONS.len()).unwrap()];
            let (mut both, mut two) = (sigma.clone(), vec![f64::NAN; 2 * weights.len()]);
            let states = [State::Vmr, State::Temperature];
            lbl.cross_section_jacobian(
                &grid,
                &CONDITIONS,
                Derivatives::new(&states, &params),
                &mut both,
                &mut two,
                &mut line_jac,
                pool,
            )
            .unwrap();
            let row = |k: usize| &jac[k * weights.len()..(k + 1) * weights.len()];
            assert!(both == sigma, "{tier:?}: σ of the combined path");
            assert!(two == [row(2), row(0)].concat(), "{tier:?}: its state rows");
            (sigma, jac, vjp, line_jac)
        };
        let serial = on(None);
        for threads in [1, 2, 4, 8] {
            assert!(
                on(Some(&pool(threads))) == serial,
                "{tier:?}, {threads} threads"
            );
        }
        // The line parameters are evaluated at every point.
        let lbl = LineByLine::new(&list, tips2021(), direct(options)).unwrap();
        let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
        let mut line_jac = vec![f64::NAN; layout.values_len(CONDITIONS.len()).unwrap()];
        let mut sigma = vec![f64::NAN; weights.len()];
        let derivatives = Derivatives::new(&[], &params);
        lbl.cross_section_jacobian(
            &grid,
            &CONDITIONS,
            derivatives,
            &mut sigma,
            &mut [],
            &mut line_jac,
            None,
        )
        .unwrap();
        assert!(line_jac == serial.3, "{tier:?}: the line block");
        assert!(sigma != serial.0, "{tier:?}: not interpolated");
    }
}

/// The adjoint is the transpose of the interpolated derivatives, not of the direct ones: to
/// rounding for the state, and for the lines' intensities, in which σ is linear, Σ S ∂L/∂S = Σ g σ.
#[test]
fn the_adjoint_is_the_transpose() {
    for tier in TIERS {
        let mut worst = [0.0f64; 3];
        for case in cases(tier) {
            for (kind, grid) in grids(case.points, case.band) {
                let what = format!("{tier:?}, {}, {kind}", case.name);
                let lbl = LineByLine::new(&case.lines, tips2021(), case.options).unwrap();
                let (sigma, jac) = jacobian(&lbl, &grid, &STATES, None);
                let mut r = Random(11);
                let g: Vec<f64> = sigma.iter().map(|_| r.between(-1.0, 1.0)).collect();
                let vjp = lbl.cross_section_vjp(&grid, &CONDITIONS, &g, None).unwrap();
                let n = grid.len();
                for c in 0..CONDITIONS.len() {
                    for k in 0..3 {
                        let row = &jac[(k * CONDITIONS.len() + c) * n..][..n];
                        let terms = || row.iter().zip(&g[c * n..]).map(|(d, g)| d * g);
                        let (sum, size): (f64, f64) = (terms().sum(), terms().map(f64::abs).sum());
                        let error = (vjp.state()[3 * c + k] - sum).abs() / size.max(1e-300);
                        assert!(error <= 1e-13, "{what}, {c}, state {k}: {error:e}");
                        worst[0] = worst[0].max(error);
                    }
                }
                let by_s = vjp.field(LineField::SRef);
                let left: f64 = by_s
                    .iter()
                    .zip(case.lines.column(LineField::SRef).unwrap())
                    .map(|(d, s)| d * s)
                    .sum();
                let terms = || sigma.iter().zip(&g).map(|(s, g)| s * g);
                let (right, size): (f64, f64) = (terms().sum(), terms().map(f64::abs).sum());
                let error = (left - right).abs() / size;
                assert!(error <= 1e-13, "{what}, intensities: {error:e}");
                worst[1] = worst[1].max(error);
                // Every field against the direct sum.
                let exact = LineByLine::new(&case.lines, tips2021(), direct(case.options)).unwrap();
                let exact = exact
                    .cross_section_vjp(&grid, &CONDITIONS, &g, None)
                    .unwrap();
                for field in LineField::ALL {
                    let (own, exact) = (vjp.field(field), exact.field(field));
                    let largest = exact.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                    for (own, exact) in own.iter().zip(exact) {
                        let error = (own - exact).abs() / largest.max(1e-300);
                        let most = if tier == Tier::Fast { 1e-5 } else { 1e-11 };
                        assert!(error <= most, "{what}, {field:?}: {error:e}");
                        worst[2] = worst[2].max(error);
                    }
                }
            }
        }
        eprintln!("{tier:?}: worst {worst:?}");
    }
}

/// Where the direct sum is as fast it is used, bit for bit: on short grids, and for a few lines.
#[test]
fn small_calls_are_the_direct_sum() {
    let short = grids(400, [1000.0, 1040.0]).swap_remove(0).1;
    let long = grids(20_000, [1000.0, 1040.0]).swap_remove(0).1;
    for (n, grid) in [(300, short), (2, long)] {
        let list = lines(n, 2, [980.0, 1060.0], false);
        let of = |options| values(&LineByLine::new(&list, tips2021(), options).unwrap(), &grid);
        assert!(of(Options::default()) == of(direct(Options::default())));
    }
}

/// Grids that begin and end near, or far from, the lines, and windows that end beyond them.
#[test]
fn lines_beyond_the_grid_count() {
    let list = lines(3000, 2, [1000.0, 1001.0], false);
    for tier in TIERS {
        let options = Options::default().with_tier(tier);
        for band in [
            [977.0, 990.0],
            [1001.5, 1015.0],
            [1018.0, 1027.0],
            [1000.4, 1000.6],
        ] {
            let (_, grid) = grids(3000, band).swap_remove(0);
            let own = values(&LineByLine::new(&list, tips2021(), options).unwrap(), &grid);
            let exact = values(
                &LineByLine::new(&list, tips2021(), direct(options)).unwrap(),
                &grid,
            );
            assert!(own != exact, "{band:?}: not interpolated");
            for (a, b) in own.iter().zip(&exact) {
                let error = (a - b).abs();
                let most = if tier == Tier::Fast { 1e-6 } else { 2e-13 };
                assert!(error <= most * b, "{tier:?}, {band:?}: {a} {b}");
            }
        }
    }
}

/// Windows that end exactly at a grid point, and so between two leaves for every 32nd line: a leaf
/// then belongs to the window as a whole or not at all.
#[test]
fn windows_can_end_between_leaves() {
    // Every ν and ν₀ and their differences are exact.
    let step = 1.0 / 256.0;
    let grid: Vec<f64> = (0..8192).map(|i| 1024.0 + step * f64::from(i)).collect();
    let mut columns = LineColumns::default();
    for i in 0..500 {
        columns.molecule.push(2);
        columns.isotopologue.push(1);
        columns.nu.push(1024.0 + 16.0 * step * f64::from(i));
        columns.s_ref.push(1e-22);
        columns.e_lower.push(100.0);
        columns.gamma_air.push(0.07);
        columns.gamma_self.push(0.09);
        columns.n_air.push(0.7);
        columns.delta_air.push(0.0);
    }
    let list = LineList::from_columns(columns).unwrap();
    let options = Options::default().with_cutoff(8.0);
    let own = values(&LineByLine::new(&list, tips2021(), options).unwrap(), &grid);
    let exact = LineByLine::new(&list, tips2021(), direct(options)).unwrap();
    let exact = values(&exact, &grid);
    assert!(own != exact, "not interpolated");
    for (a, b) in own.iter().zip(&exact) {
        assert!((a - b).abs() <= 1e-6 * b, "{a} {b}");
    }
}

/// Lines in a wide gap of the grid, close to its ends: the places of the nodes are rounded relative
/// to the distance from the line, not to the width of the gap.
#[test]
fn a_gap_in_the_grid_costs_no_accuracy() {
    // The gap is inside a leaf.
    let part = |low: f64| (0..5003).map(move |i| low + 2e-4 * f64::from(i));
    let grid: Vec<f64> = part(1000.0).chain(part(1100.0)).collect();
    let list = lines(200, 2, [1000.9, 1001.1], false);
    let options = Options::default().with_tier(Tier::Accurate);
    let own = values(&LineByLine::new(&list, tips2021(), options).unwrap(), &grid);
    let exact = LineByLine::new(&list, tips2021(), direct(options)).unwrap();
    let exact = values(&exact, &grid);
    assert!(own != exact, "not interpolated");
    let mut worst = 0.0f64;
    for (a, b) in own.iter().zip(&exact) {
        worst = worst.max((a - b).abs() / b);
    }
    eprintln!("gap: worst {worst:e}");
    assert!(worst <= 3e-14, "{worst:e}");
}
