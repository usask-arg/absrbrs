//! The line-by-line engine through its public API: construction, validation, values against a
//! naive per-line sum, state Jacobians, and determinism.

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineList};
use absrbrs::partition::{TabulatedPartition, tips2021};
use absrbrs::{Condition, Error, LineByLine, Options, State, TILE};

/// A small synthetic list: CO₂ (molecule 2) and H₂O (molecule 1) lines near 1000 cm⁻¹, with
/// n_self and δ_self given for some lines and absent (NaN) for others.
fn columns() -> LineColumns {
    LineColumns {
        molecule: vec![2, 2, 1, 2, 1, 2],
        isotopologue: vec![1, 2, 1, 1, 2, 1],
        nu: vec![1000.0, 1000.3, 999.2, 1003.5, 1001.1, 1012.0],
        s_ref: vec![1e-20, 3e-22, 2e-21, 5e-21, 7e-23, 4e-20],
        e_lower: vec![100.0, 500.0, 300.0, 50.0, 1200.0, 0.0],
        gamma_air: vec![0.07, 0.065, 0.09, 0.072, 0.08, 0.06],
        gamma_self: vec![0.09, 0.085, 0.4, 0.093, 0.35, 0.08],
        n_air: vec![0.75, 0.7, 0.68, 0.74, 0.65, 0.72],
        delta_air: vec![-0.002, -0.003, -0.01, 0.0, -0.005, -0.001],
        n_self: Some(vec![0.7, f64::NAN, 0.6, f64::NAN, 0.55, 0.7]),
        delta_self: Some(vec![f64::NAN, -0.004, -0.02, f64::NAN, f64::NAN, -0.002]),
        deltap_air: None,
        mixing: None,
    }
}

fn lines() -> LineList {
    LineList::from_columns(columns()).unwrap()
}

/// `new` must fail with `InvalidInput` whose message contains `needle`.
fn invalid<T: std::fmt::Debug>(result: absrbrs::Result<T>, needle: &str) {
    match result {
        Err(Error::InvalidInput(message)) => {
            assert!(message.contains(needle), "{message:?} lacks {needle:?}")
        }
        other => panic!("expected InvalidInput containing {needle:?}, got {other:?}"),
    }
}

fn one_line(molecule: u16, isotopologue: u16) -> LineList {
    LineList::from_columns(LineColumns {
        molecule: vec![molecule],
        isotopologue: vec![isotopologue],
        nu: vec![1000.0],
        s_ref: vec![1e-21],
        e_lower: vec![100.0],
        gamma_air: vec![0.07],
        gamma_self: vec![0.09],
        n_air: vec![0.75],
        delta_air: vec![-0.002],
        ..Default::default()
    })
    .unwrap()
}

#[test]
fn options_default_and_builders() {
    let o = Options::default();
    assert_eq!((o.tier, o.cutoff, o.cull_below), (Tier::Fast, 25.0, None));
    let o = o
        .with_tier(Tier::Accurate)
        .with_cutoff(10.0)
        .with_cull_below(Some(1e-25));
    assert_eq!(
        (o.tier, o.cutoff, o.cull_below),
        (Tier::Accurate, 10.0, Some(1e-25))
    );
    assert_eq!(
        Condition::new(250.0, 1e4, 0.1),
        Condition {
            temperature: 250.0,
            pressure: 1e4,
            vmr: 0.1
        }
    );
}

#[test]
fn new_keeps_every_line_and_reports_options() {
    let lbl = LineByLine::new(&lines(), tips2021(), Options::default()).unwrap();
    assert_eq!(lbl.len(), 6);
    assert!(!lbl.is_empty());
    assert_eq!(lbl.options(), Options::default());
    let empty = LineList::from_columns(LineColumns::default()).unwrap();
    assert!(
        LineByLine::new(&empty, tips2021(), Options::default())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn cull_below_drops_weak_lines_at_construction() {
    let options = Options::default().with_cull_below(Some(2e-21));
    // S_ref ≥ 2e-21 is kept (1e-20, 2e-21, 5e-21, 4e-20); 3e-22 and 7e-23 are dropped.
    assert_eq!(
        LineByLine::new(&lines(), tips2021(), options)
            .unwrap()
            .len(),
        4
    );
}

#[test]
fn invalid_options_are_rejected() {
    for cutoff in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let options = Options::default().with_cutoff(cutoff);
        invalid(LineByLine::new(&lines(), tips2021(), options), "cutoff");
    }
    for cull in [-1e-30, f64::NAN, f64::INFINITY] {
        let options = Options::default().with_cull_below(Some(cull));
        invalid(LineByLine::new(&lines(), tips2021(), options), "cull_below");
    }
}

#[test]
fn isotopologue_without_a_mass_is_invalid_input() {
    // H₂O isotopologue 8 has a TIPS-2021 table but is not in HAPI's isotopologue table.
    assert!(absrbrs::lines::isotopologue(1, 8).is_none());
    assert!(tips2021().temperature_range(1, 8).is_some());
    invalid(
        LineByLine::new(&one_line(1, 8), tips2021(), Options::default()),
        "molecule 1, isotopologue 8 has no known mass",
    );
}

#[test]
fn missing_partition_function_is_reported() {
    let result = LineByLine::new(
        &one_line(2, 1),
        TabulatedPartition::new(),
        Options::default(),
    );
    assert!(matches!(
        result,
        Err(Error::MissingPartitionFunction {
            molecule: 2,
            isotopologue: 1
        })
    ));
}

#[test]
fn partition_table_must_cover_the_reference_temperature() {
    let mut table = TabulatedPartition::new();
    table
        .insert(2, 1, &[100.0, 200.0, 250.0], &[100.0, 200.0, 250.0])
        .unwrap();
    invalid(
        LineByLine::new(&one_line(2, 1), table, Options::default()),
        "molecule 2, isotopologue 1 covers 100 K to 250 K, which does not include the \
         reference temperature 296 K",
    );
}

#[test]
fn line_by_line_is_send_sync_and_owns_its_data() {
    fn check<T: Send + Sync + 'static>() {}
    check::<LineByLine>();
    // Built from a table that is then dropped: nothing is borrowed.
    let mut table = TabulatedPartition::new();
    table
        .insert(2, 1, &[100.0, 400.0], &[100.0, 400.0])
        .unwrap();
    let lbl = LineByLine::new(&one_line(2, 1), table, Options::default()).unwrap();
    assert_eq!(lbl.len(), 1);
}

/// A two-line list: a strong (2, 1) line and a weak (1, 8) line, which has no mass.
fn strong_and_massless() -> LineList {
    LineList::from_columns(LineColumns {
        molecule: vec![2, 1],
        isotopologue: vec![1, 8],
        nu: vec![1000.0, 1001.0],
        s_ref: vec![1e-20, 1e-25],
        e_lower: vec![100.0, 100.0],
        gamma_air: vec![0.07, 0.07],
        gamma_self: vec![0.09, 0.09],
        n_air: vec![0.75, 0.75],
        delta_air: vec![-0.002, -0.002],
        ..Default::default()
    })
    .unwrap()
}

#[test]
fn only_lines_that_survive_culling_are_checked() {
    let list = strong_and_massless();
    let culled = Options::default().with_cull_below(Some(1e-22));
    assert_eq!(LineByLine::new(&list, tips2021(), culled).unwrap().len(), 1);
    invalid(
        LineByLine::new(&list, tips2021(), Options::default()),
        "has no known mass",
    );
    // The culled line's isotopologue needs no partition function either.
    let mut table = TabulatedPartition::new();
    table
        .insert(2, 1, &[100.0, 400.0], &[100.0, 400.0])
        .unwrap();
    assert_eq!(LineByLine::new(&list, table, culled).unwrap().len(), 1);
}

#[test]
fn culling_every_line_leaves_an_empty_calculator() {
    let options = Options::default().with_cull_below(Some(1.0));
    let lbl = LineByLine::new(&lines(), tips2021(), options).unwrap();
    assert!(lbl.is_empty());
    assert_eq!(lbl.len(), 0);
}

/// A partition function with a fixed answer at every temperature and no known range.
struct Fixed(Result<f64, ()>);

impl absrbrs::partition::PartitionFunction for Fixed {
    fn evaluate(
        &self,
        _molecule: u16,
        _isotopologue: u16,
        temperature: f64,
    ) -> absrbrs::Result<absrbrs::partition::PartitionValue> {
        match self.0 {
            Ok(q) => Ok(absrbrs::partition::PartitionValue { q, dlnq_dt: 0.0 }),
            Err(()) => Err(Error::OutsideTable {
                molecule: 2,
                isotopologue: 1,
                temperature,
            }),
        }
    }
}

#[test]
fn unknown_table_range_uses_the_short_message() {
    invalid(
        LineByLine::new(&one_line(2, 1), Fixed(Err(())), Options::default()),
        "molecule 2, isotopologue 1 does not cover the reference temperature 296 K",
    );
}

#[test]
fn non_finite_or_non_positive_q_is_rejected() {
    for q in [0.0, f64::NAN, -1.0, f64::INFINITY] {
        invalid(
            LineByLine::new(&one_line(2, 1), Fixed(Ok(q)), Options::default()),
            "must be finite and positive",
        );
    }
}

#[test]
fn table_starting_above_the_reference_temperature_is_rejected() {
    let mut table = TabulatedPartition::new();
    table
        .insert(2, 1, &[300.0, 400.0], &[300.0, 400.0])
        .unwrap();
    invalid(
        LineByLine::new(&one_line(2, 1), table, Options::default()),
        "covers 300 K to 400 K, which does not include the reference temperature 296 K",
    );
}

#[test]
fn missing_mass_is_reported_before_a_missing_partition_function() {
    invalid(
        LineByLine::new(
            &one_line(1, 8),
            TabulatedPartition::new(),
            Options::default(),
        ),
        "has no known mass",
    );
}

#[test]
fn shared_partition_tables_are_accepted() {
    let mut table = TabulatedPartition::new();
    table
        .insert(2, 1, &[100.0, 400.0], &[100.0, 400.0])
        .unwrap();
    let shared = std::sync::Arc::new(table);
    let lbl = LineByLine::new(
        &one_line(2, 1),
        std::sync::Arc::clone(&shared),
        Options::default(),
    )
    .unwrap();
    assert_eq!(lbl.len(), 1);
}

/// σ at every grid point and condition (row-major `[condition][point]`).
fn values(lbl: &LineByLine, grid: &[f64], conditions: &[Condition]) -> absrbrs::Result<Vec<f64>> {
    let mut out = vec![f64::NAN; grid.len() * conditions.len()];
    lbl.cross_section(grid, conditions, &mut out, None)?;
    Ok(out)
}

const AIR: Condition = Condition::new(296.0, 101_325.0, 0.0);

#[test]
fn an_isolated_line_integrates_to_its_intensity() {
    // At T_ref, S(T) = S_ref, and ∫σ dν = 10⁻⁴ S_ref m² cm⁻¹/molecule. At 10 Pa the line is
    // Doppler-broadened (σ_D ≈ 1.1e-3 cm⁻¹, γ_L ≈ 7e-6 cm⁻¹); the Lorentz wings beyond ±1 cm⁻¹
    // carry (2/π)γ_L/1 ≈ 4.4e-6 of the area.
    let lbl = LineByLine::new(&one_line(2, 1), tips2021(), Options::default()).unwrap();
    let grid: Vec<f64> = (-5000..=5000)
        .map(|i| 1000.0 + f64::from(i) * 2e-4)
        .collect();
    let sigma = values(&lbl, &grid, &[Condition::new(296.0, 10.0, 0.0)]).unwrap();
    let integral: f64 = sigma.iter().sum::<f64>() * 2e-4;
    let expected = 1e-4 * 1e-21;
    assert!(
        (integral / expected - 1.0).abs() < 1e-5,
        "∫σ = {integral:e}, 10⁻⁴ S_ref = {expected:e}"
    );
}

#[test]
fn the_window_is_half_open_about_the_unshifted_centre() {
    // ν₀ = 1000, W = 5: 995 is inside the window, 1005 is not. The shift δ_air p moves the
    // profile, not the window.
    let options = Options::default().with_cutoff(5.0);
    let lbl = LineByLine::new(&one_line(2, 1), tips2021(), options).unwrap();
    let grid = [994.999_999_999, 995.0, 1_004.999_999_999, 1005.0];
    let sigma = values(&lbl, &grid, &[AIR]).unwrap();
    assert_eq!(sigma[0], 0.0);
    assert!(sigma[1] > 0.0);
    assert!(sigma[2] > 0.0);
    assert_eq!(sigma[3], 0.0);
}

#[test]
fn out_is_overwritten_and_rows_follow_the_conditions() {
    let lbl = LineByLine::new(&lines(), tips2021(), Options::default()).unwrap();
    let grid: Vec<f64> = (0..300).map(|i| 990.0 + 0.1 * f64::from(i)).collect();
    let cold = Condition::new(200.0, 5e4, 0.2);
    let both = values(&lbl, &grid, &[AIR, cold]).unwrap();
    let mut out = vec![1.0; grid.len()];
    lbl.cross_section(&grid, &[cold], &mut out, None).unwrap();
    assert_eq!(out, both[grid.len()..]);
    assert_eq!(values(&lbl, &grid, &[AIR]).unwrap(), both[..grid.len()]);
    assert!(both.iter().all(|v| *v > 0.0));
}

#[test]
fn empty_grids_and_condition_lists_are_valid() {
    let lbl = LineByLine::new(&lines(), tips2021(), Options::default()).unwrap();
    assert!(values(&lbl, &[], &[AIR]).unwrap().is_empty());
    assert!(values(&lbl, &[1000.0], &[]).unwrap().is_empty());
}

#[test]
fn invalid_grids_conditions_and_buffers_are_rejected() {
    let lbl = LineByLine::new(&lines(), tips2021(), Options::default()).unwrap();
    invalid(
        values(&lbl, &[1000.0, f64::NAN], &[AIR]),
        "not finite: NaN at index 1",
    );
    invalid(
        values(&lbl, &[1000.0, 1000.0], &[AIR]),
        "not strictly increasing",
    );
    invalid(
        values(&lbl, &[1001.0, 1000.0], &[AIR]),
        "not strictly increasing",
    );
    for (c, needle) in [
        (
            Condition::new(0.0, 1e5, 0.0),
            "condition 1: temperature 0 K",
        ),
        (Condition::new(f64::NAN, 1e5, 0.0), "temperature NaN K"),
        (Condition::new(250.0, -1.0, 0.0), "pressure -1 Pa"),
        (Condition::new(250.0, f64::INFINITY, 0.0), "pressure inf Pa"),
        (Condition::new(250.0, 1e5, 1.5), "vmr 1.5"),
        (Condition::new(250.0, 1e5, -0.1), "vmr -0.1"),
        (Condition::new(250.0, 1e5, f64::NAN), "vmr NaN"),
    ] {
        invalid(values(&lbl, &[1000.0], &[AIR, c]), needle);
    }
    let mut short = vec![0.0; 3];
    invalid(
        lbl.cross_section(&[1000.0, 1001.0], &[AIR, AIR], &mut short, None),
        "out has 3 values, but the shape 2 × 2 needs 4",
    );
}

#[test]
fn temperatures_outside_a_partition_table_are_reported() {
    // O₃ (molecule 3) is tabulated up to 1000 K.
    let lbl = LineByLine::new(&one_line(3, 1), tips2021(), Options::default()).unwrap();
    let hot = Condition::new(1500.0, 1e5, 0.0);
    let mut out = vec![7.0; 2];
    let result = lbl.cross_section(&[1000.0], &[AIR, hot], &mut out, None);
    assert!(matches!(
        result,
        Err(Error::OutsideTable {
            molecule: 3,
            isotopologue: 1,
            temperature: 1500.0
        })
    ));
    assert_eq!(out, [7.0, 7.0]); // unchanged on error
}

#[test]
fn the_lower_bound_is_inclusive_at_tile_and_grid_edges() {
    // ν₀ = 1000, W = 5: a point exactly at ν₀ − W = 995 gets the line, also as the last point
    // of a tile or of the grid; a point exactly at ν₀ + W = 1005 does not, also as the first
    // point of a tile.
    let options = Options::default().with_cutoff(5.0);
    let lbl = LineByLine::new(&one_line(2, 1), tips2021(), options).unwrap();
    let mut grid: Vec<f64> = (0..TILE)
        .map(|i| 995.0 - (TILE - 1 - i) as f64 * 1e-3)
        .collect();
    assert_eq!(grid[TILE - 1], 995.0);
    grid.extend((1..10).map(|i| 995.0 + f64::from(i) * 0.5));
    let sigma = values(&lbl, &grid, &[AIR]).unwrap();
    assert!(sigma[TILE - 1] > 0.0, "{}", sigma[TILE - 1]);
    assert_eq!(sigma[TILE - 2], 0.0);

    let sigma = values(&lbl, &[990.0, 995.0], &[AIR]).unwrap();
    assert!(sigma[1] > 0.0);

    let mut grid: Vec<f64> = (0..TILE).map(|i| 990.0 + i as f64 * 1e-3).collect();
    grid.push(1005.0);
    let sigma = values(&lbl, &grid, &[AIR]).unwrap();
    assert_eq!(sigma[TILE], 0.0);
}

/// σ and the Jacobian for `states` (rows `[direction][condition][point]`).
fn jacobian(
    lbl: &LineByLine,
    grid: &[f64],
    conditions: &[Condition],
    states: &[State],
) -> absrbrs::Result<(Vec<f64>, Vec<f64>)> {
    let n = grid.len() * conditions.len();
    let (mut out, mut jac) = (vec![f64::NAN; n], vec![f64::NAN; n * states.len()]);
    lbl.cross_section_state_jacobian(grid, conditions, states, &mut out, &mut jac, None)?;
    Ok((out, jac))
}

/// 3 000 points from 990 to 1015 cm⁻¹, nonuniform: the lines of `lines()` and their wings.
fn grid() -> Vec<f64> {
    (0..3000)
        .map(|i| {
            let s = f64::from(i) / 2999.0;
            990.0 + 25.0 * s + 0.4 * (3.0 * s).sin()
        })
        .collect()
}

const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];

/// Every direction against Richardson-extrapolated central differences of the values, on the
/// Accurate tier. The error at each point is measured relative to max(|∂σ/∂θ|, 10⁻³ × the
/// row's largest |∂σ/∂θ|), so that zero crossings of the derivative are not divided by zero.
#[test]
fn state_jacobian_matches_richardson_finite_differences() {
    let options = Options::default().with_tier(Tier::Accurate);
    let lbl = LineByLine::new(&lines(), tips2021(), options).unwrap();
    let grid = grid();
    // TIPS-2021 is a cubic Hermite interpolant on a 1 K grid, C¹ only: each temperature keeps
    // T ± 2h inside one interval, where the differences converge at their full order.
    let conditions = [
        Condition::new(296.3, 101_325.0, 0.3),
        Condition::new(220.7, 5000.0, 0.5),
        Condition::new(150.4, 2e5, 0.2),
        Condition::new(999.6, 1000.0, 0.7),
    ];
    let mut worst = 0.0f64;
    for c in conditions {
        let (_, jac) = jacobian(&lbl, &grid, &[c], &STATES).unwrap();
        for (k, state) in STATES.iter().enumerate() {
            let (h, step): (f64, fn(&mut Condition, f64)) = match state {
                State::Temperature => (0.01, |c, h| c.temperature += h),
                State::Pressure => (1e-3 * c.pressure, |c, h| c.pressure += h),
                _ => (1e-3, |c, h| c.vmr += h),
            };
            let at = |h: f64| {
                let mut shifted = c;
                step(&mut shifted, h);
                values(&lbl, &grid, &[shifted]).unwrap()
            };
            let central = |h: f64| -> Vec<f64> {
                let (p, m) = (at(h), at(-h));
                p.iter().zip(&m).map(|(p, m)| (p - m) / (2.0 * h)).collect()
            };
            let (d1, d2) = (central(h), central(h / 2.0));
            let row = &jac[k * grid.len()..(k + 1) * grid.len()];
            let largest = row.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for i in 0..grid.len() {
                let fd = (4.0 * d2[i] - d1[i]) / 3.0;
                let err = (row[i] - fd).abs() / row[i].abs().max(1e-3 * largest);
                assert!(err <= 1e-8, "{c:?}, {state:?}, ν = {}: {err:e}", grid[i]);
                worst = worst.max(err);
            }
        }
    }
    eprintln!("state Jacobian vs Richardson differences: worst {worst:e}");
}

#[test]
fn fewer_directions_give_the_same_rows_bitwise() {
    let grid = grid();
    let conditions = [AIR, Condition::new(230.0, 2e4, 0.4)];
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl =
            LineByLine::new(&lines(), tips2021(), Options::default().with_tier(tier)).unwrap();
        let n = grid.len() * conditions.len();
        let sigma = values(&lbl, &grid, &conditions).unwrap();
        let (out, all) = jacobian(&lbl, &grid, &conditions, &STATES).unwrap();
        assert_eq!(out, sigma, "{tier:?}: the values of the two paths");
        let row = |s: State| {
            let k = STATES.iter().position(|&t| t == s).unwrap();
            &all[k * n..(k + 1) * n]
        };
        let subsets: [&[State]; 7] = [
            &[State::Temperature],
            &[State::Pressure],
            &[State::Vmr],
            &[State::Vmr, State::Temperature],
            &[State::Pressure, State::Vmr],
            &[State::Temperature, State::Pressure],
            &[State::Vmr, State::Pressure, State::Temperature],
        ];
        for states in subsets {
            let (out, jac) = jacobian(&lbl, &grid, &conditions, states).unwrap();
            assert_eq!(out, sigma, "{tier:?}, {states:?}: values");
            for (k, &s) in states.iter().enumerate() {
                assert_eq!(
                    &jac[k * n..(k + 1) * n],
                    row(s),
                    "{tier:?}, {states:?}: {s:?}"
                );
            }
        }
        let (out, jac) = jacobian(&lbl, &grid, &conditions, &[]).unwrap();
        assert!(out == sigma && jac.is_empty());
    }
}

#[test]
fn jacobian_arguments_are_checked() {
    let lbl = LineByLine::new(&lines(), tips2021(), Options::default()).unwrap();
    let repeated = [State::Pressure, State::Temperature, State::Pressure];
    invalid(
        jacobian(&lbl, &[1000.0], &[AIR], &repeated),
        "Pressure is requested twice",
    );
    let (mut out, mut jac) = (vec![0.0; 2], vec![0.0; 3]);
    invalid(
        lbl.cross_section_state_jacobian(
            &[1000.0, 1001.0],
            &[AIR],
            &STATES,
            &mut out,
            &mut jac,
            None,
        ),
        "jac has 3 values, but the shape 3 × 1 × 2 needs 6",
    );
}

/// A call over several conditions gives, row for row, the results of one call per condition,
/// bitwise (the grid spans several tiles).
#[test]
fn a_multi_condition_jacobian_equals_per_condition_calls_bitwise() {
    let grid = long_grid();
    let conditions = [
        AIR,
        Condition::new(230.0, 2e4, 0.4),
        Condition::new(296.0, 0.0, 0.5),
        Condition::new(999.6, 1000.0, 0.7),
    ];
    let (n, m) = (grid.len(), conditions.len());
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl =
            LineByLine::new(&lines(), tips2021(), Options::default().with_tier(tier)).unwrap();
        for states in [&STATES[..], &[State::Vmr, State::Temperature]] {
            let (out, jac) = jacobian(&lbl, &grid, &conditions, states).unwrap();
            for (j, &c) in conditions.iter().enumerate() {
                let (one, one_jac) = jacobian(&lbl, &grid, &[c], states).unwrap();
                assert_eq!(
                    &out[j * n..(j + 1) * n],
                    one,
                    "{tier:?}, condition {j}: values"
                );
                for (k, s) in states.iter().enumerate() {
                    assert_eq!(
                        &jac[(k * m + j) * n..(k * m + j + 1) * n],
                        &one_jac[k * n..(k + 1) * n],
                        "{tier:?}, condition {j}: {s:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn jacobian_shapes_with_empty_states_grids_and_conditions() {
    let lbl = LineByLine::new(&lines(), tips2021(), Options::default()).unwrap();
    // No directions: `jac` must be empty.
    let (mut out, mut jac) = (vec![0.0; 1], vec![0.0; 1]);
    invalid(
        lbl.cross_section_state_jacobian(&[1000.0], &[AIR], &[], &mut out, &mut jac, None),
        "jac has 1 values, but the shape 0 × 1 × 1 needs 0",
    );
    // An empty grid, or no conditions, with directions: both buffers are empty.
    let (out, jac) = jacobian(&lbl, &[], &[AIR], &STATES).unwrap();
    assert!(out.is_empty() && jac.is_empty());
    let (out, jac) = jacobian(&lbl, &[1000.0], &[], &STATES).unwrap();
    assert!(out.is_empty() && jac.is_empty());
    let mut jac = vec![0.0; 3];
    invalid(
        lbl.cross_section_state_jacobian(&[], &[AIR], &STATES, &mut [], &mut jac, None),
        "jac has 3 values, but the shape 3 × 1 × 0 needs 0",
    );
}

#[test]
fn jacobian_buffers_are_unchanged_on_error() {
    // O₃ (molecule 3) is tabulated up to 1000 K.
    let lbl = LineByLine::new(&one_line(3, 1), tips2021(), Options::default()).unwrap();
    let hot = Condition::new(1500.0, 1e5, 0.0);
    // (grid, conditions, states, out.len(), jac.len()), one error each.
    type Case<'a> = (&'a [f64], &'a [Condition], &'a [State], usize, usize);
    let cases: [Case; 5] = [
        (&[1000.0], &[AIR], &[State::Vmr, State::Vmr], 1, 2),
        (&[1000.0], &[AIR], &STATES, 1, 2),
        (&[1000.0], &[AIR], &STATES, 2, 3),
        (&[1001.0, 1000.0], &[AIR], &STATES, 2, 6),
        (&[1000.0], &[AIR, hot], &STATES, 2, 6),
    ];
    for (grid, conditions, states, n_out, n_jac) in cases {
        let (mut out, mut jac) = (vec![7.0; n_out], vec![7.0; n_jac]);
        let result =
            lbl.cross_section_state_jacobian(grid, conditions, states, &mut out, &mut jac, None);
        assert!(result.is_err(), "{grid:?}, {conditions:?}, {states:?}");
        assert!(out.iter().chain(&jac).all(|&v| v == 7.0), "{result:?}");
    }
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

/// σ, the values returned with the Jacobian, and the full Jacobian on `pool`, as bit patterns.
type Bits = (Vec<u64>, Vec<u64>, Vec<u64>);

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn on_pool(
    lbl: &LineByLine,
    grid: &[f64],
    conditions: &[Condition],
    pool: Option<&rayon::ThreadPool>,
) -> Bits {
    let n = grid.len() * conditions.len();
    let mut sigma = vec![f64::NAN; n];
    lbl.cross_section(grid, conditions, &mut sigma, pool)
        .unwrap();
    let (mut out, mut jac) = (vec![f64::NAN; n], vec![f64::NAN; 3 * n]);
    lbl.cross_section_state_jacobian(grid, conditions, &STATES, &mut out, &mut jac, pool)
        .unwrap();
    (bits(&sigma), bits(&out), bits(&jac))
}

/// 80 000 points (about 9.8 tiles) from 985 to 1020 cm⁻¹.
fn long_grid() -> Vec<f64> {
    (0..80_000)
        .map(|i| 985.0 + 35.0 * f64::from(i) / 79_999.0)
        .collect()
}

const CONDITIONS: [Condition; 3] = [
    AIR,
    Condition::new(230.0, 2e4, 0.4),
    Condition::new(180.0, 300.0, 1.0),
];

#[test]
fn results_are_bitwise_identical_for_any_thread_count() {
    let grid = long_grid();
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl =
            LineByLine::new(&lines(), tips2021(), Options::default().with_tier(tier)).unwrap();
        let serial = on_pool(&lbl, &grid, &CONDITIONS, None);
        for threads in [1, 2, 8] {
            let parallel = on_pool(&lbl, &grid, &CONDITIONS, Some(&pool(threads)));
            assert_eq!(parallel, serial, "{tier:?}, {threads} threads");
        }
    }
}

/// Fixed tile sizes for the tiling tests: the smallest a call chooses, one that is not a power
/// of two, the tile of phase 1c, and the largest.
const TILES: [usize; 4] = [1024, 1344, 2048, TILE];

/// The tile size changes the work decomposition only: each fixed size, serially and on 8
/// threads, gives the bits of the size the calls choose.
#[test]
fn results_do_not_depend_on_the_tile_size() {
    let grid = long_grid();
    for tier in [Tier::Fast, Tier::Accurate] {
        let options = Options::default().with_tier(tier);
        let lbl = LineByLine::new(&lines(), tips2021(), options).unwrap();
        let chosen = on_pool(&lbl, &grid, &CONDITIONS, Some(&pool(8)));
        for tile in TILES {
            let lbl = LineByLine::new(&lines(), tips2021(), options)
                .unwrap()
                .with_tile_size(tile);
            for (threads, pool) in [(0, None), (8, Some(pool(8)))] {
                let fixed = on_pool(&lbl, &grid, &CONDITIONS, pool.as_ref());
                assert_eq!(fixed, chosen, "{tier:?}, tile {tile}, {threads} threads");
            }
        }
    }
}

/// The base lines plus two CO₂ lines whose window edges fall exactly on grid points that
/// start a tile in some of the slices below: ν₀ − W is the grid point `lower` (included) and
/// ν₀ + W the grid point `upper` (excluded).
fn lines_with_edges(grid: &[f64], w: f64, lower: usize, upper: usize) -> LineList {
    // The ν₀ whose f64 shift by `sign * w` lands exactly on `target`.
    let centre = |target: f64, sign: f64| {
        let mut nu = target - sign * w;
        for _ in 0..64 {
            if nu + sign * w == target {
                return nu;
            }
            nu = if nu + sign * w < target {
                f64::from_bits(nu.to_bits() + 1)
            } else {
                f64::from_bits(nu.to_bits() - 1)
            };
        }
        panic!("no centre for {target}");
    };
    let mut c = columns();
    for nu in [centre(grid[lower], -1.0), centre(grid[upper], 1.0)] {
        c.molecule.push(2);
        c.isotopologue.push(1);
        c.nu.push(nu);
        c.s_ref.push(2e-20);
        c.e_lower.push(200.0);
        c.gamma_air.push(0.07);
        c.gamma_self.push(0.09);
        c.n_air.push(0.75);
        c.delta_air.push(-0.002);
        if let Some(v) = c.n_self.as_mut() {
            v.push(f64::NAN);
        }
        if let Some(v) = c.delta_self.as_mut() {
            v.push(f64::NAN);
        }
    }
    LineList::from_columns(c).unwrap()
}

/// The tiles start at different grid points when the grid starts elsewhere; every point keeps
/// its value bitwise, at every tile size of `TILES`. Both tiers, and a cutoff of 3 cm⁻¹ that
/// puts many window edges inside tiles; two lines have a window edge exactly on a tile
/// boundary of one of the slices (for every size that divides `TILE`).
#[test]
fn results_do_not_depend_on_where_the_tiles_fall() {
    let grid = long_grid();
    let n = grid.len();
    let slices = [
        (1, n),
        (777, n),
        (TILE - 1, n),
        (TILE + 5, n - 3),
        (0, 3 * TILE / 2),
    ];
    for (tier, cutoff) in [
        (Tier::Fast, 25.0),
        (Tier::Accurate, 25.0),
        (Tier::Fast, 3.0),
    ] {
        // Tile starts of the slices (TILE + 5) and (TILE - 1), two tiles in.
        let list = lines_with_edges(&grid, cutoff, 2 * TILE + 5, 2 * TILE - 1);
        let options = Options::default().with_tier(tier).with_cutoff(cutoff);
        let lbl = LineByLine::new(&list, tips2021(), options).unwrap();
        let (sigma, _, jac) = on_pool(&lbl, &grid, &CONDITIONS, None);
        let tiled = TILES.map(|tile| {
            let lbl = LineByLine::new(&list, tips2021(), options).unwrap();
            (tile, lbl.with_tile_size(tile))
        });
        for ((start, end), (tile, lbl)) in slices
            .into_iter()
            .flat_map(|s| tiled.iter().map(move |t| (s, t)))
        {
            let m = end - start;
            let (s, o, j) = on_pool(lbl, &grid[start..end], &CONDITIONS, Some(&pool(2)));
            for c in 0..CONDITIONS.len() {
                let at = |v: &[u64], len: usize, row: usize, lo: usize| {
                    v[row * len + lo..][..m].to_vec()
                };
                let ctx = format!("{tier:?} W={cutoff} tile {tile} {start}..{end} c={c}");
                assert_eq!(at(&s, m, c, 0), at(&sigma, n, c, start), "σ, {ctx}");
                assert_eq!(
                    at(&o, m, c, 0),
                    at(&sigma, n, c, start),
                    "σ from jacobian call, {ctx}"
                );
                for k in 0..3 {
                    let row = k * CONDITIONS.len() + c;
                    assert_eq!(
                        at(&j, m, row, 0),
                        at(&jac, n, row, start),
                        "∂σ, k={k}, {ctx}"
                    );
                }
            }
        }
    }
}
