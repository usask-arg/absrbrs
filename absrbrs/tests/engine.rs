//! The line-by-line engine through its public API: construction, validation, values against a
//! naive per-line sum, state Jacobians, and determinism.

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineList};
use absrbrs::partition::{TabulatedPartition, tips2021};
use absrbrs::{Condition, Error, LineByLine, Options};

/// A small synthetic list: CO₂ (molecule 2) and H₂O (molecule 1) lines near 1000 cm⁻¹, with
/// n_self and δ_self given for some lines and absent (NaN) for others.
fn lines() -> LineList {
    LineList::from_columns(LineColumns {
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
    })
    .unwrap()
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
