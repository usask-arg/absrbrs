//! Invariants of the engine under random inputs (spec §8.3): σ is linear in S_ref, and no
//! finite input panics.

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList};
use absrbrs::partition::{TabulatedPartition, tips2021};
use absrbrs::{Condition, LineByLine, Options, State};
use proptest::prelude::*;

/// A double of either sign with a magnitude spread over the decades 10^lo to 10^hi.
fn magnitude(lo: f64, hi: f64) -> impl Strategy<Value = f64> {
    (lo..hi).prop_map(|e: f64| 10f64.powf(e))
}

/// Up to 12 CO₂ and H₂O lines between 900 and 1100 cm⁻¹.
fn lines() -> impl Strategy<Value = LineList> {
    prop::collection::vec(
        (
            0usize..3,
            900.0..1100.0f64,
            magnitude(-30.0, -18.0),
            0.0..3000.0f64,
            0.0..0.2f64,
            0.0..0.5f64,
            0.3..1.0f64,
            -0.02..0.02f64,
        ),
        0..12,
    )
    .prop_map(|rows| {
        let iso = [(2, 1), (2, 2), (1, 1)];
        LineList::from_columns(LineColumns {
            molecule: rows.iter().map(|r| iso[r.0].0).collect(),
            isotopologue: rows.iter().map(|r| iso[r.0].1).collect(),
            nu: rows.iter().map(|r| r.1).collect(),
            s_ref: rows.iter().map(|r| r.2).collect(),
            e_lower: rows.iter().map(|r| r.3).collect(),
            gamma_air: rows.iter().map(|r| r.4).collect(),
            gamma_self: rows.iter().map(|r| r.5).collect(),
            n_air: rows.iter().map(|r| r.6).collect(),
            delta_air: rows.iter().map(|r| r.7).collect(),
            ..Default::default()
        })
        .unwrap()
    })
}

/// A sorted grid of up to 300 distinct points in 880 to 1120 cm⁻¹.
fn grid() -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(880.0..1120.0f64, 0..300).prop_map(|mut g| {
        g.sort_by(f64::total_cmp);
        g.dedup();
        g
    })
}

fn condition() -> impl Strategy<Value = Condition> {
    (100.0..1000.0f64, 0.0..2e5f64, 0.0..=1.0f64).prop_map(|(t, p, x)| Condition::new(t, p, x))
}

const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// σ(s·S_ref) = s·σ(S_ref): exactly for a power of two, to rounding otherwise (every term
    /// is positive, so the bound is relative at each point).
    #[test]
    fn values_are_linear_in_s_ref(
        lines in lines(),
        grid in grid(),
        conditions in prop::collection::vec(condition(), 1..4),
        scale in 1e-3..1e3f64,
        power in -20i32..20,
    ) {
        let lbl = LineByLine::new(&lines, tips2021(), Options::default()).unwrap();
        let n = grid.len() * conditions.len();
        let mut base = vec![0.0; n];
        lbl.cross_section(&grid, &conditions, &mut base, None).unwrap();
        let s_ref = lines.column(LineField::SRef).unwrap();
        for (s, exact) in [(scale, false), (2f64.powi(power), true)] {
            let scaled = lines.with_column(LineField::SRef, s_ref.iter().map(|v| v * s).collect())
                .unwrap();
            let lbl = LineByLine::new(&scaled, tips2021(), Options::default()).unwrap();
            let mut out = vec![0.0; n];
            lbl.cross_section(&grid, &conditions, &mut out, None).unwrap();
            for (o, b) in out.iter().zip(&base) {
                if exact {
                    prop_assert_eq!(*o, b * s);
                } else {
                    prop_assert!((o - b * s).abs() <= 1e-13 * b * s, "{} vs {}", o, b * s);
                }
            }
        }
    }

    /// Arbitrary finite inputs, valid or not, give results or errors, never a panic.
    #[test]
    fn finite_inputs_never_panic(
        lines in lines(),
        grid in prop::collection::vec(-1e300..1e300f64, 0..40),
        conditions in prop::collection::vec(
            (-1e300..1e300f64, -1e300..1e300f64, -2.0..2.0f64), 0..4
        ),
        cutoff in magnitude(-300.0, 300.0),
        accurate in any::<bool>(),
        sorted in any::<bool>(),
    ) {
        let mut grid = grid;
        if sorted {
            grid.sort_by(f64::total_cmp);
            grid.dedup();
        }
        let tier = if accurate { Tier::Accurate } else { Tier::Fast };
        let options = Options::default().with_tier(tier).with_cutoff(cutoff);
        let Ok(lbl) = LineByLine::new(&lines, tips2021(), options) else {
            return Ok(());
        };
        let conditions: Vec<Condition> =
            conditions.into_iter().map(|(t, p, x)| Condition::new(t, p, x)).collect();
        let n = grid.len() * conditions.len();
        let (mut out, mut jac) = (vec![0.0; n], vec![0.0; 3 * n]);
        let _ = lbl.cross_section(&grid, &conditions, &mut out, None);
        let _ = lbl.cross_section_state_jacobian(&grid, &conditions, &STATES, &mut out, &mut jac, None);
    }

    /// Valid but extreme inputs (lines anywhere from 10⁻³⁰⁰ to 10³⁰⁰ cm⁻¹, any temperature,
    /// pressure and cutoff, with a partition table that covers every temperature) never panic:
    /// the results may overflow to ∞ or NaN, but the call returns.
    #[test]
    fn extreme_valid_inputs_never_panic(
        nu in prop::collection::vec(magnitude(-300.0, 300.0), 1..6),
        s_ref in magnitude(-300.0, 300.0),
        widths in (magnitude(-300.0, 300.0), magnitude(-300.0, 300.0)),
        n_air in -5.0..5.0f64,
        delta_air in -1e10..1e10f64,
        grid in prop::collection::vec(magnitude(-300.0, 300.0), 1..30),
        t in magnitude(-300.0, 300.0),
        p in magnitude(-300.0, 300.0),
        vmr in 0.0..=1.0f64,
        cutoff in magnitude(-300.0, 300.0),
        accurate in any::<bool>(),
    ) {
        let n = nu.len();
        let lines = LineList::from_columns(LineColumns {
            molecule: vec![2; n],
            isotopologue: vec![1; n],
            nu,
            s_ref: vec![s_ref; n],
            e_lower: vec![100.0; n],
            gamma_air: vec![widths.0; n],
            gamma_self: vec![widths.1; n],
            n_air: vec![n_air; n],
            delta_air: vec![delta_air; n],
            ..Default::default()
        })
        .unwrap();
        let mut table = TabulatedPartition::new();
        table.insert(2, 1, &[1e-300, 1e300], &[1.0, 1e10]).unwrap();
        let tier = if accurate { Tier::Accurate } else { Tier::Fast };
        let options = Options::default().with_tier(tier).with_cutoff(cutoff);
        let lbl = LineByLine::new(&lines, table, options).unwrap();
        let mut grid = grid;
        grid.sort_by(f64::total_cmp);
        grid.dedup();
        let conditions = [Condition::new(t, p, vmr)];
        let m = grid.len();
        let (mut out, mut jac) = (vec![0.0; m], vec![0.0; 3 * m]);
        lbl.cross_section(&grid, &conditions, &mut out, None).unwrap();
        lbl.cross_section_state_jacobian(&grid, &conditions, &STATES, &mut out, &mut jac, None)
            .unwrap();
    }
}
