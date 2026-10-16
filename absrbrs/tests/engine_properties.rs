//! Invariants of the engine under random inputs (spec §8.3): σ is linear in S_ref, and no
//! finite input panics, with or without line parameters, nor in the adjoint.

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList};
use absrbrs::partition::{TabulatedPartition, tips2021};
use absrbrs::{Condition, Derivatives, LineByLine, LineParam, Options, State};
use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};
use std::sync::OnceLock;

/// A positive double with a magnitude spread over the decades 10^lo to 10^hi.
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

/// A magnitude 10^lo to 10^hi with either sign.
fn signed_magnitude(lo: f64, hi: f64) -> impl Strategy<Value = f64> {
    (magnitude(lo, hi), any::<bool>()).prop_map(|(m, neg)| if neg { -m } else { m })
}

/// Finite specials that sit on the edges of the valid ranges.
fn special() -> impl Strategy<Value = f64> {
    prop_oneof![
        Just(0.0),
        Just(-0.0),
        Just(1.0),
        Just(f64::MIN_POSITIVE),
        Just(f64::MAX),
        Just(-f64::MAX),
    ]
}

/// Mostly `physical`, sometimes a huge finite value, sometimes a special.
fn mixed(physical: impl Strategy<Value = f64> + 'static) -> impl Strategy<Value = f64> {
    prop_oneof![
        10 => physical,
        1 => signed_magnitude(-300.0, 300.0),
        1 => special(),
    ]
}

fn pool2() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
    })
}

const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];

/// A random call: any finite inputs, buffer lengths that may be off, any state list.
#[derive(Debug)]
struct Case {
    lines: LineList,
    grid: Vec<f64>,
    conditions: Vec<(f64, f64, f64)>,
    cutoff: f64,
    /// The intensity cull, `None` for no culling.
    cull_below: Option<f64>,
    accurate: bool,
    pooled: bool,
    /// `None`: the values call. `Some`: indices into `STATES`, possibly repeated or empty.
    states: Option<Vec<usize>>,
    out_delta: i64,
    jac_delta: i64,
}

fn case() -> impl Strategy<Value = Case> {
    let grid = (
        prop_oneof![
            5 => prop::collection::vec(880.0..1120.0f64, 0..40),
            3 => prop::collection::vec(mixed(880.0..1120.0f64), 0..40),
        ],
        prop_oneof![4 => Just(true), 1 => Just(false)],
    )
        .prop_map(|(mut g, sorted)| {
            if sorted {
                g.sort_by(f64::total_cmp);
                g.dedup();
            }
            g
        });
    let conditions = prop_oneof![
        5 => prop::collection::vec((100.0..1000.0f64, 0.0..2e5f64, 0.0..=1.0f64), 1..4),
        3 => prop::collection::vec(
            (
                mixed(100.0..1000.0f64),
                mixed(0.0..2e5f64),
                mixed(0.0..=1.0f64),
            ),
            0..4,
        ),
    ];
    let delta = prop_oneof![9 => Just(0i64), 1 => -2i64..=2];
    (
        lines(),
        grid,
        conditions,
        prop_oneof![6 => 1.0..60.0f64, 2 => magnitude(-300.0, 300.0), 1 => special()],
        prop::option::of(magnitude(-30.0, -18.0)),
        any::<bool>(),
        any::<bool>(),
        prop::option::of(prop::collection::vec(0usize..3, 0..5)),
        delta.clone(),
        delta,
    )
        .prop_map(
            |(
                lines,
                grid,
                conditions,
                cutoff,
                cull_below,
                accurate,
                pooled,
                states,
                out_delta,
                jac_delta,
            )| {
                Case {
                    lines,
                    grid,
                    conditions,
                    cutoff,
                    cull_below,
                    accurate,
                    pooled,
                    states,
                    out_delta,
                    jac_delta,
                }
            },
        )
}

/// Runs one call. Returns whether it gave `Ok` with a non-zero output. Wrong buffer lengths and
/// repeated states must be errors.
fn exercise(case: &Case) -> Result<bool, TestCaseError> {
    let tier = if case.accurate {
        Tier::Accurate
    } else {
        Tier::Fast
    };
    let options = Options::default()
        .with_tier(tier)
        .with_cutoff(case.cutoff)
        .with_cull_below(case.cull_below);
    let Ok(lbl) = LineByLine::new(&case.lines, tips2021(), options) else {
        return Ok(false);
    };
    let conditions: Vec<Condition> = case
        .conditions
        .iter()
        .map(|&(t, p, x)| Condition::new(t, p, x))
        .collect();
    let pool = case.pooled.then(pool2);
    let n = case.grid.len() * conditions.len();
    let sized = |len: usize, delta: i64| {
        let len = i64::try_from(len).unwrap() + delta;
        usize::try_from(len.max(0)).unwrap()
    };
    let out_len = sized(n, case.out_delta);
    let mut out = vec![0.0; out_len];
    let (result, wrong, nonzero) = match &case.states {
        None => {
            let r = lbl.cross_section(&case.grid, &conditions, &mut out, pool);
            let wrong = out_len != n;
            (r, wrong, out.iter().any(|&v| v != 0.0))
        }
        Some(indices) => {
            let states: Vec<State> = indices.iter().map(|&i| STATES[i]).collect();
            let jac_len = sized(n * states.len(), case.jac_delta);
            let mut jac = vec![0.0; jac_len];
            let r = lbl.cross_section_state_jacobian(
                &case.grid,
                &conditions,
                &states,
                &mut out,
                &mut jac,
                pool,
            );
            let mut distinct = indices.clone();
            distinct.sort_unstable();
            distinct.dedup();
            let wrong =
                out_len != n || jac_len != n * states.len() || distinct.len() != indices.len();
            (r, wrong, jac.iter().chain(&out).any(|&v| v != 0.0))
        }
    };
    if wrong {
        prop_assert!(
            result.is_err(),
            "wrong lengths or repeated states gave Ok: {:?}",
            case
        );
    }
    Ok(result.is_ok() && nonzero)
}

/// Rounding bound for the linearity test. Scaling S_ref by s rounds it once and the product
/// `b * s` rounds once more; each of the at most `lines` positive terms at a point is computed
/// with a handful of roundings that differ between the two runs (at most 2 ε of relative
/// difference per term, counting both runs), and the two sums of `lines` positive terms differ
/// by at most 2 (lines - 1) ε/2 in addition. Every term is positive, so the sum is within
/// `(2 lines + 4) ε` of `b * s` relative to `b * s` itself.
fn linearity_bound(lines: usize) -> f64 {
    (2 * lines + 4) as f64 * f64::EPSILON
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// σ(s·S_ref) = s·σ(S_ref): exactly for a power of two (σ and its Jacobian rows), to the
    /// derived rounding bound otherwise (every term is positive, so the bound is relative at
    /// each point).
    #[test]
    fn values_are_linear_in_s_ref(
        lines in lines(),
        grid in grid(),
        conditions in prop::collection::vec(condition(), 1..4),
        scale in 1e-3..1e3f64,
        power in -20i32..20,
        accurate in any::<bool>(),
    ) {
        let tier = if accurate { Tier::Accurate } else { Tier::Fast };
        let options = Options::default().with_tier(tier);
        let lbl = LineByLine::new(&lines, tips2021(), options).unwrap();
        let n = grid.len() * conditions.len();
        let (mut base, mut base_jac) = (vec![0.0; n], vec![0.0; 3 * n]);
        lbl.cross_section(&grid, &conditions, &mut base, None).unwrap();
        let mut scratch = vec![0.0; n];
        lbl.cross_section_state_jacobian(
            &grid, &conditions, &STATES, &mut scratch, &mut base_jac, None,
        ).unwrap();
        let s_ref = lines.column(LineField::SRef).unwrap();
        for (s, exact) in [(scale, false), (2f64.powi(power), true)] {
            let scaled = lines.with_column(LineField::SRef, s_ref.iter().map(|v| v * s).collect())
                .unwrap();
            let lbl = LineByLine::new(&scaled, tips2021(), options).unwrap();
            let mut out = vec![0.0; n];
            lbl.cross_section(&grid, &conditions, &mut out, None).unwrap();
            let bound = linearity_bound(lines.len());
            for (o, b) in out.iter().zip(&base) {
                if exact {
                    prop_assert_eq!(*o, b * s);
                } else {
                    prop_assert!((o - b * s).abs() <= bound * b * s, "{} vs {}", o, b * s);
                }
            }
            if exact {
                let mut jac = vec![0.0; 3 * n];
                lbl.cross_section_state_jacobian(
                    &grid, &conditions, &STATES, &mut scratch, &mut jac, None,
                ).unwrap();
                for (o, b) in jac.iter().zip(&base_jac) {
                    prop_assert_eq!(*o, b * s);
                }
            }
        }
    }
}

/// Arbitrary finite inputs, valid or not, with wrong buffer lengths, repeated states, both
/// tiers and both pool kinds, give results or errors, never a panic. Over the run a
/// meaningful fraction of the cases must reach the kernel (`Ok` with a non-zero output).
#[test]
fn finite_inputs_never_panic() {
    let cases = 512;
    let mut runner = TestRunner::new(Config::with_cases(cases));
    let reached = std::cell::Cell::new(0u32);
    runner
        .run(&case(), |c| {
            if exercise(&c)? {
                reached.set(reached.get() + 1);
            }
            Ok(())
        })
        .unwrap();
    let fraction = f64::from(reached.get()) / f64::from(cases);
    println!(
        "cases reaching the kernel with non-zero output: {:.3}",
        fraction
    );
    assert!(
        fraction >= 0.2,
        "only {fraction} of the cases reach the kernel"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// Valid but extreme inputs (lines anywhere from 10⁻³⁰⁰ to 10³⁰⁰ cm⁻¹, grids on both sides
    /// of zero, two conditions with any temperature and pressure (including p = 0), any
    /// cutoff, with a partition table that covers every temperature) never panic: the results
    /// may overflow to ∞ or NaN, but the call returns. Also with every field of every line
    /// as a parameter, and in the adjoint.
    #[test]
    fn extreme_valid_inputs_never_panic(
        nu in prop::collection::vec(magnitude(-300.0, 300.0), 1..6),
        s_ref in magnitude(-300.0, 300.0),
        widths in (magnitude(-300.0, 300.0), magnitude(-300.0, 300.0)),
        n_air in -5.0..5.0f64,
        delta_air in -1e10..1e10f64,
        grid in prop::collection::vec(signed_magnitude(-300.0, 300.0), 1..30),
        conditions in prop::collection::vec(
            (
                magnitude(-300.0, 300.0),
                prop_oneof![Just(0.0), magnitude(-300.0, 300.0)],
                prop_oneof![Just(0.0), Just(1.0), 0.0..=1.0f64],
            ),
            2..=2,
        ),
        cutoff in magnitude(-300.0, 300.0),
        cull_below in prop::option::of(magnitude(-300.0, 300.0)),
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
        let options = Options::default()
            .with_tier(tier)
            .with_cutoff(cutoff)
            .with_cull_below(cull_below);
        let lbl = LineByLine::new(&lines, table, options).unwrap();
        let mut grid = grid;
        grid.sort_by(f64::total_cmp);
        grid.dedup();
        let conditions: Vec<Condition> =
            conditions.into_iter().map(|(t, p, x)| Condition::new(t, p, x)).collect();
        let m = grid.len() * conditions.len();
        let (mut out, mut jac) = (vec![0.0; m], vec![0.0; 3 * m]);
        lbl.cross_section(&grid, &conditions, &mut out, None).unwrap();
        lbl.cross_section_state_jacobian(&grid, &conditions, &STATES, &mut out, &mut jac, None)
            .unwrap();
        let params: Vec<LineParam> = (0..n)
            .flat_map(|l| LineField::ALL.map(|f| LineParam::single(l, f)))
            .collect();
        let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
        let mut line_jac = vec![0.0; layout.values_len(conditions.len()).unwrap()];
        let derivatives = Derivatives::new(&STATES, &params);
        lbl.cross_section_jacobian(
            &grid, &conditions, derivatives, &mut out, &mut jac, &mut line_jac, None,
        )
        .unwrap();
        lbl.cross_section_vjp(&grid, &conditions, &vec![1.0; m], None).unwrap();
    }
}

/// A random line parameter: any of the four kinds, with line indices that are mostly small
/// (the lists have up to 12 lines) but may be out of range, sometimes no entry, and weights
/// that may be huge, zero or not finite.
fn line_param() -> impl Strategy<Value = LineParam> {
    let line = prop_oneof![9 => 0usize..3, 1 => 0usize..14];
    let field = (0..LineField::COUNT).prop_map(|k| LineField::ALL[k]);
    let lines = prop_oneof![
        9 => prop::collection::btree_set(line.clone(), 1..4)
            .prop_map(|s| s.into_iter().collect::<Vec<_>>()),
        1 => Just(vec![]),
    ];
    let weight = prop_oneof![
        8 => -10.0..10.0f64,
        1 => mixed(-10.0..10.0f64),
        1 => prop_oneof![
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
        ],
    ];
    let entries = prop::collection::btree_map((line.clone(), 0..LineField::COUNT), weight, 0..4)
        .prop_map(|m| {
            m.into_iter()
                .map(|((l, f), w)| (l, LineField::ALL[f], w))
                .collect()
        });
    prop_oneof![
        (line, field.clone()).prop_map(|(l, f)| LineParam::single(l, f)),
        (field.clone(), lines.clone()).prop_map(|(f, lines)| LineParam::scale(f, lines)),
        (field, lines).prop_map(|(f, lines)| LineParam::offset(f, lines)),
        entries.prop_map(LineParam::combination),
    ]
}

/// A random call of `cross_section_vjp` beside the forward call: the length of the cotangent
/// is off by `grad_delta`, and one entry may be replaced by `inject`.
struct Adjoint<'a> {
    cotangent: &'a [f64],
    grad_delta: i64,
    inject: Option<(usize, f64)>,
}

/// What `exercise_lines` saw: whether the forward call gave `Ok` with a non-zero line block,
/// and whether the adjoint gave `Ok` with a non-zero gradient.
struct Reached {
    forward: bool,
    adjoint: bool,
}

/// Runs a random call of `cross_section_jacobian` with line parameters, then of
/// `cross_section_vjp`. Wrong lengths, repeated states and invalid parameters must be errors
/// in the forward call; a wrong length of the cotangent, an invalid grid or conditions and a
/// cotangent that is not finite must be errors in the adjoint, and any other call must give
/// `Ok`.
fn exercise_lines(
    case: &Case,
    params: &[LineParam],
    line_delta: i64,
    adjoint: &Adjoint,
) -> Result<Reached, TestCaseError> {
    let nothing = Reached {
        forward: false,
        adjoint: false,
    };
    let tier = if case.accurate {
        Tier::Accurate
    } else {
        Tier::Fast
    };
    let options = Options::default()
        .with_tier(tier)
        .with_cutoff(case.cutoff)
        .with_cull_below(case.cull_below);
    let Ok(lbl) = LineByLine::new(&case.lines, tips2021(), options) else {
        return Ok(nothing);
    };
    let conditions: Vec<Condition> = case
        .conditions
        .iter()
        .map(|&(t, p, x)| Condition::new(t, p, x))
        .collect();
    let pool = case.pooled.then(pool2);
    let states: Vec<State> = case.states.iter().flatten().map(|&i| STATES[i]).collect();
    let n = case.grid.len() * conditions.len();
    let layout = lbl.line_jacobian_layout(&case.grid, params);
    let line_len = layout
        .as_ref()
        .ok()
        .and_then(|l| l.values_len(conditions.len()))
        .unwrap_or(0);
    let sized = |len: usize, delta: i64| {
        usize::try_from((i64::try_from(len).unwrap() + delta).max(0)).unwrap()
    };
    let (mut out, mut state_jac, mut line_jac) = (
        vec![0.0; sized(n, case.out_delta)],
        vec![0.0; sized(n * states.len(), case.jac_delta)],
        vec![0.0; sized(line_len, line_delta)],
    );
    let result = lbl.cross_section_jacobian(
        &case.grid,
        &conditions,
        Derivatives::new(&states, params),
        &mut out,
        &mut state_jac,
        &mut line_jac,
        pool,
    );
    let mut distinct = states.clone();
    distinct.sort_by_key(|s| *s as usize);
    distinct.dedup();
    let wrong = layout.is_err()
        || out.len() != n
        || state_jac.len() != n * states.len()
        || line_jac.len() != line_len
        || distinct.len() != states.len();
    if wrong {
        prop_assert!(result.is_err(), "gave Ok: {:?}, {:?}", case, params);
    }
    // The grid and the conditions are valid exactly when the values call accepts them.
    let valid = lbl
        .cross_section(&case.grid, &conditions, &mut vec![0.0; n], None)
        .is_ok();
    let mut g = adjoint.cotangent.to_vec();
    g.resize(sized(n, adjoint.grad_delta), 0.5);
    if let Some((i, v)) = adjoint.inject {
        if !g.is_empty() {
            let i = i % g.len();
            g[i] = v;
        }
    }
    let gradient = lbl.cross_section_vjp(&case.grid, &conditions, &g, pool);
    let accepted = valid && g.len() == n && g.iter().all(|v| v.is_finite());
    prop_assert_eq!(
        gradient.is_ok(),
        accepted,
        "valid {}, length {} for {}: {:?}, {:?}",
        valid,
        g.len(),
        n,
        case,
        gradient.as_ref().err()
    );
    let adjoint_reached = gradient.is_ok_and(|gradient| {
        let (fields, state) = gradient.into_parts();
        fields.iter().flatten().chain(&state).any(|&v| v != 0.0)
    });
    Ok(Reached {
        forward: result.is_ok() && line_jac.iter().any(|&v| v != 0.0),
        adjoint: adjoint_reached,
    })
}

/// Arbitrary finite inputs with random line parameters (valid or not), buffer lengths that may
/// be off and arbitrary cotangents give results or errors, never a panic, in the forward call
/// and in the adjoint. Over the run a meaningful fraction of the cases must reach the kernel
/// with line parameters (`Ok` with a non-zero line block).
#[test]
fn line_derivatives_and_the_adjoint_never_panic() {
    let cases = 512;
    let mut runner = TestRunner::new(Config::with_cases(cases));
    let (forward, adjoint) = (std::cell::Cell::new(0u32), std::cell::Cell::new(0u32));
    let cotangent = prop_oneof![
        9 => prop::collection::vec(-1.0..1.0f64, 0..200),
        1 => prop::collection::vec(mixed(-1.0..1.0f64), 0..200),
    ];
    let inject = prop_oneof![
        8 => Just(None),
        1 => (any::<usize>(), prop_oneof![
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
        ])
        .prop_map(Some),
    ];
    let strategy = (
        case(),
        prop::collection::vec(line_param(), 1..4),
        prop_oneof![9 => Just(0i64), 1 => -2i64..=2],
        cotangent,
        prop_oneof![9 => Just(0i64), 1 => -2i64..=2],
        inject,
    );
    runner
        .run(
            &strategy,
            |(c, params, line_delta, cotangent, grad_delta, inject)| {
                let adjoint_call = Adjoint {
                    cotangent: &cotangent,
                    grad_delta,
                    inject,
                };
                let reached = exercise_lines(&c, &params, line_delta, &adjoint_call)?;
                forward.set(forward.get() + u32::from(reached.forward));
                adjoint.set(adjoint.get() + u32::from(reached.adjoint));
                Ok(())
            },
        )
        .unwrap();
    let fractions = [forward.get(), adjoint.get()].map(|k| f64::from(k) / f64::from(cases));
    println!(
        "cases reaching the kernel with line parameters: {:.3}; with a non-zero adjoint: {:.3}",
        fractions[0], fractions[1]
    );
    // 0.10 to 0.14 (forward) and 0.29 to 0.31 (adjoint) over five runs (the seed is random):
    // the bounds are 5 or more standard deviations below.
    assert!(
        fractions[0] >= 0.05,
        "only {} of the cases reach the kernel",
        fractions[0]
    );
    assert!(
        fractions[1] >= 0.15,
        "only {} of the cases reach the adjoint kernel",
        fractions[1]
    );
}
