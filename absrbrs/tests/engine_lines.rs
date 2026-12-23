//! Line-parameter derivatives and the adjoint through the public API: the layout of the line
//! block, the validation of the parameters, the forward block against the state Jacobian and
//! against itself, every field against Richardson-extrapolated finite differences, the
//! adjoint against the forward block, and the determinism of both.

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList, LineMixing};
use absrbrs::partition::tips2021;
use absrbrs::{
    Condition, Derivatives, Error, LineByLine, LineJacobianLayout, LineParam, Options, State, TILE,
};

/// Mixing coefficients of `n` lines: those of the lines 0, 3, 6, … are zero (no mixing), and the
/// others change σ by some per cent.
fn mixing(n: usize) -> LineMixing {
    let coefficients = |scale: [f64; 3]| {
        let line = move |i: usize| {
            let size = [0.0, 1.0, -0.6][i % 3] * (1.0 + 0.1 * (i % 7) as f64);
            scale.map(|v| size * v)
        };
        (0..n).flat_map(line).collect()
    };
    let nodes = vec![200.0, 260.0, 320.0];
    LineMixing::new(
        nodes,
        coefficients([0.4, 0.25, 0.3]),
        coefficients([-0.05, 0.03, 0.08]),
    )
    .unwrap()
}

/// Six CO₂ (molecule 2) and H₂O (molecule 1) lines near 1000 cm⁻¹, given unsorted. Sorted by ν₀
/// (the indices of a `LineParam`) they are 999.2, 1000.0, 1000.3, 1001.1, 1003.5 and 1012.0
/// cm⁻¹. n_self is absent for lines 2 and 4, δ_self for lines 1, 3 and 4, and δ′_air for lines
/// 2 and 4 (in sorted order). The lines given second, third, fifth and sixth have mixing.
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
        deltap_air: Some(vec![1e-5, f64::NAN, 2e-5, f64::NAN, 0.0, -1e-5]),
        mixing: Some(mixing(6)),
    }
}

fn lines() -> LineList {
    LineList::from_columns(columns()).unwrap()
}

/// 2 800 points from 990.00317 cm⁻¹ every 0.0093 cm⁻¹: no point lies within 1e-4 cm⁻¹ of a
/// window edge ν₀ ± 5 of `lines()` (see `no_grid_point_is_near_a_window_edge`), so that small
/// steps in ν₀ move no point across an edge.
fn grid() -> Vec<f64> {
    (0..2800)
        .map(|i| 990.00317 + 0.0093 * f64::from(i))
        .collect()
}

const CUTOFF: f64 = 5.0;

fn calculator(options: Options) -> LineByLine {
    LineByLine::new(&lines(), tips2021(), options.with_cutoff(CUTOFF)).unwrap()
}

/// The grid indices of a window: ν₀ − W ≤ ν < ν₀ + W.
fn window(grid: &[f64], nu0: f64) -> std::ops::Range<usize> {
    let a = grid.iter().position(|&nu| nu >= nu0 - CUTOFF);
    let b = grid.iter().position(|&nu| nu >= nu0 + CUTOFF);
    let a = a.unwrap_or(grid.len());
    a..b.unwrap_or(grid.len()).max(a)
}

/// `result` must be an `InvalidInput` error whose message contains `needle`.
fn invalid<T: std::fmt::Debug>(result: absrbrs::Result<T>, needle: &str) {
    match result {
        Err(Error::InvalidInput(message)) => {
            assert!(message.contains(needle), "{message:?} lacks {needle:?}")
        }
        other => panic!("expected InvalidInput containing {needle:?}, got {other:?}"),
    }
}

#[test]
fn no_grid_point_is_near_a_window_edge() {
    let nu = lines().column(LineField::Nu).unwrap().to_vec();
    for g in grid() {
        for n in &nu {
            for edge in [n - CUTOFF, n + CUTOFF] {
                assert!((g - edge).abs() > 1e-4, "{g} is near the edge {edge}");
            }
        }
    }
}

#[test]
fn a_single_line_parameter_covers_its_window() {
    let lbl = calculator(Options::default());
    let grid = grid();
    let nu = lines().column(LineField::Nu).unwrap().to_vec();
    assert_eq!(lbl.list_len(), 6);
    for (k, &nu0) in nu.iter().enumerate() {
        let layout = lbl
            .line_jacobian_layout(&grid, &[LineParam::single(k, LineField::SRef)])
            .unwrap();
        let w = window(&grid, nu0);
        assert_eq!(layout.n_params(), 1);
        assert_eq!(layout.n_grid(), grid.len());
        assert_eq!(layout.segments(0), std::slice::from_ref(&w), "line {k}");
        assert_eq!(layout.nnz(0), w.len());
        assert_eq!(layout.total_nnz(), w.len());
        assert_eq!((layout.value_start(0), layout.value_start(1)), (0, w.len()));
    }
}

#[test]
fn overlapping_windows_merge_and_separate_ones_do_not() {
    let lbl = calculator(Options::default());
    let grid = grid();
    let nu = lines().column(LineField::Nu).unwrap().to_vec();
    // The windows of lines 0–4 (999.2 to 1003.5 cm⁻¹) overlap, and line 5's window (from 1007)
    // overlaps line 4's (to 1008.5): all six merge into one segment. Lines 0 and 5 alone
    // (windows to 1004.2 and from 1007) give two.
    let all = LineParam::scale(LineField::GammaAir, 0..6);
    let apart = LineParam::offset(LineField::Nu, [0, 5]);
    let layout = lbl.line_jacobian_layout(&grid, &[all, apart]).unwrap();
    let union = window(&grid, nu[0]).start..window(&grid, nu[5]).end;
    assert_eq!(layout.segments(0), std::slice::from_ref(&union));
    assert_eq!(
        layout.segments(1),
        [window(&grid, nu[0]), window(&grid, nu[5])]
    );
    let nnz = union.len() + window(&grid, nu[0]).len() + window(&grid, nu[5]).len();
    assert_eq!(layout.total_nnz(), nnz);
    assert_eq!(layout.value_start(1), union.len());
    // `[condition][parameter][value]`.
    assert_eq!(layout.value_range(1, 2), 2 * nnz + union.len()..3 * nnz);
    assert_eq!(layout.values_len(3), Some(3 * nnz));
    assert_eq!(layout.values_len(usize::MAX), None);
}

#[test]
fn culled_lines_and_lines_off_the_grid_have_no_segments() {
    // S_ref ≥ 2e-21 keeps 999.2, 1000.0, 1003.5 and 1012.0 (sorted 0, 1, 4, 5).
    let culled = calculator(Options::default().with_cull_below(Some(2e-21)));
    assert_eq!((culled.len(), culled.list_len()), (4, 6));
    let grid = grid();
    let layout = culled
        .line_jacobian_layout(&grid, &[LineParam::single(2, LineField::Nu)])
        .unwrap();
    assert!(layout.segments(0).is_empty() && layout.total_nnz() == 0);
    // A grid far from every line.
    let far: Vec<f64> = (0..100).map(|i| 2000.0 + f64::from(i)).collect();
    let lbl = calculator(Options::default());
    let layout = lbl
        .line_jacobian_layout(&far, &[LineParam::scale(LineField::SRef, 0..6)])
        .unwrap();
    assert!(layout.segments(0).is_empty());
    assert_eq!(layout.values_len(5), Some(0));
    // No parameters, and an empty grid.
    let layout = lbl.line_jacobian_layout(&grid, &[]).unwrap();
    assert_eq!((layout.n_params(), layout.total_nnz()), (0, 0));
    let layout = lbl
        .line_jacobian_layout(&[], &[LineParam::single(0, LineField::Nu)])
        .unwrap();
    assert_eq!((layout.n_grid(), layout.total_nnz()), (0, 0));
}

#[test]
fn invalid_parameters_and_grids_are_rejected() {
    let lbl = calculator(Options::default());
    let grid = grid();
    let ok = LineParam::single(0, LineField::Nu);
    let cases = [
        (
            LineParam::single(6, LineField::SRef),
            "line parameter 1: line 6 is out of range for a list of 6 lines",
        ),
        (
            LineParam::scale(LineField::SRef, [0, 9]),
            "line 9 is out of range",
        ),
        (
            LineParam::combination(vec![(0, LineField::NAir, f64::NAN)]),
            "the weight NaN of line 0, n_air is not finite",
        ),
        (
            LineParam::combination(vec![(1, LineField::NAir, f64::INFINITY)]),
            "is not finite",
        ),
        (
            LineParam::combination(vec![]),
            "line parameter 1: it has no entries",
        ),
        (LineParam::offset(LineField::Nu, []), "it has no entries"),
        (
            LineParam::offset(LineField::Nu, [3, 1, 3]),
            "line 3, nu is given twice",
        ),
        (
            LineParam::combination(vec![
                (2, LineField::NSelf, 1.0),
                (2, LineField::NAir, 1.0),
                (2, LineField::NSelf, -1.0),
            ]),
            "line 2, n_self is given twice",
        ),
    ];
    for (param, needle) in cases {
        invalid(
            lbl.line_jacobian_layout(&grid, &[ok.clone(), param]),
            needle,
        );
    }
    // One field of a line may be combined with other fields of it, and with the same field of
    // other lines.
    let mixed = LineParam::combination(vec![
        (2, LineField::NSelf, 1.0),
        (2, LineField::NAir, 1.0),
        (3, LineField::NSelf, -1.0),
    ]);
    assert!(lbl.line_jacobian_layout(&grid, &[mixed]).is_ok());
    invalid(
        lbl.line_jacobian_layout(&[1000.0, 999.0], std::slice::from_ref(&ok)),
        "not strictly increasing",
    );
    invalid(lbl.line_jacobian_layout(&[f64::NAN], &[ok]), "not finite");
}

const AIR: Condition = Condition::new(296.0, 101_325.0, 0.0);

/// Three conditions: T ≠ 296 K, so that every field acts (δ′_air and E″ through T − T_ref and
/// 1/T − 1/T_ref), with self broadening, and one at low pressure (a Doppler-dominated core).
const CONDITIONS: [Condition; 3] = [
    Condition::new(250.3, 30_000.0, 0.3),
    Condition::new(296.0, 101_325.0, 0.01),
    Condition::new(220.7, 300.0, 0.5),
];

/// σ, the state block, the line block and its layout.
type Blocks = (Vec<f64>, Vec<f64>, Vec<f64>, LineJacobianLayout);

/// σ, the state block and the line block of `cross_section_jacobian`, and the layout.
fn jacobian(
    lbl: &LineByLine,
    grid: &[f64],
    conditions: &[Condition],
    states: &[State],
    params: &[LineParam],
) -> absrbrs::Result<Blocks> {
    let layout = lbl.line_jacobian_layout(grid, params)?;
    let n = grid.len() * conditions.len();
    let (mut out, mut state_jac) = (vec![f64::NAN; n], vec![f64::NAN; n * states.len()]);
    let mut line_jac = vec![f64::NAN; layout.values_len(conditions.len()).unwrap()];
    lbl.cross_section_jacobian(
        grid,
        conditions,
        Derivatives::new(states, params),
        &mut out,
        &mut state_jac,
        &mut line_jac,
        None,
    )?;
    Ok((out, state_jac, line_jac, layout))
}

/// Parameter `param` at condition `c` as a dense row over the grid (zero off its segments).
fn dense(layout: &LineJacobianLayout, line_jac: &[f64], param: usize, c: usize) -> Vec<f64> {
    let mut row = vec![0.0; layout.n_grid()];
    let mut values = line_jac[layout.value_range(param, c)].iter();
    for segment in layout.segments(param) {
        for v in &mut row[segment.clone()] {
            *v = *values.next().unwrap();
        }
    }
    row
}

fn every_field_of_every_line() -> Vec<LineParam> {
    (0..6)
        .flat_map(|l| LineField::ALL.map(|f| LineParam::single(l, f)))
        .collect()
}

const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];

#[test]
fn values_and_state_rows_equal_the_state_jacobian_bitwise() {
    let grid = grid();
    let params = every_field_of_every_line();
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl = calculator(Options::default().with_tier(tier));
        let n = grid.len() * CONDITIONS.len();
        let subsets: [&[State]; 4] = [
            &[],
            &[State::Pressure],
            &[State::Vmr, State::Temperature],
            &STATES,
        ];
        for states in subsets {
            let (out, state_jac, _, _) =
                jacobian(&lbl, &grid, &CONDITIONS, states, &params).unwrap();
            let (mut o, mut j) = (vec![0.0; n], vec![0.0; n * states.len()]);
            lbl.cross_section_state_jacobian(&grid, &CONDITIONS, states, &mut o, &mut j, None)
                .unwrap();
            assert_eq!(bits(&out), bits(&o), "{tier:?}, {states:?}: values");
            assert_eq!(
                bits(&state_jac),
                bits(&j),
                "{tier:?}, {states:?}: state rows"
            );
        }
        // The line block does not depend on the states requested.
        let (_, _, alone, _) = jacobian(&lbl, &grid, &CONDITIONS, &[], &params).unwrap();
        let (_, _, with, _) = jacobian(&lbl, &grid, &CONDITIONS, &STATES, &params).unwrap();
        assert_eq!(bits(&alone), bits(&with), "{tier:?}: line block");
    }
}

/// A parameter's column does not depend on the other parameters or on the states of the call:
/// alone (one target per line: the line block's direct path, in one loop over the points with
/// no state and one, in blocks with three) and among every field of every line (several
/// targets per line), bitwise, on both tiers.
#[test]
fn a_parameter_alone_equals_its_column_among_others_bitwise() {
    let grid = grid();
    let all = every_field_of_every_line();
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl = calculator(Options::default().with_tier(tier));
        let (_, _, together, layout) = jacobian(&lbl, &grid, &CONDITIONS, &STATES, &all).unwrap();
        for (k, param) in all.iter().enumerate().step_by(5) {
            for states in [&STATES[..0], &STATES[..1], &STATES] {
                let param = std::slice::from_ref(param);
                let (_, _, alone, layout1) =
                    jacobian(&lbl, &grid, &CONDITIONS, states, param).unwrap();
                for c in 0..CONDITIONS.len() {
                    assert_eq!(
                        bits(&dense(&layout1, &alone, 0, c)),
                        bits(&dense(&layout, &together, k, c)),
                        "{tier:?}, {states:?}, parameter {k}, condition {c}"
                    );
                }
            }
        }
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// An offset over several lines is the sum of their single parameters in line order, bitwise
/// (each line's term is the same, and the sum runs in the same order); a scale is the sum of
/// the singles weighted by the fields' values (n_self of the lines without it: their n_air),
/// to rounding. For the list without mixing the rounding is relative to the sizes of the
/// singles at the point. With mixing, a single line's derivative with respect to ν₀ is a sum of
/// more terms, and crosses zero on this grid: there the scale is at least 10⁻³ of the largest
/// value of the row, as in the finite-difference tests.
#[test]
fn offsets_and_scales_are_sums_of_single_parameters() {
    let mut unmixed = columns();
    unmixed.mixing = None;
    offsets_and_scales(&LineList::from_columns(unmixed).unwrap(), 0.0);
    offsets_and_scales(&lines(), 1e-3);
}

fn offsets_and_scales(list: &LineList, floor: f64) {
    let grid = grid();
    let options = Options::default().with_cutoff(CUTOFF);
    let lbl = LineByLine::new(list, tips2021(), options).unwrap();
    for field in [
        LineField::Nu,
        LineField::NSelf,
        LineField::DeltaSelf,
        LineField::GammaAir,
    ] {
        let mut params: Vec<LineParam> = (0..6).map(|l| LineParam::single(l, field)).collect();
        params.push(LineParam::offset(field, 0..6));
        params.push(LineParam::scale(field, 0..6));
        let (_, _, line_jac, layout) = jacobian(&lbl, &grid, &CONDITIONS, &[], &params).unwrap();
        for c in 0..CONDITIONS.len() {
            let singles: Vec<Vec<f64>> = (0..6).map(|l| dense(&layout, &line_jac, l, c)).collect();
            let offset = dense(&layout, &line_jac, 6, c);
            let scale = dense(&layout, &line_jac, 7, c);
            let largest = scale.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for i in 0..grid.len() {
                let sum = singles.iter().fold(0.0, |s, row| s + row[i]);
                assert_eq!(
                    offset[i].to_bits(),
                    sum.to_bits(),
                    "{field:?}, c = {c}, i = {i}"
                );
                let (mut weighted, mut size) = (0.0, 0.0);
                for (l, row) in singles.iter().enumerate() {
                    let w = list.value(field, l);
                    weighted += w * row[i];
                    size += (w * row[i]).abs();
                }
                assert!(
                    (scale[i] - weighted).abs() <= 1e-14 * size.max(floor * largest),
                    "{field:?}, c = {c}, i = {i}: {} vs {weighted}",
                    scale[i]
                );
            }
        }
    }
}

#[test]
fn line_jacobian_arguments_are_checked_and_buffers_kept_on_error() {
    let lbl = calculator(Options::default());
    let grid = [1000.0, 1000.5, 1001.0];
    let params = [LineParam::single(1, LineField::SRef)];
    let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
    assert_eq!(layout.total_nnz(), 3);
    let call = |states: &[State],
                params: &[LineParam],
                lens: (usize, usize, usize),
                conditions: &[Condition]| {
        let (mut out, mut state_jac, mut line_jac) =
            (vec![7.0; lens.0], vec![7.0; lens.1], vec![7.0; lens.2]);
        let result = lbl.cross_section_jacobian(
            &grid,
            conditions,
            Derivatives::new(states, params),
            &mut out,
            &mut state_jac,
            &mut line_jac,
            None,
        );
        let kept = out
            .iter()
            .chain(&state_jac)
            .chain(&line_jac)
            .all(|&v| v == 7.0);
        (result, kept)
    };
    let hot = Condition::new(1e5, 1e5, 0.0);
    let bad = [LineParam::single(6, LineField::Nu)];
    for (states, params, lens, conditions, needle) in [
        (
            &[State::Vmr, State::Vmr][..],
            &params[..],
            (3, 6, 3),
            &[AIR][..],
            "requested twice",
        ),
        (
            &[State::Vmr][..],
            &params[..],
            (3, 2, 3),
            &[AIR][..],
            "state_jac has 2 values, but the shape 1 × 1 × 3 needs 3",
        ),
        (
            &[State::Vmr][..],
            &params[..],
            (3, 3, 4),
            &[AIR][..],
            "line_jac has 4 values, but the shape 1 × 3 needs 3",
        ),
        (
            &[][..],
            &params[..],
            (3, 0, 3),
            &[AIR, AIR][..],
            "line_jac has 3 values, but the shape 2 × 3 needs 6",
        ),
        (
            &[][..],
            &bad[..],
            (3, 0, 0),
            &[AIR][..],
            "line parameter 0: line 6 is out of range",
        ),
        (
            &[][..],
            &params[..],
            (2, 0, 3),
            &[AIR][..],
            "out has 2 values",
        ),
        (
            &[][..],
            &params[..],
            (3, 0, 3),
            &[hot][..],
            "temperature 100000 K",
        ),
    ] {
        let (result, kept) = call(states, params, lens, conditions);
        assert!(kept, "{needle}: a buffer was written");
        match result {
            Err(Error::InvalidInput(m)) => assert!(m.contains(needle), "{m:?} lacks {needle:?}"),
            Err(Error::OutsideTable { .. }) => assert!(needle.starts_with("temperature")),
            other => panic!("{needle}: {other:?}"),
        }
    }
    // Empty grids and condition lists.
    let (out, state_jac, line_jac, _) = jacobian(&lbl, &[], &[AIR], &STATES, &params).unwrap();
    assert!(out.is_empty() && state_jac.is_empty() && line_jac.is_empty());
    let (out, state_jac, line_jac, _) = jacobian(&lbl, &grid, &[], &STATES, &params).unwrap();
    assert!(out.is_empty() && state_jac.is_empty() && line_jac.is_empty());
}

/// A combination of several fields of one line is the sum of the fields' single parameters,
/// weighted, to rounding: each field's ∂q enters the combined ∂q with its weight (amplitude,
/// centre, Doppler width and y alike).
#[test]
fn a_combination_of_fields_is_the_weighted_sum_of_single_parameters() {
    let grid = grid();
    let entries = [
        (LineField::Nu, 0.7),
        (LineField::SRef, 1e20),
        (LineField::ELower, -0.3),
        (LineField::GammaAir, 2.0),
        (LineField::DeltaAir, -1.5),
    ];
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl = calculator(Options::default().with_tier(tier));
        let mut params: Vec<LineParam> = entries
            .iter()
            .map(|&(f, _)| LineParam::single(1, f))
            .collect();
        params.push(LineParam::combination(
            entries.iter().map(|&(f, w)| (1, f, w)).collect(),
        ));
        let (_, _, line_jac, layout) = jacobian(&lbl, &grid, &CONDITIONS, &[], &params).unwrap();
        assert!(layout.nnz(entries.len()) > 0);
        for c in 0..CONDITIONS.len() {
            let singles: Vec<Vec<f64>> = (0..entries.len())
                .map(|j| dense(&layout, &line_jac, j, c))
                .collect();
            let combined = dense(&layout, &line_jac, entries.len(), c);
            for i in 0..grid.len() {
                let (mut weighted, mut size) = (0.0, 0.0);
                for (&(_, w), row) in entries.iter().zip(&singles) {
                    weighted += w * row[i];
                    size += (w * row[i]).abs();
                }
                assert!(
                    (combined[i] - weighted).abs() <= 1e-14 * size,
                    "{tier:?}, c = {c}, i = {i}: {} vs {weighted}",
                    combined[i]
                );
            }
        }
    }
}

/// The step of the central differences in `field`, absolute: ν₀ moves by 2e-6 cm⁻¹ (x by about
/// 0.002 in the Doppler core at 300 Pa, and no grid point crosses a window edge: none lies
/// within 1e-4 cm⁻¹ of one), the shifts by 1e-4 and 1e-6 cm⁻¹ atm⁻¹ (K⁻¹), the exponents by
/// 1e-3, and the others by 1e-3 of their value (of 100 cm⁻¹ for E″ below 100 cm⁻¹). The
/// differences divide by the realised step, (value + h) − (value − h).
fn step(field: LineField, value: f64) -> f64 {
    match field {
        LineField::Nu => 2e-6,
        LineField::NAir | LineField::NSelf => 1e-3,
        LineField::DeltaAir | LineField::DeltaSelf => 1e-4,
        LineField::DeltapAir => 1e-6,
        LineField::ELower => 1e-3 * value.max(100.0),
        _ => 1e-3 * value,
    }
}

/// Every field of every line against Richardson-extrapolated central differences of the values
/// on the Accurate tier, the list perturbed with `LineList::with_column`: perturbing an absent
/// n_self or δ_self makes it present at its default ± h (the partial at the default), and
/// perturbing n_air or δ_air leaves an absent n_self or δ_self following it (the tie rule).
/// The error at each point is measured relative to max(|∂σ/∂θ|, 10⁻³ × the row's largest
/// |∂σ/∂θ|), as for the state directions; a row that is exactly zero (E″ and δ′_air at 296 K)
/// must have exactly zero differences.
#[test]
fn every_field_matches_richardson_finite_differences() {
    let list = lines();
    let options = Options::default().with_tier(Tier::Accurate);
    let lbl = calculator(options);
    let grid = grid();
    let n = grid.len();
    let params = every_field_of_every_line();
    let (_, _, line_jac, layout) = jacobian(&lbl, &grid, &CONDITIONS, &[], &params).unwrap();
    let mut worst = (0.0f64, String::new());
    for (j, (l, field)) in (0..6)
        .flat_map(|l| LineField::ALL.map(|f| (l, f)))
        .enumerate()
    {
        // Line l alone: the other lines do not depend on its fields, and their rounding would
        // swamp its differences where they are stronger.
        let nu0 = list.value(LineField::Nu, l);
        let alone = list.select(None, None, Some((nu0, nu0)));
        assert_eq!(alone.len(), 1);
        let value = list.value(field, l);
        let h = step(field, value);
        let at = |h: f64| {
            let shifted = alone.with_column(field, vec![value + h]).unwrap();
            let lbl = LineByLine::new(&shifted, tips2021(), options.with_cutoff(CUTOFF)).unwrap();
            let mut out = vec![0.0; n * CONDITIONS.len()];
            lbl.cross_section(&grid, &CONDITIONS, &mut out, None)
                .unwrap();
            out
        };
        let central = |h: f64| -> Vec<f64> {
            let (p, m) = (at(h), at(-h));
            // The realised step: fl(value ± h) is not value ± h (for ν₀ ≈ 1000 and h = 2e-6 the
            // step is off by about 2.5e-9 relative), and the difference of the two is exact.
            let two_h = (value + h) - (value - h);
            p.iter().zip(&m).map(|(p, m)| (p - m) / two_h).collect()
        };
        let (d1, d2) = (central(h), central(h / 2.0));
        for (c, condition) in CONDITIONS.iter().enumerate() {
            let row = dense(&layout, &line_jac, j, c);
            let largest = row.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for i in 0..n {
                let fd = (4.0 * d2[c * n + i] - d1[c * n + i]) / 3.0;
                if largest == 0.0 {
                    assert_eq!(
                        fd, 0.0,
                        "line {l}, {field:?}, {condition:?}, ν = {}",
                        grid[i]
                    );
                    continue;
                }
                let err = (row[i] - fd).abs() / row[i].abs().max(1e-3 * largest);
                assert!(
                    err <= 1e-8,
                    "line {l}, {field:?}, {condition:?}, ν = {}: {err:e}",
                    grid[i]
                );
                if err > worst.0 {
                    worst = (
                        err,
                        format!("line {l}, {field:?}, {condition:?}, ν = {}", grid[i]),
                    );
                }
            }
        }
    }
    eprintln!(
        "line fields vs Richardson differences: worst {:e} at {}",
        worst.0, worst.1
    );
}

/// A cotangent that is 1 at one (condition, point) and 0 elsewhere picks that point out of the
/// forward derivatives: the gradient of every field of every line, and of every state
/// direction, equals the forward value there, to rounding (the adjoint sums a·G₀ + b·G₁ +
/// c·G₂ + d·G₃, the forward a·K + (b + c·x)·K_x + d·K_y).
#[test]
fn a_unit_cotangent_picks_one_point_of_the_forward_derivatives() {
    let grid = grid();
    let n = grid.len();
    let params = every_field_of_every_line();
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl = calculator(Options::default().with_tier(tier));
        let (_, state_jac, line_jac, layout) =
            jacobian(&lbl, &grid, &CONDITIONS, &STATES, &params).unwrap();
        for (c, i) in [(0, 1000), (1, 1075), (2, 1007), (2, 2047), (0, 2048)] {
            let mut g = vec![0.0; CONDITIONS.len() * n];
            g[c * n + i] = 1.0;
            let gradient = lbl.cross_section_vjp(&grid, &CONDITIONS, &g, None).unwrap();
            assert_eq!(gradient.n_conditions(), 3);
            for (j, (l, field)) in (0..6)
                .flat_map(|l| LineField::ALL.map(|f| (l, f)))
                .enumerate()
            {
                let row = dense(&layout, &line_jac, j, c);
                let largest = row.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let adjoint = gradient.field(field)[l];
                assert!(
                    (adjoint - row[i]).abs() <= 1e-13 * largest,
                    "{tier:?}, ({c}, {i}), line {l}, {field:?}: {adjoint:e} vs {:e}",
                    row[i]
                );
            }
            for k in 0..3 {
                let row = &state_jac[(k * CONDITIONS.len() + c) * n..][..n];
                let largest = row.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let adjoint = gradient.state()[3 * c + k];
                assert!(
                    (adjoint - row[i]).abs() <= 1e-13 * largest,
                    "{tier:?}, ({c}, {i}), state {k}: {adjoint:e} vs {:e}",
                    row[i]
                );
            }
            // Only condition c has a non-zero cotangent.
            for other in (0..3).filter(|&o| o != c) {
                assert_eq!(gradient.state()[3 * other..3 * other + 3], [0.0; 3]);
            }
        }
    }
}

#[test]
fn the_gradient_covers_every_line_of_the_list_and_every_condition() {
    // S_ref ≥ 2e-21 keeps lines 0, 1, 4 and 5 of the sorted list.
    let lbl = calculator(Options::default().with_cull_below(Some(2e-21)));
    let grid = grid();
    let g = vec![1.0; 2 * grid.len()];
    let gradient = lbl
        .cross_section_vjp(&grid, &CONDITIONS[..2], &g, None)
        .unwrap();
    for field in LineField::ALL {
        let v = gradient.field(field);
        assert_eq!(v.len(), 6);
        assert_eq!((v[2], v[3]), (0.0, 0.0), "{field:?}: culled lines");
    }
    assert!(gradient.field(LineField::SRef)[0] > 0.0);
    assert_eq!(gradient.state().len(), 6);
    let (fields, state) = gradient.clone().into_parts();
    assert_eq!(
        fields[LineField::GammaAir as usize],
        gradient.field(LineField::GammaAir)
    );
    assert_eq!(state, gradient.state());
    // An empty grid, no conditions, a grid beyond every window: zeros of the right shapes.
    for (grid, conditions) in [
        (&[][..], &CONDITIONS[..]),
        (&grid[..], &[][..]),
        (&[2000.0, 2001.0][..], &CONDITIONS[..1]),
    ] {
        let g = vec![1.0; grid.len() * conditions.len()];
        let gradient = lbl.cross_section_vjp(grid, conditions, &g, None).unwrap();
        assert_eq!(gradient.n_conditions(), conditions.len());
        assert_eq!(gradient.n_lines(), 6);
        assert!(gradient.state().iter().all(|&v| v == 0.0));
        for field in LineField::ALL {
            assert_eq!(gradient.field(field), [0.0; 6]);
        }
    }
}

#[test]
fn vjp_arguments_are_checked() {
    let lbl = calculator(Options::default());
    let grid = [1000.0, 1000.5, 1001.0];
    let ok = [0.5; 3];
    type Case<'a> = (&'a [f64], &'a [Condition], &'a [f64], &'a str);
    let cases: [Case; 6] = [
        (
            &grid,
            &[AIR],
            &[0.5; 2],
            "grad has 2 values, but the shape 1 × 3 needs 3",
        ),
        (
            &grid,
            &[AIR],
            &[0.5, f64::NAN, 0.5],
            "grad is not finite: NaN at index 1",
        ),
        (
            &grid,
            &[AIR],
            &[0.5, 0.5, f64::INFINITY],
            "grad is not finite: inf at index 2",
        ),
        (
            &[1000.0, 999.0, 1001.0],
            &[AIR],
            &ok,
            "not strictly increasing",
        ),
        (
            &grid,
            &[Condition::new(250.0, -1.0, 0.0)],
            &ok,
            "pressure -1 Pa",
        ),
        (&grid, &[Condition::new(250.0, 1.0, 2.0)], &ok, "vmr 2"),
    ];
    for (grid, conditions, g, needle) in cases {
        invalid(lbl.cross_section_vjp(grid, conditions, g, None), needle);
    }
    let hot = Condition::new(1e5, 1e5, 0.0);
    assert!(matches!(
        lbl.cross_section_vjp(&grid, &[hot], &ok, None),
        Err(Error::OutsideTable { .. })
    ));
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

/// 80 000 points (about 9.8 tiles) from 985 to 1020 cm⁻¹.
fn long_grid() -> Vec<f64> {
    (0..80_000)
        .map(|i| 985.0 + 35.0 * f64::from(i) / 79_999.0)
        .collect()
}

/// 40 lines (more than two chunks of the adjoint) from 988 to 1017.3 cm⁻¹, every 0.75 cm⁻¹
/// with a small irregular offset, with the optional fields present for some of them.
fn many_lines() -> LineList {
    let each = |f: &dyn Fn(usize) -> f64| (0..40).map(f).collect::<Vec<f64>>();
    let pair = |i: usize| [(2, 1), (2, 2), (1, 1), (1, 2)][i % 4];
    LineList::from_columns(LineColumns {
        molecule: (0..40).map(|i| pair(i).0).collect(),
        isotopologue: (0..40).map(|i| pair(i).1).collect(),
        nu: each(&|i| 988.0 + 0.75 * i as f64 + 0.01 * ((7 * i) % 5) as f64),
        s_ref: each(&|i| 1e-22 * (1 + i % 7) as f64),
        e_lower: each(&|i| 50.0 + ((37 * i) % 900) as f64),
        gamma_air: each(&|i| 0.05 + 0.002 * (i % 9) as f64),
        gamma_self: each(&|i| 0.3 - 0.01 * (i % 11) as f64),
        n_air: each(&|i| 0.6 + 0.01 * (i % 8) as f64),
        delta_air: each(&|i| -0.001 * (i % 5) as f64),
        n_self: Some(each(&|i| if i % 3 == 0 { f64::NAN } else { 0.7 })),
        delta_self: Some(each(&|i| if i % 2 == 0 { f64::NAN } else { -0.004 })),
        deltap_air: Some(each(&|i| {
            if i % 4 == 1 {
                f64::NAN
            } else {
                1e-5 * (i % 3) as f64
            }
        })),
        mixing: Some(mixing(40)),
    })
    .unwrap()
}

/// Every field of the given lines, a scale over those lines and an offset over every other one.
fn params_for(lines: &[usize]) -> Vec<LineParam> {
    let mut params: Vec<LineParam> = lines
        .iter()
        .flat_map(|&l| LineField::ALL.map(|f| LineParam::single(l, f)))
        .collect();
    params.push(LineParam::scale(LineField::GammaAir, lines.iter().copied()));
    params.push(LineParam::offset(
        LineField::Nu,
        lines.iter().copied().step_by(2),
    ));
    params
}

/// Every field of every line of `lines()`, a scale over every line and an offset over three.
fn many_params() -> Vec<LineParam> {
    let mut params = every_field_of_every_line();
    params.push(LineParam::scale(LineField::GammaAir, 0..6));
    params.push(LineParam::offset(LineField::Nu, [0, 2, 5]));
    params
}

/// The forward blocks and the adjoint on `pool`, as bit patterns. The buffers start as NaN, so
/// that a value the call fails to write shows.
fn on_pool(
    lbl: &LineByLine,
    params: &[LineParam],
    grid: &[f64],
    g: &[f64],
    pool: Option<&rayon::ThreadPool>,
) -> [Vec<u64>; 5] {
    let layout = lbl.line_jacobian_layout(grid, params).unwrap();
    let n = grid.len() * CONDITIONS.len();
    let (mut out, mut state_jac) = (vec![f64::NAN; n], vec![f64::NAN; 3 * n]);
    let mut line_jac = vec![f64::NAN; layout.values_len(CONDITIONS.len()).unwrap()];
    lbl.cross_section_jacobian(
        grid,
        &CONDITIONS,
        Derivatives::new(&STATES, params),
        &mut out,
        &mut state_jac,
        &mut line_jac,
        pool,
    )
    .unwrap();
    let gradient = lbl.cross_section_vjp(grid, &CONDITIONS, g, pool).unwrap();
    let (fields, state) = gradient.into_parts();
    let fields: Vec<f64> = fields.concat();
    [
        bits(&out),
        bits(&state_jac),
        bits(&line_jac),
        bits(&fields),
        bits(&state),
    ]
}

/// A cotangent with values of both signs, one per (condition, point).
fn cotangent(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i as f64) * 0.618_033_988_749_895).fract() - 0.4)
        .collect()
}

/// The 6-line fixture and a list of 40 lines (three chunks of the adjoint, windows that overlap
/// up to a dozen at a time), each with the parameters that go with it.
fn lists_and_params() -> Vec<(LineList, Vec<LineParam>)> {
    let some: Vec<usize> = [0, 1, 15, 16, 17, 31, 32, 39].into();
    vec![(lines(), many_params()), (many_lines(), params_for(&some))]
}

#[test]
fn line_blocks_and_the_adjoint_are_bitwise_identical_for_any_thread_count() {
    let grid = long_grid();
    let g = cotangent(grid.len() * CONDITIONS.len());
    for (list, params) in lists_and_params() {
        for tier in [Tier::Fast, Tier::Accurate] {
            let options = Options::default().with_tier(tier).with_cutoff(CUTOFF);
            let lbl = LineByLine::new(&list, tips2021(), options).unwrap();
            let serial = on_pool(&lbl, &params, &grid, &g, None);
            for threads in [1, 2, 8] {
                let parallel = on_pool(&lbl, &params, &grid, &g, Some(&pool(threads)));
                assert_eq!(
                    parallel,
                    serial,
                    "{} lines, {tier:?}, {threads} threads",
                    list.len()
                );
            }
        }
    }
}

/// Fixed tile sizes for the tiling tests: the smallest a call chooses, one that is not a power
/// of two, the tile of phase 1c, and the largest.
const TILES: [usize; 4] = [1024, 1344, 2048, TILE];

/// The tile size changes the work decomposition only: each fixed size, serially and on 8
/// threads, gives the bits of the size the calls choose, for the line block too.
#[test]
fn line_blocks_do_not_depend_on_the_tile_size() {
    let grid = long_grid();
    let g = cotangent(grid.len() * CONDITIONS.len());
    for (list, params) in lists_and_params() {
        for tier in [Tier::Fast, Tier::Accurate] {
            let options = Options::default().with_tier(tier).with_cutoff(CUTOFF);
            let lbl = LineByLine::new(&list, tips2021(), options).unwrap();
            let chosen = on_pool(&lbl, &params, &grid, &g, Some(&pool(8)));
            for tile in TILES {
                let lbl = LineByLine::new(&list, tips2021(), options)
                    .unwrap()
                    .with_tile_size(tile);
                for (threads, pool) in [(0, None), (8, Some(pool(8)))] {
                    let fixed = on_pool(&lbl, &params, &grid, &g, pool.as_ref());
                    assert_eq!(
                        fixed,
                        chosen,
                        "{} lines, {tier:?}, tile {tile}, {threads} threads",
                        list.len()
                    );
                }
            }
        }
    }
}

/// The gradient of a line's fields does not depend on the other lines nor on the chunk of the
/// adjoint it falls in: the list of 40 lines (chunks of 16) gives, for every line, the bits of
/// the list of that line alone. (A mix-up of the chunks' line indices would show here, not in
/// the determinism tests, which compare two runs of the same code.)
#[test]
fn the_gradient_of_a_line_is_that_of_the_line_alone() {
    let list = many_lines();
    let grid: Vec<f64> = (0..1500)
        .map(|i| 985.0 + 35.0 * f64::from(i) / 1499.0)
        .collect();
    let g = cotangent(grid.len() * CONDITIONS.len());
    for tier in [Tier::Fast, Tier::Accurate] {
        let options = Options::default().with_tier(tier).with_cutoff(CUTOFF);
        let lbl = LineByLine::new(&list, tips2021(), options).unwrap();
        let all = lbl.cross_section_vjp(&grid, &CONDITIONS, &g, None).unwrap();
        for l in 0..list.len() {
            let nu0 = list.value(LineField::Nu, l);
            let alone = list.select(None, None, Some((nu0, nu0)));
            assert_eq!(alone.len(), 1);
            let lbl = LineByLine::new(&alone, tips2021(), options).unwrap();
            let one = lbl.cross_section_vjp(&grid, &CONDITIONS, &g, None).unwrap();
            for field in LineField::ALL {
                assert_eq!(
                    one.field(field)[0].to_bits(),
                    all.field(field)[l].to_bits(),
                    "{tier:?}, line {l}, {field:?}"
                );
            }
        }
        assert!(
            LineField::ALL
                .iter()
                .all(|&f| all.field(f).iter().any(|&v| v != 0.0)),
            "{tier:?}: a field has an all-zero gradient"
        );
    }
}

/// The tiles start at different grid points when the grid starts elsewhere. The line block
/// keeps its value at every point bitwise, at every tile size of `TILES`; so does the adjoint for a cotangent that is zero
/// outside the slice, since each line's window is summed in one piece, in grid order (adding
/// the zeros changes no bit). The slices put the edges of two windows (lines 2 and 3) on tile
/// boundaries, start and end inside windows, and hold a window or none.
#[test]
fn line_blocks_and_the_adjoint_do_not_depend_on_where_the_tiles_fall() {
    let grid = long_grid();
    let n = grid.len();
    let params = many_params();
    let nu = |l| lines().value(LineField::Nu, l);
    let (a, b) = (window(&grid, nu(2)), window(&grid, nu(3)));
    let slices = [
        (1, n),
        (777, n),
        (TILE - 1, n - 3),
        (a.start - 2 * TILE, n),
        (b.end - 4 * TILE, n),
        (a.start + 300, b.end - 300),
        (a.start, a.start + TILE / 2),
    ];
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl = calculator(Options::default().with_tier(tier));
        let (_, _, line_jac, full) = jacobian(&lbl, &grid, &CONDITIONS, &[], &params).unwrap();
        assert!(line_jac.iter().all(|v| v.is_finite()), "{tier:?}");
        for (start, end) in slices {
            let slice = &grid[start..end];
            for tile in TILES {
                let tiled = calculator(Options::default().with_tier(tier)).with_tile_size(tile);
                let (_, _, sliced, layout) =
                    jacobian(&tiled, slice, &CONDITIONS, &[], &params).unwrap();
                assert!(layout.total_nnz() > 0, "{tier:?}, {start}..{end}");
                assert!(sliced.iter().all(|v| v.is_finite()), "{tier:?}");
                for c in 0..CONDITIONS.len() {
                    for j in 0..params.len() {
                        let whole = dense(&full, &line_jac, j, c);
                        let part = dense(&layout, &sliced, j, c);
                        assert_eq!(
                            bits(&part),
                            bits(&whole[start..end]),
                            "{tier:?}, tile {tile}, {start}..{end}, c = {c}, j = {j}"
                        );
                    }
                }
            }
            let g_slice = cotangent(slice.len() * CONDITIONS.len());
            let mut g_full = vec![0.0; n * CONDITIONS.len()];
            for c in 0..CONDITIONS.len() {
                g_full[c * n + start..c * n + end]
                    .copy_from_slice(&g_slice[c * slice.len()..(c + 1) * slice.len()]);
            }
            let x = lbl
                .cross_section_vjp(slice, &CONDITIONS, &g_slice, None)
                .unwrap();
            let y = lbl
                .cross_section_vjp(&grid, &CONDITIONS, &g_full, None)
                .unwrap();
            for field in LineField::ALL {
                assert_eq!(
                    bits(x.field(field)),
                    bits(y.field(field)),
                    "{tier:?}, {start}..{end}, {field:?}"
                );
            }
            assert_eq!(
                bits(x.state()),
                bits(y.state()),
                "{tier:?}, {start}..{end}: state"
            );
        }
    }
}

/// More conditions than one batch of the adjoint (130 > `MAX_BATCH` = 64: three batches):
/// each condition's state gradient equals that of a call with that condition alone, and the
/// field gradients equal the sum of those calls' in condition order, bitwise, on both tiers
/// and on 8 threads.
#[test]
fn the_adjoint_over_many_conditions_equals_one_call_per_condition() {
    let grid = grid();
    let n = grid.len();
    let conditions: Vec<Condition> = (0..130)
        .map(|k| {
            let k = f64::from(k);
            Condition::new(
                200.3 + 2.0 * k,
                101_325.0 * (-k / 8.0).exp(),
                0.01 * k / 40.0,
            )
        })
        .collect();
    let g = cotangent(n * conditions.len());
    let pool8 = pool(8);
    for tier in [Tier::Fast, Tier::Accurate] {
        let lbl = calculator(Options::default().with_tier(tier));
        let all = lbl.cross_section_vjp(&grid, &conditions, &g, None).unwrap();
        let threaded = lbl
            .cross_section_vjp(&grid, &conditions, &g, Some(&pool8))
            .unwrap();
        let mut sums = vec![vec![0.0; lbl.list_len()]; LineField::COUNT];
        for (c, condition) in conditions.iter().enumerate() {
            let one = lbl
                .cross_section_vjp(&grid, &[*condition], &g[c * n..(c + 1) * n], None)
                .unwrap();
            assert_eq!(
                bits(one.state()),
                bits(&all.state()[3 * c..3 * c + 3]),
                "{tier:?}, condition {c}"
            );
            for field in LineField::ALL {
                for (s, v) in sums[field as usize].iter_mut().zip(one.field(field)) {
                    *s += v;
                }
            }
        }
        for field in LineField::ALL {
            let sum = &sums[field as usize];
            assert!(sum.iter().any(|&v| v != 0.0), "{tier:?}, {field:?} is zero");
            assert_eq!(bits(all.field(field)), bits(sum), "{tier:?}, {field:?}");
            assert_eq!(
                bits(threaded.field(field)),
                bits(sum),
                "{tier:?}, {field:?}, 8 threads"
            );
        }
        assert_eq!(bits(threaded.state()), bits(all.state()), "{tier:?}");
    }
}

/// σ is linear in S_ref, so scaling every S_ref by 2⁻⁷ (exact) scales every row of the line
/// block and of σ by 2⁻⁷ and leaves the rows of ∂/∂S_ref unchanged, bitwise; and the adjoint is
/// linear in the cotangent: for 8 g every gradient is 8 times that for g, bitwise.
#[test]
fn the_line_block_and_the_adjoint_are_linear() {
    let list = lines();
    let grid = grid();
    let n = grid.len() * CONDITIONS.len();
    // Parameters whose rows keep their value when S_ref scales: ∂/∂S_ref, alone or as an offset.
    let mut entries: Vec<(LineParam, bool)> = every_field_of_every_line()
        .into_iter()
        .enumerate()
        .map(|(j, p)| (p, LineField::ALL[j % LineField::COUNT] == LineField::SRef))
        .collect();
    entries.extend([
        (LineParam::scale(LineField::GammaAir, 0..6), false),
        (LineParam::offset(LineField::Nu, [0, 2, 5]), false),
        (LineParam::scale(LineField::SRef, 0..6), false),
        (LineParam::offset(LineField::SRef, 0..6), true),
    ]);
    let params: Vec<LineParam> = entries.iter().map(|(p, _)| p.clone()).collect();
    let s_ref: Vec<f64> = list
        .column(LineField::SRef)
        .unwrap()
        .iter()
        .map(|v| v / 128.0)
        .collect();
    let scaled = list.with_column(LineField::SRef, s_ref).unwrap();
    let g = cotangent(n);
    let g8: Vec<f64> = g.iter().map(|v| 8.0 * v).collect();
    for tier in [Tier::Fast, Tier::Accurate] {
        let options = Options::default().with_tier(tier).with_cutoff(CUTOFF);
        let lbl = LineByLine::new(&list, tips2021(), options).unwrap();
        let small = LineByLine::new(&scaled, tips2021(), options).unwrap();
        let (out, _, base, layout) = jacobian(&lbl, &grid, &CONDITIONS, &STATES, &params).unwrap();
        let (out_small, _, scaled_jac, _) =
            jacobian(&small, &grid, &CONDITIONS, &STATES, &params).unwrap();
        assert!(base.iter().any(|&v| v != 0.0));
        for (o, s) in out.iter().zip(&out_small) {
            assert_eq!((o / 128.0).to_bits(), s.to_bits(), "{tier:?}: σ");
        }
        for (j, &(_, same)) in entries.iter().enumerate() {
            for c in 0..CONDITIONS.len() {
                let range = layout.value_range(j, c);
                for (b, s) in base[range.clone()].iter().zip(&scaled_jac[range]) {
                    let expected = if same { *b } else { b / 128.0 };
                    assert_eq!(
                        expected.to_bits(),
                        s.to_bits(),
                        "{tier:?}, j = {j}, c = {c}"
                    );
                }
            }
        }
        let one = lbl.cross_section_vjp(&grid, &CONDITIONS, &g, None).unwrap();
        let eight = lbl
            .cross_section_vjp(&grid, &CONDITIONS, &g8, None)
            .unwrap();
        for field in LineField::ALL {
            let times: Vec<f64> = one.field(field).iter().map(|v| 8.0 * v).collect();
            assert_eq!(
                bits(eight.field(field)),
                bits(&times),
                "{tier:?}, {field:?}"
            );
        }
        let times: Vec<f64> = one.state().iter().map(|v| 8.0 * v).collect();
        assert_eq!(bits(eight.state()), bits(&times), "{tier:?}: state");
    }
}
