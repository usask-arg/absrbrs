//! Line-parameter derivatives through the public API: the layout of the line block and the
//! validation of the parameters.

use absrbrs::lines::{LineColumns, LineField, LineList};
use absrbrs::partition::tips2021;
use absrbrs::{Error, LineByLine, LineParam, Options};

/// Six CO₂ (molecule 2) and H₂O (molecule 1) lines near 1000 cm⁻¹, given unsorted. Sorted by ν₀
/// (the indices of a `LineParam`) they are 999.2, 1000.0, 1000.3, 1001.1, 1003.5 and 1012.0
/// cm⁻¹. n_self is absent for lines 2 and 4, δ_self for lines 1, 3 and 4, and δ′_air for lines
/// 2 and 4 (in sorted order).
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
