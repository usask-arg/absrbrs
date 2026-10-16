//! The core never touches rayon's global pool: a caller can still install its own after
//! calls (the values, the Jacobian with a line parameter and the adjoint) with `None` or with
//! an explicit pool. (Its own file: the global pool is per process.)

use absrbrs::lines::{LineColumns, LineField, LineList};
use absrbrs::partition::tips2021;
use absrbrs::{Condition, Derivatives, LineByLine, LineParam, Options, State};

#[test]
fn the_global_pool_can_still_be_built_after_calls() {
    let lines = LineList::from_columns(LineColumns {
        molecule: vec![2],
        isotopologue: vec![1],
        nu: vec![1000.0],
        s_ref: vec![1e-21],
        e_lower: vec![100.0],
        gamma_air: vec![0.07],
        gamma_self: vec![0.09],
        n_air: vec![0.75],
        delta_air: vec![-0.002],
        ..Default::default()
    })
    .unwrap();
    let lbl = LineByLine::new(&lines, tips2021(), Options::default()).unwrap();
    let grid: Vec<f64> = (0..5000).map(|i| 990.0 + 0.004 * f64::from(i)).collect();
    let conditions = [Condition::new(296.0, 101_325.0, 0.0)];
    let mut out = vec![0.0; grid.len()];
    lbl.cross_section(&grid, &conditions, &mut out, None)
        .unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let mut out2 = vec![0.0; grid.len()];
    lbl.cross_section(&grid, &conditions, &mut out2, Some(&pool))
        .unwrap();
    assert_eq!(out, out2);

    // The Jacobian with a state direction and a line parameter, serially and on the pool.
    let states = [State::Temperature];
    let params = [LineParam::single(0, LineField::GammaAir)];
    let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
    let n_line = layout.values_len(conditions.len()).unwrap();
    let jacobian = |pool: Option<&rayon::ThreadPool>| {
        let mut out = vec![0.0; grid.len()];
        let mut state_jac = vec![0.0; grid.len()];
        let mut line_jac = vec![0.0; n_line];
        lbl.cross_section_jacobian(
            &grid,
            &conditions,
            Derivatives::new(&states, &params),
            &mut out,
            &mut state_jac,
            &mut line_jac,
            pool,
        )
        .unwrap();
        (out, state_jac, line_jac)
    };
    assert_eq!(jacobian(None), jacobian(Some(&pool)));

    // The adjoint, serially and on the pool.
    let grad: Vec<f64> = (0..5000).map(|i| (0.01 * f64::from(i)).sin()).collect();
    let vjp = |pool: Option<&rayon::ThreadPool>| {
        let g = lbl
            .cross_section_vjp(&grid, &conditions, &grad, pool)
            .unwrap();
        let fields: Vec<Vec<f64>> = LineField::ALL
            .iter()
            .map(|&f| g.field(f).to_vec())
            .collect();
        (fields, g.state().to_vec())
    };
    assert_eq!(vjp(None), vjp(Some(&pool)));

    rayon::ThreadPoolBuilder::new().build_global().unwrap();
}
