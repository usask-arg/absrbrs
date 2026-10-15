//! The core never touches rayon's global pool: a caller can still install its own after a
//! call with `None` or with an explicit pool. (Its own file: the global pool is per process.)

use absrbrs::lines::{LineColumns, LineList};
use absrbrs::partition::tips2021;
use absrbrs::{Condition, LineByLine, Options};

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
    rayon::ThreadPoolBuilder::new().build_global().unwrap();
}
