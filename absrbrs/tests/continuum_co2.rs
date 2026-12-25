//! The CO₂ continuum through the public API, on made-up coefficients: σ against the formula written
//! out, σ and its derivatives against the water-vapour continuum, whose self part has the same
//! form (`continuum.rs` checks that one against finite differences), the paths and threads, and
//! the errors.

use absrbrs::continuum::{
    CarbonDioxideCoefficients, CarbonDioxideContinuum, WaterCoefficients, WaterContinuum,
};
use absrbrs::{Condition, Error, State};

const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];
const NODES: usize = 41;

/// Made-up coefficients at −4, −2, …, 76 cm⁻¹, with a band, and exponents of both signs.
fn coefficients() -> CarbonDioxideCoefficients {
    let each = |f: &dyn Fn(f64) -> f64| (0..NODES).map(|i| f(i as f64)).collect();
    CarbonDioxideCoefficients {
        wavenumber: each(&|i| 2.0 * i - 4.0),
        coefficient: each(&|i| 2e-26 / (1.0 + (0.3 * (i - 22.0)).powi(2)) * (1.1 + i.sin())),
        exponent: each(&|i| {
            if (15.0..25.0).contains(&i) {
                -0.09 * (i - 14.0)
            } else {
                0.0
            }
        }),
        reference_temperature: 296.0,
        reference_pressure: 101_300.0,
    }
}

fn continuum() -> CarbonDioxideContinuum {
    CarbonDioxideContinuum::new(coefficients()).unwrap()
}

/// Off the nodes and on them, before the first and beyond the last, in more than one tile.
fn grid() -> Vec<f64> {
    (0..18_001).map(|i| -10.0 + 0.005 * f64::from(i)).collect()
}

const CONDITIONS: [Condition; 4] = [
    Condition::new(296.0, 101_325.0, 4e-4),
    Condition::new(210.0, 2e4, 1.0),
    Condition::new(330.0, 3e5, 0.0),
    Condition::new(280.0, 0.0, 0.1),
];

/// At the nodes σ = 10⁻⁴ R C tⁿ t p/p_ref, with the exponentials of R written out; outside them it
/// is zero.
#[test]
fn values_follow_the_formula_at_the_nodes() {
    let c = coefficients();
    let mut out = vec![f64::NAN; NODES * CONDITIONS.len()];
    continuum()
        .cross_section(&c.wavenumber, &CONDITIONS, &mut out, None)
        .unwrap();
    for (row, k) in out.chunks(NODES).zip(&CONDITIONS) {
        for (i, &nu) in c.wavenumber.iter().enumerate() {
            let q = (-1.438_776_877_503_933_8 * nu / k.temperature).exp();
            let t = 296.0 / k.temperature;
            let coefficient = c.coefficient[i] * (c.exponent[i] * t.ln()).exp();
            let expected =
                1e-4 * nu * (1.0 - q) / (1.0 + q) * coefficient * t * k.pressure / 101_300.0;
            assert!((row[i] - expected).abs() <= 1e-14 * expected, "ν = {nu}");
        }
    }
    let mut out = [f64::NAN; 3];
    continuum()
        .cross_section(&[-4.1, 76.1, 1e4], &CONDITIONS[..1], &mut out, None)
        .unwrap();
    assert_eq!(out, [0.0; 3]);
}

/// Between the nodes too, σ and its derivatives with respect to T and p are those of a water-vapour
/// continuum with these self coefficients in pure H₂O; that with respect to the VMR is zero, and
/// σ does not depend on it.
#[test]
fn it_is_the_self_part_of_the_water_continuum() {
    let c = coefficients();
    let water = WaterContinuum::new(WaterCoefficients {
        wavenumber: c.wavenumber,
        self_coefficient: c.coefficient,
        self_exponent: c.exponent,
        foreign_coefficient: vec![0.0; NODES],
        reference_temperature: c.reference_temperature,
        reference_pressure: c.reference_pressure,
    })
    .unwrap();
    let pure = CONDITIONS.map(|k| Condition::new(k.temperature, k.pressure, 1.0));
    let grid = grid();
    let n = grid.len() * CONDITIONS.len();
    let zeros = || (vec![f64::NAN; n], vec![f64::NAN; 3 * n]);
    let ((mut out, mut jac), (mut expected, mut slopes)) = (zeros(), zeros());
    continuum()
        .cross_section_state_jacobian(&grid, &CONDITIONS, &STATES, &mut out, &mut jac, None)
        .unwrap();
    water
        .cross_section_state_jacobian(&grid, &pure, &STATES, &mut expected, &mut slopes, None)
        .unwrap();
    let largest = |v: &[f64]| v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let rows = out.chunks(grid.len()).chain(jac.chunks(grid.len()));
    let others = expected.chunks(grid.len()).chain(slopes.chunks(grid.len()));
    for (i, (row, other)) in rows.zip(others).enumerate() {
        if i >= 3 * CONDITIONS.len() {
            assert!(row.iter().all(|&v| v == 0.0));
            continue;
        }
        let size = largest(other);
        assert_eq!(size == 0.0, i == 3 || i == 7, "p = 0 in row {i}");
        for (a, b) in row.iter().zip(other) {
            assert!((a - b).abs() <= 1e-14 * size, "row {i}: {a:e} vs {b:e}");
        }
    }
}

/// The values and each row are bitwise the same alone, with others, on a pool and on a part of
/// the grid.
#[test]
fn paths_and_threads_agree_bitwise() {
    let c = continuum();
    let grid = grid();
    let n = grid.len() * CONDITIONS.len();
    let run = |states: &[State], pool: Option<&rayon::ThreadPool>| {
        let (mut out, mut jac) = (vec![f64::NAN; n], vec![f64::NAN; states.len() * n]);
        c.cross_section_state_jacobian(&grid, &CONDITIONS, states, &mut out, &mut jac, pool)
            .unwrap();
        (out, jac)
    };
    let (out, jac) = run(&STATES, None);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    assert_eq!(run(&STATES, Some(&pool)), (out.clone(), jac.clone()));
    for (k, &state) in STATES.iter().enumerate() {
        let row = jac[k * n..(k + 1) * n].to_vec();
        assert_eq!(run(&[state], None), (out.clone(), row));
    }
    assert_eq!(run(&[], Some(&pool)).0, out);
    let mut part = vec![f64::NAN; 9000];
    c.cross_section(&grid[5000..14_000], &CONDITIONS[..1], &mut part, None)
        .unwrap();
    assert_eq!(part, out[5000..14_000]);
}

#[test]
fn invalid_input_is_an_error() {
    type Change = fn(&mut CarbonDioxideCoefficients);
    let cases: [(Change, &str); 7] = [
        (|c| *c = Default::default(), "at least 2 nodes"),
        (|c| c.exponent.truncate(40), "exponent has 40"),
        (|c| c.coefficient[5] = -1e-30, "coefficient must be finite"),
        (|c| c.exponent[7] = f64::NAN, "exponent must be finite"),
        (|c| c.wavenumber[4] += 0.1, "equal steps"),
        (|c| c.reference_temperature = 0.0, "reference_temperature"),
        (|c| c.reference_pressure = -1.0, "reference_pressure"),
    ];
    let expect = |result: Result<(), Error>, expected: &str| match result {
        Err(Error::InvalidInput(m)) => assert!(m.contains(expected), "{m:?}, not {expected:?}"),
        other => panic!("{other:?}, not {expected:?}"),
    };
    for (change, expected) in cases {
        let mut c = coefficients();
        change(&mut c);
        expect(CarbonDioxideContinuum::new(c).map(|_| ()), expected);
    }
    let mut out = [7.0; 2];
    let c = continuum();
    let hot = Condition::new(f64::INFINITY, 1e5, 0.0);
    expect(
        c.cross_section(&[1.0, 2.0], &[hot], &mut out, None),
        "temperature",
    );
    expect(
        c.cross_section(&[2.0, 1.0], &CONDITIONS[..1], &mut out, None),
        "strictly increasing",
    );
    assert_eq!(out, [7.0; 2]);
}
