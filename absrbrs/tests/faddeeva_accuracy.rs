//! The Faddeeva tiers against the committed Arb grid (reference/data/faddeeva.jsonl), with the
//! error metrics of spec §6.2, and the API's symmetry and domain rules.

mod common;

use absrbrs::faddeeva::{self, Complex64, Kernel, Tier};
use common::load;

/// The largest errors of `tier` on the grid, each with where it occurs: of K relative to K, of
/// w′ relative to |w′|, and of Im w (the dispersion of line mixing) relative to |w|.
fn worst(tier: Tier) -> [(f64, f64, f64); 3] {
    let mut worst = [(0.0, 0.0, 0.0); 3];
    for r in load("faddeeva.jsonl") {
        let y = r.input_f64("y");
        let (w_re, dw_re, dw_im) = (r.output("w_re"), r.output("dw_re"), r.output("dw_im"));
        let w_im = r.output("w_im");
        for (i, x) in r.input_f64s("x").into_iter().enumerate() {
            let (w, dw) = faddeeva::w(Complex64::new(x, y), tier);
            let k = w_re.hi[i];
            let ve = if k < f64::MIN_POSITIVE {
                if w.re.is_finite() { 0.0 } else { f64::INFINITY }
            } else {
                (w.re - k).abs() / k
            };
            let de = (dw.re - dw_re.hi[i]).abs().max((dw.im - dw_im.hi[i]).abs())
                / dw_re.hi[i].hypot(dw_im.hi[i]);
            let ie = (w.im - w_im.hi[i]).abs() / k.hypot(w_im.hi[i]);
            for (worst, e) in worst.iter_mut().zip([ve, de, ie].map(nan_is_infinite)) {
                if e > worst.0 {
                    *worst = (e, x, y);
                }
            }
        }
    }
    worst
}

fn nan_is_infinite(e: f64) -> f64 {
    if e.is_nan() { f64::INFINITY } else { e }
}

#[test]
fn accurate_tier_meets_its_targets() {
    let [v, d, im] = worst(Tier::Accurate);
    eprintln!(
        "Accurate: value {:e} at ({}, {}), derivative {:e} at ({}, {}), Im w {:e} at ({}, {})",
        v.0, v.1, v.2, d.0, d.1, d.2, im.0, im.1, im.2
    );
    assert!(
        im.0 <= 2e-14,
        "Im w error {:e} at x = {}, y = {}",
        im.0,
        im.1,
        im.2
    );
    assert!(
        v.0 <= 2e-14,
        "value error {:e} at x = {}, y = {}",
        v.0,
        v.1,
        v.2
    );
    assert!(
        d.0 <= 2e-14,
        "derivative error {:e} at x = {}, y = {}",
        d.0,
        d.1,
        d.2
    );
}

#[test]
fn fast_tier_meets_its_targets() {
    let [v, d, im] = worst(Tier::Fast);
    eprintln!(
        "Fast: value {:e} at ({}, {}), derivative {:e} at ({}, {}), Im w {:e} at ({}, {})",
        v.0, v.1, v.2, d.0, d.1, d.2, im.0, im.1, im.2
    );
    assert!(
        im.0 <= 1e-6,
        "Im w error {:e} at x = {}, y = {}",
        im.0,
        im.1,
        im.2
    );
    assert!(
        v.0 <= 1e-6,
        "value error {:e} at x = {}, y = {}",
        v.0,
        v.1,
        v.2
    );
    assert!(
        d.0 <= 1e-5,
        "derivative error {:e} at x = {}, y = {}",
        d.0,
        d.1,
        d.2
    );
}

#[test]
fn fast_is_the_default_tier() {
    assert_eq!(Tier::default(), Tier::Fast);
}

#[test]
fn negative_x_follows_the_symmetries_exactly() {
    for tier in [Tier::Fast, Tier::Accurate] {
        for (x, y) in [
            (0.3, 0.0),
            (2.0, 0.5),
            (7.0, 1e-3),
            (40.0, 2.0),
            (1e5, 1e-20),
        ] {
            let (w, dw) = faddeeva::w(Complex64::new(x, y), tier);
            let (wn, dwn) = faddeeva::w(Complex64::new(-x, y), tier);
            assert_eq!(wn, w.conj(), "w at ({x}, {y})");
            assert_eq!(dwn, -dw.conj(), "w′ at ({x}, {y})");
        }
    }
}

#[test]
fn negative_or_nan_y_gives_nan() {
    for z in [
        Complex64::new(1.0, -1e-300),
        Complex64::new(1.0, f64::NAN),
        Complex64::new(1.0, f64::NEG_INFINITY),
    ] {
        let (w, dw) = faddeeva::w(z, Tier::Accurate);
        assert!(w.re.is_nan() && w.im.is_nan() && dw.re.is_nan() && dw.im.is_nan());
    }
}

#[test]
fn negative_zero_y_is_accepted_and_equals_positive_zero() {
    for tier in [Tier::Fast, Tier::Accurate] {
        for x in [0.5, 30.0, 100.0, 2000.0] {
            let (w, dw) = faddeeva::w(Complex64::new(x, 0.0), tier);
            let (wn, dwn) = faddeeva::w(Complex64::new(x, -0.0), tier);
            let bits = |c: Complex64| (c.re.to_bits(), c.im.to_bits());
            assert!(w.re.is_finite() && w.im.is_finite() && dw.re.is_finite() && dw.im.is_finite());
            assert_eq!(bits(wn), bits(w), "w at x = {x}, {tier:?}");
            assert_eq!(bits(dwn), bits(dw), "w′ at x = {x}, {tier:?}");
        }
    }
}

#[test]
fn kernel_is_the_triplet_of_w() {
    for tier in [Tier::Fast, Tier::Accurate] {
        for (x, y) in [(0.0, 0.0), (1.5, 0.25), (-9.0, 1e-3), (300.0, 4.0)] {
            let (w, dw) = faddeeva::w(Complex64::new(x, y), tier);
            assert_eq!(
                faddeeva::kernel(x, y, tier),
                Kernel {
                    k: w.re,
                    k_x: dw.re,
                    k_y: -dw.im
                }
            );
        }
    }
}

#[test]
fn kernel_into_matches_kernel_bitwise() {
    let x: Vec<f64> = (-400..=400).map(|i| f64::from(i) * 0.137).collect();
    for tier in [Tier::Fast, Tier::Accurate] {
        for y in [0.0, 1e-3, 0.5, 30.0] {
            let n = x.len();
            let (mut k, mut kx, mut ky) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            faddeeva::kernel_into(&x, y, tier, &mut k, &mut kx, &mut ky).unwrap();
            for i in 0..n {
                let one = faddeeva::kernel(x[i], y, tier);
                assert_eq!(
                    (k[i], kx[i], ky[i]),
                    (one.k, one.k_x, one.k_y),
                    "x = {}, y = {y}, {tier:?}",
                    x[i]
                );
            }
        }
    }
}

#[test]
fn kernel_into_rejects_mismatched_lengths() {
    let (mut k, mut kx, mut ky) = (vec![0.0; 3], vec![0.0; 3], vec![0.0; 2]);
    let err = faddeeva::kernel_into(
        &[0.0, 1.0, 2.0],
        1.0,
        Tier::Accurate,
        &mut k,
        &mut kx,
        &mut ky,
    );
    assert!(matches!(err, Err(absrbrs::Error::InvalidInput(_))));
}

/// `kernel_value` and `kernel(…).k` agree bitwise at (x, y), or are both NaN.
fn same_value(x: f64, y: f64) {
    for tier in [Tier::Fast, Tier::Accurate] {
        let (v, k) = (
            faddeeva::kernel_value(x, y, tier),
            faddeeva::kernel(x, y, tier).k,
        );
        assert!(
            v.to_bits() == k.to_bits() || (v.is_nan() && k.is_nan()),
            "({x}, {y}), {tier:?}: {v:e} vs {k:e}"
        );
    }
}

#[test]
fn kernel_value_equals_the_kernel_bitwise() {
    // The Arb grid (both signs of x), and both sides of every Fast-tier region edge.
    for r in load("faddeeva.jsonl") {
        let y = r.input_f64("y");
        for x in r.input_f64s("x") {
            same_value(x, y);
            same_value(-x, y);
        }
    }
    let next =
        |v: f64, up: bool| f64::from_bits(if up { v.to_bits() + 1 } else { v.to_bits() - 1 });
    for edge in [5.75, 6.0, 15.0, 27.0, 50.0, 1750.0, 1e50] {
        for y in [
            0.0,
            next(1e-6, false),
            1e-6,
            1e-3,
            0.01,
            next(0.01, true),
            0.5,
            3.0,
        ] {
            let x = (edge * edge - y * y).max(0.0).sqrt();
            for x in [next(x, false), x, next(x, true), next(edge, false), edge] {
                same_value(x, y);
            }
        }
    }
    for (x, y) in [
        (0.0, 0.0),
        (-0.0, 1.0),
        (2.0, -0.0),
        (1.0, -1e-300),
        (1.0, f64::NAN),
        (f64::INFINITY, 1.0),
        (f64::NAN, 1.0),
        (1.0, f64::INFINITY),
        (f64::MAX, 0.0),
    ] {
        same_value(x, y);
    }
}

proptest::proptest! {
    #![proptest_config(proptest::prelude::ProptestConfig::with_cases(4096))]

    /// Random points over the validated domain, |x| ≤ 10⁸ and y ≤ 10⁶ (with y = 0).
    #[test]
    fn kernel_value_equals_the_kernel_at_random_points(
        ex in -8.0..8.0f64,
        negative in proptest::bool::ANY,
        ey in -30.0..6.0f64,
        zero_y in proptest::bool::weighted(0.1),
    ) {
        let x = if negative { -(10f64.powf(ex)) } else { 10f64.powf(ex) };
        let y = if zero_y { 0.0 } else { 10f64.powf(ey) };
        same_value(x, y);
    }
}
