//! Cross sections against brute-force Arb sums: six synthetic lines of CO₂ and H₂O with
//! W = 5 cm⁻¹; the values and state derivatives on a 631-point grid at eight conditions
//! (reference/data/cross_section.jsonl), and the derivatives with respect to every field of
//! every line on a 153-point grid at three of them (reference/data/cross_section_lines.jsonl).

mod common;

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList, isotopologue};
use absrbrs::partition::{PartitionFunction, PartitionValue};
use absrbrs::{Condition, Derivatives, Error, LineByLine, LineParam, Options, State};
use common::{Record, load};

/// The partition values of one record: Q(296 K), and Q and d ln Q/dT at its temperature.
struct RecordPartition {
    temperature: f64,
    /// (molecule, isotopologue, Q(296), Q(T), d ln Q/dT).
    values: Vec<(u16, u16, f64, f64, f64)>,
}

impl PartitionFunction for RecordPartition {
    fn evaluate(
        &self,
        molecule: u16,
        isotopologue: u16,
        temperature: f64,
    ) -> absrbrs::Result<PartitionValue> {
        let &(_, _, q_ref, q, dlnq_dt) = self
            .values
            .iter()
            .find(|v| (v.0, v.1) == (molecule, isotopologue))
            .ok_or(Error::MissingPartitionFunction {
                molecule,
                isotopologue,
            })?;
        if temperature == self.temperature {
            Ok(PartitionValue { q, dlnq_dt })
        } else if temperature == 296.0 {
            // The model Q ∝ T^n has d ln Q/dT = n/T = (d ln Q/dT at T)·T/296 there.
            Ok(PartitionValue {
                q: q_ref,
                dlnq_dt: dlnq_dt * self.temperature / 296.0,
            })
        } else {
            Err(Error::OutsideTable {
                molecule,
                isotopologue,
                temperature,
            })
        }
    }
}

fn number(v: &serde_json::Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

/// A record's line list, partition values, grid and condition.
fn setup(r: &Record) -> (LineList, RecordPartition, Vec<f64>, Condition) {
    let lines = r.inputs["lines"].as_array().unwrap();
    let column = |name: &str| -> Vec<f64> { lines.iter().map(|l| number(&l[name])).collect() };
    // `null` is an absent optional field (NaN in a column).
    let optional = |name: &str| -> Vec<f64> {
        lines
            .iter()
            .map(|l| l[name].as_f64().unwrap_or(f64::NAN))
            .collect()
    };
    let ids = |name: &str| -> Vec<u16> {
        lines
            .iter()
            .map(|l| l[name].as_u64().unwrap() as u16)
            .collect()
    };
    for l in lines {
        let (m, i) = (
            l["molecule"].as_u64().unwrap(),
            l["isotopologue"].as_u64().unwrap(),
        );
        let mass = isotopologue(m as u16, i as u16).unwrap().mass;
        assert_eq!(mass, number(&l["mass"]), "the generator's mass of {m}_{i}");
    }
    let list = LineList::from_columns(LineColumns {
        molecule: ids("molecule"),
        isotopologue: ids("isotopologue"),
        nu: column("nu"),
        s_ref: column("s_ref"),
        e_lower: column("e_lower"),
        gamma_air: column("gamma_air"),
        gamma_self: column("gamma_self"),
        n_air: column("n_air"),
        delta_air: column("delta_air"),
        n_self: Some(optional("n_self")),
        delta_self: Some(optional("delta_self")),
        deltap_air: Some(column("deltap_air")),
    })
    .unwrap();
    let temperature = r.input_f64("temperature");
    let partition = RecordPartition {
        temperature,
        values: r.inputs["partition"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| {
                (
                    v["molecule"].as_u64().unwrap() as u16,
                    v["isotopologue"].as_u64().unwrap() as u16,
                    number(&v["q_ref"]),
                    number(&v["q"]),
                    number(&v["dlnq_dt"]),
                )
            })
            .collect(),
    };
    let condition = Condition::new(temperature, r.input_f64("pressure"), r.input_f64("vmr"));
    (list, partition, r.input_f64s("grid"), condition)
}

/// The largest relative error of the values of `tier` over every record; points whose true σ
/// is below the smallest normal double must be non-negative and below 1e-300. The last grid
/// point lies beyond every line's window, so σ there must be exactly 0.
fn worst_value_error(tier: Tier) -> f64 {
    let records = load("cross_section.jsonl");
    assert_eq!(records.len(), 8);
    let mut worst = 0.0f64;
    for r in &records {
        let (list, partition, grid, condition) = setup(r);
        let options = Options::default()
            .with_tier(tier)
            .with_cutoff(r.input_f64("cutoff"));
        let lbl = LineByLine::new(&list, partition, options).unwrap();
        let mut sigma = vec![0.0; grid.len()];
        lbl.cross_section(&grid, &[condition], &mut sigma, None)
            .unwrap();
        let mut case_worst = 0.0f64;
        let reference = r.output("values");
        assert_eq!(
            sigma[grid.len() - 1],
            0.0,
            "{}: outside every window",
            r.case
        );
        for (i, &v) in sigma.iter().enumerate() {
            let (hi, lo) = (reference.hi[i], reference.lo[i]);
            if hi < f64::MIN_POSITIVE {
                assert!((0.0..1e-300).contains(&v), "{}: σ[{i}] = {v:e}", r.case);
                continue;
            }
            let err = ((v - hi) - lo).abs() / hi;
            case_worst = case_worst.max(if err.is_nan() { f64::INFINITY } else { err });
        }
        eprintln!("  {tier:?} {}: worst relative error {case_worst:e}", r.case);
        worst = worst.max(case_worst);
    }
    worst
}

#[test]
fn accurate_values_match_arb() {
    let worst = worst_value_error(Tier::Accurate);
    eprintln!("Accurate values vs Arb: worst relative error {worst:e}");
    assert!(worst <= 1e-12, "{worst:e}");
}

/// Every line's contribution is positive, so the kernel's value bound carries over to the sum.
#[test]
fn fast_values_meet_the_kernel_bound() {
    let worst = worst_value_error(Tier::Fast);
    eprintln!("Fast values vs Arb: worst relative error {worst:e}");
    assert!(worst <= 1e-6, "{worst:e}");
}

const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];
const NAMES: [&str; 3] = ["temperature", "pressure", "vmr"];

/// The largest derivative error of `tier` over every record and direction, with where it
/// occurs, measured against the reference's term scale
/// S_θ = Σ_lines |a·K| + (|b + c·x| + |d|)·|w′| (spec §6.4's coefficients):
/// |∂σ/∂θ − ref| / max(S_θ, 10⁻³ × the row's largest S_θ). Also the largest error against S_θ
/// alone, without the floor.
///
/// The kernel specs (spec §6.2) bound the error of K relative to K and the errors of K_x and
/// K_y relative to |w′|, not to |K_x| or |K_y| separately (K_y crosses zero, for example near
/// |x| ≈ 0.92 at small y). A kernel meeting its spec therefore errs in ∂σ/∂θ by at most about
/// its tolerance times S_θ, however much the terms cancel: S_θ is the scale the kernel bounds
/// imply, where max(|∂σ/∂θ|, a floor) is not. The floor, 10⁻³ of the row's largest S_θ, keeps
/// the far wings, where S_θ approaches the underflow range, from dividing by a vanishing scale.
///
/// Where S_θ is exactly zero (∂σ/∂VMR at p = 0, and every direction beyond every window) the
/// derivative must be exactly zero. The values of the Jacobian path must equal those of the
/// values path bitwise.
fn worst_derivative_error(tier: Tier) -> Worst {
    let mut worst = Worst::default();
    for r in &load("cross_section.jsonl") {
        let (list, partition, grid, condition) = setup(r);
        let options = Options::default()
            .with_tier(tier)
            .with_cutoff(r.input_f64("cutoff"));
        let lbl = LineByLine::new(&list, partition, options).unwrap();
        let n = grid.len();
        let (mut sigma, mut out, mut jac) = (vec![0.0; n], vec![0.0; n], vec![0.0; 3 * n]);
        lbl.cross_section(&grid, &[condition], &mut sigma, None)
            .unwrap();
        lbl.cross_section_state_jacobian(&grid, &[condition], &STATES, &mut out, &mut jac, None)
            .unwrap();
        assert_eq!(out, sigma, "{}: the values of the two paths", r.case);
        let mut case = Worst::default();
        for (k, name) in NAMES.iter().enumerate() {
            let reference = r.output(&format!("d_{name}"));
            let scale = r.output(&format!("scale_{name}"));
            let largest = scale.hi.iter().fold(0.0f64, |m, &v| m.max(v));
            for i in 0..n {
                let v = jac[k * n + i];
                if scale.hi[i] == 0.0 {
                    assert_eq!(v, 0.0, "{}: ∂σ/∂{name}[{i}]", r.case);
                    continue;
                }
                let err = ((v - reference.hi[i]) - reference.lo[i]).abs();
                let nan = |e: f64| if e.is_nan() { f64::INFINITY } else { e };
                let error = nan(err / scale.hi[i].max(1e-3 * largest));
                if error > case.error {
                    case.error = error;
                    case.at = format!("{}, ∂σ/∂{name}, ν = {}", r.case, grid[i]);
                }
                case.unfloored = case.unfloored.max(nan(err / scale.hi[i]));
            }
        }
        eprintln!(
            "  {tier:?}: worst {:e} at {} ({:e} without the floor)",
            case.error, case.at, case.unfloored
        );
        if case.error > worst.error {
            (worst.error, worst.at) = (case.error, case.at);
        }
        worst.unfloored = worst.unfloored.max(case.unfloored);
    }
    worst
}

/// The worst error of [`worst_derivative_error`], where it occurs, and the worst without the
/// floor.
#[derive(Default)]
struct Worst {
    error: f64,
    at: String,
    unfloored: f64,
    /// Where `unfloored` occurs (recorded by the line-field test only).
    unfloored_at: String,
}

/// The Accurate tier to 1e-12 of the term scale. Its kernel meets 2e-12 of |w′| in the
/// derivatives (spec §6.2), but it forms w′ = −2zw + 2i/√π for |z| < 6, an identity that
/// cancels for roughly 3 < |z| < 6 (spec §6.1 says not to): there K_y loses digits (at x ≈ −3.0,
/// y ≈ 4.49, 2.4e-13 relative to K_y and 1e-13 of |w′|, where the Fast tier is at 2e-16). This
/// is the known limit of the tier, deferred to phase 1d.
///
/// The loss is largest just inside |z| = 6 at small and moderate y, on ∂σ/∂p: the worst here is
/// 8.9e-13 (condition 7, 260 K and 300 Pa, ν = 1000.006216, |x| ≈ 5.9), sampled by the grid's
/// band at |x| ≈ 5.2–6.1 of conditions 6 and 7; a finer sweep in review found 9.2e-13 at 220 K,
/// 500 Pa, ν = 1000.00572 (not in the reference data). The margin to the bound is therefore only about 1.1×. Any change to
/// the kernels (Tasks 6 and 7) must rerun this test; the phase 1d kernel fix removes the limit.
#[test]
fn accurate_state_derivatives_match_arb() {
    let w = worst_derivative_error(Tier::Accurate);
    eprintln!(
        "Accurate derivatives vs Arb: worst {:e} at {} ({:e} without the floor)",
        w.error, w.at, w.unfloored
    );
    assert!(w.error <= 1e-12, "{:e} at {}", w.error, w.at);
}

/// The Fast tier to 1e-5 of the term scale, its kernel's derivative bound relative to |w′|
/// (spec §6.2), sampled near the zero of K_y at |x| ≈ 0.92, y ≈ 0.006 in condition 6.
#[test]
fn fast_state_derivatives_meet_the_kernel_bound() {
    let w = worst_derivative_error(Tier::Fast);
    eprintln!(
        "Fast derivatives vs Arb: worst {:e} at {} ({:e} without the floor)",
        w.error, w.at, w.unfloored
    );
    assert!(w.error <= 1e-5, "{:e} at {}", w.error, w.at);
}

/// The largest line-field derivative error of `tier` over every record, field and line, with
/// where it occurs, by the metric of [`worst_derivative_error`]: the error relative to
/// max(S, 10⁻³ × the row's largest S), with the reference's term scale S of that line and
/// field. Where the reference's S is zero as a double the derivative must be exactly zero: the
/// derivatives that vanish identically (every width and shift derivative at p = 0, and beyond
/// the line's window), E″ at 296 K (where Arb gives a ball such as [0 ± 9e-153], whose midpoint
/// is zero), and the far Gaussian tail at p = 0, where S underflows.
fn worst_line_derivative_error(tier: Tier) -> Worst {
    let records = load("cross_section_lines.jsonl");
    assert_eq!(records.len(), 3);
    let mut worst = Worst::default();
    for r in &records {
        let (list, partition, grid, condition) = setup(r);
        // The generator numbers the lines in its own order; the list sorts them by ν₀.
        let nu = list.column(LineField::Nu).unwrap();
        let index: Vec<usize> = r.inputs["lines"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| nu.iter().position(|&v| v == number(&l["nu"])).unwrap())
            .collect();
        let params: Vec<LineParam> = index
            .iter()
            .flat_map(|&i| LineField::ALL.map(|f| LineParam::single(i, f)))
            .collect();
        let options = Options::default()
            .with_tier(tier)
            .with_cutoff(r.input_f64("cutoff"));
        let lbl = LineByLine::new(&list, partition, options).unwrap();
        let layout = lbl.line_jacobian_layout(&grid, &params).unwrap();
        let n = grid.len();
        let mut out = vec![0.0; n];
        let mut line_jac = vec![0.0; layout.values_len(1).unwrap()];
        let derivatives = Derivatives::new(&[], &params);
        lbl.cross_section_jacobian(
            &grid,
            &[condition],
            derivatives,
            &mut out,
            &mut [],
            &mut line_jac,
            None,
        )
        .unwrap();
        let mut case = Worst::default();
        for j in 0..params.len() {
            let (k, field) = (j / LineField::COUNT, LineField::ALL[j % LineField::COUNT]);
            let mut row = vec![0.0; n];
            let mut values = line_jac[layout.value_range(j, 0)].iter();
            for segment in layout.segments(j) {
                for v in &mut row[segment.clone()] {
                    *v = *values.next().unwrap();
                }
            }
            let name = format!("{}[{k}]", field.name());
            let reference = r.output(&format!("d_{name}"));
            let scale = r.output(&format!("scale_{name}"));
            let largest = scale.hi.iter().fold(0.0f64, |m, &v| m.max(v));
            for i in 0..n {
                let v = row[i];
                if scale.hi[i] == 0.0 {
                    assert_eq!(v, 0.0, "{}: ∂σ/∂{name}[{i}]", r.case);
                    continue;
                }
                let err = ((v - reference.hi[i]) - reference.lo[i]).abs();
                let nan = |e: f64| if e.is_nan() { f64::INFINITY } else { e };
                let error = nan(err / scale.hi[i].max(1e-3 * largest));
                if error > case.error {
                    case.error = error;
                    case.at = format!("{}, ∂σ/∂{name}, ν = {}", r.case, grid[i]);
                }
                let unfloored = nan(err / scale.hi[i]);
                if unfloored > case.unfloored {
                    case.unfloored = unfloored;
                    case.unfloored_at = format!("{}, ∂σ/∂{name}, ν = {}", r.case, grid[i]);
                }
            }
        }
        eprintln!(
            "  {tier:?}: worst {:e} at {} ({:e} without the floor, at {})",
            case.error, case.at, case.unfloored, case.unfloored_at
        );
        if case.error > worst.error {
            (worst.error, worst.at) = (case.error, case.at);
        }
        if case.unfloored > worst.unfloored {
            (worst.unfloored, worst.unfloored_at) = (case.unfloored, case.unfloored_at);
        }
    }
    worst
}

/// The Accurate tier to 1e-12 of the term scale, as for the state derivatives, and with the same
/// limit (see `accurate_state_derivatives_match_arb`): the worst is 9.2e-13 (condition 7, 260 K
/// and 300 Pa, ∂σ/∂γ_air of line 0, ν = 1000.006216, |z| → 6⁻, one of the three points of the
/// state grid's band there), and a finer 1e-7 cm⁻¹ sweep in review found 9.3e-13 (not in the
/// reference data): a margin of about 1.1×, as for the state derivatives.
#[test]
fn accurate_line_derivatives_match_arb() {
    let w = worst_line_derivative_error(Tier::Accurate);
    eprintln!(
        "Accurate line derivatives vs Arb: worst {:e} at {} ({:e} without the floor, at {})",
        w.error, w.at, w.unfloored, w.unfloored_at
    );
    assert!(w.error <= 1e-12, "{:e} at {}", w.error, w.at);
}

/// The Fast tier to 1e-5 of the term scale, its kernel's derivative bound relative to |w′|.
#[test]
fn fast_line_derivatives_meet_the_kernel_bound() {
    let w = worst_line_derivative_error(Tier::Fast);
    eprintln!(
        "Fast line derivatives vs Arb: worst {:e} at {} ({:e} without the floor, at {})",
        w.error, w.at, w.unfloored, w.unfloored_at
    );
    assert!(w.error <= 1e-5, "{:e} at {}", w.error, w.at);
}
