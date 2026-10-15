//! Cross sections against brute-force Arb sums (reference/data/cross_section.jsonl): six
//! synthetic lines of CO₂ and H₂O on a 250-point grid with W = 5 cm⁻¹, at eight conditions.

mod common;

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineList, isotopologue};
use absrbrs::partition::{PartitionFunction, PartitionValue};
use absrbrs::{Condition, Error, LineByLine, Options};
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
