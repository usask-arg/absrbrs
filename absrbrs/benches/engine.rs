//! The engine on the spec §10.1 workload: a 10⁵-point grid shared by the conditions of an
//! atmospheric profile, with synthetic line lists sized like the O₂ A-band (10³ lines over
//! 12 950–13 170 cm⁻¹) and the CO₂ 1.6 µm bands (3 × 10⁴ lines over 6 170–6 400 cm⁻¹), W = 25.
//!
//! Rows: `<list>/<path>/<threads>t`, at 1 and 8 threads, with path
//! - `values`;
//! - `jacobian`: values and the three state derivatives;
//! - `vjp`: the adjoint, the gradient with respect to every line field and the state;
//! - `s_ref_per_line` (O₂ only): values and one S_ref parameter per line (10³ parameters), at
//!   the first condition only: the line block holds about 2.1 × 10⁷ values per condition
//!   (170 MB), so the 100 conditions would not fit in memory;
//! - `gamma_air_scale` (O₂ only): values and one γ_air scale over every line;
//! - `jacobian_s_ref_sparse` (O₂ only): values, the three state derivatives and five single
//!   S_ref parameters on scattered lines, so that most lines have no line-block term; against
//!   `jacobian`, it shows the per-line overhead of the line block;
//! - `jacobian_four_scales` (O₂ only): values, the three state derivatives and scales of S_ref,
//!   γ_air, n_air and δ_air over every line, so that every line has four line-block terms.
//!
//! The list `o2_mixing` is the O₂ list with line-mixing coefficients on every line (`values`,
//! `jacobian` and `vjp` only): against `o2`, the cost of mixing. `o2_pedestal` is the O₂ list with
//! the pedestals subtracted, `o2_taper` with the lines tapered, and `o2_direct` without the
//! interpolation of the wings (the same rows).
//!
//! The O₂ lists run all 100 conditions. The CO₂ list runs every 25th level (4 conditions),
//! because one 100-condition serial call took about 2.8 minutes for values and 6.6 minutes for
//! the Jacobian after Task 6 of phase 1c-i (an estimate after Task 7: about 1.6 and 4.8
//! minutes); the tasks are per condition, so the time per condition is what compares (but see
//! `docs/plans/phase-1c-i-followups.md`: fewer tasks change the parallel efficiency).
//!
//! Every output of each call is passed to `black_box` after it, so the compiler cannot drop
//! the work of any of them (see "Targets after Task 7" in `docs/plans/phase-1c-i-followups.md`).

use std::hint::black_box;
use std::time::Duration;

use absrbrs::faddeeva::Tier;
use absrbrs::lines::{LineColumns, LineField, LineList, LineMixing};
use absrbrs::partition::tips2021;
use absrbrs::{Condition, Derivatives, LineByLine, LineParam, Options, State};
use criterion::{Criterion, SamplingMode, Throughput, criterion_group, criterion_main};

/// SplitMix64: a small deterministic generator, so the line lists are the same on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
}

/// `n` lines of (molecule, isotopologue 1) uniformly in [lo, hi), with intensities spread
/// log-uniformly over four decades and air widths and shifts typical of the band.
fn line_list(n: usize, molecule: u16, band: (f64, f64), gamma: f64, seed: u64) -> LineList {
    LineList::from_columns(line_columns(n, molecule, band, gamma, seed)).unwrap()
}

fn line_columns(
    n: usize,
    molecule: u16,
    (lo, hi): (f64, f64),
    gamma: f64,
    seed: u64,
) -> LineColumns {
    let mut rng = Rng(seed);
    let mut columns = LineColumns {
        molecule: vec![molecule; n],
        isotopologue: vec![1; n],
        ..Default::default()
    };
    for _ in 0..n {
        columns.nu.push(rng.uniform(lo, hi));
        columns.s_ref.push(10f64.powf(rng.uniform(-27.0, -23.0)));
        columns.e_lower.push(rng.uniform(0.0, 2000.0));
        columns.gamma_air.push(gamma * rng.uniform(0.7, 1.3));
        columns.gamma_self.push(gamma * rng.uniform(1.0, 1.5));
        columns.n_air.push(rng.uniform(0.6, 0.8));
        columns.delta_air.push(rng.uniform(-0.01, 0.0));
    }
    columns
}

/// The columns of a line list with Y in ±0.3 atm⁻¹ and G in ±0.03 atm⁻² on every line, at the
/// temperatures of the AER line files.
fn with_mixing(mut columns: LineColumns, seed: u64) -> LineList {
    let mut rng = Rng(seed);
    let mut values = |size: f64| {
        (0..4 * columns.nu.len())
            .map(|_| rng.uniform(-size, size))
            .collect()
    };
    let nodes = vec![200.0, 250.0, 296.0, 340.0];
    columns.mixing = Some(LineMixing::new(nodes, values(0.3), values(0.03)).unwrap());
    LineList::from_columns(columns).unwrap()
}

/// 100 levels, 0 to 99 km: T = 250 + 40 cos(z/15 km) K, p = 101 325 exp(−z/7 km) Pa.
fn profile(vmr: f64) -> Vec<Condition> {
    (0..100)
        .map(|k| {
            let z = f64::from(k);
            Condition::new(
                250.0 + 40.0 * (z / 15.0).cos(),
                101_325.0 * (-z / 7.0).exp(),
                vmr,
            )
        })
        .collect()
}

fn grid((lo, hi): (f64, f64)) -> Vec<f64> {
    (0..100_000)
        .map(|i| lo + (hi - lo) * f64::from(i) / 99_999.0)
        .collect()
}

const STATES: [State; 3] = [State::Temperature, State::Pressure, State::Vmr];

fn bench_engine(c: &mut Criterion) {
    let pools: Vec<(usize, rayon::ThreadPool)> = [1, 8]
        .into_iter()
        .map(|n| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap();
            (n, pool)
        })
        .collect();
    let o2_band = (12_950.0, 13_170.0);
    let co2_band = (6_170.0, 6_400.0);
    let cases = [
        (
            "o2",
            line_list(1_000, 7, o2_band, 0.045, 1),
            o2_band,
            profile(0.2095),
        ),
        (
            "o2_mixing",
            with_mixing(line_columns(1_000, 7, o2_band, 0.045, 1), 3),
            o2_band,
            profile(0.2095),
        ),
        (
            "o2_pedestal",
            line_list(1_000, 7, o2_band, 0.045, 1),
            o2_band,
            profile(0.2095),
        ),
        (
            "o2_taper",
            line_list(1_000, 7, o2_band, 0.045, 1),
            o2_band,
            profile(0.2095),
        ),
        (
            // Every line at every grid point of its window.
            "o2_direct",
            line_list(1_000, 7, o2_band, 0.045, 1),
            o2_band,
            profile(0.2095),
        ),
        (
            "co2",
            line_list(30_000, 2, co2_band, 0.07, 2),
            co2_band,
            profile(4e-4).into_iter().step_by(25).collect(),
        ),
    ];
    let mut group = c.benchmark_group("engine");
    group
        .sample_size(10)
        // Each sample runs the same number of iterations. Criterion's automatic mode already
        // chose this for every row (each takes about 1 s or more); set it so it cannot change.
        .sampling_mode(SamplingMode::Flat)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(10));
    for (name, lines, band, conditions) in &cases {
        let grid = grid(*band);
        let options = Options::default()
            .with_tier(Tier::Fast)
            .with_subtract_pedestal(*name == "o2_pedestal")
            .with_taper(*name == "o2_taper")
            .with_interpolate_wings(*name != "o2_direct");
        let lbl = LineByLine::new(lines, tips2021(), options).unwrap();
        let n = grid.len() * conditions.len();
        let (mut out, mut jac) = (vec![0.0; n], vec![0.0; 3 * n]);
        group.throughput(Throughput::Elements(n as u64));
        for (threads, pool) in &pools {
            group.bench_function(format!("{name}/values/{threads}t"), |b| {
                b.iter(|| {
                    lbl.cross_section(&grid, conditions, &mut out, Some(pool))
                        .unwrap();
                    black_box(&mut out);
                })
            });
            group.bench_function(format!("{name}/jacobian/{threads}t"), |b| {
                b.iter(|| {
                    lbl.cross_section_state_jacobian(
                        &grid,
                        conditions,
                        &STATES,
                        &mut out,
                        &mut jac,
                        Some(pool),
                    )
                    .unwrap();
                    black_box((&mut out, &mut jac));
                })
            });
            // ∂L/∂σ: any finite weights; their values do not change the work.
            let grad = vec![1e20; n];
            group.bench_function(format!("{name}/vjp/{threads}t"), |b| {
                b.iter(|| {
                    let gradient = lbl
                        .cross_section_vjp(&grid, conditions, &grad, Some(pool))
                        .unwrap();
                    black_box(gradient);
                })
            });
            if *name != "o2" {
                continue;
            }
            let per_line: Vec<LineParam> = (0..lines.len())
                .map(|l| LineParam::single(l, LineField::SRef))
                .collect();
            let scale = [LineParam::scale(LineField::GammaAir, 0..lines.len())];
            let scales = [
                LineField::SRef,
                LineField::GammaAir,
                LineField::NAir,
                LineField::DeltaAir,
            ]
            .map(|field| LineParam::scale(field, 0..lines.len()));
            // Five lines spaced through the list (sorted by ν₀, so these are spread over the band).
            let sparse: Vec<LineParam> = (0..5)
                .map(|k| LineParam::single(k * lines.len() / 5 + 97, LineField::SRef))
                .collect();
            for (row, states, params, conditions) in [
                ("s_ref_per_line", &[][..], &per_line[..], &conditions[..1]),
                ("gamma_air_scale", &[][..], &scale[..], &conditions[..]),
                (
                    "jacobian_s_ref_sparse",
                    &STATES[..],
                    &sparse[..],
                    &conditions[..],
                ),
                (
                    "jacobian_four_scales",
                    &STATES[..],
                    &scales[..],
                    &conditions[..],
                ),
            ] {
                let layout = lbl.line_jacobian_layout(&grid, params).unwrap();
                let mut line_jac = vec![0.0; layout.values_len(conditions.len()).unwrap()];
                let m = grid.len() * conditions.len();
                let derivatives = Derivatives::new(states, params);
                group.throughput(Throughput::Elements(m as u64));
                group.bench_function(format!("{name}/{row}/{threads}t"), |b| {
                    b.iter(|| {
                        lbl.cross_section_jacobian(
                            &grid,
                            conditions,
                            derivatives,
                            &mut out[..m],
                            &mut jac[..states.len() * m],
                            &mut line_jac,
                            Some(pool),
                        )
                        .unwrap();
                        black_box((&mut out, &mut jac, &mut line_jac));
                    })
                });
            }
            group.throughput(Throughput::Elements(n as u64));
        }
    }
    group.finish();
}

criterion_group!(benches, bench_engine);
criterion_main!(benches);
