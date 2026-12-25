//! A table at a higher pressure than it was measured at: its convolution with a Lorentzian.

use std::f64::consts::PI;

use num_complex::Complex64;

use crate::continuum::piecewise::Piecewise;

/// The most steps of the even grid on which an uneven table is convolved.
const MAX_STEPS: usize = 1 << 18;

/// The cosine transform of a table, with which it can be convolved with Lorentzians of any width.
///
/// Beyond its ends the table is continued by its mirror images: nothing is known about the
/// absorption there, and a table that ended in zeros would lose some of its own through the ends.
/// The mirror at the upper end is followed by one at the next power of two of steps, for the fast
/// Fourier transform.
pub(super) struct Spectrum {
    first: f64,
    step: f64,
    /// Whether the points of the table are those of the even grid.
    even: bool,
    /// Of cos(πkj/m) at the step j, for k = 0 to m.
    coefficients: Vec<f64>,
    fft: Fft,
}

/// A table after the convolution, at the wavenumbers of the table.
pub(super) struct Broadened {
    pub values: Vec<f64>,
    /// The derivatives with respect to the half width.
    pub by_width: Vec<f64>,
}

impl Spectrum {
    /// The transform of the table `y` at `x`, which
    /// [`check_table`](crate::continuum::piecewise::check_table) accepts.
    pub fn new(x: &[f64], y: &[f64]) -> Spectrum {
        let (first, range) = (x[0], x[x.len() - 1] - x[0]);
        let mut steps = x.len() - 1;
        let mut step = range / steps as f64;
        let even = x
            .iter()
            .enumerate()
            .all(|(i, v)| (v - (first + i as f64 * step)).abs() <= 0.01 * step);
        let mut resampled = Vec::new();
        if !even {
            let smallest = x.windows(2).map(|w| w[1] - w[0]).fold(range, f64::min);
            steps = (range / smallest).ceil().min(MAX_STEPS as f64) as usize;
            step = range / steps as f64;
            let mut table = Piecewise::new(x, y);
            let at = |i: usize| (first + i as f64 * step).min(x[x.len() - 1]);
            resampled = (0..=steps).map(|i| table.read(at(i))).collect();
        }
        let y = if even { y } else { &resampled };
        let m = steps.next_power_of_two();
        let mirrored = |j: usize| if j <= steps { y[j] } else { y[2 * steps - j] };
        let mut z: Vec<Complex64> = (0..2 * m)
            .map(|j| Complex64::new(mirrored(j.min(2 * m - j)), 0.0))
            .collect();
        let fft = Fft::new(2 * m);
        fft.run(&mut z);
        let coefficients = z[..=m].iter().map(|c| c.re / (2 * m) as f64).collect();
        Spectrum {
            first,
            step,
            even,
            coefficients,
            fft,
        }
    }

    /// The table `y` at `x`, of which this is the transform, after the convolution with a Lorentzian
    /// of half width `width` ≥ 0.
    pub fn broadened(&self, x: &[f64], y: &[f64], width: f64) -> Broadened {
        // The change of the table, so that an uneven one is itself at width 0, and its derivative per
        // step. Both are even in k, so their transforms are real, and one complex transform gives both.
        let m = self.coefficients.len() - 1;
        let mut z = vec![Complex64::default(); 2 * m];
        for (k, c) in self.coefficients.iter().enumerate() {
            // The transform of the Lorentzian is exp(−width κ), and that of the step's unit is 1.
            let per_step = PI * k as f64 / m as f64;
            let change = (-width / self.step * per_step).exp_m1();
            let value = Complex64::new(c * change, -c * per_step * (change + 1.0));
            z[k] = value;
            z[(2 * m - k) % (2 * m)] = value;
        }
        self.fft.run(&mut z);
        let at = |i: usize| {
            if self.even {
                return z[i];
            }
            let position = (x[i] - self.first) / self.step;
            let j = (position as usize).min(m - 1);
            z[j] + (z[j + 1] - z[j]) * (position - j as f64)
        };
        let points = || (0..x.len()).map(at);
        Broadened {
            values: if width == 0.0 {
                y.to_vec()
            } else {
                y.iter().zip(points()).map(|(y, z)| y + z.re).collect()
            },
            by_width: points().map(|z| z.im / self.step).collect(),
        }
    }
}

/// The discrete Fourier transform of a power of two of points, not normalised (radix 2, decimation in
/// time).
struct Fft {
    /// exp(−2πik/n) for k < n/2.
    twiddles: Vec<Complex64>,
}

impl Fft {
    /// For `n` ≥ 2 points, a power of two.
    fn new(n: usize) -> Fft {
        let twiddle = |k: usize| Complex64::cis(-2.0 * PI * k as f64 / n as f64);
        Fft {
            twiddles: (0..n / 2).map(twiddle).collect(),
        }
    }

    fn run(&self, z: &mut [Complex64]) {
        let n = z.len();
        debug_assert_eq!(n, 2 * self.twiddles.len());
        let unused = usize::BITS - n.trailing_zeros();
        for i in 0..n {
            let j = i.reverse_bits() >> unused;
            if i < j {
                z.swap(i, j);
            }
        }
        let mut half = 1;
        while half < n {
            let stride = n / (2 * half);
            for block in z.chunks_exact_mut(2 * half) {
                let (low, high) = block.split_at_mut(half);
                let twiddles = self.twiddles.iter().step_by(stride);
                for ((a, b), w) in low.iter_mut().zip(high).zip(twiddles) {
                    let t = *b * w;
                    (*a, *b) = (*a + t, *a - t);
                }
            }
            half *= 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_transform_is_the_sum() {
        for n in [2usize, 4, 8, 64] {
            let x: Vec<Complex64> = (0..n)
                .map(|i| Complex64::new((1.3 * i as f64).sin(), (0.7 * (i * i) as f64).cos()))
                .collect();
            let mut z = x.clone();
            Fft::new(n).run(&mut z);
            for (k, z) in z.iter().enumerate() {
                let sum: Complex64 = (x.iter().enumerate())
                    .map(|(j, x)| x * Complex64::cis(-2.0 * PI * ((j * k) % n) as f64 / n as f64))
                    .sum();
                assert!((z - sum).norm() < 1e-13, "{n} points, {k}: {z} vs {sum}");
            }
        }
    }

    /// A convolution of Lorentzians is one with the sum of their widths; the derivative is that of the
    /// closed form. The range is wide, for the mirror images to be far away.
    #[test]
    fn a_lorentzian_becomes_a_wider_one() {
        let l = |nu: f64, w: f64| w / (PI * (nu * nu + w * w));
        let by_width = |nu: f64, w: f64| (nu * nu - w * w) / (PI * (nu * nu + w * w).powi(2));
        let even: Vec<f64> = (0..=30_000).map(|i| -150.0 + 0.01 * f64::from(i)).collect();
        // Steps from 0.006 to 0.026.
        let uneven: Vec<f64> = (0..=20_000)
            .map(|i| f64::from(i - 10_000) / 1e4)
            .map(|s| 60.0 * s + 100.0 * s * s * s)
            .collect();
        for (x, tolerance) in [(even, 2e-4), (uneven, 5e-4)] {
            let y: Vec<f64> = x.iter().map(|&nu| l(nu, 0.05)).collect();
            let spectrum = Spectrum::new(&x, &y);
            for width in [0.004, 0.05, 0.4] {
                let b = spectrum.broadened(&x, &y, width);
                let w = 0.05 + width;
                for (i, &nu) in x.iter().enumerate().filter(|(_, nu)| nu.abs() < 20.0) {
                    let peak = l(0.0, w);
                    assert!((b.values[i] - l(nu, w)).abs() < tolerance * peak, "{nu}");
                    let (got, expected) = (b.by_width[i], by_width(nu, w));
                    assert!((got - expected).abs() < 5.0 * tolerance * peak / w, "{nu}");
                }
            }
        }
    }

    /// The integral stays, a constant too, and nothing becomes negative; at width 0 nothing changes.
    #[test]
    fn it_only_moves_the_absorption() {
        for n in [2usize, 3, 5, 17, 100, 129] {
            let x: Vec<f64> = (0..n).map(|i| 800.0 + 0.02 * i as f64).collect();
            let flat = Spectrum::new(&x, &vec![3.0; n]).broadened(&x, &vec![3.0; n], 0.1);
            assert!(flat.values.iter().all(|v| (v - 3.0).abs() < 1e-14));
            assert!(flat.by_width.iter().all(|v| v.abs() < 1e-11));
            let mut y = vec![0.0; n];
            y[n / 3] = 1.0;
            let spectrum = Spectrum::new(&x, &y);
            assert_eq!(spectrum.broadened(&x, &y, 0.0).values, y);
            for width in [1e-9, 0.003, 0.1, 5.0, 1e200] {
                let b = spectrum.broadened(&x, &y, width);
                assert!(b.values.iter().all(|&v| v > -1e-15), "{n}, {width}");
                assert!(b.by_width.iter().all(|v| v.is_finite()));
            }
            if (n - 1).is_power_of_two() {
                // Then the mirrors are at the two ends exactly.
                let integral = |v: &[f64]| v.iter().sum::<f64>() - 0.5 * (v[0] + v[n - 1]);
                let b = spectrum.broadened(&x, &y, 0.1);
                assert!((integral(&b.values) - integral(&y)).abs() < 1e-14, "{n}");
            }
        }
    }
}
