//! A table at a higher pressure than it was measured at: its convolution with a Lorentzian.

use std::f64::consts::PI;
use std::sync::OnceLock;

use crate::continuum::piecewise::Piecewise;

/// The base-2 logarithm of the most steps of the even grid on which an uneven table is convolved.
const LOG_MAX_STEPS: u32 = 18;
const MAX_STEPS: usize = 1 << LOG_MAX_STEPS;

/// The cosine transform of a table, with which it can be convolved with Lorentzians of any width.
///
/// Beyond its ends the table is continued by its mirror images: nothing is known about the
/// absorption there, and a table that ended in zeros would lose some of its own through the ends.
/// The mirror at the upper end is followed by one at the next power of two of steps, for the fast
/// Fourier transform.
#[derive(Debug)]
pub(super) struct Spectrum {
    first: f64,
    step: f64,
    /// Whether the points of the table are those of the even grid.
    even: bool,
    /// Of cos(πkj/m) at the step j, for k = 0 to m.
    coefficients: Vec<f64>,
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
        let mut coefficients: Vec<f64> = (0..=m).map(mirrored).collect();
        cosine_sums(&mut coefficients, &mut vec![0.0; m + 1]);
        for c in &mut coefficients {
            *c /= (2 * m) as f64;
        }
        Spectrum {
            first,
            step,
            even,
            coefficients,
        }
    }

    /// The table `y` at `x`, of which this is the transform, after the convolution with a
    /// Lorentzian of half width `width` ≥ 0.
    pub fn broadened(&self, x: &[f64], y: &[f64], width: f64) -> Broadened {
        // The change of the table, so that an uneven one is itself at width 0, and its derivative
        // per step.
        let m = self.coefficients.len() - 1;
        let (mut change, mut by_step) = (vec![0.0; m + 1], vec![0.0; m + 1]);
        for (k, c) in self.coefficients.iter().enumerate() {
            // The transform of the Lorentzian is exp(−width κ), and that of the step's unit is 1.
            let per_step = PI * k as f64 / m as f64;
            let factor = (-width / self.step * per_step).exp_m1();
            change[k] = c * factor;
            by_step[k] = -c * per_step * (factor + 1.0);
        }
        cosine_sums(&mut change, &mut by_step);
        let at = |z: &[f64], i: usize| {
            if self.even {
                return z[i];
            }
            let position = (x[i] - self.first) / self.step;
            let j = (position as usize).min(m - 1);
            z[j] + (z[j + 1] - z[j]) * (position - j as f64)
        };
        let points = 0..x.len();
        Broadened {
            values: if width == 0.0 {
                y.to_vec()
            } else {
                points.clone().map(|i| y[i] + at(&change, i)).collect()
            },
            by_width: points.map(|i| at(&by_step, i) / self.step).collect(),
        }
    }
}

/// x_0 + (−1)^k x_m + 2 Σ x_j cos(πjk/m) over 0 < j < m, for k = 0 to m, in place of each of the
/// two sequences of m + 1 numbers, m a power of two.
///
/// With M = m/2, the sums at the even k are those of the M + 1 numbers x_j + x_{m−j}. For the odd
/// ones, v_j = x_j − x_{m−j} and ω = exp(−πi/2M), the Fourier transform of the M numbers ω^j (v_j +
/// i v_{M−j}), of which the first is v_0, is the sums at k = 1, 5, 9, …, and then those at …, 11,
/// 7, 3. It is one transform for both sequences, as the real and the imaginary part of one.
fn cosine_sums(a: &mut [f64], b: &mut [f64]) {
    let mut m = a.len() - 1;
    let twiddles = Twiddles::of(m);
    let (mut x, mut y) = (a.to_vec(), b.to_vec());
    let (mut re, mut im) = (vec![0.0; m / 2], vec![0.0; m / 2]);
    // `x` and `y` are folded until there is one step.
    let mut stride = 1;
    while m > 1 {
        let half = m / 2;
        let (re, im) = (&mut re[..half], &mut im[..half]);
        let (cos, sin) = twiddles.of_half(m);
        (re[0], im[0]) = (x[0] - x[m], y[0] - y[m]);
        for j in 1..half {
            let v = |x: &[f64]| (x[j] - x[m - j], x[half - j] - x[half + j]);
            let ((x, x_i), (y, y_i)) = (v(&x), v(&y));
            let (r, i) = (x - y_i, y + x_i);
            (re[j], im[j]) = (r * cos[j] - i * sin[j], r * sin[j] + i * cos[j]);
        }
        twiddles.transform(re, im);
        for k in 0..half {
            let from = if k % 2 == 0 { k / 2 } else { half - 1 - k / 2 };
            let to = stride * (2 * k + 1);
            (a[to], b[to]) = (re[from], im[from]);
        }
        for j in 0..=half {
            x[j] += x[m - j];
            y[j] += y[m - j];
        }
        stride *= 2;
        m = half;
    }
    (a[0], b[0]) = (x[0] + x[1], y[0] + y[1]);
    (a[stride], b[stride]) = (x[0] - x[1], y[0] - y[1]);
}

/// The factors of the Fourier transforms of up to n points, a power of two.
struct Twiddles {
    /// The real and the imaginary part of exp(−πik/h) for k < h, at h + k, for each power of two h
    /// ≤ n.
    cos: Vec<f64>,
    sin: Vec<f64>,
}

impl Twiddles {
    /// Those for `n` points, which all threads share.
    fn of(n: usize) -> &'static Twiddles {
        const SIZES: usize = usize::BITS as usize;
        static ALL: [OnceLock<Twiddles>; SIZES] = [const { OnceLock::new() }; SIZES];
        ALL[n.trailing_zeros() as usize].get_or_init(|| Twiddles::new(n))
    }

    fn new(n: usize) -> Twiddles {
        let (mut cos, mut sin) = (vec![1.0; 2 * n], vec![0.0; 2 * n]);
        let mut half = 1;
        while half <= n {
            for k in 0..half {
                let (s, c) = (PI * k as f64 / half as f64).sin_cos();
                (cos[half + k], sin[half + k]) = (c, -s);
            }
            half *= 2;
        }
        Twiddles { cos, sin }
    }

    /// The real and the imaginary part of exp(−πik/h) for k < h = `half`.
    fn of_half(&self, half: usize) -> (&[f64], &[f64]) {
        let range = half..2 * half;
        (&self.cos[range.clone()], &self.sin[range])
    }

    /// The Fourier transform Σ z_j exp(−2πijk/n) of the n numbers with the real parts `re` and the
    /// imaginary parts `im` in their place (radix 2, decimation in time).
    fn transform(&self, re: &mut [f64], im: &mut [f64]) {
        let n = re.len();
        debug_assert!(n.is_power_of_two() && n == im.len());
        for i in 0..n {
            // The bits of i in reverse; `n` = 1 has none.
            let j = (i
                .reverse_bits()
                .checked_shr(usize::BITS - n.trailing_zeros()))
            .unwrap_or(0);
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut half = 1;
        while half < n {
            let (cos, sin) = self.of_half(half);
            let blocks = re.chunks_exact_mut(2 * half);
            for (re, im) in blocks.zip(im.chunks_exact_mut(2 * half)) {
                let (a_re, b_re) = re.split_at_mut(half);
                let (a_im, b_im) = im.split_at_mut(half);
                let (a_re, a_im) = (&mut a_re[..half], &mut a_im[..half]);
                let (b_re, b_im) = (&mut b_re[..half], &mut b_im[..half]);
                for k in 0..half {
                    let t_re = b_re[k] * cos[k] - b_im[k] * sin[k];
                    let t_im = b_re[k] * sin[k] + b_im[k] * cos[k];
                    (a_re[k], b_re[k]) = (a_re[k] + t_re, a_re[k] - t_re);
                    (a_im[k], b_im[k]) = (a_im[k] + t_im, a_im[k] - t_im);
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
    fn the_sums_are_those_of_cosines() {
        for m in [1usize, 2, 4, 8, 64] {
            let x: Vec<f64> = (0..=m).map(|i| (1.3 * i as f64).sin()).collect();
            let y: Vec<f64> = (0..=m).map(|i| (0.7 * (i * i) as f64).cos()).collect();
            let (mut a, mut b) = (x.clone(), y.clone());
            cosine_sums(&mut a, &mut b);
            for (x, a) in [(x, a), (y, b)] {
                for (k, a) in a.iter().enumerate() {
                    let cos = |j: usize| (PI * ((j * k) % (2 * m)) as f64 / m as f64).cos();
                    let inner: f64 = (1..m).map(|j| x[j] * cos(j)).sum();
                    let sum = x[0] + cos(m) * x[m] + 2.0 * inner;
                    assert!((a - sum).abs() < 1e-13, "{m} steps, {k}: {a} vs {sum}");
                }
            }
        }
    }

    /// A convolution of Lorentzians is one with the sum of their widths; the derivative is that of
    /// the closed form. The range is wide, for the mirror images to be far away.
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

    /// The integral stays, a constant too, and nothing becomes negative; at width 0 nothing
    /// changes.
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
