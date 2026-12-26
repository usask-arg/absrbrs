//! The wing of a line as a series about a point c near its centre: Σ aₙ (H/D)ⁿ with D = ν − c and a
//! length H that is about the distance of the line from c. The lines near c then share one series,
//! which costs no more than one line to evaluate (`engine::wings`).
//!
//! With t normal of variance 1/2, w(z) = (i/√π) ⟨1/(z − t)⟩ up to a term that falls like exp(−x²),
//! so w = (iσ_D/√π) ⟨1/(ν − s)⟩ and w′ = −(iσ_D²/√π) ⟨1/(ν − s)²⟩ with s = ν₀′ − iγ + σ_D t. With
//! the moments qₘ = ⟨((s − c)/H)ᵐ⟩,
//!
//! ⟨1/(ν − s)⟩ = Σ qₘ (H/D)ᵐ⁺¹/H and ⟨1/(ν − s)²⟩ = Σ (m + 1) qₘ (H/D)ᵐ⁺²/H²,
//!
//! where qₘ₊₁ = u qₘ + m v qₘ₋₁, u = (ν₀′ − c − iγ)/H and v = σ_D²/2H². It converges where D is
//! larger than
//! |s − c|.
//!
//! A pedestal is a constant, and a taper a polynomial in D that multiplies the series: they need
//! the powers (H/D)⁰ to (H/D)⁻³ too.

use super::mixing::Taper;
use super::{Coefficients, LineProfile, MixedCoefficients, MixedProfile};
use crate::faddeeva::FRAC_1_SQRT_PI;
use crate::faddeeva::composite::fma;

/// The index of (H/D)⁰ in a series: the coefficient of (H/D)ⁿ is at `CONSTANT` + n, from n = −3.
pub(crate) const CONSTANT: usize = 3;

/// The coefficients of (H/D)⁻³ to (H/D)^(K − 4).
pub(crate) type Series<const K: usize> = [f64; K];

/// The point c and the length H of a series, cm⁻¹.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Origin {
    pub at: f64,
    pub length: f64,
}

/// Re and Im of the moments: qₘ at the index of (H/D)ᵐ⁺¹, its place in the series of w.
struct Moments<const K: usize> {
    re: Series<K>,
    im: Series<K>,
    /// (ν₀′ − c)/H and σ_D/H.
    offset: f64,
    width: f64,
}

impl<const K: usize> Moments<K> {
    #[inline(always)]
    fn new(p: &LineProfile, origin: Origin) -> Moments<K> {
        let scale = 1.0 / origin.length;
        let width = scale / p.inv_width;
        let offset = ((p.nu0 - origin.at) + p.shift) * scale;
        let (a, b) = (offset, -p.y * width);
        let v = 0.5 * width * width;
        let mut q = Moments {
            re: [0.0; K],
            im: [0.0; K],
            offset,
            width,
        };
        let first = CONSTANT + 1;
        q.re[first] = 1.0;
        (q.re[first + 1], q.im[first + 1]) = (a, b);
        for i in first + 2..K {
            let mv = (i - first - 1) as f64 * v;
            q.re[i] = fma(a, q.re[i - 1], fma(-b, q.im[i - 1], mv * q.re[i - 2]));
            q.im[i] = fma(a, q.im[i - 1], fma(b, q.re[i - 1], mv * q.im[i - 2]));
        }
        q
    }

    /// The factor of K = −(σ_D/√π H) Im q and of L = (σ_D/√π H) Re q.
    #[inline(always)]
    fn factor(&self) -> f64 {
        FRAC_1_SQRT_PI * self.width
    }

    /// The series of w′ from `q`, one of the parts of the moments: Σ (σ_D²/√π H²) (m + 1) qₘ
    /// (H/D)ᵐ⁺². K_x is that of Im q and K_y that of Re q.
    #[inline(always)]
    fn slope(&self, q: &Series<K>) -> Series<K> {
        let factor = self.factor() * self.width;
        let mut s = [0.0; K];
        for i in CONSTANT + 2..K {
            s[i] = factor * (i - CONSTANT - 1) as f64 * q[i - 1];
        }
        s
    }

    /// x times a series of w′: x = (D/H − (ν₀′ − c)/H) H/σ_D. Its last term is dropped.
    #[inline(always)]
    fn times_x(&self, s: &Series<K>) -> Series<K> {
        let inverse = 1.0 / self.width;
        let mut t = [0.0; K];
        for i in 0..K - 1 {
            t[i] = inverse * fma(-self.offset, s[i], s[i + 1]);
        }
        t
    }
}

/// Adds the σ of the line `p` to the first of `series`, and its derivatives with the coefficients
/// `coefficients` to the others. σ is the same, bitwise, for any N.
#[inline]
pub(crate) fn add_wing<const K: usize, const N: usize>(
    p: &LineProfile,
    coefficients: &[Coefficients; N],
    origin: Origin,
    series: &mut [Series<K>],
) {
    let q = Moments::<K>::new(p, origin);
    let factor = -p.amplitude * q.factor();
    let Some((sigma, rows)) = series.split_first_mut() else {
        return;
    };
    for (s, im) in sigma.iter_mut().zip(&q.im) {
        *s = fma(factor, *im, *s);
    }
    if N > 0 {
        let parts = parts(&q);
        for (row, c) in rows.iter_mut().zip(coefficients) {
            for (i, s) in row.iter_mut().enumerate() {
                *s += c.dot(&[parts[0][i], parts[1][i], parts[2][i], parts[3][i]]);
            }
        }
    }
}

/// The adjoint sums of the line `p` ([`super::adjoint_sums`]) over what a series serves: `g` is the
/// sum of the weights there times each power of H/D.
#[inline]
pub(crate) fn wing_adjoint_sums<const K: usize>(
    p: &LineProfile,
    origin: Origin,
    g: &Series<K>,
) -> [f64; 4] {
    parts(&Moments::<K>::new(p, origin)).map(|part| dot(&part, g))
}

/// The series of K, K_x, x K_x and K_y, what the adjoint sums are made of.
#[inline(always)]
fn parts<const K: usize>(q: &Moments<K>) -> [Series<K>; 4] {
    let factor = -q.factor();
    let k_x = q.slope(&q.im);
    [
        q.im.map(|im| factor * im),
        k_x,
        q.times_x(&k_x),
        q.slope(&q.re),
    ]
}

#[inline(always)]
fn dot<const K: usize>(a: &Series<K>, b: &Series<K>) -> f64 {
    a.iter().zip(b).fold(0.0, |sum, (a, b)| fma(*a, *b, sum))
}

/// The taper T as a polynomial in D/H, lowest power first, for a line at the offset `offset` = (ν₀′
/// − c)/H.
fn taper<const K: usize>(p: &MixedProfile, q: &Moments<K>) -> Option<[f64; 5]> {
    let (scale, squared) = match p.taper? {
        Taper::Linear(scale) => (scale, false),
        Taper::Squared(scale) => (scale, true),
    };
    // u² = `scale` x² = ω (D/H − offset)².
    let omega = scale / (q.width * q.width);
    let t = [
        1.0 - omega * q.offset * q.offset,
        2.0 * omega * q.offset,
        -omega,
    ];
    Some(if squared {
        [
            t[0] * t[0],
            2.0 * t[0] * t[1],
            2.0 * t[0] * t[2] + t[1] * t[1],
            2.0 * t[1] * t[2],
            t[2] * t[2],
        ]
    } else {
        [t[0], t[1], t[2], 0.0, 0.0]
    })
}

/// The series `s` times the polynomial `t` in D/H. The powers of a line's own series start at
/// (H/D)¹, so all of the product's are kept.
#[inline(always)]
fn times<const K: usize>(s: &Series<K>, t: &[f64; 5]) -> Series<K> {
    std::array::from_fn(|i| {
        let mut sum = 0.0;
        for (k, t) in t.iter().enumerate() {
            if i + k < K {
                sum = fma(*t, s[i + k], sum);
            }
        }
        sum
    })
}

/// Adds the σ of the line `p`, with its mixing and its taper, to the first of `series`, and its
/// derivatives with the coefficients `coefficients` to the others. σ is the same, bitwise, for any
/// N.
#[inline]
pub(crate) fn add_mixed_wing<const K: usize, const N: usize>(
    p: &MixedProfile,
    coefficients: &[MixedCoefficients; N],
    origin: Origin,
    series: &mut [Series<K>],
) {
    let q = Moments::<K>::new(&p.line, origin);
    let taper = taper(p, &q);
    let [r, m] = p.amplitudes.map(|a| a * q.factor());
    let mut f: Series<K> = std::array::from_fn(|i| fma(m, q.re[i], -r * q.im[i]));
    if let Some(t) = &taper {
        f = times(&f, t);
    }
    let Some((sigma, rows)) = series.split_first_mut() else {
        return;
    };
    for (s, f) in sigma.iter_mut().zip(f) {
        *s += f;
    }
    if N > 0 {
        let parts = mixed_parts(p, &q, taper);
        for (row, c) in rows.iter_mut().zip(coefficients) {
            for (i, s) in row.iter_mut().enumerate() {
                *s += c.dot(&std::array::from_fn(|k| parts[k][i]));
            }
        }
    }
}

/// The adjoint sums of the line `p` ([`super::mixed_adjoint_sums`]) over what a series serves, as
/// [`wing_adjoint_sums`].
#[inline]
pub(crate) fn mixed_wing_adjoint_sums<const K: usize>(
    p: &MixedProfile,
    origin: Origin,
    g: &Series<K>,
) -> [f64; 7] {
    let q = Moments::<K>::new(&p.line, origin);
    mixed_parts(p, &q, taper(p, &q)).map(|part| dot(&part, g))
}

/// The series that make up the adjoint sums: K, L, K_x, x K_x, K_y and x K_y, with a taper times T,
/// and F ∂T/∂x.
#[inline(always)]
fn mixed_parts<const K: usize>(
    p: &MixedProfile,
    q: &Moments<K>,
    taper: Option<[f64; 5]>,
) -> [Series<K>; 7] {
    let factor = q.factor();
    let (k, l) = (q.im.map(|im| -factor * im), q.re.map(|re| factor * re));
    let (k_x, k_y) = (q.slope(&q.im), q.slope(&q.re));
    let (x_k_x, x_k_y) = (q.times_x(&k_x), q.times_x(&k_y));
    let mut parts = [k, l, k_x, x_k_x, k_y, x_k_y, [0.0; K]];
    if let Some(t) = taper {
        let f: Series<K> = std::array::from_fn(|i| p.r * k[i] + p.m * l[i]);
        // ∂T/∂x = (σ_D/H) ∂T/∂(D/H).
        let slope = [t[1], 2.0 * t[2], 3.0 * t[3], 4.0 * t[4], 0.0].map(|s| s * q.width);
        for part in &mut parts[..6] {
            *part = times(part, &t);
        }
        parts[6] = times(&f, &slope);
    }
    parts
}
