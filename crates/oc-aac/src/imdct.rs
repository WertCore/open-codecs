//! Inverse MDCT, AAC window generation and the analysis/synthesis helpers.
//!
//! The transform is a DCT-IV followed by the standard odd/even extension that
//! turns `M` coefficients into `2M` time samples. The DCT-IV is a complex
//! Fourier transform of half its size between two rotations.

use std::f64::consts::PI;
use std::sync::OnceLock;

const LONG: usize = 1024;
const SHORT: usize = 128;

/// AAC's fixed inverse-transform normalisation.  The dequantised spectrum is
/// scaled by the encoder so that this constant produces full-scale PCM.
const IMDCT_SCALE_LONG: f32 = 1.0 / (LONG as f32 * 32768.0);
const IMDCT_SCALE_SHORT: f32 = 1.0 / (SHORT as f32 * 32768.0);

#[derive(Clone, Copy)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    /// `e^(-i * angle)`.
    fn turn(angle: f64) -> Complex {
        Complex { re: angle.cos() as f32, im: -angle.sin() as f32 }
    }

    fn times(self, other: Complex) -> Complex {
        Complex {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
}

/// What a DCT-IV of `m` values needs, for `m` a power of two.
struct Dct4 {
    /// The rotations before and after the Fourier transform, which are alike.
    turns: Vec<Complex>,
    /// Those of its butterflies: one for the first stage, then two, four...
    twiddles: Vec<Complex>,
    /// Where each value goes to begin with.
    order: Vec<u16>,
}

impl Dct4 {
    fn new(m: usize) -> Dct4 {
        let half = m / 2;
        let bits = half.trailing_zeros();
        let turn = |n: usize| Complex::turn(PI * (8 * n + 1) as f64 / (8 * m) as f64);
        let stages = (0..bits).map(|stage| 1 << stage);
        let twiddles = stages.flat_map(|size: usize| {
            (0..size).map(move |k| Complex::turn(PI * k as f64 / size as f64))
        });
        Dct4 {
            turns: (0..half).map(turn).collect(),
            twiddles: twiddles.collect(),
            order: (0..half as u16).map(|n| n.reverse_bits() >> (16 - bits)).collect(),
        }
    }

    fn long() -> &'static Dct4 {
        static LONG_DCT: OnceLock<Dct4> = OnceLock::new();
        LONG_DCT.get_or_init(|| Dct4::new(LONG))
    }

    fn short() -> &'static Dct4 {
        static SHORT_DCT: OnceLock<Dct4> = OnceLock::new();
        SHORT_DCT.get_or_init(|| Dct4::new(SHORT))
    }

    fn run(&self, input: &[f32], y: &mut [f32]) {
        let half = self.turns.len();
        let m = 2 * half;
        let mut values = [Complex { re: 0.0, im: 0.0 }; LONG / 2];
        let values = &mut values[..half];
        for ((n, &turn), &to) in self.turns.iter().enumerate().zip(&self.order) {
            let value = Complex { re: input[2 * n], im: input[m - 1 - 2 * n] };
            values[usize::from(to)] = value.times(turn);
        }
        let mut size = 1;
        while size < half {
            let twiddles = &self.twiddles[size - 1..2 * size - 1];
            for block in values.chunks_exact_mut(2 * size) {
                let (low, high) = block.split_at_mut(size);
                for ((a, b), &twiddle) in low.iter_mut().zip(high).zip(twiddles) {
                    let (x, t) = (*a, b.times(twiddle));
                    *a = Complex { re: x.re + t.re, im: x.im + t.im };
                    *b = Complex { re: x.re - t.re, im: x.im - t.im };
                }
            }
            size *= 2;
        }
        for (n, (value, &turn)) in values.iter().zip(&self.turns).enumerate() {
            let value = value.times(turn);
            y[2 * n] = value.re;
            y[m - 1 - 2 * n] = -value.im;
        }
    }
}

fn expand(y: &[f32], m: usize, out: &mut [f32], scale: f32) {
    let n2 = 2 * m;
    for n in 0..n2 {
        let mm = n + m / 2;
        let m0 = mm % n2;
        let period = (mm - m0) / n2;
        let mut d = if m0 < m {
            y[m0]
        } else {
            -y[n2 - 1 - m0]
        };
        if period & 1 == 1 {
            d = -d;
        }
        out[n] = d * scale;
    }
}

/// IMDCT of 1024 coefficients into 2048 time samples (unwindowed).
pub fn imdct_long(input: &[f32], out: &mut [f32]) {
    let mut y = [0f32; LONG];
    Dct4::long().run(input, &mut y);
    expand(&y, LONG, out, IMDCT_SCALE_LONG);
}

/// IMDCT of 128 coefficients into 256 time samples (unwindowed).
pub fn imdct_short(input: &[f32], out: &mut [f32]) {
    let mut y = [0f32; SHORT];
    Dct4::short().run(input, &mut y);
    expand(&y, SHORT, out, IMDCT_SCALE_SHORT);
}

/// Modified Bessel function of the first kind, order zero.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let mut k = 1.0f64;
    loop {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
        k += 1.0;
        if k > 200.0 {
            break;
        }
    }
    sum
}

/// First half (ascending) of a Kaiser-Bessel derived window of length `2*m`.
fn kbd_ascending(m: usize, alpha: f64) -> Vec<f32> {
    let n = m;
    let alpha2 = 4.0 * (alpha * PI / n as f64) * (alpha * PI / n as f64);
    let mut temp = vec![0.0f64; n / 2 + 1];
    let mut scale = 0.0f64;
    for i in 0..=n / 2 {
        let tmp = i as f64 * (n - i) as f64 * alpha2;
        temp[i] = bessel_i0(tmp.sqrt());
        scale += temp[i] * if i != 0 && i < n / 2 { 2.0 } else { 1.0 };
    }
    scale = 1.0 / (scale + 1.0);
    let mut out = vec![0f32; n];
    let mut sum = 0.0f64;
    for i in 0..=n / 2 {
        sum += temp[i];
        out[i] = (sum * scale).sqrt() as f32;
    }
    for i in n / 2 + 1..n {
        sum += temp[n - i];
        out[i] = (sum * scale).sqrt() as f32;
    }
    out
}

fn sine_ascending(m: usize) -> Vec<f32> {
    (0..m)
        .map(|i| (PI / (2.0 * m as f64) * (i as f64 + 0.5)).sin() as f32)
        .collect()
}

pub fn window_long(shape: bool) -> &'static [f32] {
    static SINE: OnceLock<Vec<f32>> = OnceLock::new();
    static KBD: OnceLock<Vec<f32>> = OnceLock::new();
    if shape {
        KBD.get_or_init(|| kbd_ascending(LONG, 4.0))
    } else {
        SINE.get_or_init(|| sine_ascending(LONG))
    }
}

pub fn window_short(shape: bool) -> &'static [f32] {
    static SINE: OnceLock<Vec<f32>> = OnceLock::new();
    static KBD: OnceLock<Vec<f32>> = OnceLock::new();
    if shape {
        KBD.get_or_init(|| kbd_ascending(SHORT, 6.0))
    } else {
        SINE.get_or_init(|| sine_ascending(SHORT))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_transform_is_a_dct_iv() {
        for m in [SHORT, LONG] {
            let mut state = 1u32;
            let input: Vec<f32> = (0..m)
                .map(|_| {
                    state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    (state >> 16) as f32 / 32768.0 - 1.0
                })
                .collect();
            let mut fast = vec![0.0; m];
            Dct4::new(m).run(&input, &mut fast);
            for (k, fast) in fast.iter().enumerate() {
                let angle = |n: usize| PI / m as f64 * (n as f64 + 0.5) * (k as f64 + 0.5);
                let terms = input.iter().enumerate();
                let exact: f64 = terms.map(|(n, &x)| f64::from(x) * angle(n).cos()).sum();
                let off = (f64::from(*fast) - exact).abs();
                assert!(off < 1e-4, "{m}: value {k} is off by {off}");
            }
        }
    }
}
