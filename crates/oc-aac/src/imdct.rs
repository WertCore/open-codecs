//! Inverse MDCT, AAC window generation and the analysis/synthesis helpers.
//!
//! The transform is a direct DCT-IV followed by the standard odd/even extension
//! that turns `M` coefficients into `2M` time samples.  The cosine matrix is
//! built once per transform size, which keeps the code simple and avoids a
//! hand-rolled FFT while remaining fast enough for offline decoding.

use std::f64::consts::PI;
use std::sync::OnceLock;

const LONG: usize = 1024;
const SHORT: usize = 128;

/// AAC's fixed inverse-transform normalisation.  The dequantised spectrum is
/// scaled by the encoder so that this constant produces full-scale PCM.
const IMDCT_SCALE_LONG: f32 = 1.0 / (LONG as f32 * 32768.0);
const IMDCT_SCALE_SHORT: f32 = 1.0 / (SHORT as f32 * 32768.0);

fn dct4_table(m: usize) -> &'static [f32] {
    static LONG_TAB: OnceLock<Vec<f32>> = OnceLock::new();
    static SHORT_TAB: OnceLock<Vec<f32>> = OnceLock::new();
    if m == LONG {
        LONG_TAB.get_or_init(|| build_dct4(m))
    } else {
        SHORT_TAB.get_or_init(|| build_dct4(m))
    }
}

fn build_dct4(m: usize) -> Vec<f32> {
    let mut t = vec![0f32; m * m];
    for mi in 0..m {
        for k in 0..m {
            let v = (PI / m as f64 * (mi as f64 + 0.5) * (k as f64 + 0.5)).cos();
            t[mi * m + k] = v as f32;
        }
    }
    t
}

fn dct4(input: &[f32], m: usize, y: &mut [f32]) {
    let tab = dct4_table(m);
    for mi in 0..m {
        let row = &tab[mi * m..mi * m + m];
        let mut acc = 0f32;
        for k in 0..m {
            acc += input[k] * row[k];
        }
        y[mi] = acc;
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
    dct4(input, LONG, &mut y);
    expand(&y, LONG, out, IMDCT_SCALE_LONG);
}

/// IMDCT of 128 coefficients into 256 time samples (unwindowed).
pub fn imdct_short(input: &[f32], out: &mut [f32]) {
    let mut y = [0f32; SHORT];
    dct4(input, SHORT, &mut y);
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
