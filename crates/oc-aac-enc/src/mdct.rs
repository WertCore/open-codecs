//! The forward transform of ISO/IEC 14496-3, 4.6.11.3: windows, and an MDCT by way
//! of a Fourier transform of a quarter of its length.

use std::f64::consts::PI;
use std::sync::OnceLock;

use crate::Sequence;

/// Spectral values are for samples of 16 bits.
const SCALE: f32 = 2.0 * 32768.0;

struct Plan {
    /// Length of the window.
    n: usize,
    /// Rotations before and after the Fourier transform.
    turns: Vec<[f32; 2]>,
    twiddles: Vec<[f32; 2]>,
}

impl Plan {
    fn new(n: usize) -> Plan {
        let quarter = n / 4;
        let turn = |angle: f64| [angle.cos() as f32, angle.sin() as f32];
        Plan {
            n,
            turns: (0..quarter).map(|k| turn(-2.0 * PI * (k as f64 + 0.125) / n as f64)).collect(),
            twiddles: (0..quarter / 2).map(|k| turn(-2.0 * PI * k as f64 / quarter as f64)).collect(),
        }
    }

    fn of(n: usize) -> &'static Plan {
        static LONG: OnceLock<Plan> = OnceLock::new();
        static SHORT: OnceLock<Plan> = OnceLock::new();
        if n == 2048 {
            LONG.get_or_init(|| Plan::new(2048))
        } else {
            SHORT.get_or_init(|| Plan::new(256))
        }
    }

    /// `n` windowed samples to `n / 2` values.
    fn run(&self, input: &[f32], out: &mut [f32]) {
        let n = self.n;
        let (half, quarter) = (n / 2, n / 4);
        // The window folds to half of its length: x = (a, b, c, d) becomes
        // (-c reversed - d, a - b reversed), of which a DCT-IV is taken.
        let mut folded = [0f32; 1024];
        for i in 0..quarter {
            folded[i] = -input[3 * quarter - 1 - i] - input[3 * quarter + i];
            folded[quarter + i] = input[i] - input[half - 1 - i];
        }
        let mut z = [[0f32; 2]; 512];
        let z = &mut z[..quarter];
        for (k, (z, &turn)) in z.iter_mut().zip(&self.turns).enumerate() {
            *z = times([folded[2 * k], folded[half - 1 - 2 * k]], turn);
        }
        self.fourier(z);
        for (k, (&z, &turn)) in z.iter().zip(&self.turns).enumerate() {
            let [re, im] = times(z, turn);
            out[2 * k] = re * SCALE;
            out[half - 1 - 2 * k] = -im * SCALE;
        }
    }

    fn fourier(&self, z: &mut [[f32; 2]]) {
        let n = z.len();
        let bits = n.trailing_zeros();
        for i in 0..n {
            let j = i.reverse_bits() >> (usize::BITS - bits);
            if i < j {
                z.swap(i, j);
            }
        }
        let mut size = 1;
        while size < n {
            let step = n / (2 * size);
            for block in z.chunks_exact_mut(2 * size) {
                let (low, high) = block.split_at_mut(size);
                for (k, (a, b)) in low.iter_mut().zip(high).enumerate() {
                    let t = times(*b, self.twiddles[k * step]);
                    *b = [a[0] - t[0], a[1] - t[1]];
                    *a = [a[0] + t[0], a[1] + t[1]];
                }
            }
            size *= 2;
        }
    }
}

fn times(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// The rising half of a window of `2 * n` samples: sine, or Kaiser-Bessel derived.
pub fn slope(n: usize, kaiser: bool) -> &'static [f32] {
    static SLOPES: [OnceLock<Vec<f32>>; 4] =
        [OnceLock::new(), OnceLock::new(), OnceLock::new(), OnceLock::new()];
    SLOPES[(n == 128) as usize * 2 + kaiser as usize].get_or_init(|| {
        if !kaiser {
            return (0..n).map(|i| (PI / (2 * n) as f64 * (i as f64 + 0.5)).sin() as f32).collect();
        }
        let alpha = if n == 128 { 6.0 } else { 4.0 };
        let bessel = |x: f64| {
            let (mut sum, mut term) = (1.0, 1.0);
            for k in 1..60 {
                term *= (x / 2.0 / k as f64).powi(2);
                sum += term;
            }
            sum
        };
        let value = |i: usize| bessel(PI * alpha * (1.0 - (2.0 * i as f64 / n as f64 - 1.0).powi(2)).max(0.0).sqrt());
        let all: f64 = (0..=n).map(value).sum();
        let mut sum = 0.0;
        (0..n)
            .map(|i| {
                sum += value(i);
                (sum / all).sqrt() as f32
            })
            .collect()
    })
}

/// Transforms 2048 samples to 1024 values. For short windows, those of the first
/// window come first. The shapes are those of the frame before and of this one.
pub fn forward(samples: &[f32; 2048], sequence: Sequence, kaiser: [bool; 2], out: &mut [f32; 1024]) {
    let mut windowed = [0f32; 2048];
    if sequence == Sequence::Short {
        for (w, out) in out.chunks_exact_mut(128).enumerate() {
            let from = &samples[448 + 128 * w..][..256];
            let (up, down) = (slope(128, if w == 0 { kaiser[0] } else { kaiser[1] }), slope(128, kaiser[1]));
            for i in 0..128 {
                windowed[i] = from[i] * up[i];
                windowed[255 - i] = from[255 - i] * down[i];
            }
            Plan::of(256).run(&windowed[..256], out);
        }
        return;
    }
    let (left, right) = samples.split_at(1024);
    let half = |from: &dyn Fn(usize) -> f32, short: bool, kaiser: bool, to: &mut dyn FnMut(usize, f32)| {
        for i in 0..1024 {
            let weight = match short {
                false => slope(1024, kaiser)[i],
                true if i < 448 => 0.0,
                true if i < 576 => slope(128, kaiser)[i - 448],
                true => 1.0,
            };
            to(i, from(i) * weight);
        }
    };
    half(&|i| left[i], sequence == Sequence::Stop, kaiser[0], &mut |i, v| windowed[i] = v);
    half(&|i| right[1023 - i], sequence == Sequence::Start, kaiser[1], &mut |i, v| windowed[2047 - i] = v);
    Plan::of(2048).run(&windowed, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_are_those_of_the_definition() {
        let mut state = 5u32;
        for n in [256usize, 2048] {
            let input: Vec<f32> = (0..n)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 16) as f32 / 32768.0 - 1.0
                })
                .collect();
            let mut found = vec![0.0; n / 2];
            Plan::of(n).run(&input, &mut found);
            let start = (n / 2 + 1) as f64 / 2.0;
            for (k, found) in found.iter().enumerate().step_by(7) {
                let angle = |i: usize| 2.0 * PI / n as f64 * (i as f64 + start) * (k as f64 + 0.5);
                let exact: f64 = input.iter().enumerate().map(|(i, &x)| x as f64 * angle(i).cos()).sum();
                assert!((*found as f64 / SCALE as f64 - exact).abs() < 1e-3, "{n} {k}: {found} {exact}");
            }
        }
    }

    #[test]
    fn slopes_fit_together() {
        for n in [128, 1024] {
            for kaiser in [false, true] {
                let slope = slope(n, kaiser);
                for i in 0..n {
                    let sum = slope[i].powi(2) + slope[n - 1 - i].powi(2);
                    assert!((sum - 1.0).abs() < 1e-5, "{n} {kaiser} {i}: {sum}");
                }
            }
        }
    }
}
