//! The inverse MDCT with its window (RFC 6716, section 4.3.7).
//!
//! With N bins, x(j) = sum X(k) cos(pi/N (j + 1/2)(k + 1/2)) is a transform with
//! N results that differ (DCT-IV). Backwards and negated, they are the middle half
//! of the 2 N results of the MDCT. The others mirror them, and matter only where
//! two blocks overlap.

use std::f64::consts::{FRAC_PI_2, PI};

use super::fft::{Fft, Space, MOST};
use crate::math::{cos, sin};

/// Samples in which two blocks overlap.
pub const OVERLAP: usize = 120;
/// So many samples of a block still wait for the next one. They stand for
/// [`OVERLAP`] that mirror each other.
pub const WAITING: usize = OVERLAP / 2;

/// The rising half of the window.
pub type Window = [f32; OVERLAP];

pub fn window() -> Window {
    std::array::from_fn(|n| {
        let sine = sin(FRAC_PI_2 * (n as f64 + 0.5) / OVERLAP as f64);
        sin(FRAC_PI_2 * sine * sine) as f32
    })
}

/// The inverse MDCT of some number of bins.
struct Transform {
    fft: Fft,
    /// exp(-i pi (8 n + 1) / 8 N)
    twiddles: [Vec<f32>; 2],
}

impl Transform {
    fn new(bins: usize) -> Transform {
        let points = bins / 2;
        let angle = |n: usize| -PI * (8 * n + 1) as f64 / (8 * bins) as f64;
        Transform {
            fft: Fft::new(points),
            twiddles: [
                (0..points).map(|n| cos(angle(n)) as f32).collect(),
                (0..points).map(|n| sin(angle(n)) as f32).collect(),
            ],
        }
    }

    /// The middle half of the results, from bins that are `stride` apart.
    #[inline(always)]
    fn middle(&self, bins: &[f32], stride: usize, out: &mut [f32], space: &mut Space) {
        let count = out.len();
        let points = count / 2;
        let [cosines, sines] = &self.twiddles;
        let (cosines, sines) = (&cosines[..points], &sines[..points]);
        let (mut re, mut im) = ([0f32; MOST], [0f32; MOST]);
        let (re, im) = (&mut re[..points], &mut im[..points]);
        let bins = &bins[..(count - 1) * stride + 1];
        for n in 0..points {
            let (a, b) = (bins[2 * n * stride], bins[(count - 1 - 2 * n) * stride]);
            re[n] = a * cosines[n] - b * sines[n];
            im[n] = a * sines[n] + b * cosines[n];
        }
        self.fft.transform(re, im, space);
        // The even results are the real parts, and the odd ones from the end the
        // negative imaginary parts. Here in reverse, and negated.
        for (k, pair) in out.chunks_exact_mut(2).enumerate() {
            let last = points - 1 - k;
            pair[0] = re_of(re, im, cosines, sines, k, true);
            pair[1] = re_of(re, im, cosines, sines, last, false);
        }
    }
}

/// A part of the result `k` of the transform, times its twiddle: the imaginary one,
/// or the negative real one.
#[inline(always)]
fn re_of(re: &[f32], im: &[f32], cos: &[f32], sin: &[f32], k: usize, imaginary: bool) -> f32 {
    if imaginary {
        re[k] * sin[k] + im[k] * cos[k]
    } else {
        im[k] * sin[k] - re[k] * cos[k]
    }
}

/// The transforms of 2.5, 5, 10 and 20 ms.
pub struct Mdct {
    transforms: [Transform; 4],
    window: Window,
}

impl Mdct {
    pub fn new() -> Mdct {
        Mdct {
            transforms: [120, 240, 480, 960].map(Transform::new),
            window: window(),
        }
    }

    pub fn window(&self) -> &Window {
        &self.window
    }
}

per_cpu! {
    /// Turns the spectrum of a frame of 2.5 ms times 2 to the `lm`, in this many
    /// interleaved blocks, into samples.
    ///
    /// `signal` starts with what waits of the block before, and ends with
    /// [`WAITING`] places after the frame for what waits then.
    pub fn synthesize(mdct: &Mdct, spectrum: &[f32], lm: usize, blocks: usize, signal: &mut [f32]) {
        let size = spectrum.len() / blocks;
        let transform = &mdct.transforms[if blocks > 1 { 0 } else { lm }];
        let mut space = Space::default();
        for block in 0..blocks {
            let signal = &mut signal[block * size..][..size + WAITING];
            let middle = &mut signal[WAITING..];
            transform.middle(&spectrum[block..], blocks, middle, &mut space);
            let (before, after) = signal[..OVERLAP].split_at_mut(WAITING);
            let (rise, fall) = mdct.window.split_at(WAITING);
            let pairs = before.iter_mut().zip(after.iter_mut().rev());
            for ((before, after), (&low, &high)) in pairs.zip(rise.iter().zip(fall.iter().rev())) {
                let (old, new) = (*before, *after);
                *before = high * old - low * new;
                *after = low * old + high * new;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block of `bins` of a signal, straight from the definition.
    fn analyze(signal: &[f32], bins: usize, window: &Window) -> Vec<f32> {
        let silent = (bins - OVERLAP) / 2;
        let weight = |n: usize| {
            let n = n.min(2 * bins - 1 - n);
            n.checked_sub(silent)
                .map_or(0.0, |n| if n < OVERLAP { window[n] } else { 1.0 })
        };
        let value = |k: usize| {
            let term = |n: usize| {
                let phase = PI / bins as f64 * (n as f64 + 0.5 + bins as f64 / 2.0);
                let sample = f64::from(signal[n] * weight(n));
                sample * (phase * (k as f64 + 0.5)).cos()
            };
            ((0..2 * bins).map(term).sum::<f64>() * 2.0 / bins as f64) as f32
        };
        (0..bins).map(value).collect()
    }

    #[test]
    fn blocks_of_all_sizes_give_the_signal_back() {
        let mdct = Mdct::new();
        for (lm, blocks) in [(0, 1), (1, 1), (2, 1), (3, 1), (1, 2), (2, 4), (3, 8)] {
            let size = 120 << lm;
            let bins = size / blocks;
            // The first block has zeros of its window before.
            let silent = (bins - OVERLAP) / 2;
            let signal: Vec<f32> = (0..4 * size + 480)
                .map(|n| ((n * n) as f32 * 0.003).sin() + 0.25)
                .collect();
            let mut out = vec![0.0; 2 * size + WAITING];
            for frame in 0..2 {
                let mut spectrum = vec![0.0; size];
                for block in 0..blocks {
                    let part = &signal[frame * size + block * bins..][..2 * bins];
                    for (k, value) in analyze(part, bins, mdct.window()).into_iter().enumerate() {
                        spectrum[k * blocks + block] = value;
                    }
                }
                let place = &mut out[frame * size..][..size + WAITING];
                synthesize(&mdct, &spectrum, lm, blocks, place);
            }
            for n in OVERLAP..2 * size {
                let (a, b) = (out[n], signal[silent + n]);
                assert!((a - b).abs() < 1e-4, "{lm} {blocks} {n}: {a} {b}");
            }
        }
    }
}
