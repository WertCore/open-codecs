//! From the rate of SILK to 48 kHz. RFC 6716 leaves the filter open and only says
//! how late it may be (section 4.2.9).
//!
//! First the rate is doubled by an elliptic half-band filter of two all-pass
//! branches, which is steep without being late. What it leaves above is an octave
//! away from the sound, so that a short interpolation is enough for the rest.

use crate::math::sin;

/// Samples of 48 kHz in a millisecond.
const OUT: usize = 48;
/// Reach of the interpolation, in samples of twice the rate.
const TAPS: usize = 12;
/// What is kept of the samples of twice the rate.
const KEPT: usize = 32;
const MOST: usize = 2 * 320;

/// The coefficients of an elliptic half-band filter of order 13, whose transition
/// goes from 0.17 to 0.33 of the doubled rate, from the theta functions. Each
/// belongs to a section `(a + z) / (1 + a z)` of its branch. A narrower transition
/// turns the phases near the edge more, where CELT goes on in hybrid frames.
const EVEN: [f32; 3] = [0.028_094_832, 0.235_912_19, 0.601_591_3];
const ODD: [f32; 3] = [0.109_256_93, 0.400_581_36, 0.849_526_17];
/// How late that is for low sound, in samples of twice the rate.
const HALF_BAND_DELAY: f64 = 3.6247;

/// The delay of all of it in milliseconds (table 54).
fn delay(rate: usize) -> f64 {
    match rate {
        8 => 0.538,
        12 => 0.692,
        _ => 0.706,
    }
}

#[derive(Clone)]
pub struct Upsampler {
    rate: usize,
    even: [f32; 4],
    odd: [f32; 4],
    kept: [f32; KEPT],
    /// For each of up to 3 places of an output sample between two others: the
    /// first input sample it needs, relative to the oldest, and the factors.
    phases: [(usize, [f32; TAPS]); 3],
}

impl Upsampler {
    /// For a rate in kHz, in silence.
    pub fn new(rate: usize) -> Upsampler {
        let late = delay(rate) * 2.0 * rate as f64 - HALF_BAND_DELAY;
        let phase = |index: usize| {
            let at = (KEPT + index * 2 * rate / OUT) as f64
                + (index * 2 * rate % OUT) as f64 / OUT as f64
                - late;
            let first = at.floor() as usize + 1 - TAPS / 2;
            let mut taps = [0.0; TAPS];
            for (k, tap) in taps.iter_mut().enumerate() {
                let x = (first + k) as f64 - at;
                *tap = sinc(x) * kaiser(x / (TAPS / 2) as f64);
            }
            // Silence and a constant stay what they are.
            let sum: f64 = taps.iter().sum();
            (first, taps.map(|tap| (tap / sum / 32768.0) as f32))
        };
        Upsampler {
            rate,
            even: [0.0; 4],
            odd: [0.0; 4],
            kept: [0.0; KEPT],
            phases: [phase(0), phase(1), phase(2)],
        }
    }

    pub fn rate(&self) -> usize {
        self.rate
    }

    /// Fills `out` with what follows from a whole number of milliseconds.
    pub fn process(&mut self, samples: &[i16], out: &mut [f32]) {
        let mut doubled = [0f32; KEPT + MOST];
        doubled[..KEPT].copy_from_slice(&self.kept);
        for (pair, &sample) in doubled[KEPT..].chunks_exact_mut(2).zip(samples) {
            pair[0] = all_pass(&mut self.even, &EVEN, sample.into());
            pair[1] = all_pass(&mut self.odd, &ODD, sample.into());
        }
        // So many output samples come from `step` of the doubled ones.
        let (group, step) = if self.rate == 12 {
            (2, 1)
        } else {
            (3, self.rate / 8)
        };
        for (index, out) in out.chunks_exact_mut(group).enumerate() {
            for (out, (first, taps)) in out.iter_mut().zip(&self.phases) {
                let from = &doubled[index * step + first..][..TAPS];
                *out = from.iter().zip(taps).map(|(a, b)| a * b).sum();
            }
        }
        let end = 2 * samples.len();
        self.kept.copy_from_slice(&doubled[end..end + KEPT]);
    }
}

fn all_pass(state: &mut [f32; 4], coefficients: &[f32; 3], mut value: f32) -> f32 {
    for (k, &a) in coefficients.iter().enumerate() {
        let out = state[k] + a * (value - state[k + 1]);
        state[k] = value;
        value = out;
    }
    state[3] = value;
    value
}

fn sinc(x: f64) -> f64 {
    let x = x * std::f64::consts::PI;
    if x.abs() < 1e-9 {
        1.0
    } else {
        sin(x) / x
    }
}

/// The Kaiser window, for -1 to 1, which leaves about -75 dB.
fn kaiser(x: f64) -> f64 {
    const BETA: f64 = 7.5;
    let bessel = |x: f64| {
        let (mut term, mut sum) = (1.0, 1.0);
        for k in 1..30 {
            term *= (x / (2 * k) as f64) * (x / (2 * k) as f64);
            sum += term;
        }
        sum
    };
    bessel(BETA * (1.0 - x * x).max(0.0).sqrt()) / bessel(BETA)
}
