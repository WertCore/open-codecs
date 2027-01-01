//! What is heard instead of a CELT frame that is not there. RFC 6716 leaves this
//! open (section 4.4). Sound with a period goes on with its last one. Other sound,
//! and the upper bands of hybrid frames, becomes noise with the last energies. Both
//! fade out.

use super::bands::next_random;
use super::energy::SILENT;
use super::filter::PostFilter;
use super::mdct::{OVERLAP, WAITING};
use super::tables::{EDGES, ENERGY_MEANS};
use super::vector::{dot, normalize};
use super::{Celt, Shape, Spectrum, MOST, PAST};
use crate::math::exp2;
use crate::Planes;

#[derive(Default)]
pub struct State {
    /// The lost samples so far.
    lost: usize,
    /// The period that goes on.
    period: Option<usize>,
}

impl State {
    pub fn recovered(&mut self) {
        *self = State::default();
    }
}

/// The periods that are looked for: 480 to 66 Hz.
const PERIODS: std::ops::Range<usize> = 100..721;
/// What has to be alike to be called a period.
const LENGTH: usize = 1024;
/// After 60 ms, there is no use in a period any more.
const LONGEST: usize = 2880;
/// How a period changes in 20 ms, as a power of 2.
const FADE: f32 = -0.5;
/// Noise gets so much quieter in 20 ms, as a power of 2.
const FALL: f32 = 0.5;

impl Celt {
    /// Makes up a frame and adds it to `out`.
    pub fn conceal(&mut self, shape: Shape, outputs: usize, out: &mut Planes) {
        let size = shape.samples();
        if self.conceal.lost == 0 && shape.start == 0 {
            self.conceal.period = self.find_period(outputs);
        }
        let period = self.conceal.period.filter(|_| self.conceal.lost < LONGEST);
        self.conceal.lost += size;
        match period {
            Some(period) => {
                self.repeat(period, size, outputs);
                self.filters = [PostFilter::default(); 2];
                self.output(size, outputs, out);
            }
            None => self.hiss(shape, outputs, out),
        }
    }

    fn find_period(&self, outputs: usize) -> Option<usize> {
        // Every fourth sample is enough to find out where to look.
        const PART: usize = 4;
        let mut sum = [0f32; PAST];
        for channel in &self.channels[..outputs] {
            for (sum, &sample) in sum.iter_mut().zip(&channel.signal[..PAST]) {
                *sum += sample;
            }
        }
        let mut few = [0f32; PAST / PART];
        for (few, part) in few.iter_mut().zip(sum.chunks_exact(PART)) {
            *few = part.iter().sum();
        }
        let alike = |signal: &[f32], period: usize, length: usize| {
            let end = signal.len();
            let now = &signal[end - length..];
            let before = &signal[end - length - period..end - period];
            let energies = dot(now, now) * dot(before, before);
            dot(now, before) / (energies + 1e-12).sqrt()
        };
        let best = |range: std::ops::Range<usize>, signal: &[f32], length: usize| {
            range
                .map(|period| (alike(signal, period, length), period))
                .fold(
                    (0.0, 0),
                    |best, next| if next.0 > best.0 { next } else { best },
                )
        };
        let (_, rough) = best(
            PERIODS.start / PART..PERIODS.end / PART,
            &few,
            LENGTH / PART,
        );
        let near = (rough * PART).saturating_sub(PART).max(PERIODS.start);
        let (likeness, period) = best(near..near + 2 * PART + 1, &sum, LENGTH);
        (likeness > 0.6).then_some(period)
    }

    /// Goes on with the last period, as far as the next frame overlaps.
    fn repeat(&mut self, period: usize, size: usize, outputs: usize) {
        let window = *self.mdct.window();
        let step = exp2(FADE / MOST as f32);
        for channel in &mut self.channels[..outputs] {
            let mut next = [0f32; MOST + OVERLAP];
            let mut factor = 1.0;
            for (n, next) in next[..size + OVERLAP].iter_mut().enumerate() {
                *next = factor * channel.signal[PAST - period + n % period];
                factor *= step;
            }
            let signal = &mut channel.signal[PAST..][..size + WAITING];
            // As if the overlap of this frame had been in the stream.
            for n in 0..WAITING {
                let mirrored = OVERLAP - 1 - n;
                let (low, high) = (window[n], window[mirrored]);
                let old = signal[n];
                let new = high * next[mirrored] - low * next[n];
                next[n] = high * old - low * new;
                next[mirrored] = low * old + high * new;
            }
            signal[..size].copy_from_slice(&next[..size]);
            for n in 0..WAITING {
                let mirrored = OVERLAP - 1 - n;
                let (low, high) = (window[n], window[mirrored]);
                signal[size + n] = high * next[size + n] + low * next[size + mirrored];
            }
        }
    }

    /// Noise with the energies of the last frame.
    fn hiss(&mut self, shape: Shape, outputs: usize, out: &mut Planes) {
        let shape = Shape {
            channels: outputs,
            transient: false,
            ..shape
        };
        let fall = FALL * shape.samples() as f32 / MOST as f32;
        let mut spectrum = Spectrum([[0.0; MOST]; 2]);
        for (channel, bins) in spectrum.0[..outputs].iter_mut().enumerate() {
            for band in shape.start..shape.end {
                let energy = &mut self.before[0][channel][band];
                *energy = (*energy - fall).max(SILENT);
                let log = *energy + f32::from(ENERGY_MEANS[band]) / 16.0;
                let bins = &mut bins[EDGES[band] << shape.lm..EDGES[band + 1] << shape.lm];
                for bin in bins.iter_mut() {
                    self.seed = next_random(self.seed);
                    *bin = (self.seed as i32 >> 20) as f32;
                }
                normalize(bins, exp2(log.min(32.0) - 15.0));
            }
        }
        self.synthesize(&mut spectrum, &shape, outputs, PostFilter::default(), out);
    }
}
