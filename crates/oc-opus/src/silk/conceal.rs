//! What is heard instead of a SILK frame that is not there. RFC 6716 leaves this
//! open (section 4.4). The last excitation goes on through the last filter, with
//! the last pitch if there was one, and fades out.

use super::channel::Channel;
use super::fixed::to_i16;
use super::frame::{Band, Parameters, Signal};
use super::lsf::{Filter, MOST_ORDER};
use crate::math::exp2;

#[derive(Default)]
pub struct State {
    filter: [f32; MOST_ORDER],
    order: usize,
    /// The period and how much of it goes on, if the last frame was voiced.
    pitch: Option<(usize, f32)>,
    gain: i32,
    /// How loud the last frame that was made up ended, compared to the first.
    level: f32,
    seed: u32,
}

/// How the sound changes in 10 ms, as a power of 2.
const FADE: f32 = -0.25;
/// Resonances get wider with every frame that is made up.
const WIDEN: f32 = 0.985;

impl State {
    pub fn remember(
        &mut self,
        filter: &Filter,
        order: usize,
        gain: i32,
        parameters: &Parameters,
        last: usize,
    ) {
        for (to, &from) in self.filter.iter_mut().zip(filter) {
            *to = f32::from(from) / 4096.0;
        }
        self.order = order;
        self.pitch = (parameters.signal == Signal::Voiced).then(|| {
            let sum: i32 = parameters.pitch.filters[last]
                .iter()
                .map(|&tap| i32::from(tap))
                .sum();
            (
                parameters.pitch.lags[last],
                (sum as f32 / 128.0).clamp(0.0, 1.0),
            )
        });
        self.gain = gain;
        self.level = 1.0;
    }
}

impl Channel {
    /// Makes up a frame of `length` samples.
    pub fn conceal(&mut self, band: &Band, length: usize) -> &[i16] {
        let mut state = std::mem::take(&mut self.conceal);
        let (past, frame) = self.signal_mut();
        let size = past.len();
        if state.level < 0.001 {
            frame[..length].fill(0);
        } else {
            let mut factor = WIDEN;
            for a in &mut state.filter {
                *a *= factor;
                factor *= WIDEN;
            }
            let filter = &state.filter[..state.order];
            // What came out of the filter, and what goes in.
            let mut out = [0f32; 640];
            let mut excitation = [0f32; 640];
            for (out, &sample) in out.iter_mut().zip(past.iter()) {
                *out = sample.into();
            }
            let predict = |out: &[f32], i: usize| -> f32 {
                let before = out[i - filter.len()..i].iter().rev();
                before.zip(filter).map(|(a, b)| a * b).sum()
            };
            let tail = 2 * band.subframe();
            let from = state.pitch.map_or(tail, |(lag, _)| lag.max(tail));
            for i in size - from..size {
                excitation[i] = out[i] - predict(&out, i);
            }
            let power: f32 = excitation[size - tail..size].iter().map(|e| e * e).sum();
            // For numbers that are spread evenly from -1 to 1.
            let noise = (3.0 * power / tail as f32).sqrt();
            let (lag, tonal) = state.pitch.unwrap_or((1, 0.0));
            let noisy = (1.0 - tonal * tonal).max(0.0).sqrt();

            let end = state.level * exp2(FADE * length as f32 / (10 * band.rate) as f32);
            let step = (end - state.level) / length as f32;
            for i in size..size + length {
                state.seed = state
                    .seed
                    .wrapping_mul(196_314_165)
                    .wrapping_add(907_633_515);
                let random = state.seed as i32 as f32 / (1u32 << 31) as f32;
                excitation[i] = tonal * excitation[i - lag] + noisy * noise * random;
                out[i] = excitation[i] + predict(&out, i);
                state.level += step;
                let sample = (out[i] * state.level).clamp(-32768.0, 32767.0);
                frame[i - size] = to_i16(sample as i32);
            }
            state.level = end;
        }
        let gain = if state.gain > 0 { state.gain } else { 1 << 16 };
        self.conceal = state;
        self.keep(length);
        self.set_state(gain);
        let (past, _) = self.signal_mut();
        &past[size - length..]
    }
}
