//! Turns the parameters and the excitation of a frame into samples
//! (RFC 6716, section 4.2.7.9), with the integers of the reference decoder.

use super::fixed::{exp2, ratio, reciprocal, round_shift, scale, to_i16};
use super::frame::{Band, Parameters, Signal, MOST_SAMPLES};
use super::lsf::{Filter, Frequencies, MOST_ORDER};

/// Samples that are kept: 20 ms at 16 kHz, more than the longest lag and what
/// the filters need before it.
const PAST: usize = 320;

/// The state of the mid or the side channel.
pub struct Channel {
    /// [`PAST`] samples, then those of the current frame.
    signal: [i16; PAST + MOST_SAMPLES],
    /// The last samples before the gain, in Q14.
    state: [i32; MOST_ORDER],
    gain: i32,
    /// The last index of a gain.
    gain_index: Option<i32>,
    /// Those of the last frame.
    frequencies: Option<Frequencies>,
    pub(super) conceal: super::conceal::State,
}

impl Default for Channel {
    fn default() -> Channel {
        Channel {
            signal: [0; PAST + MOST_SAMPLES],
            state: [0; MOST_ORDER],
            gain: 1 << 16,
            gain_index: None,
            frequencies: None,
            conceal: Default::default(),
        }
    }
}

impl Channel {
    /// The gains of the subframes in Q16 (section 4.2.7.4).
    fn gains(&mut self, parameters: &Parameters, subframes: usize) -> [i32; 4] {
        let mut gains = [0; 4];
        for (k, gain) in gains[..subframes].iter_mut().enumerate() {
            let index = i32::from(parameters.gains[k]);
            let last = self.gain_index;
            let index = match last {
                Some(last) if k > 0 || !parameters.absolute_gain => {
                    (2 * index - 16).max(last + index - 4).clamp(0, 63)
                }
                Some(last) => index.max(last - 16),
                None => index,
            };
            self.gain_index = Some(index);
            *gain = exp2(((0x1D_1C71 * index) >> 16) + 2090);
        }
        gains
    }

    /// The samples of a frame with this excitation, which they replace.
    pub fn synthesize(
        &mut self,
        band: &Band,
        parameters: &Parameters,
        excitation: &mut [i32],
    ) -> &[i16] {
        let length = excitation.len();
        let subframe = band.subframe();
        let subframes = length / subframe;
        let order = band.lsf.order();
        let gains = self.gains(parameters, subframes);

        let new = band.lsf.frequencies(&parameters.lsf);
        let second = band.lsf.filter(&new);
        let mut first = second;
        let mut interpolated = false;
        if let (Some(old), 0..=3) = (self.frequencies, parameters.interpolation) {
            let mut between = old;
            for (value, &new) in between.iter_mut().zip(&new) {
                let difference = i32::from(new) - i32::from(*value);
                *value += ((parameters.interpolation * difference) >> 2) as i16;
            }
            first = band.lsf.filter(&between);
            interpolated = true;
        }
        self.frequencies = Some(new);

        // The LPC residual in Q15, in the places of the samples it belongs to.
        let mut residual = [0i32; PAST + MOST_SAMPLES];
        let pitch = &parameters.pitch;
        let voiced = parameters.signal == Signal::Voiced;
        for (k, excitation) in excitation.chunks_exact_mut(subframe).enumerate() {
            let filter = if k < 2 { &first } else { &second };
            let (gain, start) = (gains[k], PAST + k * subframe);
            let change = (gain != self.gain).then(|| ratio(self.gain, gain));
            self.gain = gain;
            if let Some(change) = change {
                for value in &mut self.state {
                    *value = scale(change, *value);
                }
            }
            if voiced {
                let reach = start - pitch.lags[k] - 2..start;
                if k == 0 || (k == 2 && interpolated) {
                    // The output goes through the filter that is used now.
                    let mut inverse = reciprocal(gain);
                    if k == 0 {
                        inverse = scale(inverse, pitch.scale) << 2;
                    }
                    for i in reach {
                        let white = whiten(&self.signal, i, &filter[..order]);
                        residual[i] = scale(inverse, white.into());
                    }
                } else if let Some(change) = change {
                    for value in &mut residual[reach] {
                        *value = scale(change, *value);
                    }
                }
                let taps = pitch.filters[k].map(|tap| i32::from(tap) << 7);
                for (i, sample) in (start..).zip(&mut *excitation) {
                    let at = i - pitch.lags[k] + 2;
                    let sum = (0..5).fold(2i32, |sum, tap| {
                        sum.wrapping_add(scale(residual[at - tap], taps[tap]))
                    });
                    *sample = sample.wrapping_add(sum << 1);
                    residual[i] = *sample << 1;
                }
            }
            let out = &mut self.signal[start..][..subframe];
            match order {
                10 => synthesize::<10>(filter, &mut self.state, gain >> 6, excitation, out),
                _ => synthesize::<16>(filter, &mut self.state, gain >> 6, excitation, out),
            }
        }

        let last = subframes - 1;
        self.conceal
            .remember(&second, order, gains[last], parameters, last);
        self.keep(length);
        &self.signal[PAST - length..PAST]
    }

    /// Makes the last samples the past.
    pub(super) fn keep(&mut self, length: usize) {
        self.signal.copy_within(length..PAST + length, 0);
    }

    /// The samples of the past, and room for a frame.
    pub(super) fn signal_mut(&mut self) -> (&mut [i16], &mut [i16]) {
        self.signal.split_at_mut(PAST)
    }

    /// What the last samples were before this gain in Q16, for the next frame.
    pub(super) fn set_state(&mut self, gain: i32) {
        self.gain = gain;
        self.gain_index = None;
        for (value, &sample) in self
            .state
            .iter_mut()
            .zip(&self.signal[PAST - MOST_ORDER..PAST])
        {
            let exact = (i64::from(sample) << 30) / i64::from(gain);
            *value = exact.clamp(-(1 << 30), 1 << 30) as i32;
        }
    }
}

/// What the filter does not predict of the sample at `i`.
fn whiten(signal: &[i16], i: usize, filter: &[i16]) -> i16 {
    let before = signal[i - filter.len()..i].iter().rev();
    let sum = before
        .zip(filter)
        .fold(0i32, |sum, (&sample, &coefficient)| {
            sum.wrapping_add(i32::from(sample) * i32::from(coefficient))
        });
    let difference = (i32::from(signal[i]) << 12).wrapping_sub(sum);
    to_i16(round_shift(difference, 12))
}

/// LPC synthesis of a subframe from its residual in Q14.
fn synthesize<const ORDER: usize>(
    filter: &Filter,
    state: &mut [i32; MOST_ORDER],
    gain: i32,
    residual: &[i32],
    out: &mut [i16],
) {
    let mut past = [0i32; MOST_ORDER + 80];
    past[..MOST_ORDER].copy_from_slice(state);
    // Backwards, like the samples they go with.
    let mut taps = [0i32; ORDER];
    for (tap, &coefficient) in taps.iter_mut().rev().zip(filter) {
        *tap = coefficient.into();
    }
    for (i, (&residual, out)) in residual.iter().zip(out).enumerate() {
        let before = &past[MOST_ORDER + i - ORDER..MOST_ORDER + i];
        let sum = before
            .iter()
            .zip(&taps)
            .fold(ORDER as i32 / 2, |sum, (&a, &b)| {
                sum.wrapping_add(scale(a, b))
            });
        let value = residual.wrapping_add(sum << 4);
        past[MOST_ORDER + i] = value;
        *out = to_i16(round_shift(scale(value, gain), 8));
    }
    state.copy_from_slice(&past[residual.len()..residual.len() + MOST_ORDER]);
}
