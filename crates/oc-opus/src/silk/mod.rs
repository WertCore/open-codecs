//! The SILK layer (RFC 6716, section 4.2).

mod channel;
mod conceal;
mod fixed;
mod frame;
mod lsf;
mod resample;
mod tables;

use self::channel::Channel;
use self::fixed::{round_shift, scale, to_i16};
use self::frame::{Band, Coding, Parameters, MOST_SAMPLES};
use self::resample::Upsampler;
use crate::range::RangeDecoder;
use crate::Planes;

/// The most SILK frames of a channel in an Opus frame.
const MOST_FRAMES: usize = 3;

/// Which frames of a channel are there.
#[derive(Clone, Copy, Default)]
struct Flags {
    active: [bool; MOST_FRAMES],
    redundant: [bool; MOST_FRAMES],
}

pub struct Silk {
    /// Mid, or the only one, and side.
    channels: [Channel; 2],
    unmix: Unmix,
    upsamplers: [Upsampler; 2],
    /// Whether the last frame had two channels, and if so only mid was coded.
    stereo: bool,
    mid_only: bool,
}

/// What an Opus frame is like.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// The rate in kHz: 8, 12 or 16.
    pub rate: usize,
    pub stereo: bool,
    /// In ms: 10, 20, 40 or 60.
    pub duration: usize,
}

impl Silk {
    pub fn new() -> Silk {
        Silk {
            channels: Default::default(),
            unmix: Unmix::default(),
            upsamplers: [Upsampler::new(16), Upsampler::new(16)],
            stereo: false,
            mid_only: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Silk::new();
    }

    /// Goes over to another rate or number of channels.
    fn arrange(&mut self, layout: Layout) {
        if layout.stereo && !self.stereo {
            self.channels[1] = Channel::default();
            self.unmix.weights = [0; 2];
            self.unmix.side = [0; 2];
        }
        if layout.rate != self.upsamplers[0].rate() {
            self.channels = Default::default();
            self.upsamplers = [Upsampler::new(layout.rate), Upsampler::new(layout.rate)];
        } else if layout.stereo && !self.stereo {
            self.upsamplers[1] = self.upsamplers[0].clone();
        }
    }

    /// Decodes an Opus frame to 48 kHz. With one channel of output, that is the
    /// mid channel.
    pub fn decode(
        &mut self,
        range: &mut RangeDecoder,
        layout: Layout,
        outputs: usize,
        out: &mut Planes,
    ) {
        self.arrange(layout);
        let band = Band::of_rate(layout.rate);
        let frames = layout.duration.div_ceil(20);
        let subframes = if layout.duration == 10 { 2 } else { 4 };
        let coded = 1 + layout.stereo as usize;
        let length = subframes * band.subframe();

        let flags = read_flags(range, coded, frames);
        let mut lags = [None; 2];
        for frame in 0..frames {
            // Earlier frames once more, which are needed only if those were lost.
            for (n, channel) in flags[..coded].iter().enumerate() {
                if channel.redundant[frame] {
                    let mut excitation = [0; MOST_SAMPLES];
                    let excitation = &mut excitation[..length];
                    read_redundant(
                        range,
                        band,
                        &flags[..coded],
                        frame,
                        n,
                        &mut lags[n],
                        excitation,
                    );
                }
            }
        }

        let mut lags = [None; 2];
        for frame in 0..frames {
            let mut weights = [0; 2];
            let mut mid_only = false;
            if layout.stereo {
                weights = read_weights(range);
                mid_only = !flags[1].active[frame] && range.symbol(&tables::MID_ONLY) == 1;
                if !mid_only && self.mid_only {
                    self.channels[1] = Channel::default();
                }
            }
            // Two samples of the frame before are in front of each.
            let mut samples = [[0i16; MOST_SAMPLES + 2]; 2];
            for (n, channel) in self.channels[..coded].iter_mut().enumerate() {
                if n == 1 && mid_only {
                    continue;
                }
                let coding = match frame {
                    0 => Coding::Alone,
                    _ if n == 1 && self.mid_only => Coding::AloneAfterSilence,
                    _ => Coding::Following,
                };
                let active = flags[n].active[frame];
                let lag = &mut lags[n];
                let parameters = Parameters::read(range, band, subframes, active, coding, lag);
                let mut excitation = [0i32; MOST_SAMPLES];
                parameters.read_excitation(range, &mut excitation[..length]);
                if n < outputs {
                    let decoded = channel.synthesize(band, &parameters, &mut excitation[..length]);
                    samples[n][2..][..length].copy_from_slice(decoded);
                }
            }
            self.mid_only = mid_only;
            self.finish(samples, weights, layout, length, frame, outputs, out);
        }
    }

    /// Decodes the frames that an Opus frame has of the time before it (section
    /// 4.2.5), for one that was lost. What is not there is made up. False if there
    /// are none at all, and then nothing is done.
    pub fn recover(
        &mut self,
        range: &mut RangeDecoder,
        layout: Layout,
        outputs: usize,
        out: &mut Planes,
    ) -> bool {
        let band = Band::of_rate(layout.rate);
        let frames = layout.duration.div_ceil(20);
        let subframes = if layout.duration == 10 { 2 } else { 4 };
        let coded = 1 + layout.stereo as usize;
        let length = subframes * band.subframe();
        let flags = read_flags(range, coded, frames);
        if !flags.iter().any(|flags| flags.redundant.contains(&true)) {
            return false;
        }
        self.arrange(layout);
        let mut lags = [None; 2];
        for frame in 0..frames {
            let mut weights = self.unmix.weights;
            let mut mid_only = self.mid_only;
            let mut samples = [[0i16; MOST_SAMPLES + 2]; 2];
            for n in 0..coded {
                let channel = &mut self.channels[n];
                let samples = &mut samples[n][2..][..length];
                if flags[n].redundant[frame] {
                    let mut excitation = [0; MOST_SAMPLES];
                    let excitation = &mut excitation[..length];
                    let flags = &flags[..coded];
                    let read =
                        read_redundant(range, band, flags, frame, n, &mut lags[n], excitation);
                    if let Some((new, only)) = read.stereo {
                        (weights, mid_only) = (new, only);
                    }
                    if n == 1 && self.mid_only {
                        *channel = Channel::default();
                    }
                    if n < outputs {
                        samples.copy_from_slice(channel.synthesize(
                            band,
                            &read.parameters,
                            excitation,
                        ));
                    }
                } else if n == 0 || !mid_only {
                    samples.copy_from_slice(channel.conceal(band, length));
                }
            }
            self.mid_only = layout.stereo && mid_only;
            self.finish(samples, weights, layout, length, frame, outputs, out);
        }
        true
    }

    /// Makes up an Opus frame like the last one.
    pub fn conceal(&mut self, duration: usize, outputs: usize, out: &mut Planes) {
        let layout = Layout {
            rate: self.upsamplers[0].rate(),
            stereo: self.stereo,
            duration,
        };
        let band = Band::of_rate(layout.rate);
        let frames = duration.div_ceil(20);
        let length = duration / frames * layout.rate;
        for frame in 0..frames {
            let mut samples = [[0i16; MOST_SAMPLES + 2]; 2];
            let coded = 1 + (layout.stereo && !self.mid_only && outputs == 2) as usize;
            for (samples, channel) in samples.iter_mut().zip(&mut self.channels[..coded]) {
                samples[2..][..length].copy_from_slice(channel.conceal(band, length));
            }
            let weights = self.unmix.weights;
            self.finish(samples, weights, layout, length, frame, outputs, out);
        }
    }

    /// From mid and side to the output.
    #[allow(clippy::too_many_arguments)]
    fn finish(
        &mut self,
        mut samples: [[i16; MOST_SAMPLES + 2]; 2],
        weights: [i32; 2],
        layout: Layout,
        length: usize,
        frame: usize,
        outputs: usize,
        out: &mut Planes,
    ) {
        let [mid, side] = &mut samples;
        self.unmix.carry(mid, side, length);
        if layout.stereo && outputs == 2 {
            self.unmix.separate(mid, side, weights, layout.rate, length);
        }
        let size = length / layout.rate * 48;
        let place = frame * size..(frame + 1) * size;
        let [left, right] = out;
        self.upsamplers[0].process(&mid[1..=length], &mut left[place.clone()]);
        if outputs == 2 {
            if layout.stereo {
                self.upsamplers[1].process(&side[1..=length], &mut right[place]);
            } else if self.stereo {
                // What is in the filter of the right channel still has to come out.
                self.upsamplers[1].process(&mid[1..=length], &mut right[place]);
            } else {
                right[place.clone()].copy_from_slice(&left[place]);
            }
        }
        self.stereo = layout.stereo;
    }
}

impl Flags {
    /// Section 4.2.3.
    fn read_header(&mut self, range: &mut RangeDecoder, frames: usize) {
        for active in &mut self.active[..frames] {
            *active = range.bit(1);
        }
        // Means all of them until the next flags are read.
        self.redundant = [range.bit(1); MOST_FRAMES];
    }

    /// Section 4.2.4.
    fn read_redundant(&mut self, range: &mut RangeDecoder, frames: usize) {
        if self.redundant[0] && frames > 1 {
            let set = range.symbol(&tables::LBRR_FRAMES[frames - 2]);
            self.redundant = [0, 1, 2].map(|frame| set >> frame & 1 != 0);
        }
    }
}

/// The flags of all channels, which come before all frames.
fn read_flags(range: &mut RangeDecoder, coded: usize, frames: usize) -> [Flags; 2] {
    let mut flags = [Flags::default(); 2];
    for flags in &mut flags[..coded] {
        flags.read_header(range, frames);
    }
    for flags in &mut flags[..coded] {
        flags.read_redundant(range, frames);
    }
    flags
}

/// A frame that repeats an earlier one.
struct Redundant {
    parameters: Parameters,
    /// What a mid channel says about the side channel: its weights and whether it
    /// was not coded.
    stereo: Option<([i32; 2], bool)>,
}

/// Reads the repeated frame of channel `n` (section 4.2.5).
fn read_redundant(
    range: &mut RangeDecoder,
    band: &Band,
    flags: &[Flags],
    frame: usize,
    n: usize,
    lag: &mut Option<i32>,
    excitation: &mut [i32],
) -> Redundant {
    let stereo = (n == 0 && flags.len() == 2).then(|| {
        let weights = read_weights(range);
        let mid_only = !flags[1].redundant[frame] && range.symbol(&tables::MID_ONLY) == 1;
        (weights, mid_only)
    });
    let coding = match frame.checked_sub(1) {
        Some(before) if flags[n].redundant[before] => Coding::Following,
        _ => Coding::Alone,
    };
    let subframes = excitation.len() / band.subframe();
    let parameters = Parameters::read(range, band, subframes, true, coding, lag);
    parameters.read_excitation(range, excitation);
    Redundant { parameters, stereo }
}

/// The weights of mid in the side channel, in Q13 (section 4.2.7.1).
fn read_weights(range: &mut RangeDecoder) -> [i32; 2] {
    let joint = range.symbol(&tables::STEREO_JOINT);
    let [first, second] = [joint / 5, joint % 5].map(|part| {
        let index = range.symbol(&tables::STEREO_COARSE) + 3 * part;
        let fine = range.symbol(&tables::STEREO_FINE) as i32;
        let (low, high) = (
            tables::STEREO_WEIGHTS[index],
            tables::STEREO_WEIGHTS[index + 1],
        );
        low + scale(high - low, 6554) * (2 * fine + 1)
    });
    [first - second, second]
}

/// Turns mid and side into left and right (section 4.2.8).
#[derive(Default)]
struct Unmix {
    weights: [i32; 2],
    /// The last two samples.
    mid: [i16; 2],
    side: [i16; 2],
}

impl Unmix {
    /// Puts the last samples in front of a frame. All output is one late.
    fn carry(&mut self, mid: &mut [i16], side: &mut [i16], length: usize) {
        for (samples, last) in [(mid, &mut self.mid), (side, &mut self.side)] {
            samples[..2].copy_from_slice(last);
            last.copy_from_slice(&samples[length..length + 2]);
        }
    }

    fn separate(
        &mut self,
        mid: &mut [i16],
        side: &mut [i16],
        weights: [i32; 2],
        rate: usize,
        length: usize,
    ) {
        // The weights change over the first 8 ms.
        let slope = 65536 / (8 * rate as i32);
        let steps = [0, 1].map(|k| {
            // Products of 16 bits in the reference, which a large change overflows.
            let change = (weights[k] - self.weights[k]) as i16;
            round_shift(i32::from(change) * slope, 16)
        });
        let mut now = self.weights;
        #[allow(clippy::needless_range_loop)]
        for n in 1..=length {
            if n <= 8 * rate {
                now = [now[0] + steps[0], now[1] + steps[1]];
            } else {
                now = weights;
            }
            let [before, here, after] = [n - 1, n, n + 1].map(|n| i32::from(mid[n]));
            let low_pass = (before + after + 2 * here) << 9;
            let sum = (i32::from(side[n]) << 8)
                .wrapping_add(scale(low_pass, now[0]))
                .wrapping_add(scale(here << 11, now[1]));
            side[n] = to_i16(round_shift(sum, 8));
        }
        self.weights = weights;
        for (mid, side) in mid[1..=length].iter_mut().zip(&mut side[1..=length]) {
            let (m, s) = (i32::from(*mid), i32::from(*side));
            (*mid, *side) = (to_i16(m + s), to_i16(m - s));
        }
    }
}
