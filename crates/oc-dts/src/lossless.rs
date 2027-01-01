//! From lossless residuals to PCM (clauses 8.1 and 8.6.2): adds the decoded
//! core, then takes embedded downmixes apart.

use crate::bands::{self, Delays};
use crate::subband::clip24;
use crate::xll::{LowPart, Set, Target, UpperBand};
use crate::{layout, Error};

/// Integer PCM of the core channels, as the lossless encoder had it.
pub struct CorePcm {
    pub speakers: Vec<u32>,
    pub samples: Vec<Vec<f64>>,
    pub sample_rate: u32,
}

pub struct Output {
    pub speakers: Vec<u32>,
    pub samples: Vec<Vec<i32>>,
    pub sample_rate: u32,
    pub bits: u32,
}

/// What joining the bands needs from the frame before, by channel.
#[derive(Default)]
pub struct Joints {
    speakers: Vec<u32>,
    delays: Vec<Delays>,
    /// Channels whose history was compared with the delays, and how many of
    /// them were equal.
    #[cfg(test)]
    pub checked: (usize, usize),
}

impl Joints {
    /// Makes the delays fit a frame. At the start of a stream or after a gap
    /// they come from `history`, which every frame has. For a channel with a mix
    /// the frame has those of the mix instead, given as `None`, and the delays
    /// start from zero. Returns whether all are known.
    fn prepare(&mut self, speakers: &[u32], history: Vec<Option<Delays>>) -> bool {
        if self.speakers == speakers {
            #[cfg(test)]
            for (history, delays) in history.iter().zip(&self.delays) {
                self.checked.0 += history.is_some() as usize;
                self.checked.1 += (history.as_ref() == Some(delays)) as usize;
            }
            return true;
        }
        self.speakers = speakers.to_vec();
        let known = history.iter().all(Option::is_some);
        self.delays = history.into_iter().map(Option::unwrap_or_default).collect();
        known
    }
}

/// Puts the channel sets of a frame together, and the two frequency bands if
/// all sets have them. Sets that replace another one and are not active are
/// left out. Also returns whether nothing is missing that the stream has.
pub fn assemble(
    sets: Vec<Set>,
    core: Option<&CorePcm>,
    joints: &mut Joints,
) -> Result<(Output, bool), Error> {
    let mut sets: Vec<Set> = sets.into_iter().filter(|set| set.header.active).collect();
    let single = sets.iter().all(|set| set.header.bands() == 1);
    let upper: Option<Vec<UpperBand>> = sets.iter_mut().map(|set| set.upper.take()).collect();
    let Some(upper) = upper.filter(|upper| !upper.is_empty()) else {
        *joints = Joints::default();
        let mut out = assemble_band(sets, core)?;
        limit(&mut out);
        return Ok((out, single));
    };
    let mut history: Vec<Option<Delays>> = Vec::new();
    let upper = sets
        .iter()
        .zip(upper)
        .map(|(set, upper)| {
            if set.header.is_mixed_in() {
                let targets = set.header.downmix.len();
                history.iter_mut().take(targets).for_each(|v| *v = None);
            }
            history.extend(upper.history.into_iter().map(Some));
            Set {
                header: set.header.of_upper_band(),
                low: vec![LowPart::default(); set.header.channels],
                samples: upper.samples,
                upper: None,
            }
        })
        .collect();
    let mut out = assemble_band(sets, core)?;
    let upper = assemble_band(upper, None)?;
    let known = joints.prepare(&out.speakers, history);
    let channels = out.samples.iter_mut().zip(upper.samples);
    for ((low, high), delays) in channels.zip(&mut joints.delays) {
        *low = bands::join(std::mem::take(low), high, delays);
    }
    out.sample_rate *= 2;
    limit(&mut out);
    Ok((out, known))
}

fn limit(out: &mut Output) {
    let limit = 1 << (out.bits - 1);
    for v in out.samples.iter_mut().flatten() {
        *v = (*v).clamp(-limit, limit - 1);
    }
}

fn assemble_band(mut sets: Vec<Set>, core: Option<&CorePcm>) -> Result<Output, Error> {
    let Some(first) = sets.first() else {
        return Err(Error::Malformed("XLL frame without an active channel set"));
    };
    let rate = first.header.band_rate();
    let bits = sets.iter().map(|set| set.header.width).max().unwrap_or(24);
    let mut out = Output {
        speakers: Vec::new(),
        samples: Vec::new(),
        sample_rate: rate,
        bits,
    };
    let scales = core_scales(&sets);
    let gains = nested_gains(&sets);
    for (set, gains) in sets.iter_mut().zip(gains) {
        let header = &set.header;
        if header.band_rate() != rate || header.interpolation != 1 {
            return Err(Error::Unsupported(
                "XLL channel sets with different sampling frequencies",
            ));
        }
        if header.resolution != bits {
            return Err(Error::Unsupported(
                "XLL channel sets of different bit widths",
            ));
        }
        let speakers = match header.speakers {
            Some(mask) => layout::from_single_mask(mask),
            None => return Err(Error::Unsupported("XLL channels without a speaker mask")),
        };
        if speakers.len() != header.channels {
            return Err(Error::Malformed("XLL speaker mask"));
        }
        for (ch, samples) in set.samples.iter_mut().enumerate() {
            if header.independent >> ch & 1 == 0 {
                let scale = scales[out.samples.len() + ch];
                // The residual was taken after the low part, so the core is
                // rounded to the width of the high part.
                let shift = 24 - header.resolution + set.low[ch].shift;
                add_core(samples, speakers[ch], scale, shift, rate, core)?;
            }
            set.low[ch].append_to(samples);
        }
        if header.is_mixed_in() {
            if header.downmix.len() > out.samples.len() {
                return Err(Error::Malformed("XLL downmix targets"));
            }
            for (gains, samples) in gains.iter().zip(&mut out.samples) {
                undo_downmix(samples, gains, &set.samples);
            }
        }
        out.speakers.extend(speakers);
        out.samples.append(&mut set.samples);
    }
    Ok(out)
}

/// Adds the core channel at the same place, multiplied by `scale` and
/// rounded by `shift` bits.
fn add_core(
    samples: &mut [i32],
    speaker: u32,
    scale: CoreScale,
    shift: u32,
    rate: u32,
    core: Option<&CorePcm>,
) -> Result<(), Error> {
    let core = core.ok_or(Error::Malformed("lossless residual without its core"))?;
    let exact = core.speakers.iter().position(|&s| s == speaker);
    let index = exact
        .or_else(|| {
            let place = |&s: &u32| layout::same_place(s, speaker);
            core.speakers.iter().position(place)
        })
        .ok_or(Error::Malformed(
            "lossless residual without its core channel",
        ))?;
    let lossy = &core.samples[index];
    if core.sample_rate != rate || lossy.len() != samples.len() {
        return Err(Error::Malformed(
            "lossless residual and core differ in length",
        ));
    }
    let half = (1 << shift) >> 1;
    for (v, &lossy) in samples.iter_mut().zip(lossy) {
        let mut lossy = (lossy as i64 * scale.factor + (1 << 15)) >> 16;
        if !scale.mixed {
            lossy = clip24(lossy) as i64;
        }
        *v = v.wrapping_add(((lossy + half) >> shift) as i32);
    }
    Ok(())
}

/// How the core of a channel enters the sum.
#[derive(Clone, Copy)]
struct CoreScale {
    /// In Q16.
    factor: i64,
    /// A mix is subtracted afterwards. Only without one the scaled core is
    /// limited to 24 bits; the full scale sweeps of the public 7.1 streams
    /// come out clean that way and no other.
    mixed: bool,
}

/// `value * scale` rounded, with `bits` fraction bits in `scale`. Sixteen
/// scales of a hundred each would leave 64 bits, so results are kept to 32.
fn product(value: i64, scale: i32, bits: u32) -> i64 {
    let rounded = (value * scale as i64 + (1 << (bits - 1))) >> bits;
    rounded.clamp(i32::MIN as i64, i32::MAX as i64)
}

/// The scale of the core for each channel of all sets in order.
///
/// A mix embedded in lower channels is scaled down to leave room for it. The
/// core carries that scale; the lossless residual is coded for the source
/// level, which the public 7.1 streams show and which is why C.9 has decoders
/// use the inverse scale only within products.
fn core_scales(sets: &[Set]) -> Vec<CoreScale> {
    let mut scales: Vec<CoreScale> = Vec::new();
    for set in sets {
        if set.header.is_mixed_in() {
            for (scale, target) in scales.iter_mut().zip(&set.header.downmix) {
                scale.factor = product(scale.factor, target.inverse_scale, 16);
                scale.mixed |= target.gains.iter().any(|&gain| gain != 0);
            }
        }
        let plain = CoreScale {
            factor: 1 << 16,
            mixed: false,
        };
        scales.resize(scales.len() + set.header.channels, plain);
    }
    scales
}

/// The gains in Q15 with which the sources of each set are taken out of each
/// lower channel, with the arithmetic of C.9.
///
/// A later set may be mixed into the channels of an earlier mix, and scales
/// them down first: its encoder did the earlier mix last, with sources and
/// targets that both had that scale. The samples here are at the source level,
/// so the target takes the inverse and the source takes the scale itself. The
/// public stream with three sets has clean sweeps only that way.
fn nested_gains(sets: &[Set]) -> Vec<Vec<Vec<i32>>> {
    let mut first = 0;
    let mut out = Vec::with_capacity(sets.len());
    for (n, set) in sets.iter().enumerate() {
        let later = || sets[n + 1..].iter().filter(|set| set.header.is_mixed_in());
        let gains_to = |(place, target): (usize, &Target)| {
            let gain_of = |(source, &gain): (usize, &i32)| {
                let mut gain = product(gain as i64, target.inverse_scale, 16);
                for set in later() {
                    if let Some(target) = set.header.downmix.get(place) {
                        gain = product(gain, target.inverse_scale, 16);
                    }
                    if let Some(target) = set.header.downmix.get(first + source) {
                        gain = product(gain, target.scale, 15);
                    }
                }
                gain as i32
            };
            target.gains.iter().enumerate().map(gain_of).collect()
        };
        out.push(
            set.header
                .downmix
                .iter()
                .enumerate()
                .map(gains_to)
                .collect(),
        );
        first += set.header.channels;
    }
    out
}

/// Takes the channels of a set out of a lower channel (8.6.2.4).
fn undo_downmix(samples: &mut [i32], gains: &[i32], sources: &[Vec<i32>]) {
    for (&gain, source) in gains.iter().zip(sources) {
        if gain != 0 {
            for (v, &s) in samples.iter_mut().zip(source) {
                *v = v.wrapping_sub(((s as i64 * gain as i64 + (1 << 14)) >> 15) as i32);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_large_scales_do_not_overflow() {
        let largest = crate::tables::INV_DOWNMIX[0] as i32;
        for (start, end) in [(-23170, i32::MIN), (23170, i32::MAX)] {
            let gain = (0..16).fold(start, |gain, _| product(gain, largest, 16));
            assert_eq!(gain, end as i64);
        }
        assert_eq!(product(23170, 1 << 15, 15), 23170);
    }

    #[test]
    fn a_downmix_at_unit_scale_is_undone_exactly() {
        let source = vec![vec![1000, -999, 7, 8_000_000]];
        let clean = [5, 6, -7, 300_000];
        let gain = 23170;
        let mut mixed: Vec<i32> = clean
            .iter()
            .zip(&source[0])
            .map(|(&v, &s)| v + ((s as i64 * gain + (1 << 14)) >> 15) as i32)
            .collect();
        undo_downmix(&mut mixed, &[gain as i32], &source);
        assert_eq!(mixed, clean);
    }
}
