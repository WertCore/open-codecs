//! From lossless residuals to PCM (clauses 8.1 and 8.6.2): adds the decoded
//! core, then takes embedded downmixes apart.

use crate::bands::{self, Delays};
use crate::subband::clip24;
use crate::xll::{LowPart, Mapping, Set, SetHeader, Target, HISTORY, MAX_CHANNELS};
use crate::{layout, Error};

/// Integer PCM of the core channels, as the lossless encoder had it.
pub struct CorePcm {
    pub speakers: Vec<u32>,
    pub samples: Vec<Vec<f64>>,
    pub sample_rate: u32,
}

pub struct Output {
    /// By the bits of Table 6-22, or 0 where the stream does not name one.
    pub speakers: Vec<u32>,
    pub samples: Vec<Vec<i32>>,
    pub sample_rate: u32,
    pub bits: u32,
    /// These are the samples of the encoder, as far as the core is exact.
    pub complete: bool,
}

/// How often the sampling frequency of a channel can be doubled.
const STAGES: usize = 6;

/// What joining the bands needs from the frame before, by channel.
#[derive(Default)]
pub struct Joints {
    /// The channels that the delays are for: speaker and sampling frequency.
    layout: Vec<(u32, u32)>,
    delays: Vec<[Delays; STAGES]>,
    /// Channels whose history was compared with the delays, and how many of
    /// them were equal.
    #[cfg(test)]
    pub checked: (usize, usize),
}

/// The state that a frame says its first samples need.
#[derive(Clone, Copy, PartialEq)]
enum History {
    Known(Delays),
    /// The frame has that of the mix in the channel, not of the channel.
    OfMix,
    /// The channel has one band.
    None,
}

impl Joints {
    /// Makes the delays fit a frame. At the start of a stream or after a gap they
    /// come from `history`, which every frame has, or start from zero. Returns
    /// whether all are known.
    fn prepare(&mut self, layout: Vec<(u32, u32)>, history: &[History]) -> bool {
        if self.layout == layout {
            #[cfg(test)]
            for (history, delays) in history.iter().zip(&self.delays) {
                self.checked.0 += matches!(history, History::Known(_)) as usize;
                self.checked.1 += (*history == History::Known(delays[0])) as usize;
            }
            return true;
        }
        self.layout = layout;
        let first = |history: &History| {
            let mut delays = [[0; HISTORY]; STAGES];
            if let History::Known(known) = history {
                delays[0] = *known;
            }
            delays
        };
        self.delays = history.iter().map(first).collect();
        !history.contains(&History::OfMix)
    }
}

/// A channel in one frequency band.
struct Channel {
    speaker: u32,
    sample_rate: u32,
    samples: Vec<i32>,
}

/// Puts the channel sets of a frame together, and the two frequency bands. Sets
/// that replace another one and are not active are left out. With `as_mix` those
/// at the end that the others have a mix of are left out, too, and the mix stays.
pub fn assemble(
    sets: Vec<Set>,
    core: Option<&CorePcm>,
    as_mix: bool,
    joints: &mut Joints,
) -> Result<Output, Error> {
    let mut sets: Vec<Set> = sets.into_iter().filter(|set| set.header.active).collect();
    if sets.is_empty() {
        return Err(Error::Malformed("XLL frame without an active channel set"));
    }
    let widest = |of: fn(&SetHeader) -> u32| sets.iter().map(|set| of(&set.header)).max();
    let bits = widest(|header| header.width).unwrap_or(24);
    let resolution = widest(|header| header.resolution).unwrap_or(24);
    let mut complete = sets
        .iter()
        .all(|set| set.header.bands() <= 2 && !set.header.interpolated);
    let mixed_in = sets.iter().rev().take_while(|set| set.header.is_mixed_in());
    let kept = match as_mix {
        true => (sets.len() - mixed_in.count()).max(1),
        false => sets.len(),
    };
    let mappings: Vec<_> = sets[..kept]
        .iter()
        .map(|set| (set.header.channels, set.header.mapping.clone()))
        .collect();

    let mut history = Vec::new();
    let upper = sets.iter_mut().enumerate().map(|(n, set)| {
        let header = set.header.of_upper_band();
        let channels = header.channels;
        let samples = match set.upper.take() {
            Some(band) => {
                if set.header.is_mixed_in() && n < kept {
                    let targets = history.iter_mut().take(header.downmix.len());
                    targets.for_each(|v| *v = History::OfMix);
                }
                history.extend(band.history.into_iter().map(History::Known));
                band.samples
            }
            None => {
                history.extend(vec![History::None; channels]);
                vec![Vec::new(); channels]
            }
        };
        Set {
            header,
            low: vec![LowPart::default(); channels],
            samples,
            upper: None,
        }
    });
    let upper: Vec<Set> = upper.collect();
    let mut channels = assemble_band(sets, kept, resolution, core)?;
    let upper = assemble_band(upper, kept, resolution, None)?;
    history.truncate(channels.len());

    let rate_of = |(low, high): (&Channel, &Channel)| {
        let bands = 1 + !high.samples.is_empty() as u32;
        low.sample_rate * bands
    };
    let rates: Vec<u32> = channels.iter().zip(&upper).map(rate_of).collect();
    let sample_rate = rates.iter().copied().max().unwrap_or(0);
    let is_power =
        |rate: u32| rate > 0 && sample_rate % rate == 0 && (sample_rate / rate).is_power_of_two();
    if !rates.iter().copied().all(is_power) {
        return Err(Error::Unsupported(
            "XLL channel sets whose sampling frequencies do not double",
        ));
    }
    if channels
        .iter()
        .all(|channel| channel.sample_rate == sample_rate)
    {
        *joints = Joints::default();
    } else {
        let layout = channels.iter().map(|c| (c.speaker, c.sample_rate));
        complete &= joints.prepare(layout.collect(), &history);
        // What has a lower sampling frequency is the lower band of a signal with
        // nothing in the upper one.
        complete &= rates.iter().all(|&rate| rate == sample_rate);
        for ((low, high), delays) in channels.iter_mut().zip(upper).zip(&mut joints.delays) {
            let mut high = high.samples;
            for delays in delays {
                if low.sample_rate == sample_rate {
                    break;
                }
                high.resize(low.samples.len(), 0);
                low.samples = bands::join(std::mem::take(&mut low.samples), high, delays);
                low.sample_rate *= 2;
                high = Vec::new();
            }
        }
    }
    let length = channels[0].samples.len();
    if channels
        .iter()
        .any(|channel| channel.samples.len() != length)
    {
        return Err(Error::Malformed("XLL channel sets of different lengths"));
    }

    let limit = 1i64 << (resolution - 1);
    for v in channels.iter_mut().flat_map(|channel| &mut channel.samples) {
        *v = (i64::from(*v).clamp(-limit, limit - 1) << (bits - resolution)) as i32;
    }
    let mut out = Output {
        speakers: channels.iter().map(|channel| channel.speaker).collect(),
        samples: channels
            .into_iter()
            .map(|channel| channel.samples)
            .collect(),
        sample_rate,
        bits,
        complete,
    };
    if mappings.iter().any(|(_, mapping)| mapping.is_some()) {
        let feeds = |(count, mapping): &(usize, Option<Mapping>)| {
            mapping
                .as_ref()
                .map_or(*count, |mapping| mapping.gains.len())
        };
        if mappings.iter().map(feeds).sum::<usize>() > MAX_CHANNELS {
            return Err(Error::Unsupported("more than 256 loudspeakers"));
        }
        map_to_speakers(&mut out, &mappings);
    }
    Ok(out)
}

/// The scales in Q15 that leave room for the sets `left_out` in the channels of
/// `kept`. The mix of them is here at the level of the source.
fn scales_for(left_out: &[Set], kept: &[Set]) -> Vec<i64> {
    let count = kept.iter().map(|set| set.header.channels).sum();
    let mut scales = vec![1 << 15; count];
    for set in left_out.iter().filter(|set| set.header.is_mixed_in()) {
        for (scale, target) in scales.iter_mut().zip(&set.header.downmix) {
            let sign = if target.negative { -1 } else { 1 };
            *scale = product(*scale, sign * target.scale, 15);
        }
    }
    scales
}

/// Makes loudspeaker feeds of the sets that have a [`Mapping`]. Feeds of several
/// sets for the same place are added.
fn map_to_speakers(out: &mut Output, mappings: &[(usize, Option<Mapping>)]) {
    let length = out.samples.first().map_or(0, Vec::len);
    let mut feeds: Vec<(u32, Vec<f64>)> = Vec::new();
    let mut first = 0;
    for (channels, mapping) in mappings {
        let sources = &out.samples[first..first + channels];
        let named = &out.speakers[first..first + channels];
        first += channels;
        let (speakers, gains) = match mapping {
            Some(mapping) => {
                let speakers = mapping.speakers.map(layout::from_single_mask);
                let unknown = || vec![0; mapping.gains.len()];
                (speakers.unwrap_or_else(unknown), mapping.gains.clone())
            }
            None => {
                let only = |ch: usize| (0..*channels).map(|n| f64::from(n == ch)).collect();
                (named.to_vec(), (0..*channels).map(only).collect())
            }
        };
        for (speaker, gains) in speakers.into_iter().zip(gains) {
            let same = |(other, _): &(u32, Vec<f64>)| speaker != 0 && *other == speaker;
            let at = feeds.iter().position(same).unwrap_or_else(|| {
                feeds.push((speaker, vec![0.0; length]));
                feeds.len() - 1
            });
            for (gain, source) in gains
                .into_iter()
                .zip(sources)
                .filter(|(gain, _)| *gain != 0.0)
            {
                for (v, &s) in feeds[at].1.iter_mut().zip(source) {
                    *v += f64::from(s) * gain;
                }
            }
        }
    }
    let limit = f64::from(1u32 << (out.bits - 1));
    let whole = |v: &f64| v.round().clamp(-limit, limit - 1.0) as i32;
    out.speakers = feeds.iter().map(|feed| feed.0).collect();
    out.samples = feeds
        .iter()
        .map(|feed| feed.1.iter().map(whole).collect())
        .collect();
    out.complete = false;
}

/// One band of the first `kept` sets, with samples of `resolution` bits. Narrower
/// ones get zeros at the end: all have to be alike before a mix is taken out
/// (clause 8.3.2, `pnBitWidthAdjPerCh`).
fn assemble_band(
    mut sets: Vec<Set>,
    kept: usize,
    resolution: u32,
    core: Option<&CorePcm>,
) -> Result<Vec<Channel>, Error> {
    let scales = core_scales(&sets);
    let gains = nested_gains(&sets);
    let mix_scales = scales_for(&sets[kept..], &sets[..kept]);
    let mut out: Vec<Channel> = Vec::new();
    for (set, gains) in sets.iter_mut().zip(gains).take(kept) {
        let header = &set.header;
        let sample_rate = header.band_rate();
        let speakers = match header.speakers {
            Some(mask) => layout::from_single_mask(mask),
            None if header.needs_core() => {
                return Err(Error::Unsupported(
                    "lossless residual without a speaker mask",
                ))
            }
            None => vec![0; header.channels],
        };
        if speakers.len() != header.channels {
            return Err(Error::Malformed("XLL speaker mask"));
        }
        for (ch, samples) in set.samples.iter_mut().enumerate() {
            if header.independent >> ch & 1 == 0 {
                let scale = scales[out.len() + ch];
                // The residual was taken after the low part, so the core is
                // rounded to the width of the high part.
                let shift = 24 - header.resolution as i32 + set.low[ch].shift as i32;
                add_core(samples, speakers[ch], scale, shift, sample_rate, core)?;
            }
            set.low[ch].append_to(samples);
            let empty = resolution - header.resolution;
            if empty > 0 {
                samples.iter_mut().for_each(|v| *v = v.wrapping_shl(empty));
            }
        }
        if header.is_mixed_in() {
            if header.downmix.len() > out.len() {
                return Err(Error::Malformed("XLL downmix targets"));
            }
            for (gains, target) in gains.iter().zip(&mut out) {
                if target.sample_rate != sample_rate && gains.iter().any(|&gain| gain != 0) {
                    return Err(Error::Unsupported(
                        "XLL mix of channels with different sampling frequencies",
                    ));
                }
                undo_downmix(&mut target.samples, gains, &set.samples);
            }
        }
        let samples = std::mem::take(&mut set.samples).into_iter();
        out.extend(
            speakers
                .into_iter()
                .zip(samples)
                .map(|(speaker, samples)| Channel {
                    speaker,
                    sample_rate,
                    samples,
                }),
        );
    }
    for (channel, scale) in out.iter_mut().zip(mix_scales) {
        if scale != 1 << 15 {
            for v in &mut channel.samples {
                *v = product(i64::from(*v), scale as i32, 15) as i32;
            }
        }
    }
    Ok(out)
}

/// Adds the core channel at the same place, multiplied by `scale` and
/// rounded by `shift` bits, which are less than 0 for more than the 24 of a core.
fn add_core(
    samples: &mut [i32],
    speaker: u32,
    scale: CoreScale,
    shift: i32,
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
    let (up, shift) = ((-shift).max(0), shift.max(0));
    let half = (1 << shift) >> 1;
    for (v, &lossy) in samples.iter_mut().zip(lossy) {
        let mut lossy = (lossy as i64 * scale.factor + (1 << 15)) >> 16;
        if !scale.mixed {
            lossy = clip24(lossy) as i64;
        }
        *v = v.wrapping_add((((lossy << up) + half) >> shift) as i32);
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
