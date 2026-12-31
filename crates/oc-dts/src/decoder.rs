//! The decoder: access units in, PCM out.

use oc_bitstream::BitReader;

use crate::core::{Core, CoreFrame};
use crate::extension::{
    read_xbr, read_xch, read_xxch, speaker, ChannelSet, Noise, WideChannel, XbrChannel, WIDE, X96,
};
use crate::header::WordForm;
use crate::lossless::{self, CorePcm, Joints};
use crate::smoothing::Smoothing;
use crate::stream::substreams;
use crate::subband::{Channel, HISTORY};
use crate::substream::{component, Asset, Substream};
use crate::synthesis::{
    interpolate_lfe, interpolate_lossless_lfe, Filter, Real, Synthesis, System,
};
use crate::{layout, xll, Error};

/// What a decoder should do with a stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// Decode the core substream alone, as the first DTS decoders did.
    pub core_only: bool,
    /// Return the lossy formats as 24-bit integers from the filter bank that
    /// lossless decoding builds on, not as `f32`.
    pub fixed_point: bool,
}

/// The coding a frame uses, by the names the formats are sold under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    /// DTS Digital Surround: the core alone.
    Core,
    /// DTS-ES Discrete: a centre surround channel in the core substream.
    Es,
    /// DTS 96/24.
    NinetySix,
    /// DTS-HD High Resolution Audio.
    HighResolution,
    /// DTS-HD Master Audio.
    MasterAudio,
    /// DTS Express.
    Express,
}

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Profile::Core => "DTS",
            Profile::Es => "DTS-ES",
            Profile::NinetySix => "DTS 96/24",
            Profile::HighResolution => "DTS-HD HRA",
            Profile::MasterAudio => "DTS-HD MA",
            Profile::Express => "DTS Express",
        }
    }
}

/// Interleaved samples.
#[derive(Clone, Debug, PartialEq)]
pub enum Samples {
    /// Lossy formats, nominally within -1 to 1; peaks may exceed that.
    F32(Vec<f32>),
    /// Integers of [`Frame::bits`] bits.
    I32(Vec<i32>),
}

/// One decoded access unit.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub profile: Profile,
    pub sample_rate: u32,
    /// Sampling frequency of the source. It is higher than `sample_rate` when
    /// a lossless stream has frequency bands that are left out.
    pub source_rate: u32,
    pub channels: usize,
    /// Speakers as `WAVEFORMATEXTENSIBLE` bits, or 0 when that cannot say.
    pub channel_mask: u32,
    /// Bits of integer samples, or of the source for `f32` output.
    pub bits: u32,
    pub samples: Samples,
    /// Every sample is what the encoder was given. Lossless streams are also
    /// `false` where that has not been shown: the core has an LFE channel
    /// interpolated 128 times, there are four frequency bands (384 kHz) of
    /// which only the first is returned, or the first samples of a stream at
    /// 192 kHz depend on a frame that is not there.
    pub lossless: bool,
    /// The stream has more than the channels returned here, such as the height
    /// channels and objects of DTS:X.
    pub beyond: bool,
    /// An extension that was left out because it is damaged or unsupported.
    pub dropped: Option<Error>,
}

impl Frame {
    /// Samples per channel.
    pub fn len(&self) -> usize {
        let count = match &self.samples {
            Samples::F32(samples) => samples.len(),
            Samples::I32(samples) => samples.len(),
        };
        count / self.channels.max(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Filter bank state of one channel in one number system.
#[derive(Clone, Default)]
enum Bank<T: Real> {
    #[default]
    New,
    Narrow(Synthesis<T, 16>),
    Wide(Synthesis<T, 32>),
}

impl<T: System> Bank<T> {
    fn narrow(&mut self) -> &mut Synthesis<T, 16> {
        if !matches!(self, Bank::Narrow(_)) {
            *self = Bank::Narrow(Synthesis::default());
        }
        match self {
            Bank::Narrow(bank) => bank,
            _ => unreachable!(),
        }
    }

    fn wide(&mut self) -> &mut Synthesis<T, 32> {
        if !matches!(self, Bank::Wide(_)) {
            *self = Bank::Wide(Synthesis::default());
        }
        match self {
            Bank::Wide(bank) => bank,
            _ => unreachable!(),
        }
    }
}

/// Subband samples of a whole frame, core and extensions together.
struct Lossy {
    core: CoreFrame,
    /// Speakers of the core channels.
    speakers: Vec<u32>,
    sets: Vec<ChannelSet>,
    wide: bool,
    keep_mix: bool,
}

impl Lossy {
    /// Whether the rounding of every step up to the PCM is known.
    fn is_settled(&self) -> bool {
        self.core.header.lfe_factor != 128
    }
}

/// PCM of one number system by channel, with the speaker of each.
struct Planes<T> {
    speakers: Vec<u32>,
    samples: Vec<Vec<T>>,
    sample_rate: u32,
}

/// A DTS decoder. Feed it access units in stream order.
#[derive(Default)]
pub struct Decoder {
    options: Options,
    core: Core,
    extra: Vec<Channel>,
    wide: Vec<WideChannel>,
    noise: Noise,
    float_banks: Vec<Bank<f32>>,
    fixed_banks: Vec<Bank<f64>>,
    /// The last sample of the LFE channel, which X96 interpolates from.
    lfe_tail: f64,
    fixed: Vec<Option<Substream>>,
    lossless: Smoothing,
    joints: Joints,
    /// Sampling frequency of the last lossless frame.
    lossless_rate: u32,
}

impl Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_options(options: Options) -> Self {
        Decoder {
            options,
            ..Self::default()
        }
    }

    /// Forgets all state, for a jump to another place in the stream.
    pub fn reset(&mut self) {
        *self = Self::with_options(self.options);
    }

    /// Decodes one access unit: a core frame in any of its stored forms, the
    /// extension substreams after it, or both.
    pub fn decode_frame(&mut self, unit: &[u8]) -> Result<Frame, Error> {
        let (core_range, list) = substreams(unit).ok_or(Error::NoFrames)?;
        let mut dropped = None;
        let mut note = |error: Error| {
            dropped.get_or_insert(error);
        };

        let mut asset = None;
        if !self.options.core_only || core_range.is_none() {
            for range in &list {
                let data = &unit[range.start..range.end.min(unit.len())];
                match self.read_substream(data) {
                    Ok(found) if asset.is_none() => asset = Some((found, data)),
                    Ok(_) => {}
                    Err(error) => note(error),
                }
            }
        }

        let core_data = core_range.map(|range| {
            let form = WordForm::detect(unit).unwrap_or(WordForm::Big16);
            form.unpack(&unit[..range.end.min(unit.len())])
        });
        let inner_core = asset.as_ref().and_then(|(asset, data)| {
            let (start, end) = asset.core?;
            data.get(start..end)
        });
        let core_data = core_data.as_deref().or(inner_core);

        let mut lossy = None;
        if let Some(data) = core_data {
            let frame = match self.core.decode(data) {
                Ok(frame) => frame,
                Err(error) => {
                    self.lossless.reset();
                    self.joints = Joints::default();
                    return Err(error);
                }
            };
            let part = |range: Option<(usize, usize)>| {
                let (start, end) = range?;
                asset.as_ref()?.1.get(start..end)
            };
            let parts = asset.as_ref().map(|(asset, _)| ExtensionData {
                xbr: part(asset.xbr),
                xxch: part(asset.xxch),
                x96: part(asset.x96),
            });
            let parts = parts.unwrap_or_default();
            lossy = Some(self.read_extensions(data, frame, parts, &mut note));
        }

        let express = asset
            .as_ref()
            .is_some_and(|(asset, _)| asset.components & component::LBR != 0);
        if lossy.is_none() && express {
            return Err(Error::Unsupported("DTS Express (LBR) coding"));
        }

        let mut lossless = None;
        let has_lossless = asset.as_ref().is_some_and(|(asset, _)| asset.xll.is_some());
        let xll_data = asset
            .as_ref()
            .and_then(|(asset, data)| Some((asset, asset.xll?, data)));
        if let Some((asset, xll, data)) = xll_data {
            let data = &data[asset.xll_offset.min(data.len())..];
            let data = &data[..xll.size.min(data.len())];
            let feeds = asset.details.as_ref().map_or(true, |d| d.speaker_feeds);
            match self.lossless.push(&xll, asset.stream_id, data) {
                Ok(Some(frame)) => match xll::decode(&frame, feeds) {
                    Ok(sets) => {
                        self.lossless_rate = sets.list[0].header.band_rate();
                        lossless = Some(sets);
                    }
                    Err(error) => note(error),
                },
                Ok(None) => {}
                Err(error) => note(error),
            }
        }

        if lossless.is_none() {
            self.joints = Joints::default();
        }

        let profile = profile(lossy.as_ref(), asset.as_ref().map(|(asset, _)| asset));
        if !has_lossless && !self.options.fixed_point {
            let Some(lossy) = lossy else {
                return Err(dropped.unwrap_or(Error::Unsupported("asset without a core")));
            };
            let planes = self.synthesise::<f32>(&lossy, |decoder| &mut decoder.float_banks);
            return Ok(finish_float(
                profile,
                planes,
                lossy.core.header.source_bits,
                dropped,
            ));
        }
        if let Some(lossy) = &mut lossy {
            lossy.keep_mix = lossless.is_some();
            // The residual is one to the core alone, interpolated, even when the
            // core has an X96 extension: its public stream comes out clean only so.
            if has_lossless && self.lossless_rate == lossy.core.header.sample_rate * 2 {
                self.widen(lossy);
            }
        }
        let planes = lossy
            .as_ref()
            .map(|lossy| self.synthesise::<f64>(lossy, |decoder| &mut decoder.fixed_banks));
        match lossless {
            Some(sets) => {
                let settled = lossy.as_ref().map_or(true, Lossy::is_settled);
                let result =
                    finish_lossless(profile, sets, planes, settled, dropped, &mut self.joints);
                if result.is_err() {
                    self.joints = Joints::default();
                }
                result
            }
            None => {
                let Some(planes) = planes else {
                    return Err(dropped.unwrap_or(Error::Malformed("no lossless frame yet")));
                };
                Ok(finish_fixed(profile, planes, dropped))
            }
        }
    }

    /// Reads an extension substream header and returns its first asset.
    fn read_substream(&mut self, data: &[u8]) -> Result<Asset, Error> {
        let index = {
            let mut r = BitReader::new(data);
            r.skip(40)?;
            r.u(2)? as usize
        };
        self.fixed.resize(4, None);
        let substream = Substream::read(data, self.fixed[index].as_ref())?;
        let asset = substream
            .assets
            .first()
            .cloned()
            .ok_or(Error::Malformed("extension substream without assets"))?;
        if substream.fixed.is_some() {
            self.fixed[index] = Some(substream);
        }
        Ok(asset)
    }

    /// Adds the lossy extensions to the subband samples of the core.
    fn read_extensions(
        &mut self,
        data: &[u8],
        core: CoreFrame,
        parts: ExtensionData,
        note: &mut impl FnMut(Error),
    ) -> Lossy {
        let mut speakers = layout::core_speakers(core.header.arrangement).to_vec();
        let mut sets = Vec::new();
        let core_only = self.options.core_only;
        let xxch = parts.xxch.or(core.xxch.map(|at| &data[at..]));
        if let (false, Some(data)) = (core_only, xxch) {
            match read_xxch(data, &core, &self.core.channels, &mut self.extra) {
                Ok((mask, found)) => {
                    // The mask renames the core channels for this layout.
                    let mut named = layout::from_single_mask(mask & !speaker::LFE1);
                    if named.len() == speakers.len() {
                        named.sort_unstable();
                        speakers = named;
                    }
                    sets = found;
                }
                Err(error) => note(error),
            }
        } else if let (false, Some(at)) = (core_only, core.xch) {
            match read_xch(&data[at..], &core, &self.core.channels, &mut self.extra) {
                Ok(set) => sets.push(set),
                Err(error) => note(error),
            }
        }
        let extra: usize = sets.iter().map(|set| set.coding.len()).sum();
        self.extra.resize_with(extra, Channel::default);

        let mut groups = vec![core.coding.len()];
        groups.extend(sets.iter().map(|set| set.coding.len()));

        let mut wide = false;
        if !core_only && (parts.x96.is_some() || core.x96.is_some()) {
            let mut x96 = X96 {
                core: &core,
                groups: &groups,
                noise: &mut self.noise,
            };
            let result = match (parts.x96, core.x96) {
                (Some(data), _) => x96.read_substream_form(data, &mut self.wide),
                (None, Some(at)) => x96.read_core_form(&data[at..], &mut self.wide),
                (None, None) => Ok(()),
            };
            match result {
                Ok(()) => wide = true,
                Err(error) => note(error),
            }
        }
        if wide {
            self.add_core_to_wide(core.header.blocks);
        }

        if let (false, Some(data)) = (core_only, parts.xbr) {
            let codings = core
                .coding
                .iter()
                .chain(sets.iter().flat_map(|set| &set.coding));
            let channels = self.core.channels.iter_mut().chain(&mut self.extra);
            let mut wides = self.wide.iter_mut();
            let mut list: Vec<XbrChannel> = channels
                .zip(codings)
                .map(|(channel, coding)| XbrChannel {
                    channel,
                    wide: if wide { wides.next() } else { None },
                    coding,
                })
                .collect();
            if let Err(error) = read_xbr(data, &core, &groups, &mut list) {
                note(error);
            }
        }
        Lossy {
            core,
            speakers,
            sets,
            wide,
            keep_mix: false,
        }
    }

    /// Adds the 32 subbands of all channels to the lower half of 64.
    fn add_core_to_wide(&mut self, blocks: usize) {
        let narrow = self.core.channels.iter().chain(&self.extra);
        let total = self.core.channels.len() + self.extra.len();
        self.wide.resize_with(total, WideChannel::default);
        for (wide, narrow) in self.wide.iter_mut().zip(narrow) {
            if wide.rows.len() != HISTORY + blocks {
                wide.rows = vec![[0; WIDE]; HISTORY + blocks];
            }
            for (wide, narrow) in wide.rows.iter_mut().zip(&narrow.rows).skip(HISTORY) {
                for (wide, &narrow) in wide.iter_mut().zip(narrow) {
                    *wide += narrow;
                }
            }
        }
    }

    /// Interpolates the core, without X96, to twice its sampling frequency, with
    /// empty upper subbands (clause 6.2.3).
    fn widen(&mut self, lossy: &mut Lossy) {
        self.wide.clear();
        self.add_core_to_wide(lossy.core.header.blocks);
        lossy.wide = true;
    }

    /// Runs the filter banks and takes the extension channels out of the
    /// core channels.
    fn synthesise<T: System + Into<f64>>(
        &mut self,
        lossy: &Lossy,
        banks: impl Fn(&mut Self) -> &mut Vec<Bank<T>>,
    ) -> Planes<T> {
        let header = &lossy.core.header;
        let filter = if header.perfect_reconstruction {
            Filter::Perfect
        } else {
            Filter::NonPerfect
        };
        let count = self.core.channels.len() + self.extra.len();
        let mut list = std::mem::take(banks(self));
        list.resize_with(count, Bank::default);
        let blocks = header.blocks;
        let mut samples = Vec::with_capacity(count + 1);
        for (index, bank) in list.iter_mut().enumerate() {
            let mut out = Vec::with_capacity(blocks * if lossy.wide { 64 } else { 32 });
            if lossy.wide {
                bank.wide()
                    .run_double(&self.wide[index].rows[HISTORY..], &mut out);
            } else {
                let channel = match self.core.channels.get(index) {
                    Some(channel) => channel,
                    None => &self.extra[index - self.core.channels.len()],
                };
                bank.narrow()
                    .run(filter, &channel.rows[HISTORY..], &mut out);
            }
            samples.push(out);
        }
        *banks(self) = list;

        let pair = |samples: &mut Vec<Vec<T>>, at: usize| {
            let (a, b) = samples.split_at_mut(at + 1);
            for (a, b) in a[at].iter_mut().zip(&mut b[0]) {
                (*a, *b) = ((*a + *b).clip(), (*a - *b).clip());
            }
        };
        let front = lossy.speakers.iter().position(|&s| s == speaker::L);
        if header.front_sum_difference || header.arrangement == 3 {
            if let Some(at) = front {
                pair(&mut samples, at);
            }
        }
        if header.surround_sum_difference && matches!(header.arrangement, 8 | 9) {
            pair(&mut samples, lossy.core.coding.len() - 2);
        }

        let mut speakers = lossy.speakers.clone();
        for set in &lossy.sets {
            speakers.extend(layout::from_single_mask(set.speakers));
        }
        if header.lfe_factor > 0 {
            let mut out = Vec::with_capacity(blocks * 64);
            if lossy.keep_mix && header.lfe_factor == 64 {
                let exact = interpolate_lossless_lfe(&self.core.lfe);
                out.extend(exact.into_iter().map(T::from_f64));
            } else {
                interpolate_lfe(&self.core.lfe, header.lfe_factor, &mut out);
            }
            if lossy.wide {
                out = self.double_lfe(&out);
            }
            samples.push(out);
            speakers.push(speaker::LFE1);
        }
        // A lossless extension takes its own downmix apart, after the residual.
        if !lossy.keep_mix {
            remove_downmix(lossy, &speakers, &mut samples);
        }
        Planes {
            speakers,
            samples,
            sample_rate: header.sample_rate * if lossy.wide { 2 } else { 1 },
        }
    }

    /// Doubles the sampling frequency of the LFE channel, each output between
    /// two inputs at about a quarter of their distance.
    ///
    /// Table 6-11 prints a filter of five taps, half an output sample away
    /// from this one. Encoders do not use it: the lossless sweeps of the public
    /// 96 kHz streams come out clean only with straight lines (docs/dts.md).
    fn double_lfe<T: System + Into<f64>>(&mut self, input: &[T]) -> Vec<T> {
        // A quarter and three quarters but for 2.5 / 2^16, in Q23 (docs/dts.md).
        let [quarter, rest] = [2_097_471.0, 6_291_137.0].map(|v| T::from_f64(v / (1 << 23) as f64));
        let mut before = T::from_f64(self.lfe_tail);
        let mut out = Vec::with_capacity(input.len() * 2);
        for &v in input {
            out.push((v * quarter + before * rest).round());
            out.push((v * rest + before * quarter).round());
            before = v;
        }
        self.lfe_tail = before.into();
        out
    }
}

/// Fixed-size coding components in the extension substream.
#[derive(Clone, Copy, Default)]
struct ExtensionData<'a> {
    xbr: Option<&'a [u8]>,
    xxch: Option<&'a [u8]>,
    x96: Option<&'a [u8]>,
}

fn profile(lossy: Option<&Lossy>, asset: Option<&Asset>) -> Profile {
    let uses = |bits: u32| asset.is_some_and(|asset| asset.components & bits != 0);
    if uses(component::XLL) {
        Profile::MasterAudio
    } else if uses(component::LBR) {
        Profile::Express
    } else if uses(component::XBR | component::XXCH | component::X96 | component::CORE) {
        Profile::HighResolution
    } else {
        match lossy {
            Some(lossy) if lossy.wide => Profile::NinetySix,
            Some(lossy) if !lossy.sets.is_empty() => Profile::Es,
            _ => Profile::Core,
        }
    }
}

/// The encoder mixed extension channels into the core channels so that a core
/// decoder plays them all; take them out again, last set first. The LFE
/// channel comes last in `samples` and only has the scale of the mix.
fn remove_downmix<T: System>(lossy: &Lossy, speakers: &[u32], samples: &mut [Vec<T>]) {
    let coded: usize = lossy.sets.iter().map(|set| set.coding.len()).sum();
    let mut end = lossy.core.coding.len() + coded;
    let (samples, lfe) = samples.split_at_mut(end);
    for set in lossy.sets.iter().rev() {
        let start = end - set.coding.len();
        end = start;
        let Some(embedded) = &set.embedded else {
            continue;
        };
        let scale = T::from_f64(embedded.inverse_scale);
        let (lower, upper) = samples.split_at_mut(start);
        if embedded.inverse_scale != 1.0 {
            for v in lower.iter_mut().chain(lfe.iter_mut()).flatten() {
                *v = (*v * scale).round().clip();
            }
        }
        for (gains, source) in embedded.gains.iter().zip(upper.iter()) {
            for &(bit, gain) in gains {
                let same = |&s: &u32| layout::same_place(s, bit);
                let Some(target) = speakers[..start].iter().position(same) else {
                    continue;
                };
                let gain = T::from_f64(-gain * embedded.inverse_scale);
                for (v, &s) in lower[target].iter_mut().zip(source) {
                    *v = (*v + (s * gain).round()).clip();
                }
            }
        }
    }
}

fn interleave<S: Copy, D: Default + Clone>(
    planes: &[Vec<S>],
    order: &[usize],
    convert: impl Fn(S) -> D,
) -> Vec<D> {
    let count = order.len();
    let length = planes.iter().map(Vec::len).min().unwrap_or(0);
    let mut out = vec![D::default(); length * count];
    for (channel, &index) in order.iter().enumerate() {
        let samples = out[channel.min(length * count)..].iter_mut().step_by(count);
        for (out, &v) in samples.zip(&planes[index]) {
            *out = convert(v);
        }
    }
    out
}

fn finish_float(profile: Profile, planes: Planes<f32>, bits: u32, dropped: Option<Error>) -> Frame {
    let (order, channel_mask) = layout::output_order(&planes.speakers);
    Frame {
        profile,
        sample_rate: planes.sample_rate,
        source_rate: planes.sample_rate,
        channels: order.len(),
        channel_mask,
        bits,
        samples: Samples::F32(interleave(&planes.samples, &order, |v| v)),
        lossless: false,
        beyond: false,
        dropped,
    }
}

fn finish_fixed(profile: Profile, planes: Planes<f64>, dropped: Option<Error>) -> Frame {
    let (order, channel_mask) = layout::output_order(&planes.speakers);
    Frame {
        profile,
        sample_rate: planes.sample_rate,
        source_rate: planes.sample_rate,
        channels: order.len(),
        channel_mask,
        bits: 24,
        samples: Samples::I32(interleave(&planes.samples, &order, |v| v as i32)),
        lossless: false,
        beyond: false,
        dropped,
    }
}

fn finish_lossless(
    profile: Profile,
    sets: xll::Sets,
    planes: Option<Planes<f64>>,
    settled: bool,
    dropped: Option<Error>,
    joints: &mut Joints,
) -> Result<Frame, Error> {
    let core = planes.map(|planes| CorePcm {
        speakers: planes.speakers,
        samples: planes.samples,
        sample_rate: planes.sample_rate,
    });
    let beyond = sets.beyond;
    let list = sets.list;
    let from_core = list.iter().any(|set| set.header.needs_core());
    let source_rate = list.iter().map(|set| set.header.sample_rate).max();
    let source_rate = source_rate.unwrap_or(0);
    let (out, complete) = lossless::assemble(list, core.as_ref(), joints)?;
    let lossless = complete && (settled || !from_core);
    let (order, channel_mask) = layout::output_order(&out.speakers);
    Ok(Frame {
        profile,
        sample_rate: out.sample_rate,
        source_rate,
        channels: order.len(),
        channel_mask,
        bits: out.bits,
        samples: Samples::I32(interleave(&out.samples, &order, |v| v)),
        lossless,
        beyond,
        dropped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The encoder writes the state of its band filter into every frame. That
    /// ours is the same proves the filter without another decoder. For a local
    /// run: `OC_DTS_SAMPLES=<directory> cargo test -p oc-dts -- --ignored`.
    #[test]
    #[ignore = "needs sample files"]
    fn the_band_filter_has_the_state_of_the_encoder() {
        let directory = std::env::var("OC_DTS_SAMPLES").expect("OC_DTS_SAMPLES names a directory");
        let mut total = 0;
        for entry in std::fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            let extension = path.extension().and_then(|e| e.to_str());
            if !matches!(extension, Some("dts" | "dtshd")) {
                continue;
            }
            let data = std::fs::read(&path).unwrap();
            let mut decoder = Decoder::new();
            for unit in crate::stream::Units::new(&data) {
                let _ = decoder.decode_frame(unit);
            }
            let (channels, equal) = decoder.joints.checked;
            assert_eq!(channels, equal, "{}", path.display());
            total += channels;
        }
        println!("{total} channel histories compared");
        assert!(total > 0, "no stream above 96 kHz");
    }
}
