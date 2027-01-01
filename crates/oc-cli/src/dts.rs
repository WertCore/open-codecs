//! DTS and DTS-HD: what a stream is, and its decoder for [`crate::sound`].

use oc_dts::substream::{component, Substream};
use oc_dts::{stream, Decoder, Error, Frame, Options, Profile, Samples};

/// What the decoder makes of the start of a track.
#[derive(Clone, Debug, PartialEq)]
pub struct Info {
    pub profile: Profile,
    pub sample_rate: u32,
    /// Of the source, if more than what is decoded.
    pub source_rate: u32,
    pub channels: usize,
    pub channel_mask: u32,
    pub bits: u32,
    pub lossless: bool,
    /// Data beyond the channels that are decoded, as DTS:X has.
    pub beyond: bool,
    /// Samples per channel in an access unit.
    pub unit: usize,
    /// Why the track does not decode, or not completely.
    pub problem: Option<Error>,
}

/// `A_DTS`, `A_DTS/EXPRESS` and `A_DTS/LOSSLESS`.
pub fn is_matroska_dts(codec_id: &str) -> bool {
    codec_id == "A_DTS" || codec_id.starts_with("A_DTS/")
}

/// Describes a stream by its first access units.
pub fn describe<'a>(units: impl Iterator<Item = &'a [u8]>, options: Options) -> Option<Info> {
    let mut describer = Describer::new(options);
    units
        .take(Describer::UNITS)
        .for_each(|unit| describer.add(unit));
    describer.finish()
}

/// The first units of a stream, or of a recording, may lack extensions that later
/// ones have. The most common description is that of the stream.
pub struct Describer {
    decoder: Decoder,
    found: Vec<(Info, usize)>,
    undecodable: Option<Info>,
}

impl Describer {
    /// So many units are enough.
    pub const UNITS: usize = 32;

    pub fn new(options: Options) -> Describer {
        Describer {
            decoder: Decoder::with_options(options),
            found: Vec::new(),
            undecodable: None,
        }
    }

    pub fn add(&mut self, unit: &[u8]) {
        let info = match self.decoder.decode_frame(unit) {
            Ok(frame) => Info::from(&frame),
            Err(error) => {
                if self.undecodable.is_none() {
                    self.undecodable = undecodable(unit, error);
                }
                return;
            }
        };
        let same = |(other, _): &&mut (Info, usize)| other.same_format(&info);
        if let Some((other, count)) = self.found.iter_mut().find(same) {
            *count += 1;
            // A frame of silence can do without the core.
            other.lossless &= info.lossless;
            other.beyond |= info.beyond;
            if other.problem.is_none() {
                other.problem = info.problem;
            }
        } else {
            self.found.push((info, 1));
        }
    }

    pub fn finish(self) -> Option<Info> {
        let common = self.found.into_iter().max_by_key(|(_, count)| *count);
        common.map(|(info, _)| info).or(self.undecodable)
    }
}

/// What the headers say about a unit that does not decode.
fn undecodable(unit: &[u8], error: Error) -> Option<Info> {
    let (core, list) = stream::substreams(unit)?;
    let mut info = Info {
        profile: Profile::Core,
        sample_rate: 0,
        source_rate: 0,
        channels: 0,
        channel_mask: 0,
        bits: 0,
        lossless: false,
        beyond: false,
        unit: 0,
        problem: Some(error),
    };
    let range = match (core, list.first()) {
        (None, Some(range)) => range.start..range.end.min(unit.len()),
        _ => return Some(info),
    };
    let substream = Substream::read(unit.get(range)?, None).ok()?;
    let asset = substream.assets.first()?;
    if asset.components & component::LBR != 0 {
        info.profile = Profile::Express;
    }
    if let Some(details) = &asset.details {
        info.sample_rate = details.sample_rate;
        info.source_rate = details.sample_rate;
        info.channels = details.channels;
        info.bits = details.bits;
    }
    if let Some(fixed) = &substream.fixed {
        let clock = fixed.clock_rate().unwrap_or(0) as u64;
        let samples = fixed.duration as u64 * info.sample_rate as u64;
        info.unit = samples.checked_div(clock).unwrap_or(0) as usize;
    }
    Some(info)
}

impl Info {
    fn from(frame: &Frame) -> Info {
        Info {
            profile: frame.profile,
            sample_rate: frame.sample_rate,
            source_rate: frame.source_rate,
            channels: frame.channels,
            channel_mask: frame.channel_mask,
            bits: frame.bits,
            lossless: frame.lossless,
            beyond: frame.beyond,
            unit: frame.len(),
            problem: frame.dropped.clone(),
        }
    }

    fn same_format(&self, other: &Info) -> bool {
        let key = |info: &Info| {
            (
                info.sample_rate,
                info.channels,
                info.channel_mask,
                info.bits,
            )
        };
        key(self) == key(other)
    }
}

impl std::fmt::Display for Info {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}, {} bit, {} Hz, {} ch",
            self.profile.name(),
            self.bits,
            self.sample_rate,
            self.channels
        )
    }
}

/// Samples of a WAVE file, or of raw floats.
pub trait Pcm: Copy + Default {
    fn append(samples: &Samples, bits: u32, out: &mut Vec<Self>);
}

impl Pcm for f32 {
    fn append(samples: &Samples, bits: u32, out: &mut Vec<f32>) {
        let scale = 1.0 / (1u64 << (bits.max(1) - 1)) as f32;
        match samples {
            Samples::F32(samples) => out.extend_from_slice(samples),
            Samples::I32(samples) => out.extend(samples.iter().map(|&v| v as f32 * scale)),
        }
    }
}

impl Pcm for i32 {
    fn append(samples: &Samples, bits: u32, out: &mut Vec<i32>) {
        let full = (1i64 << (bits.max(1) - 1)) as f64;
        match samples {
            Samples::I32(samples) => out.extend_from_slice(samples),
            Samples::F32(samples) => out.extend(samples.iter().map(|&v| {
                let whole = (f64::from(v) * full).round();
                whole.clamp(-full, full - 1.0) as i32
            })),
        }
    }
}

/// The decoder of a track, and what it has seen of it.
pub struct Dts {
    pub info: Info,
    options: Options,
    decoder: Decoder,
    /// Units before the first one in the format of the track.
    early: usize,
    begun: bool,
    /// Units of which an extension is damaged or not supported, and the first
    /// reason.
    partial: usize,
    reason: Option<Error>,
    damaged: bool,
}

impl Dts {
    /// The most samples per channel of a unit: two bands of a lossless frame.
    pub const LONGEST: u32 = 2 * 8192;
    /// A lossless stream may start with so many units that need others before
    /// them. That is far more than the buffer of the standard lasts.
    const MOST_EARLY: usize = 64;

    pub fn new(info: Info, options: Options) -> Dts {
        Dts {
            info,
            options,
            decoder: Decoder::with_options(options),
            early: 0,
            begun: false,
            partial: 0,
            reason: None,
            damaged: false,
        }
    }

    /// Forgets what came before.
    pub fn start(&mut self) {
        *self = Dts::new(self.info.clone(), self.options);
    }

    /// The bits of the source if the output keeps them: the lossy formats have
    /// floats, which are written with 16.
    pub fn bits(&self) -> Option<u32> {
        (self.info.profile == Profile::MasterAudio).then_some(self.info.bits)
    }

    pub fn name(&self) -> String {
        let name = self.info.profile.name();
        match (self.bits(), self.info.lossless) {
            (Some(bits), true) => format!("{name} of {bits} bits (lossless)"),
            (Some(bits), false) => format!("{name} of {bits} bits"),
            (None, _) => name.to_string(),
        }
    }

    /// An extension was damaged, so some sound is not what it should be.
    pub fn is_damaged(&self) -> bool {
        self.damaged
    }

    /// What a listener should know about the output.
    pub fn notes(&self) -> Vec<String> {
        let info = &self.info;
        let mut notes = Vec::new();
        if info.source_rate > info.sample_rate {
            notes.push(format!(
                "the source has {} Hz; only the band that {} Hz can hold is decoded",
                info.source_rate, info.sample_rate
            ));
        }
        if info.beyond {
            notes.push("only the channel bed is decoded; the stream has more (DTS:X)".into());
        }
        if let Some(reason) = &self.reason {
            let count = self.partial;
            notes.push(format!(
                "{count} access unit(s) decoded only in part: {reason}"
            ));
        }
        notes
    }

    /// Decodes an access unit. One in another format than the track is silence of
    /// its length, before the first that fits, and later an error.
    pub fn decode<T: Pcm>(&mut self, unit: &[u8], out: &mut Vec<T>) -> Result<usize, String> {
        let frame = self
            .decoder
            .decode_frame(unit)
            .map_err(|error| error.to_string())?;
        let info = Info::from(&frame);
        if self.info.same_format(&info) {
            self.begun = true;
            T::append(&frame.samples, frame.bits, out);
        } else if !self.begun && frame.dropped.is_none() && self.early < Dts::MOST_EARLY {
            self.early += 1;
            let rate = u64::from(frame.sample_rate.max(1));
            let frames = frame.len() as u64 * u64::from(self.info.sample_rate) / rate;
            let frames = frames.min(Dts::LONGEST.into()) as usize;
            out.resize(frames * self.info.channels, T::default());
        } else {
            let reason = frame.dropped.map(|error| error.to_string());
            return Err(reason.unwrap_or_else(|| format!("the stream changes to {info}")));
        }
        self.info.lossless &= info.lossless;
        if let Some(error) = frame.dropped {
            self.partial += 1;
            self.damaged |= matches!(error, Error::Malformed(_));
            self.reason.get_or_insert(error);
        }
        Ok(unit.len())
    }
}
