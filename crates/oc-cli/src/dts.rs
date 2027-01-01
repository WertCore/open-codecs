//! DTS and DTS-HD: what a stream is, and its decoder for [`crate::sound`].

use oc_dts::substream::{component, Asset, Substream};
use oc_dts::{stream, Contents, Decoder, Error, Frame, Options, Profile, Samples};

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
    /// The audio assets and presentations there are.
    pub contents: Contents,
}

/// What a file has one of: sample rate, channels, speakers and bits.
pub type Key = (u32, usize, u32, u32);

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
    options: Options,
    found: Vec<(Info, usize)>,
    undecodable: Option<Info>,
    contents: Contents,
}

impl Describer {
    /// So many units are enough.
    pub const UNITS: usize = 32;

    pub fn new(options: Options) -> Describer {
        Describer {
            decoder: Decoder::with_options(options),
            options,
            found: Vec::new(),
            undecodable: None,
            contents: Contents::default(),
        }
    }

    pub fn add(&mut self, unit: &[u8]) {
        // Not every unit has to list them.
        let contents = Contents::of(unit);
        let size = |contents: &Contents| (contents.assets.len(), contents.presentations.len());
        if size(&contents) > size(&self.contents) {
            self.contents = contents;
        }
        let info = match self.decoder.decode_frame(unit) {
            Ok(frame) => Info::from(&frame),
            Err(error) => {
                if self.undecodable.is_none() {
                    self.undecodable = undecodable(unit, error, self.options.asset);
                }
                return;
            }
        };
        let same = |(other, _): &&mut (Info, usize)| other.format() == info.format();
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
        let mut info = common.map(|(info, _)| info).or(self.undecodable)?;
        info.contents = self.contents;
        Some(info)
    }
}

/// What the headers say about a unit that does not decode.
fn undecodable(unit: &[u8], error: Error, asset: u8) -> Option<Info> {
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
        contents: Contents::default(),
    };
    let range = match (core, list.first()) {
        (None, Some(range)) => range.start..range.end.min(unit.len()),
        _ => return Some(info),
    };
    let substream = Substream::read(unit.get(range)?, None).ok()?;
    let assets = Contents::of(unit).assets;
    let asset = assets.get(usize::from(asset)).and_then(Option::as_ref);
    let Some(asset) = asset else {
        return Some(info);
    };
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
            contents: Contents::default(),
        }
    }

    fn format(&self) -> Key {
        (
            self.sample_rate,
            self.channels,
            self.channel_mask,
            self.bits,
        )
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

/// What the descriptor of an audio asset says, as `comments, eng, 2 ch, 48000 Hz`.
pub fn asset_name(asset: Option<&Asset>) -> String {
    // Table 7-8.
    const KINDS: [&str; 15] = [
        "music",
        "effects",
        "dialogue",
        "comments",
        "for the visually impaired",
        "for the hearing impaired",
        "isolated music",
        "music and effects",
        "dialogue and comments",
        "effects and comments",
        "isolated music and comments",
        "isolated music and effects",
        "karaoke",
        "music, effects and dialogue",
        "complete",
    ];
    let Some(asset) = asset else {
        return "core without a descriptor".into();
    };
    let Some(details) = &asset.details else {
        return "without details".into();
    };
    let kind = details.kind.and_then(|kind| KINDS.get(kind as usize));
    let mut parts: Vec<String> = kind.map(|kind| kind.to_string()).into_iter().collect();
    // Three letters, or anything in a damaged file.
    let language = details
        .language
        .filter(|l| l.iter().all(u8::is_ascii_alphabetic));
    parts.extend(language.map(|l| l.iter().map(|&b| char::from(b)).collect()));
    parts.push(format!("{} ch", details.channels));
    parts.push(format!("{} Hz", details.sample_rate));
    parts.push(format!("{} bit", details.bits));
    let text = details.text.iter().flat_map(|text| text.chars());
    let text: String = text.filter(|c| !c.is_control()).take(80).collect();
    if !text.is_empty() {
        parts.push(format!("\"{text}\""));
    }
    parts.join(", ")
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
    /// What the track starts with, and what it has now.
    pub info: Info,
    current: Info,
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
            current: info.clone(),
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

    /// Goes on with the format of these units, if one of them decodes.
    pub fn follow<'a>(&mut self, units: impl Iterator<Item = &'a [u8]>) -> bool {
        let info = describe(units, self.options);
        let Some(info) = info.filter(|info| info.channels > 0 && info.unit > 0) else {
            return false;
        };
        self.decoder = Decoder::with_options(self.options);
        // What does not fit any more is damage, and not an early one.
        self.begun = true;
        self.current = info;
        true
    }

    pub fn current(&self) -> &Info {
        &self.current
    }

    /// The bits of the source if the output keeps them: the lossy formats have
    /// floats, which are written with 16.
    pub fn bits(&self) -> Option<u32> {
        (self.info.profile == Profile::MasterAudio).then_some(self.current.bits)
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
        let others = info.contents.assets.len().saturating_sub(1);
        if others > 0 && self.options.presentation.is_none() {
            notes.push(format!(
                "{others} other audio asset(s) in the stream, see --programme and --presentation"
            ));
        }
        if let Some(reason) = &self.reason {
            let count = self.partial;
            notes.push(format!(
                "{count} access unit(s) decoded only in part: {reason}"
            ));
        }
        notes
    }

    /// Decodes an access unit. One in another format than the track is silence of its
    /// length, before the first that fits. Later its format is returned.
    pub fn decode<T: Pcm>(
        &mut self,
        unit: &[u8],
        out: &mut Vec<T>,
    ) -> Result<Option<Key>, String> {
        let frame = self
            .decoder
            .decode_frame(unit)
            .map_err(|error| error.to_string())?;
        let info = Info::from(&frame);
        if self.current.format() == info.format() {
            self.begun = true;
            T::append(&frame.samples, frame.bits, out);
        } else if !self.begun && frame.dropped.is_none() && self.early < Dts::MOST_EARLY {
            self.early += 1;
            let rate = u64::from(frame.sample_rate.max(1));
            let frames = frame.len() as u64 * u64::from(self.current.sample_rate) / rate;
            let frames = frames.min(Dts::LONGEST.into()) as usize;
            out.resize(out.len() + frames * self.current.channels, T::default());
        } else {
            return match frame.dropped {
                Some(error) => Err(error.to_string()),
                None => Ok(Some(info.format())),
            };
        }
        self.info.lossless &= info.lossless;
        if let Some(error) = frame.dropped {
            self.partial += 1;
            self.damaged |= matches!(error, Error::Malformed(_));
            self.reason.get_or_insert(error);
        }
        Ok(None)
    }
}
