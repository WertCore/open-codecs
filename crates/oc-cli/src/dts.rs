//! DTS and DTS-HD tracks: raw streams, `.dtshd`, WAVE, Matroska, MP4 and
//! MPEG-TS files.

use std::borrow::Cow;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use oc_dts::stream::{self, Units};
use oc_dts::substream::{component, Substream};
use oc_dts::{Decoder, Error, Frame, Options, Profile, Samples};

/// How far into the samples of a WAVE file a stream may start.
const WAVE_LEAD: usize = 1 << 14;

/// A track that is ready to decode.
pub struct Track<'a> {
    pub container: &'static str,
    data: Data<'a>,
}

enum Data<'a> {
    Stream(Cow<'a, [u8]>),
    Packets(Vec<&'a [u8]>),
}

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

/// What [`Track::write`] did.
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    pub info: Info,
    /// Samples per channel.
    pub samples: u64,
    pub units: usize,
    /// Units that could not be decoded, and the first reason.
    pub failed: usize,
    pub first_error: Option<Error>,
    /// Units that only decoded in part.
    pub partial: usize,
}

/// The first audio track of `data`, if that is DTS. `None` is for files of
/// other formats and codecs, which are not looked at any further.
pub fn find(data: &[u8]) -> Result<Option<Track<'_>>, String> {
    let (container, data) = if stream::is_dts(data, 0) {
        ("a raw stream", Data::Stream(Cow::Borrowed(data)))
    } else if let Some(samples) = oc_wav::data_chunk(data) {
        // Players took these for PCM, which is what the header may say.
        if !stream::is_dts(samples, WAVE_LEAD) {
            return Ok(None);
        }
        ("WAVE", Data::Stream(Cow::Borrowed(samples)))
    } else if oc_mkv::is_mkv(data) {
        let movie = oc_mkv::Movie::open(data).map_err(|error| error.to_string())?;
        let Some(track) = movie.audio_track().filter(|t| is_matroska_dts(&t.codec_id)) else {
            return Ok(None);
        };
        let index = movie.track_index(track.number);
        let samples = movie
            .samples
            .iter()
            .filter(|s| Some(s.track) == index && !s.discardable);
        ("Matroska", Data::Packets(samples.map(|s| s.data).collect()))
    } else if data.get(4..8) == Some(b"ftyp") {
        let movie = oc_mp4::parse(data).map_err(|error| error.to_string())?;
        let track = movie.audio_track().filter(|track| {
            let entry = track.sample_entry.as_ref();
            entry.is_some_and(|entry| entry.is_dts())
        });
        match track {
            Some(track) => ("MP4", Data::Packets(mp4_packets(data, track)?)),
            None => return Ok(None),
        }
    } else if oc_ts::is_ts(data) {
        let movie = oc_ts::Movie::open(data).map_err(|error| error.to_string())?;
        let track = movie.audio_track().filter(|t| t.codec == oc_ts::Codec::Dts);
        let Some(index) = track.and_then(|track| movie.track_index(track.pid)) else {
            return Ok(None);
        };
        // Access units do not have to start with a PES packet.
        let mut joined = Vec::new();
        for sample in movie.track_samples(index) {
            joined.extend_from_slice(&sample.data);
        }
        ("MPEG-TS", Data::Stream(Cow::Owned(joined)))
    } else {
        return Ok(None);
    };
    Ok(Some(Track { container, data }))
}

/// `A_DTS`, `A_DTS/EXPRESS` and `A_DTS/LOSSLESS`.
pub fn is_matroska_dts(codec_id: &str) -> bool {
    codec_id == "A_DTS" || codec_id.starts_with("A_DTS/")
}

fn mp4_packets<'a>(data: &'a [u8], track: &oc_mp4::Track) -> Result<Vec<&'a [u8]>, String> {
    let samples = mp4_samples(track, data.len() as u64)?;
    // They lie within the data, so they are `usize`.
    let packet = |(offset, size): (u64, u32)| &data[offset as usize..][..size as usize];
    Ok(samples.into_iter().map(packet).collect())
}

/// Offset and size of the samples of a track, checked against the size of the
/// file before anything is read.
pub fn mp4_samples(track: &oc_mp4::Track, file_size: u64) -> Result<Vec<(u64, u32)>, String> {
    let samples = track.sample_table();
    let ends = |&(offset, size): &(u64, u32)| offset.checked_add(size as u64);
    if !samples.iter().all(|s| ends(s).is_some_and(|end| end <= file_size)) {
        return Err("a sample runs past the end of the file".into());
    }
    // Samples can be anywhere, so the table of a small file could name the
    // same ones over and over.
    if samples.iter().map(|&(_, size)| size as u64).sum::<u64>() > file_size {
        return Err("the samples of the DTS track are larger than the file".into());
    }
    Ok(samples)
}

/// Describes a stream by its first access units.
pub fn describe<'a>(units: impl Iterator<Item = &'a [u8]>, options: Options) -> Option<Info> {
    let mut decoder = Decoder::with_options(options);
    let mut found: Vec<(Info, usize)> = Vec::new();
    let mut failed = None;
    // The first units of a stream, or of a recording, may lack extensions that
    // later ones have. The most common description is that of the stream.
    for unit in units.take(32) {
        match decoder.decode_frame(unit) {
            Ok(frame) => {
                let info = Info::from(&frame);
                match found.iter_mut().find(|(other, _)| other.same_format(&info)) {
                    Some((other, count)) => {
                        *count += 1;
                        // A frame of silence can do without the core.
                        other.lossless &= info.lossless;
                        other.beyond |= info.beyond;
                        if other.problem.is_none() {
                            other.problem = info.problem;
                        }
                    }
                    None => found.push((info, 1)),
                }
            }
            Err(error) => {
                failed.get_or_insert((unit, error));
            }
        }
    }
    let common = found.into_iter().max_by_key(|(_, count)| *count);
    common.map(|(info, _)| info).or_else(|| {
        let (unit, error) = failed?;
        undecodable(unit, error)
    })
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

impl Track<'_> {
    /// The access units in order.
    pub fn units(&self) -> Box<dyn Iterator<Item = &[u8]> + '_> {
        match &self.data {
            Data::Stream(data) => Box::new(Units::new(data)),
            Data::Packets(packets) => Box::new(packets.iter().copied()),
        }
    }

    /// Decodes into a WAVE file, or with `raw` into floats. Master Audio keeps
    /// its bit depth; the lossy formats have none and get 16 bits.
    ///
    /// Units that do not decode are left out and counted. Those in another
    /// format than the stream, because an extension of them is damaged, become
    /// silence of the same length. After an error there is no file.
    pub fn write(&self, path: &Path, raw: bool, options: Options) -> Result<Summary, String> {
        let info = describe(self.units(), options).ok_or("no DTS frames found")?;
        let mut output = Output::new(path, &info, raw);
        let mut summary = Summary {
            info,
            samples: 0,
            units: 0,
            failed: 0,
            first_error: None,
            partial: 0,
        };
        let result = self.write_units(&mut output, &mut summary, options);
        if let Err(error) = result.and_then(|()| output.finish()) {
            output.remove();
            return Err(error);
        }
        Ok(summary)
    }

    fn write_units(
        &self,
        output: &mut Output,
        summary: &mut Summary,
        options: Options,
    ) -> Result<(), String> {
        let mut decoder = Decoder::with_options(options);
        for unit in self.units() {
            summary.units += 1;
            let frame = match decoder.decode_frame(unit) {
                Ok(frame) => frame,
                Err(error) => {
                    summary.failed += 1;
                    summary.first_error.get_or_insert(error);
                    continue;
                }
            };
            let info = Info::from(&frame);
            let whole = summary.info.same_format(&info);
            if frame.dropped.is_some() || !whole {
                summary.partial += 1;
            }
            if summary.first_error.is_none() {
                summary.first_error.clone_from(&frame.dropped);
            }
            summary.info.lossless &= info.lossless;
            let count = if whole {
                frame.len() as u64
            } else {
                let rate = frame.sample_rate.max(1) as u64;
                frame.len() as u64 * summary.info.sample_rate as u64 / rate
            };
            output.add(count)?;
            summary.samples += count;
            if whole {
                output.write(&frame.samples)?;
            } else {
                let silence = vec![0; count as usize * summary.info.channels];
                output.write(&Samples::I32(silence))?;
            }
        }
        match &summary.first_error {
            Some(error) if summary.samples == 0 => Err(error.to_string()),
            _ => Ok(()),
        }
    }
}

/// The file that is being written.
struct Output<'a> {
    path: &'a Path,
    raw: bool,
    channels: usize,
    sample_rate: u32,
    channel_mask: u32,
    /// Of the source, and in the file.
    source_bits: u32,
    bits: u32,
    /// Bytes of samples so far.
    written: u64,
    file: Option<BufWriter<File>>,
    bytes: Vec<u8>,
}

impl<'a> Output<'a> {
    fn new(path: &'a Path, info: &Info, raw: bool) -> Self {
        let keeps_depth = info.profile == Profile::MasterAudio;
        Output {
            path,
            raw,
            channels: info.channels,
            sample_rate: info.sample_rate,
            channel_mask: info.channel_mask,
            source_bits: info.bits,
            bits: if keeps_depth { info.bits } else { 16 },
            written: 0,
            file: None,
            bytes: Vec::new(),
        }
    }

    fn failed(&self, error: std::io::Error) -> String {
        format!("{}: {error}", self.path.display())
    }

    fn header(&self) -> Result<Vec<u8>, String> {
        if self.raw {
            return Ok(Vec::new());
        }
        oc_wav::pcm_header(
            self.channels as u16,
            self.sample_rate,
            self.bits,
            self.channel_mask,
            self.written,
        )
        .map_err(|error| error.to_string())
    }

    /// Counts samples per channel, or fails if the file cannot have that many.
    fn add(&mut self, samples: u64) -> Result<(), String> {
        let bytes = if self.raw { 4 } else { self.bits.div_ceil(8) };
        let more = samples.checked_mul(self.channels as u64 * bytes as u64);
        let written = more.and_then(|more| self.written.checked_add(more));
        self.written = written.ok_or("the audio is too long")?;
        self.header().map(|_| ())
    }

    fn write(&mut self, samples: &Samples) -> Result<(), String> {
        self.bytes.clear();
        let full = 1.0 / (1u64 << (self.source_bits.max(1) - 1)) as f32;
        match samples {
            Samples::F32(v) if self.raw => {
                self.bytes.extend(v.iter().flat_map(|v| v.to_le_bytes()));
            }
            Samples::I32(v) if self.raw => {
                let floats = v.iter().map(|&v| v as f32 * full);
                self.bytes.extend(floats.flat_map(f32::to_le_bytes));
            }
            Samples::F32(v) => {
                let scale = ((1u64 << (self.bits - 1)) - 1) as f32;
                let whole = v
                    .iter()
                    .map(|v| (v.clamp(-1.0, 1.0) * scale).round() as i32);
                oc_wav::pack_pcm(&whole.collect::<Vec<_>>(), self.bits, &mut self.bytes);
            }
            Samples::I32(v) => oc_wav::pack_pcm(v, self.bits, &mut self.bytes),
        }
        self.write_bytes()
    }

    fn write_bytes(&mut self) -> Result<(), String> {
        let mut file = match self.file.take() {
            Some(file) => file,
            None => {
                // Not a WAVE file until it is complete.
                let blank = vec![0; self.header()?.len()];
                let file = File::create(self.path).map_err(|e| self.failed(e))?;
                let mut file = BufWriter::new(file);
                file.write_all(&blank).map_err(|e| self.failed(e))?;
                file
            }
        };
        let result = file.write_all(&self.bytes);
        self.file = Some(file);
        result.map_err(|e| self.failed(e))
    }

    fn finish(&mut self) -> Result<(), String> {
        self.bytes.clear();
        self.bytes.resize((self.written % 2) as usize, 0);
        self.write_bytes()?;
        let header = self.header()?;
        let Some(file) = &mut self.file else {
            return Ok(());
        };
        file.seek(SeekFrom::Start(0))
            .and_then(|_| file.write_all(&header))
            .and_then(|()| file.flush())
            .map_err(|e| self.failed(e))
    }

    /// Takes back a file that was begun.
    fn remove(&mut self) {
        if self.file.take().is_some() && self.path.is_file() {
            let _ = std::fs::remove_file(self.path);
        }
    }
}
