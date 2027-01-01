use std::collections::VecDeque;
use std::io::{Cursor, Read, SeekFrom};
use std::sync::Arc;

use oc_dts::stream;

use super::flac::{self, Flac};
use super::joined::Joined;
use super::mpeg::{self, Mpeg};
use super::opus::{self, Opus};
use super::output::Writer;
use super::packets::{Form, Packets, Place, Source};
use super::pages;
use super::program::{find_sound, is_program_stream, Sound};
use super::surround;
use super::vorbis::{self, Vorbis};
use super::{play, Played, Span, TOO_LARGE};
use crate::ac3::{self, is_matroska_ac3, Ac3};
use crate::dts::{is_matroska_dts, Describer, Dts, Info};

/// A codec that is decoded packet by packet, and what it needs to know.
pub enum Codec {
    Alac(oc_alac::Config),
    Aac(oc_aac::Config),
    Vorbis(Box<Vorbis>),
    Opus(Box<Opus>),
    Flac(Box<Flac>),
    Mpeg(Mpeg),
    /// Integers of a CAF file, and for each channel of a WAVE file which one of
    /// these it is.
    Integers {
        bits: u32,
        little: bool,
        order: Vec<usize>,
    },
    /// Any other samples, as WAVE and CAF files have them.
    Samples(oc_wav::Format, bool),
    Dts(Box<Dts>),
    Ac3(Box<Ac3>),
}

/// What to decode of the formats that leave a choice.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    pub dts: oc_dts::Options,
    pub ac3: oc_ac3::Options,
}

impl Codec {
    /// The bits of a WAVE file with exactly these samples, or nothing for a codec
    /// whose samples are floats.
    pub fn bits(&self) -> Option<u32> {
        match self {
            Codec::Alac(config) => Some(config.bit_depth),
            Codec::Flac(flac) => Some(flac.bits()),
            Codec::Integers { bits, .. } => Some(*bits),
            Codec::Dts(dts) => dts.bits(),
            Codec::Aac(_)
            | Codec::Vorbis(_)
            | Codec::Opus(_)
            | Codec::Mpeg(_)
            | Codec::Ac3(_)
            | Codec::Samples(..) => None,
        }
    }

    pub fn name(&self) -> String {
        match self {
            Codec::Alac(config) => format!("ALAC of {} bits", config.bit_depth),
            Codec::Aac(_) => "AAC".to_string(),
            Codec::Vorbis(_) => "Vorbis".to_string(),
            Codec::Opus(_) => "Opus".to_string(),
            Codec::Flac(flac) => format!("FLAC of {} bits", flac.bits()),
            Codec::Mpeg(mpeg) => mpeg.name(),
            Codec::Integers { bits, .. } => format!("PCM of {bits} bits"),
            Codec::Samples(format, _) if format.is_float() => {
                format!("PCM of {} bit floats", format.bits())
            }
            Codec::Samples(format, _) => format!("PCM of {} bits", format.bits()),
            Codec::Dts(dts) => dts.name(),
            Codec::Ac3(ac3) => ac3::name(&ac3.info.unit).to_string(),
        }
    }
}

/// A track that is ready to decode.
pub struct Track {
    pub codec: Codec,
    pub container: &'static str,
    pub channels: usize,
    pub sample_rate: u32,
    /// The speakers in a WAVE file.
    pub mask: u32,
    /// Samples per channel to drop at the start.
    pub skip: u64,
    /// Samples per channel to present after that, if the container says so.
    pub length: Option<u64>,
    pub(super) packets: Packets,
}

/// How far into the samples of a WAVE file a DTS or AC-3 stream may start.
const WAVE_LEAD: usize = 1 << 14;

/// How far into a raw file the first whole AC-3 frame may be.
const LEAD: usize = 4096;

/// Samples per channel of an AAC frame.
const AAC_FRAME: u32 = 1024;

/// Finds the first audio track of a file. `None` if the file is not of a kind that is
/// known here.
pub fn open(source: Box<dyn Source>) -> Result<Option<Track>, String> {
    open_with(source, Options::default())
}

/// The same, with a choice of what to decode.
pub fn open_with(
    mut source: Box<dyn Source>,
    options: Options,
) -> Result<Option<Track>, String> {
    let failed = |error: std::io::Error| error.to_string();
    let length = source.seek(SeekFrom::End(0)).map_err(failed)?;
    source.rewind().map_err(failed)?;
    let start = read_start(&mut source, 0, length).map_err(failed)?;
    let head = &start[..start.len().min(8192)];
    let track = if let Some(row) = find_dts(&mut source, &start, length).map_err(failed)? {
        Some(Track::dts(
            row.packets(source).map_err(failed)?,
            row.container,
            options.dts,
        )?)
    } else if let Some(row) = find_ac3(&mut source, &start, length, 0).map_err(failed)? {
        let packets = row.packets(source).map_err(failed)?;
        Some(Track::ac3(packets, row.container, options.ac3)?)
    } else if oc_caf::is_caf(head) {
        Some(caf(source, options)?)
    } else if oc_mkv::is_mkv(head) {
        Some(mkv(source, options)?)
    } else if is_mp4(head) {
        Some(mp4(source, options)?)
    } else if head.starts_with(b"RIFF") && head.get(8..12) == Some(b"WAVE") {
        match flac::wave(&mut source)? {
            Some(file) => Some(file.track(source)?),
            None => Some(wave(source)?),
        }
    } else if head.starts_with(b"OggS") {
        Some(ogg(source)?)
    } else if oc_avi::is_avi(head) {
        Some(avi(source, options)?)
    } else if head.starts_with(b"RIFF") {
        None
    } else if is_program_stream(head) {
        // Before transport streams, as a small file can look like one by chance.
        Some(program(source, options)?)
    } else if flac::is_flac(&mut source)? {
        // Before the others, as it has checksums and they can be there by chance.
        Some(flac::file(source)?)
    } else if oc_ts::is_ts(head) {
        Some(transport(source, options)?)
    } else if let Some(row) = find_ac3(&mut source, &start, length, LEAD).map_err(failed)? {
        // A recording that starts in the middle of a frame.
        let mut packets = row.packets(source).map_err(failed)?;
        packets.left_out = true;
        Some(Track::ac3(packets, row.container, options.ac3)?)
    } else {
        raw(source, length)?
    };
    let Some(mut track) = track else {
        return Ok(None);
    };
    if track.sample_rate == 0 {
        return Err("the sound has a sample rate of 0".into());
    }
    if track.packets.are_larger_than_the_file().map_err(failed)? {
        return Err(TOO_LARGE.into());
    }
    Ok(Some(track))
}

/// QuickTime files can do without a `ftyp`.
fn is_mp4(head: &[u8]) -> bool {
    matches!(
        head.get(4..8),
        Some(b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free" | b"skip")
    )
}

impl Track {
    fn alac(cookie: &[u8], container: &'static str, packets: Packets) -> Result<Track, String> {
        let config = oc_alac::Config::parse(cookie).map_err(|e| format!("ALAC cookie: {e}"))?;
        Ok(Track {
            channels: config.channels,
            sample_rate: config.sample_rate,
            mask: config.channel_mask(),
            codec: Codec::Alac(config),
            container,
            skip: 0,
            length: None,
            packets,
        })
    }

    fn aac(config: oc_aac::Config, container: &'static str, packets: Packets) -> Track {
        Track {
            channels: config.channels,
            sample_rate: config.sample_rate,
            mask: 0,
            codec: Codec::Aac(config),
            container,
            skip: 0,
            length: None,
            packets,
        }
    }

    /// The first packets say what a DTS track is.
    fn dts(
        mut packets: Packets,
        container: &'static str,
        options: oc_dts::Options,
    ) -> Result<Track, String> {
        let mut describer = Describer::new(options);
        packets.peek(Describer::UNITS, |packet| describer.add(packet))?;
        let info = describer.finish().ok_or("no DTS frames found")?;
        if info.channels == 0 || info.unit == 0 {
            let problem = info.problem.map(|problem| problem.to_string());
            return Err(problem.unwrap_or("DTS frames without sound".into()));
        }
        Ok(Track {
            channels: info.channels,
            sample_rate: info.sample_rate,
            mask: info.channel_mask,
            codec: Codec::Dts(Box::new(Dts::new(info, options))),
            container,
            skip: 0,
            length: None,
            packets,
        })
    }

    fn of_units(
        packets: Packets,
        form: Form,
        container: &'static str,
        options: Options,
    ) -> Result<Track, String> {
        match form {
            Form::Dts => Track::dts(packets, container, options.dts),
            Form::Ac3 => Track::ac3(packets, container, options.ac3),
        }
    }

    /// The first packets say what an AC-3 track is.
    fn ac3(
        mut packets: Packets,
        container: &'static str,
        options: oc_ac3::Options,
    ) -> Result<Track, String> {
        let mut describer = ac3::Describer::new(options.programme);
        packets.peek(ac3::Describer::UNITS, |packet| describer.add(packet))?;
        let ac3 = Box::new(Ac3::new(describer.finish()?, options));
        Ok(Track {
            channels: ac3.info.speakers.len(),
            sample_rate: ac3.info.unit.header.sample_rate,
            mask: ac3.mask(),
            codec: Codec::Ac3(ac3),
            container,
            skip: 0,
            length: None,
            packets,
        })
    }

    /// `headers` are the three of Vorbis, as Matroska packs them.
    fn vorbis(headers: &[u8], container: &'static str, packets: Packets) -> Result<Track, String> {
        let failed = |error: oc_vorbis::Error| format!("Vorbis headers: {error}");
        let parts = oc_vorbis::parse_packed_headers(headers).map_err(failed)?;
        let [identification, comment, setup] = parts[..] else {
            return Err(format!("{} Vorbis headers, not 3", parts.len()));
        };
        vorbis::track([identification, comment, setup], container, packets)
    }

    /// The most samples per channel there can be: what the container says, but
    /// no more than the packets have room for.
    pub fn most_frames(&self) -> u64 {
        let longest = match &self.codec {
            Codec::Alac(config) => config.frame_length,
            Codec::Vorbis(vorbis) => vorbis.longest(),
            Codec::Opus(_) => opus::LONGEST,
            // A file has no list of packets.
            Codec::Flac(flac) if flac.is_file() => return self.length.unwrap_or(u64::MAX),
            Codec::Flac(_) => flac::LONGEST,
            Codec::Mpeg(_) => mpeg::LONGEST,
            Codec::Dts(_) => Dts::LONGEST,
            Codec::Ac3(_) => Ac3::PACKET,
            _ => AAC_FRAME,
        };
        let room = match self.packets.count() {
            Some(count) => count * u64::from(longest),
            None => u64::MAX,
        };
        self.length.unwrap_or(u64::MAX).min(room)
    }

    pub(super) fn decode_into(&mut self, writer: &mut Writer) -> Result<Played, String> {
        let channels = self.channels;
        let mut span = Span {
            skip: self.skip,
            left: self.most_frames(),
        };
        let packets = &mut self.packets;
        match &mut self.codec {
            Codec::Alac(config) => {
                let mut decoder = oc_alac::Decoder::new(config.clone());
                let in_a_row = packets.depend_on_decoding();
                let decode = |packet: &[u8], out: &mut Vec<i32>| {
                    let result = match in_a_row {
                        true => decoder.decode_next(packet, out).map(|(_, used)| used),
                        false => decoder.decode_packet(packet, out).map(|_| packet.len()),
                    };
                    result.map_err(|error| error.to_string())
                };
                let length = config.frame_length;
                play(packets, &mut span, channels, length, decode, |silent, s| {
                    writer.silence(silent, s.len())?;
                    writer.integers(s)
                })
            }
            Codec::Aac(config) => {
                let new = |config| oc_aac::Decoder::new(config).map_err(|error| error.to_string());
                let mut decoder = new(*config)?;
                let decode = |packet: &[u8], out: &mut Vec<f32>| {
                    // ADTS frames still have their header.
                    let header = oc_aac::parse_adts(packet).ok();
                    let header = header.filter(|header| header.frame_length == packet.len());
                    let payload = &packet[header.map_or(0, |header| header.header_len)..];
                    let result = decoder.decode_frame(payload, out);
                    result
                        .map(|()| packet.len())
                        .map_err(|error| error.to_string())
                };
                play(
                    packets,
                    &mut span,
                    channels,
                    AAC_FRAME,
                    decode,
                    |silent, s| {
                        writer.silence(silent, s.len())?;
                        writer.floats(s)
                    },
                )
            }
            Codec::Vorbis(vorbis) => vorbis.play(packets, &mut span, writer),
            Codec::Opus(opus) => opus.play(packets, &mut span, writer),
            Codec::Flac(flac) => flac.decode_into(packets, &mut span, writer),
            Codec::Mpeg(mpeg) => mpeg.play(packets, &mut span, writer),
            Codec::Ac3(ac3) => surround::play(ac3, packets, &mut span, writer),
            Codec::Dts(dts) => {
                dts.start();
                let length = dts.info.unit as u32;
                let mut played = if dts.bits().is_some() {
                    let decode = |packet: &[u8], out: &mut Vec<i32>| dts.decode(packet, out);
                    play(packets, &mut span, channels, length, decode, |silent, s| {
                        writer.silence(silent, s.len())?;
                        writer.integers(s)
                    })?
                } else {
                    let decode = |packet: &[u8], out: &mut Vec<f32>| dts.decode(packet, out);
                    play(packets, &mut span, channels, length, decode, |silent, s| {
                        writer.silence(silent, s.len())?;
                        writer.floats(s)
                    })?
                };
                played.left_out |= dts.is_damaged();
                Ok(played)
            }
            Codec::Integers {
                bits,
                little,
                order,
            } => {
                let bytes = bits.div_ceil(8) as usize;
                let decode = |packet: &[u8], out: &mut Vec<i32>| {
                    for frame in packet.chunks_exact(bytes * channels) {
                        out.extend(order.iter().map(|&channel| {
                            let sample = &frame[channel * bytes..][..bytes];
                            let mut word = [0; 4];
                            if *little {
                                word[4 - bytes..].copy_from_slice(sample);
                                i32::from_le_bytes(word) >> (32 - *bits)
                            } else {
                                word[..bytes].copy_from_slice(sample);
                                i32::from_be_bytes(word) >> (32 - *bits)
                            }
                        }));
                    }
                    Ok(packet.len())
                };
                play(packets, &mut span, channels, 0, decode, |silent, s| {
                    writer.silence(silent, s.len())?;
                    writer.integers(s)
                })
            }
            Codec::Samples(format, little) => {
                let mut swapped = Vec::new();
                let decode = |packet: &[u8], out: &mut Vec<f32>| {
                    let whole = packet.len() - packet.len() % (format.bytes() * channels);
                    let mut bytes = &packet[..whole];
                    if !*little {
                        swapped.clear();
                        let samples = bytes.chunks_exact(format.bytes());
                        swapped.extend(samples.flat_map(|sample| sample.iter().rev()));
                        bytes = &swapped;
                    }
                    oc_wav::decode_samples(bytes, *format, out)
                        .map_err(|error| error.to_string())?;
                    Ok(packet.len())
                };
                play(packets, &mut span, channels, 0, decode, |silent, s| {
                    writer.silence(silent, s.len())?;
                    writer.floats(s)
                })
            }
        }
    }
}

/// The first stream of an Ogg file that can be decoded.
fn ogg(mut source: Box<dyn Source>) -> Result<Track, String> {
    let starts = |packet: &[u8]| {
        opus::MAPPING.is_start(packet)
            || vorbis::MAPPING.is_start(packet)
            || flac::MAPPING.is_start(packet)
    };
    let found = pages::find(&mut source, starts);
    let found = found.map_err(|error| format!("reading: {error}"))?;
    let (serial, packet) =
        found.ok_or("no stream in this Ogg file has a codec that can be decoded")?;
    if opus::MAPPING.is_start(&packet) {
        opus::ogg(source, serial, &packet)
    } else if vorbis::MAPPING.is_start(&packet) {
        vorbis::ogg(source, serial)
    } else {
        flac::ogg(source, serial, &packet)
    }
}

fn caf(mut source: Box<dyn Source>, options: Options) -> Result<Track, String> {
    let index = oc_caf::Index::open(&mut source).map_err(|error| error.to_string())?;
    let description = index.description;
    let (start, length) = index.data;
    let places = index.packets.iter().map(|packet| Place {
        offset: packet.offset,
        size: packet.size,
        frames: packet.frames,
        trim: 0,
    });
    let mut track = match &description.format {
        b"alac" if index.packets.is_empty() && index.frames.is_none() && length > 0 => {
            // A recording that was interrupted before the list was written.
            // Every packet has its end in it.
            let packets = Packets::in_a_row(source, start, start + length);
            let packets = packets.map_err(|error| error.to_string())?;
            let mut track = Track::alac(&index.cookie, "CAF", packets)?;
            track.packets.left_out = true;
            track
        }
        b"alac" => {
            let packets = Packets::of_places(source, places.collect());
            Track::alac(&index.cookie, "CAF", packets)?
        }
        b"ac-3" | b"ec-3" => {
            let packets = Packets::of_places(source, places.collect());
            Track::ac3(packets, "CAF", options.ac3)?
        }
        b"opus" => {
            let head = oc_opus::Head::plain(description.channels as usize);
            let head = head.map_err(|error| error.to_string())?;
            opus::track(head, "CAF", Packets::of_places(source, places.collect()))
        }
        b"flac" => {
            flac::packets(&index.cookie, "CAF", source, places.collect())?
        }
        b"lpcm" => linear(source, &index)?,
        other => {
            let name = oc_mp4::bytes::fourcc(other);
            return Err(format!("unsupported CAF audio format {name}"));
        }
    };
    track.packets.missing = index.missing;
    track.packets.left_out |= index.cut && index.missing == 0;
    track.skip = index.frames.map_or(0, |frames| frames.priming.into());
    track.length = index.frames.map(|frames| frames.valid);
    Ok(track)
}

/// The samples of a CAF file as they are (`lpcm`).
fn linear(source: Box<dyn Source>, index: &oc_caf::Index) -> Result<Track, String> {
    let description = index.description;
    let bits = description.bits_per_channel;
    let channels = description.channels as usize;
    let (float, little) = (description.flags & 1 != 0, description.flags & 2 != 0);
    let whole = description.bytes_per_packet as usize;
    if !(1..=64).contains(&channels)
        || !matches!((float, bits), (false, 8 | 16 | 24 | 32) | (true, 32 | 64))
        || whole != channels * bits as usize / 8
    {
        return Err(format!(
            "unsupported: CAF samples of {bits} bits in {whole} bytes"
        ));
    }
    let rate = description.sample_rate;
    if !(1.0..=f64::from(u32::MAX)).contains(&rate) {
        return Err(format!("unsupported: a sample rate of {rate} Hz"));
    }
    let layout = index.layout.as_ref().filter(|l| l.labels.len() == channels);
    let wave = layout.and_then(|layout| layout.wave_order());
    // Without speakers that WAVE files have, in the order of the file.
    let (mask, order) = wave.unwrap_or_else(|| (0, (0..channels).collect()));
    let codec = match (float, bits) {
        (true, 32) => Codec::Samples(oc_wav::Format::F32, little),
        (true, _) => Codec::Samples(oc_wav::Format::F64, little),
        _ => Codec::Integers {
            bits,
            little,
            order,
        },
    };
    Ok(Track {
        codec,
        container: "CAF",
        channels,
        sample_rate: rate as u32,
        mask,
        skip: 0,
        length: None,
        packets: in_blocks(source, index.data, whole),
    })
}

/// Samples in blocks of about 64 KB.
fn in_blocks(source: Box<dyn Source>, (offset, length): (u64, u64), frame: usize) -> Packets {
    let frames = (64 << 10) / frame as u32;
    let block = Place {
        offset,
        size: frames.max(1) * frame as u32,
        frames,
        trim: 0,
    };
    Packets::in_pieces(source, block, length)
}

/// The start of a part of a file, as much as tells DTS from other things.
fn read_start(source: &mut Box<dyn Source>, offset: u64, length: u64) -> std::io::Result<Vec<u8>> {
    let mut start = Vec::new();
    source.seek(SeekFrom::Start(offset))?;
    source.take(length.min(64 << 10)).read_to_end(&mut start)?;
    source.rewind()?;
    Ok(start)
}

/// Access units in a row, and whether they go on after the end of the file.
struct Row {
    container: &'static str,
    form: Form,
    from: u64,
    to: u64,
    cut: bool,
}

impl Row {
    fn packets(&self, source: Box<dyn Source>) -> std::io::Result<Packets> {
        let mut packets = Packets::of_units(source, self.form, self.from, self.to)?;
        packets.left_out = self.cut;
        Ok(packets)
    }
}

/// A raw DTS stream, the one in a `.dtshd` file, or one in the samples of a WAVE
/// file: players took those for PCM, which is what the header may say. `start` is
/// the start of the file, which has `length` bytes.
fn find_dts(
    source: &mut Box<dyn Source>,
    start: &[u8],
    length: u64,
) -> std::io::Result<Option<Row>> {
    let mut row = Row {
        container: "a raw stream",
        form: Form::Dts,
        from: 0,
        to: length,
        cut: false,
    };
    if start.starts_with(b"DTSHDHDR") {
        // Chunks with a name and a size, of which one has the stream.
        let mut head = start.to_vec();
        while let Some((name, size)) = head.get(..8).zip(head.get(8..16)) {
            let size = size
                .iter()
                .fold(0, |size, &byte| size << 8 | u64::from(byte));
            row.from += 16;
            row.cut = size > length - row.from;
            row.to = row.from.saturating_add(size).min(length);
            if name == b"STRMDATA" {
                break;
            }
            row.from = row.to;
            head = read_start(source, row.from, 16)?;
        }
        return Ok(Some(row));
    }
    if stream::is_dts(start, 0) {
        return Ok(Some(row));
    }
    if let Some((offset, size)) = oc_wav::find_data(source)? {
        let start = read_start(source, offset, size)?;
        if stream::is_dts(&start, WAVE_LEAD) {
            (row.container, row.from, row.to) = ("WAVE", offset, offset + size);
            return Ok(Some(row));
        }
    }
    source.rewind()?;
    Ok(None)
}

/// A raw AC-3 stream that starts in the first `within` bytes, or one in the bursts of
/// S/PDIF in the samples of a WAVE file (IEC 61937).
fn find_ac3(
    source: &mut Box<dyn Source>,
    start: &[u8],
    length: u64,
    within: usize,
) -> std::io::Result<Option<Row>> {
    let mut row = Row {
        container: "a raw stream",
        form: Form::Ac3,
        from: 0,
        to: length,
        cut: false,
    };
    if oc_ac3::stream::is_ac3(start, 0) {
        return Ok(Some(row));
    }
    if let Some((offset, size)) = oc_wav::find_data(source)? {
        let start = read_start(source, offset, size)?;
        if oc_ac3::stream::is_ac3(&start, WAVE_LEAD) {
            (row.container, row.from, row.to) = ("WAVE", offset, offset + size);
            return Ok(Some(row));
        }
    }
    source.rewind()?;
    Ok(oc_ac3::stream::is_ac3(start, within).then_some(row))
}

/// What a file is that has nothing but AC-3, or AC-3 in the samples of a WAVE file.
pub struct Ac3File {
    pub container: &'static str,
    /// What the first access units say, or why they say nothing.
    pub unit: Result<oc_ac3::Description, String>,
    pub units: u64,
    /// Samples per channel of all of them.
    pub samples: u64,
}

/// Looks into a file of AC-3. `None` is for all others.
pub fn probe_ac3(mut source: Box<dyn Source>) -> Result<Option<Ac3File>, String> {
    let failed = |error: std::io::Error| format!("reading: {error}");
    let length = source.seek(SeekFrom::End(0)).map_err(failed)?;
    let start = read_start(&mut source, 0, length).map_err(failed)?;
    let is_mp4 = start.get(4..8) == Some(b"ftyp");
    let is_other = is_mp4 || oc_ts::is_ts(&start) || is_program_stream(&start);
    let within = if is_other { 0 } else { LEAD };
    let row = find_ac3(&mut source, &start, length, within).map_err(failed)?;
    let (container, mut packets) = match row {
        Some(row) => (row.container, row.packets(source).map_err(failed)?),
        None => match program_units(source, &start)? {
            Some((Form::Ac3, packets)) => (PROGRAM, packets),
            _ => return Ok(None),
        },
    };
    let mut describer = ac3::Describer::default();
    packets.peek(ac3::Describer::UNITS, |packet| describer.add(packet))?;
    let (mut packet, mut units, mut samples) = (Vec::new(), 0, 0);
    while let Some(length) = packets.next(&mut packet)? {
        units += 1;
        samples += u64::from(length.unwrap_or(0));
    }
    Ok(Some(Ac3File {
        container,
        unit: describer.finish(),
        units,
        samples,
    }))
}

/// What a file is that has nothing but DTS, or DTS in the samples of a WAVE file.
pub struct DtsFile {
    pub container: &'static str,
    /// What the first access units say, unless none was found.
    pub info: Option<Info>,
    pub units: u64,
}

/// Looks into a file of DTS. `None` is for all others.
pub fn probe_dts(mut source: Box<dyn Source>) -> Result<Option<DtsFile>, String> {
    let failed = |error: std::io::Error| format!("reading: {error}");
    let length = source.seek(SeekFrom::End(0)).map_err(failed)?;
    let start = read_start(&mut source, 0, length).map_err(failed)?;
    let row = find_dts(&mut source, &start, length).map_err(failed)?;
    let (container, mut packets) = match row {
        Some(row) => (row.container, row.packets(source).map_err(failed)?),
        None => match program_units(source, &start)? {
            Some((Form::Dts, packets)) => (PROGRAM, packets),
            _ => return Ok(None),
        },
    };
    let mut describer = Describer::new(oc_dts::Options::default());
    packets.peek(Describer::UNITS, |packet| describer.add(packet))?;
    let (mut packet, mut units) = (Vec::new(), 0);
    while packets.next(&mut packet)?.is_some() {
        units += 1;
    }
    Ok(Some(DtsFile {
        container,
        info: describer.finish(),
        units,
    }))
}

/// The first sound of an MPEG transport stream. Frames do not have to start with a PES
/// packet, so most are found as in a raw stream, and nobody knows its length.
fn transport(mut source: Box<dyn Source>, options: Options) -> Result<Track, String> {
    const END: u64 = u64::MAX;
    let tracks = oc_ts::find_tracks(&mut source).map_err(|error| format!("reading: {error}"))?;
    let mut tracks = tracks.iter();
    let track = tracks.find(|track| track.is_audio());
    let track = track.ok_or("MPEG-TS has no audio track")?;
    let stream = oc_ts::ElementaryStream::new(source, track.pid);
    let stream = stream.map_err(|error| error.to_string())?;
    let damage = stream.damage();
    let of_units = |form, stream| {
        let packets = Packets::of_units(Box::new(stream), form, 0, END);
        let packets = packets.map_err(|error| format!("reading: {error}"))?;
        Track::of_units(packets, form, "MPEG-TS", options)
    };
    let mut found = match track.codec {
        oc_ts::Codec::Opus => opus::ts(stream, &track.descriptors)?,
        oc_ts::Codec::Dts => of_units(Form::Dts, stream)?,
        oc_ts::Codec::Ac3 | oc_ts::Codec::Eac3 => of_units(Form::Ac3, stream)?,
        oc_ts::Codec::AacAdts => {
            let track = adts(Box::new(stream), 0, END, "MPEG-TS")?;
            track.ok_or("no ADTS frames found")?
        }
        oc_ts::Codec::Mpeg1Audio | oc_ts::Codec::Mpeg2Audio => {
            mpeg_audio(in_blocks(Box::new(stream), (0, END), 1), "MPEG-TS")?
        }
        other => {
            let name = other.name();
            return Err(format!("unsupported MPEG-TS audio codec {name}"));
        }
    };
    found.packets.damage = Some(damage);
    Ok(found)
}

const PROGRAM: &str = "an MPEG program stream";

/// The first sound of a program stream that can be decoded.
fn program(mut source: Box<dyn Source>, options: Options) -> Result<Track, String> {
    let found = find_sound(&mut source).map_err(|error| format!("reading: {error}"))?;
    let found = found.ok_or("no sound in this MPEG program stream can be decoded")?;
    match found.sound {
        Sound::Units(form) => {
            let packets = joined(source, form, &found.places, found.damaged)?;
            Track::of_units(packets, form, PROGRAM, options)
        }
        Sound::Mpeg => {
            let mut packets = Packets::of_places(source, places(&found.places));
            packets.left_out = found.damaged;
            mpeg_audio(packets, PROGRAM)
        }
    }
}

/// The AC-3 or DTS of a program stream, if that is its first sound. `start` is that of
/// the file.
fn program_units(
    mut source: Box<dyn Source>,
    start: &[u8],
) -> Result<Option<(Form, Packets)>, String> {
    if !is_program_stream(start) {
        return Ok(None);
    }
    let found = find_sound(&mut source).map_err(|error| format!("reading: {error}"))?;
    match found {
        Some(found) => match found.sound {
            Sound::Units(form) => {
                let packets = joined(source, form, &found.places, found.damaged)?;
                Ok(Some((form, packets)))
            }
            Sound::Mpeg => Ok(None),
        },
        None => Ok(None),
    }
}

/// Access units in parts that end anywhere.
fn joined(
    source: Box<dyn Source>,
    form: Form,
    places: &[(u64, u32)],
    damaged: bool,
) -> Result<Packets, String> {
    let stream = Joined::new(source, places);
    let length = stream.len();
    let packets = Packets::of_units(Box::new(stream), form, 0, length);
    let mut packets = packets.map_err(|error| error.to_string())?;
    packets.left_out = damaged;
    Ok(packets)
}

fn places(places: &[(u64, u32)]) -> Vec<Place> {
    let place = |&(offset, size): &(u64, u32)| Place {
        offset,
        size,
        ..Place::default()
    };
    places.iter().map(place).collect()
}

/// MPEG audio of a container that says it is that.
fn mpeg_audio(bytes: Packets, container: &'static str) -> Result<Track, String> {
    mpeg::open(bytes, container)?.ok_or("no MPEG audio could be decoded".into())
}

/// The first sound of an AVI file.
fn avi(mut source: Box<dyn Source>, options: Options) -> Result<Track, String> {
    let sound = oc_avi::find_sound(&mut source).map_err(|error| error.to_string())?;
    let sound = sound.ok_or("AVI has no audio track")?;
    if sound.places.is_empty() {
        return Err("the audio track has no packets".into());
    }
    let of_units = |source, form| {
        let packets = joined(source, form, &sound.places, sound.cut)?;
        Track::of_units(packets, form, "AVI", options)
    };
    if let Some((_, mask)) = flac::wave_format(&sound.format) {
        let mut track = flac::avi(&sound.extradata, mask, source, places(&sound.places))?;
        track.packets.left_out |= sound.cut;
        return Ok(track);
    }
    match (sound.codec, sound.format_tag) {
        (_, 0x2000) => of_units(source, Form::Ac3),
        (_, 0x2001) => of_units(source, Form::Dts),
        (oc_avi::Codec::Aac, _) if sound.extradata.is_empty() => {
            Err("AVI AAC track has no AudioSpecificConfig".into())
        }
        (oc_avi::Codec::Aac, _) => {
            let config = oc_aac::parse_audio_specific_config(&sound.extradata);
            let config = config.map_err(|error| error.to_string())?;
            let mut packets = Packets::of_places(source, places(&sound.places));
            packets.left_out = sound.cut;
            Ok(Track::aac(config, "AVI", packets))
        }
        (oc_avi::Codec::Mp3 | oc_avi::Codec::MpegAudio, _) => {
            let mut packets = Packets::of_places(source, places(&sound.places));
            packets.left_out = sound.cut;
            mpeg_audio(packets, "AVI")
        }
        (oc_avi::Codec::Pcm | oc_avi::Codec::IeeeFloat, _) => {
            // The same as in a WAVE file.
            let size = (sound.format.len() as u32).to_le_bytes();
            let header = [b"RIFF\0\0\0\0WAVEfmt ", &size[..], &sound.format];
            let data: &[u8] = b"\0data\0\0\0\0";
            let header = [&header.concat(), &data[1 - sound.format.len() % 2..]].concat();
            let format = oc_wav::Index::open(&mut Cursor::new(header));
            let format = format.map_err(|error| error.to_string())?;
            let stream = Joined::new(source, &sound.places);
            let index = oc_wav::Index {
                data: (0, stream.len()),
                cut: sound.cut,
                ..format
            };
            Ok(samples(Box::new(stream), "AVI", index))
        }
        (other, _) => Err(match other.name() {
            "unknown" => format!("unsupported AVI audio codec {}", sound.codec_tag),
            name => format!("unsupported AVI audio codec {} ({name})", sound.codec_tag),
        }),
    }
}

fn wave(mut source: Box<dyn Source>) -> Result<Track, String> {
    let file = oc_wav::Index::open(&mut source).map_err(|error| error.to_string())?;
    Ok(samples(source, "WAVE", file))
}

/// The samples of a WAVE file, or those of another that says the same of them.
fn samples(source: Box<dyn Source>, container: &'static str, file: oc_wav::Index) -> Track {
    let frame = file.channels as usize * file.format.bytes();
    let mut packets = in_blocks(source, file.data, frame);
    packets.left_out = file.cut;
    Track {
        channels: file.channels as usize,
        sample_rate: file.sample_rate,
        mask: 0,
        codec: Codec::Samples(file.format, true),
        container,
        skip: 0,
        length: None,
        packets,
    }
}

fn mkv(source: Box<dyn Source>, options: Options) -> Result<Track, String> {
    let movie = oc_mkv::IndexedMovie::open(source).map_err(|error| error.to_string())?;
    let Some(track) = movie.audio_track() else {
        return Err("Matroska has no audio track".into());
    };
    let (id, private) = (track.codec_id.clone(), track.codec_private.to_vec());
    let (is_dts, is_ac3) = (is_matroska_dts(&id), is_matroska_ac3(&id));
    let is_mpeg = matches!(&id[..], "A_MPEG/L1" | "A_MPEG/L2" | "A_MPEG/L3");
    let index = movie.track_index(track.number).unwrap_or(0);
    let unpack = movie.frame_decoder(index).map_err(|e| e.to_string())?;
    let (delay, damaged) = (track.codec_delay_ns, movie.is_damaged());
    if is_dts || is_ac3 || is_mpeg {
        let of_track = movie.places().iter().filter(|place| place.track == index);
        let of_track = of_track.filter(|place| !place.discardable);
        let (places, paddings): (Vec<Place>, Vec<i64>) = of_track
            .map(|place| {
                let here = Place {
                    offset: place.offset,
                    size: place.size as u32,
                    ..Place::default()
                };
                (here, place.discard_padding_ns)
            })
            .unzip();
        let mut packets = Packets::of_places(movie.into_source(), places);
        packets.unpack = Some(unpack);
        packets.left_out = damaged;
        let mut found = match () {
            _ if is_dts => Track::dts(packets, "Matroska", options.dts)?,
            _ if is_ac3 => Track::ac3(packets, "Matroska", options.ac3)?,
            _ => mpeg_audio(packets, "Matroska")?,
        };
        let rate = u64::from(found.sample_rate);
        let frames = |ns: u64| rescale(ns, rate, 1_000_000_000);
        match &found.codec {
            // What the stream says itself is more exact.
            Codec::Mpeg(mpeg) if mpeg.is_trimmed() => {}
            Codec::Dts(_) | Codec::Ac3(_) => {
                let trim = |ns: i64| {
                    let trim = i64::try_from(frames(ns.unsigned_abs())).unwrap_or(i64::MAX);
                    trim * ns.signum()
                };
                found.packets.set_trims(paddings.into_iter().map(trim));
                found.skip = frames(delay);
            }
            _ => {
                let paddings = paddings.iter().map(|&ns| ns.max(0).unsigned_abs());
                let padding = paddings.fold(0, u64::saturating_add);
                let trims = frames(delay).saturating_add(frames(padding));
                found.length = found.length.map(|length| length.saturating_sub(trims));
                found.skip = frames(delay);
            }
        }
        return Ok(found);
    }
    let mut found = match &id[..] {
        "A_ALAC" => Track::alac(&private, "Matroska", Packets::none())?,
        "A_AAC" => {
            let config = oc_aac::parse_audio_specific_config(&private);
            let config = config.map_err(|error| error.to_string())?;
            Track::aac(config, "Matroska", Packets::none())
        }
        "A_OPUS" => {
            let head = oc_opus::Head::parse(&private).map_err(|error| error.to_string())?;
            opus::track(head, "Matroska", Packets::none())
        }
        "A_FLAC" => flac::track(&private, "Matroska", Packets::none())?,
        "A_VORBIS" => Track::vorbis(&private, "Matroska", Packets::none())?,
        other => return Err(format!("unsupported Matroska audio codec {other}")),
    };
    let rate = u64::from(found.sample_rate);
    let mut places = Vec::new();
    let of_track = movie.places().iter().filter(|place| place.track == index);
    let mut of_track = of_track.filter(|place| !place.discardable).peekable();
    while let Some(place) = of_track.next() {
        // How long a packet is, Vorbis does not say, and FLAC only in the packet.
        let time = match (&found.codec, of_track.peek()) {
            (Codec::Vorbis(_) | Codec::Flac(_), Some(next)) => {
                next.pts_ns.saturating_sub(place.pts_ns).max(0)
            }
            _ => 0,
        };
        let frames = |ns: u64| rescale(ns, rate, 1_000_000_000);
        let trim = frames(place.discard_padding_ns.unsigned_abs());
        let trim = i64::try_from(trim).unwrap_or(i64::MAX);
        places.push(Place {
            offset: place.offset,
            size: place.size as u32,
            frames: frames(time as u64).try_into().unwrap_or(0),
            trim: trim * place.discard_padding_ns.signum(),
        });
    }
    // Another segment can have the track go on in another format (RFC 9639, 10.2).
    let mut headers = VecDeque::new();
    let number = track.number;
    for (i, next) in movie.tracks().iter().enumerate().skip(index + 1) {
        if id != "A_FLAC" || next.number != number || next.codec_id != id {
            continue;
        }
        let unpack = movie.frame_decoder(i).map_err(|e| e.to_string())?;
        let header = flac::header(Some(&next.codec_private));
        headers.push_back((places.len() as u64, header, Some(unpack)));
        let of_track = movie.places().iter().filter(|place| place.track == i);
        places.extend(
            of_track
                .filter(|place| !place.discardable)
                .map(|place| Place {
                    offset: place.offset,
                    size: place.size as u32,
                    ..Place::default()
                }),
        );
    }
    if places.is_empty() {
        return Err("the audio track has no packets".into());
    }
    found.packets = Packets::of_places(movie.into_source(), places);
    found.packets.headers = headers;
    found.packets.unpack = Some(unpack);
    found.packets.left_out = damaged;
    // Matroska carries the encoder delay as CodecDelay (no composition offset
    // like MP4): drop that many samples per channel from the front, as players do.
    // That of Vorbis is only what a seek has to decode before.
    if id != "A_VORBIS" {
        found.skip = rescale(delay, rate, 1_000_000_000);
    }
    if let (Codec::Opus(opus), 0) = (&found.codec, delay) {
        // The same number, if the file left out the one of Matroska.
        found.skip = opus.head().pre_skip.into();
    }
    Ok(found)
}

fn mp4(mut source: Box<dyn Source>, options: Options) -> Result<Track, String> {
    let movie = oc_mp4::read(&mut source).map_err(|error| error.to_string())?;
    let track = movie.audio_track().ok_or("MP4 has no audio track")?;
    let entry = track
        .sample_entry
        .as_ref()
        .ok_or("audio track has no sample entry")?;
    let alac = &entry.fourcc == b"alac";
    let (opus, flac) = (&entry.fourcc == b"Opus", &entry.fourcc == b"fLaC");
    // It has entries of its own, or one for AAC that says so inside.
    let mpeg = matches!(&entry.fourcc, b".mp3" | b"mp3 ")
        || matches!(entry.object_type_indication(), Some(0x69 | 0x6B));
    let other = entry.is_dts() || entry.is_ac3() || &entry.fourcc == b"mp4a";
    if !alac && !opus && !flac && !mpeg && !other {
        let name = entry.codec_name();
        return Err(format!("unsupported audio sample entry {name}"));
    }
    let mut times = track
        .stts
        .iter()
        .flat_map(|&(count, delta)| std::iter::repeat(delta).take(count as usize));
    let places = track
        .sample_table()
        .into_iter()
        .map(|(offset, size)| Place {
            offset,
            size,
            frames: times.next().unwrap_or(0),
            trim: 0,
        });
    let places: Vec<Place> = places.collect();
    if places.is_empty() {
        return Err("the audio track has no samples".into());
    }
    let mut packets = Packets::of_places(source, places);
    packets.missing = track.missing as u64;
    let mut found = if entry.is_dts() {
        let mut found = Track::dts(packets, "MP4", options.dts)?;
        (found.skip, found.length) = presented(track, movie.timescale, found.sample_rate);
        found
    } else if entry.is_ac3() {
        let mut found = Track::ac3(packets, "MP4", options.ac3)?;
        (found.skip, found.length) = presented(track, movie.timescale, found.sample_rate);
        found
    } else if alac {
        let cookie = entry
            .alac_cookie
            .as_deref()
            .ok_or("the ALAC track has no cookie")?;
        let mut found = Track::alac(cookie, "MP4", packets)?;
        let (skip, length) = presented(track, movie.timescale, found.sample_rate);
        (found.skip, found.length) = (skip, length);
        found
    } else if opus {
        let content = entry.opus_config.as_deref();
        let content = content.ok_or("the Opus track has no dOps box")?;
        let head = oc_opus::Head::parse_box(content).map_err(|error| error.to_string())?;
        let pre_skip = u64::from(head.pre_skip);
        let mut found = opus::track(head, "MP4", packets);
        let (skip, length) = presented(track, movie.timescale, found.sample_rate);
        (found.skip, found.length) = (skip, length);
        if track.edit_list.is_empty() {
            found.skip = pre_skip;
            found.length = length.map(|length| length.saturating_sub(pre_skip));
        }
        found
    } else if flac {
        let blocks = entry.flac_blocks.as_deref();
        let blocks = blocks.ok_or("the FLAC track has no dfLa box")?;
        // Other entries are for other formats.
        let entries = std::iter::once(entry).chain(&track.more_entries);
        let headers = entries.map(|entry| flac::header(entry.flac_blocks.as_deref()));
        let headers: Vec<Arc<[u8]>> = headers.collect();
        let unknown = flac::header(None);
        for (sample, number) in track.entry_changes() {
            let header = headers.get(number).unwrap_or(&unknown).clone();
            packets.headers.push_back((sample as u64, header, None));
        }
        let mut found = flac::track(blocks, "MP4", packets)?;
        let (skip, length) = presented(track, movie.timescale, found.sample_rate);
        (found.skip, found.length) = (skip, length);
        found
    } else if mpeg {
        let mut found = mpeg_audio(packets, "MP4")?;
        if !matches!(&found.codec, Codec::Mpeg(mpeg) if mpeg.is_trimmed()) {
            let (skip, length) = presented(track, movie.timescale, found.sample_rate);
            let all = found.length.unwrap_or(0).saturating_sub(skip);
            found.length = Some(length.map_or(all, |length| length.min(all)));
            found.skip = skip;
        }
        found
    } else {
        let asc = entry.audio_specific_config();
        let asc = asc.ok_or("audio sample entry has no AudioSpecificConfig")?;
        let config = oc_aac::parse_audio_specific_config(asc).map_err(|e| e.to_string())?;
        let mut found = Track::aac(config, "MP4", packets);
        if track.edit_list.is_empty() {
            // An AAC encoder's priming samples sit in the first frames and can
            // be announced by a composition offset, so playback starts at that
            // timestamp.  Dropping the same span here is what makes our output
            // the same length as a player's.
            found.skip = track.first_pts();
            found.length = Some(track.presented_duration());
        } else {
            let (skip, length) = presented(track, movie.timescale, found.sample_rate);
            (found.skip, found.length) = (skip, length);
        }
        found
    };
    if found.sample_rate != track.timescale {
        // Those of the table are not samples.
        found.packets.forget_lengths();
    }
    Ok(found)
}

/// AAC or MPEG audio without a container, maybe with tags before and after it.
fn raw(mut source: Box<dyn Source>, length: u64) -> Result<Option<Track>, String> {
    let failed = |error: std::io::Error| format!("reading: {error}");
    let mut from = 0;
    let head = loop {
        let head = read_start(&mut source, from, length - from).map_err(failed)?;
        match oc_mp3::id3v2_length(&head) as u64 {
            size if size > 0 && size < length - from => from += size,
            _ => break head,
        }
    };
    let tail = length.saturating_sub(oc_mp3::TAIL as u64).max(from);
    let tail = read_start(&mut source, tail, length - tail).map_err(failed)?;
    let to = length.saturating_sub(oc_mp3::tags_at_end(&tail) as u64);
    let to = to.max(from);

    // Any bytes can look like a header of either, so the first one counts.
    let aac = first_adts(&head).map(|(at, _)| at);
    if mpeg::first_frame(&head).map_or(aac.is_some(), |at| aac.is_some_and(|aac| aac < at)) {
        return adts(source, from, to, "ADTS");
    }
    mpeg::open(in_blocks(source, (from, to - from), 1), "a raw stream")
}

/// The first ADTS frame that another one follows, or the end.
fn first_adts(data: &[u8]) -> Option<(usize, oc_aac::AdtsHeader)> {
    let starts = (0..data.len()).filter(|&at| data[at] == 0xFF);
    starts.into_iter().find_map(|at| {
        let header = oc_aac::parse_adts(&data[at..]).ok()?;
        let next = data.get(at + header.frame_length..).unwrap_or_default();
        (next.len() < 2 || (next[0] == 0xFF && next[1] & 0xF6 == 0xF0)).then_some((at, header))
    })
}

/// AAC frames with a header each, between these two places.
fn adts(
    mut source: Box<dyn Source>,
    from: u64,
    to: u64,
    container: &'static str,
) -> Result<Option<Track>, String> {
    let failed = |error: std::io::Error| format!("reading: {error}");
    let head = read_start(&mut source, from, to - from).map_err(failed)?;
    // The first frame says what all of them are.
    let Some((at, header)) = first_adts(&head) else {
        return Ok(None);
    };
    let packets = Packets::of_adts(source, from + at as u64, to).map_err(failed)?;
    Ok(Some(Track::aac(header.config, container, packets)))
}

/// The samples per channel to skip and to present, from the time table and the
/// edit list. These can count in ticks coarser than samples, so an end that is
/// less than a tick away from that of the track only got rounded.
pub(super) fn presented(
    track: &oc_mp4::Track,
    movie_timescale: u32,
    rate: u32,
) -> (u64, Option<u64>) {
    let (scale, movie, rate) = (track.timescale as u64, movie_timescale as u64, rate as u64);
    if scale == 0 {
        return (0, None);
    }
    let held = rescale(track.sum_stts(), rate, scale);
    // A pause has no media. Lists with more than one other edit are not modelled.
    let mut edits = track.edit_list.iter().filter(|edit| edit.media_time >= 0);
    let edit = match (edits.next(), edits.next()) {
        (Some(&edit), None) => edit,
        _ => oc_mp4::Edit::default(),
    };
    let skip = rescale(edit.media_time as u64, rate, scale).min(held);
    let left = held - skip;
    if edit.segment_duration > 0 && movie > 0 {
        let wanted = rescale(edit.segment_duration, rate, movie);
        if left.saturating_sub(wanted) >= rate.div_ceil(movie).max(1) {
            return (skip, Some(wanted));
        }
    }
    (skip, (scale == rate).then_some(left))
}

/// `value * to / from`, rounded.
fn rescale(value: u64, to: u64, from: u64) -> u64 {
    let rounded = (value as u128 * to as u128 + from as u128 / 2) / from as u128;
    rounded.try_into().unwrap_or(u64::MAX)
}
