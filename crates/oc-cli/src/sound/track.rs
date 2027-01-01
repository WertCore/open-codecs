use std::collections::VecDeque;
use std::io::SeekFrom;
use std::sync::Arc;

use super::flac::{self, Flac};
use super::output::Writer;
use super::packets::{Packets, Place, Source};
use super::{play, Played, Span};

/// A codec that is decoded packet by packet, and what it needs to know.
pub enum Codec {
    Alac(oc_alac::Config),
    Aac(oc_aac::Config),
    /// Each packet has up to half of the largest block.
    Vorbis {
        decoder: Box<oc_vorbis::Decoder>,
        longest: u32,
    },
    Flac(Box<Flac>),
    /// Integers of a CAF file, and for each channel of a WAVE file which one of
    /// these it is.
    Integers {
        bits: u32,
        little: bool,
        order: Vec<usize>,
    },
    /// Any other samples, as WAVE and CAF files have them.
    Samples(oc_wav::Format, bool),
}

impl Codec {
    /// The bits of a WAVE file with exactly these samples, or nothing for a codec
    /// whose samples are floats.
    pub fn bits(&self) -> Option<u32> {
        match self {
            Codec::Alac(config) => Some(config.bit_depth),
            Codec::Flac(flac) => Some(flac.bits()),
            Codec::Integers { bits, .. } => Some(*bits),
            Codec::Aac(_) | Codec::Vorbis { .. } | Codec::Samples(..) => None,
        }
    }

    pub fn name(&self) -> String {
        match self {
            Codec::Alac(config) => format!("ALAC of {} bits", config.bit_depth),
            Codec::Aac(_) => "AAC".to_string(),
            Codec::Vorbis { .. } => "Vorbis".to_string(),
            Codec::Flac(flac) => format!("FLAC of {} bits", flac.bits()),
            Codec::Integers { bits, .. } => format!("PCM of {bits} bits"),
            Codec::Samples(format, _) if format.is_float() => {
                format!("PCM of {} bit floats", format.bits())
            }
            Codec::Samples(format, _) => format!("PCM of {} bits", format.bits()),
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

/// Samples per channel of an AAC frame.
const AAC_FRAME: u32 = 1024;

/// Finds the first audio track of a file. `None` is for files of formats and
/// codecs that are not decoded packet by packet, which are not looked at any
/// further.
pub fn open(mut source: Box<dyn Source>) -> Result<Option<Track>, String> {
    let failed = |error: std::io::Error| error.to_string();
    let length = source.seek(SeekFrom::End(0)).map_err(failed)?;
    source.rewind().map_err(failed)?;
    let mut head = Vec::new();
    std::io::Read::read_to_end(&mut std::io::Read::take(&mut source, 8192), &mut head)
        .map_err(failed)?;
    source.rewind().map_err(failed)?;
    let track = if oc_caf::is_caf(&head) {
        Some(caf(source)?)
    } else if oc_mkv::is_mkv(&head) {
        mkv(source)?
    } else if is_mp4(&head) {
        mp4(source)?
    } else if head.starts_with(b"RIFF") && head.get(8..12) == Some(b"WAVE") {
        match flac::wave(&mut source)? {
            Some(file) => Some(file.track(source)?),
            None => Some(wave(source)?),
        }
    } else if head.starts_with(b"OggS") {
        flac::ogg(source)?
    } else if oc_avi::is_avi(&head) {
        flac::avi(source)?
    } else if head.starts_with(b"RIFF") {
        None
    } else if flac::is_flac(&mut source)? {
        // Before the others, as it has checksums and they can be there by chance.
        Some(flac::file(source)?)
    } else if oc_ts::is_ts(&head) {
        None
    } else {
        adts(source, &head, length)?
    };
    if track.as_ref().is_some_and(|track| track.sample_rate == 0) {
        return Err("the sound has a sample rate of 0".into());
    }
    // The packets of an MP4 file can be anywhere, so its table could name the
    // same ones over and over, and a small file hold endless audio.
    let size = track.as_ref().and_then(|track| track.packets.totals());
    if size.is_some_and(|(_, bytes)| bytes > length) {
        return Err("the packets of the track are larger than the file".into());
    }
    Ok(track)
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

    /// `headers` are the three of Vorbis, as Matroska packs them.
    fn vorbis(headers: &[u8], container: &'static str, packets: Packets) -> Result<Track, String> {
        let failed = |error: oc_vorbis::Error| format!("Vorbis headers: {error}");
        let parts = oc_vorbis::parse_packed_headers(headers).map_err(failed)?;
        let [identification, comment, setup] = parts[..] else {
            return Err(format!("{} Vorbis headers, not 3", parts.len()));
        };
        let decoder = oc_vorbis::Decoder::from_headers(identification, comment, setup);
        let decoder = Box::new(decoder.map_err(failed)?);
        let info = decoder.info().ok_or("Vorbis headers without a format")?;
        Ok(Track {
            channels: info.channels,
            sample_rate: info.sample_rate,
            mask: 0,
            codec: Codec::Vorbis {
                decoder,
                longest: (info.blocksize_0.max(info.blocksize_1) / 2) as u32,
            },
            container,
            skip: 0,
            length: None,
            packets,
        })
    }

    /// The most samples per channel there can be: what the container says, but
    /// no more than the packets have room for.
    pub fn most_frames(&self) -> u64 {
        let longest = match &self.codec {
            Codec::Alac(config) => config.frame_length,
            Codec::Vorbis { longest, .. } => *longest,
            // A file has no list of packets.
            Codec::Flac(flac) if flac.is_file() => return self.length.unwrap_or(u64::MAX),
            Codec::Flac(_) => flac::LONGEST,
            _ => AAC_FRAME,
        };
        let room = match self.packets.totals() {
            Some((count, _)) => count * u64::from(longest),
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
            Codec::Vorbis { decoder, longest } => {
                let order = oc_vorbis::wave_output_order(channels);
                let decode = |packet: &[u8], out: &mut Vec<f32>| {
                    let samples = decoder.decode_packet(packet).map_err(|e| e.to_string())?;
                    if order.is_empty() {
                        out.extend(samples);
                    } else {
                        let frames = samples.chunks_exact(channels);
                        out.extend(frames.flat_map(|frame| order.iter().map(|&c| frame[c])));
                    }
                    Ok(packet.len())
                };
                play(
                    packets,
                    &mut span,
                    channels,
                    *longest,
                    decode,
                    |silent, s| {
                        writer.silence(silent, s.len())?;
                        writer.floats(s)
                    },
                )
            }
            Codec::Flac(flac) => flac.decode_into(packets, &mut span, writer),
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

fn caf(mut source: Box<dyn Source>) -> Result<Track, String> {
    let index = oc_caf::Index::open(&mut source).map_err(|error| error.to_string())?;
    let description = index.description;
    let (start, length) = index.data;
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
            let places = index.packets.iter().map(|packet| Place {
                offset: packet.offset,
                size: packet.size,
                frames: packet.frames,
                trim: 0,
            });
            let packets = Packets::of_places(source, places.collect());
            Track::alac(&index.cookie, "CAF", packets)?
        }
        b"flac" => {
            let places = index.packets.iter().map(|packet| Place {
                offset: packet.offset,
                size: packet.size,
                frames: packet.frames,
                trim: 0,
            });
            let places: Vec<Place> = places.collect();
            flac::packets(&index.cookie, "CAF", source, places)?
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

fn wave(mut source: Box<dyn Source>) -> Result<Track, String> {
    let file = oc_wav::Index::open(&mut source).map_err(|error| error.to_string())?;
    Ok(Track {
        channels: file.channels as usize,
        sample_rate: file.sample_rate,
        mask: 0,
        codec: Codec::Samples(file.format, true),
        container: "WAVE",
        skip: 0,
        length: None,
        packets: {
            let frame = file.channels as usize * file.format.bytes();
            let mut packets = in_blocks(source, file.data, frame);
            packets.left_out = file.cut;
            packets
        },
    })
}

fn mkv(source: Box<dyn Source>) -> Result<Option<Track>, String> {
    let movie = oc_mkv::IndexedMovie::open(source).map_err(|error| error.to_string())?;
    let Some(track) = movie.audio_track() else {
        return Err("Matroska has no audio track".to_string());
    };
    let (id, private) = (track.codec_id.clone(), track.codec_private.to_vec());
    if !matches!(&id[..], "A_ALAC" | "A_AAC" | "A_VORBIS" | "A_FLAC") {
        return Ok(None);
    }
    let index = movie.track_index(track.number).unwrap_or(0);
    let unpack = movie.frame_decoder(index).map_err(|e| e.to_string())?;
    let (delay, damaged) = (track.codec_delay_ns, movie.is_damaged());
    let mut found = match &id[..] {
        "A_ALAC" => Track::alac(&private, "Matroska", Packets::none())?,
        "A_AAC" => {
            let config = oc_aac::parse_audio_specific_config(&private);
            let config = config.map_err(|error| error.to_string())?;
            Track::aac(config, "Matroska", Packets::none())
        }
        "A_FLAC" => flac::track(&private, "Matroska", Packets::none())?,
        _ => Track::vorbis(&private, "Matroska", Packets::none())?,
    };
    let rate = u64::from(found.sample_rate);
    let mut places = Vec::new();
    let of_track = movie.places().iter().filter(|place| place.track == index);
    let mut of_track = of_track.filter(|place| !place.discardable).peekable();
    while let Some(place) = of_track.next() {
        // How long a packet is, Vorbis does not say, and FLAC only in the packet.
        let time = match (&found.codec, of_track.peek()) {
            (Codec::Vorbis { .. } | Codec::Flac(_), Some(next)) => next.pts_ns.saturating_sub(place.pts_ns).max(0),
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
        places.extend(of_track.filter(|place| !place.discardable).map(|place| Place {
            offset: place.offset,
            size: place.size as u32,
            ..Place::default()
        }));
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
    Ok(Some(found))
}

fn mp4(mut source: Box<dyn Source>) -> Result<Option<Track>, String> {
    let movie = oc_mp4::read(&mut source).map_err(|error| error.to_string())?;
    let track = movie.audio_track().ok_or("MP4 has no audio track")?;
    let entry = track
        .sample_entry
        .as_ref()
        .ok_or("audio track has no sample entry")?;
    let alac = &entry.fourcc == b"alac";
    let flac = &entry.fourcc == b"fLaC";
    if !alac && !flac && &entry.fourcc != b"mp4a" {
        return Ok(None);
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
    let mut found = if alac {
        let cookie = entry
            .alac_cookie
            .as_deref()
            .ok_or("the ALAC track has no cookie")?;
        let mut found = Track::alac(cookie, "MP4", packets)?;
        let (skip, length) = presented(track, movie.timescale, found.sample_rate);
        (found.skip, found.length) = (skip, length);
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
    } else {
        // MPEG audio in an `mp4a` entry is not decoded here.
        if matches!(entry.object_type_indication(), Some(0x69 | 0x6B)) {
            return Ok(None);
        }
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
    Ok(Some(found))
}

fn adts(source: Box<dyn Source>, head: &[u8], length: u64) -> Result<Option<Track>, String> {
    // Tags before and after the sound.
    let start = oc_mp3::skip_id3v2(head) as u64;
    let mut source = source;
    let mut tail = Vec::new();
    let tag = length.saturating_sub(128).max(start);
    let read = source.seek(SeekFrom::Start(tag));
    read.and_then(|_| source.read_to_end(&mut tail))
        .map_err(|error| error.to_string())?;
    let end = if tail.starts_with(b"TAG") {
        tag
    } else {
        length
    };

    // The first frame says what all of them are.
    let from = head.get(start as usize..).unwrap_or_default();
    let first = (0..from.len())
        .filter(|&at| from[at] == 0xFF)
        .find_map(|at| {
            let header = oc_aac::parse_adts(&from[at..]).ok()?;
            // A second one where it says, or the end, or too far to see.
            let next = from.get(at + header.frame_length..).unwrap_or_default();
            (next.len() < 2 || (next[0] == 0xFF && next[1] & 0xF6 == 0xF0)).then_some((at, header))
        });
    let Some((at, header)) = first else {
        return Ok(None);
    };
    let packets = Packets::of_adts(source, start + at as u64, end);
    let packets = packets.map_err(|error| error.to_string())?;
    Ok(Some(Track::aac(header.config, "ADTS", packets)))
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
