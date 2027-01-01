//! FLAC in files of its own, and in packets of other containers.

use std::cell::RefCell;
use std::io::{Read, Seek};

use oc_flac::{metadata, Config, Decoder, FrameHeader, Item, Md5, Reader, StreamInfo};

use super::output::Writer;
use super::packets::{Packets, Place, Source};
use super::track::{Codec, Track};
use super::{play, Played, Span, MAX_DAMAGED};

/// Samples per channel that a frame can have.
pub const LONGEST: u32 = 65535;

pub struct Flac {
    /// Frames with fewer bits are brought to this.
    pub bit_depth: u32,
    channels: usize,
    sample_rate: u32,
    info: Option<StreamInfo>,
    /// Of a FLAC file. Others have packets.
    reader: Option<Reader<Box<dyn Source>>>,
}

fn failed(error: std::io::Error) -> String {
    format!("reading: {error}")
}

/// Whether a file is FLAC without another container.
pub fn is_flac(source: &mut Box<dyn Source>) -> Result<bool, String> {
    let found = Reader::open(&mut *source).map_err(failed)?.is_some();
    source.rewind().map_err(failed)?;
    Ok(found)
}

pub fn file(source: Box<dyn Source>) -> Result<Track, String> {
    let reader = Reader::open(source).map_err(failed)?;
    let mut reader = reader.ok_or("no FLAC frames")?;
    let info = reader.info().copied();
    // The first frame is right about itself, whatever STREAMINFO says.
    let header = reader.first_header().map_err(failed)?;
    let flac = Flac::new(info, header)?;
    let mask = reader.channel_mask();
    Ok(Flac { reader: Some(reader), ..flac }.track("FLAC", mask, Packets::none()))
}

/// A track of a container with these metadata blocks.
pub fn track(blocks: &[u8], container: &'static str, packets: Packets) -> Result<Track, String> {
    let config = Config::parse(blocks).map_err(|error| format!("FLAC metadata: {error}"))?;
    let flac = Flac::new(Some(config.info), None)?;
    Ok(flac.track(container, config.channel_mask, packets))
}

/// [`track`], which may also have no metadata. Then the frames have to say all.
pub fn packets(
    blocks: &[u8],
    container: &'static str,
    mut source: Box<dyn Source>,
    places: Vec<Place>,
) -> Result<Track, String> {
    if !blocks.is_empty() {
        return track(blocks, container, Packets::of_places(source, places));
    }
    let mut header = None;
    for place in places.iter().take(MAX_DAMAGED as usize) {
        let mut start = Vec::new();
        let to = std::io::SeekFrom::Start(place.offset);
        source.seek(to).map_err(failed)?;
        let head = (&mut source).take(u64::from(place.size).min(16));
        { head }.read_to_end(&mut start).map_err(failed)?;
        header = FrameHeader::parse(&start, None).ok();
        if header.is_some() {
            break;
        }
    }
    let flac = Flac::new(None, header)?;
    Ok(flac.track(container, None, Packets::of_places(source, places)))
}

/// The mapping of FLAC to Ogg (RFC 9639, 10.1): a first packet with this, the
/// version, a number of header packets and STREAMINFO.
const OGG_SIGNATURE: &[u8] = b"\x7fFLAC";

fn starts_stream(packet: &[u8]) -> bool {
    packet.starts_with(OGG_SIGNATURE)
}

/// Finds the first FLAC stream of an Ogg file. `None` if there is none.
pub fn ogg(mut source: Box<dyn Source>) -> Result<Option<Track>, String> {
    let mut reader = oc_ogg::Reader::new(&mut source);
    let mut packet = Vec::new();
    // Files have all streams start before the first goes on.
    let serial = loop {
        match reader.next_packet(&mut packet).map_err(failed)? {
            Some(found) if found.first && starts_stream(&packet) => break found.serial,
            Some(found) if found.first => {}
            _ => return Ok(None),
        }
    };
    if packet.get(5) != Some(&1) {
        return Err("unsupported: a version of FLAC in Ogg other than 1".into());
    }
    // The metadata blocks as in a FLAC file. The first audio packet ends them.
    let mut blocks = packet.get(9..).unwrap_or_default().to_vec();
    while let Some(found) = reader.next_packet(&mut packet).map_err(failed)? {
        if found.serial == serial {
            if found.first || found.last || is_frame(&packet) {
                break;
            }
            // Pictures are of no use here.
            if packet.first().is_some_and(|kind| kind & 0x7f == 4) {
                blocks.extend_from_slice(&packet);
            }
        }
    }
    drop(reader);
    source.rewind().map_err(failed)?;
    let packets = Packets::of_ogg(source, serial, is_frame, starts_stream);
    track(&blocks, "Ogg", packets).map(Some)
}

/// Frames start with their sync code, which no metadata block does.
fn is_frame(packet: &[u8]) -> bool {
    packet.first() == Some(&0xff)
}

impl Flac {
    /// What `header` says counts, if there is one.
    fn new(info: Option<StreamInfo>, header: Option<FrameHeader>) -> Result<Flac, String> {
        let of_info = info.map(|info| (info.bit_depth, info.channels, info.sample_rate));
        let of_header = header.map(|h| (h.bit_depth, h.channels, h.sample_rate));
        let (bit_depth, channels, sample_rate) =
            of_header.or(of_info).ok_or("no FLAC frame could be found")?;
        Ok(Flac {
            bit_depth,
            channels,
            sample_rate,
            info,
            reader: None,
        })
    }

    fn track(self, container: &'static str, mask: Option<u32>, packets: Packets) -> Track {
        // Fewer speakers than channels are allowed, but not more.
        let mask = mask.filter(|mask| mask.count_ones() as usize <= self.channels);
        Track {
            channels: self.channels,
            sample_rate: self.sample_rate,
            mask: mask.unwrap_or_else(|| metadata::default_mask(self.channels)),
            codec: Codec::Flac(Box::new(self)),
            container,
            skip: 0,
            length: None,
            packets,
        }
    }

    pub fn is_file(&self) -> bool {
        self.reader.is_some()
    }

    pub(super) fn decode_into(
        &mut self,
        packets: &mut Packets,
        span: &mut Span,
        writer: &mut Writer,
    ) -> Result<Played, String> {
        let format = Format {
            bit_depth: self.bit_depth,
            channels: self.channels,
            sample_rate: self.sample_rate,
        };
        let sum = Sum {
            md5: self.info.and_then(|info| info.md5).map(|sum| (Md5::new(), sum)),
            frames: 0,
        };
        let Some(reader) = &mut self.reader else {
            let total = self.info.and_then(|info| info.total);
            let decoder = Decoder::new(self.info);
            let (mut played, sum) = play_packets(packets, span, &format, decoder, sum, writer)?;
            // A part that was cut out of a file still has the sum of the whole.
            let all = total == Some(sum.frames);
            let same = sum.is_right().filter(|&same| same || all);
            played.checksum = same.filter(|_| played.is_whole());
            return Ok(played);
        };
        play_file(reader, &format, sum, writer)
    }
}

fn play_packets(
    packets: &mut Packets,
    span: &mut Span,
    format: &Format,
    mut decoder: Decoder,
    mut sum: Sum,
    writer: &mut Writer,
) -> Result<(Played, Sum), String> {
    let changed = RefCell::new(None);
    let length = decoder.info().map_or(0, |info| info.max_block);
    let decode = |packet: &[u8], out: &mut Vec<i32>| {
        let (header, _) = decoder.decode(packet, out).map_err(|error| error.to_string())?;
        sum.add(&header, out);
        if let Err(error) = format.adapt(&header, out) {
            changed.replace(Some(error));
        }
        Ok(packet.len())
    };
    let played = play(packets, span, format.channels, length, decode, |silent, s| {
        if let Some(error) = changed.take() {
            return Err(error);
        }
        writer.silence(silent, s.len())?;
        writer.integers(s)
    })?;
    Ok((played, sum))
}

/// The frames of a FLAC file, and silence where the numbers in them say that some
/// are missing.
fn play_file(
    reader: &mut Reader<Box<dyn Source>>,
    format: &Format,
    mut sum: Sum,
    writer: &mut Writer,
) -> Result<Played, String> {
    let mut played = Played::default();
    let mut samples = Vec::new();
    // Samples per channel that were lost since the last frame, and in how many.
    let (mut lost_samples, mut lost_frames) = (0u64, 0u64);
    let mut block = u64::from(LONGEST);
    while let Some(item) = reader.next(&mut samples).map_err(failed)? {
        match item {
            Item::Damage { offset, error, lost } => {
                let error = || format!("byte {offset}: {error}");
                played.first_error.get_or_insert_with(error);
                played.left_out |= lost == 0;
                lost_samples += lost;
                lost_frames += lost.div_ceil(block);
                continue;
            }
            Item::Frame(frame) => {
                block = u64::from(frame.header.block_size);
                sum.add(&frame.header, &samples);
                format.adapt(&frame.header, &mut samples)?;
            }
        }
        played.damaged += std::mem::take(&mut lost_frames);
        if played.damaged > MAX_DAMAGED + played.good {
            let error = played.first_error.unwrap_or_default();
            return Err(format!("{error} ({} frames are missing there)", played.damaged));
        }
        let silence = std::mem::take(&mut lost_samples);
        writer.silence(silence, samples.len())?;
        writer.integers(&samples)?;
        played.good += 1;
        played.frames += silence + block;
        samples.clear();
    }
    // What is missing at the end, no frame says for sure.
    played.missing = lost_frames;
    if played.good == 0 {
        let error = played.first_error;
        return Err(error.unwrap_or_else(|| "there are no FLAC frames".into()));
    }
    played.checksum = sum.is_right().filter(|_| played.is_whole());
    Ok(played)
}

/// What a WAVE file can have only one of.
struct Format {
    bit_depth: u32,
    channels: usize,
    sample_rate: u32,
}

impl Format {
    /// Brings the samples of a frame to the format of the file.
    fn adapt(&self, header: &FrameHeader, samples: &mut [i32]) -> Result<(), String> {
        let (from, to) = if header.channels != self.channels {
            (self.channels, header.channels)
        } else if header.sample_rate != self.sample_rate {
            (self.sample_rate as usize, header.sample_rate as usize)
        } else if header.bit_depth > self.bit_depth {
            (self.bit_depth as usize, header.bit_depth as usize)
        } else {
            let shift = self.bit_depth - header.bit_depth;
            if shift > 0 {
                samples.iter_mut().for_each(|sample| *sample <<= shift);
            }
            return Ok(());
        };
        let what = if header.channels != self.channels {
            "channels"
        } else if header.sample_rate != self.sample_rate {
            "Hz"
        } else {
            "bits"
        };
        Err(format!(
            "unsupported: the sound changes from {from} to {to} {what}, which a WAVE file cannot"
        ))
    }
}

/// The checksum so far, and what it should become.
struct Sum {
    md5: Option<(Md5, [u8; 16])>,
    /// Samples per channel.
    frames: u64,
}

impl Sum {
    fn add(&mut self, header: &FrameHeader, samples: &[i32]) {
        self.frames += u64::from(header.block_size);
        if let Some((md5, _)) = &mut self.md5 {
            md5.samples(samples, header.bit_depth);
        }
    }

    fn is_right(self) -> Option<bool> {
        self.md5.map(|(md5, sum)| md5.finish() == sum)
    }
}
