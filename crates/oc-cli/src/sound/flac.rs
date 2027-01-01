//! FLAC in files of its own, and in packets of other containers.

use std::cell::{Cell, RefCell};
use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

use oc_flac::{metadata, Config, Decoder, FrameHeader, Item, Md5, Reader, StreamInfo};

use super::output::{Format, Writer};
use super::packets::{Packets, Place, Source};
use super::track::{Codec, Track};
use super::{play_changing, Played, Span, MAX_DAMAGED};

/// Samples per channel that a frame can have.
pub const LONGEST: u32 = 65536;

/// What all channels of a frame can have, and a packet.
const MOST_SAMPLES: usize = LONGEST as usize * oc_flac::MAX_CHANNELS;

/// The number of FLAC in the formats of WAVE and AVI files.
const WAVE_TAG: u16 = 0xf1ac;

pub struct Flac {
    /// What the first frame has, or if that is not known STREAMINFO.
    format: Format,
    info: Option<StreamInfo>,
    /// Of a FLAC file. Others have packets.
    reader: Option<Reader<Box<dyn Source>>>,
    /// The number of the first sample in an Ogg file.
    first_sample: u64,
}

fn failed(error: std::io::Error) -> String {
    format!("reading: {error}")
}

/// The speakers that a file names, if they are not more than the channels, or else
/// those of the specification.
fn speakers(mask: Option<u32>, channels: usize) -> u32 {
    let mask = mask.filter(|mask| mask.count_ones() as usize <= channels);
    mask.unwrap_or_else(|| metadata::default_mask(channels))
}

fn format_of(header: &FrameHeader, mask: Option<u32>) -> Format {
    Format {
        channels: header.channels as u16,
        // Without a rate it is no sound, but a WAVE file needs one.
        sample_rate: header.sample_rate.max(1),
        bits: Some(header.bit_depth),
        mask: speakers(mask, header.channels),
    }
}

/// Whether a file is FLAC without another container.
pub fn is_flac(source: &mut Box<dyn Source>) -> Result<bool, String> {
    let found = Reader::open(&mut *source).map_err(failed)?.is_some();
    source.rewind().map_err(failed)?;
    Ok(found)
}

pub fn file(source: Box<dyn Source>) -> Result<Track, String> {
    let reader = Reader::open(source).map_err(failed)?;
    of_reader(reader.ok_or("no FLAC frames")?, "FLAC", None)
}

fn of_reader(
    mut reader: Reader<Box<dyn Source>>,
    container: &'static str,
    mask: Option<u32>,
) -> Result<Track, String> {
    let mask = mask.or(reader.channel_mask());
    let first = reader.first_frame().map_err(failed)?;
    let header = first.map(|frame| frame.header);
    let mut flac = Flac::new(reader.info().copied(), header, mask)?;
    flac.reader = Some(reader);
    Ok(flac.track(container, Packets::none()))
}

/// A track of a container with these metadata blocks.
pub fn track(blocks: &[u8], container: &'static str, packets: Packets) -> Result<Track, String> {
    let config = Config::parse(blocks).map_err(|error| format!("FLAC metadata: {error}"))?;
    let flac = Flac::new(Some(config.info), None, config.channel_mask)?;
    Ok(flac.track(container, packets))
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
        let start = bytes_at(&mut source, place.offset, u64::from(place.size).min(16))?;
        header = FrameHeader::parse(&start, None).ok();
        if header.is_some() {
            break;
        }
    }
    let flac = Flac::new(None, header, None)?;
    Ok(flac.track(container, Packets::of_places(source, places)))
}

fn bytes_at(source: &mut Box<dyn Source>, offset: u64, size: u64) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    source.seek(SeekFrom::Start(offset)).map_err(failed)?;
    let read = source.take(size).read_to_end(&mut bytes);
    read.map_err(failed)?;
    Ok(bytes)
}

/// A WAVE file with FLAC frames in a row, and STREAMINFO behind its format. `None` if
/// it has something else, or is something else.
pub fn wave(source: &mut Box<dyn Source>) -> Result<Option<WaveFile>, String> {
    let head = bytes_at(source, 0, 12)?;
    if !head.starts_with(b"RIFF") || !head.ends_with(b"WAVE") {
        source.rewind().map_err(failed)?;
        return Ok(None);
    }
    let length = source.seek(SeekFrom::End(0)).map_err(failed)?;
    let mut format = None;
    let mut at = 12;
    while at + 8 <= length {
        let head = bytes_at(source, at, 8)?;
        let [.., a, b, c, d] = head[..] else { break };
        let size = u64::from(u32::from_le_bytes([a, b, c, d]));
        at += 8;
        match (&head[..4], &format) {
            (b"fmt ", None) => {
                let bytes = bytes_at(source, at, size.min(1024))?;
                let Some(found) = wave_format(&bytes) else {
                    break;
                };
                format = Some(found);
            }
            (b"data", Some((info, mask))) => {
                // Programs that cannot go back leave all bits set.
                let cut = size > length - at && size != u32::MAX.into();
                return Ok(Some(WaveFile {
                    info: *info,
                    mask: *mask,
                    data: (at, length.min(at + size)),
                    cut,
                }));
            }
            _ => {}
        }
        at += size + (size & 1);
    }
    source.rewind().map_err(failed)?;
    Ok(None)
}

pub struct WaveFile {
    info: Option<StreamInfo>,
    mask: Option<u32>,
    data: (u64, u64),
    cut: bool,
}

impl WaveFile {
    pub fn reader(&self, source: Box<dyn Source>) -> Reader<Box<dyn Source>> {
        let (start, end) = self.data;
        Reader::of_frames(source, start, end, self.info)
    }

    pub fn track(self, source: Box<dyn Source>) -> Result<Track, String> {
        let mut track = of_reader(self.reader(source), "WAVE", self.mask)?;
        track.packets.left_out = self.cut;
        Ok(track)
    }
}

/// STREAMINFO and the speakers in a `WAVEFORMATEX` of FLAC.
fn wave_format(format: &[u8]) -> Option<(Option<StreamInfo>, Option<u32>)> {
    let short = |at: usize| Some(u16::from_le_bytes([*format.get(at)?, *format.get(at + 1)?]));
    let tag = short(0)?;
    // Extensible ones have the speakers, and the tag in an identifier.
    let extensible = tag == 0xfffe;
    if tag != WAVE_TAG && !(extensible && short(24)? == WAVE_TAG) {
        return None;
    }
    let extra = format.get(18..).unwrap_or_default();
    let extra = &extra[..extra.len().min(short(16).unwrap_or(0).into())];
    let info = extra.len().checked_sub(StreamInfo::LENGTH);
    let info = info.and_then(|at| StreamInfo::parse(&extra[at..]).ok());
    let mask = (extensible && format.len() >= 24)
        .then(|| u32::from(short(20).unwrap_or(0)) | u32::from(short(22).unwrap_or(0)) << 16);
    Some((info, mask.filter(|&mask| mask != 0)))
}

/// The FLAC track of an AVI file. `None` if the sound of it is something else.
pub fn avi(mut source: Box<dyn Source>) -> Result<Option<Track>, String> {
    let mut file = Vec::new();
    source.read_to_end(&mut file).map_err(failed)?;
    let Ok(movie) = oc_avi::Movie::open(&file) else {
        return Ok(None);
    };
    let Some(found) = movie.audio_track() else {
        return Ok(None);
    };
    let Some((_, mask)) = wave_format(found.format) else {
        return Ok(None);
    };
    let index = movie.track_index(found.number).unwrap_or(0);
    let start = file.as_ptr() as usize;
    let places = movie.track_samples(index).map(|sample| Place {
        // Samples are parts of the file.
        offset: (sample.data.as_ptr() as usize - start) as u64,
        size: sample.data.len() as u32,
        frames: 0,
        trim: 0,
    });
    let info = found.extradata.len().checked_sub(StreamInfo::LENGTH);
    let info = info.map_or(&[][..], |at| &found.extradata[at..]);
    let places: Vec<Place> = places.filter(|place| place.size > 0).collect();
    let mut track = packets(info, "AVI", source, places)?;
    if let (Some(mask), Codec::Flac(flac)) = (mask, &mut track.codec) {
        flac.format.mask = speakers(Some(mask), track.channels);
        track.mask = flac.format.mask;
    }
    Ok(Some(track))
}

/// The mapping of FLAC to Ogg (RFC 9639, 10.1): a first packet with this, the
/// version, a number of header packets, the signature of a FLAC file and STREAMINFO.
const OGG_SIGNATURE: &[u8] = b"\x7fFLAC";
/// What is in front of the signature of a FLAC file there.
const OGG_MAPPING: usize = 9;

/// Files from before 2004 have a FLAC file in packets, without a mapping.
fn starts_stream(packet: &[u8]) -> bool {
    packet.starts_with(OGG_SIGNATURE) || packet.starts_with(b"fLaC")
}

/// What a decoder needs of these metadata blocks, as the first packet of a stream: no
/// pictures or the like. Of blocks that are of no use the signature is left, and then
/// the frames have to say all.
pub fn header(blocks: Option<&[u8]>) -> Arc<[u8]> {
    let mut header = b"fLaC".to_vec();
    let blocks = blocks.unwrap_or_default();
    let blocks = metadata::blocks(blocks.strip_prefix(b"fLaC").unwrap_or(blocks));
    let (mut has_info, mut has_mask) = (false, false);
    for (block, contents) in blocks {
        let mask = match block.kind {
            metadata::BlockKind::StreamInfo
                if contents.len() == StreamInfo::LENGTH && !has_info =>
            {
                has_info = true;
                header.extend([0, 0, 0, StreamInfo::LENGTH as u8]);
                header.extend_from_slice(contents);
                None
            }
            metadata::BlockKind::VorbisComment if !has_mask => metadata::Comments::parse(contents)
                .ok()
                .and_then(|comments| comments.channel_mask()),
            _ => None,
        };
        if let Some(mask) = mask {
            has_mask = true;
            let field = format!("WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x{mask:x}");
            // A block of this field alone, behind a vendor without a name.
            header.extend([4, 0, 0, 12 + field.len() as u8, 0, 0, 0, 0, 1, 0, 0, 0]);
            header.extend((field.len() as u32).to_le_bytes());
            header.extend(field.bytes());
        }
    }
    header.into()
}

/// The metadata in the first packet of a stream.
fn first_blocks(packet: &[u8]) -> Vec<u8> {
    let is_mapped = packet.starts_with(OGG_SIGNATURE);
    let blocks = packet.get(if is_mapped { OGG_MAPPING } else { 0 }..);
    blocks.unwrap_or_default().to_vec()
}

/// Whether a packet has a metadata block that says something about the samples.
fn is_useful_block(packet: &[u8]) -> bool {
    packet
        .first()
        .is_some_and(|kind| matches!(kind & 0x7f, 0 | 4))
}

/// Frames start with their sync code, which no metadata block does.
fn is_frame(packet: &[u8]) -> bool {
    packet.first() == Some(&0xff)
}

/// The metadata of a stream that starts with these packets, if it is FLAC.
pub fn ogg_blocks(packets: &[impl AsRef<[u8]>]) -> Option<Vec<u8>> {
    let first = packets.first().map(AsRef::as_ref);
    let mut blocks = first_blocks(first.filter(|packet| starts_stream(packet))?);
    let more = packets[1..].iter().map(AsRef::as_ref);
    for packet in more.take_while(|packet| !is_frame(packet)) {
        if is_useful_block(packet) {
            blocks.extend_from_slice(packet);
        }
    }
    Some(blocks)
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
    if packet.starts_with(OGG_SIGNATURE) && packet.get(5) != Some(&1) {
        return Err("unsupported: a version of FLAC in Ogg other than 1".into());
    }
    let mut blocks = first_blocks(&packet);
    let mut header = None;
    while let Some(found) = reader.next_packet(&mut packet).map_err(failed)? {
        if found.serial == serial {
            if found.first || is_frame(&packet) {
                let info = Config::parse(&blocks).ok().map(|config| config.info);
                header = FrameHeader::parse(&packet, info.as_ref()).ok();
                break;
            }
            if is_useful_block(&packet) {
                blocks.extend_from_slice(&packet);
            }
        }
    }
    drop(reader);
    source.rewind().map_err(failed)?;
    let packets = Packets::of_ogg(source, serial, starts_stream);
    let mut track = track(&blocks, "Ogg", packets)?;
    if let (Codec::Flac(flac), Some(header)) = (&mut track.codec, header) {
        flac.first_sample = flac.sample_of(&header);
    }
    Ok(Some(track))
}

impl Flac {
    /// What `header` says counts, if there is one.
    fn new(
        info: Option<StreamInfo>,
        header: Option<FrameHeader>,
        mask: Option<u32>,
    ) -> Result<Flac, String> {
        let of_info = info.map(|info| Format {
            channels: info.channels as u16,
            sample_rate: info.sample_rate.max(1),
            bits: Some(info.bit_depth),
            mask: speakers(mask, info.channels),
        });
        let of_header = header.map(|header| format_of(&header, mask));
        let format = of_header
            .or(of_info)
            .ok_or("no FLAC frame could be found")?;
        Ok(Flac {
            format,
            info,
            reader: None,
            first_sample: 0,
        })
    }

    fn track(self, container: &'static str, packets: Packets) -> Track {
        Track {
            channels: self.format.channels.into(),
            sample_rate: self.format.sample_rate,
            mask: self.format.mask,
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

    pub fn bits(&self) -> u32 {
        self.format.bits.unwrap_or(16)
    }

    /// The number of the first sample of a frame in a container.
    fn sample_of(&self, header: &FrameHeader) -> u64 {
        let fixed = self.info.filter(|info| info.min_block == info.max_block);
        match fixed {
            Some(info) if !header.variable => header.number * u64::from(info.max_block),
            _ => header.number,
        }
    }

    pub(super) fn decode_into(
        &mut self,
        packets: &mut Packets,
        span: &mut Span,
        writer: &mut Writer,
    ) -> Result<Played, String> {
        if let Some(reader) = &mut self.reader {
            let mut played = play_file(reader, self.format, span, writer)?;
            played.left_out |= packets.left_out;
            return Ok(played);
        }
        let mut stream = Stream::new(self.info);
        // Frames that are not to be heard need not be decoded, as none depends on
        // another.
        if span.skip > 0 {
            self.pass_over(packets, span)?;
            stream.sums.forget();
        }
        self.play_packets(packets, span, stream, writer)
    }

    /// Goes ahead in the packets, and takes what was passed over off the span.
    fn pass_over(&self, packets: &mut Packets, span: &mut Span) -> Result<(), String> {
        let info = self.info;
        let skip = &mut span.skip;
        let passes = |head: &[u8]| match FrameHeader::parse(head, info.as_ref()) {
            Ok(header) if u64::from(header.block_size) <= *skip => {
                *skip -= u64::from(header.block_size);
                true
            }
            _ => false,
        };
        packets.pass_over(passes).map_err(failed)?;

        let target = self.first_sample.saturating_add(span.skip);
        let position = i64::try_from(target).unwrap_or(i64::MAX);
        if span.skip == 0 || !packets.seek_ogg(position).map_err(failed)? {
            return Ok(());
        }
        // The first frame there says which one it is.
        let mut packet = Vec::new();
        let mut here = None;
        while here.is_none() && packets.next(&mut packet)?.is_some() {
            let header = FrameHeader::parse(&packet, self.info.as_ref());
            here = header
                .ok()
                .filter(|_| is_frame(&packet))
                .map(|h| self.sample_of(&h));
        }
        let ahead = here.and_then(|here| here.checked_sub(self.first_sample));
        let ahead = ahead.filter(|&ahead| ahead <= span.skip).unwrap_or(0);
        // From the same page again, or from the start if that frame is of no use.
        let position = if ahead > 0 { position } else { -1 };
        packets.seek_ogg(position).map_err(failed)?;
        span.skip -= ahead;
        Ok(())
    }

    fn play_packets(
        &self,
        packets: &mut Packets,
        span: &mut Span,
        mut stream: Stream,
        writer: &mut Writer,
    ) -> Result<Played, String> {
        let channels = Cell::new(usize::from(self.format.channels));
        // What the samples are that come next, if that is not what came before.
        let change = RefCell::new(None);
        let mut format = self.format;
        let mut mask = Some(self.format.mask);
        let decode = |packet: &[u8], out: &mut Vec<i32>| {
            if !is_frame(packet) {
                if let Some(new) = stream.metadata(packet) {
                    mask = new;
                }
                return Ok(packet.len());
            }
            stream.begin(&mut mask)?;
            let mut at = 0;
            // Some put more than one frame into a packet.
            while at == 0 || packet.get(at) == Some(&0xff) {
                let start = out.len();
                // Though not more than the largest frame has, all together.
                if start > 0 {
                    let next = FrameHeader::parse(&packet[at..], stream.decoder.info());
                    let next = next.map_err(|error| error.to_string())?;
                    if start + next.block_size as usize * next.channels > MOST_SAMPLES {
                        return Err("more frames in a packet than it has room for".into());
                    }
                }
                let decoded = stream.decoder.decode(&packet[at..], out);
                let (header, size) = decoded.map_err(|error| error.to_string())?;
                stream.sums.add(&header, &out[start..]);
                let new = format_of(&header, mask);
                if !new.is_same(&format) {
                    if start > 0 {
                        return Err("frames of different formats in a packet".into());
                    }
                    format = new;
                    channels.set(header.channels);
                    change.replace(Some(new));
                }
                at += size;
            }
            Ok(packet.len())
        };
        let length = self.info.map_or(0, |info| info.max_block);
        let sink = |silent, samples: &[i32]| {
            if let Some(format) = change.take() {
                writer.next_part(format)?;
            }
            writer.silence(silent, samples.len())?;
            writer.integers(samples)
        };
        let mut played = play_changing(packets, span, &channels, length, decode, sink)?;
        played.checksum = stream.sums.finish();
        Ok(played)
    }
}

/// A stream in packets, or one after the other.
struct Stream {
    decoder: Decoder,
    sums: Sums,
    /// The metadata of a stream whose first frame is still to come.
    blocks: Option<Vec<u8>>,
}

impl Stream {
    fn new(info: Option<StreamInfo>) -> Stream {
        Stream {
            decoder: Decoder::new(info),
            sums: Sums::new(info),
            blocks: None,
        }
    }

    /// Takes a packet that is no frame. Returns the speakers that are known so far
    /// if a stream begins: none.
    fn metadata(&mut self, packet: &[u8]) -> Option<Option<u32>> {
        if starts_stream(packet) {
            self.blocks = Some(first_blocks(packet));
            return Some(None);
        }
        if let Some(blocks) = &mut self.blocks {
            if is_useful_block(packet) {
                blocks.extend_from_slice(packet);
            }
        }
        None
    }

    /// Makes use of the metadata when the first frame comes.
    fn begin(&mut self, mask: &mut Option<u32>) -> Result<(), String> {
        let Some(blocks) = self.blocks.take() else {
            return Ok(());
        };
        let config = Config::parse(&blocks).ok();
        let info = config.map(|config| config.info);
        *mask = config.and_then(|config| config.channel_mask);
        self.decoder = Decoder::new(info);
        self.sums.next(info, false);
        Ok(())
    }
}

/// The frames of a FLAC file, and silence where the numbers in them say that some
/// are missing.
fn play_file(
    reader: &mut Reader<Box<dyn Source>>,
    mut format: Format,
    span: &mut Span,
    writer: &mut Writer,
) -> Result<Played, String> {
    let mut played = Played::default();
    let mut sums = Sums::new(reader.info().copied());
    sums.is_file = true;
    let mut mask = Some(format.mask);
    if span.skip > 0 {
        sums.forget();
        let first = reader.first_frame().map_err(failed)?;
        let base = first.map_or(0, |first| first.sample);
        let target = base.saturating_add(span.skip);
        if let Some(here) = reader.seek(target).map_err(failed)? {
            // One that is missing is heard as what comes after it.
            span.skip = target.saturating_sub(here);
        } else {
            span.skip -= span
                .skip
                .min(reader.info().and_then(|info| info.total).unwrap_or(0));
        }
    }
    let mut samples = Vec::new();
    // Samples per channel that were lost since the last frame, and in how many
    // frames.
    let (mut lost_samples, mut lost_frames) = (0u64, 0u64);
    let mut block = u64::from(LONGEST);
    while span.left > 0 {
        let Some(item) = reader.next(&mut samples).map_err(failed)? else {
            break;
        };
        let header = match item {
            Item::Frame(frame) => frame.header,
            Item::Damage {
                offset,
                error,
                lost,
            } => {
                let error = || format!("byte {offset}: {error}");
                played.first_error.get_or_insert_with(error);
                played.left_out |= lost == 0;
                lost_samples += lost;
                lost_frames += lost.div_ceil(block);
                sums.damaged = true;
                continue;
            }
            Item::Stream => {
                // Nothing tells where in the file silence would have to be.
                played.left_out |= lost_samples > 0;
                (lost_samples, lost_frames) = (0, 0);
                mask = reader.channel_mask();
                sums.next(reader.info().copied(), true);
                continue;
            }
        };
        block = u64::from(header.block_size);
        sums.add(&header, &samples);
        let new = format_of(&header, mask);
        if !new.is_same(&format) {
            writer.next_part(new)?;
            format = new;
        }
        let (silence, frames) = (
            std::mem::take(&mut lost_samples),
            std::mem::take(&mut lost_frames),
        );
        // Silence takes no bytes of the file, so numbers alone must not make it any
        // length: all of it has to be in proportion to the good frames.
        if frames > 0 && played.damaged.saturating_add(frames) > MAX_DAMAGED + played.good {
            played.left_out = true;
        } else if frames > 0 {
            played.damaged += frames;
            let heard = span.pass(silence);
            writer.silence(heard, samples.len())?;
            played.frames += heard;
        }
        let heard = span.cut(&samples, header.channels);
        writer.integers(heard)?;
        played.good += 1;
        played.frames += (heard.len() / header.channels) as u64;
        samples.clear();
    }
    // What is missing at the end, no frame says for sure.
    played.missing = lost_frames;
    if played.good == 0 && played.first_error.is_some() {
        return Err(played.first_error.unwrap_or_default());
    }
    if span.left == 0 {
        sums.forget();
    }
    played.checksum = sums.finish();
    Ok(played)
}

/// The checksums of one stream after the other.
struct Sums {
    /// Of the stream that is decoded, and what it should become.
    md5: Option<(Md5, [u8; 16])>,
    /// Samples per channel so far, and how many there should be.
    frames: u64,
    total: Option<u64>,
    damaged: bool,
    /// A file of its own has the sum of all that is in it. A part that was cut out of
    /// one and put into a container still has the sum of the whole.
    is_file: bool,
    so_far: Option<bool>,
}

impl Sums {
    fn new(info: Option<StreamInfo>) -> Sums {
        Sums {
            md5: info.and_then(|info| info.md5).map(|sum| (Md5::new(), sum)),
            frames: 0,
            total: info.and_then(|info| info.total),
            damaged: false,
            is_file: false,
            so_far: None,
        }
    }

    fn add(&mut self, header: &FrameHeader, samples: &[i32]) {
        self.frames += u64::from(header.block_size);
        if let Some((md5, _)) = &mut self.md5 {
            md5.samples(samples, header.bit_depth);
        }
    }

    /// Not all samples are decoded, so that there is nothing to compare.
    fn forget(&mut self) {
        self.md5 = None;
    }

    /// Ends the stream, and starts another.
    fn next(&mut self, info: Option<StreamInfo>, is_file: bool) {
        let so_far = self.end();
        *self = Sums {
            so_far,
            is_file,
            ..Sums::new(info)
        };
    }

    fn end(&mut self) -> Option<bool> {
        let same = self.md5.take().map(|(md5, sum)| md5.finish() == sum);
        let all = self.is_file || self.total == Some(self.frames);
        let same = same.filter(|&same| !self.damaged && (same || all));
        match (self.so_far, same) {
            (Some(one), Some(other)) => Some(one && other),
            (one, other) => one.or(other),
        }
    }

    fn finish(mut self) -> Option<bool> {
        self.end()
    }
}
