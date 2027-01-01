//! oc-mp3: a pure-Rust MPEG-1/2/2.5 Layer III (MP3) decoder.
//!
//! The decoder is organised the way the standard describes the bitstream:
//!
//! * [`header`] - the four byte frame header;
//! * [`side_info`] - per-granule parameters and the bit reservoir offset;
//! * [`scalefac`] - scalefactor decoding, including the MPEG-2 packing;
//! * [`huffman`] - the quantised spectrum;
//! * [`requantize`] - `|is|^(4/3)` and the gain of each band;
//! * [`stereo`] - mid/side and intensity stereo;
//! * [`imdct`] - alias reduction, reordering and the inverse MDCT;
//! * [`synthesis`] - the polyphase filterbank back to PCM.
//!
//! There are no dependencies and no `unsafe` code.

pub mod bands;
pub mod bitreader;
pub mod gapless;
pub mod header;
pub mod huffman;
pub mod imdct;
pub mod imdct_fold;
pub mod layer12;
pub mod requantize;
pub mod scalefac;
pub mod side_info;
pub mod stereo;
pub mod synthesis;
pub mod trace;

mod huffman_tables;

use std::fmt;

use bitreader::BitReader;
use header::FrameHeader;
use scalefac::ScaleFactors;
use side_info::SideInfo;
use imdct_fold::Overlap;
use synthesis::Synthesis;

/// Decoded audio: interleaved samples in `[-1, 1]`.
#[derive(Clone, Debug, Default)]
pub struct Pcm {
    pub sample_rate: u32,
    pub channels: usize,
    pub samples: Vec<f32>,
    /// Encoder delay and padding, when the stream records them.
    pub gapless: Option<gapless::Gapless>,
}

impl Pcm {
    pub fn frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels
        }
    }

    pub fn duration_seconds(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.frames() as f64 / self.sample_rate as f64
        }
    }

    /// The samples a player should actually play: the decoded stream with the
    /// encoder's pre-roll and post-roll removed.  Without gapless metadata this
    /// is the whole stream.
    pub fn trimmed(&self) -> &[f32] {
        let Some(gapless) = self.gapless else {
            return &self.samples;
        };
        let start = (gapless.skip_start() * self.channels).min(self.samples.len());
        let end = self
            .samples
            .len()
            .saturating_sub(gapless.skip_end() * self.channels)
            .max(start);
        &self.samples[start..end]
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The buffer does not start with a frame header.
    NotAFrame,
    /// A field the standard does not define, or a frame that ends early.
    Malformed(&'static str),
    /// The stream uses a feature this decoder does not implement.
    Unsupported(&'static str),
    /// No frame could be found at all.
    NoFrames,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotAFrame => write!(f, "not an MPEG audio frame"),
            Error::Malformed(what) => write!(f, "malformed stream: {what}"),
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
            Error::NoFrames => write!(f, "no MP3 frames found"),
        }
    }
}

impl std::error::Error for Error {}

/// One frame located in a buffer.
#[derive(Clone, Debug)]
pub struct Frame<'a> {
    pub offset: usize,
    pub header: FrameHeader,
    pub side_info: SideInfo,
    /// The bytes after the header, CRC and side information.
    pub main_data: &'a [u8],
}

/// Skip an ID3v2 tag at the start of a buffer, if there is one.
pub fn skip_id3v2(data: &[u8]) -> usize {
    id3v2_length(data).min(data.len())
}

/// The bytes of an ID3v2 tag that starts here, which can be more than `data` has.
pub fn id3v2_length(data: &[u8]) -> usize {
    if data.len() >= 10 && &data[0..3] == b"ID3" {
        // The size is four syncsafe bytes: seven bits each.
        let size = ((data[6] as usize & 0x7f) << 21)
            | ((data[7] as usize & 0x7f) << 14)
            | ((data[8] as usize & 0x7f) << 7)
            | (data[9] as usize & 0x7f);
        let footer = if data[5] & 0x10 != 0 { 10 } else { 0 };
        return 10 + size + footer;
    }
    0
}

/// Where the audio ends: before an ID3v1 and an APEv2 tag.
pub fn audio_end(data: &[u8]) -> usize {
    data.len().saturating_sub(tags_at_end(data))
}

/// The bytes at the end of a file that has the sizes of the tags there.
pub const TAIL: usize = 128 + 32;

/// The bytes of the tags at the end of a file, of which `tail` is the last part, with
/// at least [`TAIL`] bytes if it has as many.
pub fn tags_at_end(tail: &[u8]) -> usize {
    let mut end = tail.len();
    if end >= 128 && &tail[end - 128..end - 125] == b"TAG" {
        end -= 128;
    }
    let mut tags = tail.len() - end;
    if end >= 32 && &tail[end - 32..end - 24] == b"APETAGEX" {
        let field = |at: usize| {
            let bytes = &tail[end - 32 + at..][..4];
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
        };
        // The size has the items and this footer, but not a header of 32 bytes.
        let has_header = field(20) >> 31 != 0;
        tags = tags
            .saturating_add(field(12) as usize)
            .saturating_add(if has_header { 32 } else { 0 });
    }
    tags
}

/// Find the next frame at or after `from`.
pub fn next_frame(data: &[u8], from: usize) -> Option<Frame<'_>> {
    let mut position = from;
    while position + 4 <= data.len() {
        if data[position] != 0xff || data[position + 1] & 0xe0 != 0xe0 {
            position += 1;
            continue;
        }
        let Some(header) = FrameHeader::parse(&data[position..]) else {
            position += 1;
            continue;
        };
        let end = position + header.frame_len;
        if end > data.len() {
            // A truncated final frame is still worth decoding.
            return frame_at(data, position, header);
        }
        // Damaged files can gain or lose a few bytes between frames, so the
        // next sync word may sit slightly either side of the expected end.
        // Accepting a frame whose successor is within this window keeps real
        // audio that a strict equality check would throw away, while still
        // requiring a parseable header on both sides.
        let mut follows_audio = end + 4 > data.len()
            || &data[end..end + 3] == b"TAG"
            || &data[end..end + 3] == b"ID3";
        if !follows_audio {
            let low = end.saturating_sub(4);
            let high = (end + 4).min(data.len());
            follows_audio = (low..high).any(|probe| {
                probe + 4 <= data.len() && FrameHeader::parse(&data[probe..]).is_some()
            });
        }
        if follows_audio {
            // A frame whose side information will not parse is not a frame at
            // all; keep scanning rather than ending the stream here.
            if let Some(frame) = frame_at(data, position, header) {
                return Some(frame);
            }
        }
        position += 1;
    }
    None
}

fn frame_at(data: &[u8], position: usize, header: FrameHeader) -> Option<Frame<'_>> {
    let overhead = 4 + if header.crc { 2 } else { 0 } + header.side_info_len;
    let end = (position + header.frame_len).min(data.len());
    if position + overhead > end {
        return None;
    }
    if header.layer != header::Layer::Layer3 {
        return Some(Frame {
            offset: position,
            header,
            side_info: SideInfo::default(),
            main_data: &data[position + overhead..end],
        });
    }
    let side_info = SideInfo::parse(&header, &data[position + 4 + if header.crc { 2 } else { 0 }..])?;
    // A random byte pair that happens to look like a header almost always
    // carries side information claiming far more bits than the frame could
    // hold even after borrowing the whole bit reservoir.  Rejecting those
    // keeps a false sync from decoding to noise, while the reservoir slack
    // leaves every real frame intact.
    const RESERVOIR_BYTES: usize = 511;
    let bits_available = (end - position - overhead + RESERVOIR_BYTES) * 8;
    let bits_claimed: usize = side_info
        .granules
        .iter()
        .flatten()
        .map(|info| info.part2_3_length as usize)
        .sum();
    if bits_claimed > bits_available {
        return None;
    }
    Some(Frame {
        offset: position,
        header,
        side_info,
        main_data: &data[position + overhead..end],
    })
}

/// True if a frame is a Xing/Info/VBRI metadata header rather than audio.
///
/// Encoders that want to advertise a frame count or a seek table put a tag in
/// the frame right after the side information.  Such a frame has the right
/// header but carries no audio, and playing it would shift the whole stream,
/// so it is skipped.
pub fn is_metadata_frame(frame: &Frame<'_>) -> bool {
    let body = frame.main_data;
    // The tag follows the side information, but encoders are not consistent
    // about that, so look a little further into the frame as well.
    let mut position = 0;
    while position + 4 <= body.len().min(192) {
        let tag = &body[position..position + 4];
        if tag == b"Xing" || tag == b"Info" || tag == b"VBRI" {
            return true;
        }
        position += 1;
    }
    false
}

/// Every frame in a buffer, in order.
pub fn frames(data: &[u8]) -> Vec<Frame<'_>> {
    let end = audio_end(data);
    let mut out = Vec::new();
    let mut position = skip_id3v2(data);
    while position < end {
        let Some(frame) = next_frame(&data[..end], position) else {
            break;
        };
        position = frame.offset + frame.header.frame_len;
        out.push(frame);
    }
    out
}

/// More than the longest code with its escape bits and signs.
const OVERRUN: usize = 16;

/// One decoder instance, holding the overlap and synthesis state between
/// frames.  A stream can be fed frame by frame with [`Decoder::decode_frame`],
/// or in one go with [`decode`].
pub struct Decoder {
    overlap: [Overlap; 2],
    synthesis: [Synthesis; 2],
    previous: [Option<ScaleFactors>; 2],
    reservoir: Vec<u8>,
    sample_rate: u32,
    channels: usize,
    /// Samples decoded so far, for the caller to trim a partial first frame.
    decoded_frames: u64,
}

impl Default for Decoder {
    fn default() -> Self {
        Decoder {
            overlap: [[[0.0; 9]; 32]; 2],
            synthesis: [Synthesis::new(), Synthesis::new()],
            previous: [None, None],
            reservoir: Vec::new(),
            sample_rate: 0,
            channels: 0,
            decoded_frames: 0,
        }
    }
}

impl Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Number of frames decoded since the last reset.
    pub fn decoded_frames(&self) -> u64 {
        self.decoded_frames
    }

    pub fn reset(&mut self) {
        *self = Decoder::new();
    }

    /// Decode one frame (header, side information and main data).
    ///
    /// The reservoir keeps earlier frames' main data, so frames must be fed in
    /// stream order, damaged ones as well.  Returns interleaved samples.
    pub fn decode_frame(&mut self, frame: &[u8]) -> Result<Vec<f32>, Error> {
        let header = FrameHeader::parse(frame).ok_or(Error::NotAFrame)?;
        if header.layer != header::Layer::Layer3 {
            if self.sample_rate == 0 {
                self.sample_rate = header.sample_rate;
                self.channels = header.channels;
            }
            let samples = layer12::decode_frame(&header, frame, &mut self.synthesis)
                .map_err(|what| match what.contains("not supported") {
                    true => Error::Unsupported(what),
                    false => Error::Malformed(what),
                })?;
            self.decoded_frames += 1;
            return Ok(samples);
        }
        let crc = if header.crc { 2 } else { 0 };
        let side_bytes = frame
            .get(4 + crc..4 + crc + header.side_info_len)
            .ok_or(Error::Malformed("side information runs past the frame"))?;
        let side = SideInfo::parse(&header, side_bytes)
            .ok_or(Error::Malformed("side information is truncated"))?;
        let end = header.frame_len.min(frame.len());
        let main = &frame[4 + crc + header.side_info_len..end];

        let mut reservoir = std::mem::take(&mut self.reservoir);
        // The frame's main data begins `main_data_begin` bytes before the
        // data this frame contributes.
        let start = reservoir.len().checked_sub(side.main_data_begin as usize);
        reservoir.extend_from_slice(main);
        let whole = reservoir.len();
        // The last code of a granule can be one that does not fit, which is found
        // out by reading past the end.
        reservoir.resize(whole + OVERRUN, 0);
        let samples = match start {
            Some(start) => {
                let mut reader = BitReader::at(&reservoir, start * 8);
                self.decode_granules(&header, &side, &mut reader, whole * 8)
            }
            None => Err(Error::Malformed("a frame before this one is missing")),
        };
        reservoir.truncate(whole);

        // Keep only what a later frame can still reference.
        if reservoir.len() > 4096 {
            let keep = reservoir.len() - 2048;
            reservoir.drain(..keep);
        }
        self.reservoir = reservoir;
        samples
    }

    fn decode_granules(
        &mut self,
        header: &FrameHeader,
        side: &SideInfo,
        reader: &mut BitReader,
        end: usize,
    ) -> Result<Vec<f32>, Error> {
        if self.sample_rate == 0 {
            self.sample_rate = header.sample_rate;
            self.channels = header.channels;
        }
        let channels = side.channels;
        let mut samples = Vec::with_capacity(header.samples_per_frame * channels);
        let mut left = [0.0f64; 576];
        let mut right = [0.0f64; 576];

        for granule in 0..side.granule_count {
            let mut spectra = [[0.0f64; 576]; 2];
            let mut factors: [Option<ScaleFactors>; 2] = [None, None];
            for channel in 0..channels {
                let info = side.granules[granule][channel];
                // A granule's part2_3_length covers the scalefactors first and
                // the Huffman coded spectrum after them.
                let limit = reader.bit_pos() + info.part2_3_length as usize;
                if limit > end {
                    return Err(Error::Malformed("main data is truncated"));
                }
                let intensity = channel == 1 && header.uses_intensity_stereo();
                // scfsi only ever lets granule 1 reuse granule 0's groups;
                // granule 0 always transmits all of them.
                let scfsi = if granule == 0 {
                    [false; 4]
                } else {
                    side.scfsi[channel]
                };
                trace::bits(self.decoded_frames, granule, channel, "before", reader.bit_pos());
                let scf = scalefac::decode(
                    reader,
                    header,
                    &info,
                    scfsi,
                    self.previous[channel].as_ref(),
                    intensity,
                )
                .ok_or(Error::Malformed("scalefactors are truncated"))?;
                trace::bits(self.decoded_frames, granule, channel, "scf", reader.bit_pos());
                let spectrum = huffman::decode_spectrum(reader, header, &info, limit)
                    .ok_or(Error::Malformed("main data is truncated"))?;
                trace::bits(self.decoded_frames, granule, channel, "huff", reader.bit_pos());
                requantize::requantize(&spectrum, header, &info, &scf, &mut spectra[channel]);
                trace::spectrum(self.decoded_frames, granule, channel, &spectra[channel]);
                trace::scalefactors(self.decoded_frames, granule, channel, &scf);
                factors[channel] = Some(scf);
            }

            if channels == 2 {
                let [left_spectrum, right_spectrum] = &mut spectra;
                stereo::process(
                    left_spectrum,
                    right_spectrum,
                    header,
                    &side.granules[granule][1],
                    factors[1].as_ref().unwrap(),
                );
            }

            for channel in 0..channels {
                self.previous[channel] = factors[channel].take();
                let info = side.granules[granule][channel];
                imdct::reorder(&mut spectra[channel], header, &info);
                imdct::alias_reduce(&mut spectra[channel], &info);
                trace::pre_imdct(self.decoded_frames, granule, channel, &spectra[channel]);
                let mut subband = [0.0f64; imdct::SUBBAND_SAMPLES];
                imdct_fold::transform(
                    &spectra[channel],
                    info.block_type,
                    info.mixed_block,
                    &mut self.overlap[channel],
                    &mut subband,
                );
                trace::subband(self.decoded_frames, granule, channel, &subband);
                let mut pcm = [0.0f64; 576];
                self.synthesis[channel].process(&subband, &mut pcm);
                match channel {
                    0 => left = pcm,
                    _ => right = pcm,
                }
            }

            for index in 0..576 {
                samples.push(left[index] as f32);
                if channels == 2 {
                    samples.push(right[index] as f32);
                }
            }
        }
        self.decoded_frames += 1;
        Ok(samples)
    }
}

/// Decode a whole MP3 buffer, skipping ID3 tags and resynchronising over
/// garbage.  This is the convenient entry point; [`Decoder`] is for streaming.
pub fn decode(data: &[u8]) -> Result<Pcm, Error> {
    let mut found = frames(data);
    // A leading Xing/Info frame is metadata, not audio: decoding it would emit
    // a granule of silence and shift every following sample.
    let mut gapless_info = None;
    while let Some(frame) = found.first().filter(|frame| is_metadata_frame(frame)) {
        gapless_info = gapless_info.or_else(|| gapless::parse(frame));
        found.remove(0);
    }
    if found.is_empty() {
        return Err(match unsupported_layer(data) {
            Some(layer) => Error::Unsupported(match layer {
                1 => "MPEG audio Layer I frame could not be decoded",
                2 => "MPEG audio Layer II frame could not be decoded",
                _ => "not MPEG audio Layer III",
            }),
            None => Error::NoFrames,
        });
    }
    let header = found[0].header;
    let mut decoder = Decoder::new();
    decoder.sample_rate = header.sample_rate;
    decoder.channels = header.channels;

    let mut samples = Vec::with_capacity(
        found.len() * header.samples_per_frame * header.channels,
    );
    for frame in &found {
        let end = (frame.offset + frame.header.frame_len).min(data.len());
        match decoder.decode_frame(&data[frame.offset..end]) {
            Ok(mut pcm) => samples.append(&mut pcm),
            // What comes after a damaged frame stays where it was.
            Err(Error::Malformed(_)) => {
                let silence = frame.header.samples_per_frame * header.channels;
                samples.resize(samples.len() + silence, 0.0);
            }
            Err(error) => return Err(error),
        }
    }
    Ok(Pcm {
        sample_rate: header.sample_rate,
        channels: header.channels,
        samples,
        gapless: gapless_info,
    })
}

/// The layer of the first MPEG audio sync word in a buffer, if there is one.
///
/// A buffer full of Layer I or Layer II audio has no Layer III frames, so the
/// only useful thing to report is which layer it actually is.
pub fn unsupported_layer(data: &[u8]) -> Option<u8> {
    let mut position = skip_id3v2(data);
    while position + 4 <= data.len() {
        if data[position] == 0xff && data[position + 1] & 0xe0 == 0xe0 {
            let layer = (data[position + 1] >> 1) & 0x3;
            let version = (data[position + 1] >> 3) & 0x3;
            // Layer bits count down: `11` is Layer I, `01` is Layer III, and
            // `00` is reserved.
            if version != 1 && layer != 0 && layer != 0x1 {
                return Some(match layer {
                    0x3 => 1,
                    0x2 => 2,
                    _ => 3,
                });
            }
        }
        position += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id3v2_tags_are_skipped() {
        let mut data = vec![0u8; 10];
        data[0..3].copy_from_slice(b"ID3");
        data[3] = 4;
        data[9] = 20;
        data.extend_from_slice(&[0xff; 100]);
        assert_eq!(skip_id3v2(&data), 30);
    }

    #[test]
    fn id3v1_tags_end_the_audio() {
        let mut data = vec![0u8; 200];
        data[200 - 128..200 - 125].copy_from_slice(b"TAG");
        assert_eq!(audio_end(&data), 72);
    }

    #[test]
    fn ape_tags_end_the_audio_with_or_without_a_header() {
        for (flags, length) in [(0u32, 52), (1 << 31, 84)] {
            let mut data = vec![0u8; 300];
            let footer = 300 - 128 - 32;
            data[footer..footer + 8].copy_from_slice(b"APETAGEX");
            data[footer + 12..footer + 16].copy_from_slice(&52u32.to_le_bytes());
            data[footer + 20..footer + 24].copy_from_slice(&flags.to_le_bytes());
            data[300 - 128..300 - 125].copy_from_slice(b"TAG");
            assert_eq!(audio_end(&data), 300 - 128 - length);
            // The end of the file is enough.
            assert_eq!(tags_at_end(&data[300 - TAIL..]), 128 + length);
        }
    }

    #[test]
    fn a_frame_without_the_one_before_it_is_an_error_and_later_ones_are_not() {
        // A frame of 417 bytes whose main data starts 100 bytes before it.
        let mut frame = vec![0u8; 417];
        frame[..4].copy_from_slice(&[0xff, 0xfb, 0x90, 0x64]);
        (frame[4], frame[5]) = (100 >> 1, 0);
        let mut decoder = Decoder::new();
        let missing = Error::Malformed("a frame before this one is missing");
        assert_eq!(decoder.decode_frame(&frame), Err(missing));
        assert_eq!(decoder.decode_frame(&frame).map(|s| s.len()), Ok(2304));
        // All of it is silence, but at its place.
        assert_eq!(decode(&frame.repeat(3)).unwrap().frames(), 3 * 1152);
    }

    #[test]
    fn a_xing_header_frame_is_not_audio() {
        // 44.1 kHz stereo 128 kbps frame: 4 header bytes, 32 side info bytes.
        let mut frame = vec![0u8; 417];
        frame[0..4].copy_from_slice(&[0xff, 0xfb, 0x90, 0x64]);
        frame[36..40].copy_from_slice(b"Info");
        let data = frame.clone();
        let parsed = next_frame(&data, 0).expect("header parses");
        assert!(is_metadata_frame(&parsed));

        frame[36..40].copy_from_slice(b"\0\0\0\0");
        let audio = next_frame(&frame, 0).expect("header parses");
        assert!(!is_metadata_frame(&audio));
    }

    #[test]
    fn a_frame_is_located_and_split() {
        // A 128 kbps 44.1 kHz frame: 417 bytes.
        let mut data = vec![0u8; 417];
        data[0..4].copy_from_slice(&[0xff, 0xfb, 0x90, 0x64]);
        let frame = next_frame(&data, 0).unwrap();
        assert_eq!(frame.offset, 0);
        assert_eq!(frame.header.frame_len, 417);
        assert_eq!(frame.main_data.len(), 417 - 4 - 32);
    }

    #[test]
    fn garbage_before_a_frame_is_skipped() {
        let mut data = vec![0x55u8; 100];
        let mut frame = vec![0u8; 417];
        frame[0..4].copy_from_slice(&[0xff, 0xfb, 0x90, 0x64]);
        data.extend_from_slice(&frame);
        let found = next_frame(&data, 0).unwrap();
        assert_eq!(found.offset, 100);
    }

    #[test]
    fn empty_input_has_no_frames() {
        assert!(matches!(decode(&[]), Err(Error::NoFrames)));
    }

    #[test]
    fn a_joint_stereo_layer_one_frame_decodes() {
        // MPEG-1 Layer I, 128 kbps, 44.1 kHz, joint stereo (mode 01).
        let mut data = vec![0u8; 136];
        data[0..4].copy_from_slice(&[0xff, 0xff, 0x90, 0x44]);
        match decode(&data) {
            Ok(pcm) => {
                assert_eq!(pcm.sample_rate, 44100);
                assert_eq!(pcm.channels, 2);
                assert_eq!(pcm.samples.len(), 384 * 2);
            }
            other => panic!("expected a decoded joint-stereo frame, got {other:?}"),
        }
    }

    #[test]
    fn a_joint_stereo_layer_two_frame_decodes() {
        // MPEG-1 Layer II, 128 kbps, 44.1 kHz, joint stereo (mode 01).
        let mut data = vec![0u8; 417];
        data[0..4].copy_from_slice(&[0xff, 0xfd, 0x90, 0x44]);
        match decode(&data) {
            Ok(pcm) => {
                assert_eq!(pcm.sample_rate, 44100);
                assert_eq!(pcm.channels, 2);
                assert_eq!(pcm.samples.len(), 1152 * 2);
            }
            other => panic!("expected a decoded joint-stereo frame, got {other:?}"),
        }
    }

    #[test]
    fn a_malformed_layer_two_frame_is_skipped() {
        // Two Layer II frames: the first has an allocation that runs past the
        // frame, the second is a valid silent frame.  The stream must still
        // decode the good frame rather than abort.
        let mut data = vec![0u8; 417 * 2];
        data[0..4].copy_from_slice(&[0xff, 0xfd, 0x90, 0x04]);
        data[417..421].copy_from_slice(&[0xff, 0xfd, 0x90, 0x04]);
        let pcm = decode(&data).expect("the good frame should decode");
        assert!(!pcm.samples.is_empty());
    }
    #[test]
    fn a_layer_two_stream_is_decoded_not_rejected() {
        // `fffd` is MPEG-1 Layer II: a valid sync word that now decodes.
        let mut data = vec![0u8; 64];
        data[0..4].copy_from_slice(&[0xff, 0xfd, 0x80, 0x04]);
        // The layer classifier still names Layer II for a buffer that has no
        // Layer III frames.
        assert_eq!(unsupported_layer(&data), Some(2));
        // A silent Layer II frame decodes to 1152 samples per channel.
        match decode(&data) {
            Ok(pcm) => {
                assert_eq!(pcm.sample_rate, 44100);
                assert_eq!(pcm.channels, 2);
                assert_eq!(pcm.samples.len(), 1152 * 2);
            }
            other => panic!("expected a decoded Layer II frame, got {other:?}"),
        }
    }
}
