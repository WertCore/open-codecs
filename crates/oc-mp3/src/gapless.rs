//! Encoder delay and padding, so a decoded stream can be trimmed to exactly
//! the samples the encoder was given.
//!
//! MP3 is a lapped transform: the first frames carry the filterbank's warm-up
//! and the last ones carry its tail, so a decoder emits `delay` samples of
//! pre-roll before the first real sample and `padding` samples of post-roll
//! after the last one.  Encoders that care about gapless playback record both
//! counts in the LAME extension of the Xing/Info header, and a player that
//! wants sample-accurate output drops them.
//!
//! Both counts include the decoder's own 529 sample filterbank delay, which is
//! why a player subtracts it from the padding rather than adding it.

use crate::Frame;

/// The decoder's filterbank delay, counted inside both LAME fields.
pub const DECODER_DELAY: u32 = 529;

/// Where the Xing/Info tag may hide: encoders disagree about whether it starts
/// right after the side information or a little further in.
const SEARCH_LIMIT: usize = 192;

/// Encoder delay and padding, in samples per channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gapless {
    /// Samples of pre-roll, decoder delay included.
    pub delay: u32,
    /// Samples of post-roll, decoder delay included.
    pub padding: u32,
}

impl Gapless {
    /// Samples to drop from the front of the decoded stream.
    pub fn skip_start(&self) -> usize {
        (self.delay + DECODER_DELAY) as usize
    }

    /// Samples to drop from the end of the decoded stream.  A tag whose
    /// padding does not even cover the decoder delay trims nothing.
    pub fn skip_end(&self) -> usize {
        self.padding.saturating_sub(DECODER_DELAY) as usize
    }
}

/// Read the LAME extension of a Xing/Info header.
///
/// `None` when the frame carries no such tag, or carries one without the LAME
/// extension, which is the common case for streams not produced by LAME.
pub fn parse(frame: &Frame<'_>) -> Option<Gapless> {
    let body = frame.main_data;
    let window = body.len().min(SEARCH_LIMIT);
    let mut start = 0;
    while start + 8 <= window {
        let magic = &body[start..start + 4];
        if magic == b"Xing" || magic == b"Info" {
            return lame_extension(body, start);
        }
        start += 1;
    }
    None
}

/// Walk the Xing tag's optional fields and read the delays that follow them.
fn lame_extension(body: &[u8], start: usize) -> Option<Gapless> {
    let flags = u32::from_be_bytes(body.get(start + 4..start + 8)?.try_into().ok()?);
    let mut cursor = start + 8;
    // Frames, bytes, seek table, quality: each present only when its flag is.
    for (bit, len) in [(1u32, 4usize), (2, 4), (4, 100), (8, 4)] {
        if flags & bit != 0 {
            cursor += len;
        }
    }
    // A LAME tag starts with a four byte encoder name and a five byte version,
    // then revision, lowpass, peak, two replay gains, flags and the bitrate
    // before the packed delays.  Other encoders write their own name here, and
    // a name we do not recognise means the layout is unknown.
    let name = body.get(cursor..cursor + 4)?;
    if name != b"LAME" && name != b"Lavf" && name != b"Lavc" {
        return None;
    }
    let delays = body.get(cursor + 21..cursor + 24)?;
    let delay = ((delays[0] as u32) << 4) | ((delays[1] as u32) >> 4);
    let padding = (((delays[1] as u32) & 0x0f) << 8) | delays[2] as u32;
    Some(Gapless { delay, padding })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::side_info::{GranuleInfo, SideInfo};
    use crate::header::{ChannelMode, FrameHeader, Version};

    fn header() -> FrameHeader {
        FrameHeader {
            version: Version::Mpeg1,
            layer: crate::header::Layer::Layer3,
            bitrate_kbps: 128,
            sample_rate: 44100,
            padding: false,
            mode: ChannelMode::Stereo,
            mode_extension: 0,
            crc: false,
            frame_len: 417,
            samples_per_frame: 1152,
            channels: 2,
            side_info_len: 32,
        }
    }

    /// Build a frame whose main data holds `body`.
    fn frame_with<'a>(body: &'a [u8]) -> crate::Frame<'a> {
        crate::Frame {
            offset: 0,
            header: header(),
            side_info: SideInfo {
                main_data_begin: 0,
                granules: [[GranuleInfo::default(); 2]; 2],
                scfsi: [[false; 4]; 2],
                channels: 2,
                granule_count: 2,
            },
            main_data: body,
        }
    }

    fn xing_with_lame(delay: u32, padding: u32) -> Vec<u8> {
        let mut body = vec![0u8; 8];
        body[0..4].copy_from_slice(b"Info");
        // All four optional fields present, so the LAME tag starts at 8+4+4+100+4.
        body[4..8].copy_from_slice(&0x0fu32.to_be_bytes());
        body.extend_from_slice(&[0u8; 4 + 4 + 100 + 4]);
        let mut tag = vec![0u8; 24];
        tag[0..4].copy_from_slice(b"LAME");
        tag[4..9].copy_from_slice(b"3.100");
        // The delays are packed as 12 bits each, little end first.
        let packed = ((delay & 0xfff) << 12) | (padding & 0xfff);
        tag[21] = (packed >> 16) as u8;
        tag[22] = (packed >> 8) as u8;
        tag[23] = packed as u8;
        body.extend_from_slice(&tag);
        body
    }

    #[test]
    fn the_lame_delays_are_unpacked() {
        let body = xing_with_lame(576, 1344);
        let parsed = parse(&frame_with(&body)).expect("tag parses");
        assert_eq!(parsed.delay, 576);
        assert_eq!(parsed.padding, 1344);
        // Both counts include the decoder delay, which a player subtracts.
        assert_eq!(parsed.skip_start(), 576 + 529);
        assert_eq!(parsed.skip_end(), 1344 - 529);
    }

    #[test]
    fn a_short_padding_trims_nothing_at_the_end() {
        // 100 is less than the decoder delay, so there is no tail to drop.
        let parsed = Gapless { delay: 1105, padding: 100 };
        assert_eq!(parsed.skip_end(), 0);
    }

    #[test]
    fn a_xing_header_without_lame_has_no_gapless_data() {
        let mut body = vec![0u8; 8];
        body[0..4].copy_from_slice(b"Xing");
        body[4..8].copy_from_slice(&0u32.to_be_bytes());
        body.extend_from_slice(b"Lavc59.1.10");
        assert!(parse(&frame_with(&body)).is_none());
    }
}
