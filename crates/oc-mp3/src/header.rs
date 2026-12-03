//! Frame headers, ISO/IEC 11172-3 and 13818-3 Layer III.
//!
//! A frame header is four bytes: eleven sync bits, the version, the layer, the
//! bitrate and sample rate indexes, the padding bit and the channel mode.  The
//! frame length follows from the bitrate, so a decoder can walk a stream
//! without a container.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    /// MPEG-1 (ISO/IEC 11172-3), 1152 samples per frame.
    Mpeg1,
    /// MPEG-2 low sampling frequency (ISO/IEC 13818-3), 576 samples per frame.
    Mpeg2,
    /// MPEG-2.5, the unofficial extension down to 8 kHz.
    Mpeg25,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelMode {
    Stereo,
    JointStereo,
    DualChannel,
    Mono,
}

impl ChannelMode {
    pub fn channels(self) -> usize {
        match self {
            ChannelMode::Mono => 1,
            _ => 2,
        }
    }
}

/// Everything the header says about a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub version: Version,
    pub bitrate_kbps: u32,
    pub sample_rate: u32,
    pub padding: bool,
    pub mode: ChannelMode,
    /// Joint stereo sub-mode: bit 1 is intensity, bit 0 is mid/side.
    pub mode_extension: u8,
    pub crc: bool,
    pub frame_len: usize,
    pub samples_per_frame: usize,
    pub channels: usize,
    pub side_info_len: usize,
}

impl FrameHeader {
    pub fn is_mpeg1(&self) -> bool {
        self.version == Version::Mpeg1
    }

    pub fn is_mono(&self) -> bool {
        self.mode == ChannelMode::Mono
    }

    pub fn is_joint_stereo(&self) -> bool {
        self.mode == ChannelMode::JointStereo
    }

    /// Mid/side stereo is enabled for joint stereo frames whose extension bit 0
    /// is set.
    pub fn uses_ms_stereo(&self) -> bool {
        self.is_joint_stereo() && (self.mode_extension & 0x02) != 0
    }

    /// Intensity stereo is enabled for joint stereo frames whose extension bit 1
    /// is set.
    pub fn uses_intensity_stereo(&self) -> bool {
        self.is_joint_stereo() && (self.mode_extension & 0x01) != 0
    }

    /// Parse a four byte header. `None` means either "not a frame" (so the
    /// caller should resynchronise) or a reserved combination the standard does
    /// not define.
    pub fn parse(data: &[u8]) -> Option<FrameHeader> {
        if data.len() < 4 {
            return None;
        }
        let word = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        if word & 0xffe0_0000 != 0xffe0_0000 {
            return None;
        }
        let version_bits = (word >> 19) & 0x3;
        let version = match version_bits {
            0 => Version::Mpeg25,
            2 => Version::Mpeg2,
            3 => Version::Mpeg1,
            _ => return None,
        };
        // Layer III is `01`; every other layer is a different decoder.
        if (word >> 17) & 0x3 != 0x1 {
            return None;
        }
        let bitrate_index = ((word >> 12) & 0xf) as usize;
        let rate_index = ((word >> 10) & 0x3) as usize;
        if bitrate_index == 0 || bitrate_index == 15 || rate_index == 3 {
            return None;
        }
        let bitrate_kbps = match version {
            Version::Mpeg1 => MPEG1_BITRATES[bitrate_index],
            _ => MPEG2_BITRATES[bitrate_index],
        };
        let sample_rate = match version {
            Version::Mpeg1 => MPEG1_RATES[rate_index],
            Version::Mpeg2 => MPEG2_RATES[rate_index],
            Version::Mpeg25 => MPEG25_RATES[rate_index],
        };
        let padding = ((word >> 9) & 1) != 0;
        let mode = match (word >> 6) & 0x3 {
            0 => ChannelMode::Stereo,
            1 => ChannelMode::JointStereo,
            2 => ChannelMode::DualChannel,
            _ => ChannelMode::Mono,
        };
        let mode_extension = ((word >> 4) & 0x3) as u8;
        let crc = ((word >> 16) & 1) == 0;
        let samples_per_frame = if version == Version::Mpeg1 { 1152 } else { 576 };
        let channels = mode.channels();
        // 144 * bitrate / rate for MPEG-1, half that for the low rate versions,
        // because they carry half as many samples in a frame.
        let frame_len = if version == Version::Mpeg1 {
            144 * bitrate_kbps as usize * 1000 / sample_rate as usize
        } else {
            72 * bitrate_kbps as usize * 1000 / sample_rate as usize
        } + padding as usize;
        let side_info_len = match (version, channels) {
            (Version::Mpeg1, 1) => 17,
            (Version::Mpeg1, _) => 32,
            (_, 1) => 9,
            (_, _) => 17,
        };
        Some(FrameHeader {
            version,
            bitrate_kbps,
            sample_rate,
            padding,
            mode,
            mode_extension,
            crc,
            frame_len,
            samples_per_frame,
            channels,
            side_info_len,
        })
    }

    /// Bytes of a frame that are not header, CRC or side information: the
    /// payload the bit reservoir is fed with.
    pub fn main_data_len(&self) -> usize {
        let overhead = 4 + if self.crc { 2 } else { 0 } + self.side_info_len;
        self.frame_len.saturating_sub(overhead)
    }
}

static MPEG1_BITRATES: [u32; 16] = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
];

static MPEG2_BITRATES: [u32; 16] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0,
];

static MPEG1_RATES: [u32; 4] = [44100, 48000, 32000, 0];
static MPEG2_RATES: [u32; 4] = [22050, 24000, 16000, 0];
static MPEG25_RATES: [u32; 4] = [11025, 12000, 8000, 0];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_44k_stereo_frame() {
        // 0xFFFB9064: MPEG-1 Layer III, 128 kbps, 44.1 kHz, no padding,
        // joint stereo with both mid/side and intensity.
        let header = FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x64]).unwrap();
        assert_eq!(header.version, Version::Mpeg1);
        assert_eq!(header.bitrate_kbps, 128);
        assert_eq!(header.sample_rate, 44100);
        assert_eq!(header.frame_len, 417);
        assert_eq!(header.samples_per_frame, 1152);
        assert_eq!(header.channels, 2);
        assert_eq!(header.side_info_len, 32);
        assert!(header.uses_ms_stereo());
        assert!(!header.uses_intensity_stereo());
        assert_eq!(header.main_data_len(), 417 - 4 - 32);
    }

    #[test]
    fn parses_a_mpeg2_mono_frame() {
        // MPEG-2 Layer III, 32 kbps, 22.05 kHz, mono.
        let header = FrameHeader::parse(&[0xff, 0xf3, 0x40, 0xc0]).unwrap();
        assert_eq!(header.version, Version::Mpeg2);
        assert_eq!(header.bitrate_kbps, 32);
        assert_eq!(header.sample_rate, 22050);
        assert_eq!(header.frame_len, 104);
        assert_eq!(header.samples_per_frame, 576);
        assert_eq!(header.channels, 1);
        assert_eq!(header.side_info_len, 9);
    }

    #[test]
    fn rejects_reserved_and_foreign_headers() {
        assert!(FrameHeader::parse(&[0xff, 0xfb, 0xf0, 0x64]).is_none()); // bad bitrate
        assert!(FrameHeader::parse(&[0xff, 0xfb, 0x9c, 0x64]).is_none()); // bad rate
        assert!(FrameHeader::parse(&[0xff, 0xfd, 0x90, 0x64]).is_none()); // layer II
        assert!(FrameHeader::parse(&[0xff, 0xeb, 0x90, 0x64]).is_none()); // MPEG-2.5 Layer II
        assert!(FrameHeader::parse(&[0x00, 0x00, 0x00, 0x00]).is_none());
    }
}
