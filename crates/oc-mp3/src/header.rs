//! Frame headers, ISO/IEC 11172-3 and 13818-3 Layers I, II and III.
//!
//! A frame header is four bytes: eleven sync bits, the version, the layer, the
//! bitrate and sample rate indexes, the padding bit and the channel mode.  The
//! frame length follows from the bitrate, so a decoder can walk a stream
//! without a container.
//!
//! The three layers share the header layout but not the bitrate tables, the
//! frame length formula or the number of samples a frame carries, so those are
//! all looked up per layer here.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    /// MPEG-1 (ISO/IEC 11172-3), 1152 samples per frame.
    Mpeg1,
    /// MPEG-2 low sampling frequency (ISO/IEC 13818-3), 576 samples per frame.
    Mpeg2,
    /// MPEG-2.5, the unofficial extension down to 8 kHz.
    Mpeg25,
}

/// The audio layer named by the two layer bits of the header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    /// Layer I: 384 samples per frame, 32 subbands of 12.
    Layer1,
    /// Layer II: 1152 samples per frame (576 for MPEG-2/2.5), 32 subbands.
    Layer2,
    /// Layer III: 1152 samples per frame (576 for MPEG-2/2.5).
    Layer3,
}

impl Layer {
    /// The layer number the standard uses: 1, 2 or 3.
    pub fn number(self) -> u8 {
        match self {
            Layer::Layer1 => 1,
            Layer::Layer2 => 2,
            Layer::Layer3 => 3,
        }
    }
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
    pub layer: Layer,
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
    /// Layer III only: bytes of side information after the header.  Layers I
    /// and II have no side information block at all.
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

    /// How many 32 sample synthesis time slots one frame covers.  Layer I
    /// carries 12 slots per subband, Layer II 36 for MPEG-1 and 18 for the low
    /// sampling frequency versions, Layer III 18.
    pub fn synthesis_slots(&self) -> usize {
        match self.layer {
            Layer::Layer1 => 12,
            Layer::Layer2 => {
                if self.version == Version::Mpeg1 {
                    36
                } else {
                    18
                }
            }
            Layer::Layer3 => 18,
        }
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
        // The layer bits count down: `11` is Layer I, `10` Layer II, `01`
        // Layer III and `00` is reserved.
        let layer = match (word >> 17) & 0x3 {
            0x3 => Layer::Layer1,
            0x2 => Layer::Layer2,
            0x1 => Layer::Layer3,
            _ => return None,
        };
        let bitrate_index = ((word >> 12) & 0xf) as usize;
        let rate_index = ((word >> 10) & 0x3) as usize;
        // Bitrate index 0 is free format, which carries no bitrate in the
        // header; 15 is forbidden.  Rate index 3 is reserved.
        if bitrate_index == 0 || bitrate_index == 15 || rate_index == 3 {
            return None;
        }
        let mpeg1 = version == Version::Mpeg1;
        let bitrate_kbps = match (layer, mpeg1) {
            (Layer::Layer1, true) => LAYER1_MPEG1_BITRATES[bitrate_index],
            (Layer::Layer1, false) => LAYER1_MPEG2_BITRATES[bitrate_index],
            (Layer::Layer2, true) => LAYER2_MPEG1_BITRATES[bitrate_index],
            (Layer::Layer2, false) => LAYER2_MPEG2_BITRATES[bitrate_index],
            (Layer::Layer3, true) => LAYER3_MPEG1_BITRATES[bitrate_index],
            (Layer::Layer3, false) => LAYER3_MPEG2_BITRATES[bitrate_index],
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
        let samples_per_frame = match layer {
            Layer::Layer1 => 384,
            Layer::Layer2 | Layer::Layer3 => {
                if mpeg1 {
                    1152
                } else {
                    576
                }
            }
        };
        let channels = mode.channels();
        let frame_len = frame_length(layer, version, bitrate_kbps, sample_rate, padding);
        let side_info_len = match layer {
            // Layers I and II put their allocation straight after the header.
            Layer::Layer1 | Layer::Layer2 => 0,
            Layer::Layer3 => match (version, channels) {
                (Version::Mpeg1, 1) => 17,
                (Version::Mpeg1, _) => 32,
                (_, 1) => 9,
                (_, _) => 17,
            },
        };
        Some(FrameHeader {
            version,
            layer,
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

/// The frame length in bytes.
///
/// Layer I packs four bytes per subband group, so its formula is
/// `(12 * bitrate / rate + padding) * 4`; Layers II and III use
/// `144 * bitrate / rate + padding` for MPEG-1 and half that for the low
/// sampling frequency versions, because they carry half as many samples.
fn frame_length(
    layer: Layer,
    version: Version,
    bitrate_kbps: u32,
    sample_rate: u32,
    padding: bool,
) -> usize {
    let bitrate = bitrate_kbps as usize * 1000;
    let rate = sample_rate as usize;
    match layer {
        Layer::Layer1 => (12 * bitrate / rate + padding as usize) * 4,
        _ => {
            let slots = if version == Version::Mpeg1 { 144 } else { 72 };
            slots * bitrate / rate + padding as usize
        }
    }
}

static LAYER1_MPEG1_BITRATES: [u32; 16] = [
    0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 0,
];

static LAYER1_MPEG2_BITRATES: [u32; 16] = [
    0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 0,
];

static LAYER2_MPEG1_BITRATES: [u32; 16] = [
    0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 0,
];

static LAYER2_MPEG2_BITRATES: [u32; 16] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0,
];

static LAYER3_MPEG1_BITRATES: [u32; 16] = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
];

static LAYER3_MPEG2_BITRATES: [u32; 16] = [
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
        assert_eq!(header.layer, Layer::Layer3);
        assert_eq!(header.bitrate_kbps, 128);
        assert_eq!(header.sample_rate, 44100);
        assert_eq!(header.frame_len, 417);
        assert_eq!(header.samples_per_frame, 1152);
        assert_eq!(header.channels, 2);
        assert_eq!(header.side_info_len, 32);
        assert_eq!(header.synthesis_slots(), 18);
        assert!(header.uses_ms_stereo());
        assert!(!header.uses_intensity_stereo());
        assert_eq!(header.main_data_len(), 417 - 4 - 32);
    }

    #[test]
    fn parses_a_mpeg2_mono_frame() {
        // MPEG-2 Layer III, 32 kbps, 22.05 kHz, mono.
        let header = FrameHeader::parse(&[0xff, 0xf3, 0x40, 0xc0]).unwrap();
        assert_eq!(header.version, Version::Mpeg2);
        assert_eq!(header.layer, Layer::Layer3);
        assert_eq!(header.bitrate_kbps, 32);
        assert_eq!(header.sample_rate, 22050);
        assert_eq!(header.frame_len, 104);
        assert_eq!(header.samples_per_frame, 576);
        assert_eq!(header.channels, 1);
        assert_eq!(header.side_info_len, 9);
    }

    #[test]
    fn parses_a_layer_one_frame() {
        // 0xFFFF: MPEG-1 Layer I, 448 kbps, 44.1 kHz, no padding, stereo.
        let header = FrameHeader::parse(&[0xff, 0xff, 0xe0, 0x00]).unwrap();
        assert_eq!(header.version, Version::Mpeg1);
        assert_eq!(header.layer, Layer::Layer1);
        assert_eq!(header.bitrate_kbps, 448);
        assert_eq!(header.sample_rate, 44100);
        assert_eq!(header.frame_len, (12 * 448_000 / 44100) * 4);
        assert_eq!(header.samples_per_frame, 384);
        assert_eq!(header.synthesis_slots(), 12);
        assert_eq!(header.side_info_len, 0);
        assert_eq!(header.main_data_len(), header.frame_len - 4);
    }

    #[test]
    fn layer_one_padding_is_four_bytes() {
        // 0xFFFFE200: the same header with the padding bit set.
        let plain = FrameHeader::parse(&[0xff, 0xff, 0xe0, 0x00]).unwrap();
        let padded = FrameHeader::parse(&[0xff, 0xff, 0xe2, 0x00]).unwrap();
        assert!(padded.padding);
        assert_eq!(padded.frame_len, plain.frame_len + 4);
    }

    #[test]
    fn layer_one_mpeg2_uses_its_own_bitrate_table() {
        // 0xFFF7: MPEG-2 Layer I, bitrate index 5 (80 kbps), 22.05 kHz, mono.
        let header = FrameHeader::parse(&[0xff, 0xf7, 0x50, 0xc0]).unwrap();
        assert_eq!(header.version, Version::Mpeg2);
        assert_eq!(header.layer, Layer::Layer1);
        assert_eq!(header.bitrate_kbps, 80);
        assert_eq!(header.sample_rate, 22050);
        assert_eq!(header.frame_len, (12 * 80_000 / 22050) * 4);
        assert_eq!(header.samples_per_frame, 384);
    }

    #[test]
    fn parses_a_layer_two_frame() {
        // 0xFFFD8004: MPEG-1 Layer II, 128 kbps, 44.1 kHz, no padding, stereo.
        let header = FrameHeader::parse(&[0xff, 0xfd, 0x80, 0x04]).unwrap();
        assert_eq!(header.version, Version::Mpeg1);
        assert_eq!(header.layer, Layer::Layer2);
        assert_eq!(header.bitrate_kbps, 128);
        assert_eq!(header.sample_rate, 44100);
        assert_eq!(header.frame_len, 417);
        assert_eq!(header.samples_per_frame, 1152);
        assert_eq!(header.synthesis_slots(), 36);
        assert_eq!(header.side_info_len, 0);
        assert_eq!(header.main_data_len(), 417 - 4);
        assert_eq!(header.mode, ChannelMode::Stereo);
    }

    #[test]
    fn layer_two_uses_its_own_bitrate_table() {
        // 0xFFFD5000: bitrate index 5 is 80 kbps in Layer II, not 64.
        let header = FrameHeader::parse(&[0xff, 0xfd, 0x50, 0x00]).unwrap();
        assert_eq!(header.bitrate_kbps, 80);
        // Index 9 is 160 kbps in Layer II (128 in Layer III).
        let header = FrameHeader::parse(&[0xff, 0xfd, 0x90, 0x00]).unwrap();
        assert_eq!(header.bitrate_kbps, 160);
    }

    #[test]
    fn layer_two_mpeg2_is_half_length() {
        // 0xFFF58004: MPEG-2 Layer II, 64 kbps, 22.05 kHz, stereo.
        let header = FrameHeader::parse(&[0xff, 0xf5, 0x80, 0x04]).unwrap();
        assert_eq!(header.version, Version::Mpeg2);
        assert_eq!(header.layer, Layer::Layer2);
        assert_eq!(header.bitrate_kbps, 64);
        assert_eq!(header.frame_len, 72 * 64_000 / 22050);
        assert_eq!(header.samples_per_frame, 576);
        assert_eq!(header.synthesis_slots(), 18);
    }

    #[test]
    fn layer_two_joint_stereo_extension_is_read() {
        // 0xFFFD8004 with mode 01 (joint stereo) and extension 10 (intensity).
        let header = FrameHeader::parse(&[0xff, 0xfd, 0x80, 0x54]).unwrap();
        assert_eq!(header.mode, ChannelMode::JointStereo);
        assert!(header.uses_intensity_stereo());
        assert!(!header.uses_ms_stereo());
    }

    #[test]
    fn layer_two_dual_channel_is_two_channels() {
        let header = FrameHeader::parse(&[0xff, 0xfd, 0x80, 0x84]).unwrap();
        assert_eq!(header.mode, ChannelMode::DualChannel);
        assert_eq!(header.channels, 2);
    }

    #[test]
    fn rejects_reserved_and_foreign_headers() {
        assert!(FrameHeader::parse(&[0xff, 0xfb, 0xf0, 0x64]).is_none()); // bad bitrate
        assert!(FrameHeader::parse(&[0xff, 0xfb, 0x9c, 0x64]).is_none()); // bad rate
        assert!(FrameHeader::parse(&[0xff, 0xf9, 0x90, 0x64]).is_none()); // reserved layer 00
        assert!(FrameHeader::parse(&[0xff, 0xfb, 0x00, 0x64]).is_none()); // free format
        assert!(FrameHeader::parse(&[0x00, 0x00, 0x00, 0x00]).is_none());
        assert!(FrameHeader::parse(&[0xff, 0xfb]).is_none()); // too short
    }
}
