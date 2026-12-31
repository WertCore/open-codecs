//! The "magic cookie": the decoder configuration a container stores beside
//! the packets.

use crate::{Error, Result};

/// The most channels a stream can have.
pub const MAX_CHANNELS: usize = 8;

/// The longest packet this decoder takes, in samples per channel. Encoders
/// write 4096, and CoreAudio takes no more than that; the field has 32 bits,
/// which a damaged file could turn into gigabytes of buffers.
pub const MAX_FRAME_LENGTH: u32 = 1 << 16;

/// The size of `ALACSpecificConfig`.
const CONFIG_LEN: usize = 24;

/// What the cookie says about the stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    /// Samples per channel of every packet that does not give a count.
    pub frame_length: u32,
    /// 16, 20, 24 or 32.
    pub bit_depth: u32,
    /// `pb`: how fast the Rice parameter follows the residuals.
    pub history_mult: u32,
    /// `mb`: the residual history at the start of a channel.
    pub initial_history: u32,
    /// `kb`: the largest Rice parameter.
    pub max_rice: u32,
    pub channels: usize,
    /// Informative: the largest packet in bytes, or 0.
    pub max_packet_bytes: u32,
    /// Informative: bits per second, or 0.
    pub average_bit_rate: u32,
    pub sample_rate: u32,
    /// The CoreAudio tag of the channel layout, when the cookie has one.
    pub channel_layout_tag: Option<u32>,
}

fn be32(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes(bytes.try_into().ok()?))
}

impl Config {
    /// Reads a cookie in any of the forms files have: bare, as an `alac` box
    /// with version and flags, or that box after a `frma` atom and in a QuickTime
    /// `wave` atom. A channel layout may follow the configuration.
    pub fn parse(cookie: &[u8]) -> Result<Config> {
        let mut rest = cookie;
        loop {
            let size = be32(rest, 0).ok_or(Error::Malformed("the cookie is too short"))? as usize;
            match rest.get(4..8) {
                Some(b"wave") => rest = &rest[8..],
                Some(b"alac") => {
                    rest = rest
                        .get(12..)
                        .ok_or(Error::Malformed("the cookie is too short"))?;
                    break;
                }
                Some(b"frma") => {
                    if rest.get(8..12).map_or(false, |format| format != b"alac") {
                        return Err(Error::Unsupported("a cookie for another codec"));
                    }
                    rest = rest
                        .get(size.max(8)..)
                        .ok_or(Error::Malformed("the cookie is too short"))?;
                }
                _ => break,
            }
        }
        if rest.len() < CONFIG_LEN {
            return Err(Error::Malformed("the cookie is too short"));
        }
        let word = |at: usize| be32(rest, at).unwrap_or(0);
        let config = Config {
            frame_length: word(0),
            bit_depth: rest[5] as u32,
            history_mult: rest[6] as u32,
            initial_history: rest[7] as u32,
            max_rice: rest[8] as u32,
            channels: rest[9] as usize,
            max_packet_bytes: word(12),
            average_bit_rate: word(16),
            sample_rate: word(20),
            channel_layout_tag: match rest.get(CONFIG_LEN + 4..CONFIG_LEN + 8) {
                Some(b"chan") => be32(rest, CONFIG_LEN + 12),
                _ => None,
            },
        };
        if rest[4] != 0 {
            return Err(Error::Unsupported("a stream version other than 0"));
        }
        // Encoders write 14. Below 4 CoreAudio does something else, which is
        // not described anywhere.
        if config.max_rice < 4 {
            return Err(Error::Unsupported("a Rice limit below 4"));
        }
        if !matches!(config.bit_depth, 16 | 20 | 24 | 32) {
            return Err(Error::Unsupported(
                "a bit depth other than 16, 20, 24 or 32",
            ));
        }
        if !(1..=MAX_CHANNELS).contains(&config.channels) {
            return Err(Error::Unsupported("a channel count outside 1 to 8"));
        }
        if config.frame_length == 0 || config.frame_length > MAX_FRAME_LENGTH {
            return Err(Error::Unsupported("packets of no or over 65536 samples"));
        }
        Ok(config)
    }

    /// The `dwChannelMask` of a WAVE file that names the speakers of the
    /// decoded channels. ALAC has one layout for every number of channels.
    /// CoreAudio takes the surround channels of 6.1 and 7.1 for side speakers.
    pub fn channel_mask(&self) -> u32 {
        const FRONT: u32 = 0x3;
        const CENTER: u32 = 0x4;
        const LFE: u32 = 0x8;
        const BACK: u32 = 0x30;
        const FRONT_OF_CENTER: u32 = 0xc0;
        const BACK_CENTER: u32 = 0x100;
        const SIDE: u32 = 0x600;
        match self.channels {
            1 => CENTER,
            2 => FRONT,
            3 => FRONT | CENTER,
            4 => FRONT | CENTER | BACK_CENTER,
            5 => FRONT | CENTER | BACK,
            6 => FRONT | CENTER | LFE | BACK,
            7 => FRONT | CENTER | LFE | BACK_CENTER | SIDE,
            _ => FRONT | CENTER | LFE | FRONT_OF_CENTER | SIDE,
        }
    }

    /// Where each channel of a packet belongs in the order of
    /// [`channel_mask`](Self::channel_mask).
    pub(crate) fn places(&self) -> &'static [usize] {
        match self.channels {
            1 => &[0],
            2 => &[0, 1],
            // C L R
            3 => &[2, 0, 1],
            // C L R Cs
            4 => &[2, 0, 1, 3],
            // C L R Ls Rs
            5 => &[2, 0, 1, 3, 4],
            // C L R Ls Rs LFE
            6 => &[2, 0, 1, 4, 5, 3],
            // C L R Ls Rs Cs LFE
            7 => &[2, 0, 1, 5, 6, 4, 3],
            // C Lc Rc L R Ls Rs LFE
            _ => &[2, 4, 5, 0, 1, 6, 7, 3],
        }
    }
}
