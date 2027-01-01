//! Core frame header (clause 5.4.2) and the four forms a core stream takes.

use std::borrow::Cow;

use oc_bitstream::BitReader;

use crate::Error;

pub const SYNC_CORE: u32 = 0x7ffe_8001;
/// The core sync word inside an extension substream (clause 7.4.1).
pub const SYNC_CORE_IN_SUBSTREAM: u32 = 0x02b0_9261;
pub const SYNC_SUBSTREAM: u32 = 0x6458_2025;

/// How the 16-bit words of a core stream are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WordForm {
    Big16,
    Little16,
    /// 14 payload bits per word, for CD and S/PDIF players.
    Big14,
    Little14,
}

impl WordForm {
    /// The form whose core sync word starts `data`. The 14-bit forms also
    /// check the ones that follow the sync word in a normal frame.
    pub fn detect(data: &[u8]) -> Option<WordForm> {
        let bytes: [u8; 6] = data.get(..6)?.try_into().ok()?;
        match bytes {
            [0x7f, 0xfe, 0x80, 0x01, ..] => Some(WordForm::Big16),
            [0xfe, 0x7f, 0x01, 0x80, ..] => Some(WordForm::Little16),
            [0x1f, 0xff, 0xe8, 0x00, 0x07, x] if x >= 0xe0 => Some(WordForm::Big14),
            [0xff, 0x1f, 0x00, 0xe8, x, 0x07] if x >= 0xe0 => Some(WordForm::Little14),
            _ => None,
        }
    }

    /// Bytes the stored form needs for `bytes` bytes of payload.
    pub fn stored_len(self, bytes: usize) -> usize {
        match self {
            WordForm::Big16 | WordForm::Little16 => bytes,
            WordForm::Big14 | WordForm::Little14 => (bytes * 8).div_ceil(14) * 2,
        }
    }

    /// The payload as big-endian bytes.
    pub fn unpack(self, data: &[u8]) -> Cow<'_, [u8]> {
        let words = data.chunks_exact(2);
        match self {
            WordForm::Big16 => Cow::Borrowed(data),
            WordForm::Little16 => Cow::Owned(words.flat_map(|w| [w[1], w[0]]).collect()),
            WordForm::Big14 => Cow::Owned(pack14(words.map(|w| [w[0], w[1]]))),
            WordForm::Little14 => Cow::Owned(pack14(words.map(|w| [w[1], w[0]]))),
        }
    }
}

fn pack14(words: impl Iterator<Item = [u8; 2]>) -> Vec<u8> {
    let mut out = Vec::new();
    let (mut acc, mut bits) = (0u32, 0);
    for word in words {
        acc = (acc << 14) | (u16::from_be_bytes(word) & 0x3fff) as u32;
        bits += 14;
        while bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    out
}

/// Core bit stream header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoreHeader {
    /// False for a termination frame.
    pub normal: bool,
    /// Samples that a termination frame lacks at its end.
    pub padding: usize,
    pub crc_present: bool,
    /// Blocks of 32 samples per channel.
    pub blocks: usize,
    /// Bytes of the frame, extensions in the core substream included.
    pub frame_size: usize,
    /// Channel arrangement (`AMODE`).
    pub arrangement: u8,
    pub sample_rate: u32,
    /// Transmission rate code (`RATE`).
    pub rate: u8,
    pub dynamic_range: bool,
    pub time_stamp: bool,
    pub auxiliary: bool,
    /// `EXT_AUDIO_ID` when extended audio is present.
    pub extension: Option<u8>,
    /// `DSYNC` follows every subsubframe instead of every subframe.
    pub sync_every_subsubframe: bool,
    /// Interpolation factor of the LFE channel, 0 without one.
    pub lfe_factor: usize,
    pub predictor_history: bool,
    pub perfect_reconstruction: bool,
    /// Resolution of the source, in bits.
    pub source_bits: u32,
    /// The surround channels were mastered in DTS ES (matrixed) format.
    pub extended_surround: bool,
    pub front_sum_difference: bool,
    pub surround_sum_difference: bool,
    /// Dialogue normalisation gain in dB, 0 to -31.
    pub dialog_gain: i32,
}

const SAMPLE_RATES: [u32; 16] = [
    0, 8000, 16000, 32000, 0, 0, 11025, 22050, 44100, 0, 0, 12000, 24000, 48000, 0, 0,
];

const BIT_RATES: [u32; 25] = [
    32, 56, 64, 96, 112, 128, 192, 224, 256, 320, 384, 448, 512, 576, 640, 768, 960, 1024, 1152,
    1280, 1344, 1408, 1411, 1472, 1536,
];

impl CoreHeader {
    /// Reads the header that starts at the sync word.
    pub fn read(r: &mut BitReader) -> Result<CoreHeader, Error> {
        let sync = r.u(32)?;
        if sync != SYNC_CORE && sync != SYNC_CORE_IN_SUBSTREAM {
            return Err(Error::Malformed("no core sync word"));
        }
        let normal = r.flag()?;
        let deficit = r.u(5)?;
        let crc_present = r.flag()?;
        let blocks = r.u(7)? as usize + 1;
        let frame_size = r.u(14)? as usize + 1;
        let arrangement = r.u(6)? as u8;
        let sample_rate = SAMPLE_RATES[r.u(4)? as usize];
        let rate = r.u(5)? as u8;
        r.skip(1)?;
        let dynamic_range = r.flag()?;
        let time_stamp = r.flag()?;
        let auxiliary = r.flag()?;
        r.skip(1)?; // HDCD
        let extension_id = r.u(3)? as u8;
        let extension = r.flag()?.then_some(extension_id);
        let sync_every_subsubframe = r.flag()?;
        let lfe = r.u(2)?;
        let predictor_history = r.flag()?;
        if crc_present {
            r.skip(16)?;
        }
        let perfect_reconstruction = r.flag()?;
        let version = r.u(4)?;
        r.skip(2)?; // copy history
        let resolution = r.u(3)?;
        let front_sum_difference = r.flag()?;
        let surround_sum_difference = r.flag()?;
        let dialog = r.u(4)? as i32;

        if blocks < 6 || (normal && deficit != 31) {
            return Err(Error::Malformed("core frame length"));
        }
        if frame_size < 96 {
            return Err(Error::Malformed("core frame size"));
        }
        if sample_rate == 0 {
            return Err(Error::Malformed("core sampling frequency"));
        }
        if version > 7 {
            return Err(Error::Unsupported("core encoder revision above 7"));
        }
        Ok(CoreHeader {
            normal,
            padding: if normal { 0 } else { deficit as usize + 1 },
            crc_present,
            blocks,
            frame_size,
            arrangement,
            sample_rate,
            rate,
            dynamic_range,
            time_stamp,
            auxiliary,
            extension,
            sync_every_subsubframe,
            lfe_factor: match lfe {
                0 => 0,
                1 => 128,
                2 => 64,
                _ => return Err(Error::Malformed("LFE flag")),
            },
            predictor_history,
            perfect_reconstruction,
            source_bits: [16, 16, 20, 20, 0, 24, 24, 0][resolution as usize],
            extended_surround: resolution & 1 != 0,
            front_sum_difference,
            surround_sum_difference,
            dialog_gain: match version {
                6 => -(16 + dialog),
                7 => -dialog,
                _ => 0,
            },
        })
    }

    /// The targeted bit rate in kbit/s, when the header names one.
    pub fn bit_rate(&self) -> Option<u32> {
        BIT_RATES.get(self.rate as usize).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_word_form_unpacks_to_the_same_bytes() {
        let payload: Vec<u8> = [0x7f, 0xfe, 0x80, 0x01, 0xfc, 0x3c]
            .into_iter()
            .chain((0..50).map(|k| (k * 37 + 11) as u8))
            .collect();
        let swap = |data: &[u8]| -> Vec<u8> { data.chunks(2).flat_map(|w| [w[1], w[0]]).collect() };
        let mut packed = Vec::new();
        let (mut acc, mut bits) = (0u32, 0);
        for &byte in payload.iter().chain(&[0]) {
            acc = (acc << 8) | byte as u32;
            bits += 8;
            if bits >= 14 {
                bits -= 14;
                // Fourteen-bit words are sign extended to sixteen.
                let word = ((acc >> bits) & 0x3fff) as u16;
                packed.extend((((word << 2) as i16) >> 2).to_be_bytes());
            }
        }
        for (form, data) in [
            (WordForm::Big16, payload.clone()),
            (WordForm::Little16, swap(&payload)),
            (WordForm::Big14, packed.clone()),
            (WordForm::Little14, swap(&packed)),
        ] {
            assert_eq!(WordForm::detect(&data), Some(form));
            assert_eq!(form.stored_len(payload.len()), data.len());
            assert_eq!(&form.unpack(&data)[..payload.len()], &payload[..]);
        }
        assert_eq!(WordForm::detect(&payload[1..]), None);
    }
}
