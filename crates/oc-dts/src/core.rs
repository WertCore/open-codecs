//! The core substream (clause 5) up to its subband samples, and the search
//! for the extensions that may follow the core audio.

use oc_bitstream::BitReader;

use crate::crc::crc16;
use crate::header::CoreHeader;
use crate::subband::{
    self, read_audio, read_coding, read_high_frequency, read_side, Channel, Coding, Gain, Subframe,
    Switches,
};
use crate::{tables, Downmix, DownmixKind, Error};

pub const SYNC_XCH: u32 = 0x5a5a_5a5a;
pub const SYNC_XXCH: u32 = 0x4700_4a03;
pub const SYNC_X96: u32 = 0x1d95_f262;
const SYNC_AUX: u32 = 0x9a11_05a0;

/// LFE samples a 512-tap filter needs from earlier frames, at most.
pub const LFE_HISTORY: usize = 8;

/// A decimated LFE sample in both number systems. Clause 5.6 prints the step
/// size as 0.035; the integer one takes the entry of D.2.1 that stands for it,
/// and the one behind lossless residuals has a rounding of its own.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LfeSample {
    pub whole: i32,
    pub real: f32,
    pub lossless: i32,
}

/// Decoding state and samples of the core channels.
#[derive(Default)]
pub struct Core {
    pub channels: Vec<Channel>,
    /// Decimated LFE samples, `LFE_HISTORY` old ones first.
    pub lfe: Vec<LfeSample>,
}

/// What the extensions and the synthesis need to know about a core frame.
#[derive(Clone, Debug)]
pub struct CoreFrame {
    pub header: CoreHeader,
    pub coding: Vec<Coding>,
    /// Subsubframes in each subframe.
    pub parts: Vec<usize>,
    /// Dynamic range code of each subframe, when present.
    pub range_codes: Vec<u8>,
    pub downmix: Option<Downmix>,
    pub xch: Option<usize>,
    pub xxch: Option<usize>,
    pub x96: Option<usize>,
}

impl CoreFrame {
    pub fn switches(&self) -> Switches {
        Switches {
            crc_present: self.header.crc_present,
            lossless_steps: self.header.rate == 0x1f,
            sync_every_part: self.header.sync_every_subsubframe,
        }
    }

    pub fn subframes(&self) -> impl Iterator<Item = Subframe> + '_ {
        let mut start = 0;
        self.parts.iter().enumerate().map(move |(index, &parts)| {
            let subframe = Subframe {
                index,
                start,
                parts,
            };
            start += parts * 8;
            subframe
        })
    }
}

/// Channels by `AMODE`, the LFE channel not counted (Table 5-4).
pub const CHANNELS: [usize; 16] = [1, 2, 2, 2, 2, 3, 3, 4, 4, 5, 6, 6, 6, 7, 8, 8];

impl Core {
    /// Decodes the frame at the start of `data` into subband samples.
    /// `data` may be shorter than the frame says when the caller has cut it.
    pub fn decode(&mut self, data: &[u8]) -> Result<CoreFrame, Error> {
        let mut r = BitReader::new(data);
        let header = CoreHeader::read(&mut r)?;
        let data = &data[..data.len().min(header.frame_size)];
        let mut r = {
            let mut cut = BitReader::new(data);
            cut.set_bit_pos(r.bit_pos());
            cut
        };
        let subframe_count = r.u(4)? as usize + 1;
        let count = r.u(3)? as usize + 1;
        match CHANNELS.get(header.arrangement as usize) {
            None => return Err(Error::Unsupported("user defined channel arrangement")),
            Some(&n) if n > 5 => {
                return Err(Error::Unsupported("core arrangement above five channels"))
            }
            Some(&n) if n != count => return Err(Error::Malformed("primary channel count")),
            Some(_) => {}
        }
        let coding = read_coding(&mut r, count, 0)?;
        if header.crc_present {
            r.skip(16)?;
        }

        self.channels.resize_with(count, Channel::default);
        for channel in &mut self.channels {
            channel.start_frame(header.blocks, header.predictor_history);
        }
        let old = self.lfe.len().saturating_sub(LFE_HISTORY);
        self.lfe.drain(..old);
        self.lfe.resize(LFE_HISTORY, LfeSample::default());

        let mut frame = CoreFrame {
            header,
            coding,
            parts: Vec::with_capacity(subframe_count),
            range_codes: Vec::new(),
            downmix: None,
            xch: None,
            xxch: None,
            x96: None,
        };
        let switches = frame.switches();
        let mut start = 0;
        for index in 0..subframe_count {
            let parts = r.u(2)? as usize + 1;
            if r.u(3)? != 0 {
                return Err(Error::Unsupported("partial subsubframe"));
            }
            if start + parts * 8 > header.blocks {
                return Err(Error::Malformed("subframes exceed the frame"));
            }
            let subframe = Subframe {
                index,
                start,
                parts,
            };
            let channels = &mut self.channels;
            let sides = read_side(&mut r, &frame.coding, channels, &[], subframe)?;
            if header.dynamic_range {
                frame.range_codes.push(r.u(8)? as u8);
            }
            if header.crc_present {
                r.skip(16)?;
            }
            read_high_frequency(&mut r, &frame.coding, &sides, channels, subframe)?;
            if header.lfe_factor > 0 {
                let count = if header.lfe_factor == 64 { 4 } else { 2 };
                read_lfe(&mut r, count * parts, &mut self.lfe)?;
            }
            read_audio(
                &mut r,
                switches,
                &frame.coding,
                &sides,
                channels,
                &[],
                subframe,
            )?;
            frame.parts.push(parts);
            start += parts * 8;
        }
        if start != header.blocks {
            return Err(Error::Malformed("subframes do not fill the frame"));
        }
        for channel in &mut self.channels {
            channel.end_frame();
        }
        if header.time_stamp {
            r.skip(32)?;
        }
        find_extensions(data, r.bit_pos().div_ceil(8), &mut frame);
        Ok(frame)
    }
}

fn read_lfe(r: &mut BitReader, count: usize, lfe: &mut Vec<LfeSample>) -> Result<(), Error> {
    let start = lfe.len();
    for _ in 0..count {
        lfe.push(LfeSample {
            whole: r.u(8)? as u8 as i8 as i32,
            ..LfeSample::default()
        });
    }
    let scale = subband::scale_factor(r.u(8)? as usize, true)?;
    let gain = Gain::new(tables::STEP_LOSSY[11], scale);
    for sample in &mut lfe[start..] {
        // 0.035 in Q27, cut off; the product keeps four bits until the end.
        let fine = (4_697_620 * scale as i64 + (1 << 22)) >> 23;
        sample.lossless = subband::clip24((sample.whole as i64 * fine) >> 4);
        sample.real = (sample.whole as f64 * scale as f64 * 0.035) as f32;
        sample.whole = gain.apply(sample.whole);
    }
    Ok(())
}

/// Looks for the auxiliary data and the extensions, all aligned to 32 bits.
/// Their sizes or checksums tell a real sync word from an alias.
fn find_extensions(data: &[u8], end_of_audio: usize, frame: &mut CoreFrame) {
    let start = (end_of_audio + 3) & !3;
    for at in (start..data.len().saturating_sub(5)).step_by(4) {
        let word = u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
        let size = u16::from_be_bytes([data[at + 4], data[at + 5]]) as usize;
        let left = data.len() - at;
        match word {
            SYNC_AUX if frame.downmix.is_none() => frame.downmix = read_aux(&data[at..], frame),
            _ if frame.header.extension.is_none() => {}
            // The size counts to the end of the frame, less one in most
            // streams (clause 6.4.2).
            SYNC_XCH if frame.xch.is_none() && (size >> 6 == left || (size >> 6) + 1 == left) => {
                frame.xch = Some(at)
            }
            SYNC_X96 if frame.x96.is_none() && (size >> 4) + 1 == left => frame.x96 = Some(at),
            SYNC_XXCH if frame.xxch.is_none() => {
                let header = (size >> 10) + 1;
                if header > 4 && header <= left && crc16(&data[at + 4..at + header]) == 0 {
                    frame.xxch = Some(at);
                }
            }
            _ => {}
        }
    }
}

/// Auxiliary data (Table 5-31): the dynamic downmix coefficients.
fn read_aux(data: &[u8], frame: &CoreFrame) -> Option<Downmix> {
    let mut r = BitReader::new(data);
    r.skip(32).ok()?;
    if r.flag().ok()? {
        r.u((r.bit_pos() as u32).wrapping_neg() & 3).ok()?;
        r.skip(44).ok()?;
    }
    if !r.flag().ok()? {
        return None;
    }
    let kind = DownmixKind::from_code(r.u(3).ok()?)?;
    let inputs = frame.coding.len() + (frame.header.lfe_factor > 0) as usize;
    let coefficients = (0..kind.outputs() * inputs)
        .map(|_| crate::downmix_coefficient(r.u(9).ok()?))
        .collect::<Option<Vec<i32>>>()?;
    r.byte_align().ok()?;
    r.skip(16).ok()?;
    let end = r.bit_pos() / 8;
    (crc16(&data[4..end]) == 0).then_some(Downmix { kind, coefficients })
}
