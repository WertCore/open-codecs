//! The core substream (clause 5) up to its subband samples, and the search
//! for the extensions that may follow the core audio.

use oc_bitstream::BitReader;

use crate::crc::crc16;
use crate::header::CoreHeader;
use crate::subband::{
    self, read_audio, read_coding, read_high_frequency, read_side, Channel, Coding, Gain, Subframe,
    Switches, HISTORY,
};
use crate::{tables, Coefficients, DownmixKind, Error};

pub const SYNC_XCH: u32 = 0x5a5a_5a5a;
pub const SYNC_XXCH: u32 = 0x4700_4a03;
pub const SYNC_X96: u32 = 0x1d95_f262;
const SYNC_AUX: u32 = 0x9a11_05a0;
const SYNC_REV2_AUX: u32 = 0x7004_c070;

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
    /// Dynamic range codes, each with the number of blocks it is for.
    pub range_codes: Vec<(usize, u8)>,
    /// Dialogue normalisation gain in dB.
    pub dialogue_gain: i32,
    /// The frame ends with part of a subsubframe, which is silent.
    pub is_partial: bool,
    pub downmix: Option<Coefficients>,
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
            sync_at_end: true,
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
            dialogue_gain: header.dialog_gain,
            is_partial: false,
            downmix: None,
            xch: None,
            xxch: None,
            x96: None,
        };
        let switches = frame.switches();
        let mut start = 0;
        for index in 0..subframe_count {
            let parts = r.u(2)? as usize + 1;
            // A normal frame has no partial subsubframe, whatever it says.
            let partial = r.u(3)? as usize * !header.normal as usize;
            if start + parts * 8 + partial > header.blocks {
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
                frame.range_codes.push((parts * 8, r.u(8)? as u8));
            }
            if header.crc_present {
                r.skip(16)?;
            }
            read_high_frequency(&mut r, &frame.coding, &sides, channels, subframe)?;
            if header.lfe_factor > 0 {
                let count = if header.lfe_factor == 64 { 4 } else { 2 };
                read_lfe(&mut r, count * parts, &mut self.lfe)?;
            }
            // The standard says how many samples a partial subsubframe has, and
            // not how they are coded. At most 224 end a sequence.
            let switches = Switches {
                sync_at_end: partial == 0,
                ..switches
            };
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
            if partial > 0 {
                if index + 1 != subframe_count {
                    return Err(Error::Malformed("partial subsubframe before the end"));
                }
                if start + partial != header.blocks {
                    break;
                }
                // The rest of the frame is silent, as what it lacks is.
                frame.is_partial = true;
                frame.header.blocks = start;
                frame.header.padding += partial * 32;
                for channel in &mut self.channels {
                    channel.rows.truncate(HISTORY + start);
                }
                break;
            }
        }
        if start != frame.header.blocks {
            return Err(Error::Malformed("subframes do not fill the frame"));
        }
        for channel in &mut self.channels {
            channel.end_frame();
        }
        if header.time_stamp && !frame.is_partial {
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
            SYNC_REV2_AUX => read_rev2_aux(&data[at..], frame),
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
fn read_aux(data: &[u8], frame: &CoreFrame) -> Option<Coefficients> {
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
    (crc16(&data[4..end]) == 0).then_some(Coefficients { kind, coefficients })
}

/// The second auxiliary chunk (Table 5-33): dynamic range and dialogue level,
/// which take the place of those of the frame.
fn read_rev2_aux(data: &[u8], frame: &mut CoreFrame) {
    let size = (data[4] >> 1) as usize + 1;
    let chunk = match data.get(4..4 + size) {
        Some(chunk) if size > 4 && crc16(chunk) == 0 => chunk,
        _ => return,
    };
    let mut r = BitReader::new(&chunk[..size - 2]);
    // Nothing of the frame changes unless all of the chunk can be read.
    let mut read = || -> Result<(Option<Vec<u8>>, Option<i32>), Error> {
        r.skip(7)?;
        if r.flag()? {
            r.skip(8)?;
        }
        if !r.flag()? {
            return Ok((None, None));
        }
        let (has_range, has_level) = (r.flag()?, r.flag()?);
        let version = if has_range { r.u(4)? } else { 0 };
        r.byte_align()?;
        let mut codes = None;
        if has_range {
            let parts = frame.header.blocks / 8;
            let all = (0..parts).map(|_| Ok(r.u(8)? as u8));
            let all = all.collect::<Result<Vec<u8>, Error>>()?;
            // Other versions are to be ignored, and then nothing is compressed.
            codes = Some(if version == 1 { all } else { Vec::new() });
        }
        let level = if has_level {
            Some(r.u(5)? as i32)
        } else {
            None
        };
        Ok((codes, level))
    };
    if let Ok((codes, level)) = read() {
        if let Some(codes) = codes {
            frame.range_codes = codes.into_iter().map(|code| (8, code)).collect();
        }
        if let Some(level) = level {
            frame.dialogue_gain = -level;
        }
    }
}
