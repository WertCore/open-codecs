//! MPEG audio Layer I and Layer II decoding (ISO/IEC 11172-3, 13818-3).
//!
//! Layers I and II carry no side information and no bit reservoir: the
//! allocation, scalefactors and samples of a frame follow the header
//! directly.  Both feed the same 32 subband polyphase synthesis filterbank
//! as Layer III, with 12 time slots per frame for Layer I and 36 (MPEG-1) or
//! 18 (MPEG-2/2.5) for Layer II.

use crate::bitreader::BitReader;
use crate::header::{FrameHeader, Layer, Version};
use crate::synthesis::Synthesis;

const MAX_SB: usize = 32;

/// Scalefactor table: `2 * 2^(-i/3)` for index 0..=62 (ISO/IEC 11172-3
/// Table 3-B.1).  Index 63 is not used.
fn scalefactor(index: u32) -> f64 {
    2.0 * 2.0f64.powf(-(index as f64) / 3.0)
}

/// Layer I sample allocation: 4 bits per subband, 0 means "no samples".
/// The number of bits per sample is `allocation + 1`; allocation 15 is
/// reserved.
fn layer1_sample_bits(allocation: u32) -> Option<u32> {
    match allocation {
        0 => Some(0),
        1..=14 => Some(allocation + 1),
        _ => None,
    }
}

/// One row of a Layer II allocation table: the number of levels for each
/// allocation field value, and the width of the field in bits.
struct AllocRow {
    levels: &'static [u32],
    width: u32,
}

/// Layer II bit allocation (ISO/IEC 11172-3 Table 3-B.2a..d, ISO/IEC 13818-3
/// Table B.1).  Each subband's allocation field indexes the row; the value is
/// the number of quantisation levels (0 = not coded).
fn layer2_alloc_row(table: u8, sb: usize) -> Option<AllocRow> {
    match table {
        b'a' => match sb {
            0..=2 => Some(AllocRow {
                levels: &[0, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767, 65535],
                width: 4,
            }),
            3..=10 => Some(AllocRow {
                levels: &[0, 3, 5, 7, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383],
                width: 4,
            }),
            11..=22 => Some(AllocRow {
                levels: &[0, 3, 5, 7, 9, 15, 31, 63],
                width: 3,
            }),
            23..=26 => Some(AllocRow {
                levels: &[0, 3, 5, 65535],
                width: 2,
            }),
            _ => None,
        },
        b'b' => match sb {
            0..=2 => Some(AllocRow {
                levels: &[0, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767, 65535],
                width: 4,
            }),
            3..=10 => Some(AllocRow {
                levels: &[0, 3, 5, 7, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383],
                width: 4,
            }),
            11..=22 => Some(AllocRow {
                levels: &[0, 3, 5, 7, 9, 15, 31, 63],
                width: 3,
            }),
            23..=29 => Some(AllocRow {
                levels: &[0, 3, 5, 65535],
                width: 2,
            }),
            _ => None,
        },
        b'c' => match sb {
            0..=1 => Some(AllocRow {
                levels: &[0, 3, 5, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767],
                width: 4,
            }),
            2..=7 => Some(AllocRow {
                levels: &[0, 3, 5, 9, 15, 31, 63, 127],
                width: 3,
            }),
            _ => None,
        },
        b'd' => match sb {
            0..=1 => Some(AllocRow {
                levels: &[0, 3, 5, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767],
                width: 4,
            }),
            2..=11 => Some(AllocRow {
                levels: &[0, 3, 5, 9, 15, 31, 63, 127],
                width: 3,
            }),
            _ => None,
        },
        b'm' => match sb {
            0..=3 => Some(AllocRow {
                levels: &[0, 3, 5, 7, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383],
                width: 4,
            }),
            4..=10 => Some(AllocRow {
                levels: &[0, 3, 5, 9, 15, 31, 63, 127],
                width: 3,
            }),
            11..=29 => Some(AllocRow {
                levels: &[0, 3, 5, 9],
                width: 2,
            }),
            _ => None,
        },
        _ => None,
    }
}

/// Which allocation table a Layer II frame uses (ISO/IEC 11172-3 2.4.2.7).
fn layer2_table(header: &FrameHeader) -> u8 {
    if header.version != Version::Mpeg1 {
        return b'm';
    }
    let per_channel = header.bitrate_kbps / header.channels as u32;
    let rate = header.sample_rate;
    if (rate == 48000 && per_channel >= 56) || (56..=80).contains(&per_channel) {
        b'a'
    } else if rate != 48000 && per_channel >= 96 {
        b'b'
    } else if rate != 32000 && per_channel <= 48 {
        b'c'
    } else {
        b'd'
    }
}

/// Number of subbands a Layer II table codes.
fn layer2_sblimit(table: u8) -> usize {
    match table {
        b'a' => 27,
        b'b' => 30,
        b'c' => 8,
        b'd' => 12,
        _ => 30,
    }
}

/// Bits per sample code for a level count: the smallest width that holds
/// `levels` values.
fn bits_for_levels(levels: u32) -> u32 {
    let mut bits = 0u32;
    while (1u32 << bits) < levels {
        bits += 1;
    }
    bits
}

/// Decode one Layer I or Layer II frame into interleaved PCM samples.
pub fn decode_frame(
    header: &FrameHeader,
    frame: &[u8],
    synthesis: &mut [Synthesis; 2],
) -> Result<Vec<f32>, &'static str> {
    let crc = if header.crc { 2 } else { 0 };
    let start = 4 + crc;
    if frame.len() < start {
        return Err("frame shorter than its header");
    }
    let body = &frame[start..header.frame_len.min(frame.len())];
    match header.layer {
        Layer::Layer1 => decode_layer1(header, body, synthesis),
        Layer::Layer2 => decode_layer2(header, body, synthesis),
        Layer::Layer3 => Err("not a Layer I or Layer II frame"),
    }
}

fn decode_layer1(
    header: &FrameHeader,
    body: &[u8],
    synthesis: &mut [Synthesis; 2],
) -> Result<Vec<f32>, &'static str> {
    let channels = header.channels;
    let joint = header.mode == crate::header::ChannelMode::JointStereo;
    // ISO/IEC 11172-3 2.4.2.3: for joint stereo, subbands below ound are
    // coded per channel; subbands from ound up carry one allocation, two
    // scalefactors and one sample stream (intensity stereo).
    let bound = if joint {
        4 + 4 * (header.mode_extension & 3) as usize
    } else {
        MAX_SB
    };
    let mut reader = BitReader::new(body);
    let mut allocation = [[0u32; MAX_SB]; 2];
    if joint {
        for sb in 0..bound {
            for ch in 0..2 {
                allocation[ch][sb] = reader.read(4).ok_or("allocation is truncated")?;
                if layer1_sample_bits(allocation[ch][sb]).is_none() {
                    return Err("Layer I allocation 15 is reserved");
                }
            }
        }
        for sb in bound..MAX_SB {
            let a = reader.read(4).ok_or("allocation is truncated")?;
            if layer1_sample_bits(a).is_none() {
                return Err("Layer I allocation 15 is reserved");
            }
            allocation[0][sb] = a;
            allocation[1][sb] = a;
        }
    } else {
        // ISO/IEC 11172-3 2.4.2.3: for stereo and dual channel the allocation
        // and scalefactor loops run subband-outer, channel-inner.
        for sb in 0..MAX_SB {
            for ch in 0..channels {
                allocation[ch][sb] = reader.read(4).ok_or("allocation is truncated")?;
                if layer1_sample_bits(allocation[ch][sb]).is_none() {
                    return Err("Layer I allocation 15 is reserved");
                }
            }
        }
    }
    let mut factors = [[0.0f64; MAX_SB]; 2];
    for sb in 0..MAX_SB {
        for ch in 0..channels {
            if allocation[ch][sb] != 0 {
                let index = reader.read(6).ok_or("scalefactor is truncated")?;
                factors[ch][sb] = scalefactor(index);
            }
        }
    }
    let mut subband = [[0.0f64; 32 * 12]; 2];
    for slot in 0..12 {
        for sb in 0..MAX_SB {
            if joint && sb >= bound {
                let bits = layer1_sample_bits(allocation[0][sb]).unwrap_or(0);
                if bits == 0 {
                    continue;
                }
                let raw = reader.read(bits).ok_or("Layer I samples are truncated")?;
                let raw = raw ^ (1 << (bits - 1));
                let signed = if raw & (1 << (bits - 1)) != 0 {
                    raw as i32 - (1 << bits)
                } else {
                    raw as i32
                };
                let value = signed as f64 * 2.0f64.powi(1 - bits as i32);
                subband[0][sb * 12 + slot] = value * factors[0][sb];
                subband[1][sb * 12 + slot] = value * factors[1][sb];
            } else {
                for ch in 0..channels {
                    let bits = layer1_sample_bits(allocation[ch][sb]).unwrap_or(0);
                    if bits == 0 {
                        continue;
                    }
                    let raw = reader.read(bits).ok_or("Layer I samples are truncated")?;
                    let raw = raw ^ (1 << (bits - 1));
                    let signed = if raw & (1 << (bits - 1)) != 0 {
                        raw as i32 - (1 << bits)
                    } else {
                        raw as i32
                    };
                    let value = signed as f64 * 2.0f64.powi(1 - bits as i32) * factors[ch][sb];
                    subband[ch][sb * 12 + slot] = value;
                }
            }
        }
    }


    let mut samples = Vec::with_capacity(384 * channels);
    let mut pcm = [[0.0f64; 384]; 2];
    for ch in 0..channels {
        synthesis[ch].process_slots(&subband[ch], 12, &mut pcm[ch]);
    }
    for i in 0..384 {
        for ch in 0..channels {
            samples.push(pcm[ch][i] as f32);
        }
    }
    Ok(samples)
}

fn decode_layer2(
    header: &FrameHeader,
    body: &[u8],
    synthesis: &mut [Synthesis; 2],
) -> Result<Vec<f32>, &'static str> {
    let channels = header.channels;
    let joint = header.mode == crate::header::ChannelMode::JointStereo;
    // ISO/IEC 11172-3 2.4.1.6: for joint stereo, subbands below ound are
    // coded per channel; subbands from ound up carry one allocation, scfsi
    // and scalefactors for both channels, and one sample stream (intensity
    // stereo).
    let bound = if joint {
        4 + 4 * (header.mode_extension & 3) as usize
    } else {
        MAX_SB
    };
    let slots = header.synthesis_slots();
    let table = layer2_table(header);
    let sblimit = layer2_sblimit(table);
    let mut reader = BitReader::new(body);

    // 1. Bit allocation: per subband, per channel below bound; one value per
    //    subband from bound up.
    let mut levels = [[0u32; MAX_SB]; 2];
    for sb in 0..sblimit {
        let row = layer2_alloc_row(table, sb).ok_or("Layer II allocation table is invalid")?;
        if joint && sb >= bound {
            let value = reader.read(row.width).ok_or("allocation is truncated")? as usize;
            if value >= row.levels.len() {
                return Err("Layer II allocation is out of range");
            }
            levels[0][sb] = row.levels[value];
            levels[1][sb] = row.levels[value];
        } else {
            for ch in 0..channels {
                let value = reader.read(row.width).ok_or("allocation is truncated")? as usize;
                if value >= row.levels.len() {
                    return Err("Layer II allocation is out of range");
                }
                levels[ch][sb] = row.levels[value];
            }
        }
    }

    // 2. Scalefactor selection: 2 bits per allocated subband, per channel.
    let mut scfsi = [[0u32; MAX_SB]; 2];
    for sb in 0..sblimit {
        for ch in 0..channels {
            if levels[ch][sb] != 0 {
                scfsi[ch][sb] = reader.read(2).ok_or("scfsi is truncated")?;
            }
        }
    }

    // 3. Scalefactors: 6 bits each, three parts per subband, per channel.
    let mut factors = [[[0.0f64; 3]; MAX_SB]; 2];
    for sb in 0..sblimit {
        for ch in 0..channels {
            if levels[ch][sb] == 0 {
                continue;
            }
            let mut part = [0u32; 3];
            match scfsi[ch][sb] {
                0 => {
                    for p in part.iter_mut() {
                        *p = reader.read(6).ok_or("scalefactor is truncated")?;
                    }
                }
                1 => {
                    let first = reader.read(6).ok_or("scalefactor is truncated")?;
                    let second = reader.read(6).ok_or("scalefactor is truncated")?;
                    part = [first, first, second];
                }
                2 => {
                    let only = reader.read(6).ok_or("scalefactor is truncated")?;
                    part = [only, only, only];
                }
                _ => {
                    let first = reader.read(6).ok_or("scalefactor is truncated")?;
                    let second = reader.read(6).ok_or("scalefactor is truncated")?;
                    part = [first, second, second];
                }
            }
            for p in 0..3 {
                factors[ch][sb][p] = scalefactor(part[p]);
            }
        }
    }

    // 4. Samples: 12 granules of 3 samples per subband, per channel.  In joint
    //    stereo, subbands from ound up carry one sample stream that feeds
    //    both channels through their own scalefactors (intensity stereo).
    let mut subband = [[0.0f64; 32 * 36]; 2];
    for gr in 0..12 {
        let part = gr / 4;
        for sb in 0..sblimit {
            let shared = joint && sb >= bound;
            let last_ch = if shared { 0 } else { channels - 1 };
            for ch in 0..=last_ch {
                let nlevels = levels[ch][sb];
                if nlevels == 0 {
                    continue;
                }
                let factor = factors[ch][sb][part];
                let (c, d) = layer2_requant(nlevels);
                let bits = bits_for_levels(nlevels);
                let mut values = [0i32; 3];
                if nlevels == 3 || nlevels == 5 || nlevels == 9 {
                    // Grouped code: one samplecode for three samples.
                    let group_bits = match nlevels {
                        3 => 5,
                        5 => 7,
                        _ => 10,
                    };
                    let mut code =
                        reader.read(group_bits).ok_or("Layer II samples are truncated")?;
                    for v in values.iter_mut() {
                        *v = decode_code(code % nlevels, bits);
                        code /= nlevels;
                    }
                } else {
                    for v in values.iter_mut() {
                        let raw = reader.read(bits).ok_or("Layer II samples are truncated")?;
                        *v = decode_code(raw, bits);
                    }
                }
                let scale = (1u32 << (bits - 1)) as f64;
                for (i, v) in values.iter().enumerate() {
                    let s_fraction = *v as f64 / scale;
                    let s_double_prime = c * (s_fraction + d);
                    let value = factor * s_double_prime;
                    subband[ch][sb * slots + gr * 3 + i] = value;
                    if shared {
                        // The second channel gets the same samples scaled by
                        // its own scalefactor.
                        let other = factors[1][sb][part];
                        subband[1][sb * slots + gr * 3 + i] = other * s_double_prime;
                    }
                }
            }
        }
    }

    let mut samples = Vec::with_capacity(slots * 32 * channels);
    let mut pcm = [[0.0f64; 1152]; 2];
    for ch in 0..channels {
        synthesis[ch].process_slots(&subband[ch], slots, &mut pcm[ch]);
    }
    for i in 0..slots * 32 {
        for ch in 0..channels {
            samples.push(pcm[ch][i] as f32);
        }
    }
    Ok(samples)
}

/// Decode one Layer II sample code: the first bit is inverted and the rest is
/// a two's complement fraction.
fn decode_code(raw: u32, bits: u32) -> i32 {
    let inverted = raw ^ (1 << (bits - 1));
    if inverted & (1 << (bits - 1)) != 0 {
        inverted as i32 - (1 << bits)
    } else {
        inverted as i32
    }
}

/// Layer II requantization constants C and D for a level count
/// (ISO/IEC 11172-3 Table 3-B.4).  C is 2^bits / nlevels; D is the offset
/// that centres the two's complement fraction on zero.
fn layer2_requant(levels: u32) -> (f64, f64) {
    let bits = bits_for_levels(levels);
    let c = (1u32 << bits) as f64 / levels as f64;
    let d = match levels {
        3 | 5 | 9 => 0.5,
        7 => 0.25,
        15 => 0.125,
        31 => 0.0625,
        63 => 0.03125,
        127 => 0.015625,
        255 => 0.0078125,
        511 => 0.00390625,
        1023 => 0.001953125,
        2047 => 0.0009765625,
        4095 => 0.00048828125,
        8191 => 0.000244140625,
        16383 => 0.0001220703125,
        32767 => 0.00006103515625,
        65535 => 0.000030517578125,
        _ => 0.0,
    };
    (c, d)
}