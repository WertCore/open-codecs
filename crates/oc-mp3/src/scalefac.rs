//! Scalefactor decoding.
//!
//! MPEG-1 transmits two or four groups of scalefactors whose widths come from
//! `scalefac_compress`; granule 1 may reuse groups from granule 0 through
//! `scfsi`.  MPEG-2 packs the widths into nine bits with a mixed radix and
//! uses a different count table per block shape, including a separate one for
//! the intensity stereo channel.

use crate::bitreader::BitReader;
use crate::header::{FrameHeader, Version};
use crate::side_info::GranuleInfo;

/// Marker stored where MPEG-2 says a scalefactor is not a legal intensity
/// position (all ones in its field).
pub const ILLEGAL_POSITION: u8 = 0xff;

#[derive(Clone, Debug, Default)]
pub struct ScaleFactors {
    pub long: [u8; 22],
    pub short: [[u8; 3]; 13],
}

impl ScaleFactors {
    /// The scalefactor of a coefficient's band, for a long or mixed block.
    pub fn long_band(&self, band: usize) -> u8 {
        self.long[band.min(21)]
    }

    pub fn short_band(&self, band: usize, window: usize) -> u8 {
        self.short[band.min(12)][window.min(2)]
    }
}

/// `slen1` and `slen2` per `scalefac_compress`, ISO/IEC 11172-3 Table 3-B.4.
static SLEN1: [u8; 16] = [0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4];
static SLEN2: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3];

/// Scalefactor counts per group for MPEG-2, ISO/IEC 13818-3 Table 2.4.3.2.
/// Rows 0..=2 are the ordinary channel, 3..=5 the intensity channel; columns
/// are long, short and mixed blocks.
static LSF_COUNTS: [[[u8; 4]; 3]; 6] = [
    [[6, 5, 5, 5], [9, 9, 9, 9], [6, 9, 9, 9]],
    [[6, 5, 7, 3], [9, 9, 12, 6], [6, 9, 12, 6]],
    [[11, 10, 0, 0], [18, 18, 0, 0], [15, 18, 0, 0]],
    [[7, 7, 7, 0], [12, 12, 12, 0], [6, 15, 12, 0]],
    [[6, 6, 6, 3], [12, 9, 9, 6], [6, 12, 9, 6]],
    [[8, 8, 5, 0], [15, 12, 9, 0], [6, 18, 9, 0]],
];

/// Split `value` into four fields with the given radices, least significant
/// field last, the way MPEG-2 packs its scalefactor widths.
fn split_radix(mut value: u16, radices: [u16; 3]) -> [u8; 4] {
    let mut fields = [0u8; 4];
    for (index, radix) in radices.iter().enumerate().rev() {
        if *radix == 0 {
            fields[index + 1] = 0;
            continue;
        }
        fields[index + 1] = (value % *radix) as u8;
        value /= *radix;
    }
    fields[0] = value as u8;
    fields
}

/// Decode one granule's scalefactors.
///
/// `previous` is the same channel's granule 0 factors, used when `scfsi` says a
/// group is not retransmitted.  `intensity_channel` is true for the right
/// channel of an MPEG-2 joint stereo frame with intensity stereo enabled.
pub fn decode(
    reader: &mut BitReader,
    header: &FrameHeader,
    info: &GranuleInfo,
    scfsi: [bool; 4],
    previous: Option<&ScaleFactors>,
    intensity_channel: bool,
) -> Option<ScaleFactors> {
    let long_bands = info.long_bands(header);
    let short_start = info.short_start();
    let mut flat = [0u8; 40];
    let mut length = 0usize;

    if header.version == Version::Mpeg1 {
        let slen1 = SLEN1[(info.scalefac_compress & 0xf) as usize];
        let slen2 = SLEN2[(info.scalefac_compress & 0xf) as usize];
        if info.is_short() {
            let first = if info.mixed_block { 17 } else { 18 };
            for _ in 0..first {
                flat[length] = read_field(reader, slen1)?;
                length += 1;
            }
            for _ in 0..18 {
                flat[length] = read_field(reader, slen2)?;
                length += 1;
            }
        } else {
            for (group, count) in [6usize, 5, 5, 5].into_iter().enumerate() {
                let slen = if group < 2 { slen1 } else { slen2 };
                if scfsi[group] {
                    let source = previous?;
                    for index in 0..count {
                        let band = group_start(group) + index;
                        flat[length] = source.long[band];
                        length += 1;
                    }
                } else {
                    for _ in 0..count {
                        flat[length] = read_field(reader, slen)?;
                        length += 1;
                    }
                }
            }
        }
    } else {
        let (fields, counts) = mpeg2_layout(info, intensity_channel)?;
        for group in 0..4 {
            let slen = fields[group];
            for _ in 0..counts[group] {
                let mut value = read_field(reader, slen)?;
                if intensity_channel && slen > 0 && value == (1 << slen) - 1 {
                    value = ILLEGAL_POSITION;
                }
                flat[length] = value;
                length += 1;
            }
        }
    }

    let mut factors = ScaleFactors::default();
    let mut index = 0usize;
    for band in 0..long_bands {
        if index >= length {
            break;
        }
        factors.long[band] = flat[index];
        index += 1;
    }
    'bands: for band in short_start..13 {
        for window in 0..3 {
            if index >= length {
                break 'bands;
            }
            factors.short[band][window] = flat[index];
            index += 1;
        }
    }
    Some(factors)
}

/// Read a scalefactor field; a zero width field is zero, not an error.
fn read_field(reader: &mut BitReader, width: u8) -> Option<u8> {
    if width == 0 {
        Some(0)
    } else {
        reader.read(width as u32).map(|value| value as u8)
    }
}

fn group_start(group: usize) -> usize {
    match group {
        0 => 0,
        1 => 6,
        2 => 11,
        _ => 16,
    }
}

/// The four `slen` fields and the four group counts of an MPEG-2 granule.
fn mpeg2_layout(info: &GranuleInfo, intensity_channel: bool) -> Option<([u8; 4], [u8; 4])> {
    let shape = if info.is_short() {
        if info.mixed_block {
            2
        } else {
            1
        }
    } else {
        0
    };
    let compressed = info.scalefac_compress;
    let (fields, row) = if intensity_channel {
        let compressed = compressed >> 1;
        if compressed < 180 {
            (split_radix(compressed, [6, 6, 0]), 3)
        } else if compressed < 244 {
            (split_radix(compressed - 180, [4, 4, 0]), 4)
        } else {
            (split_radix(compressed - 244, [3, 0, 0]), 5)
        }
    } else if compressed < 400 {
        (split_radix(compressed, [5, 4, 4]), 0)
    } else if compressed < 500 {
        (split_radix(compressed - 400, [5, 4, 0]), 1)
    } else {
        (split_radix(compressed - 500, [3, 0, 0]), 2)
    };
    Some((fields, LSF_COUNTS[row][shape]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::side_info::BlockType;

    #[test]
    fn mixed_radix_matches_the_packed_widths() {
        // 0..399 use radices 5,4,4; 5*4*4 = 80 combinations per high field.
        assert_eq!(split_radix(0, [5, 4, 4]), [0, 0, 0, 0]);
        assert_eq!(split_radix(79, [5, 4, 4]), [0, 4, 3, 3]);
        assert_eq!(split_radix(80, [5, 4, 4]), [1, 0, 0, 0]);
        assert_eq!(split_radix(399, [5, 4, 4]), [4, 4, 3, 3]);
    }

    fn granule(block: BlockType, mixed: bool, compress: u16) -> GranuleInfo {
        GranuleInfo {
            block_type: block,
            mixed_block: mixed,
            scalefac_compress: compress,
            ..Default::default()
        }
    }

    #[test]
    fn mpeg1_long_groups_cover_21_bands() {
        let header = FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x64]).unwrap();
        // slen1 = 3, slen2 = 1 for compress 4, so the block is 6*3 + 5*3 +
        // 5*1 + 5*1 = 43 bits.
        let mut data = vec![0u8; 16];
        data[0] = 0b101_01010;
        let mut reader = BitReader::new(&data);
        let info = granule(BlockType::Long, false, 4);
        let factors = decode(&mut reader, &header, &info, [false; 4], None, false).unwrap();
        assert_eq!(reader.bit_pos(), 33);
        // 0xAA read in three bit fields: 101, 010, 10|0.
        assert_eq!(factors.long[0], 0b101);
        assert_eq!(factors.long[1], 0b010);
        assert_eq!(factors.long[2], 0b100);
        assert_eq!(factors.long[21], 0);
    }

    #[test]
    fn scfsi_copies_the_previous_granule() {
        let header = FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x64]).unwrap();
        let info = granule(BlockType::Long, false, 4);
        let mut previous = ScaleFactors::default();
        for band in 0..22 {
            previous.long[band] = band as u8;
        }
        let mut data = vec![0xffu8; 16];
        let mut reader = BitReader::new(&data);
        // Every group copied: nothing is read at all.
        let factors = decode(&mut reader, &header, &info, [true; 4], Some(&previous), false).unwrap();
        assert_eq!(reader.bit_pos(), 0);
        assert_eq!(factors.long[..21], previous.long[..21]);
        // And one group missing means only that group is read.
        data.fill(0);
        let mut reader = BitReader::new(&data);
        let factors = decode(
            &mut reader,
            &header,
            &info,
            [false, true, true, true],
            Some(&previous),
            false,
        )
        .unwrap();
        assert_eq!(reader.bit_pos(), 18);
        // Group 0 was retransmitted as zero; groups 1..3 came from granule 0.
        assert_eq!(factors.long[5], 0);
        assert_eq!(factors.long[6], 6);
        assert_eq!(factors.long[20], 20);
    }

    #[test]
    fn mpeg2_intensity_fields_use_their_own_radix() {
        // Left channel, compress 0: 5,4,4 radix and the long counts.
        let (fields, counts) = mpeg2_layout(&granule(BlockType::Long, false, 0), false).unwrap();
        assert_eq!(fields, [0, 0, 0, 0]);
        assert_eq!(counts, [6, 5, 5, 5]);
        // Right channel of an intensity frame, compress 0: radix 6,6.
        let (fields, counts) = mpeg2_layout(&granule(BlockType::Long, false, 0), true).unwrap();
        assert_eq!(fields, [0, 0, 0, 0]);
        assert_eq!(counts, [7, 7, 7, 0]);
    }
}
