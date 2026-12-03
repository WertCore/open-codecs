//! Scalefactor band widths, ISO/IEC 11172-3 Tables 3-B.6 and 3-B.8.
//!
//! Nine rows cover the nine sample rates.  Long blocks have 22 bands of 18
//! coefficients; short blocks have 13 bands, each coded three times (once per
//! window), so the short layout is 39 consecutive groups.

use crate::header::{FrameHeader, Version};

/// Band widths in coefficients for long blocks, per sample rate row.
pub static LONG_WIDTHS: [[u8; 22]; 9] = [
    [4, 4, 4, 4, 4, 4, 6, 6, 8, 8, 10, 12, 16, 20, 24, 28, 34, 42, 50, 54, 76, 158],
    [4, 4, 4, 4, 4, 4, 6, 6, 6, 8, 10, 12, 16, 18, 22, 28, 34, 40, 46, 54, 54, 192],
    [4, 4, 4, 4, 4, 4, 6, 6, 8, 10, 12, 16, 20, 24, 30, 38, 46, 56, 68, 84, 102, 26],
    [6, 6, 6, 6, 6, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 38, 46, 52, 60, 68, 58, 54],
    [6, 6, 6, 6, 6, 6, 8, 10, 12, 14, 16, 18, 22, 26, 32, 38, 46, 54, 62, 70, 76, 36],
    [6, 6, 6, 6, 6, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 38, 46, 52, 60, 68, 58, 54],
    [6, 6, 6, 6, 6, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 38, 46, 52, 60, 68, 58, 54],
    [6, 6, 6, 6, 6, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 38, 46, 52, 60, 68, 58, 54],
    [12, 12, 12, 12, 12, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 76, 90, 2, 2, 2, 2, 2],
];

/// Band widths in coefficients for one window of a short block.
pub static SHORT_WIDTHS: [[u8; 13]; 9] = [
    [4, 4, 4, 4, 6, 8, 10, 12, 14, 18, 22, 30, 56],
    [4, 4, 4, 4, 6, 6, 10, 12, 14, 16, 20, 26, 66],
    [4, 4, 4, 4, 6, 8, 12, 16, 20, 26, 34, 42, 12],
    [4, 4, 4, 6, 6, 8, 10, 14, 18, 26, 32, 42, 18],
    [4, 4, 4, 6, 8, 10, 12, 14, 18, 24, 32, 44, 12],
    [4, 4, 4, 6, 8, 10, 12, 14, 18, 24, 30, 40, 18],
    [4, 4, 4, 6, 8, 10, 12, 14, 18, 24, 30, 40, 18],
    [4, 4, 4, 6, 8, 10, 12, 14, 18, 24, 30, 40, 18],
    [8, 8, 8, 12, 16, 20, 24, 28, 36, 2, 2, 2, 26],
];

/// The row of the band tables for a stream, from its sample rate.
pub fn row(header: &FrameHeader) -> usize {
    match (header.version, header.sample_rate) {
        (Version::Mpeg1, 44100) => 0,
        (Version::Mpeg1, 48000) => 1,
        (Version::Mpeg1, _) => 2,
        (Version::Mpeg2, 22050) => 3,
        (Version::Mpeg2, 24000) => 4,
        (Version::Mpeg2, _) => 5,
        (Version::Mpeg25, 11025) => 6,
        (Version::Mpeg25, 12000) => 7,
        (Version::Mpeg25, _) => 8,
    }
}

/// Start coefficient of every long band, with the final total appended.
pub fn long_offsets(row: usize) -> [u16; 23] {
    let mut offsets = [0u16; 23];
    let mut total = 0u16;
    for (index, width) in LONG_WIDTHS[row].iter().enumerate() {
        offsets[index] = total;
        total += *width as u16;
    }
    offsets[22] = total;
    offsets
}

/// Start coefficient of every short group (band, window), with 576 appended.
///
/// A short block codes band 0 of window 0, band 0 of window 1, band 0 of
/// window 2, then band 1 of window 0, and so on, so the group index is
/// `band * 3 + window`.
pub fn short_offsets(row: usize) -> [u16; 40] {
    let mut offsets = [0u16; 40];
    let mut total = 0u16;
    for (band, width) in SHORT_WIDTHS[row].iter().enumerate() {
        for window in 0..3 {
            offsets[band * 3 + window] = total;
            total += *width as u16;
        }
    }
    offsets[39] = total;
    offsets
}

/// Number of coefficients in the long part of a mixed block: the first 36
/// lines stay long, which is 8 bands at 44.1 kHz and 6 at 22.05 kHz.
pub fn mixed_long_bands(header: &FrameHeader) -> usize {
    if header.version == Version::Mpeg1 {
        8
    } else {
        6
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_covers_576_coefficients() {
        for row in 0..9 {
            assert_eq!(long_offsets(row)[22], 576, "long row {row}");
            assert_eq!(short_offsets(row)[39], 576, "short row {row}");
        }
    }

    #[test]
    fn offsets_are_monotonic() {
        for row in 0..9 {
            let long = long_offsets(row);
            assert!(long.windows(2).all(|pair| pair[0] <= pair[1]));
            let short = short_offsets(row);
            assert!(short.windows(2).all(|pair| pair[0] <= pair[1]));
        }
    }

    #[test]
    fn a_mixed_block_is_36_long_coefficients() {
        let mpeg1 = FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x64]).unwrap();
        let mpeg2 = FrameHeader::parse(&[0xff, 0xf3, 0x48, 0xc0]).unwrap();
        assert_eq!(long_offsets(row(&mpeg1))[mixed_long_bands(&mpeg1)], 36);
        assert_eq!(long_offsets(row(&mpeg2))[mixed_long_bands(&mpeg2)], 36);
    }
}
