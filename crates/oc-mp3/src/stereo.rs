//! Mid/side and intensity stereo.
//!
//! Both operate on the requantised spectrum before the IMDCT.  Mid/side
//! reconstructs `L = M + S` and `R = M - S`: the `1/sqrt(2)` a naive reading of
//! the formula suggests is already folded into the two quarter-step gain
//! reduction that requantisation applies to every mid/side frame.  Intensity
//! stereo only codes the left channel: the right channel is rebuilt from it
//! with a panning ratio taken from the right channel's scalefactors, and those
//! bands must not be mid/side decoded as well.
//!
//! The bands are walked from the top down because intensity stereo starts at
//! the highest band that the right channel does not code itself, and the two
//! schemes can meet in the same granule.

use crate::bands::{row, short_offsets, SHORT_WIDTHS};
use crate::header::{FrameHeader, Version};
use crate::scalefac::{ScaleFactors, ILLEGAL_POSITION};
use crate::side_info::GranuleInfo;

/// MPEG-1 intensity panning: `tan`-derived ratios for positions 0..=6.
static IS_TABLE: [[f64; 7]; 2] = [
    [0.0, 0.211324865, 0.366025404, 0.5, 0.633974596, 0.788675135, 1.0],
    [1.0, 0.788675135, 0.633974596, 0.5, 0.366025404, 0.211324865, 0.0],
];

/// Apply whichever stereo tools the frame enables.
pub fn process(
    left: &mut [f64; 576],
    right: &mut [f64; 576],
    header: &FrameHeader,
    info: &GranuleInfo,
    right_factors: &ScaleFactors,
) {
    let mid_side = header.uses_ms_stereo();
    if !header.uses_intensity_stereo() {
        if mid_side {
            for index in 0..576 {
                let middle = left[index];
                let side = right[index];
                left[index] = middle + side;
                right[index] = middle - side;
            }
        }
        return;
    }

    let band_row = row(header);
    let mpeg1 = header.version == Version::Mpeg1;
    let max_position = if mpeg1 { 7 } else { 32 };
    let shift = if mpeg1 {
        0
    } else {
        (info.scalefac_compress & 1) as usize
    };
    let long_bands = info.long_bands(header);
    let short_start = info.short_start();

    // Walk the short groups from the top down, one flag per window.
    let mut found = [false; 3];
    if short_start < 13 {
        for band in (short_start..13).rev() {
            let width = SHORT_WIDTHS[band_row][band] as usize;
            for window in (0..3).rev() {
                let start = short_offsets(band_row)[band * 3 + window] as usize;
                let end = start + width;
                if !found[window] {
                    if right[start..end].iter().any(|value| *value != 0.0) {
                        found[window] = true;
                    } else {
                        let position = right_factors.short[band][window];
                        if position != ILLEGAL_POSITION && (position as usize) < max_position {
                            intensity(
                                &mut left[start..end],
                                &mut right[start..end],
                                position as usize,
                                mpeg1,
                                shift,
                            );
                            continue;
                        }
                    }
                }
                if mid_side {
                    mid_side_band(&mut left[start..end], &mut right[start..end]);
                }
            }
        }
    }

    let mut found_long = found[0] || found[1] || found[2];
    let long_offsets = crate::bands::long_offsets(band_row);
    for band in (0..long_bands).rev() {
        let start = long_offsets[band] as usize;
        let end = long_offsets[band + 1] as usize;
        if !found_long {
            if right[start..end].iter().any(|value| *value != 0.0) {
                found_long = true;
            } else {
                let position = right_factors.long[band];
                if position != ILLEGAL_POSITION && (position as usize) < max_position {
                    intensity(
                        &mut left[start..end],
                        &mut right[start..end],
                        position as usize,
                        mpeg1,
                        shift,
                    );
                    continue;
                }
            }
        }
        if mid_side {
            mid_side_band(&mut left[start..end], &mut right[start..end]);
        }
    }
}

fn mid_side_band(left: &mut [f64], right: &mut [f64]) {
    for index in 0..left.len() {
        let middle = left[index];
        let side = right[index];
        left[index] = middle + side;
        right[index] = middle - side;
    }
}

/// Rebuild both channels from the left one at intensity position `position`.
fn intensity(left: &mut [f64], right: &mut [f64], position: usize, mpeg1: bool, shift: usize) {
    let (left_gain, right_gain) = if mpeg1 {
        (IS_TABLE[0][position], IS_TABLE[1][position])
    } else {
        // ISO/IEC 13818-3: one channel stays at unity, the other is attenuated
        // by 2^(-((position + 1) >> 1) / 4), and the attenuated one alternates.
        let exponent = -(((position + 1) >> 1) as f64) * 0.25 * (1 << shift) as f64;
        let gain = f64::exp2(exponent);
        if position & 1 == 0 {
            (1.0, gain)
        } else {
            (gain, 1.0)
        }
    };
    for index in 0..left.len() {
        let value = left[index];
        left[index] = value * left_gain;
        right[index] = value * right_gain;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::ChannelMode;

    fn header(mode_extension: u8) -> FrameHeader {
        let mut header = FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x64]).unwrap();
        header.mode = ChannelMode::JointStereo;
        header.mode_extension = mode_extension;
        header
    }

    #[test]
    fn mid_side_adds_and_subtracts_the_side_channel() {
        let header = header(0x02);
        let info = GranuleInfo::default();
        let mut left = [0.0; 576];
        let mut right = [0.0; 576];
        left[0] = 1.0;
        right[0] = 0.5;
        process(&mut left, &mut right, &header, &info, &ScaleFactors::default());
        assert!((left[0] - 1.5).abs() < 1e-12);
        assert!((right[0] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn intensity_puts_the_left_channel_at_full_scale_at_position_zero() {
        // MPEG-1 position 0 means "all right": the left gain is zero.
        let header = header(0x01);
        let info = GranuleInfo::default();
        let mut left = [0.0; 576];
        let mut right = [0.0; 576];
        left[0] = 1.0;
        let mut factors = ScaleFactors::default();
        factors.long[21] = 0;
        process(&mut left, &mut right, &header, &info, &factors);
        assert_eq!(left[0], 0.0);
        assert_eq!(right[0], 1.0);
    }

    #[test]
    fn a_coded_right_band_is_not_overwritten() {
        let header = header(0x01);
        let info = GranuleInfo::default();
        let mut left = [0.0; 576];
        let mut right = [0.0; 576];
        // Band 21 (the top band) is coded in both channels, so it must keep
        // its own values.
        left[575] = 0.5;
        right[575] = -0.25;
        let mut factors = ScaleFactors::default();
        factors.long[21] = 3;
        process(&mut left, &mut right, &header, &info, &factors);
        assert_eq!(left[575], 0.5);
        assert_eq!(right[575], -0.25);
    }
}
