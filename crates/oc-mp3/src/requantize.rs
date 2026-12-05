//! Requantisation: turning the Huffman integers back into spectral lines.
//!
//! A line is `sign * |is|^(4/3) * 2^(exponent/4)`, where the exponent folds in
//! the global gain, the scalefactor, the preflag table and, for short blocks,
//! the per-window subblock gain.  The `4/3` power is a table; the power of two
//! is one `exp2` per band, not per coefficient.

use std::sync::OnceLock;

use crate::bands::{long_offsets, row, short_offsets};
use crate::header::FrameHeader;
use crate::scalefac::ScaleFactors;
use crate::side_info::GranuleInfo;

/// Largest quantised magnitude: 15 plus the widest escape field (13 bits).
pub const MAX_QUANT: usize = 15 + (1 << 13) - 1;

/// `|is|^(4/3)` for every magnitude a codebook can produce.
fn pow43() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=MAX_QUANT)
            .map(|value| (value as f64).powf(4.0 / 3.0))
            .collect()
    })
}

/// Preemphasis applied to the upper long bands when `preflag` is set.
static PRETAB: [u8; 22] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 2, 0,
];

/// Requantise one granule into 576 floating point spectral lines.
pub fn requantize(
    spectrum: &[i32; 576],
    header: &FrameHeader,
    info: &GranuleInfo,
    factors: &ScaleFactors,
    out: &mut [f64; 576],
) {
    out.fill(0.0);
    let table = pow43();
    // Mid/side stereo coding raises the energy of both coded channels by a
    // factor of two, so the encoder drops the gain by two quarter-steps and
    // the decoder must put that step back.  Undoing it here, rather than in
    // the stereo stage, keeps every band on the same scale whether it ends up
    // mid/side decoded or rebuilt by intensity stereo.
    let ms_step = if header.uses_ms_stereo() { 2 } else { 0 };
    let gain = info.global_gain as i32 - 210 - ms_step;
    let shift = info.scalefac_scale as i32 + 1;

    let mut band = 0usize;
    let mut position = 0usize;
    let long_bands = info.long_bands(header);
    let offsets = long_offsets(row(header));
    while band < long_bands {
        let end = offsets[band + 1] as usize;
        let mut scalefactor = factors.long[band] as i32;
        if info.preflag {
            scalefactor += PRETAB[band] as i32;
        }
        let scale = f64::exp2((gain - (scalefactor << shift)) as f64 * 0.25);
        for index in position..end {
            let value = spectrum[index];
            if value != 0 {
                out[index] = signed(table, value) * scale;
            }
        }
        position = end;
        band += 1;
    }

    if info.short_start() < 13 {
        let offsets = short_offsets(row(header));
        for band in info.short_start()..13 {
            for window in 0..3 {
                let group = band * 3 + window;
                let end = offsets[group + 1] as usize;
                let scalefactor = factors.short[band][window] as i32;
                let exponent = gain
                    - ((info.subblock_gain[window] as i32) << 3)
                    - (scalefactor << shift);
                let scale = f64::exp2(exponent as f64 * 0.25);
                for index in position..end {
                    let value = spectrum[index];
                    if value != 0 {
                        out[index] = signed(table, value) * scale;
                    }
                }
                position = end;
            }
        }
    }
}

fn signed(table: &[f64], value: i32) -> f64 {
    let magnitude = value.unsigned_abs() as usize;
    let base = if magnitude < table.len() {
        table[magnitude]
    } else {
        // Only reachable with a corrupt stream; saturate rather than panic.
        (magnitude as f64).powf(4.0 / 3.0)
    };
    if value < 0 {
        -base
    } else {
        base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::side_info::BlockType;

    /// A plain stereo frame, so the gain has no mid/side step folded in.
    fn header() -> FrameHeader {
        FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x00]).unwrap()
    }

    /// The same frame switched to joint stereo with mid/side coding.
    fn ms_header() -> FrameHeader {
        FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x60]).unwrap()
    }

    #[test]
    fn a_global_gain_of_210_is_unity_for_a_unit_line() {
        let header = header();
        let info = GranuleInfo {
            global_gain: 210,
            ..Default::default()
        };
        let mut spectrum = [0i32; 576];
        spectrum[0] = 1;
        let mut out = [0.0; 576];
        requantize(&spectrum, &header, &info, &ScaleFactors::default(), &mut out);
        assert!((out[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn scalefactors_and_scale_step_shift_the_gain() {
        let header = header();
        let info = GranuleInfo {
            global_gain: 210,
            scalefac_scale: 1, // shift of two quarter steps
            ..Default::default()
        };
        let mut factors = ScaleFactors::default();
        factors.long[0] = 3;
        let mut spectrum = [0i32; 576];
        spectrum[0] = 1;
        let mut out = [0.0; 576];
        requantize(&spectrum, &header, &info, &factors, &mut out);
        // 2^(-3*2/4) = 2^-1.5... no: 3 << 2 = 12 quarter steps, 2^-3.
        assert!((out[0] - 0.125).abs() < 1e-12);
    }

    #[test]
    fn short_blocks_apply_the_subblock_gain() {
        let header = header();
        let info = GranuleInfo {
            global_gain: 210,
            block_type: BlockType::Short,
            subblock_gain: [0, 1, 0],
            ..Default::default()
        };
        let mut spectrum = [0i32; 576];
        // Band 0 window 0 starts at 0, window 1 at 4.
        spectrum[0] = 1;
        spectrum[4] = 1;
        let mut out = [0.0; 576];
        requantize(&spectrum, &header, &info, &ScaleFactors::default(), &mut out);
        assert!((out[0] - 1.0).abs() < 1e-12);
        // 2^(-8/4) = 1/4
        assert!((out[4] - 0.25).abs() < 1e-12);
    }

    #[test]
    fn mid_side_frames_take_two_quarter_steps_off_the_gain() {
        let info = GranuleInfo {
            global_gain: 210,
            ..Default::default()
        };
        let mut spectrum = [0i32; 576];
        spectrum[0] = 1;
        let mut plain = [0.0; 576];
        requantize(&spectrum, &header(), &info, &ScaleFactors::default(), &mut plain);
        let mut joint = [0.0; 576];
        requantize(&spectrum, &ms_header(), &info, &ScaleFactors::default(), &mut joint);
        assert!((plain[0] - 1.0).abs() < 1e-12);
        // 2^(-2/4) = 1/sqrt(2)
        assert!((joint[0] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
    }

    #[test]
    fn negative_lines_keep_their_sign() {
        let header = header();
        let info = GranuleInfo {
            global_gain: 210,
            ..Default::default()
        };
        let mut spectrum = [0i32; 576];
        spectrum[1] = -8;
        let mut out = [0.0; 576];
        requantize(&spectrum, &header, &info, &ScaleFactors::default(), &mut out);
        assert!((out[1] + 16.0).abs() < 1e-12);
    }
}
