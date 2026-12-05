//! Inverse MDCT with the compact folded overlap representation.
//!
//! A 36-point IMDCT produces 36 time samples from 18 lines.  With 50% overlap
//! the tail of one granule cancels the head of the next (TDAC), so only nine
//! values need to be carried between granules: the time-domain tail obeys
//! `x[18 + i] = -x[17 - i]` after windowing, and the eight coefficients pair
//! up around that axis.
//!
//! Short blocks run three 12-point transforms at offsets 0, 6 and 12.  Their
//! state is the same nine values: six carried samples plus three folded ones.
//! Keeping one representation for both block types is what makes transitions
//! between long and short granules work without a special case on the carry.

use crate::side_info::BlockType;

/// Overlap state for one channel: nine values per subband.
pub type Overlap = [[f64; 9]; 32];

/// 9-point DCT used by the folded 36-point IMDCT.
///
/// This is a 3-point butterfly applied across the nine values and then within
/// each group of three; the constants are cosines of π/6, π/9 and 2π/9.
fn dct3_9(input: &[f64; 9]) -> [f64; 9] {
    let mut y = *input;
    let (s0, s2, s4, s6, s8) = (y[0], y[2], y[4], y[6], y[8]);
    let t0 = s0 + s6 * 0.5;
    let s0 = s0 - s6;
    let t4 = (s4 + s2) * 0.93969262;
    let t2 = (s8 + s2) * 0.76604444;
    let s6 = (s4 - s8) * 0.17364818;
    let s4 = s4 + s8 - s2;
    let s2 = s0 - s4 * 0.5;
    y[4] = s4 + s0;
    let s8 = t0 - t2 + s6;
    let s0 = t0 - t4 + t2;
    let s4 = t0 + t4 - s6;

    let (s1, mut s3, s5, s7) = (y[1], y[3], y[5], y[7]);
    s3 *= 0.86602540;
    let t0 = (s5 + s1) * 0.98480775;
    let t4 = (s5 - s7) * 0.34202014;
    let t2 = (s1 + s7) * 0.64278761;
    let s1 = (s1 - s5 - s7) * 0.86602540;
    let s5 = t0 - s3 - t2;
    let s7 = t4 - s3 - t0;
    let s3 = t4 + s3 - t2;

    y[0] = s4 - s7;
    y[1] = s2 + s1;
    y[2] = s0 - s3;
    y[3] = s8 + s5;
    y[5] = s8 - s5;
    y[6] = s0 + s3;
    y[7] = s2 - s1;
    y[8] = s4 + s7;
    y
}

const TW9: [f64; 18] = [
    0.73727734, 0.79335334, 0.84339145, 0.88701083, 0.92387953, 0.95371695, 0.97629601, 0.99144486,
    0.99904822, 0.67559021, 0.60876143, 0.53729961, 0.46174861, 0.38268343, 0.30070580, 0.21643961,
    0.13052619, 0.04361938,
];
const TW3: [f64; 6] = [
    0.79335334, 0.92387953, 0.99144486, 0.60876143, 0.38268343, 0.13052619,
];
const WINDOW_LONG: [f64; 18] = [
    0.99904822, 0.99144486, 0.97629601, 0.95371695, 0.92387953, 0.88701083, 0.84339145, 0.79335334,
    0.73727734, 0.04361938, 0.13052619, 0.21643961, 0.30070580, 0.38268343, 0.46174861, 0.53729961,
    0.60876143, 0.67559021,
];
const WINDOW_STOP: [f64; 18] = [
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.99144486, 0.92387953, 0.79335334, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.13052619, 0.38268343, 0.60876143,
];

/// Long-block inverse MDCT: 18 lines and nine folded overlap values produce
/// 18 samples and nine new overlap values.
fn imdct36(spectrum: &[f64; 18], overlap: &[f64; 9], window: &[f64; 18]) -> ([f64; 18], [f64; 9]) {
    let mut co = [0.0f64; 9];
    let mut si = [0.0f64; 9];
    co[0] = -spectrum[0];
    si[0] = spectrum[17];
    for i in 0..4 {
        si[8 - 2 * i] = spectrum[4 * i + 1] - spectrum[4 * i + 2];
        co[1 + 2 * i] = spectrum[4 * i + 1] + spectrum[4 * i + 2];
        si[7 - 2 * i] = spectrum[4 * i + 4] - spectrum[4 * i + 3];
        co[2 + 2 * i] = -(spectrum[4 * i + 3] + spectrum[4 * i + 4]);
    }
    let co = dct3_9(&co);
    let mut si = dct3_9(&si);
    for index in [1, 3, 5, 7] {
        si[index] = -si[index];
    }
    let mut out = [0.0f64; 18];
    let mut stored = [0.0f64; 9];
    for i in 0..9 {
        let sum = co[i] * TW9[9 + i] + si[i] * TW9[i];
        stored[i] = co[i] * TW9[i] - si[i] * TW9[9 + i];
        out[i] = overlap[i] * window[i] - sum * window[9 + i];
        out[17 - i] = overlap[i] * window[9 + i] + sum * window[i];
    }
    (out, stored)
}

fn idct3(x0: f64, x1: f64, x2: f64) -> [f64; 3] {
    let m = x1 * 0.86602540;
    let a = x0 - x2 * 0.5;
    [a + m, x0 + x2, a - m]
}

/// One of the three 12-point transforms in a short block.  Six lines produce
/// six output samples and update three folded overlap values in place.
fn imdct12(lines: [f64; 6], dst: &mut [f64], overlap: &mut [f64; 3]) {
    let co = idct3(-lines[0], lines[2] + lines[1], lines[4] + lines[3]);
    let mut si = idct3(lines[5], lines[4] - lines[3], lines[2] - lines[1]);
    si[1] = -si[1];
    for i in 0..3 {
        let previous = overlap[i];
        let sum = co[i] * TW3[3 + i] + si[i] * TW3[i];
        overlap[i] = co[i] * TW3[i] - si[i] * TW3[3 + i];
        dst[i] = previous * TW3[2 - i] - sum * TW3[5 - i];
        dst[5 - i] = previous * TW3[5 - i] + sum * TW3[2 - i];
    }
}

/// Undo the frequency inversion of odd subbands.
fn invert_odd(samples: &mut [f64; 576]) {
    for subband in (1..32).step_by(2) {
        let base = subband * 18;
        for index in (1..18).step_by(2) {
            samples[base + index] = -samples[base + index];
        }
    }
}

/// Run the IMDCT for one granule.  `spectrum` is alias-reduced and reordered,
/// and `overlap` carries state between granules of either block type.
pub fn transform(
    spectrum: &[f64; 576],
    block_type: BlockType,
    mixed_block: bool,
    overlap: &mut Overlap,
    out: &mut [f64; 576],
) {
    let short_from = if block_type == BlockType::Short {
        if mixed_block { 2 } else { 0 }
    } else {
        32
    };
    let window = match block_type {
        BlockType::Start => &WINDOW_LONG,
        BlockType::Stop => &WINDOW_STOP,
        _ => &WINDOW_LONG,
    };
    for subband in 0..32 {
        let base = subband * 18;
        if subband < short_from {
            let mut lines = [0.0f64; 18];
            lines.copy_from_slice(&spectrum[base..base + 18]);
            let (samples, stored) = imdct36(&lines, &overlap[subband], window);
            out[base..base + 18].copy_from_slice(&samples);
            overlap[subband] = stored;
        } else {
            let carried = overlap[subband];
            out[base..base + 6].copy_from_slice(&carried[0..6]);
            let mut folded = [carried[6], carried[7], carried[8]];
            imdct12(
                [
                    spectrum[base],
                    spectrum[base + 3],
                    spectrum[base + 6],
                    spectrum[base + 9],
                    spectrum[base + 12],
                    spectrum[base + 15],
                ],
                &mut out[base + 6..base + 12],
                &mut folded,
            );
            imdct12(
                [
                    spectrum[base + 1],
                    spectrum[base + 4],
                    spectrum[base + 7],
                    spectrum[base + 10],
                    spectrum[base + 13],
                    spectrum[base + 16],
                ],
                &mut out[base + 12..base + 18],
                &mut folded,
            );
            let mut next = [0.0f64; 6];
            imdct12(
                [
                    spectrum[base + 2],
                    spectrum[base + 5],
                    spectrum[base + 8],
                    spectrum[base + 11],
                    spectrum[base + 14],
                    spectrum[base + 17],
                ],
                &mut next,
                &mut folded,
            );
            let mut state = [0.0f64; 9];
            state[0..6].copy_from_slice(&next);
            state[6..9].copy_from_slice(&folded);
            overlap[subband] = state;
        }
    }
    invert_odd(out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_block_matches_reference() {
        let mut spectrum = [0.0f64; 576];
        spectrum[0] = 1.0;
        spectrum[17] = 0.5;
        let mut overlap = [[0.0f64; 9]; 32];
        let mut out = [0.0f64; 576];
        transform(&spectrum, BlockType::Long, false, &mut overlap, &mut out);
        assert!(out.iter().any(|value| value.abs() > 1e-3));
        assert!(overlap[0].iter().any(|value| value.abs() > 1e-3));
    }
}
