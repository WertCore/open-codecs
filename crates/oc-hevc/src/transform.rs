//! Inverse quantization and inverse transforms (H.265 clause 8.6).
//!
//! The integer DCT basis in dct_table is the 32 point matrix from the
//! standard; an N point transform samples every 32/N th row and the first N
//! columns, which is exactly the construction used by the reference decoder.

use crate::dct_table::DCT32;

/// levelScale table (H.265 table 8-15).
const LEVEL_SCALE: [i32; 6] = [40, 45, 51, 57, 64, 72];

/// 4x4 DST-VII basis used for intra luma 4x4 blocks (H.265 8.6.4.2).
const DST4: [[i32; 4]; 4] = [
    [29, 55, 74, 84],
    [74, 74, 0, -74],
    [84, -29, -74, 55],
    [55, -84, 74, -29],
];

/// Inverse quantization of one transform block (H.265 8.6.3).
///
/// level is the parsed quantized coefficient, qp already includes the bit
/// depth offset, and log2_size the transform size.
pub fn dequantize(level: i32, qp: i32, bit_depth: u32, log2_size: u32) -> i32 {
    // H.265 8.6.3 with the flat scaling factor of 16 (no scaling lists).
    let shift = bit_depth as i32 + log2_size as i32 - 5;
    debug_assert!(shift >= 1);
    let add = 1i64 << (shift - 1);
    let q = qp.div_euclid(6);
    let r = qp.rem_euclid(6) as usize;
    let scale = LEVEL_SCALE[r] as i64;
    let scale = if q >= 0 { scale << q } else { scale >> (-q) };
    let v = (level as i64 * scale * 16 + add) >> shift;
    v.clamp(-32768, 32767) as i32
}

/// Inverse DCT of an n x n block. coeffs holds dequantized coefficients in
/// raster order and the result is added to the prediction in dst.
pub fn idct_add(coeffs: &[i32], n: usize, bit_depth: u32, dst: &mut [i32]) {
    debug_assert!(n == 4 || n == 8 || n == 16 || n == 32);
    let log2 = n.trailing_zeros();
    let fact = 1usize << (5 - log2);
    let mut g = vec![0i32; n * n];

    // Vertical pass, 7 bit right shift.
    for c in 0..n {
        for i in 0..n {
            let mut sum = 0i64;
            let mut any = false;
            for j in 0..n {
                let v = coeffs[c + j * n];
                if v != 0 {
                    any = true;
                    sum += DCT32[fact * j][i] as i64 * v as i64;
                }
            }
            let _ = any;
            g[c + i * n] = (((sum + 64) >> 7).clamp(-32768, 32767)) as i32;
        }
    }

    let post_shift = 20 - bit_depth as i32;
    let rnd = 1i64 << (post_shift - 1);

    // Horizontal pass, 20 - bit depth right shift.
    for y in 0..n {
        for i in 0..n {
            let mut sum = 0i64;
            for j in 0..n {
                let v = g[y * n + j];
                if v != 0 {
                    sum += DCT32[fact * j][i] as i64 * v as i64;
                }
            }
            dst[y * n + i] += ((sum + rnd) >> post_shift) as i32;
        }
    }
}

/// Inverse 4x4 DST for intra luma blocks.
pub fn idst4_add(coeffs: &[i32], bit_depth: u32, dst: &mut [i32]) {
    let mut g = [0i32; 16];
    for c in 0..4 {
        for i in 0..4 {
            let mut sum = 0i32;
            for j in 0..4 {
                sum += DST4[j][i] * coeffs[c + j * 4];
            }
            g[i * 4 + c] = ((sum + 64) >> 7).clamp(-32768, 32767);
        }
    }
    let post_shift = 20 - bit_depth as i32;
    let rnd = 1 << (post_shift - 1);
    for y in 0..4 {
        for i in 0..4 {
            let mut sum = 0i32;
            for j in 0..4 {
                sum += DST4[j][i] * g[y * 4 + j];
            }
            dst[y * 4 + i] += (sum + rnd) >> post_shift;
        }
    }
}

/// Transform skip reconstruction (H.265 8.6.2): the coefficients are simply
/// scaled and added to the prediction.
pub fn transform_skip_add(coeffs: &[i32], n: usize, bit_depth: u32, dst: &mut [i32]) {
    let log2 = n.trailing_zeros();
    let bd_shift = 20 - bit_depth as i32 + 5 - log2 as i32;
    let rnd = 1i32 << (bd_shift - 1);
    for i in 0..n * n {
        dst[i] += (coeffs[i] + rnd) >> bd_shift;
    }
}
