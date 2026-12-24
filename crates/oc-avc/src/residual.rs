//! Residual decoding: CAVLC (9.2) and CABAC (9.3), inverse quantization
//! (8.5.9, 8.5.12.1, 8.5.13.1) and inverse integer transforms (8.5.10,
//! 8.5.11, 8.5.12.2, 8.5.13.2).

use crate::bitreader::BitReader;
use crate::error::{Error, Result};
use crate::tables;

/// 4x4 zigzag scan order as raster indices (y*4+x).
pub const ZIGZAG_4X4: [usize; 16] = [
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15,
];

/// 8x8 zigzag scan order as raster indices (y*8+x), Table 8-14.
pub const ZIGZAG_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Raster scan order (for DC blocks).
pub const RASTER_4X4: [usize; 16] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// Parse the level information (9.2.2) returning levels in coded order
/// and the adapted suffix length.
fn read_levels(r: &mut BitReader, total: usize, trailing: usize) -> Result<(Vec<i32>, u32)> {
    let mut levels: Vec<i32> = Vec::with_capacity(total);
    let mut i = 0usize;
    // Trailing ones: sign only, magnitude 1.
    while i < trailing {
        let sign_flag = r.bit()?;
        levels.push(if sign_flag == 0 { 1 } else { -1 });
        i += 1;
    }
    let mut suffix_len: u32 = if total > 10 && trailing < 3 { 1 } else { 0 };
    while i < total {
        // level_prefix: number of leading zeros before the '1'.
        let mut prefix: u32 = 0;
        loop {
            if r.bit()? == 1 {
                break;
            }
            prefix += 1;
            if prefix > 31 {
                return Err(Error::Invalid("level_prefix too long"));
            }
        }
        // 9.2.2 steps 2-4: levelSuffixSize is 4 for prefix==14 with
        // suffixLength==0, level_prefix-3 for prefix>=15, else
        // suffixLength. levelCode = (Min(15, prefix) << suffixLength) + suffix.
        let suffix_size: u32 = if prefix == 14 && suffix_len == 0 {
            4
        } else if prefix >= 15 {
            prefix - 3
        } else {
            suffix_len
        };
        let mut level_code: i64 = (prefix.min(15) as i64) << suffix_len;
        if suffix_size > 0 {
            level_code += r.u(suffix_size)? as i64;
        }
        if prefix >= 15 && suffix_len == 0 {
            level_code += 15;
        }
        if prefix >= 16 {
            level_code += (1i64 << (prefix - 3)) - 4096;
        }
        if i == trailing && trailing < 3 {
            level_code += 2;
        }
        let level = if level_code % 2 == 0 {
            (level_code + 2) >> 1
        } else {
            (-(level_code) - 1) >> 1
        } as i32;
        levels.push(level);
        if suffix_len == 0 {
            suffix_len = 1;
        }
        if (level as i64).abs() > (3i64 << (suffix_len - 1)) && suffix_len < 6 {
            suffix_len += 1;
        }
        i += 1;
    }
    Ok((levels, suffix_len))
}

fn decode_total_zeros(r: &mut BitReader, max_num_coeff: usize, tz_vlc_index: usize) -> Result<usize> {
    if tz_vlc_index >= max_num_coeff {
        return Ok(0);
    }
    let table = if max_num_coeff == 4 {
        tables::total_zeros_chroma_dc_2x2(tz_vlc_index)
    } else if max_num_coeff == 8 {
        tables::total_zeros_chroma_dc_2x4(tz_vlc_index)
    } else {
        tables::total_zeros_table(tz_vlc_index)
    };
    Ok(tables::decode_vlc(r, table)? as usize)
}

/// Parse one CAVLC residual block (9.2) with an arbitrary coefficient
/// count (`max_num_coeff` 4, 8, 15, 16 or 64). `nc` selects the coeff_token
/// VLC (negative values are the chroma DC cases), `scan` maps scan index ->
/// raster position within the block and must hold at least `max_num_coeff`
/// entries. Returns a `max_num_coeff`-long level array indexed by raster
/// position, plus TotalCoeff. For AC blocks index 0 (the DC position) is
/// always 0.
pub fn parse_residual_block(
    r: &mut BitReader,
    nc: i32,
    max_num_coeff: usize,
    scan: &[usize],
) -> Result<(Vec<i32>, u8)> {
    if scan.len() < max_num_coeff {
        return Err(Error::Invalid("scan shorter than max_num_coeff"));
    }
    let table = tables::coeff_token_table(nc);
    let token = tables::decode_vlc(r, table)?;
    let (total_u8, trailing_u8) = tables::unpack_coeff_token(token);
    let total = total_u8 as usize;
    let trailing = trailing_u8 as usize;
    // AC blocks are passed maxNumCoeff = 15 (scan 0 maps to raster 1..15);
    // keep the historical 16-entry raster-indexed layout for those, and
    // size larger blocks (8x8, 64 coeffs) from maxNumCoeff.
    let mut out = vec![0i32; max_num_coeff.max(16)];
    if total == 0 {
        return Ok((out, 0));
    }
    if total > max_num_coeff || total > 16 {
        return Err(Error::Invalid("TotalCoeff exceeds maxNumCoeff"));
    }
    let (levels, _suffix_len) = read_levels(r, total, trailing)?;
    // total_zeros (9.2.3)
    let mut zeros_left = if total < max_num_coeff {
        decode_total_zeros(r, max_num_coeff, total)?
    } else {
        0
    };
    // runVal[i] for i in 0..total-1, and the final value is the leftover.
    let mut runs = vec![0usize; total];
    for run in runs.iter_mut().take(total.saturating_sub(1)) {
        if zeros_left > 0 {
            let table = tables::run_before_table(zeros_left);
            let v = tables::decode_vlc(r, table)? as usize;
            if v > zeros_left {
                return Err(Error::Invalid("run_before exceeds zerosLeft"));
            }
            *run = v;
        }
        zeros_left -= *run;
    }
    if total > 0 {
        runs[total - 1] = zeros_left;
    }
    // Combine level and run information (9.2.4).
    let mut coeff_num: i32 = -1;
    for i in (0..total).rev() {
        coeff_num += runs[i] as i32 + 1;
        if coeff_num < 0 || coeff_num as usize >= max_num_coeff {
            return Err(Error::Invalid("coefficient position out of range"));
        }
        let raster = scan[coeff_num as usize];
        if raster >= out.len() {
            return Err(Error::Invalid("coefficient raster position out of range"));
        }
        out[raster] = levels[i];
    }
    Ok((out, total_u8))
}

/// LevelScale4x4(m, i, j) = weightScale4x4(i, j) * normAdjust4x4(m, i, j)
/// (8.5.9, 8-313..8-315) for the flat default scaling lists
/// (weightScale4x4 = 16): the (m, position) matrix selected by the
/// coefficient parity, multiplied by 16.
pub fn level_scale(qp: i32, x: usize, y: usize) -> i32 {
    const V: [[i32; 3]; 6] = [
        [10, 16, 13],
        [11, 18, 14],
        [13, 20, 16],
        [14, 23, 18],
        [16, 25, 20],
        [18, 29, 23],
    ];
    let m = ((qp % 6) + 6) % 6;
    let cat = match (x % 2, y % 2) {
        (0, 0) => 0,
        (1, 1) => 1,
        _ => 2,
    };
    16 * V[m as usize][cat]
}

/// Chroma QP table (Table 8-15): QPC as a function of qPI (0..=51)
/// generated from the spec PDF; QPC = qPI for qPI < 30.
pub const CHROMA_QP_TABLE: [i32; 52] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 29, 30,
    31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38,
    39, 39, 39, 39,
];

/// Derive QPC for a chroma component from QPY (8.5.8, 8-bit).
pub fn chroma_qp(qpy: i32, offset: i32) -> i32 {
    let qpi = (qpy + offset).clamp(0, 51) as usize;
    CHROMA_QP_TABLE[qpi]
}

/// Scaling process for residual 4x4 blocks (8.5.12.1). `skip_dc` is true
/// when c00 is handled by another process (Intra_16x16 luma or chroma DC):
/// d00 is then just c00, passed through.
pub fn dequant_4x4(levels: &[i32; 16], qp: i32, skip_dc: bool) -> [[i32; 4]; 4] {
    let mut d = [[0i32; 4]; 4];
    for y in 0..4 {
        for x in 0..4 {
            let c = levels[y * 4 + x] as i64;
            let ls = level_scale(qp, x, y) as i64;
            d[y][x] = if skip_dc && x == 0 && y == 0 {
                c as i32
            } else if qp >= 24 {
                ((c * ls) << (qp / 6 - 4)) as i32
            } else {
                ((c * ls + (1 << (3 - qp / 6))) >> (4 - qp / 6)) as i32
            };
        }
    }
    d
}

/// LevelScale8x8(m, i, j) = weightScale8x8(i, j) * normAdjust8x8(m, i, j)
/// (8.5.9, 8-316..8-318) for the flat default scaling lists
/// (weightScale8x8 = 16).
pub fn level_scale_8x8(qp: i32, x: usize, y: usize) -> i32 {
    const V: [[i32; 6]; 6] = [
        [20, 18, 32, 19, 25, 24],
        [22, 19, 35, 21, 28, 26],
        [26, 23, 42, 24, 33, 31],
        [28, 25, 45, 26, 35, 33],
        [32, 28, 51, 30, 40, 38],
        [36, 32, 58, 34, 46, 43],
    ];
    let m = ((qp % 6) + 6) % 6;
    let (x4, y4) = (x % 4, y % 4);
    let cat = if (x4, y4) == (0, 0) {
        0
    } else if (x % 2, y % 2) == (1, 1) {
        1
    } else if (x4, y4) == (2, 2) {
        2
    } else if (x4, y % 2) == (0, 1) || (x % 2, y4) == (1, 0) {
        3
    } else if (x4, y4) == (0, 2) || (x4, y4) == (2, 0) {
        4
    } else {
        5
    };
    16 * V[m as usize][cat]
}

/// Scaling process for residual 8x8 blocks (8.5.13.1, 8-356/8-357).
pub fn dequant_8x8(levels: &[i32; 64], qp: i32) -> [[i32; 8]; 8] {
    let mut d = [[0i32; 8]; 8];
    for y in 0..8 {
        for x in 0..8 {
            let c = levels[y * 8 + x] as i64;
            let ls = level_scale_8x8(qp, x, y) as i64;
            d[y][x] = if qp >= 36 {
                ((c * ls) << (qp / 6 - 6)) as i32
            } else {
                ((c * ls + (1 << (5 - qp / 6))) >> (6 - qp / 6)) as i32
            };
        }
    }
    d
}

/// One-dimensional 8-point inverse transform shared by the horizontal
/// and vertical passes of 8.5.13.2 (8-358..8-381).
fn idct8_1d(d: &[i32; 8]) -> [i32; 8] {
    let e0 = d[0] + d[4];
    let e1 = -d[3] + d[5] - d[7] - (d[7] >> 1);
    let e2 = d[0] - d[4];
    let e3 = d[1] + d[7] - d[3] - (d[3] >> 1);
    let e4 = (d[2] >> 1) - d[6];
    let e5 = -d[1] + d[7] + d[5] + (d[5] >> 1);
    let e6 = d[2] + (d[6] >> 1);
    let e7 = d[3] + d[5] + d[1] + (d[1] >> 1);
    let f0 = e0 + e6;
    let f1 = e1 + (e7 >> 2);
    let f2 = e2 + e4;
    let f3 = e3 + (e5 >> 2);
    let f4 = e2 - e4;
    let f5 = (e3 >> 2) - e5;
    let f6 = e0 - e6;
    let f7 = e7 - (e1 >> 2);
    [
        f0 + f7,
        f2 + f5,
        f4 + f3,
        f6 + f1,
        f6 - f1,
        f4 - f3,
        f2 - f5,
        f0 - f7,
    ]
}

/// Transformation process for residual 8x8 blocks (8.5.13.2).
/// Input is the 8x8 scaled coefficient array d; output is the 8x8
/// residual sample array r (eq 8-406: (mij + 32) >> 6).
pub fn inverse_transform_8x8(w: &[[i32; 8]; 8]) -> [[i32; 8]; 8] {
    // Horizontal pass on rows.
    let mut g = [[0i32; 8]; 8];
    for i in 0..8 {
        g[i] = idct8_1d(&w[i]);
    }
    // Vertical pass on columns of g.
    let mut m = [[0i32; 8]; 8];
    for j in 0..8 {
        let col = [g[0][j], g[1][j], g[2][j], g[3][j], g[4][j], g[5][j], g[6][j], g[7][j]];
        let out = idct8_1d(&col);
        for i in 0..8 {
            m[i][j] = out[i];
        }
    }
    let mut r = [[0i32; 8]; 8];
    for i in 0..8 {
        for j in 0..8 {
            r[i][j] = (m[i][j] + 32) >> 6;
        }
    }
    r
}

/// Inverse Hadamard transform for the Intra_16x16 luma DC block with
/// scaling (8.5.10). Returns the 16 scaled DC values dcY.
pub fn intra16_luma_dc(dc_levels: &[i32; 16], qp: i32) -> [[i32; 4]; 4] {
    let mut c = [[0i64; 4]; 4];
    for y in 0..4 {
        for x in 0..4 {
            c[y][x] = dc_levels[y * 4 + x] as i64;
        }
    }
    // f = H * c * H (H rows: [1 1 1 1], [1 1 -1 -1], [1 -1 -1 1], [1 -1 1 -1])
    let mut tmp = [[0i64; 4]; 4];
    for i in 0..4 {
        let (a, b, cc, d) = (c[i][0], c[i][1], c[i][2], c[i][3]);
        tmp[i][0] = a + b + cc + d;
        tmp[i][1] = a + b - cc - d;
        tmp[i][2] = a - b - cc + d;
        tmp[i][3] = a - b + cc - d;
    }
    let mut f = [[0i64; 4]; 4];
    for j in 0..4 {
        let (a, b, cc, d) = (tmp[0][j], tmp[1][j], tmp[2][j], tmp[3][j]);
        f[0][j] = a + b + cc + d;
        f[1][j] = a + b - cc - d;
        f[2][j] = a - b - cc + d;
        f[3][j] = a - b + cc - d;
    }
    let ls = level_scale(qp, 0, 0) as i64;
    let mut out = [[0i32; 4]; 4];
    for y in 0..4 {
        for x in 0..4 {
            out[y][x] = if qp >= 36 {
                ((f[y][x] * ls) << (qp / 6 - 6)) as i32
            } else {
                ((f[y][x] * ls + (1 << (5 - qp / 6))) >> (6 - qp / 6)) as i32
            };
        }
    }
    out
}

/// Transformation process for chroma DC coefficients (8.5.11.1) and
/// scaling (8.5.11.2) for 4:2:0 (2x2). Returns the 4 scaled DC values
/// dcC[0..4] in raster order.
pub fn chroma_dc_420(dc_levels: &[i32; 4], qp: i32) -> [i32; 4] {
    let c = [[dc_levels[0] as i64, dc_levels[1] as i64], [dc_levels[2] as i64, dc_levels[3] as i64]];
    let mut f = [[0i64; 2]; 2];
    for i in 0..2 {
        f[i][0] = c[i][0] + c[i][1];
        f[i][1] = c[i][0] - c[i][1];
    }
    for j in 0..2 {
        let (a, b) = (f[0][j], f[1][j]);
        f[0][j] = a + b;
        f[1][j] = a - b;
    }
    let ls = level_scale(qp, 0, 0) as i64;
    let mut out = [0i32; 4];
    for y in 0..2 {
        for x in 0..2 {
            out[y * 2 + x] = (((f[y][x] * ls) << (qp / 6)) >> 5) as i32;
        }
    }
    out
}

/// 4x4 inverse core transform (8.5.12.2) on a dequantized block.
/// Returns residual samples.
pub fn inverse_transform_4x4(w: &[[i32; 4]; 4]) -> [[i32; 4]; 4] {
    // Horizontal pass: rows transformed with the 1-D inverse transform.
    let mut f = [[0i32; 4]; 4];
    for i in 0..4 {
        let (d0, d1, d2, d3) = (w[i][0], w[i][1], w[i][2], w[i][3]);
        let e0 = d0 + d2;
        let e1 = d0 - d2;
        let e2 = (d1 >> 1) - d3;
        let e3 = d1 + (d3 >> 1);
        f[i][0] = e0 + e3;
        f[i][1] = e1 + e2;
        f[i][2] = e1 - e2;
        f[i][3] = e0 - e3;
    }
    // Vertical pass on columns.
    let mut h = [[0i32; 4]; 4];
    for j in 0..4 {
        let (f0, f1, f2, f3) = (f[0][j], f[1][j], f[2][j], f[3][j]);
        let g0 = f0 + f2;
        let g1 = f0 - f2;
        let g2 = (f1 >> 1) - f3;
        let g3 = f1 + (f3 >> 1);
        h[0][j] = g0 + g3;
        h[1][j] = g1 + g2;
        h[2][j] = g1 - g2;
        h[3][j] = g0 - g3;
    }
    let mut out = [[0i32; 4]; 4];
    for y in 0..4 {
        for x in 0..4 {
            out[y][x] = (h[y][x] + 32) >> 6;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_transform_constant() {
        // DC-only dequantized block -> constant residual after transform.
        let mut w = [[0i32; 4]; 4];
        w[0][0] = 640;
        let e = inverse_transform_4x4(&w);
        for row in e.iter() {
            for &v in row.iter() {
                assert_eq!(v, 10);
            }
        }
    }

    #[test]
    fn level_scale_parity() {
        // qP % 6 == 0: weightScale (16) times normAdjust (even,even)=10,
        // (odd,odd)=16, mixed=13.
        assert_eq!(level_scale(0, 0, 0), 160);
        assert_eq!(level_scale(0, 1, 1), 256);
        assert_eq!(level_scale(0, 1, 0), 208);
        assert_eq!(level_scale(0, 0, 1), 208);
    }

    #[test]
    fn level_scale_8x8_cases() {
        // qP % 6 == 0: v row [20, 18, 32, 19, 25, 24] times weightScale 16.
        assert_eq!(level_scale_8x8(0, 0, 0), 16 * 20);
        assert_eq!(level_scale_8x8(0, 1, 1), 16 * 18);
        assert_eq!(level_scale_8x8(0, 2, 2), 16 * 32);
        assert_eq!(level_scale_8x8(0, 0, 1), 16 * 19);
        assert_eq!(level_scale_8x8(0, 1, 4), 16 * 19);
        assert_eq!(level_scale_8x8(0, 0, 2), 16 * 25);
        assert_eq!(level_scale_8x8(0, 2, 0), 16 * 25);
        // (i%2,j%2)=(1,0) -> v3=19.
        assert_eq!(level_scale_8x8(0, 1, 0), 16 * 19);
        assert_eq!(level_scale_8x8(0, 1, 2), 16 * 24);
        assert_eq!(level_scale_8x8(0, 0, 7), 16 * 19);
        assert_eq!(level_scale_8x8(0, 7, 7), 16 * 18);
        assert_eq!(level_scale_8x8(5, 0, 0), 16 * 36);
    }

    #[test]
    fn dc_transform_8x8_constant() {
        // DC-only 8x8 block: the 1-D transform maps [d,0..0] to d in
        // every output; final rounding (m + 32) >> 6.
        let mut w = [[0i32; 8]; 8];
        w[0][0] = 1024;
        let r = inverse_transform_8x8(&w);
        let hidct = idct8_1d(&[1024, 0, 0, 0, 0, 0, 0, 0]);
        assert!(hidct.iter().all(|&v| v == 1024));
        let expect = (hidct[0] + 32) >> 6;
        for i in 0..8 {
            for j in 0..8 {
                assert_eq!(r[i][j], expect, "r[{i}][{j}]");
            }
        }
    }

    #[test]
    fn zz8x8_is_bijection() {
        let mut seen = [false; 64];
        for &p in ZIGZAG_8X8.iter() {
            assert!(!seen[p]);
            seen[p] = true;
        }
        assert!(seen.iter().all(|&s| s));
        // Table 8-14 first and last entries.
        assert_eq!(ZIGZAG_8X8[0], 0);
        assert_eq!(ZIGZAG_8X8[63], 63);
        assert_eq!(ZIGZAG_8X8[1], 1);
        assert_eq!(ZIGZAG_8X8[2], 8);
        assert_eq!(ZIGZAG_8X8[62], 62);
    }
}

