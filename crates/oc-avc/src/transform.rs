//! Coefficient scans, scaling (inverse quantisation) and the inverse
//! transforms of H.264 clause 8.5: 4x4 and 8x8 residual blocks
//! (8.5.12, 8.5.13), the Intra_16x16 luma DC transform (8.5.10) and
//! the 4:2:0 chroma DC transform (8.5.11).
//!
//! Coefficient arrays are raster order (row * N + column); the spec's
//! c_ij maps to raster index i * N + j.

/// Inverse zig-zag scan for 4x4 blocks in frame macroblocks (Table 8-13).
pub const ZIGZAG_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Inverse zig-zag scan for 8x8 blocks in frame macroblocks (Table 8-14).
pub const ZIGZAG_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Default_4x4_Intra / Default_4x4_Inter in scan order (Table 7-3).
pub const DEFAULT_4X4_INTRA: [u8; 16] = [
    6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42,
];
pub const DEFAULT_4X4_INTER: [u8; 16] = [
    10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34,
];

/// Default_8x8_Intra / Default_8x8_Inter in scan order (Table 7-4).
pub const DEFAULT_8X8_INTRA: [u8; 64] = [
    6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23, 23, 23, 23, 23, 23, 25, 25, 25,
    25, 25, 25, 25, 27, 27, 27, 27, 27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31, 31, 31,
    31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
];
pub const DEFAULT_8X8_INTER: [u8; 64] = [
    9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21, 21, 21, 21, 21, 21, 22, 22, 22,
    22, 22, 22, 22, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27, 27,
    27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
];

/// normAdjust4x4 matrix v (8-315): rows m = qP % 6, columns
/// v0 (both even), v1 (both odd), v2 (otherwise).
const V4: [[i32; 3]; 6] = [
    [10, 16, 13],
    [11, 18, 14],
    [13, 20, 16],
    [14, 23, 18],
    [16, 25, 20],
    [18, 29, 23],
];

/// normAdjust8x8 matrix v (8-318).
const V8: [[i32; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

fn norm_adjust4(m: usize, i: usize, j: usize) -> i32 {
    match (i % 2, j % 2) {
        (0, 0) => V4[m][0],
        (1, 1) => V4[m][1],
        _ => V4[m][2],
    }
}

fn norm_adjust8(m: usize, i: usize, j: usize) -> i32 {
    let v = &V8[m];
    if i % 4 == 0 && j % 4 == 0 {
        v[0]
    } else if i % 2 == 1 && j % 2 == 1 {
        v[1]
    } else if i % 4 == 2 && j % 4 == 2 {
        v[2]
    } else if (i % 4 == 0 && j % 2 == 1) || (i % 2 == 1 && j % 4 == 0) {
        v[3]
    } else if (i % 4 == 0 && j % 4 == 2) || (i % 4 == 2 && j % 4 == 0) {
        v[4]
    } else {
        v[5]
    }
}

/// Scaling matrices of the active parameter sets, already expanded to
/// LevelScale4x4 / LevelScale8x8 (8-313, 8-316) in raster order.
#[derive(Clone, Debug)]
pub struct LevelScale {
    /// [list 0..6][qP % 6][raster 16]: Intra Y, Cb, Cr, Inter Y, Cb, Cr.
    pub ls4: [[[i32; 16]; 6]; 6],
    /// [list 0..6][qP % 6][raster 64]: Intra Y, Inter Y, Intra Cb, Inter Cb, Intra Cr, Inter Cr.
    pub ls8: [[[i32; 64]; 6]; 6],
}

impl LevelScale {
    /// `lists4` / `lists8` are scaling lists in scan (zig-zag) order.
    pub fn new(lists4: &[[u8; 16]; 6], lists8: &[[u8; 64]; 6]) -> LevelScale {
        let mut ls4 = [[[0i32; 16]; 6]; 6];
        let mut ls8 = [[[0i32; 64]; 6]; 6];
        for l in 0..6 {
            let mut w = [0i32; 16];
            for (k, &pos) in ZIGZAG_4X4.iter().enumerate() {
                w[pos] = lists4[l][k] as i32;
            }
            for m in 0..6 {
                for pos in 0..16 {
                    ls4[l][m][pos] = w[pos] * norm_adjust4(m, pos / 4, pos % 4);
                }
            }
            let mut w8 = [0i32; 64];
            for (k, &pos) in ZIGZAG_8X8.iter().enumerate() {
                w8[pos] = lists8[l][k] as i32;
            }
            for m in 0..6 {
                for pos in 0..64 {
                    ls8[l][m][pos] = w8[pos] * norm_adjust8(m, pos / 8, pos % 8);
                }
            }
        }
        LevelScale { ls4, ls8 }
    }

    pub fn flat() -> LevelScale {
        LevelScale::new(&[[16; 16]; 6], &[[16; 64]; 6])
    }
}

/// Scaled coefficients of 8-bit video fit 16 bits: 8.5.10 to 8.5.13
/// forbid values outside -2^(7 + bitDepth) to 2^(7 + bitDepth) - 1.
/// Crafted levels can exceed that, so the products wrap and keep their
/// low 16 bits. The result is meaningless then, but every sum in the
/// inverse transforms stays far from overflowing.
#[inline]
fn fit(v: i32) -> i32 {
    v as i16 as i32
}

/// Scale a 4x4 block in place (8.5.12.1). When `skip_dc` is set the
/// (0,0) coefficient is left untouched (it already holds a DC value
/// from the Intra_16x16 or chroma DC path).
///
/// No test for zero coefficients: they scale to zero anyway (`add` is
/// below 1 << sh), and without the branch the loop vectorises.
pub fn scale_4x4(c: &mut [i32; 16], ls: &[i32; 16], qp: i32, skip_dc: bool) {
    let start = if skip_dc { 1 } else { 0 };
    if qp >= 24 {
        let sh = (qp / 6 - 4) as u32;
        for k in start..16 {
            c[k] = fit(c[k].wrapping_mul(ls[k]) << sh);
        }
    } else {
        let sh = (4 - qp / 6) as u32;
        let add = 1 << (sh - 1);
        for k in start..16 {
            c[k] = fit(c[k].wrapping_mul(ls[k]).wrapping_add(add) >> sh);
        }
    }
}

/// Scale an 8x8 block in place (8.5.13.1).
pub fn scale_8x8(c: &mut [i32; 64], ls: &[i32; 64], qp: i32) {
    if qp >= 36 {
        let sh = (qp / 6 - 6) as u32;
        for k in 0..64 {
            c[k] = fit(c[k].wrapping_mul(ls[k]) << sh);
        }
    } else {
        let sh = (6 - qp / 6) as u32;
        let add = 1 << (sh - 1);
        for k in 0..64 {
            c[k] = fit(c[k].wrapping_mul(ls[k]).wrapping_add(add) >> sh);
        }
    }
}

/// Intra_16x16 luma DC: inverse Hadamard then scaling (8.5.10).
/// `c` holds the DC levels in raster order; on return it holds dcY.
pub fn luma_dc_16x16(c: &mut [i32; 16], ls00: i32, qp: i32) {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let (a, b, cc, d) = (c[i * 4], c[i * 4 + 1], c[i * 4 + 2], c[i * 4 + 3]);
        t[i * 4] = a + b + cc + d;
        t[i * 4 + 1] = a + b - cc - d;
        t[i * 4 + 2] = a - b - cc + d;
        t[i * 4 + 3] = a - b + cc - d;
    }
    for j in 0..4 {
        let (a, b, cc, d) = (t[j], t[4 + j], t[8 + j], t[12 + j]);
        c[j] = a + b + cc + d;
        c[4 + j] = a + b - cc - d;
        c[8 + j] = a - b - cc + d;
        c[12 + j] = a - b + cc - d;
    }
    if qp >= 36 {
        let sh = (qp / 6 - 6) as u32;
        for v in c.iter_mut() {
            *v = fit(v.wrapping_mul(ls00) << sh);
        }
    } else {
        let sh = (6 - qp / 6) as u32;
        let add = 1 << (sh - 1);
        for v in c.iter_mut() {
            *v = fit(v.wrapping_mul(ls00).wrapping_add(add) >> sh);
        }
    }
}

/// 4:2:0 chroma DC: 2x2 transform then scaling (8.5.11, 8-324/8-326).
pub fn chroma_dc_420(c: &mut [i32; 4], ls00: i32, qp: i32) {
    let (a, b, cc, d) = (c[0], c[1], c[2], c[3]);
    let f = [
        a + b + cc + d,
        a - b + cc - d,
        a + b - cc - d,
        a - b - cc + d,
    ];
    let sh = (qp / 6) as u32;
    for k in 0..4 {
        c[k] = fit((f[k].wrapping_mul(ls00) << sh) >> 5);
    }
}

/// Inverse 4x4 transform (8.5.12.2) of scaled coefficients `d`,
/// adding the residual (with the final (x + 32) >> 6) to `pred`.
pub fn idct4_add(d: &[i32; 16], dst: &mut [u8], stride: usize) {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let r = &d[i * 4..i * 4 + 4];
        let e0 = r[0] + r[2];
        let e1 = r[0] - r[2];
        let e2 = (r[1] >> 1) - r[3];
        let e3 = r[1] + (r[3] >> 1);
        t[i * 4] = e0 + e3;
        t[i * 4 + 1] = e1 + e2;
        t[i * 4 + 2] = e1 - e2;
        t[i * 4 + 3] = e0 - e3;
    }
    for j in 0..4 {
        let (g0, g1, g2, g3) = (t[j], t[4 + j], t[8 + j], t[12 + j]);
        let h0 = g0 + g2;
        let h1 = g0 - g2;
        let h2 = (g1 >> 1) - g3;
        let h3 = g1 + (g3 >> 1);
        let col = [h0 + h3, h1 + h2, h1 - h2, h0 - h3];
        for i in 0..4 {
            let p = &mut dst[i * stride + j];
            *p = (*p as i32 + ((col[i] + 32) >> 6)).clamp(0, 255) as u8;
        }
    }
}

/// Inverse 8x8 transform (8.5.13.2), adding the residual to `dst`.
pub fn idct8_add(d: &[i32; 64], dst: &mut [u8], stride: usize) {
    fn pass(x: [i32; 8]) -> [i32; 8] {
        let e0 = x[0] + x[4];
        let e1 = -x[3] + x[5] - x[7] - (x[7] >> 1);
        let e2 = x[0] - x[4];
        let e3 = x[1] + x[7] - x[3] - (x[3] >> 1);
        let e4 = (x[2] >> 1) - x[6];
        let e5 = -x[1] + x[7] + x[5] + (x[5] >> 1);
        let e6 = x[2] + (x[6] >> 1);
        let e7 = x[3] + x[5] + x[1] + (x[1] >> 1);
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
    let mut g = [0i32; 64];
    for i in 0..8 {
        let mut row = [0i32; 8];
        row.copy_from_slice(&d[i * 8..i * 8 + 8]);
        g[i * 8..i * 8 + 8].copy_from_slice(&pass(row));
    }
    for j in 0..8 {
        let mut col = [0i32; 8];
        for i in 0..8 {
            col[i] = g[i * 8 + j];
        }
        let m = pass(col);
        for i in 0..8 {
            let p = &mut dst[i * stride + j];
            *p = (*p as i32 + ((m[i] + 32) >> 6)).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_4x4_is_constant() {
        let mut d = [0i32; 16];
        d[0] = 640;
        let mut px = [100u8; 16];
        idct4_add(&d, &mut px, 4);
        assert!(px.iter().all(|&v| v == 110));
    }

    #[test]
    fn dc_only_8x8_is_constant() {
        let mut d = [0i32; 64];
        d[0] = 64 * 7;
        let mut px = [50u8; 64];
        idct8_add(&d, &mut px, 8);
        assert!(px.iter().all(|&v| v == 57));
    }

    #[test]
    fn flat_level_scale_matches_norm_adjust() {
        let ls = LevelScale::flat();
        // weight 16 * v: qP%6 = 0, position (0,0) -> 16 * 10.
        assert_eq!(ls.ls4[0][0][0], 160);
        assert_eq!(ls.ls4[3][5][5], 16 * 29);
        assert_eq!(ls.ls4[0][2][1], 16 * 16);
        assert_eq!(ls.ls8[0][0][0], 16 * 20);
        assert_eq!(ls.ls8[1][1][9], 16 * 19);
        assert_eq!(ls.ls8[0][3][2], 16 * 35);
        assert_eq!(ls.ls8[0][3][18], 16 * 45);
    }

    #[test]
    fn extreme_levels_do_not_overflow() {
        // The largest level either parser lets through, the largest
        // scaling-list entries, every qP, all signs aligned.
        use crate::slice::MAX_LEVEL;
        let ls = LevelScale::new(&[[255; 16]; 6], &[[255; 64]; 6]);
        let mut px = [128u8; 64];
        for qp in 0..=51 {
            let m = (qp % 6) as usize;
            for v in [MAX_LEVEL, -MAX_LEVEL - 1] {
                let mut c = [v; 16];
                scale_4x4(&mut c, &ls.ls4[0][m], qp, false);
                idct4_add(&c, &mut px, 8);
                idct4_add(&[v; 16], &mut px, 8);
                let mut c = [v; 64];
                scale_8x8(&mut c, &ls.ls8[0][m], qp);
                idct8_add(&c, &mut px, 8);
                idct8_add(&[v; 64], &mut px, 8);
                luma_dc_16x16(&mut [v; 16], ls.ls4[0][m][0], qp);
                chroma_dc_420(&mut [v; 4], ls.ls4[1][m][0], qp);
            }
        }
    }

    #[test]
    fn scaling_rounds_below_qp24() {
        let ls = LevelScale::flat();
        let mut c = [0i32; 16];
        c[1] = 1;
        // qP 0: (1 * 16*13 + 8) >> 4 = 13
        scale_4x4(&mut c, &ls.ls4[0][0], 0, false);
        assert_eq!(c[1], 13);
    }
}
