//! Inverse transforms (AV1 specification section 7.13): the butterfly
//! functions, inverse DCT/ADST/identity/WHT, and the 2D transform block.

use crate::tables::COS128_LOOKUP;

/// `Round2(x, n)`.
#[inline]
pub fn round2(x: i32, n: u32) -> i32 {
    if n == 0 {
        x
    } else {
        (x + (1 << (n - 1))) >> n
    }
}

/// `Clip3(lo, hi, x)`.
#[inline]
pub fn clip3(lo: i32, hi: i32, x: i32) -> i32 {
    x.max(lo).min(hi)
}

/// `Round2Signed(x, n)`.
#[inline]
pub fn round2_signed(x: i32, n: u32) -> i32 {
    if x < 0 {
        -(((-x) + (1 << (n - 1))) >> n)
    } else {
        round2(x, n)
    }
}

/// `Clip1(x)` for 8-bit samples; the caller scales for other bit depths.
#[inline]
pub fn clip1(x: i32) -> i32 {
    clip3(0, 255, x)
}

/// `brev(numBits, x)`: bit-reversal of `numBits` bits of `x`.
fn brev(num_bits: u32, x: u32) -> u32 {
    let mut t = 0u32;
    for i in 0..num_bits {
        let bit = (x >> i) & 1;
        t += bit << (num_bits - 1 - i);
    }
    t
}

/// `cos128(angle)`.
fn cos128(angle: i32) -> i32 {
    let a2 = angle & 255;
    if a2 <= 64 {
        COS128_LOOKUP[a2 as usize]
    } else if a2 <= 128 {
        -COS128_LOOKUP[(128 - a2) as usize]
    } else if a2 <= 192 {
        -COS128_LOOKUP[(a2 - 128) as usize]
    } else {
        COS128_LOOKUP[(256 - a2) as usize]
    }
}

/// `sin128(angle) = cos128(angle - 64)`.
fn sin128(angle: i32) -> i32 {
    cos128(angle - 64)
}

/// `B(a, b, angle, flip, r)`.
fn b(t: &mut [i32], a: usize, bb: usize, angle: i32, flip: u8, _r: u32) {
    let x = t[a] * cos128(angle) - t[bb] * sin128(angle);
    let y = t[a] * sin128(angle) + t[bb] * cos128(angle);
    t[a] = round2(x, 12);
    t[bb] = round2(y, 12);
    if flip == 1 {
        t.swap(a, bb);
    }
}

fn h0(t: &mut [i32], a: usize, bb: usize, r: u32) {
    let x = t[a];
    let y = t[bb];
    let lo = -(1 << (r - 1));
    let hi = (1 << (r - 1)) - 1;
    t[a] = clip3(lo, hi, x + y);
    t[bb] = clip3(lo, hi, x - y);
}

/// `H(a, b, flip, r)`.
fn h(t: &mut [i32], a: usize, bb: usize, flip: u8, r: u32) {
    if flip == 1 {
        h0(t, bb, a, r);
    } else {
        h0(t, a, bb, r);
    }
}

/// Inverse DCT permutation (section 7.13.2.2).
fn dct_perm(t: &mut [i32], n: u32) {
    let n0 = 1usize << n;
    let mut copy = [0i32; 64];
    copy[..n0].copy_from_slice(&t[..n0]);
    for i in 0..n0 {
        t[i] = copy[brev(n, i as u32) as usize];
    }
}

/// Inverse DCT (section 7.13.2.3).
fn inv_dct(t: &mut [i32], n: u32, r: u32) {
    dct_perm(t, n);
    if n == 6 {
        for i in 0..16 {
            b(t, 32 + i, 63 - i, 63 - 4 * brev(4, i as u32) as i32, 0, r);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            b(t, 16 + i, 31 - i, 6 + ((brev(3, 7 - i as u32) as i32) << 3), 0, r);
        }
    }
    if n == 6 {
        for i in 0..16 {
            h(t, 32 + i * 2, 33 + i * 2, (i & 1) as u8, r);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            b(t, 8 + i, 15 - i, 12 + ((brev(2, 3 - i as u32) as i32) << 4), 0, r);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            h(t, 16 + 2 * i, 17 + 2 * i, (i & 1) as u8, r);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..2 {
                b(
                    t,
                    62 - i * 4 - j,
                    33 + i * 4 + j,
                    60 - 16 * brev(2, i as u32) as i32 + 64 * j as i32,
                    1,
                    r,
                );
            }
        }
    }
    if n >= 3 {
        for i in 0..2 {
            b(t, 4 + i, 7 - i, 56 - 32 * i as i32, 0, r);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            h(t, 8 + 2 * i, 9 + 2 * i, (i & 1) as u8, r);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..2 {
                b(
                    t,
                    30 - 4 * i - j,
                    17 + 4 * i + j,
                    24 + ((j as i32) << 6) + (((1 - i) as i32) << 5),
                    1,
                    r,
                );
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            for j in 0..2 {
                h(t, 32 + i * 4 + j, 35 + i * 4 - j, (i & 1) as u8, r);
            }
        }
    }
    for i in 0..2 {
        b(t, 2 * i, 2 * i + 1, 32 + 16 * i as i32, (1 - i) as u8, r);
    }
    if n >= 3 {
        for i in 0..2 {
            h(t, 4 + 2 * i, 5 + 2 * i, i as u8, r);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            b(t, 14 - i, 9 + i, 48 + 64 * i as i32, 1, r);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            for j in 0..2 {
                h(t, 16 + 4 * i + j, 19 + 4 * i - j, (i & 1) as u8, r);
            }
        }
    }
    if n == 6 {
        for i in 0..2 {
            for j in 0..4 {
                b(
                    t,
                    61 - i * 8 - j,
                    34 + i * 8 + j,
                    56 - i as i32 * 32 + ((j >> 1) as i32) * 64,
                    1,
                    r,
                );
            }
        }
    }
    for i in 0..2 {
        h(t, i, 3 - i, 0, r);
    }
    if n >= 3 {
        b(t, 6, 5, 32, 1, r);
    }
    if n >= 4 {
        for i in 0..2 {
            for j in 0..2 {
                h(t, 8 + 4 * i + j, 11 + 4 * i - j, i as u8, r);
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            b(t, 29 - i, 18 + i, 48 + ((i >> 1) as i32) * 64, 1, r);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..4 {
                h(t, 32 + 8 * i + j, 39 + 8 * i - j, (i & 1) as u8, r);
            }
        }
    }
    if n >= 3 {
        for i in 0..4 {
            h(t, i, 7 - i, 0, r);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            b(t, 13 - i, 10 + i, 32, 1, r);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..4 {
                h(t, 16 + i * 8 + j, 23 + i * 8 - j, i as u8, r);
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            b(t, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, 1, r);
        }
    }
    if n >= 4 {
        for i in 0..8 {
            h(t, i, 15 - i, 0, r);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            b(t, 27 - i, 20 + i, 32, 1, r);
        }
    }
    if n == 6 {
        for i in 0..8 {
            h(t, 32 + i, 47 - i, 0, r);
            h(t, 48 + i, 63 - i, 1, r);
        }
    }
    if n >= 5 {
        for i in 0..16 {
            h(t, i, 31 - i, 0, r);
        }
    }
    if n == 6 {
        for i in 0..8 {
            b(t, 55 - i, 40 + i, 32, 1, r);
        }
    }
    if n == 6 {
        for i in 0..32 {
            h(t, i, 63 - i, 0, r);
        }
    }
}

/// Inverse ADST input permutation (section 7.13.2.4).
fn adst_in_perm(t: &mut [i32], n: u32) {
    let n0 = 1usize << n;
    let mut copy = [0i32; 64];
    copy[..n0].copy_from_slice(&t[..n0]);
    for i in 0..n0 {
        let idx = if i & 1 == 1 { i - 1 } else { n0 - i - 1 };
        t[i] = copy[idx];
    }
}

/// Inverse ADST output permutation (section 7.13.2.5).
fn adst_out_perm(t: &mut [i32], n: u32) {
    let n0 = 1usize << n;
    let mut copy = [0i32; 64];
    copy[..n0].copy_from_slice(&t[..n0]);
    for i in 0..n0 {
        let a = (i >> 3) & 1;
        let bb = ((i >> 2) & 1) ^ ((i >> 3) & 1);
        let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
        let d = (i & 1) ^ ((i >> 1) & 1);
        let idx = ((d << 3) | (c << 2) | (bb << 1) | a) >> (4 - n);
        t[i] = if i & 1 == 1 { -copy[idx as usize] } else { copy[idx as usize] };
    }
}

const SINPI_1_9: i32 = 1321;
const SINPI_2_9: i32 = 2482;
const SINPI_3_9: i32 = 3344;
const SINPI_4_9: i32 = 3803;

/// Inverse ADST4 (section 7.13.2.6).
fn inv_adst4(t: &mut [i32; 4], r: u32) {
    let _ = r;
    let mut s = [0i32; 7];
    s[0] = SINPI_1_9 * t[0];
    s[1] = SINPI_2_9 * t[0];
    s[2] = SINPI_3_9 * t[1];
    s[3] = SINPI_4_9 * t[2];
    s[4] = SINPI_1_9 * t[2];
    s[5] = SINPI_2_9 * t[3];
    s[6] = SINPI_4_9 * t[3];
    let a7 = t[0] - t[2];
    let b7 = a7 + t[3];
    s[0] += s[3];
    s[1] -= s[4];
    s[3] = s[2];
    s[2] = SINPI_3_9 * b7;
    s[0] += s[5];
    s[1] -= s[6];
    let mut x = [0i32; 4];
    x[0] = s[0] + s[3];
    x[1] = s[1] + s[3];
    x[2] = s[2];
    x[3] = s[0] + s[1];
    x[3] -= s[3];
    for i in 0..4 {
        t[i] = round2(x[i], 12);
    }
}

/// Inverse ADST8 (section 7.13.2.7).
fn inv_adst8(t: &mut [i32], r: u32) {
    adst_in_perm(t, 3);
    for i in 0..4 {
        b(t, 2 * i, 2 * i + 1, 60 - 16 * i as i32, 1, r);
    }
    for i in 0..4 {
        h(t, i, 4 + i, 0, r);
    }
    for i in 0..2 {
        b(t, 4 + 3 * i, 5 + i, 48 - 32 * i as i32, 1, r);
    }
    for i in 0..2 {
        for j in 0..2 {
            h(t, 4 * j + i, 2 + 4 * j + i, 0, r);
        }
    }
    for i in 0..2 {
        b(t, 2 + 4 * i, 3 + 4 * i, 32, 1, r);
    }
    adst_out_perm(t, 3);
}

/// Inverse ADST16 (section 7.13.2.8).
fn inv_adst16(t: &mut [i32], r: u32) {
    adst_in_perm(t, 4);
    for i in 0..8 {
        b(t, 2 * i, 2 * i + 1, 62 - 8 * i as i32, 1, r);
    }
    for i in 0..8 {
        h(t, i, 8 + i, 0, r);
    }
    for i in 0..2 {
        b(t, 8 + 2 * i, 9 + 2 * i, 56 - 32 * i as i32, 1, r);
        b(t, 13 + 2 * i, 12 + 2 * i, 8 + 32 * i as i32, 1, r);
    }
    for i in 0..4 {
        for j in 0..2 {
            h(t, 8 * j + i, 4 + 8 * j + i, 0, r);
        }
    }
    for i in 0..2 {
        for j in 0..2 {
            b(t, 4 + 8 * j + 3 * i, 5 + 8 * j + i, 48 - 32 * i as i32, 1, r);
        }
    }
    for i in 0..2 {
        for j in 0..4 {
            h(t, 4 * j + i, 2 + 4 * j + i, 0, r);
        }
    }
    for i in 0..4 {
        b(t, 2 + 4 * i, 3 + 4 * i, 32, 1, r);
    }
    adst_out_perm(t, 4);
}

/// Inverse ADST (section 7.13.2.9).
fn inv_adst(t: &mut [i32], n: u32, r: u32) {
    match n {
        2 => {
            let mut a = [t[0], t[1], t[2], t[3]];
            inv_adst4(&mut a, r);
            t[..4].copy_from_slice(&a);
        }
        3 => inv_adst8(t, r),
        _ => inv_adst16(t, r),
    }
}

/// Inverse Walsh-Hadamard transform (section 7.13.2.10).
fn inv_wht(t: &mut [i32], shift: u32) {
    let mut a = t[0] >> shift;
    let mut c = t[1] >> shift;
    let mut d = t[2] >> shift;
    let mut bb = t[3] >> shift;
    a += c;
    d -= bb;
    let e = (a - d) >> 1;
    bb = e - bb;
    c = e - c;
    a -= bb;
    d += c;
    t[0] = a;
    t[1] = bb;
    t[2] = c;
    t[3] = d;
}

/// Inverse identity transform (section 7.13.2.15).
fn inv_identity(t: &mut [i32], n: u32) {
    let n0 = 1usize << n;
    match n {
        2 => {
            for i in 0..n0 {
                t[i] = round2(t[i] * 5793, 12);
            }
        }
        3 => {
            for i in 0..n0 {
                t[i] *= 2;
            }
        }
        4 => {
            for i in 0..n0 {
                t[i] = round2(t[i] * 11586, 12);
            }
        }
        _ => {
            for i in 0..n0 {
                t[i] *= 4;
            }
        }
    }
}

/// `Transform_Row_Shift`.
const TRANSFORM_ROW_SHIFT: [u32; 19] = [
    0, 1, 2, 2, 2, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2,
];

/// 1D transform dispatch for rows/columns.
fn inv_1d(t: &mut [i32], n: u32, r: u32, tx_type: usize, lossless: bool, row: bool) {
    if lossless {
        if row {
            inv_wht(t, 2);
        } else {
            inv_wht(t, 0);
        }
        return;
    }
    // Transform type constants.
    const DCT_DCT: usize = 0;
    const ADST_DCT: usize = 1;
    const DCT_ADST: usize = 2;
    const ADST_ADST: usize = 3;
    const FLIPADST_DCT: usize = 4;
    const DCT_FLIPADST: usize = 5;
    const FLIPADST_FLIPADST: usize = 6;
    const ADST_FLIPADST: usize = 7;
    const FLIPADST_ADST: usize = 8;
    const V_DCT: usize = 10;
    const H_DCT: usize = 11;
    const V_ADST: usize = 12;
    const H_ADST: usize = 13;
    const V_FLIPADST: usize = 14;
    const H_FLIPADST: usize = 15;

    let use_dct = if row {
        matches!(tx_type, DCT_DCT | ADST_DCT | FLIPADST_DCT | H_DCT)
    } else {
        matches!(tx_type, DCT_DCT | DCT_ADST | DCT_FLIPADST | V_DCT)
    };
    let use_adst = if row {
        matches!(
            tx_type,
            DCT_ADST
                | ADST_ADST
                | DCT_FLIPADST
                | FLIPADST_FLIPADST
                | ADST_FLIPADST
                | FLIPADST_ADST
                | H_ADST
                | H_FLIPADST
        )
    } else {
        matches!(
            tx_type,
            ADST_DCT
                | ADST_ADST
                | FLIPADST_DCT
                | FLIPADST_FLIPADST
                | ADST_FLIPADST
                | FLIPADST_ADST
                | V_ADST
                | V_FLIPADST
        )
    };
    if use_dct {
        inv_dct(t, n, r);
    } else if use_adst {
        inv_adst(t, n, r);
    } else {
        inv_identity(t, n);
    }
}

/// 2D inverse transform (section 7.13.3). `dequant` is a 64x64 row-major
/// buffer; the reconstructed residual is written to `residual` in the same
/// layout (only the [0..h][0..w] region is meaningful).
pub fn inv_2d(
    tx_sz: usize,
    tx_type: usize,
    lossless: bool,
    bit_depth: u8,
    dequant: &[[i32; 64]; 64],
    residual: &mut [[i32; 64]; 64],
) {
    use crate::geom::{tx_h_log2, tx_w_log2};
    let log2_w = tx_w_log2(tx_sz);
    let log2_h = tx_h_log2(tx_sz);
    let w = 1usize << log2_w;
    let h = 1usize << log2_h;
    let row_shift = if lossless {
        0
    } else {
        TRANSFORM_ROW_SHIFT[tx_sz]
    };
    let col_shift = if lossless { 0 } else { 4 };
    let row_clamp = bit_depth as i32 + 8;
    let col_clamp = (bit_depth as i32 + 6).max(16);

    let mut t = [0i32; 64];

    // Row transforms.
    for i in 0..h {
        for j in 0..w {
            t[j] = if i < 32 && j < 32 { dequant[i][j] } else { 0 };
        }
        if (log2_w as i32 - log2_h as i32).abs() == 1 {
            for j in 0..w {
                t[j] = round2(t[j] * 2896, 12);
            }
        }
        inv_1d(&mut t, log2_w as u32, row_clamp as u32, tx_type, lossless, true);
        for j in 0..w {
            residual[i][j] = round2(t[j], row_shift);
        }
    }
    // Clamp between row and column transforms.
    for i in 0..h {
        for j in 0..w {
            residual[i][j] = clip3(
                -(1 << (col_clamp - 1)),
                (1 << (col_clamp - 1)) - 1,
                residual[i][j],
            );
        }
    }
    // Column transforms.
    for j in 0..w {
        for i in 0..h {
            t[i] = residual[i][j];
        }
        inv_1d(&mut t, log2_h as u32, col_clamp as u32, tx_type, lossless, false);
        for i in 0..h {
            residual[i][j] = round2(t[i], col_shift);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round2_matches_definition() {
        assert_eq!(round2(5, 0), 5);
        assert_eq!(round2(5, 1), 3);
        assert_eq!(round2(-5, 1), -2);
        assert_eq!(round2(7, 2), 2);
    }

    #[test]
    fn wht_is_its_own_inverse() {
        // The WHT with shift 0 is an involution.
        let mut t = [1i32, 2, 3, 4];
        inv_wht(&mut t, 0);
        inv_wht(&mut t, 0);
        assert_eq!(t, [1, 2, 3, 4]);
    }

    #[test]
    fn dct_dc_only_runs() {
        // Just check the transform runs without panicking for a DC-only input.
        let mut t = [0i32; 64];
        t[0] = 64;
        inv_dct(&mut t, 2, 8);
        assert_eq!(t.len(), 64);
    }
}