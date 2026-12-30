//! Inverse transforms (spec section 8.7) and the shared `Round2` helper
//! (section 4.6: `(x + (1 << (n - 1))) >> n` for `n > 0`).

use std::num::Wrapping;

/// `Round2(x, n)`: add the rounding bias and shift right.
#[inline]
pub(crate) fn round2(x: i32, n: u32) -> i32 {
    if n == 0 {
        x
    } else {
        (x + (1 << (n - 1))) >> n
    }
}

/// A value inside a transform. Those of a valid stream fit 32 bits (section
/// 8.7.2), and damaged ones may wrap around: they are clipped in the end.
type W = Wrapping<i32>;

fn round2w(x: W, n: u32) -> W {
    if n == 0 {
        x
    } else {
        (x + Wrapping(1 << (n - 1))) >> n as usize
    }
}

const COS64_LOOKUP: [i32; 33] = [
    16384, 16364, 16305, 16207, 16069, 15893, 15679, 15426, 15137, 14811, 14449, 14053, 13623,
    13160, 12665, 12140, 11585, 11003, 10394, 9760, 9102, 8423, 7723, 7005, 6270, 5520, 4756,
    3981, 3196, 2404, 1606, 804, 0,
];

fn cos64(angle: i32) -> W {
    let a = angle.rem_euclid(128);
    Wrapping(if a <= 32 {
        COS64_LOOKUP[a as usize]
    } else if a <= 64 {
        -COS64_LOOKUP[(64 - a) as usize]
    } else if a <= 96 {
        -COS64_LOOKUP[(a - 64) as usize]
    } else {
        COS64_LOOKUP[(128 - a) as usize]
    })
}

fn sin64(angle: i32) -> W {
    cos64(angle - 32)
}

fn brev(num_bits: u32, x: i32) -> i32 {
    let mut t = 0i32;
    for i in 0..num_bits {
        let bit = (x >> i) & 1;
        t += bit << (num_bits - 1 - i);
    }
    t
}

/// Butterfly rotation `B(a, b, angle, flip)` on the working array `t`.
fn butterfly(t: &mut [W], a: usize, b: usize, angle: i32, flip: bool) {
    let (x, y) = if angle.rem_euclid(64) == 16 || angle.rem_euclid(64) == 48 {
        // Equivalent two-multiplication form (section 8.7.1.1): identical
        // integer results because |cos| == |sin| at these angles.
        let (v, w) = if angle & 32 != 0 {
            (t[a] + t[b], -t[a] + t[b])
        } else {
            (t[a] - t[b], t[a] + t[b])
        };
        (v * cos64(angle), w * cos64(angle))
    } else {
        (
            t[a] * cos64(angle) - t[b] * sin64(angle),
            t[a] * sin64(angle) + t[b] * cos64(angle),
        )
    };
    t[a] = round2w(x, 14);
    t[b] = round2w(y, 14);
    if flip {
        t.swap(a, b);
    }
}

/// Hadamard rotation `H(a, b, flip)`.
fn hadamard(t: &mut [W], a: usize, b: usize, flip: bool) {
    if !flip {
        let (x, y) = (t[a], t[b]);
        t[a] = x + y;
        t[b] = x - y;
    } else {
        // H(a, b, 1) is H(b, a, 0).
        let (x, y) = (t[b], t[a]);
        t[b] = x + y;
        t[a] = x - y;
    }
}

/// `SB`: butterfly into the high-precision array `s`.
fn butterfly_s(t: &[W], s: &mut [W], a: usize, b: usize, angle: i32, flip: bool) {
    s[a] = t[a] * cos64(angle) - t[b] * sin64(angle);
    s[b] = t[a] * sin64(angle) + t[b] * cos64(angle);
    if flip {
        s.swap(a, b);
    }
}

/// `SH`: Hadamard rotation from `s` back into `t` with rounding.
fn hadamard_s(t: &mut [W], s: &[W], a: usize, b: usize) {
    t[a] = round2w(s[a] + s[b], 14);
    t[b] = round2w(s[a] - s[b], 14);
}

fn permute_bit_reverse(t: &mut [W], n: u32) {
    let mut copy_buf = [Wrapping(0i32); 32];
    copy_buf[..t.len()].copy_from_slice(t);
    let copy = &copy_buf[..t.len()];
    for (i, slot) in t.iter_mut().enumerate() {
        *slot = copy[brev(n, i as i32) as usize];
    }
}

/// Inverse DCT process (section 8.7.1.3) on a length-(1<<n) array that
/// has already been through the bit-reversal permutation.
fn inv_dct(t: &mut [W], n: u32) {
    let n0 = 1usize << n;
    let n1 = n0 >> 1;
    let n2 = n0 >> 2;
    let n3 = n0 >> 3;
    if n == 2 {
        butterfly(t, 0, 1, 16, true);
    } else {
        inv_dct(&mut t[..n1], n - 1);
    }
    for i in 0..n2 {
        let a = n1 + i;
        butterfly(t, a, n0 - 1 - i, 32 - brev(5, a as i32), false);
    }
    if n >= 3 {
        for i in 0..n3 {
            for j in 0..2 {
                hadamard(t, n1 + 4 * i + 2 * j, n1 + 1 + 4 * i + 2 * j, j != 0);
            }
        }
    }
    if n == 5 {
        for i in 0..2 {
            for j in 0..2 {
                butterfly(
                    t,
                    n0 - n as usize + 3 - n2 * j - 4 * i,
                    n1 + n as usize - 4 + n2 * j + 4 * i,
                    28 - 16 * i as i32 + 56 * j as i32,
                    true,
                );
            }
        }
        for i in 0..2 {
            for j in 0..4 {
                hadamard(
                    t,
                    n1 + n3 * j + i,
                    n1 + n2 - 5 + n3 * j - i,
                    j & 1 != 0,
                );
            }
        }
    }
    if n >= 4 {
        for i in 0..=(n == 5) as usize {
            for j in 0..2 {
                butterfly(
                    t,
                    n0 - n as usize + 2 - i - n2 * j,
                    n1 + n as usize - 3 + i + n2 * j,
                    (24 + 48 * j) as i32,
                    true,
                );
            }
        }
        for i in 0..=(2 * n as usize - 7) {
            for j in 0..2 {
                hadamard(
                    t,
                    n1 + n2 * j + i,
                    n1 + n2 - 1 + n2 * j - i,
                    j & 1 != 0,
                );
            }
        }
    }
    if n >= 3 {
        for i in 0..n3 {
            butterfly(t, n0 - n3 - 1 - i, n1 + n3 + i, 16, true);
        }
    }
    for i in 0..n1 {
        hadamard(t, i, n0 - 1 - i, false);
    }
}

fn adst_input_permutation(t: &mut [W], n: u32) {
    let n0 = 1usize << n;
    let n1 = n0 >> 1;
    let mut copy_buf = [Wrapping(0i32); 32];
    copy_buf[..t.len()].copy_from_slice(t);
    let copy = &copy_buf[..t.len()];
    for i in 0..n1 {
        t[2 * i] = copy[n0 - 1 - 2 * i];
        t[2 * i + 1] = copy[2 * i];
    }
}

fn adst_output_permutation(t: &mut [W], n: u32) {
    let mut copy_buf = [Wrapping(0i32); 32];
    copy_buf[..t.len()].copy_from_slice(t);
    let copy = &copy_buf[..t.len()];
    if n == 4 {
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..2 {
                    for d in 0..2 {
                        t[8 * a + 4 * b + 2 * c + d] =
                            copy[8 * (d ^ c) + 4 * (c ^ b) + 2 * (b ^ a) + a];
                    }
                }
            }
        }
    } else {
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..2 {
                    t[4 * a + 2 * b + c] = copy[4 * (c ^ b) + 2 * (b ^ a) + a];
                }
            }
        }
    }
}

fn inv_adst4(t: &mut [W]) {
    const S1: W = Wrapping(5283);
    const S2: W = Wrapping(9929);
    const S3: W = Wrapping(13377);
    const S4: W = Wrapping(15212);
    let s0 = S1 * t[0];
    let s1 = S2 * t[0];
    let s2 = S3 * t[1];
    let s3 = S4 * t[2];
    let s4 = S1 * t[2];
    let s5 = S2 * t[3];
    let s6 = S4 * t[3];
    let v = t[0] - t[2] + t[3];
    let s7 = S3 * v;
    let x0 = s0 + s3 + s5;
    let x1 = s1 - s4 - s6;
    let x2 = s7;
    let x3 = s2;
    t[0] = round2w(x0 + x3, 14);
    t[1] = round2w(x1 + x3, 14);
    t[2] = round2w(x2, 14);
    t[3] = round2w(x0 + x1 - x3, 14);
}

fn inv_adst8(t: &mut [W]) {
    adst_input_permutation(t, 3);
    let mut s = [Wrapping(0i32); 8];
    for i in 0..4 {
        butterfly_s(t, &mut s, 2 * i, 1 + 2 * i, 30 - 8 * i as i32, true);
    }
    for i in 0..4 {
        hadamard_s(t, &s, i, 4 + i);
    }
    for i in 0..2 {
        butterfly_s(t, &mut s, 4 + 3 * i, 5 + i, 24 - 16 * i as i32, true);
    }
    for i in 0..2 {
        hadamard_s(t, &s, 4 + i, 6 + i);
    }
    for i in 0..2 {
        hadamard(t, i, 2 + i, false);
    }
    for i in 0..2 {
        butterfly(t, 2 + 4 * i, 3 + 4 * i, 16, true);
    }
    adst_output_permutation(t, 3);
    for i in 0..4 {
        t[1 + 2 * i] = -t[1 + 2 * i];
    }
}

fn inv_adst16(t: &mut [W]) {
    adst_input_permutation(t, 4);
    let mut s = [Wrapping(0i32); 16];
    for i in 0..8 {
        butterfly_s(t, &mut s, 2 * i, 1 + 2 * i, 31 - 4 * i as i32, true);
    }
    for i in 0..8 {
        hadamard_s(t, &s, i, 8 + i);
    }
    for i in 0..4 {
        butterfly_s(t, &mut s, 8 + 2 * i, 9 + 2 * i, 28 - 16 * i as i32, true);
    }
    for i in 0..4 {
        hadamard_s(t, &s, 8 + i, 12 + i);
    }
    for i in 0..4 {
        hadamard(t, i, 4 + i, false);
    }
    for i in 0..2 {
        for j in 0..2 {
            butterfly_s(t, &mut s, 4 + 8 * i + 3 * j, 5 + 8 * i + j, 24 - 16 * j as i32, true);
        }
    }
    for i in 0..2 {
        for j in 0..2 {
            hadamard_s(t, &s, 4 + 8 * j + i, 6 + 8 * j + i);
        }
    }
    for i in 0..2 {
        for j in 0..2 {
            hadamard(t, 8 * j + i, 2 + 8 * j + i, false);
        }
    }
    for i in 0..2 {
        for j in 0..2 {
            butterfly(
                t,
                2 + 4 * j + 8 * i,
                3 + 4 * j + 8 * i,
                (48 + 64 * (i ^ j)) as i32,
                false,
            );
        }
    }
    adst_output_permutation(t, 4);
    for i in 0..2 {
        for j in 0..2 {
            let idx = 1 + 12 * j + 2 * i;
            t[idx] = -t[idx];
        }
    }
}

fn inv_adst(t: &mut [W], n: u32) {
    match n {
        2 => inv_adst4(t),
        3 => inv_adst8(t),
        _ => inv_adst16(t),
    }
}

/// Inverse Walsh-Hadamard transform (section 8.7.1.10) on 4 samples.
fn inv_wht(t: &mut [W; 4], shift: usize) {
    let mut a = t[0] >> shift;
    let mut c = t[1] >> shift;
    let mut d = t[2] >> shift;
    let mut b = t[3] >> shift;
    a += c;
    d -= b;
    let e = (a - d) >> 1;
    b = e - b;
    c = e - c;
    a -= b;
    d += c;
    *t = [a, b, c, d];
}

/// The 2D inverse transform (section 8.7.2) applied in place to a square
/// `n0 x n0` row-major block, where `n = log2(n0)`.
pub fn inverse_transform_2d(block: &mut [i32], n: u32, tx_type: usize, lossless: bool) {
    use crate::tables::{ADST_ADST, ADST_DCT, DCT_ADST};
    let n0 = 1usize << n;
    debug_assert_eq!(block.len(), n0 * n0);
    let mut row = [Wrapping(0i32); 32];
    // Row transforms.
    for i in 0..n0 {
        for (value, &coef) in row.iter_mut().zip(&block[i * n0..(i + 1) * n0]) {
            *value = Wrapping(coef);
        }
        if lossless {
            let mut t4 = [row[0], row[1], row[2], row[3]];
            inv_wht(&mut t4, 2);
            row[..4].copy_from_slice(&t4);
        } else if tx_type == crate::tables::DCT_DCT || tx_type == ADST_DCT {
            permute_bit_reverse(&mut row[..n0], n);
            inv_dct(&mut row[..n0], n);
        } else {
            inv_adst(&mut row[..n0], n);
        }
        for (coef, value) in block[i * n0..(i + 1) * n0].iter_mut().zip(&row) {
            *coef = value.0;
        }
    }
    // Column transforms.
    for j in 0..n0 {
        for i in 0..n0 {
            row[i] = Wrapping(block[i * n0 + j]);
        }
        if lossless {
            let mut t4 = [row[0], row[1], row[2], row[3]];
            inv_wht(&mut t4, 0);
            row[..4].copy_from_slice(&t4);
        } else if tx_type == crate::tables::DCT_DCT || tx_type == DCT_ADST {
            let _ = ADST_ADST;
            permute_bit_reverse(&mut row[..n0], n);
            inv_dct(&mut row[..n0], n);
        } else {
            inv_adst(&mut row[..n0], n);
        }
        for i in 0..n0 {
            block[i * n0 + j] = if lossless {
                row[i].0
            } else {
                round2w(row[i], (n + 2).min(6)).0
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brev_reverses_bits() {
        assert_eq!(brev(5, 0b00001), 0b10000);
        assert_eq!(brev(5, 0b10110), 0b01101);
        assert_eq!(brev(2, 1), 2);
    }

    #[test]
    fn cos64_known_angles() {
        assert_eq!(cos64(0).0, 16384);
        assert_eq!(cos64(32).0, 0);
        assert_eq!(cos64(16).0, 11585);
        assert_eq!(sin64(0).0, 0);
        assert_eq!(sin64(32).0, 16384);
    }

    #[test]
    fn wht_dc_spreads_evenly() {
        let mut t = [4, 0, 0, 0].map(Wrapping);
        inv_wht(&mut t, 0);
        assert_eq!(t, [2, 2, 2, 2].map(Wrapping));
    }

    #[test]
    fn inv_dct4_dc_only() {
        // A lone DC coefficient of 16 (pre-scaled by the dequantizer's
        // tx-size gain in real streams) through the 4-point inverse DCT:
        // permutation leaves [16,0,0,0]; the process must produce a
        // constant block (all rows equal by symmetry of the stages).
        let mut t = [16, 0, 0, 0].map(Wrapping);
        permute_bit_reverse(&mut t, 2);
        inv_dct(&mut t, 2);
        assert!(t.iter().all(|&v| v == t[0]), "constant output expected: {t:?}");
        assert!(t[0].0 > 0);
    }
}
