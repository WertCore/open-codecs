//! Inverse transforms (RFC 6386 sections 14.3 and 14.4): the 4x4
//! inverse Walsh-Hadamard transform for the Y2 DC block and the 4x4
//! inverse DCT, together with the dequantisation before (14.1) and
//! the addition to the prediction after it (14.5).

use crate::simd::Simd;

const COSPI8_SQRT2_MINUS_1: i32 = 20091;
const SINPI8_SQRT2: i32 = 35468;

/// Largest sum of the absolute coefficients of a block for which nothing in
/// the inverse DCT leaves 16 bits, not even what the second pass adds up before
/// it shifts. A pass multiplies by at most 1.31, so two
/// make no more than 1.71 times as much of it, plus rounding.
const MAX_SUM: u32 = 18_000;

/// Whether a block can go through [`add_pair`], given the sum of its absolute
/// levels, the larger of the factors, and the largest DC from a Y2 block.
/// What an encoder makes of 8-bit samples can.
pub fn fits(levels: u32, factor: i16, dc: u32) -> bool {
    levels * factor as u32 + dc <= MAX_SUM
}

/// A dequantised coefficient. The product is stored in 16 bits (section 14.1),
/// which cuts off what no 8-bit picture has.
#[inline(always)]
pub fn dequantise(level: i16, factor: i16) -> i16 {
    level.wrapping_mul(factor)
}

/// Inverse 4x4 Walsh-Hadamard transform (spec section 14.3) on
/// dequantised Y2 coefficients, producing per-subblock DC values. Each pass
/// stores its results in 16 bits.
pub fn iwht4x4(coeff: &[i16; 16]) -> [i16; 16] {
    let pass = |[a, b, c, d]: [i16; 4]| {
        let [a, b, c, d] = [a, b, c, d].map(i32::from);
        let (a1, b1, c1, d1) = (a + d, b + c, b - c, a - d);
        [a1 + b1, c1 + d1, a1 - b1, d1 - c1]
    };
    let mut tmp = [0; 16];
    for x in 0..4 {
        let col = pass([coeff[x], coeff[4 + x], coeff[8 + x], coeff[12 + x]]);
        for y in 0..4 {
            tmp[4 * y + x] = col[y] as i16;
        }
    }
    for row in tmp.chunks_exact_mut(4) {
        let out = pass([row[0], row[1], row[2], row[3]]);
        row.copy_from_slice(&out.map(|v| ((v + 3) >> 3) as i16));
    }
    tmp
}

/// One pass of the inverse DCT (spec section 14.4).
fn idct_pass(x: [i16; 4]) -> [i32; 4] {
    let [x0, x1, x2, x3] = x.map(i32::from);
    let sin = |x: i32| (x * SINPI8_SQRT2) >> 16;
    let cos = |x: i32| x + ((x * COSPI8_SQRT2_MINUS_1) >> 16);
    let (a1, b1) = (x0 + x2, x0 - x2);
    let c1 = sin(x1) - cos(x3);
    let d1 = cos(x1) + sin(x3);
    [a1 + d1, b1 + c1, b1 - c1, a1 - d1]
}

/// Inverse 4x4 DCT on dequantised coefficients of any size. Each pass stores
/// its results in 16 bits.
pub fn idct4x4(coeff: &[i16; 16]) -> [i16; 16] {
    let mut tmp = [0; 16];
    for x in 0..4 {
        let col = idct_pass([coeff[x], coeff[4 + x], coeff[8 + x], coeff[12 + x]]);
        for y in 0..4 {
            tmp[4 * y + x] = col[y] as i16;
        }
    }
    for row in tmp.chunks_exact_mut(4) {
        let out = idct_pass([row[0], row[1], row[2], row[3]]);
        row.copy_from_slice(&out.map(|v| ((v + 4) >> 3) as i16));
    }
    tmp
}

/// Adds the inverse DCT of one block, whatever its coefficients are.
#[cold]
#[inline(never)]
pub fn add_wide(coeff: &[i16; 16], dst: &mut [u8], at: usize, stride: usize) {
    let res = idct4x4(coeff);
    for y in 0..4 {
        let row = &mut dst[at + y * stride..][..4];
        for x in 0..4 {
            row[x] = (row[x] as i32 + res[4 * y + x] as i32).clamp(0, 255) as u8;
        }
    }
}

#[inline(always)]
fn pass<S: Simd>(x: [S::W; 4]) -> [S::W; 4] {
    let sin = |x| S::mul_35468(x);
    let cos = |x| S::add(x, S::mul_20091(x));
    let (a1, b1) = (S::add(x[0], x[2]), S::sub(x[0], x[2]));
    let c1 = S::sub(sin(x[1]), cos(x[3]));
    let d1 = S::add(cos(x[1]), sin(x[3]));
    [S::add(a1, d1), S::add(b1, c1), S::sub(b1, c1), S::sub(a1, d1)]
}

/// Transposes two 4x4 blocks that lie side by side.
#[inline(always)]
fn transpose<S: Simd>(rows: [S::W; 4]) -> [S::W; 4] {
    let [a, b, c, d] = rows.map(|v| S::bytes(v));
    let (ab0, ab1) = (S::zip_lo16(a, b), S::zip_hi16(a, b));
    let (cd0, cd1) = (S::zip_lo16(c, d), S::zip_hi16(c, d));
    let (first01, first23) = (S::zip_lo32(ab0, cd0), S::zip_hi32(ab0, cd0));
    let (second01, second23) = (S::zip_lo32(ab1, cd1), S::zip_hi32(ab1, cd1));
    [
        S::words(S::zip_lo64(first01, second01)),
        S::words(S::zip_hi64(first01, second01)),
        S::words(S::zip_lo64(first23, second23)),
        S::words(S::zip_hi64(first23, second23)),
    ]
}

/// The residual of two blocks that lie side by side, row by row.
#[inline(always)]
fn residual<S: Simd>([a01, a23, b01, b23]: [S::B; 4]) -> [S::W; 4] {
    let columns = pass::<S>([
        S::words(S::zip_lo64(a01, b01)),
        S::words(S::zip_hi64(a01, b01)),
        S::words(S::zip_lo64(a23, b23)),
        S::words(S::zip_hi64(a23, b23)),
    ]);
    transpose::<S>(pass::<S>(transpose::<S>(columns)).map(|v| S::eighth(v)))
}

/// Loads and dequantises a block. `factors` has the DC factor in front, and
/// the AC factor in all other places.
#[inline(always)]
fn dequantised<S: Simd>(levels: &[i16; 16], factors: &[i16; 8]) -> [S::B; 2] {
    // SAFETY: 16 levels and 8 factors.
    unsafe {
        let (first, ac) = (S::load_words(factors.as_ptr()), S::splat_word(factors[1]));
        let (a, b) = (S::load_words(levels.as_ptr()), S::load_words(levels.as_ptr().add(8)));
        [S::bytes(S::mul(a, first)), S::bytes(S::mul(b, ac))]
    }
}

/// Adds the inverse DCT of two blocks to the 8x4 samples at `at`. Both have to
/// pass [`fits`].
#[inline(always)]
pub fn add_pair<S: Simd>(
    levels: [&[i16; 16]; 2],
    factors: &[i16; 8],
    dst: &mut [u8],
    at: usize,
    stride: usize,
) {
    let [a01, a23] = dequantised::<S>(levels[0], factors);
    let [b01, b23] = dequantised::<S>(levels[1], factors);
    add_rows::<S, 8>(residual::<S>([a01, a23, b01, b23]), dst, at, stride);
}

/// The same for one block.
#[inline(always)]
pub fn add_block<S: Simd>(
    levels: &[i16; 16],
    factors: &[i16; 8],
    dst: &mut [u8],
    at: usize,
    stride: usize,
) {
    let [a01, a23] = dequantised::<S>(levels, factors);
    let none = S::splat(0);
    add_rows::<S, 4>(residual::<S>([a01, a23, none, none]), dst, at, stride);
}

/// The same for two blocks that have nothing but their DC coefficients, which
/// are dequantised.
#[inline(always)]
pub fn add_dc_pair<S: Simd>(dc: [i16; 2], dst: &mut [u8], at: usize, stride: usize) {
    let [a, b] = dc.map(dc_residual);
    let row = [a, a, a, a, b, b, b, b];
    // SAFETY: 8 words.
    let row = unsafe { S::load_words(row.as_ptr()) };
    add_rows::<S, 8>([row; 4], dst, at, stride);
}

#[inline(always)]
pub fn add_dc_block<S: Simd>(dc: i16, dst: &mut [u8], at: usize, stride: usize) {
    add_rows::<S, 4>([S::splat_word(dc_residual(dc)); 4], dst, at, stride);
}

fn dc_residual(dc: i16) -> i16 {
    ((dc as i32 + 4) >> 3) as i16
}

/// Adds the first `N` words, 4 or 8, of four rows.
#[inline(always)]
fn add_rows<S: Simd, const N: usize>(
    rows: [S::W; 4],
    dst: &mut [u8],
    at: usize,
    stride: usize,
) {
    let dst = &mut dst[at..at + 3 * stride + N];
    for (y, row) in rows.into_iter().enumerate() {
        // SAFETY: there are `N` bytes in each of the 4 rows.
        unsafe {
            let p = dst.as_mut_ptr().add(y * stride);
            if N == 8 {
                S::store8(p, S::add_words(S::load8(p), row));
            } else {
                S::store4(p, S::add_words(S::load4(p), row));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{Arrays, Native};

    #[test]
    fn zero_is_zero() {
        let c = [0; 16];
        assert_eq!(idct4x4(&c), c);
        assert_eq!(iwht4x4(&c), c);
    }

    #[test]
    fn idct_dc_only() {
        // DC coefficient 16: (16+4)>>3 = 2 per pixel.
        let mut c = [0; 16];
        c[0] = 16;
        assert_eq!(idct4x4(&c), [2; 16]);
    }

    #[test]
    fn idct_impulse_ac_column() {
        // Impulse [0,16,0,0] down a column: first (column) pass per
        // spec section 14.4 arithmetic:
        //   a1=0, b1=0, c1 = (16*35468)>>16 - 0 = 8,
        //   d1 = 16 + ((16*20091)>>16) + 0 = 20
        //   -> [20, 8, -8, -20].
        assert_eq!(idct_pass([0, 16, 0, 0]), [20, 8, -8, -20]);
    }

    #[test]
    fn wht_dc_only() {
        // DC impulse 8 at (0,0): both passes spread it uniformly;
        // final (8+3)>>3 = 1 everywhere.
        let mut c = [0; 16];
        c[0] = 8;
        assert_eq!(iwht4x4(&c), [1; 16]);
    }

    #[test]
    fn every_stage_is_stored_in_16_bits() {
        // 2114 * 157 = 331898 = 5 * 65536 + 4218.
        assert_eq!(dequantise(2114, 157), 4218);
        // The first pass gives 40000 - 65536 in all places of the column.
        let mut c = [0; 16];
        (c[0], c[8]) = (20000, 20000);
        assert_eq!(idct4x4(&c)[0], (-25536 + 4) >> 3);
        (c[0], c[8], c[12]) = (20000, 0, 20000);
        assert_eq!(iwht4x4(&c)[0], (-25536 + 3) >> 3);
        // The second pass adds up in more than 16 bits before it shifts.
        let mut c = [0; 16];
        (c[0], c[2]) = (20000, 20000);
        assert_eq!(idct4x4(&c)[0], 5000);
    }

    /// Blocks up to the limit of [`fits`], among them ones with all of it in
    /// one or two coefficients.
    #[test]
    fn pairs_match_the_transform_of_any_size() {
        let mut x = 7u32;
        let mut random = move |n: u32| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 12) % n
        };
        for round in 0..20_000 {
            let factors = [[1i16, 1], [157, 157], [4, 157], [90, 7]][round % 4];
            let mut levels = [[0i16; 16]; 2];
            for block in &mut levels {
                let mut left = MAX_SUM / factors[0].max(factors[1]) as u32;
                let most = [left, 9, left / 2, left / 16][random(4) as usize];
                for _ in 0..1 + random(24) {
                    let at = random(16) as usize;
                    if block[at] == 0 {
                        let level = random(most.min(left) + 1);
                        left -= level;
                        block[at] = if random(2) == 0 { level as i16 } else { -(level as i16) };
                    }
                }
            }
            let mut by = [factors[1]; 8];
            by[0] = factors[0];
            let before: Vec<u8> = (0..40).map(|_| random(256) as u8).collect();
            let mut expected = before.clone();
            let mut dc = [0; 2];
            for b in 0..2 {
                let mut coeff = [0; 16];
                for i in 0..16 {
                    coeff[i] = dequantise(levels[b][i], factors[(i > 0) as usize]);
                }
                dc[b] = coeff[0];
                add_wide(&coeff, &mut expected, 1 + 4 * b, 10);
            }
            let mut out = [before.clone(), before.clone(), before.clone(), before.clone()];
            let pair = [&levels[0], &levels[1]];
            add_pair::<Native>(pair, &by, &mut out[0], 1, 10);
            add_pair::<Arrays>(pair, &by, &mut out[1], 1, 10);
            for b in 0..2 {
                add_block::<Native>(pair[b], &by, &mut out[2], 1 + 4 * b, 10);
                add_block::<Arrays>(pair[b], &by, &mut out[3], 1 + 4 * b, 10);
            }
            assert!(out.iter().all(|out| *out == expected), "{levels:?} by {factors:?}");

            let mut expected = before.clone();
            for b in 0..2 {
                let mut coeff = [0; 16];
                coeff[0] = dc[b];
                add_wide(&coeff, &mut expected, 1 + 4 * b, 10);
            }
            let mut out = [before.clone(), before.clone(), before.clone(), before];
            add_dc_pair::<Native>(dc, &mut out[0], 1, 10);
            add_dc_pair::<Arrays>(dc, &mut out[1], 1, 10);
            for b in 0..2 {
                add_dc_block::<Native>(dc[b], &mut out[2], 1 + 4 * b, 10);
                add_dc_block::<Arrays>(dc[b], &mut out[3], 1 + 4 * b, 10);
            }
            assert!(out.iter().all(|out| *out == expected), "{dc:?}");
        }
    }
}
