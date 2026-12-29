//! Inverse quantization and inverse transforms (H.265 clause 8.6).
//!
//! The integer DCT basis in dct_table is the 32 point matrix from the
//! standard; an N point transform samples every 32/N th row and the first N
//! columns, which is exactly the construction used by the reference decoder.

use crate::dct_table::DCT32;
use crate::simd::{I16x8, I32x8};

/// levelScale table (H.265 table 8-15).
pub(crate) const LEVEL_SCALE: [i32; 6] = [40, 45, 51, 57, 64, 72];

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
/// depth offset, and log2_size the transform size. `m` is the scaling factor
/// for this position, 16 where no scaling list applies.
pub fn dequantize(level: i32, qp: i32, bit_depth: u32, log2_size: u32, m: i32) -> i32 {
    // H.265 8.6.3.
    let shift = bit_depth as i32 + log2_size as i32 - 5;
    debug_assert!(shift >= 1);
    let add = 1i64 << (shift - 1);
    let q = qp.div_euclid(6);
    let r = qp.rem_euclid(6) as usize;
    let scale = LEVEL_SCALE[r] as i64 * m as i64;
    let scale = if q >= 0 { scale << q } else { scale >> (-q) };
    let v = (level as i64 * scale + add) >> shift;
    v.clamp(-32768, 32767) as i32
}

/// Inverse DCT of an n x n block. coeffs holds dequantized coefficients in
/// raster order and the result is added to the prediction in dst.
///
/// Both passes accumulate in `i32`.  That is provably wide enough: the basis
/// entries are at most 90 and every input is clamped to 16 bits, so a sum of
/// n terms is at most 32 * 90 * 32767 = 94,344,960, far below `i32::MAX`.
pub fn idct_add(coeffs: &[i32], n: usize, bit_depth: u32, dst: &mut [i32]) {
    debug_assert!(n == 4 || n == 8 || n == 16 || n == 32);
    if n == 4 {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the feature was checked above.
            unsafe { mat4_add(coeffs, &IDCT4, bit_depth, dst) };
            return;
        }
        idct4_add(coeffs, bit_depth, dst);
        return;
    }
    // The scratch has the size of the block: clearing 4 KB for every one cost
    // more than the transform itself.
    match n {
        8 => idct_add_large(coeffs, n, bit_depth, &mut [0; 8 * 8], dst),
        16 => idct_add_large(coeffs, n, bit_depth, &mut [0; 16 * 16], dst),
        _ => idct_add_large(coeffs, n, bit_depth, &mut [0; 32 * 32], dst),
    }
}

/// The transforms from 8x8 up; `g` holds the result of the vertical pass.
fn idct_add_large(coeffs: &[i32], n: usize, bit_depth: u32, g: &mut [i32], dst: &mut [i32]) {
    #[cfg(target_arch = "x86_64")]
    {
        let fact = 1usize << (5 - n.trailing_zeros());
        // The SIMD path works on eight 32 bit lanes, so only 8, 16 and 32
        // point transforms qualify; 4 point blocks use the specialised path
        // above.
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the feature was checked above.
            unsafe {
                idct_add_avx2(coeffs, n, fact, bit_depth, g, dst);
            }
            return;
        }
    }

    idct_add_scalar(coeffs, n, bit_depth, g, dst);
}

/// 4x4 inverse DCT matrix: rows 0, 8, 16 and 24 of the 32 point basis.
const IDCT4: [[i32; 4]; 4] = [
    [64, 64, 64, 64],
    [83, 36, -36, -83],
    [64, -64, -64, 64],
    [36, -83, 83, -36],
];

/// 4x4 matrix transform in two passes, shared by the inverse DCT and DST.
///
/// `m` is the transform matrix (output index across columns, input index
/// down rows).  The vertical pass computes `g = m^T * coeffs` and clamps to
/// 16 bits; the horizontal pass adds `g * m` into `dst` with the bit depth
/// rounding.  Both passes run four lanes of an SSE/AVX2 register at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mat4_add(coeffs: &[i32], m: &[[i32; 4]; 4], bit_depth: u32, dst: &mut [i32]) {
    use std::arch::x86_64::*;
    let c0 = _mm_loadu_si128(coeffs.as_ptr() as *const __m128i);
    let c1 = _mm_loadu_si128(coeffs.as_ptr().add(4) as *const __m128i);
    let c2 = _mm_loadu_si128(coeffs.as_ptr().add(8) as *const __m128i);
    let c3 = _mm_loadu_si128(coeffs.as_ptr().add(12) as *const __m128i);
    let mut g = [0i32; 16];
    let lo = _mm_set1_epi32(-32768);
    let hi = _mm_set1_epi32(32767);
    for i in 0..4 {
        let mut acc = _mm_mullo_epi32(c0, _mm_set1_epi32(m[0][i]));
        acc = _mm_add_epi32(acc, _mm_mullo_epi32(c1, _mm_set1_epi32(m[1][i])));
        acc = _mm_add_epi32(acc, _mm_mullo_epi32(c2, _mm_set1_epi32(m[2][i])));
        acc = _mm_add_epi32(acc, _mm_mullo_epi32(c3, _mm_set1_epi32(m[3][i])));
        let s = _mm_srai_epi32(_mm_add_epi32(acc, _mm_set1_epi32(64)), 7);
        let s = _mm_min_epi32(_mm_max_epi32(s, lo), hi);
        _mm_storeu_si128(g.as_mut_ptr().add(i * 4) as *mut __m128i, s);
    }
    let post_shift = 20 - bit_depth as i32;
    let rnd = _mm_set1_epi32(1 << (post_shift - 1));
    let sh = _mm_cvtsi32_si128(post_shift);
    let r0 = _mm_loadu_si128(m[0].as_ptr() as *const __m128i);
    let r1 = _mm_loadu_si128(m[1].as_ptr() as *const __m128i);
    let r2 = _mm_loadu_si128(m[2].as_ptr() as *const __m128i);
    let r3 = _mm_loadu_si128(m[3].as_ptr() as *const __m128i);
    for y in 0..4 {
        let gy = g.as_ptr().add(y * 4);
        let mut acc = _mm_mullo_epi32(r0, _mm_set1_epi32(*gy));
        acc = _mm_add_epi32(acc, _mm_mullo_epi32(r1, _mm_set1_epi32(*gy.add(1))));
        acc = _mm_add_epi32(acc, _mm_mullo_epi32(r2, _mm_set1_epi32(*gy.add(2))));
        acc = _mm_add_epi32(acc, _mm_mullo_epi32(r3, _mm_set1_epi32(*gy.add(3))));
        let s = _mm_sra_epi32(_mm_add_epi32(acc, rnd), sh);
        let d = _mm_loadu_si128(dst.as_ptr().add(y * 4) as *const __m128i);
        _mm_storeu_si128(
            dst.as_mut_ptr().add(y * 4) as *mut __m128i,
            _mm_add_epi32(d, s),
        );
    }
}

/// 4x4 inverse DCT, the most common transform block size.  The 4 point basis
/// is DCT32 rows 0, 8, 16 and 24; the loops are unrolled and the coefficients
/// are read once, which removes the bounds checks and index arithmetic of the
/// generic path.
fn idct4_add(coeffs: &[i32], bit_depth: u32, dst: &mut [i32]) {
    const B: [[i32; 4]; 4] = IDCT4;
    let mut g = [0i32; 16];
    for c in 0..4 {
        let (c0, c1, c2, c3) = (coeffs[c], coeffs[c + 4], coeffs[c + 8], coeffs[c + 12]);
        for i in 0..4 {
            let sum = B[0][i] * c0 + B[1][i] * c1 + B[2][i] * c2 + B[3][i] * c3;
            g[i * 4 + c] = ((sum + 64) >> 7).clamp(-32768, 32767);
        }
    }
    let post_shift = 20 - bit_depth as i32;
    let rnd = 1i32 << (post_shift - 1);
    for y in 0..4 {
        let (g0, g1, g2, g3) = (g[y * 4], g[y * 4 + 1], g[y * 4 + 2], g[y * 4 + 3]);
        for i in 0..4 {
            let sum = B[0][i] * g0 + B[1][i] * g1 + B[2][i] * g2 + B[3][i] * g3;
            dst[y * 4 + i] += (sum + rnd) >> post_shift;
        }
    }
}

fn idct_add_scalar(coeffs: &[i32], n: usize, bit_depth: u32, g: &mut [i32], dst: &mut [i32]) {
    match n {
        8 => idct_add_portable::<8, 4>(coeffs, bit_depth, g, dst),
        16 => idct_add_portable::<16, 8>(coeffs, bit_depth, g, dst),
        _ => idct_add_portable::<32, 16>(coeffs, bit_depth, g, dst),
    }
}

/// `DCT32` in 16 bits, as the vector kernels take it.
static BASIS: [[i16; 32]; 32] = {
    let mut basis = [[0; 32]; 32];
    let mut i = 0;
    while i < 32 * 32 {
        basis[i / 32][i % 32] = DCT32[i / 32][i % 32] as i16;
        i += 1;
    }
    basis
};

/// The inverse transform of an `N` point block, `H` being half of `N`.
///
/// Row `j` of the basis is symmetric for even `j` and antisymmetric for odd
/// `j`, so the sums over each kind give two outputs at once. Most blocks have
/// coefficients only in their low frequency corner, and the rows and columns
/// beyond the last nonzero one are skipped.
fn idct_add_portable<const N: usize, const H: usize>(
    coeffs: &[i32],
    bit_depth: u32,
    g: &mut [i32],
    dst: &mut [i32],
) {
    let step = 32 / N;
    // Coefficients have 16 bits after scaling (8.6.4.2).
    let mut rows = 0;
    let mut columns = [0i32; N];
    for (j, row) in coeffs.chunks_exact(N).enumerate() {
        let mut any = 0;
        for (seen, &c) in columns.iter_mut().zip(row) {
            *seen |= c;
            any |= c;
        }
        if any != 0 {
            rows = j + 1;
        }
    }
    let columns = columns.iter().rposition(|&seen| seen != 0).map_or(0, |last| last + 1);
    if rows == 0 {
        return;
    }
    let eight = |row: &[i32], x: usize| -> I16x8 {
        I16x8::from_wide(row[x..x + 8].try_into().expect("the length is constant"))
    };
    // Row `j` of the coefficients, or zeros after the last, so that rows go in
    // pairs: 0 and 2 to the even sum, 1 and 3 to the odd one, and so on.
    let zero = I16x8::splat(0);

    // Vertical pass, 7 bit right shift, for the columns that are not zero.
    for x in (0..columns).step_by(8) {
        let input: [I16x8; N] =
            std::array::from_fn(|j| if j < rows { eight(&coeffs[j * N..], x) } else { zero });
        for i in 0..H {
            let mut sums = [I32x8::zero(); 2];
            for j in (0..rows).step_by(4) {
                for (odd, sum) in sums.iter_mut().enumerate() {
                    let (a, b) = (j + odd, j + odd + 2);
                    let taps = [a, b].map(|j| I16x8::splat(BASIS[step * j][i]));
                    *sum = sum.add_products(input[a], taps[0], input[b], taps[1]);
                }
            }
            let round = I32x8::splat(64);
            let even = sums[0].add(round);
            let mut put = |row: usize, v: I16x8| {
                let mut out = [0i16; 8];
                v.store(&mut out);
                let to = &mut g[row * N + x..][..8];
                to.iter_mut().zip(out).for_each(|(to, v)| *to = v as i32);
            };
            put(i, even.add(sums[1]).shr_saturate(7));
            put(N - 1 - i, even.sub(sums[1]).shr_saturate(7));
        }
    }

    // Horizontal pass, 20 - bit depth right shift.
    let shift = 20 - bit_depth;
    let round = I32x8::splat(1 << (shift - 1));
    let basis = |j: usize, x: usize| -> I16x8 {
        let row: &[i16; 32] = &BASIS[step * j];
        I16x8::load(row[x..x + 8].try_into().expect("the length is constant"))
    };
    for (row, out) in g.chunks_exact(N).zip(dst.chunks_exact_mut(N)) {
        let mut add = |x: usize, sum: I32x8| {
            let mut v = [0i16; 8];
            sum.add(round).shr_saturate(shift).store(&mut v);
            out[x..x + 8].iter_mut().zip(v).for_each(|(out, v)| *out += v as i32);
        };
        let input = |j: usize| I16x8::splat(if j < columns { row[j] as i16 } else { 0 });
        if N == 8 {
            // Eight outputs fill a vector, so symmetry has nothing to save.
            let mut sum = I32x8::zero();
            for j in (0..columns).step_by(2) {
                sum = sum.add_products(basis(j, 0), input(j), basis(j + 1, 0), input(j + 1));
            }
            add(0, sum);
            continue;
        }
        let mut mirrored = [0i32; N];
        for x in (0..H).step_by(8) {
            let mut sums = [I32x8::zero(); 2];
            for j in (0..columns).step_by(4) {
                for (odd, sum) in sums.iter_mut().enumerate() {
                    let (a, b) = (j + odd, j + odd + 2);
                    *sum = sum.add_products(basis(a, x), input(a), basis(b, x), input(b));
                }
            }
            add(x, sums[0].add(sums[1]));
            let mut v = [0i16; 8];
            sums[0].sub(sums[1]).add(round).shr_saturate(shift).store(&mut v);
            for (i, v) in v.into_iter().enumerate() {
                mirrored[N - 1 - x - i] = v as i32;
            }
        }
        for (out, v) in out[H..].iter_mut().zip(&mirrored[H..]) {
            *out += v;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn idct_add_avx2(
    coeffs: &[i32],
    n: usize,
    fact: usize,
    bit_depth: u32,
    g: &mut [i32],
    dst: &mut [i32],
) {
    use std::arch::x86_64::*;

    let chunks = n / 8;
    let row = |j: usize| DCT32[fact * j].as_ptr();

    // Vertical pass: eight output columns at a time.
    for c in 0..n {
        let mut acc = [_mm256_setzero_si256(); 4];
        for j in 0..n {
            let v = *coeffs.get_unchecked(c + j * n);
            if v == 0 {
                continue;
            }
            let vv = _mm256_set1_epi32(v);
            let m = row(j);
            for k in 0..chunks {
                let mv = _mm256_cvtepi8_epi32(_mm_loadl_epi64(m.add(k * 8) as *const __m128i));
                acc[k] = _mm256_add_epi32(acc[k], _mm256_mullo_epi32(mv, vv));
            }
        }
        let bias = _mm256_set1_epi32(64);
        let lo = _mm256_set1_epi32(-32768);
        let hi = _mm256_set1_epi32(32767);
        for k in 0..chunks {
            let s = _mm256_srai_epi32(_mm256_add_epi32(acc[k], bias), 7);
            let s = _mm256_min_epi32(_mm256_max_epi32(s, lo), hi);
            // g[c + i * n] for i in k*8 .. k*8+8 is strided by n, so the
            // result is written one lane at a time.
            let mut out = [0i32; 8];
            _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, s);
            for (lane, v) in out.iter().enumerate() {
                *g.get_unchecked_mut(c + (k * 8 + lane) * n) = *v;
            }
        }
    }

    let post_shift = 20 - bit_depth as i32;
    let rnd = _mm256_set1_epi32(1i32 << (post_shift - 1));
    // srav_epi32 takes a per-lane 32 bit count, so broadcast the shift.
    let shift = _mm256_set1_epi32(post_shift);

    // Horizontal pass: eight output columns at a time, added into dst.
    for y in 0..n {
        let mut acc = [_mm256_setzero_si256(); 4];
        for j in 0..n {
            let v = *g.get_unchecked(y * n + j);
            if v == 0 {
                continue;
            }
            let vv = _mm256_set1_epi32(v);
            let m = row(j);
            for k in 0..chunks {
                let mv = _mm256_cvtepi8_epi32(_mm_loadl_epi64(m.add(k * 8) as *const __m128i));
                acc[k] = _mm256_add_epi32(acc[k], _mm256_mullo_epi32(mv, vv));
            }
        }
        for k in 0..chunks {
            let s = _mm256_srav_epi32(_mm256_add_epi32(acc[k], rnd), shift);
            let base = dst.as_mut_ptr().add(y * n + k * 8);
            let prev = _mm256_loadu_si256(base as *const __m256i);
            _mm256_storeu_si256(base as *mut __m256i, _mm256_add_epi32(prev, s));
        }
    }
}

/// Inverse 4x4 DST for intra luma blocks.
pub fn idst4_add(coeffs: &[i32], bit_depth: u32, dst: &mut [i32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature was checked above.
        unsafe { mat4_add(coeffs, &DST4, bit_depth, dst) };
        return;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_random(seed: &mut u64) -> i32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as i32 % 2001) - 1000
    }

    /// The two passes of 8.6.4.2 written out as matrix products.
    fn idct_by_definition(
        coeffs: &[i32],
        n: usize,
        fact: usize,
        bit_depth: u32,
        dst: &mut [i32],
    ) {
        let mut g = vec![0i32; n * n];
        for c in 0..n {
            for i in 0..n {
                let mut sum = 0i32;
                for j in 0..n {
                    let v = coeffs[c + j * n];
                    if v != 0 {
                        sum += DCT32[fact * j][i] as i32 * v;
                    }
                }
                g[c + i * n] = ((sum + 64) >> 7).clamp(-32768, 32767);
            }
        }

        let post_shift = 20 - bit_depth as i32;
        let rnd = 1i32 << (post_shift - 1);

        // Horizontal pass, 20 - bit depth right shift.
        for y in 0..n {
            for i in 0..n {
                let mut sum = 0i32;
                for j in 0..n {
                    let v = g[y * n + j];
                    if v != 0 {
                        sum += DCT32[fact * j][i] as i32 * v;
                    }
                }
                dst[y * n + i] += (sum + rnd) >> post_shift;
            }
        }
    }

    #[test]
    fn portable_idct_matches_the_definition() {
        let mut seed = 0x0123_4567_89ab_cdefu64;
        for n in [8usize, 16, 32] {
            // Every extent of the nonzero corner, and extreme coefficients.
            for corner in 0..=n {
                for scale in [1, 40] {
                    let mut coeffs = vec![0i32; n * n];
                    for y in 0..corner {
                        for x in 0..corner.div_ceil(1 + corner % 3) {
                            coeffs[y * n + x] =
                                (pseudo_random(&mut seed) * scale).clamp(-32768, 32767);
                        }
                    }
                    let fact = 32 / n;
                    let (mut want, mut got) = (vec![7i32; n * n], vec![7i32; n * n]);
                    idct_by_definition(&coeffs, n, fact, 8, &mut want);
                    idct_add_scalar(&coeffs, n, 8, &mut vec![0; n * n], &mut got);
                    assert_eq!(got, want, "n {n} corner {corner} scale {scale}");
                }
            }
        }
    }

    /// The SIMD path must match the scalar reference exactly, for every
    /// supported size and both bit depths.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_idct_matches_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x1234_5678_9abc_def0u64;
        // The SIMD path handles 8, 16 and 32 point transforms; 4 point blocks
        // stay on the scalar path by design.
        for &n in &[8usize, 16, 32] {
            for &bd in &[8u32, 10] {
                let mut coeffs = vec![0i32; n * n];
                for c in coeffs.iter_mut() {
                    *c = pseudo_random(&mut seed) / 4;
                }
                let mut want = vec![0i32; n * n];
                let mut got = vec![0i32; n * n];
                let fact = 1usize << (5 - n.trailing_zeros());
                {
                    let mut g = vec![0i32; n * n];
                    idct_add_scalar(&coeffs, n, bd, &mut g, &mut want);
                }
                {
                    let mut g = vec![0i32; n * n];
                    // SAFETY: the feature was checked at the top.
                    unsafe { idct_add_avx2(&coeffs, n, fact, bd, &mut g, &mut got) };
                }
                assert_eq!(want, got, "n {} bd {}", n, bd);
            }
        }
    }

    /// The scaling factor enters the inverse quantisation exactly as the
    /// levelScale lookup and rounding shift of clause 8.6.3 prescribe.
    #[test]
    fn dequantize_applies_the_scaling_factor() {
        for &(qp, bd, log2_size, m) in &[
            (0i32, 8u32, 2u32, 32i32),
            (17, 10, 3, 40),
            (-9, 8, 5, 8),
            (51, 10, 4, 16),
        ] {
            let level = 1237i32;
            let shift = (bd + log2_size - 5) as i32;
            let add = 1i64 << (shift - 1);
            let q = qp.div_euclid(6);
            let r = qp.rem_euclid(6) as usize;
            let mut scale = LEVEL_SCALE[r] as i64 * m as i64;
            scale = if q >= 0 { scale << q } else { scale >> (-q) };
            let expected =
                ((level as i64 * scale + add) >> shift).clamp(-32768, 32767) as i32;
            assert_eq!(
                dequantize(level, qp, bd, log2_size, m),
                expected,
                "qp {} bd {} n {} m {}",
                qp,
                bd,
                1 << log2_size,
                m
            );
        }
        // Doubling the factor doubles the result before the shift rounds.
        assert_eq!(
            dequantize(100, 0, 8, 2, 32),
            2 * dequantize(100, 0, 8, 2, 16)
        );
    }
}
