//! The inner loops of the video encoder, for samples of one byte or two.
//!
//! They are written once and give the same results on every CPU: with vectors
//! of [`oc_hevc::simd`], or as plain loops that compilers vectorise, which are
//! compiled a second time for AVX2.

use oc_hevc::mc::Predicted;
use oc_hevc::simd::{I16x8, I32x8};

/// Compiles `$body` a second time with AVX2, and picks the version at run time.
macro_rules! with_avx2 {
    ($(#[$meta:meta])* $vis:vis fn $name:ident / $body:ident / $avx2:ident
     $(<$t:ident: $bound:ident $(, const $n:ident: $nt:ty)?>)? ($($arg:ident: $ty:ty),* $(,)?) $(-> $out:ty)?) => {
        $(#[$meta])*
        #[inline]
        $vis fn $name$(<$t: $bound $(, const $n: $nt)?>)?($($arg: $ty),*) $(-> $out)? {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: the CPU has the feature.
                return unsafe { $avx2$(::<$t $(, $n)?>)?($($arg),*) };
            }
            $body$(::<$t $(, $n)?>)?($($arg),*)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn $avx2$(<$t: $bound $(, const $n: $nt)?>)?($($arg: $ty),*) $(-> $out)? {
            $body$(::<$t $(, $n)?>)?($($arg),*)
        }
    };
}

/// Samples of a picture: bytes, or 16-bit words of which ten bits are used.
pub trait Pixel: Predicted {
    /// The sum of absolute differences of a row of a multiple of 16 samples, up
    /// to 32.
    fn row_sad<const N: usize>(a: &[Self; N], b: &[Self; N]) -> u32;

    /// The sum of absolute differences of `w` by `h` samples: multiples of four, and
    /// at most 64 by 16.
    #[inline(always)]
    fn block_sad(a: &[Self], a_stride: usize, b: &[Self], b_stride: usize, w: usize, h: usize) -> u32 {
        let mut sum = 0;
        for (a, b) in a.chunks(a_stride).zip(b.chunks(b_stride)).take(h) {
            let (a, b) = (&a[..w], &b[..w]);
            macro_rules! parts {
                ($range:expr, $n:literal) => {
                    for (a, b) in a[$range].chunks_exact($n).zip(b[$range].chunks_exact($n)) {
                        sum += Self::row_sad::<$n>(a.try_into().unwrap(), b.try_into().unwrap());
                    }
                };
            }
            let whole = w / 16 * 16;
            parts!(..whole, 16);
            if whole < w {
                let eight = whole + (w - whole) / 8 * 8;
                parts!(whole..eight, 8);
                parts!(eight.., 4);
            }
        }
        sum
    }
}

/// Whether both have `h` rows of `w` samples.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn has_rows<T>(a: &[T], a_stride: usize, b: &[T], b_stride: usize, w: usize, h: usize) -> bool {
    h > 0 && (h - 1) * a_stride + w <= a.len() && (h - 1) * b_stride + w <= b.len()
}

impl Pixel for u8 {
    #[inline(always)]
    fn row_sad<const N: usize>(a: &[u8; N], b: &[u8; N]) -> u32 {
        #[cfg(target_arch = "aarch64")]
        if N % 16 == 0 {
            use std::arch::aarch64::*;
            // SAFETY: NEON is always there, and each load is of 16 bytes that
            // the arrays have.
            return unsafe {
                let mut sum = vdupq_n_u16(0);
                for x in (0..N).step_by(16) {
                    let apart = vabdq_u8(vld1q_u8(a.as_ptr().add(x)), vld1q_u8(b.as_ptr().add(x)));
                    sum = vpadalq_u8(sum, apart);
                }
                vaddlvq_u16(sum)
            };
        }
        // This becomes one instruction on x86_64.
        a.iter().zip(b).map(|(a, b)| a.abs_diff(*b) as u32).sum()
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn block_sad(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize, w: usize, h: usize) -> u32 {
        use std::arch::aarch64::*;
        assert!(w % 4 == 0 && w <= 64 && h <= 16 && has_rows(a, a_stride, b, b_stride, w, h));
        // SAFETY: NEON is always there, and all loads are within the rows that were
        // checked. A lane gets at most 510 for each of up to 64 parts.
        unsafe {
            let mut sum = vdupq_n_u16(0);
            for y in 0..h {
                let (a, b) = (a.as_ptr().add(y * a_stride), b.as_ptr().add(y * b_stride));
                let mut x = 0;
                while x + 16 <= w {
                    sum = vpadalq_u8(sum, vabdq_u8(vld1q_u8(a.add(x)), vld1q_u8(b.add(x))));
                    x += 16;
                }
                if x + 8 <= w {
                    sum = vabal_u8(sum, vld1_u8(a.add(x)), vld1_u8(b.add(x)));
                    x += 8;
                }
                if x < w {
                    let four = |p: *const u8| vcreate_u8((p as *const u32).read_unaligned() as u64);
                    sum = vabal_u8(sum, four(a.add(x)), four(b.add(x)));
                }
            }
            vaddlvq_u16(sum)
        }
    }
}

impl Pixel for u16 {
    #[inline(always)]
    fn row_sad<const N: usize>(a: &[u16; N], b: &[u16; N]) -> u32 {
        // 32 differences of ten bits fit into 16.
        a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).sum::<u16>() as u32
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn block_sad(a: &[u16], a_stride: usize, b: &[u16], b_stride: usize, w: usize, h: usize) -> u32 {
        use std::arch::aarch64::*;
        assert!(w % 4 == 0 && w <= 64 && h <= 16 && has_rows(a, a_stride, b, b_stride, w, h));
        // SAFETY: as for bytes.
        unsafe {
            let mut sum = vdupq_n_u32(0);
            for y in 0..h {
                let (a, b) = (a.as_ptr().add(y * a_stride), b.as_ptr().add(y * b_stride));
                let mut x = 0;
                while x + 8 <= w {
                    sum = vpadalq_u16(sum, vabdq_u16(vld1q_u16(a.add(x)), vld1q_u16(b.add(x))));
                    x += 8;
                }
                if x < w {
                    sum = vabal_u16(sum, vld1_u16(a.add(x)), vld1_u16(b.add(x)));
                }
            }
            vaddvq_u32(sum)
        }
    }
}

with_avx2! {
    /// The sum of absolute differences of `N` by `N` samples, or something larger
    /// than `limit` when that is.
    pub fn sad / sad_body / sad_avx2 <T: Pixel, const N: usize>(
        a: &[T], a_stride: usize, b: &[T], b_stride: usize, limit: u32,
    ) -> u32
}

#[inline(always)]
fn sad_body<T: Pixel, const N: usize>(a: &[T], a_stride: usize, b: &[T], b_stride: usize, limit: u32) -> u32 {
    let mut sum = 0;
    for y in (0..N).step_by(16) {
        sum += T::block_sad(&a[y * a_stride..], a_stride, &b[y * b_stride..], b_stride, N, N.min(16));
        if sum > limit {
            break;
        }
    }
    sum
}

with_avx2! {
    /// How far 16x16 samples are from their mean, in sum.
    pub fn activity / activity_body / activity_avx2 <T: Pixel>(from: &[T], stride: usize) -> u32
}

#[inline(always)]
fn activity_body<T: Pixel>(from: &[T], stride: usize) -> u32 {
    let row = |y: usize| -> &[T; 16] { from[y * stride..][..16].try_into().unwrap() };
    let mut sum = 0u32;
    for y in 0..16 {
        sum += row(y).iter().map(|v| v.wide()).sum::<u16>() as u32;
    }
    let mean = ((sum + 128) >> 8) as u16;
    let mut off = 0u32;
    for y in 0..16 {
        off += row(y).iter().map(|v| v.wide().abs_diff(mean)).sum::<u16>() as u32;
    }
    off
}

with_avx2! {
    /// `a - b` for `n` by `n` samples, and the sum of the absolute values.
    pub fn difference / difference_body / difference_avx2 <T: Pixel>(
        a: &[T], a_stride: usize, b: &[T], b_stride: usize, n: usize, out: &mut [i16; 1024],
    ) -> u32
}

#[inline(always)]
fn difference_body<T: Pixel>(
    a: &[T], a_stride: usize, b: &[T], b_stride: usize, n: usize, out: &mut [i16; 1024],
) -> u32 {
    #[inline(always)]
    fn of<T: Pixel, const N: usize>(
        a: &[T], a_stride: usize, b: &[T], b_stride: usize, out: &mut [i16; 1024],
    ) -> u32 {
        let mut sum = 0;
        for (y, out) in out.chunks_exact_mut(N).take(N).enumerate() {
            let out: &mut [i16; N] = out.try_into().unwrap();
            let a: &[T; N] = a[y * a_stride..][..N].try_into().unwrap();
            let b: &[T; N] = b[y * b_stride..][..N].try_into().unwrap();
            let mut row = 0u16;
            for x in 0..N {
                out[x] = a[x].wide() as i16 - b[x].wide() as i16;
                row += out[x].unsigned_abs();
            }
            sum += row as u32;
        }
        sum
    }
    match n {
        4 => of::<T, 4>(a, a_stride, b, b_stride, out),
        8 => of::<T, 8>(a, a_stride, b, b_stride, out),
        16 => of::<T, 16>(a, a_stride, b, b_stride, out),
        _ => of::<T, 32>(a, a_stride, b, b_stride, out),
    }
}

/// How coefficients become levels: `(|v| * scale + rounding) >> shift`.
#[derive(Clone, Copy)]
pub struct Quantizer {
    pub scale: u32,
    pub rounding: u32,
    pub shift: u32,
}

impl Quantizer {
    /// Whether nothing is left of a coefficient of this size.
    fn drops(&self, size: u64) -> bool {
        size * self.scale as u64 + (self.rounding as u64) < 1 << self.shift
    }
}

with_avx2! {
    /// Transforms and quantises `n` by `n` residual samples of `depth` bits, of
    /// which `sum` is the sum of the absolute values. Whether a level is not
    /// zero; without one, `out` has no meaning.
    pub fn transform_and_quantize / code_block / code_block_avx2 (
        residual: &[i16; 1024], n: usize, depth: u32, sum: u32, by: Quantizer, out: &mut [i16; 1024],
    ) -> bool
}

#[inline(always)]
fn code_block(
    residual: &[i16; 1024], n: usize, depth: u32, sum: u32, by: Quantizer, out: &mut [i16; 1024],
) -> bool {
    match n {
        4 => code::<4, true>(residual, depth, sum, by, out),
        8 => code::<8, true>(residual, depth, sum, by, out),
        16 => code::<16, true>(residual, depth, sum, by, out),
        _ => code::<32, true>(residual, depth, sum, by, out),
    }
}

with_avx2! {
    /// The coefficients of `n` by `n` residual samples of `depth` bits.
    pub fn transform / transform_body / transform_avx2 (
        residual: &[i16; 1024], n: usize, depth: u32, out: &mut [i16; 1024],
    )
}

#[inline(always)]
fn transform_body(residual: &[i16; 1024], n: usize, depth: u32, out: &mut [i16; 1024]) {
    let by = Quantizer { scale: 0, rounding: 0, shift: 0 };
    match n {
        4 => code::<4, false>(residual, depth, 0, by, out),
        8 => code::<8, false>(residual, depth, 0, by, out),
        16 => code::<16, false>(residual, depth, 0, by, out),
        _ => code::<32, false>(residual, depth, 0, by, out),
    };
}

/// The forward DCT, scaled as the inverse one expects it: the two passes divide
/// by 2^(2 log2(n) + 5) with eight bits.
///
/// Without `QUANTIZE`, the coefficients themselves are the result.
#[inline(always)]
fn code<const N: usize, const QUANTIZE: bool>(
    residual: &[i16; 1024], depth: u32, sum: u32, by: Quantizer, out: &mut [i16; 1024],
) -> bool {
    let log2 = N.trailing_zeros();
    // One bit less than usual is left after the first pass, for the sums of two
    // in the second one to fit into 16.
    let (first, second) = (log2 + depth - 8, log2 + 5);
    // No coefficient is larger than the sum allows: factors are at most 90.
    if QUANTIZE && by.drops((sum as u64 * 90 * 90) >> (first + second)) {
        return false;
    }
    if N == 4 {
        return four::<QUANTIZE>(residual, first, second, by, out);
    }
    let load = |from: &[i16], at: usize| I16x8::load(from[at..at + 8].try_into().unwrap());
    // Frequencies along rows, by columns; so the second pass is the same.
    let mut between = [[0i16; N]; N];
    let mut lines = [I16x8::splat(0); N];
    for x in (0..N).step_by(8) {
        let input: [I16x8; N] = std::array::from_fn(|y| load(residual, y * N + x));
        pass::<N>(&input, first, 1, &mut lines);
        for k in (0..N).step_by(8) {
            let turned = I16x8::transpose8(std::array::from_fn(|i| lines[k + i]));
            for (i, v) in turned.into_iter().enumerate() {
                v.store((&mut between[x + i][k..k + 8]).try_into().unwrap());
            }
        }
    }
    // `between[x][k]` is frequency k of column x. A frequency whose
    // coefficients are all too small is left out.
    let mut any = false;
    for k in (0..N).step_by(8) {
        let mut largest = [0u32; 8];
        for line in &between {
            let line: &[i16; 8] = line[k..k + 8].try_into().unwrap();
            for i in 0..8 {
                largest[i] += line[i].unsigned_abs() as u32;
            }
        }
        let largest = largest.into_iter().max().unwrap_or(0);
        if QUANTIZE && by.drops((largest as u64 * 90 + (1 << second)) >> second) {
            for row in out[k * N..].chunks_exact_mut(N).take(8) {
                row.fill(0);
            }
            continue;
        }
        let input: [I16x8; N] = std::array::from_fn(|x| load(&between[x], k));
        pass::<N>(&input, second, N / 2, &mut lines);
        for x in (0..N).step_by(8) {
            let turned = I16x8::transpose8(std::array::from_fn(|i| lines[x + i]));
            for (i, v) in turned.into_iter().enumerate() {
                v.store((&mut out[(k + i) * N + x..][..8]).try_into().unwrap());
            }
        }
        if QUANTIZE {
            any |= quantize(&mut out[k * N..(k + 8) * N], by);
        }
    }
    any
}

/// One pass of a DCT for eight columns at a time: frequency `k` in `out[k]`,
/// divided by `2^shift`.
///
/// Even frequencies are those of half the size, of the sums of the two halves of
/// the input, and odd ones only depend on the differences. This goes on down to
/// `last` sums, as long as those fit into 16 bits.
#[inline(always)]
fn pass<const N: usize>(input: &[I16x8; N], shift: u32, last: usize, out: &mut [I16x8; N]) {
    let factor = |k: usize, i: usize| I16x8::splat(BASIS[k * (32 / N)][i]);
    let weigh = |line: &[I16x8], k: usize| {
        let mut sum = I32x8::zero();
        for (i, pair) in line.chunks(2).enumerate() {
            sum = match pair {
                [a, b] => sum.add_products(*a, factor(k, 2 * i), *b, factor(k, 2 * i + 1)),
                _ => sum.add_product(pair[0], factor(k, 2 * i)),
            };
        }
        sum.round_shr_saturate(shift)
    };
    let mut line = *input;
    let (mut half, mut step) = (N / 2, 1);
    let mut left = N;
    while half >= last {
        let mut minus = [I16x8::splat(0); 16];
        for i in 0..half {
            let (a, b) = (line[i], line[2 * half - 1 - i]);
            line[i] = a.add(b);
            minus[i] = a.sub(b);
        }
        for k in (step..N).step_by(2 * step) {
            out[k] = weigh(&minus[..half], k);
        }
        left = half;
        half /= 2;
        step *= 2;
    }
    for k in (0..N).step_by(step) {
        out[k] = weigh(&line[..left], k);
    }
}

/// The factors of the 32 point transform in 16 bits.
static BASIS: [[i16; 32]; 32] = {
    let mut basis = [[0; 32]; 32];
    let mut i = 0;
    while i < 32 * 32 {
        basis[i / 32][i % 32] = oc_hevc::dct_table::DCT32[i / 32][i % 32] as i16;
        i += 1;
    }
    basis
};

#[inline(always)]
fn four<const QUANTIZE: bool>(
    residual: &[i16; 1024], first: u32, second: u32, by: Quantizer, out: &mut [i16; 1024],
) -> bool {
    let mut block: [[i32; 4]; 4] = std::array::from_fn(|y| std::array::from_fn(|x| residual[y * 4 + x] as i32));
    for shift in [first, second] {
        let mut turned = [[0; 4]; 4];
        for x in 0..4 {
            let [a, b, c, d] = std::array::from_fn(|y| block[y][x]);
            let (sum, inner, minus, less) = (a + d, b + c, a - d, b - c);
            let line = [
                64 * (sum + inner),
                83 * minus + 36 * less,
                64 * (sum - inner),
                36 * minus - 83 * less,
            ];
            turned[x] = line.map(|v| (v + (1 << shift >> 1)) >> shift);
        }
        block = turned;
    }
    for (to, v) in out.iter_mut().zip(block.into_iter().flatten()) {
        *to = v as i16;
    }
    QUANTIZE && quantize(&mut out[..16], by)
}

#[inline(always)]
fn quantize(values: &mut [i16], by: Quantizer) -> bool {
    let mut any = 0;
    for v in values {
        // Within 32 bits: a coefficient has 16, and the scale 15.
        let size = ((v.unsigned_abs() as u32 * by.scale + by.rounding) >> by.shift) as i16;
        let sign = *v >> 15;
        *v = (size ^ sign).wrapping_sub(sign);
        any |= size;
    }
    any != 0
}

pub(crate) use with_avx2;

#[cfg(test)]
mod tests {
    use super::*;

    /// Against the sums that define the transform.
    #[test]
    fn coefficients_are_those_of_the_definition() {
        let mut state = 3u32;
        for n in [4usize, 8, 16, 32] {
            for (depth, limit) in [(8, 255), (10, 1023)] {
                for flat in [false, true] {
                    let mut residual = [0i16; 1024];
                    for v in &mut residual[..n * n] {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        *v = if flat { limit } else { (state >> 8) as i32 % (limit + 1) } as i16;
                    }
                    let sum = residual[..n * n].iter().map(|v| v.unsigned_abs() as u32).sum();
                    let one = Quantizer { scale: 1 << 14, rounding: 0, shift: 14 };
                    let mut found = [0; 1024];
                    assert!(transform_and_quantize(&residual, n, depth, sum, one, &mut found));
                    let factor = |k: usize, i: usize| BASIS[k * 32 / n][i] as f64;
                    let scale = 2f64.powi(2 * n.trailing_zeros() as i32 + 5 + depth as i32 - 8);
                    for v in 0..n {
                        for u in 0..n {
                            let exact: f64 = (0..n * n)
                                .map(|i| residual[i] as f64 * factor(v, i / n) * factor(u, i % n))
                                .sum::<f64>() / scale;
                            let found = found[v * n + u] as f64;
                            assert!((exact - found).abs() < 5.0, "{n} {depth} {v} {u}: {exact} {found}");
                        }
                    }
                }
            }
        }
    }
}
