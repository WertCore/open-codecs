//! Interpolation and weighting with 32 byte registers. A register holds the
//! same 16 columns of two rows, one in each half, so that the instructions
//! that work within halves need no reordering after them.
//!
//! Every function here is compiled for AVX2, small ones too: intrinsics only
//! become instructions inside of such functions. Closures take that over from
//! the function around them.

use crate::inter::{Combine, Weight};
use std::arch::x86_64::*;

/// 16 samples from `p` and 16 from `s` further.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn two(p: *const u8, s: usize) -> __m256i {
    unsafe { halves(_mm_loadu_si128(p.cast()), p.add(s)) }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn halves(low: __m128i, high: *const u8) -> __m256i {
    unsafe {
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), _mm_loadu_si128(high.cast()))
    }
}

/// Two factors for pairs of samples.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn factors(a: i32, b: i32) -> __m256i {
    unsafe { _mm256_set1_epi16((a & 255 | b << 8) as i16) }
}

/// Unrounded 6-tap sums a - 5b + 20c + 20d - 5e + f of the pairs (a, b),
/// (c, d) and (e, f). The range -2550..=10710 fits 16 bits.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn tap(ab: __m256i, cd: __m256i, ef: __m256i) -> __m256i {
    unsafe {
        let outer = _mm256_add_epi16(
            _mm256_maddubs_epi16(ab, factors(1, -5)),
            _mm256_maddubs_epi16(ef, factors(-5, 1)),
        );
        _mm256_add_epi16(outer, _mm256_maddubs_epi16(cd, factors(20, 20)))
    }
}

/// Horizontal sums for the 8 samples from the third on in each half.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn across(v: __m256i) -> __m256i {
    unsafe {
        let pairs = |first: i64| {
            // Samples first + 0, 1, 1, 2, 2, 3, ... 7, 8.
            let low = 0x0403_0302_0201_0100 + first * 0x0101_0101_0101_0101;
            let high = low + 0x0404_0404_0404_0404;
            _mm256_shuffle_epi8(v, _mm256_setr_epi64x(low, high, low, high))
        };
        tap(pairs(0), pairs(2), pairs(4))
    }
}

/// Rounded, but not yet clipped half samples: (v + 16) >> 5.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn half(v: __m256i) -> __m256i {
    unsafe { _mm256_mulhrs_epi16(v, _mm256_set1_epi16(1 << 10)) }
}

/// Centre samples from six rows of horizontal sums (8-249, 8-250), before
/// they are clipped. The NEON kernel says why 16 bits do.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn centre(t: [__m256i; 6]) -> __m256i {
    unsafe {
        let a = _mm256_add_epi16(t[0], t[5]);
        let b = _mm256_add_epi16(t[1], t[4]);
        let c = _mm256_add_epi16(t[2], t[3]);
        let v = _mm256_srai_epi16::<2>(_mm256_sub_epi16(a, b));
        let v = _mm256_srai_epi16::<2>(_mm256_adds_epi16(_mm256_subs_epi16(v, b), c));
        _mm256_mulhrs_epi16(_mm256_add_epi16(v, c), _mm256_set1_epi16(1 << 9))
    }
}

/// Rows of two registers with one row each, clipped to bytes, as halves.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn join(first: __m256i, second: __m256i) -> __m256i {
    unsafe { _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(first, second)) }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load8(p: *const u8) -> __m128i {
    unsafe { _mm_loadl_epi64(p.cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load4(p: *const u8) -> __m128i {
    unsafe { _mm_cvtsi32_si128(p.cast::<i32>().read_unaligned()) }
}

/// Where the rows of a block of `W` columns go.
#[derive(Clone, Copy)]
struct Out<const W: usize> {
    p: *mut u8,
    stride: usize,
    h: usize,
    avg: bool,
}

impl<const W: usize> Out<W> {
    /// Store the low bytes of both halves of `pair(y)` as rows y and y + 1.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pairs(self, mut pair: impl FnMut(usize) -> __m256i) {
        unsafe {
            for y in (0..self.h).step_by(2) {
                let (p, q) = (
                    self.p.add(y * self.stride),
                    self.p.add((y + 1) * self.stride),
                );
                let mut v = pair(y);
                if self.avg {
                    let old = match W {
                        16 => two(p, self.stride),
                        8 => _mm256_set_m128i(load8(q), load8(p)),
                        _ => _mm256_set_m128i(load4(q), load4(p)),
                    };
                    v = _mm256_avg_epu8(v, old);
                }
                let (first, second) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
                for (p, row) in [(p, first), (q, second)] {
                    match W {
                        16 => _mm_storeu_si128(p.cast(), row),
                        8 => _mm_storel_epi64(p.cast(), row),
                        _ => p.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(row)),
                    }
                }
            }
        }
    }
}

/// Half samples between rows, two rows at a time.
struct Down<const W: usize> {
    /// First row not in `ab` and `cd`.
    p: *const u8,
    s: usize,
    ab: [__m256i; 2],
    cd: [__m256i; 2],
}

impl<const W: usize> Down<W> {
    /// For blocks whose top-left sample is at `p`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn new(p: *const u8, s: usize) -> Self {
        unsafe {
            let p = p.sub(2 * s);
            Down {
                p: p.add(4 * s),
                s,
                ab: Self::pairs(p, s),
                cd: Self::pairs(p.add(2 * s), s),
            }
        }
    }

    /// Rows 0 and 1 of `p` paired with the ones below them, 8 columns in
    /// each register.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pairs(p: *const u8, s: usize) -> [__m256i; 2] {
        unsafe {
            let (upper, lower) = (two(p, s), two(p.add(s), s));
            let first = _mm256_unpacklo_epi8(upper, lower);
            if W == 16 {
                [first, _mm256_unpackhi_epi8(upper, lower)]
            } else {
                [first; 2]
            }
        }
    }

    /// The next two rows.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn next(&mut self) -> __m256i {
        unsafe {
            let ef = Self::pairs(self.p, self.s);
            let sum = |k: usize| half(tap(self.ab[k], self.cd[k], ef[k]));
            let first = sum(0);
            let v = _mm256_packus_epi16(first, if W == 16 { sum(1) } else { first });
            self.p = self.p.add(2 * self.s);
            (self.ab, self.cd) = (self.cd, ef);
            v
        }
    }
}

/// Luma interpolation of `w` x `h` samples, `h` being even. See the NEON
/// kernel in [`crate::inter`] for how the positions are made up.
///
/// # Safety
/// The CPU has AVX2. `p` points at G of the block's top-left sample. Of each
/// of the rows 0..h, or -2..h+3 if `fy` is not 0, the bytes from 2 before the
/// block to 24 after it are readable. `out` has h rows of w bytes; w is 4, 8
/// or 16.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn luma(
    p: *const u8,
    s: usize,
    w: usize,
    h: usize,
    fx: usize,
    fy: usize,
    out: *mut u8,
    os: usize,
    avg: bool,
) {
    unsafe {
        match w {
            16 => luma_of::<16>(p, s, fx, fy, out, os, h, avg),
            8 => luma_of::<8>(p, s, fx, fy, out, os, h, avg),
            _ => luma_of::<4>(p, s, fx, fy, out, os, h, avg),
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn luma_of<const W: usize>(
    p: *const u8,
    s: usize,
    fx: usize,
    fy: usize,
    out: *mut u8,
    stride: usize,
    h: usize,
    avg: bool,
) {
    unsafe {
        let o = Out::<W> {
            p: out,
            stride,
            h,
            avg,
        };
        let at = |y: usize| p.add(y * s);
        let mean = |a: __m256i, b: __m256i| _mm256_avg_epu8(a, b);
        // Quarter samples average the two nearest: right of b and below h
        // they are the next column's or row's.
        let (right, down) = (fx / 2, fy / 2);
        // Rows from `p` on, and half samples between their columns.
        let whole = |p: *const u8| two(p, s);
        let beside = |p: *const u8| {
            let first = half(across(two(p.sub(2), s)));
            let second = if W == 16 {
                half(across(two(p.add(6), s)))
            } else {
                first
            };
            _mm256_packus_epi16(first, second)
        };
        match (fx, fy) {
            (0, 0) => o.pairs(|y| whole(at(y))),
            (2, 0) => o.pairs(|y| beside(at(y))),
            (_, 0) => o.pairs(|y| mean(beside(at(y)), whole(at(y).add(right)))),
            (0, 2) => {
                let mut v = Down::<W>::new(p, s);
                o.pairs(|_| v.next())
            }
            (0, _) => {
                let mut v = Down::<W>::new(p, s);
                o.pairs(|y| mean(v.next(), whole(at(y + down))))
            }
            (1 | 3, 1 | 3) => {
                let mut v = Down::<W>::new(p.add(right), s);
                o.pairs(|y| mean(v.next(), beside(at(y + down))))
            }
            _ => {
                let t = sums::<W>(p.sub(2 * s), s, h);
                let row = |y: usize| *t.get_unchecked(y);
                let six = |y: usize| centre([0, 1, 2, 3, 4, 5].map(|i| row(y + i)));
                let pack = |a: __m256i, b: __m256i| {
                    if W == 16 {
                        join(a, b)
                    } else {
                        _mm256_packus_epi16(a, a)
                    }
                };
                // The register of the row after y is only needed if it is
                // not the other half of the one of y.
                let j = |y: usize| {
                    let first = six(y);
                    pack(first, if W == 16 { six(y + 1) } else { first })
                };
                match (fx, fy) {
                    (2, 2) => o.pairs(j),
                    (2, _) => o.pairs(|y| {
                        let b = |y: usize| half(row(y + 2 + down));
                        mean(j(y), pack(b(y), b(y + 1)))
                    }),
                    _ => {
                        let mut v = Down::<W>::new(p.add(right), s);
                        o.pairs(|y| mean(j(y), v.next()))
                    }
                }
            }
        }
    }
}

/// Horizontal sums of h + 5 rows from `p` on. For 16 columns a register is
/// one row, for less it is a row and the next.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sums<const W: usize>(p: *const u8, s: usize, h: usize) -> [__m256i; 21] {
    unsafe {
        let mut t = [_mm256_setzero_si256(); 21];
        if W == 16 {
            for (y, t) in t[..h + 5].iter_mut().enumerate() {
                let p = p.add(y * s);
                *t = across(halves(_mm_loadu_si128(p.sub(2).cast()), p.add(6)));
            }
            return t;
        }
        // h is even, so the last register of h + 4 has an odd index. It does
        // not fit in with the others, which are two rows apart.
        let pair = |y: usize| across(two(p.add(y * s).sub(2), s));
        t[0] = pair(0);
        for y in (2..h + 4).step_by(2) {
            t[y] = pair(y);
            t[y - 1] = _mm256_permute2x128_si256::<0x21>(t[y - 2], t[y]);
        }
        t[h + 3] = pair(h + 3);
        t
    }
}

/// Chroma interpolation of `w` x `h` samples in both planes, `h` being even.
///
/// # Safety
/// The CPU has AVX2. `p` points at A of the top-left output; rows 0..h, and
/// row h if `fy` is not 0, have 16 readable bytes each. `out` has h rows of w
/// bytes; w is 2, 4 or 8.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn chroma(
    p: [*const u8; 2],
    s: usize,
    w: usize,
    h: usize,
    fx: i32,
    fy: i32,
    out: [*mut u8; 2],
    os: usize,
    avg: bool,
) {
    unsafe {
        let o = Both {
            p: out,
            stride: os,
            w,
            h,
            avg,
        };
        // Row y of Cb and of Cr.
        let row = |y: usize| halves(_mm_loadu_si128(p[0].add(y * s).cast()), p[1].add(y * s));
        if (fx, fy) == (0, 0) {
            o.pairs(|y| _mm256_unpacklo_epi64(row(y), row(y + 1)));
            return;
        }
        let beside = |y: usize| {
            const PAIRS: [i64; 2] = [0x0403_0302_0201_0100, 0x0807_0706_0605_0504];
            let [low, high] = PAIRS;
            _mm256_shuffle_epi8(row(y), _mm256_setr_epi64x(low, high, low, high))
        };
        // (v + 32) >> 6.
        let round = |v: __m256i| _mm256_mulhrs_epi16(v, _mm256_set1_epi16(1 << 9));
        let upper = factors((8 - fx) * (8 - fy), fx * (8 - fy));
        if fy == 0 {
            let one = |y: usize| round(_mm256_maddubs_epi16(beside(y), upper));
            o.pairs(|y| _mm256_packus_epi16(one(y), one(y + 1)));
            return;
        }
        let lower = factors((8 - fx) * fy, fx * fy);
        let mut last = beside(0);
        o.pairs(|y| {
            let (a, b, c) = (last, beside(y + 1), beside(y + 2));
            last = c;
            let one = |a: __m256i, b: __m256i| {
                let (a, b) = (
                    _mm256_maddubs_epi16(a, upper),
                    _mm256_maddubs_epi16(b, lower),
                );
                round(_mm256_add_epi16(a, b))
            };
            _mm256_packus_epi16(one(a, b), one(b, c))
        });
    }
}

/// Where the rows of a block go in both chroma planes.
#[derive(Clone, Copy)]
struct Both {
    p: [*mut u8; 2],
    stride: usize,
    w: usize,
    h: usize,
    avg: bool,
}

impl Both {
    /// Store the rows y and y + 1 that `pair(y)` gives, from bytes 0 and 8 on
    /// of the half of each plane.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pairs(self, pair: impl FnMut(usize) -> __m256i) {
        unsafe {
            // One loop per size, decided outside of it.
            match self.w {
                8 => self.pairs_of::<8>(pair),
                4 => self.pairs_of::<4>(pair),
                _ => self.pairs_of::<2>(pair),
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pairs_of<const W: usize>(self, mut pair: impl FnMut(usize) -> __m256i) {
        unsafe {
            for y in (0..self.h).step_by(2) {
                let v = pair(y);
                let planes = [_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v)];
                for (p, mut v) in self.p.into_iter().zip(planes) {
                    let p = p.add(y * self.stride);
                    let q = p.add(self.stride);
                    let load = |p: *mut u8| match W {
                        8 => load8(p),
                        4 => load4(p),
                        _ => _mm_cvtsi32_si128(p.cast::<u16>().read_unaligned() as i32),
                    };
                    if self.avg {
                        v = _mm_avg_epu8(v, _mm_unpacklo_epi64(load(p), load(q)));
                    }
                    let below = _mm_unpackhi_epi64(v, v);
                    for (p, v) in [(p, v), (q, below)] {
                        match W {
                            8 => _mm_storel_epi64(p.cast(), v),
                            4 => p.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(v)),
                            _ => p.cast::<u16>().write_unaligned(_mm_cvtsi128_si32(v) as u16),
                        }
                    }
                }
            }
        }
    }
}

/// Bytes a caller of [`combine`] needs in both blocks: their size rounded up
/// to whole registers.
pub fn combine_len(w: usize, h: usize) -> usize {
    (w * h).div_ceil(32) * 32
}

/// Combine blocks `a` and `b` of `w` x `h` samples (8.4.2.3).
///
/// # Safety
/// The CPU has AVX2. [`combine_len`] bytes of `a` and `b` are readable, at
/// most 256. `d` has h rows of w bytes; w is 2, 4, 8 or 16.
#[target_feature(enable = "avx2")]
pub unsafe fn combine(
    d: *mut u8,
    ds: usize,
    a: *const u8,
    b: *const u8,
    w: usize,
    h: usize,
    op: Combine,
) {
    unsafe {
        let mut block = [0u8; 256];
        // The weighted forms as ((a * wa + b * wb + round) >> shift) + off.
        let (wa, wb, round, shift, off) = match op {
            Combine::Average => {
                each(a, b, &mut block, w * h, |a, b| _mm256_avg_epu8(a, b));
                return spread(d, ds, &block, w, h);
            }
            Combine::Bi(w0, w1) => (
                w0.w,
                w1.w,
                1 << w0.log_wd,
                w0.log_wd + 1,
                (w0.o + w1.o + 1) >> 1,
            ),
            Combine::Uni(Weight { w, o, log_wd }) => (w, 0, (1 << log_wd) >> 1, log_wd, o),
        };
        let count = _mm_cvtsi64_si128(shift as i64);
        let byte = -128..=127;
        let most = 255 * (wa.max(0) + wb.max(0)) + round;
        let least = 255 * (wa.min(0) + wb.min(0));
        if byte.contains(&wa) && byte.contains(&wb) && most <= 32767 && least >= -32768 {
            let (weights, round) = (factors(wa, wb), _mm256_set1_epi16(round as i16));
            let off = _mm256_set1_epi16(off as i16);
            let weigh = |pairs: __m256i| {
                let v = _mm256_add_epi16(_mm256_maddubs_epi16(pairs, weights), round);
                _mm256_adds_epi16(_mm256_sra_epi16(v, count), off)
            };
            each(a, b, &mut block, w * h, |a, b| {
                _mm256_packus_epi16(
                    weigh(_mm256_unpacklo_epi8(a, b)),
                    weigh(_mm256_unpackhi_epi8(a, b)),
                )
            });
        } else {
            let weights = _mm256_set1_epi32(wa & 0xffff | wb << 16);
            let (round, off) = (_mm256_set1_epi32(round), _mm256_set1_epi32(off));
            let zero = _mm256_setzero_si256();
            let weigh = |pairs: __m256i| {
                let v = _mm256_add_epi32(_mm256_madd_epi16(pairs, weights), round);
                _mm256_add_epi32(_mm256_sra_epi32(v, count), off)
            };
            let eight = |pairs: __m256i| {
                _mm256_packs_epi32(
                    weigh(_mm256_unpacklo_epi8(pairs, zero)),
                    weigh(_mm256_unpackhi_epi8(pairs, zero)),
                )
            };
            each(a, b, &mut block, w * h, |a, b| {
                _mm256_packus_epi16(
                    eight(_mm256_unpacklo_epi8(a, b)),
                    eight(_mm256_unpackhi_epi8(a, b)),
                )
            });
        }
        spread(d, ds, &block, w, h);
    }
}

/// `f` of each 32 samples of `a` and `b`, until there are `len`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn each(
    a: *const u8,
    b: *const u8,
    to: &mut [u8; 256],
    len: usize,
    f: impl Fn(__m256i, __m256i) -> __m256i,
) {
    unsafe {
        for (at, to) in to.chunks_exact_mut(32).enumerate() {
            if at * 32 >= len {
                break;
            }
            let load = |p: *const u8| _mm256_loadu_si256(p.add(at * 32).cast());
            _mm256_storeu_si256(to.as_mut_ptr().cast(), f(load(a), load(b)));
        }
    }
}

/// Write rows of `w` samples `ds` apart.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn spread(d: *mut u8, ds: usize, block: &[u8; 256], w: usize, h: usize) {
    unsafe {
        macro_rules! rows {
            ($row:ty) => {
                for (y, row) in block.chunks_exact(w).take(h).enumerate() {
                    let row = row.as_ptr().cast::<$row>().read_unaligned();
                    d.add(y * ds).cast::<$row>().write_unaligned(row);
                }
            };
        }
        match w {
            16 => rows!(u128),
            8 => rows!(u64),
            4 => rows!(u32),
            _ => rows!(u16),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inter::{chroma_scalar, combine_block_scalar, luma_scalar, sse2, sse2_w};

    const STRIDE: usize = 48;

    fn rng(mut s: u32) -> impl FnMut() -> usize {
        move || {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (s >> 8) as usize
        }
    }

    /// Noise, black and white noise, or rows that give the largest and
    /// smallest sums the filter has.
    fn samples(kind: usize, r: &mut impl FnMut() -> usize) -> Vec<u8> {
        let mut data = vec![0; STRIDE * 32];
        for row in data.chunks_exact_mut(STRIDE) {
            let (phase, flip) = (r() % 3, r() % 2 == 0);
            for (x, v) in row.iter_mut().enumerate() {
                *v = match kind {
                    0 => r() as u8,
                    1 => 255 * (r() % 2) as u8,
                    _ => 255 * (((x + phase) % 3 == 0) == flip) as u8,
                };
            }
        }
        data
    }

    type Luma = unsafe fn(*const u8, usize, usize, usize, usize, usize, *mut u8, usize, bool);
    type Chroma =
        unsafe fn([*const u8; 2], usize, usize, usize, i32, i32, [*mut u8; 2], usize, bool);
    type Mix = unsafe fn(*mut u8, usize, *const u8, *const u8, usize, usize, Combine);

    /// The block `want` stored, or averaged with what was there.
    fn expect(old: &[u8], want: &[u8], (w, h): (usize, usize), avg: bool) -> Vec<u8> {
        let mut all = old.to_vec();
        for (i, v) in all.iter_mut().enumerate() {
            let (y, x) = (i / STRIDE, i % STRIDE);
            if x < w && y < h {
                let new = want[y * w + x];
                *v = if avg {
                    ((*v as u16 + new as u16 + 1) >> 1) as u8
                } else {
                    new
                };
            }
        }
        all
    }

    #[test]
    fn luma_matches_scalar() {
        let mut kernels: Vec<Luma> = vec![sse2::luma];
        if crate::avx2::tested("luma interpolation") {
            kernels.push(luma);
        }
        let mut r = rng(5);
        for round in 0..60 {
            let src = samples(round % 3, &mut r);
            let old = samples(0, &mut r);
            let base = 3 * STRIDE + 2 + r() % 4;
            for (w, h) in [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)] {
                for f in 0..32 {
                    let (fx, fy, avg) = (f % 4, f / 4 % 4, f >= 16);
                    let mut want = vec![0; w * h];
                    luma_scalar(&src, base, STRIDE, w, h, fx, fy, &mut want, w);
                    let want = expect(&old, &want, (w, h), avg);
                    for (k, kernel) in kernels.iter().enumerate() {
                        let mut out = old.clone();
                        // SAFETY: 32 rows of 48 samples hold the block, the
                        // three rows and 24 columns after it, and what is
                        // before `base`.
                        unsafe {
                            let src = src.as_ptr().add(base);
                            kernel(src, STRIDE, w, h, fx, fy, out.as_mut_ptr(), STRIDE, avg);
                        }
                        assert!(out == want, "{w}x{h} ({fx},{fy}) average {avg}, kernel {k}");
                    }
                }
            }
        }
    }

    #[test]
    fn chroma_matches_scalar() {
        let mut kernels: Vec<Chroma> = vec![sse2::chroma];
        if crate::avx2::tested("chroma interpolation") {
            kernels.push(chroma);
        }
        let mut r = rng(6);
        for round in 0..20 {
            let src = [0, 1].map(|_| samples(round % 2, &mut r));
            let old = [0, 1].map(|_| samples(0, &mut r));
            let base = r() % 16;
            for (w, h) in [(8, 8), (8, 4), (4, 8), (4, 4), (4, 2), (2, 4), (2, 2)] {
                for f in 0..128 {
                    let (fx, fy, avg) = (f % 8, f / 8 % 8, f >= 64);
                    let want = [0, 1].map(|c| {
                        let mut want = vec![0; w * h];
                        chroma_scalar(&src[c], base, STRIDE, w, h, fx, fy, &mut want, w);
                        expect(&old[c], &want, (w, h), avg)
                    });
                    for (k, kernel) in kernels.iter().enumerate() {
                        let mut out = old.clone();
                        // SAFETY: the planes have more rows than the block
                        // and 16 columns after `base`.
                        unsafe {
                            let src = [0, 1].map(|c: usize| src[c].as_ptr().add(base));
                            let [a, b] = &mut out;
                            let out = [a.as_mut_ptr(), b.as_mut_ptr()];
                            kernel(src, STRIDE, w, h, fx, fy, out, STRIDE, avg);
                        }
                        assert!(out == want, "{w}x{h} ({fx},{fy}) average {avg}, kernel {k}");
                    }
                }
            }
        }
    }

    #[test]
    fn combine_matches_scalar() {
        let mut kernels: Vec<Mix> = vec![sse2_w::combine];
        if crate::avx2::tested("weighted prediction") {
            kernels.push(combine);
        }
        let mut r = rng(7);
        for round in 0..20_000 {
            let [a, b, old] = [0, 0, 1].map(|k| samples(k * round % 2, &mut r));
            let (w, h) = [
                (16, 16),
                (16, 8),
                (8, 16),
                (8, 8),
                (8, 4),
                (4, 8),
                (4, 4),
                (4, 2),
            ]
            .into_iter()
            .chain([(2, 4), (2, 2)])
            .nth(r() % 10)
            .unwrap();
            let log_wd = (r() % 8) as u32;
            // Up to 128, which implicit weights reach; the ends more often.
            let mut any = |ends: [i32; 2]| match r() % 4 {
                0 => ends[r() % 2],
                _ => (r() % 256) as i32 - 128,
            };
            let mut weight = || Weight {
                w: any([-128, 128]),
                o: any([-128, 127]),
                log_wd,
            };
            let op = match round % 4 {
                0 => Combine::Average,
                1 => Combine::Uni(weight()),
                2 => Combine::Bi(weight(), weight()),
                _ => {
                    let w1 = weight().w.max(-64);
                    let of = |w| Weight { w, o: 0, log_wd: 5 };
                    Combine::Bi(of(64 - w1), of(w1))
                }
            };
            let mut want = old.clone();
            combine_block_scalar(&mut want, STRIDE, &a, &b, w, h, op);
            for (k, kernel) in kernels.iter().enumerate() {
                let mut out = old.clone();
                // SAFETY: all of them have more than 256 bytes and 16 rows.
                unsafe { kernel(out.as_mut_ptr(), STRIDE, a.as_ptr(), b.as_ptr(), w, h, op) };
                assert!(out == want, "{w}x{h} {op:?}, kernel {k}");
            }
        }
    }
}
