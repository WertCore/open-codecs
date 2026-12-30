//! Edges of the deblocking filter: as the SSE2 kernels in
//! [`crate::deblock`], but with fewer and wider steps. Lines a filter leaves
//! alone get a limit of 0 instead of being put back at the end.

use crate::deblock::Filter;
use std::arch::x86_64::*;

/// 16 samples from `p` and 16 from `q`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn two(p: *const u8, q: *const u8) -> __m256i {
    unsafe {
        let low = _mm256_castsi128_si256(_mm_loadu_si128(p.cast()));
        _mm256_inserti128_si256::<1>(low, _mm_loadu_si128(q.cast()))
    }
}

/// The quarters 0 and 2, then 1 and 3 of a register.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn split(v: __m256i) -> [__m128i; 2] {
    unsafe {
        let v = _mm256_permute4x64_epi64::<0b11_01_10_00>(v);
        [_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v)]
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn difference(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a)) }
}

/// Unsigned a >= b per byte.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn reaches(a: __m128i, b: __m128i) -> __m128i {
    unsafe { _mm_cmpeq_epi8(_mm_max_epu8(a, b), a) }
}

/// Lines that pass the sample test (8-460), if `on` is -1 there.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn test(
    [p1, p0, q0, q1]: [__m128i; 4],
    alpha: __m128i,
    beta: __m128i,
    on: __m128i,
) -> __m128i {
    unsafe {
        let sides = _mm_max_epu8(difference(p1, p0), difference(q1, q0));
        let not = _mm_or_si128(reaches(difference(p0, q0), alpha), reaches(sides, beta));
        _mm_andnot_si128(not, on)
    }
}

/// p0' and q0' of the bS < 4 filter (8-467 to 8-471). The difference may
/// saturate at 8 bits, as `tc` is at most 27.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn delta([p1, p0, q0, q1]: [__m128i; 4], tc: __m128i) -> (__m128i, __m128i) {
    unsafe {
        // (4 * (q0 - p0) + (p1 - q1) + 4) >> 3.
        let part = |inner: __m128i, outer: __m128i| {
            let inner = _mm_maddubs_epi16(inner, _mm_set1_epi16(-0x03fc));
            let outer = _mm_maddubs_epi16(outer, _mm_set1_epi16(-0x00ff));
            _mm_mulhrs_epi16(_mm_add_epi16(inner, outer), _mm_set1_epi16(1 << 12))
        };
        let d = _mm_packs_epi16(
            part(_mm_unpacklo_epi8(q0, p0), _mm_unpacklo_epi8(p1, q1)),
            part(_mm_unpackhi_epi8(q0, p0), _mm_unpackhi_epi8(p1, q1)),
        );
        let d = _mm_max_epi8(d, _mm_sub_epi8(_mm_setzero_si128(), tc));
        let d = _mm_min_epi8(d, tc);
        // Signed sums saturate where samples do once these are moved by 128.
        let middle = _mm_set1_epi8(-128);
        let (p0, q0) = (_mm_xor_si128(p0, middle), _mm_xor_si128(q0, middle));
        (
            _mm_xor_si128(_mm_adds_epi8(p0, d), middle),
            _mm_xor_si128(_mm_subs_epi8(q0, d), middle),
        )
    }
}

/// floor((a + b) / 2) per byte.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn floor_avg(a: __m128i, b: __m128i) -> __m128i {
    unsafe {
        let odd = _mm_and_si128(_mm_xor_si128(a, b), _mm_set1_epi8(1));
        _mm_sub_epi8(_mm_avg_epu8(a, b), odd)
    }
}

/// (2 * a + b + c + 2) >> 2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn smooth(a: __m128i, b: __m128i, c: __m128i) -> __m128i {
    unsafe { _mm_avg_epu8(a, floor_avg(b, c)) }
}

/// p1' of the bS < 4 filter (8-473): p1 moved towards the mean of p2 and the
/// rounded mean of p0 and q0, by `limit` at most.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn side(p2: __m128i, p1: __m128i, middle: __m128i, limit: __m128i) -> __m128i {
    unsafe {
        let to = _mm_max_epu8(floor_avg(p2, middle), _mm_subs_epu8(p1, limit));
        _mm_min_epu8(to, _mm_adds_epu8(p1, limit))
    }
}

/// The three samples on either side of the edge after the bS = 4 filter with
/// ap or aq set (8-475 to 8-477): [p0, q0], [p1, q1] and [p2, q2].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn strong(r: [__m128i; 8]) -> [[__m128i; 2]; 3] {
    unsafe {
        let [p3, p2, p1, p0, q0, q1, q2, q3] = r.map(|v| _mm256_cvtepu8_epi16(v));
        let add = |a: __m256i, b: __m256i| _mm256_add_epi16(a, b);
        let quarter = |v: __m256i| _mm256_mulhrs_epi16(v, _mm256_set1_epi16(1 << 13));
        let eighth = |v: __m256i| _mm256_mulhrs_epi16(v, _mm256_set1_epi16(1 << 12));
        let of = |p3: __m256i, p2: __m256i, p1: __m256i, q1: __m256i| {
            let three = add(add(p0, q0), p1);
            let four = add(three, p2);
            let outer = add(p3, p2);
            [
                eighth(add(add(three, four), q1)),
                quarter(four),
                eighth(add(add(outer, outer), four)),
            ]
        };
        let (p, q) = (of(p3, p2, p1, q1), of(q3, q2, q1, p1));
        [0, 1, 2].map(|k: usize| split(_mm256_packus_epi16(p[k], q[k])))
    }
}

/// The columns of 16 lines of 8 samples.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_columns(first: *const u8, s: usize) -> [__m128i; 8] {
    unsafe {
        // Lines k and k + 1, with k + 8 and k + 9 in the other half.
        let lines = |k: usize| {
            let line = |k: usize| two(first.add(k * s), first.add((k + 8) * s));
            _mm256_unpacklo_epi8(line(k), line(k + 1))
        };
        let (a, b, c, d) = (lines(0), lines(2), lines(4), lines(6));
        let (ab, cd) = (_mm256_unpacklo_epi16(a, b), _mm256_unpacklo_epi16(c, d));
        let [p3, p2] = split(_mm256_unpacklo_epi32(ab, cd));
        let [p1, p0] = split(_mm256_unpackhi_epi32(ab, cd));
        let (ab, cd) = (_mm256_unpackhi_epi16(a, b), _mm256_unpackhi_epi16(c, d));
        let [q0, q1] = split(_mm256_unpacklo_epi32(ab, cd));
        let [q2, q3] = split(_mm256_unpackhi_epi32(ab, cd));
        [p3, p2, p1, p0, q0, q1, q2, q3]
    }
}

/// The reverse of [`load_columns`].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_columns(first: *mut u8, s: usize, columns: [__m128i; 8]) {
    unsafe {
        // Lines from 0 and from 8 on in the low quarter of each half.
        let c = columns.map(|v| _mm256_permute4x64_epi64::<0x10>(_mm256_castsi128_si256(v)));
        let pair = |k: usize| _mm256_unpacklo_epi8(c[k], c[k + 1]);
        let (a, b, c, d) = (pair(0), pair(2), pair(4), pair(6));
        let (ab, cd) = (_mm256_unpacklo_epi16(a, b), _mm256_unpacklo_epi16(c, d));
        let (ef, gh) = (_mm256_unpackhi_epi16(a, b), _mm256_unpackhi_epi16(c, d));
        let lines = [
            _mm256_unpacklo_epi32(ab, cd),
            _mm256_unpackhi_epi32(ab, cd),
            _mm256_unpacklo_epi32(ef, gh),
            _mm256_unpackhi_epi32(ef, gh),
        ];
        for (k, v) in lines.into_iter().enumerate() {
            let halves = [_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v)];
            for (h, two) in halves.into_iter().enumerate() {
                let to = first.add((8 * h + 2 * k) * s);
                _mm_storel_epi64(to.cast(), two);
                _mm_storel_epi64(to.add(s).cast(), _mm_unpackhi_epi64(two, two));
            }
        }
    }
}

/// Filter 16 lines across a luma edge.
///
/// # Safety
/// The CPU has AVX2. `at` is the first sample after the edge, whose 16 lines
/// have 4 samples before and after it. If `V`, 12 samples after it are
/// readable.
#[target_feature(enable = "avx2")]
pub unsafe fn luma<const V: bool>(at: *mut u8, s: usize, f: &Filter<1>, bs4: bool) {
    unsafe {
        let first = if V { at.sub(4) } else { at.sub(4 * s) };
        let r = if V {
            load_columns(first, s)
        } else {
            [0, 1, 2, 3, 4, 5, 6, 7].map(|i: usize| _mm_loadu_si128(first.add(i * s).cast()))
        };
        let [p3, p2, p1, p0, q0, q1, q2, q3] = r;
        let near = [p1, p0, q0, q1];
        let splat = |v: u8| _mm_set1_epi8(v as i8);
        let ones = splat(255);
        let (alpha, beta) = (splat(f.alpha[0]), splat(f.beta[0]));
        let tc0 = _mm_cvtsi32_si128(i32::from_ne_bytes(f.tc0[0].map(|t| t as u8)));
        let segments = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        let tc0 = _mm_shuffle_epi8(tc0, segments);
        let on = if bs4 { ones } else { _mm_cmpgt_epi8(tc0, ones) };
        let on = test(near, alpha, beta, on);
        if _mm_testz_si128(on, on) != 0 {
            return;
        }
        // Lines with ap or aq set (8-464, 8-465).
        let ap = _mm_andnot_si128(reaches(difference(p2, p0), beta), on);
        let aq = _mm_andnot_si128(reaches(difference(q2, q0), beta), on);
        if bs4 {
            let small = reaches(difference(p0, q0), splat((f.alpha[0] >> 2) + 2));
            let (ap, aq) = (_mm_andnot_si128(small, ap), _mm_andnot_si128(small, aq));
            let sel = |m: __m128i, a: __m128i, b: __m128i| _mm_blendv_epi8(b, a, m);
            let mut r = r;
            r[3] = sel(on, smooth(p1, p0, q1), p0);
            r[4] = sel(on, smooth(q1, q0, p1), q0);
            if _mm_testz_si128(_mm_or_si128(ap, aq), ones) == 0 {
                let [p0q0, p1q1, p2q2] = strong([p3, p2, p1, p0, q0, q1, q2, q3]);
                r[1] = sel(ap, p2q2[0], p2);
                r[2] = sel(ap, p1q1[0], p1);
                r[3] = sel(ap, p0q0[0], r[3]);
                r[4] = sel(aq, p0q0[1], r[4]);
                r[5] = sel(aq, p1q1[1], q1);
                r[6] = sel(aq, p2q2[1], q2);
            }
            if V {
                store_columns(first, s, r);
            } else {
                for (i, &v) in r.iter().enumerate().take(7).skip(1) {
                    _mm_storeu_si128(first.add(i * s).cast(), v);
                }
            }
            return;
        }
        // Comparison masks are -1, so subtracting them counts.
        let limit = _mm_and_si128(tc0, on);
        let (np0, nq0) = delta(near, _mm_sub_epi8(_mm_sub_epi8(limit, ap), aq));
        let middle = _mm_avg_epu8(p0, q0);
        let p1 = side(p2, p1, middle, _mm_and_si128(limit, ap));
        let q1 = side(q2, q1, middle, _mm_and_si128(limit, aq));
        if V {
            let (p, q) = (
                [_mm_unpacklo_epi8(p1, np0), _mm_unpackhi_epi8(p1, np0)],
                [_mm_unpacklo_epi8(nq0, q1), _mm_unpackhi_epi8(nq0, q1)],
            );
            for i in 0..4 {
                let four = if i % 2 == 0 {
                    _mm_unpacklo_epi16(p[i / 2], q[i / 2])
                } else {
                    _mm_unpackhi_epi16(p[i / 2], q[i / 2])
                };
                let to = |k: usize| at.sub(2).add((4 * i + k) * s).cast::<i32>();
                to(0).write_unaligned(_mm_cvtsi128_si32(four));
                to(1).write_unaligned(_mm_extract_epi32::<1>(four));
                to(2).write_unaligned(_mm_extract_epi32::<2>(four));
                to(3).write_unaligned(_mm_extract_epi32::<3>(four));
            }
        } else {
            _mm_storeu_si128(at.sub(2 * s).cast(), p1);
            _mm_storeu_si128(at.sub(s).cast(), np0);
            _mm_storeu_si128(at.cast(), nq0);
            _mm_storeu_si128(at.add(s).cast(), q1);
        }
    }
}

/// Filter 8 lines across an edge in both chroma planes.
///
/// # Safety
/// The CPU has AVX2. `cb` and `cr` are the first samples after the edge,
/// whose 8 lines have 2 samples before and after it. If `V`, 14 samples after
/// it are readable.
#[target_feature(enable = "avx2")]
pub unsafe fn chroma<const V: bool>(cb: *mut u8, cr: *mut u8, s: usize, f: &Filter<2>, bs4: bool) {
    unsafe {
        let near = if V {
            let lines = |k: usize| {
                let line = |k: usize| two(cb.sub(2).add(k * s), cr.sub(2).add(k * s));
                _mm256_unpacklo_epi8(line(k), line(k + 1))
            };
            let a = _mm256_unpacklo_epi16(lines(0), lines(2));
            let b = _mm256_unpacklo_epi16(lines(4), lines(6));
            let [p1, p0] = split(_mm256_unpacklo_epi32(a, b));
            let [q0, q1] = split(_mm256_unpackhi_epi32(a, b));
            [p1, p0, q0, q1]
        } else {
            [0, 1, 2, 3].map(|i: usize| {
                let line = |p: *mut u8| _mm_loadl_epi64(p.sub(2 * s).add(i * s).cast());
                _mm_unpacklo_epi64(line(cb), line(cr))
            })
        };
        let both =
            |v: [u8; 2]| _mm_unpacklo_epi64(_mm_set1_epi8(v[0] as i8), _mm_set1_epi8(v[1] as i8));
        let ones = _mm_set1_epi8(-1);
        let tc0 = _mm_loadl_epi64(f.tc0.as_ptr().cast());
        let tc0 = _mm_unpacklo_epi8(tc0, tc0);
        let on = if bs4 { ones } else { _mm_cmpgt_epi8(tc0, ones) };
        let on = test(near, both(f.alpha), both(f.beta), on);
        if _mm_testz_si128(on, on) != 0 {
            return;
        }
        let [p1, p0, q0, q1] = near;
        let (p0, q0) = if bs4 {
            (
                _mm_blendv_epi8(p0, smooth(p1, p0, q1), on),
                _mm_blendv_epi8(q0, smooth(q1, q0, p1), on),
            )
        } else {
            delta(near, _mm_and_si128(_mm_sub_epi8(tc0, ones), on))
        };
        if V {
            for (p, v) in [
                (cb, _mm_unpacklo_epi8(p0, q0)),
                (cr, _mm_unpackhi_epi8(p0, q0)),
            ] {
                let to = |k: usize| p.sub(1).add(k * s).cast::<u16>();
                to(0).write_unaligned(_mm_extract_epi16::<0>(v) as u16);
                to(1).write_unaligned(_mm_extract_epi16::<1>(v) as u16);
                to(2).write_unaligned(_mm_extract_epi16::<2>(v) as u16);
                to(3).write_unaligned(_mm_extract_epi16::<3>(v) as u16);
                to(4).write_unaligned(_mm_extract_epi16::<4>(v) as u16);
                to(5).write_unaligned(_mm_extract_epi16::<5>(v) as u16);
                to(6).write_unaligned(_mm_extract_epi16::<6>(v) as u16);
                to(7).write_unaligned(_mm_extract_epi16::<7>(v) as u16);
            }
        } else {
            let store = |p: *mut u8, v: __m128i| _mm_storel_epi64(p.cast(), v);
            store(cb.sub(s), p0);
            store(cr.sub(s), _mm_unpackhi_epi64(p0, p0));
            store(cb, q0);
            store(cr, _mm_unpackhi_epi64(q0, q0));
        }
    }
}
