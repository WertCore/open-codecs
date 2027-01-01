//! SSE2, which x86_64 promises, and AVX2 on top of it.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::Simd;

#[derive(Clone, Copy)]
pub struct Sse2;

/// The same, for code that is compiled for AVX2. Only that may use it.
#[derive(Clone, Copy)]
pub struct Avx2;

/// Whether the CPU has AVX2 and the bit instructions that came with it.
pub fn avx2_available() -> bool {
    std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("lzcnt")
}

type V = __m128i;

/// Functions that are one expression of intrinsics.
macro_rules! ops {
    ($($(#[$meta:meta])* fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty = $body:expr;)*) => {
        $(
            $(#[$meta])*
            #[inline(always)]
            fn $name($($arg: $ty),*) -> $ret {
                // SAFETY: the module is only there if the target has SSE2,
                // and `Avx2` is only used where there is AVX2.
                unsafe { $body }
            }
        )*
    };
}

ops! {
    fn zero() -> V = _mm_setzero_si128();
    fn lo(v: V) -> V = _mm_unpacklo_epi8(v, _mm_setzero_si128());
    fn hi(v: V) -> V = _mm_unpackhi_epi8(v, _mm_setzero_si128());
    /// Half the bytes as words with a sign, times 256.
    fn high_lo(v: V) -> V = _mm_unpacklo_epi8(_mm_setzero_si128(), v);
    fn high_hi(v: V) -> V = _mm_unpackhi_epi8(_mm_setzero_si128(), v);
    fn times(v: V, by: u8) -> V = _mm_mullo_epi16(v, _mm_set1_epi16(by as i16));
    /// `(a + b + 64) >> 7` where only the sum may not fit.
    fn finish(a: V, b: V) -> V = {
        let sum = _mm_adds_epi16(_mm_adds_epi16(a, b), _mm_set1_epi16(64));
        _mm_srai_epi16::<7>(sum)
    };
    fn six(r: [V; 6], t: &[u8; 6]) -> V = {
        let a = _mm_add_epi16(times(r[2], t[2]), times(r[0], t[0]));
        let a = _mm_sub_epi16(_mm_sub_epi16(a, times(r[1], t[1])), times(r[4], t[4]));
        finish(a, _mm_add_epi16(times(r[3], t[3]), times(r[5], t[5])))
    };
    fn four(r: [V; 4], t: &[u8; 4]) -> V = {
        let a = _mm_sub_epi16(times(r[1], t[1]), times(r[0], t[0]));
        finish(_mm_sub_epi16(a, times(r[3], t[3])), times(r[2], t[2]))
    };
    fn two(a: V, b: V, t: u8) -> V = {
        let sum = _mm_add_epi16(times(a, 128 - t), times(b, t));
        _mm_srli_epi16::<7>(_mm_add_epi16(sum, _mm_set1_epi16(64)))
    };
}

impl Simd for Sse2 {
    type B = V;
    type W = V;

    #[inline(always)]
    unsafe fn load16(p: *const u8) -> V {
        _mm_loadu_si128(p.cast())
    }
    #[inline(always)]
    unsafe fn load8(p: *const u8) -> V {
        _mm_loadl_epi64(p.cast())
    }
    #[inline(always)]
    unsafe fn load4(p: *const u8) -> V {
        _mm_cvtsi32_si128(p.cast::<i32>().read_unaligned())
    }
    #[inline(always)]
    unsafe fn store16(p: *mut u8, v: V) {
        _mm_storeu_si128(p.cast(), v)
    }
    #[inline(always)]
    unsafe fn store8(p: *mut u8, v: V) {
        _mm_storel_epi64(p.cast(), v)
    }
    #[inline(always)]
    unsafe fn store4(p: *mut u8, v: V) {
        p.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(v))
    }
    #[inline(always)]
    unsafe fn store4x4(p: [*mut u8; 4], v: V) {
        Self::store4(p[0], v);
        Self::store4(p[1], _mm_shuffle_epi32::<1>(v));
        Self::store4(p[2], _mm_shuffle_epi32::<2>(v));
        Self::store4(p[3], _mm_shuffle_epi32::<3>(v));
    }
    #[inline(always)]
    unsafe fn load_words(p: *const i16) -> V {
        _mm_loadu_si128(p.cast())
    }

    ops! {
        fn splat(v: u8) -> V = _mm_set1_epi8(v as i8);
        fn and(a: V, b: V) -> V = _mm_and_si128(a, b);
        fn xor(a: V, b: V) -> V = _mm_xor_si128(a, b);
        fn and_not(a: V, b: V) -> V = _mm_andnot_si128(b, a);
        fn max(a: V, b: V) -> V = _mm_max_epu8(a, b);
        fn at_most(a: V, b: V) -> V = _mm_cmpeq_epi8(_mm_min_epu8(a, b), a);
        fn distance(a: V, b: V) -> V = _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a));
        fn twice_and_half(a: V, b: V) -> V = {
            let half = _mm_and_si128(_mm_srli_epi16::<1>(b), _mm_set1_epi8(127));
            _mm_adds_epu8(_mm_adds_epu8(a, a), half)
        };
        fn add_i8(a: V, b: V) -> V = _mm_adds_epi8(a, b);
        fn sub_i8(a: V, b: V) -> V = _mm_subs_epi8(a, b);
        fn eighth_i8(v: V) -> V =
            _mm_packs_epi16(_mm_srai_epi16::<11>(high_lo(v)), _mm_srai_epi16::<11>(high_hi(v)));
        // Bytes without a sign can be averaged, rounding up.
        fn half_up_i8(v: V) -> V = {
            let sign = _mm_set1_epi8(-128);
            let half = _mm_avg_epu8(_mm_xor_si128(v, sign), _mm_set1_epi8(-128));
            _mm_xor_si128(half, sign)
        };
        fn ninths(v: V) -> [V; 3] = {
            let nine = _mm_set1_epi16(9 * 256);
            // The upper half of the product is that of the word times 9.
            let (lo, hi) = (_mm_mulhi_epi16(high_lo(v), nine), _mm_mulhi_epi16(high_hi(v), nine));
            let round = _mm_set1_epi16(63);
            let (l1, h1) = (_mm_add_epi16(lo, round), _mm_add_epi16(hi, round));
            let (l2, h2) = (_mm_add_epi16(l1, lo), _mm_add_epi16(h1, hi));
            let (l3, h3) = (_mm_add_epi16(l2, lo), _mm_add_epi16(h2, hi));
            [(l3, h3), (l2, h2), (l1, h1)]
                .map(|(l, h)| _mm_packs_epi16(_mm_srai_epi16::<7>(l), _mm_srai_epi16::<7>(h)))
        };

        fn zip_lo(a: V, b: V) -> V = _mm_unpacklo_epi8(a, b);
        fn zip_hi(a: V, b: V) -> V = _mm_unpackhi_epi8(a, b);
        fn zip_lo16(a: V, b: V) -> V = _mm_unpacklo_epi16(a, b);
        fn zip_hi16(a: V, b: V) -> V = _mm_unpackhi_epi16(a, b);
        fn zip_lo32(a: V, b: V) -> V = _mm_unpacklo_epi32(a, b);
        fn zip_hi32(a: V, b: V) -> V = _mm_unpackhi_epi32(a, b);
        fn zip_lo64(a: V, b: V) -> V = _mm_unpacklo_epi64(a, b);
        fn zip_hi64(a: V, b: V) -> V = _mm_unpackhi_epi64(a, b);

        fn words(v: V) -> V = v;
        fn bytes(v: V) -> V = v;
        fn splat_word(v: i16) -> V = _mm_set1_epi16(v);
        fn add(a: V, b: V) -> V = _mm_add_epi16(a, b);
        fn sub(a: V, b: V) -> V = _mm_sub_epi16(a, b);
        fn mul(a: V, b: V) -> V = _mm_mullo_epi16(a, b);
        // The factor is negative as a word, which takes away `v` once.
        fn mul_35468(v: V) -> V =
            _mm_add_epi16(_mm_mulhi_epi16(v, _mm_set1_epi16(35468u16 as i16)), v);
        fn mul_20091(v: V) -> V = _mm_mulhi_epi16(v, _mm_set1_epi16(20091));
        fn eighth(v: V) -> V = _mm_srai_epi16::<3>(_mm_add_epi16(v, _mm_set1_epi16(4)));
        fn add_words(a: V, b: V) -> V = _mm_packus_epi16(_mm_add_epi16(lo(a), b), zero());

        fn six_taps(r: [V; 6], t: &[u8; 6]) -> V =
            _mm_packus_epi16(six(r.map(|v| lo(v)), t), six(r.map(|v| hi(v)), t));
        fn six_taps_lo(r: [V; 6], t: &[u8; 6]) -> V =
            _mm_packus_epi16(six(r.map(|v| lo(v)), t), zero());
        fn four_taps(r: [V; 4], t: &[u8; 4]) -> V =
            _mm_packus_epi16(four(r.map(|v| lo(v)), t), four(r.map(|v| hi(v)), t));
        fn four_taps_lo(r: [V; 4], t: &[u8; 4]) -> V =
            _mm_packus_epi16(four(r.map(|v| lo(v)), t), zero());
        fn blend(r: [V; 2], t: u8) -> V =
            _mm_packus_epi16(two(lo(r[0]), lo(r[1]), t), two(hi(r[0]), hi(r[1]), t));
    }
}

/// Two rows of samples in turn, and two taps to multiply them with.
macro_rules! pairs {
    ($a:expr, $b:expr) => {{
        let (lo, hi) = (_mm_unpacklo_epi8($a, $b), _mm_unpackhi_epi8($a, $b));
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
    }};
}
macro_rules! two_taps {
    ($set:ident, $a:expr, $b:expr) => {
        $set(($a as i8 as u8 as u16 | ($b as i8 as u8 as u16) << 8) as i16)
    };
}

macro_rules! same_as_sse2 {
    ($(fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)*) => {
        $(
            #[inline(always)]
            fn $name($($arg: $ty),*) -> $ret {
                Sse2::$name($($arg),*)
            }
        )*
    };
}

impl Simd for Avx2 {
    type B = V;
    type W = V;

    #[inline(always)]
    unsafe fn load16(p: *const u8) -> V {
        Sse2::load16(p)
    }
    #[inline(always)]
    unsafe fn load8(p: *const u8) -> V {
        Sse2::load8(p)
    }
    #[inline(always)]
    unsafe fn load4(p: *const u8) -> V {
        Sse2::load4(p)
    }
    #[inline(always)]
    unsafe fn store16(p: *mut u8, v: V) {
        Sse2::store16(p, v)
    }
    #[inline(always)]
    unsafe fn store8(p: *mut u8, v: V) {
        Sse2::store8(p, v)
    }
    #[inline(always)]
    unsafe fn store4(p: *mut u8, v: V) {
        Sse2::store4(p, v)
    }
    #[inline(always)]
    unsafe fn store4x4(p: [*mut u8; 4], v: V) {
        Sse2::store4x4(p, v)
    }
    #[inline(always)]
    unsafe fn load_words(p: *const i16) -> V {
        Sse2::load_words(p)
    }

    same_as_sse2! {
        fn splat(v: u8) -> V;
        fn and(a: V, b: V) -> V;
        fn xor(a: V, b: V) -> V;
        fn and_not(a: V, b: V) -> V;
        fn max(a: V, b: V) -> V;
        fn at_most(a: V, b: V) -> V;
        fn distance(a: V, b: V) -> V;
        fn twice_and_half(a: V, b: V) -> V;
        fn add_i8(a: V, b: V) -> V;
        fn sub_i8(a: V, b: V) -> V;
        fn eighth_i8(v: V) -> V;
        fn half_up_i8(v: V) -> V;
        fn ninths(v: V) -> [V; 3];
        fn zip_lo(a: V, b: V) -> V;
        fn zip_hi(a: V, b: V) -> V;
        fn zip_lo16(a: V, b: V) -> V;
        fn zip_hi16(a: V, b: V) -> V;
        fn zip_lo32(a: V, b: V) -> V;
        fn zip_hi32(a: V, b: V) -> V;
        fn zip_lo64(a: V, b: V) -> V;
        fn zip_hi64(a: V, b: V) -> V;
        fn words(v: V) -> V;
        fn bytes(v: V) -> V;
        fn splat_word(v: i16) -> V;
        fn add(a: V, b: V) -> V;
        fn sub(a: V, b: V) -> V;
        fn mul(a: V, b: V) -> V;
        fn mul_35468(v: V) -> V;
        fn mul_20091(v: V) -> V;
        fn eighth(v: V) -> V;
        fn add_words(a: V, b: V) -> V;
    }

    ops! {
        fn six_taps(r: [V; 6], t: &[u8; 6]) -> V = {
            let a = _mm256_maddubs_epi16(pairs!(r[2], r[1]), two_taps!(_mm256_set1_epi16, t[2], -(t[1] as i8)));
            let b = _mm256_maddubs_epi16(pairs!(r[3], r[4]), two_taps!(_mm256_set1_epi16, t[3], -(t[4] as i8)));
            let c = _mm256_maddubs_epi16(pairs!(r[0], r[5]), two_taps!(_mm256_set1_epi16, t[0], t[5]));
            let sum = _mm256_adds_epi16(_mm256_adds_epi16(_mm256_add_epi16(a, c), b), _mm256_set1_epi16(64));
            let sum = _mm256_srai_epi16::<7>(sum);
            _mm_packus_epi16(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum))
        };
        fn six_taps_lo(r: [V; 6], t: &[u8; 6]) -> V = {
            let a = _mm_maddubs_epi16(_mm_unpacklo_epi8(r[2], r[1]), two_taps!(_mm_set1_epi16, t[2], -(t[1] as i8)));
            let b = _mm_maddubs_epi16(_mm_unpacklo_epi8(r[3], r[4]), two_taps!(_mm_set1_epi16, t[3], -(t[4] as i8)));
            let c = _mm_maddubs_epi16(_mm_unpacklo_epi8(r[0], r[5]), two_taps!(_mm_set1_epi16, t[0], t[5]));
            _mm_packus_epi16(finish(_mm_add_epi16(a, c), b), zero())
        };
        fn four_taps(r: [V; 4], t: &[u8; 4]) -> V = {
            let a = _mm256_maddubs_epi16(pairs!(r[1], r[0]), two_taps!(_mm256_set1_epi16, t[1], -(t[0] as i8)));
            let b = _mm256_maddubs_epi16(pairs!(r[2], r[3]), two_taps!(_mm256_set1_epi16, t[2], -(t[3] as i8)));
            let sum = _mm256_adds_epi16(_mm256_adds_epi16(a, b), _mm256_set1_epi16(64));
            let sum = _mm256_srai_epi16::<7>(sum);
            _mm_packus_epi16(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum))
        };
        fn four_taps_lo(r: [V; 4], t: &[u8; 4]) -> V = {
            let a = _mm_maddubs_epi16(_mm_unpacklo_epi8(r[1], r[0]), two_taps!(_mm_set1_epi16, t[1], -(t[0] as i8)));
            let b = _mm_maddubs_epi16(_mm_unpacklo_epi8(r[2], r[3]), two_taps!(_mm_set1_epi16, t[2], -(t[3] as i8)));
            _mm_packus_epi16(finish(a, b), zero())
        };
        fn blend(r: [V; 2], t: u8) -> V = {
            let sum = _mm256_maddubs_epi16(pairs!(r[0], r[1]), two_taps!(_mm256_set1_epi16, 128 - t, t));
            let sum = _mm256_srli_epi16::<7>(_mm256_add_epi16(sum, _mm256_set1_epi16(64)));
            _mm_packus_epi16(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum))
        };
    }
}
