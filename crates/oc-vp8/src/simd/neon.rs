//! NEON, which every aarch64 processor has.

use std::arch::aarch64::*;

use super::Simd;

#[derive(Clone, Copy)]
pub struct Neon;

/// Functions that are one expression of intrinsics.
macro_rules! ops {
    ($($(#[$meta:meta])* fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty = $body:expr;)*) => {
        $(
            $(#[$meta])*
            #[inline(always)]
            fn $name($($arg: $ty),*) -> $ret {
                // SAFETY: the module is only there if the target has NEON.
                unsafe { $body }
            }
        )*
    };
}

type B = uint8x16_t;
type W = int16x8_t;

/// Tap 2 and those that are subtracted, tap 3, and their sum: the first two
/// fit in a word, and where the sum does not, the result is 255 in any case.
macro_rules! taps {
    ($mull:ident, $mlal:ident, $mlsl:ident, $get:ident, $r:expr, $t:expr, six) => {{
        let a = $mlal($mull($get($r[2]), vdup!($mull, $t[2])), $get($r[0]), vdup!($mull, $t[0]));
        let a = $mlsl($mlsl(a, $get($r[1]), vdup!($mull, $t[1])), $get($r[4]), vdup!($mull, $t[4]));
        let b = $mlal($mull($get($r[3]), vdup!($mull, $t[3])), $get($r[5]), vdup!($mull, $t[5]));
        vqaddq_s16(vreinterpretq_s16_u16(a), vreinterpretq_s16_u16(b))
    }};
    ($mull:ident, $mlal:ident, $mlsl:ident, $get:ident, $r:expr, $t:expr, four) => {{
        let a = $mull($get($r[1]), vdup!($mull, $t[1]));
        let a = $mlsl($mlsl(a, $get($r[0]), vdup!($mull, $t[0])), $get($r[3]), vdup!($mull, $t[3]));
        let b = $mull($get($r[2]), vdup!($mull, $t[2]));
        vqaddq_s16(vreinterpretq_s16_u16(a), vreinterpretq_s16_u16(b))
    }};
}
macro_rules! vdup {
    (vmull_u8, $t:expr) => {
        vdup_n_u8($t)
    };
    (vmull_high_u8, $t:expr) => {
        vdupq_n_u8($t)
    };
}
#[inline(always)]
fn all(v: B) -> B {
    v
}

#[inline(always)]
fn low(v: B) -> uint8x8_t {
    // SAFETY: as above.
    unsafe { vget_low_u8(v) }
}

impl Simd for Neon {
    type B = B;
    type W = W;

    #[inline(always)]
    unsafe fn load16(p: *const u8) -> B {
        vld1q_u8(p)
    }
    #[inline(always)]
    unsafe fn load8(p: *const u8) -> B {
        vcombine_u8(vld1_u8(p), vdup_n_u8(0))
    }
    #[inline(always)]
    unsafe fn load4(p: *const u8) -> B {
        let v = p.cast::<u32>().read_unaligned();
        vreinterpretq_u8_u32(vsetq_lane_u32::<0>(v, vdupq_n_u32(0)))
    }
    #[inline(always)]
    unsafe fn store16(p: *mut u8, v: B) {
        vst1q_u8(p, v)
    }
    #[inline(always)]
    unsafe fn store8(p: *mut u8, v: B) {
        vst1_u8(p, vget_low_u8(v))
    }
    #[inline(always)]
    unsafe fn store4(p: *mut u8, v: B) {
        let v = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(v));
        p.cast::<u32>().write_unaligned(v)
    }
    #[inline(always)]
    unsafe fn store4x4(p: [*mut u8; 4], v: B) {
        let v = vreinterpretq_u32_u8(v);
        p[0].cast::<u32>().write_unaligned(vgetq_lane_u32::<0>(v));
        p[1].cast::<u32>().write_unaligned(vgetq_lane_u32::<1>(v));
        p[2].cast::<u32>().write_unaligned(vgetq_lane_u32::<2>(v));
        p[3].cast::<u32>().write_unaligned(vgetq_lane_u32::<3>(v));
    }
    #[inline(always)]
    unsafe fn load_words(p: *const i16) -> W {
        vld1q_s16(p)
    }

    ops! {
        fn splat(v: u8) -> B = vdupq_n_u8(v);
        fn and(a: B, b: B) -> B = vandq_u8(a, b);
        fn xor(a: B, b: B) -> B = veorq_u8(a, b);
        fn and_not(a: B, b: B) -> B = vbicq_u8(a, b);
        fn max(a: B, b: B) -> B = vmaxq_u8(a, b);
        fn at_most(a: B, b: B) -> B = vcleq_u8(a, b);
        fn distance(a: B, b: B) -> B = vabdq_u8(a, b);
        fn twice_and_half(a: B, b: B) -> B = vqaddq_u8(vqaddq_u8(a, a), vshrq_n_u8::<1>(b));
        fn add_i8(a: B, b: B) -> B =
            vreinterpretq_u8_s8(vqaddq_s8(vreinterpretq_s8_u8(a), vreinterpretq_s8_u8(b)));
        fn sub_i8(a: B, b: B) -> B =
            vreinterpretq_u8_s8(vqsubq_s8(vreinterpretq_s8_u8(a), vreinterpretq_s8_u8(b)));
        fn eighth_i8(v: B) -> B = vreinterpretq_u8_s8(vshrq_n_s8::<3>(vreinterpretq_s8_u8(v)));
        fn half_up_i8(v: B) -> B = vreinterpretq_u8_s8(vrshrq_n_s8::<1>(vreinterpretq_s8_u8(v)));
        fn ninths(v: B) -> [B; 3] = {
            let v = vreinterpretq_s8_u8(v);
            let nine = vdupq_n_s8(9);
            let lo = vmull_s8(vget_low_s8(v), vget_low_s8(nine));
            let hi = vmull_high_s8(v, nine);
            let round = vdupq_n_s16(63);
            let (l1, h1) = (vaddq_s16(lo, round), vaddq_s16(hi, round));
            let (l2, h2) = (vaddq_s16(l1, lo), vaddq_s16(h1, hi));
            let (l3, h3) = (vaddq_s16(l2, lo), vaddq_s16(h2, hi));
            [(l3, h3), (l2, h2), (l1, h1)]
                .map(|(l, h)| vreinterpretq_u8_s8(vshrn_high_n_s16::<7>(vshrn_n_s16::<7>(l), h)))
        };

        fn zip_lo(a: B, b: B) -> B = vzip1q_u8(a, b);
        fn zip_hi(a: B, b: B) -> B = vzip2q_u8(a, b);
        fn zip_lo16(a: B, b: B) -> B =
            vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
        fn zip_hi16(a: B, b: B) -> B =
            vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
        fn zip_lo32(a: B, b: B) -> B =
            vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
        fn zip_hi32(a: B, b: B) -> B =
            vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)));
        fn zip_lo64(a: B, b: B) -> B =
            vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)));
        fn zip_hi64(a: B, b: B) -> B =
            vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)));

        fn words(v: B) -> W = vreinterpretq_s16_u8(v);
        fn bytes(v: W) -> B = vreinterpretq_u8_s16(v);
        fn splat_word(v: i16) -> W = vdupq_n_s16(v);
        fn add(a: W, b: W) -> W = vaddq_s16(a, b);
        fn sub(a: W, b: W) -> W = vsubq_s16(a, b);
        fn mul(a: W, b: W) -> W = vmulq_s16(a, b);
        // The instruction doubles the product.
        fn mul_35468(v: W) -> W = vqdmulhq_n_s16(v, (35468 / 2) as i16);
        fn mul_20091(v: W) -> W = vshrq_n_s16::<1>(vqdmulhq_n_s16(v, 20091));
        fn eighth(v: W) -> W = vrshrq_n_s16::<3>(v);
        fn add_words(a: B, b: W) -> B = {
            let sum = vaddw_u8(vreinterpretq_u16_s16(b), vget_low_u8(a));
            vcombine_u8(vqmovun_s16(vreinterpretq_s16_u16(sum)), vdup_n_u8(0))
        };

        fn six_taps(r: [B; 6], t: &[u8; 6]) -> B = {
            let lo = taps!(vmull_u8, vmlal_u8, vmlsl_u8, low, r, t, six);
            let hi = taps!(vmull_high_u8, vmlal_high_u8, vmlsl_high_u8, all, r, t, six);
            vqrshrun_high_n_s16::<7>(vqrshrun_n_s16::<7>(lo), hi)
        };
        fn six_taps_lo(r: [B; 6], t: &[u8; 6]) -> B = {
            let lo = taps!(vmull_u8, vmlal_u8, vmlsl_u8, low, r, t, six);
            vcombine_u8(vqrshrun_n_s16::<7>(lo), vdup_n_u8(0))
        };
        fn four_taps(r: [B; 4], t: &[u8; 4]) -> B = {
            let lo = taps!(vmull_u8, vmlal_u8, vmlsl_u8, low, r, t, four);
            let hi = taps!(vmull_high_u8, vmlal_high_u8, vmlsl_high_u8, all, r, t, four);
            vqrshrun_high_n_s16::<7>(vqrshrun_n_s16::<7>(lo), hi)
        };
        fn four_taps_lo(r: [B; 4], t: &[u8; 4]) -> B = {
            let lo = taps!(vmull_u8, vmlal_u8, vmlsl_u8, low, r, t, four);
            vcombine_u8(vqrshrun_n_s16::<7>(lo), vdup_n_u8(0))
        };
        fn blend(r: [B; 2], t: u8) -> B = {
            let [a, b] = r;
            let (s, t) = (vdupq_n_u8(128 - t), vdupq_n_u8(t));
            let lo = vmull_u8(vget_low_u8(a), vget_low_u8(s));
            let lo = vmlal_u8(lo, vget_low_u8(b), vget_low_u8(t));
            let hi = vmlal_high_u8(vmull_high_u8(a, s), b, t);
            vrshrn_high_n_u16::<7>(vrshrn_n_u16::<7>(lo), hi)
        };
    }
}
