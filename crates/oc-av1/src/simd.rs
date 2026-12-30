//! Small fixed-size vectors, and building functions for more than one
//! instruction set.

/// Compiles a function a second time with AVX2 enabled, and picks the version
/// for the CPU at run time. The source is the same, so there is no separate
/// algorithm to keep correct. `$body` has to be `#[inline(always)]`.
macro_rules! with_avx2 {
    ($(#[$meta:meta])* $vis:vis fn $name:ident $(<$($g:ident: $bound:path),*>)? / $body:ident / $avx2:ident ($($arg:ident: $ty:ty),* $(,)?)) => {
        $(#[$meta])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name $(<$($g: $bound),*>)? ($($arg: $ty),*) {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: the CPU has the feature.
                return unsafe { $avx2($($arg),*) };
            }
            $body($($arg),*)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $avx2 $(<$($g: $bound),*>)? ($($arg: $ty),*) {
            $body($($arg),*)
        }
    };
}

pub(crate) use with_avx2;

/// A factor from -128 to 127 that is ready in a register.
#[derive(Clone, Copy)]
pub struct Factor {
    /// Its magnitude in every lane.
    bytes: U8x16,
    value: i16,
}

impl Factor {
    #[inline(always)]
    pub fn new(value: i16) -> Self {
        Factor {
            bytes: U8x16::splat(value.unsigned_abs() as u8),
            value,
        }
    }

    #[inline(always)]
    pub fn value(self) -> i16 {
        self.value
    }
}

/// Anything that can be read into [`I16x8`] lanes.
pub trait Lane: Copy + Default {
    /// Whether a filter over these values leaves room in 16 bits.
    const NARROW: bool = false;

    fn load(s: &[Self; 8]) -> I16x8;

    /// Products of sixteen with a factor that is not negative, modulo 2^16.
    #[inline(always)]
    fn products(s: &[Self; 16], by: Factor) -> [I16x8; 2] {
        Self::add_products::<false>([I16x8::splat(0); 2], s, by)
    }

    /// `sum + s * by`, modulo 2^16. `NEGATIVE` tells the sign of the factor,
    /// which can be 0 in any case.
    #[inline(always)]
    fn add_product<const NEGATIVE: bool>(sum: I16x8, s: &[Self; 8], by: Factor) -> I16x8 {
        sum.mul_add(Self::load(s), by.value)
    }

    /// [`Lane::add_product`] for sixteen.
    #[inline(always)]
    fn add_products<const NEGATIVE: bool>(
        sum: [I16x8; 2],
        s: &[Self; 16],
        by: Factor,
    ) -> [I16x8; 2] {
        let [lo, hi] = halves(s);
        [
            Self::add_product::<NEGATIVE>(sum[0], lo, by),
            Self::add_product::<NEGATIVE>(sum[1], hi, by),
        ]
    }
}

/// Allocates an array without a copy of it on the stack.
pub fn zeros<T: Clone + Default, const N: usize>() -> Box<[T; N]> {
    let values = vec![T::default(); N].into_boxed_slice();
    values.try_into().ok().expect("N values")
}

/// Both halves of sixteen values.
#[inline(always)]
pub fn halves<T>(s: &[T; 16]) -> [&[T; 8]; 2] {
    let (lo, hi) = s.split_at(8);
    [
        lo.try_into().expect("eight values"),
        hi.try_into().expect("eight values"),
    ]
}

/// The same for writing.
#[inline(always)]
pub fn halves_mut<T>(s: &mut [T; 16]) -> [&mut [T; 8]; 2] {
    let (lo, hi) = s.split_at_mut(8);
    [
        lo.try_into().expect("eight values"),
        hi.try_into().expect("eight values"),
    ]
}

/// `M` values from `at` on.
#[inline(always)]
pub fn part<T, const M: usize>(s: &[T], at: usize) -> &[T; M] {
    s[at..at + M].try_into().expect("the length is constant")
}

/// The same for writing.
#[inline(always)]
pub fn part_mut<T, const M: usize>(s: &mut [T], at: usize) -> &mut [T; M] {
    (&mut s[at..at + M])
        .try_into()
        .expect("the length is constant")
}

impl Lane for i16 {
    #[inline(always)]
    fn load(s: &[i16; 8]) -> I16x8 {
        I16x8::load(s)
    }
}

impl Lane for u16 {
    #[inline(always)]
    fn load(s: &[u16; 8]) -> I16x8 {
        I16x8::load_u16(s)
    }
}

impl Lane for u8 {
    const NARROW: bool = true;

    #[inline(always)]
    fn products(s: &[u8; 16], by: Factor) -> [I16x8; 2] {
        U8x16::load(s).products(by.bytes)
    }

    #[inline(always)]
    fn load(s: &[u8; 8]) -> I16x8 {
        I16x8::load_u8(s)
    }

    #[inline(always)]
    fn add_product<const NEGATIVE: bool>(sum: I16x8, s: &[u8; 8], by: Factor) -> I16x8 {
        if NEGATIVE {
            sum.sub_bytes(s, by.bytes)
        } else {
            sum.add_bytes(s, by.bytes)
        }
    }

    #[inline(always)]
    fn add_products<const NEGATIVE: bool>(sum: [I16x8; 2], s: &[u8; 16], by: Factor) -> [I16x8; 2] {
        if NEGATIVE {
            U8x16::load(s).subtract_from(sum, by.bytes)
        } else {
            U8x16::load(s).add_to(sum, by.bytes)
        }
    }
}

/// A sample as planes store it.
pub trait Pixel: Lane + Send + Sync + 'static {
    /// Whether samples are bytes.
    const BYTES: bool;
    /// What is taken from intermediate predictions, which makes the range of
    /// high bit depths, -20588 to 33823, fit 16 bits.
    const BIAS: i16;
    fn get(self) -> i32;
    /// Stores a value that is within the bit depth.
    fn put(v: i32) -> Self;
    /// The samples as bytes, if they are.
    fn bytes(s: &mut [Self]) -> Option<&mut [u8]>;
    fn from_bytes<const N: usize>(from: [u8; N], to: &mut [Self; N]);
    /// Stores lanes that are within the bit depth.
    fn store(v: I16x8, d: &mut [Self; 8]);
    /// Stores lanes clipped to 0 and `max`, the largest value of a sample.
    fn store_clipped(v: I16x8, max: i16, d: &mut [Self; 8]);

    /// Means, rounded up.
    fn means<const N: usize>(a: &[Self; N], b: &[Self; N], to: &mut [Self; N]);

    /// Shifts lanes right by `n`, rounding, and stores them clipped.
    #[inline(always)]
    fn store_both_rounded(v: [I16x8; 2], n: u32, max: i16, d: &mut [Self; 16]) {
        let [lo, hi] = halves_mut(d);
        let round = |v: I16x8| if n > 0 { v.round_shr(n) } else { v };
        Self::store_clipped(round(v[0]), max, lo);
        Self::store_clipped(round(v[1]), max, hi);
    }
}

impl Pixel for u16 {
    const BYTES: bool = false;
    const BIAS: i16 = 8192;

    #[inline(always)]
    fn get(self) -> i32 {
        self as i32
    }

    #[inline(always)]
    fn put(v: i32) -> Self {
        v as u16
    }

    #[inline(always)]
    fn bytes(_: &mut [u16]) -> Option<&mut [u8]> {
        None
    }

    #[inline(always)]
    fn from_bytes<const N: usize>(from: [u8; N], to: &mut [u16; N]) {
        *to = from.map(u16::from);
    }

    #[inline(always)]
    fn means<const N: usize>(a: &[u16; N], b: &[u16; N], to: &mut [u16; N]) {
        let mut at = 0;
        while at + 8 <= N {
            let mean = I16x8::load_u16(part(a, at)).mean(I16x8::load_u16(part(b, at)));
            mean.store_u16(part_mut(to, at));
            at += 8;
        }
        while at < N {
            to[at] = (a[at] + b[at] + 1) >> 1;
            at += 1;
        }
    }

    #[inline(always)]
    fn store(v: I16x8, d: &mut [u16; 8]) {
        v.store_u16(d)
    }

    #[inline(always)]
    fn store_clipped(v: I16x8, max: i16, d: &mut [u16; 8]) {
        v.clamp(0, max).store_u16(d)
    }
}

impl Pixel for u8 {
    const BYTES: bool = true;
    const BIAS: i16 = 0;

    #[inline(always)]
    fn get(self) -> i32 {
        self as i32
    }

    #[inline(always)]
    fn put(v: i32) -> Self {
        v as u8
    }

    #[inline(always)]
    fn bytes(s: &mut [u8]) -> Option<&mut [u8]> {
        Some(s)
    }

    #[inline(always)]
    fn store(v: I16x8, d: &mut [u8; 8]) {
        v.store_u8(d)
    }

    #[inline(always)]
    fn store_clipped(v: I16x8, _: i16, d: &mut [u8; 8]) {
        v.store_u8_saturated(d)
    }

    #[inline(always)]
    fn from_bytes<const N: usize>(from: [u8; N], to: &mut [u8; N]) {
        *to = from;
    }

    #[inline(always)]
    fn means<const N: usize>(a: &[u8; N], b: &[u8; N], to: &mut [u8; N]) {
        let mut at = 0;
        while at + 16 <= N {
            let mean = U8x16::load(part(a, at)).mean(U8x16::load(part(b, at)));
            mean.store(part_mut(to, at));
            at += 16;
        }
        while at < N {
            to[at] = ((a[at] as u16 + b[at] as u16 + 1) >> 1) as u8;
            at += 1;
        }
    }

    #[inline(always)]
    fn store_both_rounded(v: [I16x8; 2], n: u32, _: i16, d: &mut [u8; 16]) {
        U8x16::narrow_round(v, n).store(d)
    }
}

/// Eight 16-bit lanes, with the operations the kernels need. Every target has
/// the same semantics: NEON on aarch64, SSE2 on x86_64, plain arrays anywhere
/// else. Loads and stores take arrays, so none can go out of bounds.
#[derive(Clone, Copy)]
pub struct I16x8(imp::V16);

/// Eight 32-bit sums that are made one after the other, each of eight products.
pub struct Dots {
    parts: [imp::V32; 8],
    start: i32,
}

/// Sixteen bytes, for filters that can stay in the width of 8-bit samples.
#[derive(Clone, Copy)]
pub struct U8x16(imp::V8);

/// A shift of bytes that is ready in a register, with the bits that are left
/// where that takes a mask.
#[derive(Clone, Copy)]
pub struct Shift(imp::VShift, imp::VMask);

/// Eight 32-bit lanes, as sums of products of [`I16x8`] lanes.
#[derive(Clone, Copy)]
pub struct I32x8(imp::V32, imp::V32);

#[cfg(target_arch = "aarch64")]
mod imp {
    use super::{Dots, I16x8, I32x8, Shift, U8x16};
    use std::arch::aarch64::*;

    pub type V8 = uint8x16_t;
    pub type VShift = int8x16_t;
    pub type VMask = ();
    pub type V16 = int16x8_t;
    pub type V32 = int32x4_t;

    // SAFETY, for this module: NEON is part of the aarch64 baseline, and the
    // loads and stores access exactly the eight lanes of their array.
    impl I16x8 {
        #[inline(always)]
        pub fn load(s: &[i16; 8]) -> Self {
            Self(unsafe { vld1q_s16(s.as_ptr()) })
        }

        #[inline(always)]
        pub fn load_u16(s: &[u16; 8]) -> Self {
            Self(unsafe { vreinterpretq_s16_u16(vld1q_u16(s.as_ptr())) })
        }

        #[inline(always)]
        pub fn load_u8(s: &[u8; 8]) -> Self {
            Self(unsafe { vreinterpretq_s16_u16(vmovl_u8(vld1_u8(s.as_ptr()))) })
        }

        #[inline(always)]
        pub fn store(self, d: &mut [i16; 8]) {
            unsafe { vst1q_s16(d.as_mut_ptr(), self.0) }
        }

        /// Stores the lower bytes.
        #[inline(always)]
        pub fn store_u8(self, d: &mut [u8; 8]) {
            unsafe { vst1_u8(d.as_mut_ptr(), vmovn_u16(vreinterpretq_u16_s16(self.0))) }
        }

        #[inline(always)]
        pub fn store_u16(self, d: &mut [u16; 8]) {
            unsafe { vst1q_u16(d.as_mut_ptr(), vreinterpretq_u16_s16(self.0)) }
        }

        #[inline(always)]
        pub fn load_halves(lo: &[i16; 4], hi: &[i16; 4]) -> Self {
            Self(unsafe { vcombine_s16(vld1_s16(lo.as_ptr()), vld1_s16(hi.as_ptr())) })
        }

        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            Self(unsafe { vaddq_s16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn sub(self, o: Self) -> Self {
            Self(unsafe { vsubq_s16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn abs(self) -> Self {
            Self(unsafe { vabsq_s16(self.0) })
        }

        #[inline(always)]
        pub fn min(self, o: Self) -> Self {
            Self(unsafe { vminq_s16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn max(self, o: Self) -> Self {
            Self(unsafe { vmaxq_s16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn from_i32(s: &[i32; 8]) -> Self {
            unsafe {
                let (lo, hi) = (vld1q_s32(s.as_ptr()), vld1q_s32(s.as_ptr().add(4)));
                Self(vqmovn_high_s32(vqmovn_s32(lo), hi))
            }
        }

        /// The same value. The compiler no longer sees that it was put together
        /// from two halves, or it would go on with each on its own, and often
        /// with both of them and the whole.
        #[inline(always)]
        fn whole(self) -> Self {
            let mut v = self.0;
            // SAFETY: there is no instruction.
            unsafe {
                std::arch::asm!(
                    "/* {0:v} */",
                    inout(vreg) v,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
            Self(v)
        }

        /// `(self * a + o * b + 2^11) >> 12`, for results that fit.
        #[inline(always)]
        pub fn rotate(self, o: Self, a: i16, b: i16) -> Self {
            unsafe {
                let lo = vmull_n_s16(vget_low_s16(self.0), a);
                let hi = vmull_high_n_s16(self.0, a);
                let lo = vmlal_n_s16(lo, vget_low_s16(o.0), b);
                let hi = vmlal_high_n_s16(hi, o.0, b);
                Self(vrshrn_high_n_s32::<12>(vrshrn_n_s32::<12>(lo), hi)).whole()
            }
        }

        /// `(self * a + 2^11) >> 12`, for results that fit.
        #[inline(always)]
        pub fn scale(self, a: i16) -> Self {
            unsafe {
                let lo = vmull_n_s16(vget_low_s16(self.0), a);
                let hi = vmull_high_n_s16(self.0, a);
                Self(vrshrn_high_n_s32::<12>(vrshrn_n_s32::<12>(lo), hi)).whole()
            }
        }

        /// Exchanges rows and columns of eight vectors.
        #[inline(always)]
        pub fn transpose(v: &mut [Self; 8]) {
            unsafe {
                let wide = |a: int16x8_t, b: int16x8_t| {
                    let (lo, hi) = (vtrn1q_s16(a, b), vtrn2q_s16(a, b));
                    (vreinterpretq_s32_s16(lo), vreinterpretq_s32_s16(hi))
                };
                let (a0, a1) = wide(v[0].0, v[1].0);
                let (a2, a3) = wide(v[2].0, v[3].0);
                let (a4, a5) = wide(v[4].0, v[5].0);
                let (a6, a7) = wide(v[6].0, v[7].0);
                let wide = |a: int32x4_t, b: int32x4_t| {
                    let (lo, hi) = (vtrn1q_s32(a, b), vtrn2q_s32(a, b));
                    (vreinterpretq_s64_s32(lo), vreinterpretq_s64_s32(hi))
                };
                let (b0, b2) = wide(a0, a2);
                let (b1, b3) = wide(a1, a3);
                let (b4, b6) = wide(a4, a6);
                let (b5, b7) = wide(a5, a7);
                for (i, (a, b)) in [(b0, b4), (b1, b5), (b2, b6), (b3, b7)]
                    .into_iter()
                    .enumerate()
                {
                    v[i] = Self(vreinterpretq_s16_s64(vtrn1q_s64(a, b)));
                    v[i + 4] = Self(vreinterpretq_s16_s64(vtrn2q_s64(a, b)));
                }
            }
        }

        /// The sums of neighbouring lanes, of `self` and then of `o`.
        #[inline(always)]
        pub fn pair_sums(self, o: Self) -> Self {
            Self(unsafe { vpaddq_s16(self.0, o.0) })
        }

        /// Lanes moved up by `n`, from 1 to 7, and those that this moves out,
        /// with zeros for the others.
        #[inline(always)]
        pub fn moved_up(self, n: u32) -> [Self; 2] {
            macro_rules! moved {
                ($n:literal) => {{
                    let zero = vdupq_n_s16(0);
                    [
                        Self(vextq_s16::<$n>(zero, self.0)),
                        Self(vextq_s16::<$n>(self.0, zero)),
                    ]
                }};
            }
            unsafe {
                match n {
                    1 => moved!(7),
                    2 => moved!(6),
                    3 => moved!(5),
                    4 => moved!(4),
                    5 => moved!(3),
                    6 => moved!(2),
                    _ => moved!(1),
                }
            }
        }

        /// The first four lanes, then zeros.
        #[inline(always)]
        pub fn low_half(self) -> Self {
            Self(unsafe { vcombine_s16(vget_low_s16(self.0), vdup_n_s16(0)) })
        }

        /// The last four lanes, moved to the second to fifth, and zeros.
        #[inline(always)]
        pub fn moved_down_3(self) -> Self {
            unsafe {
                let half = vcombine_s16(vget_high_s16(self.0), vdup_n_s16(0));
                Self(vextq_s16::<7>(half, half))
            }
        }

        /// The sum of all squares, each times its weight.
        #[inline(always)]
        pub fn weigh_squares(self, weights: &[i32; 8]) -> i32 {
            unsafe {
                let (lo, hi) = (
                    vmull_s16(vget_low_s16(self.0), vget_low_s16(self.0)),
                    vmull_high_s16(self.0, self.0),
                );
                let sum = vmulq_s32(lo, vld1q_s32(weights.as_ptr()));
                vaddvq_s32(vmlaq_s32(sum, hi, vld1q_s32(weights.as_ptr().add(4))))
            }
        }

        /// `(self + o + 1) >> 1`, for lanes of up to 16383.
        #[inline(always)]
        pub fn mean(self, o: Self) -> Self {
            Self(unsafe { vrhaddq_s16(self.0, o.0) })
        }

        /// `sum` plus `min(|self - o|, max(limit - (|self - o| >> n), 0))` with
        /// the sign of `self - o`.
        #[inline(always)]
        pub fn add_constrained(self, sum: Self, o: Self, limit: Self, n: u32) -> Self {
            unsafe {
                let size = vreinterpretq_u16_s16(vabdq_s16(self.0, o.0));
                let shifted = vshlq_u16(size, vdupq_n_s16(-(n as i16)));
                let limited = vqsubq_u16(vreinterpretq_u16_s16(limit.0), shifted);
                let limited = Self(vreinterpretq_s16_u16(vminq_u16(size, limited)));
                let less = Self(vreinterpretq_s16_u16(vcltq_s16(self.0, o.0)));
                sum.add(Self(vnegq_s16(limited.0)).select(limited, less))
            }
        }

        /// Four lanes of each value.
        #[inline(always)]
        pub fn halves(lo: i16, hi: i16) -> Self {
            Self(unsafe { vcombine_s16(vdup_n_s16(lo), vdup_n_s16(hi)) })
        }

        #[inline(always)]
        pub fn times3(self) -> Self {
            Self(unsafe { vaddq_s16(self.0, vshlq_n_s16::<1>(self.0)) })
        }

        #[inline(always)]
        pub fn and(self, o: Self) -> Self {
            Self(unsafe { vandq_s16(self.0, o.0) })
        }

        /// `self & !o`.
        #[inline(always)]
        pub fn and_not(self, o: Self) -> Self {
            Self(unsafe { vbicq_s16(self.0, o.0) })
        }

        /// All ones in the lanes that are greater than those of `o`.
        #[inline(always)]
        pub fn greater(self, o: Self) -> Self {
            Self(unsafe { vreinterpretq_s16_u16(vcgtq_s16(self.0, o.0)) })
        }

        /// `self` where `mask` is all ones, `o` where it is 0.
        #[inline(always)]
        pub fn select(self, o: Self, mask: Self) -> Self {
            Self(unsafe { vbslq_s16(vreinterpretq_u16_s16(mask.0), self.0, o.0) })
        }

        /// Whether any lane of a mask is set.
        #[inline(always)]
        pub fn any(self) -> bool {
            unsafe {
                let half = vshrn_n_s16::<4>(self.0);
                vget_lane_s64::<0>(vreinterpret_s64_s8(half)) != 0
            }
        }

        /// Shifts lanes right as unsigned numbers.
        #[inline(always)]
        pub fn shr_unsigned<const N: i32>(self) -> Self {
            Self(unsafe { vreinterpretq_s16_u16(vshrq_n_u16::<N>(vreinterpretq_u16_s16(self.0))) })
        }

        #[inline(always)]
        pub fn add_bytes(self, s: &[u8; 8], by: U8x16) -> Self {
            unsafe {
                let sum = vreinterpretq_u16_s16(self.0);
                Self(vreinterpretq_s16_u16(vmlal_u8(
                    sum,
                    vld1_u8(s.as_ptr()),
                    vget_low_u8(by.0),
                )))
            }
        }

        #[inline(always)]
        pub fn sub_bytes(self, s: &[u8; 8], by: U8x16) -> Self {
            unsafe {
                let sum = vreinterpretq_u16_s16(self.0);
                Self(vreinterpretq_s16_u16(vmlsl_u8(
                    sum,
                    vld1_u8(s.as_ptr()),
                    vget_low_u8(by.0),
                )))
            }
        }

        /// Stores lanes as bytes, clipped to 0 and 255.
        #[inline(always)]
        pub fn store_u8_saturated(self, d: &mut [u8; 8]) {
            unsafe { vst1_u8(d.as_mut_ptr(), vqmovun_s16(self.0)) }
        }

        #[inline(always)]
        pub fn splat(v: i16) -> Self {
            Self(unsafe { vdupq_n_s16(v) })
        }

        /// `self + a * b`, modulo 2^16.
        #[inline(always)]
        pub fn mul_add(self, a: Self, b: i16) -> Self {
            Self(unsafe { vmlaq_n_s16(self.0, a.0, b) })
        }

        /// `self + a * b`, lane by lane and modulo 2^16.
        #[inline(always)]
        pub fn mul_lanes(self, a: Self, b: Self) -> Self {
            Self(unsafe { vmlaq_s16(self.0, a.0, b.0) })
        }

        #[inline(always)]
        pub fn saturating_add(self, o: Self) -> Self {
            Self(unsafe { vqaddq_s16(self.0, o.0) })
        }

        /// Shifts lanes left, modulo 2^16.
        #[inline(always)]
        pub fn shl(self, n: u32) -> Self {
            Self(unsafe { vshlq_s16(self.0, vdupq_n_s16(n as i16)) })
        }

        #[inline(always)]
        pub fn shr(self, n: u32) -> Self {
            Self(unsafe { vshlq_s16(self.0, vdupq_n_s16(-(n as i16))) })
        }

        /// `(self + 2^(n - 1)) >> n` for `n` of at least 1, without overflow.
        #[inline(always)]
        pub fn round_shr(self, n: u32) -> Self {
            Self(unsafe { vrshlq_s16(self.0, vdupq_n_s16(-(n as i16))) })
        }

        #[inline(always)]
        pub fn clamp(self, lo: i16, hi: i16) -> Self {
            Self(unsafe { vminq_s16(vmaxq_s16(self.0, vdupq_n_s16(lo)), vdupq_n_s16(hi)) })
        }
    }

    impl Shift {
        #[inline(always)]
        pub fn right(n: u32) -> Self {
            Self(unsafe { vdupq_n_s8(-(n as i8)) }, ())
        }
    }

    impl U8x16 {
        #[inline(always)]
        pub fn load(s: &[u8; 16]) -> Self {
            Self(unsafe { vld1q_u8(s.as_ptr()) })
        }

        /// Clips to 0 and 255.
        #[inline(always)]
        pub fn narrow(v: [I16x8; 2]) -> Self {
            Self(unsafe { vqmovun_high_s16(vqmovun_s16(v[0].0), v[1].0) })
        }

        /// Shifts right by `n`, rounding, and clips to 0 and 255.
        #[inline(always)]
        pub fn narrow_round(v: [I16x8; 2], n: u32) -> Self {
            // One instruction does all of it, if the shift is a constant.
            macro_rules! narrow {
                ($n:literal) => {
                    vqrshrun_high_n_s16::<$n>(vqrshrun_n_s16::<$n>(v[0].0), v[1].0)
                };
            }
            unsafe {
                match n {
                    0 => Self::narrow(v),
                    3 => Self(narrow!(3)),
                    4 => Self(narrow!(4)),
                    5 => Self(narrow!(5)),
                    6 => Self(narrow!(6)),
                    _ => Self::narrow([v[0].round_shr(n), v[1].round_shr(n)]),
                }
            }
        }

        /// The first eight bytes.
        #[inline(always)]
        pub fn low(self) -> [u8; 8] {
            let mut out = [0; 8];
            self.store_low(&mut out);
            out
        }

        /// The last eight bytes.
        #[inline(always)]
        pub fn high(self) -> [u8; 8] {
            let mut out = [0; 8];
            self.store_high(&mut out);
            out
        }

        /// Stores the first eight bytes.
        #[inline(always)]
        pub fn store_low(self, d: &mut [u8; 8]) {
            unsafe { vst1_u8(d.as_mut_ptr(), vget_low_u8(self.0)) }
        }

        /// Stores the last eight bytes.
        #[inline(always)]
        pub fn store_high(self, d: &mut [u8; 8]) {
            unsafe { vst1_u8(d.as_mut_ptr(), vget_high_u8(self.0)) }
        }

        /// `sum` plus `min(|self - o|, max(limit - (|self - o| >> shift), 0))`
        /// with the sign of `self - o`, all as signed bytes.
        #[inline(always)]
        pub fn add_constrained(self, sum: Self, o: Self, limit: Self, shift: Shift) -> Self {
            unsafe {
                let size = vabdq_u8(self.0, o.0);
                let limited = vminq_u8(size, vqsubq_u8(limit.0, vshlq_u8(size, shift.0)));
                // 1 or -1.
                let sign = vorrq_u8(vcltq_u8(self.0, o.0), vdupq_n_u8(1));
                Self(vmlaq_u8(sum.0, limited, sign))
            }
        }

        #[inline(always)]
        pub fn quarters(rows: [&[u8; 4]; 4]) -> Self {
            unsafe {
                let [a, b, c, d] = rows.map(|row| u32::from_ne_bytes(*row));
                let v = vsetq_lane_u32::<1>(
                    b,
                    vcombine_u32(vset_lane_u32::<0>(a, vdup_n_u32(0)), vdup_n_u32(0)),
                );
                Self(vreinterpretq_u8_u32(vsetq_lane_u32::<3>(
                    d,
                    vsetq_lane_u32::<2>(c, v),
                )))
            }
        }

        #[inline(always)]
        pub fn to_quarters(self) -> [[u8; 4]; 4] {
            unsafe {
                let v = vreinterpretq_u32_u8(self.0);
                [
                    vgetq_lane_u32::<0>(v),
                    vgetq_lane_u32::<1>(v),
                    vgetq_lane_u32::<2>(v),
                    vgetq_lane_u32::<3>(v),
                ]
                .map(u32::to_ne_bytes)
            }
        }

        /// `(self + 2^(N - 1)) >> N` for signed bytes.
        #[inline(always)]
        pub fn round_shr_signed<const N: i32>(self) -> Self {
            Self(unsafe { vreinterpretq_u8_s8(vrshrq_n_s8::<N>(vreinterpretq_s8_u8(self.0))) })
        }

        /// `self * by` for signed bytes, by halves.
        #[inline(always)]
        pub fn times_signed(self, by: i8) -> [I16x8; 2] {
            unsafe {
                let (v, by) = (vreinterpretq_s8_u8(self.0), vdupq_n_s8(by));
                [
                    I16x8(vmull_s8(vget_low_s8(v), vget_low_s8(by))),
                    I16x8(vmull_high_s8(v, by)),
                ]
            }
        }

        /// `sum + self` for signed bytes, by halves.
        #[inline(always)]
        pub fn add_signed_to(self, sum: [I16x8; 2]) -> [I16x8; 2] {
            unsafe {
                let v = vreinterpretq_s8_u8(self.0);
                [
                    I16x8(vaddw_s8(sum[0].0, vget_low_s8(v))),
                    I16x8(vaddw_high_s8(sum[1].0, v)),
                ]
            }
        }

        /// `(v + 2^3) >> 4`, for results that fit signed bytes.
        #[inline(always)]
        pub fn narrow_signed_round_shr4(v: [I16x8; 2]) -> Self {
            unsafe {
                let v = vrshrn_high_n_s16::<4>(vrshrn_n_s16::<4>(v[0].0), v[1].0);
                Self(vreinterpretq_u8_s8(v))
            }
        }

        /// `self + by`, clipped to 0 and 255, where `by` is signed.
        #[inline(always)]
        pub fn move_by(self, by: Self) -> Self {
            Self(unsafe { vsqaddq_u8(self.0, vreinterpretq_s8_u8(by.0)) })
        }

        /// Each value four times.
        #[inline(always)]
        pub fn spread(v: [u8; 4]) -> Self {
            unsafe {
                let v = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_ne_bytes(v)));
                let v = vzip1q_u8(v, v);
                let v = vreinterpretq_u16_u8(v);
                Self(vreinterpretq_u8_u16(vzip1q_u16(v, v)))
            }
        }

        /// Shifts bytes right as unsigned numbers.
        #[inline(always)]
        pub fn shr<const N: i32>(self) -> Self {
            Self(unsafe { vshrq_n_u8::<N>(self.0) })
        }

        /// Shifts signed bytes right.
        #[inline(always)]
        pub fn shr_signed<const N: i32>(self) -> Self {
            Self(unsafe { vreinterpretq_u8_s8(vshrq_n_s8::<N>(vreinterpretq_s8_u8(self.0))) })
        }

        /// `|self - o|`.
        #[inline(always)]
        pub fn distance(self, o: Self) -> Self {
            Self(unsafe { vabdq_u8(self.0, o.0) })
        }

        #[inline(always)]
        pub fn and(self, o: Self) -> Self {
            Self(unsafe { vandq_u8(self.0, o.0) })
        }

        /// `self & !o`.
        #[inline(always)]
        pub fn and_not(self, o: Self) -> Self {
            Self(unsafe { vbicq_u8(self.0, o.0) })
        }

        #[inline(always)]
        pub fn xor(self, o: Self) -> Self {
            Self(unsafe { veorq_u8(self.0, o.0) })
        }

        /// `self` where `mask` is all ones, `o` where it is 0.
        #[inline(always)]
        pub fn select(self, o: Self, mask: Self) -> Self {
            Self(unsafe { vbslq_u8(mask.0, self.0, o.0) })
        }

        /// All ones in the lanes that are at most those of `o`.
        #[inline(always)]
        pub fn at_most(self, o: Self) -> Self {
            Self(unsafe { vcleq_u8(self.0, o.0) })
        }

        /// Whether any lane of a mask is set.
        #[inline(always)]
        pub fn any(self) -> bool {
            unsafe {
                let half = vshrn_n_u16::<4>(vreinterpretq_u16_u8(self.0));
                vget_lane_u64::<0>(vreinterpret_u64_u8(half)) != 0
            }
        }

        /// `self + o`, at most 255.
        #[inline(always)]
        pub fn saturating_add(self, o: Self) -> Self {
            Self(unsafe { vqaddq_u8(self.0, o.0) })
        }

        /// `self - o`, at least 0.
        #[inline(always)]
        pub fn saturating_sub(self, o: Self) -> Self {
            Self(unsafe { vqsubq_u8(self.0, o.0) })
        }

        /// `self + o` for signed bytes, saturated.
        #[inline(always)]
        pub fn add_signed(self, o: Self) -> Self {
            unsafe {
                let sum = vqaddq_s8(vreinterpretq_s8_u8(self.0), vreinterpretq_s8_u8(o.0));
                Self(vreinterpretq_u8_s8(sum))
            }
        }

        /// `self - o` for signed bytes, saturated.
        #[inline(always)]
        pub fn sub_signed(self, o: Self) -> Self {
            unsafe {
                let sum = vqsubq_s8(vreinterpretq_s8_u8(self.0), vreinterpretq_s8_u8(o.0));
                Self(vreinterpretq_u8_s8(sum))
            }
        }

        /// `sum + self`, by halves.
        #[inline(always)]
        pub fn add_bytes_to(self, sum: [I16x8; 2]) -> [I16x8; 2] {
            unsafe {
                let [lo, hi] = [
                    vreinterpretq_u16_s16(sum[0].0),
                    vreinterpretq_u16_s16(sum[1].0),
                ];
                [
                    I16x8(vreinterpretq_s16_u16(vaddw_u8(lo, vget_low_u8(self.0)))),
                    I16x8(vreinterpretq_s16_u16(vaddw_high_u8(hi, self.0))),
                ]
            }
        }

        /// `sum - self`, by halves.
        #[inline(always)]
        pub fn sub_bytes_from(self, sum: [I16x8; 2]) -> [I16x8; 2] {
            unsafe {
                let [lo, hi] = [
                    vreinterpretq_u16_s16(sum[0].0),
                    vreinterpretq_u16_s16(sum[1].0),
                ];
                [
                    I16x8(vreinterpretq_s16_u16(vsubw_u8(lo, vget_low_u8(self.0)))),
                    I16x8(vreinterpretq_s16_u16(vsubw_high_u8(hi, self.0))),
                ]
            }
        }

        /// Exchanges rows and columns of the 8x8 bytes in the first halves, and
        /// of those in the second halves.
        #[inline(always)]
        pub fn transpose(v: &mut [Self; 8]) {
            unsafe {
                for i in [0, 2, 4, 6] {
                    let (a, b) = (v[i].0, v[i + 1].0);
                    v[i].0 = vtrn1q_u8(a, b);
                    v[i + 1].0 = vtrn2q_u8(a, b);
                }
                for i in [0, 1, 4, 5] {
                    let (a, b) = (
                        vreinterpretq_u16_u8(v[i].0),
                        vreinterpretq_u16_u8(v[i + 2].0),
                    );
                    v[i].0 = vreinterpretq_u8_u16(vtrn1q_u16(a, b));
                    v[i + 2].0 = vreinterpretq_u8_u16(vtrn2q_u16(a, b));
                }
                for i in [0, 1, 2, 3] {
                    let (a, b) = (
                        vreinterpretq_u32_u8(v[i].0),
                        vreinterpretq_u32_u8(v[i + 4].0),
                    );
                    v[i].0 = vreinterpretq_u8_u32(vtrn1q_u32(a, b));
                    v[i + 4].0 = vreinterpretq_u8_u32(vtrn2q_u32(a, b));
                }
            }
        }

        /// `(self + o + 1) >> 1`.
        #[inline(always)]
        pub fn mean(self, o: Self) -> Self {
            Self(unsafe { vrhaddq_u8(self.0, o.0) })
        }

        /// `self * by`, modulo 2^16.
        #[inline(always)]
        pub fn products(self, by: U8x16) -> [I16x8; 2] {
            unsafe {
                [
                    I16x8(vreinterpretq_s16_u16(vmull_u8(
                        vget_low_u8(self.0),
                        vget_low_u8(by.0),
                    ))),
                    I16x8(vreinterpretq_s16_u16(vmull_high_u8(self.0, by.0))),
                ]
            }
        }

        /// `sum + self * by`, modulo 2^16.
        #[inline(always)]
        pub fn add_to(self, sum: [I16x8; 2], by: U8x16) -> [I16x8; 2] {
            unsafe {
                let by = by.0;
                let sum = sum.map(|sum| vreinterpretq_u16_s16(sum.0));
                let lo = vmlal_u8(sum[0], vget_low_u8(self.0), vget_low_u8(by));
                [lo, vmlal_high_u8(sum[1], self.0, by)].map(|v| I16x8(vreinterpretq_s16_u16(v)))
            }
        }

        /// `sum - self * by`, modulo 2^16.
        #[inline(always)]
        pub fn subtract_from(self, sum: [I16x8; 2], by: U8x16) -> [I16x8; 2] {
            unsafe {
                let by = by.0;
                let sum = sum.map(|sum| vreinterpretq_u16_s16(sum.0));
                let lo = vmlsl_u8(sum[0], vget_low_u8(self.0), vget_low_u8(by));
                [lo, vmlsl_high_u8(sum[1], self.0, by)].map(|v| I16x8(vreinterpretq_s16_u16(v)))
            }
        }

        #[inline(always)]
        pub fn halves(lo: &[u8; 8], hi: &[u8; 8]) -> Self {
            Self(unsafe { vcombine_u8(vld1_u8(lo.as_ptr()), vld1_u8(hi.as_ptr())) })
        }

        #[inline(always)]
        pub fn store(self, d: &mut [u8; 16]) {
            unsafe { vst1q_u8(d.as_mut_ptr(), self.0) }
        }

        #[inline(always)]
        pub fn splat(v: u8) -> Self {
            Self(unsafe { vdupq_n_u8(v) })
        }

        #[inline(always)]
        pub fn min(self, o: Self) -> Self {
            Self(unsafe { vminq_u8(self.0, o.0) })
        }

        #[inline(always)]
        pub fn max(self, o: Self) -> Self {
            Self(unsafe { vmaxq_u8(self.0, o.0) })
        }

        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            Self(unsafe { vaddq_u8(self.0, o.0) })
        }
    }

    impl Dots {
        /// All sums start with `start`.
        #[inline(always)]
        pub fn new(start: i32) -> Self {
            Dots {
                parts: unsafe { [vdupq_n_s32(0); 8] },
                start,
            }
        }

        /// Makes sum `i` that of `a * b`, lane by lane.
        #[inline(always)]
        pub fn add(&mut self, i: usize, a: I16x8, b: I16x8) {
            self.parts[i] = unsafe {
                let lo = vmull_s16(vget_low_s16(a.0), vget_low_s16(b.0));
                vmlal_high_s16(lo, a.0, b.0)
            };
        }

        /// The sums, shifted right by `n`, rounded, and saturated to 16 bits.
        #[inline(always)]
        pub fn finish(self, n: u32) -> I16x8 {
            unsafe {
                let p = self.parts;
                let four = |a, b, c, d| vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
                let start = vdupq_n_s32(self.start);
                let lo = vaddq_s32(four(p[0], p[1], p[2], p[3]), start);
                let hi = vaddq_s32(four(p[4], p[5], p[6], p[7]), start);
                I32x8(lo, hi).round_shr_narrow(n)
            }
        }
    }

    impl I32x8 {
        #[inline(always)]
        pub fn splat(v: i32) -> Self {
            unsafe { Self(vdupq_n_s32(v), vdupq_n_s32(v)) }
        }

        /// `a * ta + b * tb`.
        #[inline(always)]
        pub fn products(a: I16x8, ta: i16, b: I16x8, tb: i16) -> Self {
            unsafe {
                let lo = vmull_n_s16(vget_low_s16(a.0), ta);
                let hi = vmull_high_n_s16(a.0, ta);
                Self(
                    vmlal_n_s16(lo, vget_low_s16(b.0), tb),
                    vmlal_high_n_s16(hi, b.0, tb),
                )
            }
        }

        /// `(self + 2^(n - 1)) >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn round_shr_narrow(self, n: u32) -> I16x8 {
            macro_rules! narrow {
                ($n:literal) => {
                    vqrshrn_high_n_s32::<$n>(vqrshrn_n_s32::<$n>(self.0), self.1)
                };
            }
            unsafe {
                I16x8(match n {
                    2 => narrow!(2),
                    4 => narrow!(4),
                    6 => narrow!(6),
                    8 => narrow!(8),
                    10 => narrow!(10),
                    _ => {
                        let by = vdupq_n_s32(-(n as i32));
                        let lo = vqmovn_s32(vrshlq_s32(self.0, by));
                        vqmovn_high_s32(lo, vrshlq_s32(self.1, by))
                    }
                })
            }
        }

        /// `self + a * ta + b * tb`.
        #[inline(always)]
        pub fn add_products(self, a: I16x8, ta: i16, b: I16x8, tb: i16) -> Self {
            unsafe {
                let lo = vmlal_n_s16(self.0, vget_low_s16(a.0), ta);
                let hi = vmlal_high_n_s16(self.1, a.0, ta);
                Self(
                    vmlal_n_s16(lo, vget_low_s16(b.0), tb),
                    vmlal_high_n_s16(hi, b.0, tb),
                )
            }
        }

        /// `self + a * ma + b * mb`, lane by lane.
        #[inline(always)]
        pub fn add_lanes(self, a: I16x8, ma: I16x8, b: I16x8, mb: I16x8) -> Self {
            unsafe {
                let lo = vmlal_s16(self.0, vget_low_s16(a.0), vget_low_s16(ma.0));
                let hi = vmlal_high_s16(self.1, a.0, ma.0);
                Self(
                    vmlal_s16(lo, vget_low_s16(b.0), vget_low_s16(mb.0)),
                    vmlal_high_s16(hi, b.0, mb.0),
                )
            }
        }

        /// `self >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn shr_narrow(self, n: u32) -> I16x8 {
            unsafe {
                let by = vdupq_n_s32(-(n as i32));
                let lo = vqmovn_s32(vshlq_s32(self.0, by));
                I16x8(vqmovn_high_s32(lo, vshlq_s32(self.1, by)))
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use super::{Dots, I16x8, I32x8, Shift, U8x16};
    use std::arch::x86_64::*;

    pub type V8 = __m128i;
    pub type VShift = __m128i;
    pub type VMask = __m128i;
    pub type V16 = __m128i;
    pub type V32 = __m128i;

    // SAFETY, for this module: SSE2 is part of the x86_64 baseline, and the
    // loads and stores access exactly the eight lanes of their array.
    impl I16x8 {
        #[inline(always)]
        pub fn load(s: &[i16; 8]) -> Self {
            Self(unsafe { _mm_loadu_si128(s.as_ptr() as *const __m128i) })
        }

        #[inline(always)]
        pub fn load_u16(s: &[u16; 8]) -> Self {
            Self(unsafe { _mm_loadu_si128(s.as_ptr() as *const __m128i) })
        }

        #[inline(always)]
        pub fn load_u8(s: &[u8; 8]) -> Self {
            unsafe {
                Self(_mm_unpacklo_epi8(
                    _mm_loadl_epi64(s.as_ptr() as *const _),
                    _mm_setzero_si128(),
                ))
            }
        }

        #[inline(always)]
        pub fn store(self, d: &mut [i16; 8]) {
            unsafe { _mm_storeu_si128(d.as_mut_ptr() as *mut __m128i, self.0) }
        }

        /// Stores lanes as bytes, which clips them.
        #[inline(always)]
        pub fn store_u8(self, d: &mut [u8; 8]) {
            unsafe { _mm_storel_epi64(d.as_mut_ptr() as *mut _, _mm_packus_epi16(self.0, self.0)) }
        }

        #[inline(always)]
        pub fn store_u16(self, d: &mut [u16; 8]) {
            unsafe { _mm_storeu_si128(d.as_mut_ptr() as *mut __m128i, self.0) }
        }

        #[inline(always)]
        pub fn load_halves(lo: &[i16; 4], hi: &[i16; 4]) -> Self {
            unsafe {
                let lo = _mm_loadl_epi64(lo.as_ptr() as *const _);
                Self(_mm_unpacklo_epi64(
                    lo,
                    _mm_loadl_epi64(hi.as_ptr() as *const _),
                ))
            }
        }

        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            Self(unsafe { _mm_add_epi16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn sub(self, o: Self) -> Self {
            Self(unsafe { _mm_sub_epi16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn abs(self) -> Self {
            Self(unsafe { _mm_max_epi16(self.0, _mm_sub_epi16(_mm_setzero_si128(), self.0)) })
        }

        #[inline(always)]
        pub fn min(self, o: Self) -> Self {
            Self(unsafe { _mm_min_epi16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn max(self, o: Self) -> Self {
            Self(unsafe { _mm_max_epi16(self.0, o.0) })
        }

        /// `-self` in the lanes where `sign` is negative.
        #[inline(always)]
        pub fn negate_if(self, sign: Self) -> Self {
            unsafe {
                let mask = _mm_srai_epi16::<15>(sign.0);
                Self(_mm_sub_epi16(_mm_xor_si128(self.0, mask), mask))
            }
        }

        #[inline(always)]
        pub fn from_i32(s: &[i32; 8]) -> Self {
            unsafe {
                let at = s.as_ptr() as *const __m128i;
                Self(_mm_packs_epi32(
                    _mm_loadu_si128(at),
                    _mm_loadu_si128(at.add(1)),
                ))
            }
        }

        /// `(self * a + o * b + 2^11) >> 12`, for results that fit.
        #[inline(always)]
        pub fn rotate(self, o: Self, a: i16, b: i16) -> Self {
            I32x8::splat(1 << 11)
                .add_products(self, a, o, b)
                .shr_narrow(12)
        }

        /// `(self * a + 2^11) >> 12`, for results that fit.
        #[inline(always)]
        pub fn scale(self, a: i16) -> Self {
            // The rounding constant is the second factor of each pair.
            unsafe {
                let by = _mm_set1_epi32(a as u16 as i32 | 2048 << 16);
                let one = _mm_set1_epi16(1);
                let lo = _mm_madd_epi16(_mm_unpacklo_epi16(self.0, one), by);
                let hi = _mm_madd_epi16(_mm_unpackhi_epi16(self.0, one), by);
                Self(_mm_packs_epi32(
                    _mm_srai_epi32::<12>(lo),
                    _mm_srai_epi32::<12>(hi),
                ))
            }
        }

        /// Exchanges rows and columns of eight vectors.
        #[inline(always)]
        pub fn transpose(v: &mut [Self; 8]) {
            unsafe {
                for _ in 0..3 {
                    let from = *v;
                    for i in 0..4 {
                        v[2 * i] = Self(_mm_unpacklo_epi16(from[i].0, from[i + 4].0));
                        v[2 * i + 1] = Self(_mm_unpackhi_epi16(from[i].0, from[i + 4].0));
                    }
                }
            }
        }

        /// The sums of neighbouring lanes, of `self` and then of `o`.
        #[inline(always)]
        pub fn pair_sums(self, o: Self) -> Self {
            unsafe {
                let one = _mm_set1_epi16(1);
                Self(_mm_packs_epi32(
                    _mm_madd_epi16(self.0, one),
                    _mm_madd_epi16(o.0, one),
                ))
            }
        }

        /// Lanes moved up by `n`, from 1 to 7, and those that this moves out,
        /// with zeros for the others.
        #[inline(always)]
        pub fn moved_up(self, n: u32) -> [Self; 2] {
            macro_rules! moved {
                ($up:literal, $down:literal) => {
                    [
                        Self(_mm_slli_si128::<$up>(self.0)),
                        Self(_mm_srli_si128::<$down>(self.0)),
                    ]
                };
            }
            unsafe {
                match n {
                    1 => moved!(2, 14),
                    2 => moved!(4, 12),
                    3 => moved!(6, 10),
                    4 => moved!(8, 8),
                    5 => moved!(10, 6),
                    6 => moved!(12, 4),
                    _ => moved!(14, 2),
                }
            }
        }

        /// The first four lanes, then zeros.
        #[inline(always)]
        pub fn low_half(self) -> Self {
            Self(unsafe { _mm_move_epi64(self.0) })
        }

        /// The last four lanes, moved to the second to fifth, and zeros.
        #[inline(always)]
        pub fn moved_down_3(self) -> Self {
            Self(unsafe { _mm_slli_si128::<2>(_mm_srli_si128::<8>(self.0)) })
        }

        /// The sum of all squares, each times its weight.
        #[inline(always)]
        pub fn weigh_squares(self, weights: &[i32; 8]) -> i32 {
            let mut lanes = [0i16; 8];
            self.store(&mut lanes);
            lanes
                .iter()
                .zip(weights)
                .map(|(&v, w)| v as i32 * v as i32 * w)
                .sum()
        }

        /// `(self + o + 1) >> 1`, for lanes of up to 16383.
        #[inline(always)]
        pub fn mean(self, o: Self) -> Self {
            Self(unsafe { _mm_avg_epu16(self.0, o.0) })
        }

        /// `sum` plus `min(|self - o|, max(limit - (|self - o| >> n), 0))` with
        /// the sign of `self - o`.
        #[inline(always)]
        pub fn add_constrained(self, sum: Self, o: Self, limit: Self, n: u32) -> Self {
            let difference = self.sub(o);
            let size = difference.abs();
            let limited = size.min(limit.sub(size.shr(n)).max(Self::splat(0)));
            sum.add(limited.negate_if(difference))
        }

        /// Four lanes of each value.
        #[inline(always)]
        pub fn halves(lo: i16, hi: i16) -> Self {
            Self(unsafe { _mm_unpacklo_epi64(_mm_set1_epi16(lo), _mm_set1_epi16(hi)) })
        }

        #[inline(always)]
        pub fn times3(self) -> Self {
            Self(unsafe { _mm_add_epi16(self.0, _mm_add_epi16(self.0, self.0)) })
        }

        #[inline(always)]
        pub fn and(self, o: Self) -> Self {
            Self(unsafe { _mm_and_si128(self.0, o.0) })
        }

        /// `self & !o`.
        #[inline(always)]
        pub fn and_not(self, o: Self) -> Self {
            Self(unsafe { _mm_andnot_si128(o.0, self.0) })
        }

        /// All ones in the lanes that are greater than those of `o`.
        #[inline(always)]
        pub fn greater(self, o: Self) -> Self {
            Self(unsafe { _mm_cmpgt_epi16(self.0, o.0) })
        }

        /// `self` where `mask` is all ones, `o` where it is 0.
        #[inline(always)]
        pub fn select(self, o: Self, mask: Self) -> Self {
            Self(unsafe {
                _mm_or_si128(_mm_and_si128(mask.0, self.0), _mm_andnot_si128(mask.0, o.0))
            })
        }

        /// Whether any lane of a mask is set.
        #[inline(always)]
        pub fn any(self) -> bool {
            unsafe { _mm_movemask_epi8(self.0) != 0 }
        }

        /// Shifts lanes right as unsigned numbers.
        #[inline(always)]
        pub fn shr_unsigned<const N: i32>(self) -> Self {
            Self(unsafe { _mm_srli_epi16::<N>(self.0) })
        }

        #[inline(always)]
        pub fn add_bytes(self, s: &[u8; 8], by: U8x16) -> Self {
            self.mul_lanes(Self::load_u8(s), by.low_half())
        }

        #[inline(always)]
        pub fn sub_bytes(self, s: &[u8; 8], by: U8x16) -> Self {
            self.sub(Self::splat(0).mul_lanes(Self::load_u8(s), by.low_half()))
        }

        /// Stores lanes as bytes, clipped to 0 and 255.
        #[inline(always)]
        pub fn store_u8_saturated(self, d: &mut [u8; 8]) {
            self.store_u8(d)
        }

        #[inline(always)]
        pub fn splat(v: i16) -> Self {
            Self(unsafe { _mm_set1_epi16(v) })
        }

        /// `self + a * b`, modulo 2^16.
        #[inline(always)]
        pub fn mul_add(self, a: Self, b: i16) -> Self {
            Self(unsafe { _mm_add_epi16(self.0, _mm_mullo_epi16(a.0, _mm_set1_epi16(b))) })
        }

        /// `self + a * b`, lane by lane and modulo 2^16.
        #[inline(always)]
        pub fn mul_lanes(self, a: Self, b: Self) -> Self {
            Self(unsafe { _mm_add_epi16(self.0, _mm_mullo_epi16(a.0, b.0)) })
        }

        #[inline(always)]
        pub fn saturating_add(self, o: Self) -> Self {
            Self(unsafe { _mm_adds_epi16(self.0, o.0) })
        }

        /// Shifts lanes left, modulo 2^16.
        #[inline(always)]
        pub fn shl(self, n: u32) -> Self {
            Self(unsafe { _mm_sll_epi16(self.0, _mm_cvtsi32_si128(n as i32)) })
        }

        #[inline(always)]
        pub fn shr(self, n: u32) -> Self {
            Self(unsafe { _mm_sra_epi16(self.0, _mm_cvtsi32_si128(n as i32)) })
        }

        /// `(self + 2^(n - 1)) >> n` for `n` of at least 1, without overflow.
        #[inline(always)]
        pub fn round_shr(self, n: u32) -> Self {
            unsafe {
                let half = _mm_sra_epi16(self.0, _mm_cvtsi32_si128(n as i32 - 1));
                let odd = _mm_and_si128(half, _mm_set1_epi16(1));
                Self(_mm_add_epi16(_mm_srai_epi16::<1>(half), odd))
            }
        }

        #[inline(always)]
        pub fn clamp(self, lo: i16, hi: i16) -> Self {
            Self(unsafe {
                _mm_min_epi16(
                    _mm_max_epi16(self.0, _mm_set1_epi16(lo)),
                    _mm_set1_epi16(hi),
                )
            })
        }
    }

    impl Shift {
        #[inline(always)]
        pub fn right(n: u32) -> Self {
            unsafe {
                Self(
                    _mm_cvtsi32_si128(n as i32),
                    _mm_set1_epi8((0xffu32 >> n) as i8),
                )
            }
        }
    }

    impl U8x16 {
        /// The first eight bytes in 16 bits.
        #[inline(always)]
        fn low_half(self) -> I16x8 {
            I16x8(unsafe { _mm_unpacklo_epi8(self.0, _mm_setzero_si128()) })
        }

        #[inline(always)]
        pub fn load(s: &[u8; 16]) -> Self {
            Self(unsafe { _mm_loadu_si128(s.as_ptr() as *const __m128i) })
        }

        /// Clips to 0 and 255.
        #[inline(always)]
        pub fn narrow(v: [I16x8; 2]) -> Self {
            Self(unsafe { _mm_packus_epi16(v[0].0, v[1].0) })
        }

        /// Shifts right by `n`, rounding, and clips to 0 and 255.
        #[inline(always)]
        pub fn narrow_round(v: [I16x8; 2], n: u32) -> Self {
            match n {
                0 => Self::narrow(v),
                _ => Self::narrow([v[0].round_shr(n), v[1].round_shr(n)]),
            }
        }

        /// The first eight bytes.
        #[inline(always)]
        pub fn low(self) -> [u8; 8] {
            let mut out = [0; 8];
            self.store_low(&mut out);
            out
        }

        /// The last eight bytes.
        #[inline(always)]
        pub fn high(self) -> [u8; 8] {
            let mut out = [0; 8];
            self.store_high(&mut out);
            out
        }

        /// Stores the first eight bytes.
        #[inline(always)]
        pub fn store_low(self, d: &mut [u8; 8]) {
            unsafe { _mm_storel_epi64(d.as_mut_ptr() as *mut _, self.0) }
        }

        /// Stores the last eight bytes.
        #[inline(always)]
        pub fn store_high(self, d: &mut [u8; 8]) {
            unsafe {
                _mm_storel_epi64(d.as_mut_ptr() as *mut _, _mm_unpackhi_epi64(self.0, self.0))
            }
        }

        /// `sum` plus `min(|self - o|, max(limit - (|self - o| >> shift), 0))`
        /// with the sign of `self - o`, all as signed bytes.
        #[inline(always)]
        pub fn add_constrained(self, sum: Self, o: Self, limit: Self, shift: Shift) -> Self {
            unsafe {
                let below = _mm_subs_epu8(o.0, self.0);
                let size = _mm_or_si128(_mm_subs_epu8(self.0, o.0), below);
                let shifted = _mm_and_si128(_mm_srl_epi16(size, shift.0), shift.1);
                let limited = _mm_min_epu8(size, _mm_subs_epu8(limit.0, shifted));
                // All ones unless `self` is less than `o`.
                let positive = _mm_cmpeq_epi8(below, _mm_setzero_si128());
                let sign = _mm_andnot_si128(positive, _mm_set1_epi8(-1));
                sum.add(Self(_mm_sub_epi8(_mm_xor_si128(limited, sign), sign)))
            }
        }

        #[inline(always)]
        pub fn quarters(rows: [&[u8; 4]; 4]) -> Self {
            unsafe {
                let [a, b, c, d] = rows.map(|row| _mm_cvtsi32_si128(i32::from_ne_bytes(*row)));
                Self(_mm_unpacklo_epi64(
                    _mm_unpacklo_epi32(a, b),
                    _mm_unpacklo_epi32(c, d),
                ))
            }
        }

        #[inline(always)]
        pub fn to_quarters(self) -> [[u8; 4]; 4] {
            unsafe {
                let v = self.0;
                [
                    _mm_cvtsi128_si32(v),
                    _mm_cvtsi128_si32(_mm_srli_si128::<4>(v)),
                    _mm_cvtsi128_si32(_mm_srli_si128::<8>(v)),
                    _mm_cvtsi128_si32(_mm_srli_si128::<12>(v)),
                ]
                .map(i32::to_ne_bytes)
            }
        }

        /// `(self + 2^(N - 1)) >> N` for signed bytes.
        #[inline(always)]
        pub fn round_shr_signed<const N: i32>(self) -> Self {
            {
                let half = Self::splat(1 << (N - 1));
                self.add(half).shr_signed::<N>()
            }
        }

        /// `self * by` for signed bytes, by halves.
        #[inline(always)]
        pub fn times_signed(self, by: i8) -> [I16x8; 2] {
            unsafe {
                // The bytes in the upper half of a lane, shifted down.
                let lo = _mm_srai_epi16::<8>(_mm_unpacklo_epi8(self.0, self.0));
                let hi = _mm_srai_epi16::<8>(_mm_unpackhi_epi8(self.0, self.0));
                let zero = I16x8::splat(0);
                [
                    zero.mul_add(I16x8(lo), by as i16),
                    zero.mul_add(I16x8(hi), by as i16),
                ]
            }
        }

        /// `sum + self` for signed bytes, by halves.
        #[inline(always)]
        pub fn add_signed_to(self, sum: [I16x8; 2]) -> [I16x8; 2] {
            unsafe {
                let lo = _mm_srai_epi16::<8>(_mm_unpacklo_epi8(self.0, self.0));
                let hi = _mm_srai_epi16::<8>(_mm_unpackhi_epi8(self.0, self.0));
                [sum[0].add(I16x8(lo)), sum[1].add(I16x8(hi))]
            }
        }

        /// `(v + 2^3) >> 4`, for results that fit signed bytes.
        #[inline(always)]
        pub fn narrow_signed_round_shr4(v: [I16x8; 2]) -> Self {
            unsafe {
                let round = |v: I16x8| _mm_srai_epi16::<4>(_mm_add_epi16(v.0, _mm_set1_epi16(8)));
                Self(_mm_packs_epi16(round(v[0]), round(v[1])))
            }
        }

        /// `self + by`, clipped to 0 and 255, where `by` is signed.
        #[inline(always)]
        pub fn move_by(self, by: Self) -> Self {
            {
                let sign = Self::splat(0x80);
                self.xor(sign).add_signed(by).xor(sign)
            }
        }

        /// Each value four times.
        #[inline(always)]
        pub fn spread(v: [u8; 4]) -> Self {
            unsafe {
                let v = _mm_cvtsi32_si128(i32::from_ne_bytes(v));
                let v = _mm_unpacklo_epi8(v, v);
                Self(_mm_unpacklo_epi16(v, v))
            }
        }

        /// Shifts bytes right as unsigned numbers.
        #[inline(always)]
        pub fn shr<const N: i32>(self) -> Self {
            unsafe {
                let shifted = _mm_srli_epi16::<N>(self.0);
                Self(_mm_and_si128(shifted, _mm_set1_epi8((0xffu32 >> N) as i8)))
            }
        }

        /// Shifts signed bytes right.
        #[inline(always)]
        pub fn shr_signed<const N: i32>(self) -> Self {
            unsafe {
                let offset = Self::splat(0x80);
                let shifted = self.xor(offset).shr::<N>();
                Self(_mm_sub_epi8(shifted.0, offset.shr::<N>().0))
            }
        }

        /// `|self - o|`.
        #[inline(always)]
        pub fn distance(self, o: Self) -> Self {
            Self(unsafe { _mm_or_si128(_mm_subs_epu8(self.0, o.0), _mm_subs_epu8(o.0, self.0)) })
        }

        #[inline(always)]
        pub fn and(self, o: Self) -> Self {
            Self(unsafe { _mm_and_si128(self.0, o.0) })
        }

        /// `self & !o`.
        #[inline(always)]
        pub fn and_not(self, o: Self) -> Self {
            Self(unsafe { _mm_andnot_si128(o.0, self.0) })
        }

        #[inline(always)]
        pub fn xor(self, o: Self) -> Self {
            Self(unsafe { _mm_xor_si128(self.0, o.0) })
        }

        /// `self` where `mask` is all ones, `o` where it is 0.
        #[inline(always)]
        pub fn select(self, o: Self, mask: Self) -> Self {
            Self(unsafe {
                _mm_or_si128(_mm_and_si128(mask.0, self.0), _mm_andnot_si128(mask.0, o.0))
            })
        }

        /// All ones in the lanes that are at most those of `o`.
        #[inline(always)]
        pub fn at_most(self, o: Self) -> Self {
            Self(unsafe { _mm_cmpeq_epi8(_mm_min_epu8(self.0, o.0), self.0) })
        }

        /// Whether any lane of a mask is set.
        #[inline(always)]
        pub fn any(self) -> bool {
            unsafe { _mm_movemask_epi8(self.0) != 0 }
        }

        /// `self + o`, at most 255.
        #[inline(always)]
        pub fn saturating_add(self, o: Self) -> Self {
            Self(unsafe { _mm_adds_epu8(self.0, o.0) })
        }

        /// `self - o`, at least 0.
        #[inline(always)]
        pub fn saturating_sub(self, o: Self) -> Self {
            Self(unsafe { _mm_subs_epu8(self.0, o.0) })
        }

        /// `self + o` for signed bytes, saturated.
        #[inline(always)]
        pub fn add_signed(self, o: Self) -> Self {
            Self(unsafe { _mm_adds_epi8(self.0, o.0) })
        }

        /// `self - o` for signed bytes, saturated.
        #[inline(always)]
        pub fn sub_signed(self, o: Self) -> Self {
            Self(unsafe { _mm_subs_epi8(self.0, o.0) })
        }

        /// `sum + self`, by halves.
        #[inline(always)]
        pub fn add_bytes_to(self, sum: [I16x8; 2]) -> [I16x8; 2] {
            unsafe {
                let zero = _mm_setzero_si128();
                [
                    I16x8(_mm_add_epi16(sum[0].0, _mm_unpacklo_epi8(self.0, zero))),
                    I16x8(_mm_add_epi16(sum[1].0, _mm_unpackhi_epi8(self.0, zero))),
                ]
            }
        }

        /// `sum - self`, by halves.
        #[inline(always)]
        pub fn sub_bytes_from(self, sum: [I16x8; 2]) -> [I16x8; 2] {
            unsafe {
                let zero = _mm_setzero_si128();
                [
                    I16x8(_mm_sub_epi16(sum[0].0, _mm_unpacklo_epi8(self.0, zero))),
                    I16x8(_mm_sub_epi16(sum[1].0, _mm_unpackhi_epi8(self.0, zero))),
                ]
            }
        }

        /// Exchanges rows and columns of the 8x8 bytes in the first halves, and
        /// of those in the second halves.
        #[inline(always)]
        pub fn transpose(v: &mut [Self; 8]) {
            unsafe {
                let half = |a: [__m128i; 4]| {
                    let b = [
                        _mm_unpacklo_epi16(a[0], a[1]),
                        _mm_unpackhi_epi16(a[0], a[1]),
                        _mm_unpacklo_epi16(a[2], a[3]),
                        _mm_unpackhi_epi16(a[2], a[3]),
                    ];
                    [
                        _mm_unpacklo_epi32(b[0], b[2]),
                        _mm_unpackhi_epi32(b[0], b[2]),
                        _mm_unpacklo_epi32(b[1], b[3]),
                        _mm_unpackhi_epi32(b[1], b[3]),
                    ]
                };
                let from = *v;
                let lo = half([0, 2, 4, 6].map(|i| _mm_unpacklo_epi8(from[i].0, from[i + 1].0)));
                let hi = half([0, 2, 4, 6].map(|i| _mm_unpackhi_epi8(from[i].0, from[i + 1].0)));
                for i in 0..4 {
                    v[2 * i].0 = _mm_unpacklo_epi64(lo[i], hi[i]);
                    v[2 * i + 1].0 = _mm_unpackhi_epi64(lo[i], hi[i]);
                }
            }
        }

        /// `(self + o + 1) >> 1`.
        #[inline(always)]
        pub fn mean(self, o: Self) -> Self {
            Self(unsafe { _mm_avg_epu8(self.0, o.0) })
        }

        /// `self * by`, modulo 2^16.
        #[inline(always)]
        pub fn products(self, by: U8x16) -> [I16x8; 2] {
            self.add_to([I16x8::splat(0); 2], by)
        }

        /// `sum + self * by`, modulo 2^16.
        #[inline(always)]
        pub fn add_to(self, sum: [I16x8; 2], by: U8x16) -> [I16x8; 2] {
            unsafe {
                let zero = _mm_setzero_si128();
                let (lo, hi) = (
                    _mm_unpacklo_epi8(self.0, zero),
                    _mm_unpackhi_epi8(self.0, zero),
                );
                let by = by.low_half();
                [
                    sum[0].mul_lanes(I16x8(lo), by),
                    sum[1].mul_lanes(I16x8(hi), by),
                ]
            }
        }

        /// `sum - self * by`, modulo 2^16.
        #[inline(always)]
        pub fn subtract_from(self, sum: [I16x8; 2], by: U8x16) -> [I16x8; 2] {
            unsafe {
                let zero = _mm_setzero_si128();
                let (lo, hi) = (
                    _mm_unpacklo_epi8(self.0, zero),
                    _mm_unpackhi_epi8(self.0, zero),
                );
                let by = I16x8::splat(0).sub(by.low_half());
                [
                    sum[0].mul_lanes(I16x8(lo), by),
                    sum[1].mul_lanes(I16x8(hi), by),
                ]
            }
        }

        #[inline(always)]
        pub fn halves(lo: &[u8; 8], hi: &[u8; 8]) -> Self {
            unsafe {
                let lo = _mm_loadl_epi64(lo.as_ptr() as *const _);
                Self(_mm_unpacklo_epi64(
                    lo,
                    _mm_loadl_epi64(hi.as_ptr() as *const _),
                ))
            }
        }

        #[inline(always)]
        pub fn store(self, d: &mut [u8; 16]) {
            unsafe { _mm_storeu_si128(d.as_mut_ptr() as *mut __m128i, self.0) }
        }

        #[inline(always)]
        pub fn splat(v: u8) -> Self {
            Self(unsafe { _mm_set1_epi8(v as i8) })
        }

        #[inline(always)]
        pub fn min(self, o: Self) -> Self {
            Self(unsafe { _mm_min_epu8(self.0, o.0) })
        }

        #[inline(always)]
        pub fn max(self, o: Self) -> Self {
            Self(unsafe { _mm_max_epu8(self.0, o.0) })
        }

        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            Self(unsafe { _mm_add_epi8(self.0, o.0) })
        }
    }

    impl Dots {
        /// All sums start with `start`.
        #[inline(always)]
        pub fn new(start: i32) -> Self {
            Dots {
                parts: unsafe { [_mm_setzero_si128(); 8] },
                start,
            }
        }

        /// Makes sum `i` that of `a * b`, lane by lane.
        #[inline(always)]
        pub fn add(&mut self, i: usize, a: I16x8, b: I16x8) {
            self.parts[i] = unsafe { _mm_madd_epi16(a.0, b.0) };
        }

        /// The sums, shifted right by `n`, rounded, and saturated to 16 bits.
        #[inline(always)]
        pub fn finish(self, n: u32) -> I16x8 {
            unsafe {
                let p = self.parts;
                let two = |a, b| _mm_add_epi32(_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
                let four = |a, b, c, d| {
                    let (a, b) = (two(a, b), two(c, d));
                    _mm_add_epi32(_mm_unpacklo_epi64(a, b), _mm_unpackhi_epi64(a, b))
                };
                let start = _mm_set1_epi32(self.start);
                let lo = _mm_add_epi32(four(p[0], p[1], p[2], p[3]), start);
                let hi = _mm_add_epi32(four(p[4], p[5], p[6], p[7]), start);
                I32x8(lo, hi).round_shr_narrow(n)
            }
        }
    }

    impl I32x8 {
        #[inline(always)]
        pub fn splat(v: i32) -> Self {
            unsafe { Self(_mm_set1_epi32(v), _mm_set1_epi32(v)) }
        }

        /// `a * ta + b * tb`.
        #[inline(always)]
        pub fn products(a: I16x8, ta: i16, b: I16x8, tb: i16) -> Self {
            Self::splat(0).add_products(a, ta, b, tb)
        }

        /// `(self + 2^(n - 1)) >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn round_shr_narrow(self, n: u32) -> I16x8 {
            self.add(Self::splat(1 << (n - 1))).shr_narrow(n)
        }

        #[inline(always)]
        fn add(self, o: Self) -> Self {
            unsafe { Self(_mm_add_epi32(self.0, o.0), _mm_add_epi32(self.1, o.1)) }
        }

        /// `self + a * ta + b * tb`.
        #[inline(always)]
        pub fn add_products(self, a: I16x8, ta: i16, b: I16x8, tb: i16) -> Self {
            unsafe {
                let taps = _mm_set1_epi32((ta as u16 as u32 | (tb as u16 as u32) << 16) as i32);
                let lo = _mm_madd_epi16(_mm_unpacklo_epi16(a.0, b.0), taps);
                let hi = _mm_madd_epi16(_mm_unpackhi_epi16(a.0, b.0), taps);
                Self(_mm_add_epi32(self.0, lo), _mm_add_epi32(self.1, hi))
            }
        }

        /// `self + a * ma + b * mb`, lane by lane.
        #[inline(always)]
        pub fn add_lanes(self, a: I16x8, ma: I16x8, b: I16x8, mb: I16x8) -> Self {
            unsafe {
                let lo =
                    _mm_madd_epi16(_mm_unpacklo_epi16(a.0, b.0), _mm_unpacklo_epi16(ma.0, mb.0));
                let hi =
                    _mm_madd_epi16(_mm_unpackhi_epi16(a.0, b.0), _mm_unpackhi_epi16(ma.0, mb.0));
                Self(_mm_add_epi32(self.0, lo), _mm_add_epi32(self.1, hi))
            }
        }

        /// `self >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn shr_narrow(self, n: u32) -> I16x8 {
            unsafe {
                let by = _mm_cvtsi32_si128(n as i32);
                I16x8(_mm_packs_epi32(
                    _mm_sra_epi32(self.0, by),
                    _mm_sra_epi32(self.1, by),
                ))
            }
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod imp {
    use super::{Dots, I16x8, I32x8, Shift, U8x16};
    use std::array::from_fn;

    pub type V8 = [u8; 16];
    pub type VShift = u32;
    pub type VMask = ();
    pub type V16 = [i16; 8];
    pub type V32 = [i32; 4];

    impl I16x8 {
        #[inline(always)]
        pub fn load(s: &[i16; 8]) -> Self {
            Self(*s)
        }

        #[inline(always)]
        pub fn load_u16(s: &[u16; 8]) -> Self {
            Self(s.map(|v| v as i16))
        }

        #[inline(always)]
        pub fn load_u8(s: &[u8; 8]) -> Self {
            Self(s.map(|v| v as i16))
        }

        #[inline(always)]
        pub fn store(self, d: &mut [i16; 8]) {
            *d = self.0;
        }

        /// Stores the lower bytes.
        #[inline(always)]
        pub fn store_u8(self, d: &mut [u8; 8]) {
            *d = self.0.map(|v| v as u8);
        }

        #[inline(always)]
        pub fn store_u16(self, d: &mut [u16; 8]) {
            *d = self.0.map(|v| v as u16);
        }

        #[inline(always)]
        pub fn load_halves(lo: &[i16; 4], hi: &[i16; 4]) -> Self {
            Self(from_fn(|i| if i < 4 { lo[i] } else { hi[i - 4] }))
        }

        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].wrapping_add(o.0[i])))
        }

        #[inline(always)]
        pub fn sub(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].wrapping_sub(o.0[i])))
        }

        #[inline(always)]
        pub fn abs(self) -> Self {
            Self(self.0.map(i16::wrapping_abs))
        }

        #[inline(always)]
        pub fn min(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].min(o.0[i])))
        }

        #[inline(always)]
        pub fn max(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].max(o.0[i])))
        }

        /// `-self` in the lanes where `sign` is negative.
        #[inline(always)]
        pub fn negate_if(self, sign: Self) -> Self {
            Self(from_fn(|i| {
                if sign.0[i] < 0 {
                    self.0[i].wrapping_neg()
                } else {
                    self.0[i]
                }
            }))
        }

        #[inline(always)]
        pub fn from_i32(s: &[i32; 8]) -> Self {
            Self(s.map(|v| v.clamp(i16::MIN as i32, i16::MAX as i32) as i16))
        }

        /// `(self * a + o * b + 2^11) >> 12`, for results that fit.
        #[inline(always)]
        pub fn rotate(self, o: Self, a: i16, b: i16) -> Self {
            I32x8::splat(1 << 11)
                .add_products(self, a, o, b)
                .shr_narrow(12)
        }

        /// `(self * a + 2^11) >> 12`, for results that fit.
        #[inline(always)]
        pub fn scale(self, a: i16) -> Self {
            self.rotate(self, a, 0)
        }

        /// Exchanges rows and columns of eight vectors.
        #[inline(always)]
        pub fn transpose(v: &mut [Self; 8]) {
            let from = *v;
            *v = from_fn(|i| Self(from_fn(|j| from[j].0[i])));
        }

        /// The sums of neighbouring lanes, of `self` and then of `o`.
        #[inline(always)]
        pub fn pair_sums(self, o: Self) -> Self {
            Self(from_fn(|i| {
                let from = if i < 4 { self.0 } else { o.0 };
                from[i % 4 * 2] + from[i % 4 * 2 + 1]
            }))
        }

        /// Lanes moved up by `n`, from 1 to 7, and those that this moves out,
        /// with zeros for the others.
        #[inline(always)]
        pub fn moved_up(self, n: u32) -> [Self; 2] {
            let n = n as usize;
            [
                Self(from_fn(|i| if i < n { 0 } else { self.0[i - n] })),
                Self(from_fn(|i| if i < n { self.0[8 - n + i] } else { 0 })),
            ]
        }

        /// The first four lanes, then zeros.
        #[inline(always)]
        pub fn low_half(self) -> Self {
            Self(from_fn(|i| if i < 4 { self.0[i] } else { 0 }))
        }

        /// The last four lanes, moved to the second to fifth, and zeros.
        #[inline(always)]
        pub fn moved_down_3(self) -> Self {
            Self(from_fn(|i| {
                if (1..5).contains(&i) {
                    self.0[i + 3]
                } else {
                    0
                }
            }))
        }

        /// The sum of all squares, each times its weight.
        #[inline(always)]
        pub fn weigh_squares(self, weights: &[i32; 8]) -> i32 {
            self.0
                .iter()
                .zip(weights)
                .map(|(&v, w)| v as i32 * v as i32 * w)
                .sum()
        }

        /// `(self + o + 1) >> 1`, for lanes of up to 16383.
        #[inline(always)]
        pub fn mean(self, o: Self) -> Self {
            Self(from_fn(|i| (self.0[i] + o.0[i] + 1) >> 1))
        }

        /// `sum` plus `min(|self - o|, max(limit - (|self - o| >> n), 0))` with
        /// the sign of `self - o`.
        #[inline(always)]
        pub fn add_constrained(self, sum: Self, o: Self, limit: Self, n: u32) -> Self {
            let difference = self.sub(o);
            let size = difference.abs();
            let limited = size.min(limit.sub(size.shr(n)).max(Self::splat(0)));
            sum.add(limited.negate_if(difference))
        }

        /// Four lanes of each value.
        #[inline(always)]
        pub fn halves(lo: i16, hi: i16) -> Self {
            Self(from_fn(|i| if i < 4 { lo } else { hi }))
        }

        #[inline(always)]
        pub fn times3(self) -> Self {
            Self(self.0.map(|v| v.wrapping_mul(3)))
        }

        #[inline(always)]
        pub fn and(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i] & o.0[i]))
        }

        /// `self & !o`.
        #[inline(always)]
        pub fn and_not(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i] & !o.0[i]))
        }

        /// All ones in the lanes that are greater than those of `o`.
        #[inline(always)]
        pub fn greater(self, o: Self) -> Self {
            Self(from_fn(|i| -((self.0[i] > o.0[i]) as i16)))
        }

        /// `self` where `mask` is all ones, `o` where it is 0.
        #[inline(always)]
        pub fn select(self, o: Self, mask: Self) -> Self {
            Self(from_fn(|i| if mask.0[i] != 0 { self.0[i] } else { o.0[i] }))
        }

        /// Whether any lane of a mask is set.
        #[inline(always)]
        pub fn any(self) -> bool {
            self.0.iter().any(|&v| v != 0)
        }

        /// Shifts lanes right as unsigned numbers.
        #[inline(always)]
        pub fn shr_unsigned<const N: i32>(self) -> Self {
            Self(self.0.map(|v| (v as u16 >> N) as i16))
        }

        #[inline(always)]
        pub fn add_bytes(self, s: &[u8; 8], by: U8x16) -> Self {
            self.mul_lanes(Self::load_u8(s), by.low_half())
        }

        #[inline(always)]
        pub fn sub_bytes(self, s: &[u8; 8], by: U8x16) -> Self {
            self.sub(Self::splat(0).mul_lanes(Self::load_u8(s), by.low_half()))
        }

        /// Stores lanes as bytes, clipped to 0 and 255.
        #[inline(always)]
        pub fn store_u8_saturated(self, d: &mut [u8; 8]) {
            *d = self.0.map(|v| v.clamp(0, 255) as u8);
        }

        #[inline(always)]
        pub fn splat(v: i16) -> Self {
            Self([v; 8])
        }

        /// `self + a * b`, modulo 2^16.
        #[inline(always)]
        pub fn mul_add(self, a: Self, b: i16) -> Self {
            Self(from_fn(|i| self.0[i].wrapping_add(a.0[i].wrapping_mul(b))))
        }

        /// `self + a * b`, lane by lane and modulo 2^16.
        #[inline(always)]
        pub fn mul_lanes(self, a: Self, b: Self) -> Self {
            Self(from_fn(|i| {
                self.0[i].wrapping_add(a.0[i].wrapping_mul(b.0[i]))
            }))
        }

        #[inline(always)]
        pub fn saturating_add(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].saturating_add(o.0[i])))
        }

        /// Shifts lanes left, modulo 2^16.
        #[inline(always)]
        pub fn shl(self, n: u32) -> Self {
            Self(self.0.map(|v| v << n))
        }

        #[inline(always)]
        pub fn shr(self, n: u32) -> Self {
            Self(self.0.map(|v| v >> n))
        }

        /// `(self + 2^(n - 1)) >> n` for `n` of at least 1, without overflow.
        #[inline(always)]
        pub fn round_shr(self, n: u32) -> Self {
            Self(self.0.map(|v| (v >> n) + (v >> (n - 1) & 1)))
        }

        #[inline(always)]
        pub fn clamp(self, lo: i16, hi: i16) -> Self {
            Self(self.0.map(|v| v.max(lo).min(hi)))
        }
    }

    impl Shift {
        #[inline(always)]
        pub fn right(n: u32) -> Self {
            Self(n, ())
        }
    }

    impl U8x16 {
        /// The first eight bytes in 16 bits.
        #[inline(always)]
        fn low_half(self) -> I16x8 {
            I16x8(from_fn(|i| self.0[i] as i16))
        }

        #[inline(always)]
        pub fn load(s: &[u8; 16]) -> Self {
            Self(*s)
        }

        /// Clips to 0 and 255.
        #[inline(always)]
        pub fn narrow(v: [I16x8; 2]) -> Self {
            Self(from_fn(|i| v[i / 8].0[i % 8].clamp(0, 255) as u8))
        }

        /// Shifts right by `n`, rounding, and clips to 0 and 255.
        #[inline(always)]
        pub fn narrow_round(v: [I16x8; 2], n: u32) -> Self {
            match n {
                0 => Self::narrow(v),
                _ => Self::narrow([v[0].round_shr(n), v[1].round_shr(n)]),
            }
        }

        /// The first eight bytes.
        #[inline(always)]
        pub fn low(self) -> [u8; 8] {
            let mut out = [0; 8];
            self.store_low(&mut out);
            out
        }

        /// The last eight bytes.
        #[inline(always)]
        pub fn high(self) -> [u8; 8] {
            let mut out = [0; 8];
            self.store_high(&mut out);
            out
        }

        /// Stores the first eight bytes.
        #[inline(always)]
        pub fn store_low(self, d: &mut [u8; 8]) {
            d.copy_from_slice(&self.0[..8]);
        }

        /// Stores the last eight bytes.
        #[inline(always)]
        pub fn store_high(self, d: &mut [u8; 8]) {
            d.copy_from_slice(&self.0[8..]);
        }

        /// `sum` plus `min(|self - o|, max(limit - (|self - o| >> shift), 0))`
        /// with the sign of `self - o`, all as signed bytes.
        #[inline(always)]
        pub fn add_constrained(self, sum: Self, o: Self, limit: Self, shift: Shift) -> Self {
            sum.add(Self(from_fn(|i| {
                let size = self.0[i].abs_diff(o.0[i]);
                let limited = size.min(limit.0[i].saturating_sub(size >> shift.0));
                if self.0[i] < o.0[i] {
                    limited.wrapping_neg()
                } else {
                    limited
                }
            })))
        }

        #[inline(always)]
        pub fn quarters(rows: [&[u8; 4]; 4]) -> Self {
            Self(from_fn(|i| rows[i / 4][i % 4]))
        }

        #[inline(always)]
        pub fn to_quarters(self) -> [[u8; 4]; 4] {
            from_fn(|r| from_fn(|i| self.0[4 * r + i]))
        }

        /// `(self + 2^(N - 1)) >> N` for signed bytes.
        #[inline(always)]
        pub fn round_shr_signed<const N: i32>(self) -> Self {
            Self(
                self.0
                    .map(|v| ((v as i8 as i16 + (1 << (N - 1))) >> N) as u8),
            )
        }

        /// `self * by` for signed bytes, by halves.
        #[inline(always)]
        pub fn times_signed(self, by: i8) -> [I16x8; 2] {
            [0, 1].map(|half| I16x8(from_fn(|i| self.0[8 * half + i] as i8 as i16 * by as i16)))
        }

        /// `sum + self` for signed bytes, by halves.
        #[inline(always)]
        pub fn add_signed_to(self, sum: [I16x8; 2]) -> [I16x8; 2] {
            [0, 1].map(|half| {
                I16x8(from_fn(|i| {
                    sum[half].0[i] + self.0[8 * half + i] as i8 as i16
                }))
            })
        }

        /// `(v + 2^3) >> 4`, for results that fit signed bytes.
        #[inline(always)]
        pub fn narrow_signed_round_shr4(v: [I16x8; 2]) -> Self {
            Self(from_fn(|i| ((v[i / 8].0[i % 8] + 8) >> 4) as u8))
        }

        /// `self + by`, clipped to 0 and 255, where `by` is signed.
        #[inline(always)]
        pub fn move_by(self, by: Self) -> Self {
            Self(from_fn(|i| self.0[i].saturating_add_signed(by.0[i] as i8)))
        }

        /// Each value four times.
        #[inline(always)]
        pub fn spread(v: [u8; 4]) -> Self {
            Self(from_fn(|i| v[i / 4]))
        }

        /// Shifts bytes right as unsigned numbers.
        #[inline(always)]
        pub fn shr<const N: i32>(self) -> Self {
            Self(self.0.map(|v| v >> N))
        }

        /// Shifts signed bytes right.
        #[inline(always)]
        pub fn shr_signed<const N: i32>(self) -> Self {
            Self(self.0.map(|v| (v as i8 >> N) as u8))
        }

        /// `|self - o|`.
        #[inline(always)]
        pub fn distance(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].abs_diff(o.0[i])))
        }

        #[inline(always)]
        pub fn and(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i] & o.0[i]))
        }

        /// `self & !o`.
        #[inline(always)]
        pub fn and_not(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i] & !o.0[i]))
        }

        #[inline(always)]
        pub fn xor(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i] ^ o.0[i]))
        }

        /// `self` where `mask` is all ones, `o` where it is 0.
        #[inline(always)]
        pub fn select(self, o: Self, mask: Self) -> Self {
            Self(from_fn(|i| self.0[i] & mask.0[i] | o.0[i] & !mask.0[i]))
        }

        /// All ones in the lanes that are at most those of `o`.
        #[inline(always)]
        pub fn at_most(self, o: Self) -> Self {
            Self(from_fn(|i| if self.0[i] <= o.0[i] { 255 } else { 0 }))
        }

        /// Whether any lane of a mask is set.
        #[inline(always)]
        pub fn any(self) -> bool {
            self.0 != [0; 16]
        }

        /// `self + o`, at most 255.
        #[inline(always)]
        pub fn saturating_add(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].saturating_add(o.0[i])))
        }

        /// `self - o`, at least 0.
        #[inline(always)]
        pub fn saturating_sub(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].saturating_sub(o.0[i])))
        }

        /// `self + o` for signed bytes, saturated.
        #[inline(always)]
        pub fn add_signed(self, o: Self) -> Self {
            Self(from_fn(|i| {
                (self.0[i] as i8).saturating_add(o.0[i] as i8) as u8
            }))
        }

        /// `self - o` for signed bytes, saturated.
        #[inline(always)]
        pub fn sub_signed(self, o: Self) -> Self {
            Self(from_fn(|i| {
                (self.0[i] as i8).saturating_sub(o.0[i] as i8) as u8
            }))
        }

        /// `sum + self`, by halves.
        #[inline(always)]
        pub fn add_bytes_to(self, sum: [I16x8; 2]) -> [I16x8; 2] {
            [0, 1].map(|half| {
                I16x8(from_fn(|i| {
                    sum[half].0[i].wrapping_add(self.0[8 * half + i] as i16)
                }))
            })
        }

        /// `sum - self`, by halves.
        #[inline(always)]
        pub fn sub_bytes_from(self, sum: [I16x8; 2]) -> [I16x8; 2] {
            [0, 1].map(|half| {
                I16x8(from_fn(|i| {
                    sum[half].0[i].wrapping_sub(self.0[8 * half + i] as i16)
                }))
            })
        }

        /// Exchanges rows and columns of the 8x8 bytes in the first halves, and
        /// of those in the second halves.
        #[inline(always)]
        pub fn transpose(v: &mut [Self; 8]) {
            let from = *v;
            for (r, to) in v.iter_mut().enumerate() {
                to.0 = from_fn(|i| from[i % 8].0[i / 8 * 8 + r]);
            }
        }

        /// `(self + o + 1) >> 1`.
        #[inline(always)]
        pub fn mean(self, o: Self) -> Self {
            Self(from_fn(|i| {
                ((self.0[i] as u16 + o.0[i] as u16 + 1) >> 1) as u8
            }))
        }

        /// `self * by`, modulo 2^16.
        #[inline(always)]
        pub fn products(self, by: U8x16) -> [I16x8; 2] {
            self.add_to([I16x8::splat(0); 2], by)
        }

        /// `sum + self * by`, modulo 2^16.
        #[inline(always)]
        pub fn add_to(self, sum: [I16x8; 2], by: U8x16) -> [I16x8; 2] {
            let half = |k: usize| I16x8(from_fn(|i| self.0[8 * k + i] as i16));
            [
                sum[0].mul_lanes(half(0), by.low_half()),
                sum[1].mul_lanes(half(1), by.low_half()),
            ]
        }

        /// `sum - self * by`, modulo 2^16.
        #[inline(always)]
        pub fn subtract_from(self, sum: [I16x8; 2], by: U8x16) -> [I16x8; 2] {
            let half = |k: usize| I16x8(from_fn(|i| self.0[8 * k + i] as i16));
            let by = I16x8::splat(0).sub(by.low_half());
            [sum[0].mul_lanes(half(0), by), sum[1].mul_lanes(half(1), by)]
        }

        #[inline(always)]
        pub fn halves(lo: &[u8; 8], hi: &[u8; 8]) -> Self {
            Self(from_fn(|i| if i < 8 { lo[i] } else { hi[i - 8] }))
        }

        #[inline(always)]
        pub fn store(self, d: &mut [u8; 16]) {
            *d = self.0;
        }

        #[inline(always)]
        pub fn splat(v: u8) -> Self {
            Self([v; 16])
        }

        #[inline(always)]
        pub fn min(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].min(o.0[i])))
        }

        #[inline(always)]
        pub fn max(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].max(o.0[i])))
        }

        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].wrapping_add(o.0[i])))
        }
    }

    impl Dots {
        /// All sums start with `start`.
        #[inline(always)]
        pub fn new(start: i32) -> Self {
            Dots {
                parts: [[0; 4]; 8],
                start,
            }
        }

        /// Makes sum `i` that of `a * b`, lane by lane.
        #[inline(always)]
        pub fn add(&mut self, i: usize, a: I16x8, b: I16x8) {
            for (k, sum) in self.parts[i].iter_mut().enumerate() {
                *sum = a.0[k] as i32 * b.0[k] as i32 + a.0[k + 4] as i32 * b.0[k + 4] as i32;
            }
        }

        /// The sums, shifted right by `n`, rounded, and saturated to 16 bits.
        #[inline(always)]
        pub fn finish(self, n: u32) -> I16x8 {
            let sum = |i: usize| self.parts[i].iter().sum::<i32>() + self.start;
            I32x8(from_fn(sum), from_fn(|i| sum(i + 4))).round_shr_narrow(n)
        }
    }

    impl I32x8 {
        #[inline(always)]
        pub fn splat(v: i32) -> Self {
            Self([v; 4], [v; 4])
        }

        /// `a * ta + b * tb`.
        #[inline(always)]
        pub fn products(a: I16x8, ta: i16, b: I16x8, tb: i16) -> Self {
            Self::splat(0).add_products(a, ta, b, tb)
        }

        /// `(self + 2^(n - 1)) >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn round_shr_narrow(self, n: u32) -> I16x8 {
            self.add(Self::splat(1 << (n - 1))).shr_narrow(n)
        }

        #[inline(always)]
        fn add(self, o: Self) -> Self {
            Self(
                from_fn(|i| self.0[i].wrapping_add(o.0[i])),
                from_fn(|i| self.1[i].wrapping_add(o.1[i])),
            )
        }

        /// `self + a * ta + b * tb`.
        #[inline(always)]
        pub fn add_products(self, a: I16x8, ta: i16, b: I16x8, tb: i16) -> Self {
            let sum = |i: usize| a.0[i] as i32 * ta as i32 + b.0[i] as i32 * tb as i32;
            Self(
                from_fn(|i| self.0[i] + sum(i)),
                from_fn(|i| self.1[i] + sum(i + 4)),
            )
        }

        /// `self + a * ma + b * mb`, lane by lane.
        #[inline(always)]
        pub fn add_lanes(self, a: I16x8, ma: I16x8, b: I16x8, mb: I16x8) -> Self {
            let sum = |i: usize| a.0[i] as i32 * ma.0[i] as i32 + b.0[i] as i32 * mb.0[i] as i32;
            Self(
                from_fn(|i| self.0[i] + sum(i)),
                from_fn(|i| self.1[i] + sum(i + 4)),
            )
        }

        /// `self >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn shr_narrow(self, n: u32) -> I16x8 {
            let narrow = |v: i32| (v >> n).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            I16x8(from_fn(|i| {
                narrow(if i < 4 { self.0[i] } else { self.1[i - 4] })
            }))
        }
    }
}
