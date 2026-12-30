//! Loops that compilers vectorise, built for more than one instruction set.

use crate::frame::Stored;

/// Compiles a function a second time with AVX2 enabled, and picks the version
/// for the CPU at run time. The source is the same, so there is no separate
/// algorithm to keep correct. `$body` has to be `#[inline(always)]`.
macro_rules! with_avx2 {
    ($(#[$meta:meta])* pub fn $name:ident / $body:ident / $avx2:ident $(<$t:ident: $bound:ident>)? ($($arg:ident: $ty:ty),* $(,)?)) => {
        $(#[$meta])*
        #[allow(clippy::too_many_arguments)]
        pub fn $name$(<$t: $bound>)?($($arg: $ty),*) {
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
        unsafe fn $avx2$(<$t: $bound>)?($($arg: $ty),*) {
            $body($($arg),*)
        }
    };
}

pub(crate) use with_avx2;

/// Eight 16-bit lanes, with the operations the kernels need. Every target has
/// the same semantics: NEON on aarch64, SSE2 on x86_64, plain arrays anywhere
/// else. Loads and stores take arrays, so no operation can go out of bounds.
#[derive(Clone, Copy)]
pub struct I16x8(imp::V16);

#[cfg(not(target_arch = "aarch64"))]
impl I32x8 {
    /// [`I32x8::shr_narrow`] by a constant.
    #[inline(always)]
    pub fn shr_narrow_by<const N: i32>(self) -> I16x8 {
        self.shr_narrow(N as u32)
    }
}

impl I16x8 {
    /// The low halves of eight values that fit 16 bits.
    #[inline(always)]
    pub fn from_wide(s: &[i32; 8]) -> Self {
        // Compilers turn this into one narrowing instruction.
        Self::load(&s.map(|v| v as i16))
    }
}

/// A type that eight lanes of 16 bits are loaded from: samples, of one byte or
/// two, and intermediate values.
pub trait Lane: Copy + Send + Sync + 'static {
    fn load(s: &[Self; 8]) -> I16x8;

    /// `sum + s * by`, modulo 2^16, where `NEGATIVE` tells the sign of `by`.
    #[inline(always)]
    fn mul_add<const NEGATIVE: bool>(sum: I16x8, s: &[Self; 8], by: Factor) -> I16x8 {
        sum.mul_add(Self::load(s), by.signed)
    }

    /// `s * by`, modulo 2^16, for `by` that is not negative.
    #[inline(always)]
    fn mul(s: &[Self; 8], by: Factor) -> I16x8 {
        Self::mul_add::<false>(I16x8::splat(0), s, by)
    }
}

/// A factor from -255 to 255 for [`Lane::mul_add`].
#[derive(Clone, Copy)]
pub struct Factor {
    signed: I16x8,
    #[cfg(target_arch = "aarch64")]
    magnitude: imp::Bytes,
}

impl Factor {
    #[inline(always)]
    pub fn new(v: i16) -> Self {
        Factor {
            signed: I16x8::splat(v),
            #[cfg(target_arch = "aarch64")]
            magnitude: imp::splat_bytes(v.unsigned_abs() as u8),
        }
    }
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
        I16x8::load_samples(s)
    }
}

impl Lane for u8 {
    #[inline(always)]
    fn load(s: &[u8; 8]) -> I16x8 {
        I16x8::load_bytes(s)
    }

    /// NEON multiplies bytes into 16-bit sums without widening them first,
    /// but only when both factors are unsigned.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn mul_add<const NEGATIVE: bool>(sum: I16x8, s: &[u8; 8], by: Factor) -> I16x8 {
        if NEGATIVE {
            sum.sub_bytes(s, by.magnitude)
        } else {
            sum.add_bytes(s, by.magnitude)
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn mul(s: &[u8; 8], by: Factor) -> I16x8 {
        I16x8::mul_bytes(s, by.magnitude)
    }
}

/// How the samples of a finished frame are stored.
pub trait Sample: Lane + Default {
    fn wide(self) -> u16;
    /// Drops the bits above those of the type, which samples do not have.
    fn narrow(v: u16) -> Self;
    /// Stores eight values that are in the range of the type.
    fn store(v: I16x8, d: &mut [Self; 8]);
    /// Stores `(v + 2^(shift - 1)) >> shift`, clamped to `depth` bits, for a
    /// shift of at least 1 that is constant in most callers.
    #[inline(always)]
    fn store_rounded(v: I16x8, shift: u32, depth: u32, d: &mut [Self; 8]) {
        Self::store(v.round_shr(shift).clamp(0, ((1u32 << depth) - 1) as i16), d);
    }
    /// Rows of a frame whose samples are of this type.
    fn of(rows: Stored<'_>) -> Option<&[Self]>;
}

impl Sample for u8 {
    #[inline(always)]
    fn wide(self) -> u16 {
        self as u16
    }

    #[inline(always)]
    fn narrow(v: u16) -> u8 {
        v as u8
    }

    #[inline(always)]
    fn store(v: I16x8, d: &mut [u8; 8]) {
        v.store_bytes(d);
    }

    /// Only the shifts of intermediate samples with 14 bits occur, 6 and 7.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn store_rounded(v: I16x8, shift: u32, _: u32, d: &mut [u8; 8]) {
        match shift {
            6 => v.store_rounded_bytes::<6>(d),
            7 => v.store_rounded_bytes::<7>(d),
            _ => v.round_shr(shift).clamp(0, 255).store_bytes(d),
        }
    }

    #[inline(always)]
    fn of(rows: Stored<'_>) -> Option<&[u8]> {
        match rows {
            Stored::Bytes(rows) => Some(rows),
            Stored::Words(_) => None,
        }
    }
}

impl Sample for u16 {
    #[inline(always)]
    fn wide(self) -> u16 {
        self
    }

    #[inline(always)]
    fn narrow(v: u16) -> u16 {
        v
    }

    #[inline(always)]
    fn store(v: I16x8, d: &mut [u16; 8]) {
        v.store_samples(d);
    }

    #[inline(always)]
    fn of(rows: Stored<'_>) -> Option<&[u16]> {
        match rows {
            Stored::Words(rows) => Some(rows),
            Stored::Bytes(_) => None,
        }
    }
}

impl I16x8 {
    /// Loads the eight values from index `at` on.
    ///
    /// # Safety
    ///
    /// `at + 8` must not exceed the length of `s`.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub unsafe fn load_unchecked<T: Lane>(s: &[T], at: usize) -> Self {
        debug_assert!(at + 8 <= s.len());
        // SAFETY: in bounds by the contract.
        T::load(unsafe { &*(s.as_ptr().add(at) as *const [T; 8]) })
    }

    /// [`Lane::mul_add`] with the eight values from index `at` on.
    ///
    /// # Safety
    ///
    /// `at + 8` must not exceed the length of `s`.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub unsafe fn mul_add_unchecked<T: Lane, const NEGATIVE: bool>(
        self,
        s: &[T],
        at: usize,
        by: Factor,
    ) -> Self {
        debug_assert!(at + 8 <= s.len());
        // SAFETY: in bounds by the contract.
        T::mul_add::<NEGATIVE>(self, unsafe { &*(s.as_ptr().add(at) as *const [T; 8]) }, by)
    }

    /// [`Lane::mul`] with the eight values from index `at` on.
    ///
    /// # Safety
    ///
    /// `at + 8` must not exceed the length of `s`.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub unsafe fn mul_unchecked<T: Lane>(s: &[T], at: usize, by: Factor) -> Self {
        debug_assert!(at + 8 <= s.len());
        // SAFETY: in bounds by the contract.
        T::mul(unsafe { &*(s.as_ptr().add(at) as *const [T; 8]) }, by)
    }

    /// Stores eight values from index `at` on.
    ///
    /// # Safety
    ///
    /// `at + 8` must not exceed the length of `d`.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub unsafe fn store_unchecked(self, d: &mut [i16], at: usize) {
        debug_assert!(at + 8 <= d.len());
        // SAFETY: in bounds by the contract.
        self.store(unsafe { &mut *(d.as_mut_ptr().add(at) as *mut [i16; 8]) })
    }

    /// [`Sample::store_rounded`] from index `at` on.
    ///
    /// # Safety
    ///
    /// `at + 8` must not exceed the length of `d`.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub unsafe fn store_rounded_unchecked<T: Sample>(self, d: &mut [T], at: usize, shift: u32, depth: u32) {
        debug_assert!(at + 8 <= d.len());
        // SAFETY: in bounds by the contract.
        T::store_rounded(self, shift, depth, unsafe { &mut *(d.as_mut_ptr().add(at) as *mut [T; 8]) })
    }

    /// [`I16x8::store_unchecked`] for samples.
    ///
    /// # Safety
    ///
    /// `at + 8` must not exceed the length of `d`.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub unsafe fn store_samples_unchecked<T: Sample>(self, d: &mut [T], at: usize) {
        debug_assert!(at + 8 <= d.len());
        // SAFETY: in bounds by the contract.
        T::store(self, unsafe { &mut *(d.as_mut_ptr().add(at) as *mut [T; 8]) })
    }
}

/// Eight 32-bit lanes, as sums of products of [`I16x8`] lanes.
#[derive(Clone, Copy)]
pub struct I32x8(imp::V32, imp::V32);

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod imp {
    use super::{I16x8, I32x8};
    use std::arch::aarch64::*;

    pub type V16 = int16x8_t;
    pub type V32 = int32x4_t;

    pub type Bytes = uint8x8_t;

    // SAFETY, for this module: NEON is part of the aarch64 baseline, and the
    // loads and stores access exactly the eight lanes of their array.
    #[inline(always)]
    pub fn splat_bytes(v: u8) -> Bytes {
        unsafe { vdup_n_u8(v) }
    }

    impl I16x8 {
        /// `self + s * by`, modulo 2^16.
        #[inline(always)]
        pub fn add_bytes(self, s: &[u8; 8], by: Bytes) -> Self {
            unsafe {
                let sum = vreinterpretq_u16_s16(self.0);
                Self(vreinterpretq_s16_u16(vmlal_u8(
                    sum,
                    vld1_u8(s.as_ptr()),
                    by,
                )))
            }
        }

        /// `s * by`.
        #[inline(always)]
        pub fn mul_bytes(s: &[u8; 8], by: Bytes) -> Self {
            Self(unsafe { vreinterpretq_s16_u16(vmull_u8(vld1_u8(s.as_ptr()), by)) })
        }

        /// Stores `(self + 2^(N - 1)) >> N`, clamped to 8 bits.
        #[inline(always)]
        pub fn store_rounded_bytes<const N: i32>(self, d: &mut [u8; 8]) {
            unsafe { vst1_u8(d.as_mut_ptr(), vqrshrun_n_s16::<N>(self.0)) }
        }

        /// `self - s * by`, modulo 2^16.
        #[inline(always)]
        pub fn sub_bytes(self, s: &[u8; 8], by: Bytes) -> Self {
            unsafe {
                let sum = vreinterpretq_u16_s16(self.0);
                Self(vreinterpretq_s16_u16(vmlsl_u8(
                    sum,
                    vld1_u8(s.as_ptr()),
                    by,
                )))
            }
        }

        #[inline(always)]
        pub fn load(s: &[i16; 8]) -> Self {
            Self(unsafe { vld1q_s16(s.as_ptr()) })
        }

        #[inline(always)]
        pub fn load_samples(s: &[u16; 8]) -> Self {
            Self(unsafe { vreinterpretq_s16_u16(vld1q_u16(s.as_ptr())) })
        }

        #[inline(always)]
        pub fn load_bytes(s: &[u8; 8]) -> Self {
            Self(unsafe { vreinterpretq_s16_u16(vmovl_u8(vld1_u8(s.as_ptr()))) })
        }

        #[inline(always)]
        pub fn store(self, d: &mut [i16; 8]) {
            unsafe { vst1q_s16(d.as_mut_ptr(), self.0) }
        }

        #[inline(always)]
        pub fn store_samples(self, d: &mut [u16; 8]) {
            unsafe { vst1q_u16(d.as_mut_ptr(), vreinterpretq_u16_s16(self.0)) }
        }

        /// Stores the low bytes.
        #[inline(always)]
        pub fn store_bytes(self, d: &mut [u8; 8]) {
            unsafe { vst1_u8(d.as_mut_ptr(), vmovn_u16(vreinterpretq_u16_s16(self.0))) }
        }

        #[inline(always)]
        pub fn splat(v: i16) -> Self {
            Self(unsafe { vdupq_n_s16(v) })
        }

        /// `self + a * b`, modulo 2^16.
        #[inline(always)]
        pub fn mul_add(self, a: Self, b: Self) -> Self {
            Self(unsafe { vmlaq_s16(self.0, a.0, b.0) })
        }

        #[inline(always)]
        pub fn saturating_add(self, o: Self) -> Self {
            Self(unsafe { vqaddq_s16(self.0, o.0) })
        }

        /// Shifts left; the bits that leave the lane are lost.
        #[inline(always)]
        pub fn shl(self, n: u32) -> Self {
            Self(unsafe { vshlq_s16(self.0, vdupq_n_s16(n as i16)) })
        }

        /// `(self + 2^(n - 1)) >> n` for lanes that leave room for the sum.
        #[inline(always)]
        pub fn round_shr(self, n: u32) -> Self {
            Self(unsafe { vrshlq_s16(self.0, vdupq_n_s16(-(n as i16))) })
        }

        #[inline(always)]
        pub fn clamp(self, lo: i16, hi: i16) -> Self {
            Self(unsafe { vminq_s16(vmaxq_s16(self.0, vdupq_n_s16(lo)), vdupq_n_s16(hi)) })
        }
    }

    impl I32x8 {
        #[inline(always)]
        pub fn zero() -> Self {
            unsafe { Self(vdupq_n_s32(0), vdupq_n_s32(0)) }
        }

        /// `self + a * ta + b * tb`.
        #[inline(always)]
        pub fn add_products(self, a: I16x8, ta: I16x8, b: I16x8, tb: I16x8) -> Self {
            unsafe {
                let lo = vmlal_s16(self.0, vget_low_s16(a.0), vget_low_s16(ta.0));
                let hi = vmlal_high_s16(self.1, a.0, ta.0);
                Self(
                    vmlal_s16(lo, vget_low_s16(b.0), vget_low_s16(tb.0)),
                    vmlal_high_s16(hi, b.0, tb.0),
                )
            }
        }

        /// `self + a * ta`.
        #[inline(always)]
        pub fn add_product(self, a: I16x8, ta: I16x8) -> Self {
            unsafe {
                Self(
                    vmlal_s16(self.0, vget_low_s16(a.0), vget_low_s16(ta.0)),
                    vmlal_high_s16(self.1, a.0, ta.0),
                )
            }
        }

        #[inline(always)]
        pub fn splat(v: i32) -> Self {
            unsafe { Self(vdupq_n_s32(v), vdupq_n_s32(v)) }
        }

        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            unsafe { Self(vaddq_s32(self.0, o.0), vaddq_s32(self.1, o.1)) }
        }

        #[inline(always)]
        pub fn sub(self, o: Self) -> Self {
            unsafe { Self(vsubq_s32(self.0, o.0), vsubq_s32(self.1, o.1)) }
        }

        /// `self >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn shr_saturate(self, n: u32) -> I16x8 {
            unsafe {
                let by = vdupq_n_s32(-(n as i32));
                let lo = vqmovn_s32(vshlq_s32(self.0, by));
                I16x8(vqmovn_high_s32(lo, vshlq_s32(self.1, by)))
            }
        }

        /// [`I32x8::shr_narrow`] by a constant.
        #[inline(always)]
        pub fn shr_narrow_by<const N: i32>(self) -> I16x8 {
            unsafe { I16x8(vshrn_high_n_s32::<N>(vshrn_n_s32::<N>(self.0), self.1)) }
        }

        /// `self >> n`, for results that fit 16 bits.
        #[inline(always)]
        pub fn shr_narrow(self, n: u32) -> I16x8 {
            unsafe {
                let by = vdupq_n_s32(-(n as i32));
                I16x8(vuzp1q_s16(
                    vreinterpretq_s16_s32(vshlq_s32(self.0, by)),
                    vreinterpretq_s16_s32(vshlq_s32(self.1, by)),
                ))
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use super::{I16x8, I32x8};
    use std::arch::x86_64::*;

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
        pub fn load_samples(s: &[u16; 8]) -> Self {
            Self(unsafe { _mm_loadu_si128(s.as_ptr() as *const __m128i) })
        }

        #[inline(always)]
        pub fn load_bytes(s: &[u8; 8]) -> Self {
            unsafe {
                let bytes = _mm_loadl_epi64(s.as_ptr() as *const __m128i);
                Self(_mm_unpacklo_epi8(bytes, _mm_setzero_si128()))
            }
        }

        #[inline(always)]
        pub fn store(self, d: &mut [i16; 8]) {
            unsafe { _mm_storeu_si128(d.as_mut_ptr() as *mut __m128i, self.0) }
        }

        #[inline(always)]
        pub fn store_samples(self, d: &mut [u16; 8]) {
            unsafe { _mm_storeu_si128(d.as_mut_ptr() as *mut __m128i, self.0) }
        }

        /// Stores values from 0 to 255.
        #[inline(always)]
        pub fn store_bytes(self, d: &mut [u8; 8]) {
            unsafe { _mm_storel_epi64(d.as_mut_ptr() as *mut __m128i, _mm_packus_epi16(self.0, self.0)) }
        }

        #[inline(always)]
        pub fn splat(v: i16) -> Self {
            Self(unsafe { _mm_set1_epi16(v) })
        }

        /// `self + a * b`, modulo 2^16.
        #[inline(always)]
        pub fn mul_add(self, a: Self, b: Self) -> Self {
            Self(unsafe { _mm_add_epi16(self.0, _mm_mullo_epi16(a.0, b.0)) })
        }

        #[inline(always)]
        pub fn saturating_add(self, o: Self) -> Self {
            Self(unsafe { _mm_adds_epi16(self.0, o.0) })
        }

        /// Shifts left; the bits that leave the lane are lost.
        #[inline(always)]
        pub fn shl(self, n: u32) -> Self {
            Self(unsafe { _mm_sll_epi16(self.0, _mm_cvtsi32_si128(n as i32)) })
        }

        /// `(self + 2^(n - 1)) >> n` for lanes that leave room for the sum.
        #[inline(always)]
        pub fn round_shr(self, n: u32) -> Self {
            unsafe {
                let sum = _mm_adds_epi16(self.0, _mm_set1_epi16(1 << (n - 1)));
                Self(_mm_sra_epi16(sum, _mm_cvtsi32_si128(n as i32)))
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

    impl I32x8 {
        #[inline(always)]
        pub fn zero() -> Self {
            unsafe { Self(_mm_setzero_si128(), _mm_setzero_si128()) }
        }

        /// `self + a * ta + b * tb`.
        #[inline(always)]
        pub fn add_products(self, a: I16x8, ta: I16x8, b: I16x8, tb: I16x8) -> Self {
            unsafe {
                let (ta, tb) = (ta.0, tb.0);
                let lo = _mm_madd_epi16(_mm_unpacklo_epi16(a.0, b.0), _mm_unpacklo_epi16(ta, tb));
                let hi = _mm_madd_epi16(_mm_unpackhi_epi16(a.0, b.0), _mm_unpackhi_epi16(ta, tb));
                Self(_mm_add_epi32(self.0, lo), _mm_add_epi32(self.1, hi))
            }
        }

        /// `self + a * ta`.
        #[inline(always)]
        pub fn add_product(self, a: I16x8, ta: I16x8) -> Self {
            self.add_products(a, ta, I16x8::splat(0), I16x8::splat(0))
        }

        #[inline(always)]
        pub fn splat(v: i32) -> Self {
            unsafe { Self(_mm_set1_epi32(v), _mm_set1_epi32(v)) }
        }

        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            unsafe { Self(_mm_add_epi32(self.0, o.0), _mm_add_epi32(self.1, o.1)) }
        }

        #[inline(always)]
        pub fn sub(self, o: Self) -> Self {
            unsafe { Self(_mm_sub_epi32(self.0, o.0), _mm_sub_epi32(self.1, o.1)) }
        }

        /// `self >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn shr_saturate(self, n: u32) -> I16x8 {
            self.shr_narrow(n)
        }

        /// `self >> n`, for results that fit 16 bits.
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
    use super::{I16x8, I32x8};
    use std::array::from_fn;

    pub type V16 = [i16; 8];
    pub type V32 = [i32; 4];

    impl I16x8 {
        #[inline(always)]
        pub fn load(s: &[i16; 8]) -> Self {
            Self(*s)
        }

        #[inline(always)]
        pub fn load_samples(s: &[u16; 8]) -> Self {
            Self(s.map(|v| v as i16))
        }

        #[inline(always)]
        pub fn load_bytes(s: &[u8; 8]) -> Self {
            Self(s.map(|v| v as i16))
        }

        #[inline(always)]
        pub fn store(self, d: &mut [i16; 8]) {
            *d = self.0;
        }

        #[inline(always)]
        pub fn store_samples(self, d: &mut [u16; 8]) {
            *d = self.0.map(|v| v as u16);
        }

        /// Stores values from 0 to 255.
        #[inline(always)]
        pub fn store_bytes(self, d: &mut [u8; 8]) {
            *d = self.0.map(|v| v as u8);
        }

        #[inline(always)]
        pub fn splat(v: i16) -> Self {
            Self([v; 8])
        }

        /// `self + a * b`, modulo 2^16.
        #[inline(always)]
        pub fn mul_add(self, a: Self, b: Self) -> Self {
            Self(from_fn(|i| {
                self.0[i].wrapping_add(a.0[i].wrapping_mul(b.0[i]))
            }))
        }

        #[inline(always)]
        pub fn saturating_add(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].saturating_add(o.0[i])))
        }

        /// Shifts left; the bits that leave the lane are lost.
        #[inline(always)]
        pub fn shl(self, n: u32) -> Self {
            Self(self.0.map(|v| v << n))
        }

        /// `(self + 2^(n - 1)) >> n` for lanes that leave room for the sum.
        #[inline(always)]
        pub fn round_shr(self, n: u32) -> Self {
            Self(self.0.map(|v| v.saturating_add(1 << (n - 1)) >> n))
        }

        #[inline(always)]
        pub fn clamp(self, lo: i16, hi: i16) -> Self {
            Self(self.0.map(|v| v.clamp(lo, hi)))
        }
    }

    impl I32x8 {
        #[inline(always)]
        pub fn zero() -> Self {
            Self([0; 4], [0; 4])
        }

        /// `self + a * ta + b * tb`.
        #[inline(always)]
        pub fn add_products(self, a: I16x8, ta: I16x8, b: I16x8, tb: I16x8) -> Self {
            let sum = |i: usize| a.0[i] as i32 * ta.0[i] as i32 + b.0[i] as i32 * tb.0[i] as i32;
            Self(
                from_fn(|i| self.0[i] + sum(i)),
                from_fn(|i| self.1[i] + sum(i + 4)),
            )
        }

        /// `self + a * ta`.
        #[inline(always)]
        pub fn add_product(self, a: I16x8, ta: I16x8) -> Self {
            self.add_products(a, ta, I16x8::splat(0), I16x8::splat(0))
        }

        #[inline(always)]
        pub fn splat(v: i32) -> Self {
            Self([v; 4], [v; 4])
        }

        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            Self(
                from_fn(|i| self.0[i] + o.0[i]),
                from_fn(|i| self.1[i] + o.1[i]),
            )
        }

        #[inline(always)]
        pub fn sub(self, o: Self) -> Self {
            Self(
                from_fn(|i| self.0[i] - o.0[i]),
                from_fn(|i| self.1[i] - o.1[i]),
            )
        }

        /// `self >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn shr_saturate(self, n: u32) -> I16x8 {
            let narrow = |v: i32| (v >> n).clamp(-32768, 32767) as i16;
            I16x8(from_fn(|i| {
                narrow(if i < 4 { self.0[i] } else { self.1[i - 4] })
            }))
        }

        /// `self >> n`, for results that fit 16 bits.
        #[inline(always)]
        pub fn shr_narrow(self, n: u32) -> I16x8 {
            I16x8(from_fn(|i| {
                (if i < 4 { self.0[i] } else { self.1[i - 4] } >> n) as i16
            }))
        }
    }
}
