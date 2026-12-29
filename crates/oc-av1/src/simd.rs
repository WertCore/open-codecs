//! Small fixed-size vectors, and building functions for more than one
//! instruction set.

/// Compiles a function a second time with AVX2 enabled, and picks the version
/// for the CPU at run time. The source is the same, so there is no separate
/// algorithm to keep correct. `$body` has to be `#[inline(always)]`.
macro_rules! with_avx2 {
    ($(#[$meta:meta])* pub fn $name:ident $(<$($g:ident: $bound:path),*>)? / $body:ident / $avx2:ident ($($arg:ident: $ty:ty),* $(,)?)) => {
        $(#[$meta])*
        #[allow(clippy::too_many_arguments)]
        pub fn $name $(<$($g: $bound),*>)? ($($arg: $ty),*) {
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

/// Anything that can be read into [`I16x8`] lanes.
pub trait Lane: Copy + Default {
    fn load(s: &[Self; 8]) -> I16x8;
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
    #[inline(always)]
    fn load(s: &[u8; 8]) -> I16x8 {
        I16x8::load_u8(s)
    }
}

/// A sample as planes store it.
pub trait Pixel: Lane + Send + Sync + 'static {
    fn get(self) -> i32;
    /// Stores a value that is within the bit depth.
    fn put(v: i32) -> Self;
    /// Stores lanes that are within the bit depth.
    fn store(v: I16x8, d: &mut [Self; 8]);
}

impl Pixel for u16 {
    #[inline(always)]
    fn get(self) -> i32 {
        self as i32
    }

    #[inline(always)]
    fn put(v: i32) -> Self {
        v as u16
    }

    #[inline(always)]
    fn store(v: I16x8, d: &mut [u16; 8]) {
        v.store_u16(d)
    }
}

/// Eight 16-bit lanes, with the operations the kernels need. Every target has
/// the same semantics: NEON on aarch64, SSE2 on x86_64, plain arrays anywhere
/// else. Loads and stores take arrays, so none can go out of bounds.
#[derive(Clone, Copy)]
pub struct I16x8(imp::V16);

/// Eight 32-bit lanes, as sums of products of [`I16x8`] lanes.
#[derive(Clone, Copy)]
pub struct I32x8(imp::V32, imp::V32);

#[cfg(target_arch = "aarch64")]
mod imp {
    use super::{I16x8, I32x8};
    use std::arch::aarch64::*;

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

        /// Zero in the lanes that equal those of `o`.
        #[inline(always)]
        pub fn zero_if(self, o: Self) -> Self {
            Self(unsafe { vbicq_s16(self.0, vreinterpretq_s16_u16(vceqq_s16(self.0, o.0))) })
        }

        /// `-self` in the lanes where `sign` is negative.
        #[inline(always)]
        pub fn negate_if(self, sign: Self) -> Self {
            unsafe {
                let mask = vshrq_n_s16::<15>(sign.0);
                Self(vsubq_s16(veorq_s16(self.0, mask), mask))
            }
        }

        /// The sums of neighbouring lanes, then zeros.
        #[inline(always)]
        pub fn pair_sums(self) -> Self {
            Self(unsafe { vpaddq_s16(self.0, vdupq_n_s16(0)) })
        }

        /// The sum of the first four lanes.
        #[inline(always)]
        pub fn sum4(self) -> i16 {
            unsafe { vaddv_s16(vget_low_s16(self.0)) }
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

        #[inline(always)]
        pub fn saturating_add(self, o: Self) -> Self {
            Self(unsafe { vqaddq_s16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn shr(self, n: u32) -> Self {
            Self(unsafe { vshlq_s16(self.0, vdupq_n_s16(-(n as i16))) })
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
        pub fn splat(v: i32) -> Self {
            unsafe { Self(vdupq_n_s32(v), vdupq_n_s32(v)) }
        }

        /// `self + a * ta + b * tb`.
        #[inline(always)]
        pub fn add_products(self, a: I16x8, ta: i16, b: I16x8, tb: i16) -> Self {
            unsafe {
                let lo = vmlal_n_s16(self.0, vget_low_s16(a.0), ta);
                let hi = vmlal_high_n_s16(self.1, a.0, ta);
                Self(vmlal_n_s16(lo, vget_low_s16(b.0), tb), vmlal_high_n_s16(hi, b.0, tb))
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
        pub fn load_u16(s: &[u16; 8]) -> Self {
            Self(unsafe { _mm_loadu_si128(s.as_ptr() as *const __m128i) })
        }

        #[inline(always)]
        pub fn load_u8(s: &[u8; 8]) -> Self {
            unsafe {
                Self(_mm_unpacklo_epi8(_mm_loadl_epi64(s.as_ptr() as *const _), _mm_setzero_si128()))
            }
        }

        #[inline(always)]
        pub fn store(self, d: &mut [i16; 8]) {
            unsafe { _mm_storeu_si128(d.as_mut_ptr() as *mut __m128i, self.0) }
        }

        #[inline(always)]
        pub fn store_u16(self, d: &mut [u16; 8]) {
            unsafe { _mm_storeu_si128(d.as_mut_ptr() as *mut __m128i, self.0) }
        }

        #[inline(always)]
        pub fn load_halves(lo: &[i16; 4], hi: &[i16; 4]) -> Self {
            unsafe {
                let lo = _mm_loadl_epi64(lo.as_ptr() as *const _);
                Self(_mm_unpacklo_epi64(lo, _mm_loadl_epi64(hi.as_ptr() as *const _)))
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

        /// Zero in the lanes that equal those of `o`.
        #[inline(always)]
        pub fn zero_if(self, o: Self) -> Self {
            Self(unsafe { _mm_andnot_si128(_mm_cmpeq_epi16(self.0, o.0), self.0) })
        }

        /// `-self` in the lanes where `sign` is negative.
        #[inline(always)]
        pub fn negate_if(self, sign: Self) -> Self {
            unsafe {
                let mask = _mm_srai_epi16::<15>(sign.0);
                Self(_mm_sub_epi16(_mm_xor_si128(self.0, mask), mask))
            }
        }

        /// The sums of neighbouring lanes, then zeros.
        #[inline(always)]
        pub fn pair_sums(self) -> Self {
            unsafe {
                let sums = _mm_madd_epi16(self.0, _mm_set1_epi16(1));
                Self(_mm_packs_epi32(sums, _mm_setzero_si128()))
            }
        }

        /// The sum of the first four lanes.
        #[inline(always)]
        pub fn sum4(self) -> i16 {
            let mut lanes = [0; 8];
            self.store(&mut lanes);
            lanes[0] + lanes[1] + lanes[2] + lanes[3]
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

        #[inline(always)]
        pub fn saturating_add(self, o: Self) -> Self {
            Self(unsafe { _mm_adds_epi16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn shr(self, n: u32) -> Self {
            Self(unsafe { _mm_sra_epi16(self.0, _mm_cvtsi32_si128(n as i32)) })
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
                _mm_min_epi16(_mm_max_epi16(self.0, _mm_set1_epi16(lo)), _mm_set1_epi16(hi))
            })
        }
    }

    impl I32x8 {
        #[inline(always)]
        pub fn splat(v: i32) -> Self {
            unsafe { Self(_mm_set1_epi32(v), _mm_set1_epi32(v)) }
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
                let lo = _mm_madd_epi16(_mm_unpacklo_epi16(a.0, b.0), _mm_unpacklo_epi16(ma.0, mb.0));
                let hi = _mm_madd_epi16(_mm_unpackhi_epi16(a.0, b.0), _mm_unpackhi_epi16(ma.0, mb.0));
                Self(_mm_add_epi32(self.0, lo), _mm_add_epi32(self.1, hi))
            }
        }

        /// `self >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn shr_narrow(self, n: u32) -> I16x8 {
            unsafe {
                let by = _mm_cvtsi32_si128(n as i32);
                I16x8(_mm_packs_epi32(_mm_sra_epi32(self.0, by), _mm_sra_epi32(self.1, by)))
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

        /// Zero in the lanes that equal those of `o`.
        #[inline(always)]
        pub fn zero_if(self, o: Self) -> Self {
            Self(from_fn(|i| if self.0[i] == o.0[i] { 0 } else { self.0[i] }))
        }

        /// `-self` in the lanes where `sign` is negative.
        #[inline(always)]
        pub fn negate_if(self, sign: Self) -> Self {
            Self(from_fn(|i| if sign.0[i] < 0 { self.0[i].wrapping_neg() } else { self.0[i] }))
        }

        /// The sums of neighbouring lanes, then zeros.
        #[inline(always)]
        pub fn pair_sums(self) -> Self {
            Self(from_fn(|i| if i < 4 { self.0[2 * i].wrapping_add(self.0[2 * i + 1]) } else { 0 }))
        }

        /// The sum of the first four lanes.
        #[inline(always)]
        pub fn sum4(self) -> i16 {
            self.0[..4].iter().sum()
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

        #[inline(always)]
        pub fn saturating_add(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].saturating_add(o.0[i])))
        }

        #[inline(always)]
        pub fn shr(self, n: u32) -> Self {
            Self(self.0.map(|v| v >> n))
        }

        /// `(self + 2^(n - 1)) >> n` for lanes that leave room for the sum.
        #[inline(always)]
        pub fn round_shr(self, n: u32) -> Self {
            Self(self.0.map(|v| v.saturating_add(1 << (n - 1)) >> n))
        }

        #[inline(always)]
        pub fn clamp(self, lo: i16, hi: i16) -> Self {
            Self(self.0.map(|v| v.max(lo).min(hi)))
        }
    }

    impl I32x8 {
        #[inline(always)]
        pub fn splat(v: i32) -> Self {
            Self([v; 4], [v; 4])
        }

        /// `self + a * ta + b * tb`.
        #[inline(always)]
        pub fn add_products(self, a: I16x8, ta: i16, b: I16x8, tb: i16) -> Self {
            let sum = |i: usize| a.0[i] as i32 * ta as i32 + b.0[i] as i32 * tb as i32;
            Self(from_fn(|i| self.0[i] + sum(i)), from_fn(|i| self.1[i] + sum(i + 4)))
        }

        /// `self + a * ma + b * mb`, lane by lane.
        #[inline(always)]
        pub fn add_lanes(self, a: I16x8, ma: I16x8, b: I16x8, mb: I16x8) -> Self {
            let sum = |i: usize| a.0[i] as i32 * ma.0[i] as i32 + b.0[i] as i32 * mb.0[i] as i32;
            Self(from_fn(|i| self.0[i] + sum(i)), from_fn(|i| self.1[i] + sum(i + 4)))
        }

        /// `self >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn shr_narrow(self, n: u32) -> I16x8 {
            let narrow = |v: i32| (v >> n).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            I16x8(from_fn(|i| narrow(if i < 4 { self.0[i] } else { self.1[i - 4] })))
        }
    }
}
