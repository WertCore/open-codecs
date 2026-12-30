//! Loops that compilers vectorise, built for more than one instruction set.

use crate::frame::Stored;

/// Compiles a function a second time with AVX2 enabled, and picks the version
/// for the CPU at run time. The source is the same, so there is no separate
/// algorithm to keep correct. `$body` has to be `#[inline(always)]`.
macro_rules! with_avx2 {
    ($(#[$meta:meta])* $vis:vis fn $name:ident / $body:ident / $avx2:ident $(<$t:ident: $bound:ident>)? ($($arg:ident: $ty:ty),* $(,)?)) => {
        $(#[$meta])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name$(<$t: $bound>)?($($arg: $ty),*) {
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

    /// [`Lane::load`] for twice as many.
    #[inline(always)]
    fn load2(s: &[Self; 16]) -> [I16x8; 2] {
        let [a, b] = split(s);
        [Self::load(a), Self::load(b)]
    }

    /// [`Lane::mul_add`] for twice as many.
    #[inline(always)]
    fn mul_add2<const NEGATIVE: bool>([a, b]: [I16x8; 2], s: &[Self; 16], by: Factor) -> [I16x8; 2] {
        let [s, t] = split(s);
        [Self::mul_add::<NEGATIVE>(a, s, by), Self::mul_add::<NEGATIVE>(b, t, by)]
    }

    /// [`Lane::mul`] for twice as many.
    #[inline(always)]
    fn mul2(s: &[Self; 16], by: Factor) -> [I16x8; 2] {
        let [a, b] = split(s);
        [Self::mul(a, by), Self::mul(b, by)]
    }
}

/// The two halves of sixteen values.
#[inline(always)]
fn split<T>(s: &[T; 16]) -> [&[T; 8]; 2] {
    let (a, b) = s.split_at(8);
    [a.try_into().expect("eight"), b.try_into().expect("eight")]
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

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn load2(s: &[u8; 16]) -> [I16x8; 2] {
        I16x8::load_bytes2(s)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn mul_add2<const NEGATIVE: bool>(sum: [I16x8; 2], s: &[u8; 16], by: Factor) -> [I16x8; 2] {
        if NEGATIVE {
            I16x8::sub_bytes2(sum, s, by.magnitude)
        } else {
            I16x8::add_bytes2(sum, s, by.magnitude)
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn mul2(s: &[u8; 16], by: Factor) -> [I16x8; 2] {
        I16x8::mul_bytes2(s, by.magnitude)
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
    /// [`Sample::store_rounded`] for the first four or two values, which `d`
    /// has room for.
    #[inline(always)]
    fn store_rounded_part(v: I16x8, shift: u32, depth: u32, d: &mut [Self]) {
        let mut whole = [Self::default(); 8];
        Self::store_rounded(v, shift, depth, &mut whole);
        match d.len() {
            4 => d.copy_from_slice(&whole[..4]),
            2 => d.copy_from_slice(&whole[..2]),
            n => d.copy_from_slice(&whole[..n]),
        }
    }

    /// [`Sample::store_rounded`] for twice as many.
    #[inline(always)]
    fn store_rounded2([a, b]: [I16x8; 2], shift: u32, depth: u32, d: &mut [Self; 16]) {
        let (c, d) = d.split_at_mut(8);
        Self::store_rounded(a, shift, depth, c.try_into().expect("eight"));
        Self::store_rounded(b, shift, depth, d.try_into().expect("eight"));
    }

    /// Adds residual samples and clamps the results to `depth` bits.
    #[inline(always)]
    fn add(d: &mut [Self; 8], v: I16x8, depth: u32) {
        let sum = Self::load(d).saturating_add(v);
        Self::store(sum.clamp(0, ((1u32 << depth) - 1) as i16), d);
    }
    /// [`Sample::add`] for the first four values in `a` and the others in `b`.
    #[inline(always)]
    fn add_fours(a: &mut [Self; 4], b: &mut [Self; 4], v: I16x8, depth: u32) {
        let mut both = [Self::default(); 8];
        both[..4].copy_from_slice(a);
        both[4..].copy_from_slice(b);
        Self::add(&mut both, v, depth);
        a.copy_from_slice(&both[..4]);
        b.copy_from_slice(&both[4..]);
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

    /// By way of a register, as memory that was just written in another size
    /// is slow to read.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn store_rounded_part(v: I16x8, shift: u32, depth: u32, d: &mut [u8]) {
        let whole = match shift {
            6 => v.rounded_bytes::<6>(),
            7 => v.rounded_bytes::<7>(),
            _ => {
                let mut whole = [0; 8];
                Self::store_rounded(v, shift, depth, &mut whole);
                u64::from_le_bytes(whole)
            }
        };
        match d.len() {
            4 => d.copy_from_slice(&(whole as u32).to_le_bytes()),
            2 => d.copy_from_slice(&(whole as u16).to_le_bytes()),
            n => d.copy_from_slice(&whole.to_le_bytes()[..n]),
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn store_rounded2(v: [I16x8; 2], shift: u32, depth: u32, d: &mut [u8; 16]) {
        match shift {
            6 => I16x8::store_rounded_bytes2::<6>(v, d),
            7 => I16x8::store_rounded_bytes2::<7>(v, d),
            _ => {
                let (c, d) = d.split_at_mut(8);
                Self::store_rounded(v[0], shift, depth, c.try_into().expect("eight"));
                Self::store_rounded(v[1], shift, depth, d.try_into().expect("eight"));
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn add(d: &mut [u8; 8], v: I16x8, _: u32) {
        Self::load(d).saturating_add(v).store_saturated_bytes(d);
    }

    /// By way of a register, like [`Sample::store_rounded_part`].
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn add_fours(a: &mut [u8; 4], b: &mut [u8; 4], v: I16x8, _: u32) {
        let both = u32::from_le_bytes(*a) as u64 | (u32::from_le_bytes(*b) as u64) << 32;
        let sum = I16x8::from_bytes(both).saturating_add(v).saturated_bytes();
        *a = (sum as u32).to_le_bytes();
        *b = ((sum >> 32) as u32).to_le_bytes();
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

    /// Sixteen values from index `at` on.
    ///
    /// # Safety
    ///
    /// `at + 16` must not exceed the length of `s`.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub unsafe fn sixteen<T: Lane>(s: &[T], at: usize) -> &[T; 16] {
        debug_assert!(at + 16 <= s.len());
        // SAFETY: in bounds by the contract.
        unsafe { &*(s.as_ptr().add(at) as *const [T; 16]) }
    }

    /// [`I16x8::sixteen`] to be written.
    ///
    /// # Safety
    ///
    /// `at + 16` must not exceed the length of `d`.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub unsafe fn sixteen_mut<T: Lane>(d: &mut [T], at: usize) -> &mut [T; 16] {
        debug_assert!(at + 16 <= d.len());
        // SAFETY: in bounds by the contract.
        unsafe { &mut *(d.as_mut_ptr().add(at) as *mut [T; 16]) }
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

        #[inline(always)]
        pub fn load_bytes2(s: &[u8; 16]) -> [Self; 2] {
            unsafe {
                let s = vld1q_u8(s.as_ptr());
                let (a, b) = (vmovl_u8(vget_low_u8(s)), vmovl_high_u8(s));
                [Self(vreinterpretq_s16_u16(a)), Self(vreinterpretq_s16_u16(b))]
            }
        }

        /// `s * by`, for sixteen values.
        #[inline(always)]
        pub fn mul_bytes2(s: &[u8; 16], by: Bytes) -> [Self; 2] {
            unsafe {
                let (s, by) = (vld1q_u8(s.as_ptr()), vcombine_u8(by, by));
                let (a, b) = (vmull_u8(vget_low_u8(s), vget_low_u8(by)), vmull_high_u8(s, by));
                [Self(vreinterpretq_s16_u16(a)), Self(vreinterpretq_s16_u16(b))]
            }
        }

        /// `sum + s * by`, modulo 2^16, for sixteen values.
        #[inline(always)]
        pub fn add_bytes2(sum: [Self; 2], s: &[u8; 16], by: Bytes) -> [Self; 2] {
            unsafe {
                let (s, by) = (vld1q_u8(s.as_ptr()), vcombine_u8(by, by));
                let [a, b] = sum.map(|v| vreinterpretq_u16_s16(v.0));
                let (a, b) = (vmlal_u8(a, vget_low_u8(s), vget_low_u8(by)), vmlal_high_u8(b, s, by));
                [Self(vreinterpretq_s16_u16(a)), Self(vreinterpretq_s16_u16(b))]
            }
        }

        /// `sum - s * by`, modulo 2^16, for sixteen values.
        #[inline(always)]
        pub fn sub_bytes2(sum: [Self; 2], s: &[u8; 16], by: Bytes) -> [Self; 2] {
            unsafe {
                let (s, by) = (vld1q_u8(s.as_ptr()), vcombine_u8(by, by));
                let [a, b] = sum.map(|v| vreinterpretq_u16_s16(v.0));
                let (a, b) = (vmlsl_u8(a, vget_low_u8(s), vget_low_u8(by)), vmlsl_high_u8(b, s, by));
                [Self(vreinterpretq_s16_u16(a)), Self(vreinterpretq_s16_u16(b))]
            }
        }

        /// [`I16x8::store_rounded_bytes`] for sixteen values.
        #[inline(always)]
        pub fn store_rounded_bytes2<const N: i32>([a, b]: [Self; 2], d: &mut [u8; 16]) {
            unsafe {
                let v = vqrshrun_high_n_s16::<N>(vqrshrun_n_s16::<N>(a.0), b.0);
                vst1q_u8(d.as_mut_ptr(), v);
            }
        }

        /// Stores the values clamped to 8 bits.
        #[inline(always)]
        pub fn store_saturated_bytes(self, d: &mut [u8; 8]) {
            unsafe { vst1_u8(d.as_mut_ptr(), vqmovun_s16(self.0)) }
        }

        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            Self(unsafe { vaddq_s16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn sub(self, o: Self) -> Self {
            Self(unsafe { vsubq_s16(self.0, o.0) })
        }

        /// The distance to `o`, for values less than 2^15 apart.
        #[inline(always)]
        pub fn abs_diff(self, o: Self) -> Self {
            Self(unsafe { vabdq_s16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn min(self, o: Self) -> Self {
            Self(unsafe { vminq_s16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn max(self, o: Self) -> Self {
            Self(unsafe { vmaxq_s16(self.0, o.0) })
        }

        /// `self >> N`.
        #[inline(always)]
        pub fn shr<const N: i32>(self) -> Self {
            Self(unsafe { vshrq_n_s16::<N>(self.0) })
        }

        /// All bits of the lanes that are less than those of `o`.
        #[inline(always)]
        pub fn less(self, o: Self) -> Self {
            Self(unsafe { vreinterpretq_s16_u16(vcltq_s16(self.0, o.0)) })
        }

        #[inline(always)]
        pub fn and(self, o: Self) -> Self {
            Self(unsafe { vandq_s16(self.0, o.0) })
        }

        /// `self` without the bits of `mask`.
        #[inline(always)]
        pub fn without(self, mask: Self) -> Self {
            Self(unsafe { vbicq_s16(self.0, mask.0) })
        }

        /// The lanes of `a` where those of `self` are ones, and of `b` where
        /// they are zero.
        #[inline(always)]
        pub fn select(self, a: Self, b: Self) -> Self {
            Self(unsafe { vbslq_s16(vreinterpretq_u16_s16(self.0), a.0, b.0) })
        }

        #[inline(always)]
        pub fn is_zero(self) -> bool {
            unsafe { vmaxvq_u32(vreinterpretq_u32_s16(self.0)) == 0 }
        }

        /// Each half in reverse order.
        #[inline(always)]
        pub fn reverse_halves(self) -> Self {
            Self(unsafe { vrev64q_s16(self.0) })
        }

        /// The first lane of each half in all of its lanes.
        #[inline(always)]
        pub fn first_of_halves(self) -> Self {
            unsafe {
                let pairs = vreinterpretq_s32_s16(vtrn1q_s16(self.0, self.0));
                Self(vreinterpretq_s16_s32(vtrn1q_s32(pairs, pairs)))
            }
        }

        /// Four lanes of `a` and then four of `b`.
        #[inline(always)]
        pub fn halves(a: i16, b: i16) -> Self {
            Self(unsafe { vcombine_s16(vdup_n_s16(a), vdup_n_s16(b)) })
        }

        /// The first half, twice.
        #[inline(always)]
        pub fn low_twice(self) -> Self {
            Self(unsafe { vcombine_s16(vget_low_s16(self.0), vget_low_s16(self.0)) })
        }

        /// The second half, twice.
        #[inline(always)]
        pub fn high_twice(self) -> Self {
            Self(unsafe { vcombine_s16(vget_high_s16(self.0), vget_high_s16(self.0)) })
        }

        /// Rows and columns of four by four values swapped.
        #[inline(always)]
        pub fn transpose4([a, b]: [Self; 2]) -> [Self; 2] {
            unsafe {
                // a0 b0 a1 b1 .., twice.
                let (x, y) = (vuzp1q_s16(a.0, b.0), vuzp2q_s16(a.0, b.0));
                let (x, y) = (vuzp1q_s16(x, y), vuzp2q_s16(x, y));
                // Rows 0 and 1, then 2 and 3.
                [Self(x), Self(y)]
            }
        }

        /// Rows and columns of eight by eight values swapped.
        #[inline(always)]
        pub fn transpose8(v: [Self; 8]) -> [Self; 8] {
            unsafe {
                let two = |a: Self, b: Self| {
                    let (lo, hi) = (vtrn1q_s16(a.0, b.0), vtrn2q_s16(a.0, b.0));
                    (vreinterpretq_s32_s16(lo), vreinterpretq_s32_s16(hi))
                };
                let (a0, a1) = two(v[0], v[1]);
                let (a2, a3) = two(v[2], v[3]);
                let (a4, a5) = two(v[4], v[5]);
                let (a6, a7) = two(v[6], v[7]);
                let four = |a: int32x4_t, b: int32x4_t| {
                    let (lo, hi) = (vtrn1q_s32(a, b), vtrn2q_s32(a, b));
                    (vreinterpretq_s64_s32(lo), vreinterpretq_s64_s32(hi))
                };
                let ((b0, b2), (b1, b3)) = (four(a0, a2), four(a1, a3));
                let ((b4, b6), (b5, b7)) = (four(a4, a6), four(a5, a7));
                let lo = |a, b| Self(vreinterpretq_s16_s64(vtrn1q_s64(a, b)));
                let hi = |a, b| Self(vreinterpretq_s16_s64(vtrn2q_s64(a, b)));
                [
                    lo(b0, b4), lo(b1, b5), lo(b2, b6), lo(b3, b7),
                    hi(b0, b4), hi(b1, b5), hi(b2, b6), hi(b3, b7),
                ]
            }
        }

        /// The bytes of a number, the lowest first.
        #[inline(always)]
        pub fn from_bytes(v: u64) -> Self {
            Self(unsafe { vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(v))) })
        }

        /// The values clamped to 8 bits as a number, the first lowest.
        #[inline(always)]
        pub fn saturated_bytes(self) -> u64 {
            unsafe { vget_lane_u64::<0>(vreinterpret_u64_u8(vqmovun_s16(self.0))) }
        }

        /// [`I16x8::store_rounded_bytes`] into a number, the first byte lowest.
        #[inline(always)]
        pub fn rounded_bytes<const N: i32>(self) -> u64 {
            unsafe { vget_lane_u64::<0>(vreinterpret_u64_u8(vqrshrun_n_s16::<N>(self.0))) }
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

        #[inline(always)]
        pub fn splat(v: i32) -> Self {
            unsafe { Self(vdupq_n_s32(v), vdupq_n_s32(v)) }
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
        pub fn add(self, o: Self) -> Self {
            unsafe { Self(vaddq_s32(self.0, o.0), vaddq_s32(self.1, o.1)) }
        }

        #[inline(always)]
        pub fn sub(self, o: Self) -> Self {
            unsafe { Self(vsubq_s32(self.0, o.0), vsubq_s32(self.1, o.1)) }
        }

        /// `(self + 2^(n - 1)) >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn round_shr_saturate(self, n: u32) -> I16x8 {
            unsafe {
                // Those of the inverse transform for samples of 8 bits.
                match n {
                    7 => I16x8(vqrshrn_high_n_s32::<7>(vqrshrn_n_s32::<7>(self.0), self.1)),
                    12 => I16x8(vqrshrn_high_n_s32::<12>(vqrshrn_n_s32::<12>(self.0), self.1)),
                    _ => {
                        let by = vdupq_n_s32(-(n as i32));
                        let lo = vqmovn_s32(vrshlq_s32(self.0, by));
                        I16x8(vqmovn_high_s32(lo, vrshlq_s32(self.1, by)))
                    }
                }
            }
        }

        /// [`I32x8::shr_narrow`] by a constant.
        #[inline(always)]
        pub fn shr_narrow_by<const N: i32>(self) -> I16x8 {
            unsafe { I16x8(vshrn_high_n_s32::<N>(vshrn_n_s32::<N>(self.0), self.1)) }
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

        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            Self(unsafe { _mm_add_epi16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn sub(self, o: Self) -> Self {
            Self(unsafe { _mm_sub_epi16(self.0, o.0) })
        }

        /// The distance to `o`, for values less than 2^15 apart.
        #[inline(always)]
        pub fn abs_diff(self, o: Self) -> Self {
            self.max(o).sub(self.min(o))
        }

        #[inline(always)]
        pub fn min(self, o: Self) -> Self {
            Self(unsafe { _mm_min_epi16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn max(self, o: Self) -> Self {
            Self(unsafe { _mm_max_epi16(self.0, o.0) })
        }

        /// `self >> N`.
        #[inline(always)]
        pub fn shr<const N: i32>(self) -> Self {
            Self(unsafe { _mm_srai_epi16::<N>(self.0) })
        }

        /// All bits of the lanes that are less than those of `o`.
        #[inline(always)]
        pub fn less(self, o: Self) -> Self {
            Self(unsafe { _mm_cmplt_epi16(self.0, o.0) })
        }

        #[inline(always)]
        pub fn and(self, o: Self) -> Self {
            Self(unsafe { _mm_and_si128(self.0, o.0) })
        }

        /// `self` without the bits of `mask`.
        #[inline(always)]
        pub fn without(self, mask: Self) -> Self {
            Self(unsafe { _mm_andnot_si128(mask.0, self.0) })
        }

        /// The lanes of `a` where those of `self` are ones, and of `b` where
        /// they are zero.
        #[inline(always)]
        pub fn select(self, a: Self, b: Self) -> Self {
            Self(unsafe { _mm_or_si128(a.and(self).0, b.without(self).0) })
        }

        #[inline(always)]
        pub fn is_zero(self) -> bool {
            unsafe { _mm_movemask_epi8(_mm_cmpeq_epi8(self.0, _mm_setzero_si128())) == 0xffff }
        }

        /// Each half in reverse order.
        #[inline(always)]
        pub fn reverse_halves(self) -> Self {
            Self(unsafe { _mm_shufflehi_epi16::<0b00_01_10_11>(_mm_shufflelo_epi16::<0b00_01_10_11>(self.0)) })
        }

        /// The first lane of each half in all of its lanes.
        #[inline(always)]
        pub fn first_of_halves(self) -> Self {
            Self(unsafe { _mm_shufflehi_epi16::<0>(_mm_shufflelo_epi16::<0>(self.0)) })
        }

        /// Four lanes of `a` and then four of `b`.
        #[inline(always)]
        pub fn halves(a: i16, b: i16) -> Self {
            Self(unsafe { _mm_unpacklo_epi64(_mm_set1_epi16(a), _mm_set1_epi16(b)) })
        }

        /// The first half, twice.
        #[inline(always)]
        pub fn low_twice(self) -> Self {
            Self(unsafe { _mm_unpacklo_epi64(self.0, self.0) })
        }

        /// The second half, twice.
        #[inline(always)]
        pub fn high_twice(self) -> Self {
            Self(unsafe { _mm_unpackhi_epi64(self.0, self.0) })
        }

        /// Rows and columns of four by four values swapped.
        #[inline(always)]
        pub fn transpose4([a, b]: [Self; 2]) -> [Self; 2] {
            unsafe {
                let (x, y) = (_mm_unpacklo_epi16(a.0, b.0), _mm_unpackhi_epi16(a.0, b.0));
                [Self(_mm_unpacklo_epi16(x, y)), Self(_mm_unpackhi_epi16(x, y))]
            }
        }

        /// Rows and columns of eight by eight values swapped.
        #[inline(always)]
        pub fn transpose8(v: [Self; 8]) -> [Self; 8] {
            // Interleaving the two halves three times moves every value to
            // its place.
            let once = |v: [Self; 8]| -> [Self; 8] {
                std::array::from_fn(|i| unsafe {
                    let (a, b) = (v[i / 2].0, v[i / 2 + 4].0);
                    Self(if i % 2 == 0 { _mm_unpacklo_epi16(a, b) } else { _mm_unpackhi_epi16(a, b) })
                })
            };
            once(once(once(v)))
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

        #[inline(always)]
        pub fn splat(v: i32) -> Self {
            unsafe { Self(_mm_set1_epi32(v), _mm_set1_epi32(v)) }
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
        pub fn add(self, o: Self) -> Self {
            unsafe { Self(_mm_add_epi32(self.0, o.0), _mm_add_epi32(self.1, o.1)) }
        }

        #[inline(always)]
        pub fn sub(self, o: Self) -> Self {
            unsafe { Self(_mm_sub_epi32(self.0, o.0), _mm_sub_epi32(self.1, o.1)) }
        }

        /// `(self + 2^(n - 1)) >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn round_shr_saturate(self, n: u32) -> I16x8 {
            let round = unsafe { _mm_set1_epi32(1 << (n - 1)) };
            self.add(Self(round, round)).shr_narrow(n)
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

        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].wrapping_add(o.0[i])))
        }

        #[inline(always)]
        pub fn sub(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].wrapping_sub(o.0[i])))
        }

        /// The distance to `o`, for values less than 2^15 apart.
        #[inline(always)]
        pub fn abs_diff(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].abs_diff(o.0[i]) as i16))
        }

        #[inline(always)]
        pub fn min(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].min(o.0[i])))
        }

        #[inline(always)]
        pub fn max(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i].max(o.0[i])))
        }

        /// `self >> N`.
        #[inline(always)]
        pub fn shr<const N: i32>(self) -> Self {
            Self(self.0.map(|v| v >> N))
        }

        /// All bits of the lanes that are less than those of `o`.
        #[inline(always)]
        pub fn less(self, o: Self) -> Self {
            Self(from_fn(|i| -((self.0[i] < o.0[i]) as i16)))
        }

        #[inline(always)]
        pub fn and(self, o: Self) -> Self {
            Self(from_fn(|i| self.0[i] & o.0[i]))
        }

        /// `self` without the bits of `mask`.
        #[inline(always)]
        pub fn without(self, mask: Self) -> Self {
            Self(from_fn(|i| self.0[i] & !mask.0[i]))
        }

        /// The lanes of `a` where those of `self` are ones, and of `b` where
        /// they are zero.
        #[inline(always)]
        pub fn select(self, a: Self, b: Self) -> Self {
            Self(from_fn(|i| if self.0[i] != 0 { a.0[i] } else { b.0[i] }))
        }

        #[inline(always)]
        pub fn is_zero(self) -> bool {
            self.0 == [0; 8]
        }

        /// Each half in reverse order.
        #[inline(always)]
        pub fn reverse_halves(self) -> Self {
            Self(from_fn(|i| self.0[i ^ 3]))
        }

        /// The first lane of each half in all of its lanes.
        #[inline(always)]
        pub fn first_of_halves(self) -> Self {
            Self(from_fn(|i| self.0[i & 4]))
        }

        /// Four lanes of `a` and then four of `b`.
        #[inline(always)]
        pub fn halves(a: i16, b: i16) -> Self {
            Self([a, a, a, a, b, b, b, b])
        }

        /// The first half, twice.
        #[inline(always)]
        pub fn low_twice(self) -> Self {
            Self(from_fn(|i| self.0[i % 4]))
        }

        /// The second half, twice.
        #[inline(always)]
        pub fn high_twice(self) -> Self {
            Self(from_fn(|i| self.0[4 + i % 4]))
        }

        /// Rows and columns of four by four values swapped.
        #[inline(always)]
        pub fn transpose4([a, b]: [Self; 2]) -> [Self; 2] {
            let at = |row: usize, column: usize| [a, b][row / 2].0[row % 2 * 4 + column];
            [0, 2].map(|row| Self(from_fn(|i| at(i % 4, row + i / 4))))
        }

        /// Rows and columns of eight by eight values swapped.
        #[inline(always)]
        pub fn transpose8(v: [Self; 8]) -> [Self; 8] {
            from_fn(|row| Self(from_fn(|column| v[column].0[row])))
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

        #[inline(always)]
        pub fn splat(v: i32) -> Self {
            Self([v; 4], [v; 4])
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

        /// `(self + 2^(n - 1)) >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn round_shr_saturate(self, n: u32) -> I16x8 {
            let narrow = |v: i32| ((v + (1 << (n - 1))) >> n).clamp(-32768, 32767) as i16;
            I16x8(from_fn(|i| {
                narrow(if i < 4 { self.0[i] } else { self.1[i - 4] })
            }))
        }

        /// `self >> n`, saturated to 16 bits.
        #[inline(always)]
        pub fn shr_saturate(self, n: u32) -> I16x8 {
            let narrow = |v: i32| (v >> n).clamp(-32768, 32767) as i16;
            I16x8(from_fn(|i| narrow(if i < 4 { self.0[i] } else { self.1[i - 4] })))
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
