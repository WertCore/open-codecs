//! Vector kernels for predictors of up to eight coefficients.
//!
//! One kernel serves NEON and AVX2, written with the few operations of
//! `Vector`. The scalar code stops at the first coefficient that need not
//! move; the kernel computes all moves and masks out those behind that point.

use super::Predictor;

/// The widest samples the kernels take. The effects of eight coefficients on
/// a residual of that size still add up without wrapping, so that comparing
/// their sum is the same as stopping early.
const MAX_BITS: u32 = 25;

fn suits(p: &Predictor, len: usize, bits: u32) -> bool {
    // A coefficient moves by at most one per sample. If none can leave its 16
    // bits, the kernels need not look.
    let room = 0x7fff_usize.saturating_sub(len) as i32;
    (1..=8).contains(&p.order)
        && bits <= MAX_BITS
        && p.coefs[..p.order].iter().all(|c| c.abs() <= room)
}

/// Restores `x` from `start` on, or returns false if that needs the scalar
/// code.
pub fn restore(p: &Predictor, x: &mut [i32], start: usize, bits: u32) -> bool {
    assert!(start > p.order);
    if !suits(p, x.len(), bits) {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: aarch64 has NEON; `start` was checked.
    unsafe {
        neon::restore(p, x, start, bits);
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    if avx2::available() {
        // SAFETY: the CPU has AVX2; `start` was checked.
        unsafe { avx2::restore(p, x, start, bits) };
        return true;
    }
    #[allow(unreachable_code)]
    false
}

/// [`restore`] for two channels, side by side.
pub fn restore_pair(
    p: &[Predictor; 2],
    x: &mut [i32],
    y: &mut [i32],
    start: [usize; 2],
    bits: u32,
) -> bool {
    assert!(start[0] > p[0].order && start[1] > p[1].order && x.len() == y.len());
    if !suits(&p[0], x.len(), bits) || !suits(&p[1], y.len(), bits) {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: aarch64 has NEON; the starts and lengths were checked.
    unsafe {
        neon::restore_pair(p, x, y, start, bits);
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    if avx2::available() {
        // SAFETY: the CPU has AVX2; the starts and lengths were checked.
        unsafe { avx2::restore_pair(p, x, y, start, bits) };
        return true;
    }
    #[allow(unreachable_code)]
    false
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod kernel {
    use crate::predict::{wrap, Predictor};

    /// Four `i32` lanes. All arithmetic wraps.
    ///
    /// # Safety
    ///
    /// The CPU must have the features the implementation is for.
    pub trait Vector: Copy {
        unsafe fn load(lanes: [i32; 4]) -> Self;
        unsafe fn splat(value: i32) -> Self;
        /// The last lane.
        unsafe fn last(self) -> i32;
        unsafe fn add(self, other: Self) -> Self;
        unsafe fn sub(self, other: Self) -> Self;
        unsafe fn mul(self, other: Self) -> Self;
        unsafe fn and(self, other: Self) -> Self;
        unsafe fn xor(self, other: Self) -> Self;
        unsafe fn abs(self) -> Self;
        /// All ones where `self` is greater.
        unsafe fn greater(self, other: Self) -> Self;
        /// The operand of `shr` for a shift by `n`.
        unsafe fn count(n: u32) -> Self;
        /// Arithmetic shift.
        unsafe fn shr(self, count: Self) -> Self;
        /// The last three lanes, then the first of `next`.
        unsafe fn advance(self, next: Self) -> Self;
        /// A zero, then the first three lanes.
        unsafe fn delay(self) -> Self;
        /// Two zeros, then the first two lanes.
        unsafe fn delay2(self) -> Self;
        /// The sum of the lanes.
        unsafe fn sum(self) -> i32;
        /// The sum of the lanes, in every lane.
        unsafe fn total(self) -> Self;
    }

    /// The state of one channel. The lanes hold the oldest sample first, in
    /// the second vector alone unless `WIDE`. Without `FULL`, the predictor
    /// may have fewer coefficients than there are lanes; the first are unused.
    struct Channel<V, const WIDE: bool, const FULL: bool> {
        coefs: [V; 2],
        /// The second vector is a sample behind.
        past: [V; 2],
        last: i32,
        used: [V; 2],
        weights: [V; 2],
        shift: V,
        ceil: V,
        round: i32,
        scalar_shift: u32,
        order: usize,
    }

    impl<V: Vector, const WIDE: bool, const FULL: bool> Channel<V, WIDE, FULL> {
        #[inline(always)]
        unsafe fn new(p: &Predictor, x: &[i32], start: usize) -> Self {
            let mut lanes = [[0i32; 8]; 3];
            for age in 0..p.order {
                let lane = 7 - age;
                lanes[0][lane] = p.coefs[age];
                lanes[1][lane] = -1;
                lanes[2][lane] = (p.order - age) as i32;
            }
            // Samples from before the first are only ever in unused lanes.
            let ago = |n: usize| start.checked_sub(n).map_or(0, |i| x[i]);
            let past = [8, 7, 6, 5, 5, 4, 3, 2].map(ago);
            let pair = |lanes: [i32; 8]| {
                let [a, b, c, d, e, f, g, h] = lanes;
                [V::load([a, b, c, d]), V::load([e, f, g, h])]
            };
            Channel {
                coefs: pair(lanes[0]),
                past: pair(past),
                last: x[start - 1],
                used: pair(lanes[1]),
                weights: pair(lanes[2]),
                shift: V::count(p.shift),
                ceil: V::splat((1 << p.shift) - 1),
                round: (1 << p.shift) >> 1,
                scalar_shift: p.shift,
                order: p.order,
            }
        }

        /// Turns the residual at `i` into the sample.
        ///
        /// # Safety
        ///
        /// `i` is past the order and within `x`.
        #[inline(always)]
        unsafe fn step(&mut self, x: &mut [i32], i: usize, bits: u32) {
            debug_assert!(i > self.order && i < x.len());
            let residual = *x.get_unchecked(i);
            let base = *x.get_unchecked(i - self.order - 1);
            let last = self.last;
            let bases = V::splat(base);
            let diff = |past: V, half: usize| {
                let diff = past.sub(bases);
                if FULL {
                    diff
                } else {
                    diff.and(self.used[half])
                }
            };

            // The next sample waits for this one, so do as little as possible
            // between them: the sum has a zero for the last sample, whose
            // product is added at the end.
            let zero = V::splat(0);
            let old = if WIDE { diff(self.past[0], 0) } else { zero };
            let mut sum = diff(self.past[1].advance(zero), 1).mul(self.coefs[1]);
            if WIDE {
                sum = sum.add(old.mul(self.coefs[0]));
            }
            let sum = sum
                .sum()
                .wrapping_add(self.round)
                .wrapping_add(last.wrapping_mul(self.coefs[1].last()));
            let sample = (sum >> self.scalar_shift).wrapping_add(residual.wrapping_add(base));
            self.last = wrap(sample, bits);
            *x.get_unchecked_mut(i) = self.last;

            // How much of the residual each coefficient makes up for. The
            // quotient is rounded up if the residual is negative.
            let past = self.past[1].advance(V::splat(last));
            let new = diff(past, 1);
            let residual = V::splat(residual);
            let negative = zero.greater(residual);
            let bias = self.ceil.and(negative);
            let effect =
                |diff: V, half: usize| diff.abs().add(bias).shr(self.shift).mul(self.weights[half]);
            // The effects of all older coefficients in the vector.
            let older = |effect: V| {
                let one = effect.delay();
                one.add(one.delay()).add(one.delay2())
            };
            // One towards a smaller residual.
            let towards = |diff: V| {
                let sign = zero.greater(diff).sub(diff.greater(zero));
                sign.xor(negative).sub(negative)
            };
            let size = residual.abs();
            let mut before = older(effect(new, 1));
            if WIDE {
                let effects = effect(old, 0);
                before = before.add(effects.total());
                let moves = towards(old).and(size.greater(older(effects)));
                self.coefs[0] = self.coefs[0].add(moves);
                self.past[0] = self.past[0].advance(past);
            }
            let moves = towards(new).and(size.greater(before));
            self.coefs[1] = self.coefs[1].add(moves);
            self.past[1] = past;
        }
    }

    #[inline(always)]
    unsafe fn run<V: Vector, const WIDE: bool, const FULL: bool>(
        p: &Predictor,
        x: &mut [i32],
        start: usize,
        bits: u32,
    ) {
        let mut channel = Channel::<V, WIDE, FULL>::new(p, x, start);
        for i in start..x.len() {
            channel.step(x, i, bits);
        }
    }

    #[inline(always)]
    unsafe fn run_pair<V: Vector, const WIDE: bool, const FULL: bool>(
        p: &[Predictor; 2],
        x: &mut [i32],
        y: &mut [i32],
        start: [usize; 2],
        bits: u32,
    ) {
        let mut a = Channel::<V, WIDE, FULL>::new(&p[0], x, start[0]);
        let mut b = Channel::<V, WIDE, FULL>::new(&p[1], y, start[1]);
        let both = start[0].max(start[1]);
        for i in start[0]..both {
            a.step(x, i, bits);
        }
        for i in start[1]..both {
            b.step(y, i, bits);
        }
        for i in both..x.len() {
            a.step(x, i, bits);
            b.step(y, i, bits);
        }
    }

    /// # Safety
    ///
    /// The CPU has what `V` needs, `p` has one to eight coefficients and
    /// `start` is greater than their number.
    #[inline(always)]
    pub unsafe fn restore<V: Vector>(p: &Predictor, x: &mut [i32], start: usize, bits: u32) {
        match p.order {
            4 => run::<V, false, true>(p, x, start, bits),
            8 => run::<V, true, true>(p, x, start, bits),
            1..=3 => run::<V, false, false>(p, x, start, bits),
            _ => run::<V, true, false>(p, x, start, bits),
        }
    }

    /// # Safety
    ///
    /// As for [`restore`], for both channels, which have the same length.
    #[inline(always)]
    pub unsafe fn restore_pair<V: Vector>(
        p: &[Predictor; 2],
        x: &mut [i32],
        y: &mut [i32],
        start: [usize; 2],
        bits: u32,
    ) {
        match (p[0].order, p[1].order) {
            (4, 4) => run_pair::<V, false, true>(p, x, y, start, bits),
            (8, 8) => run_pair::<V, true, true>(p, x, y, start, bits),
            _ => run_pair::<V, true, false>(p, x, y, start, bits),
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{kernel, Predictor};
    use std::arch::aarch64::*;

    impl kernel::Vector for int32x4_t {
        #[inline(always)]
        unsafe fn load(lanes: [i32; 4]) -> Self {
            vld1q_s32(lanes.as_ptr())
        }
        #[inline(always)]
        unsafe fn splat(value: i32) -> Self {
            vdupq_n_s32(value)
        }
        #[inline(always)]
        unsafe fn last(self) -> i32 {
            vgetq_lane_s32::<3>(self)
        }
        #[inline(always)]
        unsafe fn add(self, other: Self) -> Self {
            vaddq_s32(self, other)
        }
        #[inline(always)]
        unsafe fn sub(self, other: Self) -> Self {
            vsubq_s32(self, other)
        }
        #[inline(always)]
        unsafe fn mul(self, other: Self) -> Self {
            vmulq_s32(self, other)
        }
        #[inline(always)]
        unsafe fn and(self, other: Self) -> Self {
            vandq_s32(self, other)
        }
        #[inline(always)]
        unsafe fn xor(self, other: Self) -> Self {
            veorq_s32(self, other)
        }
        #[inline(always)]
        unsafe fn abs(self) -> Self {
            vabsq_s32(self)
        }
        #[inline(always)]
        unsafe fn greater(self, other: Self) -> Self {
            vreinterpretq_s32_u32(vcgtq_s32(self, other))
        }
        #[inline(always)]
        unsafe fn count(n: u32) -> Self {
            vdupq_n_s32(-(n as i32))
        }
        #[inline(always)]
        unsafe fn shr(self, count: Self) -> Self {
            vshlq_s32(self, count)
        }
        #[inline(always)]
        unsafe fn advance(self, next: Self) -> Self {
            vextq_s32::<1>(self, next)
        }
        #[inline(always)]
        unsafe fn delay(self) -> Self {
            vextq_s32::<3>(vdupq_n_s32(0), self)
        }
        #[inline(always)]
        unsafe fn delay2(self) -> Self {
            vextq_s32::<2>(vdupq_n_s32(0), self)
        }
        #[inline(always)]
        unsafe fn sum(self) -> i32 {
            vaddvq_s32(self)
        }
        #[inline(always)]
        unsafe fn total(self) -> Self {
            vdupq_n_s32(vaddvq_s32(self))
        }
    }

    /// # Safety
    ///
    /// See [`kernel::restore`].
    pub unsafe fn restore(p: &Predictor, x: &mut [i32], start: usize, bits: u32) {
        kernel::restore::<int32x4_t>(p, x, start, bits)
    }

    /// # Safety
    ///
    /// See [`kernel::restore_pair`].
    pub unsafe fn restore_pair(
        p: &[Predictor; 2],
        x: &mut [i32],
        y: &mut [i32],
        start: [usize; 2],
        bits: u32,
    ) {
        kernel::restore_pair::<int32x4_t>(p, x, y, start, bits)
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{kernel, Predictor};
    use std::arch::x86_64::*;

    pub fn available() -> bool {
        std::is_x86_feature_detected!("avx2")
    }

    impl kernel::Vector for __m128i {
        #[inline(always)]
        unsafe fn load(lanes: [i32; 4]) -> Self {
            _mm_loadu_si128(lanes.as_ptr().cast())
        }
        #[inline(always)]
        unsafe fn splat(value: i32) -> Self {
            _mm_set1_epi32(value)
        }
        #[inline(always)]
        unsafe fn last(self) -> i32 {
            _mm_extract_epi32::<3>(self)
        }
        #[inline(always)]
        unsafe fn add(self, other: Self) -> Self {
            _mm_add_epi32(self, other)
        }
        #[inline(always)]
        unsafe fn sub(self, other: Self) -> Self {
            _mm_sub_epi32(self, other)
        }
        #[inline(always)]
        unsafe fn mul(self, other: Self) -> Self {
            _mm_mullo_epi32(self, other)
        }
        #[inline(always)]
        unsafe fn and(self, other: Self) -> Self {
            _mm_and_si128(self, other)
        }
        #[inline(always)]
        unsafe fn xor(self, other: Self) -> Self {
            _mm_xor_si128(self, other)
        }
        #[inline(always)]
        unsafe fn abs(self) -> Self {
            _mm_abs_epi32(self)
        }
        #[inline(always)]
        unsafe fn greater(self, other: Self) -> Self {
            _mm_cmpgt_epi32(self, other)
        }
        #[inline(always)]
        unsafe fn count(n: u32) -> Self {
            _mm_cvtsi32_si128(n as i32)
        }
        #[inline(always)]
        unsafe fn shr(self, count: Self) -> Self {
            _mm_sra_epi32(self, count)
        }
        #[inline(always)]
        unsafe fn advance(self, next: Self) -> Self {
            _mm_alignr_epi8::<4>(next, self)
        }
        #[inline(always)]
        unsafe fn delay(self) -> Self {
            _mm_slli_si128::<4>(self)
        }
        #[inline(always)]
        unsafe fn delay2(self) -> Self {
            _mm_slli_si128::<8>(self)
        }
        #[inline(always)]
        unsafe fn sum(self) -> i32 {
            _mm_cvtsi128_si32(self.total())
        }
        #[inline(always)]
        unsafe fn total(self) -> Self {
            let pairs = _mm_add_epi32(self, _mm_shuffle_epi32::<0b01_00_11_10>(self));
            _mm_add_epi32(pairs, _mm_shuffle_epi32::<0b10_11_00_01>(pairs))
        }
    }

    /// # Safety
    ///
    /// The CPU has AVX2. See [`kernel::restore`] for the rest.
    #[target_feature(enable = "avx2")]
    pub unsafe fn restore(p: &Predictor, x: &mut [i32], start: usize, bits: u32) {
        kernel::restore::<__m128i>(p, x, start, bits)
    }

    /// # Safety
    ///
    /// The CPU has AVX2. See [`kernel::restore_pair`] for the rest.
    #[target_feature(enable = "avx2")]
    pub unsafe fn restore_pair(
        p: &[Predictor; 2],
        x: &mut [i32],
        y: &mut [i32],
        start: [usize; 2],
        bits: u32,
    ) {
        kernel::restore_pair::<__m128i>(p, x, y, start, bits)
    }
}
