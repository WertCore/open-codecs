//! Turns residuals into samples, in place (RFC 9639, 9.2.5 and 9.2.6).
//!
//! A sample depends on the one before it, so the samples of a channel cannot be
//! spread over a vector. But what the samples further back add to the prediction
//! can: [`kernel`] computes that for four samples at once, and leaves only the
//! last seven to scalar code, in an order in which a sample waits for a single
//! product.

/// The highest order.
pub const MAX_ORDER: usize = 32;

/// A linear predictor: the weight of the last sample first.
#[derive(Clone, Debug)]
pub struct Linear {
    pub order: usize,
    pub shift: u32,
    pub coefs: [i32; MAX_ORDER],
    /// Whether no sum of products can leave 32 bits.
    narrow: bool,
}

impl Linear {
    /// `coef_bits` are the bits of a coefficient, `sample_bits` those of a sample.
    pub fn new(coefs: &[i32], shift: u32, coef_bits: u32, sample_bits: u32) -> Linear {
        let order = coefs.len();
        let mut all = [0; MAX_ORDER];
        all[..order].copy_from_slice(coefs);
        // A.3 of the RFC.
        let sum_bits = coef_bits + sample_bits + order.next_power_of_two().trailing_zeros();
        Linear {
            order,
            shift,
            coefs: all,
            narrow: sum_bits <= 32,
        }
    }

    /// Restores `x[from..to]`; the samples before that are there already, at
    /// least as many as the order.
    pub fn restore(&self, x: &mut [i32], from: usize, to: usize, simd: bool) {
        assert!((1..=MAX_ORDER).contains(&self.order) && self.order <= from && to <= x.len());
        if from >= to {
            return;
        }
        let whole = from + (to - from) / 4 * 4;
        // SAFETY: the samples before `from` and up to `to` exist, and `vector`
        // looks at what the CPU has.
        unsafe {
            let at = x.as_mut_ptr();
            if !(simd && vector(self, at, from, whole)) {
                kernel::restore::<kernel::Plain>(self, at, from, whole);
            }
        }
        for i in whole..to {
            x[i] = self.next(&x[..i], x[i]);
        }
    }

    /// The sample after `past`.
    fn next(&self, past: &[i32], residual: i32) -> i32 {
        let past = past.iter().rev().zip(&self.coefs[..self.order]);
        let predicted = if self.narrow {
            let sum = past.fold(0i32, |sum, (&s, &c)| sum.wrapping_add(c.wrapping_mul(s)));
            sum >> self.shift
        } else {
            let sum: i64 = past.map(|(&s, &c)| i64::from(c) * i64::from(s)).sum();
            (sum >> self.shift) as i32
        };
        predicted.wrapping_add(residual)
    }

    /// [`Linear::restore`] for samples of 33 bits, of which the first are in `x`.
    /// Those of a damaged stream wrap around at 64 bits.
    pub fn restore_wide(&self, residuals: &[i32], x: &mut [i64]) {
        for i in self.order..x.len().min(residuals.len()) {
            let past = x[..i].iter().rev().zip(&self.coefs[..self.order]);
            let sum = past.fold(0i64, |sum, (&s, &c)| {
                sum.wrapping_add(s.wrapping_mul(c.into()))
            });
            x[i] = (sum >> self.shift).wrapping_add(residuals[i].into());
        }
    }
}

unsafe fn vector(p: &Linear, x: *mut i32, from: usize, to: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        kernel::restore::<neon::Neon>(p, x, from, to);
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::has_avx2() {
        avx2::restore(p, x, from, to);
        return true;
    }
    #[allow(unreachable_code)]
    {
        let _ = (p, x, from, to);
        false
    }
}

/// Restores `x[from..to]` with the fixed predictor of this order, 0 to 4.
pub fn restore_fixed(order: usize, x: &mut [i32], from: usize, to: usize) {
    // The last sample and its differences. Each is a sum of the residuals so
    // far, so that wrapping around in between does no harm.
    let (mut a, mut b, mut c, mut d) = (0i32, 0i32, 0i32, 0i32);
    {
        let back = |n: usize| x[from - n];
        let first = |n: usize| back(n).wrapping_sub(back(n + 1));
        let second = |n: usize| first(n).wrapping_sub(first(n + 1));
        if order >= 1 {
            a = back(1);
        }
        if order >= 2 {
            b = first(1);
        }
        if order >= 3 {
            c = second(1);
        }
        if order >= 4 {
            d = second(1).wrapping_sub(second(2));
        }
    }
    let x = x[from..to].iter_mut();
    match order {
        0 => {}
        1 => x.for_each(|x| {
            a = a.wrapping_add(*x);
            *x = a;
        }),
        2 => x.for_each(|x| {
            b = b.wrapping_add(*x);
            a = a.wrapping_add(b);
            *x = a;
        }),
        3 => x.for_each(|x| {
            c = c.wrapping_add(*x);
            b = b.wrapping_add(c);
            a = a.wrapping_add(b);
            *x = a;
        }),
        _ => x.for_each(|x| {
            d = d.wrapping_add(*x);
            c = c.wrapping_add(d);
            b = b.wrapping_add(c);
            a = a.wrapping_add(b);
            *x = a;
        }),
    }
}

/// [`restore_fixed`] for samples of 33 bits, of which the first are in `x`.
pub fn restore_fixed_wide(order: usize, residuals: &[i32], x: &mut [i64]) {
    const WEIGHTS: [[i64; 4]; 5] = [
        [0; 4],
        [1, 0, 0, 0],
        [2, -1, 0, 0],
        [3, -3, 1, 0],
        [4, -6, 4, -1],
    ];
    for i in order..x.len().min(residuals.len()) {
        let past = x[..i].iter().rev().zip(&WEIGHTS[order][..order]);
        x[i] = past.fold(residuals[i].into(), |sum: i64, (&s, &w)| {
            sum.wrapping_add(s.wrapping_mul(w))
        });
    }
}

mod kernel {
    use super::Linear;

    /// Four sums of products.
    ///
    /// # Safety
    ///
    /// The CPU must have the features the implementation is for, and `x` four
    /// samples.
    pub trait Sums {
        type Narrow: Copy;
        type Wide: Copy;
        unsafe fn narrow() -> Self::Narrow;
        /// Adds four samples times `c`, modulo 2^32.
        unsafe fn add(sums: Self::Narrow, x: *const i32, c: i32) -> Self::Narrow;
        unsafe fn narrow_sums(sums: Self::Narrow) -> [i32; 4];
        unsafe fn wide() -> Self::Wide;
        unsafe fn add_wide(sums: Self::Wide, x: *const i32, c: i32) -> Self::Wide;
        unsafe fn wide_sums(sums: Self::Wide) -> [i64; 4];
    }

    pub struct Plain;

    impl Sums for Plain {
        type Narrow = [i32; 4];
        type Wide = [i64; 4];
        #[inline(always)]
        unsafe fn narrow() -> [i32; 4] {
            [0; 4]
        }
        #[inline(always)]
        unsafe fn add(mut sums: [i32; 4], x: *const i32, c: i32) -> [i32; 4] {
            for (i, sum) in sums.iter_mut().enumerate() {
                *sum = sum.wrapping_add((*x.add(i)).wrapping_mul(c));
            }
            sums
        }
        #[inline(always)]
        unsafe fn narrow_sums(sums: [i32; 4]) -> [i32; 4] {
            sums
        }
        #[inline(always)]
        unsafe fn wide() -> [i64; 4] {
            [0; 4]
        }
        #[inline(always)]
        unsafe fn add_wide(mut sums: [i64; 4], x: *const i32, c: i32) -> [i64; 4] {
            for (i, sum) in sums.iter_mut().enumerate() {
                *sum += i64::from(*x.add(i)) * i64::from(c);
            }
            sums
        }
        #[inline(always)]
        unsafe fn wide_sums(sums: [i64; 4]) -> [i64; 4] {
            sums
        }
    }

    /// Samples that the vectors leave out. One that is in the last four would
    /// have to travel from there into a vector and back before the next.
    const NEAR: usize = 7;

    /// Restores a multiple of four samples.
    ///
    /// # Safety
    ///
    /// That of [`Sums`], and `x` must have all samples before `to`, as many as
    /// the order of them before `from`.
    #[inline(always)]
    pub unsafe fn restore<S: Sums>(p: &Linear, x: *mut i32, from: usize, to: usize) {
        macro_rules! orders {
            ($run:ident) => {
                match p.order {
                    1 => $run::<S, 1>(p, x, from, to),
                    2 => $run::<S, 2>(p, x, from, to),
                    3 => $run::<S, 3>(p, x, from, to),
                    4 => $run::<S, 4>(p, x, from, to),
                    5 => $run::<S, 5>(p, x, from, to),
                    6 => $run::<S, 6>(p, x, from, to),
                    _ => $run::<S, NEAR>(p, x, from, to),
                }
            };
        }
        if p.narrow {
            orders!(narrow)
        } else {
            orders!(wide)
        }
    }

    macro_rules! run {
        ($name:ident, $type:ty, $zero:ident, $add:ident, $sums:ident) => {
            #[inline(always)]
            unsafe fn $name<S: Sums, const N: usize>(
                p: &Linear,
                x: *mut i32,
                from: usize,
                to: usize,
            ) {
                let mut near = [0 as $type; N];
                let mut past = [0 as $type; N];
                for j in 0..N {
                    near[j] = <$type>::from(p.coefs[j]);
                    past[j] = <$type>::from(*x.add(from - 1 - j));
                }
                let mut i = from;
                while i < to {
                    let mut far = [0 as $type; 4];
                    if p.order > N {
                        let mut sums = S::$zero();
                        for j in N..p.order {
                            sums = S::$add(sums, x.add(i - 1 - j), p.coefs[j]);
                        }
                        far = S::$sums(sums);
                    }
                    for (m, &far) in far.iter().enumerate() {
                        let mut sum = far;
                        for j in (0..N).rev() {
                            sum = sum.wrapping_add(near[j].wrapping_mul(past[j]));
                        }
                        let at = x.add(i + m);
                        let sample = ((sum >> p.shift) as i32).wrapping_add(*at);
                        *at = sample;
                        for j in (1..N).rev() {
                            past[j] = past[j - 1];
                        }
                        past[0] = <$type>::from(sample);
                    }
                    i += 4;
                }
            }
        };
    }
    run!(narrow, i32, narrow, add, narrow_sums);
    run!(wide, i64, wide, add_wide, wide_sums);
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::kernel::Sums;
    use std::arch::aarch64::*;

    pub struct Neon;

    impl Sums for Neon {
        type Narrow = int32x4_t;
        type Wide = (int64x2_t, int64x2_t);
        #[inline(always)]
        unsafe fn narrow() -> int32x4_t {
            vdupq_n_s32(0)
        }
        #[inline(always)]
        unsafe fn add(sums: int32x4_t, x: *const i32, c: i32) -> int32x4_t {
            vmlaq_n_s32(sums, vld1q_s32(x), c)
        }
        #[inline(always)]
        unsafe fn narrow_sums(sums: int32x4_t) -> [i32; 4] {
            std::mem::transmute(sums)
        }
        #[inline(always)]
        unsafe fn wide() -> Self::Wide {
            (vdupq_n_s64(0), vdupq_n_s64(0))
        }
        #[inline(always)]
        unsafe fn add_wide(sums: Self::Wide, x: *const i32, c: i32) -> Self::Wide {
            let x = vld1q_s32(x);
            (
                vmlal_n_s32(sums.0, vget_low_s32(x), c),
                vmlal_n_s32(sums.1, vget_high_s32(x), c),
            )
        }
        #[inline(always)]
        unsafe fn wide_sums(sums: Self::Wide) -> [i64; 4] {
            std::mem::transmute(sums)
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{kernel, Linear};
    use std::arch::x86_64::*;

    struct Avx2;

    /// # Safety
    ///
    /// The CPU has AVX2; otherwise as [`kernel::restore`].
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    pub unsafe fn restore(p: &Linear, x: *mut i32, from: usize, to: usize) {
        kernel::restore::<Avx2>(p, x, from, to)
    }

    impl kernel::Sums for Avx2 {
        type Narrow = __m128i;
        type Wide = __m256i;
        #[inline(always)]
        unsafe fn narrow() -> __m128i {
            _mm_setzero_si128()
        }
        #[inline(always)]
        unsafe fn add(sums: __m128i, x: *const i32, c: i32) -> __m128i {
            let x = _mm_loadu_si128(x.cast());
            _mm_add_epi32(sums, _mm_mullo_epi32(x, _mm_set1_epi32(c)))
        }
        #[inline(always)]
        unsafe fn narrow_sums(sums: __m128i) -> [i32; 4] {
            std::mem::transmute(sums)
        }
        #[inline(always)]
        unsafe fn wide() -> __m256i {
            _mm256_setzero_si256()
        }
        #[inline(always)]
        unsafe fn add_wide(sums: __m256i, x: *const i32, c: i32) -> __m256i {
            let x = _mm256_cvtepi32_epi64(_mm_loadu_si128(x.cast()));
            _mm256_add_epi64(sums, _mm256_mul_epi32(x, _mm256_set1_epi64x(c.into())))
        }
        #[inline(always)]
        unsafe fn wide_sums(sums: __m256i) -> [i64; 4] {
            std::mem::transmute(sums)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn bits(&mut self, n: u32) -> i32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 as i64 >> (64 - n)) as i32
        }
    }

    /// Every order, shift and width, residuals that fit and ones that do not.
    #[test]
    fn kernels_match_the_formula() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for run in 0..8000 {
            let order = run % MAX_ORDER + 1;
            let bits = 4 + rng.bits(20) as u32 % 29;
            let coef_bits = 1 + rng.bits(20) as u32 % 15;
            let shift = rng.bits(20) as u32 % 16;
            let coefs: Vec<i32> = (0..order).map(|_| rng.bits(coef_bits)).collect();
            let size = 1 + rng.bits(20) as u32 % bits;
            let len = order + (rng.bits(20) & 63) as usize;
            let start: Vec<i32> = (0..len).map(|_| rng.bits(size)).collect();
            let p = Linear::new(&coefs, shift, coef_bits, bits);
            let mut want = start.clone();
            for i in order..len {
                let (past, rest) = want.split_at_mut(i);
                rest[0] = p.next(past, rest[0]);
            }
            for simd in [false, true] {
                let mut got = start.clone();
                let middle = order + (len - order) / 3;
                p.restore(&mut got, order, middle, simd);
                p.restore(&mut got, middle, len, simd);
                assert_eq!(got, want, "order {order} bits {bits} {coef_bits} simd {simd}");
            }
            let mut wide: Vec<i64> = start.iter().map(|&x| x.into()).collect();
            p.restore_wide(&start, &mut wide);
            if wide.iter().all(|&x| x >> (bits - 1) == x >> 63) {
                assert!(wide.iter().zip(&want).all(|(&a, &b)| a == i64::from(b)));
            }
        }
    }

    #[test]
    fn fixed_predictors_undo_differences() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for order in 0..=4 {
            let samples: Vec<i64> = (0..50).map(|_| rng.bits(27).into()).collect();
            let mut residuals = samples.clone();
            for done in 0..order {
                for i in (done + 1..samples.len()).rev() {
                    residuals[i] -= residuals[i - 1];
                }
            }
            // The first ones stay samples.
            residuals[..order].copy_from_slice(&samples[..order]);
            let start: Vec<i32> = residuals.iter().map(|&r| r as i32).collect();
            let mut x = start.clone();
            restore_fixed(order, &mut x, order, 20);
            restore_fixed(order, &mut x, 20, 50);
            assert!(x.iter().zip(&samples).all(|(&x, &s)| i64::from(x) == s));
            let mut wide: Vec<i64> = start.iter().map(|&x| x.into()).collect();
            restore_fixed_wide(order, &start, &mut wide);
            assert_eq!(wide, samples);
        }
    }
}
