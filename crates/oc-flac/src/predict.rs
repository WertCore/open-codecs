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
    order: usize,
    shift: u32,
    /// With zeros behind them, to take four from any.
    coefs: [i32; MAX_ORDER + 3],
    /// Whether no sum of products can leave 32 bits.
    narrow: bool,
}

impl Linear {
    /// `coef_bits` are the bits of a coefficient, up to 15, `sample_bits` those of a
    /// sample. The sum of products is shifted right by `shift`, -16 to 15.
    pub fn new(coefs: &[i32], shift: i32, coef_bits: u32, sample_bits: u32) -> Linear {
        let order = coefs.len();
        // To shift the sum to the left, as in some files from before 2007 (B.4), is
        // to shift every coefficient.
        let left = shift.min(0).unsigned_abs();
        let mut all = [0; MAX_ORDER + 3];
        for (to, &coef) in all.iter_mut().zip(coefs) {
            *to = coef << left;
        }
        // A.3 of the RFC.
        let coef_bits = coef_bits + left;
        let sum_bits = coef_bits + sample_bits + order.next_power_of_two().trailing_zeros();
        Linear {
            order,
            shift: shift.max(0) as u32,
            coefs: all,
            narrow: sum_bits <= 32,
        }
    }

    /// Restores `x[from..to]`; the samples before that are there already, at
    /// least as many as the order.
    pub fn restore(&self, x: &mut [i32], from: usize, to: usize, simd: bool) {
        assert!((1..=MAX_ORDER).contains(&self.order) && self.order <= from && to <= x.len());
        // The kernels look four samples back, whatever the order.
        let first = from.max(4).min(to);
        for i in from..first {
            x[i] = self.next(&x[..i], x[i]);
        }
        let whole = first + (to - first) / 4 * 4;
        if whole > first {
            let at = x.as_mut_ptr();
            // SAFETY: the samples before `first` and up to `whole` exist, and
            // `vector` looks at what the CPU has.
            unsafe {
                if !(simd && vector(self, at, first, whole)) {
                    kernel::restore::<kernel::Plain>(self, at, first, whole);
                }
            }
        }
        for i in whole.max(from)..to {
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
            let sum = past.fold(0i64, |sum, (&s, &c)| {
                sum.wrapping_add(i64::from(c) * i64::from(s))
            });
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
    /// The CPU must have the features the implementation is for, and a pointer to
    /// four numbers has to have them.
    pub trait Sums {
        type Narrow: Copy;
        type Wide: Copy;
        unsafe fn narrow() -> Self::Narrow;
        /// Adds four coefficients times the sample `x`, modulo 2^32.
        unsafe fn add(sums: Self::Narrow, c: *const i32, x: i32) -> Self::Narrow;
        unsafe fn narrow_sums(sums: Self::Narrow) -> [i32; 4];
        unsafe fn wide() -> Self::Wide;
        unsafe fn add_wide(sums: Self::Wide, c: *const i32, x: i32) -> Self::Wide;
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
        unsafe fn add(mut sums: [i32; 4], c: *const i32, x: i32) -> [i32; 4] {
            for (i, sum) in sums.iter_mut().enumerate() {
                *sum = sum.wrapping_add((*c.add(i)).wrapping_mul(x));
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
        unsafe fn add_wide(mut sums: [i64; 4], c: *const i32, x: i32) -> [i64; 4] {
            for (i, sum) in sums.iter_mut().enumerate() {
                *sum = sum.wrapping_add(i64::from(*c.add(i)) * i64::from(x));
            }
            sums
        }
        #[inline(always)]
        unsafe fn wide_sums(sums: [i64; 4]) -> [i64; 4] {
            sums
        }
    }

    /// Restores a multiple of four samples.
    ///
    /// Four at once get what the ones before the last four add, and what the first
    /// two of those add. What is then missing are products of the last two samples
    /// and of the new ones, which would take too long to get into a vector.
    ///
    /// # Safety
    ///
    /// That of [`Sums`], and `x` must have all samples before `to`, four of them
    /// and as many as the order before `from`.
    #[inline(always)]
    pub unsafe fn restore<S: Sums>(p: &Linear, x: *mut i32, from: usize, to: usize) {
        if p.narrow {
            narrow::<S>(p, x, from, to)
        } else {
            wide::<S>(p, x, from, to)
        }
    }

    macro_rules! run {
        ($name:ident, $type:ty, $zero:ident, $add:ident, $sums:ident) => {
            #[inline(always)]
            unsafe fn $name<S: Sums>(p: &Linear, x: *mut i32, from: usize, to: usize) {
                let c = &p.coefs;
                let times = |s: i32, c: i32| <$type>::from(s).wrapping_mul(<$type>::from(c));
                let mut near = [*x.add(from - 2), *x.add(from - 1)];
                let mut i = from;
                while i < to {
                    let mut sums = S::$zero();
                    for back in (5..p.order + 1).rev() {
                        sums = S::$add(sums, c.as_ptr().add(back - 1), *x.add(i - back));
                    }
                    sums = S::$add(sums, c.as_ptr().add(3), *x.add(i - 4));
                    sums = S::$add(sums, c.as_ptr().add(2), *x.add(i - 3));
                    let far = S::$sums(sums);

                    let [a, b] = near;
                    let next = |sum: $type, last: i32, m: usize| {
                        let sum = sum.wrapping_add(times(last, c[0]));
                        ((sum >> p.shift) as i32).wrapping_add(*x.add(i + m))
                    };
                    let sum = far[0].wrapping_add(times(a, c[1]));
                    let s0 = next(sum, b, 0);
                    let sum = far[1].wrapping_add(times(a, c[2]));
                    let s1 = next(sum.wrapping_add(times(b, c[1])), s0, 1);
                    let sum = far[2].wrapping_add(times(a, c[3]));
                    let sum = sum.wrapping_add(times(b, c[2]));
                    let s2 = next(sum.wrapping_add(times(s0, c[1])), s1, 2);
                    let sum = far[3].wrapping_add(times(a, c[4]));
                    let sum = sum.wrapping_add(times(b, c[3]));
                    let sum = sum.wrapping_add(times(s0, c[2]));
                    let s3 = next(sum.wrapping_add(times(s1, c[1])), s2, 3);
                    x.add(i).cast::<[i32; 4]>().write([s0, s1, s2, s3]);
                    near = [s2, s3];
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
        unsafe fn add(sums: int32x4_t, c: *const i32, x: i32) -> int32x4_t {
            vmlaq_n_s32(sums, vld1q_s32(c), x)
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
        unsafe fn add_wide(sums: Self::Wide, c: *const i32, x: i32) -> Self::Wide {
            let c = vld1q_s32(c);
            (
                vmlal_n_s32(sums.0, vget_low_s32(c), x),
                vmlal_n_s32(sums.1, vget_high_s32(c), x),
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
        unsafe fn add(sums: __m128i, c: *const i32, x: i32) -> __m128i {
            let c = _mm_loadu_si128(c.cast());
            _mm_add_epi32(sums, _mm_mullo_epi32(c, _mm_set1_epi32(x)))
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
        unsafe fn add_wide(sums: __m256i, c: *const i32, x: i32) -> __m256i {
            let c = _mm256_cvtepi32_epi64(_mm_loadu_si128(c.cast()));
            _mm256_add_epi64(sums, _mm256_mul_epi32(c, _mm256_set1_epi64x(x.into())))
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
            let shift = rng.bits(20) % 16;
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
                assert_eq!(
                    got, want,
                    "order {order} bits {bits} {coef_bits} simd {simd}"
                );
            }
            // By the book, with a shift to either side.
            let mut wide: Vec<i64> = start.iter().map(|&x| x.into()).collect();
            for i in order..len {
                let past = wide[..i].iter().rev().zip(&coefs);
                let sum: i128 = past.map(|(&s, &c)| i128::from(s) * i128::from(c)).sum();
                let sum = if shift < 0 {
                    sum << -shift
                } else {
                    sum >> shift
                };
                wide[i] = (sum as i64).wrapping_add(wide[i]);
            }
            if wide.iter().all(|&x| x >> 32 == x >> 63) {
                let mut got: Vec<i64> = start.iter().map(|&x| x.into()).collect();
                p.restore_wide(&start, &mut got);
                assert_eq!(got, wide);
            }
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
