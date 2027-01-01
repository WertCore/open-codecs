//! The inverse DCT in single precision, eight sums at a time: with NEON, with
//! AVX2 where the processor has it, or in plain code. It gives the samples of
//! the exact sum, or none.
//!
//! The path from a coefficient to a sum has no more than 18 roundings, those of
//! the coefficient and of the constants among them, of `2^-24` each. The paths
//! add up to less than 0.36 of the magnitudes of all coefficients, signs left
//! out. So the error is below `18 * 0.36 * 2^-24`, or `3.9e-7`, of their sum.
//! The half that is added last costs `2^-24` of `LEVEL` at most where that
//! matters, below the largest sample. Where a sum is not further than all this
//! from the border between two samples, the block has to be done in another way.

#![allow(unsafe_code)]

use std::ops::{Add, Mul, Sub};

use super::{inverse_1d, inverse_1d_low};

/// The samples of a block. False, and nothing of use in `out`, where a sum is
/// too close to a border. `low` says that only the first four coefficients of the
/// first four rows are not zero.
#[inline]
pub(super) fn inverse<const LEVEL: i32>(coef: &[i32; 64], low: bool, out: &mut [u16; 64]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: every aarch64 processor has NEON.
        unsafe { kernel::<neon::Lanes, LEVEL>(coef, low, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2, as just seen.
            return unsafe { avx2::inverse::<LEVEL>(coef, low, out) };
        }
        inverse_plain::<LEVEL>(coef, low, out)
    }
}

/// [`inverse`] without instructions that a processor might lack.
#[cfg(any(test, not(target_arch = "aarch64")))]
fn inverse_plain<const LEVEL: i32>(coef: &[i32; 64], low: bool, out: &mut [u16; 64]) -> bool {
    // SAFETY: an array of numbers needs no special instructions.
    unsafe { kernel::<Plain, LEVEL>(coef, low, out) }
}

/// Eight numbers.
///
/// # Safety
/// The processor must have the instructions of the type, for these functions as
/// well as for the operators. `inverse` and `inverse_plain` see to that, and
/// nothing else makes values of these types.
trait Vector: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<f64, Output = Self> {
    unsafe fn load(row: &[i32; 8]) -> Self;
    unsafe fn splat(value: f32) -> Self;
    unsafe fn abs(self) -> Self;
    unsafe fn min(self, other: Self) -> Self;
    unsafe fn floor(self) -> Self;
    unsafe fn transpose(rows: [Self; 8]) -> [Self; 8];
    unsafe fn to_array(self) -> [f32; 8];
    /// Whole numbers plus `level`, within `0..2 * level`.
    unsafe fn to_samples(self, level: i32) -> [u16; 8];
}

/// # Safety
/// See [`Vector`].
#[inline(always)]
unsafe fn kernel<V: Vector, const LEVEL: i32>(
    coef: &[i32; 64],
    low: bool,
    out: &mut [u16; 64],
) -> bool {
    let mut rows = [V::splat(0.0); 8];
    let mut magnitudes = V::splat(0.0);
    for (row, coef) in rows.iter_mut().zip(coef.chunks_exact(8)) {
        *row = V::load(coef.try_into().expect("eight of them"));
        magnitudes = magnitudes + row.abs();
    }
    let bound = magnitudes.to_array().iter().sum::<f32>() * 4.5e-7 + LEVEL as f32 * 2f32.powi(-23);
    let columns = V::transpose(rows);
    let sums = if low {
        let [a, b, c, d, ..] = columns;
        let [a, b, c, d, ..] = V::transpose(inverse_1d_low([a, b, c, d]));
        inverse_1d_low([a, b, c, d])
    } else {
        inverse_1d(V::transpose(inverse_1d(columns)))
    };
    let (half, one) = (V::splat(0.5), V::splat(1.0));
    let mut nearest = one;
    for (sums, out) in sums.iter().zip(out.chunks_exact_mut(8)) {
        let sums = *sums + half;
        let floor = sums.floor();
        let above = sums - floor;
        nearest = nearest.min(above).min(one - above);
        out.copy_from_slice(&floor.to_samples(LEVEL));
    }
    nearest.to_array().iter().all(|&distance| distance > bound)
}

#[cfg(any(test, not(target_arch = "aarch64")))]
#[derive(Clone, Copy)]
struct Plain([f32; 8]);

#[cfg(any(test, not(target_arch = "aarch64")))]
mod plain {
    use super::{Add, Mul, Plain, Sub, Vector};

    impl Add for Plain {
        type Output = Plain;
        #[inline(always)]
        fn add(self, other: Plain) -> Plain {
            Plain(std::array::from_fn(|i| self.0[i] + other.0[i]))
        }
    }

    impl Sub for Plain {
        type Output = Plain;
        #[inline(always)]
        fn sub(self, other: Plain) -> Plain {
            Plain(std::array::from_fn(|i| self.0[i] - other.0[i]))
        }
    }

    impl Mul<f64> for Plain {
        type Output = Plain;
        #[inline(always)]
        fn mul(self, factor: f64) -> Plain {
            let factor = factor as f32;
            Plain(self.0.map(|value| value * factor))
        }
    }

    impl Vector for Plain {
        #[inline(always)]
        unsafe fn load(row: &[i32; 8]) -> Plain {
            Plain(row.map(|value| value as f32))
        }

        #[inline(always)]
        unsafe fn splat(value: f32) -> Plain {
            Plain([value; 8])
        }

        #[inline(always)]
        unsafe fn abs(self) -> Plain {
            Plain(self.0.map(f32::abs))
        }

        #[inline(always)]
        unsafe fn min(self, other: Plain) -> Plain {
            Plain(std::array::from_fn(|i| if self.0[i] < other.0[i] { self.0[i] } else { other.0[i] }))
        }

        #[inline(always)]
        unsafe fn floor(self) -> Plain {
            // `f32::floor` is a call where there is no instruction for it. No
            // number of use here is out of the range of an integer.
            Plain(self.0.map(|value| {
                let cut = value as i32 as f32;
                cut - if value < cut { 1.0 } else { 0.0 }
            }))
        }

        #[inline(always)]
        unsafe fn transpose(rows: [Plain; 8]) -> [Plain; 8] {
            std::array::from_fn(|y| Plain(std::array::from_fn(|x| rows[x].0[y])))
        }

        #[inline(always)]
        unsafe fn to_array(self) -> [f32; 8] {
            self.0
        }

        #[inline(always)]
        unsafe fn to_samples(self, level: i32) -> [u16; 8] {
            self.0.map(|value| (value as i32).clamp(-level, level - 1).wrapping_add(level) as u16)
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Add, Mul, Sub, Vector};
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub(super) struct Lanes(float32x4_t, float32x4_t);

    impl Add for Lanes {
        type Output = Lanes;
        #[inline(always)]
        fn add(self, other: Lanes) -> Lanes {
            // SAFETY: there is NEON where there is a `Lanes`; see `Vector`.
            unsafe { Lanes(vaddq_f32(self.0, other.0), vaddq_f32(self.1, other.1)) }
        }
    }

    impl Sub for Lanes {
        type Output = Lanes;
        #[inline(always)]
        fn sub(self, other: Lanes) -> Lanes {
            // SAFETY: as for `add`.
            unsafe { Lanes(vsubq_f32(self.0, other.0), vsubq_f32(self.1, other.1)) }
        }
    }

    impl Mul<f64> for Lanes {
        type Output = Lanes;
        #[inline(always)]
        fn mul(self, factor: f64) -> Lanes {
            let factor = factor as f32;
            // SAFETY: as for `add`.
            unsafe { Lanes(vmulq_n_f32(self.0, factor), vmulq_n_f32(self.1, factor)) }
        }
    }

    #[inline(always)]
    unsafe fn transpose_four(rows: [float32x4_t; 4]) -> [float32x4_t; 4] {
        let [a, b, c, d] = rows;
        // Pairs of a and b, and of c and d, then pairs of these.
        let (ab_even, ab_odd) = (vtrn1q_f32(a, b), vtrn2q_f32(a, b));
        let (cd_even, cd_odd) = (vtrn1q_f32(c, d), vtrn2q_f32(c, d));
        [
            vcombine_f32(vget_low_f32(ab_even), vget_low_f32(cd_even)),
            vcombine_f32(vget_low_f32(ab_odd), vget_low_f32(cd_odd)),
            vcombine_f32(vget_high_f32(ab_even), vget_high_f32(cd_even)),
            vcombine_f32(vget_high_f32(ab_odd), vget_high_f32(cd_odd)),
        ]
    }

    impl Vector for Lanes {
        #[inline(always)]
        unsafe fn load(row: &[i32; 8]) -> Lanes {
            let at = row.as_ptr();
            Lanes(vcvtq_f32_s32(vld1q_s32(at)), vcvtq_f32_s32(vld1q_s32(at.add(4))))
        }

        #[inline(always)]
        unsafe fn splat(value: f32) -> Lanes {
            Lanes(vdupq_n_f32(value), vdupq_n_f32(value))
        }

        #[inline(always)]
        unsafe fn abs(self) -> Lanes {
            Lanes(vabsq_f32(self.0), vabsq_f32(self.1))
        }

        #[inline(always)]
        unsafe fn min(self, other: Lanes) -> Lanes {
            Lanes(vminq_f32(self.0, other.0), vminq_f32(self.1, other.1))
        }

        #[inline(always)]
        unsafe fn floor(self) -> Lanes {
            Lanes(vrndmq_f32(self.0), vrndmq_f32(self.1))
        }

        #[inline(always)]
        unsafe fn transpose(rows: [Lanes; 8]) -> [Lanes; 8] {
            let [a, b, c, d, e, f, g, h] = rows;
            let [a0, a1, a2, a3] = transpose_four([a.0, b.0, c.0, d.0]);
            let [b0, b1, b2, b3] = transpose_four([e.0, f.0, g.0, h.0]);
            let [a4, a5, a6, a7] = transpose_four([a.1, b.1, c.1, d.1]);
            let [b4, b5, b6, b7] = transpose_four([e.1, f.1, g.1, h.1]);
            [
                Lanes(a0, b0),
                Lanes(a1, b1),
                Lanes(a2, b2),
                Lanes(a3, b3),
                Lanes(a4, b4),
                Lanes(a5, b5),
                Lanes(a6, b6),
                Lanes(a7, b7),
            ]
        }

        #[inline(always)]
        unsafe fn to_array(self) -> [f32; 8] {
            let mut out = [0.0; 8];
            vst1q_f32(out.as_mut_ptr(), self.0);
            vst1q_f32(out.as_mut_ptr().add(4), self.1);
            out
        }

        #[inline(always)]
        unsafe fn to_samples(self, level: i32) -> [u16; 8] {
            // Both the conversions and the sum stop at the ends of their range.
            let shift = vdupq_n_s32(level);
            let low = vqmovun_s32(vqaddq_s32(vcvtq_s32_f32(self.0), shift));
            let high = vqmovun_s32(vqaddq_s32(vcvtq_s32_f32(self.1), shift));
            let samples = vminq_u16(vcombine_u16(low, high), vdupq_n_u16((2 * level - 1) as u16));
            let mut out = [0; 8];
            vst1q_u16(out.as_mut_ptr(), samples);
            out
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2 {
    use super::{kernel, Add, Mul, Sub, Vector};
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    /// # Safety
    /// The processor must have AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn inverse<const LEVEL: i32>(
        coef: &[i32; 64],
        low: bool,
        out: &mut [u16; 64],
    ) -> bool {
        kernel::<Lanes, LEVEL>(coef, low, out)
    }

    #[derive(Clone, Copy)]
    struct Lanes(__m256);

    impl Add for Lanes {
        type Output = Lanes;
        #[inline(always)]
        fn add(self, other: Lanes) -> Lanes {
            // SAFETY: there is AVX2 where there is a `Lanes`; see `Vector`.
            unsafe { Lanes(_mm256_add_ps(self.0, other.0)) }
        }
    }

    impl Sub for Lanes {
        type Output = Lanes;
        #[inline(always)]
        fn sub(self, other: Lanes) -> Lanes {
            // SAFETY: as for `add`.
            unsafe { Lanes(_mm256_sub_ps(self.0, other.0)) }
        }
    }

    impl Mul<f64> for Lanes {
        type Output = Lanes;
        #[inline(always)]
        fn mul(self, factor: f64) -> Lanes {
            // SAFETY: as for `add`.
            unsafe { Lanes(_mm256_mul_ps(self.0, _mm256_set1_ps(factor as f32))) }
        }
    }

    impl Vector for Lanes {
        #[inline(always)]
        unsafe fn load(row: &[i32; 8]) -> Lanes {
            Lanes(_mm256_cvtepi32_ps(_mm256_loadu_si256(row.as_ptr().cast())))
        }

        #[inline(always)]
        unsafe fn splat(value: f32) -> Lanes {
            Lanes(_mm256_set1_ps(value))
        }

        #[inline(always)]
        unsafe fn abs(self) -> Lanes {
            Lanes(_mm256_andnot_ps(_mm256_set1_ps(-0.0), self.0))
        }

        #[inline(always)]
        unsafe fn min(self, other: Lanes) -> Lanes {
            Lanes(_mm256_min_ps(self.0, other.0))
        }

        #[inline(always)]
        unsafe fn floor(self) -> Lanes {
            Lanes(_mm256_floor_ps(self.0))
        }

        #[inline(always)]
        unsafe fn transpose(rows: [Lanes; 8]) -> [Lanes; 8] {
            // Each half of a vector on its own, in pairs and then in fours, and
            // then the halves.
            let pair = |n: usize| {
                let (a, b) = (rows[n].0, rows[n + 1].0);
                (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b))
            };
            let four = |n: usize| {
                let ((a, b), (c, d)) = (pair(n), pair(n + 2));
                [
                    _mm256_shuffle_ps::<0b01_00_01_00>(a, c),
                    _mm256_shuffle_ps::<0b11_10_11_10>(a, c),
                    _mm256_shuffle_ps::<0b01_00_01_00>(b, d),
                    _mm256_shuffle_ps::<0b11_10_11_10>(b, d),
                ]
            };
            let (top, bottom) = (four(0), four(4));
            let low = |n: usize| Lanes(_mm256_permute2f128_ps::<0x20>(top[n], bottom[n]));
            let high = |n: usize| Lanes(_mm256_permute2f128_ps::<0x31>(top[n], bottom[n]));
            [low(0), low(1), low(2), low(3), high(0), high(1), high(2), high(3)]
        }

        #[inline(always)]
        unsafe fn to_array(self) -> [f32; 8] {
            let mut out = [0.0; 8];
            _mm256_storeu_ps(out.as_mut_ptr(), self.0);
            out
        }

        #[inline(always)]
        unsafe fn to_samples(self, level: i32) -> [u16; 8] {
            // Clamped first, as a conversion out of range gives a low number.
            let (least, most) = (_mm256_set1_ps(-level as f32), _mm256_set1_ps((level - 1) as f32));
            let clamped = _mm256_min_ps(_mm256_max_ps(self.0, least), most);
            let samples = _mm256_add_epi32(_mm256_cvttps_epi32(clamped), _mm256_set1_epi32(level));
            let (low, high) = (_mm256_castsi256_si128(samples), _mm256_extracti128_si256::<1>(samples));
            let mut out = [0; 8];
            _mm_storeu_si128(out.as_mut_ptr().cast(), _mm_packus_epi32(low, high));
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{double_precision, HIGH};
    use super::*;

    /// Blocks of every density and size of coefficients.
    fn blocks() -> impl Iterator<Item = [i32; 64]> {
        let mut state = 1u64;
        let mut random = move |limit: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) % limit
        };
        (0..40_000usize).map(move |round| {
            let limit = [3, 40, 300, 2000, 30_000, i32::MAX as u64 / 2][round % 6];
            let mut coef = [0; 64];
            // A third of each size has only low frequencies.
            let mask = if round / 6 % 3 == 0 { 0o33 } else { 0o77 };
            for _ in 0..1 + round % 37 {
                coef[random(64) as usize & mask] = random(2 * limit + 1) as i32 - limit as i32;
            }
            coef
        })
    }

    fn check<const LEVEL: i32>(name: &str, inverse: fn(&[i32; 64], bool, &mut [u16; 64]) -> bool) {
        let (mut given, mut of, mut lows) = (0, 0, 0);
        for coef in blocks() {
            let double = double_precision::<LEVEL>(&coef);
            let mut single = [0; 64];
            let close = !inverse(&coef, false, &mut single);
            assert!(close || single == double, "{name}: {coef:?}");
            if coef.iter().zip(&HIGH).all(|(value, mask)| value & mask == 0) {
                let mut low = [0; 64];
                assert_eq!(!inverse(&coef, true, &mut low), close, "{name}: {coef:?}");
                assert!(close || low == single, "{name}: {coef:?}");
                lows += 1;
            }
            if coef.iter().all(|value| value.abs() <= 300) {
                (given, of) = (given + usize::from(!close), of + 1);
            }
        }
        assert!(lows > 10_000);
        // It is of use for the blocks that pictures have.
        assert!(given * 5 > of * 4, "{name}: {given} of {of}");
    }

    #[test]
    fn single_precision_gives_the_exact_samples_or_none() {
        check::<128>("8 bits", inverse::<128>);
        check::<2048>("12 bits", inverse::<2048>);
        check::<128>("plain, 8 bits", inverse_plain::<128>);
        check::<2048>("plain, 12 bits", inverse_plain::<2048>);
    }

    #[test]
    fn the_error_is_far_below_its_bound() {
        /// The sums in single precision.
        fn sums(coef: &[i32; 64]) -> [f32; 64] {
            // SAFETY: an array of numbers needs no special instructions.
            let rows = unsafe {
                let rows = std::array::from_fn(|y| {
                    Plain::load(coef[y * 8..y * 8 + 8].try_into().expect("eight of them"))
                });
                inverse_1d(Plain::transpose(inverse_1d(Plain::transpose(rows))))
            };
            std::array::from_fn(|i| rows[i / 8].0[i % 8])
        }
        let mut largest = 0f64;
        for coef in blocks() {
            let mut rows = [[0f64; 8]; 8];
            for (y, row) in rows.iter_mut().enumerate() {
                *row = inverse_1d(std::array::from_fn(|x| f64::from(coef[y * 8 + x])));
            }
            let magnitude: f64 = coef.iter().map(|&value| f64::from(value).abs()).sum();
            let single = sums(&coef);
            for x in 0..8 {
                let column: [f64; 8] = inverse_1d(std::array::from_fn(|y| rows[y][x]));
                for y in 0..8 {
                    let error = (f64::from(single[y * 8 + x]) - column[y]).abs();
                    largest = largest.max(error / magnitude.max(1.0));
                }
            }
        }
        assert!(largest < 3.9e-7 / 2.0, "{largest:e}");
    }
}
