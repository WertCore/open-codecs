//! Synthesis filter banks (C.3.6) and LFE interpolation (C.3.7).
//!
//! C.3.6 splits the 32-point cosine modulation into two 16-point transforms
//! of input sums, combined by a butterfly with scaled outputs. The same split
//! applies again to each half, which is what `d4` and `d3` do down to eight
//! points. One generic implementation runs in two number systems:
//!
//! * `f32`, for the lossy formats;
//! * whole numbers held in `f64`, with every constant kept to 24 bits, every
//!   transform output rounded, and overflow clipped to 24 bits. DTS-HD Master
//!   Audio adds its residual to this result, so it must be reproducible to
//!   the last bit. All products and sums stay below 2^53 and are exact, so
//!   it is integer arithmetic that vectorises on every target.
//!
//! The transform works on several time slots at once and the window on 16
//! outputs at once, in loops the compiler turns into SIMD code.

use std::ops::{Add, Mul, Neg, Sub};
use std::sync::OnceLock;

use crate::core::{LfeSample, LFE_HISTORY};
use crate::subband::{HIGH, LOW};
use crate::{measured, tables};

/// The number system of a filter bank.
pub trait Real:
    Copy + Default + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
{
    /// Whether results are rounded to whole numbers and clipped to 24 bits.
    const FIXED: bool;
    /// Factor of the output scale.
    const OUTPUT: f64;
    fn from_f64(v: f64) -> Self;
    fn from_i32(v: i32) -> Self;
    fn from_lfe(v: LfeSample) -> Self;
    /// Rounds to the nearest whole number, halves up.
    fn round(self) -> Self;
    fn clip(self) -> Self;
}

impl Real for f32 {
    const FIXED: bool = false;
    const OUTPUT: f64 = 1.0 / (1 << 23) as f64;
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn from_i32(v: i32) -> Self {
        v as f32
    }
    #[inline(always)]
    fn from_lfe(v: LfeSample) -> Self {
        v.real
    }
    #[inline(always)]
    fn round(self) -> Self {
        self
    }
    #[inline(always)]
    fn clip(self) -> Self {
        self
    }
}

impl Real for f64 {
    const FIXED: bool = true;
    const OUTPUT: f64 = 1.0;
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn from_i32(v: i32) -> Self {
        v as f64
    }
    #[inline(always)]
    fn from_lfe(v: LfeSample) -> Self {
        v.whole as f64
    }
    #[inline(always)]
    fn round(self) -> Self {
        // Adding 1.5 * 2^52 leaves no fraction bits. Values are multiples of
        // 2^-23, so the small bias only moves the halves.
        const BIAS: f64 = 1.0 / (1u64 << 25) as f64;
        const WHOLE: f64 = 1.5 * (1u64 << 52) as f64;
        self + BIAS + WHOLE - WHOLE
    }
    #[inline(always)]
    fn clip(self) -> Self {
        let v = if self < LOW as f64 { LOW as f64 } else { self };
        if v > HIGH as f64 {
            HIGH as f64
        } else {
            v
        }
    }
}

/// One value for each of `W` time slots.
#[derive(Clone, Copy)]
struct Lanes<T, const W: usize>([T; W]);

impl<T: Real, const W: usize> Lanes<T, W> {
    #[inline(always)]
    fn zip(self, other: Self, f: impl Fn(T, T) -> T) -> Self {
        let mut out = self;
        for i in 0..W {
            out.0[i] = f(self.0[i], other.0[i]);
        }
        out
    }

    #[inline(always)]
    fn map(self, f: impl Fn(T) -> T) -> Self {
        let mut out = self;
        for i in 0..W {
            out.0[i] = f(self.0[i]);
        }
        out
    }

    #[inline(always)]
    fn round_clip(self) -> Self {
        self.map(|v| v.round().clip())
    }

    #[inline(always)]
    fn clip(self) -> Self {
        self.map(T::clip)
    }
}

impl<T: Real, const W: usize> Default for Lanes<T, W> {
    #[inline(always)]
    fn default() -> Self {
        Lanes([T::default(); W])
    }
}

impl<T: Real, const W: usize> Add for Lanes<T, W> {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self.zip(other, |a, b| a + b)
    }
}

impl<T: Real, const W: usize> Sub for Lanes<T, W> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self.zip(other, |a, b| a - b)
    }
}

impl<T: Real, const W: usize> Mul<T> for Lanes<T, W> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, factor: T) -> Self {
        self.map(|v| v * factor)
    }
}

/// Constants of the transforms.
struct Cosines<T> {
    /// cos((2i+1)(2k+1)pi/32), by output `k` and input `i`.
    d4: [[T; 8]; 8],
    /// Even and odd inputs of cos(i(2k+1)pi/16) for outputs 0 to 3.
    d3_even: [[T; 4]; 4],
    d3_odd: [[T; 4]; 4],
    /// 1/(2 cos((2k+1)pi/64)), then the same with a sine, for 16 points.
    d4_sum_16: [T; 8],
    d4_difference_16: [T; 8],
    d4_sum_32: [T; 16],
    d4_difference_32: [T; 16],
    /// 1/(2 cos((2k+1)pi/32)) and 1/(2 cos((2k+1)pi/64)).
    d3_odd_16: [T; 8],
    d3_odd_32: [T; 16],
    /// Output scales of C.3.6 for 32 bands, and [`HALF`] of them for 64.
    sum_32: [T; 16],
    difference_32: [T; 16],
    sum_64: [T; 32],
    difference_64: [T; 32],
    turns_32: Turns<T, 16>,
    turns_64: Turns<T, 32>,
    fourier: Fourier<T>,
}

/// Where C.3.6 leaves the scale open, the integer system has a root of two in
/// the transform of 64 bands and none in its window. Pulses through a decoder
/// show whole numbers after the transform only in this scale, and the lossless
/// sweeps at 96 kHz are clean with it (docs/dts.md).
const HALF: f64 = std::f64::consts::FRAC_1_SQRT_2 / 2.0;

/// Keeps a constant to 24 bits, sign included, for the integer system.
fn constant<T: Real>(v: f64) -> T {
    if !T::FIXED {
        return T::from_f64(v);
    }
    let mut scale = (1 << 23) as f64;
    while (v * scale).round().abs() >= (1 << 23) as f64 {
        scale /= 2.0;
    }
    T::from_f64((v * scale).round() / scale)
}

impl<T: Real> Cosines<T> {
    fn new() -> Self {
        use std::f64::consts::PI;
        let odd = |k: usize| (2 * k + 1) as f64;
        let secant = |k: usize, n: f64| constant(0.5 / (odd(k) * PI / n).cos());
        let cosecant = |k: usize, n: f64| constant(0.5 / (odd(k) * PI / n).sin());
        let cosine = |i: usize, k: usize, n: f64| constant((i as f64 * odd(k) * PI / n).cos());
        let quarter = |k: usize, n: f64| constant(0.125 / (odd(k) * PI / n).cos());
        let quarter_sine = |k: usize, n: f64| constant(-0.125 / (odd(k) * PI / n).sin());
        use std::array::from_fn;
        Cosines {
            d4: from_fn(|k| from_fn(|i| cosine(2 * i + 1, k, 32.0))),
            d3_even: from_fn(|k| from_fn(|i| cosine(2 * i, k, 16.0))),
            d3_odd: from_fn(|k| from_fn(|i| cosine(2 * i + 1, k, 16.0))),
            d4_sum_16: from_fn(|k| secant(k, 64.0)),
            d4_difference_16: from_fn(|k| cosecant(k, 64.0)),
            d4_sum_32: from_fn(|k| secant(k, 128.0)),
            d4_difference_32: from_fn(|k| cosecant(k, 128.0)),
            d3_odd_16: from_fn(|k| secant(k, 32.0)),
            d3_odd_32: from_fn(|k| secant(k, 64.0)),
            sum_32: from_fn(|k| quarter(k, 128.0)),
            difference_32: from_fn(|k| quarter_sine(k, 128.0)),
            sum_64: from_fn(|k| constant(HALF * 0.25 / (odd(k) * PI / 256.0).cos())),
            difference_64: from_fn(|k| constant(HALF * -0.25 / (odd(k) * PI / 256.0).sin())),
            turns_32: Turns::new(),
            turns_64: Turns::new(),
            fourier: Fourier::new(),
        }
    }

    /// Eight outputs `sum x[i] cos((2i+1)(2k+1)pi/32)`.
    #[inline(always)]
    fn d4_8<const W: usize>(&self, x: [Lanes<T, W>; 8]) -> [Lanes<T, W>; 8] {
        let mut out = [Lanes::default(); 8];
        for (out, row) in out.iter_mut().zip(&self.d4) {
            let mut sum = x[0] * row[0];
            for i in 1..8 {
                sum = sum + x[i] * row[i];
            }
            *out = sum.round_clip();
        }
        out
    }

    /// Eight outputs `sum x[i] cos(i(2k+1)pi/16)`.
    #[inline(always)]
    fn d3_8<const W: usize>(&self, x: [Lanes<T, W>; 8]) -> [Lanes<T, W>; 8] {
        let mut out = [Lanes::default(); 8];
        for k in 0..4 {
            let (even, odd) = (&self.d3_even[k], &self.d3_odd[k]);
            let mut e = x[0] * even[0];
            let mut o = x[1] * odd[0];
            for i in 1..4 {
                e = e + x[2 * i] * even[i];
                o = o + x[2 * i + 1] * odd[i];
            }
            out[k] = (e + o).round_clip();
            out[7 - k] = (e - o).round_clip();
        }
        out
    }

    #[inline(always)]
    fn d4_16<const W: usize>(&self, x: [Lanes<T, W>; 16]) -> [Lanes<T, W>; 16] {
        let (sums, shifted) = split::<T, W, 16, 8>(&x);
        let (a, b) = (self.d4_8(sums), self.d3_8(shifted));
        let mut out = [Lanes::default(); 16];
        for k in 0..8 {
            out[k] = ((a[k] + b[k]) * self.d4_sum_16[k]).round_clip();
            out[15 - k] = ((b[k] - a[k]) * self.d4_difference_16[k]).round_clip();
        }
        out
    }

    #[inline(always)]
    fn d3_16<const W: usize>(&self, x: [Lanes<T, W>; 16]) -> [Lanes<T, W>; 16] {
        let (even, odd) = deal::<T, W, 16, 8>(&x);
        let (e, o) = (self.d3_8(even), self.d3_8(odd));
        let mut out = [Lanes::default(); 16];
        for k in 0..8 {
            let o = (o[k] * self.d3_odd_16[k]).round_clip();
            out[k] = (e[k] + o).clip();
            out[15 - k] = (e[k] - o).clip();
        }
        out
    }

    #[inline(always)]
    fn d4_32<const W: usize>(&self, x: [Lanes<T, W>; 32]) -> [Lanes<T, W>; 32] {
        let (sums, shifted) = split::<T, W, 32, 16>(&x);
        let (a, b) = (self.d4_16(sums), self.d3_16(shifted));
        let mut out = [Lanes::default(); 32];
        for k in 0..16 {
            out[k] = ((a[k] + b[k]) * self.d4_sum_32[k]).round_clip();
            out[31 - k] = ((b[k] - a[k]) * self.d4_difference_32[k]).round_clip();
        }
        out
    }

    #[inline(always)]
    fn d3_32<const W: usize>(&self, x: [Lanes<T, W>; 32]) -> [Lanes<T, W>; 32] {
        let (even, odd) = deal::<T, W, 32, 16>(&x);
        let (e, o) = (self.d3_16(even), self.d3_16(odd));
        let mut out = [Lanes::default(); 32];
        for k in 0..16 {
            let o = (o[k] * self.d3_odd_32[k]).round_clip();
            out[k] = (e[k] + o).clip();
            out[31 - k] = (e[k] - o).clip();
        }
        out
    }
}

type Lines<T, const W: usize, const N: usize> = [Lanes<T, W>; N];

/// Sums of neighbours: `x[2i] + x[2i+1]` and `x[2i] + x[2i-1]`.
#[inline(always)]
fn split<T: Real, const W: usize, const N: usize, const H: usize>(
    x: &Lines<T, W, N>,
) -> (Lines<T, W, H>, Lines<T, W, H>) {
    let mut sums = [Lanes::default(); H];
    let mut shifted = [Lanes::default(); H];
    for i in 0..H {
        sums[i] = x[2 * i] + x[2 * i + 1];
        shifted[i] = if i > 0 { x[2 * i] + x[2 * i - 1] } else { x[0] };
    }
    (sums, shifted)
}

/// Even inputs, and sums of neighbouring odd inputs `x[2i+1] + x[2i-1]`.
#[inline(always)]
fn deal<T: Real, const W: usize, const N: usize, const H: usize>(
    x: &Lines<T, W, N>,
) -> (Lines<T, W, H>, Lines<T, W, H>) {
    let mut even = [Lanes::default(); H];
    let mut odd = [Lanes::default(); H];
    for i in 0..H {
        even[i] = x[2 * i];
        odd[i] = if i > 0 {
            x[2 * i + 1] + x[2 * i - 1]
        } else {
            x[1]
        };
    }
    (even, odd)
}

/// A bank size: 32 bands with half blocks of 16, or 64 with 32. Both forms
/// return the outputs `i` minus and plus `N-1-i`, which is what the window
/// needs.
trait Bank<T: Real, const N: usize, const H: usize> {
    /// The split of C.3.6, whose intermediate results the integer system is
    /// defined by.
    fn printed<const W: usize>(&self, x: Lines<T, W, N>) -> Lines<T, W, N>;
    /// The same sums through a Fourier transform.
    fn fast<const W: usize>(&self, x: Lines<T, W, N>) -> (Lines<T, W, H>, Lines<T, W, H>);
}

impl<T: Real> Bank<T, 32, 16> for Cosines<T> {
    #[inline(always)]
    fn fast<const W: usize>(&self, x: Lines<T, W, 32>) -> (Lines<T, W, 16>, Lines<T, W, 16>) {
        let (re, im) = self.turns_32.before(&x);
        let (re, im) = self.fourier.fourier_16(re, im);
        self.turns_32.after(&re, &im)
    }

    #[inline(always)]
    fn printed<const W: usize>(&self, x: Lines<T, W, 32>) -> Lines<T, W, 32> {
        let (sums, shifted) = split::<T, W, 32, 16>(&x);
        let (a, b) = (self.d4_16(sums), self.d3_16(shifted));
        let mut out = [Lanes::default(); 32];
        for k in 0..16 {
            out[k] = ((a[k] + b[k]) * self.sum_32[k]).map(T::round);
            out[31 - k] = ((a[k] - b[k]) * self.difference_32[k]).map(T::round);
        }
        out
    }
}

impl<T: Real> Bank<T, 64, 32> for Cosines<T> {
    #[inline(always)]
    fn fast<const W: usize>(&self, x: Lines<T, W, 64>) -> (Lines<T, W, 32>, Lines<T, W, 32>) {
        let (re, im) = self.turns_64.before(&x);
        let (re, im) = self.fourier.fourier_32(re, im);
        self.turns_64.after(&re, &im)
    }

    #[inline(always)]
    fn printed<const W: usize>(&self, x: Lines<T, W, 64>) -> Lines<T, W, 64> {
        let (sums, shifted) = split::<T, W, 64, 32>(&x);
        let (a, b) = (self.d4_32(sums), self.d3_32(shifted));
        let mut out = [Lanes::default(); 64];
        for k in 0..32 {
            out[k] = ((a[k] + b[k]) * self.sum_64[k]).map(T::round);
            out[63 - k] = ((a[k] - b[k]) * self.difference_64[k]).map(T::round);
        }
        out
    }
}

/// The rotations around a Fourier transform of `H` points that make it a
/// cosine transform of `2 H`.
///
/// Up to a factor of four, the transform of C.3.6 is
/// `sum x[i] cos((2i+1)(2k+1)pi/4N)`. Its printed split divides by small
/// sines, which costs `f32` several bits; rotations do not.
struct Turns<T, const H: usize> {
    before: [[T; 2]; H],
    after: [[T; 2]; H],
}

impl<T: Real, const H: usize> Turns<T, H> {
    fn new() -> Self {
        let angle = |k: usize| (k as f64 + 0.125) * std::f64::consts::PI / (2 * H) as f64;
        Turns {
            before: std::array::from_fn(|n| {
                let (sin, cos) = angle(n).sin_cos();
                [T::from_f64(cos), T::from_f64(sin)]
            }),
            // Sum and difference of the two parts after a rotation by the
            // same angle, and the factor of a quarter.
            after: std::array::from_fn(|k| {
                let (sin, cos) = angle(k).sin_cos();
                [
                    T::from_f64((cos - sin) / 4.0),
                    T::from_f64((cos + sin) / 4.0),
                ]
            }),
        }
    }

    #[inline(always)]
    fn before<const W: usize, const N: usize>(
        &self,
        x: &Lines<T, W, N>,
    ) -> (Lines<T, W, H>, Lines<T, W, H>) {
        let mut re = [Lanes::default(); H];
        let mut im = [Lanes::default(); H];
        for (n, &[cos, sin]) in self.before.iter().enumerate() {
            let (a, b) = (x[2 * n], x[N - 1 - 2 * n]);
            re[n] = a * cos + b * sin;
            im[n] = b * cos - a * sin;
        }
        (re, im)
    }

    #[inline(always)]
    fn after<const W: usize>(
        &self,
        re: &Lines<T, W, H>,
        im: &Lines<T, W, H>,
    ) -> (Lines<T, W, H>, Lines<T, W, H>) {
        let mut differences = [Lanes::default(); H];
        let mut sums = [Lanes::default(); H];
        for (k, &[a, b]) in self.after.iter().enumerate() {
            let sum = re[k] * a + im[k] * b;
            let difference = re[k] * b - im[k] * a;
            if 2 * k < H {
                differences[2 * k] = sum;
                sums[2 * k] = difference;
            } else {
                differences[2 * H - 1 - 2 * k] = sum * T::from_f64(-1.0);
                sums[2 * H - 1 - 2 * k] = difference;
            }
        }
        (differences, sums)
    }
}

/// Roots of unity for 16 and 32 points.
struct Fourier<T> {
    roots_16: [[[T; 2]; 4]; 4],
    roots_32: [[T; 2]; 16],
}

impl<T: Real> Fourier<T> {
    fn new() -> Self {
        let root = |k: usize, n: usize| {
            let (sin, cos) = (std::f64::consts::TAU * k as f64 / n as f64).sin_cos();
            [T::from_f64(cos), T::from_f64(sin)]
        };
        Fourier {
            roots_16: std::array::from_fn(|q| std::array::from_fn(|j| root(q * j, 16))),
            roots_32: std::array::from_fn(|k| root(k, 32)),
        }
    }

    /// Four by four points, each a transform of four.
    #[inline(always)]
    fn fourier_16<const W: usize>(
        &self,
        re: Lines<T, W, 16>,
        im: Lines<T, W, 16>,
    ) -> (Lines<T, W, 16>, Lines<T, W, 16>) {
        let mut a = [[Lanes::default(); 4]; 4];
        let mut b = [[Lanes::default(); 4]; 4];
        for j in 0..4 {
            let pick = |v: &Lines<T, W, 16>| [v[j], v[j + 4], v[j + 8], v[j + 12]];
            let (re, im) = fourier_4(pick(&re), pick(&im));
            for q in 0..4 {
                let [cos, sin] = self.roots_16[q][j];
                (a[q][j], b[q][j]) = if q * j == 0 {
                    (re[q], im[q])
                } else {
                    (re[q] * cos + im[q] * sin, im[q] * cos - re[q] * sin)
                };
            }
        }
        let (mut re, mut im) = (re, im);
        for q in 0..4 {
            let (x, y) = fourier_4(a[q], b[q]);
            for p in 0..4 {
                re[q + 4 * p] = x[p];
                im[q + 4 * p] = y[p];
            }
        }
        (re, im)
    }

    #[inline(always)]
    fn fourier_32<const W: usize>(
        &self,
        re: Lines<T, W, 32>,
        im: Lines<T, W, 32>,
    ) -> (Lines<T, W, 32>, Lines<T, W, 32>) {
        let half = |v: &Lines<T, W, 32>, odd: usize| -> Lines<T, W, 16> {
            let mut out = [Lanes::default(); 16];
            for (n, out) in out.iter_mut().enumerate() {
                *out = v[2 * n + odd];
            }
            out
        };
        let even = self.fourier_16(half(&re, 0), half(&im, 0));
        let odd = self.fourier_16(half(&re, 1), half(&im, 1));
        let (mut re, mut im) = (re, im);
        for (k, &[cos, sin]) in self.roots_32.iter().enumerate() {
            let (a, b) = (odd.0[k], odd.1[k]);
            let (a, b) = (a * cos + b * sin, b * cos - a * sin);
            re[k] = even.0[k] + a;
            im[k] = even.1[k] + b;
            re[k + 16] = even.0[k] - a;
            im[k + 16] = even.1[k] - b;
        }
        (re, im)
    }
}

#[inline(always)]
fn fourier_4<T: Real, const W: usize>(
    re: Lines<T, W, 4>,
    im: Lines<T, W, 4>,
) -> (Lines<T, W, 4>, Lines<T, W, 4>) {
    let (a, b, c, d) = (re[0] + re[2], re[0] - re[2], re[1] + re[3], re[1] - re[3]);
    let (e, f, g, h) = (im[0] + im[2], im[0] - im[2], im[1] + im[3], im[1] - im[3]);
    ([a + c, b + h, a - c, b - h], [e + g, f - d, e - g, f + d])
}

/// Window coefficients in the order the loop below uses them: for outputs
/// `i` and `N-1-i`, by tap, first for the differences and then for the sums.
struct Window<T, const H: usize>([[[T; H]; 8]; 4]);

impl<T: Real, const H: usize> Window<T, H> {
    fn new(filter: &[f64]) -> Self {
        let n = 2 * H;
        // C.3.6 leaves the output scale open. This one maps a full scale
        // subband to full scale PCM, in single precision: of all values close
        // to it, only those from 0.5 to 1.8 parts in 10^8 below the exact
        // 128 sqrt(2) rebuild the lossless test signals without added noise
        // (see docs/dts.md).
        let root = std::f32::consts::SQRT_2;
        let gain = match (T::FIXED, n) {
            (true, 64) => 512.0,
            _ => (128.0 * root) as f64 * (n / 32) as f64 * T::OUTPUT,
        };
        // The largest one has 24 bits, and the others the same unit.
        let largest = filter.iter().fold(0.0, |max: f64, v| max.max(v.abs())) * gain;
        let mut unit = (1 << 23) as f64;
        while largest * unit >= (1 << 23) as f64 {
            unit /= 2.0;
        }
        let value = |index: usize, sign: f64| {
            let v = sign * filter[index] * gain;
            T::from_f64(if T::FIXED {
                (v * unit).round() / unit
            } else {
                v
            })
        };
        use std::array::from_fn;
        Window([
            from_fn(|tap| from_fn(|i| value(2 * n * tap + i, 1.0))),
            from_fn(|tap| from_fn(|i| value(2 * n * tap + n - 1 - i, -1.0))),
            from_fn(|tap| from_fn(|i| value(2 * n * tap + n + i, -1.0))),
            from_fn(|tap| from_fn(|i| value(2 * n * tap + 2 * n - 1 - i, -1.0))),
        ])
    }
}

/// All constants of one number system.
pub struct Constants<T: 'static> {
    cosines: Cosines<T>,
    perfect: Window<T, 16>,
    non_perfect: Window<T, 16>,
    double_rate: Window<T, 32>,
}

impl<T: Real> Constants<T> {
    fn new() -> Self {
        Constants {
            cosines: Cosines::new(),
            perfect: Window::new(&tables::FIR32_PERFECT),
            non_perfect: Window::new(&tables::FIR32_NON_PERFECT),
            double_rate: Window::new(&tables::FIR64),
        }
    }
}

/// Number systems with shared constants.
pub trait System: Real + Sized + 'static {
    fn constants() -> &'static Constants<Self>;
}

impl System for f32 {
    fn constants() -> &'static Constants<f32> {
        static C: OnceLock<Constants<f32>> = OnceLock::new();
        C.get_or_init(Constants::new)
    }
}

impl System for f64 {
    fn constants() -> &'static Constants<f64> {
        static C: OnceLock<Constants<f64>> = OnceLock::new();
        C.get_or_init(Constants::new)
    }
}

/// Time slots the window reaches back.
const REACH: usize = 15;

/// Which synthesis filter a frame uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Filter {
    Perfect,
    NonPerfect,
}

/// Filter bank state of one channel: transform outputs of the last `REACH`
/// time slots, as the differences and sums the window works on.
#[derive(Clone)]
pub struct Synthesis<T, const H: usize> {
    differences: Vec<[T; H]>,
    sums: Vec<[T; H]>,
}

impl<T: Real, const H: usize> Default for Synthesis<T, H> {
    fn default() -> Self {
        Synthesis {
            differences: vec![[T::default(); H]; REACH],
            sums: vec![[T::default(); H]; REACH],
        }
    }
}

impl<T: System> Synthesis<T, 16> {
    /// Appends 32 samples for each row of subband samples. The number of rows
    /// must be a multiple of eight.
    pub fn run(&mut self, filter: Filter, rows: &[[i32; 32]], out: &mut Vec<T>) {
        let constants = T::constants();
        let window = match filter {
            Filter::Perfect => &constants.perfect,
            Filter::NonPerfect => &constants.non_perfect,
        };
        self.dispatch(&constants.cosines, window, rows, out);
    }
}

impl<T: System> Synthesis<T, 32> {
    /// The same for 64 subbands, 64 samples a row (clause 6.2.3).
    pub fn run_double(&mut self, rows: &[[i32; 64]], out: &mut Vec<T>) {
        let constants = T::constants();
        self.dispatch(&constants.cosines, &constants.double_rate, rows, out);
    }
}

impl<T: System, const H: usize> Synthesis<T, H> {
    fn dispatch<const N: usize>(
        &mut self,
        cosines: &Cosines<T>,
        window: &Window<T, H>,
        rows: &[[i32; N]],
        out: &mut Vec<T>,
    ) where
        Cosines<T>: Bank<T, N, H>,
    {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2.
            unsafe { self.process_avx2(cosines, window, rows, out) };
            return;
        }
        self.process(cosines, window, rows, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn process_avx2<const N: usize>(
        &mut self,
        cosines: &Cosines<T>,
        window: &Window<T, H>,
        rows: &[[i32; N]],
        out: &mut Vec<T>,
    ) where
        Cosines<T>: Bank<T, N, H>,
    {
        self.process(cosines, window, rows, out);
    }

    #[inline(always)]
    fn process<const N: usize>(
        &mut self,
        cosines: &Cosines<T>,
        window: &Window<T, H>,
        rows: &[[i32; N]],
        out: &mut Vec<T>,
    ) where
        Cosines<T>: Bank<T, N, H>,
    {
        debug_assert!(N == 2 * H && rows.len() % 8 == 0);
        let old = self.differences.len() - REACH;
        self.differences.drain(..old);
        self.sums.drain(..old);
        if T::FIXED {
            for rows in rows.chunks_exact(4) {
                self.transform::<N, 4>(cosines, rows);
            }
        } else {
            for rows in rows.chunks_exact(8) {
                self.transform::<N, 8>(cosines, rows);
            }
        }
        let start = out.len();
        out.resize(start + rows.len() * N, T::default());
        for (slot, out) in out[start..].chunks_exact_mut(N).enumerate() {
            let now = REACH + slot;
            let [low, high, low_sum, high_sum] = &window.0;
            let mut parts = [[T::default(); H]; 4];
            for tap in 0..8 {
                let d = &self.differences[now - 2 * tap];
                let s = &self.sums[now - 1 - 2 * tap];
                for i in 0..H {
                    parts[0][i] = parts[0][i] + d[i] * low[tap][i];
                    parts[1][i] = parts[1][i] + d[i] * high[tap][i];
                    parts[2][i] = parts[2][i] + s[i] * low_sum[tap][i];
                    parts[3][i] = parts[3][i] + s[i] * high_sum[tap][i];
                }
            }
            let (front, back) = out.split_at_mut(H);
            for i in 0..H {
                front[i] = (parts[0][i].round() + parts[2][i].round()).clip();
                back[H - 1 - i] = (parts[1][i].round() + parts[3][i].round()).clip();
            }
        }
    }

    /// Transforms `W` rows and appends the results to the history.
    #[inline(always)]
    fn transform<const N: usize, const W: usize>(&mut self, cosines: &Cosines<T>, rows: &[[i32; N]])
    where
        Cosines<T>: Bank<T, N, H>,
    {
        let mut x = [Lanes::<T, W>::default(); N];
        let mut after = [T::from_f64(1.0); W];
        for (slot, row) in rows.iter().enumerate() {
            let mut before = T::from_f64(1.0);
            if T::FIXED {
                // Loud slots are scaled down so that no sum of inputs leaves
                // 24 bits by much.
                let sum: u32 = row.iter().map(|v| v.unsigned_abs()).sum();
                if sum > 1 << 22 {
                    before = T::from_f64(0.25);
                    after[slot] = T::from_f64(4.0);
                }
            }
            for band in 0..N {
                x[band].0[slot] = (T::from_i32(row[band]) * before).round();
            }
        }
        let (differences, sums) = if T::FIXED {
            let y = cosines.printed(x);
            let mut out = ([Lanes::default(); H], [Lanes::default(); H]);
            for i in 0..H {
                let scale = |v: Lanes<T, W>| v.zip(Lanes(after), |v, f| (v * f).clip());
                let (a, b) = (scale(y[i]), scale(y[N - 1 - i]));
                out.0[i] = (a - b).clip();
                out.1[i] = (a + b).clip();
            }
            out
        } else {
            cosines.fast(x)
        };
        let first = self.differences.len();
        self.differences.resize(first + W, [T::default(); H]);
        self.sums.resize(first + W, [T::default(); H]);
        for i in 0..H {
            for slot in 0..W {
                self.differences[first + slot][i] = differences[i].0[slot];
                self.sums[first + slot][i] = sums[i].0[slot];
            }
        }
    }
}

/// Interpolates decimated LFE samples (C.3.7) by 64 or 128. `lfe` starts with
/// `LFE_HISTORY` samples of earlier frames.
pub fn interpolate_lfe<T: System>(lfe: &[LfeSample], factor: usize, out: &mut Vec<T>) {
    let filter = if factor == 64 {
        &tables::LFE_FIR_64
    } else {
        &tables::LFE_FIR_128
    };
    let filter: Vec<T> = filter
        .iter()
        .map(|&v| {
            T::from_f64(if T::FIXED {
                constant::<f64>(v)
            } else {
                v * T::OUTPUT
            })
        })
        .collect();
    let taps = 512 / factor;
    for n in LFE_HISTORY..lfe.len() {
        let start = out.len();
        out.resize(start + factor, T::default());
        let out = &mut out[start..];
        for tap in 0..taps {
            let sample = T::from_lfe(lfe[n - tap]);
            for (out, &c) in out.iter_mut().zip(&filter[tap * factor..]) {
                *out = *out + sample * c;
            }
        }
        for v in out {
            *v = v.round().clip();
        }
    }
}

/// The interpolation by 64 of the core behind a lossless residual, in the
/// integer system.
pub fn interpolate_lossless_lfe(lfe: &[LfeSample]) -> Vec<f64> {
    static FILTER: OnceLock<[f64; 512]> = OnceLock::new();
    let filter =
        FILTER.get_or_init(|| measured::lossless_lfe_filter().map(|v| v as f64 / (1 << 23) as f64));
    let mut out = vec![0.0; (lfe.len() - LFE_HISTORY) * 64];
    for (n, out) in out.chunks_exact_mut(64).enumerate() {
        for (tap, filter) in filter.chunks_exact(64).enumerate() {
            let sample = lfe[LFE_HISTORY + n - tap].lossless as f64;
            for (out, c) in out.iter_mut().zip(filter) {
                *out += sample * c;
            }
        }
        out.iter_mut().for_each(|v| *v = Real::round(*v).clip());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// C.3.6 as printed, for one channel of 32 bands.
    fn reference(filter: &[f64; 512], rows: &[[i32; 32]]) -> Vec<f64> {
        use std::f64::consts::PI;
        let mut history = [0.0f64; 512];
        let mut z = [0.0f64; 64];
        let mut out = Vec::new();
        for row in rows {
            let x = |i: usize| row[i] as f64;
            history.copy_within(0..480, 32);
            for k in 0..16 {
                let odd = (2 * k + 1) as f64;
                let a: f64 = (0..16)
                    .map(|i| {
                        (x(2 * i) + x(2 * i + 1)) * ((2 * i + 1) as f64 * odd * PI / 64.0).cos()
                    })
                    .sum();
                let b: f64 = (0..16)
                    .map(|i| {
                        let before = if i > 0 { x(2 * i - 1) } else { 0.0 };
                        (x(2 * i) + before) * (i as f64 * odd * PI / 32.0).cos()
                    })
                    .sum();
                history[k] = 0.25 / (2.0 * (odd * PI / 128.0).cos()) * (a + b);
                history[31 - k] = -0.25 / (2.0 * (odd * PI / 128.0).sin()) * (a - b);
            }
            for i in 0..32 {
                let k = 31 - i;
                for j in (0..512).step_by(64) {
                    z[i] += filter[i + j] * (history[i + j] - history[j + k]);
                    z[32 + i] += filter[32 + i + j] * (-history[i + j] - history[j + k]);
                }
            }
            out.extend(z[..32].iter().map(|v| v * 128.0 * 2f64.sqrt()));
            z.copy_within(32.., 0);
            z[32..].fill(0.0);
        }
        out
    }

    fn noise(blocks: usize, amplitude: i32) -> Vec<[i32; 32]> {
        let mut state = 1u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as i32 % amplitude - amplitude / 2
        };
        (0..blocks)
            .map(|_| std::array::from_fn(|_| next()))
            .collect()
    }

    #[test]
    fn both_number_systems_follow_the_printed_procedure() {
        for (filter, table) in [
            (Filter::Perfect, &tables::FIR32_PERFECT),
            (Filter::NonPerfect, &tables::FIR32_NON_PERFECT),
        ] {
            let rows = noise(64, 400_000);
            let want = reference(table, &rows);
            let (mut float, mut whole) = (Vec::new(), Vec::new());
            // Two calls, to cover the state between frames.
            let mut bank = Synthesis::<f32, 16>::default();
            bank.run(filter, &rows[..24], &mut float);
            bank.run(filter, &rows[24..], &mut float);
            let mut bank = Synthesis::<f64, 16>::default();
            bank.run(filter, &rows[..40], &mut whole);
            bank.run(filter, &rows[40..], &mut whole);
            let peak = want.iter().fold(0f64, |m, v| m.max(v.abs()));
            assert!(peak > 100_000.0);
            for ((want, float), whole) in want.iter().zip(float).zip(whole) {
                assert!((want - float as f64 * 8_388_608.0).abs() < 4.0);
                assert!((want - whole).abs() < 60.0);
                assert_eq!(whole, whole.trunc());
            }
        }
    }

    #[test]
    fn overload_is_clipped() {
        let mut out = Vec::new();
        let rows = noise(64, 16_000_000);
        Synthesis::<f64, 16>::default().run(Filter::Perfect, &rows, &mut out);
        assert!(out.iter().all(|v| (LOW as f64..=HIGH as f64).contains(v)));
        assert!(out.contains(&(HIGH as f64)));
    }

    #[test]
    fn rounding_takes_halves_up() {
        for (v, want) in [
            (0.5, 1.0),
            (-0.5, 0.0),
            (1.5, 2.0),
            (-1.5, -1.0),
            (2.49, 2.0),
        ] {
            assert_eq!(Real::round(v), want);
        }
        let below = 0.5 - 1.0 / (1 << 23) as f64;
        assert_eq!((Real::round(below), Real::round(-below)), (0.0, 0.0));
    }

    #[test]
    fn filters_are_symmetric_and_the_lfe_interpolation_has_unit_gain() {
        for filter in [&tables::FIR32_PERFECT, &tables::FIR32_NON_PERFECT] {
            assert!((0..256).all(|i| filter[i].abs() == filter[511 - i].abs()));
        }
        assert!((0..512).all(|i| tables::FIR64[i].abs() == tables::FIR64[1023 - i].abs()));
        for factor in [64, 128] {
            let mut out = Vec::new();
            let sample = LfeSample {
                whole: 1 << 20,
                ..LfeSample::default()
            };
            interpolate_lfe::<f64>(&[sample; 16], factor, &mut out);
            assert_eq!(out.len(), 8 * factor);
            let error = |v: &f64| (v / (1 << 20) as f64 - 1.0).abs();
            assert!(out.iter().all(|v| error(v) < 0.01), "{factor}");
        }
    }
}
