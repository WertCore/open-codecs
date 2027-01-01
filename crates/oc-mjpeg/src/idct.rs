//! Inverse DCT, T.81 A.3.3:
//!
//! ```text
//! s(y,x) = 1/4 * sum(u) sum(v) C(u) C(v) S(v,u) cos((2x+1) u pi/16) cos((2y+1) v pi/16)
//! C(0) = 1/sqrt(2), C(n) = 1 for n > 0
//! ```
//!
//! The specification fixes this sum and nothing about how to evaluate it in
//! finite precision: every JPEG decoder rounds differently, and two of them
//! differ by one in about one sample in a hundred on dense images (measured
//! in `docs/details.md`). This module computes the sum itself, in double
//! precision, and rounds the result to the nearest integer; a sum exactly
//! half way between two integers rounds up. Then comes the level shift by
//! +128 and the clamp to 0..255 that A.3.3 asks for.
//!
//! The one-dimensional sum is evaluated by the usual even/odd split, which
//! the mathematics of the cosine suggests: the even frequencies 0, 2, 4 and
//! 6 and the odd ones 1, 3, 5 and 7 are summed separately, and output `x`
//! is their sum where output `7 - x` is their difference, because
//! `cos((15-2x) n pi/16)` is `+/- cos((2x+1) n pi/16)` by the parity of `n`.
//! Each half needs five rotations in all, sixteen products instead of the
//! sixty-four of the plain sum. Its rounding error is below `2^-42` of the
//! largest coefficient.
//!
//! A sample whose double precision value lies that close to a half is
//! decided exactly instead ([`exact`]). Every cosine of a multiple of
//! `pi/16` is a polynomial with integer coefficients in `beta = 2 cos(pi/16)`
//! (see [`CHEBYSHEV`]), so 64 times the sum is such a polynomial too, and it
//! is a rational number exactly when its coefficients of `beta` to `beta^7`
//! all vanish. A tie is a rational value that is 32 more than a multiple of
//! 64. Otherwise the sign of the sum's distance from the half is found in
//! double-double precision, which is exact down to `2^-80` of the
//! coefficients. Four coefficients, `S(0,0)`, `S(0,4)`, `S(4,0)` and
//! `S(4,4)`, are rational on their own, and a block with no other
//! coefficient is done in integers throughout.

use std::cmp::Ordering;

const FRAC_1_SQRT_2: f64 = 0.7071067811865475;
const COS_PI_8: f64 = 0.9238795325112867;
const SIN_PI_8: f64 = 0.3826834323650898;
const COS_PI_16: f64 = 0.9807852804032304;
const SIN_PI_16: f64 = 0.19509032201612825;
const COS_3PI_16: f64 = 0.8314696123025452;
const SIN_3PI_16: f64 = 0.5555702330196022;

/// Natural indices of the four coefficients with a rational basis.
const RATIONAL: [usize; 4] = [0, 4, 32, 36];

/// All bits for each coefficient but those.
const IRRATIONAL: [i32; 64] = {
    let mut masks = [-1; 64];
    let mut i = 0;
    while i != RATIONAL.len() {
        masks[RATIONAL[i]] = 0;
        i += 1;
    }
    masks
};

/// `beta = 2 cos(pi/16)` as a double-double: the nearest double, and what
/// it misses of the value (from 1.96157056080646089825236447226847807...).
const BETA: Pair = Pair(1.9615705608064609, -1.7476355277315217e-18);

/// Reconstructs one data unit: `coef` holds the dequantized coefficients
/// by natural index (`vertical * 8 + horizontal`), `out` the samples in
/// raster order.
pub(crate) fn inverse(coef: &[i32; 64], out: &mut [u8; 64]) {
    inverse_around::<128>(coef, |at, sample| out[at] = sample as u8);
}

/// [`inverse`] for samples of twelve bits.
pub(crate) fn inverse_12(coef: &[i32; 64], out: &mut [u16; 64]) {
    inverse_around::<2048>(coef, |at, sample| out[at] = sample);
}

/// The transform with a level shift of `LEVEL`, half of the range.
#[inline(always)]
fn inverse_around<const LEVEL: i32>(coef: &[i32; 64], mut put: impl FnMut(usize, u16)) {
    if coef.iter().zip(&IRRATIONAL).fold(0, |bits, (value, mask)| bits | value & mask) == 0 {
        inverse_rational::<LEVEL>(coef, put);
        return;
    }
    let mut samples = [0u16; 64];
    if inverse_single::<LEVEL>(coef, &mut samples) {
        samples.iter().enumerate().for_each(|(at, &sample)| put(at, sample));
        return;
    }
    let largest = coef.iter().fold(0u32, |largest, &value| {
        largest.max(value.unsigned_abs())
    }) as f64;
    let bound = largest * 2f64.powi(-42) + 1e-12;
    let mut rows = [[0f64; 8]; 8];
    for (vertical, row) in rows.iter_mut().enumerate() {
        let input = [
            coef[vertical * 8] as f64,
            coef[vertical * 8 + 1] as f64,
            coef[vertical * 8 + 2] as f64,
            coef[vertical * 8 + 3] as f64,
            coef[vertical * 8 + 4] as f64,
            coef[vertical * 8 + 5] as f64,
            coef[vertical * 8 + 6] as f64,
            coef[vertical * 8 + 7] as f64,
        ];
        *row = inverse_1d(input);
    }
    let mut column = [0f64; 8];
    for x in 0..8 {
        for (vertical, value) in column.iter_mut().enumerate() {
            *value = rows[vertical][x];
        }
        let samples = inverse_1d(column);
        for (y, &value) in samples.iter().enumerate() {
            let sample = if near_tie(value, bound) {
                exact::<LEVEL>(coef, x, y, value)
            } else {
                sample::<LEVEL>(value)
            };
            put(y * 8 + x, sample);
        }
    }
}

/// Eight sums at a time, which the compiler turns into vectors.
#[derive(Clone, Copy)]
struct Lanes([f32; 8]);

impl std::ops::Add for Lanes {
    type Output = Lanes;
    #[inline(always)]
    fn add(self, other: Lanes) -> Lanes {
        Lanes(std::array::from_fn(|i| self.0[i] + other.0[i]))
    }
}

impl std::ops::Sub for Lanes {
    type Output = Lanes;
    #[inline(always)]
    fn sub(self, other: Lanes) -> Lanes {
        Lanes(std::array::from_fn(|i| self.0[i] - other.0[i]))
    }
}

impl std::ops::Mul<f64> for Lanes {
    type Output = Lanes;
    #[inline(always)]
    fn mul(self, factor: f64) -> Lanes {
        let factor = factor as f32;
        Lanes(self.0.map(|value| value * factor))
    }
}

/// [`inverse_around`] in single precision. False, and nothing of use in `out`,
/// if a sum is so close to a half that its rounding error could decide the
/// sample.
///
/// The path from a coefficient to a sum has no more than 18 roundings, those of
/// the coefficient and of the constants among them, of `2^-24` each. The paths
/// add up to less than 0.36 of the magnitudes of all coefficients, signs left
/// out. So the error is below `18 * 0.36 * 2^-24`, or `3.9e-7`, of their sum.
/// The half that is added last costs `2^-17` at most where that matters, below
/// the largest sample.
fn inverse_single<const LEVEL: i32>(coef: &[i32; 64], out: &mut [u16; 64]) -> bool {
    let rows: [Lanes; 8] = std::array::from_fn(|y| Lanes(std::array::from_fn(|x| coef[y * 8 + x] as f32)));
    let magnitudes = rows.iter().fold(Lanes([0.0; 8]), |sum, row| sum + Lanes(row.0.map(f32::abs)));
    let bound = magnitudes.0.iter().sum::<f32>() * 4.5e-7 + LEVEL as f32 * 2f32.powi(-23);
    if bound > 0.25 {
        return false;
    }
    let columns = inverse_1d(rows);
    let columns = std::array::from_fn(|x| Lanes(std::array::from_fn(|y| columns[y].0[x])));
    let sums = inverse_1d(columns);
    // The distance from the nearest integer on each side, over all columns.
    let mut nearest = [1f32; 8];
    let mut samples = [[0i32; 8]; 8];
    for (sums, samples) in sums.iter().zip(&mut samples) {
        for y in 0..8 {
            let sum = sums.0[y] + 0.5;
            let cut = sum as i32;
            let floor = cut - i32::from(sum < cut as f32);
            let fraction = sum - floor as f32;
            let distance = if fraction < 0.5 { fraction } else { 1.0 - fraction };
            nearest[y] = if distance < nearest[y] { distance } else { nearest[y] };
            samples[y] = (floor + LEVEL).clamp(0, 2 * LEVEL - 1);
        }
    }
    if nearest.iter().any(|&distance| distance < bound) {
        return false;
    }
    for (y, row) in out.chunks_exact_mut(8).enumerate() {
        for (x, to) in row.iter_mut().enumerate() {
            *to = samples[x][y] as u16;
        }
    }
    true
}

/// The one-dimensional sum of A.3.3 with its factor 1/2.
#[inline(always)]
fn inverse_1d<T>(input: [T; 8]) -> [T; 8]
where
    T: Copy + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<f64, Output = T>,
{
    // Even frequencies 0, 2, 4, 6: C(0) and the 1/sqrt(2) of cos(n pi/4)
    // combine into p and q, and 2 and 6 rotate into m1 and m2.
    let p = (input[0] + input[4]) * FRAC_1_SQRT_2;
    let q = (input[0] - input[4]) * FRAC_1_SQRT_2;
    let m1 = input[2] * COS_PI_8 + input[6] * SIN_PI_8;
    let m2 = input[2] * SIN_PI_8 - input[6] * COS_PI_8;
    // Odd frequencies 1, 3, 5, 7: 3 and 5 pair into g and h, each meets
    // 1 or 7, and the pairs rotate into the four outputs.
    let g = (input[3] + input[5]) * FRAC_1_SQRT_2;
    let h = (input[3] - input[5]) * FRAC_1_SQRT_2;
    let a = input[1] + g;
    let b = input[1] - g;
    let c = h + input[7];
    let d = h - input[7];
    let o0 = a * COS_PI_16 + c * SIN_PI_16;
    let o3 = a * SIN_PI_16 - c * COS_PI_16;
    let o1 = b * COS_3PI_16 + d * SIN_3PI_16;
    let o2 = b * SIN_3PI_16 - d * COS_3PI_16;
    [
        (p + m1 + o0) * 0.5,
        (q + m2 + o1) * 0.5,
        (q - m2 + o2) * 0.5,
        (p - m1 + o3) * 0.5,
        (p - m1 - o3) * 0.5,
        (q - m2 - o2) * 0.5,
        (q + m2 - o1) * 0.5,
        (p + m1 - o0) * 0.5,
    ]
}

/// Level shift and clamp of A.3.3, with the rounding to nearest, ties up.
#[inline]
fn sample<const LEVEL: i32>(value: f64) -> u16 {
    let rounded = (value + f64::from(LEVEL) + 0.5).floor();
    let largest = f64::from(2 * LEVEL - 1);
    if rounded <= 0.0 {
        0
    } else if rounded >= largest {
        largest as u16
    } else {
        rounded as u16
    }
}

/// True when the shifted sum lies within `bound` of a half, where the
/// rounding error of the double precision sum could decide the sample.
#[inline]
fn near_tie(value: f64, bound: f64) -> bool {
    let shifted = value + 128.5;
    let fraction = shifted - shifted.floor();
    fraction < bound || fraction > 1.0 - bound
}

/// The exact sample at `x`, `y` of a block whose double precision sum
/// `value` lies close to a half ([`near_tie`]).
pub(crate) fn exact<const LEVEL: i32>(coef: &[i32; 64], x: usize, y: usize, value: f64) -> u16 {
    // The integer the shifted sum is nearest to: the sample is that or one
    // below, according to which side of it the exact sum lies on.
    let shifted = value + f64::from(LEVEL) + 0.5;
    let floor = shifted.floor();
    let boundary = if shifted - floor < 0.5 { floor } else { floor + 1.0 };
    // 64 times the distance of the shifted sum from the boundary: the
    // shift by LEVEL and a half is 64 LEVEL + 32.
    let mut distance = polynomial(coef, x, y);
    distance[0] += i64::from(64 * LEVEL + 32) - 64 * boundary as i64;
    let rounded = if sign(&distance, shifted >= boundary) >= 0 {
        boundary
    } else {
        boundary - 1.0
    };
    rounded.clamp(0.0, f64::from(2 * LEVEL - 1)) as u16
}

/// A polynomial in `beta = 2 cos(pi/16)` of degree at most seven, by power.
type Polynomial = [i64; 8];

/// `2 cos(m pi/16)`, `m` from 0 to 16, as a polynomial in `beta`:
/// `t(0) = 2`, `t(1) = beta`, and `t(m) = beta t(m-1) - t(m-2)` from the
/// cosine addition formula. Every cosine of a multiple of `pi/16` is one
/// of these, up to its sign.
///
/// `beta` is algebraic of degree eight, with
/// `beta^8 - 8 beta^6 + 20 beta^4 - 16 beta^2 + 2 = 0`, so no power above
/// the seventh is kept: the polynomial of degree at most seven is unique,
/// and its value is rational exactly when the coefficients of `beta` to
/// `beta^7` are zero.
const CHEBYSHEV: [Polynomial; 17] = {
    let mut table = [[0i64; 8]; 17];
    table[0][0] = 2;
    table[1][1] = 1;
    let mut m = 2;
    while m != 17 {
        let product = times_beta(table[m - 1]);
        let mut i = 0;
        while i != 8 {
            table[m][i] = product[i] - table[m - 2][i];
            i += 1;
        }
        m += 1;
    }
    table
};

/// `beta p(beta)` for a polynomial of degree at most seven, reduced by the
/// minimal polynomial of `beta`.
const fn times_beta(p: Polynomial) -> Polynomial {
    let mut out = [0i64; 8];
    let mut i = 0;
    while i != 7 {
        out[i + 1] = p[i];
        i += 1;
    }
    // p[7] beta^8 = p[7] (8 beta^6 - 20 beta^4 + 16 beta^2 - 2)
    out[6] += 8 * p[7];
    out[4] -= 20 * p[7];
    out[2] += 16 * p[7];
    out[0] -= 2 * p[7];
    out
}

/// `t(n) = 2 cos(n pi/16)` for any `n`: `t` is even and has period 32.
fn chebyshev(n: i64) -> Polynomial {
    let n = n.rem_euclid(32) as usize;
    CHEBYSHEV[n.min(32 - n)]
}

/// The product of two polynomials in `beta`, reduced.
fn multiply(a: Polynomial, b: Polynomial) -> Polynomial {
    let mut wide = [0i64; 15];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            wide[i + j] += x * y;
        }
    }
    // beta^k = beta^(k-8) (8 beta^6 - 20 beta^4 + 16 beta^2 - 2) for k >= 8.
    for k in (8..15).rev() {
        let c = wide[k];
        wide[k] = 0;
        wide[k - 2] += 8 * c;
        wide[k - 4] -= 20 * c;
        wide[k - 6] += 16 * c;
        wide[k - 8] -= 2 * c;
    }
    [wide[0], wide[1], wide[2], wide[3], wide[4], wide[5], wide[6], wide[7]]
}

/// 64 times the sum of A.3.3 at `x`, `y`, as a polynomial in `beta` with
/// integer coefficients.
///
/// With `a = (2x+1) u` and `b = (2y+1) v`,
/// `cos(a pi/16) cos(b pi/16) = (t(a+b) + t(a-b)) / 4`, and
/// `4 C(u) C(v)` is 4, `2 sqrt(2) = 2 t(4)` or 2.
fn polynomial(coef: &[i32; 64], x: usize, y: usize) -> Polynomial {
    let mut sum = [0i64; 8];
    for vertical in 0..8 {
        for horizontal in 0..8 {
            let value = i64::from(coef[vertical * 8 + horizontal]);
            if value == 0 {
                continue;
            }
            let a = ((2 * x + 1) * horizontal) as i64;
            let b = ((2 * y + 1) * vertical) as i64;
            let ta = chebyshev(a + b);
            let tb = chebyshev(a - b);
            let mut cosines = [0i64; 8];
            for ((out, &p), &q) in cosines.iter_mut().zip(&ta).zip(&tb) {
                *out = p + q;
            }
            let weight = match (horizontal == 0, vertical == 0) {
                (false, false) => [4, 0, 0, 0, 0, 0, 0, 0],
                (true, true) => [2, 0, 0, 0, 0, 0, 0, 0],
                _ => {
                    let mut weight = [0i64; 8];
                    for (out, &c) in weight.iter_mut().zip(&CHEBYSHEV[4]) {
                        *out = 2 * c;
                    }
                    weight
                }
            };
            let term = multiply(cosines, weight);
            for (out, &c) in sum.iter_mut().zip(&term) {
                *out += value * c;
            }
        }
    }
    sum
}

/// The sign of `p(beta)`. Exact when the value is rational; otherwise taken
/// from a sum in double-double precision, and `fallback` when that sum is
/// within `2^-80` of the coefficients of zero, which no block reaches.
fn sign(p: &Polynomial, fallback: bool) -> i32 {
    if p[1..].iter().all(|&c| c == 0) {
        return match p[0].cmp(&0) {
            Ordering::Greater => 1,
            Ordering::Less => -1,
            Ordering::Equal => 0,
        };
    }
    // Dividing by the greatest common divisor keeps the coefficients small.
    let divisor = p
        .iter()
        .filter(|&&c| c != 0)
        .map(|c| c.unsigned_abs())
        .fold(0, |a, b| gcd(a, b));
    let c = p.map(|c| c as f64 / divisor as f64);
    let mut sum = Pair(c[7], 0.0);
    for &c in c[..7].iter().rev() {
        sum = sum * BETA + Pair(c, 0.0);
    }
    let scale: f64 = c
        .iter()
        .enumerate()
        .map(|(i, &c)| c.abs() * BETA.0.powi(i as i32))
        .sum();
    if sum.0.abs() > scale * 2f64.powi(-80) {
        return if sum.0 > 0.0 { 1 } else { -1 };
    }
    if fallback {
        1
    } else {
        -1
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// A real number as two doubles, the second holding what the first misses:
/// about 106 significant bits.
#[derive(Clone, Copy)]
struct Pair(f64, f64);

impl Pair {
    /// Knuth's two-sum: the sum and its exact rounding error.
    fn add(self, other: Pair) -> Pair {
        let sum = self.0 + other.0;
        let reversed = sum - self.0;
        let error = (self.0 - (sum - reversed)) + (other.0 - reversed);
        quick_sum(sum, error + self.1 + other.1)
    }

    /// The product, with its exact rounding error from a fused
    /// multiply-add (or the exact fallback the platform provides for it).
    fn mul(self, other: Pair) -> Pair {
        let product = self.0 * other.0;
        let error = self.0.mul_add(other.0, -product);
        quick_sum(product, error + self.0 * other.1 + self.1 * other.0)
    }
}

impl std::ops::Add for Pair {
    type Output = Pair;
    fn add(self, other: Pair) -> Pair {
        Pair::add(self, other)
    }
}

impl std::ops::Mul for Pair {
    type Output = Pair;
    fn mul(self, other: Pair) -> Pair {
        Pair::mul(self, other)
    }
}

/// `a + b` as a pair, for `|a| >= |b|`.
fn quick_sum(a: f64, b: f64) -> Pair {
    let sum = a + b;
    Pair(sum, b - (sum - a))
}

/// `cos((2n+1) pi/4)` without its 1/sqrt(2): +1 where the cosine is
/// positive, -1 where it is negative.
#[cfg(test)]
#[inline]
fn sign4(n: usize) -> i32 {
    if n & 3 == 0 || n & 3 == 3 {
        1
    } else {
        -1
    }
}

/// A block whose only coefficients are the four with a rational basis. The
/// sum is `1/8` of an integer, so the rounding is exact. The sum depends
/// on `x` and `y` only through the signs of `cos((2x+1) pi/4)` and
/// `cos((2y+1) pi/4)`, so the block has four values at most, and one when
/// only the DC coefficient is coded, which is most of a picture's blocks.
fn inverse_rational<const LEVEL: i32>(coef: &[i32; 64], mut put: impl FnMut(usize, u16)) {
    let [dc, horizontal, vertical, corner] = [0, 4, 32, 36].map(|at| i64::from(coef[at]));
    let eighth = |sx: i64, sy: i64| {
        let sum = dc + sx * horizontal + sy * vertical + sx * sy * corner;
        (((sum + 4) >> 3) + i64::from(LEVEL)).clamp(0, i64::from(2 * LEVEL - 1)) as u16
    };
    if horizontal == 0 && vertical == 0 && corner == 0 {
        let sample = eighth(1, 1);
        (0..64).for_each(|at| put(at, sample));
        return;
    }
    // Indexed by the sign of the cosine, as 0 for positive and 1 for
    // negative: cos((2n+1) pi/4) is positive for n = 0, 3, 4 and 7.
    let corners = [[eighth(1, 1), eighth(1, -1)], [eighth(-1, 1), eighth(-1, -1)]];
    const NEGATIVE: [usize; 8] = [0, 1, 1, 0, 0, 1, 1, 0];
    for y in 0..8 {
        for x in 0..8 {
            put(y * 8 + x, corners[NEGATIVE[x]][NEGATIVE[y]]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sum of A.3.3 as written, without any factorisation.
    fn reference(coef: &[i64; 64]) -> [f64; 64] {
        let c = |frequency: usize| {
            if frequency == 0 {
                FRAC_1_SQRT_2
            } else {
                1.0
            }
        };
        let mut out = [0f64; 64];
        for y in 0..8 {
            for x in 0..8 {
                let mut sum = 0.0;
                let cosine = |frequency: usize, sample: usize| {
                    (((2 * sample + 1) * frequency) as f64 * std::f64::consts::PI / 16.0).cos()
                };
                for vertical in 0..8 {
                    for horizontal in 0..8 {
                        sum += c(horizontal)
                            * c(vertical)
                            * coef[vertical * 8 + horizontal] as f64
                            * cosine(horizontal, x)
                            * cosine(vertical, y);
                    }
                }
                out[y * 8 + x] = 0.25 * sum;
            }
        }
        out
    }

    /// A small deterministic generator, so that failures repeat.
    struct Random(u64);
    impl Random {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn signed(&mut self, magnitude: u64) -> i64 {
            self.below(2 * magnitude + 1) as i64 - magnitude as i64
        }
    }

    fn narrow(coef: &[i64; 64]) -> [i32; 64] {
        let mut out = [0i32; 64];
        for (out, &value) in out.iter_mut().zip(coef) {
            *out = value as i32;
        }
        out
    }

    fn ours(coef: &[i64; 64]) -> [u8; 64] {
        let mut out = [0u8; 64];
        inverse(&narrow(coef), &mut out);
        out
    }

    /// Every sample decided exactly, from the written sum's value.
    fn exactly(coef: &[i64; 64]) -> [u8; 64] {
        let sum = reference(coef);
        std::array::from_fn(|index| {
            let narrow = narrow(coef);
            exact::<128>(&narrow, index % 8, index / 8, sum[index]) as u8
        })
    }

    /// The polynomial in `beta` evaluated in double precision.
    fn evaluate(p: Polynomial) -> f64 {
        p.iter().rev().fold(0.0, |sum, &c| sum * BETA.0 + c as f64)
    }

    /// Compares with the written sum, leaving out the samples that sit
    /// exactly on a half: the double precision value of a tie carries the
    /// noise of the written sum itself, and the ties have their own tests.
    fn assert_matches_reference(coef: &[i64; 64]) {
        let sum = reference(coef);
        let (got, mut compared) = (ours(coef), 0);
        for (index, &value) in sum.iter().enumerate() {
            if (value - value.floor() - 0.5).abs() < 1e-9 {
                continue;
            }
            assert_eq!(u16::from(got[index]), sample::<128>(value), "coef {coef:?}");
            compared += 1;
        }
        assert!(compared > 0);
    }

    #[test]
    fn the_factorised_sum_is_the_sum_of_the_specification() {
        let mut random = Random(0x4d4a_5045_4711);
        for sparse in [1usize, 2, 5, 64] {
            for _ in 0..200 {
                // Coefficients that keep the picture in range, mostly.
                let mut coef = [0i64; 64];
                for _ in 0..sparse {
                    coef[random.below(64) as usize] = random.signed(1500);
                }
                coef[0] = random.signed(900);
                assert_matches_reference(&coef);
                // And the fast path and the exact decision agree on every
                // sample, ties included.
                assert_eq!(ours(&coef), exactly(&coef), "coef {coef:?}");
            }
        }
    }

    #[test]
    fn every_single_coefficient_reconstructs_its_basis() {
        // Every basis pattern with amplitudes that take the picture to its
        // rails and back, so that the clamp is exercised too.
        for index in 0..64 {
            for amplitude in [-4000i64, -511, -7, 1, 9, 511, 4000] {
                let mut coef = [0i64; 64];
                coef[index] = amplitude;
                assert_matches_reference(&coef);
            }
        }
    }

    #[test]
    fn a_dc_only_block_is_its_coefficient_over_eight_with_ties_up() {
        for coefficient in [-2008i64, -13, -12, -5, -4, -3, -1, 0, 1, 3, 4, 5, 11, 12, 13, 2007] {
            let mut coef = [0i64; 64];
            coef[0] = coefficient;
            let value = (((coefficient + 4) >> 3) + 128).clamp(0, 255) as u8;
            assert_eq!(ours(&coef), [value; 64], "coefficient {coefficient}");
        }
    }

    #[test]
    fn the_four_rational_coefficients_round_exactly_at_ties() {
        // S(4,0) alone is +/-1/8 per sample, +1/2 on the first row: a tie,
        // which rounds up to 129, and -1/2 on the second, up to 128.
        let mut coef = [0i64; 64];
        coef[32] = 4;
        let got = ours(&coef);
        assert_eq!(got[0], 129);
        assert_eq!(got[8], 128);
        // Every row is constant: 129 where sign4(y) is +1, 128 where -1.
        let want: Vec<u8> = (0..64)
            .map(|index| if sign4(index / 8) == 1 { 129 } else { 128 })
            .collect();
        assert_eq!(got.as_slice(), &want[..]);
        // A DC-only block of 8 adds one: 1 1/2 rounds to 2, 1/2 to 1.
        coef[0] = 8;
        let got = ours(&coef);
        assert_eq!(got[0], 130);
        assert_eq!(got[8], 129);
        // S(0,4) alone: a half where sign4(x) is +1, minus a half elsewhere.
        coef = [0i64; 64];
        coef[4] = 4;
        assert_eq!(
            ours(&coef),
            std::array::from_fn(|index| if sign4(index % 8) == 1 { 129 } else { 128 })
        );
        // S(4,4) alone: the signs of x and y multiply, so rows alternate
        // between that pattern and its inverse.
        let by_signs = |value: &dyn Fn(i32, i32) -> u8| -> [u8; 64] {
            std::array::from_fn(|index| value(sign4(index % 8), sign4(index / 8)))
        };
        coef = [0i64; 64];
        coef[36] = 4;
        assert_eq!(ours(&coef), by_signs(&|sx, sy| if sx * sy == 1 { 129 } else { 128 }));
        // All four at 4: (1 + sx) (1 + sy) / 2, which is 2 only at the
        // corners where both signs are +1, and 0 everywhere else.
        coef = [0i64; 64];
        coef[0] = 4;
        coef[4] = 4;
        coef[32] = 4;
        coef[36] = 4;
        assert_eq!(ours(&coef), by_signs(&|sx, sy| if sx == 1 && sy == 1 { 130 } else { 128 }));
        // Any coefficient outside the four takes the block down the
        // double precision path, which agrees away from ties.
        coef[9] = 1;
        assert_matches_reference(&coef);
    }

    #[test]
    fn rational_blocks_with_every_coefficient_have_the_sum_at_every_sample() {
        // The four corners of the sign pattern carry all four coefficients
        // at once; a block of them must match the sum written out per
        // sample, saturation included, whatever their magnitudes.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % 2001
        };
        for _ in 0..2000 {
            let mut coef = [0i32; 64];
            for &index in &RATIONAL {
                coef[index] = next() as i32 - 1000;
            }
            let mut got = [0u8; 64];
            inverse(&coef, &mut got);
            let want: Vec<u8> = (0..64)
                .map(|index| {
                    // The written sum: each of the four contributes its
                    // value, a sign and 1/8 (cos((2n+1) pi/4) is +/- 1/sqrt(2)).
                    let (sx, sy) = (sign4(index % 8) as f64, sign4(index / 8) as f64);
                    let sum = coef[0] as f64
                        + sx * coef[4] as f64
                        + sy * coef[32] as f64
                        + sx * sy * coef[36] as f64;
                    ((sum / 8.0 + 128.5).floor().clamp(0.0, 255.0)) as u8
                })
                .collect();
            assert_eq!(got.as_slice(), &want[..], "{coef:?}");
        }
    }

    #[test]
    fn samples_saturate_at_the_rails() {
        let mut coef = [0i64; 64];
        coef[0] = 9000;
        assert_eq!(ours(&coef), [255; 64]);
        coef[0] = -9000;
        assert_eq!(ours(&coef), [0; 64]);
        let sample = sample::<128>;
        assert_eq!((sample(-127.5), sample(-127.49), sample(126.5), sample(126.49)), (1, 1, 255, 254));
        assert_eq!((sample(-128.5), sample(-128.49), sample(126.6), sample(128.0)), (0, 0, 255, 255));
    }

    #[test]
    fn the_chebyshev_polynomials_are_the_cosines() {
        for m in 0..=16 {
            let want = 2.0 * (m as f64 * std::f64::consts::PI / 16.0).cos();
            assert!((evaluate(CHEBYSHEV[m]) - want).abs() < 1e-12, "t({m})");
        }
        // t(8) is the minimal polynomial of beta, and t(16) is -2.
        assert_eq!(CHEBYSHEV[8], [0; 8]);
        assert_eq!(CHEBYSHEV[16], [-2, 0, 0, 0, 0, 0, 0, 0]);
        // t is even and has period 32.
        assert_eq!(chebyshev(-7), CHEBYSHEV[7]);
        assert_eq!(chebyshev(41), CHEBYSHEV[9]);
        assert_eq!(chebyshev(225), CHEBYSHEV[1]);
        // 2 t(4) is 2 sqrt(2), the weight of a coefficient with one zero
        // frequency: beta^4 - 4 beta^2 + 2 is sqrt(2).
        assert!((evaluate(CHEBYSHEV[4]) - std::f64::consts::SQRT_2).abs() < 1e-12);
    }

    #[test]
    fn sixty_four_times_the_sum_is_a_polynomial_in_beta() {
        let mut random = Random(0x504f_4c59);
        for _ in 0..40 {
            let mut coef = [0i64; 64];
            for _ in 0..random.below(20) {
                coef[random.below(64) as usize] = random.signed(2000);
            }
            coef[0] = random.signed(2000);
            let sum = reference(&coef);
            for index in 0..64 {
                let p = polynomial(&narrow(&coef), index % 8, index / 8);
                let got = evaluate(p);
                let want = 64.0 * sum[index];
                assert!(
                    (got - want).abs() < 1e-7 * (1.0 + want.abs()),
                    "coef {coef:?} at {index}: {got} vs {want}"
                );
            }
        }
        // The four rational coefficients give a polynomial without any
        // irrational part, and any other coefficient alone gives one with.
        let mut coef = [0i64; 64];
        coef[36] = 4;
        for index in 0..64 {
            let p = polynomial(&narrow(&coef), index % 8, index / 8);
            assert!(p[1..].iter().all(|&c| c == 0), "{p:?}");
        }
        coef = [0i64; 64];
        coef[9] = 1;
        assert!(polynomial(&narrow(&coef), 0, 0)[1..].iter().any(|&c| c != 0));
    }

    #[test]
    fn blocks_beyond_the_four_can_land_on_a_half_exactly() {
        // S(2,2) and S(6,6) at 4 each are -1 at (4, 0), and a DC of 4 adds
        // 1/2: exactly on a half, which rounds up to 0.
        let mut coef = [0i64; 64];
        coef[0] = 4;
        coef[18] = 4;
        coef[54] = 4;
        let block = narrow(&coef);
        let p = polynomial(&block, 4, 0);
        assert_eq!(p, [-32, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(ours(&coef)[4], 128);
        // The double precision value of that sum sits on the other side
        // of the half on purpose: only the exact decision gets it right.
        let sum = reference(&coef);
        assert!((sum[4] + 0.5).abs() < 1e-9, "{}", sum[4]);
        // Among blocks of one or two even frequencies, many a sample is
        // exactly on a half; the fast path agrees with the exact decision
        // on every sample of every one of them.
        let even = [0usize, 2, 4, 6, 16, 18, 20, 22, 32, 34, 36, 38, 48, 50, 52, 54];
        let mut ties = 0;
        for &first in &even {
            for &second in &even {
                for (a, b) in [(1i64, 1), (1, 2), (2, 1), (4, 1), (1, 4), (2, 2), (4, 2)] {
                    let mut coef = [0i64; 64];
                    coef[first] = a;
                    coef[second] += b;
                    assert_eq!(ours(&coef), exactly(&coef), "coef {coef:?}");
                    let block = narrow(&coef);
                    for index in 0..64 {
                        let p = polynomial(&block, index % 8, index / 8);
                        if p[1..].iter().all(|&c| c == 0) && p[0].rem_euclid(64) == 32 {
                            ties += 1;
                        }
                    }
                }
            }
        }
        assert!(ties > 100, "{ties} exact ties found");
    }

    #[test]
    fn an_irrational_sum_is_signed_far_beyond_double_precision() {
        // A convergent of sqrt(2), one above: 768398401 - 538272214 sqrt(2)
        // is 6.5e-10, far below the double precision error of a sum of terms
        // near 4e9. The polynomials are that difference and its negation.
        let (p, q) = (768398401i64, 538272214i64);
        let negative = [-p, 0, -4 * q, 0, q, 0, 0, 0];
        let positive = [p, 0, 4 * q, 0, -q, 0, 0, 0];
        assert_eq!(sign(&negative, true), -1);
        assert_eq!(sign(&positive, false), 1);
        // Rational values are signed exactly, zero included.
        assert_eq!(sign(&[0, 0, 0, 0, 0, 0, 0, 0], false), 0);
        assert_eq!(sign(&[-1, 0, 0, 0, 0, 0, 0, 0], false), -1);
        assert_eq!(sign(&[1, 0, 0, 0, 0, 0, 0, 0], false), 1);
        // beta - 2 is negative, beta - 1 positive.
        assert_eq!(sign(&[-2, 1, 0, 0, 0, 0, 0, 0], false), -1);
        assert_eq!(sign(&[-1, 1, 0, 0, 0, 0, 0, 0], false), 1);
        // The double-double pair holds beta to about 106 bits.
        let beta = Pair::add(BETA, Pair(0.0, 0.0));
        assert_eq!((beta.0, beta.1), (BETA.0, BETA.1));
        let square = BETA * BETA;
        assert!((square.0 + square.1 - 3.8477590650225735).abs() < 1e-15);
    }
}
