//! Constrained directional enhancement filter (section 7.15) for one block.
//!
//! A block is filtered from a copy with its surroundings into the plane, so
//! that filtering in place never reads a filtered sample. Samples that are
//! not available hold [`MISSING`] in the copy, which is so far from any real
//! sample that `constrain()` gives 0 for it.

use crate::simd::{with_avx2, I16x8, Lane, Pixel, U8x16};

/// Rows and columns around a block that the filter reads.
pub const BORDER: usize = 2;
/// Row length of the copy: a 64x64 block with its surroundings, and what
/// loading whole vectors may read beyond.
pub const STRIDE: usize = 64 + 2 * BORDER + 12;
pub const MISSING: i16 = i16::MAX;

/// The unfiltered samples of a row of 8x8 blocks of a 64x64 block. The first
/// sample of the row is at [`ORIGIN`].
pub type Copy<T> = [T; LENGTH];
pub const LENGTH: usize = STRIDE * (8 + 2 * BORDER);
pub const ORIGIN: usize = BORDER * STRIDE + BORDER;

/// `Cdef_Directions` as offsets into the copy.
const OFFSETS: [[isize; 2]; 8] = {
    const fn at(dy: isize, dx: isize) -> isize {
        dy * STRIDE as isize + dx
    }
    [
        [at(-1, 1), at(-2, 2)],
        [at(0, 1), at(-1, 2)],
        [at(0, 1), at(0, 2)],
        [at(0, 1), at(1, 2)],
        [at(1, 1), at(2, 2)],
        [at(1, 0), at(2, 1)],
        [at(1, 0), at(2, 0)],
        [at(1, 0), at(2, -1)],
    ]
};

/// Strengths are scaled to the bit depth, which `depth_shift` exceeds 8 by.
#[derive(Clone, Copy)]
pub struct Strength {
    pub primary: i32,
    pub secondary: i32,
    pub damping: i32,
    pub direction: usize,
    pub depth_shift: u32,
}

with_avx2! {
    /// Filters a `w` by `h` block, each 4 or 8, that starts at `at` in the
    /// copy.
    pub fn filter<P: Pixel> / filter_body / filter_avx2 (
        copy: &Copy<i16>,
        at: usize,
        w: usize,
        h: usize,
        strength: Strength,
        dst: &mut [P],
        stride: usize,
    )
}

#[inline(always)]
fn filter_body<P: Pixel>(
    copy: &Copy<i16>,
    at: usize,
    w: usize,
    h: usize,
    strength: Strength,
    dst: &mut [P],
    stride: usize,
) {
    match (strength.primary != 0, strength.secondary != 0) {
        (true, true) => filter_taps::<P, true, true>(copy, at, w, h, strength, dst, stride),
        (true, false) => filter_taps::<P, true, false>(copy, at, w, h, strength, dst, stride),
        (false, true) => filter_taps::<P, false, true>(copy, at, w, h, strength, dst, stride),
        (false, false) => {}
    }
}

#[inline(always)]
fn filter_taps<P: Pixel, const PRIMARY: bool, const SECONDARY: bool>(
    copy: &Copy<i16>,
    at: usize,
    w: usize,
    h: usize,
    strength: Strength,
    dst: &mut [P],
    stride: usize,
) {
    let Strength {
        primary,
        secondary,
        damping,
        direction,
        depth_shift,
    } = strength;
    let (primary_shift, secondary_shift) =
        (adjusted(damping, primary), adjusted(damping, secondary));
    let odd = primary >> depth_shift & 1 != 0;
    let primary_taps = if odd { [3, 3] } else { [4, 2] };
    // Blocks of four columns are filtered two rows at a time.
    let step = if w == 4 { 2 } else { 1 };
    for y in (0..h).step_by(step) {
        let base = at + y * STRIDE;
        let load = |offset: isize| {
            let from = (base as isize + offset) as usize;
            if w == 4 {
                let row = |from: usize| copy[from..from + 4].try_into().expect("four samples");
                I16x8::load_halves(row(from), row(from + STRIDE))
            } else {
                I16x8::load(copy[from..from + 8].try_into().expect("eight samples"))
            }
        };
        let x = load(0);
        let (mut sum, mut low, mut high) = (I16x8::splat(0), x, x);
        for k in 0..2 {
            // The taps of a pair on opposite sides of the sample.
            let mut pair = |offset: isize, strength: i32, shift: u32| {
                let mut limited = I16x8::splat(0);
                for p in [load(offset), load(-offset)] {
                    if PRIMARY && SECONDARY {
                        low = low.min(p);
                        high = high.max(p.zero_if(I16x8::splat(MISSING)));
                    }
                    limited = limited.add(constrain(p, x, strength as i16, shift));
                }
                limited
            };
            if PRIMARY {
                let limited = pair(OFFSETS[direction][k], primary, primary_shift);
                sum = sum.mul_add(limited, primary_taps[k]);
            }
            if SECONDARY {
                let a = pair(OFFSETS[(direction + 2) & 7][k], secondary, secondary_shift);
                let b = pair(OFFSETS[(direction + 6) & 7][k], secondary, secondary_shift);
                sum = sum.mul_add(a.add(b), 2 - k as i16);
            }
        }
        // Round2 away from zero for negative sums.
        let mut v = x.add(sum.add(sum.shr(15)).round_shr(4));
        // The taps of one kind add up to 12 of 16, so that they alone never
        // leave the range of the samples they read.
        if PRIMARY && SECONDARY {
            v = v.max(low).min(high);
        }
        if w == 4 {
            let mut out = [P::default(); 8];
            P::store(v, &mut out);
            dst[y * stride..][..4].copy_from_slice(&out[..4]);
            dst[(y + 1) * stride..][..4].copy_from_slice(&out[4..]);
        } else {
            let row: &mut [P] = &mut dst[y * stride..][..8];
            P::store(v, row.try_into().expect("eight samples"));
        }
    }
}

/// The damping of a strength, as the shift that `constrain()` uses.
fn adjusted(damping: i32, strength: i32) -> u32 {
    (damping - strength.max(1).ilog2() as i32).max(0) as u32
}

with_avx2! {
    /// [`filter`] for 8-bit samples with none missing.
    pub fn filter_bytes / bytes_body / bytes_avx2 (
        copy: &Copy<u8>,
        at: usize,
        w: usize,
        h: usize,
        strength: Strength,
        dst: &mut [u8],
        stride: usize,
    )
}

#[inline(always)]
fn bytes_body(
    copy: &Copy<u8>,
    at: usize,
    w: usize,
    h: usize,
    strength: Strength,
    dst: &mut [u8],
    stride: usize,
) {
    match (w == 8, strength.primary != 0, strength.secondary != 0) {
        (true, true, true) => bytes_taps::<8, true, true>(copy, at, h, strength, dst, stride),
        (true, true, false) => bytes_taps::<8, true, false>(copy, at, h, strength, dst, stride),
        (true, false, true) => bytes_taps::<8, false, true>(copy, at, h, strength, dst, stride),
        (false, true, true) => bytes_taps::<4, true, true>(copy, at, h, strength, dst, stride),
        (false, true, false) => bytes_taps::<4, true, false>(copy, at, h, strength, dst, stride),
        (false, false, true) => bytes_taps::<4, false, true>(copy, at, h, strength, dst, stride),
        (_, false, false) => {}
    }
}

/// Two rows of eight samples or four rows of four.
#[inline(always)]
fn load_bytes<const W: usize>(copy: &Copy<u8>, from: usize) -> U8x16 {
    if W == 8 {
        let rows: &[u8; STRIDE + 8] = copy[from..from + STRIDE + 8]
            .try_into()
            .expect("a constant length");
        let row = |r: usize| {
            rows[r * STRIDE..r * STRIDE + 8]
                .try_into()
                .expect("eight samples")
        };
        return U8x16::halves(row(0), row(1));
    }
    let rows: &[u8; 3 * STRIDE + 4] = copy[from..from + 3 * STRIDE + 4]
        .try_into()
        .expect("a constant length");
    let pair = |r: usize| -> [u8; 8] {
        let row = |r: usize| {
            u32::from_ne_bytes(
                rows[r * STRIDE..r * STRIDE + 4]
                    .try_into()
                    .expect("four samples"),
            )
        };
        let [a, b] = [row(r), row(r + 1)].map(u32::to_ne_bytes);
        [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
    };
    U8x16::halves(&pair(0), &pair(2))
}

/// The same steps as [`filter_taps`], for 16 samples at a time. The limited
/// differences are 15 at most, so sums of four of them fit a signed byte.
#[inline(always)]
fn bytes_taps<const W: usize, const PRIMARY: bool, const SECONDARY: bool>(
    copy: &Copy<u8>,
    at: usize,
    h: usize,
    strength: Strength,
    dst: &mut [u8],
    stride: usize,
) {
    let Strength {
        primary,
        secondary,
        damping,
        direction,
        ..
    } = strength;
    let (primary_shift, secondary_shift) =
        (adjusted(damping, primary), adjusted(damping, secondary));
    let primary_taps = if primary & 1 != 0 { [3, 3] } else { [4, 2] };
    let rows = 16 / W;
    for y in (0..h).step_by(rows) {
        let base = at + y * STRIDE;
        let x = load_bytes::<W>(copy, base);
        let (mut sum, mut low, mut high) = ([I16x8::splat(0); 2], x, x);
        for k in 0..2 {
            macro_rules! pair {
                ($offset:expr, $strength:expr, $shift:expr) => {{
                    let a = load_bytes::<W>(copy, (base as isize + $offset) as usize);
                    let b = load_bytes::<W>(copy, (base as isize - $offset) as usize);
                    if PRIMARY && SECONDARY {
                        low = low.min(a).min(b);
                        high = high.max(a).max(b);
                    }
                    let strength = $strength as u8;
                    a.constrained(x, strength, $shift)
                        .add(b.constrained(x, strength, $shift))
                }};
            }
            if PRIMARY {
                let limited = pair!(OFFSETS[direction & 7][k], primary, primary_shift);
                sum = limited.accumulate(sum, primary_taps[k]);
            }
            if SECONDARY {
                let a = pair!(OFFSETS[(direction + 2) & 7][k], secondary, secondary_shift);
                let b = pair!(OFFSETS[(direction + 6) & 7][k], secondary, secondary_shift);
                sum = a.add(b).accumulate(sum, 2 - k as i8);
            }
        }
        let mut v = x.add_wide(sum.map(|sum| sum.add(sum.shr(15)).round_shr(4)));
        if PRIMARY && SECONDARY {
            v = v.max(low).min(high);
        }
        let mut out = [0; 16];
        v.store(&mut out);
        for (r, out) in out.chunks_exact(W).enumerate() {
            let to: &mut [u8] = &mut dst[(y + r) * stride..][..W];
            to.copy_from_slice(out);
        }
    }
}

/// `constrain(p - x, strength, damping)`.
#[inline(always)]
fn constrain(p: I16x8, x: I16x8, strength: i16, shift: u32) -> I16x8 {
    let difference = p.sub(x);
    let size = difference.abs();
    let limit = I16x8::splat(strength)
        .sub(size.shr(shift))
        .max(I16x8::splat(0));
    size.min(limit).negate_if(difference)
}

/// `Div_Table`, by the number of samples on a line.
const DIV_TABLE: [i32; 9] = [0, 840, 420, 280, 210, 168, 140, 120, 105];

with_avx2! {
    /// Direction process (section 7.15.2) for the 8x8 block at `at` in the
    /// copy: the direction and the variance.
    pub fn direction<T: Lane> / direction_body / direction_avx2 (
        copy: &Copy<T>,
        at: usize,
        depth_shift: u32,
        out: &mut (usize, i32),
    )
}

#[inline(always)]
fn direction_body<T: Lane>(copy: &Copy<T>, at: usize, depth_shift: u32, out: &mut (usize, i32)) {
    let mut partial = [[0i16; 16]; 8];
    let mut columns = I16x8::splat(0);
    let mut above = I16x8::splat(0);
    let add = |to: &mut [i16; 16], at: usize, v: I16x8| {
        let to: &mut [i16; 8] = (&mut to[at..at + 8]).try_into().expect("eight sums");
        I16x8::load(to).add(v).store(to);
    };
    for i in 0..8 {
        let from = at + i * STRIDE;
        let row = T::load(copy[from..from + 8].try_into().expect("eight samples"));
        let row = row.shr(depth_shift).sub(I16x8::splat(128));
        columns = columns.add(row);
        add(&mut partial[0], i, row);
        // Line 7 + i - j, counted from the other end.
        add(&mut partial[4], 7 - i, row);
        // Pairs of columns in the lower half, zeros in the upper.
        let pairs = row.pair_sums();
        partial[2][i] = pairs.sum4();
        add(&mut partial[1], i, pairs);
        // Line 3 + i - j / 2, counted from the other end.
        add(&mut partial[3], 7 - i, pairs);
        if i & 1 == 1 {
            let rows = above.add(row);
            add(&mut partial[5], 3 - i / 2, rows);
            add(&mut partial[7], i / 2, rows);
        }
        above = row;
    }
    columns.store((&mut partial[6][..8]).try_into().expect("eight sums"));

    let square = |v: i16| v as i32 * v as i32;
    let mut cost = [0i32; 8];
    for d in [2, 6] {
        cost[d] = partial[d][..8].iter().map(|&v| square(v)).sum::<i32>() * DIV_TABLE[8];
    }
    for d in [0, 4] {
        // Line i has i + 1 samples up to the middle and as many from the end.
        let ends =
            |i: usize| (square(partial[d][i]) + square(partial[d][14 - i])) * DIV_TABLE[i + 1];
        cost[d] = (0..7).map(ends).sum::<i32>() + square(partial[d][7]) * DIV_TABLE[8];
    }
    for d in [1, 3, 5, 7] {
        let middle: i32 = partial[d][3..8].iter().map(|&v| square(v)).sum();
        let ends =
            |i: usize| (square(partial[d][i]) + square(partial[d][10 - i])) * DIV_TABLE[2 * i + 2];
        cost[d] = middle * DIV_TABLE[8] + (0..3).map(ends).sum::<i32>();
    }
    let (mut best, mut best_cost) = (0, 0);
    for (d, &cost) in cost.iter().enumerate() {
        if cost > best_cost {
            (best, best_cost) = (d, cost);
        }
    }
    *out = (best, (best_cost - cost[(best + 4) & 7]) >> 10);
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIRECTIONS: [[[i32; 2]; 2]; 8] = [
        [[-1, 1], [-2, 2]],
        [[0, 1], [-1, 2]],
        [[0, 1], [0, 2]],
        [[0, 1], [1, 2]],
        [[1, 1], [2, 2]],
        [[1, 0], [2, 1]],
        [[1, 0], [2, 0]],
        [[1, 0], [2, -1]],
    ];

    fn random(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        *seed >> 8
    }

    /// Smooth with noise, extremes or missing samples, by `kind`.
    fn copy(seed: &mut u32, depth: u32, kind: u32) -> Copy<i16> {
        let max = (1 << depth) - 1;
        let base = random(seed) as i32 % (max + 1);
        std::array::from_fn(|i| {
            let r = random(seed);
            let v = match kind {
                0 => base + (r % 64) as i32 - 32,
                1 => {
                    if r & 1 == 0 {
                        0
                    } else {
                        max
                    }
                }
                _ => base + (r % 24) as i32 * (i / STRIDE) as i32 - (i % STRIDE) as i32,
            };
            let border = i < 2 * STRIDE || i % STRIDE < 2 || i / STRIDE >= 10;
            if border && r & 0x300 == 0 {
                MISSING
            } else {
                v.clamp(0, max) as i16
            }
        })
    }

    /// Section 7.15.3 for one sample.
    fn defined(copy: &Copy<i16>, at: usize, s: Strength) -> i32 {
        let x = copy[at] as i32;
        let (mut sum, mut min, mut max) = (0, x, x);
        let odd = s.primary >> s.depth_shift & 1;
        let mut tap = |direction: usize, k: usize, sign: i32, strength: i32, weight: i32| {
            let [dy, dx] = DIRECTIONS[direction & 7][k];
            let p = copy[(at as i32 + sign * (dy * STRIDE as i32 + dx)) as usize];
            if p == MISSING {
                return;
            }
            (min, max) = (min.min(p as i32), max.max(p as i32));
            let difference = p as i32 - x;
            if strength != 0 {
                let shift = (s.damping - strength.ilog2() as i32).max(0);
                let limit = (strength - (difference.abs() >> shift)).clamp(0, difference.abs());
                sum += weight * limit * difference.signum();
            }
        };
        for k in 0..2 {
            for sign in [-1, 1] {
                tap(
                    s.direction,
                    k,
                    sign,
                    s.primary,
                    [[4, 2], [3, 3]][odd as usize][k],
                );
                tap(s.direction + 6, k, sign, s.secondary, 2 - k as i32);
                tap(s.direction + 2, k, sign, s.secondary, 2 - k as i32);
            }
        }
        (x + ((8 + sum - (sum < 0) as i32) >> 4)).clamp(min, max)
    }

    #[test]
    fn blocks_match_the_definition() {
        let mut seed = 1;
        let mut whole = 0;
        for case in 0..6000 {
            let depth = [8, 10, 12][case % 3];
            let mut copy = copy(&mut seed, depth, case as u32 / 3 % 3);
            if case % 2 == 0 {
                copy.iter_mut()
                    .filter(|v| **v == MISSING)
                    .for_each(|v| *v = 77);
            }
            let shift = depth - 8;
            let strength = Strength {
                primary: ((random(&mut seed) % 16) << shift) as i32,
                secondary: ([0, 1, 2, 4][random(&mut seed) as usize % 4] << shift) as i32,
                damping: (2 + random(&mut seed) % 5 + shift) as i32,
                direction: random(&mut seed) as usize % 8,
                depth_shift: shift,
            };
            let (w, h) = [(8, 8), (4, 4), (4, 8), (8, 4)][case / 9 % 4];
            let at = ORIGIN + random(&mut seed) as usize % 8 * 8;
            let mut out = vec![9u16; 11 * h];
            for (i, v) in out.iter_mut().enumerate().filter(|(i, _)| i % 11 < w) {
                *v = copy[at + i / 11 * STRIDE + i % 11] as u16;
            }
            filter(&copy, at, w, h, strength, &mut out, 11);
            if depth == 8 && !copy.contains(&MISSING) {
                let bytes: Copy<u8> = copy.map(|v| v as u8);
                let mut out8 = vec![9u8; 11 * h];
                filter_bytes(&bytes, at, w, h, strength, &mut out8, 11);
                if strength.primary | strength.secondary != 0 {
                    assert!(
                        out8.iter().zip(&out).all(|(&a, &b)| a as u16 == b),
                        "bytes, case {case}"
                    );
                    whole += 1;
                }
            }
            for (i, &v) in out.iter().enumerate() {
                let want = if i % 11 < w {
                    defined(&copy, at + i / 11 * STRIDE + i % 11, strength)
                } else {
                    9
                };
                assert_eq!(v as i32, want, "case {case} sample {i}");
            }
        }
        assert!(whole > 500, "the byte version is hardly tested");
    }

    #[test]
    fn directions_match_the_definition() {
        let mut seed = 5;
        for case in 0..2000 {
            let depth = [8, 10, 12][case % 3];
            let mut copy = copy(&mut seed, depth, case as u32 / 3 % 3);
            if case % 7 == 0 {
                copy.fill(100);
            }
            let mut partial = [[0i64; 15]; 8];
            for (i, j) in (0..64).map(|n| (n / 8, n % 8)) {
                let x = (copy[ORIGIN + i * STRIDE + j] as i64 >> (depth - 8)) - 128;
                let lines = [
                    i + j,
                    i + j / 2,
                    i,
                    3 + i - j / 2,
                    7 + i - j,
                    3 - i / 2 + j,
                    j,
                    i / 2 + j,
                ];
                for (sums, line) in partial.iter_mut().zip(lines) {
                    sums[line] += x;
                }
            }
            // Every line weighs 840 over its number of samples.
            let count = |d: usize, line: usize| {
                (0..64)
                    .filter(|n| {
                        let (i, j) = (n / 8, n % 8);
                        [
                            i + j,
                            i + j / 2,
                            i,
                            3 + i - j / 2,
                            7 + i - j,
                            3 - i / 2 + j,
                            j,
                            i / 2 + j,
                        ][d] == line
                    })
                    .count()
            };
            let cost: Vec<i64> = (0..8)
                .map(|d| {
                    (0..15)
                        .map(|line| partial[d][line].pow(2) * DIV_TABLE[count(d, line)] as i64)
                        .sum()
                })
                .collect();
            let best = (0..8).rev().max_by_key(|&d| cost[d]).unwrap();
            let mut got = (9, 0);
            direction(&copy, ORIGIN, depth - 8, &mut got);
            assert_eq!(
                got,
                (best, (cost[best] - cost[(best + 4) & 7] >> 10) as i32),
                "case {case}"
            );
        }
    }
}
