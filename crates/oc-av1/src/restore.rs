//! Loop restoration (section 7.17), one stripe of 64 luma rows at a time and
//! in place.
//!
//! A stripe reads nothing that restoration changes outside of itself: the
//! lines above and below come from the deblocked frame. So a copy of one
//! unit's part of the stripe is all the memory it takes.

use crate::constants::*;
use crate::simd::{with_avx2, I16x8, I32x8, Pixel};

/// Parameters of a restoration unit.
#[derive(Clone, Copy, Default)]
pub struct Unit {
    /// `RESTORE_NONE`, `RESTORE_WIENER` or `RESTORE_SGRPROJ`.
    pub kind: u8,
    pub set: u8,
    /// The first three taps of the vertical and of the horizontal filter.
    pub wiener: [[i8; 3]; 2],
    pub xqd: [i8; 2],
}

/// Rows and columns around a unit that its filters read.
const BORDER: usize = 3;
const ROWS: usize = 64 + 2 * BORDER;
/// The last unit of a row can be half as wide again. What whole vectors may
/// read beyond is added.
const STRIDE: usize = 384 + 2 * BORDER + 10;

pub struct Scratch {
    /// The samples of the unit and those around it.
    source: Box<[i16; STRIDE * ROWS]>,
    rows: Box<[i16; STRIDE * ROWS]>,
    /// For the box filters: `A` and `B` by row, and their outputs.
    a: Box<[u16; STRIDE * ROWS]>,
    b: Box<[u32; STRIDE * ROWS]>,
    boxes: [Box<[u16; STRIDE * 64]>; 2],
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch {
            source: Box::new([0; STRIDE * ROWS]),
            rows: Box::new([0; STRIDE * ROWS]),
            a: Box::new([0; STRIDE * ROWS]),
            b: Box::new([0; STRIDE * ROWS]),
            boxes: [Box::new([0; STRIDE * 64]), Box::new([0; STRIDE * 64])],
        }
    }
}

/// The deblocked lines next to a stripe, from top to bottom: two, or none at
/// the edges of the frame. One if the frame ends after it.
#[derive(Clone, Copy)]
pub struct Lines<'a, P> {
    pub above: &'a [&'a [P]],
    pub below: &'a [&'a [P]],
}

/// Filters a stripe of `h` rows and `width` columns whose first sample is
/// `samples[0]`. `units` are those of its row, `unit_size` columns apart.
#[allow(clippy::too_many_arguments)]
pub fn stripe<P: Pixel>(
    samples: &mut [P],
    stride: usize,
    width: usize,
    h: usize,
    lines: Lines<P>,
    units: &[Unit],
    unit_size: usize,
    bit_depth: u32,
    scratch: &mut Scratch,
) {
    // Unfiltered samples left of the unit.
    let mut left = [[P::default(); BORDER]; 64];
    for (i, unit) in units.iter().enumerate() {
        let x = i * unit_size;
        // The last unit also takes what is left of the row.
        let end = if i + 1 == units.len() {
            width
        } else {
            x + unit_size
        };
        let w = end - x;
        let mut left_next = [[P::default(); BORDER]; 64];
        if i + 1 < units.len() {
            for (y, left) in left_next[..h].iter_mut().enumerate() {
                left.copy_from_slice(&samples[y * stride + end - BORDER..y * stride + end]);
            }
        }
        let left = std::mem::replace(&mut left, left_next);
        if unit.kind == RESTORE_NONE {
            continue;
        }
        for (r, to) in scratch
            .source
            .chunks_exact_mut(STRIDE)
            .take(h + 2 * BORDER)
            .enumerate()
        {
            // Two lines are kept on each side, and the outer one is repeated.
            let (from, inside) = if r < BORDER {
                match lines.above {
                    [] => (&samples[..width], Some(0)),
                    above => (above[r.saturating_sub(1)], None),
                }
            } else if r < h + BORDER {
                (&samples[(r - BORDER) * stride..][..width], Some(r - BORDER))
            } else {
                match lines.below {
                    [] => (&samples[(h - 1) * stride..][..width], Some(h - 1)),
                    below => (below[(r - h - BORDER).min(below.len() - 1)], None),
                }
            };
            let after = (width - end).min(BORDER);
            for (to, &v) in to[BORDER..].iter_mut().zip(&from[x..end + after]) {
                *to = v.get() as i16;
            }
            let last = to[BORDER + w + after - 1];
            to[BORDER + w + after..2 * BORDER + w].fill(last);
            for k in 0..BORDER {
                to[k] = match inside {
                    _ if i == 0 => to[BORDER],
                    Some(row) => left[row][k].get() as i16,
                    None => from[x - BORDER + k].get() as i16,
                };
            }
        }
        if unit.kind == RESTORE_WIENER {
            wiener(
                scratch,
                unit.wiener,
                w,
                h,
                bit_depth,
                &mut samples[x..],
                stride,
            );
        } else {
            self_guided(scratch, *unit, w, h, bit_depth, &mut samples[x..], stride);
        }
    }
}

with_avx2! {
    /// Wiener filter process (section 7.17.4).
    pub fn wiener<P: Pixel> / wiener_body / wiener_avx2 (
        scratch: &mut Scratch,
        taps: [[i8; 3]; 2],
        w: usize,
        h: usize,
        bit_depth: u32,
        dst: &mut [P],
        stride: usize,
    )
}

/// Eight lanes from `at` on.
#[inline(always)]
fn load(row: &[i16], at: usize) -> I16x8 {
    I16x8::load(row[at..at + 8].try_into().expect("eight lanes"))
}

#[inline(always)]
fn wiener_body<P: Pixel>(
    scratch: &mut Scratch,
    taps: [[i8; 3]; 2],
    w: usize,
    h: usize,
    bit_depth: u32,
    dst: &mut [P],
    stride: usize,
) {
    let Scratch { source, rows, .. } = scratch;
    let round0 = if bit_depth == 12 { 5 } else { 3 };
    let round1 = if bit_depth == 12 { 9 } else { 11 };
    // The filters are symmetric and add up to 128.
    let [vertical, horizontal] = taps.map(|t| {
        let t = t.map(i16::from);
        [t[0], t[1], t[2], 128 - 2 * (t[0] + t[1] + t[2])]
    });
    let offset = 1i32 << (bit_depth + FILTER_BITS - round0 - 1);
    let limit = (1i32 << (bit_depth + 1 + FILTER_BITS - round0)) - 1;
    let (low, high) = (-offset as i16, (limit - offset) as i16);
    let start = I32x8::splat(1 << (round0 - 1));
    let lines = source
        .chunks_exact(STRIDE)
        .zip(rows.chunks_exact_mut(STRIDE));
    for (line, out) in lines.take(h + 2 * BORDER) {
        for x in (0..w).step_by(8) {
            let pair = |k: usize| load(line, x + k).add(load(line, x + 2 * BORDER - k));
            let [t0, t1, t2, t3] = horizontal;
            let sum = start.add_products(pair(0), t0, pair(1), t1).add_products(
                pair(2),
                t2,
                load(line, x + BORDER),
                t3,
            );
            let v = sum.shr_narrow(round0).clamp(low, high);
            v.store((&mut out[x..x + 8]).try_into().expect("eight lanes"));
        }
    }
    let max = ((1 << bit_depth) - 1) as i16;
    let start = I32x8::splat(1 << (round1 - 1));
    for (y, out) in dst.chunks_mut(stride).take(h).enumerate() {
        let line: [&[i16]; 7] = std::array::from_fn(|k| &rows[(y + k) * STRIDE..][..STRIDE]);
        for (x, out) in (0..w).step_by(8).zip(out[..w].chunks_mut(8)) {
            let v = |k: usize| load(line[k], x);
            let [t0, t1, t2, t3] = vertical;
            let sum = if bit_depth == 8 {
                let pair = |k: usize| v(k).add(v(6 - k));
                start
                    .add_products(pair(0), t0, pair(1), t1)
                    .add_products(pair(2), t2, v(3), t3)
            } else {
                // Two values together can take more than 16 bits.
                start
                    .add_products(v(0), t0, v(6), t0)
                    .add_products(v(1), t1, v(5), t1)
                    .add_products(v(2), t2, v(4), t2)
                    .add_products(v(3), t3, v(3), 0)
            };
            let v = sum.shr_narrow(round1).clamp(0, max);
            match <&mut [P; 8]>::try_from(&mut *out) {
                Ok(out) => P::store(v, out),
                Err(_) => {
                    let mut last = [P::default(); 8];
                    P::store(v, &mut last);
                    out.copy_from_slice(&last[..out.len()]);
                }
            }
        }
    }
}

with_avx2! {
    /// Self guided filter process (section 7.17.2).
    pub fn self_guided<P: Pixel> / self_guided_body / self_guided_avx2 (
        scratch: &mut Scratch,
        unit: Unit,
        w: usize,
        h: usize,
        bit_depth: u32,
        dst: &mut [P],
        stride: usize,
    )
}

#[inline(always)]
fn self_guided_body<P: Pixel>(
    scratch: &mut Scratch,
    unit: Unit,
    w: usize,
    h: usize,
    bit_depth: u32,
    dst: &mut [P],
    stride: usize,
) {
    let [r0, e0, r1, e1] = SGR_PARAMS[unit.set as usize];
    if r0 != 0 {
        box_sums::<2>(scratch, e0 as u32, w, h, bit_depth);
        box_filter::<0>(scratch, w, h);
    }
    if r1 != 0 {
        box_sums::<1>(scratch, e1 as u32, w, h, bit_depth);
        box_filter::<1>(scratch, w, h);
    }
    let [w0, w1] = unit.xqd.map(i32::from);
    // A pass that is off counts as one that changed nothing.
    let w2 = (1 << SGRPROJ_PRJ_BITS) - w0 - w1;
    let max = (1 << bit_depth) - 1;
    let (w0, w2) = (if r0 != 0 { w0 } else { 0 }, if r1 != 0 { w2 } else { 0 });
    const SHIFT: u32 = SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS;
    for (y, out) in dst.chunks_mut(stride).take(h).enumerate() {
        let source = &scratch.source[(y + BORDER) * STRIDE + BORDER..][..w];
        let first = &scratch.boxes[0][y * STRIDE..][..w];
        let second = &scratch.boxes[1][y * STRIDE..][..w];
        for (((out, &x), &f0), &f1) in out[..w].iter_mut().zip(source).zip(first).zip(second) {
            let u = (x as i32) << SGRPROJ_RST_BITS;
            // The weights add up to 128.
            let v = (u << SGRPROJ_PRJ_BITS) + w0 * (f0 as i32 - u) + w2 * (f1 as i32 - u);
            *out = P::put(((v + (1 << (SHIFT - 1))) >> SHIFT).max(0).min(max));
        }
    }
}

/// `256 * z / (z + 1)`, rounded, with its special cases (section 7.17.3).
const A2: [u16; 256] = {
    let mut table = [0; 256];
    let mut z = 1;
    while z < 255 {
        table[z] = (((z << SGRPROJ_SGR_BITS) + z / 2) / (z + 1)) as u16;
        z += 1;
    }
    table[0] = 1;
    table[255] = 256;
    table
};

/// The arrays `A` and `B` of the box filter process for radius `R`. Column
/// `x` of row `y` is at `(y + 1) * STRIDE + x + 1`. With a radius of 2 only
/// odd rows are used.
#[inline(always)]
fn box_sums<const R: usize>(scratch: &mut Scratch, eps: u32, w: usize, h: usize, bit_depth: u32) {
    let Scratch { source, a, b, .. } = scratch;
    let n = ((2 * R + 1) * (2 * R + 1)) as u32;
    let n2e = n * n * eps;
    let s = ((1 << SGRPROJ_MTABLE_BITS) + n2e / 2) / n2e;
    let one_by_n = ((1 << SGRPROJ_RECIP_BITS) + n / 2) / n;
    let up = bit_depth - 8;
    let cols = w + 2;
    let mut squares = [0u32; STRIDE];
    let mut sums = [0u32; STRIDE];
    for y in (0..h + 2).step_by(R) {
        // Sums of columns, then of rows of those.
        squares[..cols + 2 * R].fill(0);
        sums[..cols + 2 * R].fill(0);
        for k in 0..2 * R + 1 {
            let row = &source[(y + BORDER - 1 - R + k) * STRIDE + BORDER - 1 - R..][..cols + 2 * R];
            for ((square, sum), &v) in squares.iter_mut().zip(&mut sums).zip(row) {
                let v = v as u16;
                *square += v as u32 * v as u32;
                *sum += v as u32;
            }
        }
        let across = |v: &[u32; STRIDE], x: usize| -> u32 {
            if R == 1 {
                v[x] + v[x + 1] + v[x + 2]
            } else {
                v[x] + v[x + 1] + v[x + 2] + v[x + 3] + v[x + 4]
            }
        };
        let mut z = [0u32; STRIDE];
        let b = &mut b[y * STRIDE..][..cols];
        for x in 0..cols {
            let (square, sum) = (across(&squares, x), across(&sums, x));
            let square = (square + ((1 << (2 * up)) >> 1)) >> (2 * up);
            let mean = (sum + ((1 << up) >> 1)) >> up;
            let p = (square * n).saturating_sub(mean * mean);
            // At most 2^32, as the variance of samples is limited.
            z[x] = (p
                .wrapping_mul(s)
                .wrapping_add(1 << (SGRPROJ_MTABLE_BITS - 1))
                >> SGRPROJ_MTABLE_BITS)
                .min(255);
            b[x] = sum;
        }
        let a = &mut a[y * STRIDE..][..cols];
        for ((a, b), &z) in a.iter_mut().zip(b).zip(&z) {
            *a = A2[z as usize & 255];
            let v = ((1 << SGRPROJ_SGR_BITS) - *a as u32) * *b * one_by_n;
            *b = (v + (1 << (SGRPROJ_RECIP_BITS - 1))) >> SGRPROJ_RECIP_BITS;
        }
    }
}

/// The output of the box filter process for one pass.
#[inline(always)]
fn box_filter<const PASS: usize>(scratch: &mut Scratch, w: usize, h: usize) {
    let Scratch {
        source,
        a,
        b,
        boxes,
        ..
    } = scratch;
    for y in 0..h {
        let out = &mut boxes[PASS][y * STRIDE..][..w];
        let center = &source[(y + BORDER) * STRIDE + BORDER..][..w];
        let a: [&[u16]; 3] = std::array::from_fn(|k| &a[(y + k) * STRIDE..][..w + 2]);
        let b: [&[u32]; 3] = std::array::from_fn(|k| &b[(y + k) * STRIDE..][..w + 2]);
        let finish = |a: u32, b: u32, center: i16, shift: u32| {
            let v = a * center as u32 + b;
            (v + (1 << (shift - 1))) as i32 >> shift
        };
        const SHIFT: u32 = SGRPROJ_SGR_BITS - SGRPROJ_RST_BITS;
        if PASS == 1 {
            for (x, (out, &center)) in out.iter_mut().zip(center).enumerate() {
                let cross = |v: [u32; 5]| 4 * v.iter().sum::<u32>();
                let sum_a = cross(
                    [a[0][x + 1], a[1][x], a[1][x + 1], a[1][x + 2], a[2][x + 1]].map(u32::from),
                ) + 3
                    * (a[0][x] as u32 + a[0][x + 2] as u32 + a[2][x] as u32 + a[2][x + 2] as u32);
                let sum_b = cross([b[0][x + 1], b[1][x], b[1][x + 1], b[1][x + 2], b[2][x + 1]])
                    + 3 * (b[0][x] + b[0][x + 2] + b[2][x] + b[2][x + 2]);
                *out = finish(sum_a, sum_b, center, SHIFT + 5) as u16;
            }
        } else if y & 1 == 0 {
            // The rows above and below hold values, this one does not.
            for (x, (out, &center)) in out.iter_mut().zip(center).enumerate() {
                let sum_a = 6 * (a[0][x + 1] as u32 + a[2][x + 1] as u32)
                    + 5 * (a[0][x] as u32
                        + a[0][x + 2] as u32
                        + a[2][x] as u32
                        + a[2][x + 2] as u32);
                let sum_b = 6 * (b[0][x + 1] + b[2][x + 1])
                    + 5 * (b[0][x] + b[0][x + 2] + b[2][x] + b[2][x + 2]);
                *out = finish(sum_a, sum_b, center, SHIFT + 5) as u16;
            }
        } else {
            for (x, (out, &center)) in out.iter_mut().zip(center).enumerate() {
                let sum_a = 6 * a[1][x + 1] as u32 + 5 * (a[1][x] as u32 + a[1][x + 2] as u32);
                let sum_b = 6 * b[1][x + 1] + 5 * (b[1][x] + b[1][x + 2]);
                *out = finish(sum_a, sum_b, center, SHIFT + 4) as u16;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        *seed >> 8
    }

    fn round2(v: i64, n: u32) -> i64 {
        (v + ((1 << n) >> 1)) >> n
    }

    /// `get_source_sample()` over a frame of `cdef` and `deblocked` samples.
    struct Frame {
        cdef: Vec<u16>,
        deblocked: Vec<u16>,
        width: i64,
        height: i64,
        stripe: std::ops::Range<i64>,
    }

    impl Frame {
        fn at(&self, x: i64, y: i64) -> i64 {
            let (x, y) = (x.clamp(0, self.width - 1), y.clamp(0, self.height - 1));
            let (from, y) = if y < self.stripe.start {
                (&self.deblocked, y.max(self.stripe.start - 2))
            } else if y >= self.stripe.end {
                (&self.deblocked, y.min(self.stripe.end + 1))
            } else {
                (&self.cdef, y)
            };
            from[(y * self.width + x) as usize] as i64
        }

        /// Section 7.17.4 for one sample.
        fn wiener(&self, unit: &Unit, x: i64, y: i64, depth: u32) -> i64 {
            let (round0, round1) = if depth == 12 { (5, 9) } else { (3, 11) };
            let taps = unit.wiener.map(|t| {
                let t = t.map(i64::from);
                [
                    t[0],
                    t[1],
                    t[2],
                    128 - 2 * (t[0] + t[1] + t[2]),
                    t[2],
                    t[1],
                    t[0],
                ]
            });
            let offset = 1i64 << (depth + 7 - round0 - 1);
            let limit = (1i64 << (depth + 1 + 7 - round0)) - 1;
            let row = |r: i64| {
                let sum = (0..7)
                    .map(|t| taps[1][t as usize] * self.at(x + t - 3, y + r - 3))
                    .sum();
                round2(sum, round0).clamp(-offset, limit - offset)
            };
            round2((0..7).map(|t| taps[0][t as usize] * row(t)).sum(), round1)
        }

        /// Section 7.17.3 for one sample.
        fn boxed(&self, set: usize, pass: usize, x: i64, y: i64, depth: u32) -> i64 {
            let r = SGR_PARAMS[set][pass * 2] as i64;
            let eps = SGR_PARAMS[set][pass * 2 + 1] as i64;
            let n = (2 * r + 1) * (2 * r + 1);
            let s = ((1 << 20) + n * n * eps / 2) / (n * n * eps);
            let ab = |x: i64, y: i64| {
                let around = (-r..=r).flat_map(|dy| (-r..=r).map(move |dx| (dx, dy)));
                let (mut a, mut b) = (0, 0);
                for (dx, dy) in around {
                    let c = self.at(x + dx, y + dy);
                    (a, b) = (a + c * c, b + c);
                }
                let (rounded, d) = (round2(a, 2 * (depth - 8)), round2(b, depth - 8));
                let z = round2((rounded * n - d * d).max(0) * s, 20);
                let a2 = if z >= 255 {
                    256
                } else if z == 0 {
                    1
                } else {
                    ((z << 8) + z / 2) / (z + 1)
                };
                (a2, round2((256 - a2) * b * (((1 << 12) + n / 2) / n), 12))
            };
            let i = y - self.stripe.start.max(0);
            let shift = if pass == 0 && i & 1 == 1 { 4 } else { 5 };
            let (mut a, mut b) = (0, 0);
            for (dy, dx) in (0..9).map(|k| (k / 3 - 1, k % 3 - 1)) {
                let weight = if pass == 0 {
                    if (i + dy) & 1 == 0 {
                        continue;
                    }
                    if dx == 0 {
                        6
                    } else {
                        5
                    }
                } else if dx == 0 || dy == 0 {
                    4
                } else {
                    3
                };
                let (a2, b2) = ab(x + dx, y + dy);
                (a, b) = (a + weight * a2, b + weight * b2);
            }
            round2(a * self.at(x, y) + b, 8 + shift - 4)
        }

        fn guided(&self, unit: &Unit, x: i64, y: i64, depth: u32) -> i64 {
            let set = unit.set as usize;
            let [w0, w1] = unit.xqd.map(i64::from);
            let u = self.at(x, y) << 4;
            let pass = |pass: usize| {
                if SGR_PARAMS[set][pass * 2] == 0 {
                    u
                } else {
                    self.boxed(set, pass, x, y, depth)
                }
            };
            round2(w1 * u + w0 * pass(0) + (128 - w0 - w1) * pass(1), 11)
        }
    }

    #[test]
    fn stripes_match_the_definition() {
        let mut seed = 21;
        let mut scratch = Scratch::default();
        for case in 0..150 {
            let depth = [8, 10, 12][case % 3];
            let max = (1i32 << depth) - 1;
            // At the top, in the middle, and at the bottom with one line or
            // none after it.
            let (width, height) = (
                [70i64, 41, 97][case / 3 % 3],
                [40i64, 21, 26, 25][case / 9 % 4],
            );
            let stripe = if case % 2 == 0 { 9..25 } else { 0..12 };
            let noise = [3, 40, 2 * max][case / 5 % 3];
            let mut frame = || -> Vec<u16> {
                let base = random(&mut seed) as i32 % (max + 1);
                (0..width * height)
                    .map(|_| {
                        (base + random(&mut seed) as i32 % (2 * noise) - noise).clamp(0, max) as u16
                    })
                    .collect()
            };
            let (cdef, deblocked) = (frame(), frame());
            let frame = Frame {
                cdef,
                deblocked,
                width,
                height,
                stripe: stripe.clone(),
            };
            let mut value =
                |low: i32, high: i32| (low + random(&mut seed) as i32 % (high - low + 1)) as i8;
            let units: Vec<Unit> = (0..width as usize / 32)
                .map(|i| Unit {
                    kind: ((case + i) % 3) as u8,
                    set: value(0, 15) as u8,
                    wiener: std::array::from_fn(|_| {
                        std::array::from_fn(|j| value(WIENER_TAPS_MIN[j], WIENER_TAPS_MAX[j]))
                    }),
                    xqd: std::array::from_fn(|i| value(SGRPROJ_XQD_MIN[i], SGRPROJ_XQD_MAX[i])),
                })
                .collect();
            let line = |y: i64| &frame.deblocked[(y * width) as usize..][..width as usize];
            let above: Vec<&[u16]> = (stripe.start - 2..stripe.start)
                .filter(|&y| y >= 0)
                .map(line)
                .collect();
            let end = stripe.end.min(height);
            let below: Vec<&[u16]> = (end..(end + 2).min(height)).map(line).collect();
            let mut got = frame.cdef.clone();
            let start = (stripe.start * width) as usize;
            let h = (end - stripe.start) as usize;
            let lines = Lines {
                above: &above,
                below: &below,
            };
            super::stripe(
                &mut got[start..],
                width as usize,
                width as usize,
                h,
                lines,
                &units,
                32,
                depth,
                &mut scratch,
            );
            for (i, &got) in got.iter().enumerate() {
                let (x, y) = (i as i64 % width, i as i64 / width);
                let unit = &units[(x as usize / 32).min(units.len() - 1)];
                let want = match unit.kind {
                    _ if !(stripe.start..end).contains(&y) => frame.cdef[i] as i64,
                    RESTORE_WIENER => frame.wiener(unit, x, y, depth).clamp(0, max as i64),
                    RESTORE_SGRPROJ => frame.guided(unit, x, y, depth).clamp(0, max as i64),
                    _ => frame.cdef[i] as i64,
                };
                assert_eq!(
                    got as i64, want,
                    "case {case}, unit kind {} at {x},{y}",
                    unit.kind
                );
            }
        }
    }
}
