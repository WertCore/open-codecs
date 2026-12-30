//! Constrained directional enhancement filter (section 7.15) for one block.
//!
//! A block is filtered from a copy with its surroundings into the plane, so
//! that filtering in place never reads a filtered sample. For samples that are
//! not available, the filtered sample takes their place: it has no difference
//! to itself, and is in the range already.

use crate::simd::{part, with_avx2, I16x8, Lane, Pixel, Shift, U8x16};
use crate::view::ViewMut;

/// Rows and columns around a block that the filter reads.
pub const BORDER: usize = 2;
/// Row length of the copy: a 64x64 block with its surroundings, and what
/// loading whole vectors may read beyond.
pub const STRIDE: usize = 64 + 2 * BORDER + 12;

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

/// What `constrain()` needs of a strength, in registers.
#[derive(Clone, Copy)]
struct Limit(U8x16, Shift);

impl Limit {
    #[inline(always)]
    fn new(strength: i32, damping: i32) -> Limit {
        Limit(
            U8x16::splat(strength as u8),
            Shift::right(adjusted(damping, strength)),
        )
    }
}

/// The damping of a strength, as the shift that `constrain()` uses.
fn adjusted(damping: i32, strength: i32) -> u32 {
    (damping - strength.max(1).ilog2() as i32).max(0) as u32
}

with_avx2! {
    /// Filters a `w` by `h` block, each 4 or 8, that starts at `at` in the
    /// copy. If any samples around it are missing, `missing` tells where: all
    /// ones for those, and else 0, around a block at [`ORIGIN`].
    pub fn filter<P: Pixel> / filter_body / filter_avx2 (
        copy: &Copy<P>,
        missing: Option<&Copy<P>>,
        at: usize,
        w: usize,
        h: usize,
        strength: Strength,
        dst: &mut [P],
        stride: usize,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn filter_body<P: Pixel>(
    copy: &Copy<P>,
    missing: Option<&Copy<P>>,
    at: usize,
    w: usize,
    h: usize,
    strength: Strength,
    dst: &mut [P],
    stride: usize,
) {
    let from = Around::new(copy, at, w, h);
    let missing = missing.map(|missing| Around::new(missing, ORIGIN, w, h));
    let dst = ViewMut::new(dst, stride, w, h);
    macro_rules! taps {
        ($w:literal, $primary:literal, $secondary:literal) => {
            match missing {
                None if P::BYTES => {
                    taps::<P, $w, $primary, $secondary, false>(from, from, h, strength, dst)
                }
                Some(missing) if P::BYTES => {
                    taps::<P, $w, $primary, $secondary, true>(from, missing, h, strength, dst)
                }
                None => {
                    wide_taps::<P, $w, $primary, $secondary, false>(from, from, h, strength, dst)
                }
                Some(missing) => {
                    wide_taps::<P, $w, $primary, $secondary, true>(from, missing, h, strength, dst)
                }
            }
        };
    }
    match (w == 8, strength.primary != 0, strength.secondary != 0) {
        (true, true, true) => taps!(8, true, true),
        (true, true, false) => taps!(8, true, false),
        (true, false, true) => taps!(8, false, true),
        (false, true, true) => taps!(4, true, true),
        (false, true, false) => taps!(4, true, false),
        (false, false, true) => taps!(4, false, true),
        (_, false, false) => {}
    }
}

/// The mask of missing samples around a `w` by `h` block at the edges of the
/// picture that are set: the upper, lower, left and right one.
pub fn missing_around<P: Pixel>(edges: [bool; 4], w: usize, h: usize) -> Copy<P> {
    let [up, down, left, right] = edges;
    let missing = P::put(-1);
    let mut mask = [P::default(); LENGTH];
    for (y, row) in mask.chunks_exact_mut(STRIDE).enumerate() {
        if up && y < BORDER || down && y >= BORDER + h {
            row.fill(missing);
        }
        if left {
            row[..BORDER].fill(missing);
        }
        if right {
            row[BORDER + w..2 * BORDER + w].fill(missing);
        }
    }
    mask
}

/// A block in a copy, with `BORDER` samples on each side of it.
#[derive(Clone, Copy)]
struct Around<'a, P> {
    copy: &'a Copy<P>,
    at: usize,
    w: usize,
    h: usize,
}

impl<'a, P: Pixel> Around<'a, P> {
    #[inline(always)]
    fn new(copy: &'a Copy<P>, at: usize, w: usize, h: usize) -> Self {
        assert!(at >= BORDER * STRIDE + BORDER);
        assert!((w == 4 || w == 8) && at + (h - 1 + BORDER) * STRIDE + w + BORDER <= LENGTH);
        Around { copy, at, w, h }
    }

    /// Samples from row `y` on, moved by one of [`OFFSETS`].
    ///
    /// # Safety
    /// The row has to be in the block, and `N` no more than its width.
    #[inline(always)]
    unsafe fn row<T, const N: usize>(&self, y: usize, offset: isize) -> &'a [T; N] {
        debug_assert!(N <= self.w && y < self.h);
        debug_assert!(std::mem::size_of::<T>() == std::mem::size_of::<P>());
        let from = (self.at + y * STRIDE) as isize + offset;
        // SAFETY: offsets reach no further than the border, which is in the
        // copy as `new` checked. `T` is `P`, or the type that it is.
        unsafe { &*self.copy.as_ptr().offset(from).cast() }
    }

    /// Two rows of eight bytes or four rows of four.
    ///
    /// # Safety
    /// As for `row`, for all of them, and samples have to be bytes.
    #[inline(always)]
    unsafe fn bytes<const W: usize>(&self, y: usize, offset: isize) -> U8x16 {
        // SAFETY: passed on to the caller.
        unsafe {
            if W == 8 {
                U8x16::halves(self.row(y, offset), self.row(y + 1, offset))
            } else {
                U8x16::quarters([
                    self.row(y, offset),
                    self.row(y + 1, offset),
                    self.row(y + 2, offset),
                    self.row(y + 3, offset),
                ])
            }
        }
    }

    /// A row of eight samples of 16 bits or two rows of four.
    ///
    /// # Safety
    /// As for `row`, for both of them, and samples have to be 16 bits wide.
    #[inline(always)]
    unsafe fn words<const W: usize>(&self, y: usize, offset: isize) -> I16x8 {
        // SAFETY: passed on to the caller.
        unsafe {
            if W == 8 {
                I16x8::load(self.row(y, offset))
            } else {
                I16x8::load_halves(self.row(y, offset), self.row(y + 1, offset))
            }
        }
    }
}

/// CDEF filter process (section 7.15.3), for sixteen bytes at a time.
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
fn taps<P: Pixel, const W: usize, const PRIMARY: bool, const SECONDARY: bool, const EDGE: bool>(
    from: Around<P>,
    missing: Around<P>,
    h: usize,
    strength: Strength,
    mut dst: ViewMut<P>,
) {
    let Strength {
        primary,
        secondary,
        damping,
        direction,
        ..
    } = strength;
    let first = Limit::new(primary, damping);
    let second = Limit::new(secondary, damping);
    let odd = primary & 1 != 0;
    let rows = 16 / W;
    assert!(from.w == W && from.h >= h && missing.h >= h && h % rows == 0);
    assert!(dst.w >= W && dst.h >= h);
    for y in (0..h).step_by(rows) {
        // SAFETY, for all loads: by the assertions.
        let x = unsafe { from.bytes::<W>(y, 0) };
        let (mut low, mut high) = (x, x);
        // The limited differences of the samples on opposite sides.
        macro_rules! pair {
            ($sum:expr, $offset:expr, $limit:expr) => {{
                let offset: isize = $offset;
                let (mut a, mut b) =
                    unsafe { (from.bytes::<W>(y, offset), from.bytes::<W>(y, -offset)) };
                if EDGE {
                    unsafe {
                        a = x.select(a, missing.bytes::<W>(y, offset));
                        b = x.select(b, missing.bytes::<W>(y, -offset));
                    }
                }
                if PRIMARY && SECONDARY {
                    low = low.min(a).min(b);
                    high = high.max(a).max(b);
                }
                let sum = a.add_constrained($sum, x, $limit.0, $limit.1);
                b.add_constrained(sum, x, $limit.0, $limit.1)
            }};
        }
        // Limited differences are at most 15 for primary taps and at most 4
        // for secondary ones, so that these sums fit signed bytes: 90 and 48.
        let zero = U8x16::splat(0);
        let (mut by_two, mut thirds, mut single) = (zero, zero, zero);
        if PRIMARY {
            let near = pair!(zero, OFFSETS[direction & 7][0], first);
            let far = pair!(zero, OFFSETS[direction & 7][1], first);
            // Taps of 3 and 3, or of 4 and 2.
            if odd {
                thirds = near.add(far);
            } else {
                by_two = near.add(near).add(far);
            }
        }
        if SECONDARY {
            let near = pair!(zero, OFFSETS[(direction + 2) & 7][0], second);
            let near = pair!(near, OFFSETS[(direction + 6) & 7][0], second);
            let far = pair!(zero, OFFSETS[(direction + 2) & 7][1], second);
            let far = pair!(far, OFFSETS[(direction + 6) & 7][1], second);
            single = near.add(near).add(far);
        }
        // Sixteenths, rounded with halves away from zero.
        let change = if !PRIMARY {
            single.add(single.shr_signed::<7>()).round_shr_signed::<4>()
        } else if !SECONDARY && !odd {
            by_two.add(by_two.shr_signed::<7>()).round_shr_signed::<3>()
        } else {
            let sums = if odd {
                thirds.times_signed(3)
            } else {
                by_two.times_signed(2)
            };
            let sums = single.add_signed_to(sums);
            U8x16::narrow_signed_round_shr4([
                sums[0].add(sums[0].shr(15)),
                sums[1].add(sums[1].shr(15)),
            ])
        };
        let mut v = x.move_by(change);
        // The taps of one kind add up to 12 of 16, so that they alone never
        // leave the range of the samples they read.
        if PRIMARY && SECONDARY {
            v = v.max(low).min(high);
        }
        // SAFETY: by the assertions.
        unsafe {
            if W == 8 {
                P::from_bytes(v.low(), dst.at(y, 0));
                P::from_bytes(v.high(), dst.at(y + 1, 0));
            } else {
                let [a, b, c, d] = v.to_quarters();
                P::from_bytes(a, dst.at(y, 0));
                P::from_bytes(b, dst.at(y + 1, 0));
                P::from_bytes(c, dst.at(y + 2, 0));
                P::from_bytes(d, dst.at(y + 3, 0));
            }
        }
    }
}

/// [`taps`] for eight samples of 16 bits at a time.
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
fn wide_taps<
    P: Pixel,
    const W: usize,
    const PRIMARY: bool,
    const SECONDARY: bool,
    const EDGE: bool,
>(
    from: Around<P>,
    missing: Around<P>,
    h: usize,
    strength: Strength,
    mut dst: ViewMut<P>,
) {
    let Strength {
        primary,
        secondary,
        damping,
        direction,
        depth_shift,
    } = strength;
    let limits = [primary, secondary].map(|strength| I16x8::splat(strength as i16));
    let shifts = [adjusted(damping, primary), adjusted(damping, secondary)];
    let odd = primary >> depth_shift & 1 != 0;
    let primary_taps = if odd { [3, 3] } else { [4, 2] };
    let rows = 8 / W;
    assert!(from.w == W && from.h >= h && missing.h >= h && h % rows == 0);
    assert!(dst.w >= W && dst.h >= h);
    for y in (0..h).step_by(rows) {
        // SAFETY, for all loads: by the assertions.
        let x = unsafe { from.words::<W>(y, 0) };
        let (mut low, mut high) = (x, x);
        macro_rules! pair {
            ($sum:expr, $offset:expr, $kind:literal) => {{
                let offset: isize = $offset;
                let (mut a, mut b) =
                    unsafe { (from.words::<W>(y, offset), from.words::<W>(y, -offset)) };
                if EDGE {
                    unsafe {
                        a = x.select(a, missing.words::<W>(y, offset));
                        b = x.select(b, missing.words::<W>(y, -offset));
                    }
                }
                if PRIMARY && SECONDARY {
                    low = low.min(a).min(b);
                    high = high.max(a).max(b);
                }
                let sum = a.add_constrained($sum, x, limits[$kind], shifts[$kind]);
                b.add_constrained(sum, x, limits[$kind], shifts[$kind])
            }};
        }
        let zero = I16x8::splat(0);
        let mut sum = zero;
        if PRIMARY {
            let near = pair!(zero, OFFSETS[direction & 7][0], 0);
            let far = pair!(zero, OFFSETS[direction & 7][1], 0);
            sum = sum.mul_add(near, primary_taps[0]);
            sum = sum.mul_add(far, primary_taps[1]);
        }
        if SECONDARY {
            let near = pair!(zero, OFFSETS[(direction + 2) & 7][0], 1);
            let near = pair!(near, OFFSETS[(direction + 6) & 7][0], 1);
            let sums = sum.add(near).add(near);
            let far = pair!(sums, OFFSETS[(direction + 2) & 7][1], 1);
            sum = pair!(far, OFFSETS[(direction + 6) & 7][1], 1);
        }
        // Round2 away from zero for negative sums.
        let mut v = x.add(sum.add(sum.shr(15)).round_shr(4));
        if PRIMARY && SECONDARY {
            v = v.max(low).min(high);
        }
        // SAFETY: by the assertions.
        unsafe {
            if W == 8 {
                P::store(v, dst.at(y, 0));
            } else {
                let mut out = [P::default(); 8];
                P::store(v, &mut out);
                let [a, b, c, d, e, f, g, h] = out;
                *dst.at(y, 0) = [a, b, c, d];
                *dst.at(y + 1, 0) = [e, f, g, h];
            }
        }
    }
}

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
    let from: &[T; 7 * STRIDE + 8] = copy[at..at + 7 * STRIDE + 8]
        .try_into()
        .expect("the length is constant");
    let mut rows = [I16x8::splat(0); 8];
    for (i, row) in rows.iter_mut().enumerate() {
        let samples = T::load(part(from, i * STRIDE));
        let samples = if depth_shift > 0 {
            samples.shr(depth_shift)
        } else {
            samples
        };
        *row = samples.sub(I16x8::splat(128));
    }
    let [a, b, c, d, e, f, g, h] = rows;
    // Sums of two rows, and of pairs of columns in each.
    let two = [a.add(b), c.add(d), e.add(f), g.add(h)];
    let pairs = [
        a.pair_sums(b),
        c.pair_sums(d),
        e.pair_sums(f),
        g.pair_sums(h),
    ];
    // Lines of rows and of columns have eight samples each.
    let across = pairs[0]
        .pair_sums(pairs[1])
        .pair_sums(pairs[2].pair_sums(pairs[3]));
    let down = two[0].add(two[1]).add(two[2].add(two[3]));
    let mut cost = [0i32; 8];
    cost[2] = across.weigh_squares(&EVEN);
    cost[6] = down.weigh_squares(&EVEN);
    [cost[0], cost[1], cost[7]] = slanted(rows, two, pairs);
    // The others are the same directions in the block upside down.
    let [w, x, y, z] = two;
    let upside_down = [
        h.pair_sums(g),
        f.pair_sums(e),
        d.pair_sums(c),
        b.pair_sums(a),
    ];
    [cost[4], cost[3], cost[5]] = slanted([h, g, f, e, d, c, b, a], [z, y, x, w], upside_down);
    let (mut best, mut best_cost) = (0, 0);
    for (d, &cost) in cost.iter().enumerate() {
        if cost > best_cost {
            (best, best_cost) = (d, cost);
        }
    }
    *out = (best, (best_cost - cost[(best + 4) & 7]) >> 10);
}

/// 840 over the number of samples on each line of a direction.
const EVEN: [i32; 8] = [105; 8];
const DIAGONAL: [[i32; 8]; 2] = [
    [840, 420, 280, 210, 168, 140, 120, 105],
    [120, 140, 168, 210, 280, 420, 840, 0],
];
const STEEP: [[i32; 8]; 2] = [
    [420, 210, 140, 105, 105, 105, 105, 105],
    [140, 210, 420, 0, 0, 0, 0, 0],
];

/// The costs of the directions whose lines are, for row i and column j, i + j,
/// i + j / 2 and i / 2 + j.
#[inline(always)]
fn slanted(rows: [I16x8; 8], two: [I16x8; 4], pairs: [I16x8; 4]) -> [i32; 3] {
    let zero = I16x8::splat(0);
    let add = |sums: &mut [I16x8; 2], v: I16x8, by: u32| {
        let [lo, hi] = v.moved_up(by);
        *sums = [sums[0].add(lo), sums[1].add(hi)];
    };
    let mut diagonal = [rows[0], zero];
    add(&mut diagonal, rows[1], 1);
    add(&mut diagonal, rows[2], 2);
    add(&mut diagonal, rows[3], 3);
    add(&mut diagonal, rows[4], 4);
    add(&mut diagonal, rows[5], 5);
    add(&mut diagonal, rows[6], 6);
    add(&mut diagonal, rows[7], 7);
    let mut flat = [two[0], zero];
    add(&mut flat, two[1], 1);
    add(&mut flat, two[2], 2);
    add(&mut flat, two[3], 3);
    // Each of `pairs` has a row in the lower and the next in the upper half.
    let line = |v: I16x8| v.low_half().add(v.moved_down_3());
    let mut steep = [line(pairs[0]), zero];
    add(&mut steep, line(pairs[1]), 2);
    add(&mut steep, line(pairs[2]), 4);
    add(&mut steep, line(pairs[3]), 6);
    let cost = |sums: [I16x8; 2], weights: &[[i32; 8]; 2]| {
        sums[0].weigh_squares(&weights[0]) + sums[1].weigh_squares(&weights[1])
    };
    [
        cost(diagonal, &DIAGONAL),
        cost(steep, &STEEP),
        cost(flat, &STEEP),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Marks samples that are not available.
    const MISSING: i16 = i16::MAX;

    /// `Div_Table`, by the number of samples on a line.
    const DIV_TABLE: [i32; 9] = [0, 840, 420, 280, 210, 168, 140, 120, 105];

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
            // The mask goes with a block at the origin.
            let mut missing = [0u16; LENGTH];
            for (i, to) in missing.iter_mut().enumerate() {
                let v = copy.get(at - ORIGIN + i);
                *to = if v == Some(&MISSING) { u16::MAX } else { 0 };
            }
            let any = missing.contains(&u16::MAX);
            let words = copy.map(|v| v as u16);
            let mask = any.then_some(&missing);
            filter(&words, mask, at, w, h, strength, &mut out, 11);
            if depth == 8 {
                let missing = missing.map(|v| v as u8);
                let mask = any.then_some(&missing);
                let mut out8 = vec![9u8; 11 * h];
                let bytes = copy.map(|v| v as u8);
                filter(&bytes, mask, at, w, h, strength, &mut out8, 11);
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
