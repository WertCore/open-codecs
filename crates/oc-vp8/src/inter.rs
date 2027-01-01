//! Sub-pel interpolation from a reference picture (RFC 6386 section 18.3).
//!
//! The taps depend on the fraction of the vector only, so a block of any size
//! gets the samples that its 4x4 subblocks would. Where the vector has no
//! fraction in a direction, that pass would change nothing and is left out.

use crate::simd::Simd;

/// Absolute values of the six-tap filters by 1/8 fraction (section 18.3
/// `filters`), applied at offsets -2..=+3. The second and the fifth are
/// subtracted.
const SIX_TAPS: [[u8; 6]; 8] = [
    [0, 0, 128, 0, 0, 0],
    [0, 6, 123, 12, 1, 0],
    [2, 11, 108, 36, 8, 1],
    [0, 9, 93, 50, 6, 0],
    [3, 16, 77, 77, 16, 3],
    [0, 6, 50, 93, 9, 0],
    [1, 8, 36, 108, 11, 2],
    [0, 1, 12, 123, 6, 0],
];

/// Rows and columns that a filter reads before and after a block.
const BEFORE: usize = 2;
const AFTER: usize = 3;
/// The most samples a block needs in one direction.
const REACH: usize = BEFORE + 16 + AFTER;

/// The lines of a reference plane that can be read.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub samples: &'a [u8],
    pub width: usize,
    /// Of the plane, even if fewer lines can be read yet.
    pub height: usize,
}

/// Which samples of the reference a block is predicted from.
#[derive(Clone, Copy, Debug)]
pub struct Block {
    /// Its place in the reference without the fraction, which may be anywhere.
    pub x: i32,
    pub y: i32,
    /// In eighths of a sample.
    pub fraction: (u8, u8),
    /// 16x16, 8x8 or 4x4.
    pub size: usize,
}

impl Block {
    /// Samples that are loaded to the left and right of the block, and lines
    /// above and below it. Filters load 8 samples of a row at least.
    #[inline(always)]
    fn margins(&self) -> [(usize, usize); 2] {
        let (fx, fy) = self.fraction;
        let around = |f| if f == 0 { (0, 0) } else { (BEFORE, AFTER) };
        let (left, mut right) = around(fx);
        if self.size == 4 && (fx, fy) != (0, 0) {
            right += 4;
        }
        [(left, right), around(fy)]
    }

    /// Lines from the top of a plane of `height` lines that have to be there.
    pub fn lines(&self, height: usize) -> usize {
        let (_, below) = self.margins()[1];
        (self.y as i64 + (self.size + below) as i64).clamp(1, height as i64) as usize
    }
}

/// Predicts a block and writes it to `at` in `dst`. Samples around the picture
/// are those of its edge.
#[inline(always)]
pub fn predict<S: Simd>(
    src: Source,
    block: Block,
    six_taps: bool,
    dst: &mut [u8],
    at: usize,
    stride: usize,
) {
    let [(left, right), (above, below)] = block.margins();
    let inside = |at: i32, before: usize, after: usize, limit: usize| {
        at >= before as i32 && at as usize + block.size + after <= limit
    };
    if inside(block.x, left, right, src.width) && inside(block.y, above, below, src.height) {
        let from = block.y as usize * src.width + block.x as usize;
        filter::<S>(src.samples, from, src.width, block, six_taps, dst, at, stride);
    } else {
        let mut copy = [0; REACH * REACH];
        copy_with_edges(src, block, &mut copy);
        let from = BEFORE * REACH + BEFORE;
        filter::<S>(&copy, from, REACH, block, six_taps, dst, at, stride);
    }
}

/// Copies a block and what the filters read around it.
#[cold]
#[inline(never)]
fn copy_with_edges(src: Source, block: Block, out: &mut [u8; REACH * REACH]) {
    let last = (src.width - 1) as i64;
    let first = block.x as i64 - BEFORE as i64;
    let lines = BEFORE + block.size + AFTER;
    for (row, out) in out.chunks_exact_mut(REACH).take(lines).enumerate() {
        let y = block.y as i64 - BEFORE as i64 + row as i64;
        let y = y.clamp(0, block.lines(src.height) as i64 - 1) as usize;
        let line = &src.samples[y * src.width..][..src.width];
        // Columns before the picture, and those before its end.
        let before = (-first).clamp(0, REACH as i64) as usize;
        let until = (last + 1 - first).clamp(before as i64, REACH as i64) as usize;
        out[..before].fill(line[0]);
        if before < until {
            let from = (first + before as i64) as usize;
            out[before..until].copy_from_slice(&line[from..from + until - before]);
        }
        out[until..].fill(line[last as usize]);
    }
}

/// How a pass combines the samples at -2..=+3 from each place.
#[derive(Clone, Copy)]
enum Taps {
    Six([u8; 6]),
    /// At -1..=+2, where the outer two are zero.
    Four([u8; 4]),
    /// At 0 and +1.
    Two(u8),
}

impl Taps {
    #[inline(always)]
    fn new(fraction: u8, six_taps: bool) -> Taps {
        let t = SIX_TAPS[fraction as usize & 7];
        match (six_taps, fraction % 2) {
            (false, _) => Taps::Two(16 * fraction),
            (true, 0) => Taps::Six(t),
            (true, _) => Taps::Four([t[1], t[2], t[3], t[4]]),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn filter<S: Simd>(
    src: &[u8],
    from: usize,
    src_stride: usize,
    block: Block,
    six_taps: bool,
    dst: &mut [u8],
    at: usize,
    stride: usize,
) {
    let size = block.size;
    let (fx, fy) = block.fraction;
    let [(left, right), (above, below)] = block.margins();
    assert!(from >= above * src_stride + left);
    assert!(from + (size + below - 1) * src_stride + size + right <= src.len());
    assert!(at + (size - 1) * stride + size <= dst.len());
    // SAFETY: the margins are what the passes below load around the block, and
    // they lie in the source as the block does in the destination.
    unsafe {
        let src = src.as_ptr().add(from);
        let dst = dst.as_mut_ptr().add(at);
        if fx == 0 && fy == 0 {
            return copy::<S>(src, src_stride, dst, stride, size);
        }
        if fy == 0 {
            let taps = Taps::new(fx, six_taps);
            return pass::<S>(src, src_stride, 1, taps, dst, stride, size, size);
        }
        let taps = Taps::new(fy, six_taps);
        if fx == 0 {
            return pass::<S>(src, src_stride, src_stride, taps, dst, stride, size, size);
        }
        // First the rows, then the columns of what that gives.
        let mut rows = std::mem::MaybeUninit::<[u8; 16 * REACH]>::uninit();
        let rows = rows.as_mut_ptr().cast::<u8>();
        let (first, count) = match taps {
            Taps::Six(_) => (2, size + 5),
            Taps::Four(_) => (1, size + 3),
            Taps::Two(_) => (0, size + 1),
        };
        let across = Taps::new(fx, six_taps);
        pass::<S>(src.sub(first * src_stride), src_stride, 1, across, rows, 16, size, count);
        let rows = rows.add(16 * first);
        pass::<S>(rows, 16, 16, taps, dst, stride, size, size);
    }
}

#[inline(always)]
unsafe fn copy<S: Simd>(
    src: *const u8,
    src_stride: usize,
    dst: *mut u8,
    stride: usize,
    size: usize,
) {
    for y in 0..size {
        let (from, to) = (src.add(y * src_stride), dst.add(y * stride));
        match size {
            16 => S::store16(to, S::load16(from)),
            8 => S::store8(to, S::load8(from)),
            _ => S::store4(to, S::load4(from)),
        }
    }
}

/// Filters `count` rows of `size` samples, combining samples `step` apart.
///
/// # Safety
/// In each row `size` samples, or 8 if it is 4, can be read at every offset
/// that has a tap, and `size` can be written.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn pass<S: Simd>(
    src: *const u8,
    src_stride: usize,
    step: usize,
    taps: Taps,
    dst: *mut u8,
    stride: usize,
    size: usize,
    count: usize,
) {
    let step = step as isize;
    let load = |p: *const u8| if size == 16 { S::load16(p) } else { S::load8(p) };
    // Not closures, which would not be compiled for AVX2.
    macro_rules! rows {
        ($offsets:expr, |$r:ident| $whole:expr, $low:expr) => {
            for y in 0..count {
                let from = src.add(y * src_stride);
                let to = dst.add(y * stride);
                let $r = $offsets.map(|k: isize| load(from.offset(k * step)));
                match size {
                    16 => S::store16(to, $whole),
                    8 => S::store8(to, $low),
                    _ => S::store4(to, $low),
                }
            }
        };
    }
    match taps {
        Taps::Six(t) => {
            rows!([-2, -1, 0, 1, 2, 3], |r| S::six_taps(r, &t), S::six_taps_lo(r, &t))
        }
        Taps::Four(t) => rows!([-1, 0, 1, 2], |r| S::four_taps(r, &t), S::four_taps_lo(r, &t)),
        Taps::Two(t) => rows!([0, 1], |r| S::blend(r, t), S::blend(r, t)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{Arrays, Native};

    /// Section 18.3 for one sample at a time: the rows first, with every
    /// coordinate moved into the picture, then the columns.
    fn reference(src: Source, b: Block, six_taps: bool) -> Vec<u8> {
        let taps = |f: u8| {
            let mut t = [0i32; 6];
            if six_taps {
                let signs = [1, -1, 1, 1, -1, 1];
                (0..6).for_each(|i| t[i] = SIX_TAPS[f as usize][i] as i32 * signs[i]);
            } else {
                t[2] = 128 - 16 * f as i32;
                t[3] = 16 * f as i32;
            }
            t
        };
        let at = |x: i64, y: i64| {
            let x = x.clamp(0, src.width as i64 - 1) as usize;
            let y = y.clamp(0, src.height as i64 - 1) as usize;
            src.samples[y * src.width + x] as i32
        };
        let filter = |t: [i32; 6], v: [i32; 6]| {
            let sum: i32 = t.iter().zip(v).map(|(t, v)| t * v).sum();
            ((sum + 64) >> 7).clamp(0, 255)
        };
        let across = |x: i64, y: i64| {
            filter(taps(b.fraction.0), [-2, -1, 0, 1, 2, 3].map(|k| at(x + k, y)))
        };
        let mut out = Vec::new();
        for y in 0..b.size as i64 {
            for x in 0..b.size as i64 {
                let (x, y) = (b.x as i64 + x, b.y as i64 + y);
                let column = [-2, -1, 0, 1, 2, 3].map(|k| across(x, y + k));
                out.push(filter(taps(b.fraction.1), column) as u8);
            }
        }
        out
    }

    fn check(src: Source, block: Block, six_taps: bool) {
        let expected = reference(src, block, six_taps);
        let stride = block.size + 3;
        let mut out = vec![9u8; stride * block.size + 1];
        for arrays in [false, true] {
            if arrays {
                predict::<Arrays>(src, block, six_taps, &mut out, 1, stride);
            } else {
                predict::<Native>(src, block, six_taps, &mut out, 1, stride);
            }
            for y in 0..block.size {
                let row = &out[1 + y * stride..][..stride];
                assert_eq!(row[..block.size], expected[y * block.size..][..block.size], "{block:?}");
                assert!(row[block.size..].iter().all(|&v| v == 9), "{block:?}");
            }
        }
    }

    #[test]
    fn blocks_match_the_formula_for_every_fraction_and_place() {
        let mut x = 11u32;
        let mut random = move |n: i32| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 12) as i32 % n
        };
        let (width, height) = (48, 32);
        // Noise, and only black and white, which saturates.
        let noise: Vec<u8> = (0..width * height).map(|_| random(256) as u8).collect();
        let hard: Vec<u8> = noise.iter().map(|&v| if v < 128 { 0 } else { 255 }).collect();
        for samples in [&noise, &hard] {
            let src = Source { samples, width, height };
            for fraction in 0..64 {
                for size in [4, 8, 16] {
                    let fraction = (fraction % 8, fraction / 8);
                    for six_taps in [false, true] {
                        for _ in 0..12 {
                            let (x, y) = (random(90) - 30, random(74) - 30);
                            check(src, Block { x, y, fraction, size }, six_taps);
                        }
                    }
                }
            }
            for (x, y) in [(i32::MIN / 16, 0), (0, i32::MAX / 16), (100_000, -100_000)] {
                check(src, Block { x, y, fraction: (3, 6), size: 16 }, true);
            }
        }
    }
}
