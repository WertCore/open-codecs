//! Fractional sample interpolation and weighted prediction (H.265 8.5.3.3).
//!
//! Intermediate samples have 14 bits (8.5.3.3.3), which with the overshoot of
//! the filters still fits `i16`. The kernels work on groups of eight columns
//! and are written once, on top of the vectors of [`crate::simd`].

use crate::error::Result;
use crate::frame::{RefPlane, Stored};
use crate::simd::{with_avx2, Factor, I16x8, I32x8, Lane, Sample};

/// Columns a kernel handles at once.
const GROUP: usize = 8;
/// Row length of the intermediate buffers: the widest prediction block.
pub const STRIDE: usize = 64;
/// Rows above and below a block that the longest filter reads.
const EXTRA: usize = 7;

/// One block of 14-bit intermediate samples, `STRIDE` apart from row to row.
pub type Block = [i16; STRIDE * STRIDE];

/// 8-tap luma filters by quarter sample fraction (Table 8-11).
const LUMA: [[i16; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
];

/// 4-tap chroma filters by eighth sample fraction (Table 8-12).
const CHROMA: [[i16; 4]; 8] = [
    [0, 64, 0, 0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

/// Buffers reused from block to block.
pub struct Scratch {
    /// Intermediate samples of the two reference lists.
    pub lists: [Box<Block>; 2],
    /// Rows between the horizontal and the vertical filter.
    rows: Box<[i16; STRIDE * (STRIDE + EXTRA)]>,
    /// Reference samples of a block that reaches past the picture.
    edge: Box<[u16; EDGE_STRIDE * (STRIDE + EXTRA)]>,
}

const EDGE_STRIDE: usize = STRIDE + EXTRA + GROUP;

impl Default for Scratch {
    fn default() -> Self {
        Scratch {
            lists: [
                Box::new([0; STRIDE * STRIDE]),
                Box::new([0; STRIDE * STRIDE]),
            ],
            rows: Box::new([0; STRIDE * (STRIDE + EXTRA)]),
            edge: Box::new([0; EDGE_STRIDE * (STRIDE + EXTRA)]),
        }
    }
}

/// Position of a block in a reference plane: whole samples and the fraction,
/// in quarters for luma and eighths for chroma.
#[derive(Clone, Copy)]
pub struct Position {
    pub x: isize,
    pub y: isize,
    pub fx: usize,
    pub fy: usize,
}

/// Copies a block that needs no interpolation and lies inside the picture to
/// `dst`, whose rows are `stride` apart. Returns false for any other block.
pub fn copy_whole(
    plane: RefPlane,
    at: Position,
    w: usize,
    h: usize,
    dst: &mut [u16],
    stride: usize,
) -> Result<bool> {
    let inside = at.x >= 0
        && at.y >= 0
        && at.x as usize + w <= plane.width
        && at.y as usize + h <= plane.height;
    if at.fx != 0 || at.fy != 0 || !inside {
        return Ok(false);
    }
    let (x, y) = (at.x as usize, at.y as usize);
    fn copy<T: Sample>(
        src: &[T],
        width: usize,
        x: usize,
        w: usize,
        dst: &mut [u16],
        stride: usize,
    ) {
        for (to, from) in dst.chunks_mut(stride).zip(src.chunks_exact(width)) {
            for (to, from) in to[..w].iter_mut().zip(&from[x..x + w]) {
                *to = from.wide();
            }
        }
    }
    match plane.rows(y, y + h)? {
        Stored::Bytes(src) => copy(src, plane.width, x, w, dst, stride),
        Stored::Words(src) => copy(src, plane.width, x, w, dst, stride),
    }
    Ok(true)
}

/// Interpolates a `w` by `h` block into list `list` of the scratch buffers.
/// Fails when the reference picture ends before the rows the block needs.
#[allow(clippy::too_many_arguments)]
pub fn interpolate(
    plane: RefPlane,
    bit_depth: u32,
    at: Position,
    w: usize,
    h: usize,
    chroma: bool,
    scratch: &mut Scratch,
    list: usize,
) -> Result<()> {
    // Rows outside the picture repeat its first or last one.
    let last = plane.height as isize - 1;
    let (before, after) = match (at.fy != 0, chroma) {
        (false, _) => (0, 0),
        (true, true) => (1, 2),
        (true, false) => (3, 4),
    };
    let top = (at.y - before).clamp(0, last) as usize;
    let bottom = (at.y + h as isize - 1 + after).clamp(0, last) as usize;
    let rows = Rows {
        data: plane.rows(top, bottom + 1)?,
        top,
        width: plane.width,
        height: plane.height,
    };
    filter(rows, bit_depth, at, w, h, chroma, scratch, list);
    Ok(())
}

/// The rows of a reference plane that a block needs.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    data: Stored<'a>,
    top: usize,
    /// Size of the whole plane.
    width: usize,
    height: usize,
}

with_avx2! {
    pub fn filter / filter_body / filter_avx2 (
        rows: Rows,
        bit_depth: u32,
        at: Position,
        w: usize,
        h: usize,
        chroma: bool,
        scratch: &mut Scratch,
        list: usize,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn filter_body(
    rows: Rows,
    bit_depth: u32,
    at: Position,
    w: usize,
    h: usize,
    chroma: bool,
    scratch: &mut Scratch,
    list: usize,
) {
    macro_rules! filter {
        ($data:expr) => {
            if chroma {
                let taps = [&CHROMA[at.fx], &CHROMA[at.fy]];
                filter_taps::<_, 4>($data, rows, bit_depth, at, w, h, taps, scratch, list);
            } else {
                let taps = [&LUMA[at.fx], &LUMA[at.fy]];
                filter_taps::<_, 8>($data, rows, bit_depth, at, w, h, taps, scratch, list);
            }
        };
    }
    match rows.data {
        Stored::Bytes(data) => filter!(data),
        Stored::Words(data) => filter!(data),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn filter_taps<T: Sample, const N: usize>(
    data: &[T],
    plane: Rows,
    bit_depth: u32,
    at: Position,
    w: usize,
    h: usize,
    [tx, ty]: [&[i16; N]; 2],
    scratch: &mut Scratch,
    list: usize,
) {
    let Scratch { lists, rows, edge } = scratch;
    let out = &mut *lists[list];
    let (before_x, before_y) = (
        if at.fx != 0 { N / 2 - 1 } else { 0 },
        if at.fy != 0 { N / 2 - 1 } else { 0 },
    );
    let total_h = h + if at.fy != 0 { N - 1 } else { 0 };
    // Whole groups are read, so up to seven columns more than the block has.
    let cols = w.next_multiple_of(GROUP);
    let total_w = cols + if at.fx != 0 { N - 1 } else { 0 };
    let (x, y) = (at.x - before_x as isize, at.y - before_y as isize);
    let inside = x >= 0
        && y >= 0
        && x as usize + total_w <= plane.width
        && y as usize + total_h <= plane.height;
    if inside {
        let src = &data[(y as usize - plane.top) * plane.width + x as usize..];
        run(
            src,
            plane.width,
            bit_depth,
            cols,
            h,
            total_h,
            [tx, ty],
            at,
            rows,
            out,
        );
    } else {
        // Samples outside the picture repeat its border (8.5.3.3.3.1).
        for (r, row) in edge.chunks_exact_mut(EDGE_STRIDE).take(total_h).enumerate() {
            let sy = (y + r as isize).clamp(0, plane.height as isize - 1) as usize;
            let line = &data[(sy - plane.top) * plane.width..][..plane.width];
            pad_row(&mut row[..total_w], line, x);
        }
        run(
            &edge[..],
            EDGE_STRIDE,
            bit_depth,
            cols,
            h,
            total_h,
            [tx, ty],
            at,
            rows,
            out,
        );
    }
}

/// The filters for a block whose samples start at the beginning of `src`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn run<T: Sample, const N: usize>(
    src: &[T],
    stride: usize,
    bit_depth: u32,
    cols: usize,
    h: usize,
    total_h: usize,
    [tx, ty]: [&[i16; N]; 2],
    at: Position,
    rows: &mut [i16; STRIDE * (STRIDE + EXTRA)],
    out: &mut Block,
) {
    let shift1 = bit_depth - 8;
    match (at.fx != 0, at.fy != 0) {
        (false, false) => {
            let up = 14 - bit_depth;
            for (row, line) in out.chunks_exact_mut(STRIDE).zip(src.chunks(stride)).take(h) {
                for (o, s) in row[..cols]
                    .chunks_exact_mut(GROUP)
                    .zip(line[..cols].chunks_exact(GROUP))
                {
                    T::load(eight(s, 0))
                        .shl(up)
                        .store(o.try_into().expect("a whole group"));
                }
            }
        }
        (true, false) => convolve(src, stride, 1, cols, h, tx, shift1, &mut out[..]),
        (false, true) => convolve(src, stride, stride, cols, h, ty, shift1, &mut out[..]),
        (true, true) => {
            convolve(src, stride, 1, cols, total_h, tx, shift1, &mut rows[..]);
            convolve(&rows[..], STRIDE, STRIDE, cols, h, ty, 6, &mut out[..]);
        }
    }
}

/// Copies `line[x..]` into `row`, repeating the first and last sample of the
/// line for positions outside it.
fn pad_row<T: Sample>(row: &mut [u16], line: &[T], x: isize) {
    let n = row.len() as isize;
    let width = line.len() as isize;
    let left = (-x).clamp(0, n) as usize;
    let end = ((width - x).clamp(0, n) as usize).max(left);
    row[..left].fill(line[0].wide());
    if end > left {
        let from = (x + left as isize) as usize;
        for (to, from) in row[left..end].iter_mut().zip(&line[from..]) {
            *to = from.wide();
        }
    }
    row[end..].fill(line[line.len() - 1].wide());
}

/// Filters a block: `N` source values, `step` apart, make one result.
///
/// The step is 1 for the horizontal filter and the row length for the vertical
/// one. `shift` is what the sum has too many bits by.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn convolve<T: Lane, const N: usize>(
    src: &[T],
    stride: usize,
    step: usize,
    cols: usize,
    h: usize,
    taps: &[i16; N],
    shift: u32,
    out: &mut [i16],
) {
    // The filters for quarters of a luma sample have a zero at one end.
    match taps.as_slice() {
        [0, rest @ ..] if N == 8 => {
            let taps: &[i16; 7] = rest.try_into().expect("seven are left");
            sums::<T, 7, { NEGATIVE_LUMA >> 1 }>(
                &src[step..],
                stride,
                step,
                cols,
                h,
                taps,
                shift,
                out,
            );
        }
        [rest @ .., 0] if N == 8 => {
            let taps: &[i16; 7] = rest.try_into().expect("seven are left");
            sums::<T, 7, NEGATIVE_LUMA>(src, stride, step, cols, h, taps, shift, out);
        }
        _ if N == 8 => sums::<T, N, NEGATIVE_LUMA>(src, stride, step, cols, h, taps, shift, out),
        _ => sums::<T, N, NEGATIVE_CHROMA>(src, stride, step, cols, h, taps, shift, out),
    }
}

/// The taps that are never positive, a bit for each. They have the same place
/// in all filters.
const NEGATIVE_LUMA: u32 = 0b1010_0101;
const NEGATIVE_CHROMA: u32 = 0b1001;

/// The sums of [`convolve`] with the taps in `NEGATIVE` not positive and all
/// others not negative.
///
/// With a shift of zero the sums stay within 16 bits, since then the samples
/// have 8 and the taps' absolute values add up to 112; that allows twice as
/// many columns per instruction.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
#[allow(unsafe_code)]
fn sums<T: Lane, const N: usize, const NEGATIVE: u32>(
    src: &[T],
    stride: usize,
    step: usize,
    cols: usize,
    h: usize,
    taps: &[i16; N],
    shift: u32,
    out: &mut [i16],
) {
    // The last value read and written, once for the whole block.
    assert!(cols % GROUP == 0 && cols > 0 && h > 0);
    assert!((h - 1) * stride + (N - 1) * step + cols <= src.len());
    assert!((h - 1) * STRIDE + cols <= out.len());
    let factors = taps.map(Factor::new);
    let taps = taps.map(I16x8::splat);
    for y in 0..h {
        for x in (0..cols).step_by(GROUP) {
            let at = |k: usize| y * stride + x + k * step;
            let result = if shift == 0 {
                let mut sum = I16x8::splat(0);
                for k in 0..N {
                    // SAFETY: k < N, y < h and x + GROUP <= cols, so the
                    // assertions cover every index.
                    sum = unsafe {
                        if NEGATIVE >> k & 1 != 0 {
                            sum.mul_add_unchecked::<T, true>(src, at(k), factors[k])
                        } else {
                            sum.mul_add_unchecked::<T, false>(src, at(k), factors[k])
                        }
                    };
                }
                sum
            } else {
                // SAFETY: as above.
                let value = |k: usize| unsafe { I16x8::load_unchecked(src, at(k)) };
                let mut sum = I32x8::zero();
                for k in (0..N / 2 * 2).step_by(2) {
                    sum = sum.add_products(value(k), taps[k], value(k + 1), taps[k + 1]);
                }
                if N % 2 != 0 {
                    sum = sum.add_product(value(N - 1), taps[N - 1]);
                }
                sum.shr_narrow(shift)
            };
            // SAFETY: as above.
            unsafe { result.store_unchecked(out, y * STRIDE + x) };
        }
    }
}

/// Eight values from `at` on, as an array.
#[inline(always)]
fn eight<T>(row: &[T], at: usize) -> &[T; GROUP] {
    row[at..at + GROUP]
        .try_into()
        .expect("the length is constant")
}

/// Weight and offset of one reference picture for one component.
pub type Weight = (i32, i32);

/// How the intermediate samples become prediction samples (8.5.3.3.4).
#[derive(Clone, Copy)]
pub enum Combine {
    /// Default weighting of one list or both.
    Default,
    /// Explicit weights, with the weight denominator of the component.
    Explicit {
        weights: [Weight; 2],
        log2_denom: u32,
    },
}

with_avx2! {
    /// Writes the prediction of a `w` by `h` block to `dst`, whose rows are
    /// `stride` apart. `used` names the lists that take part.
    pub fn combine / combine_body / combine_avx2 (
        scratch: &Scratch,
        used: [bool; 2],
        combine: Combine,
        bit_depth: u32,
        w: usize,
        h: usize,
        dst: &mut [u16],
        stride: usize,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn combine_body(
    scratch: &Scratch,
    used: [bool; 2],
    combine: Combine,
    bit_depth: u32,
    w: usize,
    h: usize,
    dst: &mut [u16],
    stride: usize,
) {
    let max = (1i32 << bit_depth) - 1;
    let shift1 = 14 - bit_depth;
    let [l0, l1] = &scratch.lists;
    let single = if used[0] { l0 } else { l1 };
    match (used, combine) {
        ([true, true], Combine::Default) => {
            // Sums that saturate are beyond `max` after the shift as well.
            each_group(dst, stride, w, h, |at| {
                let (a, b) = (
                    I16x8::load(eight(&l0[..], at)),
                    I16x8::load(eight(&l1[..], at)),
                );
                a.saturating_add(b)
                    .round_shr(shift1 + 1)
                    .clamp(0, max as i16)
            });
        }
        (_, Combine::Default) => {
            each_group(dst, stride, w, h, |at| {
                I16x8::load(eight(&single[..], at))
                    .round_shr(shift1)
                    .clamp(0, max as i16)
            });
        }
        (
            [true, true],
            Combine::Explicit {
                weights: [(w0, o0), (w1, o1)],
                log2_denom,
            },
        ) => {
            let log2wd = log2_denom + shift1;
            let round = (o0 + o1 + 1) << log2wd;
            each_row2(dst, stride, l0, l1, w, h, |a, b| {
                ((a as i32 * w0 + b as i32 * w1 + round) >> (log2wd + 1)).clamp(0, max) as u16
            });
        }
        (
            _,
            Combine::Explicit {
                weights,
                log2_denom,
            },
        ) => {
            let (weight, offset) = weights[!used[0] as usize];
            // At least 2, because shift1 is.
            let log2wd = log2_denom + shift1;
            let round = 1i32 << (log2wd - 1);
            each_row(dst, stride, single, w, h, |a| {
                (((a as i32 * weight + round) >> log2wd) + offset).clamp(0, max) as u16
            });
        }
    }
}

/// Writes `f(at)` to every group of columns, where `at` is the position of the
/// group in a [`Block`].
#[inline(always)]
#[allow(unsafe_code)]
fn each_group(dst: &mut [u16], stride: usize, w: usize, h: usize, f: impl Fn(usize) -> I16x8) {
    assert!(h > 0 && h <= STRIDE && w <= STRIDE && (h - 1) * stride + w <= dst.len());
    let whole = w / GROUP * GROUP;
    for y in 0..h {
        for x in (0..whole).step_by(GROUP) {
            // SAFETY: y < h and x + GROUP <= w, which the assertion covers.
            unsafe { f(y * STRIDE + x).store_samples_unchecked(dst, y * stride + x) };
        }
        if whole < w {
            let mut last = [0; GROUP];
            f(y * STRIDE + whole).store_samples(&mut last);
            for (d, v) in dst[y * stride + whole..][..w - whole].iter_mut().zip(last) {
                *d = v;
            }
        }
    }
}

#[inline(always)]
fn each_row(dst: &mut [u16], stride: usize, a: &Block, w: usize, h: usize, f: impl Fn(i16) -> u16) {
    for (row, a) in dst.chunks_mut(stride).zip(a.chunks_exact(STRIDE)).take(h) {
        for (d, &a) in row[..w].iter_mut().zip(&a[..w]) {
            *d = f(a);
        }
    }
}

#[inline(always)]
fn each_row2(
    dst: &mut [u16],
    stride: usize,
    a: &Block,
    b: &Block,
    w: usize,
    h: usize,
    f: impl Fn(i16, i16) -> u16,
) {
    let rows = a.chunks_exact(STRIDE).zip(b.chunks_exact(STRIDE));
    for (row, (a, b)) in dst.chunks_mut(stride).zip(rows).take(h) {
        for ((d, &a), &b) in row[..w].iter_mut().zip(&a[..w]).zip(&b[..w]) {
            *d = f(a, b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::picture::Plane;

    /// 8.5.3.3.3 one sample at a time, in 32 bits and with clamped positions.
    fn reference(plane: &Plane, bd: u32, at: Position, x: usize, y: usize, chroma: bool) -> i32 {
        let taps = |f: usize| -> Vec<i32> {
            if chroma {
                CHROMA[f].iter().map(|&t| t as i32).collect()
            } else {
                LUMA[f].iter().map(|&t| t as i32).collect()
            }
        };
        let (tx, ty) = (taps(at.fx), taps(at.fy));
        let n = tx.len() as isize;
        let (x, y) = (at.x + x as isize, at.y + y as isize);
        let sample = |i: isize, j: isize| plane.get_clamped(x + i, y + j) as i32;
        let across = |j: isize| -> i32 {
            (0..n)
                .map(|k| tx[k as usize] * sample(k - n / 2 + 1, j))
                .sum::<i32>()
                >> (bd - 8)
        };
        match (at.fx, at.fy) {
            (0, 0) => sample(0, 0) << (14 - bd),
            (_, 0) => across(0),
            (0, _) => {
                (0..n)
                    .map(|k| ty[k as usize] * sample(0, k - n / 2 + 1))
                    .sum::<i32>()
                    >> (bd - 8)
            }
            _ => {
                (0..n)
                    .map(|k| ty[k as usize] * across(k - n / 2 + 1))
                    .sum::<i32>()
                    >> 6
            }
        }
    }

    #[test]
    fn interpolation_matches_the_definition() {
        let mut seed = 7u32;
        for bd in [8u32, 10, 12] {
            let mut plane = Plane::new(40, 24);
            for v in plane.data.iter_mut() {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                // Mostly extreme values, which stress the 16-bit range.
                *v = match seed >> 29 {
                    0..=2 => 0,
                    3..=5 => (1 << bd) - 1,
                    _ => (seed >> 8) as u16 & ((1 << bd) - 1),
                };
            }
            let mut scratch = Scratch::default();
            for chroma in [false, true] {
                let fractions = if chroma { 8 } else { 4 };
                for (x, y) in [
                    (8, 8),
                    (-3, -2),
                    (-90, 5),
                    (33, 19),
                    (70, 90),
                    (0, 0),
                    (24, 8),
                ] {
                    for f in 0..fractions * fractions {
                        let at = Position {
                            x,
                            y,
                            fx: f % fractions,
                            fy: f / fractions,
                        };
                        for (w, h) in [(2, 4), (4, 8), (12, 16), (8, 8)] {
                            let bytes: Vec<u8> = plane.data.iter().map(|&v| v as u8).collect();
                            let mut stored = vec![Stored::Words(&plane.data)];
                            if bd == 8 {
                                stored.push(Stored::Bytes(&bytes));
                            }
                            for data in stored {
                                let rows = Rows {
                                    data,
                                    top: 0,
                                    width: 40,
                                    height: 24,
                                };
                                filter(rows, bd, at, w, h, chroma, &mut scratch, 1);
                                for r in 0..h {
                                    for c in 0..w {
                                        assert_eq!(
                                        scratch.lists[1][r * STRIDE + c] as i32,
                                        reference(&plane, bd, at, c, r, chroma),
                                        "bd {bd} chroma {chroma} ({x},{y}) f {f} {w}x{h} ({c},{r})"
                                    );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn combination_matches_the_definition() {
        let mut scratch = Scratch::default();
        for (i, v) in scratch.lists[0].iter_mut().enumerate() {
            *v = ((i as i32 * 7919) % 32_000 - 9_000) as i16;
        }
        for (i, v) in scratch.lists[1].iter_mut().enumerate() {
            *v = ((i as i32 * 104_729) % 32_000 - 9_000) as i16;
        }
        for bd in [8u32, 10, 12] {
            let (max, shift1) = ((1 << bd) - 1, 14 - bd);
            for explicit in [false, true] {
                let weights = [(-61, 13), (90, -7)];
                let how = if explicit {
                    Combine::Explicit {
                        weights,
                        log2_denom: 5,
                    }
                } else {
                    Combine::Default
                };
                for used in [[true, false], [false, true], [true, true]] {
                    let mut dst = vec![9u16; 20 * 8];
                    combine(&scratch, used, how, bd, 12, 8, &mut dst, 20);
                    for (i, &got) in dst.iter().enumerate() {
                        let (x, y) = (i % 20, i / 20);
                        if x >= 12 {
                            assert_eq!(got, 9, "written outside the block");
                            continue;
                        }
                        let s = [0, 1].map(|l| scratch.lists[l][y * STRIDE + x] as i32);
                        let l = !used[0] as usize;
                        let log2wd = 5 + shift1;
                        let want = match (used == [true, true], explicit) {
                            (true, false) => (s[0] + s[1] + (1 << shift1)) >> (shift1 + 1),
                            (false, false) => (s[l] + (1 << (shift1 - 1))) >> shift1,
                            (true, true) => {
                                (s[0] * -61 + s[1] * 90 + ((13 - 7 + 1) << log2wd)) >> (log2wd + 1)
                            }
                            (false, true) => {
                                ((s[l] * weights[l].0 + (1 << (log2wd - 1))) >> log2wd)
                                    + weights[l].1
                            }
                        };
                        assert_eq!(
                            got as i32,
                            want.clamp(0, max),
                            "bd {bd} {used:?} {explicit}"
                        );
                    }
                }
            }
        }
    }
}
