//! Fractional sample interpolation and weighted prediction (H.265 8.5.3.3).
//!
//! Intermediate samples have 14 bits (8.5.3.3.3), which with the overshoot of
//! the filters still fits `i16`. The kernels work on groups of eight columns
//! and are written once, on top of the vectors of [`crate::simd`].

use crate::error::Result;
use crate::frame::RefPlane;
use crate::simd::{with_avx2, I16x8, I32x8};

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
            lists: [Box::new([0; STRIDE * STRIDE]), Box::new([0; STRIDE * STRIDE])],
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

/// The samples of `plane` when the block needs no interpolation and lies
/// inside the picture: the slice starts at its first sample.
pub fn whole<'a>(plane: RefPlane<'a>, at: Position, w: usize, h: usize) -> Result<Option<&'a [u16]>> {
    let inside = at.x >= 0
        && at.y >= 0
        && at.x as usize + w <= plane.width
        && at.y as usize + h <= plane.height;
    if at.fx != 0 || at.fy != 0 || !inside {
        return Ok(None);
    }
    let y = at.y as usize;
    Ok(Some(&plane.rows(y, y + h)?[at.x as usize..]))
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
    data: &'a [u16],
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
    if chroma {
        filter_taps::<4>(rows, bit_depth, at, w, h, &CHROMA[at.fx], &CHROMA[at.fy], scratch, list);
    } else {
        filter_taps::<8>(rows, bit_depth, at, w, h, &LUMA[at.fx], &LUMA[at.fy], scratch, list);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn filter_taps<const N: usize>(
    plane: Rows,
    bit_depth: u32,
    at: Position,
    w: usize,
    h: usize,
    tx: &[i16; N],
    ty: &[i16; N],
    scratch: &mut Scratch,
    list: usize,
) {
    let Scratch { lists, rows, edge } = scratch;
    let out = &mut *lists[list];
    let (before_x, before_y) =
        (if at.fx != 0 { N / 2 - 1 } else { 0 }, if at.fy != 0 { N / 2 - 1 } else { 0 });
    let total_h = h + if at.fy != 0 { N - 1 } else { 0 };
    // Whole groups are read, so up to seven columns more than the block has.
    let cols = w.next_multiple_of(GROUP);
    let total_w = cols + if at.fx != 0 { N - 1 } else { 0 };
    let (x, y) = (at.x - before_x as isize, at.y - before_y as isize);
    let inside = x >= 0
        && y >= 0
        && x as usize + total_w <= plane.width
        && y as usize + total_h <= plane.height;
    let (src, stride) = if inside {
        (&plane.data[(y as usize - plane.top) * plane.width + x as usize..], plane.width)
    } else {
        // Samples outside the picture repeat its border (8.5.3.3.3.1).
        for (r, row) in edge.chunks_exact_mut(EDGE_STRIDE).take(total_h).enumerate() {
            let sy = (y + r as isize).clamp(0, plane.height as isize - 1) as usize;
            let line = &plane.data[(sy - plane.top) * plane.width..][..plane.width];
            pad_row(&mut row[..total_w], line, x);
        }
        (&edge[..], EDGE_STRIDE)
    };

    let shift1 = bit_depth - 8;
    let up = 14 - bit_depth;
    match (at.fx != 0, at.fy != 0) {
        (false, false) => {
            for (row, line) in out.chunks_exact_mut(STRIDE).zip(src.chunks(stride)).take(h) {
                for (o, s) in row[..cols].chunks_exact_mut(GROUP).zip(line[..cols].chunks_exact(GROUP)) {
                    let s = I16x8::load_samples(eight(s, 0));
                    s.shl(up).store(o.try_into().expect("a whole group"));
                }
            }
        }
        (true, false) => horizontal(src, stride, cols, h, tx, shift1, &mut out[..]),
        (false, true) => vertical(|r| &src[r * stride..], cols, h, &mut out[..], |lines: &[&[u16]; N], x| {
            let sample = |k: usize| I16x8::load_samples(eight(lines[k], x));
            if shift1 == 0 {
                sum_narrow(ty, sample)
            } else {
                sum_wide(ty, shift1, sample)
            }
        }),
        (true, true) => {
            horizontal(src, stride, cols, total_h, tx, shift1, &mut rows[..]);
            vertical(|r| &rows[r * STRIDE..], cols, h, &mut out[..], |lines: &[&[i16]; N], x| {
                sum_wide(ty, 6, |k| I16x8::load(eight(lines[k], x)))
            });
        }
    }
}

/// Copies `line[x..]` into `row`, repeating the first and last sample of the
/// line for positions outside it.
fn pad_row(row: &mut [u16], line: &[u16], x: isize) {
    let n = row.len() as isize;
    let width = line.len() as isize;
    let left = (-x).clamp(0, n) as usize;
    let end = (width - x).clamp(0, n) as usize;
    let end = end.max(left);
    row[..left].fill(line[0]);
    if end > left {
        let from = (x + left as isize) as usize;
        row[left..end].copy_from_slice(&line[from..from + end - left]);
    }
    row[end..].fill(line[line.len() - 1]);
}

/// The filter over eight columns. `sample(k)` gives the samples that tap `k`
/// applies to.
///
/// With 8-bit samples no partial sum leaves 16 bits (the taps' absolute
/// values add up to 112), which allows twice as many columns per instruction.
#[inline(always)]
fn sum_narrow<const N: usize>(taps: &[i16; N], sample: impl Fn(usize) -> I16x8) -> I16x8 {
    let mut sum = I16x8::splat(0);
    for k in 0..N {
        sum = sum.mul_add(sample(k), taps[k]);
    }
    sum
}

#[inline(always)]
fn sum_wide<const N: usize>(taps: &[i16; N], shift: u32, sample: impl Fn(usize) -> I16x8) -> I16x8 {
    let mut sum = I32x8::zero();
    for k in (0..N).step_by(2) {
        sum = sum.add_products(sample(k), taps[k], sample(k + 1), taps[k + 1]);
    }
    sum.shr_narrow(shift)
}

/// Eight values from `at` on, as an array.
#[inline(always)]
fn eight<T>(row: &[T], at: usize) -> &[T; GROUP] {
    row[at..at + GROUP].try_into().expect("the length is constant")
}

#[inline(always)]
fn horizontal<const N: usize>(
    src: &[u16],
    stride: usize,
    cols: usize,
    h: usize,
    taps: &[i16; N],
    shift: u32,
    out: &mut [i16],
) {
    for (r, row) in out.chunks_exact_mut(STRIDE).take(h).enumerate() {
        let line = &src[r * stride..][..cols + N - 1];
        for (o, window) in row[..cols].chunks_exact_mut(GROUP).zip(line.windows(GROUP + N - 1).step_by(GROUP)) {
            let sample = |k: usize| I16x8::load_samples(eight(window, k));
            let sum = if shift == 0 { sum_narrow(taps, sample) } else { sum_wide(taps, shift, sample) };
            sum.store(o.try_into().expect("a whole group"));
        }
    }
}

/// Runs `f` on the first `cols` columns of `N` rows at a time, in groups:
/// `row(r)` is a row of the source, and row `r` of the output takes rows `r`
/// to `r + N - 1`.
#[inline(always)]
fn vertical<'a, T: 'a, const N: usize>(
    row: impl Fn(usize) -> &'a [T],
    cols: usize,
    h: usize,
    out: &mut [i16],
    f: impl Fn(&[&'a [T]; N], usize) -> I16x8,
) {
    for (r, o) in out.chunks_exact_mut(STRIDE).take(h).enumerate() {
        let lines: [&[T]; N] = std::array::from_fn(|k| &row(r + k)[..cols]);
        for (g, o) in o[..cols].chunks_exact_mut(GROUP).enumerate() {
            f(&lines, g * GROUP).store(o.try_into().expect("a whole group"));
        }
    }
}

/// Weight and offset of one reference picture for one component.
pub type Weight = (i32, i32);

/// How the intermediate samples become prediction samples (8.5.3.3.4).
#[derive(Clone, Copy)]
pub enum Combine {
    /// Default weighting of one list or both.
    Default,
    /// Explicit weights, with the weight denominator of the component.
    Explicit { weights: [Weight; 2], log2_denom: u32 },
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
                let (a, b) = (I16x8::load(eight(&l0[..], at)), I16x8::load(eight(&l1[..], at)));
                a.saturating_add(b).round_shr(shift1 + 1).clamp(0, max as i16)
            });
        }
        (_, Combine::Default) => {
            each_group(dst, stride, w, h, |at| {
                I16x8::load(eight(&single[..], at)).round_shr(shift1).clamp(0, max as i16)
            });
        }
        ([true, true], Combine::Explicit { weights: [(w0, o0), (w1, o1)], log2_denom }) => {
            let log2wd = log2_denom + shift1;
            let round = (o0 + o1 + 1) << log2wd;
            each_row2(dst, stride, l0, l1, w, h, |a, b| {
                ((a as i32 * w0 + b as i32 * w1 + round) >> (log2wd + 1)).clamp(0, max) as u16
            });
        }
        (_, Combine::Explicit { weights, log2_denom }) => {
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
fn each_group(dst: &mut [u16], stride: usize, w: usize, h: usize, f: impl Fn(usize) -> I16x8) {
    for (y, row) in dst.chunks_mut(stride).take(h).enumerate() {
        let mut groups = row[..w].chunks_exact_mut(GROUP);
        let mut at = y * STRIDE;
        for d in &mut groups {
            f(at).store_samples(d.try_into().expect("a whole group"));
            at += GROUP;
        }
        let rest = groups.into_remainder();
        if !rest.is_empty() {
            let mut last = [0; GROUP];
            f(at).store_samples(&mut last);
            rest.copy_from_slice(&last[..rest.len()]);
        }
    }
}

#[inline(always)]
fn each_row(
    dst: &mut [u16],
    stride: usize,
    a: &Block,
    w: usize,
    h: usize,
    f: impl Fn(i16) -> u16,
) {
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
            (0..n).map(|k| tx[k as usize] * sample(k - n / 2 + 1, j)).sum::<i32>() >> (bd - 8)
        };
        match (at.fx, at.fy) {
            (0, 0) => sample(0, 0) << (14 - bd),
            (_, 0) => across(0),
            (0, _) => {
                (0..n).map(|k| ty[k as usize] * sample(0, k - n / 2 + 1)).sum::<i32>() >> (bd - 8)
            }
            _ => (0..n).map(|k| ty[k as usize] * across(k - n / 2 + 1)).sum::<i32>() >> 6,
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
                for (x, y) in [(8, 8), (-3, -2), (-90, 5), (33, 19), (70, 90), (0, 0), (24, 8)] {
                    for f in 0..fractions * fractions {
                        let at = Position { x, y, fx: f % fractions, fy: f / fractions };
                        for (w, h) in [(2, 4), (4, 8), (12, 16), (8, 8)] {
                            let rows = Rows { data: &plane.data, top: 0, width: 40, height: 24 };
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
                    Combine::Explicit { weights, log2_denom: 5 }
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
                                ((s[l] * weights[l].0 + (1 << (log2wd - 1))) >> log2wd) + weights[l].1
                            }
                        };
                        assert_eq!(got as i32, want.clamp(0, max), "bd {bd} {used:?} {explicit}");
                    }
                }
            }
        }
    }
}
