//! Intra prediction (H.265 clause 8.4.4).
//!
//! Reference samples are gathered into one array whose middle is the top left
//! corner sample. From there the top row follows to the right, and the left
//! column to the left, from its top to its bottom, exactly as the negative
//! indices of clause 8.4.4.2.2 have it.
//!
//! The predictions are plain loops over rows of a constant length, in the
//! smallest type that holds their sums, for the compiler to turn into vector
//! instructions.

use crate::picture::{Canvas, Picture};
use crate::simd::{with_avx2, I16x8, Sample};

pub const PLANAR: u8 = 0;
pub const DC: u8 = 1;

/// Intra prediction angles for modes 2..34 (H.265 table 8-4).
const PRED_ANGLE: [i32; 35] = [
    0, 0, 32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17,
    -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];

/// Inverse angle for modes 11..25 (H.265 table 8-5).
const INV_ANGLE: [i32; 15] = [
    -4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482, -630, -910, -1638,
    -4096,
];

/// Samples in the border of the largest block: 64 on each side and the corner.
const BORDER: usize = 4 * 32 + 1;

/// The reference samples of a block of `n` by `n`. The corner is at `2 * n`.
type Border<T> = [T; BORDER];

/// Where a block is, and what decides which of its neighbours exist.
#[derive(Clone, Copy)]
struct Place {
    c: usize,
    x: usize,
    y: usize,
    n: usize,
    log2_ctb: u32,
    log2_min_tb: u32,
}

impl Place {
    /// Address of a luma position in decoding order, that is the z-scan of
    /// the smallest transform blocks (6.5.2).
    #[inline(always)]
    fn address(&self, width_in_ctbs: usize, x: usize, y: usize) -> usize {
        let bits = self.log2_ctb - self.log2_min_tb;
        let mask = (1usize << bits) - 1;
        let (cx, cy) = (x >> self.log2_ctb, y >> self.log2_ctb);
        let (ix, iy) = (x >> self.log2_min_tb & mask & 15, y >> self.log2_min_tb & mask & 15);
        (cy * width_in_ctbs + cx) << (2 * bits) | MORTON4[iy << 4 | ix] as usize
    }
}

/// Gathers the reference samples of a block and substitutes those that are not
/// available (8.4.4.2.2): a sample may only be used when it is decoded, in the
/// same slice and tile, and with constrained intra prediction in an intra
/// block.
fn gather<T: Sample>(pic: &Canvas<T>, place: Place, border: &mut Border<T>) {
    // The samples come in runs that are there or not as a whole: those beside
    // the block, and those that belong to the next blocks of the same size.
    // Only constrained intra prediction, and blocks that are not square in
    // luma, have to ask for every cell.
    let square = pic.shift_x(place.c) == pic.shift_y(place.c);
    if pic.constrained_intra || !square {
        gather_cells(pic, place, border);
    } else {
        gather_blocks(pic, place, border);
    }
}

/// [`gather`] where neighbouring blocks are available as a whole.
fn gather_blocks<T: Sample>(pic: &Canvas<T>, place: Place, border: &mut Border<T>) {
    let Place { c, x, y, n, .. } = place;
    let shift = pic.shift_x(c);
    let plane = pic.plane(c);
    let (data, stride) = (plane.data(), plane.width());
    let width_in_ctbs = pic.format.width.div_ceil(1 << place.log2_ctb);
    let here = (x << shift, y << shift);
    let owned = |x: usize, y: usize| pic.info.same_owner((x << shift, y << shift), here);
    // Whether the block at a position comes before this one.
    let earlier = |x: usize, y: usize| {
        owned(x, y)
            && place.address(width_in_ctbs, x << shift, y << shift)
                <= place.address(width_in_ctbs, here.0, here.1)
    };
    // The blocks at the left and above are, if they are there at all.
    let left = x > 0 && owned(x - 1, y);
    let above = y > 0 && owned(x, y - 1);
    let below = if x > 0 && y + n < plane.height() && earlier(x - 1, y + n) {
        n.min(plane.height() - y - n)
    } else {
        0
    };
    let right = if y > 0 && x + n < plane.width() && earlier(x + n, y - 1) {
        n.min(plane.width() - x - n)
    } else {
        0
    };
    let corner = 2 * n;
    // The rows at the left that count, `left` and `below` being either both
    // there, or one of them, next to each other.
    let rows = if left { 0 } else { n }..if below > 0 { n + below } else { n };
    let count = rows.len();
    let start = corner - rows.end.max(rows.start);
    if count > 0 {
        let column = &data[plane.at(x - 1, y + rows.start)..][..(count - 1) * stride + 1];
        let to = &mut border[start..start + count];
        for (i, to) in to.iter_mut().rev().enumerate() {
            *to = column[i * stride];
        }
    }
    let has_corner = x > 0 && y > 0 && owned(x - 1, y - 1);
    if has_corner {
        border[corner] = data[plane.at(x - 1, y - 1)];
    }
    if above {
        let from = plane.at(x, y - 1);
        border[corner + 1..][..n].copy_from_slice(&data[from..from + n]);
    }
    if right > 0 {
        let from = plane.at(x + n, y - 1);
        border[corner + 1 + n..][..right].copy_from_slice(&data[from..from + right]);
    }
    // What is missing repeats what is before it, and at the start what is
    // after it.
    let first = if count > 0 {
        start
    } else if has_corner {
        corner
    } else if above {
        corner + 1
    } else if right > 0 {
        corner + 1 + n
    } else {
        border[..=4 * n].fill(T::narrow(1 << (pic.depth(c) - 1)));
        return;
    };
    let sample = border[first];
    border[..first].fill(sample);
    let mut repeat = |from: usize, to: usize| {
        let sample = border[from - 1];
        border[from..to].fill(sample);
    };
    if count > 0 && !left {
        repeat(n, corner);
    }
    if first < corner && !has_corner {
        repeat(corner, corner + 1);
    }
    if first <= corner && !above {
        repeat(corner + 1, corner + 1 + n);
    }
    if right < n {
        repeat(corner + 1 + n + right, 4 * n + 1);
    }
}

/// [`gather`] cell by cell.
fn gather_cells<T: Sample>(pic: &Canvas<T>, place: Place, border: &mut Border<T>) {
    let Place { c, x, y, n, .. } = place;
    let (sx, sy) = (pic.shift_x(c), pic.shift_y(c));
    let plane = pic.plane(c);
    let (data, stride) = (plane.data(), plane.width());
    let width_in_ctbs = pic.format.width.div_ceil(1 << place.log2_ctb);
    let here = (x << sx, y << sy);
    let current = place.address(width_in_ctbs, here.0, here.1);
    // For a position in samples of the component.
    let usable = |x: usize, y: usize| {
        let there = (x << sx, y << sy);
        pic.info.same_owner(there, here)
            && place.address(width_in_ctbs, there.0, there.1) <= current
            && !(pic.constrained_intra && !pic.info.is_intra(there.0, there.1))
    };
    // How many samples from the block on down and to the right exist at all.
    let below = plane.height().saturating_sub(y);
    let right = plane.width().saturating_sub(x);
    let step = |shift: u32| (4 >> shift).max(1);

    // From the lowest sample at the left to the last one at the top, missing
    // ones repeat the one before them, and those at the start the first that
    // is there. `end` is how far the border is filled, all of it with samples
    // once `found`.
    let corner = 2 * n;
    let (mut end, mut found) = (0, false);
    let mut fill = |border: &mut Border<T>, start: usize, stop: usize| {
        if !found && start > 0 {
            let first = border[start];
            border[..start].fill(first);
        } else if start > end {
            let last = border[end - 1];
            border[end..start].fill(last);
        }
        (end, found) = (stop, true);
    };
    if x > 0 {
        let step = step(sy);
        for first in (0..2 * n).step_by(step).rev() {
            let count = step.min(below.saturating_sub(first));
            if count > 0 && usable(x - 1, y + first) {
                let start = corner - first - count;
                let mut at = plane.at(x - 1, y + first);
                for sample in border[start..start + count].iter_mut().rev() {
                    *sample = data[at];
                    at += stride;
                }
                fill(border, start, start + count);
            }
        }
        if y > 0 && usable(x - 1, y - 1) {
            border[corner] = data[plane.at(x - 1, y - 1)];
            fill(border, corner, corner + 1);
        }
    }
    if y > 0 {
        let step = step(sx);
        for first in (0..2 * n).step_by(step) {
            let count = step.min(right.saturating_sub(first));
            if count > 0 && usable(x + first, y - 1) {
                let start = corner + 1 + first;
                let from = plane.at(x + first, y - 1);
                border[start..start + count].copy_from_slice(&data[from..from + count]);
                fill(border, start, start + count);
            }
        }
    }
    let all = 4 * n + 1;
    if !found {
        border[..all].fill(T::narrow(1 << (pic.depth(c) - 1)));
    } else if end < all {
        let last = border[end - 1];
        border[end..all].fill(last);
    }
}

/// H.265 8.4.4.2.3: reference sample filtering is applied for luma only and
/// only for the angular modes far enough from horizontal and vertical.
fn filter_flag(n: usize, mode: u8) -> bool {
    let min_dist = ((mode as i32 - 26).abs()).min((mode as i32 - 10).abs());
    match n {
        8 => min_dist > 7,
        16 => min_dist > 1,
        32 => min_dist > 0,
        _ => false,
    }
}

/// Smooths the reference samples of a block (8.4.4.2.3).
fn smooth<T: Sample>(border: &mut Border<T>, n: usize, strong: bool, depth: u32) {
    let at = |border: &Border<T>, i: usize| border[i].wide() as i32;
    let corner = 2 * n;
    let (low, mid, high) = (at(border, 0), at(border, corner), at(border, 4 * n));
    // Strong smoothing compares the corner with the outermost samples and the
    // ones half way.
    let limit = 1 << (depth - 5);
    let flat = |end: i32, half: usize| (mid + end - 2 * at(border, half)).abs() < limit;
    if strong && flat(high, corner + n) && flat(low, corner - n) {
        for i in 1..2 * n as i32 {
            let along = |end: i32| T::narrow((mid + ((i * (end - mid) + 32) >> 6)) as u16);
            border[corner - i as usize] = along(low);
            border[corner + i as usize] = along(high);
        }
        return;
    }
    let old = *border;
    for (new, old) in border[1..4 * n].iter_mut().zip(old.windows(3)) {
        let [a, b, c] = [old[0], old[1], old[2]].map(|v| v.wide());
        *new = T::narrow((a + 2 * b + c + 2) >> 2);
    }
}

/// Predicts one square transform block of `n` component samples at (x, y).
#[allow(clippy::too_many_arguments)]
pub fn predict(
    pic: &mut Picture,
    c: usize,
    x: usize,
    y: usize,
    n: usize,
    mode: u8,
    strong: bool,
    disable_boundary_filter: bool,
    log2_ctb: u32,
    log2_min_tb: u32,
) {
    pic.with_canvas(|canvas| {
        predict_on(canvas, c, x, y, n, mode, strong, disable_boundary_filter, log2_ctb, log2_min_tb)
    });
}

/// [`predict`] on a picture that is being decoded.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_on<T: Sample>(
    pic: &mut Canvas<T>,
    c: usize,
    x: usize,
    y: usize,
    n: usize,
    mode: u8,
    strong: bool,
    disable_boundary_filter: bool,
    log2_ctb: u32,
    log2_min_tb: u32,
) {
    let mut border = [T::default(); BORDER];
    gather(pic, Place { c, x, y, n, log2_ctb, log2_min_tb }, &mut border);
    let depth = pic.depth(c);
    // Luma is filtered and, with 4:4:4 sampling, chroma too, but strong
    // smoothing is for luma only.
    let filtered = (c == 0 || pic.format.chroma_format_idc == 3) && !pic.intra_smoothing_disabled;
    if filtered && mode != DC && filter_flag(n, mode) {
        smooth(&mut border, n, strong && c == 0 && n == 32, depth);
    }
    // The samples next to the border are smoothed in smaller luma blocks.
    let edges = c == 0 && n < 32;
    let edges = Edges { dc: edges, straight: edges && !disable_boundary_filter };
    let plane = pic.plane_mut(c);
    let (width, height) = (plane.width(), plane.height());
    if x + n <= width && y + n <= height {
        let at = plane.at(x, y);
        render(&border, n, mode, edges, depth, &mut plane.data_mut()[at..], width);
        return;
    }
    // A block that reaches past the picture.
    let mut block = [T::default(); 32 * 32];
    render(&border, n, mode, edges, depth, &mut block, n);
    let w = n.min(width.saturating_sub(x));
    for row in 0..n.min(height.saturating_sub(y)) {
        let at = plane.at(x, y + row);
        plane.data_mut()[at..at + w].copy_from_slice(&block[row * n..][..w]);
    }
}

/// Whether the samples next to the border are smoothed after DC prediction
/// and after purely horizontal or vertical prediction (8.4.4.2.5, 8.4.4.2.6).
#[derive(Clone, Copy)]
struct Edges {
    dc: bool,
    straight: bool,
}

with_avx2! {
    /// Writes the prediction of a block to `out`.
    fn render / render_body / render_avx2 <T: Sample> (
        border: &Border<T>,
        n: usize,
        mode: u8,
        edges: Edges,
        depth: u32,
        out: &mut [T],
        stride: usize,
    )
}

#[inline(always)]
fn render_body<T: Sample>(
    border: &Border<T>,
    n: usize,
    mode: u8,
    edges: Edges,
    depth: u32,
    out: &mut [T],
    stride: usize,
) {
    match n {
        4 => render_block::<T, 4>(border, mode, edges, depth, out, stride),
        8 => render_block::<T, 8>(border, mode, edges, depth, out, stride),
        16 => render_block::<T, 16>(border, mode, edges, depth, out, stride),
        32 => render_block::<T, 32>(border, mode, edges, depth, out, stride),
        _ => {}
    }
}

/// Row `y` of a block.
#[inline(always)]
fn row<T, const N: usize>(out: &mut [T], stride: usize, y: usize) -> &mut [T; N] {
    (&mut out[y * stride..][..N]).try_into().expect("the length is constant")
}

#[inline(always)]
fn render_block<T: Sample, const N: usize>(
    border: &Border<T>,
    mode: u8,
    edges: Edges,
    depth: u32,
    out: &mut [T],
    stride: usize,
) {
    let max = (1i32 << depth) - 1;
    let corner = 2 * N;
    let left = |y: usize| border[corner - 1 - y].wide() as i32;
    let top = |x: usize| border[corner + 1 + x].wide() as i32;
    match mode {
        PLANAR => planar::<T, N>(border, out, stride),
        DC => {
            let sum: i32 = (0..N).map(|i| left(i) + top(i)).sum();
            let dc = (sum + N as i32) >> (N.trailing_zeros() + 1);
            for y in 0..N {
                *row::<T, N>(out, stride, y) = [T::narrow(dc as u16); N];
            }
            if edges.dc {
                out[0] = T::narrow(((left(0) + 2 * dc + top(0) + 2) >> 2) as u16);
                for i in 1..N {
                    out[i] = T::narrow(((top(i) + 3 * dc + 2) >> 2) as u16);
                    out[i * stride] = T::narrow(((left(i) + 3 * dc + 2) >> 2) as u16);
                }
            }
        }
        _ => {
            let step = |v: i32| (v - border[corner].wide() as i32) >> 1;
            let vertical = mode >= 18;
            let refs = references::<T, N>(border, mode, vertical);
            let angle = PRED_ANGLE[mode as usize % 35];
            if vertical {
                angular::<T, N>(&refs, angle, out, stride);
                if mode == 26 && edges.straight {
                    for y in 0..N {
                        out[y * stride] = T::narrow((top(0) + step(left(y))).clamp(0, max) as u16);
                    }
                }
            } else {
                // The same with rows and columns swapped.
                let mut turned = [T::default(); 32 * 32];
                angular::<T, N>(&refs, angle, &mut turned, N);
                transpose::<T, N>(&turned, out, stride);
                if mode == 10 && edges.straight {
                    for x in 0..N {
                        out[x] = T::narrow((left(0) + step(top(x))).clamp(0, max) as u16);
                    }
                }
            }
        }
    }
}

/// Planar prediction (8.4.4.2.4): the mean of two linear interpolations.
#[inline(always)]
fn planar<T: Sample, const N: usize>(border: &Border<T>, out: &mut [T], stride: usize) {
    /// `$wide` has to hold 64 times a sample.
    macro_rules! planar {
        ($wide:ty) => {{
            let at = |i: usize| border[i].wide() as $wide;
            let (n, shift) = (N as $wide, N.trailing_zeros() + 1);
            let (below, right) = (at(N - 1), at(3 * N + 1));
            // What a row adds in every column, from the sample at its right
            // end, and what a column adds, which changes by the same amount
            // from row to row.
            let across: [$wide; N] = std::array::from_fn(|x| (x as $wide + 1) * right + n);
            let weight: [$wide; N] = std::array::from_fn(|x| n - 1 - x as $wide);
            let change: [$wide; N] =
                std::array::from_fn(|x| below.wrapping_sub(at(2 * N + 1 + x)));
            let mut down: [$wide; N] =
                std::array::from_fn(|x| (n - 1) * at(2 * N + 1 + x) + below);
            for y in 0..N {
                let left = at(2 * N - 1 - y);
                let row = row::<T, N>(out, stride, y);
                for x in 0..N {
                    row[x] = T::narrow(((weight[x] * left + across[x] + down[x]) >> shift) as u16);
                    down[x] = down[x].wrapping_add(change[x]);
                }
            }
        }};
    }
    if std::mem::size_of::<T>() == 1 {
        planar!(u16)
    } else {
        planar!(u32)
    }
}

/// Reference samples of angular prediction: `ref[i]` of 8.4.4.2.6 is at
/// `N + i`, and two more after the last are only there to be loaded.
type References<T> = [T; 3 * 32 + 3];

/// The side that a mode predicts from, extended with samples of the other side
/// where the direction reaches beyond the corner.
#[inline(always)]
fn references<T: Sample, const N: usize>(border: &Border<T>, mode: u8, vertical: bool) -> References<T> {
    let mut refs = [T::default(); 3 * 32 + 3];
    let corner = 2 * N;
    let main = &mut refs[N..=3 * N];
    if vertical {
        main.copy_from_slice(&border[corner..=4 * N]);
    } else {
        for (to, from) in main.iter_mut().zip(border[..=corner].iter().rev()) {
            *to = *from;
        }
    }
    let angle = PRED_ANGLE[mode as usize % 35];
    let lowest = (N as i32 * angle) >> 5;
    if angle < 0 && lowest < -1 {
        let inverse = INV_ANGLE[mode as usize - 11];
        for i in lowest..=-1 {
            let along = ((i * inverse + 128) >> 8) as usize;
            let other = if vertical { corner - along } else { corner + along };
            refs[(N as i32 + i) as usize] = border[other];
        }
    }
    refs
}

/// Angular prediction (8.4.4.2.6) from the samples above the block.
#[inline(always)]
fn angular<T: Sample, const N: usize>(refs: &References<T>, angle: i32, out: &mut [T], stride: usize) {
    /// `$wide` has to hold 32 times a sample.
    macro_rules! blend {
        ($wide:ty, $from:expr, $row:expr, $part:expr) => {{
            let (a, b) = (32 - $part as $wide, $part as $wide);
            for x in 0..N {
                let sum = a * $from[x].wide() as $wide + b * $from[x + 1].wide() as $wide;
                $row[x] = T::narrow(((sum + 16) >> 5) as u16);
            }
        }};
    }
    for y in 0..N {
        let along = (y as i32 + 1) * angle;
        let (whole, part) = (along >> 5, along & 31);
        let from = &refs[(N as i32 + 1 + whole) as usize..][..N + 1];
        let row = row::<T, N>(out, stride, y);
        if part == 0 {
            row.copy_from_slice(&from[..N]);
        } else if std::mem::size_of::<T>() == 1 {
            blend!(u16, from, row, part)
        } else {
            blend!(u32, from, row, part)
        }
    }
}

/// Writes a block with rows and columns swapped.
#[inline(always)]
fn transpose<T: Sample, const N: usize>(from: &[T; 32 * 32], out: &mut [T], stride: usize) {
    if N < 8 {
        for y in 0..N {
            let row = row::<T, N>(out, stride, y);
            for x in 0..N {
                row[x] = from[x * N + y];
            }
        }
        return;
    }
    for y in (0..N).step_by(8) {
        for x in (0..N).step_by(8) {
            let load = |i: usize| T::load(from[(x + i) * N + y..][..8].try_into().expect("eight"));
            for (i, v) in I16x8::transpose8(std::array::from_fn(load)).into_iter().enumerate() {
                let to = &mut out[(y + i) * stride + x..][..8];
                T::store(v, to.try_into().expect("eight"));
            }
        }
    }
}

/// Bit-interleaved z-order coordinate of a 4 bit (x, y) pair, indexed by
/// `(y << 4) | x`.  HEVC transform blocks are at most 16 per coding tree
/// block side (64 / 4), so four bits per axis cover every z address inside
/// a coding tree block.
const MORTON4: [u8; 256] = build_morton4();

const fn build_morton4() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut y = 0usize;
    while y < 16 {
        let mut x = 0usize;
        while x < 16 {
            let mut z = 0u8;
            let mut b = 0;
            while b < 4 {
                z |= (((x >> b) & 1) as u8) << (2 * b);
                z |= (((y >> b) & 1) as u8) << (2 * b + 1);
                b += 1;
            }
            table[(y << 4) | x] = z;
            x += 1;
        }
        y += 1;
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 8.4.4.2.4 to 8.4.4.2.6 for one sample.
    fn by_definition(p: impl Fn(i32) -> i32, n: i32, mode: u8, edges: Edges, max: i32, x: i32, y: i32) -> i32 {
        // Negative positions go down the left side, zero is the corner.
        let (left, top) = (|y: i32| p(-1 - y), |x: i32| p(1 + x));
        match mode {
            PLANAR => {
                let across = (n - 1 - x) * left(y) + (x + 1) * top(n);
                let down = (n - 1 - y) * top(x) + (y + 1) * left(n);
                (across + down + n) / (2 * n)
            }
            DC => {
                let dc = ((0..n).map(|i| left(i) + top(i)).sum::<i32>() + n) / (2 * n);
                match (x, y) {
                    _ if !edges.dc => dc,
                    (0, 0) => (left(0) + 2 * dc + top(0) + 2) >> 2,
                    (_, 0) => (top(x) + 3 * dc + 2) >> 2,
                    (0, _) => (left(y) + 3 * dc + 2) >> 2,
                    _ => dc,
                }
            }
            _ => {
                let vertical = mode >= 18;
                let sign = if vertical { 1 } else { -1 };
                let (along, away) = if vertical { (x, y) } else { (y, x) };
                if (mode == 26 || mode == 10) && edges.straight && along == 0 {
                    let other = p(-sign * (1 + away));
                    return (p(sign) + ((other - p(0)) >> 1)).clamp(0, max);
                }
                let angle = PRED_ANGLE[mode as usize];
                let reference = |i: i32| {
                    if i >= 0 {
                        p(sign * i)
                    } else {
                        p(-sign * ((i * INV_ANGLE[mode as usize - 11] + 128) >> 8))
                    }
                };
                let (whole, part) = (((away + 1) * angle) >> 5, ((away + 1) * angle) & 31);
                let a = reference(along + whole + 1);
                if part == 0 {
                    return a;
                }
                ((32 - part) * a + part * reference(along + whole + 2) + 16) >> 5
            }
        }
    }

    fn check<T: Sample>(depth: u32) {
        let max = (1i32 << depth) - 1;
        let mut seed = 3u32;
        for n in [4usize, 8, 16, 32] {
            for mode in 0..35 {
                let mut border = [T::default(); BORDER];
                for v in border.iter_mut() {
                    seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    *v = T::narrow(match seed >> 29 {
                        0 | 1 => 0,
                        2 | 3 => max as u16,
                        _ => (seed >> 8) as u16 & max as u16,
                    });
                }
                for straight in [false, true] {
                    let edges = Edges { dc: straight, straight };
                    let stride = n + 3;
                    let mut out = vec![T::narrow(9); stride * n];
                    render(&border, n, mode, edges, depth, &mut out, stride);
                    let p = |i: i32| border[(2 * n as i32 + i) as usize].wide() as i32;
                    for (i, &got) in out.iter().enumerate() {
                        let (x, y) = (i % stride, i / stride);
                        let want = if x < n {
                            by_definition(p, n as i32, mode, edges, max, x as i32, y as i32)
                        } else {
                            9
                        };
                        assert_eq!(got.wide() as i32, want, "{depth} bits, {n} mode {mode} ({x},{y})");
                    }
                }
            }
        }
    }

    #[test]
    fn predictions_match_the_definition() {
        check::<u8>(8);
        check::<u16>(10);
        check::<u16>(12);
    }

    #[test]
    fn smoothing_matches_the_definition() {
        let mut border: Border<u8> = std::array::from_fn(|i| (i * 53 % 256) as u8);
        let old = border;
        smooth(&mut border, 8, false, 8);
        assert_eq!((border[0], border[32]), (old[0], old[32]));
        for i in 1..32 {
            let sum = old[i - 1] as i32 + 2 * old[i] as i32 + old[i + 1] as i32;
            assert_eq!(border[i] as i32, (sum + 2) >> 2);
        }
        // Almost flat sides become straight lines.
        let mut border: Border<u8> = std::array::from_fn(|i| 100 + (i % 2) as u8);
        border[0] = 107;
        border[128] = 93;
        smooth(&mut border, 32, true, 8);
        assert_eq!((border[1], border[64], border[127]), (107, 100, 93));
        assert_eq!((border[32], border[96]), (104, 97));
    }

    /// Asking for every cell and for whole blocks comes to the same.
    #[test]
    fn whole_blocks_are_there_like_their_cells() {
        use crate::picture::Owner;
        let mut picture = Picture::new(80, 72, 8, 1);
        for c in 0..3 {
            for (i, v) in picture.plane_mut(c).data.iter_mut().enumerate() {
                *v = (i * 7919 % 251) as u16;
            }
        }
        for (log2_ctb, slices) in [(4, false), (4, true), (6, false)] {
            picture.info = crate::picture::PicInfo::with_rows(20, 18, 18, log2_ctb);
            for (i, y) in (0..72).step_by(1 << log2_ctb).enumerate() {
                for (k, x) in (0..80).step_by(1 << log2_ctb).enumerate() {
                    // The second slice begins in the middle of a row.
                    let slice = (slices && (i, k) >= (1, 2)) as u32;
                    picture.info.set_owner(x, y, Owner { slice, tile: 0 });
                }
            }
            picture.with_canvas(|canvas| {
                for c in 0..2 {
                    let (width, height) = (canvas.plane(c).width(), canvas.plane(c).height());
                    for n in [4, 8, 16, 32] {
                        if n << canvas.shift_x(c) > 1 << log2_ctb {
                            continue;
                        }
                        for (x, y) in (0..height / n * n)
                            .step_by(n)
                            .flat_map(|y| (0..width / n * n).step_by(n).map(move |x| (x, y)))
                        {
                            let place = Place { c, x, y, n, log2_ctb, log2_min_tb: 2 };
                            let mut got = [[0u16; BORDER]; 2];
                            gather_cells(canvas, place, &mut got[0]);
                            gather_blocks(canvas, place, &mut got[1]);
                            assert_eq!(got[0], got[1], "{c} ({x},{y}) {n} {log2_ctb} {slices}");
                        }
                    }
                }
            });
        }
    }

    /// Blocks in the middle of a picture whose samples say where they are.
    #[test]
    fn missing_neighbours_are_substituted() {
        let mut picture = Picture::new(64, 64, 8, 0);
        for (i, v) in picture.y.data.iter_mut().enumerate() {
            *v = (i % 64 + 2 * (i / 64)) as u16;
        }
        picture.with_canvas(|canvas| {
            let get = |x: usize, y: usize| {
                let mut border = [0u16; BORDER];
                let place = Place { c: 0, x, y, n: 8, log2_ctb: 6, log2_min_tb: 2 };
                gather(canvas, place, &mut border);
                border
            };
            let at = |x: usize, y: usize| (x + 2 * y) as u16;
            // Nothing is there for the first block.
            assert_eq!(get(0, 0)[..33], [128; 33]);
            // At the top only the left side, and there not what is below.
            let border = get(8, 0);
            assert_eq!(border[..8], [at(7, 7); 8]);
            assert_eq!((border[8], border[15]), (at(7, 7), at(7, 0)));
            assert_eq!(border[16..33], [at(7, 0); 17]);
            // The fourth block of its parent has neither the one below left
            // nor the one above right.
            let border = get(8, 8);
            assert_eq!(border[..8], [at(7, 15); 8]);
            assert_eq!((border[16], border[17], border[24]), (at(7, 7), at(8, 7), at(15, 7)));
            assert_eq!(border[25..33], [at(15, 7); 8]);
            // The third has the one above right.
            let border = get(0, 8);
            assert_eq!(border[..17], [at(0, 7); 17]);
            assert_eq!((border[17], border[32]), (at(0, 7), at(15, 7)));
        });
    }
}
