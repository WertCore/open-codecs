//! Fractional sample interpolation and weighted prediction (H.265 8.5.3.3).
//!
//! Intermediate samples have 14 bits (8.5.3.3.3), which with the overshoot of
//! the filters still fits `i16`. They are only stored where they are needed
//! again, by a second list or explicit weights: the last filter rounds its
//! results and writes them to the picture, or averages them with the block of
//! the first list on the way.
//!
//! The kernels work on strips of eight columns and are written once, on top of
//! the vectors of [`crate::simd`].

use crate::error::{Error, Result};
use crate::frame::RefPlane;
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
    rows: Box<Rows>,
    /// Reference samples of a block that reaches past the picture.
    bytes: Box<Edge<u8>>,
    words: Box<Edge<u16>>,
}

type Rows = [i16; STRIDE * (STRIDE + EXTRA)];
type Edge<T> = [T; EDGE_STRIDE * (STRIDE + EXTRA)];

/// Room for whole copies of [`CHUNK`] samples past the widest row.
const EDGE_STRIDE: usize = STRIDE + EXTRA + GROUP + CHUNK + 1;

impl Default for Scratch {
    fn default() -> Self {
        Scratch {
            lists: [
                Box::new([0; STRIDE * STRIDE]),
                Box::new([0; STRIDE * STRIDE]),
            ],
            rows: Box::new([0; STRIDE * (STRIDE + EXTRA)]),
            bytes: Box::new([0; EDGE_STRIDE * (STRIDE + EXTRA)]),
            words: Box::new([0; EDGE_STRIDE * (STRIDE + EXTRA)]),
        }
    }
}

/// A type of samples that blocks are predicted in.
pub trait Predicted: Sample {
    fn edge(scratch: &mut Scratch) -> (&mut [Box<Block>; 2], &mut Rows, &mut Edge<Self>);
}

impl Predicted for u8 {
    fn edge(scratch: &mut Scratch) -> (&mut [Box<Block>; 2], &mut Rows, &mut Edge<u8>) {
        (&mut scratch.lists, &mut scratch.rows, &mut scratch.bytes)
    }
}

impl Predicted for u16 {
    fn edge(scratch: &mut Scratch) -> (&mut [Box<Block>; 2], &mut Rows, &mut Edge<u16>) {
        (&mut scratch.lists, &mut scratch.rows, &mut scratch.words)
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

/// Where a predicted block goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    /// Into list `l` of the scratch buffers, with 14 bits.
    Keep(usize),
    /// To the picture.
    Put,
    /// To the picture, averaged with what list 0 of the scratch buffers has.
    Average,
}

/// Predicts a `w` by `h` block from one reference picture. `dst` begins at the
/// block in the picture, whose rows are `stride` apart. Fails when the
/// reference picture ends before the rows the block needs.
#[allow(clippy::too_many_arguments)]
pub fn predict<T: Predicted>(
    plane: RefPlane,
    bit_depth: u32,
    at: Position,
    (w, h): (usize, usize),
    chroma: bool,
    scratch: &mut Scratch,
    target: Target,
    dst: &mut [T],
    stride: usize,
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
    let data = T::of(plane.rows(top, bottom + 1)?);
    let source = Source {
        data: data.ok_or(Error::Decode("reference picture of another format"))?,
        top,
        width: plane.width,
        height: plane.height,
    };
    filter(source, bit_depth, at, (w, h), chroma, scratch, target, dst, stride);
    Ok(())
}

/// Predicts a block from a plane that has all rows it needs: `data` is `width` by
/// `height` samples. For encoders.
#[allow(clippy::too_many_arguments)]
pub fn predict_from<T: Predicted>(
    (data, width, height): (&[T], usize, usize),
    bit_depth: u32,
    at: Position,
    size: (usize, usize),
    chroma: bool,
    scratch: &mut Scratch,
    target: Target,
    dst: &mut [T],
    stride: usize,
) {
    assert!(width > 0 && data.len() / width >= height);
    filter(Source { data, top: 0, width, height }, bit_depth, at, size, chroma, scratch, target, dst, stride);
}

/// Predicts a block from two pictures with vectors of whole samples: their
/// rounded mean. Returns false when that takes more, and nothing is written.
pub fn average_whole<T: Predicted>(
    planes: [RefPlane; 2],
    at: [Position; 2],
    (w, h): (usize, usize),
    dst: &mut [T],
    stride: usize,
) -> Result<bool> {
    let inside = |at: Position, plane: RefPlane| {
        (at.fx, at.fy) == (0, 0)
            && at.x >= 0
            && at.y >= 0
            && at.x as usize + w <= plane.width
            && at.y as usize + h <= plane.height
    };
    if !(inside(at[0], planes[0]) && inside(at[1], planes[1])) {
        return Ok(false);
    }
    let rows = |l: usize| -> Result<Option<&[T]>> {
        let y = at[l].y as usize;
        let rows = T::of(planes[l].rows(y, y + h)?);
        Ok(rows.map(|rows| &rows[at[l].x as usize..]))
    };
    let (Some(a), Some(b)) = (rows(0)?, rows(1)?) else {
        return Ok(false);
    };
    let (stride_a, stride_b) = (planes[0].width, planes[1].width);
    let mut x = 0;
    macro_rules! strips {
        ($size:literal) => {
            while x + $size <= w {
                for y in 0..h {
                    let a: &[T; $size] = a[y * stride_a + x..][..$size].try_into().expect("whole");
                    let b: &[T; $size] = b[y * stride_b + x..][..$size].try_into().expect("whole");
                    // Both have all their bits, so nothing is lost before this.
                    let mean = |i: usize| T::narrow((a[i].wide() + b[i].wide() + 1) >> 1);
                    let mean: [T; $size] = std::array::from_fn(mean);
                    dst[y * stride + x..][..$size].copy_from_slice(&mean);
                }
                x += $size;
            }
        };
    }
    strips!(16);
    strips!(8);
    strips!(4);
    strips!(2);
    Ok(true)
}

/// The rows of a reference plane that a block needs.
#[derive(Clone, Copy)]
pub struct Source<'a, T> {
    data: &'a [T],
    top: usize,
    /// Size of the whole plane.
    width: usize,
    height: usize,
}

with_avx2! {
    pub fn filter / filter_body / filter_avx2 <T: Predicted> (
        source: Source<T>,
        bit_depth: u32,
        at: Position,
        size: (usize, usize),
        chroma: bool,
        scratch: &mut Scratch,
        target: Target,
        dst: &mut [T],
        stride: usize,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn filter_body<T: Predicted>(
    source: Source<T>,
    bit_depth: u32,
    at: Position,
    (w, h): (usize, usize),
    chroma: bool,
    scratch: &mut Scratch,
    target: Target,
    dst: &mut [T],
    stride: usize,
) {
    assert!((1..=STRIDE).contains(&w) && (1..=STRIDE).contains(&h));
    // Bytes always have 8 bits, which settles all shifts.
    let bit_depth = if std::mem::size_of::<T>() == 1 { 8 } else { bit_depth };
    let (lists, rows, edge) = T::edge(scratch);
    let n = if chroma { 4 } else { 8 };
    let before = |fraction: usize| if fraction != 0 { n / 2 - 1 } else { 0 };
    let longer = |fraction: usize| if fraction != 0 { n - 1 } else { 0 };
    // Whole groups are read, so up to seven columns more than the block has.
    let total_w = w.next_multiple_of(GROUP) + longer(at.fx);
    let total_h = h + longer(at.fy);
    let (x, y) = (at.x - before(at.fx) as isize, at.y - before(at.fy) as isize);
    let inside = x >= 0
        && y >= 0
        && x as usize + total_w <= source.width
        && y as usize + total_h <= source.height;
    let (src, src_stride) = if inside {
        (&source.data[(y as usize - source.top) * source.width + x as usize..], source.width)
    } else {
        // Samples outside the picture repeat its border (8.5.3.3.3.1).
        for (r, row) in edge.chunks_exact_mut(EDGE_STRIDE).take(total_h).enumerate() {
            let sy = (y + r as isize).clamp(0, source.height as isize - 1) as usize;
            let line = &source.data[(sy - source.top) * source.width..][..source.width];
            pad_row(row, total_w, line, x);
        }
        (&edge[..], EDGE_STRIDE)
    };
    if (at.fx, at.fy, target) == (0, 0, Target::Put) {
        copy_block(dst, stride, src, src_stride, w, h);
        return;
    }
    let block = Fraction { src, stride: src_stride, w, h, total_h, at, bit_depth };
    let put = |dst, shift| Put { dst, stride, shift, bit_depth };
    match target {
        Target::Keep(l) => block.run(chroma, rows, &mut Keep(&mut lists[l][..])),
        Target::Put => block.run(chroma, rows, &mut put(dst, 14 - bit_depth)),
        Target::Average => {
            let put = put(dst, 15 - bit_depth);
            block.run(chroma, rows, &mut Average { first: &lists[0], put });
        }
    }
}

/// Takes the results of the last filter, eight at a time.
#[allow(unsafe_code)]
trait Sink {
    /// Whether results for a whole block of this size may be stored.
    fn holds(&self, w: usize, h: usize) -> bool;

    /// `v` are the intermediate samples from column `x` of row `y` on, of
    /// which `n` belong to the block.
    ///
    /// # Safety
    ///
    /// They have to belong to a block for which `holds` was true, with `x` a
    /// multiple of eight.
    unsafe fn take(&mut self, x: usize, y: usize, n: usize, v: I16x8);

    /// The same for sixteen samples that all belong to the block.
    ///
    /// # Safety
    ///
    /// That of [`Sink::take`].
    unsafe fn take2(&mut self, x: usize, y: usize, v: [I16x8; 2]);
}

/// Intermediate samples that are needed again, `STRIDE` apart from row to row.
struct Keep<'a>(&'a mut [i16]);

#[allow(unsafe_code)]
impl Sink for Keep<'_> {
    fn holds(&self, w: usize, h: usize) -> bool {
        w <= STRIDE && h * STRIDE <= self.0.len()
    }

    #[inline(always)]
    unsafe fn take(&mut self, x: usize, y: usize, _: usize, v: I16x8) {
        // SAFETY: `STRIDE` is a multiple of eight, so even a group that is
        // only begun ends in its row, which `holds` found to be there.
        unsafe { v.store_unchecked(self.0, y * STRIDE + x) }
    }

    #[inline(always)]
    unsafe fn take2(&mut self, x: usize, y: usize, [a, b]: [I16x8; 2]) {
        // SAFETY: as above.
        unsafe {
            a.store_unchecked(self.0, y * STRIDE + x);
            b.store_unchecked(self.0, y * STRIDE + x + GROUP);
        }
    }
}

/// The place of a block in the picture, and how its samples are rounded.
struct Put<'a, T> {
    dst: &'a mut [T],
    stride: usize,
    shift: u32,
    bit_depth: u32,
}

#[allow(unsafe_code)]
impl<T: Sample> Sink for Put<'_, T> {
    fn holds(&self, w: usize, h: usize) -> bool {
        w <= self.stride && (h - 1) * self.stride + w <= self.dst.len()
    }

    #[inline(always)]
    unsafe fn take(&mut self, x: usize, y: usize, n: usize, v: I16x8) {
        let at = y * self.stride + x;
        if n == GROUP {
            // SAFETY: the group lies in the block, which `holds` checked.
            unsafe { v.store_rounded_unchecked(self.dst, at, self.shift, self.bit_depth) };
            return;
        }
        T::store_rounded_part(v, self.shift, self.bit_depth, &mut self.dst[at..at + n]);
    }

    #[inline(always)]
    unsafe fn take2(&mut self, x: usize, y: usize, v: [I16x8; 2]) {
        // SAFETY: the samples lie in the block, which `holds` checked.
        let to = unsafe { I16x8::sixteen_mut(self.dst, y * self.stride + x) };
        T::store_rounded2(v, self.shift, self.bit_depth, to);
    }
}

/// [`Put`] for the average with the block of the first list.
struct Average<'a, T> {
    first: &'a Block,
    put: Put<'a, T>,
}

#[allow(unsafe_code)]
impl<T: Sample> Sink for Average<'_, T> {
    fn holds(&self, w: usize, h: usize) -> bool {
        w <= STRIDE && h <= STRIDE && self.put.holds(w, h)
    }

    #[inline(always)]
    unsafe fn take(&mut self, x: usize, y: usize, n: usize, v: I16x8) {
        // SAFETY: `holds` compared the size with that of the first block.
        let first = unsafe { I16x8::load_unchecked(&self.first[..], y * STRIDE + x) };
        // Sums that saturate are beyond the largest sample after the shift as
        // well.
        // SAFETY: the contract is the same.
        unsafe { self.put.take(x, y, n, first.saturating_add(v)) }
    }

    #[inline(always)]
    unsafe fn take2(&mut self, x: usize, y: usize, [a, b]: [I16x8; 2]) {
        // SAFETY: as above.
        unsafe {
            let [c, d] = <i16 as Lane>::load2(I16x8::sixteen(&self.first[..], y * STRIDE + x));
            self.put.take2(x, y, [c.saturating_add(a), d.saturating_add(b)]);
        }
    }
}

/// A block whose first sample to read is the first of `src`.
struct Fraction<'a, T> {
    src: &'a [T],
    stride: usize,
    w: usize,
    h: usize,
    /// Rows to read, more than `h` with a vertical fraction.
    total_h: usize,
    at: Position,
    bit_depth: u32,
}

impl<T: Sample> Fraction<'_, T> {
    #[inline(always)]
    fn run<S: Sink>(&self, chroma: bool, rows: &mut Rows, sink: &mut S) {
        let Position { fx, fy, .. } = self.at;
        if chroma {
            self.taps::<S, 4>([&CHROMA[fx], &CHROMA[fy]], rows, sink);
        } else {
            self.taps::<S, 8>([&LUMA[fx], &LUMA[fy]], rows, sink);
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline(never))]
    #[allow(unsafe_code)]
    fn taps<S: Sink, const N: usize>(&self, [tx, ty]: [&[i16; N]; 2], rows: &mut Rows, sink: &mut S) {
        let &Fraction { src, stride, w, h, total_h, at, bit_depth } = self;
        let shift1 = bit_depth - 8;
        match (at.fx != 0, at.fy != 0) {
            (false, false) => {
                assert!((h - 1) * stride + w.next_multiple_of(GROUP) <= src.len());
                assert!(sink.holds(w, h));
                let up = 14 - bit_depth;
                let wide = w / (2 * GROUP) * (2 * GROUP);
                for x in (0..wide).step_by(2 * GROUP) {
                    for y in 0..h {
                        // SAFETY: by the assertions.
                        unsafe {
                            let v = T::load2(I16x8::sixteen(src, y * stride + x));
                            sink.take2(x, y, v.map(|v| v.shl(up)));
                        }
                    }
                }
                for x in (wide..w).step_by(GROUP) {
                    for y in 0..h {
                        // SAFETY: by the assertions.
                        unsafe {
                            let v = I16x8::load_unchecked(src, y * stride + x).shl(up);
                            sink.take(x, y, (w - x).min(GROUP), v);
                        }
                    }
                }
            }
            (true, false) => convolve(src, stride, 1, w, h, tx, shift1, sink),
            (false, true) => convolve(src, stride, stride, w, h, ty, shift1, sink),
            (true, true) => {
                convolve(src, stride, 1, w, total_h, tx, shift1, &mut Keep(&mut rows[..]));
                convolve(&rows[..], STRIDE, STRIDE, w, h, ty, 6, sink);
            }
        }
    }
}

/// Samples that [`pad_row`] copies at once.
const CHUNK: usize = 16;

/// Copies `n` samples from `line[x..]` into `row`, repeating the first and last
/// sample of the line for positions outside it. What follows them in `row` may
/// change.
#[inline(always)]
fn pad_row<T: Sample>(row: &mut [T], n: usize, line: &[T], x: isize) {
    let width = line.len() as isize;
    let left = (-x).clamp(0, n as isize) as usize;
    let end = ((width - x).clamp(0, n as isize) as usize).max(left);
    let fill = |row: &mut [T], v: T| {
        // At least a whole chunk, and chunks as long as any sample is left.
        for chunk in row.chunks_exact_mut(CHUNK) {
            chunk.copy_from_slice(&[v; CHUNK]);
        }
    };
    if left > 0 {
        fill(&mut row[..left.next_multiple_of(CHUNK)], line[0]);
    }
    if end > left {
        copy_row(&mut row[left..end], &line[(x + left as isize) as usize..][..end - left]);
    }
    if n > end {
        fill(&mut row[end..][..(n - end).next_multiple_of(CHUNK)], line[line.len() - 1]);
    }
}

/// Copies a block in strips of constant width.
#[inline(always)]
fn copy_block<T: Sample>(
    to: &mut [T],
    to_stride: usize,
    from: &[T],
    from_stride: usize,
    w: usize,
    h: usize,
) {
    let mut x = 0;
    macro_rules! strips {
        ($size:literal) => {
            while x + $size <= w {
                for y in 0..h {
                    to[y * to_stride + x..][..$size]
                        .copy_from_slice(&from[y * from_stride + x..][..$size]);
                }
                x += $size;
            }
        };
    }
    strips!(16);
    strips!(8);
    strips!(4);
    strips!(2);
    strips!(1);
}

/// Copies a row of a block, without a call.
#[inline(always)]
fn copy_row<T: Sample>(to: &mut [T], from: &[T]) {
    let n = to.len();
    let from = &from[..n];
    let mut at = 0;
    macro_rules! copy {
        ($repeat:tt $size:literal) => {
            $repeat at + $size <= n {
                to[at..at + $size].copy_from_slice(&from[at..at + $size]);
                at += $size;
            }
        };
    }
    copy!(while 16);
    copy!(if 8);
    copy!(if 4);
    copy!(if 2);
    if at < n {
        to[at] = from[at];
    }
}

/// Filters a block: `N` source values, `step` apart, make one result.
///
/// The step is 1 for the horizontal filter and the row length for the vertical
/// one. `shift` is what the sum has too many bits by.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
fn convolve<T: Lane, S: Sink, const N: usize>(
    src: &[T],
    stride: usize,
    step: usize,
    w: usize,
    h: usize,
    taps: &[i16; N],
    shift: u32,
    sink: &mut S,
) {
    // The filters for quarters of a luma sample have a zero at one end.
    match taps.as_slice() {
        [0, rest @ ..] if N == 8 => {
            let taps: &[i16; 7] = rest.try_into().expect("seven are left");
            let src = &src[step..];
            sums::<T, S, 7, { NEGATIVE_LUMA >> 1 }>(src, stride, step, w, h, taps, shift, sink);
        }
        [rest @ .., 0] if N == 8 => {
            let taps: &[i16; 7] = rest.try_into().expect("seven are left");
            sums::<T, S, 7, NEGATIVE_LUMA>(src, stride, step, w, h, taps, shift, sink);
        }
        _ if N == 8 => sums::<T, S, N, NEGATIVE_LUMA>(src, stride, step, w, h, taps, shift, sink),
        _ => sums::<T, S, N, NEGATIVE_CHROMA>(src, stride, step, w, h, taps, shift, sink),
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
fn sums<T: Lane, S: Sink, const N: usize, const NEGATIVE: u32>(
    src: &[T],
    stride: usize,
    step: usize,
    w: usize,
    h: usize,
    taps: &[i16; N],
    shift: u32,
    sink: &mut S,
) {
    // The last value read, once for the whole block.
    let cols = w.next_multiple_of(GROUP);
    assert!((1..=STRIDE).contains(&w) && h > 0 && sink.holds(w, h));
    assert!((h - 1) * stride + (N - 1) * step + cols <= src.len());
    // Written out, since `map` is not always inlined.
    let mut factors = [Factor::new(0); N];
    let mut splats = [I16x8::splat(0); N];
    for k in 0..N {
        if shift == 0 {
            factors[k] = Factor::new(taps[k]);
        } else {
            splats[k] = I16x8::splat(taps[k]);
        }
    }
    let taps = splats;
    // One of the first two taps is not negative.
    let first = NEGATIVE.trailing_ones() as usize;
    let mut done = 0;
    while shift == 0 && done + 2 * GROUP <= w {
        for y in 0..h {
            // SAFETY: k < N, y < h and done + 16 <= cols, so the assertions
            // cover every index.
            let from = |k: usize| unsafe { I16x8::sixteen(src, y * stride + done + k * step) };
            let mut sum = T::mul2(from(first), factors[first]);
            for k in 0..N {
                if k == first {
                    continue;
                }
                sum = if NEGATIVE >> k & 1 != 0 {
                    T::mul_add2::<true>(sum, from(k), factors[k])
                } else {
                    T::mul_add2::<false>(sum, from(k), factors[k])
                };
            }
            // SAFETY: done + 16 <= w and y < h, and `holds` was asserted.
            unsafe { sink.take2(done, y, sum) };
        }
        done += 2 * GROUP;
    }
    for x in (done..w).step_by(GROUP) {
        let n = (w - x).min(GROUP);
        for y in 0..h {
            let at = |k: usize| y * stride + x + k * step;
            let result = if shift == 0 {
                // SAFETY: k < N, y < h and x + GROUP <= cols, so the
                // assertions cover every index.
                let mut sum = unsafe { I16x8::mul_unchecked(src, at(first), factors[first]) };
                for k in 0..N {
                    if k == first {
                        continue;
                    }
                    // SAFETY: as above.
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
                match shift {
                    6 => sum.shr_narrow_by::<6>(),
                    _ => sum.shr_narrow(shift),
                }
            };
            // SAFETY: x < w and y < h, and `holds` was asserted.
            unsafe { sink.take(x, y, n, result) };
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
    pub fn combine / combine_body / combine_avx2 <T: Sample> (
        scratch: &Scratch,
        used: [bool; 2],
        combine: Combine,
        bit_depth: u32,
        w: usize,
        h: usize,
        dst: &mut [T],
        stride: usize,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn combine_body<T: Sample>(
    scratch: &Scratch,
    used: [bool; 2],
    combine: Combine,
    bit_depth: u32,
    w: usize,
    h: usize,
    dst: &mut [T],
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
            // At most 6 + 7, so one more is less than 16.
            let log2wd = log2_denom + shift1;
            let round = I32x8::splat((o0 + o1 + 1) << log2wd);
            let (w0, w1) = (I16x8::splat(w0 as i16), I16x8::splat(w1 as i16));
            each_group(dst, stride, w, h, |at| {
                let (a, b) = (
                    I16x8::load(eight(&l0[..], at)),
                    I16x8::load(eight(&l1[..], at)),
                );
                // Beyond 16 bits is beyond any sample.
                round.add_products(a, w0, b, w1).shr_saturate(log2wd + 1).clamp(0, max as i16)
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
            let (weight, offset) = (I16x8::splat(weight as i16), I16x8::splat(offset as i16));
            each_group(dst, stride, w, h, |at| {
                let a = I16x8::load(eight(&single[..], at));
                let scaled = I32x8::zero().add_product(a, weight).round_shr_saturate(log2wd);
                scaled.saturating_add(offset).clamp(0, max as i16)
            });
        }
    }
}

/// Writes `f(at)` to every group of columns, where `at` is the position of the
/// group in a [`Block`].
#[inline(always)]
#[allow(unsafe_code)]
fn each_group<T: Sample>(dst: &mut [T], stride: usize, w: usize, h: usize, f: impl Fn(usize) -> I16x8) {
    assert!(h > 0 && h <= STRIDE && w <= STRIDE && (h - 1) * stride + w <= dst.len());
    let whole = w / GROUP * GROUP;
    for y in 0..h {
        for x in (0..whole).step_by(GROUP) {
            // SAFETY: y < h and x + GROUP <= w, which the assertion covers.
            unsafe { f(y * STRIDE + x).store_samples_unchecked(dst, y * stride + x) };
        }
        if whole < w {
            let mut last = [T::default(); GROUP];
            T::store(f(y * STRIDE + whole), &mut last);
            for (d, v) in dst[y * stride + whole..][..w - whole].iter_mut().zip(last) {
                *d = v;
            }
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

    /// Compares a block with [`reference`], for all targets.
    fn check<T: Predicted>(
        source: Source<T>,
        plane: &Plane,
        bd: u32,
        at: Position,
        (w, h): (usize, usize),
        chroma: bool,
        scratch: &mut Scratch,
    ) {
        let max = (1 << bd) - 1;
        // Larger than the block, to see what is written outside of it.
        let stride = w + 3;
        for target in [Target::Keep(1), Target::Put, Target::Average] {
            let mut dst = vec![T::narrow(77); stride * (h + 1)];
            for (i, v) in scratch.lists[0].iter_mut().enumerate() {
                *v = ((i * 7919) % 20_000) as i16 - 2_000;
            }
            filter(source, bd, at, (w, h), chroma, scratch, target, &mut dst, stride);
            for (i, &got) in dst.iter().enumerate() {
                let (r, c) = (i / stride, i % stride);
                if target == Target::Keep(1) || r >= h || c >= w {
                    assert_eq!(got.wide(), 77, "written outside the block");
                    continue;
                }
                let sample = reference(plane, bd, at, c, r, chroma);
                let first = scratch.lists[0][r * STRIDE + c] as i32;
                let want = match target {
                    Target::Put => (sample + (1 << (13 - bd))) >> (14 - bd),
                    _ => (sample + first + (1 << (14 - bd))) >> (15 - bd),
                };
                let place = format!("{target:?} bd {bd} {chroma} {w}x{h} ({c},{r})");
                assert_eq!(got.wide() as i32, want.clamp(0, max), "{place}");
            }
            for r in 0..h {
                for c in 0..w {
                    if target == Target::Keep(1) {
                        let got = scratch.lists[1][r * STRIDE + c] as i32;
                        assert_eq!(got, reference(plane, bd, at, c, r, chroma), "{w}x{h} ({c},{r})");
                    }
                }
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
                        for (w, h) in [(2, 4), (4, 8), (12, 16), (8, 8), (6, 5)] {
                            let source = Source {
                                data: &plane.data[..],
                                top: 0,
                                width: 40,
                                height: 24,
                            };
                            check(source, &plane, bd, at, (w, h), chroma, &mut scratch);
                            if bd == 8 {
                                let bytes: Vec<u8> = plane.data.iter().map(|&v| v as u8).collect();
                                let source = Source { data: &bytes[..], top: 0, width: 40, height: 24 };
                                check(source, &plane, bd, at, (w, h), chroma, &mut scratch);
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
