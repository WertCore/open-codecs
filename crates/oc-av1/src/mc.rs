//! Motion compensation kernels (sections 7.11.3.4 and 7.11.3.11 to 14) for
//! references of the frame's own size.
//!
//! The specification filters in 32 bits. All its filter taps are even, so
//! half of each is used with a shift of one less, and then 8-bit samples need
//! only 16-bit sums across, and 16-bit factors down. Kernels work on groups
//! of eight columns and are written once, on the vectors of [`crate::simd`].

use crate::simd::{halves, halves_mut, with_avx2, Factor, I16x8, I32x8, Lane, Pixel, U8x16};
use crate::tables::{SUBPEL_FILTERS, WARPED_FILTERS};

const GROUP: usize = 8;
/// Row length of the intermediate blocks: the widest prediction.
pub const STRIDE: usize = 128;
/// Rows and columns around a block that the longest filter reads.
const EXTRA: usize = 7;
const EDGE_STRIDE: usize = STRIDE + EXTRA + GROUP;

/// Intermediate predictions are stored less this value, which makes the range
/// of high bit depths, -20588 to 33823, fit 16 bits.
pub const BIAS: i32 = 8192;

/// One prediction before the two of a compound are combined.
pub type Block = [i16; STRIDE * STRIDE];
/// Blending weights of a block, 0 to 64.
pub type Mask = [u8; STRIDE * STRIDE];

/// Half of each tap of `Subpel_Filters`.
const HALF_TAPS: [[[i16; 8]; 16]; 6] = {
    let mut out = [[[0; 8]; 16]; 6];
    let mut i = 0;
    while i < 6 * 16 * 8 {
        let tap = SUBPEL_FILTERS[i / 128][i / 8 % 16][i % 8];
        assert!(tap % 2 == 0);
        out[i / 128][i / 8 % 16][i % 8] = (tap / 2) as i16;
        i += 1;
    }
    out
};

/// Whether the signs of a filter's taps alternate towards both ends. If not,
/// only the second one from each end can be negative.
const fn alternates(taps: &[i16; 8]) -> bool {
    let negative = taps[0] < 0 || taps[2] < 0 || taps[5] < 0 || taps[7] < 0;
    let sign = if negative { -1 } else { 1 };
    assert!(
        taps[0] * sign >= 0 && taps[2] * sign >= 0 && taps[5] * sign >= 0 && taps[7] * sign >= 0
    );
    assert!(taps[3] >= 0 && taps[4] >= 0 && (!negative || taps[1] >= 0 && taps[6] >= 0));
    negative
}

/// [`alternates`] for every filter.
static ALTERNATES: [[bool; 16]; 6] = {
    let mut out = [[false; 16]; 6];
    let mut i = 0;
    while i < 6 * 16 {
        out[i / 16][i % 16] = alternates(&HALF_TAPS[i / 16][i % 16]);
        i += 1;
    }
    out
};

/// Buffers reused from block to block.
pub struct Scratch<P> {
    /// The two predictions of a compound block.
    pub lists: [Box<Block>; 2],
    pub mask: Box<Mask>,
    /// Rows between the horizontal and the vertical filter.
    rows: Box<[i16; STRIDE * (STRIDE + EXTRA)]>,
    /// Source samples of a block that reaches past the reference.
    pub edge: Box<[P; WARP_EDGE]>,
}

impl<P: Pixel> Default for Scratch<P> {
    fn default() -> Self {
        Scratch {
            lists: [
                Box::new([0; STRIDE * STRIDE]),
                Box::new([0; STRIDE * STRIDE]),
            ],
            mask: Box::new([0; STRIDE * STRIDE]),
            rows: Box::new([0; STRIDE * (STRIDE + EXTRA)]),
            edge: Box::new([P::default(); EDGE_STRIDE * (STRIDE + EXTRA)]),
        }
    }
}

/// A plane to predict from. Positions outside of it repeat its border.
#[derive(Clone, Copy)]
pub struct Source<'a, P> {
    /// The rows that are needed, from row `first` of the plane on.
    pub samples: &'a [P],
    pub first: usize,
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

/// What to fetch: position in sixteenths of a sample, size, and the filter
/// (a row of `Subpel_Filters`) for each direction.
#[derive(Clone, Copy)]
pub struct Fetch {
    pub x: i32,
    pub y: i32,
    pub w: usize,
    pub h: usize,
    pub filter_x: usize,
    pub filter_y: usize,
    pub bit_depth: u32,
}

/// Samples of a plane to write to.
pub struct Target<'a, P> {
    pub samples: &'a mut [P],
    pub stride: usize,
}

with_avx2! {
    /// Predicts a block from one reference.
    pub fn put<P: Pixel> / put_body / put_avx2 (
        source: Source<P>,
        fetch: Fetch,
        scratch: &mut Scratch<P>,
        target: Target<P>,
    )
}

with_avx2! {
    /// Predicts one half of a compound block into `scratch.lists[list]`.
    pub fn prepare<P: Pixel> / prepare_body / prepare_avx2 (
        source: Source<P>,
        fetch: Fetch,
        scratch: &mut Scratch<P>,
        list: usize,
    )
}

/// The samples of a prediction from a whole position inside of the plane.
#[inline(always)]
fn whole<'a, P: Pixel>(source: &Source<'a, P>, fetch: &Fetch) -> Option<&'a [P]> {
    let (x, y) = (fetch.x >> 4, fetch.y >> 4);
    let inside = (fetch.x | fetch.y) & 15 == 0
        && x >= 0
        && y >= 0
        && x as usize + fetch.w <= source.width
        && y as usize + fetch.h <= source.height;
    inside.then(|| &source.samples[(y as usize - source.first) * source.stride + x as usize..])
}

#[inline(always)]
fn put_body<P: Pixel>(
    source: Source<P>,
    fetch: Fetch,
    scratch: &mut Scratch<P>,
    target: Target<P>,
) {
    let Fetch {
        w, h, bit_depth, ..
    } = fetch;
    if let Some(samples) = whole(&source, &fetch) {
        let rows = target
            .samples
            .chunks_mut(target.stride)
            .zip(samples.chunks(source.stride));
        for (to, from) in rows.take(h) {
            to[..w].copy_from_slice(&from[..w]);
        }
        return;
    }
    let max = ((1 << bit_depth) - 1) as i16;
    let Scratch { rows, edge, .. } = scratch;
    filter::<P, true>(source, fetch, rows, edge, h, ToPlane { target, w, max });
}

#[inline(always)]
fn prepare_body<P: Pixel>(source: Source<P>, fetch: Fetch, scratch: &mut Scratch<P>, list: usize) {
    let Scratch {
        rows, edge, lists, ..
    } = scratch;
    let out = &mut *lists[list];
    if let Some(samples) = whole(&source, &fetch) {
        let up = post_round(fetch.bit_depth);
        for (to, from) in out
            .chunks_exact_mut(STRIDE)
            .zip(samples.chunks(source.stride))
            .take(fetch.h)
        {
            for (to, from) in to[..fetch.w].iter_mut().zip(&from[..fetch.w]) {
                *to = ((from.get() << up) - BIAS) as i16;
            }
        }
        return;
    }
    filter::<P, false>(source, fetch, rows, edge, fetch.h, ToRows(&mut out[..]));
}

/// Takes the output of a filter, eight or sixteen columns at a time.
trait Sink {
    fn group(&mut self, y: usize, x: usize, v: I16x8);
    fn groups(&mut self, y: usize, x: usize, v: [I16x8; 2]);
}

/// Rows of 16-bit values, `STRIDE` apart.
struct ToRows<'a>(&'a mut [i16]);

impl Sink for ToRows<'_> {
    #[inline(always)]
    fn group(&mut self, y: usize, x: usize, v: I16x8) {
        v.store(first(&mut self.0[y * STRIDE + x..]));
    }

    #[inline(always)]
    fn groups(&mut self, y: usize, x: usize, v: [I16x8; 2]) {
        let to: &mut [i16; 16] = (&mut self.0[y * STRIDE + x..][..16])
            .try_into()
            .expect("two groups");
        let [lo, hi] = halves_mut(to);
        v[0].store(lo);
        v[1].store(hi);
    }
}

/// Samples, clipped, in blocks of `w` columns.
struct ToPlane<'a, P> {
    target: Target<'a, P>,
    w: usize,
    max: i16,
}

impl<P: Pixel> Sink for ToPlane<'_, P> {
    #[inline(always)]
    fn group(&mut self, y: usize, x: usize, v: I16x8) {
        let line = &mut self.target.samples[y * self.target.stride + x..];
        store_group(v, self.max, &mut line[..(self.w - x).min(GROUP)]);
    }

    #[inline(always)]
    fn groups(&mut self, y: usize, x: usize, v: [I16x8; 2]) {
        let line = &mut self.target.samples[y * self.target.stride + x..];
        match <&mut [P; 16]>::try_from(&mut line[..(self.w - x).min(16)]) {
            Ok(line) => P::store_both_clipped(v, self.max, line),
            Err(_) => {
                self.group(y, x, v[0]);
                self.group(y, x + GROUP, v[1]);
            }
        }
    }
}

/// Applies `f` to what goes to another sink.
struct Then<'a, S, F>(&'a mut S, F);

impl<S: Sink, F: Fn(I16x8) -> I16x8> Sink for Then<'_, S, F> {
    #[inline(always)]
    fn group(&mut self, y: usize, x: usize, v: I16x8) {
        self.0.group(y, x, (self.1)(v));
    }

    #[inline(always)]
    fn groups(&mut self, y: usize, x: usize, v: [I16x8; 2]) {
        self.0.groups(y, x, [(self.1)(v[0]), (self.1)(v[1])]);
    }
}

/// Stores as many of the lanes as `line` has room for, clipped.
#[inline(always)]
fn store_group<P: Pixel>(v: I16x8, max: i16, line: &mut [P]) {
    if let Ok(line) = line.try_into() {
        P::store_clipped(v, max, line);
    } else {
        let mut group = [P::default(); GROUP];
        P::store_clipped(v, max, &mut group);
        line.copy_from_slice(&group[..line.len()]);
    }
}

#[inline(always)]
fn first<T>(line: &mut [T]) -> &mut [T; GROUP] {
    (&mut line[..GROUP]).try_into().expect("a whole group")
}

/// Sixteen values from `at` on, as an array.
#[inline(always)]
fn sixteen<T>(row: &[T], at: usize) -> &[T; 16] {
    row[at..at + 16].try_into().expect("the length is constant")
}

/// Eight values from `at` on, as an array.
#[inline(always)]
fn eight<T>(row: &[T], at: usize) -> &[T; GROUP] {
    row[at..at + GROUP]
        .try_into()
        .expect("the length is constant")
}

/// Runs the filters and hands every group of eight columns to `store`:
/// finished samples that are not yet clipped if `PUT`, else intermediate ones.
#[inline(always)]
fn filter<P: Pixel, const PUT: bool>(
    source: Source<P>,
    fetch: Fetch,
    rows: &mut [i16; STRIDE * (STRIDE + EXTRA)],
    edge: &mut [P; EDGE_STRIDE * (STRIDE + EXTRA)],
    h: usize,
    store: impl Sink,
) {
    // Constant shifts and widths let the compiler use shorter instructions.
    match fetch.bit_depth {
        8 => filter_depth::<P, PUT, false, false>(source, fetch, rows, edge, h, store),
        12 => filter_depth::<P, PUT, true, true>(source, fetch, rows, edge, h, store),
        _ => filter_depth::<P, PUT, true, false>(source, fetch, rows, edge, h, store),
    }
}

#[inline(always)]
fn filter_depth<P: Pixel, const PUT: bool, const HIGH: bool, const TWELVE: bool>(
    source: Source<P>,
    fetch: Fetch,
    rows: &mut [i16; STRIDE * (STRIDE + EXTRA)],
    edge: &mut [P; EDGE_STRIDE * (STRIDE + EXTRA)],
    h: usize,
    mut store: impl Sink,
) {
    let (fx, fy) = ((fetch.x & 15) as usize, (fetch.y & 15) as usize);
    let (tx, ty) = (
        &HALF_TAPS[fetch.filter_x][fx],
        &HALF_TAPS[fetch.filter_y][fy],
    );
    let (nx, ny) = (length(tx, fx), length(ty, fy));
    let (alt_x, alt_y) = (
        ALTERNATES[fetch.filter_x][fx],
        ALTERNATES[fetch.filter_y][fy],
    );
    // Whole groups are read, so up to seven columns more than the block has.
    let cols = fetch.w.next_multiple_of(GROUP);
    let (total_w, total_h) = (cols + nx - 1, h + ny - 1);
    let x = (fetch.x >> 4) as isize - (nx as isize / 2 - (nx > 1) as isize);
    let y = (fetch.y >> 4) as isize - (ny as isize / 2 - (ny > 1) as isize);
    let (src, stride) = window(&source, x, y, total_w, total_h, edge);

    // InterRound0 less one for the halved taps; then InterRound1 less one, for
    // filters in both directions.
    let shift_x = if TWELVE { 4 } else { 2 };
    let shift_xy = if !PUT {
        6
    } else if TWELVE {
        8
    } else {
        10
    };
    // What is left to shift after a filter across only or down only, or none.
    let up = if TWELVE { 2 } else { 4 };
    let shift_y = if PUT { 6 } else { 6 - up };
    let bias = if PUT { 0 } else { BIAS as i16 };

    let sample = |line: &[P], at: usize| P::load(eight(line, at));
    match (nx, ny) {
        (1, 1) => {
            for r in 0..h {
                let line = &src[r * stride..][..cols];
                for c in (0..cols).step_by(GROUP) {
                    let s = sample(line, c);
                    let v = if PUT {
                        s
                    } else {
                        I16x8::splat(-bias).mul_add(s, 1 << up)
                    };
                    store.group(r, c, v);
                }
            }
        }
        (_, 1) => {
            let finish = |v: I16x8| {
                if PUT {
                    v.round_shr(up)
                } else {
                    v.saturating_add(I16x8::splat(-bias))
                }
            };
            across::<P, HIGH>(
                src,
                stride,
                cols,
                h,
                tx,
                nx,
                alt_x,
                shift_x,
                &mut Then(&mut store, finish),
            );
        }
        (1, _) => {
            let row = |r: usize| &src[r * stride..][..cols];
            if HIGH {
                down::<P, false>(ny, ty, alt_y, h, cols, shift_y, bias, row, &mut store);
            } else {
                down::<P, true>(ny, ty, alt_y, h, cols, shift_y, bias, row, &mut store);
            }
        }
        _ => {
            across::<P, HIGH>(
                src,
                stride,
                cols,
                total_h,
                tx,
                nx,
                alt_x,
                shift_x,
                &mut ToRows(&mut rows[..]),
            );
            let row = |r: usize| &rows[r * STRIDE..][..cols];
            down::<i16, false>(ny, ty, alt_y, h, cols, shift_xy, bias, row, &mut store);
        }
    }
}

/// How many taps in the middle of a filter are used: 1, 4, 6 or 8.
#[inline(always)]
fn length(taps: &[i16; 8], fraction: usize) -> usize {
    match (fraction, taps[0] | taps[7], taps[1] | taps[6]) {
        (0, ..) => 1,
        (_, 0, 0) => 4,
        (_, 0, _) => 6,
        _ => 8,
    }
}

/// The samples of a window, from the plane itself if it lies inside.
#[inline(always)]
fn window<'a, P: Pixel>(
    source: &Source<'a, P>,
    x: isize,
    y: isize,
    w: usize,
    h: usize,
    edge: &'a mut [P; EDGE_STRIDE * (STRIDE + EXTRA)],
) -> (&'a [P], usize) {
    let inside =
        x >= 0 && y >= 0 && x as usize + w <= source.width && y as usize + h <= source.height;
    if inside {
        return (
            &source.samples[(y as usize - source.first) * source.stride + x as usize..],
            source.stride,
        );
    }
    for (r, row) in edge.chunks_exact_mut(EDGE_STRIDE).take(h).enumerate() {
        let from = (y + r as isize).clamp(0, source.height as isize - 1) as usize;
        let line = &source.samples[(from - source.first) * source.stride..];
        pad_row(&mut row[..w], &line[..source.width], x);
    }
    (&edge[..], EDGE_STRIDE)
}

/// Copies `line[x..]` into `row`, repeating the first and last sample of the
/// line for positions outside of it.
fn pad_row<P: Pixel>(row: &mut [P], line: &[P], x: isize) {
    let (n, width) = (row.len() as isize, line.len() as isize);
    let left = (-x).clamp(0, n) as usize;
    let end = ((width - x).clamp(0, n) as usize).max(left);
    row[..left].fill(line[0]);
    if end > left {
        let from = (x + left as isize) as usize;
        row[left..end].copy_from_slice(&line[from..from + end - left]);
    }
    row[end..].fill(line[line.len() - 1]);
}

/// Sum of products modulo 2^16. With 8-bit samples nothing leaves 16 bits:
/// the positive halved taps of a filter add up to 92 at most. `ALT` is
/// [`alternates`] of the filter: with the signs known, bytes can be
/// multiplied without widening them first.
#[inline(always)]
fn sum_narrow<'a, T: Lane + 'a, const N: usize, const ALT: bool>(
    start: I16x8,
    taps: &[Factor; N],
    samples: impl Fn(usize) -> &'a [T; GROUP],
) -> I16x8 {
    let mut sum = start;
    for k in 0..N {
        sum = match (8 - N) / 2 + k {
            0 | 2 | 5 | 7 if ALT => T::add_product::<true>(sum, samples(k), taps[k]),
            1 | 6 if !ALT => sum.mul_add(T::load(samples(k)), taps[k].value()),
            _ => T::add_product::<false>(sum, samples(k), taps[k]),
        };
    }
    sum
}

/// [`sum_narrow`] for sixteen columns.
#[inline(always)]
fn sums_narrow<'a, T: Lane + 'a, const N: usize, const ALT: bool>(
    start: [I16x8; 2],
    taps: &[Factor; N],
    samples: impl Fn(usize) -> &'a [T; 16],
) -> [I16x8; 2] {
    let mut sum = start;
    for k in 0..N {
        sum = match (8 - N) / 2 + k {
            0 | 2 | 5 | 7 if ALT => T::add_products::<true>(sum, samples(k), taps[k]),
            1 | 6 if !ALT => {
                let [lo, hi] = halves(samples(k));
                [
                    sum[0].mul_add(T::load(lo), taps[k].value()),
                    sum[1].mul_add(T::load(hi), taps[k].value()),
                ]
            }
            _ => T::add_products::<false>(sum, samples(k), taps[k]),
        };
    }
    sum
}

/// `Round2(sum, shift) - bias`.
#[inline(always)]
fn wide<const N: usize>(
    taps: &[i16; N],
    shift: u32,
    bias: i16,
    sample: impl Fn(usize) -> I16x8,
) -> I16x8 {
    let mut sum = I32x8::splat((1 << (shift - 1)) - ((bias as i32) << shift));
    for k in (0..N).step_by(2) {
        sum = sum.add_products(sample(k), taps[k], sample(k + 1), taps[k + 1]);
    }
    sum.shr_narrow(shift)
}

fn middle<const N: usize>(taps: &[i16; 8]) -> [i16; N] {
    std::array::from_fn(|i| taps[(8 - N) / 2 + i])
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn across<P: Pixel, const HIGH: bool>(
    src: &[P],
    stride: usize,
    cols: usize,
    h: usize,
    taps: &[i16; 8],
    n: usize,
    alt: bool,
    shift: u32,
    store: &mut impl Sink,
) {
    // The signs only matter where bytes are multiplied.
    match (n, alt && !HIGH) {
        (4, true) => {
            across_taps::<P, HIGH, 4, true>(src, stride, cols, h, &middle(taps), shift, store)
        }
        (4, _) => {
            across_taps::<P, HIGH, 4, false>(src, stride, cols, h, &middle(taps), shift, store)
        }
        (6, true) => {
            across_taps::<P, HIGH, 6, true>(src, stride, cols, h, &middle(taps), shift, store)
        }
        (6, _) => {
            across_taps::<P, HIGH, 6, false>(src, stride, cols, h, &middle(taps), shift, store)
        }
        (_, true) => across_taps::<P, HIGH, 8, true>(src, stride, cols, h, taps, shift, store),
        (_, _) => across_taps::<P, HIGH, 8, false>(src, stride, cols, h, taps, shift, store),
    }
}

#[inline(always)]
fn across_taps<P: Pixel, const HIGH: bool, const N: usize, const ALT: bool>(
    src: &[P],
    stride: usize,
    cols: usize,
    h: usize,
    taps: &[i16; N],
    shift: u32,
    store: &mut impl Sink,
) {
    // In registers, or they would be loaded again after every store.
    let factors = taps.map(Factor::new);
    let taps = &{ *taps };
    for r in 0..h {
        let line = &src[r * stride..][..cols + N - 1];
        let mut c = 0;
        while !HIGH && c + 16 <= cols {
            let window = &line[c..c + 16 + N - 1];
            let half = [I16x8::splat(1 << (shift - 1)); 2];
            let sums = sums_narrow::<P, N, ALT>(half, &factors, |k| sixteen(window, k));
            store.groups(r, c, sums.map(|v| v.shr(shift)));
            c += 16;
        }
        while c < cols {
            let window = &line[c..c + GROUP + N - 1];
            let v = if HIGH {
                wide(taps, shift, 0, |k| P::load(eight(window, k)))
            } else {
                let half = I16x8::splat(1 << (shift - 1));
                sum_narrow::<P, N, ALT>(half, &factors, |k| eight(window, k)).shr(shift)
            };
            store.group(r, c, v);
            c += GROUP;
        }
    }
}

/// Filters groups of columns down. `row(r)` is a row of the source, and row
/// `r` of the output takes rows `r` to `r + n - 1`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn down<'a, T: Lane + 'a, const NARROW: bool>(
    n: usize,
    taps: &[i16; 8],
    alt: bool,
    h: usize,
    cols: usize,
    shift: u32,
    bias: i16,
    row: impl Fn(usize) -> &'a [T],
    store: &mut impl Sink,
) {
    match (n, alt && NARROW) {
        (4, true) => {
            down_taps::<T, NARROW, 4, true>(&middle(taps), h, cols, shift, bias, row, store)
        }
        (4, _) => down_taps::<T, NARROW, 4, false>(&middle(taps), h, cols, shift, bias, row, store),
        (6, true) => {
            down_taps::<T, NARROW, 6, true>(&middle(taps), h, cols, shift, bias, row, store)
        }
        (6, _) => down_taps::<T, NARROW, 6, false>(&middle(taps), h, cols, shift, bias, row, store),
        (_, true) => down_taps::<T, NARROW, 8, true>(taps, h, cols, shift, bias, row, store),
        (_, _) => down_taps::<T, NARROW, 8, false>(taps, h, cols, shift, bias, row, store),
    }
}

#[inline(always)]
fn down_taps<'a, T: Lane + 'a, const NARROW: bool, const N: usize, const ALT: bool>(
    taps: &[i16; N],
    h: usize,
    cols: usize,
    shift: u32,
    bias: i16,
    row: impl Fn(usize) -> &'a [T],
    store: &mut impl Sink,
) {
    // In registers, or they would be loaded again after every store.
    let factors = taps.map(Factor::new);
    let taps = &{ *taps };
    for r in 0..h {
        let lines: [&[T]; N] = std::array::from_fn(|k| row(r + k));
        let mut c = 0;
        while c + 16 <= cols {
            let v = if NARROW {
                let half = [I16x8::splat(1 << (shift - 1)); 2];
                let sums = sums_narrow::<T, N, ALT>(half, &factors, |k| sixteen(lines[k], c));
                sums.map(|v| v.shr(shift).saturating_add(I16x8::splat(-bias)))
            } else {
                let rows: [[&[T; GROUP]; 2]; N] =
                    std::array::from_fn(|k| halves(sixteen(lines[k], c)));
                [0, 1].map(|half| wide(taps, shift, bias, |k| T::load(rows[k][half])))
            };
            store.groups(r, c, v);
            c += 16;
        }
        if c < cols {
            let v = if NARROW {
                let half = I16x8::splat(1 << (shift - 1));
                let sum = sum_narrow::<T, N, ALT>(half, &factors, |k| eight(lines[k], c));
                sum.shr(shift).saturating_add(I16x8::splat(-bias))
            } else {
                wide(taps, shift, bias, |k| T::load(eight(lines[k], c)))
            };
            store.group(r, c, v);
        }
    }
}

/// `InterPostRound`.
fn post_round(bit_depth: u32) -> u32 {
    if bit_depth == 12 {
        2
    } else {
        4
    }
}

/// Writes `f(at)`, clipped, to every group of columns of a block; `at` is the position of the group in a [`Block`].
#[inline(always)]
fn each_group<P: Pixel>(
    target: Target<P>,
    w: usize,
    h: usize,
    max: i16,
    f: impl Fn(usize) -> I16x8,
) {
    for y in 0..h {
        let line = &mut target.samples[y * target.stride..][..w];
        for (g, d) in line.chunks_mut(GROUP).enumerate() {
            store_group(f(y * STRIDE + g * GROUP), max, d);
        }
    }
}

/// Rows of a plane of `height` rows that [`put`] and [`prepare`] may read.
pub fn rows_needed(y: i32, h: usize, height: usize) -> std::ops::Range<usize> {
    let (from, to) = if y & 15 == 0 { (0, 0) } else { (3, 4) };
    let clamp = |row: i32| row.clamp(0, height as i32 - 1) as usize;
    clamp((y >> 4) - from)..clamp((y >> 4) + h as i32 - 1 + to) + 1
}

/// `Warped_Filters`.
static WARP_TAPS: [[i16; 8]; 193] = {
    let mut out = [[0; 8]; 193];
    let mut i = 0;
    while i < 193 * 8 {
        out[i / 8][i % 8] = WARPED_FILTERS[i / 8][i % 8] as i16;
        i += 1;
    }
    out
};

/// Rows of a plane that [`warp`] reads for a block that ends up around row
/// `y4`.
pub fn warp_rows_needed(y4: [i64; 2], height: usize) -> std::ops::Range<usize> {
    let clamp = |row: i64| row.clamp(0, height as i64 - 1) as usize;
    clamp(y4[0].min(y4[1]) - 7)..clamp(y4[0].max(y4[1]) + 7) + 1
}

with_avx2! {
    /// Block warp process (section 7.11.3.5) for 8x8 samples. `position` is
    /// that of their centre in the source, with 16 fractional bits. The
    /// result is rounded by `InterRound1` and not clipped.
    pub fn warp<P: Pixel> / warp_body / warp_avx2 (
        source: Source<P>,
        position: [i64; 2],
        shear: [i32; 4],
        bit_depth: u32,
        compound: bool,
        edge: &mut [P; WARP_EDGE],
        out: &mut [i32; 64],
    )
}

/// Room for the samples around a warped block.
pub const WARP_EDGE: usize = EDGE_STRIDE * (STRIDE + EXTRA);

#[inline(always)]
fn warp_body<P: Pixel>(
    source: Source<P>,
    position: [i64; 2],
    shear: [i32; 4],
    bit_depth: u32,
    compound: bool,
    edge: &mut [P; WARP_EDGE],
    out: &mut [i32; 64],
) {
    let [alpha, beta, gamma, delta] = shear;
    let round0 = if bit_depth == 12 { 5 } else { 3 };
    let round1 = if compound {
        7
    } else if bit_depth == 12 {
        9
    } else {
        11
    };
    let whole = |v: i64| (v >> 16) as isize;
    let part = |v: i64| (v & 0xffff) as i32;
    let (x4, y4) = (whole(position[0]), whole(position[1]));
    let (sx4, sy4) = (part(position[0]), part(position[1]));
    let (src, stride) = window(&source, x4 - 7, y4 - 7, 15, 15, edge);
    let taps = |s: i32| &WARP_TAPS[(((s + 512) >> 10) + 64).clamp(0, 192) as usize];
    // Turned, so that the vertical filter reads runs as well.
    let mut middle = [[0i16; 15]; 8];
    for r in 0..15 {
        let line = &src[r * stride..][..15];
        let start = sx4 + beta * (r as i32 - 7);
        for (c, middle) in middle.iter_mut().enumerate() {
            let taps = taps(start + alpha * (c as i32 - 4));
            let sum: i32 = taps
                .iter()
                .zip(&line[c..c + 8])
                .map(|(&t, p)| t as i32 * p.get())
                .sum();
            middle[r] = ((sum + (1 << (round0 - 1))) >> round0) as i16;
        }
    }
    for (r, out) in out.chunks_exact_mut(8).enumerate() {
        let start = sy4 + delta * (r as i32 - 4);
        for (c, (out, middle)) in out.iter_mut().zip(&middle).enumerate() {
            let taps = taps(start + gamma * (c as i32 - 4));
            let sum: i32 = taps
                .iter()
                .zip(&middle[r..r + 8])
                .map(|(&t, &v)| t as i32 * v as i32)
                .sum();
            *out = (sum + (1 << (round1 - 1))) >> round1;
        }
    }
}

with_avx2! {
    /// Weighs two predictions by `weights`, which add up to 16, or equally.
    pub fn combine<P: Pixel> / combine_body / combine_avx2 (
        lists: &[Box<Block>; 2],
        weights: Option<[i16; 2]>,
        bit_depth: u32,
        w: usize,
        h: usize,
        target: Target<P>,
    )
}

#[inline(always)]
fn combine_body<P: Pixel>(
    lists: &[Box<Block>; 2],
    weights: Option<[i16; 2]>,
    bit_depth: u32,
    w: usize,
    h: usize,
    target: Target<P>,
) {
    let max = ((1 << bit_depth) - 1) as i16;
    let (a, b) = (&lists[0][..], &lists[1][..]);
    if let Some([wa, wb]) = weights {
        let shift = 4 + post_round(bit_depth);
        let start = I32x8::splat((1 << (shift - 1)) + 16 * BIAS);
        each_group(target, w, h, max, |at| {
            let (a, b) = (I16x8::load(eight(a, at)), I16x8::load(eight(b, at)));
            start.add_products(a, wa, b, wb).shr_narrow(shift)
        });
        return;
    }
    if w >= 16 && w % 16 == 0 && P::bytes(target.samples).is_some() {
        // Sums of two predictions less their bias leave room for adding it
        // back: 8-bit samples come to less than 10000 each.
        let bias = I16x8::splat((2 * BIAS) as i16);
        let stride = target.stride;
        let samples = P::bytes(target.samples).unwrap_or(&mut []);
        for (y, line) in samples.chunks_mut(stride).take(h).enumerate() {
            let (a, b) = (&a[y * STRIDE..][..w], &b[y * STRIDE..][..w]);
            for ((d, a), b) in line[..w]
                .chunks_exact_mut(16)
                .zip(a.chunks_exact(16))
                .zip(b.chunks_exact(16))
            {
                let (a, b) = (halves(sixteen(a, 0)), halves(sixteen(b, 0)));
                let sum = [0, 1].map(|k| I16x8::load(a[k]).add(I16x8::load(b[k])).add(bias));
                U8x16::narrow_round_shr5(sum).store(d.try_into().expect("sixteen samples"));
            }
        }
        return;
    }
    let shift = 1 + post_round(bit_depth);
    let bias = I16x8::splat(((2 * BIAS) >> shift) as i16);
    // Sums that saturate are beyond the range of samples in any case.
    each_group(target, w, h, max, |at| {
        let (a, b) = (I16x8::load(eight(a, at)), I16x8::load(eight(b, at)));
        a.saturating_add(b).round_shr(shift).saturating_add(bias)
    });
}

with_avx2! {
    /// Blends two predictions; `mask` weighs the first.
    pub fn combine_masked<P: Pixel> / masked_body / masked_avx2 (
        lists: &[Box<Block>; 2],
        mask: &Mask,
        bit_depth: u32,
        w: usize,
        h: usize,
        target: Target<P>,
    )
}

#[inline(always)]
fn masked_body<P: Pixel>(
    lists: &[Box<Block>; 2],
    mask: &Mask,
    bit_depth: u32,
    w: usize,
    h: usize,
    target: Target<P>,
) {
    let max = ((1 << bit_depth) - 1) as i16;
    let shift = 6 + post_round(bit_depth);
    let start = I32x8::splat((1 << (shift - 1)) + 64 * BIAS);
    each_group(target, w, h, max, |at| {
        let (a, b) = (
            I16x8::load(eight(&lists[0][..], at)),
            I16x8::load(eight(&lists[1][..], at)),
        );
        let m = I16x8::load_u8(eight(&mask[..], at));
        let rest = I16x8::splat(64).mul_add(m, -1);
        start.add_lanes(a, m, b, rest).shr_narrow(shift)
    });
}

with_avx2! {
    /// Difference weight mask process (section 7.11.3.12).
    pub fn difference_mask / difference_mask_body / difference_mask_avx2 (
        lists: &[Box<Block>; 2],
        inverse: bool,
        bit_depth: u32,
        w: usize,
        h: usize,
        mask: &mut Mask,
    )
}

#[inline(always)]
fn difference_mask_body(
    lists: &[Box<Block>; 2],
    inverse: bool,
    bit_depth: u32,
    w: usize,
    h: usize,
    mask: &mut Mask,
) {
    let shift = bit_depth - 8 + post_round(bit_depth);
    let half = 1 << (shift - 1);
    let rows = lists[0]
        .chunks_exact(STRIDE)
        .zip(lists[1].chunks_exact(STRIDE));
    for (out, (a, b)) in mask.chunks_exact_mut(STRIDE).zip(rows).take(h) {
        for ((m, &a), &b) in out[..w].iter_mut().zip(&a[..w]).zip(&b[..w]) {
            let difference = (a as i32 - b as i32).abs();
            let weight = (38 + (((difference + half) >> shift) >> 4)).min(64);
            *m = if inverse { 64 - weight } else { weight } as u8;
        }
    }
}

/// Weights for subsampled chroma: the mean of the luma weights. `mask` is
/// replaced, which works because a weight is written after it is last read.
pub fn subsample_mask(mask: &mut Mask, suby: usize, w: usize, h: usize) {
    for y in 0..h {
        let (upper, lower) = ((y << suby) * STRIDE, ((y << suby) + suby) * STRIDE);
        for x in 0..w {
            let two = |row: usize| mask[row + 2 * x] as u32 + mask[row + 2 * x + 1] as u32;
            mask[y * STRIDE + x] = ((two(upper) + two(lower) + 2) >> 2) as u8;
        }
    }
}

with_avx2! {
    /// Blends `other`, whose rows are `STRIDE` apart, over the target:
    /// `mask` weighs `other`.
    pub fn blend<P: Pixel> / blend_body / blend_avx2 (
        other: &[P],
        mask: &Mask,
        w: usize,
        h: usize,
        target: Target<P>,
    )
}

#[inline(always)]
fn blend_body<P: Pixel>(other: &[P], mask: &Mask, w: usize, h: usize, target: Target<P>) {
    let rows = other.chunks(STRIDE).zip(mask.chunks_exact(STRIDE));
    for (line, (other, mask)) in target.samples.chunks_mut(target.stride).zip(rows).take(h) {
        for ((d, o), &m) in line[..w].iter_mut().zip(&other[..w]).zip(&mask[..w]) {
            let m = m as i32;
            *d = P::put((m * o.get() + (64 - m) * d.get() + 32) >> 6);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Random(u32);

    impl Random {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            self.0 >> 8
        }

        /// Mostly extreme samples, which stress the 16-bit ranges.
        fn sample(&mut self, bit_depth: u32) -> u16 {
            let v = self.next();
            match v & 7 {
                0..=2 => 0,
                3..=5 => (1 << bit_depth) - 1,
                _ => (v >> 3) as u16 & ((1 << bit_depth) - 1),
            }
        }
    }

    fn round2(v: i32, n: u32) -> i32 {
        (v + ((1 << n) >> 1)) >> n
    }

    /// Section 7.11.3.4 one sample at a time, in 32 bits.
    fn defined(source: &Source<u16>, fetch: &Fetch, x: i32, y: i32, compound: bool) -> i32 {
        let round0 = if fetch.bit_depth == 12 { 5 } else { 3 };
        let round1 = if compound {
            7
        } else if fetch.bit_depth == 12 {
            9
        } else {
            11
        };
        let taps_x = SUBPEL_FILTERS[fetch.filter_x][(fetch.x & 15) as usize];
        let taps_y = SUBPEL_FILTERS[fetch.filter_y][(fetch.y & 15) as usize];
        let sample = |x: i32, y: i32| {
            let x = x.clamp(0, source.width as i32 - 1) as usize;
            source.samples[y.clamp(0, source.height as i32 - 1) as usize * source.stride + x] as i32
        };
        let (x, y) = ((fetch.x >> 4) + x, (fetch.y >> 4) + y);
        let row = |t: i32| {
            round2(
                (0..8)
                    .map(|k| taps_x[k as usize] * sample(x + k - 3, y + t - 3))
                    .sum(),
                round0,
            )
        };
        round2((0..8).map(|t| taps_y[t as usize] * row(t)).sum(), round1)
    }

    /// Every pair of fractions and filters, inside, across and outside of the
    /// edges of a plane that is followed by samples that must not be read.
    #[test]
    fn filters_match_the_definition() {
        let (width, height, stride) = (61, 47, 70);
        let mut random = Random(7);
        for bit_depth in [8, 10, 12] {
            let mut samples = vec![u16::MAX; stride * height];
            for row in samples.chunks_exact_mut(stride) {
                row[..width]
                    .iter_mut()
                    .for_each(|s| *s = random.sample(bit_depth));
            }
            let source = Source {
                samples: &samples,
                first: 0,
                stride,
                width,
                height,
            };
            let mut scratch = Scratch::default();
            for case in 0..6 * 256 {
                let (w, h) = [(16, 8), (8, 16), (4, 4), (2, 8), (4, 2)][case % 5];
                let (x, y) = [(16, 12), (-5, -3), (50, 40), (-99, 5), (90, 70), (0, 0)][case % 6];
                let fetch = Fetch {
                    x: x * 16 + (case & 15) as i32,
                    y: y * 16 + (case >> 4 & 15) as i32,
                    w,
                    h,
                    filter_x: case >> 8,
                    filter_y: random.next() as usize % 6,
                    bit_depth,
                };
                let mut out = vec![7u16; 20 * h];
                put(
                    source,
                    fetch,
                    &mut scratch,
                    Target {
                        samples: &mut out,
                        stride: 20,
                    },
                );
                prepare(source, fetch, &mut scratch, 1);
                if bit_depth == 8 {
                    let bytes: Vec<u8> = samples.iter().map(|&v| v as u8).collect();
                    let source = Source {
                        samples: &bytes,
                        first: 0,
                        stride,
                        width,
                        height,
                    };
                    let (mut scratch8, mut out8) = (Scratch::default(), vec![7u8; 20 * h]);
                    put(
                        source,
                        fetch,
                        &mut scratch8,
                        Target {
                            samples: &mut out8,
                            stride: 20,
                        },
                    );
                    prepare(source, fetch, &mut scratch8, 1);
                    assert!(
                        out8.iter().zip(&out).all(|(&a, &b)| a as u16 == b),
                        "bytes, case {case}"
                    );
                    for r in 0..h {
                        let row = r * STRIDE..r * STRIDE + w;
                        assert!(
                            scratch8.lists[1][row.clone()] == scratch.lists[1][row],
                            "bytes, case {case}"
                        );
                    }
                }
                for (i, &got) in out.iter().enumerate() {
                    let (c, r) = (i % 20, i / 20);
                    if c >= w {
                        assert_eq!(got, 7, "written outside of the block");
                        continue;
                    }
                    let want = |compound| defined(&source, &fetch, c as i32, r as i32, compound);
                    let clipped = want(false).clamp(0, (1 << bit_depth) - 1);
                    assert_eq!(
                        got as i32, clipped,
                        "{bit_depth} bits, case {case} at {c},{r}"
                    );
                    let got = scratch.lists[1][r * STRIDE + c] as i32 + BIAS;
                    assert_eq!(got, want(true), "{bit_depth} bits, case {case} at {c},{r}");
                }
            }
        }
    }

    #[test]
    fn combinations_match_their_definitions() {
        let mut random = Random(3);
        for bit_depth in [8, 10, 12] {
            let post = if bit_depth == 12 { 2 } else { 4 };
            let max = (1 << bit_depth) - 1;
            let mut scratch = Scratch::<u16>::default();
            // The whole range of the intermediate values, extremes included.
            for v in scratch.lists.iter_mut().flat_map(|list| list.iter_mut()) {
                *v = match random.next() % 8 {
                    0 => -20588 - BIAS,
                    1 => 33823 - BIAS,
                    _ => (random.next() % 54411) as i32 - 20588 - BIAS,
                } as i16;
            }
            for m in scratch.mask.iter_mut() {
                *m = (random.next() % 65) as u8;
            }
            let lists = &scratch.lists;
            let value = |list: usize, i: usize| lists[list][i / 24 * STRIDE + i % 24] as i32 + BIAS;
            let check = |out: &[u16], want: &dyn Fn(i32, i32, usize) -> i32| {
                for (i, &got) in out.iter().enumerate().filter(|(i, _)| i % 24 < 12) {
                    let want = want(value(0, i), value(1, i), i / 24 * STRIDE + i % 24);
                    assert_eq!(got as i32, want.clamp(0, max), "{bit_depth} bits at {i}");
                }
            };
            let mut out = vec![0u16; 24 * 40];
            fn target(samples: &mut [u16]) -> Target<'_, u16> {
                Target {
                    samples,
                    stride: 24,
                }
            }
            combine(lists, None, bit_depth, 12, 40, target(&mut out[..]));
            check(&out, &|a, b, _| round2(a + b, 1 + post));
            combine(
                lists,
                Some([13, 3]),
                bit_depth,
                12,
                40,
                target(&mut out[..]),
            );
            check(&out, &|a, b, _| round2(13 * a + 3 * b, 4 + post));
            let mask = &scratch.mask;
            combine_masked(lists, mask, bit_depth, 12, 40, target(&mut out[..]));
            check(&out, &|a, b, i| {
                let m = mask[i] as i32;
                round2(m * a + (64 - m) * b, 6 + post)
            });
            let mut mask = Box::new([0; STRIDE * STRIDE]);
            for inverse in [false, true] {
                difference_mask(lists, inverse, bit_depth, 16, 40, &mut mask);
                for i in (0..out.len()).filter(|i| i % 24 < 16) {
                    let difference =
                        round2((value(0, i) - value(1, i)).abs(), bit_depth - 8 + post);
                    let m = (38 + difference / 16).clamp(0, 64);
                    let want = if inverse { 64 - m } else { m };
                    assert_eq!(mask[i / 24 * STRIDE + i % 24] as i32, want);
                }
            }
        }
    }

    #[test]
    fn chroma_masks_are_means_of_luma_masks() {
        let mut random = Random(5);
        let mut luma = Box::new([0u8; STRIDE * STRIDE]);
        luma.iter_mut()
            .for_each(|m| *m = (random.next() % 65) as u8);
        for suby in [0, 1] {
            let mut chroma = luma.clone();
            subsample_mask(&mut chroma, suby, 16, 16);
            for (y, x) in (0..256).map(|i| (i / 16, i % 16)) {
                let at =
                    |dy: usize, dx: usize| luma[((y << suby) + dy) * STRIDE + 2 * x + dx] as i32;
                let want = if suby == 1 {
                    round2(at(0, 0) + at(0, 1) + at(1, 0) + at(1, 1), 2)
                } else {
                    round2(at(0, 0) + at(0, 1), 1)
                };
                assert_eq!(chroma[y * STRIDE + x] as i32, want);
            }
        }
    }

    /// Section 7.11.3.5 one sample at a time, inside, across and outside of
    /// the edges of the source.
    #[test]
    fn warps_match_the_definition() {
        let (width, height, stride) = (45, 39, 50);
        let mut random = Random(13);
        for case in 0..3000 {
            let bit_depth = [8, 10, 12][case % 3];
            let mut samples = vec![u16::MAX; stride * height];
            for row in samples.chunks_exact_mut(stride) {
                row[..width]
                    .iter_mut()
                    .for_each(|s| *s = random.sample(bit_depth));
            }
            let mut any = |limit: i32| random.next() as i32 % (2 * limit + 1) - limit;
            // What `setup_shear()` can return: multiples of 64 in bounds.
            let shear = [any(100) * 64, any(50) * 64, any(100) * 64, any(100) * 64];
            let position = [
                ((20 + any(40)) as i64) << 16 | (any(32767) + 32768) as i64,
                ((20 + any(40)) as i64) << 16 | (any(32767) + 32768) as i64,
            ];
            let compound = case % 2 == 0;
            let source = Source {
                samples: &samples,
                first: 0,
                stride,
                width,
                height,
            };
            let mut scratch = Scratch::<u16>::default();
            let mut out = [0; 64];
            warp(
                source,
                position,
                shear,
                bit_depth,
                compound,
                &mut scratch.edge,
                &mut out,
            );

            let round0 = if bit_depth == 12 { 5 } else { 3 };
            let round1 = if compound {
                7
            } else if bit_depth == 12 {
                9
            } else {
                11
            };
            let [alpha, beta, gamma, delta] = shear;
            let whole = position.map(|v| (v >> 16) as i32);
            let part = position.map(|v| (v & 0xffff) as i32);
            let taps = |s: i32| WARPED_FILTERS[(round2(s, 10) + 64) as usize];
            let across = |i1: i32, i2: i32| {
                let y = (whole[1] + i1).clamp(0, height as i32 - 1) as usize;
                let taps = taps(part[0] + alpha * i2 + beta * i1);
                let sum = (0..8).map(|k| {
                    let x = (whole[0] + i2 - 3 + k).clamp(0, width as i32 - 1) as usize;
                    taps[k as usize] * samples[y * stride + x] as i32
                });
                round2(sum.sum(), round0)
            };
            for (i, &got) in out.iter().enumerate() {
                let (i1, i2) = (i as i32 / 8 - 4, i as i32 % 8 - 4);
                let taps = taps(part[1] + gamma * i2 + delta * i1);
                let sum = (0..8)
                    .map(|k| taps[k as usize] * across(i1 + k - 3, i2))
                    .sum();
                assert_eq!(got, round2(sum, round1), "case {case} at {i2},{i1}");
            }
        }
    }

    #[test]
    fn blends_match_the_definition() {
        let mut random = Random(17);
        for bit_depth in [8, 10, 12] {
            let mut samples =
                |n: usize| -> Vec<u16> { (0..n).map(|_| random.sample(bit_depth)).collect() };
            let (other, before) = (samples(STRIDE * 16), samples(40 * 16));
            let mut mask = Box::new([0u8; STRIDE * STRIDE]);
            mask.iter_mut()
                .enumerate()
                .for_each(|(i, m)| *m = (i * 37 % 65) as u8);
            for w in [2, 4, 8, 20, 32] {
                let mut out = before.clone();
                blend(
                    &other,
                    &mask,
                    w,
                    16,
                    Target {
                        samples: &mut out,
                        stride: 40,
                    },
                );
                for (i, &got) in out.iter().enumerate() {
                    let (x, at) = (i % 40, i / 40 * STRIDE + i % 40);
                    let m = if x < w { mask[at] as i32 } else { 0 };
                    let want = round2(m * other[at] as i32 + (64 - m) * before[i] as i32, 6);
                    assert_eq!(got as i32, want);
                }
            }
        }
    }
}
