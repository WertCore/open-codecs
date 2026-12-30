//! Motion compensation kernels (sections 7.11.3.4 and 7.11.3.11 to 14) for
//! references of the frame's own size.
//!
//! The specification filters in 32 bits. All its filter taps are even, so
//! half of each is used with a shift of one less, and then 8-bit samples need
//! only 16-bit sums across, and 16-bit factors down. Kernels work on groups
//! of eight columns and are written once, on the vectors of [`crate::simd`].

use crate::simd::{
    halves, halves_mut, part, part_mut, with_avx2, Dots, Factor, I16x8, I32x8, Lane, Pixel,
};
use crate::tables::{SUBPEL_FILTERS, WARPED_FILTERS};
use crate::view::{View, ViewMut};

const GROUP: usize = 8;
/// Row length of the intermediate blocks: the widest prediction.
pub const STRIDE: usize = 128;
/// Rows and columns around a block that the longest filter reads.
const EXTRA: usize = 7;
const EDGE_STRIDE: usize = STRIDE + EXTRA + GROUP;

/// One prediction before the two of a compound are combined, less
/// [`Pixel::BIAS`].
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
    /// Source samples of blocks that reach past their references.
    pub edges: [Box<[P; WARP_EDGE]>; 2],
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
            edges: [
                Box::new([P::default(); WARP_EDGE]),
                Box::new([P::default(); WARP_EDGE]),
            ],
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

/// Calls `$f::<N>` for the width `$w` of a block.
macro_rules! by_width {
    ($w:expr, $f:ident($($arg:expr),*)) => {
        match $w {
            2 => $f::<P, 2>($($arg),*),
            4 => $f::<P, 4>($($arg),*),
            8 => $f::<P, 8>($($arg),*),
            16 => $f::<P, 16>($($arg),*),
            32 => $f::<P, 32>($($arg),*),
            64 => $f::<P, 64>($($arg),*),
            _ => $f::<P, 128>($($arg),*),
        }
    };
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

with_avx2! {
    /// Predicts a compound block that is the mean of two predictions.
    pub fn mean<P: Pixel> / mean_body / mean_avx2 (
        sources: [Source<P>; 2],
        fetches: [Fetch; 2],
        scratch: &mut Scratch<P>,
        target: Target<P>,
    )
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
    let Scratch { rows, edges, .. } = scratch;
    let filters = Filters::new(&fetch);
    let from = filters.window(&source, &fetch, w, &mut edges[0]);
    let to = output(target, w, h);
    if filters.is_whole() {
        return by_width!(w, copy(from, to, h));
    }
    let max = ((1 << bit_depth) - 1) as i16;
    filters.run::<P, true>(from, &fetch, rows, &mut Samples { to, max });
}

#[inline(always)]
fn prepare_body<P: Pixel>(source: Source<P>, fetch: Fetch, scratch: &mut Scratch<P>, list: usize) {
    let Scratch {
        rows, edges, lists, ..
    } = scratch;
    let filters = Filters::new(&fetch);
    let from = filters.window(&source, &fetch, fetch.w, &mut edges[0]);
    let to = ViewMut::new(&mut lists[list][..], STRIDE, STRIDE, fetch.h);
    if filters.is_whole() {
        return by_width!(
            fetch.w,
            shift_up(from, to, fetch.h, post_round(fetch.bit_depth))
        );
    }
    filters.run::<P, false>(from, &fetch, rows, &mut Prepared(to));
}

#[inline(always)]
fn mean_body<P: Pixel>(
    sources: [Source<P>; 2],
    fetches: [Fetch; 2],
    scratch: &mut Scratch<P>,
    target: Target<P>,
) {
    let Fetch {
        w, h, bit_depth, ..
    } = fetches[0];
    let filters = [Filters::new(&fetches[0]), Filters::new(&fetches[1])];
    let to = output(target, w, h);
    // The second prediction to be made is averaged with the first right away.
    let last = filters[0].is_whole() as usize;
    let first = last ^ 1;
    if filters[last].is_whole() {
        // Both are, and shifting them up first makes no difference to a mean.
        let [edge_a, edge_b] = &mut scratch.edges;
        let a = filters[0].window(&sources[0], &fetches[0], w, edge_a);
        let b = filters[1].window(&sources[1], &fetches[1], w, edge_b);
        return by_width!(w, means(a, b, to, h));
    }
    let up = post_round(bit_depth);
    let max = ((1 << bit_depth) - 1) as i16;
    let cols = w.next_multiple_of(GROUP);
    if filters[first].is_whole() {
        let Scratch { rows, edges, .. } = scratch;
        let [edge_a, edge_b] = edges;
        let other = filters[first].window(&sources[first], &fetches[first], cols, edge_a);
        let from = filters[last].window(&sources[last], &fetches[last], w, edge_b);
        let sixteen = Factor::new(1 << up);
        let mut out = Mean {
            other: OfSamples(other, sixteen),
            to,
            max,
            up,
        };
        filters[last].run::<P, false>(from, &fetches[last], rows, &mut out);
        return;
    }
    prepare(sources[first], fetches[first], scratch, 0);
    let Scratch {
        rows, edges, lists, ..
    } = scratch;
    let from = filters[last].window(&sources[last], &fetches[last], w, &mut edges[0]);
    let mut out = Mean {
        other: View::new(&lists[0][..], STRIDE, STRIDE, h),
        to,
        max,
        up,
    };
    filters[last].run::<P, false>(from, &fetches[last], rows, &mut out);
}

#[inline(always)]
fn copy<P: Pixel, const N: usize>(from: View<P>, mut to: ViewMut<P>, h: usize) {
    assert!(from.w >= N && to.w >= N && from.h >= h && to.h >= h);
    for y in 0..h {
        // SAFETY: inside by the assertion.
        unsafe { *to.at::<N>(y, 0) = *from.at::<N>(y, 0) };
    }
}

/// Whole samples as an intermediate prediction.
#[inline(always)]
fn shift_up<P: Pixel, const N: usize>(from: View<P>, mut to: ViewMut<i16>, h: usize, up: u32) {
    assert!(from.w >= N && to.w >= N && from.h >= h && to.h >= h);
    for y in 0..h {
        // SAFETY: inside by the assertion.
        let (from, to) = unsafe { (from.at::<N>(y, 0), to.at::<N>(y, 0)) };
        let bias = I16x8::splat(P::BIAS.wrapping_neg());
        let mut at = 0;
        while at + GROUP <= N {
            let v = P::load(part(from, at)).shl(up);
            v.add(bias).store(part_mut(to, at));
            at += GROUP;
        }
        while at < N {
            to[at] = ((from[at].get() << up) - P::BIAS as i32) as i16;
            at += 1;
        }
    }
}

#[inline(always)]
fn means<P: Pixel, const N: usize>(a: View<P>, b: View<P>, mut to: ViewMut<P>, h: usize) {
    assert!(a.w >= N && b.w >= N && to.w >= N && a.h >= h && b.h >= h && to.h >= h);
    for y in 0..h {
        // SAFETY: inside by the assertion.
        unsafe { P::means(a.at::<N>(y, 0), b.at::<N>(y, 0), to.at::<N>(y, 0)) };
    }
}

/// Takes what a filter puts out, in groups of eight columns or two of them.
/// Values have as many fractional bits as intermediate predictions have,
/// unless they are to be shifted by `last`.
trait Out {
    /// # Safety
    /// The group has to be inside of what is written to, except for columns
    /// past the width of a block narrower than eight.
    unsafe fn one(&mut self, y: usize, x: usize, v: I16x8, last: u32);
    /// # Safety
    /// As for `one`, with all sixteen columns inside.
    unsafe fn two(&mut self, y: usize, x: usize, v: [I16x8; 2], last: u32);
}

/// Intermediate values.
struct Prepared<'a>(ViewMut<'a, i16>);

impl Out for Prepared<'_> {
    #[inline(always)]
    unsafe fn one(&mut self, y: usize, x: usize, v: I16x8, _: u32) {
        // SAFETY: passed on to the caller.
        v.store(unsafe { self.0.at(y, x) });
    }

    #[inline(always)]
    unsafe fn two(&mut self, y: usize, x: usize, v: [I16x8; 2], _: u32) {
        // SAFETY: passed on to the caller.
        let [lo, hi] = halves_mut(unsafe { self.0.at(y, x) });
        v[0].store(lo);
        v[1].store(hi);
    }
}

/// The samples of a block to write. Groups of columns cover its width, unless
/// it is narrower than one.
#[inline(always)]
fn output<P>(target: Target<P>, w: usize, h: usize) -> ViewMut<P> {
    assert!(w % GROUP == 0 || w == 4 || w == 2);
    ViewMut::new(target.samples, target.stride, w, h)
}

/// Samples of a prediction from one reference.
struct Samples<'a, P> {
    to: ViewMut<'a, P>,
    max: i16,
}

/// Stores the columns of a group that belong to the block.
///
/// # Safety
/// As for [`Out::one`].
#[inline(always)]
unsafe fn store_one<P: Pixel>(to: &mut ViewMut<P>, y: usize, x: usize, v: I16x8, max: i16) {
    if to.w >= GROUP {
        // SAFETY: passed on to the caller.
        return P::store_clipped(v, max, unsafe { to.at(y, x) });
    }
    let mut group = [P::default(); GROUP];
    P::store_clipped(v, max, &mut group);
    let [a, b, c, d, ..] = group;
    // SAFETY: blocks are two, four, or at least eight samples wide.
    unsafe {
        if to.w >= 4 {
            *to.at(y, x) = [a, b, c, d];
        } else {
            *to.at(y, x) = [a, b];
        }
    }
}

impl<P: Pixel> Out for Samples<'_, P> {
    #[inline(always)]
    unsafe fn one(&mut self, y: usize, x: usize, v: I16x8, last: u32) {
        let v = if last > 0 { v.round_shr(last) } else { v };
        // SAFETY: passed on to the caller.
        unsafe { store_one(&mut self.to, y, x, v, self.max) };
    }

    #[inline(always)]
    unsafe fn two(&mut self, y: usize, x: usize, v: [I16x8; 2], last: u32) {
        // SAFETY: passed on to the caller.
        let to = unsafe { self.to.at::<16>(y, x) };
        P::store_both_rounded(v, last, self.max, to);
    }
}

/// The other prediction of a mean.
trait Other<P: Pixel>: Copy {
    /// Adds eight of its values.
    ///
    /// # Safety
    /// They have to be inside.
    unsafe fn add_one(self, y: usize, x: usize, v: I16x8) -> I16x8;
    /// # Safety
    /// As for `add_one`.
    unsafe fn add_two(self, y: usize, x: usize, v: [I16x8; 2]) -> [I16x8; 2];
}

/// Samples from a whole position, and the factor that gives them the
/// fractional bits of an intermediate prediction.
#[derive(Clone, Copy)]
struct OfSamples<'a, P>(View<'a, P>, Factor);

impl<P: Pixel> Other<P> for OfSamples<'_, P> {
    #[inline(always)]
    unsafe fn add_one(self, y: usize, x: usize, v: I16x8) -> I16x8 {
        // SAFETY: passed on to the caller.
        let samples = unsafe { self.0.at(y, x) };
        if P::BYTES {
            return P::add_product::<false>(v, samples, self.1);
        }
        let zero = I16x8::splat(P::BIAS.wrapping_neg());
        v.saturating_add(P::add_product::<false>(zero, samples, self.1))
    }

    #[inline(always)]
    unsafe fn add_two(self, y: usize, x: usize, v: [I16x8; 2]) -> [I16x8; 2] {
        if P::BYTES {
            // SAFETY: passed on to the caller.
            return P::add_products::<false>(v, unsafe { self.0.at(y, x) }, self.1);
        }
        // SAFETY: passed on to the caller.
        unsafe { [self.add_one(y, x, v[0]), self.add_one(y, x + GROUP, v[1])] }
    }
}

impl<P: Pixel> Other<P> for View<'_, i16> {
    #[inline(always)]
    unsafe fn add_one(self, y: usize, x: usize, v: I16x8) -> I16x8 {
        // SAFETY: passed on to the caller. Sums that saturate are beyond the
        // range of samples in any case.
        v.saturating_add(I16x8::load(unsafe { self.at(y, x) }))
    }

    #[inline(always)]
    unsafe fn add_two(self, y: usize, x: usize, v: [I16x8; 2]) -> [I16x8; 2] {
        // SAFETY: passed on to the caller.
        let [lo, hi] = halves(unsafe { self.at(y, x) });
        [
            v[0].saturating_add(I16x8::load(lo)),
            v[1].saturating_add(I16x8::load(hi)),
        ]
    }
}

/// Samples of the mean of what the filter puts out and another prediction.
struct Mean<'a, P, O> {
    other: O,
    to: ViewMut<'a, P>,
    max: i16,
    up: u32,
}

/// The mean from a sum of two predictions.
#[inline(always)]
fn half<P: Pixel>(sum: I16x8, up: u32) -> I16x8 {
    let mean = sum.round_shr(1 + up);
    if P::BIAS == 0 {
        return mean;
    }
    mean.saturating_add(I16x8::splat(P::BIAS >> up))
}

impl<P: Pixel, O: Other<P>> Out for Mean<'_, P, O> {
    #[inline(always)]
    unsafe fn one(&mut self, y: usize, x: usize, v: I16x8, _: u32) {
        // SAFETY: passed on to the caller. The other prediction has whole
        // groups.
        unsafe {
            let sum = self.other.add_one(y, x, v);
            store_one(&mut self.to, y, x, half::<P>(sum, self.up), self.max);
        }
    }

    #[inline(always)]
    unsafe fn two(&mut self, y: usize, x: usize, v: [I16x8; 2], _: u32) {
        // SAFETY: passed on to the caller.
        let (sums, to) = unsafe { (self.other.add_two(y, x, v), self.to.at::<16>(y, x)) };
        if P::BIAS == 0 {
            return P::store_both_rounded(sums, 1 + self.up, self.max, to);
        }
        let means = [half::<P>(sums[0], self.up), half::<P>(sums[1], self.up)];
        P::store_both_rounded(means, 0, self.max, to);
    }
}

/// The filters of a prediction in both directions.
struct Filters {
    x: &'static [i16; 8],
    y: &'static [i16; 8],
    /// How many of the taps in the middle are used.
    nx: usize,
    ny: usize,
    /// [`alternates`] of each.
    alternates: [bool; 2],
}

impl Filters {
    #[inline(always)]
    fn new(fetch: &Fetch) -> Filters {
        let (fx, fy) = ((fetch.x & 15) as usize, (fetch.y & 15) as usize);
        let (x, y) = (
            &HALF_TAPS[fetch.filter_x][fx],
            &HALF_TAPS[fetch.filter_y][fy],
        );
        Filters {
            x,
            y,
            nx: length(x, fx),
            ny: length(y, fy),
            alternates: [
                ALTERNATES[fetch.filter_x][fx],
                ALTERNATES[fetch.filter_y][fy],
            ],
        }
    }

    /// Whether the samples are only copied.
    #[inline(always)]
    fn is_whole(&self) -> bool {
        self.nx == 1 && self.ny == 1
    }

    /// The samples these filters read for `w` columns, or for whole groups of
    /// them.
    #[inline(always)]
    fn window<'a, P: Pixel>(
        &self,
        source: &Source<'a, P>,
        fetch: &Fetch,
        w: usize,
        edge: &'a mut [P; WARP_EDGE],
    ) -> View<'a, P> {
        let (nx, ny) = (self.nx, self.ny);
        let w = if self.is_whole() {
            w
        } else {
            w.next_multiple_of(GROUP) + nx - 1
        };
        let x = (fetch.x >> 4) as isize - (nx as isize / 2 - (nx > 1) as isize);
        let y = (fetch.y >> 4) as isize - (ny as isize / 2 - (ny > 1) as isize);
        let h = fetch.h + ny - 1;
        let (samples, stride) = window(source, x, y, w, h, edge);
        View::new(samples, stride, w, h)
    }

    /// Runs the filters, of which there has to be one at least. With `PUT`,
    /// samples are put out, else intermediate values.
    #[inline(always)]
    fn run<P: Pixel, const PUT: bool>(
        &self,
        from: View<P>,
        fetch: &Fetch,
        rows: &mut [i16; STRIDE * (STRIDE + EXTRA)],
        out: &mut impl Out,
    ) {
        // Constant shifts let the compiler use shorter instructions.
        if !P::BYTES && fetch.bit_depth == 12 {
            self.run_depth::<P, PUT, true>(from, fetch, rows, out);
        } else {
            self.run_depth::<P, PUT, false>(from, fetch, rows, out);
        }
    }

    #[inline(always)]
    fn run_depth<P: Pixel, const PUT: bool, const TWELVE: bool>(
        &self,
        from: View<P>,
        fetch: &Fetch,
        rows: &mut [i16; STRIDE * (STRIDE + EXTRA)],
        out: &mut impl Out,
    ) {
        let (cols, h) = (fetch.w.next_multiple_of(GROUP), fetch.h);
        // InterRound0 less one for the halved taps, and what is left to shift
        // after a filter across only.
        let (first, up) = if TWELVE { (4, 2) } else { (2, 4) };
        let bias = if PUT { 0 } else { P::BIAS };
        let [alt_x, alt_y] = self.alternates;
        if self.ny == 1 {
            let round = Round {
                first,
                bias,
                last: if PUT { up } else { 0 },
            };
            return filter::<P, false>(from, self.x, self.nx, alt_x, cols, h, round, out);
        }
        if self.nx == 1 {
            let round = match (PUT, P::BYTES) {
                (true, true) => Round::new(0, 0, 6),
                (true, false) => Round::new(6, 0, 0),
                _ => Round::new(6 - up, bias, 0),
            };
            return filter::<P, true>(from, self.y, self.ny, alt_y, cols, h, round, out);
        }
        let all = h + self.ny - 1;
        filter_to_rows(from, self.x, self.nx, alt_x, cols, all, first, rows);
        let rows = View::new(&rows[..], STRIDE, cols, all);
        // InterRound1 less one.
        let round = match (PUT, TWELVE) {
            (false, _) => Round::new(6, bias, 0),
            (true, true) => Round::new(8, 0, 0),
            (true, false) => Round::new(10, 0, 0),
        };
        filter::<i16, true>(rows, self.y, self.ny, false, cols, h, round, out);
    }
}

/// How sums of products are rounded: shifted by `first`, less `bias`, and
/// then shifted by `last` where they are stored. No shift is 0.
#[derive(Clone, Copy)]
struct Round {
    first: u32,
    bias: i16,
    last: u32,
}

impl Round {
    #[inline(always)]
    fn new(first: u32, bias: i16, last: u32) -> Round {
        Round { first, bias, last }
    }
}

with_avx2! {
    /// The first of two filters, across.
    fn filter_to_rows<P: Pixel> / to_rows_body / to_rows_avx2 (
        from: View<P>,
        taps: &[i16; 8],
        n: usize,
        alternates: bool,
        cols: usize,
        h: usize,
        shift: u32,
        rows: &mut [i16; STRIDE * (STRIDE + EXTRA)],
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn to_rows_body<P: Pixel>(
    from: View<P>,
    taps: &[i16; 8],
    n: usize,
    alternates: bool,
    cols: usize,
    h: usize,
    shift: u32,
    rows: &mut [i16; STRIDE * (STRIDE + EXTRA)],
) {
    let mut out = Prepared(ViewMut::new(&mut rows[..], STRIDE, STRIDE, h));
    // Two calls, so that the usual shift is a constant.
    let round = Round::new(shift, 0, 0);
    if !P::BYTES && shift == 4 {
        filter::<P, false>(
            from,
            taps,
            n,
            alternates,
            cols,
            h,
            Round { first: 4, ..round },
            &mut out,
        );
    } else {
        filter::<P, false>(
            from,
            taps,
            n,
            alternates,
            cols,
            h,
            Round { first: 2, ..round },
            &mut out,
        );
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

/// Filters down or across. Row and column 0 of `from` are those of the first
/// tap, and the filter has `n` taps in the middle of `taps`.
///
/// Builds without optimisation keep every inlined copy's variables apart, so
/// a caller would need megabytes of stack for all of its filters. They call
/// this instead, and then do without AVX2 here.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
fn filter<T: Lane, const DOWN: bool>(
    from: View<T>,
    taps: &[i16; 8],
    n: usize,
    alternates: bool,
    cols: usize,
    h: usize,
    round: Round,
    out: &mut impl Out,
) {
    // The signs only matter where bytes are multiplied.
    match (n, alternates && T::NARROW) {
        (4, true) => filter_taps::<T, DOWN, 4, true>(from, &middle(taps), cols, h, round, out),
        (4, _) => filter_taps::<T, DOWN, 4, false>(from, &middle(taps), cols, h, round, out),
        (6, true) => filter_taps::<T, DOWN, 6, true>(from, &middle(taps), cols, h, round, out),
        (6, _) => filter_taps::<T, DOWN, 6, false>(from, &middle(taps), cols, h, round, out),
        // All of them alternate.
        (_, _) if T::NARROW => {
            filter_taps::<T, DOWN, 8, true>(from, &middle(taps), cols, h, round, out)
        }
        (_, _) => filter_taps::<T, DOWN, 8, false>(from, &middle(taps), cols, h, round, out),
    }
}

#[inline(always)]
fn middle<const N: usize>(taps: &[i16; 8]) -> [i16; N] {
    let mut out = [0; N];
    let mut i = 0;
    while i < N {
        out[i] = taps[(8 - N) / 2 + i];
        i += 1;
    }
    out
}

#[inline(always)]
fn filter_taps<T: Lane, const DOWN: bool, const N: usize, const ALT: bool>(
    from: View<T>,
    taps: &[i16; N],
    cols: usize,
    h: usize,
    round: Round,
    out: &mut impl Out,
) {
    let (more_w, more_h) = if DOWN { (0, N - 1) } else { (N - 1, 0) };
    assert!(from.w >= cols + more_w && from.h >= h + more_h && cols % GROUP == 0);
    let mut factors = [Factor::new(0); N];
    let mut k = 0;
    while k < N {
        factors[k] = Factor::new(taps[k]);
        k += 1;
    }
    let kernel = Kernel::<T, DOWN, N, ALT> {
        from,
        factors,
        round,
    };
    // SAFETY, for all of these: inside of `from` by the assertion, and the
    // caller made `out` at least `cols` wide, but for narrow blocks.
    if cols == GROUP {
        for y in 0..h {
            unsafe { out.one(y, 0, kernel.one(y, 0), round.last) };
        }
    } else if DOWN {
        for x in (0..cols - GROUP).step_by(16) {
            for y in 0..h {
                unsafe { out.two(y, x, kernel.two(y, x), round.last) };
            }
        }
    } else {
        for y in 0..h {
            for x in (0..cols - GROUP).step_by(16) {
                unsafe { out.two(y, x, kernel.two(y, x), round.last) };
            }
        }
    }
    if cols > GROUP && cols % 16 != 0 {
        for y in 0..h {
            let x = cols - GROUP;
            unsafe { out.one(y, x, kernel.one(y, x), round.last) };
        }
    }
}

/// A filter of `N` taps. `ALT` is [`alternates`] of it: with the signs known,
/// bytes can be multiplied without widening them first.
struct Kernel<'a, T, const DOWN: bool, const N: usize, const ALT: bool> {
    from: View<'a, T>,
    factors: [Factor; N],
    round: Round,
}

impl<T: Lane, const DOWN: bool, const N: usize, const ALT: bool> Kernel<'_, T, DOWN, N, ALT> {
    /// What the tap `k` applies to.
    #[inline(always)]
    unsafe fn at<const M: usize>(&self, y: usize, x: usize, k: usize) -> &[T; M] {
        let (y, x) = if DOWN { (y + k, x) } else { (y, x + k) };
        // SAFETY: passed on to the caller.
        unsafe { self.from.at(y, x) }
    }

    /// Whether a tap is multiplied as 16 bits, since its sign is not known.
    const fn is_signed(k: usize) -> bool {
        !ALT && matches!((8 - N) / 2 + k, 1 | 6)
    }

    const fn is_negative(k: usize) -> bool {
        ALT && matches!((8 - N) / 2 + k, 0 | 2 | 5 | 7)
    }

    /// Sums of products of eight columns, rounded.
    ///
    /// # Safety
    /// All that the taps apply to has to be inside of `from`.
    #[inline(always)]
    unsafe fn one(&self, y: usize, x: usize) -> I16x8 {
        // SAFETY: passed on to the caller.
        unsafe {
            if !T::NARROW {
                return self.wide(y, x);
            }
            // Sums modulo 2^16. With 8-bit samples nothing leaves 16 bits:
            // the positive halved taps of a filter add up to 92 at most.
            let middle = N / 2 - 1;
            let zero = I16x8::splat(0);
            let mut sum =
                T::add_product::<false>(zero, self.at(y, x, middle), self.factors[middle]);
            let mut k = 0;
            while k < N {
                let (samples, by) = (self.at(y, x, k), self.factors[k]);
                if Self::is_signed(k) {
                    sum = sum.mul_add(T::load(samples), by.value());
                } else if Self::is_negative(k) {
                    sum = T::add_product::<true>(sum, samples, by);
                } else if k != middle {
                    sum = T::add_product::<false>(sum, samples, by);
                }
                k += 1;
            }
            self.rounded(sum)
        }
    }

    /// [`Kernel::one`] for sixteen columns.
    ///
    /// # Safety
    /// As for `one`.
    #[inline(always)]
    unsafe fn two(&self, y: usize, x: usize) -> [I16x8; 2] {
        // SAFETY: passed on to the caller.
        unsafe {
            if !T::NARROW {
                return [self.wide(y, x), self.wide(y, x + GROUP)];
            }
            let middle = N / 2 - 1;
            let mut sum = T::products(self.at(y, x, middle), self.factors[middle]);
            let mut k = 0;
            while k < N {
                let (samples, by) = (self.at(y, x, k), self.factors[k]);
                if Self::is_signed(k) {
                    let [lo, hi] = halves(samples);
                    sum = [
                        sum[0].mul_add(T::load(lo), by.value()),
                        sum[1].mul_add(T::load(hi), by.value()),
                    ];
                } else if Self::is_negative(k) {
                    sum = T::add_products::<true>(sum, samples, by);
                } else if k != middle {
                    sum = T::add_products::<false>(sum, samples, by);
                }
                k += 1;
            }
            [self.rounded(sum[0]), self.rounded(sum[1])]
        }
    }

    #[inline(always)]
    fn rounded(&self, sum: I16x8) -> I16x8 {
        // Only bytes get here, and those have no bias.
        if self.round.first == 0 {
            sum
        } else {
            sum.round_shr(self.round.first)
        }
    }

    /// [`Kernel::one`] with sums in 32 bits.
    ///
    /// # Safety
    /// As for `one`.
    #[inline(always)]
    unsafe fn wide(&self, y: usize, x: usize) -> I16x8 {
        // SAFETY: passed on to the caller.
        unsafe {
            let load = |k: usize| T::load(self.at(y, x, k));
            let by = |k: usize| self.factors[k].value();
            let Round { first, bias, .. } = self.round;
            let mut sum = if bias == 0 {
                I32x8::products(load(0), by(0), load(1), by(1))
            } else {
                I32x8::splat(-((bias as i32) << first)).add_products(load(0), by(0), load(1), by(1))
            };
            let mut k = 2;
            while k < N {
                sum = sum.add_products(load(k), by(k), load(k + 1), by(k + 1));
                k += 2;
            }
            sum.round_shr_narrow(first)
        }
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
    edge: &'a mut [P; WARP_EDGE],
) -> (&'a [P], usize) {
    let inside =
        x >= 0 && y >= 0 && x as usize + w <= source.width && y as usize + h <= source.height;
    if inside {
        return (
            &source.samples[(y as usize - source.first) * source.stride + x as usize..],
            source.stride,
        );
    }
    pad(source, x, y, w, h, edge);
    (&edge[..], EDGE_STRIDE)
}

/// Copies a window, repeating the border of the plane outside of it.
#[inline(never)]
fn pad<P: Pixel>(
    source: &Source<P>,
    x: isize,
    y: isize,
    w: usize,
    h: usize,
    edge: &mut [P; WARP_EDGE],
) {
    for (r, row) in edge.chunks_exact_mut(EDGE_STRIDE).take(h).enumerate() {
        let from = (y + r as isize).clamp(0, source.height as isize - 1) as usize;
        let line = &source.samples[(from - source.first) * source.stride..];
        pad_row(&mut row[..w], &line[..source.width], x);
    }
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

/// `InterPostRound`.
fn post_round(bit_depth: u32) -> u32 {
    if bit_depth == 12 {
        2
    } else {
        4
    }
}

/// Writes what `f` returns for each group of columns, given its row and first
/// column, rounded by `last` and clipped.
#[inline(always)]
fn each_group<P: Pixel>(
    target: Target<P>,
    [w, h]: [usize; 2],
    max: i16,
    last: u32,
    f: impl Fn(usize, usize) -> I16x8,
) {
    let mut out = Samples {
        to: output(target, w, h),
        max,
    };
    for y in 0..h {
        // SAFETY: these groups cover the width of the view, and only one
        // narrower than eight columns can be cut.
        unsafe {
            let mut x = 0;
            while x + 16 <= w {
                out.two(y, x, [f(y, x), f(y, x + GROUP)], last);
                x += 16;
            }
            if x < w {
                out.one(y, x, f(y, x), last);
            }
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

/// The model of a warp for one 8x8 block: the position of its centre in the
/// source, with 16 fractional bits, and how that changes the filters.
#[derive(Clone, Copy)]
pub struct Warp {
    pub position: [i64; 2],
    pub shear: [i32; 4],
    pub bit_depth: u32,
}

with_avx2! {
    /// Block warp process (section 7.11.3.5) for 8x8 samples.
    pub fn put_warped<P: Pixel> / put_warped_body / put_warped_avx2 (
        source: Source<P>,
        warp: Warp,
        edge: &mut [P; WARP_EDGE],
        target: Target<P>,
    )
}

with_avx2! {
    /// The same for one half of a compound block, whose rows are `STRIDE`
    /// apart.
    pub fn prepare_warped<P: Pixel> / prepare_warped_body / prepare_warped_avx2 (
        source: Source<P>,
        warp: Warp,
        edge: &mut [P; WARP_EDGE],
        to: &mut [i16],
    )
}

/// Room for the samples around a block.
pub const WARP_EDGE: usize = EDGE_STRIDE * (STRIDE + EXTRA);

#[inline(always)]
fn put_warped_body<P: Pixel>(
    source: Source<P>,
    warp: Warp,
    edge: &mut [P; WARP_EDGE],
    target: Target<P>,
) {
    let max = ((1 << warp.bit_depth) - 1) as i16;
    let shift = if warp.bit_depth == 12 { 9 } else { 11 };
    let rows = warped(source, warp, edge, 0, shift);
    for (to, row) in target.samples.chunks_mut(target.stride).zip(rows) {
        P::store_clipped(row, max, part_mut(to, 0));
    }
}

#[inline(always)]
fn prepare_warped_body<P: Pixel>(
    source: Source<P>,
    warp: Warp,
    edge: &mut [P; WARP_EDGE],
    to: &mut [i16],
) {
    let rows = warped(source, warp, edge, P::BIAS as i32, 7);
    for (to, row) in to.chunks_mut(STRIDE).zip(rows) {
        row.store(part_mut(to, 0));
    }
}

/// The rows of a warped block, rounded by `shift` (`InterRound1`), less
/// `bias`.
#[inline(always)]
fn warped<P: Pixel>(
    source: Source<P>,
    warp: Warp,
    edge: &mut [P; WARP_EDGE],
    bias: i32,
    shift: u32,
) -> [I16x8; 8] {
    let [alpha, beta, gamma, delta] = warp.shear;
    let round0 = if warp.bit_depth == 12 { 5 } else { 3 };
    let [x4, y4] = warp.position.map(|v| (v >> 16) as isize);
    let [sx4, sy4] = warp.position.map(|v| (v & 0xffff) as i32);
    let (src, stride) = window(&source, x4 - 7, y4 - 7, 15, 15, edge);
    let src = View::new(src, stride, 15, 15);
    let taps = |s: i32| I16x8::load(&WARP_TAPS[(((s + 512) >> 10) + 64).clamp(0, 192) as usize]);
    // Turned, so that the vertical filter reads runs as well.
    let mut middle = [[0i16; 16]; 8];
    for half in 0..2 {
        let mut rows = [I16x8::splat(0); 8];
        for (r, row) in (half * 8..15).zip(&mut rows) {
            let start = sx4 + beta * (r as i32 - 7) - 4 * alpha;
            let mut sums = Dots::new(0);
            for c in 0..8 {
                // SAFETY: the window has 15 rows of 15 samples.
                let samples = P::load(unsafe { src.at(r, c) });
                sums.add(c, samples, taps(start + alpha * c as i32));
            }
            *row = sums.finish(round0);
        }
        I16x8::transpose(&mut rows);
        for (to, column) in middle.iter_mut().zip(rows) {
            column.store(part_mut(to, half * 8));
        }
    }
    let mut out = [I16x8::splat(0); 8];
    for (r, out) in out.iter_mut().enumerate() {
        let start = sy4 + delta * (r as i32 - 4) - 4 * gamma;
        let mut sums = Dots::new(-(bias << shift));
        for (c, column) in middle.iter().enumerate() {
            sums.add(
                c,
                I16x8::load(part(column, r)),
                taps(start + gamma * c as i32),
            );
        }
        *out = sums.finish(shift);
    }
    out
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
    let values = |list: usize| View::new(&lists[list][..], STRIDE, STRIDE, h);
    let (a, b) = (values(0), values(1));
    assert!(w <= STRIDE);
    // SAFETY, for the closures: they are called for groups inside of the
    // block, which is no wider than the rows of the lists.
    if let Some([wa, wb]) = weights {
        let shift = 4 + post_round(bit_depth);
        let start = I32x8::splat(16 * P::BIAS as i32);
        each_group(target, [w, h], max, 0, |y, x| {
            let (a, b) = unsafe { (I16x8::load(a.at(y, x)), I16x8::load(b.at(y, x))) };
            start.add_products(a, wa, b, wb).round_shr_narrow(shift)
        });
        return;
    }
    let up = post_round(bit_depth);
    if P::BIAS == 0 {
        each_group(target, [w, h], max, 1 + up, |y, x| unsafe {
            I16x8::load(a.at(y, x)).add(I16x8::load(b.at(y, x)))
        });
        return;
    }
    each_group(target, [w, h], max, 0, |y, x| {
        let (a, b) = unsafe { (I16x8::load(a.at(y, x)), I16x8::load(b.at(y, x))) };
        half::<P>(a.saturating_add(b), up)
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
    let start = I32x8::splat(64 * P::BIAS as i32);
    let values = |list: usize| View::new(&lists[list][..], STRIDE, STRIDE, h);
    let (a, b) = (values(0), values(1));
    let mask = View::new(&mask[..], STRIDE, STRIDE, h);
    assert!(w <= STRIDE);
    each_group(target, [w, h], max, 0, |y, x| {
        // SAFETY: groups are inside of the block, which is no wider than the
        // rows of the lists and the mask.
        let (a, b, m) = unsafe {
            (
                I16x8::load(a.at(y, x)),
                I16x8::load(b.at(y, x)),
                I16x8::load_u8(mask.at(y, x)),
            )
        };
        let rest = I16x8::splat(64).mul_add(m, -1);
        start.add_lanes(a, m, b, rest).round_shr_narrow(shift)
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

    const BIAS: i32 = <u16 as Pixel>::BIAS as i32;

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
                        let mut both = scratch8.lists[1][row.clone()]
                            .iter()
                            .zip(&scratch.lists[1][row]);
                        // Bytes need no bias.
                        assert!(
                            both.all(|(&a, &b)| a as i32 == b as i32 + BIAS),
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

    /// Pairs of predictions, each from a whole position or not, inside of the
    /// plane or across its edges.
    #[test]
    fn means_match_the_definition() {
        let (width, height, stride) = (61, 47, 64);
        let mut random = Random(23);
        for case in 0..3000 {
            let bit_depth = [8, 10, 12][case % 3];
            let planes = [0; 2].map(|_| -> Vec<u16> {
                (0..stride * height)
                    .map(|_| random.sample(bit_depth))
                    .collect()
            });
            let sources = [0, 1].map(|i| Source {
                samples: &planes[i][..],
                first: 0,
                stride,
                width,
                height,
            });
            let (w, h) = [(32, 8), (16, 16), (8, 4), (4, 8), (2, 4)][case % 5];
            let fetches = [case % 2, case / 2 % 2].map(|part| {
                let mut any = |n: u32| (random.next() % n) as i32;
                let position = [any(70) - 5, any(50) - 5];
                let part = [0, 1].map(|_| if part == 1 { any(16) } else { 0 });
                Fetch {
                    x: position[0] * 16 + part[0],
                    y: position[1] * 16 + part[1],
                    w,
                    h,
                    filter_x: any(6) as usize,
                    filter_y: any(6) as usize,
                    bit_depth,
                }
            });
            let mut out = vec![7u16; 36 * h];
            let target = Target {
                samples: &mut out,
                stride: 36,
            };
            mean(sources, fetches, &mut Scratch::default(), target);
            let post = if bit_depth == 12 { 2 } else { 4 };
            for (i, &got) in out.iter().enumerate() {
                let (c, r) = ((i % 36) as i32, (i / 36) as i32);
                let half = |i: usize| defined(&sources[i], &fetches[i], c, r, true);
                let want = match c < w as i32 {
                    true => round2(half(0) + half(1), 1 + post).clamp(0, (1 << bit_depth) - 1),
                    false => 7,
                };
                assert_eq!(got as i32, want, "case {case} at {c},{r}");
            }
            if bit_depth == 8 {
                let bytes = [0, 1].map(|i| planes[i].iter().map(|&v| v as u8).collect::<Vec<_>>());
                let sources = [0, 1].map(|i| Source {
                    samples: &bytes[i][..],
                    first: 0,
                    stride,
                    width,
                    height,
                });
                let mut out8 = vec![7u8; 36 * h];
                let target = Target {
                    samples: &mut out8,
                    stride: 36,
                };
                mean(sources, fetches, &mut Scratch::default(), target);
                assert!(out8.iter().zip(&out).all(|(&a, &b)| a as u16 == b));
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
                for (i, &got) in out.iter().enumerate().filter(|(i, _)| i % 24 < 16) {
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
            combine(lists, None, bit_depth, 16, 40, target(&mut out[..]));
            check(&out, &|a, b, _| round2(a + b, 1 + post));
            combine(
                lists,
                Some([13, 3]),
                bit_depth,
                16,
                40,
                target(&mut out[..]),
            );
            check(&out, &|a, b, _| round2(13 * a + 3 * b, 4 + post));
            let mask = &scratch.mask;
            combine_masked(lists, mask, bit_depth, 16, 40, target(&mut out[..]));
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
            let warp = Warp {
                position,
                shear,
                bit_depth,
            };
            let edge = &mut scratch.edges[0];
            let mut out = [7u16; 9 * 8];
            let mut lists = [0i16; 8 * STRIDE];
            if compound {
                prepare_warped(source, warp, edge, &mut lists);
            } else {
                let samples = &mut out[..];
                put_warped(source, warp, edge, Target { samples, stride: 9 });
            }
            if bit_depth == 8 {
                let bytes: Vec<u8> = samples.iter().map(|&v| v as u8).collect();
                let source = Source {
                    samples: &bytes,
                    first: 0,
                    stride,
                    width,
                    height,
                };
                let edge = &mut Scratch::<u8>::default().edges[0];
                if compound {
                    let mut lists8 = [0i16; 8 * STRIDE];
                    prepare_warped(source, warp, edge, &mut lists8);
                    let mut both = lists8.chunks(STRIDE).zip(lists.chunks(STRIDE));
                    assert!(both.all(|(a, b)| (0..8).all(|i| a[i] as i32 == b[i] as i32 + BIAS)));
                } else {
                    let mut out8 = [7u8; 9 * 8];
                    let samples = &mut out8[..];
                    put_warped(source, warp, edge, Target { samples, stride: 9 });
                    assert!(out8.iter().zip(&out).all(|(&a, &b)| a as u16 == b));
                }
            }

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
            for i in 0..64 {
                let (i1, i2) = (i as i32 / 8 - 4, i as i32 % 8 - 4);
                let taps = taps(part[1] + gamma * i2 + delta * i1);
                let sum = (0..8)
                    .map(|k| taps[k as usize] * across(i1 + k - 3, i2))
                    .sum();
                let want = round2(sum, round1);
                let (got, want) = if compound {
                    (lists[i / 8 * STRIDE + i % 8] as i32 + BIAS, want)
                } else {
                    (
                        out[i / 8 * 9 + i % 8] as i32,
                        want.clamp(0, (1 << bit_depth) - 1),
                    )
                };
                assert_eq!(got, want, "case {case} at {i2},{i1}");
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
