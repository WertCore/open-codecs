//! Deblocking filter (H.265 8.7.2).
//!
//! The decoder marks the edges of transform and prediction blocks while it
//! rebuilds the coding tree, so the filter only visits those. It works on one
//! row of coding tree blocks at a time: first the vertical edges of the row,
//! then its horizontal ones, which change up to three luma rows of the row
//! above.

use crate::frame::Strip;
use crate::simd::{I16x8, Sample};
use crate::picture::{PicInfo, SliceParams, CODED, EDGE_PU, EDGE_TU, MODE_INTRA};

/// H.265 table 8-23, tc prime for QP 0..53.
#[doc(hidden)]
pub const TC_TABLE: [i32; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3,
    3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];
/// H.265 table 8-22, beta prime for QP 0..51.
#[doc(hidden)]
pub const BETA_TABLE: [i32; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
    20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
];

/// QP translation for 4:2:0 chroma (H.265 table 8-10).
const CHROMA_QP_420: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];

pub struct Params {
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    /// Whether the loop filter may cross a tile boundary.
    pub filter_across_tiles: bool,
    /// Chroma subsampling factors, which set the chroma edge grid.
    pub sub_w: usize,
    pub sub_h: usize,
    /// 4:2:0 uses the chroma QP table; every other format keeps qPiC.
    pub chroma_420: bool,
    /// The bits in the mode of a block whose samples stay as they are.
    pub keep: u8,
    pub bit_depth: [u32; 2],
}

fn chroma_qp_420(qp: i32) -> i32 {
    match qp {
        ..=29 => qp,
        30..=43 => CHROMA_QP_420[(qp - 30) as usize],
        _ => qp - 6,
    }
}

/// Everything the filter reads.
pub struct Input<'a> {
    pub info: &'a PicInfo,
    /// Per slice parameters, indexed by the slice id of a cell.
    pub slices: &'a [SliceParams],
    pub params: &'a Params,
}

impl Input<'_> {
    /// Boundary strength of the edge between two neighbouring 4x4 cells
    /// (8.7.2.4), if it may be filtered at all. `q` is the block right of or
    /// below the edge, `marks` what the decoder recorded about the edge.
    #[inline(always)]
    fn strength(&self, q: usize, p: usize, marks: u8) -> u8 {
        let info = self.info;
        if (info.modes[q] | info.modes[p]) & MODE_INTRA != 0 {
            return 2;
        }
        if marks & EDGE_TU != 0 && (info.edges[q] | info.edges[p]) & CODED != 0 {
            return 1;
        }
        // Vectors a whole sample or more apart, or other pictures. These are
        // told apart by their order count, which is what the numbers do.
        let (p, q) = (&info.motion[p], &info.motion[q]);
        let far = |a: [i16; 2], b: [i16; 2]| {
            a[0].abs_diff(b[0]) >= 4 || a[1].abs_diff(b[1]) >= 4
        };
        let [p0, p1] = p.pictures();
        let straight = far(p.mv[0], q.mv[0]) || far(p.mv[1], q.mv[1]);
        if p.pictures() == q.pictures() {
            if !straight {
                return 0;
            }
            if p0 != p1 {
                return 1;
            }
        } else if [p1, p0] != q.pictures() {
            return 1;
        }
        (far(p.mv[0], q.mv[1]) || far(p.mv[1], q.mv[0])) as u8
    }

    /// What the filter needs for one segment of an edge, between the cell `q`
    /// at `(x4, y4)` and the one `back` before it, or `None` when it stays as
    /// it is.
    #[inline(always)]
    fn segment(&self, q: usize, back: usize, (x4, y4): (usize, usize), marks: u8) -> Option<Segment> {
        if marks == 0 {
            return None;
        }
        let info = self.info;
        let p = q - back;
        // The parameters of an edge come from the slice of the coding block
        // whose left or top edge it is, which is the q side (8.7.2.3).
        let (x, y) = (4 * x4, 4 * y4);
        let (owner, slice) = match self.slices {
            // Most pictures have one slice, and then only tiles can matter.
            [slice] if self.params.filter_across_tiles => (None, slice),
            slices => {
                let owner = info.owner(x, y);
                (Some(owner), &slices[owner.slice as usize])
            }
        };
        if !slice.deblock {
            return None;
        }
        if let Some(owner) = owner.filter(|_| !(slice.filter_across && self.params.filter_across_tiles)) {
            let other = if back == 1 { info.owner(x - 1, y) } else { info.owner(x, y - 1) };
            if (!slice.filter_across && other.slice != owner.slice)
                || (!self.params.filter_across_tiles && other.tile != owner.tile)
            {
                return None;
            }
        }
        let strength = self.strength(q, p, marks);
        (strength != 0).then(|| Segment {
            strength,
            qp: (info.qp[q] as i32 + info.qp[p] as i32 + 1) >> 1,
            beta_offset: slice.beta_offset,
            tc_offset: slice.tc_offset,
            keep: [p, q].map(|i| info.modes[i] & self.params.keep != 0),
        })
    }

    /// Filters the edges of the rows of cells `cells` in one direction.
    /// `only` limits the filter to one component.
    fn edges<T: Sample>(
        &self,
        planes: &mut [Strip<T>; 3],
        cells: std::ops::Range<usize>,
        vertical: bool,
        only: Option<usize>,
    ) {
        let info = self.info;
        let w4 = info.width4;
        let luma = only.map_or(true, |c| c == 0);
        let chroma: &[usize] = match only {
            None if planes[1].width() != 0 => &[1, 2],
            Some(1) => &[1],
            Some(2) => &[2],
            _ => &[],
        };
        // Luma edges lie on a grid of 8 samples, and chroma edges on a grid of
        // 8 samples of their component. The cells along an edge go in pairs.
        let (back, shift, next) = if vertical { (1, 0, w4) } else { (w4, 2, 1) };
        let mask = EDGE_TU | EDGE_PU;
        // The marks of eight cells in one number. Of a row that ends before,
        // the rest is zero.
        let eight = |row: &[u8]| match row.try_into() {
            Ok(whole) => u64::from_le_bytes(whole),
            Err(_) => {
                let mut whole = [0; 8];
                whole[..row.len()].copy_from_slice(row);
                u64::from_le_bytes(whole)
            }
        };
        let end = cells.end;
        for y4 in cells.step_by(2) {
            if !vertical && y4 == 0 {
                continue;
            }
            let row = info.index(0, y4 * 4);
            let marks = &info.edges[row..][..w4];
            // The other cells of the pairs, if they are in another row.
            let others = if vertical && y4 + 1 < end { &info.edges[row + w4..][..w4] } else { marks };
            for x8 in (0..w4).step_by(8) {
                let part = x8..(x8 + 8).min(w4);
                // Most cells have no edge. What is left of this has two bits
                // for each pair that has one, at the first of its cells.
                let mut pairs = eight(&marks[part.clone()]) >> shift;
                pairs |= if vertical { eight(&others[part]) } else { pairs >> 8 };
                pairs &= 0x0003_0003_0003_0003;
                if vertical && x8 == 0 {
                    pairs &= !3;
                }
                while pairs != 0 {
                    let at = pairs.trailing_zeros() as usize / 16;
                    pairs &= !(3 << (16 * at));
                    let x4 = x8 + 2 * at;
                    let q = row + x4;
                    // The second one is missing at the end of some pictures.
                    let (second, there) = if vertical {
                        ((x4, y4 + 1), y4 + 1 < end)
                    } else {
                        ((x4 + 1, y4), x4 + 1 < w4)
                    };
                    let marks = |q: usize| info.edges[q] >> shift & mask;
                    let segments = [
                        self.segment(q, back, (x4, y4), marks(q)),
                        if there { self.segment(q + next, back, second, marks(q + next)) } else { None },
                    ];
                    if segments.iter().all(Option::is_none) {
                        continue;
                    }
                    if luma {
                        self.luma(&mut planes[0], (x4 * 4, y4 * 4), vertical, &segments);
                    }
                    for &c in chroma {
                        self.chroma(&mut planes[c], c, (x4, y4), vertical, &segments);
                    }
                }
            }
        }
    }

    /// Filters a pair of segments of a luma edge from `(x, y)` on.
    #[inline]
    fn luma<T: Sample>(
        &self,
        plane: &mut Strip<T>,
        (x, y): (usize, usize),
        vertical: bool,
        segments: &[Option<Segment>; 2],
    ) {
        let depth = self.params.bit_depth[0];
        let scale = 1 << (depth - 8);
        let limits = segments.map(|segment| {
            let Some(s) = segment else {
                return Limits::NONE;
            };
            let beta = BETA_TABLE[(s.qp + s.beta_offset).clamp(0, 51) as usize] * scale;
            let index = s.qp + 2 * (s.strength as i32 - 1) + s.tc_offset;
            let tc = TC_TABLE[index.clamp(0, 53) as usize] * scale;
            Limits { beta: beta as i16, tc: tc as i16, keep: s.keep }
        });
        if limits[0].beta | limits[1].beta != 0 {
            pair::<T, 8>(plane, x, y, vertical, |s| luma_lines(s, &limits, depth));
        }
    }

    /// Filters the segments of a chroma edge that begin at a pair of cells. A
    /// segment covers four samples of the component, and has the strength of
    /// the cell at its start (8.7.2.5).
    #[inline]
    fn chroma<T: Sample>(
        &self,
        plane: &mut Strip<T>,
        c: usize,
        (x4, y4): (usize, usize),
        vertical: bool,
        segments: &[Option<Segment>; 2],
    ) {
        let params = self.params;
        // Across the edge only every second one counts with subsampling, and
        // along it every second cell starts a segment.
        let (across, along) = if vertical {
            (x4 % (2 * params.sub_w), params.sub_h)
        } else {
            (y4 % (2 * params.sub_h), params.sub_w)
        };
        if across != 0 || !segments.iter().flatten().any(|s| s.strength == 2) {
            return;
        }
        let depth = params.bit_depth[1];
        let offset = if c == 1 { params.cb_qp_offset } else { params.cr_qp_offset };
        let limits = |segment: &Option<Segment>| {
            let Some(s) = segment.as_ref().filter(|s| s.strength == 2) else {
                return Limits::NONE;
            };
            // Only 4:2:0 maps qPiC through the chroma QP table.
            let qpc = if params.chroma_420 {
                chroma_qp_420(s.qp + offset)
            } else {
                (s.qp + offset).min(51)
            };
            let tc = TC_TABLE[(qpc + 2 + s.tc_offset).clamp(0, 53) as usize] << (depth - 8);
            Limits { beta: 0, tc: tc as i16, keep: s.keep }
        };
        let (x, y) = (x4 * 4 / params.sub_w, y4 * 4 / params.sub_h);
        let limits = match along {
            1 => [limits(&segments[0]), limits(&segments[1])],
            // The pair is one segment.
            _ => [limits(&segments[0]), Limits::NONE],
        };
        if limits[0].tc | limits[1].tc != 0 {
            pair::<T, 4>(plane, x, y, vertical, |s| chroma_lines(s, &limits, depth));
        }
    }

    /// Filters all edges that belong to the rows of cells `cells`, which are
    /// those of one coding tree block row. The rows have to be decoded, and
    /// the ones above them filtered.
    pub fn filter<T: Sample>(
        &self,
        planes: &mut [Strip<T>; 3],
        cells: std::ops::Range<usize>,
        only: Option<usize>,
    ) {
        self.edges(planes, cells.clone(), true, only);
        self.edges(planes, cells, false, only);
    }
}

/// One segment of an edge that may change.
#[derive(Clone, Copy)]
struct Segment {
    strength: u8,
    qp: i32,
    beta_offset: i32,
    tc_offset: i32,
    /// The sides, p and q, that must not change.
    keep: [bool; 2],
}

/// How far the filter goes in one segment (8.7.2.5.3).
#[derive(Clone, Copy, Debug)]
#[doc(hidden)]
pub struct Limits {
    pub beta: i16,
    pub tc: i16,
    pub keep: [bool; 2],
}

impl Limits {
    /// For a segment that stays as it is.
    pub const NONE: Limits = Limits { beta: 0, tc: 0, keep: [false; 2] };
}

/// Filters eight lines across an edge at `(x, y)`: `f` gets the `N` samples of
/// each line, half of them on each side, in vectors by their distance to the
/// edge, and gives back the new ones, or `None` if nothing changes. Four lines
/// at the end of a picture are followed by copies of the last one.
#[inline(always)]
fn pair<T: Sample, const N: usize>(
    plane: &mut Strip<T>,
    x: usize,
    y: usize,
    vertical: bool,
    f: impl FnOnce([I16x8; N]) -> Option<[I16x8; N]>,
) {
    let w = plane.width();
    let zero = I16x8::splat(0);
    if vertical {
        // Always eight samples across, for the transposition.
        let at = plane.at(x, y) - 4;
        let block = &mut plane.data_mut()[at..];
        let lines = if 7 * w + 8 <= block.len() { 8 } else { 4 };
        let row = |i: usize| &block[i.min(lines - 1) * w..][..8];
        let rows = std::array::from_fn(|i| T::load(row(i).try_into().expect("eight samples")));
        let mut columns = I16x8::transpose8(rows);
        let first = 4 - N / 2;
        let Some(new) = f(std::array::from_fn(|k| columns[first + k])) else {
            return;
        };
        columns[first..first + N].copy_from_slice(&new);
        for (i, v) in I16x8::transpose8(columns).into_iter().take(lines).enumerate() {
            let to = &mut block[i * w..][..8];
            T::store(v, to.try_into().expect("eight samples"));
        }
    } else {
        let at = plane.at(x, y - N / 2);
        let n = (w - x).min(8);
        let block = &mut plane.data_mut()[at..];
        let mut old = [zero; N];
        for (k, v) in old.iter_mut().enumerate() {
            let from = &block[k * w..][..n];
            *v = match from.try_into() {
                Ok(whole) => T::load(whole),
                Err(_) => T::load(&std::array::from_fn(|i| from[i.min(n - 1)])),
            };
        }
        let Some(new) = f(old) else {
            return;
        };
        for (k, v) in new.into_iter().enumerate() {
            let to = &mut block[k * w..][..n];
            if let Ok(whole) = (&mut *to).try_into() {
                T::store(v, whole);
            } else {
                let mut whole = [T::default(); 8];
                T::store(v, &mut whole);
                to.copy_from_slice(&whole[..n]);
            }
        }
    }
}

/// The value of each of two segments in its four lanes.
#[inline(always)]
fn by_segment(limits: &[Limits; 2], f: impl Fn(&Limits) -> i16) -> I16x8 {
    I16x8::halves(f(&limits[0]), f(&limits[1]))
}

/// Filters two segments of a luma edge (8.7.2.5.3, 8.7.2.5.6, 8.7.2.5.7).
#[inline(always)]
fn luma_lines(s: [I16x8; 8], limits: &[Limits; 2], depth: u32) -> Option<[I16x8; 8]> {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = s;
    let beta = by_segment(limits, |l| l.beta);
    let tc = by_segment(limits, |l| l.tc);
    // The decisions are made on the first and the last line of a segment,
    // which are the first lane and, reversed, the last one of each half.
    let both = |v: I16x8| v.add(v.reverse_halves()).first_of_halves();
    let bend = |a: I16x8, b: I16x8, c: I16x8| a.add(c).abs_diff(b.add(b));
    let (dp, dq) = (bend(p2, p1, p0), bend(q2, q1, q0));
    let (smooth_p, smooth_q) = (both(dp), both(dq));
    let on = smooth_p.add(smooth_q).less(beta);
    if on.is_zero() {
        return None;
    }
    let d = dp.add(dq);
    let flat = p3.abs_diff(p0).add(q0.abs_diff(q3)).less(beta.shr::<3>());
    let (tc2, tc5) = (tc.add(tc), tc.add(tc).add(tc.add(tc)).add(tc));
    let near = p0.abs_diff(q0).less(tc5.add(I16x8::splat(1)).shr::<1>());
    let strong = d.add(d).less(beta.shr::<2>()).and(flat).and(near);
    let strong = strong.and(strong.reverse_halves()).first_of_halves().and(on);

    let two = I16x8::splat(2);
    let zero = I16x8::splat(0);
    let clip = |v: I16x8, limit: I16x8| v.max(zero.sub(limit)).min(limit);
    let mut out = s;
    if !on.without(strong).is_zero() {
        // delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4
        let (step, outer) = (q0.sub(p0), q1.sub(p1));
        let three = |v: I16x8| v.add(v).add(v);
        let third = three(step).sub(outer);
        let delta = if depth < 12 {
            three(third).add(I16x8::splat(8)).shr::<4>()
        } else {
            // Three times this may not fit, so 16ths and the rest apart.
            let rest = third.and(I16x8::splat(15));
            three(third.shr::<4>()).add(three(rest).add(I16x8::splat(8)).shr::<4>())
        };
        // Lines that differ this much show an edge of the picture itself.
        let on = on.and(delta.abs_diff(zero).less(tc5.add(tc5)));
        let delta = clip(delta, tc);
        let half = tc.shr::<1>();
        let side = beta.add(beta.shr::<1>()).shr::<3>();
        let inner = |p2: I16x8, p1: I16x8, p0: I16x8, delta: I16x8| {
            let middle = p2.add(p0).add(I16x8::splat(1)).shr::<1>();
            clip(middle.sub(p1).add(delta).shr::<1>(), half)
        };
        let dp = inner(p2, p1, p0, delta).and(on).and(smooth_p.less(side));
        let dq = inner(q2, q1, q0, zero.sub(delta)).and(on).and(smooth_q.less(side));
        let delta = delta.and(on);
        out[2] = p1.add(dp);
        out[3] = p0.add(delta);
        out[4] = q0.sub(delta);
        out[5] = q1.add(dq);
    }
    if !strong.is_zero() {
        let sum = p1.add(p0).add(q0);
        let sum_q = p0.add(q0).add(q1);
        let new = |old: I16x8, v: I16x8| old.add(clip(v.sub(old), tc2));
        let four = I16x8::splat(4);
        // Each is the rounded mean that 8.7.2.5.7 has, from shared parts.
        out[3] = strong.select(new(p0, sum.add(sum).add(p2).add(q1).add(four).shr::<3>()), out[3]);
        out[2] = strong.select(new(p1, sum.add(p2).add(two).shr::<2>()), out[2]);
        let far = p3.add(p2).add(p3).add(p2).add(p2);
        out[1] = strong.select(new(p2, far.add(sum).add(four).shr::<3>()), out[1]);
        out[4] = strong.select(new(q0, sum_q.add(sum_q).add(q2).add(p1).add(four).shr::<3>()), out[4]);
        out[5] = strong.select(new(q1, sum_q.add(q2).add(two).shr::<2>()), out[5]);
        let far = q3.add(q2).add(q3).add(q2).add(q2);
        out[6] = strong.select(new(q2, far.add(sum_q).add(four).shr::<3>()), out[6]);
    }
    Some(finish(s, out, limits, depth))
}

/// Filters two segments of a chroma edge (8.7.2.5.8).
#[inline(always)]
fn chroma_lines(s: [I16x8; 4], limits: &[Limits; 2], depth: u32) -> Option<[I16x8; 4]> {
    let [p1, p0, q0, q1] = s;
    let tc = by_segment(limits, |l| l.tc);
    let step = q0.sub(p0);
    let step = step.add(step);
    let delta = step.add(step).add(p1).sub(q1).add(I16x8::splat(4)).shr::<3>();
    let delta = delta.max(I16x8::splat(0).sub(tc)).min(tc);
    Some(finish(s, [p1, p0.add(delta), q0.sub(delta), q1], limits, depth))
}

/// Clamps new samples to their range, and puts back the sides that must not
/// change.
#[inline(always)]
fn finish<const N: usize>(
    old: [I16x8; N],
    mut new: [I16x8; N],
    limits: &[Limits; 2],
    depth: u32,
) -> [I16x8; N] {
    let max = ((1u32 << depth) - 1) as i16;
    for v in &mut new[1..N - 1] {
        *v = v.clamp(0, max);
    }
    for side in 0..2 {
        if limits.iter().any(|l| l.keep[side]) {
            let keep = by_segment(limits, |l| -(l.keep[side] as i16));
            for k in side * N / 2..(side + 1) * N / 2 {
                new[k] = keep.select(old[k], new[k]);
            }
        }
    }
    new
}

/// Filters an edge between the samples before `data[at]` and those from there on,
/// for encoders: two segments of four lines each, of which the second may be
/// missing at the end of the picture. Rows are `stride` apart.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn filter_edge<T: Sample>(
    data: &mut [T],
    at: usize,
    stride: usize,
    vertical: bool,
    chroma: bool,
    both: bool,
    limits: &[Limits; 2],
    depth: u32,
) {
    let load = |from: &[T]| T::load(from[..8].try_into().expect("eight samples"));
    let lines = if both { 8 } else { 4 };
    if vertical {
        let block = &mut data[at - 4..];
        let mut columns = I16x8::transpose8(std::array::from_fn(|i| load(&block[i.min(lines - 1) * stride..])));
        if chroma {
            let Some(new) = chroma_lines(std::array::from_fn(|k| columns[2 + k]), limits, depth) else { return };
            columns[2..6].copy_from_slice(&new);
        } else {
            let Some(new) = luma_lines(columns, limits, depth) else { return };
            columns = new;
        }
        for (i, v) in I16x8::transpose8(columns).into_iter().take(lines).enumerate() {
            T::store(v, (&mut block[i * stride..][..8]).try_into().expect("eight samples"));
        }
        return;
    }
    fn across<T: Sample, const N: usize>(
        block: &mut [T], stride: usize, lines: usize, f: impl FnOnce([I16x8; N]) -> Option<[I16x8; N]>,
    ) {
        let row = |k: usize| std::array::from_fn(|i| block[k * stride + i.min(lines - 1)]);
        let Some(new) = f(std::array::from_fn(|k| T::load(&row(k)))) else { return };
        for (k, v) in new.into_iter().enumerate() {
            let mut whole = [T::default(); 8];
            T::store(v, &mut whole);
            block[k * stride..][..lines].copy_from_slice(&whole[..lines]);
        }
    }
    if chroma {
        across(&mut data[at - 2 * stride..], stride, lines, |s| chroma_lines(s, limits, depth));
    } else {
        across(&mut data[at - 4 * stride..], stride, lines, |s| luma_lines(s, limits, depth));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One line of a luma segment (8.7.2.5.6, 8.7.2.5.7) after its decisions.
    fn line(s: [i32; 8], strong: bool, inner: [bool; 2], tc: i32) -> [i32; 8] {
        let [p3, p2, p1, p0, q0, q1, q2, q3] = s;
        if strong {
            let near = |v: i32, sum: i32| v + (sum - v).clamp(-2 * tc, 2 * tc);
            return [
                p3,
                near(p2, (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3),
                near(p1, (p2 + p1 + p0 + q0 + 2) >> 2),
                near(p0, (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3),
                near(q0, (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3),
                near(q1, (p0 + q0 + q1 + q2 + 2) >> 2),
                near(q2, (p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3),
                q3,
            ];
        }
        let delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
        if delta.abs() >= tc * 10 {
            return s;
        }
        let delta = delta.clamp(-tc, tc);
        let half = tc >> 1;
        let dp = ((((p2 + p0 + 1) >> 1) - p1 + delta) >> 1).clamp(-half, half);
        let dq = ((((q2 + q0 + 1) >> 1) - q1 - delta) >> 1).clamp(-half, half);
        [
            p3,
            p2,
            p1 + dp * inner[0] as i32,
            p0 + delta,
            q0 - delta,
            q1 + dq * inner[1] as i32,
            q2,
            q3,
        ]
    }

    /// Four lines of a luma edge as 8.7.2.5.3 has them.
    fn luma_segment(lines: [[i32; 8]; 4], limits: Limits, max: i32) -> [[i32; 8]; 4] {
        let (beta, tc) = (limits.beta as i32, limits.tc as i32);
        let bend = |a: i32, b: i32, c: i32| (a - 2 * b + c).abs();
        let ends = [lines[0], lines[3]];
        let dp = ends.map(|l| bend(l[1], l[2], l[3]));
        let dq = ends.map(|l| bend(l[6], l[5], l[4]));
        if dp[0] + dq[0] + dp[1] + dq[1] >= beta {
            return lines;
        }
        let strong = (0..2).all(|n| {
            let l = &ends[n];
            2 * (dp[n] + dq[n]) < beta >> 2
                && (l[0] - l[3]).abs() + (l[4] - l[7]).abs() < beta >> 3
                && (l[3] - l[4]).abs() < (5 * tc + 1) >> 1
        });
        let side = (beta + (beta >> 1)) >> 3;
        let inner = [dp[0] + dp[1] < side, dq[0] + dq[1] < side];
        lines.map(|old| {
            let mut new = line(old, strong, inner, tc).map(|v| v.clamp(0, max));
            for side in 0..2 {
                if limits.keep[side] {
                    new[4 * side..][..4].copy_from_slice(&old[4 * side..][..4]);
                }
            }
            new
        })
    }

    fn chroma_line([p1, p0, q0, q1]: [i32; 4], limits: Limits, max: i32) -> [i32; 4] {
        let tc = limits.tc as i32;
        let delta = (((q0 - p0) * 4 + p1 - q1 + 4) >> 3).clamp(-tc, tc);
        let new = [(p0 + delta).clamp(0, max), (q0 - delta).clamp(0, max)];
        [p1, if limits.keep[0] { p0 } else { new[0] }, if limits.keep[1] { q0 } else { new[1] }, q1]
    }

    /// Eight lines across an edge in the middle of a plane, in both directions,
    /// for steps and noise that lead to all decisions.
    #[test]
    fn edges_match_the_definition() {
        let mut seed = 5u32;
        let mut next = |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            ((seed >> 16) % n) as i32
        };
        let mut seen = [0; 2];
        for round in 0..12_000 {
            let depth = [8, 10, 12][round % 3];
            let (max, scale) = ((1 << depth) - 1, 1 << (depth - 8));
            let base = [0, 128 * scale, max][next(3) as usize];
            let (step, noise) = ((next(80) - 40) * scale, 1 + next(6) * scale);
            let mut samples = vec![0u16; 16 * 16];
            for (i, v) in samples.iter_mut().enumerate() {
                let side = if i % 16 < 8 { 0 } else { step };
                *v = (base + side + next(noise as u32)).clamp(0, max) as u16;
            }
            let limits = [0; 2].map(|_| Limits {
                beta: (next(65) * scale) as i16,
                tc: (next(25) * scale) as i16,
                keep: [next(8) == 0, next(8) == 0],
            });
            let old: [[i32; 16]; 8] =
                std::array::from_fn(|y| std::array::from_fn(|x| samples[(y + 4) * 16 + x] as i32));
            let across = |y: usize| -> [i32; 8] { old[y][4..12].try_into().unwrap() };
            let mut luma = old;
            for half in 0..2 {
                let lines = std::array::from_fn(|i| across(4 * half + i));
                let new = luma_segment(lines, limits[half], max);
                seen[(new != lines) as usize] += 1;
                for i in 0..4 {
                    luma[4 * half + i][4..12].copy_from_slice(&new[i]);
                }
            }
            let mut chroma = old;
            for (y, row) in chroma.iter_mut().enumerate() {
                let new = chroma_line(row[6..10].try_into().unwrap(), limits[y / 4], max);
                row[6..10].copy_from_slice(&new);
            }
            for vertical in [true, false] {
                let turned: Vec<u16> = (0..256)
                    .map(|i| if vertical { samples[i] } else { samples[i % 16 * 16 + i / 16] })
                    .collect();
                let (x, y) = if vertical { (8, 4) } else { (4, 8) };
                for (want, is_luma) in [(&luma, true), (&chroma, false)] {
                    let mut got = turned.clone();
                    let mut plane = Strip::new(&mut got, 16, 16);
                    if is_luma {
                        pair::<_, 8>(&mut plane, x, y, vertical, |s| luma_lines(s, &limits, depth));
                    } else {
                        pair::<_, 4>(&mut plane, x, y, vertical, |s| chroma_lines(s, &limits, depth));
                    }
                    for i in 0..256 {
                        let (line, at) = if vertical { (i / 16, i % 16) } else { (i % 16, i / 16) };
                        let want = match line {
                            4..=11 => want[line - 4][at],
                            _ => turned[i] as i32,
                        };
                        let place = (round, vertical, is_luma, line, at);
                        assert_eq!(got[i] as i32, want, "{place:?} {limits:?}");
                    }
                }
            }
        }
        assert!(seen.iter().all(|&n| n > 3000), "{seen:?}");
    }
}
