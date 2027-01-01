//! In-loop deblocking filter (RFC 6386 section 15): simple and normal
//! filters, common adjustment procedure, and control-parameter
//! derivation (section 15.4).
//!
//! Every edge filter works on 16 places along the edge at once. Those that
//! lie side by side are one vector per row; across a vertical edge the
//! samples are transposed, in whatever order of the 16 is cheapest.

use crate::simd::Simd;

/// Interior limit from filter level and sharpness (section 15.4).
pub fn interior_limit(level: i32, sharpness: i32) -> i32 {
    let mut il = level;
    if sharpness != 0 {
        il >>= if sharpness > 4 { 2 } else { 1 };
        if il > 9 - sharpness {
            il = 9 - sharpness;
        }
    }
    if il < 1 {
        1
    } else {
        il
    }
}

/// High-edge-variance threshold (section 15.4).
pub fn hev_threshold(level: i32, keyframe: bool) -> i32 {
    let mut t = if level >= 15 { 1 } else { 0 };
    if level >= 40 {
        t += 1;
    }
    if level >= 20 && !keyframe {
        t += 1;
    }
    t
}

/// Inter-macroblock edge limit (section 15.4).
pub fn mb_edge_limit(level: i32, interior: i32) -> i32 {
    (level + 2) * 2 + interior
}

/// Inter-subblock edge limit (section 15.4).
pub fn subblock_edge_limit(level: i32, interior: i32) -> i32 {
    level * 2 + interior
}

/// What the filter of a macroblock depends on (section 15.4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    /// 0 means that the macroblock is not filtered.
    pub level: u8,
    pub mb_edge: u8,
    pub subblock_edge: u8,
    pub interior: u8,
    pub hev_threshold: u8,
}

impl Limits {
    pub fn new(level: i32, sharpness: i32, keyframe: bool) -> Limits {
        let interior = interior_limit(level, sharpness);
        Limits {
            level: level as u8,
            mb_edge: mb_edge_limit(level, interior) as u8,
            subblock_edge: subblock_edge_limit(level, interior) as u8,
            interior: interior as u8,
            hev_threshold: hev_threshold(level, keyframe) as u8,
        }
    }
}

/// Changes of bytes with a sign between them and the samples.
#[inline(always)]
fn flip<S: Simd>(v: S::B) -> S::B {
    S::xor(v, S::splat(0x80))
}

/// `common_adjust` (section 15.2) of p0 and q0 with a sign, given the outer
/// difference to include and where to filter. Also returns what q0 lost.
#[inline(always)]
fn adjust<S: Simd>(outer: S::B, p0: S::B, q0: S::B, mask: S::B) -> [S::B; 3] {
    // Saturating three times is saturating once: all three go one way.
    let d = S::sub_i8(q0, p0);
    let a = S::and(S::add_i8(S::add_i8(S::add_i8(outer, d), d), d), mask);
    let b = S::eighth_i8(S::add_i8(a, S::splat(3)));
    let a = S::eighth_i8(S::add_i8(a, S::splat(4)));
    [S::add_i8(p0, b), S::sub_i8(q0, a), a]
}

/// Whether the difference across the edge is small enough to filter.
#[inline(always)]
fn small_step<S: Simd>(p1: S::B, p0: S::B, q0: S::B, q1: S::B, limit: u8) -> S::B {
    let step = S::twice_and_half(S::distance(p0, q0), S::distance(p1, q1));
    S::at_most(step, S::splat(limit))
}

/// Simple filter (section 15.2) of p1, p0, q0 and q1.
#[inline(always)]
fn simple<S: Simd>([p1, p0, q0, q1]: [S::B; 4], limit: u8) -> [S::B; 4] {
    let mask = small_step::<S>(p1, p0, q0, q1, limit);
    let outer = S::sub_i8(flip::<S>(p1), flip::<S>(q1));
    let [new_p0, new_q0, _] = adjust::<S>(outer, flip::<S>(p0), flip::<S>(q0), mask);
    [p1, flip::<S>(new_p0), flip::<S>(new_q0), q1]
}

/// Where the normal filter applies at all, and where the variance is high
/// (section 15.3).
#[inline(always)]
fn conditions<S: Simd>(v: &[S::B; 8], limits: &Limits, edge_limit: u8) -> (S::B, S::B) {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = *v;
    let near = S::max(S::distance(p1, p0), S::distance(q1, q0));
    let far = S::max(
        S::max(S::distance(p3, p2), S::distance(p2, p1)),
        S::max(S::distance(q3, q2), S::distance(q2, q1)),
    );
    let flat = S::at_most(S::max(near, far), S::splat(limits.interior));
    let mask = S::and(small_step::<S>(p1, p0, q0, q1, edge_limit), flat);
    let low = S::at_most(near, S::splat(limits.hev_threshold));
    (mask, low)
}

/// Normal filter between subblocks (section 15.3 `subblock_filter`). Returns
/// p1, p0, q0 and q1.
#[inline(always)]
fn normal_subblock<S: Simd>(v: &[S::B; 8], limits: &Limits) -> [S::B; 4] {
    let (mask, low) = conditions::<S>(v, limits, limits.subblock_edge);
    let [p1, p0, q0, q1] = [v[2], v[3], v[4], v[5]].map(|v| flip::<S>(v));
    let outer = S::and_not(S::sub_i8(p1, q1), low);
    let [p0, q0, a] = adjust::<S>(outer, p0, q0, mask);
    let a = S::and(S::half_up_i8(a), low);
    [S::add_i8(p1, a), p0, q0, S::sub_i8(q1, a)].map(|v| flip::<S>(v))
}

/// Normal filter between macroblocks (section 15.3 `MBfilter`).
#[inline(always)]
fn normal_mb<S: Simd>(v: &[S::B; 8], limits: &Limits) -> [S::B; 8] {
    let (mask, low) = conditions::<S>(v, limits, limits.mb_edge);
    let [p2, p1, p0, q0, q1, q2] = [v[1], v[2], v[3], v[4], v[5], v[6]].map(|v| flip::<S>(v));
    let d = S::sub_i8(q0, p0);
    let w = S::add_i8(S::add_i8(S::add_i8(S::sub_i8(p1, q1), d), d), d);
    let w = S::and(w, mask);
    // One of the two is zero and changes nothing.
    let high = S::and_not(w, low);
    let b = S::eighth_i8(S::add_i8(high, S::splat(3)));
    let a = S::eighth_i8(S::add_i8(high, S::splat(4)));
    let (p0, q0) = (S::add_i8(p0, b), S::sub_i8(q0, a));
    let [a27, a18, a9] = S::ninths(S::and(w, low));
    [
        v[0],
        flip::<S>(S::add_i8(p2, a9)),
        flip::<S>(S::add_i8(p1, a18)),
        flip::<S>(S::add_i8(p0, a27)),
        flip::<S>(S::sub_i8(q0, a27)),
        flip::<S>(S::sub_i8(q1, a18)),
        flip::<S>(S::sub_i8(q2, a9)),
        v[7],
    ]
}

/// The 8 columns around a vertical edge from 8 rows at each of two places.
///
/// # Safety
/// 8 bytes can be read in each of the rows.
#[inline(always)]
unsafe fn load_columns<S: Simd>(at: [*const u8; 2], stride: usize) -> [S::B; 8] {
    let row = |i: usize| S::load8(at[i / 8].add(i % 8 * stride));
    let pair = |i: usize| S::zip_lo(row(i), row(i + 4));
    let (a, b, c, d) = (pair(0), pair(1), pair(2), pair(3));
    let (e, f, g, h) = (pair(8), pair(9), pair(10), pair(11));
    let (ac0, ac1) = (S::zip_lo(a, c), S::zip_hi(a, c));
    let (bd0, bd1) = (S::zip_lo(b, d), S::zip_hi(b, d));
    let (eg0, eg1) = (S::zip_lo(e, g), S::zip_hi(e, g));
    let (fh0, fh1) = (S::zip_lo(f, h), S::zip_hi(f, h));
    let first = [S::zip_lo(ac0, bd0), S::zip_hi(ac0, bd0), S::zip_lo(ac1, bd1), S::zip_hi(ac1, bd1)];
    let last = [S::zip_lo(eg0, fh0), S::zip_hi(eg0, fh0), S::zip_lo(eg1, fh1), S::zip_hi(eg1, fh1)];
    [
        S::zip_lo64(first[0], last[0]),
        S::zip_hi64(first[0], last[0]),
        S::zip_lo64(first[1], last[1]),
        S::zip_hi64(first[1], last[1]),
        S::zip_lo64(first[2], last[2]),
        S::zip_hi64(first[2], last[2]),
        S::zip_lo64(first[3], last[3]),
        S::zip_hi64(first[3], last[3]),
    ]
}

/// Puts back what [`load_columns`] gave.
///
/// # Safety
/// 8 bytes can be written in each of the rows.
#[inline(always)]
unsafe fn store_columns<S: Simd>(at: [*mut u8; 2], stride: usize, v: [S::B; 8]) {
    let zip = |a, b| [S::zip_lo(a, b), S::zip_hi(a, b)];
    let (c01, c23, c45, c67) = (zip(v[0], v[1]), zip(v[2], v[3]), zip(v[4], v[5]), zip(v[6], v[7]));
    for half in 0..2 {
        let (a, b) = (c01[half], c23[half]);
        let (c, d) = (c45[half], c67[half]);
        let left = [S::zip_lo16(a, b), S::zip_hi16(a, b)];
        let right = [S::zip_lo16(c, d), S::zip_hi16(c, d)];
        for i in 0..2 {
            let rows01 = S::zip_lo32(left[i], right[i]);
            let rows23 = S::zip_hi32(left[i], right[i]);
            let p = at[half].add(4 * i * stride);
            S::store8(p, rows01);
            S::store8(p.add(stride), S::zip_hi64(rows01, rows01));
            S::store8(p.add(2 * stride), rows23);
            S::store8(p.add(3 * stride), S::zip_hi64(rows23, rows23));
        }
    }
}

/// The same for the four columns in the middle. `at` is the first of them.
///
/// # Safety
/// 4 bytes can be written in each of the rows.
#[inline(always)]
unsafe fn store_middle<S: Simd>(at: [*mut u8; 2], stride: usize, v: [S::B; 4]) {
    let zip = |a, b| [S::zip_lo(a, b), S::zip_hi(a, b)];
    let (left, right) = (zip(v[0], v[1]), zip(v[2], v[3]));
    for half in 0..2 {
        let (a, b) = (left[half], right[half]);
        for (i, rows) in [S::zip_lo16(a, b), S::zip_hi16(a, b)].into_iter().enumerate() {
            let p = at[half].add(4 * i * stride);
            S::store4x4([p, p.add(stride), p.add(2 * stride), p.add(3 * stride)], rows);
        }
    }
}

/// One row of 16 places: 8 at each of two pointers.
#[inline(always)]
unsafe fn load_two<S: Simd>(at: [*const u8; 2], offset: isize) -> S::B {
    S::zip_lo64(S::load8(at[0].offset(offset)), S::load8(at[1].offset(offset)))
}

#[inline(always)]
unsafe fn store_two<S: Simd>(at: [*mut u8; 2], offset: isize, v: S::B) {
    S::store8(at[0].offset(offset), v);
    S::store8(at[1].offset(offset), S::zip_hi64(v, v));
}

/// Vertical edge through two groups of 8 rows.
///
/// # Safety
/// The 4 bytes before and after the edge can be accessed in each of the rows.
#[inline(always)]
unsafe fn vertical<S: Simd>(at: [*mut u8; 2], stride: usize, limits: &Limits, mb_edge: bool) {
    let v = load_columns::<S>(at.map(|p| p.sub(4) as *const u8), stride);
    if mb_edge {
        store_columns::<S>(at.map(|p| p.sub(4)), stride, normal_mb::<S>(&v, limits));
    } else {
        store_middle::<S>(at.map(|p| p.sub(2)), stride, normal_subblock::<S>(&v, limits));
    }
}

/// Horizontal edge above two groups of 8 columns.
///
/// # Safety
/// The 8 columns can be accessed in the 4 rows before and after the edge.
#[inline(always)]
unsafe fn horizontal<S: Simd>(at: [*mut u8; 2], stride: usize, limits: &Limits, mb_edge: bool) {
    let row = |i: usize| (i as isize - 4) * stride as isize;
    let mut v = [S::splat(0); 8];
    for i in 0..8 {
        v[i] = load_two::<S>(at.map(|p| p as *const u8), row(i));
    }
    if mb_edge {
        let v = normal_mb::<S>(&v, limits);
        for i in 1..7 {
            store_two::<S>(at, row(i), v[i]);
        }
    } else {
        let v = normal_subblock::<S>(&v, limits);
        for i in 0..4 {
            store_two::<S>(at, row(i + 2), v[i]);
        }
    }
}

/// Filters the edges of one macroblock in the order of section 15.1: the left
/// one, the vertical ones inside, the top one, the horizontal ones inside.
/// `y` is its place in the luma plane, `c` that in both chroma planes. `inner`
/// says whether the edges of its subblocks are filtered.
#[inline(always)]
pub fn normal_macroblock<S: Simd>(
    planes: [&mut [u8]; 3],
    [y, c]: [usize; 2],
    [y_stride, c_stride]: [usize; 2],
    (left, top, inner): (bool, bool, bool),
    limits: &Limits,
) {
    let [luma, u, v] = planes;
    let above = if top { 4 } else { 0 };
    let before = if left { 4 } else { 0 };
    let inside = |len: usize, at: usize, stride: usize, size: usize| {
        at >= above * stride + before && at + (size - 1) * stride + size <= len
    };
    assert!(inside(luma.len(), y, y_stride, 16));
    assert!(inside(u.len(), c, c_stride, 8) && inside(v.len(), c, c_stride, 8));
    // SAFETY: the macroblock, and the 4 samples before it in those directions
    // in which edges are filtered, lie in the planes.
    unsafe {
        let luma = luma.as_mut_ptr().add(y);
        let chroma = [u.as_mut_ptr().add(c), v.as_mut_ptr().add(c)];
        let halves = |p: *mut u8| [p, p.add(8 * y_stride)];
        if left {
            vertical::<S>(halves(luma), y_stride, limits, true);
            vertical::<S>(chroma, c_stride, limits, true);
        }
        if inner {
            for x in [4, 8, 12] {
                vertical::<S>(halves(luma.add(x)), y_stride, limits, false);
            }
            vertical::<S>(chroma.map(|p| p.add(4)), c_stride, limits, false);
        }
        let halves = |p: *mut u8| [p, p.add(8)];
        if top {
            horizontal::<S>(halves(luma), y_stride, limits, true);
            horizontal::<S>(chroma, c_stride, limits, true);
        }
        if inner {
            for y in [4, 8, 12] {
                horizontal::<S>(halves(luma.add(y * y_stride)), y_stride, limits, false);
            }
            horizontal::<S>(chroma.map(|p| p.add(4 * c_stride)), c_stride, limits, false);
        }
    }
}

/// The same with the simple filter, which leaves chroma alone.
#[inline(always)]
pub fn simple_macroblock<S: Simd>(
    luma: &mut [u8],
    at: usize,
    stride: usize,
    (left, top, inner): (bool, bool, bool),
    limits: &Limits,
) {
    let above = if top { 4 } else { 0 };
    assert!(at >= above * stride + if left { 4 } else { 0 });
    assert!(at + 15 * stride + 16 <= luma.len());
    // SAFETY: as in `normal_macroblock`.
    unsafe {
        let luma = luma.as_mut_ptr().add(at);
        for x in (0..16).step_by(4) {
            if if x == 0 { left } else { inner } {
                let limit = if x == 0 { limits.mb_edge } else { limits.subblock_edge };
                let at = [luma.add(x), luma.add(x + 8 * stride)];
                let v = load_columns::<S>(at.map(|p| p.sub(4) as *const u8), stride);
                let v = simple::<S>([v[2], v[3], v[4], v[5]], limit);
                store_middle::<S>(at.map(|p| p.sub(2)), stride, v);
            }
        }
        for y in (0..16).step_by(4) {
            if if y == 0 { top } else { inner } {
                let limit = if y == 0 { limits.mb_edge } else { limits.subblock_edge };
                let edge = luma.add(y * stride);
                let row = |i: isize| edge.offset(i * stride as isize);
                let v = [row(-2), row(-1), row(0), row(1)].map(|p| S::load16(p));
                let v = simple::<S>(v, limit);
                S::store16(row(-1), v[1]);
                S::store16(row(0), v[2]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{Arrays, Native};

    // One place along an edge at a time, as section 15 writes it.

    /// Clamp to signed 8-bit range (spec `c`).
    fn c(v: i32) -> i32 {
        if v < -128 {
            -128
        } else if v < 128 {
            v
        } else {
            127
        }
    }

    fn u2s(v: i32) -> i32 {
        v - 128
    }

    fn s2u(v: i32) -> i32 {
        c(v) + 128
    }

    /// `common_adjust` (section 15.2): adjust the two edge pixels.
    /// Takes pixel values (p1, p0 | q0, q1); returns (new_p0, new_q0, a)
    /// where `a` is the adjustment subtracted from q0.
    fn common_adjust(use_outer: bool, p1: i32, p0: i32, q0: i32, q1: i32) -> (i32, i32, i32) {
        let (p1, p0, q0, q1) = (u2s(p1), u2s(p0), u2s(q0), u2s(q1));
        let a0 = c((if use_outer { c(p1 - q1) } else { 0 }) + 3 * (q0 - p0));
        let b = c(a0 + 3) >> 3;
        let a = c(a0 + 4) >> 3;
        let new_q0 = s2u(q0 - a);
        let new_p0 = s2u(p0 + b);
        (new_p0, new_q0, a)
    }

    fn filter_yes(
        interior_limit: i32,
        edge_limit: i32,
        seg: &[i32; 8],
    ) -> bool {
        // seg = [p3, p2, p1, p0, q0, q1, q2, q3] (pixel values; differences
        // are identical in the signed domain).
        let (p3, p2, p1, p0, q0, q1, q2, q3) = (
            seg[0], seg[1], seg[2], seg[3], seg[4], seg[5], seg[6], seg[7],
        );
        (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 <= edge_limit
            && (p3 - p2).abs() <= interior_limit
            && (p2 - p1).abs() <= interior_limit
            && (p1 - p0).abs() <= interior_limit
            && (q3 - q2).abs() <= interior_limit
            && (q2 - q1).abs() <= interior_limit
            && (q1 - q0).abs() <= interior_limit
    }

    fn hev(threshold: i32, p1: i32, p0: i32, q0: i32, q1: i32) -> bool {
        (p1 - p0).abs() > threshold || (q1 - q0).abs() > threshold
    }

    /// Simple filter segment (section 15.2): adjusts seg[3] (p0) and
    /// seg[4] (q0) in place when the edge difference is within `limit`.
    fn simple_segment(limit: i32, seg: &mut [i32; 8]) {
        if (seg[3] - seg[4]).abs() * 2 + (seg[2] - seg[5]).abs() / 2 <= limit {
            let (np0, nq0, _) = common_adjust(true, seg[2], seg[3], seg[4], seg[5]);
            seg[3] = np0;
            seg[4] = nq0;
        }
    }

    /// Normal-filter subblock segment (section 15.3 `subblock_filter`):
    /// may adjust seg[2..6] (p1, p0, q0, q1).
    fn subblock_segment(
        hev_threshold: i32,
        interior_limit: i32,
        edge_limit: i32,
        seg: &mut [i32; 8],
    ) {
        if filter_yes(interior_limit, edge_limit, seg) {
            let hv = hev(hev_threshold, seg[2], seg[3], seg[4], seg[5]);
            let (np0, nq0, a) = common_adjust(hv, seg[2], seg[3], seg[4], seg[5]);
            seg[3] = np0;
            seg[4] = nq0;
            if !hv {
                let a2 = (a + 1) >> 1;
                seg[5] = s2u(u2s(seg[5]) - a2);
                seg[2] = s2u(u2s(seg[2]) + a2);
            }
        }
    }

    /// Normal-filter inter-macroblock segment (section 15.3 `MBfilter`):
    /// may adjust seg[1..7] (p2, p1, p0, q0, q1, q2).
    fn mb_segment(
        hev_threshold: i32,
        interior_limit: i32,
        edge_limit: i32,
        seg: &mut [i32; 8],
    ) {
        if filter_yes(interior_limit, edge_limit, seg) {
            if !hev(hev_threshold, seg[2], seg[3], seg[4], seg[5]) {
                let (p1, p0, q0, q1) = (u2s(seg[2]), u2s(seg[3]), u2s(seg[4]), u2s(seg[5]));
                let w = c(c(p1 - q1) + 3 * (q0 - p0));
                let a = c((27 * w + 63) >> 7);
                seg[4] = s2u(q0 - a);
                seg[3] = s2u(p0 + a);
                let a = c((18 * w + 63) >> 7);
                seg[5] = s2u(q1 - a);
                seg[2] = s2u(p1 + a);
                let a = c((9 * w + 63) >> 7);
                seg[6] = s2u(u2s(seg[6]) - a);
                seg[1] = s2u(u2s(seg[1]) + a);
            } else {
                let (np0, nq0, _) = common_adjust(true, seg[2], seg[3], seg[4], seg[5]);
                seg[3] = np0;
                seg[4] = nq0;
            }
        }
    }

    #[test]
    fn simple_segment_noop_on_big_step() {
        let mut seg = [10, 10, 10, 10, 200, 200, 200, 200];
        simple_segment(4, &mut seg);
        assert_eq!(seg[3], 10);
        assert_eq!(seg[4], 200);
    }

    #[test]
    fn simple_segment_smooths_small_step() {
        let mut seg = [100, 100, 100, 100, 104, 104, 104, 104];
        simple_segment(100, &mut seg);
        assert!(seg[3] > 100 && seg[4] < 104, "{seg:?}");
    }

    #[test]
    fn interior_limit_rules() {
        assert_eq!(interior_limit(35, 4), 9 - 4);
        assert_eq!(interior_limit(35, 0), 35);
        assert_eq!(interior_limit(0, 0), 1);
        assert_eq!(hev_threshold(50, true), 2);
        assert_eq!(hev_threshold(50, false), 3);
        assert_eq!(hev_threshold(10, true), 0);
    }

    /// Filters `len` places along an edge that starts at `at`, `along` apart
    /// from each other, with `across` from one side of it to the other.
    fn edge(
        plane: &mut [u8],
        at: usize,
        [across, along, len]: [usize; 3],
        filter: impl Fn(&mut [i32; 8]),
    ) {
        for i in 0..len {
            let first = at + i * along - 4 * across;
            let mut seg = [0i32; 8];
            for k in 0..8 {
                seg[k] = plane[first + k * across] as i32;
            }
            filter(&mut seg);
            for k in 0..8 {
                plane[first + k * across] = seg[k] as u8;
            }
        }
    }

    const STRIDE: usize = 40;

    fn reference(
        planes: &mut [Vec<u8>; 3],
        (left, top, inner): (bool, bool, bool),
        l: &Limits,
        use_simple: bool,
    ) {
        let [mb, sub, interior, hev] =
            [l.mb_edge, l.subblock_edge, l.interior, l.hev_threshold].map(i32::from);
        for (i, plane) in planes.iter_mut().enumerate() {
            let size = if i == 0 { 16 } else { 8 };
            if use_simple && i > 0 {
                continue;
            }
            for (across, along, first) in [(1, STRIDE, left), (STRIDE, 1, top)] {
                for offset in (0..size).step_by(4) {
                    let at = 5 * STRIDE + 8 + offset * across;
                    let mb_edge = offset == 0;
                    if if mb_edge { first } else { inner } {
                        edge(plane, at, [across, along, size], |seg| match (use_simple, mb_edge) {
                            (true, _) => simple_segment(if mb_edge { mb } else { sub }, seg),
                            (_, true) => mb_segment(hev, interior, mb, seg),
                            (_, false) => subblock_segment(hev, interior, sub, seg),
                        });
                    }
                }
            }
        }
    }

    fn filtered<S: Simd>(
        planes: &[Vec<u8>; 3],
        edges: (bool, bool, bool),
        limits: &Limits,
        use_simple: bool,
    ) -> [Vec<u8>; 3] {
        let mut out = planes.clone();
        let at = 5 * STRIDE + 8;
        if use_simple {
            simple_macroblock::<S>(&mut out[0], at, STRIDE, edges, limits);
        } else {
            let [y, u, v] = &mut out;
            normal_macroblock::<S>([y, u, v], [at, at], [STRIDE; 2], edges, limits);
        }
        out
    }

    #[test]
    fn macroblocks_match_the_filter_of_single_places() {
        let mut x = 3u32;
        let mut random = move |n: u32| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 12) % n
        };
        let mut changed = 0;
        for round in 0..30_000u32 {
            // From flat to noise, with steps between the blocks.
            let noise = [1, 3, 8, 30, 256][random(5) as usize];
            let step = [1, 10, 60, 256][random(4) as usize];
            let mut planes = [0, 1, 2].map(|_| {
                let base: Vec<u32> = (0..100).map(|_| 100 + random(step)).collect();
                (0..22 * STRIDE)
                    .map(|i| {
                        let block = i / STRIDE / 4 * 10 + i % STRIDE / 4;
                        ((base[block] + random(noise)) % 256) as u8
                    })
                    .collect::<Vec<u8>>()
            });
            let limits = Limits::new(1 + random(63) as i32, random(8) as i32, random(2) == 0);
            let edges = (random(4) > 0, random(4) > 0, random(4) > 0);
            let use_simple = round % 4 == 0;
            let native = filtered::<Native>(&planes, edges, &limits, use_simple);
            let arrays = filtered::<Arrays>(&planes, edges, &limits, use_simple);
            let before = planes.clone();
            reference(&mut planes, edges, &limits, use_simple);
            changed += (before != planes) as u32;
            assert!(native == planes, "{limits:?} {edges:?} {use_simple}");
            assert!(arrays == planes, "{limits:?} {edges:?} {use_simple}");
        }
        assert!(changed > 15_000, "{changed}");
    }
}
