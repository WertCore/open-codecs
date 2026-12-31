//! Deblocking filter process for progressive frames (H.264 8.7):
//! macroblocks in raster order, luma then chroma, vertical edges left
//! to right then horizontal edges top to bottom, boundary strength per
//! 8.7.2.1 and the bS < 4 / bS = 4 filters of 8.7.2.3 / 8.7.2.4.
//!
//! Most edges need no filter, so the work is arranged to find that out
//! early. The strengths of an edge are worked out as bit masks for its four
//! segments at a time, edges inside a partition are not looked at, and the
//! kernels stop after the sample test if no line passes it.

#[cfg(target_arch = "x86_64")]
use crate::avx2;
use crate::frame::PictureDecoder;
#[cfg(test)]
use crate::mbinfo::quad_of;
use crate::mbinfo::{flag, MbInfo, Motion, Mv, NO_PIC};
use crate::slice::SliceInfo;

/// alpha' (Table 8-16) by indexA.
const ALPHA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20,
    22, 25, 28, 32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182, 203, 226,
    255, 255,
];
/// beta' (Table 8-16) by indexB.
const BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18,
];
/// t'C0 (Table 8-17) by bS - 1 and indexA.
const TC0: [[u8; 52]; 3] = [
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 6, 6, 7, 8, 9, 10, 11, 13,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 7, 8, 8, 10, 11, 12, 13, 15, 17,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2,
        2, 3, 3, 3, 4, 4, 4, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 23, 25,
    ],
];

/// Boundary strength between 4x4 blocks `pb` of `p` and `qb` of `q`, word for
/// word as in 8.7.2.1: what the tests hold [`strengths`] against.
#[cfg(test)]
fn boundary_strength(
    (p, pm): (&MbInfo, &Motion),
    pb: usize,
    (q, qm): (&MbInfo, &Motion),
    qb: usize,
    mb_edge: bool,
) -> u8 {
    if p.is(flag::INTRA) || q.is(flag::INTRA) {
        return if mb_edge { 4 } else { 3 };
    }
    if p.nonzero >> pb & 1 != 0 || q.nonzero >> qb & 1 != 0 {
        return 2;
    }
    let motion = |m: &Motion, b: usize| -> ([(u8, [i32; 2]); 2], usize) {
        let qd = quad_of(b);
        let mut v = [(0, [0, 0]); 2];
        let mut n = 0;
        for list in 0..2 {
            if m.ref_idx[list][qd] >= 0 {
                v[n] = (m.ref_pic[list][qd], m.mv[list][b].map(|c| c as i32));
                n += 1;
            }
        }
        (v, n)
    };
    let far = |a: [i32; 2], b: [i32; 2]| (a[0] - b[0]).abs() >= 4 || (a[1] - b[1]).abs() >= 4;
    let (pm, pn) = motion(pm, pb);
    let (qm, qn) = motion(qm, qb);
    if pn != qn {
        return 1;
    }
    match pn {
        1 => (pm[0].0 != qm[0].0 || far(pm[0].1, qm[0].1)) as u8,
        2 => {
            let (p0, p1) = (pm[0], pm[1]);
            let (q0, q1) = (qm[0], qm[1]);
            let same = (p0.0 == q0.0 && p1.0 == q1.0) || (p0.0 == q1.0 && p1.0 == q0.0);
            if !same {
                return 1;
            }
            if p0.0 != p1.0 {
                // Two different pictures: compare the vectors per picture.
                let (qa, qb2) = if p0.0 == q0.0 { (q0, q1) } else { (q1, q0) };
                (far(p0.1, qa.1) || far(p1.1, qb2.1)) as u8
            } else {
                // Both vectors reference the same picture.
                let straight = far(p0.1, q0.1) || far(p1.1, q1.1);
                let cross = far(p0.1, q1.1) || far(p1.1, q0.1);
                (straight && cross) as u8
            }
        }
        _ => 0,
    }
}

use vecs::{far, Vecs};

/// Vectors of four blocks and how to compare them.
#[cfg(target_arch = "aarch64")]
mod vecs {
    use super::Mv;
    use std::arch::aarch64::*;

    pub type Vecs = int16x8_t;

    /// Blocks 4 * r on.
    #[inline(always)]
    pub fn row(mv: &[Mv; 16], r: usize) -> Vecs {
        let mv = &mv[4 * r..][..4];
        // SAFETY: the slice has the 16 bytes that are read.
        unsafe { vld1q_s16(mv.as_ptr().cast()) }
    }

    /// Blocks c, c + 4, c + 8 and c + 12.
    #[inline(always)]
    pub fn col(mv: &[Mv; 16], c: usize) -> Vecs {
        let at = |r: usize| mv[4 * r + c].as_ptr().cast::<u32>();
        // SAFETY: each load reads one vector, whose alignment vld1 does not
        // ask to be more than that of its elements' bytes.
        unsafe {
            let v = vreinterpretq_u32_u16(vld1q_dup_u16(at(0).cast()));
            let v = vld1q_lane_u32::<0>(at(0), v);
            let v = vld1q_lane_u32::<1>(at(1), v);
            let v = vld1q_lane_u32::<2>(at(2), v);
            vreinterpretq_s16_u32(vld1q_lane_u32::<3>(at(3), v))
        }
    }

    /// Which of the pairs differ by a whole sample or more in one
    /// component, as bits 0..=3.
    #[inline(always)]
    pub fn far(a: Vecs, b: Vecs) -> u32 {
        const BIT: [u32; 4] = [1, 2, 4, 8];
        // SAFETY: NEON is a baseline aarch64 feature.
        unsafe {
            let far = vcgtq_u16(vreinterpretq_u16_s16(vabdq_s16(a, b)), vdupq_n_u16(3));
            let far = vreinterpretq_u32_u16(far);
            vaddvq_u32(vandq_u32(vtstq_u32(far, far), vld1q_u32(BIT.as_ptr())))
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod vecs {
    use super::Mv;
    use std::arch::x86_64::*;

    pub type Vecs = __m128i;

    #[inline(always)]
    pub fn row(mv: &[Mv; 16], r: usize) -> Vecs {
        let mv = &mv[4 * r..][..4];
        // SAFETY: the slice has the 16 bytes that are read.
        unsafe { _mm_loadu_si128(mv.as_ptr().cast()) }
    }

    #[inline(always)]
    pub fn col(mv: &[Mv; 16], c: usize) -> Vecs {
        let at = |r: usize| {
            let [x, y] = mv[4 * r + c];
            x as u16 as i32 | (y as i32) << 16
        };
        // SAFETY: SSE2 is a baseline x86_64 feature.
        unsafe { _mm_setr_epi32(at(0), at(1), at(2), at(3)) }
    }

    #[inline(always)]
    pub fn far(a: Vecs, b: Vecs) -> u32 {
        // SAFETY: SSE2 is a baseline x86_64 feature.
        unsafe {
            let d = _mm_max_epi16(_mm_subs_epi16(a, b), _mm_subs_epi16(b, a));
            let near = _mm_cmpgt_epi16(_mm_set1_epi16(4), d);
            let near = _mm_cmpeq_epi32(near, _mm_set1_epi32(-1));
            _mm_movemask_ps(_mm_castsi128_ps(near)) as u32 ^ 15
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod vecs {
    use super::Mv;

    pub type Vecs = [Mv; 4];

    pub fn row(mv: &[Mv; 16], r: usize) -> Vecs {
        [0, 1, 2, 3].map(|k| mv[4 * r + k])
    }

    pub fn col(mv: &[Mv; 16], c: usize) -> Vecs {
        [0, 1, 2, 3].map(|r| mv[4 * r + c])
    }

    pub fn far(a: Vecs, b: Vecs) -> u32 {
        let apart = |a: i16, b: i16| a.abs_diff(b) >= 4;
        (0..4)
            .map(|k| ((apart(a[k][0], b[k][0]) || apart(a[k][1], b[k][1])) as u32) << k)
            .sum()
    }
}

/// The four blocks on one side of an edge.
#[derive(Clone, Copy)]
struct Side {
    mv: [Vecs; 2],
    /// Pictures referenced from each list by the first and last two blocks.
    pic: [[u8; 2]; 2],
}

impl Side {
    /// The blocks of row `r` of a macroblock.
    #[inline(always)]
    fn row(m: &Motion, r: usize) -> Side {
        let q = r / 2 * 2;
        Side {
            mv: [vecs::row(&m.mv[0], r), vecs::row(&m.mv[1], r)],
            pic: [0, 1].map(|l| [m.ref_pic[l][q], m.ref_pic[l][q + 1]]),
        }
    }

    /// The blocks of column `c`.
    #[inline(always)]
    fn col(m: &Motion, c: usize) -> Side {
        let q = c / 2;
        Side {
            mv: [vecs::col(&m.mv[0], c), vecs::col(&m.mv[1], c)],
            pic: [0, 1].map(|l| [m.ref_pic[l][q], m.ref_pic[l][q + 2]]),
        }
    }
}

/// The segments of an edge whose sides move differently (the conditions on
/// references and vectors for bS = 1), as bits 0..=3.
///
/// 8.7.2.1 tells cases apart by the number of vectors and of different
/// pictures. They come down to one rule, as an unused list has zero vectors
/// and a picture number of its own: the sides move alike if pictures and
/// vectors agree list by list, or do so with the lists of one side swapped.
#[inline(always)]
fn moved(p: Side, q: Side) -> u32 {
    let other = |a: [u8; 2], b: [u8; 2]| ((a[0] != b[0]) as u32 * 3) | ((a[1] != b[1]) as u32 * 12);
    let straight = other(p.pic[0], q.pic[0]) | far(p.mv[0], q.mv[0]);
    if p.pic[1] == [NO_PIC; 2] && q.pic[1] == [NO_PIC; 2] {
        // All from list 0, as everywhere in P slices.
        return straight;
    }
    let straight = straight | other(p.pic[1], q.pic[1]) | far(p.mv[1], q.mv[1]);
    if straight == 0 {
        return 0;
    }
    let crossed = other(p.pic[0], q.pic[1]) | other(p.pic[1], q.pic[0]);
    if crossed == 15 {
        return straight;
    }
    straight & (crossed | far(p.mv[0], q.mv[1]) | far(p.mv[1], q.mv[0]))
}

/// [`moved`] for sides that each have the same motion in all blocks.
#[inline(always)]
fn moved_whole(p: &Motion, q: &Motion) -> u32 {
    let pic = |m: &Motion| [m.ref_pic[0][0], m.ref_pic[1][0]];
    let near = |a: Mv, b: Mv| a[0].abs_diff(b[0]) < 4 && a[1].abs_diff(b[1]) < 4;
    let (a, b) = (pic(p), pic(q));
    let (av, bv) = ([p.mv[0][0], p.mv[1][0]], [q.mv[0][0], q.mv[1][0]]);
    let straight = a == b && near(av[0], bv[0]) && near(av[1], bv[1]);
    let alike = straight || a == [b[1], b[0]] && near(av[0], bv[1]) && near(av[1], bv[0]);
    !alike as u32 * 15
}

/// Boundary strengths of the four edges of one direction in a macroblock:
/// bit 4 * e + k is segment k of edge e. Segments in neither mask have
/// bS = 0. An edge to an intra neighbour is left out.
#[derive(Clone, Copy, Default)]
struct Strengths {
    two: u16,
    /// Never overlaps with `two`.
    one: u16,
}

/// The bits of a 4x4 block mask with rows and columns swapped.
#[inline(always)]
fn transpose4(m: u16) -> u16 {
    let t = (m ^ m >> 3) & 0x0a0a;
    let m = m ^ t ^ t << 3;
    let t = (m ^ m >> 6) & 0x00cc;
    m ^ t ^ t << 6
}

/// Strengths of the vertical and the horizontal edges of an inter
/// macroblock.
#[cfg_attr(not(target_arch = "x86_64"), inline)]
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn strengths(
    (q, qm): (&MbInfo, &Motion),
    left: Option<(&MbInfo, &Motion)>,
    top: Option<(&MbInfo, &Motion)>,
) -> [Strengths; 2] {
    // Segments with a coefficient on either side.
    let nz = [transpose4(q.nonzero), q.nonzero];
    let edges = if q.is(flag::TRANSFORM8) {
        0x0f0f
    } else {
        0xffff
    };
    let mut two = nz.map(|nz| (nz | nz << 4) & edges & 0xfff0);
    let mut one = [0; 2];
    for (d, side) in [left, top].into_iter().enumerate() {
        let Some((p, pm)) = side else {
            continue;
        };
        if p.is(flag::INTRA) {
            continue;
        }
        let last = if d == 0 {
            transpose4(p.nonzero)
        } else {
            p.nonzero
        };
        let coded = (last >> 12 | nz[d]) & 15;
        let moved = if p.flags & q.flags & flag::UNIFORM != 0 {
            moved_whole(pm, qm)
        } else if d == 0 {
            moved(Side::col(pm, 3), Side::col(qm, 0))
        } else {
            moved(Side::row(pm, 3), Side::row(qm, 0))
        };
        two[d] |= coded;
        one[d] = moved as u16;
    }
    if !q.is(flag::UNIFORM) {
        let step = if q.is(flag::TRANSFORM8 | flag::WHOLE_8X8) {
            2
        } else {
            1
        };
        for e in (step..4).step_by(step) {
            let across = moved(Side::col(qm, e - 1), Side::col(qm, e));
            let down = moved(Side::row(qm, e - 1), Side::row(qm, e));
            one[0] |= (across as u16) << (4 * e);
            one[1] |= (down as u16) << (4 * e);
        }
    }
    [0, 1].map(|d| Strengths {
        two: two[d],
        one: one[d] & !two[d],
    })
}

/// How to filter an edge of four segments, for luma or for Cb and Cr.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Filter<const N: usize> {
    pub alpha: [u8; N],
    pub beta: [u8; N],
    /// t'C0 per segment, or -1 where bS is 0. Not used if bS is 4.
    pub tc0: [[i8; 4]; N],
}

/// Tables 8-16 and 8-17 for the offsets of a slice and the quantisers on
/// both sides.
#[derive(Clone, Copy)]
struct Thresholds {
    alpha: u8,
    beta: u8,
    index_a: u8,
}

impl Thresholds {
    #[inline(always)]
    fn new(sl: &SliceInfo, p: i8, q: i8) -> Thresholds {
        let qp = (p as i32 + q as i32 + 1) >> 1;
        let a = (qp + sl.filter_offset_a).clamp(0, 51) as usize;
        let b = (qp + sl.filter_offset_b).clamp(0, 51) as usize;
        Thresholds {
            alpha: ALPHA[a],
            beta: BETA[b],
            index_a: a as u8,
        }
    }

    /// Whether no line can pass the sample test.
    #[inline(always)]
    fn never(&self) -> bool {
        self.alpha == 0 || self.beta == 0
    }

    /// t'C0 for an edge of intra blocks (bS = 3).
    #[inline(always)]
    fn three(&self) -> [i8; 4] {
        [TC0[2][self.index_a as usize % 52] as i8; 4]
    }

    /// t'C0 for segments of strength 2 and 1.
    #[inline(always)]
    fn segments(&self, two: u16, one: u16) -> [i8; 4] {
        /// Four bits as four bytes.
        const BYTES: [u32; 16] = {
            let mut t = [0; 16];
            let mut i = 0;
            while i < 16 {
                t[i] = u32::from_le_bytes([
                    255 * (i & 1) as u8,
                    255 * (i >> 1 & 1) as u8,
                    255 * (i >> 2 & 1) as u8,
                    255 * (i >> 3) as u8,
                ]);
                i += 1;
            }
            t
        };
        let a = self.index_a as usize % 52;
        let all = |v: u8| v as u32 * 0x0101_0101;
        let (two, one) = (BYTES[two as usize & 15], BYTES[one as usize & 15]);
        let tc0 = two & all(TC0[1][a]) | one & all(TC0[0][a]) | !(two | one);
        tc0.to_le_bytes().map(|b| b as i8)
    }
}

/// Deblock macroblock row `my` in raster order (8.7). Rows must be deblocked
/// from top to bottom, each only after the row below it is reconstructed,
/// because intra prediction of that row reads unfiltered samples.
pub fn deblock_row(cur: &mut PictureDecoder, my: usize) {
    #[cfg(target_arch = "x86_64")]
    if avx2::available() {
        /// # Safety
        /// The CPU has the features.
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
        unsafe fn with_avx2(cur: &mut PictureDecoder, my: usize) {
            deblock_row_as::<true>(cur, my)
        }
        // SAFETY: `available` says so.
        return unsafe { with_avx2(cur, my) };
    }
    deblock_row_as::<false>(cur, my)
}

/// [`deblock_row`], with the kernels for `AVX2` or the ones every CPU of the
/// target can run. Compiled into both, so that the search for edges can use
/// the same instructions as the kernels.
#[inline(always)]
fn deblock_row_as<const AVX2: bool>(cur: &mut PictureDecoder, my: usize) {
    let w = cur.width_mbs;
    let chroma = cur.chroma_format_idc == 1;
    let row = &cur.mb_infos[my * w..][..w];
    let row_above = &cur.mb_infos[my.saturating_sub(1) * w..][..w];
    let frame = cur.frame.unpublished();
    debug_assert_eq!(frame.row, my);
    let motion = &frame.motion[..w];
    let (ys, cs) = (w * 16, w * 8);
    let y_row = (my * 16 - frame.luma_line) * ys;
    let c_row = (my * 8 - frame.chroma_line) * cs;
    let y = frame.y;
    let [cb, cr] = frame.c;
    for (mx, q) in row.iter().enumerate() {
        let Some(sl) = cur.slices.get(q.slice as usize) else {
            continue;
        };
        if sl.disable_deblocking_filter_idc == 1 {
            continue;
        }
        let filtered = |p: &&MbInfo| sl.disable_deblocking_filter_idc != 2 || p.slice == q.slice;
        let left = (mx > 0).then(|| &row[mx - 1]).filter(filtered);
        let top = (my > 0).then(|| &row_above[mx]).filter(filtered);
        let intra = q.is(flag::INTRA);
        let bs = if intra {
            [Strengths::default(); 2]
        } else {
            strengths(
                (q, &motion[mx]),
                left.map(|p| (p, &motion[mx - 1])),
                top.map(|p| (p, &frame.above[mx])),
            )
        };
        let sides = [left, top];
        // Edges with bS = 4, which are edges to another macroblock.
        let strong = sides.map(|p| p.is_some_and(|p| intra || p.is(flag::INTRA)));
        // Segments to look at, those of a whole edge where bS is 3 or 4.
        let active = [0, 1].map(|d| {
            let inside = match (intra, q.is(flag::TRANSFORM8)) {
                (true, true) => 0x0f00,
                (true, false) => 0xfff0,
                _ => bs[d].two | bs[d].one,
            };
            inside | if strong[d] { 15 } else { 0 }
        });
        if active == [0; 2] {
            continue;
        }
        let tc0 = |t: &Thresholds, d: usize, e: u32| {
            if intra {
                t.three()
            } else {
                t.segments(bs[d].two >> (4 * e), bs[d].one >> (4 * e))
            }
        };
        let inner = Thresholds::new(sl, q.qp, q.qp);
        let inner_mask = if inner.never() { 15 } else { 0xffff };
        for d in 0..2 {
            let mut rest = active[d] & inner_mask;
            while rest != 0 {
                let e = rest.trailing_zeros() / 4;
                rest &= !(15 << (4 * e));
                let t = match sides[d] {
                    Some(p) if e == 0 && p.qp != q.qp => Thresholds::new(sl, p.qp, q.qp),
                    _ => inner,
                };
                if t.never() {
                    continue;
                }
                let filter = Filter {
                    alpha: [t.alpha],
                    beta: [t.beta],
                    tc0: [tc0(&t, d, e)],
                };
                let strong = e == 0 && strong[d];
                let at = y_row + mx * 16;
                if d == 0 {
                    luma_edge::<true, AVX2>(y, at + 4 * e as usize, ys, &filter, strong);
                } else {
                    luma_edge::<false, AVX2>(y, at + 4 * e as usize * ys, ys, &filter, strong);
                }
            }
        }
        // A chroma edge has the strengths of the luma edge at the same place,
        // which for 4:2:0 are the first and third.
        if !chroma || (active[0] | active[1]) & 0x0f0f == 0 {
            continue;
        }
        for d in 0..2 {
            for e in [0, 2] {
                if active[d] >> (4 * e) & 15 == 0 {
                    continue;
                }
                let p = sides[d].filter(|_| e == 0).unwrap_or(q);
                let t0 = Thresholds::new(sl, p.qpc[0], q.qpc[0]);
                let t1 = if p.qpc[0] == p.qpc[1] && q.qpc[0] == q.qpc[1] {
                    t0
                } else {
                    Thresholds::new(sl, p.qpc[1], q.qpc[1])
                };
                if t0.never() && t1.never() {
                    continue;
                }
                let filter = Filter {
                    alpha: [t0.alpha, t1.alpha],
                    beta: [t0.beta, t1.beta],
                    tc0: [tc0(&t0, d, e), tc0(&t1, d, e)],
                };
                let strong = e == 0 && strong[d];
                let at = c_row + mx * 8;
                if d == 0 {
                    chroma_edge::<true, AVX2>([cb, cr], at + 2 * e as usize, cs, &filter, strong);
                } else {
                    chroma_edge::<false, AVX2>(
                        [cb, cr],
                        at + 2 * e as usize * cs,
                        cs,
                        &filter,
                        strong,
                    );
                }
            }
        }
    }
}

/// Filter 16 lines across the luma edge before sample `at`: a vertical edge
/// (between columns) if `V`, else a horizontal one.
#[inline]
fn luma_edge<const V: bool, const AVX2: bool>(
    data: &mut [u8],
    at: usize,
    stride: usize,
    f: &Filter<1>,
    strong: bool,
) {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        let (before, after) = if V {
            (4, 15 * stride + 4)
        } else {
            (4 * stride, 3 * stride + 16)
        };
        assert!(before <= at && at + after <= data.len());
        #[cfg(target_arch = "x86_64")]
        if AVX2 && (!V || at + 15 * stride + 12 <= data.len()) {
            // SAFETY: the kernel changes only the samples checked above. It
            // also reads the 12 after the edge, checked just now. `AVX2` is
            // only set if the CPU has it.
            return unsafe {
                avx2::deblock::luma::<V>(data.as_mut_ptr().add(at), stride, f, strong)
            };
        }
        // SAFETY: the kernel changes and reads only the 16 lines of 8
        // samples checked above. SSE2 and NEON are baseline features.
        unsafe { simd::luma::<V>(data.as_mut_ptr().add(at), stride, f, strong) }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    luma_edge_scalar::<V>(data, at, stride, f, strong)
}

/// The same for the 8 lines of an edge in both chroma planes.
#[inline]
fn chroma_edge<const V: bool, const AVX2: bool>(
    [cb, cr]: [&mut [u8]; 2],
    at: usize,
    stride: usize,
    f: &Filter<2>,
    strong: bool,
) {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        let (before, after) = if V {
            (4, 7 * stride + 4)
        } else {
            (2 * stride, stride + 8)
        };
        assert!(before <= at && at + after <= cb.len().min(cr.len()));
        #[cfg(target_arch = "x86_64")]
        if AVX2 && (!V || at + 7 * stride + 14 <= cb.len().min(cr.len())) {
            // SAFETY: as for luma, but with 14 samples after the edge.
            return unsafe {
                let (cb, cr) = (cb.as_mut_ptr().add(at), cr.as_mut_ptr().add(at));
                avx2::deblock::chroma::<V>(cb, cr, stride, f, strong)
            };
        }
        // SAFETY: the kernel changes and reads only the 8 lines of 8 (V) or
        // 4 samples checked above. SSE2 and NEON are baseline features.
        unsafe {
            let (cb, cr) = (cb.as_mut_ptr().add(at), cr.as_mut_ptr().add(at));
            simd::chroma::<V>(cb, cr, stride, f, strong)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for (c, plane) in [cb, cr].into_iter().enumerate() {
        chroma_edge_scalar::<V>(plane, at, stride, c, f, strong);
    }
}

#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
fn luma_edge_scalar<const V: bool>(
    data: &mut [u8],
    at: usize,
    stride: usize,
    f: &Filter<1>,
    strong: bool,
) {
    let (across, along) = if V { (1, stride) } else { (stride, 1) };
    for i in 0..16 {
        let tc0 = f.tc0[0][i / 4] as i32;
        if !strong && tc0 < 0 {
            continue;
        }
        let e = LaneParams {
            alpha: f.alpha[0] as i32,
            beta: f.beta[0] as i32,
            tc0,
        };
        let first = at + i * along - 4 * across;
        let mut line = [0, 1, 2, 3, 4, 5, 6, 7].map(|k| data[first + k * across]);
        filter_luma_line(&mut line, strong, &e);
        for (k, v) in line.into_iter().enumerate() {
            data[first + k * across] = v;
        }
    }
}

#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
fn chroma_edge_scalar<const V: bool>(
    data: &mut [u8],
    at: usize,
    stride: usize,
    comp: usize,
    f: &Filter<2>,
    strong: bool,
) {
    let (across, along) = if V { (1, stride) } else { (stride, 1) };
    for i in 0..8 {
        let tc0 = f.tc0[comp][i / 2] as i32;
        if !strong && tc0 < 0 {
            continue;
        }
        let e = LaneParams {
            alpha: f.alpha[comp] as i32,
            beta: f.beta[comp] as i32,
            tc0,
        };
        let first = at + i * along - 2 * across;
        let mut line = [0u8; 8];
        for k in 0..4 {
            line[2 + k] = data[first + k * across];
        }
        filter_chroma_line(&mut line, strong, &e);
        for k in 0..4 {
            data[first + k * across] = line[2 + k];
        }
    }
}

/// Thresholds for one line.
#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
struct LaneParams {
    alpha: i32,
    beta: i32,
    tc0: i32,
}

/// One luma line p3..q3 (8.7.2.3 / 8.7.2.4) with an explicit tc0.
#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
fn filter_luma_line(s: &mut [u8; 8], strong: bool, e: &LaneParams) {
    let (p3, p2, p1, p0) = (s[0] as i32, s[1] as i32, s[2] as i32, s[3] as i32);
    let (q0, q1, q2, q3) = (s[4] as i32, s[5] as i32, s[6] as i32, s[7] as i32);
    if !((p0 - q0).abs() < e.alpha && (p1 - p0).abs() < e.beta && (q1 - q0).abs() < e.beta) {
        return;
    }
    let ap = (p2 - p0).abs() < e.beta;
    let aq = (q2 - q0).abs() < e.beta;
    if !strong {
        let tc = e.tc0 + ap as i32 + aq as i32;
        let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        s[3] = (p0 + delta).clamp(0, 255) as u8;
        s[4] = (q0 - delta).clamp(0, 255) as u8;
        if ap {
            s[2] = (p1 + ((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-e.tc0, e.tc0)) as u8;
        }
        if aq {
            s[5] = (q1 + ((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-e.tc0, e.tc0)) as u8;
        }
    } else {
        let sb = (p0 - q0).abs() < ((e.alpha >> 2) + 2);
        if ap && sb {
            s[3] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u8;
            s[2] = ((p2 + p1 + p0 + q0 + 2) >> 2) as u8;
            s[1] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u8;
        } else {
            s[3] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
        }
        if aq && sb {
            s[4] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u8;
            s[5] = ((p0 + q0 + q1 + q2 + 2) >> 2) as u8;
            s[6] = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u8;
        } else {
            s[4] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
        }
    }
}

/// One chroma line (rows 2..6 of p3..q3 are p1, p0, q0, q1).
#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
fn filter_chroma_line(s: &mut [u8; 8], strong: bool, e: &LaneParams) {
    let (p1, p0, q0, q1) = (s[2] as i32, s[3] as i32, s[4] as i32, s[5] as i32);
    if !((p0 - q0).abs() < e.alpha && (p1 - p0).abs() < e.beta && (q1 - q0).abs() < e.beta) {
        return;
    }
    if !strong {
        let tc = e.tc0 + 1;
        let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        s[3] = (p0 + delta).clamp(0, 255) as u8;
        s[4] = (q0 - delta).clamp(0, 255) as u8;
    } else {
        s[3] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
        s[4] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
    }
}

#[cfg(target_arch = "aarch64")]
use neon as simd;
#[cfg(target_arch = "x86_64")]
use sse2 as simd;

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Filter;
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn sel(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vbslq_u8(m, a, b) }
    }

    /// Lines that pass the sample test (8-460).
    #[inline(always)]
    unsafe fn test(
        [p1, p0, q0, q1]: [uint8x16_t; 4],
        alpha: uint8x16_t,
        beta: uint8x16_t,
    ) -> uint8x16_t {
        unsafe {
            let inside = vandq_u8(
                vcltq_u8(vabdq_u8(p1, p0), beta),
                vcltq_u8(vabdq_u8(q1, q0), beta),
            );
            vandq_u8(vcltq_u8(vabdq_u8(p0, q0), alpha), inside)
        }
    }

    /// p0' and q0' of the bS < 4 filter (8-467 to 8-471). The difference may
    /// saturate at 8 bits, as tc is at most 27.
    #[inline(always)]
    unsafe fn delta([p1, p0, q0, q1]: [uint8x16_t; 4], tc: uint8x16_t) -> (uint8x16_t, uint8x16_t) {
        unsafe {
            let d = |step: uint16x8_t, outer: uint16x8_t| {
                vreinterpretq_s16_u16(vaddq_u16(vshlq_n_u16::<2>(step), outer))
            };
            let lo = d(
                vsubl_u8(vget_low_u8(q0), vget_low_u8(p0)),
                vsubl_u8(vget_low_u8(p1), vget_low_u8(q1)),
            );
            let hi = d(vsubl_high_u8(q0, p0), vsubl_high_u8(p1, q1));
            let d = vqrshrn_high_n_s16::<3>(vqrshrn_n_s16::<3>(lo), hi);
            let tc = vreinterpretq_s8_u8(tc);
            let d = vminq_s8(vmaxq_s8(d, vnegq_s8(tc)), tc);
            (vsqaddq_u8(p0, d), vsqaddq_u8(q0, vnegq_s8(d)))
        }
    }

    /// p1' of the bS < 4 filter (8-473): p1 moved towards the mean of p2 and
    /// the rounded mean of p0 and q0, by tC0 at most.
    #[inline(always)]
    unsafe fn side(
        p2: uint8x16_t,
        p1: uint8x16_t,
        middle: uint8x16_t,
        tc0: uint8x16_t,
    ) -> uint8x16_t {
        unsafe {
            let to = vhaddq_u8(p2, middle);
            vminq_u8(vmaxq_u8(to, vqsubq_u8(p1, tc0)), vqaddq_u8(p1, tc0))
        }
    }

    /// (2 * a + b + c + 2) >> 2.
    #[inline(always)]
    unsafe fn smooth(a: uint8x16_t, b: uint8x16_t, c: uint8x16_t) -> uint8x16_t {
        unsafe { vrhaddq_u8(a, vhaddq_u8(b, c)) }
    }

    /// Strong-filter candidates for one side (8-475 to 8-480) for 8
    /// lines: (p0 strong, p1 strong, p2 strong, p0 weak).
    #[inline(always)]
    unsafe fn strong8(
        p3: uint8x8_t,
        p2: uint8x8_t,
        p1: uint8x8_t,
        p0: uint8x8_t,
        q0: uint8x8_t,
        q1: uint8x8_t,
    ) -> [uint8x8_t; 4] {
        unsafe {
            let s = vaddw_u8(vaddl_u8(p1, p0), q0);
            [
                vrshrn_n_u16::<3>(vaddw_u8(vaddw_u8(vshlq_n_u16::<1>(s), p2), q1)),
                vrshrn_n_u16::<2>(vaddw_u8(s, p2)),
                vrshrn_n_u16::<3>(vaddq_u16(
                    vshlq_n_u16::<1>(vaddl_u8(p3, p2)),
                    vaddw_u8(s, p2),
                )),
                vrshrn_n_u16::<2>(vaddw_u8(vaddw_u8(vaddl_u8(p1, p0), p1), q1)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn strong(
        p3: uint8x16_t,
        p2: uint8x16_t,
        p1: uint8x16_t,
        p0: uint8x16_t,
        q0: uint8x16_t,
        q1: uint8x16_t,
    ) -> [uint8x16_t; 4] {
        unsafe {
            let lo = strong8(
                vget_low_u8(p3),
                vget_low_u8(p2),
                vget_low_u8(p1),
                vget_low_u8(p0),
                vget_low_u8(q0),
                vget_low_u8(q1),
            );
            let hi = strong8(
                vget_high_u8(p3),
                vget_high_u8(p2),
                vget_high_u8(p1),
                vget_high_u8(p0),
                vget_high_u8(q0),
                vget_high_u8(q1),
            );
            [0, 1, 2, 3].map(|i| vcombine_u8(lo[i], hi[i]))
        }
    }

    /// 8x8 byte transpose of each 64-bit half of eight registers.
    #[inline(always)]
    unsafe fn transpose(a: [uint8x16_t; 8]) -> [uint8x16_t; 8] {
        unsafe {
            let b01 = vtrnq_u8(a[0], a[1]);
            let b23 = vtrnq_u8(a[2], a[3]);
            let b45 = vtrnq_u8(a[4], a[5]);
            let b67 = vtrnq_u8(a[6], a[7]);
            let t16 = |x: uint8x16_t, y: uint8x16_t| {
                vtrnq_u16(vreinterpretq_u16_u8(x), vreinterpretq_u16_u8(y))
            };
            let c02 = t16(b01.0, b23.0);
            let c13 = t16(b01.1, b23.1);
            let c46 = t16(b45.0, b67.0);
            let c57 = t16(b45.1, b67.1);
            let t32 = |x: uint16x8_t, y: uint16x8_t| {
                vtrnq_u32(vreinterpretq_u32_u16(x), vreinterpretq_u32_u16(y))
            };
            let d04 = t32(c02.0, c46.0);
            let d15 = t32(c13.0, c57.0);
            let d26 = t32(c02.1, c46.1);
            let d37 = t32(c13.1, c57.1);
            [
                vreinterpretq_u8_u32(d04.0),
                vreinterpretq_u8_u32(d15.0),
                vreinterpretq_u8_u32(d26.0),
                vreinterpretq_u8_u32(d37.0),
                vreinterpretq_u8_u32(d04.1),
                vreinterpretq_u8_u32(d15.1),
                vreinterpretq_u8_u32(d26.1),
                vreinterpretq_u8_u32(d37.1),
            ]
        }
    }

    /// # Safety
    /// `at` is the first sample after the edge, whose 16 lines have 4
    /// samples before and after it.
    pub unsafe fn luma<const V: bool>(at: *mut u8, s: usize, f: &Filter<1>, bs4: bool) {
        unsafe {
            let first = if V { at.sub(4) } else { at.sub(4 * s) };
            let rows = [0, 1, 2, 3, 4, 5, 6, 7];
            let r = if V {
                transpose(rows.map(|i| {
                    vcombine_u8(vld1_u8(first.add(i * s)), vld1_u8(first.add((i + 8) * s)))
                }))
            } else {
                rows.map(|i| vld1q_u8(first.add(i * s)))
            };
            let [p3, p2, p1, p0, q0, q1, q2, q3] = r;
            let near = [p1, p0, q0, q1];
            let beta = vdupq_n_u8(f.beta[0]);
            let mut fm = test(near, vdupq_n_u8(f.alpha[0]), beta);
            const SEGMENT: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
            let tc0 = vdupq_n_u32(u32::from_ne_bytes(f.tc0[0].map(|t| t as u8)));
            let tc0 = vqtbl1q_u8(vreinterpretq_u8_u32(tc0), vld1q_u8(SEGMENT.as_ptr()));
            if !bs4 {
                fm = vandq_u8(fm, vcgezq_s8(vreinterpretq_s8_u8(tc0)));
            }
            if vmaxvq_u8(fm) == 0 {
                return;
            }
            let ap = vcltq_u8(vabdq_u8(p2, p0), beta);
            let aq = vcltq_u8(vabdq_u8(q2, q0), beta);
            if bs4 {
                let small = vdupq_n_u8((f.alpha[0] >> 2) + 2);
                let sb = vandq_u8(fm, vcltq_u8(vabdq_u8(p0, q0), small));
                let (sp, sq) = (vandq_u8(ap, sb), vandq_u8(aq, sb));
                let ps = strong(p3, p2, p1, p0, q0, q1);
                let qs = strong(q3, q2, q1, q0, p0, p1);
                let out = [
                    p3,
                    sel(sp, ps[2], p2),
                    sel(sp, ps[1], p1),
                    sel(fm, sel(sp, ps[0], smooth(p1, p0, q1)), p0),
                    sel(fm, sel(sq, qs[0], smooth(q1, q0, p1)), q0),
                    sel(sq, qs[1], q1),
                    sel(sq, qs[2], q2),
                    q3,
                ];
                if V {
                    for (i, v) in transpose(out).into_iter().enumerate() {
                        vst1_u8(first.add(i * s), vget_low_u8(v));
                        vst1_u8(first.add((i + 8) * s), vget_high_u8(v));
                    }
                } else {
                    for (i, &v) in out.iter().enumerate().take(7).skip(1) {
                        vst1q_u8(first.add(i * s), v);
                    }
                }
                return;
            }
            // Comparison masks are -1, so subtracting them counts.
            let (np0, nq0) = delta(near, vsubq_u8(vsubq_u8(tc0, ap), aq));
            let middle = vrhaddq_u8(p0, q0);
            let p1 = sel(vandq_u8(fm, ap), side(p2, p1, middle, tc0), p1);
            let q1 = sel(vandq_u8(fm, aq), side(q2, q1, middle, tc0), q1);
            let (p0, q0) = (sel(fm, np0, p0), sel(fm, nq0, q0));
            if V {
                let zip = |a: uint8x16_t, b: uint8x16_t| {
                    [
                        vreinterpretq_u16_u8(vzip1q_u8(a, b)),
                        vreinterpretq_u16_u8(vzip2q_u8(a, b)),
                    ]
                };
                let (p, q) = (zip(p1, p0), zip(q0, q1));
                for i in 0..4 {
                    let four = if i % 2 == 0 {
                        vzip1q_u16(p[i / 2], q[i / 2])
                    } else {
                        vzip2q_u16(p[i / 2], q[i / 2])
                    };
                    let four = vreinterpretq_u32_u16(four);
                    let to = |k: usize| at.sub(2).add((4 * i + k) * s) as *mut u32;
                    to(0).write_unaligned(vgetq_lane_u32::<0>(four));
                    to(1).write_unaligned(vgetq_lane_u32::<1>(four));
                    to(2).write_unaligned(vgetq_lane_u32::<2>(four));
                    to(3).write_unaligned(vgetq_lane_u32::<3>(four));
                }
            } else {
                vst1q_u8(at.sub(2 * s), p1);
                vst1q_u8(at.sub(s), p0);
                vst1q_u8(at, q0);
                vst1q_u8(at.add(s), q1);
            }
        }
    }

    /// Two samples on each side of 8 vertical edge lines per plane.
    #[inline(always)]
    unsafe fn chroma_columns(cb: *const u8, cr: *const u8, s: usize) -> [uint8x16_t; 4] {
        unsafe {
            const COLUMNS: [u8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];
            let columns = vld1q_u8(COLUMNS.as_ptr());
            // Four lines, as four runs of one column each.
            let four = |p: *const u8| {
                let row = |k: usize| (p.add(k * s) as *const u32).read_unaligned();
                let v = vdupq_n_u32(row(0));
                let v = vsetq_lane_u32::<1>(row(1), v);
                let v = vsetq_lane_u32::<2>(row(2), v);
                let v = vsetq_lane_u32::<3>(row(3), v);
                vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(v), columns))
            };
            let (a, b) = (four(cb), four(cb.add(4 * s)));
            let (c, d) = (four(cr), four(cr.add(4 * s)));
            let (ab0, ab1) = (vzip1q_u32(a, b), vzip2q_u32(a, b));
            let (cd0, cd1) = (vzip1q_u32(c, d), vzip2q_u32(c, d));
            let pair = |a: uint32x4_t, b: uint32x4_t| {
                let (a, b) = (vreinterpretq_u64_u32(a), vreinterpretq_u64_u32(b));
                (
                    vreinterpretq_u8_u64(vzip1q_u64(a, b)),
                    vreinterpretq_u8_u64(vzip2q_u64(a, b)),
                )
            };
            let ((p1, p0), (q0, q1)) = (pair(ab0, cd0), pair(ab1, cd1));
            [p1, p0, q0, q1]
        }
    }

    /// # Safety
    /// `cb` and `cr` are the first samples after the edge, whose 8 lines
    /// have 2 samples before and after it, or 4 for a vertical edge.
    pub unsafe fn chroma<const V: bool>(
        cb: *mut u8,
        cr: *mut u8,
        s: usize,
        f: &Filter<2>,
        bs4: bool,
    ) {
        unsafe {
            let near = if V {
                chroma_columns(cb.sub(2), cr.sub(2), s)
            } else {
                [0, 1, 2, 3].map(|i| {
                    let line = |p: *mut u8| vld1_u8(p.sub(2 * s).add(i * s));
                    vcombine_u8(line(cb), line(cr))
                })
            };
            let both = |v: [u8; 2]| vcombine_u8(vdup_n_u8(v[0]), vdup_n_u8(v[1]));
            let mut fm = test(near, both(f.alpha), both(f.beta));
            let tc0 = vcombine_s8(vld1_s8(f.tc0.as_ptr().cast()), vdup_n_s8(0));
            let tc0 = vzip1q_s8(tc0, tc0);
            if !bs4 {
                fm = vandq_u8(fm, vcgezq_s8(tc0));
            }
            if vmaxvq_u8(fm) == 0 {
                return;
            }
            let [p1, p0, q0, q1] = near;
            let (np0, nq0) = if bs4 {
                (smooth(p1, p0, q1), smooth(q1, q0, p1))
            } else {
                delta(near, vaddq_u8(vreinterpretq_u8_s8(tc0), vdupq_n_u8(1)))
            };
            let (p0, q0) = (sel(fm, np0, p0), sel(fm, nq0, q0));
            if V {
                let store = |p: *mut u8, v: uint8x16_t| {
                    let v = vreinterpretq_u16_u8(v);
                    let to = |k: usize| p.sub(1).add(k * s) as *mut u16;
                    to(0).write_unaligned(vgetq_lane_u16::<0>(v));
                    to(1).write_unaligned(vgetq_lane_u16::<1>(v));
                    to(2).write_unaligned(vgetq_lane_u16::<2>(v));
                    to(3).write_unaligned(vgetq_lane_u16::<3>(v));
                    to(4).write_unaligned(vgetq_lane_u16::<4>(v));
                    to(5).write_unaligned(vgetq_lane_u16::<5>(v));
                    to(6).write_unaligned(vgetq_lane_u16::<6>(v));
                    to(7).write_unaligned(vgetq_lane_u16::<7>(v));
                };
                store(cb, vzip1q_u8(p0, q0));
                store(cr, vzip2q_u8(p0, q0));
            } else {
                vst1_u8(cb.sub(s), vget_low_u8(p0));
                vst1_u8(cr.sub(s), vget_high_u8(p0));
                vst1_u8(cb, vget_low_u8(q0));
                vst1_u8(cr, vget_high_u8(q0));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use super::Filter;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn abd(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a)) }
    }

    /// Unsigned a < b per byte.
    #[inline(always)]
    unsafe fn lt(a: __m128i, b: __m128i) -> __m128i {
        unsafe {
            let z = _mm_cmpeq_epi8(_mm_subs_epu8(b, a), _mm_setzero_si128());
            _mm_xor_si128(z, _mm_set1_epi8(-1))
        }
    }

    #[inline(always)]
    unsafe fn sel(m: __m128i, a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b)) }
    }

    #[inline(always)]
    unsafe fn lo(x: __m128i) -> __m128i {
        unsafe { _mm_unpacklo_epi8(x, _mm_setzero_si128()) }
    }

    #[inline(always)]
    unsafe fn hi(x: __m128i) -> __m128i {
        unsafe { _mm_unpackhi_epi8(x, _mm_setzero_si128()) }
    }

    /// Apply `f` to the low and high 8 lanes (widened to i16) and pack.
    #[inline(always)]
    unsafe fn halves(
        f: impl Fn(fn(__m128i) -> __m128i) -> __m128i,
        g: impl Fn(fn(__m128i) -> __m128i) -> __m128i,
    ) -> __m128i {
        unsafe { _mm_packus_epi16(f(|x| lo(x)), g(|x| hi(x))) }
    }

    #[inline(always)]
    unsafe fn delta(
        p1: __m128i,
        p0: __m128i,
        q0: __m128i,
        q1: __m128i,
        tc: __m128i,
    ) -> (__m128i, __m128i) {
        unsafe {
            let d = |w: fn(__m128i) -> __m128i| {
                let x = _mm_add_epi16(
                    _mm_slli_epi16::<2>(_mm_sub_epi16(w(q0), w(p0))),
                    _mm_sub_epi16(w(p1), w(q1)),
                );
                let x = _mm_srai_epi16::<3>(_mm_add_epi16(x, _mm_set1_epi16(4)));
                let t = w(tc);
                _mm_min_epi16(_mm_max_epi16(x, _mm_sub_epi16(_mm_setzero_si128(), t)), t)
            };
            let (dl, dh) = (d(|x| lo(x)), d(|x| hi(x)));
            (
                _mm_packus_epi16(_mm_add_epi16(lo(p0), dl), _mm_add_epi16(hi(p0), dh)),
                _mm_packus_epi16(_mm_sub_epi16(lo(q0), dl), _mm_sub_epi16(hi(q0), dh)),
            )
        }
    }

    #[inline(always)]
    unsafe fn strong(
        p3: __m128i,
        p2: __m128i,
        p1: __m128i,
        p0: __m128i,
        q0: __m128i,
        q1: __m128i,
    ) -> [__m128i; 4] {
        unsafe {
            let r = |v: __m128i, n: i32| -> __m128i {
                let v = _mm_add_epi16(v, _mm_set1_epi16(1 << (n - 1)));
                if n == 3 {
                    _mm_srli_epi16::<3>(v)
                } else {
                    _mm_srli_epi16::<2>(v)
                }
            };
            let s0 = |w: fn(__m128i) -> __m128i| {
                let s = _mm_add_epi16(_mm_add_epi16(w(p1), w(p0)), w(q0));
                r(
                    _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16::<1>(s), w(p2)), w(q1)),
                    3,
                )
            };
            let s1 = |w: fn(__m128i) -> __m128i| {
                let s = _mm_add_epi16(_mm_add_epi16(w(p1), w(p0)), w(q0));
                r(_mm_add_epi16(s, w(p2)), 2)
            };
            let s2 = |w: fn(__m128i) -> __m128i| {
                let s = _mm_add_epi16(_mm_add_epi16(w(p1), w(p0)), w(q0));
                let t = _mm_slli_epi16::<1>(_mm_add_epi16(w(p3), w(p2)));
                r(_mm_add_epi16(_mm_add_epi16(t, s), w(p2)), 3)
            };
            let s3 = |w: fn(__m128i) -> __m128i| {
                r(
                    _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16::<1>(w(p1)), w(p0)), w(q1)),
                    2,
                )
            };
            [
                halves(s0, s0),
                halves(s1, s1),
                halves(s2, s2),
                halves(s3, s3),
            ]
        }
    }

    /// floor((a + b) / 2) per byte.
    #[inline(always)]
    unsafe fn floor_avg(a: __m128i, b: __m128i) -> __m128i {
        unsafe {
            let odd = _mm_and_si128(_mm_xor_si128(a, b), _mm_set1_epi8(1));
            _mm_sub_epi8(_mm_avg_epu8(a, b), odd)
        }
    }

    /// (2 * a + b + c + 2) >> 2.
    #[inline(always)]
    unsafe fn smooth(a: __m128i, b: __m128i, c: __m128i) -> __m128i {
        unsafe { _mm_avg_epu8(a, floor_avg(b, c)) }
    }

    /// p1' of the bS < 4 filter (8-473): p1 moved towards the mean of p2 and
    /// the rounded mean of p0 and q0, by tC0 at most.
    #[inline(always)]
    unsafe fn side(p2: __m128i, p1: __m128i, middle: __m128i, tc0: __m128i) -> __m128i {
        unsafe {
            let to = floor_avg(p2, middle);
            _mm_min_epu8(
                _mm_max_epu8(to, _mm_subs_epu8(p1, tc0)),
                _mm_adds_epu8(p1, tc0),
            )
        }
    }

    /// Lines that pass the sample test (8-460).
    #[inline(always)]
    unsafe fn test([p1, p0, q0, q1]: [__m128i; 4], alpha: __m128i, beta: __m128i) -> __m128i {
        unsafe {
            let inside = _mm_and_si128(lt(abd(p1, p0), beta), lt(abd(q1, q0), beta));
            _mm_and_si128(lt(abd(p0, q0), alpha), inside)
        }
    }

    /// Transpose 8 rows of 8 bytes (low halves of `r`) into four
    /// registers holding columns (0|1), (2|3), (4|5), (6|7).
    #[inline(always)]
    unsafe fn t8x8(r: [__m128i; 8]) -> [__m128i; 4] {
        unsafe {
            let a0 = _mm_unpacklo_epi8(r[0], r[1]);
            let a1 = _mm_unpacklo_epi8(r[2], r[3]);
            let a2 = _mm_unpacklo_epi8(r[4], r[5]);
            let a3 = _mm_unpacklo_epi8(r[6], r[7]);
            let b0 = _mm_unpacklo_epi16(a0, a1);
            let b1 = _mm_unpackhi_epi16(a0, a1);
            let b2 = _mm_unpacklo_epi16(a2, a3);
            let b3 = _mm_unpackhi_epi16(a2, a3);
            [
                _mm_unpacklo_epi32(b0, b2),
                _mm_unpackhi_epi32(b0, b2),
                _mm_unpacklo_epi32(b1, b3),
                _mm_unpackhi_epi32(b1, b3),
            ]
        }
    }

    /// 8 samples of each of 8 lines from `a` and 8 from `b`, as columns.
    #[inline(always)]
    unsafe fn load_columns(a: *const u8, b: *const u8, s: usize) -> [__m128i; 8] {
        unsafe {
            let load = |p: *const u8| {
                t8x8([0, 1, 2, 3, 4, 5, 6, 7].map(|i| _mm_loadl_epi64(p.add(i * s).cast())))
            };
            let (a, b) = (load(a), load(b));
            [0, 1, 2, 3, 4, 5, 6, 7].map(|c| {
                if c % 2 == 0 {
                    _mm_unpacklo_epi64(a[c / 2], b[c / 2])
                } else {
                    _mm_unpackhi_epi64(a[c / 2], b[c / 2])
                }
            })
        }
    }

    /// # Safety
    /// Same contract as the NEON kernel.
    pub unsafe fn luma<const V: bool>(at: *mut u8, s: usize, f: &Filter<1>, bs4: bool) {
        unsafe {
            let first = if V { at.sub(4) } else { at.sub(4 * s) };
            let r = if V {
                load_columns(first, first.add(8 * s), s)
            } else {
                [0, 1, 2, 3, 4, 5, 6, 7].map(|i| _mm_loadu_si128(first.add(i * s).cast()))
            };
            let [p3, p2, p1, p0, q0, q1, q2, q3] = r;
            let near = [p1, p0, q0, q1];
            let splat = |v: u8| _mm_set1_epi8(v as i8);
            let beta = splat(f.beta[0]);
            let mut fm = test(near, splat(f.alpha[0]), beta);
            let tc0 = _mm_cvtsi32_si128(i32::from_ne_bytes(f.tc0[0].map(|t| t as u8)));
            let tc0 = _mm_unpacklo_epi8(tc0, tc0);
            let tc0 = _mm_unpacklo_epi16(tc0, tc0);
            if !bs4 {
                fm = _mm_and_si128(fm, _mm_cmpgt_epi8(tc0, _mm_set1_epi8(-1)));
            }
            if _mm_movemask_epi8(fm) == 0 {
                return;
            }
            let ap = lt(abd(p2, p0), beta);
            let aq = lt(abd(q2, q0), beta);
            if bs4 {
                let small = splat((f.alpha[0] >> 2) + 2);
                let sb = _mm_and_si128(fm, lt(abd(p0, q0), small));
                let (sp, sq) = (_mm_and_si128(ap, sb), _mm_and_si128(aq, sb));
                let ps = strong(p3, p2, p1, p0, q0, q1);
                let qs = strong(q3, q2, q1, q0, p0, p1);
                let out = [
                    p3,
                    sel(sp, ps[2], p2),
                    sel(sp, ps[1], p1),
                    sel(fm, sel(sp, ps[0], smooth(p1, p0, q1)), p0),
                    sel(fm, sel(sq, qs[0], smooth(q1, q0, p1)), q0),
                    sel(sq, qs[1], q1),
                    sel(sq, qs[2], q2),
                    q3,
                ];
                if V {
                    let lo = t8x8(out);
                    let hi = t8x8(out.map(|x| _mm_unpackhi_epi64(x, x)));
                    for (h, rows) in [lo, hi].into_iter().enumerate() {
                        for (k, two) in rows.into_iter().enumerate() {
                            let to = first.add((8 * h + 2 * k) * s);
                            _mm_storel_epi64(to.cast(), two);
                            _mm_storel_epi64(to.add(s).cast(), _mm_unpackhi_epi64(two, two));
                        }
                    }
                } else {
                    for (i, &v) in out.iter().enumerate().take(7).skip(1) {
                        _mm_storeu_si128(first.add(i * s).cast(), v);
                    }
                }
                return;
            }
            // Comparison masks are -1, so subtracting them counts.
            let tc = _mm_sub_epi8(_mm_sub_epi8(tc0, ap), aq);
            // Segments that are off hold no valid tC0; what comes of them is
            // not selected.
            let (np0, nq0) = delta(p1, p0, q0, q1, tc);
            let middle = _mm_avg_epu8(p0, q0);
            let p1 = sel(_mm_and_si128(fm, ap), side(p2, p1, middle, tc0), p1);
            let q1 = sel(_mm_and_si128(fm, aq), side(q2, q1, middle, tc0), q1);
            let (p0, q0) = (sel(fm, np0, p0), sel(fm, nq0, q0));
            if V {
                let (p, q) = (
                    [_mm_unpacklo_epi8(p1, p0), _mm_unpackhi_epi8(p1, p0)],
                    [_mm_unpacklo_epi8(q0, q1), _mm_unpackhi_epi8(q0, q1)],
                );
                for i in 0..4 {
                    let mut four = if i % 2 == 0 {
                        _mm_unpacklo_epi16(p[i / 2], q[i / 2])
                    } else {
                        _mm_unpackhi_epi16(p[i / 2], q[i / 2])
                    };
                    for k in 0..4 {
                        let to = at.sub(2).add((4 * i + k) * s) as *mut i32;
                        to.write_unaligned(_mm_cvtsi128_si32(four));
                        four = _mm_srli_si128::<4>(four);
                    }
                }
            } else {
                _mm_storeu_si128(at.sub(2 * s).cast(), p1);
                _mm_storeu_si128(at.sub(s).cast(), p0);
                _mm_storeu_si128(at.cast(), q0);
                _mm_storeu_si128(at.add(s).cast(), q1);
            }
        }
    }

    /// # Safety
    /// Same contract as the NEON kernel.
    pub unsafe fn chroma<const V: bool>(
        cb: *mut u8,
        cr: *mut u8,
        s: usize,
        f: &Filter<2>,
        bs4: bool,
    ) {
        unsafe {
            let near = if V {
                let r = load_columns(cb.sub(4), cr.sub(4), s);
                [r[2], r[3], r[4], r[5]]
            } else {
                [0, 1, 2, 3].map(|i| {
                    let line = |p: *mut u8| _mm_loadl_epi64(p.sub(2 * s).add(i * s).cast());
                    _mm_unpacklo_epi64(line(cb), line(cr))
                })
            };
            let both = |v: [u8; 2]| {
                _mm_unpacklo_epi64(_mm_set1_epi8(v[0] as i8), _mm_set1_epi8(v[1] as i8))
            };
            let mut fm = test(near, both(f.alpha), both(f.beta));
            let tc0 = _mm_loadl_epi64(f.tc0.as_ptr().cast());
            let tc0 = _mm_unpacklo_epi8(tc0, tc0);
            if !bs4 {
                fm = _mm_and_si128(fm, _mm_cmpgt_epi8(tc0, _mm_set1_epi8(-1)));
            }
            if _mm_movemask_epi8(fm) == 0 {
                return;
            }
            let [p1, p0, q0, q1] = near;
            let (np0, nq0) = if bs4 {
                (smooth(p1, p0, q1), smooth(q1, q0, p1))
            } else {
                delta(p1, p0, q0, q1, _mm_add_epi8(tc0, _mm_set1_epi8(1)))
            };
            let (p0, q0) = (sel(fm, np0, p0), sel(fm, nq0, q0));
            if V {
                let store = |p: *mut u8, mut v: __m128i| {
                    for k in 0..8 {
                        let to = p.sub(1).add(k * s) as *mut u16;
                        to.write_unaligned(_mm_cvtsi128_si32(v) as u16);
                        v = _mm_srli_si128::<2>(v);
                    }
                };
                store(cb, _mm_unpacklo_epi8(p0, q0));
                store(cr, _mm_unpackhi_epi8(p0, q0));
            } else {
                let store = |p: *mut u8, v: __m128i| _mm_storel_epi64(p.cast(), v);
                store(cb.sub(s), p0);
                store(cr.sub(s), _mm_unpackhi_epi64(p0, p0));
                store(cb, q0);
                store(cr, _mm_unpackhi_epi64(q0, q0));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: u32) -> impl FnMut() -> u32 {
        let mut s = seed.wrapping_mul(0x9e37_79b9) | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s >> 4
        }
    }

    fn inter(mv: Mv, pic: u8) -> Motion {
        let mut m = Motion::INTRA;
        m.mv[0] = [mv; 16];
        m.ref_idx[0] = [0; 4];
        m.ref_pic[0] = [pic; 4];
        m
    }

    #[test]
    fn strength_rules() {
        let none = MbInfo {
            slice: 0,
            ..MbInfo::NONE
        };
        let a = inter([0, 0], 7);
        let intra = MbInfo {
            flags: flag::INTRA,
            ..none
        };
        let coded = MbInfo { nonzero: 1, ..none };
        let (i, a, c) = ((&intra, &Motion::INTRA), (&none, &a), (&coded, &a));
        assert_eq!(boundary_strength(i, 3, a, 0, true), 4);
        assert_eq!(boundary_strength(i, 3, a, 0, false), 3);
        assert_eq!(boundary_strength(a, 3, c, 0, true), 2);
        for (mv, pic, bs) in [([3, 0], 7, 0), ([4, 0], 7, 1), ([0, 0], 8, 1)] {
            let b = inter(mv, pic);
            assert_eq!(boundary_strength(a, 3, (&none, &b), 0, false), bs);
        }
    }

    /// A macroblock with random motion from few choices, so that all cases
    /// of equal and swapped references and near vectors come up.
    fn random_mb(r: &mut impl FnMut() -> u32) -> (MbInfo, Motion) {
        let mut m = Motion::INTRA;
        let mut info = MbInfo {
            slice: 0,
            flags: 0,
            nonzero: (r() & r() & r()) as u16,
            ..MbInfo::NONE
        };
        let kind = r() % 4;
        let b_slice = r() % 3 != 0;
        let mut quad = [([0u8; 2], 0); 4];
        for q in &mut quad {
            let lists = if b_slice { r() % 3 } else { 0 };
            *q = ([(r() % 2) as u8, (r() % 2) as u8], lists);
        }
        let near = |r: &mut dyn FnMut() -> u32| {
            [0; 2].map(|_: i32| {
                [0i16, 3, -1, 4, i16::MIN, i16::MAX][[0, 0, 0, 1, 1, 2, 3, 4, 5][r() as usize % 9]]
            })
        };
        let (whole, whole8) = (kind == 0, kind < 2);
        let mvs: [[Mv; 16]; 2] = [0; 2].map(|_| [0; 16].map(|_| near(r)));
        for b in 0..16 {
            let q = if whole { 0 } else { quad_of(b) };
            let from = if whole {
                0
            } else if whole8 {
                quad_of(b)
            } else {
                b
            };
            let (pics, lists) = quad[q];
            for l in 0..2 {
                if lists == 2 || lists == l as u32 {
                    m.ref_idx[l][quad_of(b)] = pics[l] as i8;
                    m.ref_pic[l][quad_of(b)] = pics[l];
                    m.mv[l][b] = mvs[l][from];
                }
            }
        }
        if whole {
            info.flags |= flag::UNIFORM;
        }
        if whole8 {
            info.flags |= flag::WHOLE_8X8;
        }
        if r() % 3 == 0 {
            info.flags |= flag::TRANSFORM8;
            let any = |q: u16| {
                if info.nonzero >> q & 1 != 0 {
                    0x33 << q
                } else {
                    0
                }
            };
            info.nonzero = any(0) | any(2) | any(8) | any(10);
        }
        (info, m)
    }

    #[test]
    fn strengths_match_the_definition() {
        let mut seen = [0; 3];
        for seed in 1..6000 {
            let mut r = rng(seed);
            let (q, left, top) = (random_mb(&mut r), random_mb(&mut r), random_mb(&mut r));
            let [q, left, top] = [&q, &left, &top].map(|m| (&m.0, &m.1));
            let bs = strengths(q, Some(left), Some(top));
            for e in 0..4 {
                if e % 2 == 1 && q.0.is(flag::TRANSFORM8) {
                    continue;
                }
                for k in 0..4 {
                    let v = if e == 0 {
                        boundary_strength(left, 4 * k + 3, q, 4 * k, true)
                    } else {
                        boundary_strength(q, 4 * k + e - 1, q, 4 * k + e, false)
                    };
                    let h = if e == 0 {
                        boundary_strength(top, 12 + k, q, k, true)
                    } else {
                        boundary_strength(q, 4 * e - 4 + k, q, 4 * e + k, false)
                    };
                    for (d, expected) in [v, h].into_iter().enumerate() {
                        let Strengths { two, one } = bs[d];
                        assert_eq!(two & one, 0);
                        let bit = 4 * e + k;
                        let got = 2 * (two >> bit & 1) as u8 + (one >> bit & 1) as u8;
                        assert_eq!(got, expected, "seed {seed} direction {d} edge {e}.{k}");
                        seen[got as usize] += 1;
                    }
                }
            }
        }
        assert!(seen.iter().all(|&n| n > 10_000), "{seen:?}");
    }

    #[test]
    fn strong_filter_smooths_a_step() {
        let e = LaneParams {
            alpha: ALPHA[40] as i32,
            beta: BETA[40] as i32,
            tc0: 0,
        };
        let mut s = [100u8, 100, 100, 100, 150, 150, 150, 150];
        filter_luma_line(&mut s, true, &e);
        assert!(s[3] > 100 && s[4] < 150);
        let mut flat = [90u8; 8];
        filter_luma_line(&mut flat, true, &e);
        assert_eq!(flat, [90u8; 8]);
    }

    /// A step of random height at sample 8 of 16 in both directions plus
    /// small noise, so that every branch is taken.
    fn step_block(r: &mut impl FnMut() -> u32, vertical: bool, stride: usize) -> Vec<u8> {
        // Now and then so large that differences leave 8 bits.
        let height = if r() % 8 == 0 { 255 } else { 32 };
        let step = r() as i32 % (2 * height) - height;
        let base = [0, 40 + r() as i32 % 170, 255][r() as usize % 3];
        let spread = 1 + r() as i32 % 24;
        (0..16 * stride)
            .map(|i| {
                let across = if vertical { i % stride } else { i / stride };
                let side = if across < 8 { 0 } else { step };
                (base + side + r() as i32 % spread - spread / 2).clamp(0, 255) as u8
            })
            .collect()
    }

    /// Whether the kernels for AVX2 can be tested.
    fn has_avx2() -> bool {
        #[cfg(target_arch = "x86_64")]
        return avx2::tested("deblocking");
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    fn check_edges<const V: bool, const AVX2: bool>() {
        // Room for 16 samples after the edge, which AVX2 needs to be used
        // for vertical edges.
        let stride = 32;
        let at = if V { 8 } else { 8 * stride };
        for seed in 1..6000u32 {
            let mut r = rng(seed);
            let strong = r() % 3 == 0;
            let filter = |r: &mut dyn FnMut() -> u32| {
                let (a, b) = (16 + r() as usize % 36, 16 + r() as usize % 36);
                let tc0 = [0; 4].map(|_| match r() % 4 {
                    0 => -1,
                    bs => TC0[bs as usize - 1][a] as i8,
                });
                (ALPHA[a], BETA[b], tc0)
            };
            let (f, g) = (filter(&mut r), filter(&mut r));
            let src = step_block(&mut r, V, stride);
            let (mut a, mut b) = (src.clone(), src.clone());
            let one = Filter {
                alpha: [f.0],
                beta: [f.1],
                tc0: [f.2],
            };
            luma_edge::<V, AVX2>(&mut a, at, stride, &one, strong);
            luma_edge_scalar::<V>(&mut b, at, stride, &one, strong);
            assert_eq!(a, b, "luma, seed {seed} strong {strong}");

            let other = step_block(&mut r, V, stride);
            let two = Filter {
                alpha: [f.0, g.0],
                beta: [f.1, g.1],
                tc0: [f.2, g.2],
            };
            let (mut a, mut b) = ([src.clone(), other.clone()], [src, other]);
            let [cb, cr] = &mut a;
            chroma_edge::<V, AVX2>([cb, cr], at, stride, &two, strong);
            for (c, plane) in b.iter_mut().enumerate() {
                chroma_edge_scalar::<V>(plane, at, stride, c, &two, strong);
            }
            assert_eq!(a, b, "chroma, seed {seed} strong {strong}");
        }
    }

    #[test]
    fn simd_vertical_edges_match_scalar() {
        check_edges::<true, false>();
        if has_avx2() {
            check_edges::<true, true>();
        }
    }

    #[test]
    fn simd_horizontal_edges_match_scalar() {
        check_edges::<false, false>();
        if has_avx2() {
            check_edges::<false, true>();
        }
    }
}
