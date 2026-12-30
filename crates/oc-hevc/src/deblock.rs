//! Deblocking filter (H.265 8.7.2).
//!
//! The decoder marks the edges of transform and prediction blocks while it
//! rebuilds the coding tree, so the filter only visits those. It works on one
//! row of coding tree blocks at a time: first the vertical edges of the row,
//! then its horizontal ones, which change up to three luma rows of the row
//! above.

use crate::frame::Strip;
use crate::simd::Sample;
use crate::picture::{PicInfo, SliceParams, EDGE_PU, EDGE_TU, PRED_INTRA, PRED_PCM};

/// H.265 table 8-23, tc prime for QP 0..53.
const TC_TABLE: [i32; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3,
    3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];
/// H.265 table 8-22, beta prime for QP 0..51.
const BETA_TABLE: [i32; 52] = [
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
    /// PCM coding units are exempt from loop filtering (SPS
    /// pcm_loop_filter_disabled_flag).
    pub pcm_loop_filter_disabled: bool,
    pub bit_depth: [u32; 2],
}

/// Stands for "no reference picture"; -1 is a valid picture order count.
const NO_POC: i32 = i32::MIN;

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
    /// (8.7.2.4). `q` is the block right of or below the edge, `marks` what
    /// the decoder recorded about the edge.
    #[inline]
    fn strength(&self, q: usize, p: usize, marks: u8) -> u8 {
        let info = self.info;
        // The parameters of an edge come from the slice of the coding block
        // whose left or top edge it is, which is the q side (8.7.2.3).
        let (sq, sp) = (info.slice_id[q], info.slice_id[p]);
        let slice = &self.slices[sq as usize];
        if !slice.deblock
            || (!slice.filter_across && sq != sp)
            || (!self.params.filter_across_tiles && info.tile_id[q] != info.tile_id[p])
        {
            return 0;
        }
        let intra = |i: usize| matches!(info.pred_mode[i], PRED_INTRA | PRED_PCM);
        if intra(q) || intra(p) {
            return 2;
        }
        if marks & EDGE_TU != 0 && (info.cbf_luma[q] | info.cbf_luma[p]) != 0 {
            return 1;
        }
        // Most neighbours that get here move together.
        if sq == sp
            && info.mv[q] == info.mv[p]
            && info.ref_idx[q] == info.ref_idx[p]
            && info.pred_flag[q] == info.pred_flag[p]
        {
            return 0;
        }
        self.motion_differs(q, p) as u8
    }

    /// Whether two inter cells use other pictures or vectors a whole sample
    /// or more apart. Pictures are told apart by their order count.
    fn motion_differs(&self, q: usize, p: usize) -> bool {
        let info = self.info;
        let motion = |i: usize| {
            let slice = &self.slices[info.slice_id[i] as usize];
            [0, 1].map(|l| {
                if info.pred_flag[i] & (1 << l) == 0 {
                    return (NO_POC, [0, 0]);
                }
                let index = info.ref_idx[i][l].max(0) as usize;
                (
                    slice.ref_poc[l].get(index).copied().unwrap_or(NO_POC),
                    info.mv[i][l],
                )
            })
        };
        let ([(p0, mp0), (p1, mp1)], [(q0, mq0), (q1, mq1)]) = (motion(p), motion(q));
        let far = |a: [i16; 2], b: [i16; 2]| {
            (a[0] as i32 - b[0] as i32).abs() >= 4 || (a[1] as i32 - b[1] as i32).abs() >= 4
        };
        let straight = far(mp0, mq0) || far(mp1, mq1);
        let crossed = far(mp0, mq1) || far(mp1, mq0);
        if (p0, p1) == (q0, q1) {
            straight && (p0 != p1 || crossed)
        } else if (p0, p1) == (q1, q0) {
            crossed
        } else {
            true
        }
    }

    /// Whether the samples of a cell must stay as they are.
    #[inline]
    fn untouched(&self, i: usize) -> bool {
        let info = self.info;
        info.any_lossless
            && (info.bypass[i] != 0 || (self.params.pcm_loop_filter_disabled && info.pcm[i] != 0))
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
        let Input { info, params, .. } = *self;
        let w4 = info.width4;
        let luma = only.map_or(true, |c| c == 0);
        let chroma: &[usize] = match only {
            None if planes[1].width() != 0 => &[1, 2],
            Some(1) => &[1],
            Some(2) => &[2],
            _ => &[],
        };
        // Luma edges lie on a grid of 8 samples, and chroma edges on a grid of
        // 8 samples of their component.
        let (step_x, step_y) = if vertical { (2, 1) } else { (1, 2) };
        let (chroma_x, chroma_y) = if vertical {
            (2 * params.sub_w, params.sub_h)
        } else {
            (params.sub_w, 2 * params.sub_h)
        };
        let back = if vertical { 1 } else { w4 };
        let shift = if vertical { 0 } else { 2 };
        let mask = (EDGE_TU | EDGE_PU) << shift;
        for y4 in cells.step_by(step_y) {
            if !vertical && y4 == 0 {
                continue;
            }
            let row = info.index(0, y4 * 4);
            let marks = &info.edges[row..][..w4];
            for x4 in (if vertical { step_x } else { 0 }..w4).step_by(step_x) {
                if marks[x4] & mask == 0 {
                    continue;
                }
                let q = row + x4;
                let p = q - back;
                let strength = self.strength(q, p, marks[x4] >> shift);
                if strength == 0 {
                    continue;
                }
                let qp = (info.qp[q] as i32 + info.qp[p] as i32 + 1) >> 1;
                let slice = &self.slices[info.slice_id[q] as usize];
                let keep = [self.untouched(p), self.untouched(q)];
                if luma {
                    let scale = 1 << (params.bit_depth[0] - 8);
                    let beta = BETA_TABLE[(qp + slice.beta_offset).clamp(0, 51) as usize] * scale;
                    let index = qp + 2 * (strength as i32 - 1) + slice.tc_offset;
                    let tc = TC_TABLE[index.clamp(0, 53) as usize] * scale;
                    let max = (1 << params.bit_depth[0]) - 1;
                    if beta > 0 {
                        luma_segment(
                            &mut planes[0],
                            x4 * 4,
                            y4 * 4,
                            vertical,
                            beta,
                            tc,
                            keep,
                            max,
                        );
                    }
                }
                // One segment covers four chroma samples along the edge.
                if strength == 2 && x4 % chroma_x == 0 && y4 % chroma_y == 0 {
                    for &c in chroma {
                        let offset = if c == 1 {
                            params.cb_qp_offset
                        } else {
                            params.cr_qp_offset
                        };
                        // Only 4:2:0 maps qPiC through the chroma QP table.
                        let qpc = if params.chroma_420 {
                            chroma_qp_420(qp + offset)
                        } else {
                            (qp + offset).min(51)
                        };
                        let scale = 1 << (params.bit_depth[1] - 8);
                        let tc =
                            TC_TABLE[(qpc + 2 + slice.tc_offset).clamp(0, 53) as usize] * scale;
                        let max = (1 << params.bit_depth[1]) - 1;
                        let (x, y) = (x4 * 4 / params.sub_w, y4 * 4 / params.sub_h);
                        if tc > 0 {
                            chroma_segment(&mut planes[c], x, y, vertical, tc, keep, max);
                        }
                    }
                }
            }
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

/// Reads `N` samples across the edge at `(x, y)` for four lines along it:
/// `[k][i]` is sample `k`, counted from the p side, of line `i`.
#[inline(always)]
fn load<T: Sample, const N: usize>(
    plane: &Strip<T>,
    x: usize,
    y: usize,
    vertical: bool,
) -> [[i32; 4]; N] {
    let w = plane.width();
    let mut s = [[0i32; 4]; N];
    if vertical {
        let block = &plane.data()[plane.at(x, y) - N / 2..];
        for i in 0..4 {
            let line: &[T; N] = block[i * w..][..N].try_into().expect("constant length");
            for k in 0..N {
                s[k][i] = line[k].wide() as i32;
            }
        }
    } else {
        let block = &plane.data()[plane.at(x, y - N / 2)..];
        for (k, s) in s.iter_mut().enumerate() {
            let line: &[T; 4] = block[k * w..][..4].try_into().expect("constant length");
            *s = line.map(|v| v.wide() as i32);
        }
    }
    s
}

/// Writes back the samples `from..to` of what [`load`] returned.
#[inline(always)]
fn store<T: Sample, const N: usize>(
    plane: &mut Strip<T>,
    x: usize,
    y: usize,
    vertical: bool,
    s: &[[i32; 4]; N],
    from: usize,
    to: usize,
) {
    let w = plane.width();
    if vertical {
        let at = plane.at(x, y) - N / 2;
        let block = &mut plane.data_mut()[at..];
        for i in 0..4 {
            let line = &mut block[i * w..][..N];
            for k in from..to {
                line[k] = T::narrow(s[k][i] as u16);
            }
        }
    } else {
        let at = plane.at(x, y - N / 2);
        let block = &mut plane.data_mut()[at..];
        for k in from..to {
            let line: &mut [T; 4] = (&mut block[k * w..][..4])
                .try_into()
                .expect("constant length");
            *line = s[k].map(|v| T::narrow(v as u16));
        }
    }
}

/// Filters four lines of a luma edge (8.7.2.5.3, 8.7.2.5.6, 8.7.2.5.7).
/// `keep` names the sides, p and q, that must not change.
#[allow(clippy::too_many_arguments)]
fn luma_segment<T: Sample>(
    plane: &mut Strip<T>,
    x: usize,
    y: usize,
    vertical: bool,
    beta: i32,
    tc: i32,
    keep: [bool; 2],
    max: i32,
) {
    // The decisions need two of the four lines, and most segments end here.
    let w = plane.width();
    let (along, across) = if vertical { (w, 1) } else { (1, w) };
    let block = &plane.data()[plane.at(x, y) - 4 * across..][..3 * along + 7 * across + 1];
    let line =
        |i: usize| -> [i32; 8] { std::array::from_fn(|k| block[i * along + k * across].wide() as i32) };
    let ends = [line(0), line(3)];
    let bend = |a: i32, b: i32, c: i32| (a - 2 * b + c).abs();
    let dp = ends.map(|l| bend(l[1], l[2], l[3]));
    let dq = ends.map(|l| bend(l[6], l[5], l[4]));
    let d = dp[0] + dq[0] + dp[1] + dq[1];
    if d >= beta {
        return;
    }
    let strong = (0..2).all(|n| {
        let l = &ends[n];
        2 * (dp[n] + dq[n]) < beta >> 2
            && (l[0] - l[3]).abs() + (l[4] - l[7]).abs() < beta >> 3
            && (l[3] - l[4]).abs() < (5 * tc + 1) >> 1
    });
    let s = load::<T, 8>(plane, x, y, vertical);
    let [p3, p2, p1, p0, q0, q1, q2, q3] = s;
    let mut out = s;
    let (from, to);
    if strong {
        for i in 0..4 {
            let near = |v: i32, sum: i32| v + (sum - v).clamp(-2 * tc, 2 * tc);
            out[3][i] = near(
                p0[i],
                (p2[i] + 2 * p1[i] + 2 * p0[i] + 2 * q0[i] + q1[i] + 4) >> 3,
            );
            out[2][i] = near(p1[i], (p2[i] + p1[i] + p0[i] + q0[i] + 2) >> 2);
            out[1][i] = near(
                p2[i],
                (2 * p3[i] + 3 * p2[i] + p1[i] + p0[i] + q0[i] + 4) >> 3,
            );
            out[4][i] = near(
                q0[i],
                (p1[i] + 2 * p0[i] + 2 * q0[i] + 2 * q1[i] + q2[i] + 4) >> 3,
            );
            out[5][i] = near(q1[i], (p0[i] + q0[i] + q1[i] + q2[i] + 2) >> 2);
            out[6][i] = near(
                q2[i],
                (p0[i] + q0[i] + q1[i] + 3 * q2[i] + 2 * q3[i] + 4) >> 3,
            );
        }
        (from, to) = (1, 7);
    } else {
        // The second sample of a side changes only where the side is smooth.
        let side = (beta + (beta >> 1)) >> 3;
        let (inner_p, inner_q) = (dp[0] + dp[1] < side, dq[0] + dq[1] < side);
        for i in 0..4 {
            let delta = (9 * (q0[i] - p0[i]) - 3 * (q1[i] - p1[i]) + 8) >> 4;
            // Lines that differ this much show an edge of the picture itself.
            let on = (delta.abs() < tc * 10) as i32;
            let delta = delta.clamp(-tc, tc);
            out[3][i] = p0[i] + delta * on;
            out[4][i] = q0[i] - delta * on;
            let half = tc >> 1;
            let dp = ((((p2[i] + p0[i] + 1) >> 1) - p1[i] + delta) >> 1).clamp(-half, half);
            let dq = ((((q2[i] + q0[i] + 1) >> 1) - q1[i] - delta) >> 1).clamp(-half, half);
            out[2][i] = p1[i] + dp * on * inner_p as i32;
            out[5][i] = q1[i] + dq * on * inner_q as i32;
        }
        (from, to) = (2, 6);
    }
    for row in &mut out[from..to] {
        *row = row.map(|v| v.clamp(0, max));
    }
    store(
        plane,
        x,
        y,
        vertical,
        &out,
        if keep[0] { 4 } else { from },
        if keep[1] { 4 } else { to },
    );
}

/// Filters four lines of a chroma edge (8.7.2.5.8).
fn chroma_segment<T: Sample>(
    plane: &mut Strip<T>,
    x: usize,
    y: usize,
    vertical: bool,
    tc: i32,
    keep: [bool; 2],
    max: i32,
) {
    let mut s = load::<T, 4>(plane, x, y, vertical);
    let [p1, p0, q0, q1] = s;
    for i in 0..4 {
        let delta = ((((q0[i] - p0[i]) * 4) + p1[i] - q1[i] + 4) >> 3).clamp(-tc, tc);
        s[1][i] = (p0[i] + delta).clamp(0, max);
        s[2][i] = (q0[i] - delta).clamp(0, max);
    }
    store(
        plane,
        x,
        y,
        vertical,
        &s,
        if keep[0] { 2 } else { 1 },
        if keep[1] { 2 } else { 3 },
    );
}
