//! Inter prediction: reference picture lists (H.265 8.3.4), merge and AMVP
//! candidate derivation (8.5.3.1), motion compensated interpolation
//! (8.5.3.3.2, 8.5.3.3.3) and weighted sample prediction (8.5.3.3.4).
//!
//! The arithmetic follows the reference implementation the rest of this crate
//! is verified against, so that predictions are bit identical.

use std::sync::Arc;

use crate::error::Result;
use crate::frame::{Frame, Strip};
use crate::mc;
use crate::param::Sps;
use crate::picture::{PicInfo, Picture};
use crate::slice::{SliceType};
use crate::slice_header::PredWeight;

/// Largest number of active reference indices in one list.
pub const MAX_REF: usize = 16;

/// Part modes as coded in the bitstream, in the order H.265 7.3.8.5 uses.
pub const PART_2NX2N: u8 = 0;
pub const PART_2NXN: u8 = 1;
pub const PART_NX2N: u8 = 2;
pub const PART_2NXNU: u8 = 3;
pub const PART_2NXND: u8 = 4;
pub const PART_NLX2N: u8 = 5;
pub const PART_NRX2N: u8 = 6;
pub const PART_NXN: u8 = 7;

/// Motion parameters of one prediction unit (PBMotion in the reference decoder).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Motion {
    pub mv: [[i16; 2]; 2],
    pub ref_idx: [i8; 2],
    pub used: [bool; 2],
}

impl Motion {
    /// Candidate equality of H.265 8.5.3.1.2: unused lists are not compared.
    fn same(&self, other: &Motion) -> bool {
        for i in 0..2 {
            if self.used[i] != other.used[i] {
                return false;
            }
            if self.used[i] && (self.mv[i] != other.mv[i] || self.ref_idx[i] != other.ref_idx[i]) {
                return false;
            }
        }
        true
    }
}

/// Reference picture lists of the slice that is being decoded.
#[derive(Clone, Default)]
pub struct RefLists {
    /// Picture order count of every list entry, including unavailable ones.
    pub poc: [Vec<i32>; 2],
    /// Whether the entry is a long term reference.
    pub long_term: [Vec<bool>; 2],
    /// The picture of every entry, or None when it is missing.
    pub frames: [Vec<Option<Arc<Frame>>>; 2],
    /// The collocated picture for temporal motion vectors.
    pub collocated: Option<Arc<Frame>>,
}

fn clip3(lo: i32, hi: i32, v: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

fn sign(v: i32) -> i32 {
    if v < 0 {
        -1
    } else {
        1
    }
}

/// Scales a motion vector from one temporal distance to another (8.5.3.2.8).
pub fn scale_mv(mv: [i16; 2], col_dist: i32, cur_dist: i32) -> [i16; 2] {
    let td = clip3(-128, 127, col_dist);
    let tb = clip3(-128, 127, cur_dist);
    if td == 0 {
        return mv;
    }
    let tx = (16384 + (td.abs() >> 1)) / td;
    let sf = clip3(-4096, 4095, (tb * tx + 32) >> 6);
    let scale = |c: i16| -> i16 {
        let p = sf * c as i32;
        clip3(-32768, 32767, sign(p) * ((p.abs() + 127) >> 8)) as i16
    };
    [scale(mv[0]), scale(mv[1])]
}

/// Everything candidate derivation and interpolation need to know about the
/// slice currently being decoded.
pub struct Ctx<'a> {
    pub info: &'a PicInfo,
    pub lists: &'a RefLists,
    pub width: usize,
    pub height: usize,
    pub poc: i32,
    pub slice_type: SliceType,
    /// Partitioning of the current coding unit.
    pub part: u8,
    pub log2_ctb: u32,
    pub log2_min_tb: u32,
    /// Coding tree blocks per row, used by the z-scan address of 8.5.3.2.3.
    pub ctb_per_row: usize,
    pub log2_parallel_merge: u32,
    pub temporal_mvp: bool,
    pub collocated_from_l0: bool,
    pub num_ref_l0: usize,
    pub num_ref_l1: usize,
}

impl<'a> Ctx<'a> {
    /// Picture order count an active reference index points at.
    fn ref_poc(&self, list: usize, idx: usize) -> i32 {
        *self.lists.poc[list].get(idx).unwrap_or(&i32::MIN)
    }

    fn ref_long_term(&self, list: usize, idx: usize) -> bool {
        *self.lists.long_term[list].get(idx).unwrap_or(&false)
    }

    fn ref_picture(&self, list: usize, idx: usize) -> Option<&'a Frame> {
        self.lists.frames[list].get(idx)?.as_deref()
    }

    /// NoBackwardPredFlag (8.5.3.2.9): no picture of the lists comes after the
    /// current one in output order.
    fn no_later_reference(&self) -> bool {
        self.lists.poc.iter().flatten().all(|&poc| poc <= self.poc)
    }

    /// Address of a transform block in z-scan order (6.5.2).
    fn zscan_addr(&self, x: usize, y: usize) -> usize {
        // The bits of a coordinate in the even positions. A coding tree block
        // has at most 16 transform blocks to a side.
        const SPREAD: [u8; 16] = [0, 1, 4, 5, 16, 17, 20, 21, 64, 65, 68, 69, 80, 81, 84, 85];
        let bits = self.log2_ctb - self.log2_min_tb;
        let mask = (1usize << bits) - 1;
        let bx = (x >> self.log2_min_tb) & mask & 15;
        let by = (y >> self.log2_min_tb) & mask & 15;
        let z = SPREAD[bx] as usize | (SPREAD[by] as usize) << 1;
        let ctb = (y >> self.log2_ctb) * self.ctb_per_row + (x >> self.log2_ctb);
        ctb << (2 * bits) | z
    }

    /// Availability of a neighbouring block for motion prediction (8.5.3.2.3).
    #[allow(clippy::too_many_arguments)]
    fn available(
        &self,
        xc: usize,
        yc: usize,
        ncs: usize,
        xp: usize,
        yp: usize,
        npbw: usize,
        npbh: usize,
        part_idx: usize,
        xn: isize,
        yn: isize,
    ) -> bool {
        if xn < 0 || yn < 0 {
            return false;
        }
        let (xn, yn) = (xn as usize, yn as usize);
        if xn >= self.width || yn >= self.height {
            return false;
        }
        // Slices and tiles are independent for motion prediction (8.5.3.2.2).
        if !self.info.same_owner((xn, yn), (xp, yp)) {
            return false;
        }
        let same_cb = xc <= xn && xn < xc + ncs && yc <= yn && yn < yc + ncs;
        let avail = if same_cb {
            !(npbw * 2 == ncs && npbh * 2 == ncs && part_idx == 1 && yn >= yc + npbh && xn < xc + npbw)
        } else {
            self.zscan_addr(xn, yn) <= self.zscan_addr(xp, yp)
        };
        avail && !self.info.is_intra(xn, yn)
    }

    /// Discards candidates that fall into the same merging estimation region.
    fn same_mer(&self, xp: usize, yp: usize, xn: isize, yn: isize) -> bool {
        if xn < 0 || yn < 0 {
            return true;
        }
        let l = self.log2_parallel_merge;
        (xp >> l) == (xn as usize >> l) && (yp >> l) == (yn as usize >> l)
    }
}

/// Spatial merging candidates of H.265 8.5.3.2.2.
#[allow(clippy::too_many_arguments)]
fn merge_candidates(
    ctx: &Ctx,
    xc: usize,
    yc: usize,
    ncs: usize,
    xp: usize,
    yp: usize,
    npbw: usize,
    npbh: usize,
    part_idx: usize,
    max_cand: usize,
) -> Vec<Motion> {
    // Coding units of 8x8 use one single candidate list for all partitions.
    let single_mcl = ctx.log2_parallel_merge > 2 && ncs == 8;
    let (xp, yp, npbw, npbh, part_idx) = if single_mcl {
        (xc, yc, ncs, ncs, 0)
    } else {
        (xp, yp, npbw, npbh, part_idx)
    };
    let part = ctx.part;
    let mut out: Vec<Motion> = Vec::with_capacity(max_cand);
    // Index of the position each candidate takes, used for the redundancy
    // checks; None means the candidate was discarded.
    let mut idx_a1: Option<usize> = None;
    let mut idx_b1: Option<usize> = None;

    // --- A1 ---
    let (xa1, ya1) = (xp as isize - 1, (yp + npbh) as isize - 1);
    let available_a1 = if ctx.same_mer(xp, yp, xa1, ya1) {
        false
    } else if part_idx == 1 && matches!(part, PART_NX2N | PART_NLX2N | PART_NRX2N) {
        false
    } else {
        ctx.available(xc, yc, ncs, xp, yp, npbw, npbh, part_idx, xa1, ya1)
    };
    if available_a1 {
        idx_a1 = Some(out.len());
        out.push(ctx.info.motion_at(xa1 as usize, ya1 as usize));
    }
    if out.len() >= max_cand {
        return out;
    }

    // --- B1 ---
    let (xb1, yb1) = ((xp + npbw) as isize - 1, yp as isize - 1);
    let available_b1 = if ctx.same_mer(xp, yp, xb1, yb1) {
        false
    } else if part_idx == 1 && matches!(part, PART_2NXN | PART_2NXNU | PART_2NXND) {
        false
    } else {
        ctx.available(xc, yc, ncs, xp, yp, npbw, npbh, part_idx, xb1, yb1)
    };
    if available_b1 {
        let b1 = ctx.info.motion_at(xb1 as usize, yb1 as usize);
        if let Some(i) = idx_a1 {
            // Redundant to A1.
            if out[i].same(&b1) {
                idx_b1 = idx_a1;
            }
        }
        if idx_b1.is_none() {
            idx_b1 = Some(out.len());
            out.push(b1);
        }
    }
    if out.len() >= max_cand {
        return out;
    }

    // --- B0 ---
    let (xb0, yb0) = ((xp + npbw) as isize, yp as isize - 1);
    let available_b0 = if ctx.same_mer(xp, yp, xb0, yb0) {
        false
    } else {
        ctx.available(xc, yc, ncs, xp, yp, npbw, npbh, part_idx, xb0, yb0)
    };
    if available_b0 {
        let b0 = ctx.info.motion_at(xb0 as usize, yb0 as usize);
        let dup = idx_b1.map(|i| out[i].same(&b0)).unwrap_or(false);
        if !dup {
            out.push(b0);
        }
    }
    if out.len() >= max_cand {
        return out;
    }

    // --- A0 ---
    let (xa0, ya0) = (xp as isize - 1, (yp + npbh) as isize);
    let available_a0 = if ctx.same_mer(xp, yp, xa0, ya0) {
        false
    } else {
        ctx.available(xc, yc, ncs, xp, yp, npbw, npbh, part_idx, xa0, ya0)
    };
    if available_a0 {
        let a0 = ctx.info.motion_at(xa0 as usize, ya0 as usize);
        let dup = idx_a1.map(|i| out[i].same(&a0)).unwrap_or(false);
        if !dup {
            out.push(a0);
        }
    }
    if out.len() >= max_cand {
        return out;
    }

    // --- B2 ---
    let (xb2, yb2) = (xp as isize - 1, yp as isize - 1);
    let available_b2 = if out.len() == 4 || ctx.same_mer(xp, yp, xb2, yb2) {
        false
    } else {
        ctx.available(xc, yc, ncs, xp, yp, npbw, npbh, part_idx, xb2, yb2)
    };
    if available_b2 {
        let b2 = ctx.info.motion_at(xb2 as usize, yb2 as usize);
        let dup_b1 = idx_b1.map(|i| out[i].same(&b2)).unwrap_or(false);
        let dup_a1 = idx_a1.map(|i| out[i].same(&b2)).unwrap_or(false);
        if !dup_b1 && !dup_a1 {
            out.push(b2);
        }
    }
    out
}

const TABLE_8_19: [[usize; 12]; 2] = [
    [0, 1, 0, 2, 1, 2, 0, 3, 1, 3, 2, 3],
    [1, 0, 2, 0, 2, 1, 3, 0, 3, 1, 3, 2],
];

/// Motion vector of the collocated picture at one position (8.5.3.2.8).
#[allow(clippy::too_many_arguments)]
fn collocated_mv(
    ctx: &Ctx,
    col: &Frame,
    xcol: usize,
    ycol: usize,
    ref_idx: usize,
    list: usize,
) -> Result<Option<[i16; 2]>> {
    let Some(motion) = col.motion_at(xcol, ycol)? else {
        return Ok(None);
    };
    let l = match motion.flags & 3 {
        1 => 0,
        2 => 1,
        // Both lists are used. When no reference of the slice follows it in
        // output order, the list asked for, or else the one that the slice
        // does not take the collocated picture from.
        _ if ctx.no_later_reference() => list,
        _ => ctx.collocated_from_l0 as usize,
    };
    let col_lt = motion.flags >> (2 + l) & 1 != 0;
    if ctx.ref_long_term(list, ref_idx) != col_lt {
        return Ok(None);
    }
    let col_dist = col.poc.wrapping_sub(motion.poc[l]);
    let cur_dist = ctx.poc.wrapping_sub(ctx.ref_poc(list, ref_idx));
    Ok(Some(if col_lt || col_dist == cur_dist {
        motion.mv[l]
    } else {
        scale_mv(motion.mv[l], col_dist, cur_dist)
    }))
}

/// Temporal luma motion vector predictor of 8.5.3.1.7.
fn temporal_mv(
    ctx: &Ctx,
    xp: usize,
    yp: usize,
    npbw: usize,
    npbh: usize,
    ref_idx: usize,
    list: usize,
) -> Result<Option<[i16; 2]>> {
    if !ctx.temporal_mvp {
        return Ok(None);
    }
    let Some(col) = ctx.lists.collocated.as_deref() else {
        return Ok(None);
    };
    let (xbr, ybr) = (xp + npbw, yp + npbh);
    if (yp >> ctx.log2_ctb) == (ybr >> ctx.log2_ctb) && xbr < ctx.width && ybr < ctx.height {
        if let Some(mv) = collocated_mv(ctx, col, xbr & !15, ybr & !15, ref_idx, list)? {
            return Ok(Some(mv));
        }
    }
    let xc = (xp + (npbw >> 1)) & !15;
    let yc = (yp + (npbh >> 1)) & !15;
    collocated_mv(ctx, col, xc, yc, ref_idx, list)
}

/// Adds the combined bi-predictive candidates of 8.5.3.2.4.
fn combined_bipred(ctx: &Ctx, list: &mut Vec<Motion>, max_cand: usize) {
    if list.len() <= 1 || list.len() >= max_cand {
        return;
    }
    let num_orig = list.len();
    let mut comb = 0usize;
    while list.len() < max_cand {
        let (l0, l1) = (TABLE_8_19[0][comb], TABLE_8_19[1][comb]);
        let (c0, c1) = (list[l0], list[l1]);
        if c0.used[0] && c1.used[1] {
            let p0 = ctx.ref_poc(0, c0.ref_idx[0].max(0) as usize);
            let p1 = ctx.ref_poc(1, c1.ref_idx[1].max(0) as usize);
            if p0 != p1 || c0.mv[0] != c1.mv[1] {
                list.push(Motion {
                    mv: [c0.mv[0], c1.mv[1]],
                    ref_idx: [c0.ref_idx[0], c1.ref_idx[1]],
                    used: [true, true],
                });
            }
        }
        comb += 1;
        if comb == num_orig * (num_orig - 1) || list.len() == max_cand {
            break;
        }
    }
}

/// Fills the candidate list with zero motion vectors (8.5.3.2.5).
fn zero_mv(ctx: &Ctx, list: &mut Vec<Motion>, max_cand: usize) {
    let num_ref = if ctx.slice_type == SliceType::P {
        ctx.num_ref_l0
    } else {
        ctx.num_ref_l0.min(ctx.num_ref_l1)
    };
    let mut zero_idx = 0usize;
    while list.len() < max_cand {
        let ref_idx = if zero_idx < num_ref { zero_idx } else { 0 } as i8;
        if ctx.slice_type == SliceType::P {
            list.push(Motion { mv: [[0, 0]; 2], ref_idx: [ref_idx, 0], used: [true, false] });
        } else {
            list.push(Motion { mv: [[0, 0]; 2], ref_idx: [ref_idx, ref_idx], used: [true, true] });
        }
        zero_idx += 1;
    }
}

/// Merge candidate list of one prediction unit (8.5.3.2.1).
#[allow(clippy::too_many_arguments)]
pub fn merge_candidate(
    ctx: &Ctx,
    xc: usize,
    yc: usize,
    ncs: usize,
    xp: usize,
    yp: usize,
    npbw: usize,
    npbh: usize,
    part_idx: usize,
    max_cand: usize,
    idx: usize,
) -> Result<Motion> {
    let single_mcl = ctx.log2_parallel_merge > 2 && ncs == 8;
    let (mxp, myp, mw, mh) = if single_mcl { (xc, yc, ncs, ncs) } else { (xp, yp, npbw, npbh) };
    // Later candidates never change earlier ones, so the list only has to
    // grow as far as the one that is used.
    let enough = max_cand.min(idx + 1);
    let mut list = merge_candidates(ctx, xc, yc, ncs, mxp, myp, mw, mh, part_idx, enough);
    if list.len() <= idx && list.len() < max_cand {
        let mut col = Motion::default();
        if let Some(mv) = temporal_mv(ctx, mxp, myp, mw, mh, 0, 0)? {
            col.mv[0] = mv;
            col.ref_idx[0] = 0;
            col.used[0] = true;
        }
        if ctx.slice_type == SliceType::B {
            if let Some(mv) = temporal_mv(ctx, mxp, myp, mw, mh, 0, 1)? {
                col.mv[1] = mv;
                col.ref_idx[1] = 0;
                col.used[1] = true;
            }
        }
        if col.used[0] || col.used[1] {
            list.push(col);
        }
    }
    if list.len() <= idx && ctx.slice_type == SliceType::B {
        combined_bipred(ctx, &mut list, max_cand);
    }
    if list.len() <= idx {
        zero_mv(ctx, &mut list, max_cand);
    }
    let mut chosen = list.get(idx).copied().unwrap_or_default();
    // 8x4 and 4x8 blocks predict from one picture only (8.5.3.2.2).
    if chosen.used[0] && chosen.used[1] && npbw + npbh == 12 {
        chosen.ref_idx[1] = 0;
        chosen.used[1] = false;
    }
    Ok(chosen)
}

/// Predicts a motion vector from the neighbouring blocks of 8.5.3.1.6.
///
/// `list` selects L0 or L1 and `ref_idx` is the reference index the current
/// prediction unit uses. The result is the two entry candidate list of
/// 8.5.3.1.5, after temporal prediction and zero filling.
#[allow(clippy::too_many_arguments)]
pub fn amvp_list(
    ctx: &Ctx,
    xc: usize,
    yc: usize,
    ncs: usize,
    xp: usize,
    yp: usize,
    npbw: usize,
    npbh: usize,
    part_idx: usize,
    list: usize,
    ref_idx: usize,
) -> Result<[[i16; 2]; 2]> {
    let other = 1 - list;
    let target_poc = ctx.ref_poc(list, ref_idx);
    let target_long_term = ctx.ref_long_term(list, ref_idx);
    // Same POC test for a list entry of the current picture.
    let same_poc = |l: usize, idx: i8| ctx.ref_poc(l, idx.max(0) as usize) == target_poc;
    let long_term_of = |l: usize, idx: i8| ctx.ref_long_term(l, idx.max(0) as usize);

    let mut avail = [false; 2];
    let mut mv = [[0i16; 2]; 2];
    let mut cand_ref = [0usize; 2];
    let mut cand_list = [0usize; 2];

    // Index 0 is A0 (below left), 1 is A1 (left).
    let xa = [xp as isize - 1, xp as isize - 1];
    let ya = [(yp + npbh) as isize, (yp + npbh) as isize - 1];
    let avail_a = [
        ctx.available(xc, yc, ncs, xp, yp, npbw, npbh, part_idx, xa[0], ya[0]),
        ctx.available(xc, yc, ncs, xp, yp, npbw, npbh, part_idx, xa[1], ya[1]),
    ];
    let scaled_flag = avail_a[0] || avail_a[1];
    // 6. predictor from the same picture as the one we reference
    for k in 0..2 {
        if avail_a[k] && !avail[0] {
            let vi = ctx.info.motion_at(xa[k] as usize, ya[k] as usize);
            if vi.used[list] && same_poc(list, vi.ref_idx[list]) {
                avail[0] = true;
                mv[0] = vi.mv[list];
                cand_ref[0] = vi.ref_idx[list].max(0) as usize;
                cand_list[0] = list;
            } else if vi.used[other] && same_poc(other, vi.ref_idx[other]) {
                avail[0] = true;
                mv[0] = vi.mv[other];
                cand_ref[0] = vi.ref_idx[other].max(0) as usize;
                cand_list[0] = other;
            }
        }
    }
    // 7. otherwise any predictor of the same long term type, scaled later
    for k in 0..2 {
        if avail[0] {
            break;
        }
        if !avail_a[k] {
            continue;
        }
        let vi = ctx.info.motion_at(xa[k] as usize, ya[k] as usize);
        if vi.used[list] && long_term_of(list, vi.ref_idx[list]) == target_long_term {
            avail[0] = true;
            mv[0] = vi.mv[list];
            cand_ref[0] = vi.ref_idx[list].max(0) as usize;
            cand_list[0] = list;
        } else if vi.used[other] && long_term_of(other, vi.ref_idx[other]) == target_long_term {
            avail[0] = true;
            mv[0] = vi.mv[other];
            cand_ref[0] = vi.ref_idx[other].max(0) as usize;
            cand_list[0] = other;
        }
        if avail[0] {
            let long_a = ctx.ref_long_term(cand_list[0], cand_ref[0]);
            if !long_a && !target_long_term {
                let dist_a = ctx.poc.wrapping_sub(ctx.ref_poc(cand_list[0], cand_ref[0]));
                let dist_x = ctx.poc - target_poc;
                mv[0] = scale_mv(mv[0], dist_a, dist_x);
            }
        }
    }

    // --- B: B0 right, B1 above right, B2 above left ---
    let xb = [(xp + npbw) as isize, (xp + npbw) as isize - 1, xp as isize - 1];
    let yb = [yp as isize - 1, yp as isize - 1, yp as isize - 1];
    let mut avail_b = [false; 3];
    for k in 0..3 {
        avail_b[k] = ctx.available(xc, yc, ncs, xp, yp, npbw, npbh, part_idx, xb[k], yb[k]);
        if avail_b[k] && !avail[1] {
            let vi = ctx.info.motion_at(xb[k] as usize, yb[k] as usize);
            if vi.used[list] && same_poc(list, vi.ref_idx[list]) {
                avail[1] = true;
                mv[1] = vi.mv[list];
                cand_ref[1] = vi.ref_idx[list].max(0) as usize;
                cand_list[1] = list;
            } else if vi.used[other] && same_poc(other, vi.ref_idx[other]) {
                avail[1] = true;
                mv[1] = vi.mv[other];
                cand_ref[1] = vi.ref_idx[other].max(0) as usize;
                cand_list[1] = other;
            }
        }
    }
    // 4. without an A predictor the unscaled B predictor also serves as A
    if !scaled_flag && avail[1] {
        avail[0] = true;
        mv[0] = mv[1];
        cand_ref[0] = cand_ref[1];
        cand_list[0] = cand_list[1];
    }
    // 5. and a scaled B predictor is added separately
    if !scaled_flag {
        avail[1] = false;
        for k in 0..3 {
            if avail[1] {
                break;
            }
            if !avail_b[k] {
                continue;
            }
            let vi = ctx.info.motion_at(xb[k] as usize, yb[k] as usize);
            if vi.used[list] && long_term_of(list, vi.ref_idx[list]) == target_long_term {
                avail[1] = true;
                mv[1] = vi.mv[list];
                cand_ref[1] = vi.ref_idx[list].max(0) as usize;
                cand_list[1] = list;
            } else if vi.used[other] && long_term_of(other, vi.ref_idx[other]) == target_long_term {
                avail[1] = true;
                mv[1] = vi.mv[other];
                cand_ref[1] = vi.ref_idx[other].max(0) as usize;
                cand_list[1] = other;
            }
            if avail[1] {
                let long_b = ctx.ref_long_term(cand_list[1], cand_ref[1]);
                if ctx.ref_poc(cand_list[1], cand_ref[1]) != target_poc && !long_b && !target_long_term {
                    let dist_b = ctx.poc.wrapping_sub(ctx.ref_poc(cand_list[1], cand_ref[1]));
                    let dist_x = ctx.poc - target_poc;
                    mv[1] = scale_mv(mv[1], dist_b, dist_x);
                }
            }
        }
    }

    // 8.5.3.1.5: the temporal predictor is only used when the two spatial
    // candidates are missing or identical.
    let need_temporal = !(avail[0] && avail[1] && (mv[0] != mv[1]));
    let temporal = if need_temporal {
        temporal_mv(ctx, xp, yp, npbw, npbh, ref_idx, list)?
    } else {
        None
    };

    let mut out = [[0i16; 2]; 2];
    let mut n = 0usize;
    if avail[0] {
        out[n] = mv[0];
        n += 1;
    }
    if avail[1] && (!avail[0] || mv[0] != mv[1]) {
        out[n] = mv[1];
        n += 1;
    }
    if let Some(t) = temporal {
        if n < 2 {
            out[n] = t;
        }
    }
    Ok(out)
}

/// Generates the prediction samples of one prediction unit in place (8.5.3.3).
///
/// `planes` are those of the picture being decoded; `weights` is the explicit
/// weighting table when the slice uses one.
#[allow(clippy::too_many_arguments)]
pub fn predict<T: mc::Predicted>(
    ctx: &Ctx,
    weights: Option<&PredWeight>,
    sps: &Sps,
    planes: &mut [Strip<T>; 3],
    (xp, yp): (usize, usize),
    (width, height): (usize, usize),
    vi: &Motion,
    scratch: &mut mc::Scratch,
) -> Result<()> {
    let (sub_w, sub_h) = Picture::subsampling(sps.chroma_format_idc);
    let refs: [Option<&Frame>; 2] = std::array::from_fn(|l| {
        vi.used[l].then(|| ctx.ref_picture(l, vi.ref_idx[l].max(0) as usize)).flatten()
    });
    // A missing picture counts as mid grey, which the general way deals with.
    let missing = (0..2).any(|l| vi.used[l] && refs[l].is_none());
    for (c, dst) in planes.iter_mut().enumerate() {
        if dst.width() == 0 {
            continue;
        }
        let bd = if c == 0 { sps.bit_depth_luma } else { sps.bit_depth_chroma };
        let (sw, sh) = if c == 0 { (1, 1) } else { (sub_w, sub_h) };
        let (w, h) = (width / sw, height / sh);
        let (x, y) = (xp / sw, yp / sh);
        // Chroma vectors are in units of an eighth sample of their component
        // (8.5.3.2.10), luma ones in quarters.
        let (scale_x, scale_y, bits) = if c == 0 {
            (1, 1, 2)
        } else {
            (2 / sw as i32, 2 / sh as i32, 3)
        };
        let position = |mv: [i16; 2]| {
            let (mx, my) = (mv[0] as i32 * scale_x, mv[1] as i32 * scale_y);
            let mask = (1 << bits) - 1;
            mc::Position {
                x: x as isize + (mx >> bits) as isize,
                y: y as isize + (my >> bits) as isize,
                fx: (mx & mask) as usize,
                fy: (my & mask) as usize,
            }
        };
        let stride = dst.width();
        let at = dst.at(x, y);
        let out = &mut dst.data_mut()[at..];
        let from = |l: usize, target, scratch: &mut mc::Scratch, out: &mut [T]| match refs[l] {
            Some(frame) => {
                let at = position(vi.mv[l]);
                mc::predict(frame.plane(c), bd, at, (w, h), c != 0, scratch, target, out, stride)
            }
            None => Ok(()),
        };
        // Weights that change nothing, as components have them for which no
        // others are coded.
        let log2_denom = weights.map_or(0, |table| {
            let luma = table.luma_log2_weight_denom;
            if c == 0 {
                luma
            } else {
                (luma as i32 + table.delta_chroma_log2_weight_denom).clamp(0, 7) as u32
            }
        });
        let plain = weights.map_or(true, |table| {
            (0..2).all(|l| !vi.used[l] || weight_of(table, l, vi.ref_idx[l], c) == (1 << log2_denom, 0))
        });
        if plain && !missing {
            match vi.used {
                [true, true] => {
                    if let [Some(a), Some(b)] = refs {
                        let at = [position(vi.mv[0]), position(vi.mv[1])];
                        if mc::average_whole([a.plane(c), b.plane(c)], at, (w, h), out, stride)? {
                            continue;
                        }
                    }
                    from(0, mc::Target::Keep(0), scratch, out)?;
                    from(1, mc::Target::Average, scratch, out)?;
                }
                [first, _] => from(!first as usize, mc::Target::Put, scratch, out)?,
            }
            continue;
        }
        for l in 0..2 {
            from(l, mc::Target::Keep(l), scratch, out)?;
            if vi.used[l] && refs[l].is_none() {
                scratch.lists[l].fill(1 << 13);
            }
        }
        let how = match weights {
            None => mc::Combine::Default,
            Some(table) => mc::Combine::Explicit {
                weights: [0, 1].map(|l| {
                    if vi.used[l] { weight_of(table, l, vi.ref_idx[l], c) } else { (1, 0) }
                }),
                log2_denom,
            },
        };
        mc::combine(scratch, vi.used, how, bd, w, h, out, stride);
    }
    Ok(())
}

/// Weight and offset of one reference index of one colour component. The
/// offsets are already scaled to the bit depth (7.4.7.3).
fn weight_of(pw: &PredWeight, list: usize, ref_idx: i8, c: usize) -> (i32, i32) {
    let idx = ref_idx.max(0) as usize;
    if c == 0 {
        *pw.luma[list].get(idx).unwrap_or(&(1, 0))
    } else {
        pw.chroma[list]
            .get(idx)
            .map(|v| v[c - 1])
            .unwrap_or((1, 0))
    }
}
