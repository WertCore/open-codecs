//! Inter prediction: reference picture lists (H.265 8.3.4), merge and AMVP
//! candidate derivation (8.5.3.1), motion compensated interpolation
//! (8.5.3.3.2, 8.5.3.3.3) and weighted sample prediction (8.5.3.3.4).
//!
//! The arithmetic follows the reference implementation the rest of this crate
//! is verified against, so that predictions are bit identical.

use crate::param::{Pps, Sps};
use crate::picture::{PicInfo, Picture, Plane, PRED_INTRA, PRED_PCM};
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
    /// Index into the picture store, or None when the entry is missing.
    pub index: [Vec<Option<usize>>; 2],
    /// Store index of the collocated picture for temporal motion vectors.
    pub collocated: Option<usize>,
    /// Picture order counts of the whole reference picture set, which decides
    /// which pictures stay in the decoded picture buffer (H.265 C.5.2).
    pub rps: Vec<i32>,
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
    pub store: &'a [Picture],
    pub info: &'a PicInfo,
    pub lists: &'a RefLists,
    pub width: usize,
    pub height: usize,
    pub poc: i32,
    pub slice_type: SliceType,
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

    fn ref_picture(&self, list: usize, idx: usize) -> Option<&'a Picture> {
        let i = (*self.lists.index[list].get(idx)?)?;
        self.store.get(i)
    }

    fn collocated_picture(&self) -> Option<&'a Picture> {
        self.store.get(self.lists.collocated?)
    }

    fn ctb_bits(&self) -> u32 {
        self.log2_ctb - self.log2_min_tb
    }

    /// Address of a 4x4/transform block in z-scan order (8.5.3.2.3).
    fn zscan_addr(&self, x: usize, y: usize) -> u64 {
        let bits = self.ctb_bits();
        let per_ctb = 1usize << bits;
        let mask = per_ctb - 1;
        let bx = (x >> self.log2_min_tb) & mask;
        let by = (y >> self.log2_min_tb) & mask;
        let mut z = 0usize;
        for i in 0..bits {
            z |= ((bx >> i) & 1) << (2 * i);
            z |= ((by >> i) & 1) << (2 * i + 1);
        }
        let ctb = (y >> self.log2_ctb) * self.ctb_per_row + (x >> self.log2_ctb);
        (ctb << (2 * bits)) as u64 + z as u64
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
        let slice = self.info.slice_id[self.info.index(xp, yp)];
        if self.info.slice_id[self.info.index(xn, yn)] != slice {
            return false;
        }
        // Tiles are independent for motion prediction too (H.265 8.5.3.2.2):
        // a neighbour in another tile is unavailable.
        if self.info.tile_id[self.info.index(xn, yn)] != self.info.tile_id[self.info.index(xp, yp)] {
            return false;
        }
        let same_cb = xc <= xn && xn < xc + ncs && yc <= yn && yn < yc + ncs;
        let avail = if same_cb {
            !(npbw * 2 == ncs && npbh * 2 == ncs && part_idx == 1 && yn >= yc + npbh && xn < xc + npbw)
        } else {
            self.zscan_addr(xn, yn) <= self.zscan_addr(xp, yp)
        };
        avail && !matches!(self.info.pred_at(xn, yn), PRED_INTRA | PRED_PCM)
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
    let part = ctx.info.part_at(xc, yc);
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
    col: &Picture,
    xcol: usize,
    ycol: usize,
    ref_idx: usize,
    list: usize,
) -> Option<[i16; 2]> {
    if xcol >= col.width || ycol >= col.height {
        return None;
    }
    if matches!(col.info.pred_at(xcol, ycol), PRED_INTRA | PRED_PCM) {
        return None;
    }
    let mvi = col.info.motion_at(xcol, ycol);
    let (mv, ref_col, list_col) = if !mvi.used[0] {
        (mvi.mv[1], mvi.ref_idx[1], 1)
    } else if !mvi.used[1] {
        (mvi.mv[0], mvi.ref_idx[0], 0)
    } else {
        // Both lists are used: prefer the list pointing in the other temporal
        // direction, else the list the collocated picture was taken from.
        let mut all_before = true;
        for l in [1usize, 0] {
            let n = if l == 0 { ctx.num_ref_l0 } else { ctx.num_ref_l1 };
            for r in 0..n {
                if ctx.ref_poc(l, r) > ctx.poc {
                    all_before = false;
                }
            }
        }
        if all_before {
            (mvi.mv[list], mvi.ref_idx[list], list)
        } else {
            // The collocated block takes its motion from the list that the
            // current picture does not take the collocated picture from
            // (8.5.3.2.8).
            let n = if ctx.collocated_from_l0 { 1 } else { 0 };
            (mvi.mv[n], mvi.ref_idx[n], n)
        }
    };
    let ref_col = ref_col.max(0) as usize;
    let col_lt = *col.lt_ref[list_col].get(ref_col).unwrap_or(&false);
    if ctx.ref_long_term(list, ref_idx) != col_lt {
        return None;
    }
    let col_poc = *col.ref_poc[list_col].get(ref_col).unwrap_or(&i32::MIN);
    let col_dist = col.poc - col_poc;
    let cur_dist = ctx.poc - ctx.ref_poc(list, ref_idx);
    if col_lt || col_dist == cur_dist {
        Some(mv)
    } else {
        Some(scale_mv(mv, col_dist, cur_dist))
    }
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
) -> Option<[i16; 2]> {
    if !ctx.temporal_mvp {
        return None;
    }
    let col = ctx.collocated_picture()?;
    let (xbr, ybr) = (xp + npbw, yp + npbh);
    if (yp >> ctx.log2_ctb) == (ybr >> ctx.log2_ctb) && xbr < ctx.width && ybr < ctx.height {
        if let Some(mv) = collocated_mv(ctx, col, xbr & !15, ybr & !15, ref_idx, list) {
            return Some(mv);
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
pub fn merge_list(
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
    let single_mcl = ctx.log2_parallel_merge > 2 && ncs == 8;
    let (mxp, myp, mw, mh) = if single_mcl { (xc, yc, ncs, ncs) } else { (xp, yp, npbw, npbh) };
    let mut list = merge_candidates(ctx, xc, yc, ncs, mxp, myp, mw, mh, part_idx, max_cand);
    if list.len() < max_cand {
        let mut col = Motion::default();
        if let Some(mv) = temporal_mv(ctx, mxp, myp, mw, mh, 0, 0) {
            col.mv[0] = mv;
            col.ref_idx[0] = 0;
            col.used[0] = true;
        }
        if ctx.slice_type == SliceType::B {
            if let Some(mv) = temporal_mv(ctx, mxp, myp, mw, mh, 0, 1) {
                col.mv[1] = mv;
                col.ref_idx[1] = 0;
                col.used[1] = true;
            }
        }
        if col.used[0] || col.used[1] {
            list.push(col);
        }
    }
    if ctx.slice_type == SliceType::B {
        combined_bipred(ctx, &mut list, max_cand);
    }
    zero_mv(ctx, &mut list, max_cand);
    for m in list.iter_mut() {
        if m.used[0] && m.used[1] && npbw + npbh == 12 {
            m.ref_idx[1] = 0;
            m.used[1] = false;
        }
    }
    list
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
) -> [[i16; 2]; 2] {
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
                let dist_a = ctx.poc - ctx.ref_poc(cand_list[0], cand_ref[0]);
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
                    let dist_b = ctx.poc - ctx.ref_poc(cand_list[1], cand_ref[1]);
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
        temporal_mv(ctx, xp, yp, npbw, npbh, ref_idx, list)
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
    out
}

const QPEL_EXTRA_BEFORE: [usize; 8] = [0, 3, 3, 2, 0, 0, 0, 0];
const QPEL_EXTRA_AFTER: [usize; 8] = [0, 3, 4, 4, 0, 0, 0, 0];
/// 8-tap luma interpolation filters, one row per quarter sample fraction.
const QPEL_TAPS: [[i32; 8]; 8] = [
    [0; 8],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [1, -5, 17, 58, -10, 4, -1, 0],
    [0; 8],
    [0; 8],
    [0; 8],
    [0; 8],
];
/// 4-tap chroma interpolation filters, one row per eighth sample fraction.
const EPEL_TAPS: [[i32; 8]; 8] = [
    [0; 8],
    [-2, 58, 10, -2, 0, 0, 0, 0],
    [-4, 54, 16, -2, 0, 0, 0, 0],
    [-6, 46, 28, -4, 0, 0, 0, 0],
    [-4, 36, 36, -4, 0, 0, 0, 0],
    [-4, 28, 46, -6, 0, 0, 0, 0],
    [-2, 16, 54, -4, 0, 0, 0, 0],
    [-2, 10, 58, -2, 0, 0, 0, 0],
];

/// Motion compensated prediction samples of one plane, before the final
/// rounding of 8.5.3.3.4 (the samples carry `Max(2, 14 - BitDepth)` fraction
/// bits).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mc_copy8_avx2(src: &[u16], shift: i32, dst: &mut [i32]) {
    use std::arch::x86_64::*;
    let v = _mm256_cvtepu16_epi32(_mm_loadu_si128(src.as_ptr() as *const __m128i));
    let r = _mm256_sllv_epi32(v, _mm256_set1_epi32(shift));
    _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, r);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mc_h8_avx2(src: &[u16], taps: &[i32], shift1: i32, dst: &mut [i32]) {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    for t in 0..taps.len() {
        if taps[t] != 0 {
            let v =
                _mm256_cvtepu16_epi32(_mm_loadu_si128(src.as_ptr().add(t) as *const __m128i));
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v, _mm256_set1_epi32(taps[t])));
        }
    }
    let r = _mm256_srav_epi32(acc, _mm256_set1_epi32(shift1));
    _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, r);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mc_v8_avx2(
    tmp: &[i32],
    w: usize,
    x: usize,
    y: usize,
    vt: &[i32; 8],
    nh: usize,
    vshift: i32,
    dst: &mut [i32],
) {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    for k in 0..nh {
        if vt[k] != 0 {
            let v = _mm256_loadu_si256(tmp.as_ptr().add((y + k) * w + x) as *const __m256i);
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v, _mm256_set1_epi32(vt[k])));
        }
    }
    let r = _mm256_srav_epi32(acc, _mm256_set1_epi32(vshift));
    _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, r);
}

#[allow(unused_variables)]
fn mc_plane(
    plane: &Plane,
    bd: u32,
    xp: usize,
    yp: usize,
    w: usize,
    h: usize,
    mv: [i16; 2],
    chroma: bool,
    sub_w: usize,
    sub_h: usize,
    out: &mut [i32],
    tmp: &mut [i32],
) {
    let shift3 = (14 - bd).max(2);
    let shift1 = (bd - 8).min(4);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
    let (xf, yf, xi, yi) = if chroma {
        // H.265 8.5.3.3.2: the chroma vector is rescaled to eighth samples of
        // its own component, so the fraction stays finer than the luma one.
        let mvx = mv[0] as i32 * 2 / sub_w as i32;
        let mvy = mv[1] as i32 * 2 / sub_h as i32;
        (
            (mvx & 7) as usize,
            (mvy & 7) as usize,
            (xp / sub_w) as isize + (mvx >> 3) as isize,
            (yp / sub_h) as isize + (mvy >> 3) as isize,
        )
    } else {
        (
            (mv[0] as i32 & 3) as usize,
            (mv[1] as i32 & 3) as usize,
            xp as isize + (mv[0] as i32 >> 2) as isize,
            yp as isize + (mv[1] as i32 >> 2) as isize,
        )
    };
    let (taps, nh) = if chroma {
        (&EPEL_TAPS[..], 4usize)
    } else {
        (&QPEL_TAPS[..], 8usize)
    };
    let before: [usize; 8] = if chroma { [0, 1, 1, 1, 1, 1, 1, 1] } else { QPEL_EXTRA_BEFORE };
    let after: [usize; 8] = if chroma { [0, 2, 2, 2, 2, 2, 2, 2] } else { QPEL_EXTRA_AFTER };
    if xf == 0 && yf == 0 {
        let x_lo = if xi < 0 { (-xi) as usize } else { 0 };
        let x_hi = ((plane.width as isize - xi).max(0) as usize).min(w);
        for y in 0..h {
            let sy = (yi + y as isize).clamp(0, plane.height as isize - 1) as usize;
            let mut x = 0usize;
            while x < w {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 && x >= x_lo && x + 8 <= x_hi {
                    let src = &plane.data[sy * plane.width + (xi + x as isize) as usize..];
                    // SAFETY: in-bounds chunk checked above.
                    unsafe { mc_copy8_avx2(src, shift3 as i32, &mut out[y * w + x..]) }
                    x += 8;
                    continue;
                }
                out[y * w + x] =
                    (plane.get_clamped(xi + x as isize, yi + y as isize) as i32) << shift3;
                x += 1;
            }
        }
        return;
    }
    let (eb, _ea) = (before[xf], after[xf]);
    let (tb, ta) = (before[yf], after[yf]);
    let hh = tb + h + ta;
    let ht = &taps[xf];
    for r in 0..hh {
        let sy = (yi + r as isize - tb as isize).clamp(0, plane.height as isize - 1);
        let mut x = 0usize;
        while x < w {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && x + 8 <= w {
                let sx = xi + x as isize - eb as isize;
                let ok = if xf == 0 {
                    xi + x as isize >= 0 && xi + x as isize + 7 < plane.width as isize
                } else {
                    sx >= 0 && sx + 7 + (nh as isize - 1) < plane.width as isize
                };
                if ok {
                    if xf == 0 {
                        let src =
                            &plane.data[sy as usize * plane.width + (xi + x as isize) as usize..];
                        // SAFETY: in-bounds chunk checked above.
                        unsafe { mc_copy8_avx2(src, 0, &mut tmp[r * w + x..]) }
                    } else {
                        let src = &plane.data[sy as usize * plane.width + sx as usize..];
                        // SAFETY: in-bounds chunk checked above.
                        unsafe { mc_h8_avx2(src, &ht[..nh], shift1 as i32, &mut tmp[r * w + x..]) }
                    }
                    x += 8;
                    continue;
                }
            }
            let v = if xf == 0 {
                plane.get_clamped(xi + x as isize, sy) as i32
            } else {
                let sx = xi + x as isize - eb as isize;
                // Fast path: the whole tap window is inside the plane, so
                // the per-tap clamping and bounds checks are not needed.
                let row = sy as usize * plane.width;
                let inside = sx >= 0 && sx + (nh as isize - 1) < plane.width as isize;
                if inside {
                    let base = row + sx as usize;
                    let mut acc = 0i32;
                    // SAFETY: the window was checked against the plane width
                    // and sy is clamped to the plane height above.
                    unsafe {
                        let data = plane.data.as_ptr().add(base);
                        for k in 0..nh {
                            acc += ht[k] * *data.add(k) as i32;
                        }
                    }
                    acc >> shift1
                } else {
                    let mut acc = 0i32;
                    for k in 0..nh {
                        acc += ht[k] * plane.get_clamped(sx + k as isize, sy) as i32;
                    }
                    acc >> shift1
                }
            };
            tmp[r * w + x] = v;
            x += 1;
        }
    }
    let vshift = if xf == 0 { shift1 } else { 6 };
    let vt = &taps[yf];
    for y in 0..h {
        if yf == 0 {
            out[y * w..(y + 1) * w].copy_from_slice(&tmp[y * w..(y + 1) * w]);
            continue;
        }
        let mut x = 0usize;
        while x < w {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && x + 8 <= w {
                // SAFETY: tmp rows y..y+nh are in bounds by construction
                // of hh (tb/ta from the same tap table).
                unsafe {
                    mc_v8_avx2(&tmp, w, x, y, vt, nh, vshift as i32, &mut out[y * w + x..])
                }
                x += 8;
                continue;
            }
            let mut acc = 0i32;
            for k in 0..nh {
                // Zero taps are skipped so that the temp buffer only has
                // to carry the rows the filter really reads.
                if vt[k] == 0 {
                    continue;
                }
                acc += vt[k] * tmp[(y + k) * w + x];
            }
            out[y * w + x] = acc >> vshift;
            x += 1;
        }
    }
}

/// Prediction samples of one picture unit, one buffer per colour component.
///
/// The buffers are reused across prediction units: a 64x64 luma block is the
/// largest, so the fixed arrays always fit and a prediction unit costs no
/// allocation.
pub struct Pred {
    pub w: [usize; 3],
    pub h: [usize; 3],
    pub data: [Vec<u16>; 3],
}

/// Scratch buffers reused by [predict] across prediction units.
///
/// The buffers are boxed so the struct itself is a couple of pointers: the
/// decoder moves it out and back around each prediction unit and a 36 KB
/// move per call would cost more than the prediction.
pub struct Scratch {
    src: Box<[[i32; 4096]; 2]>,
    tmp: Box<[i32; 64 * 71]>,
}

impl Scratch {
    pub fn new() -> Scratch {
        Scratch {
            src: Box::new([[0; 4096]; 2]),
            tmp: Box::new([0; 64 * 71]),
        }
    }
}

impl Default for Scratch {
    fn default() -> Scratch {
        Scratch::new()
    }
}

impl Default for Pred {
    fn default() -> Pred {
        Pred {
            w: [0; 3],
            h: [0; 3],
            data: [Vec::new(), Vec::new(), Vec::new()],
        }
    }
}

/// Generates the prediction samples of one prediction unit (8.5.3.3).
#[allow(clippy::too_many_arguments)]
pub fn predict(
    ctx: &Ctx,
    slice_type: SliceType,
    pw: &PredWeight,
    sps: &Sps,
    pps: &Pps,
    xp: usize,
    yp: usize,
    npbw: usize,
    npbh: usize,
    vi: &Motion,
    pred: &mut Pred,
    scratch: &mut Scratch,
) {
    let weighted = match slice_type {
        SliceType::P => pps.weighted_pred,
        SliceType::B => pps.weighted_bipred,
        SliceType::I => false,
    };
    let (sub_w, sub_h) = crate::picture::Picture::subsampling(sps.chroma_format_idc);
    pred.w = [npbw, npbw / sub_w, npbw / sub_w];
    pred.h = [npbh, npbh / sub_h, npbh / sub_h];
    for c in 0..3 {
        let n = pred.w[c] * pred.h[c];
        if pred.data[c].len() < n {
            pred.data[c].resize(n, 0);
        }
    }
    if crate::trace::enabled("OC_MCTRACE") {
        for l in 0..2 {
            if vi.used[l] {
                let idx = vi.ref_idx[l].max(0) as usize;
                let poc = ctx.ref_picture(l, idx).map(|p| p.poc).unwrap_or(-1);
                eprintln!(
                    "do MC: L{} {};{} RefPOC{} ri {} nref {} ({},{}) {}x{}",
                    l, vi.mv[l][0], vi.mv[l][1], poc, idx, ctx.lists.poc[l].len(), xp, yp, npbw, npbh
                );
            }
        }
    }
    for c in 0..3 {
        let bd = if c == 0 { sps.bit_depth_luma } else { sps.bit_depth_chroma };
        let (w, h) = (pred.w[c], pred.h[c]);
        let n = w * h;
        for l in 0..2 {
            if !vi.used[l] {
                continue;
            }
            let idx = vi.ref_idx[l].max(0) as usize;
            match ctx.ref_picture(l, idx) {
                Some(pic) => {
                    let plane = if c == 0 { &pic.y } else if c == 1 { &pic.u } else { &pic.v };
                    let (src, tmp) = (&mut scratch.src[l][..n], &mut scratch.tmp[..]);
                    mc_plane(plane, bd, xp, yp, w, h, vi.mv[l], c != 0, sub_w, sub_h, src, tmp);
                    if c == 0 && xp == 0 && yp == 0 && crate::trace::enabled("OC_MCPRED") {
                        let src = &scratch.src[l][..n];
                        for yy in 0..h {
                            eprintln!(
                                "MCSRC l{} {:?} mv {:?} row {} src {:?} ref {:?}",
                                l,
                                (xp, yp, w, h),
                                vi.mv[l],
                                yy,
                                &src[yy * w..yy * w + w],
                                (0..w).map(|i| plane.get(xp + i, yp + yy)).collect::<Vec<_>>()
                            );
                        }
                    }
                }
                None => {
                    let fill = (1i32 << (bd - 1)) << (14 - bd).max(2);
                    scratch.src[l][..n].fill(fill);
                }
            }
        }
        let shift1 = (14 - bd).max(2);
        let max = (1i32 << bd) - 1;
        let denom = if c == 0 {
            pw.luma_log2_weight_denom
        } else {
            (pw.luma_log2_weight_denom as i32 + pw.delta_chroma_log2_weight_denom).clamp(0, 7) as u32
        };
        let log2wd = denom + shift1;
        // Derived offsets from 7.4.7.3 are already scaled by
        // 1 << (bd - 8) in the parser, so both paths below consume
        // them directly (no per-path offset shift).
        let src0 = &scratch.src[0][..n];
        let src1 = &scratch.src[1][..n];
        let data = &mut pred.data[c][..n];
        for i in 0..n {
            let v = if vi.used[0] && vi.used[1] {
                let (a, b) = (src0[i], src1[i]);
                if !weighted {
                    let shift2 = (15 - bd).max(3);
                    let off = 1i32 << (shift2 - 1);
                    clip3(0, max, (a + b + off) >> shift2)
                } else {
                    let (w0, o0) = weight_of(pw, 0, vi.ref_idx[0], c);
                    let (w1, o1) = weight_of(pw, 1, vi.ref_idx[1], c);
                    apply_weights_bi(a, b, (w0, o0), (w1, o1), log2wd, max)
                }
            } else {
                let l = if vi.used[0] { 0 } else { 1 };
                let a = if l == 0 { src0[i] } else { src1[i] };
                if !weighted {
                    let off = 1i32 << (shift1 - 1);
                    clip3(0, max, (a + off) >> shift1)
                } else {
                    let (wt, o) = weight_of(pw, l, vi.ref_idx[l], c);
                    apply_weights_single(a, (wt, o), log2wd, max)
                }
            };
            data[i] = v as u16;
        }
    }
}

/// Single-list weighted combination (8.5.3.7.2): the derived offset
/// (already scaled by 1 << (bd-8) in the 7.4.7.3 derivation) is added
/// after the weighted rounding shift.
fn apply_weights_single(a: i32, wt_o: (i32, i32), log2wd: u32, max: i32) -> i32 {
    let off = 1i32 << (log2wd - 1);
    clip3(0, max, ((a * wt_o.0 + off) >> log2wd) + wt_o.1)
}

/// Bi-predictive weighted combination: both lists' derived
/// (already scaled) offsets enter through the `(o0 + o1 + 1) <<
/// log2wd` term, so 10-bit offsets are not under-applied.
fn apply_weights_bi(a: i32, b: i32, w0: (i32, i32), w1: (i32, i32), log2wd: u32, max: i32) -> i32 {
    let rnd = (w0.1 + w1.1 + 1) << log2wd;
    clip3(0, max, (a * w0.0 + b * w1.0 + rnd) >> (log2wd + 1))
}

/// Weight and offset of one reference index of one colour component.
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


#[cfg(test)]
mod tests {
    use super::*;

    /// Independent scalar reference for mc_plane (spec formulas spelled
    /// out with per-sample clamping, no chunking).
    fn mc_ref(
        plane: &Plane,
        bd: u32,
        xp: usize,
        yp: usize,
        w: usize,
        h: usize,
        mv: [i16; 2],
        chroma: bool,
        sub_w: usize,
        sub_h: usize,
    ) -> Vec<i32> {
        let shift3 = (14 - bd).max(2);
        let shift1 = (bd - 8).min(4);
        let (xf, yf, xi, yi) = if chroma {
            let mvx = mv[0] as i32 * 2 / sub_w as i32;
            let mvy = mv[1] as i32 * 2 / sub_h as i32;
            (
                (mvx & 7) as usize,
                (mvy & 7) as usize,
                (xp / sub_w) as isize + (mvx >> 3) as isize,
                (yp / sub_h) as isize + (mvy >> 3) as isize,
            )
        } else {
            (
                (mv[0] as i32 & 3) as usize,
                (mv[1] as i32 & 3) as usize,
                xp as isize + (mv[0] as i32 >> 2) as isize,
                yp as isize + (mv[1] as i32 >> 2) as isize,
            )
        };
        let (taps, nh) = if chroma {
            (&EPEL_TAPS[..], 4usize)
        } else {
            (&QPEL_TAPS[..], 8usize)
        };
        let before: [usize; 8] = if chroma { [0, 1, 1, 1, 1, 1, 1, 1] } else { QPEL_EXTRA_BEFORE };
        let after: [usize; 8] = if chroma { [0, 2, 2, 2, 2, 2, 2, 2] } else { QPEL_EXTRA_AFTER };
        let mut out = vec![0i32; w * h];
        if xf == 0 && yf == 0 {
            for y in 0..h {
                for x in 0..w {
                    out[y * w + x] =
                        (plane.get_clamped(xi + x as isize, yi + y as isize) as i32) << shift3;
                }
            }
            return out;
        }
        let (eb, _ea) = (before[xf], after[xf]);
        let (tb, ta) = (before[yf], after[yf]);
        let hh = tb + h + ta;
        let mut tmp = vec![0i32; w * hh];
        let ht = &taps[xf];
        for r in 0..hh {
            let sy = yi + r as isize - tb as isize;
            for x in 0..w {
                tmp[r * w + x] = if xf == 0 {
                    plane.get_clamped(xi + x as isize, sy) as i32
                } else {
                    let sx = xi + x as isize - eb as isize;
                    let mut acc = 0i32;
                    for k in 0..nh {
                        acc += ht[k] * plane.get_clamped(sx + k as isize, sy) as i32;
                    }
                    acc >> shift1
                };
            }
        }
        let vshift = if xf == 0 { shift1 } else { 6 };
        let vt = &taps[yf];
        for y in 0..h {
            for x in 0..w {
                out[y * w + x] = if yf == 0 {
                    tmp[y * w + x]
                } else {
                    let mut acc = 0i32;
                    for k in 0..nh {
                        if vt[k] != 0 {
                            acc += vt[k] * tmp[(y + k) * w + x];
                        }
                    }
                    acc >> vshift
                };
            }
        }
        out
    }

    #[test]
    fn weighted_at_ten_bit_uses_scaled_offsets() {
        // bd=10: mc samples are at <<4 precision (shift1 = 4), denom
        // 5 gives log2wd = 9.  Derived offsets are scaled x4 (e.g.
        // -128 in 8-bit units is -512 here); both single and bi
        // paths must consume them at that scale.  Expected values
        // are the spec formulas spelled out.
        let (log2wd, max) = (9u32, 1023i32);
        let a = 400 << 4;
        let single = apply_weights_single(a, (64, -512), log2wd, max);
        let expect_single = (((a * 64 + (1 << 8)) >> 9) - 512).clamp(0, max);
        assert_eq!(single, expect_single);
        assert_eq!(single, 288);
        let bi = apply_weights_bi(a, a, (64, -512), (64, -512), log2wd, max);
        let expect_bi = ((a * 64 + a * 64 + ((-512 - 512 + 1) << 9)) >> 10).clamp(0, max);
        assert_eq!(bi, expect_bi);
        assert_eq!(bi, 288);
        // Default weights at bd=10 reproduce the unweighted
        // single/bi rounding at <<4 precision.
        for &s in &[0i32, 1, 400, 1023, -50, 2000] {
            let a = s << 4;
            assert_eq!(
                apply_weights_single(a, (32, 0), log2wd, max),
                ((a + 8) >> 4).clamp(0, max),
                "single default s={s}"
            );
            for &t in &[0i32, 333, 1023] {
                let b = t << 4;
                assert_eq!(
                    apply_weights_bi(a, b, (32, 0), (32, 0), log2wd, max),
                    ((a + b + 16) >> 5).clamp(0, max),
                    "bi default s={s} t={t}"
                );
            }
        }
    }

    #[test]
    fn mc_plane_matches_scalar_reference() {
        let mut seed = 0x9e37_79b9u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) & 0xff
        };
        let mut plane = Plane::new(48, 40);
        for v in plane.data.iter_mut() {
            *v = (rnd() as u16) << 2;
        }
        let maxv = 255u16 << 2;
        for v in plane.data.iter_mut() {
            *v = (*v).min(maxv);
        }
        for &bd in &[8u32, 10] {
            for &chroma in &[false, true] {
                let (sw, sh) = if chroma { (2, 2) } else { (1, 1) };
                for &mv in &[
                    [0i16, 0],
                    [1, 0],
                    [0, 1],
                    [1, 1],
                    [2, 3],
                    [3, 2],
                    [-5, 7],
                    [13, -11],
                    [16, 16],
                    [-20, -20],
                    [4, 0],
                    [0, 4],
                ] {
                    for &(xp, yp) in &[(8usize, 8usize), (0, 0), (20, 18)] {
                        let mut got = [0i32; 20 * 16];
                        let mut tmp = [0i32; 64 * 71];
                        mc_plane(
                            &plane, bd, xp, yp, 20, 16, mv, chroma, sw, sh, &mut got, &mut tmp,
                        );
                        let want = mc_ref(&plane, bd, xp, yp, 20, 16, mv, chroma, sw, sh);
                        assert_eq!(
                            got.as_slice(),
                            want.as_slice(),
                            "bd={bd} chroma={chroma} mv={mv:?} at ({xp},{yp})"
                        );
                    }
                }
            }
        }
    }
}
