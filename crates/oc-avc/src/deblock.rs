//! Deblocking filter process (H.264 8.7, 8.7.1, 8.7.2).
//!
//! Implemented from the normative specification:
//! - 8.7: per-macroblock processing order (increasing MB address), luma
//!   vertical edges then luma horizontal edges, then chroma Cb/Cr.
//! - 8.7.2.1: content-dependent boundary strength bS (0..4).
//! - 8.7.2.2: threshold derivation with indexA/indexB from the slice
//!   filter offsets and the edge-averaged QP.
//! - 8.7.2.3: normal filter (bS < 4) with p1/q1 modification.
//! - 8.7.2.4: strong filter (bS == 4) for luma, and the chroma style
//!   variant for 4:2:0 chroma.

use std::sync::Arc;

use crate::decoder::{CurrentPicture, SliceDeblock};
use crate::mbinfo::{CellMotion, MbInfo};
use crate::param::Pps;
use crate::picture::Plane;
use crate::residual::chroma_qp;

// Generated mechanically from ITU-T H.264 (V16) Tables 8-16 and 8-17.
// Validated entry-for-entry against FFmpeg h264_loopfilter.c tables.
const ALPHA: [i32; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20,
    22, 25, 28, 32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182, 203, 226,
    255, 255,
];
const BETA: [i32; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8,
    8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18,
];
/// tC0 indexed by [indexA][bS]; entry 0 (bS = 0) is unused.
const TC0: [[i32; 4]; 52] = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 0, 1],
    [0, 0, 0, 1],
    [0, 0, 0, 1],
    [0, 0, 1, 1],
    [0, 0, 1, 1],
    [0, 1, 1, 1],
    [0, 1, 1, 1],
    [0, 1, 1, 1],
    [0, 1, 1, 1],
    [0, 1, 1, 2],
    [0, 1, 1, 2],
    [0, 1, 1, 2],
    [0, 1, 1, 2],
    [0, 1, 2, 3],
    [0, 1, 2, 3],
    [0, 2, 2, 3],
    [0, 2, 2, 4],
    [0, 2, 3, 4],
    [0, 2, 3, 4],
    [0, 3, 3, 5],
    [0, 3, 4, 6],
    [0, 3, 4, 6],
    [0, 4, 5, 7],
    [0, 4, 5, 8],
    [0, 4, 6, 9],
    [0, 5, 7, 10],
    [0, 6, 8, 11],
    [0, 6, 8, 13],
    [0, 7, 10, 14],
    [0, 8, 11, 16],
    [0, 9, 12, 18],
    [0, 10, 13, 20],
    [0, 11, 15, 23],
    [0, 13, 17, 25],
];

#[inline]
fn clip1(v: i32) -> u16 {
    v.clamp(0, 255) as u16
}

#[inline]
fn clip3(lo: i32, hi: i32, v: i32) -> i32 {
    v.clamp(lo, hi)
}

#[inline]
fn mv_diff(a: [i32; 2], b: [i32; 2]) -> bool {
    (a[0] - b[0]).abs() >= 4 || (a[1] - b[1]).abs() >= 4
}

/// Collect the (reference-picture identity, motion vector) pairs of one
/// 4x4 cell, ignoring list index (8.7.2.1). Lists are always appended in
/// the order L0 then L1.
#[inline]
fn collect_motion(m: &CellMotion, l0_ids: &[usize], l1_ids: &[usize]) -> ([(usize, [i32; 2]); 2], usize) {
    let mut out = [(usize::MAX, [0i32, 0]); 2];
    let mut n = 0usize;
    if m.used0 {
        let id = if m.ref0 >= 0 {
            *l0_ids.get(m.ref0 as usize).unwrap_or(&usize::MAX)
        } else {
            usize::MAX
        };
        out[n] = (id, m.mv0);
        n += 1;
    }
    if m.used1 {
        let id = if m.ref1 >= 0 {
            *l1_ids.get(m.ref1 as usize).unwrap_or(&usize::MAX)
        } else {
            usize::MAX
        };
        out[n] = (id, m.mv1);
        n += 1;
    }
    (out, n)
}

/// Motion/reference part of the boundary strength derivation (8.7.2.1).
/// Returns 1 when the prediction parameters differ enough to require
/// filtering, otherwise 0.
fn motion_bs(p: &CellMotion, q: &CellMotion, l0_ids: &[usize], l1_ids: &[usize]) -> i32 {
    // Common case: both cells use list 0 only (single reference in typical
    // P streams).  Compare reference picture identity and motion vectors
    // directly without building the temporary lists.
    if p.used0 && !p.used1 && q.used0 && !q.used1 {
        let p_id = if p.ref0 >= 0 {
            *l0_ids.get(p.ref0 as usize).unwrap_or(&usize::MAX)
        } else {
            usize::MAX
        };
        let q_id = if q.ref0 >= 0 {
            *l0_ids.get(q.ref0 as usize).unwrap_or(&usize::MAX)
        } else {
            usize::MAX
        };
        return if p_id != q_id || mv_diff(p.mv0, q.mv0) { 1 } else { 0 };
    }
    let (pe, pn) = collect_motion(p, l0_ids, l1_ids);
    let (qe, qn) = collect_motion(q, l0_ids, l1_ids);
    if pn != qn {
        return 1;
    }
    match pn {
        0 => 0,
        1 => {
            if pe[0].0 != qe[0].0 {
                1
            } else if mv_diff(pe[0].1, qe[0].1) {
                1
            } else {
                0
            }
        }
        2 => {
            if pe[0].0 != pe[1].0 {
                // p uses two different reference pictures.
                if qe[0].0 == qe[1].0 {
                    return 1;
                }
                let mut matched = [false; 2];
                for i in 0..2 {
                    let mut found = false;
                    for j in 0..2 {
                        if !matched[j] && pe[i].0 == qe[j].0 {
                            matched[j] = true;
                            found = true;
                            if mv_diff(pe[i].1, qe[j].1) {
                                return 1;
                            }
                            break;
                        }
                    }
                    if !found {
                        // Different reference picture sets.
                        return 1;
                    }
                }
                0
            } else {
                // p uses two motion vectors for the same reference picture.
                if qe[0].0 != qe[1].0 || qe[0].0 != pe[0].0 {
                    return 1;
                }
                let cond1 = mv_diff(pe[0].1, qe[0].1) || mv_diff(pe[1].1, qe[1].1);
                let cond2 = mv_diff(pe[0].1, qe[1].1) || mv_diff(pe[1].1, qe[0].1);
                if cond1 && cond2 {
                    1
                } else {
                    0
                }
            }
        }
        _ => 0,
    }
}

/// Boundary strength between the 4x4 cells `p_cell` (of macroblock `p_idx`)
/// and `q_cell` (of macroblock `q_idx`) for one edge (8.7.2.1).
#[inline]
fn bs_cells(
    mb_infos: &[MbInfo],
    l0_ids: &[usize],
    l1_ids: &[usize],
    p_idx: usize,
    p_cell: usize,
    q_idx: usize,
    q_cell: usize,
    is_mb_edge: bool,
) -> i32 {
    let pi = &mb_infos[p_idx];
    let qi = &mb_infos[q_idx];
    if pi.intra || qi.intra {
        return if is_mb_edge { 4 } else { 3 };
    }
    if pi.coeff_luma[p_cell] || qi.coeff_luma[q_cell] {
        return 2;
    }
    motion_bs(&pi.motion[p_cell], &qi.motion[q_cell], l0_ids, l1_ids)
}

/// Filter one luma block edge (8.7.1 with chromaEdgeFlag = 0).
/// q0 at the first sample location is at absolute luma (qx, qy); the edge
/// extends 16 samples along the picture in the direction perpendicular to
/// `across` (rows for a vertical edge, columns for a horizontal edge).
/// `bss` holds the per-4x4-block boundary strengths along the edge.
#[allow(clippy::too_many_arguments)]
fn filter_luma_edge(
    plane: &mut Plane,
    mb_infos: &[MbInfo],
    qx: usize,
    qy: usize,
    vertical: bool,
    p_mb: usize,
    q_mb: usize,
    filter_offset_a: i32,
    filter_offset_b: i32,
    bss: &[i32; 4],
) {
    if bss[0] == 0 && bss[1] == 0 && bss[2] == 0 && bss[3] == 0 {
        return;
    }
    let stride = plane.width;

    // 8.7.2.2: qPp and qPq are the luma QP values of the MBs containing
    // p0 and q0. They are constant along the 16-sample edge.
    let q_pav = (mb_infos[p_mb].qp + mb_infos[q_mb].qp + 1) >> 1;
    let index_a = (q_pav + filter_offset_a).clamp(0, 51) as usize;
    let index_b = (q_pav + filter_offset_b).clamp(0, 51) as usize;
    let alpha = ALPHA[index_a];
    let beta = BETA[index_b];
    if alpha == 0 || beta == 0 {
        return;
    }

    let data = plane.data_mut();
    let apply = |data: &mut [u16],
                     qi: usize,
                     across: usize,
                     bs: i32| {
        let tc0 = if bs < 4 { TC0[index_a][bs as usize] } else { 0 };
        let p0 = data[qi - across] as i32;
        let p1 = data[qi - 2 * across] as i32;
        let p2 = data[qi - 3 * across] as i32;
        let q0 = data[qi] as i32;
        let q1 = data[qi + across] as i32;
        let q2 = data[qi + 2 * across] as i32;
        // 8-460: filterSamplesFlag.
        if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
            return;
        }
        if bs < 4 {
            // 8.7.2.3 normal filter.
            let ap = (p2 - p0).abs();
            let aq = (q2 - q0).abs();
            let tc = tc0 + (ap < beta) as i32 + (aq < beta) as i32;
            let delta = clip3(-tc, tc, (((q0 - p0) << 2) + (p1 - q1) + 4) >> 3);
            if ap < beta {
                let d = clip3(-tc0, tc0, (p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1);
                data[qi - 2 * across] = clip1(p1 + d);
            }
            if aq < beta {
                let d = clip3(-tc0, tc0, (q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1);
                data[qi + across] = clip1(q1 + d);
            }
            data[qi - across] = clip1(p0 + delta);
            data[qi] = clip1(q0 - delta);
        } else {
            // 8.7.2.4 strong filter (bS == 4, luma).
            let p3 = data[qi - 4 * across] as i32;
            let q3 = data[qi + 3 * across] as i32;
            let cond = (p0 - q0).abs() < ((alpha >> 2) + 2);
            if cond && (p2 - p0).abs() < beta {
                data[qi - across] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u16;
                data[qi - 2 * across] = ((p2 + p1 + p0 + q0 + 2) >> 2) as u16;
                data[qi - 3 * across] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u16;
            } else {
                data[qi - across] = ((2 * p1 + p0 + q1 + 2) >> 2) as u16;
            }
            if cond && (q2 - q0).abs() < beta {
                data[qi] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u16;
                data[qi + across] = ((p0 + q0 + q1 + q2 + 2) >> 2) as u16;
                data[qi + 2 * across] = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u16;
            } else {
                data[qi] = ((2 * q1 + q0 + p1 + 2) >> 2) as u16;
            }
        }
    };

    if vertical {
        // Edge runs down a column: process each row (adjacent samples are
        // at -3..+3 around the edge inside the same row).
        let mut base = qy * stride + qx;
        for row in 0..16usize {
            if bss[row >> 2] != 0 {
                apply(data, base, 1, bss[row >> 2]);
            }
            base += stride;
        }
    } else {
        // Edge runs across columns: adjacent samples are on rows -3..+3.
        let base = qy * stride + qx;
        for col in 0..16usize {
            if bss[col >> 2] != 0 {
                apply(data, base + col, stride, bss[col >> 2]);
            }
        }
    }
}

/// Filter one 4:2:0 chroma block edge (8.7.1 with chromaEdgeFlag = 1).
/// `comp_plane` is 1 for Cb (picture.u) and 2 for Cr (picture.v), matching
/// `Pps::chroma_qp_index_offset_for`.
#[allow(clippy::too_many_arguments)]
fn filter_chroma_edge(
    plane: &mut Plane,
    mb_infos: &[MbInfo],
    pps: &Pps,
    comp_plane: usize,
    bss: &[i32; 8],
    cx: usize,
    cy: usize,
    vertical: bool,
    p_mb: usize,
    q_mb: usize,
    filter_offset_a: i32,
    filter_offset_b: i32,
) {
    let stride = plane.width;
    let across = if vertical { 1usize } else { stride };
    let along = if vertical { stride } else { 1usize };
    let q0_start = cy * stride + cx;

    let qp_off = pps.chroma_qp_index_offset_for(comp_plane);
    let qpc_p = chroma_qp(mb_infos[p_mb].qp, qp_off);
    let qpc_q = chroma_qp(mb_infos[q_mb].qp, qp_off);
    let q_pav = (qpc_p + qpc_q + 1) >> 1;
    let index_a = (q_pav + filter_offset_a).clamp(0, 51) as usize;
    let index_b = (q_pav + filter_offset_b).clamp(0, 51) as usize;
    let alpha = ALPHA[index_a];
    let beta = BETA[index_b];
    if alpha == 0 || beta == 0 {
        return;
    }

    let data = plane.data_mut();
    for k in 0..8 {
        let bs = bss[k];
        if bs == 0 {
            continue;
        }
        let qi = q0_start + k * along;
        let p0 = data[qi - across] as i32;
        let p1 = data[qi - 2 * across] as i32;
        let q0 = data[qi] as i32;
        let q1 = data[qi + across] as i32;
        if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
            continue;
        }
        if bs < 4 {
            // 8.7.2.3 chroma style: tC = tC0 + 1, p1/q1 unchanged.
            let tc = TC0[index_a][bs as usize] + 1;
            let delta = clip3(-tc, tc, (((q0 - p0) << 2) + (p1 - q1) + 4) >> 3);
            data[qi - across] = clip1(p0 + delta);
            data[qi] = clip1(q0 - delta);
        } else {
            // 8.7.2.4 chroma style (8-480, 8-487).
            data[qi - across] = ((2 * p1 + p0 + q1 + 2) >> 2) as u16;
            data[qi] = ((2 * q1 + q0 + p1 + 2) >> 2) as u16;
        }
    }
}

pub fn deblock_picture(cur: &mut CurrentPicture) {
    if cur.sps.chroma_format_idc != 1 {
        return;
    }
    let width_mbs = cur.width_mbs;
    let height_mbs = cur.height_mbs;
    let l0_ids: Vec<usize> = cur.ref_lists[0].iter().map(|p| Arc::as_ptr(p) as usize).collect();
    let l1_ids: Vec<usize> = cur.ref_lists[1].iter().map(|p| Arc::as_ptr(p) as usize).collect();
    let default_sd = SliceDeblock {
        disable_deblocking_filter_idc: cur.first_slice.disable_deblocking_filter_idc,
        alpha_off: cur.first_slice.slice_alpha_c0_offset_div2 << 1,
        beta_off: cur.first_slice.slice_beta_offset_div2 << 1,
    };
    let (picture, mb_infos, pps, slice_deblock) = (
        &mut cur.picture,
        &cur.mb_infos,
        &cur.pps,
        &cur.slice_deblock,
    );

    for mb_y in 0..height_mbs {
        for mb_x in 0..width_mbs {
            let mb_idx = mb_y * width_mbs + mb_x;
            let info = &mb_infos[mb_idx];
            if !info.decoded {
                continue;
            }
            let sd = slice_deblock
                .get(info.slice_id as usize)
                .copied()
                .unwrap_or(default_sd);
            let idc = sd.disable_deblocking_filter_idc;
            if idc == 1 {
                continue;
            }
            // 8.7 step 2c/2d: with idc == 2, macroblocks in different slices
            // are not available.
            let left_ok = mb_x > 0 && !(idc == 2 && mb_infos[mb_idx - 1].slice_id != info.slice_id);
            let top_ok =
                mb_y > 0 && !(idc == 2 && mb_infos[mb_idx - width_mbs].slice_id != info.slice_id);
            let fo_a = sd.alpha_off;
            let fo_b = sd.beta_off;
            let mb_px = mb_x * 16;
            let mb_py = mb_y * 16;
            let transform_8x8 = info.transform_8x8;
            let intra = info.intra;
            let left_intra = left_ok && mb_infos[mb_idx - 1].intra;
            let top_intra = top_ok && mb_infos[mb_idx - width_mbs].intra;

            // Boundary strengths: vbs[edge][cell row] for luma vertical
            // edges x = 0, 4, 8, 12; hbs[edge][cell col] for luma
            // horizontal edges y = 0, 4, 8, 12.  Chroma boundary strength
            // is the luma bS at the matching 4:2:0 sample location.
            let mut vbs = [[0i32; 4]; 4];
            let mut hbs = [[0i32; 4]; 4];
            for row in 0..4usize {
                if left_ok {
                    vbs[0][row] = if intra || left_intra {
                        4
                    } else {
                        bs_cells(
                            mb_infos,
                            &l0_ids,
                            &l1_ids,
                            mb_idx - 1,
                            row * 4 + 3,
                            mb_idx,
                            row * 4,
                            true,
                        )
                    };
                }
                for e in 1..4usize {
                    if e % 2 == 1 && transform_8x8 {
                        continue;
                    }
                    vbs[e][row] = if intra {
                        3
                    } else {
                        bs_cells(
                            mb_infos,
                            &l0_ids,
                            &l1_ids,
                            mb_idx,
                            row * 4 + e - 1,
                            mb_idx,
                            row * 4 + e,
                            false,
                        )
                    };
                }
            }
            for col in 0..4usize {
                if top_ok {
                    hbs[0][col] = if intra || top_intra {
                        4
                    } else {
                        bs_cells(
                            mb_infos,
                            &l0_ids,
                            &l1_ids,
                            mb_idx - width_mbs,
                            12 + col,
                            mb_idx,
                            col,
                            true,
                        )
                    };
                }
                for e in 1..4usize {
                    if e % 2 == 1 && transform_8x8 {
                        continue;
                    }
                    hbs[e][col] = if intra {
                        3
                    } else {
                        bs_cells(
                            mb_infos,
                            &l0_ids,
                            &l1_ids,
                            mb_idx,
                            (e - 1) * 4 + col,
                            mb_idx,
                            e * 4 + col,
                            false,
                        )
                    };
                }
            }

            // --- Luma vertical edges (8.7 step 3a/3b) ---
            if left_ok {
                filter_luma_edge(
                    &mut picture.y,
                    mb_infos,
                    mb_px,
                    mb_py,
                    true,
                    mb_idx - 1,
                    mb_idx,
                    fo_a,
                    fo_b,
                    &vbs[0],
                );
            }
            if !transform_8x8 {
                filter_luma_edge(
                    &mut picture.y,
                    mb_infos,
                    mb_px + 4,
                    mb_py,
                    true,
                    mb_idx,
                    mb_idx,
                    fo_a,
                    fo_b,
                    &vbs[1],
                );
            }
            filter_luma_edge(
                &mut picture.y,
                mb_infos,
                mb_px + 8,
                mb_py,
                true,
                mb_idx,
                mb_idx,
                fo_a,
                fo_b,
                &vbs[2],
            );
            if !transform_8x8 {
                filter_luma_edge(
                    &mut picture.y,
                    mb_infos,
                    mb_px + 12,
                    mb_py,
                    true,
                    mb_idx,
                    mb_idx,
                    fo_a,
                    fo_b,
                    &vbs[3],
                );
            }

            // --- Luma horizontal edges (8.7 step 3c/3d) ---
            if top_ok {
                filter_luma_edge(
                    &mut picture.y,
                    mb_infos,
                    mb_px,
                    mb_py,
                    false,
                    mb_idx - width_mbs,
                    mb_idx,
                    fo_a,
                    fo_b,
                    &hbs[0],
                );
            }
            if !transform_8x8 {
                filter_luma_edge(
                    &mut picture.y,
                    mb_infos,
                    mb_px,
                    mb_py + 4,
                    false,
                    mb_idx,
                    mb_idx,
                    fo_a,
                    fo_b,
                    &hbs[1],
                );
            }
            filter_luma_edge(
                &mut picture.y,
                mb_infos,
                mb_px,
                mb_py + 8,
                false,
                mb_idx,
                mb_idx,
                fo_a,
                fo_b,
                &hbs[2],
            );
            if !transform_8x8 {
                filter_luma_edge(
                    &mut picture.y,
                    mb_infos,
                    mb_px,
                    mb_py + 12,
                    false,
                    mb_idx,
                    mb_idx,
                    fo_a,
                    fo_b,
                    &hbs[3],
                );
            }

            // --- Chroma edges (8.7 step 3e), 4:2:0 ---
            let cb_x = mb_x * 8;
            let cb_y = mb_y * 8;
            // Left vertical chroma edge.
            if left_ok {
                let bss = [
                    vbs[0][0], vbs[0][0], vbs[0][1], vbs[0][1], vbs[0][2], vbs[0][2],
                    vbs[0][3], vbs[0][3],
                ];
                filter_chroma_edge(
                    &mut picture.u, mb_infos, pps, 1, &bss, cb_x, cb_y, true, mb_idx - 1, mb_idx,
                    fo_a, fo_b,
                );
                filter_chroma_edge(
                    &mut picture.v, mb_infos, pps, 2, &bss, cb_x, cb_y, true, mb_idx - 1, mb_idx,
                    fo_a, fo_b,
                );
            }
            // Internal vertical chroma edge (x = 4 in chroma samples).
            {
                let bss = [
                    vbs[2][0], vbs[2][0], vbs[2][1], vbs[2][1], vbs[2][2], vbs[2][2],
                    vbs[2][3], vbs[2][3],
                ];
                filter_chroma_edge(
                    &mut picture.u, mb_infos, pps, 1, &bss, cb_x + 4, cb_y, true, mb_idx, mb_idx,
                    fo_a, fo_b,
                );
                filter_chroma_edge(
                    &mut picture.v, mb_infos, pps, 2, &bss, cb_x + 4, cb_y, true, mb_idx, mb_idx,
                    fo_a, fo_b,
                );
            }
            // Top horizontal chroma edge.
            if top_ok {
                let bss = [
                    hbs[0][0], hbs[0][0], hbs[0][1], hbs[0][1], hbs[0][2], hbs[0][2],
                    hbs[0][3], hbs[0][3],
                ];
                filter_chroma_edge(
                    &mut picture.u, mb_infos, pps, 1, &bss, cb_x, cb_y, false, mb_idx - width_mbs,
                    mb_idx, fo_a, fo_b,
                );
                filter_chroma_edge(
                    &mut picture.v, mb_infos, pps, 2, &bss, cb_x, cb_y, false, mb_idx - width_mbs,
                    mb_idx, fo_a, fo_b,
                );
            }
            // Internal horizontal chroma edge (y = 4 in chroma samples).
            {
                let bss = [
                    hbs[2][0], hbs[2][0], hbs[2][1], hbs[2][1], hbs[2][2], hbs[2][2],
                    hbs[2][3], hbs[2][3],
                ];
                filter_chroma_edge(
                    &mut picture.u, mb_infos, pps, 1, &bss, cb_x, cb_y + 4, false, mb_idx, mb_idx,
                    fo_a, fo_b,
                );
                filter_chroma_edge(
                    &mut picture.v, mb_infos, pps, 2, &bss, cb_x, cb_y + 4, false, mb_idx, mb_idx,
                    fo_a, fo_b,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mbinfo::{CellMotion, MbKind};

    #[test]
    fn tables_are_complete_and_monotonic() {
        assert_eq!(ALPHA.len(), 52);
        assert_eq!(BETA.len(), 52);
        assert_eq!(TC0.len(), 52);
        for i in 1..52 {
            assert!(ALPHA[i] >= ALPHA[i - 1]);
            assert!(BETA[i] >= BETA[i - 1]);
            for bs in 1..4 {
                assert!(TC0[i][bs] >= TC0[i - 1][bs]);
            }
        }
        // Spot checks from Tables 8-16 / 8-17.
        assert_eq!(ALPHA[16], 4);
        assert_eq!(ALPHA[51], 255);
        assert_eq!(BETA[16], 2);
        assert_eq!(BETA[51], 18);
        assert_eq!(TC0[16][1], 0);
        assert_eq!(TC0[23][1], 1);
        assert_eq!(TC0[51][1], 13);
        assert_eq!(TC0[51][2], 17);
        assert_eq!(TC0[51][3], 25);
    }

    fn inter_mb(mv: [i32; 2], ref0: i8) -> MbInfo {
        let mut mb = MbInfo::default();
        mb.kind = MbKind::Inter;
        mb.intra = false;
        mb.decoded = true;
        mb.qp = 26;
        mb.slice_id = 0;
        for c in mb.motion.iter_mut() {
            *c = CellMotion {
                mv0: mv,
                mv1: [0, 0],
                ref0,
                ref1: -1,
                used0: true,
                used1: false,
            };
        }
        mb
    }

    #[test]
    fn motion_bs_needs_one_pixel_or_ref_change() {
        let base = inter_mb([0, 0], 0).motion[0];
        let l0 = [100usize, 200usize];
        let l1: [usize; 0] = [];
        let mut small = base;
        small.mv0 = [3, 0];
        assert_eq!(motion_bs(&base, &small, &l0, &l1), 0);
        let mut big = base;
        big.mv0 = [4, 0];
        assert_eq!(motion_bs(&base, &big, &l0, &l1), 1);
        let mut refchg = base;
        refchg.ref0 = 1;
        assert_eq!(motion_bs(&base, &refchg, &l0, &l1), 1);
        // Different picture at the same index in another list still counts
        // by picture identity, not list index.
        let l1b = [200usize];
        let mut two = base;
        two.used1 = true;
        two.ref1 = 0;
        two.mv1 = [0, 0];
        let mut two_b = two;
        two_b.ref1 = 0;
        assert_eq!(motion_bs(&two, &two_b, &l0, &l1b), 0);
        // Different number of motion vectors -> bS 1.
        assert_eq!(motion_bs(&base, &two, &l0, &l1b), 1);
        // Same reference picture (even via the other list) with the same MV
        // does not count as a difference.
        let l1_same = [100usize];
        let mut list_moved = base;
        list_moved.used0 = false;
        list_moved.used1 = true;
        list_moved.ref1 = 0;
        list_moved.mv1 = [0, 0];
        assert_eq!(motion_bs(&base, &list_moved, &l0, &l1_same), 0);
        // Different number of motion vectors (0 vs 1) -> bS 1.
        let mut onesided = base;
        onesided.used0 = false;
        onesided.mv0 = [100, 0];
        assert_eq!(motion_bs(&base, &onesided, &l0, &l1), 1);
    }

    #[test]
    fn luma_edge_normal_and_strong_filters() {
        // 32x16 plane, two macroblocks side by side, both inter.
        let mut plane = Plane::new(32, 16);
        for y in 0..16 {
            for x in 0..32 {
                plane.set(x, y, if x < 16 { 100 } else { 150 });
            }
        }
        let mb = inter_mb([0, 0], 0);
        let infos = vec![mb.clone(), mb];
        let l0 = [1usize];
        let l1: [usize; 0] = [];

        // Edge between the two MBs: both inter, no residual, no MV diff ->
        // bS = 0, picture unchanged.
        let bss = [bs_cells(&infos, &l0, &l1, 0, 3, 1, 0, true); 4];
        filter_luma_edge(&mut plane, &infos, 16, 0, true, 0, 1, 0, 0, &bss);
        for y in 0..16 {
            assert_eq!(plane.get(15, y), 100);
            assert_eq!(plane.get(16, y), 150);
        }

        // Make both MBs intra: MB edge bS = 4 (strong filter).
        let mut intra = MbInfo::default();
        intra.intra = true;
        intra.decoded = true;
        intra.qp = 26;
        intra.kind = MbKind::Intra;
        let infos_intra = vec![intra.clone(), intra.clone()];
        let bss = [bs_cells(&infos_intra, &l0, &l1, 0, 3, 1, 0, true); 4];
        filter_luma_edge(&mut plane, &infos_intra, 16, 0, true, 0, 1, 0, 0, &bss);
        // Flat step p=100, q=150, qp 26: alpha=9? beta=3? -> |p0-q0|=50
        // fails filterSamplesFlag (alpha at index 26 = 15 < 50), so no
        // change at qp 26. Verify using a high QP where alpha is large.
        let mut hi = intra.clone();
        hi.qp = 51;
        let infos_hi = vec![hi.clone(), hi];
        let bss = [bs_cells(&infos_hi, &l0, &l1, 0, 3, 1, 0, true); 4];
        filter_luma_edge(&mut plane, &infos_hi, 16, 0, true, 0, 1, 0, 0, &bss);
        // With alpha=255, beta=18, strong filter at the step edge:
        // p0' = (p2+2p1+2p0+2q0+q1+4)>>3 = (100+200+200+300+150+4)>>3 = 119
        // q0' = (p1+2p0+2q0+2q1+q2+4)>>3 = (100+200+300+300+150+4)>>3 = 131
        assert_eq!(plane.get(15, 0), 119);
        assert_eq!(plane.get(16, 0), 131);
        assert_eq!(plane.get(14, 0), 113);
        assert_eq!(plane.get(13, 0), 106);
        assert_eq!(plane.get(17, 0), 138);
        assert_eq!(plane.get(18, 0), 144);
    }

    #[test]
    fn constant_picture_is_unchanged() {
        let mut plane = Plane::new(32, 16);
        for y in 0..16 {
            for x in 0..32 {
                plane.set(x, y, 128);
            }
        }
        let mut intra = MbInfo::default();
        intra.intra = true;
        intra.decoded = true;
        intra.qp = 51;
        let infos = vec![intra.clone(), intra];
        let bss = [bs_cells(&infos, &[], &[], 0, 3, 1, 0, true); 4];
        filter_luma_edge(&mut plane, &infos, 16, 0, true, 0, 1, 0, 0, &bss);
        for y in 0..16 {
            for x in 0..32 {
                assert_eq!(plane.get(x, y), 128);
            }
        }
    }
}
