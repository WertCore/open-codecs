//! CABAC macroblock-layer syntax decoding (H.264 7.3.5 / 9.3): context
//! derivation, mb_type / sub_mb_type, intra prediction modes, motion
//! syntax, coded block pattern, mb_qp_delta, residual blocks and slice
//! dispatch. The arithmetic engine and residual block parser live in
//! `cabac.rs`; CAVLC and shared reconstruction helpers live in `mb.rs`.

use crate::cabac::{
    residual_block_cabac, CabacDecoder, CAT_AC_LUMA16, CAT_CHROMA_AC, CAT_CHROMA_DC,
    CAT_DC_LUMA, CAT_LUMA4X4, CAT_LUMA8X8,
};
use crate::decoder::{CurrentPicture, Decoder, SliceHeader};
use crate::error::{Error, Result};
use crate::mb::{
    coalesce_partitions, direct_16x16_partitions, direct_8x8_partitions, fill_motion_from_partitions,
    intra4x4_neighbour, intra8x8_neighbour, mb_xy, mvp_list, neighbour_loc, reconstruct_inter,
    reconstruct_intra, resolve_direct, store_cell_list, store_cells, sub_partitions, CellMap,
    Partition,
};
use crate::mbinfo::*;
use crate::predict::{blk4_idx, blk4_xy};
use crate::residual::{chroma_qp, RASTER_4X4, ZIGZAG_4X4, ZIGZAG_8X8};

/// Table 7-14 two-partition prediction pairs for B mb_type 4..21:
/// (L0,L0),(L1,L1),(L0,L1),(L1,L0),(L0,Bi),(L1,Bi),(Bi,L0),(Bi,L1),(Bi,Bi).
const B_TWO_MODES: [((bool, bool), (bool, bool)); 9] = [
    ((true, false), (true, false)),
    ((false, true), (false, true)),
    ((true, false), (false, true)),
    ((false, true), (true, false)),
    ((true, false), (true, true)),
    ((false, true), (true, true)),
    ((true, true), (true, false)),
    ((true, true), (false, true)),
    ((true, true), (true, true)),
];

/// Table 7-18 B sub_mb_type properties: (use_l0, use_l1, num_sub_parts, w, h).
/// Index 0 is B_Direct_8x8 and is handled separately.
const B_SUB_INFO: [((bool, bool), usize, usize, usize); 13] = [
    ((false, false), 0, 0, 0),
    ((true, false), 1, 8, 8),
    ((false, true), 1, 8, 8),
    ((true, true), 1, 8, 8),
    ((true, false), 2, 8, 4),
    ((true, false), 2, 4, 8),
    ((false, true), 2, 8, 4),
    ((false, true), 2, 4, 8),
    ((true, true), 2, 8, 4),
    ((true, true), 2, 4, 8),
    ((true, false), 4, 4, 4),
    ((false, true), 4, 4, 4),
    ((true, true), 4, 4, 4),
];

fn is_intra_nxn(info: &MbInfo) -> bool {
    info.intra && (info.part_mode == PART_INTRA_NXN || info.part_mode == PART_INTRA8X8)
}

/// SubMbPredMode for a B sub_mb_type (7.4.5.2): (uses_l0, uses_l1).
/// B_Direct_8x8 has no fixed list prediction mode.
fn b_sub_pred_mode(st: u8) -> (bool, bool) {
    match st {
        1 | 4 | 5 | 10 => (true, false),
        2 | 6 | 7 | 11 => (false, true),
        3 | 8 | 9 | 12 => (true, true),
        _ => (false, false),
    }
}

/// MbPartPredMode for a P/B macroblock partition (7.4.5).
fn mb_part_pred_mode(info: &MbInfo, mb_part: usize) -> (bool, bool) {
    if info.slice_type == 0 {
        // P_L0_16x16, P_16x8, P_8x16 all use Pred_L0.
        return (true, false);
    }
    match info.mb_type_raw {
        1 => (true, false),
        2 => (false, true),
        3 => (true, true),
        4..=21 => {
            let pair = B_TWO_MODES[((info.mb_type_raw - 4) / 2) as usize];
            if mb_part == 0 {
                pair.0
            } else {
                pair.1
            }
        }
        _ => (false, false),
    }
}

/// predModeEqualFlagN for clause 9.3.3.1.1.6/7.
fn pred_mode_equal(info: &MbInfo, list: usize, mb_part: usize) -> bool {
    if info.skip || info.intra {
        return false;
    }
    if info.slice_type == 1 && info.mb_type_raw == 0 {
        // B_Direct_16x16 or B_Skip.
        return false;
    }
    let is_sub = (info.slice_type == 0 && info.mb_type_raw == 3)
        || (info.slice_type == 1 && info.mb_type_raw == 22);
    let (l0, l1) = if is_sub {
        if info.slice_type == 0 {
            (true, false)
        } else if (info.sub_mb_type[mb_part] as usize) < B_SUB_INFO.len() {
            b_sub_pred_mode(info.sub_mb_type[mb_part])
        } else {
            (false, false)
        }
    } else {
        mb_part_pred_mode(info, mb_part)
    };
    if list == 0 {
        l0
    } else {
        l1
    }
}

/// Macroblock partition/sub-partition containing sample (xw, yw) relative
/// to a macroblock of the given type, per Table 7-11/7-14/7-17/7-18
/// geometry. Returns (mbPartIdx, subMbPartIdx).
fn part_at_local(
    slice_type: u32,
    raw: u8,
    sub_mb: &[u8; 4],
    xw: usize,
    yw: usize,
) -> (usize, usize) {
    let is_sub = (slice_type == 0 && raw == 3) || (slice_type == 1 && raw == 22);
    if is_sub {
        let s = (yw / 8) * 2 + xw / 8;
        let lx = xw % 8;
        let ly = yw % 8;
        let st = sub_mb[s];
        if slice_type == 0 {
            match st {
                0 => (s, 0),
                1 => (s, if ly < 4 { 0 } else { 1 }),
                2 => (s, if lx < 4 { 0 } else { 1 }),
                _ => (s, (ly / 4) * 2 + lx / 4),
            }
        } else {
            match st {
                0 => (s, (ly / 4) * 2 + lx / 4),
                1..=3 => (s, 0),
                4 | 6 | 8 => (s, if ly < 4 { 0 } else { 1 }),
                5 | 7 | 9 => (s, if lx < 4 { 0 } else { 1 }),
                _ => (s, (ly / 4) * 2 + lx / 4),
            }
        }
    } else if slice_type == 0 {
        match raw {
            1 => (if yw < 8 { 0 } else { 1 }, 0),
            2 => (if xw < 8 { 0 } else { 1 }, 0),
            _ => (0, 0),
        }
    } else {
        match raw {
            4..=21 => {
                if raw % 2 == 0 {
                    (if yw < 8 { 0 } else { 1 }, 0)
                } else {
                    (if xw < 8 { 0 } else { 1 }, 0)
                }
            }
            _ => (0, 0),
        }
    }
}

/// Upper-left luma sample (relative to current MB) of partition
/// (mbPartIdx, subMbPartIdx) for the given macroblock type.
fn part_origin_local(
    slice_type: u32,
    raw: u8,
    sub_mb: &[u8; 4],
    mb_part: usize,
    sub_part: usize,
) -> (usize, usize) {
    let is_sub = (slice_type == 0 && raw == 3) || (slice_type == 1 && raw == 22);
    if is_sub {
        let s = mb_part;
        let base_x = (s % 2) * 8;
        let base_y = (s / 2) * 8;
        let st = sub_mb[s];
        let (dx, dy) = if slice_type == 0 {
            match st {
                0 => (0, 0),
                1 => (0, 4 * sub_part),
                2 => (4 * sub_part, 0),
                _ => (4 * (sub_part % 2), 4 * (sub_part / 2)),
            }
        } else {
            match st {
                0 => (4 * (sub_part % 2), 4 * (sub_part / 2)),
                1..=3 => (0, 0),
                4 | 6 | 8 => (0, 4 * sub_part),
                5 | 7 | 9 => (4 * sub_part, 0),
                _ => (4 * (sub_part % 2), 4 * (sub_part / 2)),
            }
        };
        (base_x + dx, base_y + dy)
    } else if slice_type == 0 {
        match raw {
            1 if mb_part == 1 => (0, 8),
            2 if mb_part == 1 => (8, 0),
            _ => (0, 0),
        }
    } else {
        match raw {
            4..=21 => {
                if mb_part == 1 {
                    if raw % 2 == 0 {
                        (0, 8)
                    } else {
                        (8, 0)
                    }
                } else {
                    (0, 0)
                }
            }
            _ => (0, 0),
        }
    }
}

/// Macroblock-level neighbour (only other macroblocks; same-MB samples
/// return None).
fn nb_mb<'a>(
    cur: &'a CurrentPicture,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    x_n: isize,
    y_n: isize,
) -> Option<&'a MbInfo> {
    let (nmx, nmy, _, _) = neighbour_loc(cur, mb_x, mb_y, x_n, y_n)?;
    if nmx == mb_x && nmy == mb_y {
        return None;
    }
    let info = &cur.mb_infos[nmy * cur.width_mbs + nmx];
    if info.decoded && info.slice_id == slice_id {
        Some(info)
    } else {
        None
    }
}

/// Sample-level neighbour lookup. Same-MB samples return the partial
/// current macroblock metadata.
fn nb_lookup<'a>(
    cur: &'a CurrentPicture,
    cur_info: &'a MbInfo,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    x_n: isize,
    y_n: isize,
) -> Option<(bool, &'a MbInfo, usize, usize)> {
    let (nmx, nmy, x_w, y_w) = neighbour_loc(cur, mb_x, mb_y, x_n, y_n)?;
    if nmx == mb_x && nmy == mb_y {
        return Some((true, cur_info, x_w, y_w));
    }
    let info = &cur.mb_infos[nmy * cur.width_mbs + nmx];
    if info.decoded && info.slice_id == slice_id {
        Some((false, info, x_w, y_w))
    } else {
        None
    }
}

/// Neighbouring partition containing sample (x_n, y_n) relative to current
/// MB, using clause 6.4.11.7 geometry. Returns (same_mb, info, mb_part, sub_part).
fn nb_partition<'a>(
    cur: &'a CurrentPicture,
    cur_info: &'a MbInfo,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    x_n: isize,
    y_n: isize,
) -> Option<(bool, &'a MbInfo, usize, usize)> {
    let (nmx, nmy, xw, yw) = neighbour_loc(cur, mb_x, mb_y, x_n, y_n)?;
    if nmx == mb_x && nmy == mb_y {
        let (mp, sp) = part_at_local(
            cur_info.slice_type as u32,
            cur_info.mb_type_raw,
            &cur_info.sub_mb_type,
            xw,
            yw,
        );
        return Some((true, cur_info, mp, sp));
    }
    let info = &cur.mb_infos[nmy * cur.width_mbs + nmx];
    if !info.decoded || info.slice_id != slice_id {
        return None;
    }
    let (mp, sp) = part_at_local(
        info.slice_type as u32,
        info.mb_type_raw,
        &info.sub_mb_type,
        xw,
        yw,
    );
    Some((false, info, mp, sp))
}

fn i_mb_type_inc(cur: &CurrentPicture, mb_x: usize, mb_y: usize, slice_id: u32) -> u16 {
    let cond = |nb: Option<&MbInfo>| -> u16 {
        match nb {
            Some(n) if !is_intra_nxn(n) => 1,
            _ => 0,
        }
    };
    cond(nb_mb(cur, mb_x, mb_y, slice_id, -1, 0))
        + cond(nb_mb(cur, mb_x, mb_y, slice_id, 0, -1))
}

fn b_mb_type_inc(cur: &CurrentPicture, mb_x: usize, mb_y: usize, slice_id: u32) -> u16 {
    let cond = |nb: Option<&MbInfo>| -> u16 {
        match nb {
            Some(n) if !(n.slice_type == 1 && n.mb_type_raw == 0) => 1,
            _ => 0,
        }
    };
    cond(nb_mb(cur, mb_x, mb_y, slice_id, -1, 0))
        + cond(nb_mb(cur, mb_x, mb_y, slice_id, 0, -1))
}

fn skip_ctx_inc(cur: &CurrentPicture, mb_x: usize, mb_y: usize, slice_id: u32) -> u16 {
    let cond = |nb: Option<&MbInfo>| -> u16 {
        match nb {
            Some(n) if !n.skip => 1,
            _ => 0,
        }
    };
    cond(nb_mb(cur, mb_x, mb_y, slice_id, -1, 0))
        + cond(nb_mb(cur, mb_x, mb_y, slice_id, 0, -1))
}

fn chroma_mode_inc(cur: &CurrentPicture, mb_x: usize, mb_y: usize, slice_id: u32) -> u16 {
    let cond = |nb: Option<&MbInfo>| -> u16 {
        match nb {
            Some(n) if n.intra && n.chroma_intra_mode != 0 => 1,
            _ => 0,
        }
    };
    cond(nb_mb(cur, mb_x, mb_y, slice_id, -1, 0))
        + cond(nb_mb(cur, mb_x, mb_y, slice_id, 0, -1))
}

fn tf8x8_inc(cur: &CurrentPicture, mb_x: usize, mb_y: usize, slice_id: u32) -> u16 {
    let cond = |nb: Option<&MbInfo>| -> u16 {
        match nb {
            Some(n) if n.transform_8x8 => 1,
            _ => 0,
        }
    };
    cond(nb_mb(cur, mb_x, mb_y, slice_id, -1, 0))
        + cond(nb_mb(cur, mb_x, mb_y, slice_id, 0, -1))
}

fn mb_qp_delta_inc(cur: &CurrentPicture, sh: &SliceHeader, slice_id: u32, mb_idx: usize) -> u16 {
    if mb_idx == sh.first_mb_in_slice as usize || mb_idx == 0 {
        return 0;
    }
    let prev = &cur.mb_infos[mb_idx - 1];
    if !prev.decoded || prev.slice_id != slice_id {
        return 0;
    }
    if prev.skip {
        return 0;
    }
    let prev_intra16 = prev.intra && prev.part_mode == PART_INTRA16;
    if !prev_intra16 && prev.cbp_luma_pattern == 0 && prev.cbp_chroma == 0 {
        return 0;
    }
    if prev.mb_qp_delta == 0 {
        return 0;
    }
    1
}

fn ref_idx_inc(
    cur: &CurrentPicture,
    cur_info: &MbInfo,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    list: usize,
    mb_part: usize,
) -> u16 {
    let (ox, oy) = part_origin_local(
        cur_info.slice_type as u32,
        cur_info.mb_type_raw,
        &cur_info.sub_mb_type,
        mb_part,
        0,
    );
    let mut cond = [0u16; 2];
    for (k, (xn, yn)) in [
        (ox as isize - 1, oy as isize),
        (ox as isize, oy as isize - 1),
    ]
    .into_iter()
    .enumerate()
    {
        if let Some((_same, nb, mp, _sp)) =
            nb_partition(cur, cur_info, mb_x, mb_y, slice_id, xn, yn)
        {
            if nb.skip || nb.intra {
                continue;
            }
            if !pred_mode_equal(nb, list, mp) {
                continue;
            }
            let rv = nb.ref_idx[list][mp];
            if rv > 0 {
                cond[k] = 1;
            }
        }
    }
    cond[0] + 2 * cond[1]
}

fn mvd_inc(
    cur: &CurrentPicture,
    cur_info: &MbInfo,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    list: usize,
    mb_part: usize,
    sub_part: usize,
    comp: usize,
) -> u16 {
    let (ox, oy) = part_origin_local(
        cur_info.slice_type as u32,
        cur_info.mb_type_raw,
        &cur_info.sub_mb_type,
        mb_part,
        sub_part,
    );
    let mut abs_mvd = [0i32; 2];
    for (k, (xn, yn)) in [
        (ox as isize - 1, oy as isize),
        (ox as isize, oy as isize - 1),
    ]
    .into_iter()
    .enumerate()
    {
        if let Some((_same, nb, mp, sp)) =
            nb_partition(cur, cur_info, mb_x, mb_y, slice_id, xn, yn)
        {
            if nb.skip || nb.intra {
                continue;
            }
            if !pred_mode_equal(nb, list, mp) {
                continue;
            }
            abs_mvd[k] = nb.mvd[list][mp][sp][comp].abs();
        }
    }
    if abs_mvd[0] > 32 || abs_mvd[1] > 32 {
        2
    } else if abs_mvd[0] + abs_mvd[1] > 32 {
        2
    } else if abs_mvd[0] + abs_mvd[1] > 2 {
        1
    } else {
        0
    }
}

/// Decode the intra mb_type suffix used by P (base 17) and B (base 32)
/// slices (Table 9-37): returns v in 0..=24.
fn decode_intra_suffix(cab: &mut CabacDecoder, base: u16) -> Result<u8> {
    if cab.decode_decision(base) == 0 {
        return Ok(0);
    }
    if cab.decode_decision(276) == 1 {
        return Err(Error::Unsupported("I_PCM macroblocks"));
    }
    let s2 = cab.decode_decision(base + 1) as u8;
    let s3 = cab.decode_decision(base + 2) as u8;
    let v = if s3 == 0 {
        let s4 = cab.decode_decision(base + 3) as u8;
        let s5 = cab.decode_decision(base + 3) as u8;
        1 + 12 * s2 + 2 * s4 + s5
    } else {
        let s4 = cab.decode_decision(base + 2) as u8;
        let s5 = cab.decode_decision(base + 3) as u8;
        let s6 = cab.decode_decision(base + 3) as u8;
        5 + 12 * s2 + 4 * s4 + 2 * s5 + s6
    };
    Ok(v)
}

/// condTermFlagN for coded_block_pattern prefix (ctxIdxOffset 73) for
/// luma8x8BlkIdx = `bin_idx`; clause 9.3.3.1.1.4 + 6.4.11.2.
fn cbp_prefix_cond(
    cur: &CurrentPicture,
    cur_info: &MbInfo,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    bin_idx: usize,
    is_a: bool,
    bins: &[u8; 4],
) -> u16 {
    let bx8 = (bin_idx % 2) as isize;
    let by8 = (bin_idx / 2) as isize;
    let (x_n, y_n) = if is_a {
        (bx8 * 8 - 1, by8 * 8)
    } else {
        (bx8 * 8, by8 * 8 - 1)
    };
    match nb_lookup(cur, cur_info, mb_x, mb_y, slice_id, x_n, y_n) {
        None => 0,
        Some((same, nb, xw, yw)) => {
            let idx = 2 * (yw / 8) + xw / 8;
            let bit_nonzero = if same {
                idx < 4 && bins[idx] != 0
            } else {
                !nb.skip && ((nb.cbp_luma_pattern >> idx) & 1) != 0
            };
            if bit_nonzero {
                0
            } else {
                1
            }
        }
    }
}

/// condTermFlagN for coded_block_pattern chroma suffix (ctxIdxOffset 77).
fn cbp_chroma_cond(nb: Option<&MbInfo>, bin_idx: usize) -> u16 {
    match nb {
        None => 0,
        Some(n) => {
            if n.skip {
                0
            } else if bin_idx == 0 && n.cbp_chroma == 0 {
                0
            } else if bin_idx == 1 && n.cbp_chroma != 2 {
                0
            } else {
                1
            }
        }
    }
}

/// ctxIdxInc (including the binIdx==1 offset 4) for the chroma suffix.
fn cbp_chroma_inc(
    cur: &CurrentPicture,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    bin_idx: usize,
) -> u16 {
    let a = cbp_chroma_cond(nb_mb(cur, mb_x, mb_y, slice_id, -1, 0), bin_idx);
    let b = cbp_chroma_cond(nb_mb(cur, mb_x, mb_y, slice_id, 0, -1), bin_idx);
    a + 2 * b + if bin_idx == 1 { 4 } else { 0 }
}

/// condTermFlagN for coded_block_flag (clause 9.3.3.1.1.9).
/// p0/p1 meaning depends on cat:
/// cat0: unused; cat1/2: 4x4 block (bx,by); cat3: comp;
/// cat4: (comp, blk).
fn cbf_cond(
    cur: &CurrentPicture,
    cur_info: &MbInfo,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    cat: usize,
    p0: usize,
    p1: usize,
    is_a: bool,
) -> u16 {
    let (x_n, y_n): (isize, isize) = match cat {
        CAT_DC_LUMA | CAT_CHROMA_DC => {
            if is_a {
                (-1, 0)
            } else {
                (0, -1)
            }
        }
        CAT_AC_LUMA16 | CAT_LUMA4X4 => {
            let bx = p0 as isize;
            let by = p1 as isize;
            if is_a {
                (bx * 4 - 1, by * 4)
            } else {
                (bx * 4, by * 4 - 1)
            }
        }
        CAT_CHROMA_AC => {
            let bx = (p1 % 2) as isize;
            let by = (p1 / 2) as isize;
            if is_a {
                (bx * 8 - 1, by * 8)
            } else {
                (bx * 8, by * 8 - 1)
            }
        }
        _ => return 0,
    };

    if cat == CAT_DC_LUMA || cat == CAT_CHROMA_DC {
        let nb = nb_mb(cur, mb_x, mb_y, slice_id, x_n, y_n);
        return match nb {
            None => {
                if cur_info.intra {
                    1
                } else {
                    0
                }
            }
            Some(nb) => {
                let (avail, val) = if cat == CAT_DC_LUMA {
                    (
                        nb.intra && nb.part_mode == PART_INTRA16,
                        nb.cbf_luma_dc,
                    )
                } else {
                    (!nb.skip && nb.cbp_chroma != 0, nb.cbf_chroma_dc[p0])
                };
                if !avail || !val {
                    0
                } else {
                    1
                }
            }
        };
    }

    match nb_lookup(cur, cur_info, mb_x, mb_y, slice_id, x_n, y_n) {
        None => {
            if cur_info.intra {
                1
            } else {
                0
            }
        }
        Some((_same, nb, xw, yw)) => {
            let (avail, val) = match cat {
                CAT_AC_LUMA16 | CAT_LUMA4X4 => {
                    let idx_n = blk4_idx(xw, yw);
                    let cbp_bit = ((nb.cbp_luma_pattern >> (idx_n >> 2)) & 1) != 0;
                    let avail = !nb.skip && cbp_bit;
                    let val = if !nb.transform_8x8 {
                        nb.cbf_luma4[idx_n]
                    } else {
                        nb.cbf_luma8[idx_n >> 2]
                    };
                    (avail, val)
                }
                CAT_CHROMA_AC => {
                    let idx_n = 2 * (yw / 8) + xw / 8;
                    let avail = !nb.skip && nb.cbp_chroma == 2;
                    (avail, nb.cbf_chroma_ac[p0][idx_n])
                }
                _ => (false, false),
            };
            if !avail || !val {
                0
            } else {
                1
            }
        }
    }
}

/// ctxIdxInc(cat) = condA + 2*condB for coded_block_flag.
fn cbf_inc(
    cur: &CurrentPicture,
    cur_info: &MbInfo,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    cat: usize,
    p0: usize,
    p1: usize,
) -> u16 {
    cbf_cond(cur, cur_info, mb_x, mb_y, slice_id, cat, p0, p1, true)
        + 2 * cbf_cond(cur, cur_info, mb_x, mb_y, slice_id, cat, p0, p1, false)
}

/// Decode mvd_lX[mb_part][sub_part][0..2], updating info.mvd after each
/// component so the second component's context sees the first.
fn decode_mvd_pair(
    cab: &mut CabacDecoder,
    cur: &CurrentPicture,
    cur_info: &mut MbInfo,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    list: usize,
    mb_part: usize,
    sub_part: usize,
) -> [i32; 2] {
    let mut mvd = [0i32; 2];
    for comp in 0..2 {
        let base: u16 = if comp == 0 { 40 } else { 47 };
        let inc = mvd_inc(
            cur, cur_info, mb_x, mb_y, slice_id, list, mb_part, sub_part, comp,
        );
        let v = cab.decode_ueg_signed(9, 3, |bin| match bin {
            0 => base + inc,
            1 => base + 3,
            2 => base + 4,
            3 => base + 5,
            _ => base + 6,
        });
        cur_info.mvd[list][mb_part][sub_part][comp] = v;
        mvd[comp] = v;
    }
    mvd
}

fn decode_one_mb_cabac(
    dec: &mut Decoder,
    sh: &SliceHeader,
    slice_id: u32,
    cab: &mut CabacDecoder,
    mb_idx: usize,
    prev_qp: &mut i32,
) -> Result<()> {
    let slice_type = sh.slice_type;
    let (mb_x, mb_y) = {
        let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
        mb_xy(cur, mb_idx)
    };
    let mb_px = mb_x * 16;
    let mb_py = mb_y * 16;

    let mut info = MbInfo::default();
    info.ref_idx = [[0; 4]; 2];
    info.slice_id = slice_id;
    info.slice_type = slice_type as u8;

    let mut is_intra = false;
    let mut intra16: Option<u8> = None;
    let mut intra4_modes = [2u8; 16];
    let mut intra8_modes = [2u8; 4];
    let mut transform_8x8_flag = false;
    let mut chroma_mode: u8 = 0;
    let mut partitions: Vec<Partition> = Vec::new();
    let cbp_luma_pattern: u8;
    let cbp_chroma: u8;
    let mut mb_qp = *prev_qp;
    let qpc: [i32; 2];
    let mut luma_levels: Vec<[i32; 16]> = vec![[0; 16]; 16];
    let mut luma8x8_levels: [[i32; 64]; 4] = [[0; 64]; 4];
    let mut chroma_ac_levels: Vec<[[i32; 16]; 4]> = vec![[[0; 16]; 4]; 2];
    let mut luma_dc_levels: [i32; 16] = [0; 16];
    let mut chroma_dc_levels: [[i32; 4]; 2] = [[0; 4]; 2];
    let intra16_pred: u8;
    let intra16_cbp_chroma: u8;
    let intra16_luma_cbp: bool;

    {
        let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
        let mk = |x: usize, y: usize, w: usize, h: usize| Partition {
            x,
            y,
            w,
            h,
            use_l0: true,
            use_l1: false,
            direct: false,
            mv0: [0, 0],
            mv1: [0, 0],
            ref0: 0,
            ref1: -1,
        };
        let mk_part = |x: usize,
                       y: usize,
                       w: usize,
                       h: usize,
                       use_l0: bool,
                       use_l1: bool| Partition {
            x,
            y,
            w,
            h,
            use_l0,
            use_l1,
            direct: false,
            mv0: [0, 0],
            mv1: [0, 0],
            ref0: if use_l0 { 0 } else { -1 },
            ref1: if use_l1 { 0 } else { -1 },
        };
        let mut b_direct16 = false;
        let mut part_mode = PART_16X16;

        // --- mb_type (7.3.5, Tables 7-11 / 7-13 / 7-14) ---
        match slice_type {
            2 => {
                is_intra = true;
                let b0 = cab.decode_decision(3 + i_mb_type_inc(cur, mb_x, mb_y, slice_id));
                if b0 == 0 {
                    info.mb_type_raw = 0;
                } else {
                    if cab.decode_decision(276) == 1 {
                        return Err(Error::Unsupported("I_PCM macroblocks"));
                    }
                    let b2 = cab.decode_decision(6) as u8;
                    let b3 = cab.decode_decision(7) as u8;
                    let raw = if b3 == 0 {
                        let b4 = cab.decode_decision(9) as u8;
                        let b5 = cab.decode_decision(10) as u8;
                        1 + 12 * b2 + 2 * b4 + b5
                    } else {
                        let b4 = cab.decode_decision(8) as u8;
                        let b5 = cab.decode_decision(9) as u8;
                        let b6 = cab.decode_decision(10) as u8;
                        5 + 12 * b2 + 4 * b4 + 2 * b5 + b6
                    };
                    info.mb_type_raw = raw;
                    intra16 = Some(raw - 1);
                }
            }
            0 => {
                let b0 = cab.decode_decision(14);
                if b0 == 1 {
                    is_intra = true;
                    let v = decode_intra_suffix(cab, 17)?;
                    info.mb_type_raw = 5 + v;
                    if v > 0 {
                        intra16 = Some(v - 1);
                    }
                } else {
                    let b1 = cab.decode_decision(15) as u8;
                    let b2 = cab.decode_decision(if b1 == 1 { 17 } else { 16 }) as u8;
                    let raw = match (b1, b2) {
                        (0, 0) => 0u8,
                        (1, 1) => 1,
                        (1, 0) => 2,
                        (0, 1) => 3,
                        _ => unreachable!(),
                    };
                    info.mb_type_raw = raw;
                    match raw {
                        0 => {
                            partitions.push(mk(mb_px, mb_py, 16, 16));
                            part_mode = PART_16X16;
                        }
                        1 => {
                            partitions.push(mk(mb_px, mb_py, 16, 8));
                            partitions.push(mk(mb_px, mb_py + 8, 16, 8));
                            part_mode = PART_16X8;
                        }
                        2 => {
                            partitions.push(mk(mb_px, mb_py, 8, 16));
                            partitions.push(mk(mb_px + 8, mb_py, 8, 16));
                            part_mode = PART_8X16;
                        }
                        _ => {
                            part_mode = PART_NXN;
                            let mut st = [0u8; 4];
                            for s in 0..4usize {
                                let s0 = cab.decode_decision(21);
                                st[s] = if s0 == 1 {
                                    0
                                } else {
                                    let s1 = cab.decode_decision(22);
                                    if s1 == 0 {
                                        1
                                    } else {
                                        let s2 = cab.decode_decision(23);
                                        if s2 == 1 {
                                            2
                                        } else {
                                            3
                                        }
                                    }
                                };
                            }
                            info.sub_mb_type = st;
                        }
                    }
                }
            }
            1 => {
                let b0 = cab.decode_decision(27 + b_mb_type_inc(cur, mb_x, mb_y, slice_id));
                if b0 == 0 {
                    info.mb_type_raw = 0;
                    b_direct16 = true;
                    partitions = direct_16x16_partitions(mb_px, mb_py);
                    part_mode = PART_16X16;
                } else {
                    let b1 = cab.decode_decision(30) as u8;
                    let b2 = cab.decode_decision(if b1 != 0 { 31 } else { 32 }) as u8;
                    let raw: u8;
                    let mut intra_v: Option<u8> = None;
                    if b1 == 0 {
                        raw = if b2 == 0 { 1 } else { 2 };
                    } else if b2 == 0 {
                        let b3 = cab.decode_decision(32) as u8;
                        let b4 = cab.decode_decision(32) as u8;
                        let b5 = cab.decode_decision(32) as u8;
                        raw = 3 + 4 * b3 + 2 * b4 + b5;
                    } else {
                        let b3 = cab.decode_decision(32) as u8;
                        if b3 == 0 {
                            let b4 = cab.decode_decision(32) as u8;
                            let b5 = cab.decode_decision(32) as u8;
                            let b6 = cab.decode_decision(32) as u8;
                            raw = 12 + 4 * b4 + 2 * b5 + b6;
                        } else {
                            let b4 = cab.decode_decision(32) as u8;
                            if b4 == 0 {
                                let b5 = cab.decode_decision(32) as u8;
                                if b5 == 1 {
                                    let v = decode_intra_suffix(cab, 32)?;
                                    raw = 23 + v;
                                    intra_v = Some(v);
                                } else {
                                    let b6 = cab.decode_decision(32) as u8;
                                    raw = 20 + b6;
                                }
                            } else {
                                let b5 = cab.decode_decision(32) as u8;
                                raw = if b5 == 0 { 11 } else { 22 };
                            }
                        }
                    }
                    info.mb_type_raw = raw;
                    if let Some(v) = intra_v {
                        is_intra = true;
                        if v > 0 {
                            intra16 = Some(v - 1);
                        }
                    } else {
                        match raw {
                            1..=3 => {
                                let (u0, u1) = match raw {
                                    1 => (true, false),
                                    2 => (false, true),
                                    _ => (true, true),
                                };
                                partitions.push(mk_part(mb_px, mb_py, 16, 16, u0, u1));
                                part_mode = PART_16X16;
                            }
                            4..=21 => {
                                let pair = ((raw - 4) / 2) as usize;
                                let is_16x8 = raw % 2 == 0;
                                let (p0, p1) = B_TWO_MODES[pair];
                                for k in 0..2usize {
                                    let (u0, u1) = if k == 0 { p0 } else { p1 };
                                    let (x, y, w, h) = if is_16x8 {
                                        (mb_px, mb_py + k * 8, 16, 8)
                                    } else {
                                        (mb_px + k * 8, mb_py, 8, 16)
                                    };
                                    partitions.push(mk_part(x, y, w, h, u0, u1));
                                }
                                part_mode = if is_16x8 { PART_16X8 } else { PART_8X16 };
                            }
                            22 => {
                                part_mode = PART_NXN;
                                let mut st = [0u8; 4];
                                for s in 0..4usize {
                                    let s0 = cab.decode_decision(36);
                                    if s0 == 0 {
                                        st[s] = 0;
                                    } else {
                                        let s1 = cab.decode_decision(37) as u8;
                                        if s1 == 0 {
                                            let s2 = cab.decode_decision(39) as u8;
                                            st[s] = if s2 == 0 { 1 } else { 2 };
                                        } else {
                                            let s2 = cab.decode_decision(38) as u8;
                                            if s2 == 0 {
                                                let s3 = cab.decode_decision(39) as u8;
                                                let s4 = cab.decode_decision(39) as u8;
                                                st[s] = 3 + 2 * s3 + s4;
                                            } else {
                                                let s3 = cab.decode_decision(39) as u8;
                                                if s3 == 0 {
                                                    let s4 = cab.decode_decision(39) as u8;
                                                    let s5 = cab.decode_decision(39) as u8;
                                                    st[s] = 7 + 2 * s4 + s5;
                                                } else {
                                                    let s4 = cab.decode_decision(39) as u8;
                                                    st[s] = if s4 == 0 { 11 } else { 12 };
                                                }
                                            }
                                        }
                                    }
                                }
                                info.sub_mb_type = st;
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
            _ => return Err(Error::Unsupported("slice type")),
        }

        let (p, c, l) = match intra16 {
            Some(v) => {
                let w = v / 4;
                (v % 4, w % 3, w >= 3)
            }
            None => (0, 0, false),
        };
        intra16_pred = p;
        intra16_cbp_chroma = c;
        intra16_luma_cbp = l;
        info.kind = if is_intra { MbKind::Intra } else { MbKind::Inter };
        info.intra = is_intra;
        if is_intra {
            info.intra16_mode = p;
            info.intra16_chroma_cbp = c;
            info.intra16_luma_cbp = l;
        }

        // --- mb_pred / sub_mb_pred (7.3.5.1 / 7.3.5.2) ---
        if is_intra {
            if intra16.is_none() {
                if cur.pps.transform_8x8_mode_flag {
                    transform_8x8_flag =
                        cab.decode_decision(399 + tf8x8_inc(cur, mb_x, mb_y, slice_id)) != 0;
                }
                let constrained = cur.pps.constrained_intra_pred_flag;
                if transform_8x8_flag {
                    for k in 0..4usize {
                        let a = intra8x8_neighbour(
                            cur,
                            mb_x,
                            mb_y,
                            slice_id,
                            k,
                            true,
                            &intra8_modes,
                        );
                        let b = intra8x8_neighbour(
                            cur,
                            mb_x,
                            mb_y,
                            slice_id,
                            k,
                            false,
                            &intra8_modes,
                        );
                        let dc_flag = !a.avail
                            || !b.avail
                            || (a.avail && a.inter && constrained)
                            || (b.avail && b.inter && constrained);
                        let ma = if dc_flag { 2 } else { a.mode.unwrap_or(2) };
                        let mb_m = if dc_flag { 2 } else { b.mode.unwrap_or(2) };
                        let pred = ma.min(mb_m);
                        let prev_flag = cab.decode_decision(68) != 0;
                        let mode = if prev_flag {
                            pred
                        } else {
                            let rem = cab.decode_fl(7, |_| 69) as u8;
                            if rem < pred {
                                rem
                            } else {
                                rem + 1
                            }
                        };
                        intra8_modes[k] = mode;
                    }
                } else {
                    for k in 0..16usize {
                        let a = intra4x4_neighbour(
                            cur,
                            mb_x,
                            mb_y,
                            slice_id,
                            k,
                            true,
                            &intra4_modes,
                        );
                        let b = intra4x4_neighbour(
                            cur,
                            mb_x,
                            mb_y,
                            slice_id,
                            k,
                            false,
                            &intra4_modes,
                        );
                        let dc_flag = !a.avail
                            || !b.avail
                            || (a.avail && a.inter && constrained)
                            || (b.avail && b.inter && constrained);
                        let ma = if dc_flag { 2 } else { a.mode.unwrap_or(2) };
                        let mb_m = if dc_flag { 2 } else { b.mode.unwrap_or(2) };
                        let pred = ma.min(mb_m);
                        let prev_flag = cab.decode_decision(68) != 0;
                        let mode = if prev_flag {
                            pred
                        } else {
                            let rem = cab.decode_fl(7, |_| 69) as u8;
                            if rem < pred {
                                rem
                            } else {
                                rem + 1
                            }
                        };
                        intra4_modes[k] = mode;
                    }
                }
            }
            let inc = chroma_mode_inc(cur, mb_x, mb_y, slice_id);
            chroma_mode = cab.decode_tu(3, |bin| {
                if bin == 0 { 64 + inc } else { 67 }
            }) as u8;
            info.chroma_intra_mode = chroma_mode;
            info.intra4_mode = intra4_modes;
            info.intra8_mode = intra8_modes;
            info.part_mode = if intra16.is_some() {
                PART_INTRA16
            } else if transform_8x8_flag {
                PART_INTRA8X8
            } else {
                PART_INTRA_NXN
            };
            info.transform_8x8 = transform_8x8_flag;
        } else if !b_direct16 {
            let mut cells: CellMap = [None; 16];
            if slice_type == 0 {
                if info.mb_type_raw == 3 {
                    let has_ref = sh.num_ref_idx_l0_active_minus1 > 0;
                    let num_refs = sh.num_ref_idx_l0_active_minus1 as usize + 1;
                    let mut refs = [0i8; 4];
                    for s in 0..4usize {
                        let rv = if has_ref {
                            let inc = ref_idx_inc(cur, &info, mb_x, mb_y, slice_id, 0, s);
                            let v = cab.decode_u(|bin| match bin {
                                0 => 54 + inc,
                                1 => 58,
                                _ => 59,
                            });
                            if v as usize >= num_refs {
                                return Err(Error::Invalid("ref_idx_l0 out of range"));
                            }
                            v as i8
                        } else {
                            0
                        };
                        refs[s] = rv;
                        info.ref_idx[0][s] = rv;
                    }
                    for s in 0..4usize {
                        let sx = mb_px + (s % 2) * 8;
                        let sy = mb_py + (s / 2) * 8;
                        let (w, h) = match info.sub_mb_type[s] {
                            0 => (8, 8),
                            1 => (8, 4),
                            2 => (4, 8),
                            _ => (4, 4),
                        };
                        for (sp, mut part) in
                            sub_partitions(sx, sy, w, h, true, false).into_iter().enumerate()
                        {
                            let mvd = decode_mvd_pair(
                                cab, cur, &mut info, mb_x, mb_y, slice_id, 0, s, sp,
                            );
                            let mvp =
                                mvp_list(cur, &cells, mb_x, mb_y, slice_id, &part, refs[s], 0);
                            part.ref0 = refs[s];
                            part.mv0 = [
                                mvp[0].saturating_add(mvd[0]),
                                mvp[1].saturating_add(mvd[1]),
                            ];
                            store_cells(&mut cells, &part, mb_px, mb_py);
                            partitions.push(part);
                        }
                    }
                } else {
                    let has_ref = sh.num_ref_idx_l0_active_minus1 > 0;
                    let num_refs = sh.num_ref_idx_l0_active_minus1 as usize + 1;
                    let nparts = partitions.len();
                    for i in 0..nparts {
                        if partitions[i].use_l0 {
                            let rv = if has_ref {
                                let inc = ref_idx_inc(cur, &info, mb_x, mb_y, slice_id, 0, i);
                                let v = cab.decode_u(|bin| match bin {
                                    0 => 54 + inc,
                                    1 => 58,
                                    _ => 59,
                                });
                                if v as usize >= num_refs {
                                    return Err(Error::Invalid("ref_idx_l0 out of range"));
                                }
                                v as i8
                            } else {
                                0
                            };
                            partitions[i].ref0 = rv;
                            info.ref_idx[0][i] = rv;
                        }
                    }
                    for i in 0..nparts {
                        if partitions[i].use_l0 {
                            let mvd = decode_mvd_pair(
                                cab, cur, &mut info, mb_x, mb_y, slice_id, 0, i, 0,
                            );
                            let mvp = mvp_list(
                                cur,
                                &cells,
                                mb_x,
                                mb_y,
                                slice_id,
                                &partitions[i],
                                partitions[i].ref0,
                                0,
                            );
                            partitions[i].mv0 = [
                                mvp[0].saturating_add(mvd[0]),
                                mvp[1].saturating_add(mvd[1]),
                            ];
                            store_cells(&mut cells, &partitions[i], mb_px, mb_py);
                        }
                    }
                }
            } else if info.mb_type_raw == 22 {
                let mut sub_recs: Vec<(usize, u8, usize, usize)> = Vec::with_capacity(4);
                for s in 0..4usize {
                    let stv = info.sub_mb_type[s];
                    let sx = mb_px + (s % 2) * 8;
                    let sy = mb_py + (s / 2) * 8;
                    let start = partitions.len();
                    if stv == 0 {
                        for part in direct_8x8_partitions(sx, sy) {
                            partitions.push(part);
                        }
                    } else {
                        let ((use_l0, use_l1), n_parts, w, h) = B_SUB_INFO[stv as usize];
                        for k in 0..n_parts {
                            let (px, py) = if w == 8 && h == 8 {
                                (sx, sy)
                            } else if w == 8 && h == 4 {
                                (sx, sy + k * 4)
                            } else if w == 4 && h == 8 {
                                (sx + k * 4, sy)
                            } else {
                                (sx + (k % 2) * 4, sy + (k / 2) * 4)
                            };
                            partitions.push(mk_part(px, py, w, h, use_l0, use_l1));
                        }
                    }
                    sub_recs.push((s, stv, start, partitions.len()));
                }
                if sub_recs.iter().any(|&(_, stv, _, _)| stv == 0) {
                    resolve_direct(cur, sh, slice_id, mb_idx, mb_px, mb_py, &mut partitions)?;
                    for p in partitions.iter() {
                        if p.direct {
                            store_cells(&mut cells, p, mb_px, mb_py);
                        }
                    }
                }
                let has_l0 = sh.num_ref_idx_l0_active_minus1 > 0;
                let num_l0 = sh.num_ref_idx_l0_active_minus1 as usize + 1;
                let has_l1 = sh.num_ref_idx_l1_active_minus1 > 0;
                let num_l1 = sh.num_ref_idx_l1_active_minus1 as usize + 1;
                for &(s, stv, start, end) in &sub_recs {
                    if stv == 0 || !partitions[start].use_l0 {
                        continue;
                    }
                    let rv = if has_l0 {
                        let inc = ref_idx_inc(cur, &info, mb_x, mb_y, slice_id, 0, s);
                        let v = cab.decode_u(|bin| match bin {
                            0 => 54 + inc,
                            1 => 58,
                            _ => 59,
                        });
                        if v as usize >= num_l0 {
                            return Err(Error::Invalid("ref_idx_l0 out of range"));
                        }
                        v as i8
                    } else {
                        0
                    };
                    for i in start..end {
                        partitions[i].ref0 = rv;
                    }
                    info.ref_idx[0][s] = rv;
                }
                for &(s, stv, start, end) in &sub_recs {
                    if stv == 0 || !partitions[start].use_l1 {
                        continue;
                    }
                    let rv = if has_l1 {
                        let inc = ref_idx_inc(cur, &info, mb_x, mb_y, slice_id, 1, s);
                        let v = cab.decode_u(|bin| match bin {
                            0 => 54 + inc,
                            1 => 58,
                            _ => 59,
                        });
                        if v as usize >= num_l1 {
                            return Err(Error::Invalid("ref_idx_l1 out of range"));
                        }
                        v as i8
                    } else {
                        0
                    };
                    for i in start..end {
                        partitions[i].ref1 = rv;
                    }
                    info.ref_idx[1][s] = rv;
                }
                for &(s, stv, start, end) in &sub_recs {
                    if stv == 0 || !partitions[start].use_l0 {
                        continue;
                    }
                    for i in start..end {
                        let sp = i - start;
                        let mvd = decode_mvd_pair(
                            cab, cur, &mut info, mb_x, mb_y, slice_id, 0, s, sp,
                        );
                        let mvp = mvp_list(
                            cur,
                            &cells,
                            mb_x,
                            mb_y,
                            slice_id,
                            &partitions[i],
                            partitions[i].ref0,
                            0,
                        );
                        partitions[i].mv0 = [
                            mvp[0].saturating_add(mvd[0]),
                            mvp[1].saturating_add(mvd[1]),
                        ];
                        store_cell_list(&mut cells, &partitions[i], mb_px, mb_py, 0);
                    }
                }
                for &(s, stv, start, end) in &sub_recs {
                    if stv == 0 || !partitions[start].use_l1 {
                        continue;
                    }
                    for i in start..end {
                        let sp = i - start;
                        let mvd = decode_mvd_pair(
                            cab, cur, &mut info, mb_x, mb_y, slice_id, 1, s, sp,
                        );
                        let mvp = mvp_list(
                            cur,
                            &cells,
                            mb_x,
                            mb_y,
                            slice_id,
                            &partitions[i],
                            partitions[i].ref1,
                            1,
                        );
                        partitions[i].mv1 = [
                            mvp[0].saturating_add(mvd[0]),
                            mvp[1].saturating_add(mvd[1]),
                        ];
                        store_cell_list(&mut cells, &partitions[i], mb_px, mb_py, 1);
                    }
                }
            } else {
                let nparts = partitions.len();
                let has_l0 = sh.num_ref_idx_l0_active_minus1 > 0;
                let num_l0 = sh.num_ref_idx_l0_active_minus1 as usize + 1;
                let has_l1 = sh.num_ref_idx_l1_active_minus1 > 0;
                let num_l1 = sh.num_ref_idx_l1_active_minus1 as usize + 1;
                for i in 0..nparts {
                    if partitions[i].use_l0 {
                        let rv = if has_l0 {
                            let inc = ref_idx_inc(cur, &info, mb_x, mb_y, slice_id, 0, i);
                            let v = cab.decode_u(|bin| match bin {
                                0 => 54 + inc,
                                1 => 58,
                                _ => 59,
                            });
                            if v as usize >= num_l0 {
                                return Err(Error::Invalid("ref_idx_l0 out of range"));
                            }
                            v as i8
                        } else {
                            0
                        };
                        partitions[i].ref0 = rv;
                        info.ref_idx[0][i] = rv;
                    }
                }
                for i in 0..nparts {
                    if partitions[i].use_l1 {
                        let rv = if has_l1 {
                            let inc = ref_idx_inc(cur, &info, mb_x, mb_y, slice_id, 1, i);
                            let v = cab.decode_u(|bin| match bin {
                                0 => 54 + inc,
                                1 => 58,
                                _ => 59,
                            });
                            if v as usize >= num_l1 {
                                return Err(Error::Invalid("ref_idx_l1 out of range"));
                            }
                            v as i8
                        } else {
                            0
                        };
                        partitions[i].ref1 = rv;
                        info.ref_idx[1][i] = rv;
                    }
                }
                for i in 0..nparts {
                    if partitions[i].use_l0 {
                        let mvd = decode_mvd_pair(
                            cab, cur, &mut info, mb_x, mb_y, slice_id, 0, i, 0,
                        );
                        let mvp = mvp_list(
                            cur,
                            &cells,
                            mb_x,
                            mb_y,
                            slice_id,
                            &partitions[i],
                            partitions[i].ref0,
                            0,
                        );
                        partitions[i].mv0 = [
                            mvp[0].saturating_add(mvd[0]),
                            mvp[1].saturating_add(mvd[1]),
                        ];
                        store_cells(&mut cells, &partitions[i], mb_px, mb_py);
                    }
                }
                for i in 0..nparts {
                    if partitions[i].use_l1 {
                        let mvd = decode_mvd_pair(
                            cab, cur, &mut info, mb_x, mb_y, slice_id, 1, i, 0,
                        );
                        let mvp = mvp_list(
                            cur,
                            &cells,
                            mb_x,
                            mb_y,
                            slice_id,
                            &partitions[i],
                            partitions[i].ref1,
                            1,
                        );
                        partitions[i].mv1 = [
                            mvp[0].saturating_add(mvd[0]),
                            mvp[1].saturating_add(mvd[1]),
                        ];
                        store_cells(&mut cells, &partitions[i], mb_px, mb_py);
                    }
                }
            }
            info.part_mode = part_mode;
        } else {
            info.part_mode = PART_16X16;
        }

        // --- coded_block_pattern (7.3.5, Table 9-4(a), 9.3.2.6) ---
        let is_intra16 = intra16.is_some();
        if is_intra16 {
            cbp_chroma = intra16_cbp_chroma;
            cbp_luma_pattern = if intra16_luma_cbp { 15 } else { 0 };
        } else {
            let mut bins = [0u8; 4];
            let mut pat = 0u8;
            for k in 0..4usize {
                let cond_a =
                    cbp_prefix_cond(cur, &info, mb_x, mb_y, slice_id, k, true, &bins);
                let cond_b =
                    cbp_prefix_cond(cur, &info, mb_x, mb_y, slice_id, k, false, &bins);
                let bin = cab.decode_decision(73 + cond_a + 2 * cond_b) as u8;
                bins[k] = bin;
                if bin != 0 {
                    pat |= 1 << k;
                }
            }
            cbp_luma_pattern = pat;
            cbp_chroma = cab.decode_tu(2, |bin_idx| {
                77 + cbp_chroma_inc(cur, mb_x, mb_y, slice_id, bin_idx)
            }) as u8;
        }
        info.cbp_chroma = cbp_chroma;
        info.cbp_luma_pattern = cbp_luma_pattern;
        let mut cbp_luma = [false; 16];
        for by in 0..4usize {
            for bx in 0..4usize {
                let i8x8 = (by / 2) * 2 + (bx / 2);
                cbp_luma[by * 4 + bx] = (cbp_luma_pattern >> i8x8) & 1 != 0;
            }
        }
        info.cbp_luma = cbp_luma;

        // transform_size_8x8_flag for inter macroblocks (7.3.5).
        if !is_intra && cbp_luma_pattern != 0 && cur.pps.transform_8x8_mode_flag {
            let no_sub_part_less_than_8x8 = if slice_type == 0 && info.mb_type_raw == 3 {
                info.sub_mb_type.iter().all(|&v| v == 0)
            } else if slice_type == 1 && info.mb_type_raw == 22 {
                info.sub_mb_type.iter().all(|&v| {
                    if v == 0 {
                        cur.sps.direct_8x8_inference_flag
                    } else {
                        v <= 3
                    }
                })
            } else {
                true
            };
            let direct_ok = !b_direct16 || cur.sps.direct_8x8_inference_flag;
            if no_sub_part_less_than_8x8 && direct_ok {
                transform_8x8_flag = cab
                    .decode_decision(399 + tf8x8_inc(cur, mb_x, mb_y, slice_id))
                    != 0;
            }
        }
        info.transform_8x8 = transform_8x8_flag;

        // --- mb_qp_delta (7.4.5, 9.3.2.5/9.3.3.1.1.5) ---
        let mut qp_delta = 0i32;
        if cbp_luma_pattern != 0 || cbp_chroma != 0 || is_intra16 {
            let inc = mb_qp_delta_inc(cur, sh, slice_id, mb_idx);
            let m = cab.decode_u(|bin| match bin {
                0 => 60 + inc,
                1 => 62,
                _ => 63,
            });
            qp_delta = if m == 0 {
                0
            } else if m % 2 == 1 {
                ((m + 1) / 2) as i32
            } else {
                -((m / 2) as i32)
            };
            let q = ((*prev_qp as i64 + qp_delta as i64) % 52 + 52) % 52;
            mb_qp = q as i32;
        }
        *prev_qp = mb_qp;
        info.mb_qp_delta = qp_delta;
        info.qp = mb_qp;
        qpc = [
            chroma_qp(mb_qp, cur.pps.chroma_qp_index_offset),
            chroma_qp(mb_qp, cur.pps.second_chroma_qp_index_offset),
        ];

        // --- Residual (7.3.5.3, 9.3.3.1.3) ---
        let scan_ac: &[usize] = &ZIGZAG_4X4[1..];
        if is_intra16 {
            let inc = cbf_inc(cur, &info, mb_x, mb_y, slice_id, CAT_DC_LUMA, 0, 0);
            let total = residual_block_cabac(
                cab,
                CAT_DC_LUMA,
                0,
                15,
                &ZIGZAG_4X4,
                &mut luma_dc_levels,
                inc,
            );
            info.cbf_luma_dc = total != 0;
        }
        if transform_8x8_flag {
            for i8x8 in 0..4usize {
                if cbp_luma_pattern & (1 << i8x8) == 0 {
                    continue;
                }
                // Luma 8x8 blocks carry no coded_block_flag bin; the CBP
                // bit already marks each block as coded.
                let total = residual_block_cabac(
                    cab,
                    CAT_LUMA8X8,
                    0,
                    63,
                    &ZIGZAG_8X8,
                    &mut luma8x8_levels[i8x8],
                    0,
                );
                let any8 = total != 0;
                info.cbf_luma8[i8x8] = any8;
                for i4x4 in 0..4usize {
                    let (bx, by) = blk4_xy(i8x8 * 4 + i4x4);
                    let blk = by * 4 + bx;
                    info.coeff_luma[blk] = any8;
                    info.tc_luma[blk] = total;
                }
            }
        } else {
            for k in 0..16usize {
                let i8x8 = k / 4;
                let i4x4 = k % 4;
                let bx = (i8x8 % 2) * 2 + (i4x4 % 2);
                let by = (i8x8 / 2) * 2 + (i4x4 / 2);
                let blk = by * 4 + bx;
                if !cbp_luma[blk] {
                    continue;
                }
                let inc = cbf_inc(
                    cur,
                    &info,
                    mb_x,
                    mb_y,
                    slice_id,
                    if is_intra16 { CAT_AC_LUMA16 } else { CAT_LUMA4X4 },
                    bx,
                    by,
                );
                let mut out = [0i32; 16];
                let total = if is_intra16 {
                    residual_block_cabac(
                        cab,
                        CAT_AC_LUMA16,
                        0,
                        14,
                        scan_ac,
                        &mut out,
                        inc,
                    )
                } else {
                    residual_block_cabac(
                        cab,
                        CAT_LUMA4X4,
                        0,
                        15,
                        &ZIGZAG_4X4,
                        &mut out,
                        inc,
                    )
                };
                let any = total != 0;
                info.cbf_luma4[k] = any;
                info.coeff_luma[blk] = any;
                info.tc_luma[blk] = total;
                luma_levels[blk] = out;
            }
        }
        if cbp_chroma != 0 {
            for comp in 0..2usize {
                let inc = cbf_inc(cur, &info, mb_x, mb_y, slice_id, CAT_CHROMA_DC, comp, 0);
                let total = residual_block_cabac(
                    cab,
                    CAT_CHROMA_DC,
                    0,
                    3,
                    &RASTER_4X4[..4],
                    &mut chroma_dc_levels[comp],
                    inc,
                );
                info.cbf_chroma_dc[comp] = total != 0;
            }
        }
        if cbp_chroma == 2 {
            for comp in 0..2usize {
                for blk in 0..4usize {
                    let inc = cbf_inc(
                        cur,
                        &info,
                        mb_x,
                        mb_y,
                        slice_id,
                        CAT_CHROMA_AC,
                        comp,
                        blk,
                    );
                    let total = residual_block_cabac(
                        cab,
                        CAT_CHROMA_AC,
                        0,
                        14,
                        scan_ac,
                        &mut chroma_ac_levels[comp][blk],
                        inc,
                    );
                    info.cbf_chroma_ac[comp][blk] = total != 0;
                    info.tc_chroma[comp][blk] = total;
                }
            }
        }
        {
            let mut comp_nz = [[false; 4]; 2];
            for comp in 0..2usize {
                let dc_nz = chroma_dc_levels[comp].iter().any(|&v| v != 0);
                for blk in 0..4usize {
                    comp_nz[comp][blk] = dc_nz || info.tc_chroma[comp][blk] != 0;
                }
            }
            for blk in 0..4usize {
                let cx = blk % 2;
                let cy = blk / 2;
                if comp_nz[0][blk] || comp_nz[1][blk] {
                    for dy in 0..2usize {
                        for dx in 0..2usize {
                            let cell = (cy * 2 + dy) * 4 + (cx * 2 + dx);
                            info.coeff_chroma[cell] = true;
                        }
                    }
                }
            }
        }
    }
    // --- Reconstruction ---
    if slice_type == 1 && info.mb_type_raw == 0 && !is_intra {
        let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
        resolve_direct(cur, sh, slice_id, mb_idx, mb_px, mb_py, &mut partitions)?;
    }
    let partitions = if is_intra {
        partitions
    } else {
        coalesce_partitions(partitions, mb_px, mb_py)
    };
    let cur = dec.current_mut().ok_or(Error::Invalid("no current picture"))?;
    let tu_base = cur.tu_counter;
    cur.tu_counter += 16;
    for blk in 0..16 {
        info.tu_id[blk] = tu_base + blk as u32;
    }
    if is_intra {
        reconstruct_intra(
            cur,
            mb_idx,
            slice_id,
            &mut info,
            intra16.is_some(),
            intra16_pred,
            &intra4_modes,
            &intra8_modes,
            transform_8x8_flag,
            chroma_mode,
            mb_qp,
            qpc,
            &luma_levels,
            &luma8x8_levels,
            &luma_dc_levels,
            &chroma_ac_levels,
            &chroma_dc_levels,
            cbp_chroma,
        )?;
    } else {
        reconstruct_inter(
            cur,
            sh,
            mb_idx,
            &mut info,
            &partitions,
            mb_qp,
            qpc,
            &luma_levels,
            &luma8x8_levels,
            &chroma_ac_levels,
            &chroma_dc_levels,
            cbp_chroma,
            cbp_luma_pattern,
            false,
        )?;
        fill_motion_from_partitions(&mut info, &partitions, mb_px, mb_py);
    }
    info.decoded = true;
    info.slice_id = slice_id;
    info.chroma_intra_mode = chroma_mode;
    info.qp = mb_qp;
    info.transform_8x8 = transform_8x8_flag;
    cur.mb_infos[mb_idx] = info;
    Ok(())
}

pub(crate) fn decode_slice_data_cabac(
    dec: &mut Decoder,
    sh: &SliceHeader,
    slice_id: u32,
    rbsp: &[u8],
) -> Result<()> {
    let (total_mbs, slice_qp) = {
        let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
        (
            cur.width_mbs * cur.height_mbs,
            26 + cur.pps.pic_init_qp_minus26 + sh.slice_qp_delta,
        )
    };
    let first_byte = (sh.data_bit_pos + 7) / 8;
    let mut cab = CabacDecoder::new(
        rbsp,
        first_byte,
        slice_qp,
        sh.slice_type,
        sh.cabac_init_idc,
    )?;
    let mut mb_idx = sh.first_mb_in_slice as usize;
    let mut prev_qp = slice_qp;
    while mb_idx < total_mbs {
        if sh.slice_type == 0 || sh.slice_type == 1 {
            let base: u16 = if sh.slice_type == 0 { 11 } else { 24 };
            let inc = {
                let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
                let (mb_x, mb_y) = mb_xy(cur, mb_idx);
                skip_ctx_inc(cur, mb_x, mb_y, slice_id)
            };
            let skip = cab.decode_decision(base + inc) != 0;
            if skip {
                crate::mb::decode_skip_mb(dec, sh, slice_id, mb_idx, prev_qp)?;
            } else {
                decode_one_mb_cabac(dec, sh, slice_id, &mut cab, mb_idx, &mut prev_qp)?;
            }
        } else {
            decode_one_mb_cabac(dec, sh, slice_id, &mut cab, mb_idx, &mut prev_qp)?;
        }
        let eos = cab.decode_terminate();
        mb_idx += 1;
        if eos != 0 || mb_idx >= total_mbs {
            break;
        }
    }
    Ok(())
}
