//! Macroblock layer decoding (CAVLC, H.264 7.3.5 / 9.5): mb_type,
//! intra modes, motion prediction, coded block patterns, residual
//! blocks (AC before DC), reconstruction and motion compensation.
//! CABAC entropy coding lives in `mb_cabac.rs` (7.3.5 / 9.3).

use crate::bitreader::BitReader;
use crate::decoder::{CurrentPicture, Decoder, SliceHeader};
use crate::error::{Error, Result};
use crate::mbinfo::*;
use crate::picture::{Picture, Plane};
use crate::predict::{blk4_xy, predict_chroma, predict_luma_16, predict_luma_4x4, predict_luma_8x8, IntraCtx};
use crate::residual::{
    chroma_dc_420, chroma_qp, dequant_4x4, dequant_8x8, intra16_luma_dc, inverse_transform_4x4,
    inverse_transform_8x8, parse_residual_block, RASTER_4X4, ZIGZAG_4X4, ZIGZAG_8X8,
};
use crate::tables;

pub(crate) fn clip_sample(v: i32) -> u16 {
    v.clamp(0, 255) as u16
}

/// Scan order for AC blocks (zigzag without the DC position).
pub(crate) fn ac_scan() -> Vec<usize> {
    ZIGZAG_4X4[1..].to_vec()
}

#[derive(Clone, Copy)]
pub(crate) struct Partition {
    pub(crate) x: usize, // luma picture coords of partition origin
    pub(crate) y: usize,
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) use_l0: bool,
    pub(crate) use_l1: bool,
    pub(crate) direct: bool,
    pub(crate) mv0: [i32; 2],
    pub(crate) mv1: [i32; 2],
    pub(crate) ref0: i8,
    pub(crate) ref1: i8,
}

pub fn decode_slice_data(
    dec: &mut Decoder,
    sh: &SliceHeader,
    slice_id: u32,
    rbsp: &[u8],
) -> Result<()> {
    let (is_cabac, width_mbs, height_mbs, slice_qp) = {
        let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
        if sh.slice_type != 0 && sh.slice_type != 1 && sh.slice_type != 2 {
            return Err(Error::Unsupported("slice type (SP/SI)"));
        }
        if cur.sps.chroma_format_idc != 1 {
            return Err(Error::Unsupported(match cur.sps.chroma_format_idc {
                0 => "monochrome video (chroma_format_idc=0)",
                _ => "chroma_format_idc != 1 (non-4:2:0)",
            }));
        }
        (
            cur.pps.entropy_coding_mode_flag,
            cur.width_mbs,
            cur.height_mbs,
            26 + cur.pps.pic_init_qp_minus26 + sh.slice_qp_delta,
        )
    };
    if is_cabac {
        return crate::mb_cabac::decode_slice_data_cabac(dec, sh, slice_id, rbsp);
    }
    let total_mbs = width_mbs * height_mbs;
    let mut prev_qp = slice_qp;
    let mut r = BitReader::new(rbsp);
    r.set_bit_pos(sh.data_bit_pos);
    let mut mb_idx = sh.first_mb_in_slice as usize;
    // 7.3.4 slice_data: CAVLC moreDataFlag starts true; mb_skip_run is
    // read at the top of each iteration for P/SP slices; after a
    // non-empty skip run moreDataFlag = more_rbsp_data(); macroblock_layer
    // is invoked only when moreDataFlag; at the end of each iteration
    // moreDataFlag = more_rbsp_data().
    let mut more = mb_idx < total_mbs;
    while more && mb_idx < total_mbs {
        if sh.slice_type == 0 || sh.slice_type == 1 {
            let skip_run = r.ue()? as usize;
            let mut left = skip_run;
            while left > 0 && mb_idx < total_mbs {
                decode_skip_mb(dec, sh, slice_id, mb_idx, prev_qp)?;
                mb_idx += 1;
                left -= 1;
            }
            if skip_run > 0 {
                more = r.more_rbsp_data();
            }
        }
        if more && mb_idx < total_mbs {
            decode_one_mb(dec, sh, slice_id, &mut r, mb_idx, &mut prev_qp)?;
            mb_idx += 1;
        }
        more = r.more_rbsp_data();
    }
    Ok(())
}

pub(crate) fn mb_xy(cur: &CurrentPicture, mb_idx: usize) -> (usize, usize) {
    (mb_idx % cur.width_mbs, mb_idx / cur.width_mbs)
}

/// Motion of the cell containing picture sample (sx, sy) in `pic_mb_infos`.
fn _cell_motion_at(
    mb_infos: &[MbInfo],
    width_mbs: usize,
    height_mbs: usize,
    sx: isize,
    sy: isize,
    slice_id: u32,
    cur_slice: u32,
) -> Option<CellMotion> {
    if sx < 0 || sy < 0 {
        return None;
    }
    let (mx, my) = ((sx >> 4) as usize, (sy >> 4) as usize);
    if mx >= width_mbs || my >= height_mbs {
        return None;
    }
    let idx = my * width_mbs + mx;
    let info = mb_infos.get(idx)?;
    if !info.decoded || info.slice_id != cur_slice {
        let _ = slice_id;
        return None;
    }
    let cell = ((sy & 15) / 4 * 4 + (sx & 15) / 4) as usize;
    Some(info.motion[cell])
}

/// Provisional motion of the cells of the macroblock being decoded. A cell
/// is `None` until the partition covering it has been decoded; neighbour
/// lookups use this to mark not-yet-decoded partitions unavailable
/// (8.4.1.3.2).
pub(crate) type CellMap = [Option<CellMotion>; 16];

pub(crate) fn store_cells(map: &mut CellMap, part: &Partition, mb_px: usize, mb_py: usize) {
    let c0x = (part.x - mb_px) / 4;
    let c0y = (part.y - mb_py) / 4;
    let cw = part.w / 4;
    let ch = part.h / 4;
    let m = CellMotion {
        mv0: part.mv0,
        mv1: part.mv1,
        ref0: part.ref0,
        ref1: part.ref1,
        used0: part.use_l0,
        used1: part.use_l1,
    };
    for cy in c0y..c0y + ch {
        for cx in c0x..c0x + cw {
            map[cy * 4 + cx] = Some(m);
        }
    }
}

/// Store only one list's motion into the provisional cell map, preserving
/// the other list's already-derived motion.
pub(crate) fn store_cell_list(map: &mut CellMap, part: &Partition, mb_px: usize, mb_py: usize, list: usize) {
    let c0x = (part.x - mb_px) / 4;
    let c0y = (part.y - mb_py) / 4;
    let cw = part.w / 4;
    let ch = part.h / 4;
    for cy in c0y..c0y + ch {
        for cx in c0x..c0x + cw {
            let cell = map[cy * 4 + cx].get_or_insert_with(CellMotion::default);
            if list == 0 {
                cell.mv0 = part.mv0;
                cell.ref0 = part.ref0;
                cell.used0 = part.use_l0;
            } else {
                cell.mv1 = part.mv1;
                cell.ref1 = part.ref1;
                cell.used1 = part.use_l1;
            }
        }
    }
}

/// Availability of the sample location (sx, sy) relative to the current
/// macroblock (6.4.12.1 / 6.4.11.7 step c). A location in the current MB
/// is always available because all sub-macroblock types are decoded before
/// any motion vectors; other macroblocks must be in the picture, same slice,
/// and already decoded.
fn loc_available(
    cur: &CurrentPicture,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    sx: isize,
    sy: isize,
) -> bool {
    if sx < 0 || sy < 0 {
        return false;
    }
    let (sxu, syu) = (sx as usize, sy as usize);
    let (nmx, nmy) = (sxu / 16, syu / 16);
    if nmx >= cur.width_mbs || nmy >= cur.height_mbs {
        return false;
    }
    if nmx == mb_x && nmy == mb_y {
        return true;
    }
    let info = &cur.mb_infos[nmy * cur.width_mbs + nmx];
    info.decoded && info.slice_id == slice_id
}

/// List-0 motion of the neighbouring partition containing picture sample
/// (sx, sy), derived per 8.4.1.3.2. `available` is the partition
/// availability (sample in picture, same slice, decoded partition);
/// unavailable/intra/predFlagL0=0 produce mv (0,0) and refIdx -1.
fn neighbour_list(
    cur: &CurrentPicture,
    mb_cells: &CellMap,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    sx: isize,
    sy: isize,
    list: usize,
) -> Neighbour {
    let none = Neighbour { available: false, mv: [0, 0], ref_idx: -1 };
    if sx < 0 || sy < 0 {
        return none;
    }
    let (sxu, syu) = (sx as usize, sy as usize);
    let nmx = sxu / 16;
    let nmy = syu / 16;
    if nmx >= cur.width_mbs || nmy >= cur.height_mbs {
        return none;
    }
    let cell = ((syu % 16) / 4) * 4 + (sxu % 16) / 4;
    let motion = if (nmx, nmy) == (mb_x, mb_y) {
        // A decoded sub-partition of the current MB with predFlagLX == 0
        // still has an available partition whose mvLXN = (0,0) and
        // refIdxLXN = -1 (8.4.1.3.2); it must not trigger the C -> D
        // replacement in 8.4.1.3.2 step 3.
        match mb_cells[cell] {
            Some(m) => m,
            None => return Neighbour { available: true, mv: [0, 0], ref_idx: -1 },
        }
    } else {
        let info = &cur.mb_infos[nmy * cur.width_mbs + nmx];
        if !info.decoded || info.slice_id != slice_id {
            return none;
        }
        if info.intra {
            return Neighbour { available: true, mv: [0, 0], ref_idx: -1 };
        }
        info.motion[cell]
    };
    let (used, mv, ref_idx) = if list == 0 {
        (motion.used0, motion.mv0, motion.ref0)
    } else {
        (motion.used1, motion.mv1, motion.ref1)
    };
    if !used {
        return Neighbour { available: true, mv: [0, 0], ref_idx: -1 };
    }
    Neighbour { available: true, mv, ref_idx }
}

#[derive(Clone, Copy)]
struct Neighbour {
    available: bool,
    mv: [i32; 2],
    ref_idx: i8,
}

/// Luma motion vector prediction for list 0 (8.4.1.3, 8.4.1.3.1) of the
/// partition `part` (picture luma coordinates). Directional prediction
/// (8-203..8-206) applies to the two partitions of a 16x8 / 8x16
/// macroblock type; every other partition uses the median rule.
pub(crate) fn mvp_list(
    cur: &CurrentPicture,
    mb_cells: &CellMap,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    part: &Partition,
    ref_idx: i8,
    list: usize,
) -> [i32; 2] {
    let x = part.x as isize;
    let y = part.y as isize;
    let w = part.w as isize;
    let a = neighbour_list(cur, mb_cells, mb_x, mb_y, slice_id, x - 1, y, list);
    let b = neighbour_list(cur, mb_cells, mb_x, mb_y, slice_id, x, y - 1, list);
    // Neighbour C is the partition containing the sample above-right of
    // the partition, i.e. (x + predPartWidth, y - 1) per Table 6-2; when
    // that partition is unavailable it is replaced by the above-left
    // partition D (8-214..8-216). Availability here is location
    // availability (6.4.11.7): a same-MB partition with predFlagLX == 0
    // is still available even though it has no motion for `list`.
    let mut c = neighbour_list(cur, mb_cells, mb_x, mb_y, slice_id, x + w, y - 1, list);
    if !loc_available(cur, mb_x, mb_y, slice_id, x + w, y - 1) {
        c = neighbour_list(cur, mb_cells, mb_x, mb_y, slice_id, x - 1, y - 1, list);
    }
    let rel_x = part.x - mb_x * 16;
    let rel_y = part.y - mb_y * 16;
    if part.w == 16 && part.h == 8 {
        if rel_y == 0 {
            if b.ref_idx == ref_idx {
                return b.mv;
            }
        } else if a.ref_idx == ref_idx {
            return a.mv;
        }
    } else if part.w == 8 && part.h == 16 {
        if rel_x == 0 {
            if a.ref_idx == ref_idx {
                return a.mv;
            }
        } else if c.ref_idx == ref_idx {
            return c.mv;
        }
    }
    // 8.4.1.3.1 median derivation.
    let (mv_a, ref_a) = (a.mv, a.ref_idx);
    let (mut mv_b, mut ref_b) = (b.mv, b.ref_idx);
    let (mut mv_c, mut ref_c) = (c.mv, c.ref_idx);
    if !b.available && !c.available && a.available {
        mv_b = mv_a;
        ref_b = ref_a;
        mv_c = mv_a;
        ref_c = ref_a;
    }
    let matches = [ref_a == ref_idx, ref_b == ref_idx, ref_c == ref_idx];
    let count = matches.iter().filter(|&&m| m).count();
    if count == 1 {
        if matches[0] {
            return mv_a;
        }
        if matches[1] {
            return mv_b;
        }
        return mv_c;
    }
    [median3(mv_a[0], mv_b[0], mv_c[0]), median3(mv_a[1], mv_b[1], mv_c[1])]
}

/// Component-wise median of three i32 values (computed in i64 so
/// crafted extreme MVs cannot overflow).
fn median3(a: i32, b: i32, c: i32) -> i32 {
    let (a, b, c) = (a as i64, b as i64, c as i64);
    let med = a + b + c - a.min(b).min(c) - a.max(b).max(c);
    med.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// MVP for a P_Skip macroblock (8.4.1.1): refIdxL0 = 0. Zero when the left
/// or above macroblock is unavailable, or when either derived neighbour
/// has refIdxL0 == 0 and a zero vector; otherwise the 8.4.1.3 prediction
/// with refIdxL0 = 0 (median rule).
pub(crate) fn skip_mvp(cur: &CurrentPicture, slice_id: u32, x: usize, y: usize) -> [i32; 2] {
    let (mb_x, mb_y) = (x / 16, y / 16);
    let empty: CellMap = [None; 16];
    let a = neighbour_list(cur, &empty, mb_x, mb_y, slice_id, x as isize - 1, y as isize, 0);
    let b = neighbour_list(cur, &empty, mb_x, mb_y, slice_id, x as isize, y as isize - 1, 0);
    if !a.available || !b.available {
        return [0, 0];
    }
    if (a.ref_idx == 0 && a.mv == [0, 0]) || (b.ref_idx == 0 && b.mv == [0, 0]) {
        return [0, 0];
    }
    let part = Partition {
        x,
        y,
        w: 16,
        h: 16,
        use_l0: true,
        use_l1: false,
        direct: false,
        mv0: [0, 0],
        mv1: [0, 0],
        ref0: 0,
        ref1: -1,
    };
    mvp_list(cur, &empty, mb_x, mb_y, slice_id, &part, 0, 0)
}

/// Read ref_idx_l0 when the syntax element is present
/// (`num_ref_idx_l0_active_minus1 > 0`). Descriptor is te(v) (9.1):
/// when the range x is 1 (num_refs == 2), codeNum = !b for the single
/// read bit (9-3); otherwise (x > 1) ue(v). Valid values are
/// 0..=num_ref_idx_l0_active_minus1.
fn read_ref_idx(r: &mut BitReader, present: bool, num_refs: usize) -> Result<i8> {
    if !present {
        return Ok(0);
    }
    let v = if num_refs == 2 { 1 - r.bit()? } else { r.ue()? };
    if (v as usize) >= num_refs {
        return Err(Error::Invalid("ref_idx_l0 out of range"));
    }
    Ok(v as i8)
}

/// nC for a luma 4x4 block (bx,by) of the MB at mb_idx (9.2.1): the
/// average TotalCoeff of the left and above neighbouring blocks (AC-only
/// TotalCoeff for Intra16 neighbours, full TotalCoeff for inter). `coded`
/// and `tc` are the current MB's per-block values parsed so far.
fn nc_luma_block(
    cur: &CurrentPicture,
    mb_idx: usize,
    bx: usize,
    by: usize,
    slice_id: u32,
    coded_in_mb: &[bool; 16],
    tc_in_mb: &[u8; 16],
) -> i32 {
    let (mb_x, mb_y) = mb_xy(cur, mb_idx);
    let neighbour = |gx: isize, gy: isize| -> Option<u8> {
        if gx < 0 || gy < 0 {
            return None;
        }
        let (gxu, gyu) = (gx as usize, gy as usize);
        let (nmx, nmy) = (gxu / 4, gyu / 4);
        let cell = (gyu % 4) * 4 + (gxu % 4);
        if (nmx, nmy) == (mb_x, mb_y) {
            return Some(if coded_in_mb[cell] { tc_in_mb[cell] } else { 0 });
        }
        if nmx >= cur.width_mbs || nmy >= cur.height_mbs {
            return None;
        }
        let info = &cur.mb_infos[nmy * cur.width_mbs + nmx];
        if !info.decoded || info.slice_id != slice_id {
            return None;
        }
        Some(if info.coeff_luma[cell] { info.tc_luma[cell] } else { 0 })
    };
    let na = neighbour((mb_x * 4 + bx) as isize - 1, (mb_y * 4 + by) as isize);
    let nb = neighbour((mb_x * 4 + bx) as isize, (mb_y * 4 + by) as isize - 1);
    match (na, nb) {
        (Some(a), Some(b)) => (a as i32 + b as i32 + 1) >> 1,
        (Some(a), None) => a as i32,
        (None, Some(b)) => b as i32,
        (None, None) => 0,
    }
}

/// nC for a chroma 4x4 AC block (bx,by) of component `comp` (0=Cb, 1=Cr)
/// in the 2x2 chroma grid of the MB (9.2.1). Chroma DC blocks always use
/// nC = -1 (ChromaArrayType 1) and do not call this.
fn nc_chroma_block(
    cur: &CurrentPicture,
    mb_idx: usize,
    comp: usize,
    bx: usize,
    by: usize,
    slice_id: u32,
    coded_in_mb: &[[bool; 4]; 2],
    tc_in_mb: &[[u8; 4]; 2],
) -> i32 {
    let (mb_x, mb_y) = mb_xy(cur, mb_idx);
    let neighbour = |gx: isize, gy: isize| -> Option<u8> {
        if gx < 0 || gy < 0 {
            return None;
        }
        let (gxu, gyu) = (gx as usize, gy as usize);
        let (nmx, nmy) = (gxu / 2, gyu / 2);
        let idx = (gyu % 2) * 2 + (gxu % 2);
        if (nmx, nmy) == (mb_x, mb_y) {
            return Some(if coded_in_mb[comp][idx] { tc_in_mb[comp][idx] } else { 0 });
        }
        if nmx >= cur.width_mbs || nmy >= cur.height_mbs {
            return None;
        }
        let info = &cur.mb_infos[nmy * cur.width_mbs + nmx];
        if !info.decoded || info.slice_id != slice_id {
            return None;
        }
        Some(info.tc_chroma[comp][idx])
    };
    let gb_x = mb_x * 2 + bx;
    let gb_y = mb_y * 2 + by;
    let na = neighbour(gb_x as isize - 1, gb_y as isize);
    let nb = neighbour(gb_x as isize, gb_y as isize - 1);
    match (na, nb) {
        (Some(a), Some(b)) => (a as i32 + b as i32 + 1) >> 1,
        (Some(a), None) => a as i32,
        (None, Some(b)) => b as i32,
        (None, None) => 0,
    }
}

/// The 16 4x4 direct-mode partitions of B_Skip / B_Direct_16x16
/// (8.4.1: mbPartIdx 0..3 over 8x8 quadrants, subMbPartIdx 0..3).
pub(crate) fn direct_16x16_partitions(mb_px: usize, mb_py: usize) -> Vec<Partition> {
    let mut buf = [Partition {
        x: 0,
        y: 0,
        w: 4,
        h: 4,
        use_l0: false,
        use_l1: false,
        direct: false,
        mv0: [0, 0],
        mv1: [0, 0],
        ref0: -1,
        ref1: -1,
    }; 16];
    let n = direct_16x16_partitions_into(mb_px, mb_py, &mut buf);
    buf[..n].to_vec()
}

/// Fill `out` with the 16 4x4 direct-mode partitions of B_Skip /
/// B_Direct_16x16 (8.4.1) and return 16.
pub(crate) fn direct_16x16_partitions_into(mb_px: usize, mb_py: usize, out: &mut [Partition]) -> usize {
    let mut n = 0usize;
    for mb_part in 0..4 {
        let qx = mb_px + (mb_part % 2) * 8;
        let qy = mb_py + (mb_part / 2) * 8;
        for sub in 0..4 {
            out[n] = Partition {
                x: qx + (sub % 2) * 4,
                y: qy + (sub / 2) * 4,
                w: 4,
                h: 4,
                use_l0: false,
                use_l1: false,
                direct: true,
                mv0: [0, 0],
                mv1: [0, 0],
                ref0: -1,
                ref1: -1,
            };
            n += 1;
        }
    }
    n
}

/// The four 4x4 direct-mode partitions of one B_Direct_8x8 sub-macroblock.
pub(crate) fn direct_8x8_partitions(sx: usize, sy: usize) -> Vec<Partition> {
    let mut v = Vec::with_capacity(4);
    for sub in 0..4 {
        v.push(Partition {
            x: sx + (sub % 2) * 4,
            y: sy + (sub / 2) * 4,
            w: 4,
            h: 4,
            use_l0: false,
            use_l1: false,
            direct: true,
            mv0: [0, 0],
            mv1: [0, 0],
            ref0: -1,
            ref1: -1,
        });
    }
    v
}

/// Merge adjacent 4x4-aligned partitions that share identical motion
/// parameters into larger rectangles. Direct prediction is derived per 4x4
/// cell (16 partitions per macroblock), but with identical motion vectors the
/// whole block can be motion-compensated in one pass. This is purely a
/// performance transform: the reconstructed samples and per-cell motion are
/// unchanged.
fn same_partition(a: &Partition, b: &Partition) -> bool {
    a.use_l0 == b.use_l0
        && a.use_l1 == b.use_l1
        && a.direct == b.direct
        && a.mv0 == b.mv0
        && a.mv1 == b.mv1
        && a.ref0 == b.ref0
        && a.ref1 == b.ref1
}

pub(crate) fn coalesce_partitions(partitions: Vec<Partition>, mb_px: usize, mb_py: usize) -> Vec<Partition> {
    if partitions.len() <= 1 {
        return partitions;
    }
    let mut buf = [Partition {
        x: 0,
        y: 0,
        w: 4,
        h: 4,
        use_l0: false,
        use_l1: false,
        direct: false,
        mv0: [0, 0],
        mv1: [0, 0],
        ref0: -1,
        ref1: -1,
    }; 16];
    if partitions.len() > buf.len() {
        return partitions;
    }
    buf[..partitions.len()].copy_from_slice(&partitions);
    let n = coalesce_partitions_into(&mut buf[..partitions.len()], mb_px, mb_py);
    buf[..n].to_vec()
}

/// In-place variant of [`coalesce_partitions`]: merges the first `len`
/// partitions of `parts` and returns the resulting partition count (or the
/// original count when the partitions do not tile the macroblock cleanly).
pub(crate) fn coalesce_partitions_into(
    parts: &mut [Partition],
    mb_px: usize,
    mb_py: usize,
) -> usize {
    let len = parts.len();
    if len <= 1 {
        return len;
    }
    let mut grid: [[Option<Partition>; 4]; 4] = [[None; 4]; 4];
    for p in parts.iter() {
        if p.x < mb_px || p.y < mb_py {
            return len;
        }
        let rx = p.x - mb_px;
        let ry = p.y - mb_py;
        if rx + p.w > 16
            || ry + p.h > 16
            || rx % 4 != 0
            || ry % 4 != 0
            || p.w % 4 != 0
            || p.h % 4 != 0
        {
            return len;
        }
        for cy in ry / 4..(ry + p.h) / 4 {
            for cx in rx / 4..(rx + p.w) / 4 {
                if grid[cy][cx].is_some() {
                    return len;
                }
                grid[cy][cx] = Some(*p);
            }
        }
    }
    if grid.iter().any(|row| row.iter().any(|c| c.is_none())) {
        return len;
    }
    let mut used = [[false; 4]; 4];
    let mut out = [parts[0]; 16];
    let mut n = 0usize;
    for cy in 0..4 {
        for cx in 0..4 {
            if used[cy][cx] {
                continue;
            }
            let base = grid[cy][cx].unwrap();
            let mut w = 1;
            while cx + w < 4
                && !used[cy][cx + w]
                && same_partition(&base, &grid[cy][cx + w].unwrap())
            {
                w += 1;
            }
            let mut h = 1;
            'grow: while cy + h < 4 {
                for x in cx..cx + w {
                    if used[cy + h][x] || !same_partition(&base, &grid[cy + h][x].unwrap()) {
                        break 'grow;
                    }
                }
                h += 1;
            }
            for y in cy..cy + h {
                for x in cx..cx + w {
                    used[y][x] = true;
                }
            }
            let mut p = base;
            p.x = mb_px + cx * 4;
            p.y = mb_py + cy * 4;
            p.w = w * 4;
            p.h = h * 4;
            out[n] = p;
            n += 1;
        }
    }
    parts[..n].copy_from_slice(&out[..n]);
    n
}

pub(crate) fn fill_motion_from_partitions_cells(motion: &mut [CellMotion; 16], partitions: &[Partition], mb_px: usize, mb_py: usize) {
    for part in partitions {
        let px0 = (part.x - mb_px) / 4;
        let py0 = (part.y - mb_py) / 4;
        let pw = part.w / 4;
        let ph = part.h / 4;
        let m = CellMotion {
            mv0: part.mv0,
            mv1: part.mv1,
            ref0: part.ref0,
            ref1: part.ref1,
            used0: part.use_l0,
            used1: part.use_l1,
        };
        for cy in py0..py0 + ph {
            for cx in px0..px0 + pw {
                motion[cy * 4 + cx] = m;
            }
        }
    }
}

pub(crate) fn fill_motion_from_partitions(info: &mut MbInfo, partitions: &[Partition], mb_px: usize, mb_py: usize) {
    for part in partitions {
        let px0 = (part.x - mb_px) / 4;
        let py0 = (part.y - mb_py) / 4;
        let pw = part.w / 4;
        let ph = part.h / 4;
        let m = CellMotion {
            mv0: part.mv0,
            mv1: part.mv1,
            ref0: part.ref0,
            ref1: part.ref1,
            used0: part.use_l0,
            used1: part.use_l1,
        };
        for cy in py0..py0 + ph {
            for cx in px0..px0 + pw {
                info.motion[cy * 4 + cx] = m;
            }
        }
    }
}

pub(crate) fn decode_skip_mb(
    dec: &mut Decoder,
    sh: &SliceHeader,
    slice_id: u32,
    mb_idx: usize,
    qp: i32,
) -> Result<()> {
    decode_skip_mb_inner(dec, sh, slice_id, mb_idx, qp)
}
fn decode_skip_mb_inner(
    dec: &mut Decoder,
    sh: &SliceHeader,
    slice_id: u32,
    mb_idx: usize,
    qp: i32,
) -> Result<()> {
    let (mb_x, mb_y) = {
        let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
        mb_xy(cur, mb_idx)
    };
    let (x, y) = (mb_x * 16, mb_y * 16);
    let mut parts = [Partition {
        x,
        y,
        w: 16,
        h: 16,
        use_l0: true,
        use_l1: false,
        direct: false,
        mv0: [0, 0],
        mv1: [0, 0],
        ref0: 0,
        ref1: -1,
    }; 16];
    let nparts = {
        let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
        if sh.slice_type == 1 {
            direct_16x16_partitions_into(x, y, &mut parts);
            resolve_direct(cur, sh, slice_id, mb_idx, x, y, &mut parts)?;
            if sh.direct_spatial_mv_pred_flag {
            } else {
            }
            coalesce_partitions_into(&mut parts, x, y)
        } else {
            let mvp = skip_mvp(cur, slice_id, x, y);
            parts[0].mv0 = mvp;
            1
        }
    };
    let cur = dec.current_mut().ok_or(Error::Invalid("no current picture"))?;
    let qpc = [
        chroma_qp(qp, cur.pps.chroma_qp_index_offset),
        chroma_qp(qp, cur.pps.second_chroma_qp_index_offset),
    ];
    // Update the per-MB metadata slot in place; skip MBs have no residual
    // and use stack-allocated partitions.
    {
        let info = &mut cur.mb_infos[mb_idx];
        info.decoded = true;
        info.slice_id = slice_id;
        info.kind = MbKind::Skip;
        info.skip = true;
        info.intra = false;
        info.qp = qp;
        info.part_mode = PART_16X16;
        info.slice_type = sh.slice_type as u8;
        info.mb_type_raw = 0;
        info.cbp_luma_pattern = 0;
        info.cbp_chroma = 0;
        info.transform_8x8 = false;
        info.coeff_luma = [false; 16];
        info.coeff_chroma = [false; 16];
    }
    // Motion compensation stays out of the `mb_infos` borrow.
    let mut motion = [CellMotion::default(); 16];
    fill_motion_from_partitions_cells(&mut motion, &parts[..nparts], x, y);
    reconstruct_inter_skip(cur, sh, mb_idx, &parts[..nparts], qp, qpc)?;
    cur.mb_infos[mb_idx].motion = motion;
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct IntraNeighbour {
    pub(crate) avail: bool,
    pub(crate) inter: bool,
    /// Prediction mode of an Intra_4x4/Intra_8x8 neighbour (mapped per
    /// 8.3.1.1 / 8.3.2.1); None for Intra_16x16 / inter / unavailable.
    pub(crate) mode: Option<u8>,
}

/// Map a luma location (x_n, y_n) relative to the current macroblock's
/// upper-left sample to the neighbouring macroblock and its relative
/// location (x_w, y_w) for a non-MBAFF frame (6.4.12.1, Table 6-3).
/// Returns (mb_x, mb_y, x_w, y_w), or None when unavailable.
pub(crate) fn neighbour_loc(
    cur: &CurrentPicture,
    mb_x: usize,
    mb_y: usize,
    x_n: isize,
    y_n: isize,
) -> Option<(usize, usize, usize, usize)> {
    let (nmx, nmy, x_w, y_w): (isize, isize, usize, usize) = if x_n < 0 && y_n < 0 {
        (mb_x as isize - 1, mb_y as isize - 1, (x_n + 16) as usize, (y_n + 16) as usize)
    } else if x_n < 0 && (0..16).contains(&y_n) {
        (mb_x as isize - 1, mb_y as isize, (x_n + 16) as usize, y_n as usize)
    } else if (0..16).contains(&x_n) && y_n < 0 {
        (mb_x as isize, mb_y as isize - 1, x_n as usize, (y_n + 16) as usize)
    } else if (0..16).contains(&x_n) && (0..16).contains(&y_n) {
        (mb_x as isize, mb_y as isize, x_n as usize, y_n as usize)
    } else {
        return None;
    };
    if nmx < 0 || nmy < 0 {
        return None;
    }
    let (nmx, nmy) = (nmx as usize, nmy as usize);
    if nmx >= cur.width_mbs || nmy >= cur.height_mbs {
        return None;
    }
    Some((nmx, nmy, x_w, y_w))
}

/// Neighbour 4x4 block input for the Intra4x4PredMode derivation of
/// luma4x4BlkIdx `k` in the current I_NxN macroblock (6.4.11.4, 6.4.12.1,
/// 6.4.13.1, 8.3.1.1).
pub(crate) fn intra4x4_neighbour(
    cur: &CurrentPicture,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    k: usize,
    is_a: bool,
    cur_modes: &[u8; 16],
) -> IntraNeighbour {
    let none = IntraNeighbour { avail: false, inter: false, mode: None };
    let (bx, by) = blk4_xy(k);
    let (x_o, y_o) = ((bx * 4) as isize, (by * 4) as isize);
    // Table 6-2: xD = -1,yD = 0 for A; xD = 0,yD = -1 for B.
    let (x_n, y_n) = if is_a { (x_o - 1, y_o) } else { (x_o, y_o - 1) };
    let (nmx, nmy, x_w, y_w) = match neighbour_loc(cur, mb_x, mb_y, x_n, y_n) {
        Some(v) => v,
        None => return none,
    };
    let blk = crate::predict::blk4_idx(x_w, y_w);
    if nmx == mb_x && nmy == mb_y {
        // Current MB is Intra_4x4; the block was derived earlier in scan
        // order.
        return IntraNeighbour { avail: true, inter: false, mode: Some(cur_modes[blk]) };
    }
    let info = &cur.mb_infos[nmy * cur.width_mbs + nmx];
    if !info.decoded || info.slice_id != slice_id {
        return none;
    }
    if !info.intra {
        return IntraNeighbour { avail: true, inter: true, mode: None };
    }
    let mode = if info.part_mode == PART_INTRA_NXN {
        Some(info.intra4_mode[blk])
    } else if info.part_mode == PART_INTRA8X8 {
        Some(info.intra8_mode[blk / 4])
    } else {
        None
    };
    IntraNeighbour { avail: true, inter: false, mode }
}

/// Neighbour 8x8 block input for the Intra8x8PredMode derivation of
/// luma8x8BlkIdx `k` (6.4.11.2, 6.4.12.1, 6.4.13.3, 8.3.2.1).
pub(crate) fn intra8x8_neighbour(
    cur: &CurrentPicture,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    k: usize,
    is_a: bool,
    cur_modes: &[u8; 4],
) -> IntraNeighbour {
    let none = IntraNeighbour { avail: false, inter: false, mode: None };
    let bx8 = (k % 2) as isize;
    let by8 = (k / 2) as isize;
    // xD = -1,yD = 0 for A; xD = 0,yD = -1 for B (Table 6-2).
    let (x_n, y_n) = if is_a { (bx8 * 8 - 1, by8 * 8) } else { (bx8 * 8, by8 * 8 - 1) };
    let (nmx, nmy, x_w, y_w) = match neighbour_loc(cur, mb_x, mb_y, x_n, y_n) {
        Some(v) => v,
        None => return none,
    };
    let idx8 = 2 * (y_w / 8) + x_w / 8;
    if nmx == mb_x && nmy == mb_y {
        return IntraNeighbour { avail: true, inter: false, mode: Some(cur_modes[idx8]) };
    }
    let info = &cur.mb_infos[nmy * cur.width_mbs + nmx];
    if !info.decoded || info.slice_id != slice_id {
        return none;
    }
    if !info.intra {
        return IntraNeighbour { avail: true, inter: true, mode: None };
    }
    let mode = if info.part_mode == PART_INTRA8X8 {
        Some(info.intra8_mode[idx8])
    } else if info.part_mode == PART_INTRA_NXN {
        // 8-72: n = 1 for A, n = 2 for B (frame coding).
        Some(info.intra4_mode[idx8 * 4 + if is_a { 1 } else { 2 }])
    } else {
        None
    };
    IntraNeighbour { avail: true, inter: false, mode }
}

fn decode_one_mb(
    dec: &mut Decoder,
    sh: &SliceHeader,
    slice_id: u32,
    r: &mut BitReader,
    mb_idx: usize,
    prev_qp: &mut i32,
) -> Result<()> {
    let slice_type = sh.slice_type;
    let (mb_x, mb_y) = {
        let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
        (mb_idx % cur.width_mbs, mb_idx / cur.width_mbs)
    };
    let mb_px = mb_x * 16;
    let mb_py = mb_y * 16;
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

    // --- mb_type (7.3.5, Tables 7-11 / 7-13 / 7-14) ---
    let mut is_intra = false;
    let mut intra16: Option<u8> = None;
    let mut intra4_modes = [2u8; 16];
    let mut intra8_modes = [2u8; 4];
    let mut sub_types: Option<[u8; 4]> = None;
    let mut p8x8ref0 = false;
    let mut transform_8x8_flag = false;
    let mut partitions: Vec<Partition> = Vec::new();
    let mut part_mode = PART_16X16;
    let mut b_direct16 = false;
    let mb_kind;
    match slice_type {
        2 => {
            is_intra = true;
            mb_kind = MbKind::Intra;
            let idx = r.ue()?;
            match idx {
                0 => {} // I_NxN (Intra_4x4)
                1..=24 => intra16 = Some((idx - 1) as u8),
                25 => return Err(Error::Unsupported("I_PCM macroblocks")),
                _ => return Err(Error::Invalid("I-slice mb_type out of range")),
            }
        }
        0 => {
            let mt = r.ue()?;
            mb_kind = if (5..=29).contains(&mt) { MbKind::Intra } else { MbKind::Inter };
            match mt {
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
                3 | 4 => {
                    p8x8ref0 = mt == 4;
                    let mut st = [0u8; 4];
                    for s in st.iter_mut() {
                        let v = r.ue()?;
                        if v > 3 {
                            return Err(Error::Invalid("P sub_mb_type out of range"));
                        }
                        *s = v as u8;
                    }
                    sub_types = Some(st);
                    part_mode = PART_NXN;
                }
                5 => {
                    is_intra = true;
                }
                6..=29 => {
                    is_intra = true;
                    intra16 = Some((mt - 6) as u8);
                }
                30 => return Err(Error::Unsupported("I_PCM macroblocks")),
                _ => return Err(Error::Invalid("P-slice mb_type out of range")),
            }
        }
        1 => {
            // Table 7-14 (B slices): 0..21 inter, 22 = B_8x8, 23..48 =
            // I types indexed by mt - 23 in Table 7-11.
            let mt = r.ue()?;
            mb_kind = if mt >= 23 { MbKind::Intra } else { MbKind::Inter };
            match mt {
                0 => {
                    b_direct16 = true;
                    partitions = direct_16x16_partitions(mb_px, mb_py);
                    part_mode = PART_16X16;
                }
                1..=3 => {
                    let (u0, u1) = match mt {
                        1 => (true, false),
                        2 => (false, true),
                        _ => (true, true),
                    };
                    let mut p = mk(mb_px, mb_py, 16, 16);
                    p.use_l0 = u0;
                    p.use_l1 = u1;
                    p.ref0 = if u0 { 0 } else { -1 };
                    p.ref1 = if u1 { 0 } else { -1 };
                    partitions.push(p);
                    part_mode = PART_16X16;
                }
                4..=21 => {
                    // Two-partition types: pair = (mt - 4) / 2 runs over
                    // (L0,L0),(L1,L1),(L0,L1),(L1,L0),(L0,Bi),(L1,Bi),
                    // (Bi,L0),(Bi,L1),(Bi,Bi); even mt = 16x8, odd = 8x16.
                    let pair = ((mt - 4) / 2) as usize;
                    // Per pair: (pred of partition 0, pred of partition 1)
                    // with pairs named L0_L0, L1_L1, L0_L1, L1_L0, L0_Bi,
                    // L1_Bi, Bi_L0, Bi_L1, Bi_Bi (Table 7-14).
                    let modes: [((bool, bool), (bool, bool)); 9] = [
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
                    let is_16x8 = mt % 2 == 0;
                    let (p0, p1) = modes[pair];
                    for k in 0..2 {
                        let (u0, u1) = if k == 0 { p0 } else { p1 };
                        let mut p = if is_16x8 {
                            mk(mb_px, mb_py + k * 8, 16, 8)
                        } else {
                            mk(mb_px + k * 8, mb_py, 8, 16)
                        };
                        p.use_l0 = u0;
                        p.use_l1 = u1;
                        p.ref0 = if u0 { 0 } else { -1 };
                        p.ref1 = if u1 { 0 } else { -1 };
                        partitions.push(p);
                    }
                    part_mode = if is_16x8 { PART_16X8 } else { PART_8X16 };
                }
                22 => {
                    let mut st = [0u8; 4];
                    for s in st.iter_mut() {
                        let v = r.ue()?;
                        if v > 12 {
                            return Err(Error::Invalid("B sub_mb_type out of range"));
                        }
                        *s = v as u8;
                    }
                    sub_types = Some(st);
                    part_mode = PART_NXN;
                }
                23 => is_intra = true, // I_NxN
                24..=47 => {
                    is_intra = true;
                    intra16 = Some((mt - 24) as u8);
                }
                48 => return Err(Error::Unsupported("I_PCM macroblocks")),
                _ => return Err(Error::Invalid("B-slice mb_type out of range")),
            }
        }
        _ => return Err(Error::Unsupported("slice type")),
    }
    // noSubMbPartSizeLessThan8x8Flag (7.3.5): true when every sub_mb_type
    // uses a single 8x8 sub-partition (B_Direct_8x8 requires
    // direct_8x8_inference_flag).
    let direct_8x8_inference = dec.current().map(|c| c.sps.direct_8x8_inference_flag).unwrap_or(false);
    let no_sub_part_less_than_8x8 = match sub_types {
        None => true,
        Some(st) if slice_type == 0 => st.iter().all(|&v| v == 0),
        Some(st) => st.iter().all(|&v| if v == 0 { direct_8x8_inference } else { v <= 3 }),
    };
    let (intra16_pred, intra16_cbp_chroma, intra16_luma_cbp) = match intra16 {
        Some(v) => {
            let w = v / 4;
            (v % 4, w % 3, w >= 3)
        }
        None => (0, 0, false),
    };
    let mut info = MbInfo::default();
    info.slice_id = slice_id;
    info.kind = mb_kind;
    info.intra = is_intra;
    if is_intra {
        info.part_mode = if intra16.is_some() { PART_INTRA16 } else { PART_INTRA_NXN };
        info.intra16_mode = intra16_pred;
        info.intra16_chroma_cbp = intra16_cbp_chroma;
        info.intra16_luma_cbp = intra16_luma_cbp;
    } else {
        info.part_mode = part_mode;
    }

    // --- mb_pred / sub_mb_pred (7.3.5.1 / 7.3.5.2) ---
    let mut chroma_mode: u8 = 0;
    let mut cells: CellMap = [None; 16];
    {
        let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
        if is_intra {
            if intra16.is_none() {
                // 7.3.5: transform_size_8x8_flag precedes mb_pred for I_NxN
                // when transform_8x8_mode_flag is set.
                if cur.pps.transform_8x8_mode_flag {
                    transform_8x8_flag = r.flag()?;
                }
                let constrained = cur.pps.constrained_intra_pred_flag;
                if transform_8x8_flag {
                    // Intra_8x8: 4 x (prev_intra8x8_pred_mode_flag,
                    // rem_intra8x8_pred_mode) with Intra8x8PredMode derived
                    // per 8.3.2.1 using neighbours from 6.4.11.2.
                    for k in 0..4usize {
                        let a = intra8x8_neighbour(cur, mb_x, mb_y, slice_id, k, true, &intra8_modes);
                        let b = intra8x8_neighbour(cur, mb_x, mb_y, slice_id, k, false, &intra8_modes);
                        let dc_flag = !a.avail
                            || !b.avail
                            || (a.avail && a.inter && constrained)
                            || (b.avail && b.inter && constrained);
                        let ma = if dc_flag { 2 } else { a.mode.unwrap_or(2) };
                        let mb_m = if dc_flag { 2 } else { b.mode.unwrap_or(2) };
                        let pred = ma.min(mb_m);
                        let mode = if r.flag()? {
                            pred
                        } else {
                            let rem = r.u(3)? as u8;
                            if rem < pred {
                                rem
                            } else {
                                rem + 1
                            }
                        };
                        intra8_modes[k] = mode;
                    }
                    info.part_mode = PART_INTRA8X8;
                    info.intra8_mode = intra8_modes;
                } else {
                    // Intra_4x4: 16 x (prev_intra4x4_pred_mode_flag,
                    // rem_intra4x4_pred_mode) with Intra4x4PredMode derived
                    // per 8.3.1.1 using neighbours from 6.4.11.4.
                    for k in 0..16usize {
                        let a = intra4x4_neighbour(cur, mb_x, mb_y, slice_id, k, true, &intra4_modes);
                        let b = intra4x4_neighbour(cur, mb_x, mb_y, slice_id, k, false, &intra4_modes);
                        let dc_flag = !a.avail
                            || !b.avail
                            || (a.avail && a.inter && constrained)
                            || (b.avail && b.inter && constrained);
                        let ma = if dc_flag { 2 } else { a.mode.unwrap_or(2) };
                        let mb_m = if dc_flag { 2 } else { b.mode.unwrap_or(2) };
                        let pred = ma.min(mb_m);
                        let mode = if r.flag()? {
                            pred
                        } else {
                            let rem = r.u(3)? as u8;
                            if rem < pred {
                                rem
                            } else {
                                rem + 1
                            }
                        };
                        intra4_modes[k] = mode;
                    }
                    info.intra4_mode = intra4_modes;
                }
            }
            if cur.sps.chroma_format_idc != 0 {
                let m = r.ue()?;
                if m > 3 {
                    return Err(Error::Invalid("intra_chroma_pred_mode > 3"));
                }
                chroma_mode = m as u8;
            }
        } else if !b_direct16 {
            let num_l0 = sh.num_ref_idx_l0_active_minus1 as usize + 1;
            let num_l1 = sh.num_ref_idx_l1_active_minus1 as usize + 1;
            let has_ref_l0 = sh.num_ref_idx_l0_active_minus1 > 0;
            let has_ref_l1 = sh.num_ref_idx_l1_active_minus1 > 0;
            // P sub-mb (sub_types Some, slice_type 0): one ref per 8x8.
            if let Some(st) = sub_types {
                if slice_type == 0 {
                    // P sub_mb_type, Table 7-17. One ref_idx_l0 per 8x8.
                    let mut refs = [0i8; 4];
                    for s in 0..4 {
                        refs[s] = read_ref_idx(r, has_ref_l0 && !p8x8ref0, num_l0)?;
                    }
                    for s in 0..4usize {
                        let sx = mb_px + (s % 2) * 8;
                        let sy = mb_py + (s / 2) * 8;
                        let (w, h) = match st[s] {
                            0 => (8, 8),
                            1 => (8, 4),
                            2 => (4, 8),
                            _ => (4, 4),
                        };
                        for mut part in sub_partitions(sx, sy, w, h, true, false) {
                            let mvd_x = r.se()?;
                            let mvd_y = r.se()?;
                            let mvp = mvp_list(cur, &cells, mb_x, mb_y, slice_id, &part, refs[s], 0);
                            part.ref0 = refs[s];
                            part.mv0 = [mvp[0].saturating_add(mvd_x), mvp[1].saturating_add(mvd_y)];
                            store_cells(&mut cells, &part, mb_px, mb_py);
                            partitions.push(part);
                        }
                    }
                } else {
                    // B_8x8 (mb_type 22): per-sub-macroblock sub_mb_type was
                    // read in the mb_type arm (sub_types). Per 7.3.5.2 the
                    // syntax reads ALL ref_idx_l0 (mbPartIdx 0..3), then ALL
                    // ref_idx_l1, then ALL mvd_l0 (per sub-partition), then
                    // ALL mvd_l1 -- not interleaved per sub-macroblock.
                    // First emit all partition descriptors.
                    let mut sub_recs: Vec<(u8, usize, usize)> = Vec::with_capacity(4);
                    for s in 0..4usize {
                        let stv = st[s];
                        let sx = mb_px + (s % 2) * 8;
                        let sy = mb_py + (s / 2) * 8;
                        let start = partitions.len();
                        if stv == 0 {
                            // B_Direct_8x8: partition descriptors only; motion
                            // resolved by resolve_direct after the syntax loop.
                            for part in direct_8x8_partitions(sx, sy) {
                                partitions.push(part);
                            }
                        } else {
                            let (use_l0, use_l1, n_parts, w, h) = match stv {
                                // Table 7-18: (use_l0, use_l1, n_sub_parts, w, h)
                                1 => (true, false, 1, 8, 8),
                                2 => (false, true, 1, 8, 8),
                                3 => (true, true, 1, 8, 8),
                                4 => (true, false, 2, 8, 4),
                                5 => (true, false, 2, 4, 8),
                                6 => (false, true, 2, 8, 4),
                                7 => (false, true, 2, 4, 8),
                                8 => (true, true, 2, 8, 4),
                                9 => (true, true, 2, 4, 8),
                                10 => (true, false, 4, 4, 4),
                                11 => (false, true, 4, 4, 4),
                                12 => (true, true, 4, 4, 4),
                                _ => unreachable!(),
                            };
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
                                let mut part = mk(px, py, w, h);
                                part.use_l0 = use_l0;
                                part.use_l1 = use_l1;
                                partitions.push(part);
                            }
                        }
                        sub_recs.push((stv, start, partitions.len()));
                    }
                    // B_Direct_8x8 sub-macroblocks have no mvd syntax, but
                    // their derived motion is visible to the motion-vector
                    // prediction of later sub-macroblock partitions in the
                    // same macroblock (8.4.1.3.2). Resolve them and publish
                    // them in the provisional cell map before reading mvd.
                    if sub_recs.iter().any(|&(stv, _, _)| stv == 0) {
                        resolve_direct(
                            cur,
                            sh,
                            slice_id,
                            mb_idx,
                            mb_px,
                            mb_py,
                            &mut partitions,
                        )?;
                        for p in partitions.iter() {
                            if p.direct {
                                store_cells(&mut cells, p, mb_px, mb_py);
                            }
                        }
                    }
                    // ref_idx_l0: one per non-direct sub-macroblock whose
                    // SubMbPredMode != Pred_L1 (i.e. use_l0).
                    for &(stv, start, end) in &sub_recs {
                        if stv == 0 || !partitions[start].use_l0 {
                            continue;
                        }
                        let rv = read_ref_idx(r, has_ref_l0, num_l0)?;
                        for i in start..end {
                            partitions[i].ref0 = rv;
                        }
                    }
                    // ref_idx_l1: SubMbPredMode != Pred_L0 (use_l1).
                    for &(stv, start, end) in &sub_recs {
                        if stv == 0 || !partitions[start].use_l1 {
                            continue;
                        }
                        let rv = read_ref_idx(r, has_ref_l1, num_l1)?;
                        for i in start..end {
                            partitions[i].ref1 = rv;
                        }
                    }
                    // mvd_l0: SubMbPredMode != Pred_L1 (use_l0), per
                    // sub-partition.
                    for &(stv, start, end) in &sub_recs {
                        if stv == 0 || !partitions[start].use_l0 {
                            continue;
                        }
                        for i in start..end {
                            let mvd_x = r.se()?;
                            let mvd_y = r.se()?;
                            let mvp = mvp_list(cur, &cells, mb_x, mb_y, slice_id, &partitions[i], partitions[i].ref0, 0);
                            partitions[i].mv0 = [mvp[0].saturating_add(mvd_x), mvp[1].saturating_add(mvd_y)];
                            store_cell_list(&mut cells, &partitions[i], mb_px, mb_py, 0);
                        }
                    }
                    // mvd_l1: SubMbPredMode != Pred_L0 (use_l1).
                    for &(stv, start, end) in &sub_recs {
                        if stv == 0 || !partitions[start].use_l1 {
                            continue;
                        }
                        for i in start..end {
                            let mvd_x = r.se()?;
                            let mvd_y = r.se()?;
                            let mvp = mvp_list(cur, &cells, mb_x, mb_y, slice_id, &partitions[i], partitions[i].ref1, 1);
                            partitions[i].mv1 = [mvp[0].saturating_add(mvd_x), mvp[1].saturating_add(mvd_y)];
                            store_cell_list(&mut cells, &partitions[i], mb_px, mb_py, 1);
                        }
                    }
                }
            } else {
                // Inter macroblock without sub-partitions: single or two
                // partitions. 7.3.5.1 order: ref_idx_l0 per non-Pred_L1
                // partition, ref_idx_l1 per non-Pred_L0, mvd_l0, mvd_l1.
                let nparts = partitions.len();
                let present_l0 = has_ref_l0 && partitions.iter().any(|p| p.use_l0);
                let present_l1 = has_ref_l1 && partitions.iter().any(|p| p.use_l1);
                // Read ref_idx_l0 for non-Pred_L1 (Pred_L0 or Bi).
                for i in 0..nparts {
                    if partitions[i].use_l0 {
                        partitions[i].ref0 = read_ref_idx(r, present_l0, num_l0)?;
                    }
                }
                // Read ref_idx_l1 for non-Pred_L0 (Pred_L1 or Bi).
                for i in 0..nparts {
                    if partitions[i].use_l1 {
                        partitions[i].ref1 = read_ref_idx(r, present_l1, num_l1)?;
                    }
                }
                // mvd_l0 for non-Pred_L1.
                for i in 0..nparts {
                    if partitions[i].use_l0 {
                        let mvd_x = r.se()?;
                        let mvd_y = r.se()?;
                        let mvp = mvp_list(cur, &cells, mb_x, mb_y, slice_id, &partitions[i], partitions[i].ref0, 0);
                        partitions[i].mv0 = [mvp[0].saturating_add(mvd_x), mvp[1].saturating_add(mvd_y)];
                        store_cells(&mut cells, &partitions[i], mb_px, mb_py);
                    }
                }
                // mvd_l1 for non-Pred_L0.
                for i in 0..nparts {
                    if partitions[i].use_l1 {
                        let mvd_x = r.se()?;
                        let mvd_y = r.se()?;
                        let mvp = mvp_list(cur, &cells, mb_x, mb_y, slice_id, &partitions[i], partitions[i].ref1, 1);
                        partitions[i].mv1 = [mvp[0].saturating_add(mvd_x), mvp[1].saturating_add(mvd_y)];
                        store_cells(&mut cells, &partitions[i], mb_px, mb_py);
                    }
                }
            }
        }
        // For direct macroblocks (B_Direct_16x16, B_Skip reconstructed as
        // single-partition, or B_8x8 with some B_Direct_8x8 sub-blocks),
        // derive motion vectors from the co-located picture per 8.4.1.2.
        // No ref_idx or mvd syntax is read for purely-direct partitions.
        if b_direct16 || (sub_types.is_some() && slice_type == 1 && partitions.iter().any(|p| p.direct)) {
            resolve_direct(cur, sh, slice_id, mb_idx, mb_px, mb_py, &mut partitions)?;
        }
    }
    info.chroma_intra_mode = chroma_mode;

    // --- coded_block_pattern (7.3.5, Table 9-4(a)) ---
    let is_intra16 = intra16.is_some();
    let cbp_luma_pattern: u8;
    let cbp_chroma: u8;
    if is_intra16 {
        cbp_chroma = intra16_cbp_chroma;
        cbp_luma_pattern = if intra16_luma_cbp { 15 } else { 0 };
    } else {
        let code_num = r.ue()? as usize;
        let cbp = tables::coded_block_pattern_table94(code_num, is_intra)?;
        cbp_luma_pattern = cbp & 15;
        cbp_chroma = cbp >> 4;
    }
    info.cbp_chroma = cbp_chroma;
    let mut cbp_luma = [false; 16];
    for by in 0..4usize {
        for bx in 0..4usize {
            let i8x8 = (by / 2) * 2 + (bx / 2);
            cbp_luma[by * 4 + bx] = (cbp_luma_pattern >> i8x8) & 1 != 0;
        }
    }
    info.cbp_luma = cbp_luma;
    // 7.3.5: transform_size_8x8_flag for inter macroblocks follows
    // coded_block_pattern when coded_block_pattern luma is non-zero.
    if !is_intra && cbp_luma_pattern != 0 {
        let transform_8x8_mode = dec.current().map(|c| c.pps.transform_8x8_mode_flag).unwrap_or(false);
        if transform_8x8_mode
            && no_sub_part_less_than_8x8
            && (!b_direct16 || direct_8x8_inference)
        {
            transform_8x8_flag = r.flag()?;
        }
    }
    info.transform_8x8 = transform_8x8_flag;

    // --- mb_qp_delta (7.4.5, wrapped modulo 52) ---
    let mut mb_qp = *prev_qp;
    if cbp_luma_pattern != 0 || cbp_chroma != 0 || is_intra16 {
        let delta = r.se()?;
        let q = ((*prev_qp as i64 + delta as i64) % 52 + 52) % 52;
        mb_qp = q as i32;
    }
    *prev_qp = mb_qp;
    info.qp = mb_qp;
    let qpc = {
        let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
        [
            chroma_qp(mb_qp, cur.pps.chroma_qp_index_offset),
            chroma_qp(mb_qp, cur.pps.second_chroma_qp_index_offset),
        ]
    };

    // --- Residual (7.3.5.3) ---
    let mut luma_levels: Vec<[i32; 16]> = vec![[0; 16]; 16];
    let mut luma8x8_levels: [[i32; 64]; 4] = [[0; 64]; 4];
    let mut chroma_ac_levels: Vec<[[i32; 16]; 4]> = vec![[[0; 16]; 4]; 2];
    let mut luma_dc_levels: [i32; 16] = [0; 16];
    let mut chroma_dc_levels: [[i32; 4]; 2] = [[0; 4]; 2];
    let mut coded_in_mb = [false; 16];
    let mut tc_in_mb = [0u8; 16];
    let mut chroma_coded_in_mb = [[false; 4]; 2];
    let mut chroma_tc_in_mb = [[0u8; 4]; 2];
    let scan_ac = ac_scan();
    {
        let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
        // residual_luma: Intra16x16DCLevel first, then the luma blocks.
        if is_intra16 {
            let nc = nc_luma_block(cur, mb_idx, 0, 0, slice_id, &coded_in_mb, &tc_in_mb);
            let (dc, _total) = parse_residual_block(r, nc, 16, &ZIGZAG_4X4)?;
            luma_dc_levels.copy_from_slice(&dc[..16]);
        }
        if transform_8x8_flag {
            // 7.3.5.3.1 CAVLC 8x8: per 8x8 block, four 4x4-list groups
            // (maxNumCoeff 16) each holding every fourth coefficient of
            // the 8x8 scan: level8x8[i8x8][4*i + i4x4] = level4x4[..][i].
            for i8x8 in 0..4usize {
                if cbp_luma_pattern & (1 << i8x8) == 0 {
                    continue;
                }
                let mut level_scan = [0i32; 64];
                let mut any8 = false;
                for i4x4 in 0..4usize {
                    let k = i8x8 * 4 + i4x4; // luma4x4BlkIdx
                    let (bx, by) = blk4_xy(k);
                    let blk = by * 4 + bx;
                    let nc = nc_luma_block(cur, mb_idx, bx, by, slice_id, &coded_in_mb, &tc_in_mb);
                    // Identity scan keeps the levels in 4x4 scan order.
                    let (levels, total) = parse_residual_block(r, nc, 16, &RASTER_4X4)?;
                    let any = total != 0;
                    any8 |= any;
                    coded_in_mb[blk] = any;
                    tc_in_mb[blk] = total;
                    info.tc_luma[blk] = total;
                    for i in 0..16usize {
                        level_scan[4 * i + i4x4] = levels[i];
                    }
                }
                for i4x4 in 0..4usize {
                    let (bx, by) = blk4_xy(i8x8 * 4 + i4x4);
                    info.coeff_luma[by * 4 + bx] = any8;
                }
                // 8.5.7 inverse 8x8 zig-zag scan (LumaLevel8x8 -> c).
                let mut raster = [0i32; 64];
                for idx in 0..64usize {
                    raster[ZIGZAG_8X8[idx]] = level_scan[idx];
                }
                luma8x8_levels[i8x8] = raster;
            }
        } else {
        // 6.4.3 inverse 4x4 luma block scanning order: 8x8 raster, then
        // 4x4 raster inside each 8x8.
        for k in 0..16usize {
            let i8x8 = k / 4;
            let i4x4 = k % 4;
            let bx = (i8x8 % 2) * 2 + (i4x4 % 2);
            let by = (i8x8 / 2) * 2 + (i4x4 / 2);
            let blk = by * 4 + bx;
            if !cbp_luma[blk] {
                continue;
            }
            let nc = nc_luma_block(cur, mb_idx, bx, by, slice_id, &coded_in_mb, &tc_in_mb);
            let (levels, total) = if is_intra16 {
                parse_residual_block(r, nc, 15, &scan_ac)?
            } else {
                parse_residual_block(r, nc, 16, &ZIGZAG_4X4)?
            };
            let any = total != 0;
            coded_in_mb[blk] = any;
            tc_in_mb[blk] = total;
            info.coeff_luma[blk] = any;
            info.tc_luma[blk] = total;
            luma_levels[blk].copy_from_slice(&levels);
        }
        }
        // Chroma DC for both components when CodedBlockPatternChroma != 0.
        if cbp_chroma != 0 {
            for comp in 0..2 {
                let (dc, _total) = parse_residual_block(r, -1, 4, &RASTER_4X4[..4])?;
                chroma_dc_levels[comp].copy_from_slice(&dc[..4]);
            }
        }
        // Chroma AC when CodedBlockPatternChroma == 2: per component, 2x2.
        if cbp_chroma == 2 {
            for comp in 0..2 {
                for blk in 0..4usize {
                    let by = blk / 2;
                    let bx = blk % 2;
                    let nc = nc_chroma_block(
                        cur,
                        mb_idx,
                        comp,
                        bx,
                        by,
                        slice_id,
                        &chroma_coded_in_mb,
                        &chroma_tc_in_mb,
                    );
                    let (levels, total) = parse_residual_block(r, nc, 15, &scan_ac)?;
                    chroma_coded_in_mb[comp][blk] = total != 0;
                    chroma_tc_in_mb[comp][blk] = total;
                    info.tc_chroma[comp][blk] = total;
                    chroma_ac_levels[comp][blk].copy_from_slice(&levels);
                }
            }
        }
    }
    // Per-luma-cell chroma non-zero flags (deblocking): a chroma 4x4 block
    // covers a 2x2 group of luma 4x4 cells; it is non-zero when either
    // component has AC levels or the component's DC block is non-zero.
    {
        let mut comp_nz = [[false; 4]; 2];
        for comp in 0..2 {
            let dc_nz = chroma_dc_levels[comp].iter().any(|&v| v != 0);
            for blk in 0..4 {
                comp_nz[comp][blk] = dc_nz || chroma_tc_in_mb[comp][blk] != 0;
            }
        }
        for blk in 0..4usize {
            let cx = blk % 2;
            let cy = blk / 2;
            if comp_nz[0][blk] || comp_nz[1][blk] {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let cell = (cy * 2 + dy) * 4 + (cx * 2 + dx);
                        info.coeff_chroma[cell] = true;
                    }
                }
            }
        }
    }

    // --- Reconstruction ---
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
            is_intra16,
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
        for part in &partitions {
            let px0 = (part.x - mb_px) / 4;
            let py0 = (part.y - mb_py) / 4;
            let pw = part.w / 4;
            let ph = part.h / 4;
            for cy in py0..py0 + ph {
                for cx in px0..px0 + pw {
                    info.motion[cy * 4 + cx] = CellMotion {
                        mv0: part.mv0,
                        mv1: part.mv1,
                        ref0: part.ref0,
                        ref1: part.ref1,
                        used0: part.use_l0,
                        used1: part.use_l1,
                    };
                }
            }
        }
    }
    info.decoded = true;
    cur.mb_infos[mb_idx] = info;
    Ok(())
}

/// Constituent partitions for an 8x8 sub-block of shape (w,h) with the
/// given list usage, in raster order of the sub-partitions.
pub(crate) fn sub_partitions(x: usize, y: usize, w: usize, h: usize, use_l0: bool, use_l1: bool) -> Vec<Partition> {
    let mk = |px, py, pw, ph| Partition { x: px, y: py, w: pw, h: ph, use_l0, use_l1, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: -1, ref1: -1 };
    match (w, h) {
        (8, 8) => vec![mk(x, y, 8, 8)],
        (8, 4) => vec![mk(x, y, 8, 4), mk(x, y + 4, 8, 4)],
        (4, 8) => vec![mk(x, y, 4, 8), mk(x + 4, y, 4, 8)],
        (4, 4) => vec![mk(x, y, 4, 4), mk(x + 4, y, 4, 4), mk(x, y + 4, 4, 4), mk(x + 4, y + 4, 4, 4)],
        _ => vec![mk(x, y, w, h)],
    }
}

pub(crate) fn min_positive(x: i8, y: i8) -> i8 {
    if x >= 0 && y >= 0 {
        x.min(y)
    } else {
        x.max(y)
    }
}

/// Upper-left luma location of 4x4 block `idx` within a macroblock (6.4.3).
pub(crate) fn luma4x4_origin(idx: usize) -> (usize, usize) {
    let i8x8 = idx / 4;
    let i4 = idx % 4;
    (
        (i8x8 % 2) * 8 + (i4 % 2) * 4,
        (i8x8 / 2) * 8 + (i4 / 2) * 4,
    )
}

/// Co-located motion of the partition containing (x_col, y_col) in
/// macroblock `mb_idx` of `col_pic` (8.4.1.2.1). Returns (mv, refIdx,
/// used_list0); an intra or unavailable co-located partition yields
/// refIdx = -1.
fn col_motion_at(
    col_pic: &Picture,
    mb_idx: usize,
    x_col: usize,
    y_col: usize,
) -> ([i32; 2], i8, bool) {
    let info = match col_pic.mb_infos.get(mb_idx) {
        Some(i) => i,
        None => return ([0, 0], -1, false),
    };
    if info.intra {
        return ([0, 0], -1, false);
    }
    let cell = ((y_col % 16) / 4) * 4 + (x_col % 16) / 4;
    let m = info.motion[cell];
    if m.used0 {
        (m.mv0, m.ref0, true)
    } else if m.used1 {
        (m.mv1, m.ref1, false)
    } else {
        ([0, 0], -1, false)
    }
}

pub(crate) fn resolve_direct(
    cur: &CurrentPicture,
    sh: &SliceHeader,
    slice_id: u32,
    mb_idx: usize,
    mb_px: usize,
    mb_py: usize,
    partitions: &mut [Partition],
) -> Result<()> {
    let col_pic = match cur.ref_lists[1].first() {
        Some(p) => p.clone(),
        None => {
            for part in partitions.iter_mut() {
                if part.direct {
                    part.mv0 = [0, 0];
                    part.mv1 = [0, 0];
                    part.ref0 = 0;
                    part.ref1 = 0;
                    part.use_l0 = true;
                    part.use_l1 = true;
                }
            }
            return Ok(());
        }
    };
    let (mb_x, mb_y) = (mb_px / 16, mb_py / 16);
    if sh.direct_spatial_mv_pred_flag {
        // 8.4.1.2.2: reference indices and directZeroPredictionFlag come
        // from the current picture's neighbours of partition 0/0 of the
        // macroblock; identical for every direct partition.
        let empty: CellMap = [None; 16];
        let x = mb_px as isize;
        let y = mb_py as isize;
        let a0 = neighbour_list(cur, &empty, mb_x, mb_y, slice_id, x - 1, y, 0);
        let b0 = neighbour_list(cur, &empty, mb_x, mb_y, slice_id, x, y - 1, 0);
        let mut c0 = neighbour_list(cur, &empty, mb_x, mb_y, slice_id, x + 16, y - 1, 0);
        if !c0.available {
            c0 = neighbour_list(cur, &empty, mb_x, mb_y, slice_id, x - 1, y - 1, 0);
        }
        let a1 = neighbour_list(cur, &empty, mb_x, mb_y, slice_id, x - 1, y, 1);
        let b1 = neighbour_list(cur, &empty, mb_x, mb_y, slice_id, x, y - 1, 1);
        let mut c1 = neighbour_list(cur, &empty, mb_x, mb_y, slice_id, x + 16, y - 1, 1);
        if !c1.available {
            c1 = neighbour_list(cur, &empty, mb_x, mb_y, slice_id, x - 1, y - 1, 1);
        }
        let mut ref_l0 = min_positive(a0.ref_idx, min_positive(b0.ref_idx, c0.ref_idx));
        let mut ref_l1 = min_positive(a1.ref_idx, min_positive(b1.ref_idx, c1.ref_idx));
        let mut direct_zero = false;
        if ref_l0 < 0 && ref_l1 < 0 {
            ref_l0 = 0;
            ref_l1 = 0;
            direct_zero = true;
        }
        let whole = Partition {
            x: mb_px,
            y: mb_py,
            w: 16,
            h: 16,
            use_l0: true,
            use_l1: false,
            direct: false,
            mv0: [0, 0],
            mv1: [0, 0],
            ref0: 0,
            ref1: -1,
        };
        let col_lt0 = cur.ref_long_term[1].first().copied().unwrap_or(true);
        for part in partitions.iter_mut() {
            if !part.direct {
                continue;
            }
            let rel_x = part.x - mb_px;
            let rel_y = part.y - mb_py;
            let mb_part_idx = (rel_y / 8) * 2 + rel_x / 8;
            let sub_mb_part_idx = ((rel_y % 8) / 4) * 2 + (rel_x % 8) / 4;
            let blk_idx = if cur.sps.direct_8x8_inference_flag {
                5 * mb_part_idx
            } else {
                4 * mb_part_idx + sub_mb_part_idx
            };
            let (x_col, y_col) = luma4x4_origin(blk_idx);
            let (mv_col, ref_col, _) = col_motion_at(&col_pic, mb_idx, x_col, y_col);
            let col_zero = !col_lt0
                && ref_col == 0
                && mv_col[0].abs() <= 1
                && mv_col[1].abs() <= 1;
            let mv_l0 = if direct_zero || ref_l0 < 0 || (ref_l0 == 0 && col_zero) {
                [0, 0]
            } else {
                mvp_list(cur, &empty, mb_x, mb_y, slice_id, &whole, ref_l0, 0)
            };
            let mv_l1 = if direct_zero || ref_l1 < 0 || (ref_l1 == 0 && col_zero) {
                [0, 0]
            } else {
                mvp_list(cur, &empty, mb_x, mb_y, slice_id, &whole, ref_l1, 1)
            };
            part.use_l0 = ref_l0 >= 0;
            part.use_l1 = ref_l1 >= 0;
            part.ref0 = if part.use_l0 { ref_l0 } else { -1 };
            part.ref1 = if part.use_l1 { ref_l1 } else { -1 };
            part.mv0 = if part.use_l0 { mv_l0 } else { [0, 0] };
            part.mv1 = if part.use_l1 { mv_l1 } else { [0, 0] };
        }
    } else {
        // 8.4.1.2.3 temporal direct prediction.
        for part in partitions.iter_mut() {
            if !part.direct {
                continue;
            }
            let rel_x = part.x - mb_px;
            let rel_y = part.y - mb_py;
            let mb_part_idx = (rel_y / 8) * 2 + rel_x / 8;
            let sub_mb_part_idx = ((rel_y % 8) / 4) * 2 + (rel_x % 8) / 4;
            let blk_idx = if cur.sps.direct_8x8_inference_flag {
                5 * mb_part_idx
            } else {
                4 * mb_part_idx + sub_mb_part_idx
            };
            let (x_col, y_col) = luma4x4_origin(blk_idx);
            let (mv_col, ref_col, col_used0) = col_motion_at(&col_pic, mb_idx, x_col, y_col);
            let col_ref_poc = if col_used0 {
                col_pic.ref_poc_l0.get(ref_col as usize).copied()
            } else {
                col_pic.ref_poc_l1.get(ref_col as usize).copied()
            };
            let col_poc = col_ref_poc.unwrap_or(0);
            // refIdxL0 = MapColToList0(refIdxCol): find the co-located
            // reference's POC in the current list 0.
            let ref_l0: i8 = cur.ref_pocs[0]
                .iter()
                .position(|&p| p == col_poc)
                .unwrap_or(0) as i8;
            // refIdxL1 = 0 per spec 8-192 (temporal direct mode).
            let ref_l1: i8 = 0;
            let pic0 = match cur.ref_lists[0].get(ref_l0 as usize) {
                Some(p) => p.clone(),
                None => {
                    return Err(Error::Invalid(
                        "temporal direct reference index out of range",
                    ))
                }
            };
            // pic1 = RefPicList1[0] per spec 8.4.1.2.3 (frame macroblock case).
            let pic1 = cur.ref_lists[1]
                .first()
                .cloned()
                .unwrap_or_else(|| pic0.clone());
            let lt0 = cur
                .ref_long_term[0]
                .get(ref_l0 as usize)
                .copied()
                .unwrap_or(false);
            let diff = pic1.poc - pic0.poc;
            let (mv_l0, mv_l1) = if lt0 || diff == 0 {
                (mv_col, [0, 0])
            } else {
                let td = diff.clamp(-128, 127);
                let tb = (cur.poc - pic0.poc).clamp(-128, 127);
                let tx = (16384 + (td / 2).abs()) / td;
                let dsf = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
                let m0 = [
                    (dsf * mv_col[0] + 128) >> 8,
                    (dsf * mv_col[1] + 128) >> 8,
                ];
                let m1 = [m0[0] - mv_col[0], m0[1] - mv_col[1]];
                (m0, m1)
            };
            part.use_l0 = true;
            part.use_l1 = true;
            part.ref0 = ref_l0;
            part.ref1 = ref_l1;
            part.mv0 = mv_l0;
            part.mv1 = mv_l1;
        }
    }
    Ok(())
}

fn weighted_sample(sample: i32, w: &crate::decoder::PredWeight, flag: bool, denom: u32, is_chroma: usize) -> i32 {
    if !flag {
        return sample;
    }
    let (weight, offset) = if is_chroma == 0 {
        (w.luma_weight, w.luma_offset)
    } else {
        let c = is_chroma - 1;
        (w.chroma_weight[c], w.chroma_offset[c])
    };
    // Spec weighted prediction (8.4.3.1):
    //   pred = Clip( ((weight*sample + (1<<(denom-1))) >> denom) + offset )
    // The offset is added after the shift (not scaled by it), and the
    // rounding term is 1<<(denom-1). Default weights (weight=1<<denom,
    // offset=0) reproduce the sample exactly. For denom=0 there is no
    // shift or rounding term.
    if denom == 0 {
        return (weight * sample + offset).clamp(0, 255);
    }
    let round = 1i32 << (denom - 1);
    (((weight * sample + round) >> denom) + offset).clamp(0, 255)
}

#[cfg(test)]
mod weighted_tests {
    use super::weighted_sample;
    use crate::decoder::PredWeight;

    #[test]
    fn default_weight_is_identity() {
        // weight = 1<<denom, offset 0 must reproduce every sample.
        for denom in 0..8u32 {
            let w = PredWeight {
                luma_flag: true,
                luma_weight: 1 << denom,
                luma_offset: 0,
                ..Default::default()
            };
            for s in [0, 1, 17, 96, 120, 128, 200, 255] {
                assert_eq!(weighted_sample(s, &w, true, denom, 0), s, "denom={denom} s={s}");
            }
        }
    }

    #[test]
    fn fade_weight_scales_toward_target() {
        // denom 7, weight 120/128 of full scale: 128 -> 120.
        let w = PredWeight {
            luma_flag: true,
            luma_weight: 120,
            luma_offset: 0,
            ..Default::default()
        };
        assert_eq!(weighted_sample(128, &w, true, 7, 0), 120);
        // denom 0 with weight 1 is also identity.
        let w0 = PredWeight {
            luma_flag: true,
            luma_weight: 1,
            luma_offset: 0,
            ..Default::default()
        };
        assert_eq!(weighted_sample(120, &w0, true, 0, 0), 120);
        // No flag: sample unchanged regardless of table contents.
        assert_eq!(weighted_sample(120, &w, false, 7, 0), 120);
    }
}

pub(crate) fn reconstruct_intra(
    __cur: &mut CurrentPicture,
    __mb_idx: usize,
    __slice_id: u32,
    __info: &mut MbInfo,
    __is_intra16: bool,
    __intra16_pred: u8,
    __intra4_modes: &[u8; 16],
    __intra8_modes: &[u8; 4],
    __transform_8x8: bool,
    __chroma_mode: u8,
    __qp: i32,
    __chroma_qp: [i32; 2],
    __luma_levels: &[[i32; 16]],
    __luma8x8_levels: &[[i32; 64]; 4],
    __luma_dc_levels: &[i32; 16],
    __chroma_ac_levels: &[[[i32; 16]; 4]],
    __chroma_dc_levels: &[[i32; 4]; 2],
    __cbp_chroma: u8,
) -> Result<()> {
    reconstruct_intra_inner(__cur, __mb_idx, __slice_id, __info, __is_intra16, __intra16_pred, __intra4_modes, __intra8_modes, __transform_8x8, __chroma_mode, __qp, __chroma_qp, __luma_levels, __luma8x8_levels, __luma_dc_levels, __chroma_ac_levels, __chroma_dc_levels, __cbp_chroma)
}
#[allow(clippy::too_many_arguments)]
fn reconstruct_intra_inner(
    cur: &mut CurrentPicture,
    mb_idx: usize,
    slice_id: u32,
    _info: &mut MbInfo,
    is_intra16: bool,
    intra16_pred: u8,
    intra4_modes: &[u8; 16],
    intra8_modes: &[u8; 4],
    transform_8x8: bool,
    chroma_mode: u8,
    qp: i32,
    chroma_qp: [i32; 2],
    luma_levels: &[[i32; 16]],
    luma8x8_levels: &[[i32; 64]; 4],
    luma_dc_levels: &[i32; 16],
    chroma_ac_levels: &[[[i32; 16]; 4]],
    chroma_dc_levels: &[[i32; 4]; 2],
    _cbp_chroma: u8,
) -> Result<()> {
    let (mb_x, mb_y) = mb_xy(cur, mb_idx);
    let x0 = mb_x * 16;
    let y0 = mb_y * 16;
    let constrained = cur.pps.constrained_intra_pred_flag;
    if is_intra16 {
        let pred16 = {
            let ctx = IntraCtx::new(&cur.picture, &cur.mb_infos, cur.width_mbs, mb_x, mb_y, slice_id)
                .with_constrained(constrained);
            predict_luma_16(&ctx, x0, y0, intra16_pred)
        };
        // 8.5.10: the Intra_16x16 luma DC block is always parsed and scaled.
        let dc_y = intra16_luma_dc(luma_dc_levels, qp);
        for by in 0..4usize {
            for bx in 0..4usize {
                let blk = by * 4 + bx;
                let mut w = dequant_4x4(&luma_levels[blk], qp, true);
                w[0][0] = dc_y[by][bx];
                let residual = inverse_transform_4x4(&w);
                for yy in 0..4 {
                    for xx in 0..4 {
                        let p = pred16[(by * 4 + yy) * 16 + (bx * 4 + xx)] as i32;
                        cur.picture
                            .y
                            .set(x0 + bx * 4 + xx, y0 + by * 4 + yy, clip_sample(p + residual[yy][xx]));
                    }
                }
            }
        }
    } else if transform_8x8 {
        // Intra_8x8: four 8x8 blocks in luma8x8BlkIdx = 0..3 decoding
        // order; each block is predicted (8.3.2.2), inverse transformed
        // (8.5.3) and constructed before the next block (8.3.2).
        let mut mask: u16 = 0;
        for k in 0..4usize {
            let xo = (k % 2) * 8;
            let yo = (k / 2) * 8;
            let pred = {
                let ctx = IntraCtx::new(&cur.picture, &cur.mb_infos, cur.width_mbs, mb_x, mb_y, slice_id)
                    .with_constrained(constrained)
                    .with_cur_decoded(mask);
                predict_luma_8x8(&ctx, x0 + xo, y0 + yo, intra8_modes[k])
            };
            let w = dequant_8x8(&luma8x8_levels[k], qp);
            let residual = inverse_transform_8x8(&w);
            for yy in 0..8 {
                for xx in 0..8 {
                    let p = pred[yy * 8 + xx] as i32;
                    cur.picture
                        .y
                        .set(x0 + xo + xx, y0 + yo + yy, clip_sample(p + residual[yy][xx]));
                }
            }
            mask |= 0xFu16 << (k * 4);
        }
    } else {
        // Intra_4x4: each 4x4 block is predicted (8.3.1.2) and
        // reconstructed in the 6.4.3 inverse scan order, so later blocks
        // can use earlier blocks of the same macroblock.
        let mut mask: u16 = 0;
        for k in 0..16usize {
            let (bx, by) = blk4_xy(k);
            let blk = by * 4 + bx;
            let pred = {
                let ctx = IntraCtx::new(&cur.picture, &cur.mb_infos, cur.width_mbs, mb_x, mb_y, slice_id)
                    .with_constrained(constrained)
                    .with_cur_decoded(mask);
                predict_luma_4x4(&ctx, x0 + bx * 4, y0 + by * 4, intra4_modes[k])
            };
            let w = dequant_4x4(&luma_levels[blk], qp, false);
            let residual = inverse_transform_4x4(&w);
            for yy in 0..4 {
                for xx in 0..4 {
                    let p = pred[yy * 4 + xx] as i32;
                    cur.picture
                        .y
                        .set(x0 + bx * 4 + xx, y0 + by * 4 + yy, clip_sample(p + residual[yy][xx]));
                }
            }
            mask |= 1u16 << k;
        }
    }
    if cur.sps.chroma_format_idc == 1 {
        for comp in 1..3usize {
            let ci = comp - 1;
            let pred = {
                let ctx = IntraCtx::new(&cur.picture, &cur.mb_infos, cur.width_mbs, mb_x, mb_y, slice_id)
                    .with_constrained(constrained);
                predict_chroma(&ctx, comp, mb_x * 8, mb_y * 8, chroma_mode)
            };
            let dc = chroma_dc_420(&chroma_dc_levels[ci], chroma_qp[ci]);
            for by in 0..2usize {
                for bx in 0..2usize {
                    let blk = by * 2 + bx;
                    let mut w = dequant_4x4(&chroma_ac_levels[ci][blk], chroma_qp[ci], true);
                    w[0][0] = dc[blk];
                    let residual = inverse_transform_4x4(&w);
                    for yy in 0..4 {
                        for xx in 0..4 {
                            let p = pred[(by * 4 + yy) * 8 + (bx * 4 + xx)] as i32;
                            cur.picture.plane_mut(comp).set(
                                mb_x * 8 + bx * 4 + xx,
                                mb_y * 8 + by * 4 + yy,
                                clip_sample(p + residual[yy][xx]),
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Motion compensation of the partitions of one inter macroblock into
/// `cur.picture`, replacing the existing plane samples.  Shared by the
/// regular reconstruction path and the skip fast path.
fn inter_motion_compensation(
    cur: &mut CurrentPicture,
    sh: &SliceHeader,
    partitions: &[Partition],
) -> Result<()> {
    // Weighted-prediction mode selection per 8.4.3:
    // explicit = weighted_pred_flag (P) / weighted_bipred_idc==1 (B);
    // implicit = weighted_bipred_idc==2 and both lists used.
    // Note: weighted_bipred_idc=0 uses default bipred (8-273).
    let explicit_mode = sh.slice_type == 1 && cur.pps.weighted_bipred_idc == 1
        || sh.slice_type != 1 && cur.pps.weighted_pred_flag;
    let implicit_mode = sh.slice_type == 1 && cur.pps.weighted_bipred_idc == 2;
    // Motion compensation: write predictions directly into the picture planes.
    for part in partitions {
        let mut lists = [None::<(usize, [i32; 2], i8)>; 2];
        let mut n = 0usize;
        if part.use_l0 {
            lists[n] = Some((0, part.mv0, part.ref0));
            n += 1;
        }
        if part.use_l1 {
            lists[n] = Some((1, part.mv1, part.ref1));
            n += 1;
        }
        if n == 0 {
            lists[0] = Some((0, [0, 0], 0));
            n = 1;
        }
        let both = part.use_l0 && part.use_l1;
        // Implicit-mode weights (8-282/8-283), derived once per partition.
        let mut imp_w0 = 32i32;
        let mut imp_w1 = 32i32;
        if implicit_mode && both && part.ref0 >= 0 && part.ref1 >= 0 {
            let pic0 = cur.ref_lists[0].get(part.ref0 as usize);
            let pic1 = cur.ref_lists[1].get(part.ref1 as usize);
            if let (Some(p0), Some(p1)) = (pic0, pic1) {
                let lt0 = cur.ref_long_term[0]
                    .get(part.ref0 as usize)
                    .copied()
                    .unwrap_or(false);
                let lt1 = cur.ref_long_term[1]
                    .get(part.ref1 as usize)
                    .copied()
                    .unwrap_or(false);
                let diff = p1.poc - p0.poc;
                if lt0 || lt1 || diff == 0 {
                    // (8-280/8-281): both weights 32 for equal-POC or long-term.
                    imp_w0 = 32;
                    imp_w1 = 32;
                } else {
                    // (8-282/8-283): w0 = 64 - dsf, w1 = dsf where dsf =
                    // DistScaleFactor >> 2, DistScaleFactor per (8-198/8-201/
                    // 8-202/8-197).
                    let td = diff.clamp(-128, 127);
                    let tb = (cur.poc - p0.poc).clamp(-128, 127);
                    let tx = (16384 + (td / 2).abs()) / td;
                    let dsf = (((tb * tx + 32) >> 6).clamp(-1024, 1023)) >> 2;
                    imp_w0 = 64 - dsf;
                    imp_w1 = dsf;
                }
            }
        }
        let px = part.x;
        let py = part.y;
        let cx = px / 2;
        let cy = py / 2;
        for idx in 0..n {
            let (list, mv, ref_idx) = lists[idx].unwrap();
            let rp: &Picture = match cur.ref_lists[list].get(ref_idx as usize) {
                Some(p) => p,
                None => return Err(Error::Invalid("reference index out of range")),
            };
            if idx == 0 {
                let yw = cur.picture.y.width;
                let yoff = py * yw + px;
                mc_luma_slice(
                    &rp.y,
                    px as i32,
                    py as i32,
                    part.w,
                    part.h,
                    mv[0],
                    mv[1],
                    &mut cur.picture.y.data_mut()[yoff..],
                    yw,
                );
                let uw = cur.picture.u.width;
                let uoff = cy * uw + cx;
                mc_chroma_slice(
                    &rp.u,
                    px as i32,
                    py as i32,
                    part.w,
                    part.h,
                    mv[0],
                    mv[1],
                    &mut cur.picture.u.data_mut()[uoff..],
                    uw,
                );
                let vw = cur.picture.v.width;
                let voff = cy * vw + cx;
                mc_chroma_slice(
                    &rp.v,
                    px as i32,
                    py as i32,
                    part.w,
                    part.h,
                    mv[0],
                    mv[1],
                    &mut cur.picture.v.data_mut()[voff..],
                    vw,
                );
                // Single-list explicit weighting (8-274).  With both lists
                // present, weighting is applied in the joint 8-276 combine
                // below instead.
                if n == 1 && explicit_mode {
                    let wtab = if list == 0 {
                        &sh.pred_weight_l0
                    } else {
                        &sh.pred_weight_l1
                    };
                    if let Some(w) = wtab.get(ref_idx as usize) {
                        weight_rect(
                            &mut cur.picture.y,
                            px,
                            py,
                            part.w,
                            part.h,
                            w,
                            w.luma_flag,
                            sh.luma_log2_weight_denom,
                            0,
                        );
                        weight_rect(
                            &mut cur.picture.u,
                            cx,
                            cy,
                            part.w / 2,
                            part.h / 2,
                            w,
                            w.chroma_flag,
                            sh.chroma_log2_weight_denom,
                            1,
                        );
                        weight_rect(
                            &mut cur.picture.v,
                            cx,
                            cy,
                            part.w / 2,
                            part.h / 2,
                            w,
                            w.chroma_flag,
                            sh.chroma_log2_weight_denom,
                            2,
                        );
                    }
                }
            } else {
                // Second list of a bipred partition: compensate into a
                // temporary block, then combine with list 0 in place.
                let mut tmp_l = [0u16; 256];
                mc_luma_slice(
                    &rp.y,
                    px as i32,
                    py as i32,
                    part.w,
                    part.h,
                    mv[0],
                    mv[1],
                    &mut tmp_l[..part.w * part.h],
                    part.w,
                );
                combine_bipred_luma(
                    &mut cur.picture.y,
                    px,
                    py,
                    part.w,
                    part.h,
                    &tmp_l,
                    part.w,
                    sh,
                    part,
                    explicit_mode,
                    implicit_mode,
                    imp_w0,
                    imp_w1,
                );
                let cw = part.w / 2;
                let ch = part.h / 2;
                let mut tmp_u = [0u16; 64];
                mc_chroma_slice(
                    &rp.u,
                    px as i32,
                    py as i32,
                    part.w,
                    part.h,
                    mv[0],
                    mv[1],
                    &mut tmp_u[..cw * ch],
                    cw,
                );
                combine_bipred_chroma(
                    &mut cur.picture.u,
                    cx,
                    cy,
                    cw,
                    ch,
                    &tmp_u,
                    cw,
                    sh,
                    part,
                    0,
                    explicit_mode,
                    imp_w0,
                    imp_w1,
                );
                let mut tmp_v = [0u16; 64];
                mc_chroma_slice(
                    &rp.v,
                    px as i32,
                    py as i32,
                    part.w,
                    part.h,
                    mv[0],
                    mv[1],
                    &mut tmp_v[..cw * ch],
                    cw,
                );
                combine_bipred_chroma(
                    &mut cur.picture.v,
                    cx,
                    cy,
                    cw,
                    ch,
                    &tmp_v,
                    cw,
                    sh,
                    part,
                    1,
                    explicit_mode,
                    imp_w0,
                    imp_w1,
                );
            }
        }
    }
    Ok(())
}

/// Skip-macroblock reconstruction: motion compensation plus marking the
/// metadata.  Skipped macroblocks have no residual.
fn reconstruct_inter_skip(
    cur: &mut CurrentPicture,
    sh: &SliceHeader,
    _mb_idx: usize,
    partitions: &[Partition],
    _qp: i32,
    _chroma_qp: [i32; 2],
) -> Result<()> {
    inter_motion_compensation(cur, sh, partitions)
}

pub(crate) fn reconstruct_inter(
    __cur: &mut CurrentPicture,
    __sh: &SliceHeader,
    __mb_idx: usize,
    __info: &mut MbInfo,
    __partitions: &[Partition],
    __qp: i32,
    __chroma_qp: [i32; 2],
    __luma_levels: &[[i32; 16]],
    __luma8x8_levels: &[[i32; 64]; 4],
    __chroma_ac_levels: &[[[i32; 16]; 4]],
    __chroma_dc_levels: &[[i32; 4]; 2],
    __cbp_chroma: u8,
    __cbp_luma_pattern: u8,
    __is_skip: bool,
) -> Result<()> {
    reconstruct_inter_inner(__cur, __sh, __mb_idx, __info, __partitions, __qp, __chroma_qp, __luma_levels, __luma8x8_levels, __chroma_ac_levels, __chroma_dc_levels, __cbp_chroma, __cbp_luma_pattern, __is_skip)
}
#[allow(clippy::too_many_arguments)]
fn reconstruct_inter_inner(
    cur: &mut CurrentPicture,
    sh: &SliceHeader,
    mb_idx: usize,
    info: &mut MbInfo,
    partitions: &[Partition],
    qp: i32,
    chroma_qp: [i32; 2],
    luma_levels: &[[i32; 16]],
    luma8x8_levels: &[[i32; 64]; 4],
    chroma_ac_levels: &[[[i32; 16]; 4]],
    chroma_dc_levels: &[[i32; 4]; 2],
    cbp_chroma: u8,
    cbp_luma_pattern: u8,
    _is_skip: bool,
) -> Result<()> {
    let (mb_x, mb_y) = mb_xy(cur, mb_idx);
    let x0 = mb_x * 16;
    let y0 = mb_y * 16;
    inter_motion_compensation(cur, sh, partitions)?;
    reconstruct_inter_residual(cur, info, mb_x, mb_y, x0, y0, qp, chroma_qp, luma_levels, luma8x8_levels, chroma_ac_levels, chroma_dc_levels, cbp_chroma, cbp_luma_pattern)
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_inter_residual(
    cur: &mut CurrentPicture,
    info: &mut MbInfo,
    mb_x: usize,
    mb_y: usize,
    x0: usize,
    y0: usize,
    qp: i32,
    chroma_qp: [i32; 2],
    luma_levels: &[[i32; 16]],
    luma8x8_levels: &[[i32; 64]; 4],
    chroma_ac_levels: &[[[i32; 16]; 4]],
    chroma_dc_levels: &[[i32; 4]; 2],
    cbp_chroma: u8,
    cbp_luma_pattern: u8,
) -> Result<()> {
    // Add residuals in place, only for coded blocks.
    if cbp_luma_pattern != 0 {
        if info.transform_8x8 {
            for i8x8 in 0..4usize {
                if cbp_luma_pattern & (1 << i8x8) == 0 {
                    continue;
                }
                let levels = &luma8x8_levels[i8x8];
                if levels.iter().all(|&v| v == 0) {
                    continue;
                }
                let w = dequant_8x8(levels, qp);
                let residual = inverse_transform_8x8(&w);
                let px0 = x0 + (i8x8 % 2) * 8;
                let py0 = y0 + (i8x8 / 2) * 8;
                let stride = cur.picture.y.width;
                let ydata = cur.picture.y.data_mut();
                for yy in 0..8usize {
                    let row = (py0 + yy) * stride + px0;
                    for xx in 0..8usize {
                        let v = ydata[row + xx] as i32 + residual[yy][xx];
                        ydata[row + xx] = clip_sample(v);
                    }
                }
            }
        } else {
            let stride = cur.picture.y.width;
            let ydata = cur.picture.y.data_mut();
            for blk in 0..16usize {
                let bx = blk % 4;
                let by = blk / 4;
                let i8x8 = (by / 2) * 2 + (bx / 2);
                if cbp_luma_pattern & (1 << i8x8) == 0 {
                    continue;
                }
                let levels = &luma_levels[blk];
                if levels.iter().all(|&v| v == 0) {
                    continue;
                }
                let w = dequant_4x4(levels, qp, false);
                let residual = inverse_transform_4x4(&w);
                let px0 = x0 + bx * 4;
                let py0 = y0 + by * 4;
                for yy in 0..4usize {
                    let row = (py0 + yy) * stride + px0;
                    for xx in 0..4usize {
                        let v = ydata[row + xx] as i32 + residual[yy][xx];
                        ydata[row + xx] = clip_sample(v);
                    }
                }
            }
        }
    }
    if cbp_chroma != 0 && cur.sps.chroma_format_idc == 1 {
        for comp in 0..2usize {
            let dc = chroma_dc_420(&chroma_dc_levels[comp], chroma_qp[comp]);
            let (plane, cbase_x, cbase_y) = if comp == 0 {
                (&mut cur.picture.u, mb_x * 8, mb_y * 8)
            } else {
                (&mut cur.picture.v, mb_x * 8, mb_y * 8)
            };
            let stride = plane.width;
            let cdata = plane.data_mut();
            for blk in 0..4usize {
                let bx = blk % 2;
                let by = blk / 2;
                let px0 = cbase_x + bx * 4;
                let py0 = cbase_y + by * 4;
                if cbp_chroma == 1 {
                    // DC-only: the 4x4 inverse transform of a DC-only block
                    // is the constant (dc + 32) >> 6.
                    if dc[blk] == 0 {
                        continue;
                    }
                    let r = (dc[blk] + 32) >> 6;
                    for yy in 0..4usize {
                        let row = (py0 + yy) * stride + px0;
                        for xx in 0..4usize {
                            let v = cdata[row + xx] as i32 + r;
                            cdata[row + xx] = clip_sample(v);
                        }
                    }
                } else {
                    if dc[blk] == 0
                        && chroma_ac_levels[comp][blk].iter().all(|&v| v == 0)
                    {
                        continue;
                    }
                    let mut w = dequant_4x4(&chroma_ac_levels[comp][blk], chroma_qp[comp], true);
                    w[0][0] = dc[blk];
                    let residual = inverse_transform_4x4(&w);
                    for yy in 0..4usize {
                        let row = (py0 + yy) * stride + px0;
                        for xx in 0..4usize {
                            let v = cdata[row + xx] as i32 + residual[yy][xx];
                            cdata[row + xx] = clip_sample(v);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[inline(always)]
fn clip1(v: i32) -> i32 {
    v.clamp(0, 255)
}

/// Apply explicit weighted prediction (8-274) in place to a rectangle.
#[allow(clippy::too_many_arguments)]
fn weight_rect(
    plane: &mut Plane,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    wtab: &crate::decoder::PredWeight,
    flag: bool,
    denom: u32,
    is_chroma: usize,
) {
    if !flag {
        return;
    }
    let stride = plane.width;
    let data = plane.data_mut();
    for yy in 0..h {
        let row = (y + yy) * stride + x;
        for xx in 0..w {
            let s = data[row + xx] as i32;
            data[row + xx] = weighted_sample(s, wtab, true, denom, is_chroma) as u16;
        }
    }
}

/// Joint bipred combine (8-276) for luma; `plane` holds raw list 0 and
/// `tmp` holds raw list 1.
#[allow(clippy::too_many_arguments)]
fn combine_bipred_luma(
    plane: &mut Plane,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    tmp: &[u16],
    tmp_stride: usize,
    sh: &SliceHeader,
    part: &Partition,
    explicit_mode: bool,
    implicit_mode: bool,
    imp_w0: i32,
    imp_w1: i32,
) {
    let stride = plane.width;
    let data = plane.data_mut();
    if explicit_mode {
        let logw = sh.luma_log2_weight_denom;
        let w0 = sh
            .pred_weight_l0
            .get(part.ref0 as usize)
            .map_or(1 << logw, |w| w.luma_weight) as i64;
        let w1 = sh
            .pred_weight_l1
            .get(part.ref1 as usize)
            .map_or(1 << logw, |w| w.luma_weight) as i64;
        let o0 = sh
            .pred_weight_l0
            .get(part.ref0 as usize)
            .map_or(0, |w| w.luma_offset);
        let o1 = sh
            .pred_weight_l1
            .get(part.ref1 as usize)
            .map_or(0, |w| w.luma_offset);
        let off = ((o0 + o1 + 1) >> 1) as i64;
        let two_pow = 1i64 << logw;
        for yy in 0..h {
            let row = (y + yy) * stride + x;
            let trow = yy * tmp_stride;
            for xx in 0..w {
                let p0 = data[row + xx] as i64;
                let p1 = tmp[trow + xx] as i64;
                let pred = ((p0 * w0 + p1 * w1 + (two_pow << 1)) >> (logw + 1)) + off;
                data[row + xx] = pred.clamp(0, 255) as u16;
            }
        }
    } else if implicit_mode {
        for yy in 0..h {
            let row = (y + yy) * stride + x;
            let trow = yy * tmp_stride;
            for xx in 0..w {
                let p0 = data[row + xx] as i64;
                let p1 = tmp[trow + xx] as i64;
                let pred = (p0 * imp_w0 as i64 + p1 * imp_w1 as i64 + 32) >> 6;
                data[row + xx] = pred.clamp(0, 255) as u16;
            }
        }
    } else {
        for yy in 0..h {
            let row = (y + yy) * stride + x;
            let trow = yy * tmp_stride;
            for xx in 0..w {
                let p0 = data[row + xx] as i64;
                let p1 = tmp[trow + xx] as i64;
                let pred = (p0 + p1 + 1) >> 1;
                data[row + xx] = pred.clamp(0, 255) as u16;
            }
        }
    }
}

/// Joint bipred combine (8-276) for one chroma component.
#[allow(clippy::too_many_arguments)]
fn combine_bipred_chroma(
    plane: &mut Plane,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    tmp: &[u16],
    tmp_stride: usize,
    sh: &SliceHeader,
    part: &Partition,
    comp: usize,
    explicit_mode: bool,
    imp_w0: i32,
    imp_w1: i32,
) {
    let stride = plane.width;
    let data = plane.data_mut();
    if explicit_mode {
        let logw = sh.chroma_log2_weight_denom;
        let w0 = sh
            .pred_weight_l0
            .get(part.ref0 as usize)
            .map_or(1 << logw, |w| w.chroma_weight[comp]) as i64;
        let w1 = sh
            .pred_weight_l1
            .get(part.ref1 as usize)
            .map_or(1 << logw, |w| w.chroma_weight[comp]) as i64;
        let o0 = sh
            .pred_weight_l0
            .get(part.ref0 as usize)
            .map_or(0, |w| w.chroma_offset[comp]);
        let o1 = sh
            .pred_weight_l1
            .get(part.ref1 as usize)
            .map_or(0, |w| w.chroma_offset[comp]);
        let off = ((o0 + o1 + 1) >> 1) as i64;
        let two_pow = 1i64 << logw;
        for yy in 0..h {
            let row = (y + yy) * stride + x;
            let trow = yy * tmp_stride;
            for xx in 0..w {
                let p0 = data[row + xx] as i64;
                let p1 = tmp[trow + xx] as i64;
                let pred = ((p0 * w0 + p1 * w1 + (two_pow << 1)) >> (logw + 1)) + off;
                data[row + xx] = pred.clamp(0, 255) as u16;
            }
        }
    } else {
        for yy in 0..h {
            let row = (y + yy) * stride + x;
            let trow = yy * tmp_stride;
            for xx in 0..w {
                let p0 = data[row + xx] as i64;
                let p1 = tmp[trow + xx] as i64;
                let pred = (p0 * imp_w0 as i64 + p1 * imp_w1 as i64 + 32) >> 6;
                data[row + xx] = pred.clamp(0, 255) as u16;
            }
        }
    }
}

/// Luma motion compensation. mv in quarter-pel units.
/// Implements 8.4.2.2.1: the 6-tap (1,-5,20,20,-5,1) half-pel filters
/// b (horizontal), h (vertical) and j (diagonal, computed from the
/// unrounded half-pel intermediates), Clip1Y on the half-pel results, and
/// quarter-pel positions averaged with upward rounding from the nearest
/// integer/half-pel samples.
fn mc_luma_slice(
    plane: &Plane,
    x: i32,
    y: i32,
    w: usize,
    h: usize,
    mvx: i32,
    mvy: i32,
    out: &mut [u16],
    out_stride: usize,
) {
    let ix = mvx >> 2;
    let iy = mvy >> 2;
    let fx = mvx & 3;
    let fy = mvy & 3;
    let bx = x + ix;
    let by = y + iy;
    let sw = plane.width as i32;
    let sh = plane.height as i32;
    if bx >= 2 && by >= 2 && bx + w as i32 + 2 < sw && by + h as i32 + 2 < sh {
        mc_luma_interior(plane, bx as usize, by as usize, w, h, fx, fy, out, out_stride);
    } else {
        mc_luma_clamped(plane, bx, by, w, h, fx, fy, out, out_stride);
    }
}

/// Interior luma MC: all filter taps are inside the reference plane, so
/// rows can be indexed directly without per-tap clamping.
#[allow(clippy::too_many_arguments)]
fn mc_luma_interior(
    plane: &Plane,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    fx: i32,
    fy: i32,
    out: &mut [u16],
    out_stride: usize,
) {
    let sw = plane.width;
    let src = &plane.data;
    let mut v1 = [0i32; 24];
    for yy in 0..h {
        let out_row = yy * out_stride;
        if fy == 0 {
            let r = &src[(by + yy) * sw..];
            match fx {
                0 => {
                    out[out_row..out_row + w].copy_from_slice(&r[bx..bx + w]);
                }
                2 => {
                    for xx in 0..w {
                        let i = bx + xx;
                        let h1 = r[i - 2] as i32 - 5 * r[i - 1] as i32 + 20 * r[i] as i32
                            + 20 * r[i + 1] as i32
                            - 5 * r[i + 2] as i32
                            + r[i + 3] as i32;
                        out[out_row + xx] = clip1((h1 + 16) >> 5) as u16;
                    }
                }
                1 => {
                    for xx in 0..w {
                        let i = bx + xx;
                        let h1 = r[i - 2] as i32 - 5 * r[i - 1] as i32 + 20 * r[i] as i32
                            + 20 * r[i + 1] as i32
                            - 5 * r[i + 2] as i32
                            + r[i + 3] as i32;
                        let b = clip1((h1 + 16) >> 5);
                        out[out_row + xx] = ((r[i] as i32 + b + 1) >> 1) as u16;
                    }
                }
                _ => {
                    for xx in 0..w {
                        let i = bx + xx;
                        let h1 = r[i - 2] as i32 - 5 * r[i - 1] as i32 + 20 * r[i] as i32
                            + 20 * r[i + 1] as i32
                            - 5 * r[i + 2] as i32
                            + r[i + 3] as i32;
                        let b = clip1((h1 + 16) >> 5);
                        out[out_row + xx] = ((r[i + 1] as i32 + b + 1) >> 1) as u16;
                    }
                }
            }
            continue;
        }
        // fy != 0: unrounded vertical 6-tap intermediates for columns
        // bx-2 .. bx+w+2 (the horizontal filter for jj/bb needs 3 columns
        // on each side).
        let c0 = bx - 2;
        let n = w + 5;
        let base_row = by + yy;
        let r0 = &src[(base_row - 2) * sw + c0..];
        let r1 = &src[(base_row - 1) * sw + c0..];
        let r2 = &src[base_row * sw + c0..];
        let r3 = &src[(base_row + 1) * sw + c0..];
        let r4 = &src[(base_row + 2) * sw + c0..];
        let r5 = &src[(base_row + 3) * sw + c0..];
        for j in 0..n {
            v1[j] = r0[j] as i32 - 5 * r1[j] as i32 + 20 * r2[j] as i32
                + 20 * r3[j] as i32
                - 5 * r4[j] as i32
                + r5[j] as i32;
        }
        let hh = |xx: usize| -> i32 { clip1((v1[xx + 2] + 16) >> 5) };
        let jj = |xx: usize| -> i32 {
            let j1 = v1[xx] - 5 * v1[xx + 1] + 20 * v1[xx + 2] + 20 * v1[xx + 3]
                - 5 * v1[xx + 4]
                + v1[xx + 5];
            clip1((j1 + 512) >> 10)
        };
        match (fy, fx) {
            (1, 0) => {
                let r = &src[base_row * sw..];
                for xx in 0..w {
                    out[out_row + xx] = ((r[bx + xx] as i32 + hh(xx) + 1) >> 1) as u16;
                }
            }
            (1, 1) | (1, 2) | (1, 3) => {
                let r = &src[base_row * sw..];
                for xx in 0..w {
                    let i = bx + xx;
                    let h1 = r[i - 2] as i32 - 5 * r[i - 1] as i32 + 20 * r[i] as i32
                        + 20 * r[i + 1] as i32
                        - 5 * r[i + 2] as i32
                        + r[i + 3] as i32;
                    let b = clip1((h1 + 16) >> 5);
                    let other = match fx {
                        1 => hh(xx),
                        2 => jj(xx),
                        _ => hh(xx + 1),
                    };
                    out[out_row + xx] = ((b + other + 1) >> 1) as u16;
                }
            }
            (2, 0) => {
                for xx in 0..w {
                    out[out_row + xx] = hh(xx) as u16;
                }
            }
            (2, 1) => {
                for xx in 0..w {
                    out[out_row + xx] = ((hh(xx) + jj(xx) + 1) >> 1) as u16;
                }
            }
            (2, 2) => {
                for xx in 0..w {
                    out[out_row + xx] = jj(xx) as u16;
                }
            }
            (2, 3) => {
                for xx in 0..w {
                    out[out_row + xx] = ((jj(xx) + hh(xx + 1) + 1) >> 1) as u16;
                }
            }
            (3, 0) => {
                let r = &src[(base_row + 1) * sw..];
                for xx in 0..w {
                    out[out_row + xx] = ((r[bx + xx] as i32 + hh(xx) + 1) >> 1) as u16;
                }
            }
            (3, 1) | (3, 2) | (3, 3) => {
                let r = &src[(base_row + 1) * sw..];
                for xx in 0..w {
                    let i = bx + xx;
                    let h1 = r[i - 2] as i32 - 5 * r[i - 1] as i32 + 20 * r[i] as i32
                        + 20 * r[i + 1] as i32
                        - 5 * r[i + 2] as i32
                        + r[i + 3] as i32;
                    let b = clip1((h1 + 16) >> 5);
                    let first = match fx {
                        1 => hh(xx),
                        2 => jj(xx),
                        _ => hh(xx + 1),
                    };
                    out[out_row + xx] = ((first + b + 1) >> 1) as u16;
                }
            }
            _ => unreachable!(),
        }
    }
}

/// Boundary luma MC with per-tap clamping (8.4.2.2.1).
#[allow(clippy::too_many_arguments)]
fn mc_luma_clamped(
    plane: &Plane,
    bx: i32,
    by: i32,
    w: usize,
    h: usize,
    fx: i32,
    fy: i32,
    out: &mut [u16],
    out_stride: usize,
) {
    let get = |sx: i32, sy: i32| -> i32 { plane.get_clamped(sx as isize, sy as isize) as i32 };
    let ii = |dx: i32, dy: i32| -> i32 { get(bx + dx, by + dy) };
    let h1 = |dx: i32, dy: i32| -> i32 {
        ii(dx - 2, dy) - 5 * ii(dx - 1, dy) + 20 * ii(dx, dy) + 20 * ii(dx + 1, dy)
            - 5 * ii(dx + 2, dy)
            + ii(dx + 3, dy)
    };
    let v1 = |dx: i32, dy: i32| -> i32 {
        ii(dx, dy - 2) - 5 * ii(dx, dy - 1) + 20 * ii(dx, dy) + 20 * ii(dx, dy + 1)
            - 5 * ii(dx, dy + 2)
            + ii(dx, dy + 3)
    };
    let bb = |dx: i32, dy: i32| -> i32 { clip1((h1(dx, dy) + 16) >> 5) };
    let hh = |dx: i32, dy: i32| -> i32 { clip1((v1(dx, dy) + 16) >> 5) };
    let jj = |dx: i32, dy: i32| -> i32 {
        let j1 = v1(dx - 2, dy) - 5 * v1(dx - 1, dy) + 20 * v1(dx, dy)
            + 20 * v1(dx + 1, dy)
            - 5 * v1(dx + 2, dy)
            + v1(dx + 3, dy);
        clip1((j1 + 512) >> 10)
    };
    for yy in 0..h as i32 {
        for xx in 0..w as i32 {
            let v = match (fx, fy) {
                (0, 0) => ii(xx, yy),
                (2, 0) => bb(xx, yy),
                (1, 0) => (ii(xx, yy) + bb(xx, yy) + 1) >> 1,
                (3, 0) => (ii(xx + 1, yy) + bb(xx, yy) + 1) >> 1,
                (0, 2) => hh(xx, yy),
                (0, 1) => (ii(xx, yy) + hh(xx, yy) + 1) >> 1,
                (0, 3) => (ii(xx, yy + 1) + hh(xx, yy) + 1) >> 1,
                (2, 2) => jj(xx, yy),
                (1, 1) => (bb(xx, yy) + hh(xx, yy) + 1) >> 1,
                (1, 2) => (hh(xx, yy) + jj(xx, yy) + 1) >> 1,
                (1, 3) => (hh(xx, yy) + bb(xx, yy + 1) + 1) >> 1,
                (3, 1) => (bb(xx, yy) + hh(xx + 1, yy) + 1) >> 1,
                (3, 2) => (jj(xx, yy) + hh(xx + 1, yy) + 1) >> 1,
                (3, 3) => (hh(xx + 1, yy) + bb(xx, yy + 1) + 1) >> 1,
                (2, 1) => (bb(xx, yy) + jj(xx, yy) + 1) >> 1,
                (2, 3) => (jj(xx, yy) + bb(xx, yy + 1) + 1) >> 1,
                _ => ii(xx, yy),
            };
            out[yy as usize * out_stride + xx as usize] = v as u16;
        }
    }
}

/// Chroma motion compensation into `out` (8.4.2.2.2): 1/8-pel separable
/// bilinear with rounding (+32)>>6.
#[allow(clippy::too_many_arguments)]
fn mc_chroma_slice(
    plane: &Plane,
    x: i32,
    y: i32,
    w: usize,
    h: usize,
    mvx: i32,
    mvy: i32,
    out: &mut [u16],
    out_stride: usize,
) {
    // 8.4.1.4: for ChromaArrayType 1 in a frame macroblock mvCLX = mvLX
    // (no rounding). 8.4.2.2: chroma units are 1/(4*SubWidthC), so the
    // integer part is >>3 and the fractional part is &7 (1/8 chroma pel).
    let ix = mvx >> 3;
    let iy = mvy >> 3;
    let fx = mvx & 7;
    let fy = mvy & 7;
    let cx0 = x / 2;
    let cy0 = y / 2;
    let cw = (w / 2) as i32;
    let ch = (h / 2) as i32;
    let bx = cx0 + ix;
    let by = cy0 + iy;
    let sw = plane.width as i32;
    let sh = plane.height as i32;
    if bx >= 0 && by >= 0 && bx + cw < sw && by + ch < sh {
        let bxs = bx as usize;
        let bys = by as usize;
        let cwu = cw as usize;
        let chu = ch as usize;
        let stride = plane.width;
        let src = &plane.data;
        if fx == 0 && fy == 0 {
            for yy in 0..chu {
                let s = (bys + yy) * stride + bxs;
                let d = yy * out_stride;
                out[d..d + cwu].copy_from_slice(&src[s..s + cwu]);
            }
            return;
        }
        for yy in 0..chu {
            let s0 = (bys + yy) * stride + bxs;
            let d = yy * out_stride;
            if fy == 0 {
                for xx in 0..cwu {
                    let v = ((8 - fx) * src[s0 + xx] as i32
                        + fx * src[s0 + xx + 1] as i32
                        + 4)
                        >> 3;
                    out[d + xx] = v as u16;
                }
            } else if fx == 0 {
                let s1 = (bys + yy + 1) * stride + bxs;
                for xx in 0..cwu {
                    let v = ((8 - fy) * src[s0 + xx] as i32
                        + fy * src[s1 + xx] as i32
                        + 4)
                        >> 3;
                    out[d + xx] = v as u16;
                }
            } else {
                let s1 = (bys + yy + 1) * stride + bxs;
                for xx in 0..cwu {
                    let h0 =
                        (8 - fx) * src[s0 + xx] as i32 + fx * src[s0 + xx + 1] as i32;
                    let h1 =
                        (8 - fx) * src[s1 + xx] as i32 + fx * src[s1 + xx + 1] as i32;
                    let v = ((8 - fy) * h0 + fy * h1 + 32) >> 6;
                    out[d + xx] = v as u16;
                }
            }
        }
    } else {
        mc_chroma_clamped(plane, bx, by, cw, ch, fx, fy, out, out_stride);
    }
}

/// Boundary chroma MC with per-tap clamping.
#[allow(clippy::too_many_arguments)]
fn mc_chroma_clamped(
    plane: &Plane,
    bx: i32,
    by: i32,
    cw: i32,
    ch: i32,
    fx: i32,
    fy: i32,
    out: &mut [u16],
    out_stride: usize,
) {
    let get = |sx: i32, sy: i32| -> i32 { plane.get_clamped(sx as isize, sy as isize) as i32 };
    for yy in 0..ch {
        for xx in 0..cw {
            // 8-270: separable bilinear with 1/8 pel weights.
            let s00 = get(bx + xx, by + yy);
            let s10 = get(bx + xx + 1, by + yy);
            let s01 = get(bx + xx, by + yy + 1);
            let s11 = get(bx + xx + 1, by + yy + 1);
            let v = ((8 - fx) * (8 - fy) * s00
                + fx * (8 - fy) * s10
                + (8 - fx) * fy * s01
                + fx * fy * s11
                + 32)
                >> 6;
            out[yy as usize * out_stride + xx as usize] = v as u16;
        }
    }
}


#[cfg(test)]
mod median_tests {
    use super::*;
    use std::sync::Arc;

    fn hex_bytes(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn median3_componentwise() {
        assert_eq!(median3(10, 0, 5), 5);
        assert_eq!(median3(-3, 7, 2), 2);
        assert_eq!(median3(4, 4, 9), 4);
        assert_eq!(median3(i32::MAX, 0, -5), 0);
    }

    #[test]
    fn skip_mvp_uses_median_not_priority() {
        // Real SPS/PPS bytes from a libx264 baseline stream (16x16).
        let sps = crate::param::Sps::parse_nal(&hex_bytes(
            "6742c00ad91e84000003000400000300283c489920",
        ))
        .expect("test SPS parses");
        let pps = crate::param::Pps::parse_nal(&hex_bytes("68cb83cb20")).expect("test PPS parses");
        let mut infos = vec![MbInfo::default(); 6];
        for info in infos.iter_mut() {
            info.decoded = true;
            info.slice_id = 0;
            info.intra = false;
        }
        let mut set_mv = |idx: usize, cell: usize, mv: [i32; 2]| {
            infos[idx].motion[cell] = CellMotion {
                mv0: mv,
                mv1: [0, 0],
                ref0: 0,
                ref1: -1,
                used0: true,
                used1: false,
            };
        };
        // Current MB (1,1) at luma (16,16) in a 3x2 MB grid.
        // A = sample (15,16): MB(0,1) cell 3 -> (10,0)
        set_mv(3, 3, [10, 0]);
        // B = sample (16,15): MB(1,0) cell 12 -> (0,20)
        set_mv(1, 12, [0, 20]);
        // C = sample (32,15) (above-right, Table 6-2 xD = predPartWidth):
        // MB(2,0) cell 12 -> (5,5)
        set_mv(2, 12, [5, 5]);
        let cur = CurrentPicture {
            picture: Picture::new(48, 32, 48, 32, 8, 1),
            sps,
            pps,
            frame_num: 0,
            pic_num: 0,
            poc: 0,
            is_idr: false,
            nal_ref_idc: 0,
            mb_infos: infos,
            width_mbs: 3,
            height_mbs: 2,
            next_slice_id: 0,
            slice_deblock: Vec::new(),
            ref_lists: [Vec::new(), Vec::new()],
            ref_pocs: [Vec::new(), Vec::new()],
            ref_long_term: [Vec::new(), Vec::new()],
            first_slice: SliceHeader::default(),
            rbsp: Vec::new(),
            tu_counter: 1,
            epoch: 0,
        };
        // Median of (10,0),(0,20),(5,5) is (5,5); priority-A would be (10,0).
        assert_eq!(skip_mvp(&cur, 0, 16, 16), [5, 5]);
    }
}
