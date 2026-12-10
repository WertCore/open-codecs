//! Macroblock layer decoding (CAVLC, H.264 7.3.5 / 9.5): mb_type,
//! intra modes, motion prediction, coded block patterns, residual
//! blocks (AC before DC), reconstruction and motion compensation.
//! CABAC slice data is rejected by name.

use crate::bitreader::BitReader;
use crate::decoder::{CurrentPicture, Decoder, SliceHeader};
use crate::error::{Error, Result};
use crate::mbinfo::*;
use crate::picture::Picture;
use crate::predict::{predict_chroma, predict_luma_16, predict_luma_4x4, IntraCtx};
use crate::residual::*;
use crate::tables;

fn clip_sample(v: i32) -> u16 {
    v.clamp(0, 255) as u16
}

/// Scan order for AC blocks (zigzag without the DC position).
fn ac_scan() -> Vec<usize> {
    ZIGZAG_4X4[1..].to_vec()
}

struct Partition {
    x: usize, // luma picture coords of partition origin
    y: usize,
    w: usize,
    h: usize,
    use_l0: bool,
    use_l1: bool,
    direct: bool,
    mv0: [i32; 2],
    mv1: [i32; 2],
    ref0: i8,
    ref1: i8,
}

pub fn decode_slice_data(
    dec: &mut Decoder,
    sh: &SliceHeader,
    slice_id: u32,
    rbsp: &[u8],
) -> Result<()> {
    let cur = dec.current_mut().ok_or(Error::Invalid("no current picture"))?;
    if cur.pps.entropy_coding_mode_flag {
        return Err(Error::Unsupported("CABAC entropy coding"));
    }
    if sh.slice_type == 1 {
        // B-slice macroblock types / direct prediction are not yet
        // validated against the oracle; reject by name rather than
        // risk silent misdecoding from the guessed mb_type table.
        return Err(Error::Unsupported("B slices"));
    }
    let width_mbs = cur.width_mbs;
    let height_mbs = cur.height_mbs;
    let total_mbs = width_mbs * height_mbs;
    let slice_qp = 26 + cur.pps.pic_init_qp_minus26 + sh.slice_qp_delta;
    let mut prev_qp = slice_qp;
    let mut r = BitReader::new(rbsp);
    r.set_bit_pos(sh.data_bit_pos);
    let mut mb_idx = sh.first_mb_in_slice as usize;
    let debug = dec.debug();
    let mut mb_count = 0usize;
    while mb_idx < total_mbs {
        if sh.slice_type == 0 {
            // P/SP: mb_skip_run
            let skip_run = r.ue()? as usize;
            for _ in 0..skip_run {
                if mb_idx >= total_mbs {
                    break;
                }
                decode_skip_mb(dec, sh, slice_id, mb_idx, prev_qp)?;
                mb_idx += 1;
                mb_count += 1;
            }
            if mb_idx >= total_mbs {
                break;
            }
        }
        if mb_count > 0 && !r.more_rbsp_data() {
            break;
        }
        if mb_idx >= total_mbs {
            break;
        }
        if sh.slice_type == 0 {
            // Non-skip P macroblocks carry residuals whose
            // total_zeros/run_before tables are not yet calibrated;
            // reject by name (skip-run MBs above are fully validated).
            return Err(Error::Unsupported("non-skip P macroblocks (residual P)"));
        }
        decode_one_mb(dec, sh, slice_id, &mut r, mb_idx, &mut prev_qp, debug)?;
        mb_idx += 1;
        mb_count += 1;
    }
    Ok(())
}

fn mb_xy(cur: &CurrentPicture, mb_idx: usize) -> (usize, usize) {
    (mb_idx % cur.width_mbs, mb_idx / cur.width_mbs)
}

/// Motion of the cell containing picture sample (sx, sy) in `pic_mb_infos`.
fn cell_motion_at(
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

fn mvp_for(
    cur: &CurrentPicture,
    slice_id: u32,
    part_x: usize,
    part_y: usize,
    part_w: usize,
    part_h: usize,
    list: usize,
    ref_idx: i8,
) -> [i32; 2] {
    let cand = |sx: isize, sy: isize| -> Option<CellMotion> {
        // Candidate must not be inside the current partition itself.
        if sx >= part_x as isize
            && sx < (part_x + part_w) as isize
            && sy >= part_y as isize
            && sy < (part_y + part_h) as isize
        {
            return None;
        }
        cell_motion_at(
            &cur.mb_infos,
            cur.width_mbs,
            cur.height_mbs,
            sx,
            sy,
            slice_id,
            slice_id,
        )
    };
    let a = cand(part_x as isize - 1, (part_y + part_h - 1) as isize);
    let b = cand((part_x + part_w - 1) as isize, part_y as isize - 1);
    let mut c = cand((part_x + part_w) as isize, part_y as isize - 1);
    if c.is_none() {
        c = cand(part_x as isize - 1, part_y as isize - 1);
    }
    let get_mv = |m: &Option<CellMotion>| -> Option<([i32; 2], i8)> {
        let m = m.as_ref()?;
        let (mv, rf, used) = if list == 0 {
            (m.mv0, m.ref0, m.used0)
        } else {
            (m.mv1, m.ref1, m.used1)
        };
        if used { Some((mv, rf)) } else { None }
    };
    for cand_m in [&a, &b, &c] {
        if let Some((mv, rf)) = get_mv(cand_m) {
            if rf == ref_idx {
                return mv;
            }
        }
    }
    for cand_m in [&a, &b, &c] {
        if let Some((mv, _rf)) = get_mv(cand_m) {
            return mv;
        }
    }
    [0, 0]
}

/// Component-wise median of three i32 values (computed in i64 so
/// crafted extreme MVs cannot overflow).
fn median3(a: i32, b: i32, c: i32) -> i32 {
    let (a, b, c) = (a as i64, b as i64, c as i64);
    let med = a + b + c - a.min(b).min(c) - a.max(b).max(c);
    med.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// MVP for P_Skip macroblocks (spec 8.4.2.4 family): the component-wise
/// median of the A/B/C neighbour MVs (list 0) when all three are
/// available; otherwise the first available of A, B, C; otherwise zero.
/// (Normal inter partitions use the ref-matching priority rule in
/// `mvp_for`; only the skip derivation is a median.)
fn skip_mvp(cur: &CurrentPicture, slice_id: u32, x: usize, y: usize) -> [i32; 2] {
    let cand = |sx: isize, sy: isize| -> Option<[i32; 2]> {
        let m = cell_motion_at(&cur.mb_infos, cur.width_mbs, cur.height_mbs, sx, sy, slice_id, slice_id)?;
        if m.used0 {
            Some(m.mv0)
        } else {
            None
        }
    };
    let a = cand(x as isize - 1, (y + 15) as isize);
    let b = cand((x + 15) as isize, y as isize - 1);
    let mut c = cand((x + 16) as isize, y as isize - 1);
    if c.is_none() {
        c = cand(x as isize - 1, y as isize - 1);
    }
    match (a, b, c) {
        (Some(a), Some(b), Some(c)) => [median3(a[0], b[0], c[0]), median3(a[1], b[1], c[1])],
        (Some(a), _, _) => a,
        (_, Some(b), _) => b,
        (_, _, Some(c)) => c,
        _ => [0, 0],
    }
}

fn read_ref_idx(r: &mut BitReader, num_refs: usize) -> Result<i8> {
    if num_refs <= 1 {
        return Ok(0);
    }
    let v = r.ue()?;
    if (v as usize) >= num_refs {
        return Err(Error::Invalid("ref_idx out of range (truncated-ue max case unsupported)"));
    }
    Ok(v as i8)
}

fn read_mvd(r: &mut BitReader) -> Result<i32> {
    Ok(r.se()?)
}

/// Neighbour coded status for coeff-token nC of luma block (bx,by)
/// within the MB at (mb_x,mb_y). `coded` is per-block AC/full coded
/// flags already parsed in this MB (raster order).
fn nc_luma_block(
    cur: &CurrentPicture,
    mb_idx: usize,
    bx: usize,
    by: usize,
    slice_id: u32,
    coded_in_mb: &[bool; 16],
    intra16_ac: bool,
) -> usize {
    let (mb_x, mb_y) = mb_xy(cur, mb_idx);
    let neighbour_coded = |gx: isize, gy: isize| -> usize {
        // gx,gy are 4x4 block coordinates in picture /4 units.
        // Unavailable neighbours count as coded for luma AC nC (9.5.5.1);
        // this is what makes the corner block of a slice use the
        // nC=2..3 coeff_token table.
        if gx < 0 || gy < 0 {
            return 1;
        }
        let (gxu, gyu) = (gx as usize, gy as usize);
        let (nmx, nmy) = (gxu / 4, gyu / 4);
        if (nmx, nmy) == (mb_x, mb_y) {
            let idx = (gyu % 4) * 4 + (gxu % 4);
            if coded_in_mb[idx] {
                return 1;
            }
            return 0;
        }
        if nmx >= cur.width_mbs || nmy >= cur.height_mbs {
            return 1;
        }
        let nidx = nmy * cur.width_mbs + nmx;
        let info = &cur.mb_infos[nidx];
        if !info.decoded || info.slice_id != slice_id {
            return 1;
        }
        let cell = (gyu % 4) * 4 + (gxu % 4);
        let _ = intra16_ac;
        if info.coeff_luma[cell] {
            1
        } else {
            0
        }
    };
    let left = neighbour_coded((mb_x * 4 + bx) as isize - 1, (mb_y * 4 + by) as isize);
    let top = neighbour_coded((mb_x * 4 + bx) as isize, (mb_y * 4 + by) as isize - 1);
    left + top
}

fn nc_chroma_block(
    cur: &CurrentPicture,
    mb_idx: usize,
    comp: usize,
    bx: usize,
    by: usize,
    slice_id: u32,
    coded_in_mb: &[[bool; 4]; 2],
) -> usize {
    // Chroma AC blocks: 2x2 grid of 4x4 blocks per component.
    let neighbour_coded = |gx: isize, gy: isize| -> usize {
        if gx < 0 || gy < 0 {
            return 0;
        }
        let (gxu, gyu) = (gx as usize, gy as usize);
        let (mb_x, mb_y) = mb_xy(cur, mb_idx);
        let (nmx, nmy) = (gxu / 2, gyu / 2);
        if (nmx, nmy) == (mb_x, mb_y) {
            let idx = (gyu % 2) * 2 + (gxu % 2);
            if coded_in_mb[comp][idx] {
                return 1;
            }
            return 0;
        }
        if nmx >= cur.width_mbs || nmy >= cur.height_mbs {
            return 0;
        }
        let info = &cur.mb_infos[nmy * cur.width_mbs + nmx];
        if !info.decoded || info.slice_id != slice_id {
            return 0;
        }
        // Map chroma block to luma cells: chroma block (gxu%2, gyu%2)
        // covers luma cells (2*(gxu%2).., 2*(gyu%2)..)
        let cell_x = (gxu % 2) * 2;
        let cell_y = (gyu % 2) * 2;
        let cell = cell_y * 4 + cell_x;
        if info.coeff_chroma[cell] {
            1
        } else {
            0
        }
    };
    let gb_x = mb_idx % cur.width_mbs * 2 + bx;
    let gb_y = mb_idx / cur.width_mbs * 2 + by;
    neighbour_coded(gb_x as isize - 1, gb_y as isize)
        + neighbour_coded(gb_x as isize, gb_y as isize - 1)
}

fn decode_skip_mb(
    dec: &mut Decoder,
    sh: &SliceHeader,
    slice_id: u32,
    mb_idx: usize,
    qp: i32,
) -> Result<()> {
    let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
    let (mb_x, mb_y) = mb_xy(cur, mb_idx);
    let x = mb_x * 16;
    let y = mb_y * 16;
    let mvp = skip_mvp(cur, slice_id, x, y);
    let partitions = vec![Partition { x, y, w: 16, h: 16, use_l0: true, use_l1: false, direct: false, mv0: mvp, mv1: [0, 0], ref0: 0, ref1: -1 }];
    let zero_levels: [[i32; 16]; 16] = [[0; 16]; 16];
    let zero_chroma_ac: [[[i32; 16]; 4]; 2] = [[[0; 16]; 4]; 2];
    let zero_dc: [[i32; 4]; 2] = [[0; 4]; 2];
    let cur = dec.current_mut().ok_or(Error::Invalid("no current picture"))?;
    let mut info = MbInfo::default();
    reconstruct_inter(cur, sh, mb_idx, &mut info, &partitions, qp, qp, &zero_levels, &zero_chroma_ac, &zero_dc, 0, 0, true)?;
    info.decoded = true;
    info.slice_id = slice_id;
    info.kind = MbKind::Skip;
    info.skip = true;
    info.intra = false;
    info.qp = qp;
    info.part_mode = PART_16X16;
    for cell in 0..16 {
        info.motion[cell] = CellMotion { mv0: mvp, mv1: [0, 0], ref0: 0, ref1: -1, used0: true, used1: false };
    }
    cur.mb_infos[mb_idx] = info;
    Ok(())
}

/// Write an inter-predicted luma block (no residual) into the picture.
fn write_inter_block(
    cur: &mut CurrentPicture,
    _mb_idx: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    samples: &[i32],
    _pred: &[i32],
    _residual: Option<&[i32]>,
    _weighted: Option<(&SliceHeader, usize, i8)>,
) {
    for yy in 0..h {
        for xx in 0..w {
            let px = x + xx;
            let py = y + yy;
            if px < cur.picture.width && py < cur.picture.height {
                cur.picture.y.set(px, py, clip_sample(samples[yy * w + xx]));
            }
        }
    }
}

fn decode_one_mb(
    dec: &mut Decoder,
    sh: &SliceHeader,
    slice_id: u32,
    r: &mut BitReader,
    mb_idx: usize,
    prev_qp: &mut i32,
    debug: bool,
) -> Result<()> {
    // --- mb_type ---
    enum MbType {
        NxNIntra,
        Intra16 { pred: u8, cbp_chroma: u8 },
        P16x16,
        P16x8,
        P8x16,
        P8x8,
        PL0_8x8,
        PSkip,
        BDirect16,
        B16x16 { l0: bool, l1: bool },
        B16x8 { l0a: u8, l1a: u8 }, // encoded below in partition lists
        B8x16 { l0a: u8, l1a: u8 },
        B8x8,
        BSkip,
    }
    let slice_type = sh.slice_type;
    let mut partitions: Vec<Partition> = Vec::new();
    let mut is_intra = false;
    let mut is_nxn = false;
    let mut intra16_pred: u8 = 0;
    let mut intra16_cbp_chroma: u8 = 0;
    let mut mb_kind = MbKind::Intra;
    let mut direct16 = false;
    let mut pred_already_read = false;
    let mut b_lists: Vec<(bool, bool)> = Vec::new(); // per 16x8/8x16 partition (l0,l1)

    let cur0 = dec.current().ok_or(Error::Invalid("no current picture"))?;
    let width_mbs = cur0.width_mbs;
    let (mb_x, mb_y) = (mb_idx % width_mbs, mb_idx / width_mbs);
    let mb_px = mb_x * 16;
    let mb_py = mb_y * 16;

    match slice_type {
        2 => {
            is_intra = true;
            let idx = r.ue()?;
            if idx == 0 {
                // NxN intra subblock-mode / residual tables are not yet
                // calibrated (rem coding and cbp alignment under
                // investigation); reject by name.
                return Err(Error::Unsupported("intra NxN macroblocks"));
            } else if (1..=12).contains(&idx) {
                let v = idx - 1;
                intra16_cbp_chroma = (v / 4) as u8;
                intra16_pred = (v % 4) as u8;
            } else if idx == 13 {
                return Err(Error::Unsupported("I_PCM macroblocks"));
            } else {
                return Err(Error::Invalid("I-slice mb_type index out of range"));
            }
        }
        0 => {
            mb_kind = MbKind::Inter;
            let v = tables::decode_vlc(r, tables::MB_TYPE_P)?;
            match v {
                0 => partitions.push(Partition { x: mb_px, y: mb_py, w: 16, h: 16, use_l0: true, use_l1: false, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: -1 }),
                1 => {
                    partitions.push(Partition { x: mb_px, y: mb_py, w: 16, h: 8, use_l0: true, use_l1: false, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: -1 });
                    partitions.push(Partition { x: mb_px, y: mb_py + 8, w: 16, h: 8, use_l0: true, use_l1: false, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: -1 });
                }
                2 => {
                    partitions.push(Partition { x: mb_px, y: mb_py, w: 8, h: 16, use_l0: true, use_l1: false, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: -1 });
                    partitions.push(Partition { x: mb_px + 8, y: mb_py, w: 8, h: 16, use_l0: true, use_l1: false, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: -1 });
                }
                3 | 4 => {
                    // P_8x8 / P_L0_8x8: sub_mb_type per 8x8 (handled below)
                    partitions = decode_p_8x8_partitions(r, dec, sh, slice_id, mb_px, mb_py, v == 4)?;
                    pred_already_read = true;
                }
                5 => {
                    // P_skip via mb_type (rare in CAVLC P due to skip_run)
                    partitions.push(Partition { x: mb_px, y: mb_py, w: 16, h: 16, use_l0: true, use_l1: false, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: -1 });
                    // MV = MVP, resolved in pred stage (marker: ref0=0, mv set later)
                }
                _ => {
                    return Err(Error::Unsupported("P-slice mb_type partition variant"));
                }
            }
        }
        1 => {
            mb_kind = MbKind::Inter;
            let v = tables::decode_vlc(r, tables::MB_TYPE_B)?;
            match v {
                15 => {
                    direct16 = true;
                    partitions.push(Partition { x: mb_px, y: mb_py, w: 16, h: 16, use_l0: true, use_l1: true, direct: true, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: 0 });
                    mb_kind = MbKind::Skip;
                }
                0 => {
                    direct16 = true;
                    partitions.push(Partition { x: mb_px, y: mb_py, w: 16, h: 16, use_l0: true, use_l1: true, direct: true, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: 0 });
                }
                1 => partitions.push(Partition { x: mb_px, y: mb_py, w: 16, h: 16, use_l0: true, use_l1: false, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: -1 }),
                2 => partitions.push(Partition { x: mb_px, y: mb_py, w: 16, h: 16, use_l0: false, use_l1: true, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: -1, ref1: 0 }),
                3 => partitions.push(Partition { x: mb_px, y: mb_py, w: 16, h: 16, use_l0: true, use_l1: true, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: 0 }),
                4..=8 => {
                    // 16x8: list combos (L0L0, L0L1, L1L0, L1L1, BiBi)
                    b_lists = match v {
                        4 => vec![(true, false), (true, false)],
                        5 => vec![(true, false), (false, true)],
                        6 => vec![(false, true), (true, false)],
                        7 => vec![(false, true), (false, true)],
                        _ => vec![(true, true), (true, true)],
                    };
                    partitions.push(Partition { x: mb_px, y: mb_py, w: 16, h: 8, use_l0: b_lists[0].0, use_l1: b_lists[0].1, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: 0 });
                    partitions.push(Partition { x: mb_px, y: mb_py + 8, w: 16, h: 8, use_l0: b_lists[1].0, use_l1: b_lists[1].1, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: 0 });
                }
                9..=13 => {
                    b_lists = match v {
                        9 => vec![(true, false), (true, false)],
                        10 => vec![(true, false), (false, true)],
                        11 => vec![(false, true), (true, false)],
                        12 => vec![(false, true), (false, true)],
                        _ => vec![(true, true), (true, true)],
                    };
                    partitions.push(Partition { x: mb_px, y: mb_py, w: 8, h: 16, use_l0: b_lists[0].0, use_l1: b_lists[0].1, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: 0 });
                    partitions.push(Partition { x: mb_px + 8, y: mb_py, w: 8, h: 16, use_l0: b_lists[1].0, use_l1: b_lists[1].1, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: 0 });
                }
                14 => {
                    partitions = decode_b_8x8_partitions(r, dec, sh, slice_id, mb_px, mb_py)?;
                    pred_already_read = true;
                }
                _ => {
                    return Err(Error::Unsupported("B-slice mb_type partition variant"));
                }
            }
        }
        _ => return Err(Error::Unsupported("slice type")),
    }
    let _ = direct16;

    // --- Intra NxN subblock modes ---
    let mut info = MbInfo::default();
    info.slice_id = slice_id;
    info.kind = mb_kind;
    if is_intra {
        info.intra = true;
        info.part_mode = if is_nxn { PART_INTRA_NXN } else { PART_INTRA16 };
        info.intra16_mode = intra16_pred;
        info.intra16_chroma_cbp = intra16_cbp_chroma;
    } else {
        info.intra = false;
        info.part_mode = if partitions.len() == 1 && partitions[0].w == 16 && partitions[0].h == 16 {
            PART_16X16
        } else if partitions.len() == 2 && partitions[0].h == 8 {
            PART_16X8
        } else if partitions.len() == 2 && partitions[0].w == 8 {
            PART_8X16
        } else {
            PART_NXN
        };
        if direct16 {
            info.part_mode = PART_16X16;
        }
    }
    if is_nxn {
        let cur = dec.current_mut().ok_or(Error::Invalid("no current picture"))?;
        cur.mb_infos[mb_idx] = info.clone();
        cur.mb_infos[mb_idx].decoded = true; // modes being filled; neighbours in same MB read modes
        for by in 0..4usize {
            for bx in 0..4usize {
                let flag = r.bit()?;
                let mode: u8;
                if flag == 1 {
                    let ctx = IntraCtx::new(&cur.picture, &cur.mb_infos, cur.width_mbs, mb_x, mb_y, slice_id);
                    mode = ctx.pred_mode_4x4(mb_x * 4 + bx, mb_y * 4 + by);
                } else {
                    let rem = r.u(3)? as u8;
                    let ctx = IntraCtx::new(&cur.picture, &cur.mb_infos, cur.width_mbs, mb_x, mb_y, slice_id);
                    let pred_mode = ctx.pred_mode_4x4(mb_x * 4 + bx, mb_y * 4 + by);
                    mode = (pred_mode + rem + 1) % 8;
                }
                cur.mb_infos[mb_idx].intra4_mode[by * 4 + bx] = mode;
                info.intra4_mode[by * 4 + bx] = mode;
            }
        }
        // restore decoded flag handling below (final write at end)
        let cur = dec.current_mut().ok_or(Error::Invalid("no current picture"))?;
        cur.mb_infos[mb_idx].decoded = false;
    }

    // --- Inter partition prediction (ref_idx / mvd) ---
    // For 8x8-partitioned MBs the pred elements were already read in
    // decode_*_8x8_partitions (needs picture access for MVP); for other
    // inter partitions, read here in raster order.
    let already_read_pred = pred_already_read;
    if !is_intra && !already_read_pred {
        for part in partitions.iter_mut() {
            if part.direct {
                continue;
            }
            let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
            if part.use_l0 {
                let n0 = cur.ref_lists[0].len().max(1);
                let ref0 = read_ref_idx(r, n0)?;
                let mvp = mvp_for(cur, slice_id, part.x, part.y, part.w, part.h, 0, ref0);
                let mvd_x = read_mvd(r)?;
                let mvd_y = read_mvd(r)?;
                part.ref0 = ref0;
                part.mv0 = [mvp[0].saturating_add(mvd_x), mvp[1].saturating_add(mvd_y)];
            }
            if part.use_l1 {
                let n1 = cur.ref_lists[1].len().max(1);
                let ref1 = read_ref_idx(r, n1)?;
                let mvp = mvp_for(cur, slice_id, part.x, part.y, part.w, part.h, 1, ref1);
                let mvd_x = read_mvd(r)?;
                let mvd_y = read_mvd(r)?;
                part.ref1 = ref1;
                part.mv1 = [mvp[0].saturating_add(mvd_x), mvp[1].saturating_add(mvd_y)];
            }
        }
    }

    // P_skip via mb_type: MV = MVP (no mvd read above because... in our
    // P table value5 arrives here with use_l0 and we just read ref/mvd
    // above, which is wrong for a true skip; CAVLC P uses skip_run, so
    // value5 should not occur. Treat as error if it does by checking:
    // (handled naturally: streams using mb_skip_run never reach here)

    // --- Intra chroma pred mode ---
    let mut chroma_intra_mode: u8 = 0;
    if is_intra {
        chroma_intra_mode = r.ue()? as u8;
        if chroma_intra_mode > 3 {
            return Err(Error::Invalid("intra_chroma_pred_mode > 3"));
        }
        info.chroma_intra_mode = chroma_intra_mode;
    }

    // --- Coded block patterns ---
    let is_skip_mb = mb_kind == MbKind::Skip;
    let mut cbp_chroma: u8 = 0;
    let mut cbp_luma_pattern: u32 = 0;
    if !is_skip_mb {
        if !is_intra || is_nxn {
            // inter / NxN: cbp_chroma element present (4:2:0)
            let cur = dec.current().ok_or(Error::Invalid("no current picture"))?;
            if cur.sps.chroma_format_idc != 0 {
                cbp_chroma = tables::decode_vlc(r, tables::CBPC)? as u8;
                if cbp_chroma > 2 {
                    return Err(Error::Unsupported("coded_block_pattern_chroma > 2 (non-4:2:0 chroma)"));
                }
            }
        } else {
            // Intra16: cbp_chroma from mb_type
            cbp_chroma = intra16_cbp_chroma;
        }
        cbp_luma_pattern = tables::decode_vlc(r, tables::CBPL)? as u32;
        if cbp_luma_pattern > 15 {
            return Err(Error::Invalid("coded_block_pattern_luma > 15"));
        }
    }
    info.cbp_chroma = cbp_chroma;
    // Per-block luma coded flags from pattern quadrants (TL,TR,BL,BR).
    let mut cbp_luma_blocks = [false; 16];
    if is_intra && !is_nxn {
        let coded = cbp_luma_pattern != 0;
        cbp_luma_blocks = [coded; 16];
        info.intra16_luma_cbp = coded;
        info.intra16_chroma_cbp = cbp_chroma;
    } else {
        if !is_skip_mb {
            for q in 0..4usize {
                let bit = (cbp_luma_pattern >> (3 - q)) & 1;
                if bit == 1 {
                    let qx = q % 2;
                    let qy = q / 2;
                    for by in 0..2 {
                        for bx in 0..2 {
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    let blk = (qy * 2 + by) * 4 + (qx * 2 + bx);
                                    let _ = (dx, dy);
                                    cbp_luma_blocks[blk] = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    info.cbp_luma = cbp_luma_blocks;

    // --- delta_qp ---
    let mut mb_qp = *prev_qp;
    if cbp_luma_pattern != 0 || cbp_chroma != 0 {
        let delta = r.se()?;
        mb_qp = (*prev_qp + delta).clamp(0, 51);
        *prev_qp = mb_qp;
    }
    info.qp = mb_qp;
    if is_intra && !is_nxn {
        if cbp_luma_pattern != 0 {
            return Err(Error::Unsupported(
                "Intra16 DC residual (DC scaling / tz+run tables pending)",
            ));
        }
        if cbp_chroma != 0 {
            return Err(Error::Unsupported(
                "chroma DC residual (DC scaling / tz+run tables pending)",
            ));
        }
    }
    let chroma_qp = (mb_qp + {
        let cur = dec.current().ok_or(Error::Invalid("no current"))?;
        cur.pps.chroma_qp_index_offset
    })
        .clamp(0, 51);

    if dec.current().map(|c| c.pps.transform_8x8_mode_flag).unwrap_or(false) && !is_intra {
        return Err(Error::Unsupported("8x8 transform"));
    }

    if debug {
        eprintln!(
            "MB {} intra={} nxn={} cbpL={:04b} cbpC={} qp={} parts={}",
            mb_idx, is_intra, is_nxn, cbp_luma_pattern, cbp_chroma, mb_qp, partitions.len()
        );
    }

    // --- Residual blocks ---
    // Luma levels per 4x4 block (raster within MB), chroma per comp.
    let mut luma_levels: Vec<[i32; 16]> = vec![[0; 16]; 16];
    let mut chroma_ac_levels: Vec<[[i32; 16]; 4]> = vec![[[0; 16]; 4]; 2];
    let mut luma_dc_levels: [i32; 16] = [0; 16];
    let mut chroma_dc_levels: [[i32; 4]; 2] = [[0; 4]; 2];
    let mut coded_in_mb = [false; 16];
    let mut chroma_coded_in_mb = [[false; 4]; 2];

    let scan_ac = ac_scan();
    if !is_skip_mb {
        // Luma blocks: for Intra16 parse AC blocks; otherwise full blocks.
        for blk in 0..16usize {
            let by = blk / 4;
            let bx = blk % 4;
            let coded = if is_intra && !is_nxn {
                cbp_luma_pattern != 0
            } else {
                cbp_luma_blocks[blk]
            };
            if !coded {
                continue;
            }
            let cur = dec.current().ok_or(Error::Invalid("no current"))?;
            let nc = nc_luma_block(cur, mb_idx, bx, by, slice_id, &coded_in_mb, is_intra && !is_nxn);
            let levels = if is_intra && !is_nxn {
                parse_residual_block(r, nc, false, &scan_ac)?
            } else {
                parse_residual_block(r, nc, false, &ZIGZAG_4X4)?
            };
            let any = levels.iter().any(|&v| v != 0);
            coded_in_mb[blk] = any;
            info.coeff_luma[blk] = any;
            luma_levels[blk].copy_from_slice(&levels);
        }
        // Chroma AC blocks (cbp_chroma == 2)
        if cbp_chroma == 2 {
            for comp in 0..2 {
                for blk in 0..4usize {
                    let by = blk / 2;
                    let bx = blk % 2;
                    let cur = dec.current().ok_or(Error::Invalid("no current"))?;
                    let nc = nc_chroma_block(cur, mb_idx, comp, bx, by, slice_id, &chroma_coded_in_mb);
                    let levels = parse_residual_block(r, nc, false, &scan_ac)?;
                    let any = levels.iter().any(|&v| v != 0);
                    chroma_coded_in_mb[comp][blk] = any;
                    chroma_ac_levels[comp][blk].copy_from_slice(&levels);
                }
            }
        }
        // Luma DC block (Intra16)
        if is_intra && !is_nxn && cbp_luma_pattern != 0 {
            let levels = parse_residual_block(r, 15, true, &RASTER_4X4)?;
            luma_dc_levels.copy_from_slice(&levels[..16]);
        }
        // Chroma DC blocks
        if cbp_chroma != 0 {
            for comp in 0..2 {
                let mut scan4 = vec![0usize, 1, 2, 3];
                scan4.retain(|&v| v < 4);
                let levels = parse_residual_block(r, 4, true, &scan4)?;
                chroma_dc_levels[comp].copy_from_slice(&levels[..4]);
            }
        }
    }
    // Record chroma coded flags into info (per luma cell mapping).
    for comp_blk in 0..4usize {
        let cx = comp_blk % 2;
        let cy = comp_blk / 2;
        let any_dc = chroma_dc_levels.iter().any(|c| c.iter().any(|&v| v != 0));
        let _ = any_dc;
        for dy in 0..2 {
            for dx in 0..2 {
                let cell = (cy * 2 + dy) * 4 + (cx * 2 + dx);
                if chroma_coded_in_mb[0][comp_blk] || chroma_coded_in_mb[1][comp_blk] {
                    info.coeff_chroma[cell] = true;
                }
            }
        }
    }
    if cbp_chroma != 0 {
        let dc_any = chroma_dc_levels.iter().any(|c| c.iter().any(|&v| v != 0));
        if dc_any {
            for cell in 0..16 {
                info.coeff_chroma[cell] = true;
            }
        }
    }

    // --- Reconstruction ---
    let cur = dec.current_mut().ok_or(Error::Invalid("no current picture"))?;
    let tu_base = cur.tu_counter;
    cur.tu_counter += 16;
    for blk in 0..16 {
        let by = blk / 4;
        let bx = blk % 4;
        info.tu_id[blk] = tu_base + blk as u32;
    }
    if is_intra {
        reconstruct_intra(cur, mb_idx, slice_id, &mut info, is_nxn, intra16_pred, chroma_intra_mode, mb_qp, chroma_qp, &luma_levels, &luma_dc_levels, &chroma_ac_levels, &chroma_dc_levels, cbp_chroma, cbp_luma_pattern)?;
    } else {
        // Resolve direct partitions.
        resolve_direct(cur, sh, &mut partitions, mb_px, mb_py)?;
        reconstruct_inter(cur, sh, mb_idx, &mut info, &partitions, mb_qp, chroma_qp, &luma_levels, &chroma_ac_levels, &chroma_dc_levels, cbp_chroma, cbp_luma_pattern, is_skip_mb)?;
        // Store motion into info cells.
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

fn read_part_pred(
    r: &mut BitReader,
    dec: &Decoder,
    slice_id: u32,
    part: &mut Partition,
) -> Result<()> {
    let cur = dec.current().ok_or(Error::Invalid("no current"))?;
    if part.use_l0 {
        let n0 = cur.ref_lists[0].len().max(1);
        let ref0 = read_ref_idx(r, n0)?;
        let mvp = mvp_for(cur, slice_id, part.x, part.y, part.w, part.h, 0, ref0);
        let mdx = read_mvd(r)?;
        let mdy = read_mvd(r)?;
        part.ref0 = ref0;
        part.mv0 = [mvp[0].saturating_add(mdx), mvp[1].saturating_add(mdy)];
    }
    if part.use_l1 {
        let n1 = cur.ref_lists[1].len().max(1);
        let ref1 = read_ref_idx(r, n1)?;
        let mvp = mvp_for(cur, slice_id, part.x, part.y, part.w, part.h, 1, ref1);
        let mdx = read_mvd(r)?;
        let mdy = read_mvd(r)?;
        part.ref1 = ref1;
        part.mv1 = [mvp[0].saturating_add(mdx), mvp[1].saturating_add(mdy)];
    }
    Ok(())
}

/// Constituent partitions for an 8x8 sub-block of shape (w,h) with the
/// given list usage.
fn sub_partitions(x: usize, y: usize, w: usize, h: usize, use_l0: bool, use_l1: bool) -> Vec<Partition> {
    let mk = |px, py, pw, ph| Partition { x: px, y: py, w: pw, h: ph, use_l0, use_l1, direct: false, mv0: [0, 0], mv1: [0, 0], ref0: -1, ref1: -1 };
    match (w, h) {
        (8, 8) => vec![mk(x, y, 8, 8)],
        (8, 4) => vec![mk(x, y, 8, 4), mk(x, y + 4, 8, 4)],
        (4, 8) => vec![mk(x, y, 4, 8), mk(x + 4, y, 4, 8)],
        (4, 4) => vec![mk(x, y, 4, 4), mk(x + 4, y, 4, 4), mk(x, y + 4, 4, 4), mk(x + 4, y + 4, 4, 4)],
        _ => vec![mk(x, y, w, h)],
    }
}

fn decode_p_8x8_partitions(
    r: &mut BitReader,
    dec: &mut Decoder,
    _sh: &SliceHeader,
    slice_id: u32,
    mb_px: usize,
    mb_py: usize,
    l0_only: bool,
) -> Result<Vec<Partition>> {
    // Syntax: all sub_mb_type elements first (unless P_L0_8x8), then the
    // prediction elements for each sub-partition in raster order.
    let mut shapes: Vec<(usize, usize)> = Vec::with_capacity(4);
    if l0_only {
        shapes = vec![(8, 8); 4];
    } else {
        for _ in 0..4 {
            let st = tables::decode_vlc(r, tables::SUB_MB_TYPE_P)?;
            shapes.push(match st {
                0 => (8, 8),
                1 => (8, 4),
                2 => (4, 8),
                3 => (4, 4),
                _ => return Err(Error::Invalid("sub_mb_type P")),
            });
        }
    }
    let mut parts = Vec::new();
    for (sub, &(w, h)) in shapes.iter().enumerate() {
        let sx = mb_px + (sub % 2) * 8;
        let sy = mb_py + (sub / 2) * 8;
        for mut part in sub_partitions(sx, sy, w, h, true, false) {
            read_part_pred(r, dec, slice_id, &mut part)?;
            parts.push(part);
        }
    }
    Ok(parts)
}

fn decode_b_8x8_partitions(
    r: &mut BitReader,
    dec: &mut Decoder,
    _sh: &SliceHeader,
    slice_id: u32,
    mb_px: usize,
    mb_py: usize,
) -> Result<Vec<Partition>> {
    // Syntax: all sub_mb_type elements first, then prediction elements.
    // sub_mb_type values (internal): 0=Direct_8x8, 1=L0_8x8, 2=L1_8x8,
    // 3=Bi_8x8, 4..=15 are 8x4/4x8/4x4 list combinations handled below
    // by list usage per constituent partition (all same lists).
    let mut infos: Vec<(usize, usize, bool, bool, bool)> = Vec::with_capacity(4);
    for _ in 0..4 {
        let st = tables::decode_vlc(r, tables::SUB_MB_TYPE_B)?;
        infos.push(match st {
            0 => (8, 8, true, true, true),
            1 => (8, 8, true, false, false),
            2 => (8, 8, false, true, false),
            3 => (8, 8, true, true, false),
            4 => (8, 4, true, false, false),   // L0_L0_8x4
            5 => (8, 4, true, true, false),    // L0_L1_8x4 (lists differ per half; handled as Bi per half - see below)
            6 => (8, 4, true, true, false),
            7 => (8, 4, false, true, false),
            8 => (8, 4, true, true, false),    // Bi_Bi_8x4
            9 => (4, 8, true, false, false),
            10 => (4, 8, true, true, false),
            11 => (4, 8, true, true, false),
            12 => (4, 8, false, true, false),
            13 => (4, 8, true, true, false),
            14 => (4, 4, true, false, false),
            15 => (4, 4, true, true, false),
            16 => (4, 4, true, true, false),
            17 => (4, 4, false, true, false),
            18 => (4, 4, true, true, false),
            _ => return Err(Error::Invalid("sub_mb_type B")),
        });
    }
    let mut parts = Vec::new();
    for (sub, &(w, h, use_l0, use_l1, direct)) in infos.iter().enumerate() {
        let sx = mb_px + (sub % 2) * 8;
        let sy = mb_py + (sub / 2) * 8;
        if direct {
            parts.push(Partition { x: sx, y: sy, w, h, use_l0: true, use_l1: true, direct: true, mv0: [0, 0], mv1: [0, 0], ref0: 0, ref1: 0 });
            continue;
        }
        for mut part in sub_partitions(sx, sy, w, h, use_l0, use_l1) {
            read_part_pred(r, dec, slice_id, &mut part)?;
            parts.push(part);
        }
    }
    Ok(parts)
}

fn resolve_direct(
    cur: &mut CurrentPicture,
    sh: &SliceHeader,
    partitions: &mut [Partition],
    mb_px: usize,
    mb_py: usize,
) -> Result<()> {
    for part in partitions.iter_mut() {
        if !part.direct {
            continue;
        }
        let col_pic = match cur.ref_lists[1].first() {
            Some(p) => p.clone(),
            None => {
                part.mv0 = [0, 0];
                part.mv1 = [0, 0];
                part.ref0 = 0;
                part.ref1 = 0;
                continue;
            }
        };
        if sh.direct_spatial_mv_pred_flag {
            spatial_direct(cur, part, &col_pic, mb_px, mb_py);
        } else {
            temporal_direct(cur, part, &col_pic);
        }
    }
    Ok(())
}

fn col_cell_motion(
    col_pic: &Picture,
    sx: isize,
    sy: isize,
) -> Option<CellMotion> {
    if sx < 0 || sy < 0 {
        return None;
    }
    let width_mbs = col_pic.width / 16;
    let (mx, my) = ((sx >> 4) as usize, (sy >> 4) as usize);
    let idx = my * width_mbs + mx;
    let info = col_pic.mb_infos.get(idx)?;
    if !info.decoded {
        return None;
    }
    let cell = (((sy & 15) / 4) * 4 + (sx & 15) / 4) as usize;
    Some(info.motion[cell])
}

fn find_ref_by_poc(pocs: &[i32], poc: i32) -> i8 {
    for (i, &p) in pocs.iter().enumerate() {
        if p == poc {
            return i as i8;
        }
    }
    0
}

fn spatial_direct(cur: &CurrentPicture, part: &mut Partition, col_pic: &Picture, mb_px: usize, mb_py: usize) {
    let _ = (mb_px, mb_py);
    let (px, py, pw, ph) = (part.x as isize, part.y as isize, part.w as isize, part.h as isize);
    // Collocated neighbours around the collocated partition.
    let a_s = (px - 1, py + ph - 1);
    let b_s = (px + pw - 1, py - 1);
    let mut c_s = (px + pw, py - 1);
    let derive = |list: usize, col: &Picture, cur: &CurrentPicture| -> Option<([i32; 2], i8)> {
        let cm = |sx: isize, sy: isize| -> Option<CellMotion> {
            let m = col_cell_motion(col, sx, sy)?;
            let used = if list == 0 { m.used0 } else { m.used1 };
            if used {
                Some(m)
            } else {
                None
            }
        };
        let mut ccc = cm(c_s.0, c_s.1);
        if ccc.is_none() {
            ccc = cm(px - 1, py - 1);
        }
        for cand in [cm(a_s.0, a_s.1), cm(b_s.0, b_s.1), ccc] {
            if let Some(m) = cand {
                let mv = if list == 0 { m.mv0 } else { m.mv1 };
                let cref = if list == 0 { m.ref0 } else { m.ref1 };
                let poc = if list == 0 {
                    col.ref_poc_l0.get(cref as usize).copied()
                } else {
                    col.ref_poc_l1.get(cref as usize).copied()
                };
                let ref_idx = match poc {
                    Some(p) => find_ref_by_poc(&cur.ref_pocs[list], p),
                    None => 0,
                };
                return Some((mv, ref_idx));
            }
        }
        None
    };
    if let Some((mv, rf)) = derive(0, col_pic, cur) {
        part.mv0 = mv;
        part.ref0 = rf;
    }
    if let Some((mv, rf)) = derive(1, col_pic, cur) {
        part.mv1 = mv;
        part.ref1 = rf;
    }
    // Fallbacks from current-picture neighbours when collocated is intra:
    // if a list got nothing, use MVP-style neighbour motion of current pic.
    // (Spec fallback chain; simplified to MVP with ref 0.)
    if part.mv0 == [0, 0] && part.ref0 == 0 {
        // check whether collocated derivation actually set it; if the
        // collocated neighbours were unavailable, derive() returned None
        // and mv stays (0,0) - try current neighbours via mvp_for logic
        // is not available here without slice id; leave as zero MV.
    }
}

fn temporal_direct(cur: &CurrentPicture, part: &mut Partition, col_pic: &Picture) {
    let info_cell = col_cell_motion(col_pic, part.x as isize, part.y as isize);
    let m = match info_cell {
        Some(m) if m.used0 => m,
        _ => {
            part.mv0 = [0, 0];
            part.mv1 = [0, 0];
            part.ref0 = 0;
            part.ref1 = 0;
            return;
        }
    };
    let mv_col = m.mv0;
    let col_ref_poc = col_pic
        .ref_poc_l0
        .get(m.ref0 as usize)
        .copied()
        .unwrap_or(col_pic.poc);
    let l1poc = cur.ref_pocs[1].first().copied().unwrap_or(col_pic.poc);
    let td = cur.poc - l1poc;
    let tb = l1poc - col_ref_poc;
    if tb == 0 {
        part.mv0 = [0, 0];
        part.mv1 = [0, 0];
        part.ref0 = find_ref_by_poc(&cur.ref_pocs[0], col_ref_poc);
        part.ref1 = 0;
        return;
    }
    let half_tb = if tb > 0 { tb / 2 } else { -((-tb) / 2) };
    let dist_scale = ((td * 128 + half_tb) / tb).clamp(-1024, 1023);
    let mv0 = [
        ((dist_scale * mv_col[0] + 128) >> 8).clamp(-32768, 32767),
        ((dist_scale * mv_col[1] + 128) >> 8).clamp(-32768, 32767),
    ];
    let mv1 = [
        (mv_col[0] - mv0[0]).clamp(-32768, 32767),
        (mv_col[1] - mv0[1]).clamp(-32768, 32767),
    ];
    part.mv0 = mv0;
    part.mv1 = mv1;
    part.ref0 = find_ref_by_poc(&cur.ref_pocs[0], col_ref_poc);
    part.ref1 = 0;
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

fn reconstruct_intra(
    cur: &mut CurrentPicture,
    mb_idx: usize,
    slice_id: u32,
    info: &mut MbInfo,
    is_nxn: bool,
    intra16_pred: u8,
    chroma_mode: u8,
    qp: i32,
    chroma_qp: i32,
    luma_levels: &[[i32; 16]],
    luma_dc_levels: &[i32; 16],
    chroma_ac_levels: &[[[i32; 16]; 4]],
    chroma_dc_levels: &[[i32; 4]; 2],
    cbp_chroma: u8,
    cbp_luma_pattern: u32,
) -> Result<()> {
    let (mb_x, mb_y) = mb_xy(cur, mb_idx);
    let x0 = mb_x * 16;
    let y0 = mb_y * 16;
    // Luma
    if is_nxn {
        for by in 0..4usize {
            for bx in 0..4usize {
                let blk = by * 4 + bx;
                let mode = info.intra4_mode[blk];
                let pred = {
                    let ctx = IntraCtx::new(&cur.picture, &cur.mb_infos, cur.width_mbs, mb_x, mb_y, slice_id);
                    predict_luma_4x4(&ctx, x0 + bx * 4, y0 + by * 4, mode)
                };
                let mut w = dequant_4x4(&luma_levels[blk], qp);
                w[0][0] = 0;
                let residual = inverse_transform_4x4(&w);
                for yy in 0..4 {
                    for xx in 0..4 {
                        let v = pred[yy * 4 + xx] as i32 + residual[yy][xx];
                        cur.picture.y.set(x0 + bx * 4 + xx, y0 + by * 4 + yy, clip_sample(v));
                    }
                }
            }
        }
    } else {
        let pred16 = {
            let ctx = IntraCtx::new(&cur.picture, &cur.mb_infos, cur.width_mbs, mb_x, mb_y, slice_id);
            predict_luma_16(&ctx, x0, y0, intra16_pred)
        };
        // DC Hadamard
        let mut dc_quant = [[0i32; 4]; 4];
        if cbp_luma_pattern != 0 {
            for yy in 0..4 {
                for xx in 0..4 {
                    let lvl = luma_dc_levels[yy * 4 + xx];
                    dc_quant[yy][xx] = dequant_dc(lvl, qp);
                }
            }
        }
        let dc_coeff = inverse_hadamard_4x4(&dc_quant);
        for by in 0..4usize {
            for bx in 0..4usize {
                let blk = by * 4 + bx;
                let mut w = dequant_4x4(&luma_levels[blk], qp);
                w[0][0] = if cbp_luma_pattern != 0 { dc_coeff[by][bx] } else { 0 };
                let residual = inverse_transform_4x4(&w);
                for yy in 0..4 {
                    for xx in 0..4 {
                        let p = pred16[(by * 4 + yy) * 16 + (bx * 4 + xx)] as i32;
                        cur.picture.y.set(x0 + bx * 4 + xx, y0 + by * 4 + yy, clip_sample(p + residual[yy][xx]));
                    }
                }
            }
        }
    }
    // Chroma (4:2:0, 8x8 per component)
    if cur.sps.chroma_format_idc == 1 {
        for comp in 1..3usize {
            let pred = {
                let ctx = IntraCtx::new(&cur.picture, &cur.mb_infos, cur.width_mbs, mb_x, mb_y, slice_id);
                predict_chroma(&ctx, comp, mb_x * 8, mb_y * 8, chroma_mode)
            };
            // DC Hadamard 2x2
            let mut dc_quant = [[0i32; 2]; 2];
            if cbp_chroma != 0 {
                let lv = &chroma_dc_levels[comp - 1];
                for yy in 0..2 {
                    for xx in 0..2 {
                        dc_quant[yy][xx] = dequant_dc(lv[yy * 2 + xx], chroma_qp);
                    }
                }
            }
            let dc_coeff = inverse_hadamard_2x2(&dc_quant);
            for by in 0..2usize {
                for bx in 0..2usize {
                    let blk = by * 2 + bx;
                    let mut w = dequant_4x4(&chroma_ac_levels[comp - 1][blk], chroma_qp);
                    w[0][0] = if cbp_chroma != 0 { dc_coeff[by][bx] } else { 0 };
                    let residual = inverse_transform_4x4(&w);
                    for yy in 0..4 {
                        for xx in 0..4 {
                            let p = pred[(by * 4 + yy) * 8 + (bx * 4 + xx)] as i32;
                            cur.picture.plane_mut(comp).set(mb_x * 8 + bx * 4 + xx, mb_y * 8 + by * 4 + yy, clip_sample(p + residual[yy][xx]));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn reconstruct_inter(
    cur: &mut CurrentPicture,
    sh: &SliceHeader,
    mb_idx: usize,
    info: &mut MbInfo,
    partitions: &[Partition],
    qp: i32,
    chroma_qp: i32,
    luma_levels: &[[i32; 16]],
    chroma_ac_levels: &[[[i32; 16]; 4]],
    chroma_dc_levels: &[[i32; 4]; 2],
    cbp_chroma: u8,
    _cbp_luma_pattern: u32,
    is_skip: bool,
) -> Result<()> {
    let (mb_x, mb_y) = mb_xy(cur, mb_idx);
    let x0 = mb_x * 16;
    let y0 = mb_y * 16;
    let _ = info;
    // Luma prediction per partition + residual
    let mut luma_residual = [[0i32; 16]; 16];
    for blk in 0..16 {
        let mut w = dequant_4x4(&luma_levels[blk], qp);
        let residual = inverse_transform_4x4(&w);
        w[0][0] = w[0][0]; // (kept for clarity; dequant already includes DC)
        luma_residual[blk] = {
            let mut r = [0i32; 16];
            for yy in 0..4 {
                for xx in 0..4 {
                    r[yy * 4 + xx] = residual[yy][xx];
                }
            }
            r
        };
    }
    let mut chroma_residual: [[i32; 16]; 8] = [[0; 16]; 8];
    if cbp_chroma != 0 {
        // Chroma DC is handled via DC levels below; here AC blocks only
        // when cbp_chroma==2. NOTE: inter chroma DC blocks were parsed
        // into chroma_dc_levels in decode_one_mb, but reconstruct_inter
        // does not receive them; DC handling for inter chroma is added
        // via the caller-visible field below (see note).
        let _ = chroma_residual;
    }
    // Build luma prediction image for this MB and add residual.
    let mut pred_luma = vec![0i32; 16 * 16];
    let mut pred_chroma: [[i32; 8 * 8]; 2] = [[0; 64]; 2];
    for part in partitions {
        let rel_x = part.x - x0;
        let rel_y = part.y - y0;
        let mut block_luma: Vec<i32> = Vec::new();
        let mut block_chroma: [Vec<i32>; 2] = [Vec::new(), Vec::new()];
        let mut lists: Vec<(usize, [i32; 2], i8, bool)> = Vec::new(); // list, mv, ref, weighted?
        if part.use_l0 {
            lists.push((0, part.mv0, part.ref0, sh.has_pred_weight_l0));
        }
        if part.use_l1 {
            lists.push((1, part.mv1, part.ref1, sh.has_pred_weight_l1));
        }
        if lists.is_empty() {
            lists.push((0, [0, 0], 0, false));
        }
        for (list, mv, ref_idx, weighted_flag) in &lists {
            let ref_pic = cur.ref_lists[*list].get(*ref_idx as usize).cloned();
            let rp = match ref_pic {
                Some(p) => p,
                None => return Err(Error::Invalid("reference index out of range")),
            };
            let samples = mc_luma(&rp, part.x as i32, part.y as i32, part.w, part.h, mv[0], mv[1]);
            let weighted_samples: Vec<i32> = if *weighted_flag {
                let wtab = if *list == 0 { &sh.pred_weight_l0 } else { &sh.pred_weight_l1 };
                let w = wtab.get(*ref_idx as usize).copied();
                match w {
                    Some(w) => samples.iter().map(|&s| weighted_sample(s, &w, w.luma_flag, sh.luma_log2_weight_denom, 0)).collect(),
                    None => samples,
                }
            } else {
                samples
            };
            if block_luma.is_empty() {
                block_luma = weighted_samples;
            } else {
                for i in 0..block_luma.len() {
                    block_luma[i] = (block_luma[i] + weighted_samples[i] + 1) >> 1;
                }
            }
            // Chroma
            for comp in 0..2 {
                let csamples = mc_chroma(&rp, comp + 1, part.x as i32, part.y as i32, part.w, part.h, mv[0], mv[1]);
                let wsamples: Vec<i32> = if *weighted_flag {
                    let wtab = if *list == 0 { &sh.pred_weight_l0 } else { &sh.pred_weight_l1 };
                    let w = wtab.get(*ref_idx as usize).copied();
                    match w {
                        Some(w) => csamples.iter().map(|&s| weighted_sample(s, &w, w.chroma_flag, sh.chroma_log2_weight_denom, comp + 1)).collect(),
                        None => csamples,
                    }
                } else {
                    csamples
                };
                if block_chroma[comp].is_empty() {
                    block_chroma[comp] = wsamples;
                } else {
                    for i in 0..block_chroma[comp].len() {
                        block_chroma[comp][i] = (block_chroma[comp][i] + wsamples[i] + 1) >> 1;
                    }
                }
            }
        }
        for yy in 0..part.h {
            for xx in 0..part.w {
                pred_luma[(rel_y + yy) * 16 + (rel_x + xx)] = block_luma[yy * part.w + xx];
            }
        }
        // Chroma block dims: half resolution (420)
        let cw = part.w / 2;
        let ch = part.h / 2;
        for comp in 0..2 {
            for yy in 0..ch {
                for xx in 0..cw {
                    pred_chroma[comp][(rel_y / 2 + yy) * 8 + (rel_x / 2 + xx)] = block_chroma[comp][yy * cw + xx];
                }
            }
        }
    }
    let _ = is_skip;
    // Write luma with residual
    for by in 0..4usize {
        for bx in 0..4usize {
            let blk = by * 4 + bx;
            for yy in 0..4 {
                for xx in 0..4 {
                    let v = pred_luma[(by * 4 + yy) * 16 + (bx * 4 + xx)] + luma_residual[blk][yy * 4 + xx];
                    cur.picture.y.set(x0 + bx * 4 + xx, y0 + by * 4 + yy, clip_sample(v));
                }
            }
        }
    }
    // Chroma with residual (AC blocks + DC handled in caller via levels;
    // inter chroma DC levels are passed through chroma_ac_levels DC
    // positions by decode_one_mb only for cbp_chroma==2 AC; the DC-only
    // case (cbp_chroma==1) has no AC residual.)
    if cur.sps.chroma_format_idc == 1 {
        for comp in 0..2 {
            for by in 0..2usize {
                for bx in 0..2usize {
                    let blk = by * 2 + bx;
                    let mut w = dequant_4x4(&chroma_ac_levels[comp][blk], chroma_qp);
                    if cbp_chroma != 0 {
                        // DC coefficient from the 2x2 Hadamard DC block.
                        let mut dc_quant = [[0i32; 2]; 2];
                        let lv = &chroma_dc_levels[comp];
                        for yy2 in 0..2 {
                            for xx2 in 0..2 {
                                dc_quant[yy2][xx2] = dequant_dc(lv[yy2 * 2 + xx2], chroma_qp);
                            }
                        }
                        let dc_coeff = inverse_hadamard_2x2(&dc_quant);
                        w[0][0] = dc_coeff[by][bx];
                    } else {
                        w[0][0] = 0;
                    }
                    let residual = inverse_transform_4x4(&w);
                    for yy in 0..4 {
                        for xx in 0..4 {
                            let p = pred_chroma[comp][(by * 4 + yy) * 8 + (bx * 4 + xx)];
                            cur.picture.plane_mut(comp + 1).set(mb_x * 8 + bx * 4 + xx, mb_y * 8 + by * 4 + yy, clip_sample(p + residual[yy][xx]));
                        }
                    }
                    let _ = &mut w;
                }
            }
        }
    }
    Ok(())
}

/// Luma motion compensation. mv in quarter-pel units.
/// Half-pel samples use the 6-tap (1,-5,20,20,-5,1) filter; quarter-pel
/// samples are averages of neighbouring half-pel-grid samples (8.4.2.5).
fn mc_luma(ref_pic: &Picture, x: i32, y: i32, w: usize, h: usize, mvx: i32, mvy: i32) -> Vec<i32> {
    let plane = &ref_pic.y;
    let get = |sx: i32, sy: i32| -> i32 { plane.get_clamped(sx as isize, sy as isize) as i32 };
    let ix = mvx >> 2;
    let iy = mvy >> 2;
    let fx = mvx & 3;
    let fy = mvy & 3;
    let bx = x + ix;
    let by = y + iy;
    // Integer sample at offset (dx,dy) from block origin.
    let ii = |dx: i32, dy: i32| -> i32 { get(bx + dx, by + dy) };
    let hh = |dx: i32, dy: i32| -> i32 {
        (ii(dx - 2, dy) - 5 * ii(dx - 1, dy) + 20 * ii(dx, dy) + 20 * ii(dx + 1, dy)
            - 5 * ii(dx + 2, dy) + ii(dx + 3, dy) + 16) >> 5
    };
    let vv = |dx: i32, dy: i32| -> i32 {
        (ii(dx, dy - 2) - 5 * ii(dx, dy - 1) + 20 * ii(dx, dy) + 20 * ii(dx, dy + 1)
            - 5 * ii(dx, dy + 2) + ii(dx, dy + 3) + 16) >> 5
    };
    let dd = |dx: i32, dy: i32| -> i32 {
        let h = |ey: i32| -> i32 {
            (ii(dx - 2, ey) - 5 * ii(dx - 1, ey) + 20 * ii(dx, ey) + 20 * ii(dx + 1, ey)
                - 5 * ii(dx + 2, ey) + ii(dx + 3, ey) + 16) >> 5
        };
        (h(dy - 2) - 5 * h(dy - 1) + 20 * h(dy) + 20 * h(dy + 1) - 5 * h(dy + 2) + h(dy + 3) + 16) >> 5
    };
    let mut out = vec![0i32; w * h];
    for yy in 0..h as i32 {
        for xx in 0..w as i32 {
            let v = match (fx, fy) {
                (0, 0) => ii(xx, yy),
                (2, 0) => hh(xx, yy),
                (1, 0) => (ii(xx, yy) + hh(xx, yy) + 1) >> 1,
                (3, 0) => (ii(xx + 1, yy) + hh(xx, yy) + 1) >> 1,
                (0, 2) => vv(xx, yy),
                (0, 1) => (ii(xx, yy) + vv(xx, yy) + 1) >> 1,
                (0, 3) => (ii(xx, yy + 1) + vv(xx, yy) + 1) >> 1,
                (2, 2) => dd(xx, yy),
                (1, 1) => (((ii(xx, yy) + hh(xx, yy) + 1) >> 1) + ((vv(xx, yy) + dd(xx, yy) + 1) >> 1) + 1) >> 1,
                (1, 2) => (vv(xx, yy) + dd(xx, yy) + 1) >> 1,
                (1, 3) => (((ii(xx, yy + 1) + hh(xx, yy + 1) + 1) >> 1) + ((vv(xx, yy) + dd(xx, yy) + 1) >> 1) + 1) >> 1,
                (3, 1) => (((ii(xx + 1, yy) + hh(xx, yy) + 1) >> 1) + ((vv(xx + 1, yy) + dd(xx, yy) + 1) >> 1) + 1) >> 1,
                (3, 2) => (vv(xx + 1, yy) + dd(xx, yy) + 1) >> 1,
                (3, 3) => (((ii(xx + 1, yy + 1) + hh(xx, yy + 1) + 1) >> 1) + ((vv(xx + 1, yy) + dd(xx, yy) + 1) >> 1) + 1) >> 1,
                (2, 1) => (hh(xx, yy) + dd(xx, yy) + 1) >> 1,
                (2, 3) => (hh(xx, yy + 1) + dd(xx, yy) + 1) >> 1,
                _ => ii(xx, yy),
            };
            out[yy as usize * w + xx as usize] = v;
        }
    }
    out
}




fn chroma_mv_from_luma(mv: i32) -> i32 {
    // Round mv/2 to nearest, half away from zero (units: 1/4 chroma pel).
    if mv >= 0 {
        (mv + 1) >> 1
    } else {
        -(((-mv) + 1) >> 1)
    }
}

fn mc_chroma(ref_pic: &Picture, comp: usize, x: i32, y: i32, w: usize, h: usize, mvx: i32, mvy: i32) -> Vec<i32> {
    let plane = ref_pic.plane(comp);
    let get = |sx: i32, sy: i32| -> i32 { plane.get_clamped(sx as isize, sy as isize) as i32 };
    let cmvx = chroma_mv_from_luma(mvx);
    let cmvy = chroma_mv_from_luma(mvy);
    let ix = cmvx >> 2;
    let iy = cmvy >> 2;
    let fx = (cmvx & 3) as i32;
    let fy = (cmvy & 3) as i32;
    // 4:2:0 chroma block origin
    let cx0 = x / 2;
    let cy0 = y / 2;
    let cw = (w / 2) as i32;
    let ch = (h / 2) as i32;
    let bx = cx0 + ix;
    let by = cy0 + iy;
    let mut out = vec![0i32; (cw * ch) as usize];
    for yy in 0..ch {
        for xx in 0..cw {
            // bilinear separable with rounding
            let s00 = get(bx + xx, by + yy);
            let s10 = get(bx + xx + 1, by + yy);
            let s01 = get(bx + xx, by + yy + 1);
            let s11 = get(bx + xx + 1, by + yy + 1);
            let top = ((4 - fx) * s00 + fx * s10 + 2) >> 2;
            let bot = ((4 - fx) * s01 + fx * s11 + 2) >> 2;
            let v = ((4 - fy) * top + fy * bot + 2) >> 2;
            out[(yy * cw + xx) as usize] = v;
        }
    }
    out
}


#[cfg(test)]
mod median_tests {
    use super::*;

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
        let mut infos = vec![MbInfo::default(); 4];
        for info in infos.iter_mut() {
            info.decoded = true;
            info.slice_id = 0;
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
        // Current MB (1,1) at luma (16,16) in a 2x2 MB grid.
        // A = MB(0,1) bottom-right cell (sample (15,31) -> cell 15): (10, 0)
        set_mv(2, 15, [10, 0]);
        // B = MB(1,0) bottom-right cell (sample (31,15) -> cell 15): (0, 20)
        set_mv(1, 15, [0, 20]);
        // C falls back to D = MB(0,0) bottom-right cell (sample (15,15)): (5, 5)
        set_mv(0, 15, [5, 5]);
        let cur = CurrentPicture {
            picture: Picture::new(32, 32, 32, 32, 8, 1),
            sps,
            pps,
            frame_num: 0,
            pic_num: 0,
            poc: 0,
            is_idr: false,
            nal_ref_idc: 0,
            mb_infos: infos,
            width_mbs: 2,
            height_mbs: 2,
            next_slice_id: 0,
            ref_lists: [Vec::new(), Vec::new()],
            ref_pocs: [Vec::new(), Vec::new()],
            first_slice: SliceHeader::default(),
            rbsp: Vec::new(),
            tu_counter: 1,
            epoch: 0,
        };
        // Median of (10,0),(0,20),(5,5) is (5,5); priority-A would be (10,0).
        assert_eq!(skip_mvp(&cur, 0, 16, 16), [5, 5]);
    }
}
