//! CABAC slice-data decoding (H.266 7.3.11, 8.4, 8.7): CTU/CU/TU
//! traversal, intra prediction, residual coding, inverse
//! quantization and DCT-II transform for I slices.
//!
//! Implemented: dual-tree and single-tree intra partitioning
//! (QT/BT/TT), intra luma/chroma mode derivation (MPM list, DM),
//! planar/DC/angular (incl. wide-angle) prediction with reference
//! filtering and position-dependent filtering, CCLM, residual
//! decoding (pass-1/pass-2 Rice elements), transform-skip residuals
//! via residual_coding, inverse quantization with chroma QP tables
//! and CU/QG QP derivation, and the DCT-II inverse transform.
//!
//! Named `Unsupported` rejections at the syntax point signalled:
//! inter prediction, IBC, palette, ACT, MIP, ISP, MRL reference
//! lines > 0, BDPCM, joint CbCr residuals, explicit/implicit MTS
//! transforms, LFNST, and the residual_ts_coding path. Loop
//! filters are gated in the slice header (see `decoder`).

use crate::cabac::{clip3, Cabac};
use crate::decoder::{PictureLayout, Picture};
use crate::error::{Error, Result};
use crate::param::{Pps, Sps};
use crate::picture::PictureHeader;
use crate::slice::SliceHeader;
use crate::spec_tables::DCT2_MATRIX;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TreeType {
    Single,
    DualLuma,
    DualChroma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModeType {
    All,
    Intra,
    Inter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MttMode {
    BtVer,
    BtHor,
    TtVer,
    TtHor,
}

struct CuState {
    x0: i32,
    y0: i32,
    cbw: i32,
    cbh: i32,
    tree: TreeType,
    ch_type: usize,
    luma_mode: Option<i32>,
    chroma_mode: Option<i32>,
    bdpcm_y: bool,
    bdpcm_c: bool,
    qp_pred: i32,
    qp_y_final: Option<i32>,
    lfnst_dc_only: bool,
    lfnst_zero_out: bool,
    mts_dc_only: bool,
    mts_zero_out: bool,
    pending: Vec<PendingTu>,
}

struct PendingTu {
    x_cmp: i32,
    y_cmp: i32,
    w: i32,
    h: i32,
    cidx: usize,
    levels: Option<Vec<i32>>,
    ts_flag: bool,
}

pub struct SliceDecoder<'a> {
    sps: &'a Sps,
    pps: &'a Pps,
    ph: &'a PictureHeader,
    sh: &'a SliceHeader,
    cabac: Cabac<'a>,
    // picture geometry (PPS dims)
    w: i32,
    h: i32,
    sub_w: i32,
    sub_h: i32,
    comp_w: [i32; 3],
    comp_h: [i32; 3],
    bitdepth: i32,
    ctb_log2: i32,
    ctb_size: i32,
    // reconstructed planes (pre-loop-filter), component coords
    planes: [Vec<i32>; 3],
    // luma-grid (w*h) arrays
    avail: [Vec<bool>; 3],
    cbw: [Vec<i32>; 2],
    cbh: [Vec<i32>; 2],
    cqt_depth: [Vec<i32>; 2],
    cb_pos_x: [Vec<i32>; 2],
    cb_pos_y: [Vec<i32>; 2],
    cu_pred_intra: [Vec<bool>; 2],
    intra_y: Vec<i32>,
    intra_c: Vec<i32>,
    intra_mip: Vec<bool>,
    cu_skip: Vec<bool>,
    isp_mode: Vec<bool>,
    qpy_grid: Vec<i32>,
    mtt_split: HashMap<(i32, i32, i32), MttMode>,
    tu_y_coded: HashMap<(i32, i32), bool>,
    tu_cb_coded: HashMap<(i32, i32), bool>,
    tu_cr_coded: HashMap<(i32, i32), bool>,
    ts_flag_map: HashMap<(i32, i32, usize), bool>,
    diag_cache: HashMap<(u32, u32), Vec<(u32, u32)>>,
    // derived partition params (intra slice, PH-effective values)
    min_cb_log2: i32,
    min_qt_log2_y: i32,
    min_qt_log2_c: i32,
    max_bt_size_y: i32,
    max_tt_size_y: i32,
    max_bt_size_c: i32,
    max_tt_size_c: i32,
    max_mtt_depth_y: i32,
    max_mtt_depth_c: i32,
    max_tb_size_y: i32,
    max_ts_size: i32,
    // QP derivation state
    slice_qp_y: i32,
    qp_bd_offset: i32,
    cu_qg_top_left: (i32, i32),
    is_cu_qp_delta_coded: bool,
    cu_qp_delta_val: i32,
    cu_chroma_qp_offset_coded: bool,
    cu_qp_offset_cb: i32,
    cu_qp_offset_cr: i32,
    cu_qp_offset_cbcr: i32,
    last_luma_cu_qpy: i32,
    prev_qg_qpy: i32,
    first_qg_in_slice: bool,
    chroma_qp_tables: [Vec<i32>; 3],
    tile_col_bounds_set: Vec<i32>,
}

impl<'a> SliceDecoder<'a> {
    pub fn new(
        sps: &'a Sps,
        pps: &'a Pps,
        ph: &'a PictureHeader,
        sh: &'a SliceHeader,
        layout: &'a PictureLayout,
        cabac_data: &'a [u8],
    ) -> Result<Self> {
        let w = pps.pic_width_in_luma_samples as i32;
        let h = pps.pic_height_in_luma_samples as i32;
        if (w as i64) * (h as i64) > (1i64 << 26) {
            return Err(Error::Unsupported(
                "picture exceeds implemented sample budget (max 2^26 luma samples)",
            ));
        }
        let sub_w = if sps.chroma_format_idc == 0 { 1 } else { 2 };
        let sub_h = if sps.chroma_format_idc == 1 { 2 } else { 1 };
        let comp_w = [
            w,
            (w + sub_w - 1) / sub_w,
            (w + sub_w - 1) / sub_w,
        ];
        let comp_h = [
            h,
            (h + sub_h - 1) / sub_h,
            (h + sub_h - 1) / sub_h,
        ];
        if sps.chroma_format_idc == 0 {
            // monochrome: chroma planes unused
        }
        let bitdepth = sps.bit_depth_luma() as i32;
        let qp_bd_offset = 6 * sps.bitdepth_minus8 as i32;
        let slice_qp_y = sh.slice_qp_y;
        let mut cabac = Cabac::new(cabac_data)?;
        cabac.init_contexts(slice_qp_y);
        let n_luma = (w * h) as usize;
        let grid = |fill: i32| vec![fill; n_luma];
        let min_cb_log2 = sps.log2_min_luma_coding_block_size_minus2 as i32 + 2;
        let min_qt_log2_y =
            min_cb_log2 + ph.log2_diff_min_qt_min_cb_intra_slice_luma as i32;
        let min_qt_log2_c =
            min_cb_log2 + ph.log2_diff_min_qt_min_cb_intra_slice_chroma as i32;
        let chroma_qp_tables = build_chroma_qp_tables(sps, qp_bd_offset);
        let tile_col_bounds_set: Vec<i32> = layout
            .tile_col_bounds_ctb
            .iter()
            .map(|&b| b as i32 * layout.ctb_size as i32)
            .collect();
        Ok(SliceDecoder {
            sps,
            pps,
            ph,
            sh,
            cabac,
            w,
            h,
            sub_w,
            sub_h,
            comp_w,
            comp_h,
            bitdepth,
            ctb_log2: layout.ctb_log2_size as i32,
            ctb_size: layout.ctb_size as i32,
            planes: [
                vec![0; (comp_w[0] * comp_h[0]) as usize],
                vec![0; (comp_w[1] * comp_h[1]) as usize],
                vec![0; (comp_w[2] * comp_h[2]) as usize],
            ],
            avail: [vec![false; n_luma], vec![false; n_luma], vec![false; n_luma]],
            cbw: [grid(0), grid(0)],
            cbh: [grid(0), grid(0)],
            cqt_depth: [grid(0), grid(0)],
            cb_pos_x: [grid(-1), grid(-1)],
            cb_pos_y: [grid(-1), grid(-1)],
            cu_pred_intra: [vec![false; n_luma], vec![false; n_luma]],
            intra_y: grid(0),
            intra_c: grid(0),
            intra_mip: vec![false; n_luma],
            cu_skip: vec![false; n_luma],
            isp_mode: vec![false; n_luma],
            qpy_grid: grid(slice_qp_y),
            mtt_split: HashMap::new(),
            tu_y_coded: HashMap::new(),
            tu_cb_coded: HashMap::new(),
            tu_cr_coded: HashMap::new(),
            ts_flag_map: HashMap::new(),
            diag_cache: HashMap::new(),
            min_cb_log2,
            min_qt_log2_y,
            min_qt_log2_c,
            max_bt_size_y: 1 << (min_qt_log2_y
                + ph.log2_diff_max_bt_min_qt_intra_slice_luma as i32),
            max_tt_size_y: 1 << (min_qt_log2_y
                + ph.log2_diff_max_tt_min_qt_intra_slice_luma as i32),
            max_bt_size_c: 1 << (min_qt_log2_c
                + ph.log2_diff_max_bt_min_qt_intra_slice_chroma as i32),
            max_tt_size_c: 1 << (min_qt_log2_c
                + ph.log2_diff_max_tt_min_qt_intra_slice_chroma as i32),
            max_mtt_depth_y: ph.max_mtt_hierarchy_depth_intra_slice_luma as i32,
            max_mtt_depth_c: ph.max_mtt_hierarchy_depth_intra_slice_chroma as i32,
            max_tb_size_y: if sps.max_luma_transform_size_64_flag { 64 } else { 32 },
            max_ts_size: if sps.transform_skip_enabled_flag {
                1 << (sps.log2_transform_skip_max_size_minus2 + 2)
            } else {
                0
            },
            slice_qp_y,
            qp_bd_offset,
            cu_qg_top_left: (0, 0),
            is_cu_qp_delta_coded: false,
            cu_qp_delta_val: 0,
            cu_chroma_qp_offset_coded: false,
            cu_qp_offset_cb: 0,
            cu_qp_offset_cr: 0,
            cu_qp_offset_cbcr: 0,
            last_luma_cu_qpy: slice_qp_y,
            prev_qg_qpy: slice_qp_y,
            first_qg_in_slice: true,
            chroma_qp_tables,
            tile_col_bounds_set,
        })
    }

    fn idx(&self, x: i32, y: i32) -> usize {
        (y * self.w + x) as usize
    }

    pub fn decode_picture(&mut self) -> Result<Picture> {
        let nctbx = (self.w + self.ctb_size - 1) / self.ctb_size;
        let nctby = (self.h + self.ctb_size - 1) / self.ctb_size;
        for cty in 0..nctby {
            for ctx in 0..nctbx {
                self.decode_ctu(ctx * self.ctb_size, cty * self.ctb_size)?;
            }
        }
        let eos = self.cabac.dec_terminate()?;
        if eos != 1 {
            return Err(Error::Decode("end_of_slice_one_bit != 1"));
        }
        // Materialize planes as cropped component rows.
        let mut planes = Vec::new();
        for c in 0..3 {
            let (cw, ch) = (self.comp_w[c], self.comp_h[c]);
            let mut data = Vec::with_capacity((cw * ch) as usize);
            for y in 0..ch {
                for x in 0..cw {
                    data.push(self.planes[c][(y * cw + x) as usize] as u16);
                }
            }
            planes.push((cw as u32, ch as u32, data));
        }
        if self.sps.chroma_format_idc == 0 {
            planes.truncate(1);
            while planes.len() < 3 {
                planes.push((0, 0, Vec::new()));
            }
        }
        Ok(Picture {
            width: self.w as u32,
            height: self.h as u32,
            bit_depth_luma: self.bitdepth as u32,
            chroma_format_idc: self.sps.chroma_format_idc,
            planes,
        })
    }

    fn decode_ctu(&mut self, x0: i32, y0: i32) -> Result<()> {
        if self.sps.qtbtt_dual_tree_intra_flag {
            self.dual_tree_split(x0, y0, self.ctb_size, 0)
        } else {
            self.coding_tree(CtArgs {
                x0,
                y0,
                cbw: self.ctb_size,
                cbh: self.ctb_size,
                qg_on_y: true,
                qg_on_c: true,
                cb_subdiv: 0,
                cqt_depth: 0,
                mtt_depth: 0,
                depth_offset: 0,
                part_idx: 0,
                tree: TreeType::Single,
                mode: ModeType::All,
            })
        }
    }

    fn dual_tree_split(&mut self, x0: i32, y0: i32, cb_size: i32, cqt_depth: i32) -> Result<()> {
        if cb_size > 64 {
            let half = cb_size / 2;
            let x1 = x0 + half;
            let y1 = y0 + half;
            self.dual_tree_split(x0, y0, half, cqt_depth + 1)?;
            if x1 < self.w {
                self.dual_tree_split(x1, y0, half, cqt_depth + 1)?;
            }
            if y1 < self.h {
                self.dual_tree_split(x0, y1, half, cqt_depth + 1)?;
            }
            if x1 < self.w && y1 < self.h {
                self.dual_tree_split(x1, y1, half, cqt_depth + 1)?;
            }
            Ok(())
        } else {
            self.coding_tree(CtArgs {
                x0,
                y0,
                cbw: cb_size,
                cbh: cb_size,
                qg_on_y: true,
                qg_on_c: false,
                cb_subdiv: 2 * cqt_depth,
                cqt_depth,
                mtt_depth: 0,
                depth_offset: 0,
                part_idx: 0,
                tree: TreeType::DualLuma,
                mode: ModeType::All,
            })?;
            self.coding_tree(CtArgs {
                x0,
                y0,
                cbw: cb_size,
                cbh: cb_size,
                qg_on_y: false,
                qg_on_c: true,
                cb_subdiv: 2 * cqt_depth,
                cqt_depth,
                mtt_depth: 0,
                depth_offset: 0,
                part_idx: 0,
                tree: TreeType::DualChroma,
                mode: ModeType::All,
            })
        }
    }

    fn cu_qp_delta_subdiv(&self) -> i32 {
        self.ph.cu_qp_delta_subdiv_intra_slice as i32
    }

    fn cu_chroma_qp_offset_subdiv(&self) -> i32 {
        self.ph.cu_chroma_qp_offset_subdiv_intra_slice as i32
    }

    fn coding_tree(&mut self, a: CtArgs) -> Result<()> {
        let (min_qt_size, max_bt_size, max_tt_size, max_mtt)
            = if a.tree == TreeType::DualChroma {
                (
                    1i32 << self.min_qt_log2_c,
                    self.max_bt_size_c,
                    self.max_tt_size_c,
                    self.max_mtt_depth_c + a.depth_offset,
                )
            } else {
                (
                    1i32 << self.min_qt_log2_y,
                    self.max_bt_size_y,
                    self.max_tt_size_y,
                    self.max_mtt_depth_y + a.depth_offset,
                )
            };
        let _ = min_qt_size;
        let allow_qt = self.allow_qt(a.cbw, a.mtt_depth, a.tree, a.mode);
        let allow_bt_ver =
            self.allow_bt(true, a.cbw, a.cbh, a.x0, a.y0, a.mtt_depth, max_mtt, max_bt_size, min_qt_size, a.part_idx, a.tree, a.mode);
        let allow_bt_hor =
            self.allow_bt(false, a.cbw, a.cbh, a.x0, a.y0, a.mtt_depth, max_mtt, max_bt_size, min_qt_size, a.part_idx, a.tree, a.mode);
        let allow_tt_ver =
            self.allow_tt(true, a.cbw, a.cbh, a.x0, a.y0, a.mtt_depth, max_mtt, max_tt_size, a.tree, a.mode);
        let allow_tt_hor =
            self.allow_tt(false, a.cbw, a.cbh, a.x0, a.y0, a.mtt_depth, max_mtt, max_tt_size, a.tree, a.mode);
        let ch_type = if a.tree == TreeType::DualChroma { 1 } else { 0 };
        let mut split_cu = false;
        if (allow_bt_ver || allow_bt_hor || allow_tt_ver || allow_tt_hor || allow_qt)
            && a.x0 + a.cbw <= self.w
            && a.y0 + a.cbh <= self.h
        {
            let allows = (allow_bt_ver, allow_bt_hor, allow_tt_ver, allow_tt_hor, allow_qt);
            let inc = self.ctxinc_split_cu(a.x0, a.y0, a.cbw, a.cbh, allows, ch_type);
            split_cu = self.cabac.dec_bin(59, inc as u16)? != 0;
        }
        // Quantization-group resets (syntax order: after split_cu_flag).
        if self.pps.cu_qp_delta_enabled_flag
            && a.qg_on_y
            && a.cb_subdiv <= self.cu_qp_delta_subdiv()
        {
            self.cu_qg_top_left = (a.x0, a.y0);
            self.is_cu_qp_delta_coded = false;
            self.cu_qp_delta_val = 0;
            if self.first_qg_in_slice {
                self.prev_qg_qpy = self.slice_qp_y;
                self.first_qg_in_slice = false;
            } else {
                self.prev_qg_qpy = self.last_luma_cu_qpy;
            }
        }
        if self.sh.cu_chroma_qp_offset_enabled_flag
            && a.qg_on_c
            && a.cb_subdiv <= self.cu_chroma_qp_offset_subdiv()
        {
            self.cu_chroma_qp_offset_coded = false;
            self.cu_qp_offset_cb = 0;
            self.cu_qp_offset_cr = 0;
            self.cu_qp_offset_cbcr = 0;
        }
        if !split_cu {
            return self.coding_unit(a.x0, a.y0, a.cbw, a.cbh, a.cqt_depth, a.tree, a.mode);
        }
        // split_qt_flag
        let mut split_qt = false;
        if (allow_bt_ver || allow_bt_hor || allow_tt_ver || allow_tt_hor) && allow_qt {
            let inc = self.ctxinc_split_qt(a.x0, a.y0, a.cqt_depth, ch_type);
            split_qt = self.cabac.dec_bin(60, inc as u16)? != 0;
        } else if allow_qt {
            split_qt = true;
        }
        let mut mtt_mode: Option<MttMode> = None;
        if !split_qt {
            let mtt_vert = if (allow_bt_hor || allow_tt_hor) && (allow_bt_ver || allow_tt_ver) {
                let inc = self.ctxinc_mtt_vert(
                    a.x0,
                    a.y0,
                    a.cbw,
                    a.cbh,
                    (allow_bt_ver, allow_bt_hor, allow_tt_ver, allow_tt_hor, allow_qt),
                    ch_type,
                );
                self.cabac.dec_bin(61, inc as u16)? != 0
            } else if allow_bt_hor || allow_tt_hor {
                false
            } else {
                true
            };
            let mtt_bin = if (allow_bt_ver && allow_tt_ver && mtt_vert)
                || (allow_bt_hor && allow_tt_hor && !mtt_vert)
            {
                let inc = (2 * mtt_vert as u32) + if a.mtt_depth <= 1 { 1 } else { 0 };
                self.cabac.dec_bin(62, inc as u16)? != 0
            } else if !allow_bt_ver && !allow_bt_hor {
                false
            } else if !allow_tt_ver && !allow_tt_hor {
                true
            } else if allow_bt_hor && allow_tt_ver {
                !mtt_vert
            } else {
                mtt_vert
            };
            mtt_mode = Some(match (mtt_vert, mtt_bin) {
                (false, false) => MttMode::TtHor,
                (false, true) => MttMode::BtHor,
                (true, false) => MttMode::TtVer,
                (true, true) => MttMode::BtVer,
            });
            for yy in a.y0..a.y0 + a.cbh {
                for xx in a.x0..a.x0 + a.cbw {
                    self.mtt_split.insert((xx, yy, a.mtt_depth), mtt_mode.unwrap());
                }
            }
        }
        // ModeTypeCondition (7.4.12.4)
        let mtc = self.mode_type_condition(a.cbw, a.cbh, split_qt, mtt_mode, a.mode);
        let mode_type = match mtc {
            1 => ModeType::Intra,
            2 => {
                let inc = self.ctxinc_non_inter(a.x0, a.y0, ch_type);
                let non_inter = self.cabac.dec_bin(63, inc as u16)? != 0;
                if non_inter {
                    ModeType::Intra
                } else {
                    return Err(Error::Unsupported(
                        "inter prediction (non_inter_flag=0 in coding tree)",
                    ));
                }
            }
            _ => a.mode,
        };
        if mode_type == ModeType::Inter {
            return Err(Error::Unsupported(
                "inter prediction (MODE_TYPE_INTER coding tree)",
            ));
        }
        let tree_type = if mode_type == ModeType::Intra {
            TreeType::DualLuma
        } else {
            a.tree
        };
        if !split_qt {
            match mtt_mode.unwrap() {
                MttMode::BtVer => {
                    let doff = a.depth_offset + if a.x0 + a.cbw > self.w { 1 } else { 0 };
                    let x1 = a.x0 + a.cbw / 2;
                    self.coding_tree(CtArgs { cbw: a.cbw / 2, part_idx: 0, depth_offset: doff, mtt_depth: a.mtt_depth + 1, cb_subdiv: a.cb_subdiv + 1, tree: tree_type, mode: mode_type, ..a })?;
                    if x1 < self.w {
                        self.coding_tree(CtArgs { x0: x1, cbw: a.cbw / 2, part_idx: 1, depth_offset: doff, mtt_depth: a.mtt_depth + 1, cb_subdiv: a.cb_subdiv + 1, tree: tree_type, mode: mode_type, ..a })?;
                    }
                }
                MttMode::BtHor => {
                    let doff = a.depth_offset + if a.y0 + a.cbh > self.h { 1 } else { 0 };
                    let y1 = a.y0 + a.cbh / 2;
                    self.coding_tree(CtArgs { cbh: a.cbh / 2, part_idx: 0, depth_offset: doff, mtt_depth: a.mtt_depth + 1, cb_subdiv: a.cb_subdiv + 1, tree: tree_type, mode: mode_type, ..a })?;
                    if y1 < self.h {
                        self.coding_tree(CtArgs { y0: y1, cbh: a.cbh / 2, part_idx: 1, depth_offset: doff, mtt_depth: a.mtt_depth + 1, cb_subdiv: a.cb_subdiv + 1, tree: tree_type, mode: mode_type, ..a })?;
                    }
                }
                MttMode::TtVer => {
                    let x1 = a.x0 + a.cbw / 4;
                    let x2 = a.x0 + 3 * a.cbw / 4;
                    let qn_y = a.qg_on_y && (a.cb_subdiv + 2 <= self.cu_qp_delta_subdiv());
                    let qn_c = a.qg_on_c && (a.cb_subdiv + 2 <= self.cu_chroma_qp_offset_subdiv());
                    self.coding_tree(CtArgs { cbw: a.cbw / 4, qg_on_y: qn_y, qg_on_c: qn_c, part_idx: 0, mtt_depth: a.mtt_depth + 1, cb_subdiv: a.cb_subdiv + 2, tree: tree_type, mode: mode_type, ..a })?;
                    self.coding_tree(CtArgs { x0: x1, cbw: a.cbw / 2, qg_on_y: qn_y, qg_on_c: qn_c, part_idx: 1, mtt_depth: a.mtt_depth + 1, cb_subdiv: a.cb_subdiv + 2, tree: tree_type, mode: mode_type, ..a })?;
                    self.coding_tree(CtArgs { x0: x2, cbw: a.cbw / 4, qg_on_y: qn_y, qg_on_c: qn_c, part_idx: 2, mtt_depth: a.mtt_depth + 1, cb_subdiv: a.cb_subdiv + 2, tree: tree_type, mode: mode_type, ..a })?;
                }
                MttMode::TtHor => {
                    let y1 = a.y0 + a.cbh / 4;
                    let y2 = a.y0 + 3 * a.cbh / 4;
                    let qn_y = a.qg_on_y && (a.cb_subdiv + 2 <= self.cu_qp_delta_subdiv());
                    let qn_c = a.qg_on_c && (a.cb_subdiv + 2 <= self.cu_chroma_qp_offset_subdiv());
                    self.coding_tree(CtArgs { cbh: a.cbh / 4, qg_on_y: qn_y, qg_on_c: qn_c, part_idx: 0, mtt_depth: a.mtt_depth + 1, cb_subdiv: a.cb_subdiv + 2, tree: tree_type, mode: mode_type, ..a })?;
                    self.coding_tree(CtArgs { y0: y1, cbh: a.cbh / 2, qg_on_y: qn_y, qg_on_c: qn_c, part_idx: 1, mtt_depth: a.mtt_depth + 1, cb_subdiv: a.cb_subdiv + 2, tree: tree_type, mode: mode_type, ..a })?;
                    self.coding_tree(CtArgs { y0: y2, cbh: a.cbh / 4, qg_on_y: qn_y, qg_on_c: qn_c, part_idx: 2, mtt_depth: a.mtt_depth + 1, cb_subdiv: a.cb_subdiv + 2, tree: tree_type, mode: mode_type, ..a })?;
                }
            }
        } else {
            let x1 = a.x0 + a.cbw / 2;
            let y1 = a.y0 + a.cbh / 2;
            let child = CtArgs {
                cbw: a.cbw / 2,
                cbh: a.cbh / 2,
                cb_subdiv: a.cb_subdiv + 2,
                cqt_depth: a.cqt_depth + 1,
                mtt_depth: 0,
                depth_offset: 0,
                tree: tree_type,
                mode: mode_type,
                ..a
            };
            self.coding_tree(CtArgs { part_idx: 0, ..child })?;
            if x1 < self.w {
                self.coding_tree(CtArgs { x0: x1, part_idx: 1, ..child })?;
            }
            if y1 < self.h {
                self.coding_tree(CtArgs { y0: y1, part_idx: 2, ..child })?;
            }
            if y1 < self.h && x1 < self.w {
                self.coding_tree(CtArgs { x0: x1, y0: y1, part_idx: 3, ..child })?;
            }
        }
        if a.mode == ModeType::All && mode_type == ModeType::Intra {
            self.coding_tree(CtArgs {
                qg_on_y: false,
                qg_on_c: a.qg_on_c,
                tree: TreeType::DualChroma,
                mode: mode_type,
                ..a
            })?;
        }
        Ok(())
    }

    fn mode_type_condition(
        &self,
        cbw: i32,
        cbh: i32,
        split_qt: bool,
        mtt_mode: Option<MttMode>,
        mode_curr: ModeType,
    ) -> i32 {
        if self.sps.qtbtt_dual_tree_intra_flag {
            return 0;
        }
        if mode_curr != ModeType::All {
            return 0;
        }
        if self.sps.chroma_format_idc == 0 || self.sps.chroma_format_idc == 3 {
            return 0;
        }
        let mm = mtt_mode;
        let is_tt = matches!(mm, Some(MttMode::TtHor) | Some(MttMode::TtVer));
        let is_bt = matches!(mm, Some(MttMode::BtHor) | Some(MttMode::BtVer));
        if cbw * cbh == 64 && split_qt {
            return 1;
        }
        if cbw * cbh == 64 && !split_qt && is_tt {
            return 1;
        }
        if cbw * cbh == 32 && is_bt {
            return 1;
        }
        if (cbw * cbh == 64 && is_bt && self.sps.chroma_format_idc == 1)
            || (cbw * cbh == 128 && is_tt && self.sps.chroma_format_idc == 1)
            || (cbw == 8 && mm == Some(MttMode::BtVer))
            || (cbw == 16 && !split_qt && mm == Some(MttMode::TtVer))
        {
            // 1 + (sh_slice_type != I): only I slices reach slice
            // data decoding, so this is 1 here.
            return 1;
        }
        0
    }

    fn allow_qt(&self, cb_size: i32, mtt_depth: i32, tree: TreeType, mode: ModeType) -> bool {
        if tree != TreeType::DualChroma && cb_size <= (1 << self.min_qt_log2_y) {
            return false;
        }
        if tree == TreeType::DualChroma && cb_size <= (1 << self.min_qt_log2_c) {
            return false;
        }
        if mtt_depth != 0 {
            return false;
        }
        if tree == TreeType::DualChroma && cb_size / self.sub_w <= 4 {
            return false;
        }
        if tree == TreeType::DualChroma && mode == ModeType::Intra {
            return false;
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn allow_bt(
        &self,
        ver: bool,
        cbw: i32,
        cbh: i32,
        x0: i32,
        y0: i32,
        mtt_depth: i32,
        max_mtt: i32,
        max_bt: i32,
        min_qt: i32,
        part_idx: i32,
        tree: TreeType,
        mode: ModeType,
    ) -> bool {
        let cb_size = if ver { cbw } else { cbh };
        let parallel = if ver { MttMode::TtVer } else { MttMode::TtHor };
        let min_bt = 1i32 << self.min_cb_log2;
        if cb_size <= min_bt || cbw > max_bt || cbh > max_bt || mtt_depth >= max_mtt {
            return false;
        }
        if tree == TreeType::DualChroma && (cbw / self.sub_w) * (cbh / self.sub_h) <= 16 {
            return false;
        }
        if tree == TreeType::DualChroma && cbw / self.sub_w == 4 && ver {
            return false;
        }
        if tree == TreeType::DualChroma && mode == ModeType::Intra {
            return false;
        }
        if cbw * cbh == 32 && mode == ModeType::Inter {
            return false;
        }
        if ver && y0 + cbh > self.h {
            return false;
        }
        if ver && cbh > 64 && x0 + cbw > self.w {
            return false;
        }
        if !ver && cbw > 64 && y0 + cbh > self.h {
            return false;
        }
        if x0 + cbw > self.w && y0 + cbh > self.h && cbw > min_qt {
            return false;
        }
        if !ver && x0 + cbw > self.w && y0 + cbh <= self.h {
            return false;
        }
        if mtt_depth > 0
            && part_idx == 1
            && self.mtt_split.get(&(x0, y0, mtt_depth - 1)) == Some(&parallel)
        {
            return false;
        }
        if ver && cbw <= 64 && cbh > 64 {
            return false;
        }
        if !ver && cbw > 64 && cbh <= 64 {
            return false;
        }
        true
    }

    fn allow_tt(
        &self,
        ver: bool,
        cbw: i32,
        cbh: i32,
        x0: i32,
        y0: i32,
        mtt_depth: i32,
        max_mtt: i32,
        max_tt: i32,
        tree: TreeType,
        mode: ModeType,
    ) -> bool {
        let cb_size = if ver { cbw } else { cbh };
        let min_tt = 1i32 << self.min_cb_log2;
        if cb_size <= 2 * min_tt
            || cbw > i32::min(64, max_tt)
            || cbh > i32::min(64, max_tt)
            || mtt_depth >= max_mtt
            || x0 + cbw > self.w
            || y0 + cbh > self.h
        {
            return false;
        }
        if tree == TreeType::DualChroma && (cbw / self.sub_w) * (cbh / self.sub_h) <= 32 {
            return false;
        }
        if tree == TreeType::DualChroma && cbw / self.sub_w == 8 && ver {
            return false;
        }
        if tree == TreeType::DualChroma && mode == ModeType::Intra {
            return false;
        }
        if cbw * cbh == 64 && mode == ModeType::Inter {
            return false;
        }
        true
    }

    fn neighbour_available(
        &self,
        x_curr: i32,
        y_curr: i32,
        x_nb: i32,
        y_nb: i32,
        cidx: usize,
    ) -> bool {
        if x_nb < 0 || y_nb < 0 || x_nb >= self.w || y_nb >= self.h {
            return false;
        }
        if (x_nb >> self.ctb_log2) > (x_curr >> self.ctb_log2)
            && (y_nb >> self.ctb_log2) >= (y_curr >> self.ctb_log2)
        {
            return false;
        }
        if (y_nb >> self.ctb_log2) >= (y_curr >> self.ctb_log2) + 1 {
            return false;
        }
        self.avail[cidx][self.idx(x_nb, y_nb)]
    }

    fn ctxinc_split_cu(
        &self,
        x0: i32,
        y0: i32,
        cbw: i32,
        cbh: i32,
        allows: (bool, bool, bool, bool, bool),
        ch_type: usize,
    ) -> u32 {
        let av_l = self.neighbour_available(x0, y0, x0 - 1, y0, ch_type);
        let av_a = self.neighbour_available(x0, y0, x0, y0 - 1, ch_type);
        let cond_l = av_l && x0 > 0 && self.cbh[ch_type][self.idx(x0 - 1, y0)] < cbh;
        let cond_a = av_a && y0 > 0 && self.cbw[ch_type][self.idx(x0, y0 - 1)] < cbw;
        let (btv, bth, ttv, tth, qt) = allows;
        let set_idx = ((btv as i32 + bth as i32 + ttv as i32 + tth as i32
            + 2 * qt as i32
            - 1)
            / 2) as u32;
        (cond_l as u32) + (cond_a as u32) + set_idx * 3
    }

    fn ctxinc_split_qt(&self, x0: i32, y0: i32, cqt_depth: i32, ch_type: usize) -> u32 {
        let av_l = self.neighbour_available(x0, y0, x0 - 1, y0, ch_type);
        let av_a = self.neighbour_available(x0, y0, x0, y0 - 1, ch_type);
        let cond_l =
            av_l && x0 > 0 && self.cqt_depth[ch_type][self.idx(x0 - 1, y0)] > cqt_depth;
        let cond_a =
            av_a && y0 > 0 && self.cqt_depth[ch_type][self.idx(x0, y0 - 1)] > cqt_depth;
        let set_idx = if cqt_depth >= 2 { 1 } else { 0 };
        (cond_l as u32) + (cond_a as u32) + set_idx * 3
    }

    #[allow(clippy::too_many_arguments)]
    fn ctxinc_mtt_vert(
        &self,
        x0: i32,
        y0: i32,
        cbw: i32,
        cbh: i32,
        allows: (bool, bool, bool, bool, bool),
        ch_type: usize,
    ) -> u32 {
        let (btv, bth, ttv, tth, _) = allows;
        if (btv as i32 + ttv as i32) > (bth as i32 + tth as i32) {
            return 4;
        }
        if (btv as i32 + ttv as i32) < (bth as i32 + tth as i32) {
            return 3;
        }
        let av_l = self.neighbour_available(x0, y0, x0 - 1, y0, ch_type);
        let av_a = self.neighbour_available(x0, y0, x0, y0 - 1, ch_type);
        if !av_l || !av_a {
            return 0;
        }
        let d_a = cbw / self.cbw[ch_type][self.idx(x0, y0 - 1)].max(1);
        let d_l = cbh / self.cbh[ch_type][self.idx(x0 - 1, y0)].max(1);
        if d_a == d_l {
            0
        } else if d_a < d_l {
            1
        } else {
            2
        }
    }

    fn ctxinc_non_inter(&self, x0: i32, y0: i32, ch_type: usize) -> u32 {
        let av_l = self.neighbour_available(x0, y0, x0 - 1, y0, ch_type);
        let av_a = self.neighbour_available(x0, y0, x0, y0 - 1, ch_type);
        let cond_l = av_l && x0 > 0 && self.cu_pred_intra[ch_type][self.idx(x0 - 1, y0)];
        let cond_a = av_a && y0 > 0 && self.cu_pred_intra[ch_type][self.idx(x0, y0 - 1)];
        (cond_l as u32) | (cond_a as u32)
    }
}

#[derive(Debug, Clone, Copy)]
struct CtArgs {
    x0: i32,
    y0: i32,
    cbw: i32,
    cbh: i32,
    qg_on_y: bool,
    qg_on_c: bool,
    cb_subdiv: i32,
    cqt_depth: i32,
    mtt_depth: i32,
    depth_offset: i32,
    part_idx: i32,
    tree: TreeType,
    mode: ModeType,
}

fn build_chroma_qp_tables(sps: &Sps, qp_bd_offset: i32) -> [Vec<i32>; 3] {
    let bd = qp_bd_offset;
    let num = if sps.same_qp_table_for_chroma_flag {
        1
    } else if sps.joint_cbcr_enabled_flag {
        3
    } else {
        2
    };
    let mut tables: Vec<Vec<i32>> = Vec::new();
    for i in 0..num {
        let start: i32 = match sps.qp_tables.get(i) {
            Some(t) => t.start_minus26,
            None => 0,
        };
        let pts: &[(u32, u32)] = match sps.qp_tables.get(i) {
            Some(t) => &t.points,
            None => &[],
        };
        let mut in_vals = vec![start + 26];
        let mut out_vals = vec![start + 26];
        for &(din, ddiff) in pts {
            in_vals.push(in_vals.last().unwrap() + din as i32 + 1);
            out_vals.push(out_vals.last().unwrap() + ((din ^ ddiff) as i32));
        }
        // Indexed by qp + bd (range -bd..=63).
        let mut tab = vec![0i32; (64 + bd) as usize];
        let at = |tab: &Vec<i32>, k: i32| tab[(k + bd) as usize];
        let set = |tab: &mut Vec<i32>, k: i32, v: i32| {
            if k + bd >= 0 && (k + bd) < tab.len() as i32 {
                tab[(k + bd) as usize] = v;
            }
        };
        set(&mut tab, in_vals[0], out_vals[0]);
        let mut k = in_vals[0] - 1;
        while k >= -bd {
            let v = clip3(-bd, 63, at(&tab, k + 1) - 1);
            set(&mut tab, k, v);
            k -= 1;
        }
        for j in 0..pts.len() {
            let din = pts[j].0 as i32;
            let sh = (din + 1) >> 1;
            let mut kk = in_vals[j] + 1;
            let mut m = 1i32;
            while kk <= in_vals[j + 1] {
                let v = at(&tab, in_vals[j])
                    + ((out_vals[j + 1] - out_vals[j]) * m + sh) / (din + 1);
                set(&mut tab, kk, v);
                kk += 1;
                m += 1;
            }
        }
        let mut k = *in_vals.last().unwrap() + 1;
        while k <= 63 {
            let v = clip3(-bd, 63, at(&tab, k - 1) + 1);
            set(&mut tab, k, v);
            k += 1;
        }
        tables.push(tab);
    }
    if sps.same_qp_table_for_chroma_flag {
        while tables.len() < 3 {
            tables.push(tables[0].clone());
        }
    }
    while tables.len() < 3 {
        tables.push(tables[0].clone());
    }
    [tables[0].clone(), tables[1].clone(), tables[2].clone()]
}

impl<'a> SliceDecoder<'a> {
    fn coding_unit(
        &mut self,
        x0: i32,
        y0: i32,
        cbw: i32,
        cbh: i32,
        cqt_depth: i32,
        tree: TreeType,
        mode_type_in: ModeType,
    ) -> Result<()> {
        let mut mode_type = mode_type_in;
        if (cbw > 64 || cbh > 64) && self.sh.slice_type == 2 {
            mode_type = ModeType::Intra;
        }
        let ch_type = if tree == TreeType::DualChroma { 1 } else { 0 };
        // CU semantics assignments (CbPos/CbWidth/CbHeight/CqtDepth,
        // CuPredMode) for the samples covered by this CU.
        for yy in y0..y0 + cbh {
            for xx in x0..x0 + cbw {
                if xx >= self.w || yy >= self.h {
                    continue; // partial CTU at picture edge
                }
                let i = self.idx(xx, yy);
                self.cb_pos_x[ch_type][i] = x0;
                self.cb_pos_y[ch_type][i] = y0;
                self.cbw[ch_type][i] = cbw;
                self.cbh[ch_type][i] = cbh;
                self.cqt_depth[ch_type][i] = cqt_depth;
                self.cu_pred_intra[ch_type][i] = true;
            }
        }
        let mut cu_skip = false;
        if self.sh.slice_type != 2 || self.sps.ibc_enabled_flag {
            let cond_skip = tree != TreeType::DualChroma
                && (((!(cbw == 4 && cbh == 4)) && mode_type != ModeType::Intra)
                    || (self.sps.ibc_enabled_flag && cbw <= 64 && cbh <= 64));
            if cond_skip {
                let av_l = self.neighbour_available(x0, y0, x0 - 1, y0, ch_type);
                let av_a = self.neighbour_available(x0, y0, x0, y0 - 1, ch_type);
                let cond_l = av_l && x0 > 0 && self.cu_skip[self.idx(x0 - 1, y0)];
                let cond_a = av_a && y0 > 0 && self.cu_skip[self.idx(x0, y0 - 1)];
                let inc = (cond_l as u32) + (cond_a as u32);
                cu_skip = self.cabac.dec_bin(64, inc as u16)? != 0;
                let ci = self.idx(x0, y0);
                self.cu_skip[ci] = cu_skip;
            }
            if self.sh.slice_type != 2
                && !cu_skip
                && !(cbw == 4 && cbh == 4)
                && mode_type == ModeType::All
            {
                return Err(Error::Unsupported(
                    "inter prediction (pred_mode_flag in coding unit)",
                ));
            }
            let cond_ibc = tree != TreeType::DualChroma
                && cbw <= 64
                && cbh <= 64
                && mode_type != ModeType::Inter
                && self.sps.ibc_enabled_flag
                && ((self.sh.slice_type == 2 && !cu_skip)
                    || (self.sh.slice_type != 2
                        && (!self.cu_pred_intra[ch_type][self.idx(x0, y0)]
                            || (((cbw == 4 && cbh == 4) || mode_type == ModeType::Intra)
                                && !cu_skip))));
            if cond_ibc {
                let av_l = self.neighbour_available(x0, y0, x0 - 1, y0, ch_type);
                let av_a = self.neighbour_available(x0, y0, x0, y0 - 1, ch_type);
                // Neighbour CuPredMode==MODE_IBC cannot occur in the
                // supported scope (any IBC CU is rejected below).
                let _ = (av_l, av_a);
                let ibc = self.cabac.dec_bin(65, 0)?;
                if ibc != 0 {
                    return Err(Error::Unsupported(
                        "IBC block-vector prediction (pred_mode_ibc_flag=1)",
                    ));
                }
            }
            if cu_skip {
                return Err(Error::Unsupported(
                    "IBC prediction (cu_skip_flag=1 in I slice)",
                ));
            }
        }
        let mut plt = false;
        if self.sps.palette_enabled_flag
            && cbw <= 64
            && cbh <= 64
            && !cu_skip
            && mode_type != ModeType::Inter
            && (cbw * cbh
                > if tree != TreeType::DualChroma {
                    16
                } else {
                    16 * self.sub_w * self.sub_h
                })
            && (mode_type != ModeType::Intra || tree != TreeType::DualChroma)
        {
            plt = self.cabac.dec_bin(67, 0)? != 0;
            if plt {
                return Err(Error::Unsupported(
                    "palette coding (pred_mode_plt_flag=1)",
                ));
            }
        }
        let _ = plt;
        let mut act = false;
        if self.sps.act_enabled_flag && tree == TreeType::Single {
            act = self.cabac.dec_bin(68, 0)? != 0;
            if act {
                return Err(Error::Unsupported(
                    "ACT colour-space conversion (cu_act_enabled_flag=1)",
                ));
            }
        }
        let mut luma_mode: Option<i32> = None;
        let mut chroma_mode: Option<i32> = None;
        let mut bdpcm_y = false;
        let mut bdpcm_c = false;
        let mut ref_idx: u32 = 0;
        if tree == TreeType::Single || tree == TreeType::DualLuma {
            if self.sps.bdpcm_enabled_flag
                && cbw <= self.max_ts_size
                && cbh <= self.max_ts_size
            {
                let f = self.cabac.dec_bin(69, 0)?;
                if f != 0 {
                    let _dir = self.cabac.dec_bin(70, 0)?;
                    return Err(Error::Unsupported(
                        "BDPCM luma intra block differential pulse-code modulation",
                    ));
                }
                bdpcm_y = false;
                let _ = &bdpcm_y;
            }
            if self.sps.mip_enabled_flag {
                let inc = if (log2i(cbw) as i32 - log2i(cbh) as i32).abs() > 1 {
                    3
                } else {
                    let av_l = self.neighbour_available(x0, y0, x0 - 1, y0, 0);
                    let av_a = self.neighbour_available(x0, y0, x0, y0 - 1, 0);
                    ((av_l && x0 > 0 && self.intra_mip[self.idx(x0 - 1, y0)]) as u32)
                        + ((av_a && y0 > 0 && self.intra_mip[self.idx(x0, y0 - 1)]) as u32)
                };
                let mip = self.cabac.dec_bin(71, inc as u16)?;
                if mip != 0 {
                    return Err(Error::Unsupported(
                        "matrix-based intra prediction (intra_mip_flag=1)",
                    ));
                }
            }
            if self.sps.mrl_enabled_flag && (y0 % self.ctb_size) > 0 {
                let mut ctx = |bi: u32| -> Option<(u8, u16)> {
                    Some((72, if bi == 0 { 0 } else { 1 }))
                };
                ref_idx = self.cabac.dec_tr(2, &mut ctx)?;
                if ref_idx > 0 {
                    return Err(Error::Unsupported(
                        "multiple reference lines (intra_luma_ref_idx>0)",
                    ));
                }
            }
            let mut isp_mode = false;
            if self.sps.isp_enabled_flag
                && ref_idx == 0
                && cbw <= self.max_tb_size_y
                && cbh <= self.max_tb_size_y
                && cbw * cbh > 16 // MinTbSizeY * MinTbSizeY (4*4, Eq. 55)
                && !act
            {
                isp_mode = self.cabac.dec_bin(73, 0)? != 0;
                if isp_mode {
                    return Err(Error::Unsupported(
                        "intra subpartitions (intra_subpartitions_mode_flag=1)",
                    ));
                }
            }
            let _ = isp_mode;
            let mpm_flag = self.cabac.dec_bin(75, 0)? != 0;
            let (mpm_idx, remainder, not_planar) = if mpm_flag {
                let np = self.cabac.dec_bin(76, 1)? != 0;
                if np {
                    let mut bypass = |_bi: u32| -> Option<(u8, u16)> { None };
                    let idx = self.cabac.dec_tr(4, &mut bypass)?;
                    (Some(idx as i32), None, true)
                } else {
                    (None, None, false)
                }
            } else {
                (None, Some(self.cabac.dec_tb(60)? as i32), true)
            };
            let mode = self.derive_luma_mode(
                x0,
                y0,
                cbw,
                cbh,
                mpm_flag,
                not_planar,
                mpm_idx,
                remainder,
            );
            luma_mode = Some(mode);
            for yy in y0..y0 + cbh {
                for xx in x0..x0 + cbw {
                    if xx >= self.w || yy >= self.h {
                        continue;
                    }
                    let i = self.idx(xx, yy);
                    self.intra_y[i] = mode;
                    self.intra_mip[i] = false;
                    self.isp_mode[i] = isp_mode;
                }
            }
        }
        if (tree == TreeType::Single || tree == TreeType::DualChroma)
            && self.sps.chroma_format_idc != 0
        {
            if !act {
                let cbw_c = cbw / self.sub_w;
                let cbh_c = cbh / self.sub_h;
                if cbw_c <= self.max_ts_size
                    && cbh_c <= self.max_ts_size
                    && self.sps.bdpcm_enabled_flag
                {
                    let f = self.cabac.dec_bin(77, 0)?;
                    if f != 0 {
                        return Err(Error::Unsupported(
                            "BDPCM chroma intra differential pulse-code modulation",
                        ));
                    }
                    bdpcm_c = false;
                }
                let cmode = if self.cclm_enabled(x0, y0) {
                    let cfr = self.cabac.dec_bin(79, 0)? != 0;
                    if cfr {
                        let mut ctx = |bi: u32| -> Option<(u8, u16)> {
                            if bi == 0 {
                                Some((80, 0))
                            } else {
                                None
                            }
                        };
                        let idx = self.cabac.dec_tr(2, &mut ctx)?;
                        81 + idx as i32
                    } else {
                        let icpm = self.dec_intra_chroma_pred_mode()?;
                        self.derive_chroma_mode(icpm, x0, y0, cbw, cbh)
                    }
                } else {
                    let icpm = self.dec_intra_chroma_pred_mode()?;
                    self.derive_chroma_mode(icpm, x0, y0, cbw, cbh)
                };
                chroma_mode = Some(cmode);
            }
            if let Some(cm) = chroma_mode {
                for yy in y0..y0 + cbh {
                    for xx in x0..x0 + cbw {
                        if xx >= self.w || yy >= self.h {
                            continue;
                        }
                        let ci = self.idx(xx, yy);
                        self.intra_c[ci] = cm;
                    }
                }
            }
        }
        let qp_pred = if tree != TreeType::DualChroma {
            self.derive_qp_pred(x0, y0)
        } else {
            0
        };
        let mut cu = CuState {
            x0,
            y0,
            cbw,
            cbh,
            tree,
            ch_type,
            luma_mode,
            chroma_mode,
            bdpcm_y,
            bdpcm_c,
            qp_pred,
            qp_y_final: None,
            lfnst_dc_only: true,
            lfnst_zero_out: true,
            mts_dc_only: true,
            mts_zero_out: true,
            pending: Vec::new(),
        };
        self.transform_tree(&mut cu, x0, y0, cbw, cbh)?;
        // LFNST / MTS indices (after the transform tree, 7.3.11.5).
        let lfnst_idx = self.parse_lfnst_idx(&cu)?;
        self.parse_mts_idx(&cu, lfnst_idx)?;
        // Implicit MTS check happens at reconstruction time in the
        // transform (trType derivation); explicit indices were just
        // parsed and rejected when non-zero.
        let pending = std::mem::take(&mut cu.pending);
        for p in &pending {
            self.reconstruct_tu(&mut cu, p)?;
        }
        // Finalize QpY for neighbour derivations.
        if tree != TreeType::DualChroma {
            let qpy = cu.qp_y_final.unwrap_or_else(|| {
                self.wrap_qp(cu.qp_pred + self.cu_qp_delta_val)
            });
            cu.qp_y_final = Some(qpy);
            for yy in y0..y0 + cbh {
                for xx in x0..x0 + cbw {
                    if xx >= self.w || yy >= self.h {
                        continue;
                    }
                    let ci = self.idx(xx, yy);
                    self.qpy_grid[ci] = qpy;
                }
            }
            self.last_luma_cu_qpy = qpy;
        }
        Ok(())
    }

    fn parse_lfnst_idx(&mut self, cu: &CuState) -> Result<u32> {
        let sps = self.sps;
        if !sps.lfnst_enabled_flag {
            return Ok(0);
        }
        let (lfnst_w, lfnst_h) = if cu.tree == TreeType::DualChroma {
            (cu.cbw / self.sub_w, cu.cbh / self.sub_h)
        } else {
            (cu.cbw, cu.cbh)
        };
        let mut not_ts = true;
        if cu.tree != TreeType::DualChroma {
            if self.tu_y_coded.get(&(cu.x0, cu.y0)).copied().unwrap_or(false)
                && self
                    .ts_flag_map
                    .get(&(cu.x0, cu.y0, 0))
                    .copied()
                    .unwrap_or(false)
            {
                not_ts = false;
            }
        }
        if cu.tree == TreeType::Single {
            if self.tu_cb_coded.get(&(cu.x0, cu.y0)).copied().unwrap_or(false)
                && self
                    .ts_flag_map
                    .get(&(cu.x0, cu.y0, 1))
                    .copied()
                    .unwrap_or(false)
            {
                not_ts = false;
            }
            if self.tu_cr_coded.get(&(cu.x0, cu.y0)).copied().unwrap_or(false)
                && self
                    .ts_flag_map
                    .get(&(cu.x0, cu.y0, 2))
                    .copied()
                    .unwrap_or(false)
            {
                not_ts = false;
            }
        }
        if i32::min(lfnst_w, lfnst_h) < 4
            || !not_ts
            || i32::max(cu.cbw, cu.cbh) > self.max_tb_size_y
        {
            return Ok(0);
        }
        if !cu.lfnst_dc_only && cu.lfnst_zero_out {
            let inc0: u16 = if cu.tree != TreeType::Single { 1 } else { 0 };
            let mut ctx = |bi: u32| -> Option<(u8, u16)> {
                Some((97, if bi == 0 { inc0 } else { 2 }))
            };
            let idx = self.cabac.dec_tr(2, &mut ctx)?;
            if idx != 0 {
                return Err(Error::Unsupported(
                    "LFNST secondary transform (lfnst_idx!=0)",
                ));
            }
            return Ok(idx);
        }
        Ok(0)
    }

    fn parse_mts_idx(&mut self, cu: &CuState, lfnst_idx: u32) -> Result<()> {
        if cu.tree == TreeType::DualChroma || lfnst_idx != 0 {
            return Ok(());
        }
        if self
            .ts_flag_map
            .get(&(cu.x0, cu.y0, 0))
            .copied()
            .unwrap_or(false)
        {
            return Ok(());
        }
        if i32::max(cu.cbw, cu.cbh) > 32 || !cu.mts_zero_out || cu.mts_dc_only {
            return Ok(());
        }
        if self.sps.explicit_mts_intra_enabled_flag {
            let mut ctx = |bi: u32| -> Option<(u8, u16)> { Some((98, bi as u16)) };
            let idx = self.cabac.dec_tr(4, &mut ctx)?;
            if idx != 0 {
                return Err(Error::Unsupported(
                    "explicit multi-type transform (mts_idx!=0)",
                ));
            }
        }
        Ok(())
    }

    fn dec_intra_chroma_pred_mode(&mut self) -> Result<i32> {
        let b0 = self.cabac.dec_bin(81, 0)?;
        if b0 == 0 {
            return Ok(4);
        }
        let b1 = self.cabac.dec_bypass()?;
        let b2 = self.cabac.dec_bypass()?;
        Ok(((b1 << 1) | b2) as i32)
    }

    fn derive_chroma_mode(&self, icpm: i32, x0: i32, y0: i32, cbw: i32, cbh: i32) -> i32 {
        let cx = x0 + cbw / 2;
        let cy = y0 + cbh / 2;
        let luma_mode = if self.intra_mip[self.idx(cx, cy)] {
            0
        } else if !self.cu_pred_intra[0][self.idx(cx, cy)] {
            1 // MODE_IBC/PLT cannot occur here (rejected); DC fallback
        } else {
            self.intra_y[self.idx(cx, cy)]
        };
        let mut mode_c = if icpm == 4 {
            luma_mode
        } else {
            let table: [[i32; 5]; 4] = [
                [66, 0, 0, 0, 0],
                [50, 66, 50, 50, 50],
                [18, 18, 66, 18, 18],
                [1, 1, 1, 66, 1],
            ];
            let col = if luma_mode == 0 {
                0
            } else if luma_mode == 50 {
                1
            } else if luma_mode == 18 {
                2
            } else if luma_mode == 1 {
                3
            } else {
                4
            };
            table[icpm as usize][col]
        };
        if self.sps.chroma_format_idc == 2 {
            const M422: [i32; 67] = [
                0, 1, 61, 62, 63, 64, 65, 66, 2, 3, 5, 6, 8, 10, 12, 13, 14, 16, 18, 20, 22,
                23, 24, 26, 28, 30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41, 41, 42, 43, 43,
                44, 44, 45, 45, 46, 47, 48, 48, 49, 49, 50, 51, 51, 52, 52, 53, 54, 55, 55,
                56, 56, 57, 57, 58, 59, 59, 60,
            ];
            if (0..M422.len() as i32).contains(&mode_c) {
                mode_c = M422[mode_c as usize];
            }
        }
        mode_c
    }

    fn derive_luma_mode(
        &self,
        x0: i32,
        y0: i32,
        cbw: i32,
        cbh: i32,
        mpm_flag: bool,
        not_planar: bool,
        mpm_idx: Option<i32>,
        remainder: Option<i32>,
    ) -> i32 {
        if mpm_flag && !not_planar {
            return 0;
        }
        let cand = |is_b: bool| -> i32 {
            let (xnb, ynb) = if is_b {
                (x0 + cbw - 1, y0 - 1)
            } else {
                (x0 - 1, y0 + cbh - 1)
            };
            let av = self.neighbour_available(x0, y0, xnb, ynb, 0);
            if !av
                || !self.cu_pred_intra[0][self.idx(xnb, ynb)]
                || self.intra_mip[self.idx(xnb, ynb)]
                || (is_b && ynb < ((y0 >> self.ctb_log2) << self.ctb_log2))
            {
                return 0;
            }
            self.intra_y[self.idx(xnb, ynb)]
        };
        let a_mode = cand(false);
        let b_mode = cand(true);
        let mut list: [i32; 5];
        if a_mode == b_mode && a_mode > 1 {
            let a = a_mode;
            list = [
                a,
                2 + ((a + 61) % 64),
                2 + ((a - 1) % 64),
                2 + ((a + 60) % 64),
                2 + (a % 64),
            ];
        } else if a_mode != b_mode && (a_mode > 1 || b_mode > 1) {
            let mn = a_mode.min(b_mode);
            let mx = a_mode.max(b_mode);
            if a_mode > 1 && b_mode > 1 {
                list = [0; 5];
                list[0] = a_mode;
                list[1] = b_mode;
                let d = mx - mn;
                if d == 1 {
                    list[2] = 2 + ((mn + 61) % 64);
                    list[3] = 2 + ((mx - 1) % 64);
                    list[4] = 2 + ((mn + 60) % 64);
                } else if d >= 62 {
                    list[2] = 2 + ((mn - 1) % 64);
                    list[3] = 2 + ((mx + 61) % 64);
                    list[4] = 2 + (mn % 64);
                } else if d == 2 {
                    list[2] = 2 + ((mn - 1) % 64);
                    list[3] = 2 + ((mn + 61) % 64);
                    list[4] = 2 + ((mx - 1) % 64);
                } else {
                    list[2] = 2 + ((mn + 61) % 64);
                    list[3] = 2 + ((mn - 1) % 64);
                    list[4] = 2 + ((mx + 61) % 64);
                }
            } else {
                list = [
                    mx,
                    2 + ((mx + 61) % 64),
                    2 + ((mx - 1) % 64),
                    2 + ((mx + 60) % 64),
                    2 + (mx % 64),
                ];
            }
        } else {
            list = [1, 50, 18, 46, 54];
        }
        if mpm_flag {
            return list[mpm_idx.unwrap() as usize];
        }
        list.sort_unstable();
        let mut mode = remainder.unwrap() + 1;
        for c in list {
            if mode >= c {
                mode += 1;
            }
        }
        mode
    }

    fn cclm_enabled(&self, x0: i32, y0: i32) -> bool {
        if !self.sps.cclm_enabled_flag {
            return false;
        }
        if !self.sps.qtbtt_dual_tree_intra_flag {
            return true;
        }
        if self.sh.slice_type != 2 {
            return true;
        }
        if self.ctb_log2 < 6 {
            return true;
        }
        let x64 = (x0 >> 6) << 6;
        let y64 = (y0 >> 6) << 6;
        let y32 = (y0 >> 5) << 5;
        let target = self.ctb_log2 - 6;
        let mut enabled = false;
        if self.cbw[1][self.idx(x64, y64)] == 64 && self.cbh[1][self.idx(x64, y64)] == 64 {
            enabled = true;
        } else if self.cqt_depth[1][self.idx(x64, y64)] == target
            && self.mtt_split.get(&(x64, y64, 0)) == Some(&MttMode::BtHor)
            && self.cbw[1][self.idx(x64, y32)] == 64
            && self.cbh[1][self.idx(x64, y32)] == 32
        {
            enabled = true;
        } else if self.cqt_depth[1][self.idx(x64, y64)] > target {
            enabled = true;
        } else if self.cqt_depth[1][self.idx(x64, y64)] == target
            && self.mtt_split.get(&(x64, y64, 0)) == Some(&MttMode::BtHor)
            && self.mtt_split.get(&(x64, y32, 1)) == Some(&MttMode::BtVer)
        {
            enabled = true;
        }
        if enabled {
            if self.cbw[0][self.idx(x64, y64)] == 64
                && self.cbh[0][self.idx(x64, y64)] == 64
                && self.isp_mode[self.idx(x64, y64)]
            {
                enabled = false;
            } else if (self.cbw[0][self.idx(x64, y64)] < 64
                || self.cbh[0][self.idx(x64, y64)] < 64)
                && self.cqt_depth[0][self.idx(x64, y64)] == target
            {
                enabled = false;
            }
        }
        enabled
    }

    fn derive_qp_pred(&self, x_cb: i32, y_cb: i32) -> i32 {
        let (x_qg, y_qg) = self.cu_qg_top_left;
        let prev = if self.first_qg_in_slice {
            self.slice_qp_y
        } else {
            self.prev_qg_qpy
        };
        let avail_a = self.neighbour_available(x_cb, y_cb, x_qg - 1, y_qg, 0);
        let qpy_a = if !avail_a
            || ((x_qg - 1) >> self.ctb_log2) != (x_cb >> self.ctb_log2)
            || (y_qg >> self.ctb_log2) != (y_cb >> self.ctb_log2)
        {
            prev
        } else {
            self.qpy_grid[self.idx(x_qg - 1, y_qg)]
        };
        let avail_b = self.neighbour_available(x_cb, y_cb, x_qg, y_qg - 1, 0);
        let qpy_b = if !avail_b
            || (x_qg >> self.ctb_log2) != (x_cb >> self.ctb_log2)
            || ((y_qg - 1) >> self.ctb_log2) != (y_cb >> self.ctb_log2)
        {
            prev
        } else {
            self.qpy_grid[self.idx(x_qg, y_qg - 1)]
        };
        let first_in_ctb_row = self.tile_col_bounds_set.contains(&x_qg);
        if avail_b && first_in_ctb_row {
            return self.qpy_grid[self.idx(x_qg, y_qg - 1)];
        }
        (qpy_a + qpy_b + 1) >> 1
    }

    fn wrap_qp(&self, v: i32) -> i32 {
        let m = 64 + self.qp_bd_offset;
        ((v + 64 + 2 * self.qp_bd_offset).rem_euclid(m)) - self.qp_bd_offset
    }

    fn transform_tree(&mut self, cu: &mut CuState, x0: i32, y0: i32, tbw: i32, tbh: i32) -> Result<()> {
        if tbw > self.max_tb_size_y || tbh > self.max_tb_size_y {
            let ver_first = tbw > self.max_tb_size_y && tbw > tbh;
            let (tw, th) = if ver_first { (tbw / 2, tbh) } else { (tbw, tbh / 2) };
            self.transform_tree(cu, x0, y0, tw, th)?;
            if ver_first {
                self.transform_tree(cu, x0 + tw, y0, tw, th)?;
            } else {
                self.transform_tree(cu, x0, y0 + th, tw, th)?;
            }
            return Ok(());
        }
        self.transform_unit(cu, x0, y0, tbw, tbh)
    }

    fn transform_unit(&mut self, cu: &mut CuState, x0: i32, y0: i32, tbw: i32, tbh: i32) -> Result<()> {
        let tree = cu.tree;
        let (mut tu_cb, mut tu_cr) = (false, false);
        if (tree == TreeType::Single || tree == TreeType::DualChroma)
            && self.sps.chroma_format_idc != 0
        {
            let inc_cb: u16 = if cu.bdpcm_c { 1 } else { 0 };
            tu_cb = self.cabac.dec_bin(113, inc_cb)? != 0;
            let inc_cr: u16 = if cu.bdpcm_c { 2 } else if tu_cb { 1 } else { 0 };
            tu_cr = self.cabac.dec_bin(114, inc_cr)? != 0;
            self.tu_cb_coded.insert((cu.x0, cu.y0), tu_cb);
            self.tu_cr_coded.insert((cu.x0, cu.y0), tu_cr);
        }
        let mut tu_y = false;
        if tree == TreeType::Single || tree == TreeType::DualLuma {
            // Present for intra CUs without ACT in supported scope.
            let inc: u16 = if cu.bdpcm_y { 1 } else { 0 };
            tu_y = self.cabac.dec_bin(112, inc)? != 0;
            self.tu_y_coded.insert((cu.x0, cu.y0), tu_y);
        }
        // cu_qp_delta (transform unit, 7.3.11.10)
        let cbw_cu = self.cbw[cu.ch_type][self.idx(cu.x0, cu.y0)];
        let cbh_cu = self.cbh[cu.ch_type][self.idx(cu.x0, cu.y0)];
        let chroma_avail = tree != TreeType::DualLuma && self.sps.chroma_format_idc != 0;
        if (cbw_cu > 64
            || cbh_cu > 64
            || tu_y
            || (chroma_avail && (tu_cb || tu_cr)))
            && tree != TreeType::DualChroma
            && self.pps.cu_qp_delta_enabled_flag
            && !self.is_cu_qp_delta_coded
        {
            let abs_delta = self.dec_cu_qp_delta_abs()?;
            let sign = if abs_delta > 0 {
                self.cabac.dec_bypass()?
            } else {
                0
            };
            self.cu_qp_delta_val =
                abs_delta as i32 * if sign != 0 { -1 } else { 1 };
            self.is_cu_qp_delta_coded = true;
        }
        if (cbw_cu > 64
            || cbh_cu > 64
            || (chroma_avail && (tu_cb || tu_cr)))
            && tree != TreeType::DualLuma
            && self.sh.cu_chroma_qp_offset_enabled_flag
            && !self.cu_chroma_qp_offset_coded
        {
            let flag = self.cabac.dec_bin(116, 0)? != 0;
            self.cu_chroma_qp_offset_coded = true;
            if flag {
                let mut idx = 0u32;
                if self.pps.chroma_qp_offset_list_len_minus1 > 0 {
                    let mut ctx = |_bi: u32| -> Option<(u8, u16)> { Some((117, 0)) };
                    idx = self.cabac.dec_tr(
                        self.pps.chroma_qp_offset_list_len_minus1,
                        &mut ctx,
                    )?;
                }
                self.cu_qp_offset_cb =
                    *self.pps.cb_qp_offset_list.get(idx as usize).unwrap_or(&0);
                self.cu_qp_offset_cr =
                    *self.pps.cr_qp_offset_list.get(idx as usize).unwrap_or(&0);
                self.cu_qp_offset_cbcr = *self
                    .pps
                    .joint_cbcr_qp_offset_list
                    .get(idx as usize)
                    .unwrap_or(&0);
            } else {
                self.cu_qp_offset_cb = 0;
                self.cu_qp_offset_cr = 0;
                self.cu_qp_offset_cbcr = 0;
            }
        }
        let mut joint = false;
        if self.sps.joint_cbcr_enabled_flag
            && tree != TreeType::DualLuma
            && self.sps.chroma_format_idc != 0
            && (tu_cb || tu_cr)
        {
            let inc = (2 * tu_cb as u32 + tu_cr as u32).saturating_sub(1) as u16;
            joint = self.cabac.dec_bin(119, inc)? != 0;
            if joint {
                return Err(Error::Unsupported(
                    "joint CbCr residual coding (tu_joint_cbcr_residual_flag=1)",
                ));
            }
        }
        let _ = joint;
        // Luma residual
        if tree != TreeType::DualChroma {
            if tu_y {
                let mut ts = false;
                if self.sps.transform_skip_enabled_flag
                    && !cu.bdpcm_y
                    && tbw <= self.max_ts_size
                    && tbh <= self.max_ts_size
                {
                    ts = self.cabac.dec_bin(118, 0)? != 0;
                }
                self.ts_flag_map.insert((x0, y0, 0), ts);
                let levels = self.residual_coding(cu, log2i(tbw), log2i(tbh), 0, ts)?;
                cu.pending.push(PendingTu {
                    x_cmp: x0,
                    y_cmp: y0,
                    w: tbw,
                    h: tbh,
                    cidx: 0,
                    levels: Some(levels),
                    ts_flag: ts,
                });
            } else {
                self.ts_flag_map.entry((x0, y0, 0)).or_insert(false);
                cu.pending.push(PendingTu {
                    x_cmp: x0,
                    y_cmp: y0,
                    w: tbw,
                    h: tbh,
                    cidx: 0,
                    levels: None,
                    ts_flag: false,
                });
            }
        }
        // Chroma residuals
        if tree != TreeType::DualLuma && self.sps.chroma_format_idc != 0 {
            let (xc, yc, wc, hc) = (x0 / self.sub_w, y0 / self.sub_h, tbw / self.sub_w, tbh / self.sub_h);
            if tu_cb {
                let mut ts = false;
                if self.sps.transform_skip_enabled_flag
                    && !cu.bdpcm_c
                    && wc <= self.max_ts_size
                    && hc <= self.max_ts_size
                {
                    ts = self.cabac.dec_bin(118, 1)? != 0;
                }
                self.ts_flag_map.insert((x0, y0, 1), ts);
                let levels = self.residual_coding(cu, log2i(wc), log2i(hc), 1, ts)?;
                cu.pending.push(PendingTu {
                    x_cmp: xc,
                    y_cmp: yc,
                    w: wc,
                    h: hc,
                    cidx: 1,
                    levels: Some(levels),
                    ts_flag: ts,
                });
            } else {
                cu.pending.push(PendingTu {
                    x_cmp: xc,
                    y_cmp: yc,
                    w: wc,
                    h: hc,
                    cidx: 1,
                    levels: None,
                    ts_flag: false,
                });
            }
            if tu_cr && !joint {
                let mut ts = false;
                if self.sps.transform_skip_enabled_flag
                    && !cu.bdpcm_c
                    && wc <= self.max_ts_size
                    && hc <= self.max_ts_size
                {
                    ts = self.cabac.dec_bin(118, 1)? != 0;
                }
                self.ts_flag_map.insert((x0, y0, 2), ts);
                let levels = self.residual_coding(cu, log2i(wc), log2i(hc), 2, ts)?;
                cu.pending.push(PendingTu {
                    x_cmp: xc,
                    y_cmp: yc,
                    w: wc,
                    h: hc,
                    cidx: 2,
                    levels: Some(levels),
                    ts_flag: ts,
                });
            } else {
                cu.pending.push(PendingTu {
                    x_cmp: xc,
                    y_cmp: yc,
                    w: wc,
                    h: hc,
                    cidx: 2,
                    levels: None,
                    ts_flag: false,
                });
            }
        }
        Ok(())
    }

    fn dec_cu_qp_delta_abs(&mut self) -> Result<u32> {
        // Prefix TR(5,0): bin0 ctx115 idx0, bins1..4 idx1, then EG0 suffix.
        let mut value = 0u32;
        let mut bin_idx = 0u32;
        loop {
            let inc: u16 = if bin_idx == 0 { 0 } else { 1 };
            let b = self.cabac.dec_bin(115, inc)?;
            bin_idx += 1;
            if b == 0 {
                break;
            }
            value += 1;
            if value >= 5 {
                break;
            }
        }
        if value > 4 {
            let suffix = self.cabac.dec_egk(0)?;
            value = 5 + suffix;
        }
        Ok(value)
    }

    fn diag_scan(&mut self, lw: u32, lh: u32) -> Vec<(u32, u32)> {
        if let Some(v) = self.diag_cache.get(&(lw, lh)) {
            return v.clone();
        }
        let (w, h) = (1u32 << lw, 1u32 << lh);
        let mut out = Vec::with_capacity((w * h) as usize);
        let (mut x, mut y) = (0i32, 0i32);
        loop {
            while y >= 0 {
                if x >= 0 && (x as u32) < w && (y as u32) < h {
                    out.push((x as u32, y as u32));
                }
                y -= 1;
                x += 1;
            }
            y = x;
            x = 0;
            if out.len() >= (w * h) as usize {
                break;
            }
        }
        self.diag_cache.insert((lw, lh), out.clone());
        out
    }
}

fn log2i(v: i32) -> u32 {
    31 - v.leading_zeros()
}

impl<'a> SliceDecoder<'a> {
    fn loc_sig_sums(
        &self,
        sig: &[Vec<i32>],
        pass1: &[Vec<i32>],
        xc: i32,
        yc: i32,
        zo_w: i32,
        zo_h: i32,
    ) -> (i32, i32) {
        let g = |arr: &[Vec<i32>], x: i32, y: i32| -> i32 {
            if x >= 0 && y >= 0 && (y as usize) < arr.len() && (x as usize) < arr[0].len() {
                arr[y as usize][x as usize]
            } else {
                0
            }
        };
        let (mut num, mut sum) = (0, 0);
        if xc < (1 << zo_w) - 1 {
            num += g(sig, xc + 1, yc);
            sum += g(pass1, xc + 1, yc);
            if xc < (1 << zo_w) - 2 {
                num += g(sig, xc + 2, yc);
                sum += g(pass1, xc + 2, yc);
            }
            if yc < (1 << zo_h) - 1 {
                num += g(sig, xc + 1, yc + 1);
                sum += g(pass1, xc + 1, yc + 1);
            }
        }
        if yc < (1 << zo_h) - 1 {
            num += g(sig, xc, yc + 1);
            sum += g(pass1, xc, yc + 1);
            if yc < (1 << zo_h) - 2 {
                num += g(sig, xc, yc + 2);
                sum += g(pass1, xc, yc + 2);
            }
        }
        (num, sum)
    }

    fn rice_param(
        &self,
        abslevel: &[Vec<i32>],
        xc: i32,
        yc: i32,
        full_w_log2: i32,
        full_h_log2: i32,
        base_level: i32,
        qstate: i32,
        want_zero_pos: bool,
    ) -> (u32, Option<i32>) {
        let (w, h) = (1i32 << full_w_log2, 1i32 << full_h_log2);
        let g = |x: i32, y: i32| -> i32 {
            if x >= 0 && y >= 0 && x < w && y < h {
                abslevel[y as usize][x as usize]
            } else {
                0
            }
        };
        let mut loc_sum = 0i32;
        if xc < w - 1 {
            loc_sum += g(xc + 1, yc);
            if xc < w - 2 {
                loc_sum += g(xc + 2, yc);
            }
            if yc < h - 1 {
                loc_sum += g(xc + 1, yc + 1);
            }
        }
        if yc < h - 1 {
            loc_sum += g(xc, yc + 1);
            if yc < h - 2 {
                loc_sum += g(xc, yc + 2);
            }
        }
        let shift_val: i32 = if self.sps.rrc_rice_extension_flag {
            const TX: [i32; 4] = [32, 128, 512, 2048];
            const RX: [i32; 5] = [0, 2, 4, 6, 8];
            if loc_sum < TX[0] {
                RX[0]
            } else if loc_sum < TX[1] {
                RX[1]
            } else if loc_sum < TX[2] {
                RX[2]
            } else if loc_sum < TX[3] {
                RX[3]
            } else {
                RX[4]
            }
        } else {
            0
        };
        loc_sum = clip3(0, 31, (loc_sum >> shift_val) - base_level * 5);
        const RICE_TABLE: [u32; 32] = [
            0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
            3, 3, 3, 3, 3,
        ];
        let rice = RICE_TABLE[loc_sum as usize] + shift_val as u32;
        let zp = if want_zero_pos {
            Some(((if qstate < 2 { 1 } else { 2 }) << rice) as i32)
        } else {
            None
        };
        (rice, zp)
    }

    fn dec_rice_coded(
        &mut self,
        abslevel: &[Vec<i32>],
        xc: i32,
        yc: i32,
        full_w_log2: i32,
        full_h_log2: i32,
        base_level: i32,
    ) -> Result<(i32, Option<i32>)> {
        let (rice, zp) = self.rice_param(
            abslevel,
            xc,
            yc,
            full_w_log2,
            full_h_log2,
            base_level,
            0,
            base_level == 0,
        );
        let cmax = 6i32 << rice;
        let mut cnt = 0i32;
        while cnt < 6 {
            let b = self.cabac.dec_bypass()?;
            if b == 0 {
                break;
            }
            cnt += 1;
        }
        if cnt < 6 {
            let mut val = cnt << rice;
            let mut suf = 0i32;
            for _ in 0..rice {
                suf = (suf << 1) | self.cabac.dec_bypass()? as i32;
            }
            val += suf;
            return Ok((val, zp));
        }
        let suf = self.cabac.dec_limited_egk(rice + 1, 11, 15)? as i32;
        Ok((cmax + suf, zp))
    }

    fn residual_coding(
        &mut self,
        cu: &mut CuState,
        log2w: u32,
        log2h: u32,
        cidx: usize,
        ts_flag: bool,
    ) -> Result<Vec<i32>> {
        if ts_flag && !self.sh.ts_residual_coding_disabled_flag {
            return Err(Error::Unsupported(
                "transform-skip residual coding (residual_ts_coding)",
            ));
        }
        let zo_w = i32::min(log2w as i32, 5);
        let zo_h = i32::min(log2h as i32, 5);
        let (w, h) = (1usize << log2w, 1usize << log2h);
        // last_sig prefixes, then suffixes (7.3.11.11 order).
        let pref_x = self.dec_last_prefix(true, zo_w, cidx)?;
        let pref_y = self.dec_last_prefix(false, zo_h, cidx)?;
        let mut last_x = self.dec_last_suffix(pref_x)?;
        let mut last_y = self.dec_last_suffix(pref_y)?;
        if self.sh.reverse_last_sig_coeff_flag {
            last_x = (1 << zo_w) - 1 - last_x;
            last_y = (1 << zo_h) - 1 - last_y;
        }
        if last_x < 0 || last_y < 0 || last_x >= (1 << zo_w) || last_y >= (1 << zo_h) {
            return Err(Error::Decode("last significant coefficient out of range"));
        }
        let (mut log2sbw, mut log2sbh) = if i32::min(zo_w, zo_h) < 2 {
            (1, 1)
        } else {
            (2, 2)
        };
        if zo_w + zo_h > 3 {
            if zo_w < 2 {
                log2sbw = zo_w;
                log2sbh = 4 - log2sbw;
            } else if zo_h < 2 {
                log2sbh = zo_h;
                log2sbw = 4 - log2sbh;
            }
        }
        let num_sb = 1usize << (log2sbw + log2sbh);
        let mut last_sb = ((1i32 << (zo_w + zo_h - (log2sbw + log2sbh))) - 1) as i32;
        // Locate lastScanPos/lastSubBlock by reverse scan (7.3.11.11 do-while).
        let grid_scan = self.diag_scan((zo_w - log2sbw) as u32, (zo_h - log2sbh) as u32);
        let sb_scan = self.diag_scan(log2sbw as u32, log2sbh as u32);
        let mut last_scan_pos = num_sb as i32;
        let last_scan_pos_found = loop {
            if last_scan_pos == 0 {
                last_scan_pos = num_sb as i32;
                last_sb -= 1;
            }
            last_scan_pos -= 1;
            if last_sb < 0 {
                return Err(Error::Decode("last significant coefficient not found in scan"));
            }
            let (xs, ys) = grid_scan[last_sb as usize];
            let xc = ((xs as i32) << log2sbw) + sb_scan[last_scan_pos as usize].0 as i32;
            let yc = ((ys as i32) << log2sbh) + sb_scan[last_scan_pos as usize].1 as i32;
            if xc == last_x && yc == last_y {
                break last_scan_pos;
            }
        };
        let last_scan_pos = last_scan_pos_found;
        if last_sb == 0 && zo_w >= 2 && zo_h >= 2 && !ts_flag && last_scan_pos > 0 {
            cu.lfnst_dc_only = false;
        }
        if (last_sb > 0 && zo_w >= 2 && zo_h >= 2)
            || (last_scan_pos > 7 && zo_w == zo_h && (zo_w == 2 || zo_w == 3))
        {
            cu.lfnst_zero_out = false;
        }
        if (last_sb > 0 || last_scan_pos > 0) && cidx == 0 {
            cu.mts_dc_only = false;
        }
        let mut rem_bins: i32 = (((1 << (zo_w + zo_h)) * 7) >> 2) as i32;
        let mut sig = vec![vec![0i32; w]; h];
        let mut pass1 = vec![vec![0i32; w]; h];
        let mut abslevel = vec![vec![0i32; w]; h];
        let mut levels = vec![vec![0i32; w]; h];
        let mut sb_coded: HashMap<(i32, i32), bool> = HashMap::new();
        let base_level_absrem: i32 = if self.sps.rrc_rice_extension_flag {
            if self.bitdepth > 12 {
                if self.sh.slice_type == 2 { 1 } else { 2 }
            } else if self.sh.slice_type == 2 {
                2
            } else {
                3
            }
        } else {
            4
        };
        for i in (0..=last_sb).rev() {
            let (xs, ys) = grid_scan[i as usize];
            let (xs, ys) = (xs as i32, ys as i32);
            let mut infer_dc = false;
            let coded = if i < last_sb && i > 0 {
                // sb_coded_flag ctx (9.3.4.2.6, non-TS branch)
                let (mut lsbw2, mut lsbh2) = if i32::min(zo_w, zo_h) < 2 {
                    (1, 1)
                } else {
                    (2, 2)
                };
                if zo_w < 2 && cidx == 0 {
                    lsbw2 = zo_w;
                    lsbh2 = 4 - lsbw2;
                } else if zo_h < 2 && cidx == 0 {
                    lsbh2 = zo_h;
                    lsbw2 = 4 - lsbh2;
                }
                let mut csbf = 0i32;
                if xs < (1 << (zo_w - lsbw2)) - 1 {
                    if sb_coded.get(&(xs + 1, ys)).copied().unwrap_or(false) {
                        csbf += 1;
                    }
                }
                if ys < (1 << (zo_h - lsbh2)) - 1 {
                    if sb_coded.get(&(xs, ys + 1)).copied().unwrap_or(false) {
                        csbf += 1;
                    }
                }
                let inc = if cidx == 0 {
                    i32::min(csbf, 1)
                } else {
                    2 + i32::min(csbf, 1)
                };
                let c = self.cabac.dec_bin(122, inc as u16)? != 0;
                sb_coded.insert((xs, ys), c);
                infer_dc = true;
                c
            } else {
                sb_coded.insert((xs, ys), true);
                true
            };
            if coded && (xs > 3 || ys > 3) && cidx == 0 {
                cu.mts_zero_out = false;
            }
            let mut first_sig_sb = num_sb as i32;
            let mut last_sig_sb: i32 = -1;
            let first0: i32 = if i == last_sb {
                last_scan_pos
            } else {
                num_sb as i32 - 1
            };
            let mut first1 = first0;
            let mut gtx0_arr = vec![0i32; num_sb];
            let mut gtx1_arr = vec![0i32; num_sb];
            let mut par_arr = vec![0i32; num_sb];
            // Loop A (pass 1)
            let mut n = first0;
            while n >= 0 && rem_bins >= 4 {
                let (lx, ly) = sb_scan[n as usize];
                let xc = (xs << log2sbw) + lx as i32;
                let yc = (ys << log2sbh) + ly as i32;
                let is_last = xc == last_x && yc == last_y;
                let s: i32 = if coded && (n > 0 || !infer_dc) && !is_last {
                    let (_ln, loc_sum) =
                        self.loc_sig_sums(&sig, &pass1, xc, yc, zo_w, zo_h);
                    let d = xc + yc;
                    let inc = if cidx == 0 {
                        i32::min((loc_sum + 1) >> 1, 3)
                            + if d < 2 { 8 } else if d < 5 { 4 } else { 0 }
                    } else {
                        36 + i32::min((loc_sum + 1) >> 1, 3) + if d < 2 { 4 } else { 0 }
                    };
                    let v = self.cabac.dec_bin(123, inc as u16)? as i32;
                    rem_bins -= 1;
                    if v != 0 {
                        infer_dc = false;
                    }
                    v
                } else if is_last {
                    1
                } else if coded
                    && infer_dc
                    && (xc & ((1 << log2sbw) - 1)) == 0
                    && (yc & ((1 << log2sbh) - 1)) == 0
                {
                    1
                } else {
                    0
                };
                sig[yc as usize][xc as usize] = s;
                if s != 0 {
                    let (loc_num, loc_sum) =
                        self.loc_sig_sums(&sig, &pass1, xc, yc, zo_w, zo_h);
                    let base_inc = |xc: i32, yc: i32| -> i32 {
                        let d = xc + yc;
                        let off = i32::min(loc_sum - loc_num, 4);
                        if xc == last_x && yc == last_y {
                            if cidx == 0 { 0 } else { 21 }
                        } else if cidx == 0 {
                            1 + off
                                + if d == 0 {
                                    15
                                } else if d < 3 {
                                    10
                                } else if d < 10 {
                                    5
                                } else {
                                    0
                                }
                        } else {
                            22 + off + if d == 0 { 5 } else { 0 }
                        }
                    };
                    let g0 = self.cabac.dec_bin(125, base_inc(xc, yc) as u16)? as i32;
                    rem_bins -= 1;
                    gtx0_arr[n as usize] = g0;
                    if g0 != 0 {
                        let par = self.cabac.dec_bin(124, base_inc(xc, yc) as u16)? as i32;
                        rem_bins -= 1;
                        par_arr[n as usize] = par;
                        let g1 =
                            self.cabac.dec_bin(125, (base_inc(xc, yc) + 32) as u16)? as i32;
                        rem_bins -= 1;
                        gtx1_arr[n as usize] = g1;
                    }
                    if last_sig_sb == -1 {
                        last_sig_sb = n;
                    }
                    first_sig_sb = n;
                }
                pass1[yc as usize][xc as usize] =
                    sig[yc as usize][xc as usize] + par_arr[n as usize] + gtx0_arr[n as usize]
                        + 2 * gtx1_arr[n as usize];
                first1 = n - 1;
                n -= 1;
            }
            // Loop B (abs_remainder for gtx1 coefficients)
            for nn in (first1 + 1..=first0).rev() {
                let (lx, ly) = sb_scan[nn as usize];
                let xc = (xs << log2sbw) + lx as i32;
                let yc = (ys << log2sbh) + ly as i32;
                let mut rem = 0i32;
                if gtx1_arr[nn as usize] != 0 {
                    let (v, _) = self.dec_rice_coded(
                        &abslevel,
                        xc,
                        yc,
                        log2w as i32,
                        log2h as i32,
                        base_level_absrem,
                    )?;
                    rem = v;
                }
                abslevel[yc as usize][xc as usize] =
                    pass1[yc as usize][xc as usize] + 2 * rem;
            }
            // Loop C (dec_abs_level for remaining positions)
            for nn in (0..=first1).rev() {
                let (lx, ly) = sb_scan[nn as usize];
                let xc = (xs << log2sbw) + lx as i32;
                let yc = (ys << log2sbh) + ly as i32;
                if coded {
                    let (dec, zp) = self.dec_rice_coded(
                        &abslevel,
                        xc,
                        yc,
                        log2w as i32,
                        log2h as i32,
                        0,
                    )?;
                    let zp = zp.unwrap();
                    let av = if dec == zp {
                        0
                    } else if dec < zp {
                        dec + 1
                    } else {
                        dec
                    };
                    abslevel[yc as usize][xc as usize] = av;
                }
                if abslevel[yc as usize][xc as usize] > 0 {
                    if last_sig_sb == -1 {
                        last_sig_sb = nn;
                    }
                    first_sig_sb = nn;
                }
            }
            // Signs
            let sign_hidden = self.sh.sign_data_hiding_used_flag
                && (last_sig_sb - first_sig_sb > 3);
            let mut sum_abs = 0i32;
            let mut sign_arr = vec![0i32; num_sb];
            for nn in (0..num_sb as i32).rev() {
                let (lx, ly) = sb_scan[nn as usize];
                let xc = (xs << log2sbw) + lx as i32;
                let yc = (ys << log2sbh) + ly as i32;
                let av = abslevel[yc as usize][xc as usize];
                if av > 0 && (!sign_hidden || nn != first_sig_sb) {
                    sign_arr[nn as usize] = self.cabac.dec_bypass()? as i32;
                }
            }
            for nn in (0..num_sb as i32).rev() {
                let (lx, ly) = sb_scan[nn as usize];
                let xc = (xs << log2sbw) + lx as i32;
                let yc = (ys << log2sbh) + ly as i32;
                let av = abslevel[yc as usize][xc as usize];
                if av > 0 {
                    let mut val = av * (1 - 2 * sign_arr[nn as usize]);
                    if sign_hidden {
                        sum_abs += av;
                        if nn == first_sig_sb && (sum_abs & 1) == 1 {
                            val = -val;
                        }
                    }
                    levels[yc as usize][xc as usize] = val;
                }
            }
        }
        let mut flat = vec![0i32; w * h];
        for y in 0..h {
            for x in 0..w {
                flat[y * w + x] = levels[y][x];
            }
        }
        Ok(flat)
    }

    fn dec_last_prefix(&mut self, is_x: bool, lts: i32, cidx: usize) -> Result<i32> {
        if lts == 0 {
            return Ok(0);
        }
        let cmax = ((lts << 1) - 1) as u32;
        let (off, shift): (i32, u32) = if cidx == 0 {
            const OFFSET_Y: [i32; 6] = [0, 0, 3, 6, 10, 15];
            (
                OFFSET_Y[(lts - 1) as usize],
                ((lts + 1) >> 2) as u32,
            )
        } else {
            (20, clip3(0, 2, (2 << lts) >> 3) as u32)
        };
        let table = if is_x { 120 } else { 121 };
        let mut ctx = |bi: u32| -> Option<(u8, u16)> {
            Some((table, (off + ((bi >> shift) as i32)) as u16))
        };
        Ok(self.cabac.dec_tr(cmax, &mut ctx)? as i32)
    }

    fn dec_last_suffix(&mut self, pref: i32) -> Result<i32> {
        if pref > 3 {
            let nbits = ((pref >> 1) - 1) as u32;
            let mut suf = 0i32;
            for _ in 0..nbits {
                suf = (suf << 1) | self.cabac.dec_bypass()? as i32;
            }
            Ok(((1 << nbits) * (2 + (pref & 1))) + suf)
        } else {
            Ok(pref)
        }
    }

    fn reconstruct_tu(&mut self, cu: &mut CuState, p: &PendingTu) -> Result<()> {
        let cidx = p.cidx;
        // Implicit MTS check: sps_mts_enabled with explicit intra
        // disabled selects DST-VII for luma dims 4..=16.
        if cidx == 0 && self.sps.mts_enabled_flag && !self.sps.explicit_mts_intra_enabled_flag {
            let lfnst_zero = true; // lfnst_idx==0 here (non-zero rejected)
            let _ = lfnst_zero;
            if (4..=16).contains(&p.w) || (4..=16).contains(&p.h) {
                return Err(Error::Unsupported(
                    "implicit multi-type transform (implicit MTS for intra luma)",
                ));
            }
        }
        let mode = if cidx == 0 {
            cu.luma_mode.unwrap_or(0)
        } else {
            cu.chroma_mode.unwrap_or(0)
        };
        let (ncbw, ncbh) = if cidx == 0 {
            (cu.cbw, cu.cbh)
        } else {
            (cu.cbw / self.sub_w, cu.cbh / self.sub_h)
        };
        let pred = self.intra_predict(
            p.x_cmp,
            p.y_cmp,
            p.w,
            p.h,
            ncbw,
            ncbh,
            cidx,
            mode,
            0,
        );
        let res: Vec<i32> = match &p.levels {
            None => vec![0; (p.w * p.h) as usize],
            Some(levels) => self.inverse_quant_transform(cu, levels, p.w, p.h, cidx, p.ts_flag)?,
        };
        let max_val = (1 << self.bitdepth) - 1;
        let cw = self.comp_w[cidx];
        for yy in 0..p.h {
            for xx in 0..p.w {
                if p.x_cmp + xx >= cw || p.y_cmp + yy >= self.comp_h[cidx] {
                    continue; // partial block at picture edge
                }
                let v = pred[(yy * p.w + xx) as usize] + res[(yy * p.w + xx) as usize];
                let v = v.clamp(0, max_val);
                self.planes[cidx][((p.y_cmp + yy) * cw + (p.x_cmp + xx)) as usize] = v;
            }
        }
        // Mark available (luma coords).
        let (lx, ly, lw, lh) = if cidx == 0 {
            (p.x_cmp, p.y_cmp, p.w, p.h)
        } else {
            (
                p.x_cmp * self.sub_w,
                p.y_cmp * self.sub_h,
                p.w * self.sub_w,
                p.h * self.sub_h,
            )
        };
        for yy in ly..i32::min(ly + lh, self.h) {
            for xx in lx..i32::min(lx + lw, self.w) {
                let i = self.idx(xx, yy);
                self.avail[cidx][i] = true;
            }
        }
        Ok(())
    }

    fn cu_qp_y(&mut self, cu: &mut CuState) -> i32 {
        if let Some(q) = cu.qp_y_final {
            return q;
        }
        let q = if cu.tree == TreeType::DualChroma {
            let cx = cu.x0 + cu.cbw / 2;
            let cy = cu.y0 + cu.cbh / 2;
            self.qpy_grid[self.idx(cx, cy)]
        } else {
            self.wrap_qp(cu.qp_pred + self.cu_qp_delta_val)
        };
        cu.qp_y_final = Some(q);
        q
    }

    fn inverse_quant_transform(
        &mut self,
        cu: &mut CuState,
        levels: &[i32],
        w: i32,
        h: i32,
        cidx: usize,
        ts_flag: bool,
    ) -> Result<Vec<i32>> {
        let bd = self.bitdepth;
        let qpbdo = self.qp_bd_offset;
        let qpy = self.cu_qp_y(cu);
        let qp_prime: i32 = if cidx == 0 {
            qpy + qpbdo
        } else {
            let qp_chroma = clip3(-qpbdo, 63, qpy);
            let qpc = self.chroma_qp_tables[cidx - 1]
                [(qp_chroma + qpbdo) as usize];
            let mut off = if self.pps.chroma_tool_offsets_present_flag {
                if cidx == 1 {
                    self.pps.cb_qp_offset
                } else {
                    self.pps.cr_qp_offset
                }
            } else {
                0
            };
            if self.pps.slice_chroma_qp_offsets_present_flag {
                off += if cidx == 1 {
                    self.sh.cb_qp_offset
                } else {
                    self.sh.cr_qp_offset
                };
            }
            off += if cidx == 1 {
                self.cu_qp_offset_cb
            } else {
                self.cu_qp_offset_cr
            };
            clip3(-qpbdo, 63, qpc + off) + qpbdo
        };
        let (log2w, log2h) = (log2i(w), log2i(h));
        let extent: i32 = if self.sps.extended_precision_flag {
            i32::max(15, i32::min(20, bd + 6))
        } else {
            15
        };
        let coeff_min = -(1 << extent);
        let coeff_max = (1 << extent) - 1;
        let log2_tr_range: i32 = extent;
        let (qp, rect, bdshift): (i32, i32, i32) = if !ts_flag {
            let q = clip3(0, 63 + qpbdo, qp_prime);
            let rect = if ((log2w + log2h) & 1) == 1 { 1 } else { 0 };
            let bs = bd + rect + (((log2w + log2h) / 2) as i32) + 10 - log2_tr_range;
            (q, rect, bs)
        } else {
            let qp_prime_ts_min = 4 + 6 * self.sps.min_qp_prime_ts as i32;
            let q = clip3(qp_prime_ts_min, 63 + qpbdo, qp_prime);
            (q, 0, 10)
        };
        let bd_offset = 1i32 << (bdshift - 1);
        const LEVEL_SCALE: [[i32; 6]; 2] = [
            [40, 45, 51, 57, 64, 72],
            [57, 64, 72, 80, 90, 102],
        ];
        let rect_idx = rect as usize;
        let ls_base = 16 * LEVEL_SCALE[rect_idx][(qp.rem_euclid(6)) as usize];
        // i64 intermediate: ls reaches ~1.67M at QP 63 and levels
        // from limited-EGk escapes reach ~8M, whose i32 product
        // would overflow before the spec clip (round-3 minor).
        let ls: i64 = (ls_base as i64) << (qp / 6);
        let mut d = vec![0i32; (w * h) as usize];
        for i in 0..d.len() {
            let dnc = (((levels[i] as i64) * ls + bd_offset as i64) >> bdshift)
                .clamp(coeff_min as i64, coeff_max as i64) as i32;
            d[i] = dnc;
        }
        if ts_flag {
            return Ok(d);
        }
        // DCT-II inverse (separable), trType 0.
        let nz_w = i32::min(w, 32) as usize;
        let nz_h = i32::min(h, 32) as usize;
        // i64 accumulation: with extended-precision coeff range
        // (+-2^20) a 32-tap sum can exceed i32 before the spec clip.
        let inv1d = |vec_in: &[i64], n: usize| -> Vec<i64> {
            if n == 1 {
                return vec_in.to_vec();
            }
            let stride = 64 / n;
            let mut out = vec![0i64; n];
            for (i, out_i) in out.iter_mut().enumerate() {
                let mut s: i64 = 0;
                for (j, &v) in vec_in.iter().enumerate() {
                    s += DCT2_MATRIX[i][j * stride] as i64 * v;
                }
                *out_i = s;
            }
            out
        };
        // Vertical
        let mut e = vec![0i64; (w * h) as usize];
        if h > 1 {
            for x in 0..nz_w {
                let col: Vec<i64> = (0..nz_h)
                    .map(|y| d[y * w as usize + x] as i64)
                    .collect();
                let out = inv1d(&col, h as usize);
                for y in 0..h as usize {
                    e[y * w as usize + x] = out[y];
                }
            }
        } else {
            for i in 0..e.len() {
                e[i] = d[i] as i64;
            }
        }
        // Intermediate rounding (both dims > 1)
        let mut g = vec![0i64; (w * h) as usize];
        if w > 1 && h > 1 {
            for i in 0..g.len() {
                let x = (i as i32) % w;
                if x < nz_w as i32 {
                    g[i] = ((e[i] + 64) >> 7).clamp(coeff_min as i64, coeff_max as i64);
                }
            }
        } else if h == 1 {
            for i in 0..g.len() {
                g[i] = d[i] as i64;
            }
        } else {
            g.copy_from_slice(&e);
        }
        // Horizontal
        let mut r = vec![0i64; (w * h) as usize];
        if w == 1 {
            r.copy_from_slice(&e);
        } else {
            for y in 0..h as usize {
                let row: Vec<i64> = (0..nz_w).map(|x| g[y * w as usize + x]).collect();
                let out = inv1d(&row, w as usize);
                for x in 0..w as usize {
                    r[y * w as usize + x] = out[x];
                }
            }
        }
        let bd2 = if w > 1 && h > 1 {
            5 + log2_tr_range - bd
        } else {
            6 + log2_tr_range - bd
        };
        let mut res = vec![0i32; (w * h) as usize];
        for i in 0..res.len() {
            res[i] = (((r[i] + (1i64 << (bd2 - 1))) >> bd2)
                .clamp(i32::MIN as i64, i32::MAX as i64)) as i32;
        }
        Ok(res)
    }
}

impl<'a> SliceDecoder<'a> {
    #[allow(clippy::too_many_arguments)]
    fn intra_predict(
        &self,
        x_tb: i32,
        y_tb: i32,
        n_tb_w: i32,
        n_tb_h: i32,
        _n_cb_w: i32,
        _n_cb_h: i32,
        cidx: usize,
        pred_mode_in: i32,
        ref_idx: i32,
    ) -> Vec<i32> {
        let bd = self.bitdepth;
        let ref_w = 2 * n_tb_w;
        let ref_h = 2 * n_tb_h;
        // Wide-angle mapping (ISP_NO_SPLIT / chroma branch).
        let mut mode = pred_mode_in;
        let (nw, nh) = (n_tb_w, n_tb_h);
        if nw != nh {
            let whr = (log2i(nw) as i32 - log2i(nh) as i32).abs();
            let thresh = if whr > 1 { 8 + 2 * whr } else { 8 };
            if nw > nh && mode >= 2 && mode < thresh {
                mode += 65;
            } else {
                let thresh2 = if whr > 1 { 60 - 2 * whr } else { 60 };
                if nh > nw && mode <= 66 && mode > thresh2 {
                    mode -= 67;
                }
            }
        }
        let ref_filter = matches!(mode, 0 | -14 | -12 | -10 | -6 | 2 | 34 | 66 | 72 | 76 | 78 | 80);
        let (x_tb_y, y_tb_y) = if cidx == 0 {
            (x_tb, y_tb)
        } else {
            (x_tb * self.sub_w, y_tb * self.sub_h)
        };
        // Reference sample availability marking + substitution.
        let mut p: HashMap<(i32, i32), i32> = HashMap::new();
        let mut avail_map: HashMap<(i32, i32), bool> = HashMap::new();
        let mut positions: Vec<(i32, i32)> = Vec::new();
        for yy in (-1 - ref_idx)..ref_h {
            positions.push((-1 - ref_idx, yy));
        }
        for xx in (-ref_idx)..ref_w {
            positions.push((xx, -1 - ref_idx));
        }
        for &(x, y) in &positions {
            let (xcn, ycn) = (x_tb + x, y_tb + y);
            let (xnb, ynb) = if cidx == 0 {
                (xcn, ycn)
            } else {
                (xcn * self.sub_w, ycn * self.sub_h)
            };
            let mut av = self.neighbour_available(x_tb_y, y_tb_y, xnb, ynb, cidx);
            if av {
                let (pw, ph) = (self.comp_w[cidx], self.comp_h[cidx]);
                if xcn < 0 || ycn < 0 || xcn >= pw || ycn >= ph {
                    av = false;
                }
            }
            avail_map.insert((x, y), av);
            if av {
                p.insert((x, y), self.planes[cidx][(ycn * self.comp_w[cidx] + xcn) as usize]);
            }
        }
        if !avail_map.values().any(|&v| v) {
            for k in &positions {
                p.insert(*k, 1 << (bd - 1));
            }
        } else {
            // Substitution step 1: bottom-left sample.
            let key = (-1 - ref_idx, ref_h - 1);
            if !avail_map.get(&key).copied().unwrap_or(true) {
                let mut seq: Vec<(i32, i32)> = Vec::new();
                let mut yy = ref_h - 1;
                while yy >= -1 - ref_idx {
                    seq.push((-1 - ref_idx, yy));
                    yy -= 1;
                }
                for xx in (-ref_idx)..ref_w {
                    seq.push((xx, -1 - ref_idx));
                }
                for k in seq {
                    if avail_map.get(&k).copied().unwrap_or(false) {
                        let v = p[&k];
                        p.insert(key, v);
                        avail_map.insert(key, true);
                        break;
                    }
                }
            }
            // Step 2: left column bottom-up.
            let x = -1 - ref_idx;
            let mut yy = ref_h - 2;
            while yy >= -1 - ref_idx {
                if !avail_map.get(&(x, yy)).copied().unwrap_or(true) {
                    let v = p[&(x, yy + 1)];
                    p.insert((x, yy), v);
                    avail_map.insert((x, yy), true);
                }
                yy -= 1;
            }
            // Step 3: top row left-to-right.
            let y = -1 - ref_idx;
            for xx in (-ref_idx)..ref_w {
                if !avail_map.get(&(xx, y)).copied().unwrap_or(true) {
                    let v = p[&(xx - 1, y)];
                    p.insert((xx, y), v);
                    avail_map.insert((xx, y), true);
                }
            }
        }
        // Reference sample filtering.
        let filter_flag = ref_idx == 0 && n_tb_w * n_tb_h > 32 && cidx == 0 && ref_filter;
        if filter_flag {
            let get = |p: &HashMap<(i32, i32), i32>, x: i32, y: i32| p[&(x, y)];
            let mut pf = p.clone();
            pf.insert(
                (-1, -1),
                (get(&p, -1, 0) + 2 * get(&p, -1, -1) + get(&p, 0, -1) + 2) >> 2,
            );
            for yy in 0..ref_h - 1 {
                pf.insert(
                    (-1, yy),
                    (get(&p, -1, yy + 1) + 2 * get(&p, -1, yy) + get(&p, -1, yy - 1) + 2) >> 2,
                );
            }
            pf.insert((-1, ref_h - 1), get(&p, -1, ref_h - 1));
            for xx in 0..ref_w - 1 {
                pf.insert(
                    (xx, -1),
                    (get(&p, xx - 1, -1) + 2 * get(&p, xx, -1) + get(&p, xx + 1, -1) + 2) >> 2,
                );
            }
            pf.insert((ref_w - 1, -1), get(&p, ref_w - 1, -1));
            p = pf;
        }
        let mut pred = if mode == 0 {
            self.pred_planar(&p, n_tb_w, n_tb_h)
        } else if mode == 1 {
            self.pred_dc(&p, n_tb_w, n_tb_h, ref_idx)
        } else if (81..=83).contains(&mode) {
            self.pred_cclm(&p, x_tb, y_tb, n_tb_w, n_tb_h, cidx, mode)
        } else {
            self.pred_angular(&p, n_tb_w, n_tb_h, ref_w, ref_h, ref_idx, ref_filter, cidx, mode)
        };
        let cond_pd = n_tb_w >= 4
            && n_tb_h >= 4
            && ref_idx == 0
            && (mode == 0 || mode == 1 || mode <= 18 || (50 <= mode && mode < 81));
        if cond_pd {
            pred = self.position_dependent(&p, &pred, n_tb_w, n_tb_h, ref_w, ref_h, mode);
        }
        pred
    }

    fn pred_planar(&self, p: &HashMap<(i32, i32), i32>, w: i32, h: i32) -> Vec<i32> {
        let (lw, lh) = (log2i(w) as i32, log2i(h) as i32);
        let mut out = vec![0i32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let pv = ((h - 1 - y) * p[&(x, -1)] + (y + 1) * p[&(-1, h)]) << lw;
                let phv = ((w - 1 - x) * p[&(-1, y)] + (x + 1) * p[&(w, -1)]) << lh;
                out[(y * w + x) as usize] = (pv + phv + w * h) >> (lw + lh + 1);
            }
        }
        out
    }

    fn pred_dc(&self, p: &HashMap<(i32, i32), i32>, w: i32, h: i32, ref_idx: i32) -> Vec<i32> {
        let dc = if w == h {
            let mut s = w;
            for x in 0..w {
                s += p[&(x, -1 - ref_idx)];
            }
            for y in 0..h {
                s += p[&(-1 - ref_idx, y)];
            }
            s >> (log2i(w) as i32 + 1)
        } else if w > h {
            let mut s = w >> 1;
            for x in 0..w {
                s += p[&(x, -1 - ref_idx)];
            }
            s >> log2i(w) as i32
        } else {
            let mut s = h >> 1;
            for y in 0..h {
                s += p[&(-1 - ref_idx, y)];
            }
            s >> log2i(h) as i32
        };
        vec![dc; (w * h) as usize]
    }

    fn pred_angular(
        &self,
        p: &HashMap<(i32, i32), i32>,
        w: i32,
        h: i32,
        ref_w: i32,
        ref_h: i32,
        ref_idx: i32,
        ref_filter: bool,
        cidx: usize,
        mode: i32,
    ) -> Vec<i32> {
        let ang = intra_pred_angle(mode);
        let inva = inv_angle(ang);
        let filt = if ref_filter || ref_idx != 0 {
            false
        } else {
            let n_tb_s = ((log2i(w) + log2i(h)) >> 1) as i32;
            let thres = match n_tb_s {
                2 => 24,
                3 => 14,
                4 => 2,
                _ => 0,
            };
            i32::min((mode - 50).abs(), (mode - 18).abs()) > thres
        };
        let mut out = vec![0i32; (w * h) as usize];
        if mode >= 34 {
            let mut refr: HashMap<i32, i32> = HashMap::new();
            for x in 0..=w + ref_idx + 1 {
                refr.insert(x, p[&(-1 - ref_idx + x, -1 - ref_idx)]);
            }
            if ang < 0 {
                for x in -h..0 {
                    let idx = i32::min((x * inva + 256) >> 9, h);
                    refr.insert(x, p[&(-1 - ref_idx, -1 - ref_idx + idx)]);
                }
            } else {
                for x in (w + 2 + ref_idx)..=ref_w + ref_idx {
                    refr.insert(x, p[&(-1 - ref_idx + x, -1 - ref_idx)]);
                }
            }
            let extra = i32::max(1, w / h) * ref_idx + 1;
            for t in 1..=extra {
                refr.insert(ref_w + ref_idx + t, p[&(-1 + ref_w, -1 - ref_idx)]);
            }
            let getref = |i: i32, refr: &HashMap<i32, i32>| -> i32 {
                if let Some(&v) = refr.get(&i) {
                    return v;
                }
                let mut ks: Vec<i32> = refr.keys().copied().collect();
                ks.sort_unstable();
                if i < ks[0] {
                    refr[&ks[0]]
                } else {
                    refr[ks.last().unwrap()]
                }
            };
            for y in 0..h {
                let i_idx = (((y + 1 + ref_idx) * ang) >> 5) + ref_idx;
                let i_fact = ((y + 1 + ref_idx) * ang) & 31;
                for x in 0..w {
                    out[(y * w + x) as usize] = if cidx == 0 {
                        let f = if filt { FG[i_fact as usize] } else { FC[i_fact as usize] };
                        let s: i32 = (0..4).map(|j| f[j] * getref(x + i_idx + j as i32, &refr)).sum();
                        clip1((s + 32) >> 6, self.bitdepth)
                    } else if i_fact != 0 {
                        ((32 - i_fact) * getref(x + i_idx + 1, &refr)
                            + i_fact * getref(x + i_idx + 2, &refr)
                            + 16)
                            >> 5
                    } else {
                        getref(x + i_idx + 1, &refr)
                    };
                }
            }
        } else {
            let mut refr: HashMap<i32, i32> = HashMap::new();
            for x in 0..=h + ref_idx + 1 {
                refr.insert(x, p[&(-1 - ref_idx, -1 - ref_idx + x)]);
            }
            if ang < 0 {
                for x in -w..0 {
                    let idx = i32::min((x * inva + 256) >> 9, w);
                    refr.insert(x, p[&(-1 - ref_idx + idx, -1 - ref_idx)]);
                }
            } else {
                for x in (h + 2 + ref_idx)..=ref_h + ref_idx {
                    refr.insert(x, p[&(-1 - ref_idx, -1 - ref_idx + x)]);
                }
            }
            let extra = i32::max(1, h / w) * ref_idx + 1;
            for t in 1..=extra {
                refr.insert(ref_h + ref_idx + t, p[&(-1 - ref_idx, -1 + ref_h)]);
            }
            let getref = |i: i32, refr: &HashMap<i32, i32>| -> i32 {
                if let Some(&v) = refr.get(&i) {
                    return v;
                }
                let mut ks: Vec<i32> = refr.keys().copied().collect();
                ks.sort_unstable();
                if i < ks[0] {
                    refr[&ks[0]]
                } else {
                    refr[ks.last().unwrap()]
                }
            };
            for x in 0..w {
                let i_idx = (((x + 1 + ref_idx) * ang) >> 5) + ref_idx;
                let i_fact = ((x + 1 + ref_idx) * ang) & 31;
                for y in 0..h {
                    out[(y * w + x) as usize] = if cidx == 0 {
                        let f = if filt { FG[i_fact as usize] } else { FC[i_fact as usize] };
                        let s: i32 = (0..4).map(|j| f[j] * getref(y + i_idx + j as i32, &refr)).sum();
                        clip1((s + 32) >> 6, self.bitdepth)
                    } else if i_fact != 0 {
                        ((32 - i_fact) * getref(y + i_idx + 1, &refr)
                            + i_fact * getref(y + i_idx + 2, &refr)
                            + 16)
                            >> 5
                    } else {
                        getref(y + i_idx + 1, &refr)
                    };
                }
            }
        }
        out
    }

    fn position_dependent(
        &self,
        p: &HashMap<(i32, i32), i32>,
        pred: &[i32],
        w: i32,
        h: i32,
        ref_w: i32,
        ref_h: i32,
        mode: i32,
    ) -> Vec<i32> {
        let nscale: i32 = if mode > 50 {
            let inva = inv_angle(intra_pred_angle(mode));
            let v = 3 * inva - 2;
            let fl = if v > 0 { 31 - v.leading_zeros() as i32 } else { 0 };
            i32::min(2, log2i(h) as i32 - fl + 8)
        } else if mode < 18 && mode != 0 && mode != 1 {
            let inva = inv_angle(intra_pred_angle(mode));
            let v = 3 * inva - 2;
            let fl = if v > 0 { 31 - v.leading_zeros() as i32 } else { 0 };
            i32::min(2, log2i(w) as i32 - fl + 8)
        } else {
            ((log2i(w) + log2i(h)) as i32 - 2) >> 2
        };
        let main_ref: Vec<i32> = (0..ref_w).map(|x| p[&(x, -1)]).collect();
        let side_ref: Vec<i32> = (0..ref_h).map(|y| p[&(-1, y)]).collect();
        let mut out = vec![0i32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let (ref_l, ref_t, wt, wl) = if mode == 0 || mode == 1 {
                    (
                        p[&(-1, y)],
                        p[&(x, -1)],
                        pdpc_weight(y, nscale),
                        pdpc_weight(x, nscale),
                    )
                } else if mode == 18 || mode == 50 {
                    let base = pred[(y * w + x) as usize];
                    (
                        p[&(-1, y)] - p[&(-1, -1)] + base,
                        p[&(x, -1)] - p[&(-1, -1)] + base,
                        if mode == 18 { pdpc_weight(y, nscale) } else { 0 },
                        if mode == 50 { pdpc_weight(x, nscale) } else { 0 },
                    )
                } else if mode < 18 && nscale >= 0 {
                    let inva = inv_angle(intra_pred_angle(mode));
                    let dx = x + (((y + 1) * inva + 256) >> 9);
                    let rt = if y < (3 << nscale) && dx >= 0 && dx < ref_w {
                        main_ref[dx as usize]
                    } else {
                        0
                    };
                    (0, rt, pdpc_weight(y, nscale), 0)
                } else if mode > 50 && nscale >= 0 {
                    let inva = inv_angle(intra_pred_angle(mode));
                    let dy = y + (((x + 1) * inva + 256) >> 9);
                    let rl = if x < (3 << nscale) && dy >= 0 && dy < ref_h {
                        side_ref[dy as usize]
                    } else {
                        0
                    };
                    (rl, 0, 0, pdpc_weight(x, nscale))
                } else {
                    (0, 0, 0, 0)
                };
                let v = (ref_l * wl + ref_t * wt
                    + (64 - wl - wt) * pred[(y * w + x) as usize]
                    + 32)
                    >> 6;
                out[(y * w + x) as usize] = clip1(v, self.bitdepth);
            }
        }
        out
    }

    fn pred_cclm(
        &self,
        p: &HashMap<(i32, i32), i32>,
        x_tb_c: i32,
        y_tb_c: i32,
        w: i32,
        h: i32,
        cidx: usize,
        mode: i32,
    ) -> Vec<i32> {
        let (sub_w, sub_h) = (self.sub_w, self.sub_h);
        let x_tb_y = if sub_w > 1 { x_tb_c << (sub_w - 1) } else { x_tb_c };
        let y_tb_y = if sub_h > 1 { y_tb_c << (sub_h - 1) } else { y_tb_c };
        let avail_l = self.neighbour_available(x_tb_y, y_tb_y, x_tb_y - 1, y_tb_y, cidx);
        let avail_t = self.neighbour_available(x_tb_y, y_tb_y, x_tb_y, y_tb_y - 1, cidx);
        let mut num_top_right = 0i32;
        if mode == 83 {
            for xx in w..2 * w {
                if self.neighbour_available(x_tb_y, y_tb_y, x_tb_y + xx * sub_w, y_tb_y - 1, cidx) {
                    num_top_right += 1;
                } else {
                    break;
                }
            }
        }
        let mut num_left_below = 0i32;
        if mode == 82 {
            for yy in h..2 * h {
                if self.neighbour_available(x_tb_y, y_tb_y, x_tb_y - 1, y_tb_y + yy * sub_h, cidx) {
                    num_left_below += 1;
                } else {
                    break;
                }
            }
        }
        let (num_samp_t, num_samp_l) = if mode == 81 {
            (if avail_t { w } else { 0 }, if avail_l { h } else { 0 })
        } else {
            (
                if avail_t && mode == 83 {
                    w + i32::min(num_top_right, h)
                } else {
                    0
                },
                if avail_l && mode == 82 {
                    h + i32::min(num_left_below, w)
                } else {
                    0
                },
            )
        };
        if num_samp_l == 0 && num_samp_t == 0 {
            return vec![1 << (self.bitdepth - 1); (w * h) as usize];
        }
        let plane_y = &self.planes[0];
        let yw = self.comp_w[0];
        let get_y = |x: i32, y: i32, slf: &Self| -> i32 {
            let _ = slf;
            plane_y[((y_tb_y + y) * yw + (x_tb_y + x)) as usize]
        };
        let mut py: HashMap<(i32, i32), i32> = HashMap::new();
        for yy in 0..h * sub_h {
            for xx in 0..w * sub_w {
                py.insert((xx, yy), get_y(xx, yy, self));
            }
        }
        if avail_l {
            let ylo = if avail_t { -1 } else { 0 };
            let ymax = sub_h * i32::max(h, num_samp_l);
            for xx in -3..0 {
                for yy in ylo..ymax {
                    py.insert((xx, yy), get_y(xx, yy, self));
                }
            }
        }
        if !avail_t {
            for xx in -2..w * sub_w {
                let v0 = *py.get(&(xx, 0)).unwrap_or(&512);
                py.insert((xx, -2), v0);
                py.insert((xx, -1), v0);
            }
        }
        if avail_t {
            let xlo = if avail_l { -1 } else { 0 };
            let xmax = sub_w * i32::max(w, num_samp_t);
            for xx in xlo..xmax {
                for yy in -3..0 {
                    py.insert((xx, yy), get_y(xx, yy, self));
                }
            }
        }
        if !avail_l {
            for yy in -2..h * sub_h {
                let v = py[&(0, yy)];
                py.insert((-1, yy), v);
            }
        }
        let vert_colloc = self.sps.chroma_vertical_collocated_flag;
        let mut p_ds_y = vec![0i32; (w * h) as usize];
        for yy in 0..h {
            for xx in 0..w {
                let v = if sub_w == 1 && sub_h == 1 {
                    py[&(xx, yy)]
                } else if sub_h == 1 {
                    (py[&(sub_w * xx - 1, yy)] + 2 * py[&(sub_w * xx, yy)]
                        + py[&(sub_w * xx + 1, yy)]
                        + 2)
                        >> 2
                } else if vert_colloc {
                    (py[&(sub_w * xx, sub_h * yy - 1)]
                        + py[&(sub_w * xx - 1, sub_h * yy)]
                        + 4 * py[&(sub_w * xx, sub_h * yy)]
                        + py[&(sub_w * xx + 1, sub_h * yy)]
                        + py[&(sub_w * xx, sub_h * yy + 1)]
                        + 4)
                        >> 3
                } else {
                    (py[&(sub_w * xx - 1, sub_h * yy)]
                        + py[&(sub_w * xx - 1, sub_h * yy + 1)]
                        + 2 * py[&(sub_w * xx, sub_h * yy)]
                        + 2 * py[&(sub_w * xx, sub_h * yy + 1)]
                        + py[&(sub_w * xx + 1, sub_h * yy)]
                        + py[&(sub_w * xx + 1, sub_h * yy + 1)]
                        + 4)
                        >> 3
                };
                p_ds_y[(yy * w + xx) as usize] = v;
            }
        }
        let b_ctu_boundary = (y_tb_y & (self.ctb_size - 1)) == 0;
        let cnt_pick = |num_samp: i32, avail: bool, is_left: bool| -> (usize, Vec<i32>) {
            let enabled = avail
                && (mode == 81 || (is_left && mode == 82) || (!is_left && mode == 83));
            if !enabled {
                return (0, Vec::new());
            }
            let num_is4n = if avail_t && avail_l && mode == 81 { 0 } else { 1 };
            let start = num_samp >> (2 + num_is4n);
            let step = i32::max(1, num_samp >> (1 + num_is4n));
            let cnt = i32::min(num_samp, (1 + num_is4n) << 1);
            (
                cnt as usize,
                (0..cnt).map(|pos| start + pos * step).collect(),
            )
        };
        let (cnt_t, pick_t) = cnt_pick(num_samp_t, avail_t, false);
        let (cnt_l, pick_l) = cnt_pick(num_samp_l, avail_l, true);
        let mut sel_c: Vec<i32> = Vec::new();
        let mut sel_y: Vec<i32> = Vec::new();
        for &xx in &pick_t {
            sel_c.push(p[&(xx, -1)]);
            let v = if sub_w == 1 && sub_h == 1 {
                py[&(xx, -1)]
            } else if sub_h != 1 && !b_ctu_boundary {
                if vert_colloc {
                    (py[&(sub_w * xx, -3)]
                        + py[&(sub_w * xx - 1, -2)]
                        + 4 * py[&(sub_w * xx, -2)]
                        + py[&(sub_w * xx + 1, -2)]
                        + py[&(sub_w * xx, -1)]
                        + 4)
                        >> 3
                } else {
                    (py[&(sub_w * xx - 1, -1)]
                        + py[&(sub_w * xx - 1, -2)]
                        + 2 * py[&(sub_w * xx, -1)]
                        + 2 * py[&(sub_w * xx, -2)]
                        + py[&(sub_w * xx + 1, -1)]
                        + py[&(sub_w * xx + 1, -2)]
                        + 4)
                        >> 3
                }
            } else {
                (py[&(sub_w * xx - 1, -1)] + 2 * py[&(sub_w * xx, -1)]
                    + py[&(sub_w * xx + 1, -1)]
                    + 2)
                    >> 2
            };
            sel_y.push(v);
        }
        for &yy in &pick_l {
            sel_c.push(p[&(-1, yy)]);
            let v = if sub_w == 1 && sub_h == 1 {
                py[&(-1, yy)]
            } else if sub_h == 1 {
                (py[&(-1 - sub_w, yy)] + 2 * py[&(-sub_w, yy)] + py[&(1 - sub_w, yy)] + 2) >> 2
            } else if vert_colloc {
                (py[&(-sub_w, sub_h * yy - 1)]
                    + py[&(-1 - sub_w, sub_h * yy)]
                    + 4 * py[&(-sub_w, sub_h * yy)]
                    + py[&(1 - sub_w, sub_h * yy)]
                    + py[&(-sub_w, sub_h * yy + 1)]
                    + 4)
                    >> 3
            } else {
                (py[&(-1 - sub_w, sub_h * yy)]
                    + py[&(-1 - sub_w, sub_h * yy + 1)]
                    + 2 * py[&(-sub_w, sub_h * yy)]
                    + 2 * py[&(-sub_w, sub_h * yy + 1)]
                    + py[&(1 - sub_w, sub_h * yy)]
                    + py[&(1 - sub_w, sub_h * yy + 1)]
                    + 4)
                    >> 3
            };
            sel_y.push(v);
        }
        let dup4 = |a: &[i32], total: usize| -> Vec<i32> {
            let mut v: Vec<i32> = a.to_vec();
            while v.len() < 4 {
                v.push(0);
            }
            if total == 2 {
                let tmp = v[0];
                v[3] = tmp;
                v[2] = v[1];
                v[0] = v[1];
                v[1] = v[3];
            }
            v
        };
        let total = cnt_t + cnt_l;
        let sy = dup4(&sel_y, total);
        let sc = dup4(&sel_c, total);
        let mut min_g = [0usize, 2usize];
        let mut max_g = [1usize, 3usize];
        if sy[min_g[0]] > sy[min_g[1]] {
            min_g.swap(0, 1);
        }
        if sy[max_g[0]] > sy[max_g[1]] {
            max_g.swap(0, 1);
        }
        if sy[min_g[0]] > sy[max_g[1]] {
            std::mem::swap(&mut min_g, &mut max_g);
        }
        if sy[min_g[1]] > sy[max_g[0]] {
            // spec: swap minGrpIdx[1] and maxGrpIdx[0] values
            let t = min_g[1];
            min_g[1] = max_g[0];
            max_g[0] = t;
        }
        let max_y = (sy[max_g[0]] + sy[max_g[1]] + 1) >> 1;
        let max_c = (sc[max_g[0]] + sc[max_g[1]] + 1) >> 1;
        let min_y = (sy[min_g[0]] + sy[min_g[1]] + 1) >> 1;
        let min_c = (sc[min_g[0]] + sc[min_g[1]] + 1) >> 1;
        let diff = max_y - min_y;
        let (a_coef, k_coef, b_coef) = if diff != 0 {
            let diff_c = max_c - min_c;
            let mut x = 31 - diff.leading_zeros() as i32;
            let norm_diff = ((diff << 4) >> x) & 15;
            if norm_diff != 0 {
                x += 1;
            }
            let yv = if diff_c.abs() > 0 {
                (31 - diff_c.abs().leading_zeros() as i32) + 1
            } else {
                0
            };
            const DIV_SIG: [i32; 16] = [0, 7, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 1, 1, 0];
            let mut a = (diff_c * (DIV_SIG[norm_diff as usize] | 8) + (1 << yv) - 1) >> yv;
            let kk = if 3 + x - yv < 1 { 1 } else { 3 + x - yv };
            if 3 + x - yv < 1 {
                a = a.signum() * 15;
            }
            let b = min_c - ((a * min_y) >> kk);
            (a, kk, b)
        } else {
            (0, 0, min_c)
        };
        let mut out = vec![0i32; (w * h) as usize];
        for i in 0..out.len() {
            out[i] = clip1(((p_ds_y[i] * a_coef) >> k_coef) + b_coef, self.bitdepth);
        }
        out
    }
}

fn clip1(v: i32, bitdepth: i32) -> i32 {
    clip3(0, (1 << bitdepth) - 1, v)
}

/// PDPC weight `32 >> ((pos << 1) >> nscale)` (8.4.5.2.15 eqs.
/// 402/403/406/407/411/417). The spec shift is mathematical: once
/// the shift amount reaches 5 the weight is 0. Guarding here also
/// avoids Rust shift-overflow panics (debug) / masked-shift wrong
/// weights (release) for large pos with small nscale (e.g. tall
/// blocks: 4x64 planar, 4x32 angular mode 2).
fn pdpc_weight(pos: i32, nscale: i32) -> i32 {
    let shift = (pos << 1) >> nscale;
    if shift >= 5 {
        0
    } else {
        32 >> shift
    }
}

fn intra_pred_angle(mode: i32) -> i32 {
    match mode {
        -14 => 512,
        -13 => 341,
        -12 => 256,
        -11 => 171,
        -10 => 128,
        -9 => 102,
        -8 => 86,
        -7 => 73,
        -6 => 64,
        -5 => 57,
        -4 => 51,
        -3 => 45,
        -2 => 39,
        -1 => 35,
        2 => 32,
        3 => 29,
        4 => 26,
        5 => 23,
        6 => 20,
        7 => 18,
        8 => 16,
        9 => 14,
        10 => 12,
        11 => 10,
        12 => 8,
        13 => 6,
        14 => 4,
        15 => 3,
        16 => 2,
        17 => 1,
        18 => 0,
        19 => -1,
        20 => -2,
        21 => -3,
        22 => -4,
        23 => -6,
        24 => -8,
        25 => -10,
        26 => -12,
        27 => -14,
        28 => -16,
        29 => -18,
        30 => -20,
        31 => -23,
        32 => -26,
        33 => -29,
        34 => -32,
        35 => -29,
        36 => -26,
        37 => -23,
        38 => -20,
        39 => -18,
        40 => -16,
        41 => -14,
        42 => -12,
        43 => -10,
        44 => -8,
        45 => -6,
        46 => -4,
        47 => -3,
        48 => -2,
        49 => -1,
        50 => 0,
        51 => 1,
        52 => 2,
        53 => 3,
        54 => 4,
        55 => 6,
        56 => 8,
        57 => 10,
        58 => 12,
        59 => 14,
        60 => 16,
        61 => 18,
        62 => 20,
        63 => 23,
        64 => 26,
        65 => 29,
        66 => 32,
        67 => 35,
        68 => 39,
        69 => 45,
        70 => 51,
        71 => 57,
        72 => 64,
        73 => 73,
        74 => 86,
        75 => 102,
        76 => 128,
        77 => 171,
        78 => 256,
        79 => 341,
        80 => 512,
        _ => 0,
    }
}

fn inv_angle(ang: i32) -> i32 {
    if ang == 0 {
        return 0;
    }
    let a = ang.abs();
    let q = (2 * 16384 + a) / (2 * a);
    if ang > 0 {
        q
    } else {
        -q
    }
}

const FC: [[i32; 4]; 32] = [
    [0, 64, 0, 0],
    [-1, 63, 2, 0],
    [-2, 62, 4, 0],
    [-2, 60, 7, -1],
    [-2, 58, 10, -2],
    [-3, 57, 12, -2],
    [-4, 56, 14, -2],
    [-4, 55, 15, -2],
    [-4, 54, 16, -2],
    [-5, 53, 18, -2],
    [-6, 52, 20, -2],
    [-6, 49, 24, -3],
    [-6, 46, 28, -4],
    [-5, 44, 29, -4],
    [-4, 42, 30, -4],
    [-4, 39, 33, -4],
    [-4, 36, 36, -4],
    [-4, 33, 39, -4],
    [-4, 30, 42, -4],
    [-4, 29, 44, -5],
    [-4, 28, 46, -6],
    [-3, 24, 49, -6],
    [-2, 20, 52, -6],
    [-2, 18, 53, -5],
    [-2, 16, 54, -4],
    [-2, 15, 55, -4],
    [-2, 14, 56, -4],
    [-2, 12, 57, -3],
    [-2, 10, 58, -2],
    [-1, 7, 60, -2],
    [0, 4, 62, -2],
    [0, 2, 63, -1],
];

const FG: [[i32; 4]; 32] = [
    [16, 32, 16, 0],
    [16, 32, 16, 0],
    [15, 31, 17, 1],
    [15, 31, 17, 1],
    [14, 30, 18, 2],
    [14, 30, 18, 2],
    [13, 29, 19, 3],
    [13, 29, 19, 3],
    [12, 28, 20, 4],
    [12, 28, 20, 4],
    [11, 27, 21, 5],
    [11, 27, 21, 5],
    [10, 26, 22, 6],
    [10, 26, 22, 6],
    [9, 25, 23, 7],
    [9, 25, 23, 7],
    [8, 24, 24, 8],
    [8, 24, 24, 8],
    [7, 23, 25, 9],
    [7, 23, 25, 9],
    [6, 22, 26, 10],
    [6, 22, 26, 10],
    [5, 21, 27, 11],
    [5, 21, 27, 11],
    [4, 20, 28, 12],
    [4, 19, 29, 13],
    [3, 19, 29, 13],
    [3, 18, 30, 14],
    [2, 18, 30, 14],
    [2, 17, 31, 15],
    [1, 17, 31, 15],
    [1, 17, 31, 15],
];

#[cfg(test)]
mod tests {
    use super::pdpc_weight;

    #[test]
    fn pdpc_weight_matches_spec_and_never_overflows() {
        // (pos, nscale) -> weight = 32 >> ((pos<<1)>>nscale), 0 if shift>=5.
        assert_eq!(pdpc_weight(0, 0), 32); // shift 0
        assert_eq!(pdpc_weight(1, 0), 8); // shift 2
        assert_eq!(pdpc_weight(2, 0), 2); // shift 4
        assert_eq!(pdpc_weight(3, 0), 0); // shift 6
        // Tall-block regressions (reviewer fuzz seeds 42/777):
        // 4x32 angular mode 2 reaches y=31 with nscale=0 (shift 62),
        // and y=16 (shift 32) previously panicked in debug and
        // produced weight 32 in release via masked shift.
        assert_eq!(pdpc_weight(16, 0), 0);
        assert_eq!(pdpc_weight(31, 0), 0);
        assert_eq!(pdpc_weight(63, 0), 0);
        assert_eq!(pdpc_weight(1000, 0), 0);
        // nscale=2: shift = (pos<<1)>>2; pos 8 -> 4 -> weight 2.
        assert_eq!(pdpc_weight(8, 2), 2);
        assert_eq!(pdpc_weight(16, 2), 0); // shift 8
        assert_eq!(pdpc_weight(0, 2), 32);
    }
}
