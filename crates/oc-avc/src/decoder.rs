//! Slice header parsing, picture order counts, the decoded picture
//! buffer and reference list construction (H.264 7.3.3, 8.2, 8.4.3,
//! 8.4.4). Macroblock reconstruction lives in [`crate::mb`].

use std::sync::Arc;

use crate::bitreader::{ebsp_to_rbsp, BitReader};
use crate::error::{Error, Result};
use crate::mbinfo::MbInfo;
use crate::nal::{self, NalHeader};
use crate::param::{ParamSets, Pps, Sps};
use crate::picture::Picture;

/// One weighted-prediction entry for a reference index.
#[derive(Debug, Clone, Copy, Default)]
pub struct PredWeight {
    pub luma_flag: bool,
    pub luma_weight: i32,
    pub luma_offset: i32,
    pub chroma_flag: bool,
    pub chroma_weight: [i32; 2],
    pub chroma_offset: [i32; 2],
}

#[derive(Debug, Clone)]
pub struct RefListMod {
    pub idc: u32,
    pub abs_diff_pic_num_minus1: u32,
    pub long_term_pic_num: u32,
}

#[derive(Debug, Clone)]
pub struct MmcoOp {
    pub op: u32,
    pub diff_of_pic_nums_minus1: u32,
    pub long_term_pic_num: u32,
    pub long_term_frame_idx: u32,
    pub max_long_term_frame_idx_plus1: u32,
}

#[derive(Debug, Clone, Default)]
pub struct SliceHeader {
    pub first_mb_in_slice: u32,
    pub slice_type_raw: u32,
    /// slice_type modulo 5: 0 P, 1 B, 2 I, 3 SP, 4 SI.
    pub slice_type: u32,
    pub pps_id: u32,
    pub frame_num: u32,
    pub field_pic_flag: bool,
    pub bottom_field_flag: bool,
    pub idr_pic_id: u32,
    pub pic_order_cnt_lsb: u32,
    pub delta_pic_order_cnt_bottom: i32,
    pub delta_pic_order_cnt: [i32; 2],
    pub redundant_pic_cnt: u32,
    pub direct_spatial_mv_pred_flag: bool,
    pub num_ref_idx_active_override_flag: bool,
    pub num_ref_idx_l0_active_minus1: u32,
    pub num_ref_idx_l1_active_minus1: u32,
    pub ref_list_modification_flag_l0: bool,
    pub ref_list_modification_flag_l1: bool,
    pub ref_list_mod_l0: Vec<RefListMod>,
    pub ref_list_mod_l1: Vec<RefListMod>,
    pub luma_log2_weight_denom: u32,
    pub chroma_log2_weight_denom: u32,
    pub pred_weight_l0: Vec<PredWeight>,
    pub pred_weight_l1: Vec<PredWeight>,
    pub has_pred_weight_l0: bool,
    pub has_pred_weight_l1: bool,
    pub no_output_of_prior_pics_flag: bool,
    pub long_term_reference_flag: bool,
    pub adaptive_ref_pic_marking_mode_flag: bool,
    pub mmco: Vec<MmcoOp>,
    pub cabac_init_idc: u32,
    pub slice_qp_delta: i32,
    pub disable_deblocking_filter_idc: u32,
    pub slice_alpha_c0_offset_div2: i32,
    pub slice_beta_offset_div2: i32,
    /// Bit position in the RBSP where slice data begins.
    pub data_bit_pos: usize,
}

fn parse_ref_list_modification(
    r: &mut BitReader,
    slice_type: u32,
    list: u32,
) -> Result<(bool, Vec<RefListMod>)> {
    // Caller decides whether the flag is present at all.
    let _ = (slice_type, list);
    let flag = r.flag()?;
    let mut mods = Vec::new();
    if flag {
        loop {
            let idc = r.ue()?;
            let mut m = RefListMod { idc, abs_diff_pic_num_minus1: 0, long_term_pic_num: 0 };
            // modification_of_pic_nums_idc: 0=subtract abs_diff, 1=add
            // abs_diff, 2=long_term_pic_num, 3=terminator (7.3.3.1).
            match idc {
                3 => break,
                0 | 1 => m.abs_diff_pic_num_minus1 = r.ue()?,
                2 => m.long_term_pic_num = r.ue()?,
                _ => return Err(Error::Invalid("modification_of_pic_nums_idc > 3")),
            }
            mods.push(m);
        }
    }
    Ok((flag, mods))
}

fn parse_pred_weight_table(
    r: &mut BitReader,
    sps: &Sps,
    num_l0: usize,
    num_l1: usize,
    is_b: bool,
) -> Result<(u32, u32, Vec<PredWeight>, Vec<PredWeight>, bool, bool)> {
    let luma_denom = r.ue()?;
    let chroma_denom = if sps.chroma_format_idc != 0 { r.ue()? } else { 0 };
    let read_list = |r: &mut BitReader, n: usize| -> Result<(Vec<PredWeight>, bool)> {
        let mut v = Vec::with_capacity(n);
        let mut any_flag = n > 0;
        for _ in 0..n {
            let mut w = PredWeight::default();
            w.luma_flag = r.flag()?;
            if w.luma_flag {
                w.luma_weight = r.se()?;
                w.luma_offset = r.se()?;
            }
            if sps.chroma_format_idc != 0 {
                w.chroma_flag = r.flag()?;
                if w.chroma_flag {
                    for c in 0..2 {
                        w.chroma_weight[c] = r.se()?;
                        w.chroma_offset[c] = r.se()?;
                    }
                }
            }
            if !w.luma_flag && !w.chroma_flag {
                any_flag = false;
            }
            v.push(w);
        }
        Ok((v, any_flag || n == 0 && false))
    };
    let (l0, has0) = read_list(r, num_l0)?;
    let (l1, has1) = if is_b { read_list(r, num_l1)? } else { (Vec::new(), false) };
    // has_* means "a table is present (possibly all-default entries)".
    Ok((luma_denom, chroma_denom, l0, l1, has0 || num_l0 > 0, has1 || num_l1 > 0))
}

pub fn parse_slice_header(
    nal: &[u8],
    header: NalHeader,
    params: &ParamSets,
) -> Result<(SliceHeader, Sps, Pps)> {
    if nal.len() < 2 {
        return Err(Error::Invalid("slice NAL too short"));
    }
    let rbsp = ebsp_to_rbsp(&nal[1..]);
    let mut r = BitReader::new(&rbsp);
    let first_mb = r.ue()?;
    let slice_type_raw = r.ue()?;
    if slice_type_raw > 9 {
        return Err(Error::Invalid("slice_type > 9"));
    }
    let pps_id = r.ue()?;
    let pps = params
        .pps
        .get(&pps_id)
        .cloned()
        .ok_or(Error::InvalidParameterSet("slice references unknown PPS"))?;
    let sps = params
        .sps
        .get(&pps.sps_id)
        .cloned()
        .ok_or(Error::InvalidParameterSet("PPS references unknown SPS"))?;
    if sps.separate_colour_plane_flag {
        return Err(Error::Unsupported("separate_colour_plane_flag"));
    }
    let slice_type = slice_type_raw % 5;
    if slice_type == 3 || slice_type == 4 {
        // SP/SI slices carry extra header fields; rejected by name for now.
        return Err(Error::Unsupported(match slice_type {
            3 => "SP slices",
            _ => "SI slices",
        }));
    }
    if sps.pic_order_cnt_type == 1 {
        return Err(Error::Unsupported("pic_order_cnt_type=1"));
    }
    if !sps.frame_mbs_only_flag {
        return Err(Error::Unsupported("field pictures / interlaced slices"));
    }
    let is_idr = header.nal_unit_type == nal::NAL_SLICE_IDR;
    let _colour_plane = if sps.separate_colour_plane_flag {
        r.u(2)?
    } else {
        0
    };
    let frame_num = r.u(sps.log2_max_frame_num_minus4 + 4)?;
    let mut field_pic_flag = false;
    let mut bottom_field_flag = false;
    if !sps.frame_mbs_only_flag {
        field_pic_flag = r.flag()?;
        if field_pic_flag {
            bottom_field_flag = r.flag()?;
        }
    }
    let mut idr_pic_id = 0u32;
    if is_idr {
        idr_pic_id = r.ue()?;
    }
    let mut poc_lsb = 0u32;
    let mut delta_bottom = 0i32;
    if sps.pic_order_cnt_type == 0 {
        poc_lsb = r.u(sps.log2_max_pic_order_cnt_lsb_minus4 + 4)?;
        if pps.bottom_field_pic_order_in_frame_present_flag && !field_pic_flag {
            delta_bottom = r.se()?;
        }
    } else if sps.pic_order_cnt_type == 1 {
        unreachable!("pic_order_cnt_type=1 rejected above")
    }
    let mut redundant = 0u32;
    if pps.redundant_pic_cnt_present_flag {
        redundant = r.ue()?;
        if redundant != 0 {
            return Err(Error::Unsupported("redundant pictures (redundant_pic_cnt != 0)"));
        }
    }
    let is_b = slice_type == 1;
    let is_p = slice_type == 0;
    let direct_spatial = if is_b { r.flag()? } else { false };
    let mut num_override = false;
    let mut num_l0_minus1 = pps.num_ref_idx_l0_default_active_minus1;
    let mut num_l1_minus1 = pps.num_ref_idx_l1_default_active_minus1;
    if is_p || is_b {
        num_override = r.flag()?;
        if num_override {
            num_l0_minus1 = r.ue()?;
            if is_b {
                num_l1_minus1 = r.ue()?;
            }
        }
    }
    let num_l0 = (num_l0_minus1 as usize + 1).min(32);
    let num_l1 = (num_l1_minus1 as usize + 1).min(32);
    let (mod0_flag, mod_l0) = if slice_type != 2 {
        parse_ref_list_modification(&mut r, slice_type, 0)?
    } else {
        (false, Vec::new())
    };
    let (mod1_flag, mod_l1) = if is_b {
        parse_ref_list_modification(&mut r, slice_type, 1)?
    } else {
        (false, Vec::new())
    };
    // Weighted prediction tables.
    let mut luma_denom = 0u32;
    let mut chroma_denom = 0u32;
    let mut wl0: Vec<PredWeight> = Vec::new();
    let mut wl1: Vec<PredWeight> = Vec::new();
    let mut has_wl0 = false;
    let mut has_wl1 = false;
    let want_l0 = pps.weighted_pred_flag && is_p;
    // weighted_bipred_idc: 1 = explicit weighted prediction (table
    // present); 0 and 2 = implicit (no table). Verified against
    // libx264 streams (idc=2 B slices carry no pred_weight_table).
    let want_b = pps.weighted_bipred_idc == 1 && is_b;
    if want_l0 || want_b {
        let (ld, cd, a, b, h0, h1) =
            parse_pred_weight_table(&mut r, &sps, num_l0, num_l1, is_b)?;
        luma_denom = ld;
        chroma_denom = cd;
        wl0 = a;
        wl1 = b;
        has_wl0 = h0;
        has_wl1 = h1 && is_b;
    }
    let mut no_output = false;
    let mut lt_ref = false;
    let mut adaptive = false;
    let mut mmco: Vec<MmcoOp> = Vec::new();
    if header.nal_ref_idc != 0 {
        if is_idr {
            no_output = r.flag()?;
            lt_ref = r.flag()?;
        } else {
            adaptive = r.flag()?;
            if adaptive {
                loop {
                    let op = r.ue()?;
                    if op == 0 {
                        break;
                    }
                    let mut m = MmcoOp {
                        op,
                        diff_of_pic_nums_minus1: 0,
                        long_term_pic_num: 0,
                        long_term_frame_idx: 0,
                        max_long_term_frame_idx_plus1: 0,
                    };
                    match op {
                        1 => m.diff_of_pic_nums_minus1 = r.ue()?,
                        2 => m.long_term_pic_num = r.ue()?,
                        3 => {
                            m.diff_of_pic_nums_minus1 = r.ue()?;
                            m.long_term_frame_idx = r.ue()?;
                        }
                        4 => m.max_long_term_frame_idx_plus1 = r.ue()?,
                        5 => {}
                        6 => m.long_term_frame_idx = r.ue()?,
                        _ => return Err(Error::Invalid("memory_management_control_operation > 6")),
                    }
                    mmco.push(m);
                }
            }
        }
    }
    let mut cabac_init_idc = 0u32;
    if pps.entropy_coding_mode_flag && slice_type != 2 {
        cabac_init_idc = r.ue()?;
    }
    let slice_qp_delta = r.se()?;
    let pic_qp = 26 + pps.pic_init_qp_minus26 + slice_qp_delta;
    if !(0..=51).contains(&pic_qp) {
        return Err(Error::Invalid("SliceQPY out of range"));
    }
    let mut disable_deblock = 0u32;
    let mut alpha = 0i32;
    let mut beta = 0i32;
    if pps.deblocking_filter_control_present_flag {
        disable_deblock = r.ue()?;
        if disable_deblock != 1 {
            alpha = r.se()?;
            beta = r.se()?;
        }
    }
    Ok((
        SliceHeader {
            first_mb_in_slice: first_mb,
            slice_type_raw,
            slice_type,
            pps_id,
            frame_num,
            field_pic_flag,
            bottom_field_flag,
            idr_pic_id,
            pic_order_cnt_lsb: poc_lsb,
            delta_pic_order_cnt_bottom: delta_bottom,
            delta_pic_order_cnt: [0, delta_bottom],
            redundant_pic_cnt: redundant,
            direct_spatial_mv_pred_flag: direct_spatial,
            num_ref_idx_active_override_flag: num_override,
            num_ref_idx_l0_active_minus1: num_l0_minus1,
            num_ref_idx_l1_active_minus1: num_l1_minus1,
            ref_list_modification_flag_l0: mod0_flag,
            ref_list_modification_flag_l1: mod1_flag,
            ref_list_mod_l0: mod_l0,
            ref_list_mod_l1: mod_l1,
            luma_log2_weight_denom: luma_denom,
            chroma_log2_weight_denom: chroma_denom,
            pred_weight_l0: wl0,
            pred_weight_l1: wl1,
            has_pred_weight_l0: has_wl0,
            has_pred_weight_l1: has_wl1,
            no_output_of_prior_pics_flag: no_output,
            long_term_reference_flag: lt_ref,
            adaptive_ref_pic_marking_mode_flag: adaptive,
            mmco,
            cabac_init_idc,
            slice_qp_delta,
            disable_deblocking_filter_idc: disable_deblock,
            slice_alpha_c0_offset_div2: alpha,
            slice_beta_offset_div2: beta,
            data_bit_pos: r.bit_pos(),
        },
        sps,
        pps,
    ))
}

/// One decoded picture buffer entry.
#[derive(Debug, Clone)]
pub struct DpbEntry {
    pub picture: Arc<Picture>,
    pub frame_num: u32,
    pub pic_num: i32,
    pub poc: i32,
    pub used_for_reference: bool,
    pub is_long_term: bool,
    pub long_term_frame_idx: u32,
    pub is_idr: bool,
}

/// Per-slice deblocking parameters (7.4.3). `alpha_off` and `beta_off`
/// already hold FilterOffsetA/FilterOffsetB (slice_*_offset_div2 << 1).
#[derive(Debug, Clone, Copy)]
pub struct SliceDeblock {
    pub disable_deblocking_filter_idc: u32,
    pub alpha_off: i32,
    pub beta_off: i32,
}

/// The picture currently being assembled from slices.
pub struct CurrentPicture {
    pub picture: Picture,
    pub sps: Sps,
    pub pps: Pps,
    pub frame_num: u32,
    pub pic_num: i32,
    pub poc: i32,
    pub is_idr: bool,
    pub nal_ref_idc: u8,
    pub mb_infos: Vec<MbInfo>,
    pub width_mbs: usize,
    pub height_mbs: usize,
    /// Slice index per MB (incremented at each slice start).
    pub next_slice_id: u32,
    /// Deblocking parameters per slice_id.
    pub slice_deblock: Vec<SliceDeblock>,
    /// Reference lists computed from the first slice header.
    pub ref_lists: [Vec<Arc<Picture>>; 2],
    pub ref_pocs: [Vec<i32>; 2],
    /// Whether each reference-list entry is a long-term reference (8.4.3).
    pub ref_long_term: [Vec<bool>; 2],
    pub first_slice: SliceHeader,
    pub rbsp: Vec<u8>,
    pub tu_counter: u32,
    /// IDR epoch this picture belongs to (incremented at each IDR).
    /// POC resets at IDR, so display order is (epoch, poc), never a
    /// global POC sort across an IDR boundary.
    pub epoch: u32,
}

pub struct Decoder {
    pub params: ParamSets,
    dpb: Vec<DpbEntry>,
    /// Pictures waiting for output, with the epoch and reorder bound they
    /// were decoded under.
    output_buffer: Vec<(u32, Arc<Picture>, usize)>,
    epoch_counter: u32,
    current: Option<CurrentPicture>,
    // POC / frame_num wrap state (previous reference picture).
    prev_ref_frame_num: u32,
    prev_ref_frame_num_offset: i32,
    prev_ref_poc_lsb: u32,
    prev_ref_poc_msb: i32,
    prev_ref_poc: i32,
    has_prev_ref: bool,
    max_long_term_frame_idx_plus1: u32,
    tu_counter: u32,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    pub fn new() -> Decoder {
        Decoder {
            params: ParamSets::default(),
            dpb: Vec::new(),
            output_buffer: Vec::new(),
            epoch_counter: 0,
            current: None,
            prev_ref_frame_num: 0,
            prev_ref_frame_num_offset: 0,
            prev_ref_poc_lsb: 0,
            prev_ref_poc_msb: 0,
            prev_ref_poc: 0,
            has_prev_ref: false,
            max_long_term_frame_idx_plus1: 0,
            tu_counter: 1,
        }
    }

    pub fn next_tu(&mut self) -> u32 {
        let id = self.tu_counter;
        self.tu_counter = self.tu_counter.wrapping_add(1).max(1);
        id
    }

    /// Feed one NAL unit (without start code). Returns a picture emitted
    /// for display, if any (pictures are normally emitted on flush or at
    /// the next IDR, when their display position is certain).
    pub fn decode_nal(&mut self, nal: &[u8]) -> Result<Option<Picture>> {
        let header = NalHeader::parse(nal)?;
        match header.nal_unit_type {
            nal::NAL_SPS => {
                let sps = Sps::parse_nal(nal)?;
                self.params.sps.insert(sps.sps_id, sps);
                Ok(None)
            }
            nal::NAL_PPS => {
                let pps = Pps::parse_nal(nal)?;
                // Chroma formats other than 4:2:0 / monochrome are handled
                // by the SPS check at slice time; PPS itself is generic.
                self.params.pps.insert(pps.pps_id, pps);
                Ok(None)
            }
            nal::NAL_AUD | nal::NAL_SEI | nal::NAL_SPS_EXT => Ok(None),
            nal::NAL_SLICE | nal::NAL_SLICE_IDR => self.decode_slice(nal, header),
            other => Err(Error::Unsupported(match other {
                10 => "end_of_sequence NAL",
                11 => "end_of_stream NAL",
                12 => "filler_data NAL",
                14 => "prefix NAL unit (SVC)",
                15 => "subset SPS NAL",
                20..=29 => "partition/runtime reserved NAL",
                _ => "unknown NAL unit type",
            })),
        }
    }

    fn decode_slice(&mut self, nal: &[u8], header: NalHeader) -> Result<Option<Picture>> {
        let (sh, sps, pps) = parse_slice_header(nal, header, &self.params)?;
        if sps.chroma_format_idc != 1 && sps.chroma_format_idc != 0 {
            return Err(Error::Unsupported(match sps.chroma_format_idc {
                2 => "chroma_format_idc=2 (4:2:2)",
                3 => "chroma_format_idc=3 (4:4:4)",
                _ => "unknown chroma_format_idc",
            }));
        }
        if sps.bit_depth_luma != 8 || sps.bit_depth_chroma != 8 {
            return Err(Error::Unsupported("bit depth != 8"));
        }
        if sps.qpprime_y_zero_transform_bypass_flag {
            return Err(Error::Unsupported("qpprime_y_zero_transform_bypass (lossless transform bypass)"));
        }
        let is_idr = header.nal_unit_type == nal::NAL_SLICE_IDR;
        let is_new_picture = sh.first_mb_in_slice == 0
            && match &self.current {
                None => true,
                Some(cur) => {
                    cur.frame_num != sh.frame_num
                        || cur.is_idr != is_idr
                        || (is_idr && cur.first_slice.idr_pic_id != sh.idr_pic_id)
                        || cur.poc != self.compute_poc(&sps, &sh, header)
                }
            };
        let mut emitted = None;
        if is_new_picture {
            if is_idr {
                // Finish the previous picture, then start a new epoch; the
                // oldest epoch can now be drained in display order.
                let _ = self.finish_current_picture()?;
                // IDR clears the DPB before its own reference marking.
                self.dpb.clear();
                self.prev_ref_frame_num = 0;
                self.prev_ref_frame_num_offset = 0;
                self.prev_ref_poc_lsb = 0;
                self.prev_ref_poc_msb = 0;
                self.prev_ref_poc = 0;
                self.has_prev_ref = false;
                self.max_long_term_frame_idx_plus1 = 0;
            } else {
                emitted = self.finish_current_picture_and_emit()?;
            }
            self.start_picture(sh.clone(), sps, pps, is_idr, header.nal_ref_idc)?;
            if emitted.is_none() {
                emitted = self.pop_output_picture();
            }
        } else if self.current.is_none() {
            self.start_picture(sh.clone(), sps, pps, is_idr, header.nal_ref_idc)?;
        }
        // Re-parse against the current picture SPS/PPS is unnecessary:
        // parse_slice_header already resolved them.
        let cur_slice_id = {
            let cur = self.current.as_mut().expect("current picture");
            let id = cur.next_slice_id;
            cur.next_slice_id += 1;
            cur.slice_deblock.push(SliceDeblock {
                disable_deblocking_filter_idc: sh.disable_deblocking_filter_idc,
                alpha_off: sh.slice_alpha_c0_offset_div2 << 1,
                beta_off: sh.slice_beta_offset_div2 << 1,
            });
            id
        };
        let rbsp = ebsp_to_rbsp(&nal[1..]);
        crate::mb::decode_slice_data(self, &sh, cur_slice_id, &rbsp)?;
        Ok(emitted)
    }

    fn compute_poc(&self, sps: &Sps, sh: &SliceHeader, header: NalHeader) -> i32 {
        match sps.pic_order_cnt_type {
            0 => {
                let max_lsb = sps.max_poc_lsb() as i32;
                let (prev_lsb, prev_msb) = if header.nal_unit_type == nal::NAL_SLICE_IDR || !self.has_prev_ref {
                    (0, 0)
                } else {
                    (self.prev_ref_poc_lsb, self.prev_ref_poc_msb)
                };
                let lsb = sh.pic_order_cnt_lsb as i32;
                let mut msb = prev_msb;
                if (lsb as i32) < (prev_lsb as i32) && (prev_lsb as i32 - lsb) >= max_lsb / 2 {
                    msb = prev_msb + max_lsb;
                } else if (lsb as i32) > (prev_lsb as i32) && (lsb - prev_lsb as i32) > max_lsb / 2 {
                    msb = prev_msb - max_lsb;
                }
                msb + lsb
            }
            2 => {
                if header.nal_unit_type == nal::NAL_SLICE_IDR {
                    0
                } else {
                    let temp = self.frame_num_offset_for(sh.frame_num, sps.max_frame_num() as i32) + sh.frame_num as i32;
                    if header.nal_ref_idc != 0 {
                        2 * temp
                    } else {
                        2 * (temp - 1) + sps.offset_for_non_ref_pic
                    }
                }
            }
            _ => 0,
        }
    }

    fn frame_num_offset_for(&self, frame_num: u32, max_frame_num: i32) -> i32 {
        // Offset to add to frame_num to unwrap it relative to the previous
        // reference picture (H.264 8.2.5.3-style), using the current
        // picture's own SPS MaxFrameNum (never an arbitrary stored SPS).
        if self.has_prev_ref && frame_num < self.prev_ref_frame_num {
            self.prev_ref_frame_num_offset + max_frame_num
        } else {
            self.prev_ref_frame_num_offset
        }
    }

    fn start_picture(
        &mut self,
        sh: SliceHeader,
        sps: Sps,
        pps: Pps,
        is_idr: bool,
        nal_ref_idc: u8,
    ) -> Result<()> {
        let header = NalHeader { nal_ref_idc, nal_unit_type: if is_idr { 5 } else { 1 } };
        let poc = self.compute_poc(&sps, &sh, header);
        // picNum / frameNumOffset for this picture.
        let max_frame_num = sps.max_frame_num() as i32;
        let mut frame_num_offset = self.prev_ref_frame_num_offset;
        if !is_idr && self.has_prev_ref && sh.frame_num < self.prev_ref_frame_num {
            frame_num_offset = self.prev_ref_frame_num_offset + max_frame_num;
        }
        if is_idr {
            frame_num_offset = 0;
        }
        let pic_num = frame_num_offset + sh.frame_num as i32;
        let (vw, vh) = sps.visible_size();
        let mut picture = Picture::new(sps.width(), sps.height(), vw, vh, sps.bit_depth_luma, sps.chroma_format_idc);
        picture.poc = poc;
        picture.crop_left = sps.crop_left();
        picture.crop_top = sps.crop_top();
        let width_mbs = sps.width_mbs();
        let height_mbs = sps.frame_height_mbs();
        // Initial reference lists (before modification).
        let (ref_lists, ref_pocs, ref_long_term) =
            build_ref_lists(&self.dpb, &sh, poc, pic_num, sps.max_frame_num() as i32);
        // Initial mb_infos and current picture setup.
        let mb_infos = vec![MbInfo::default(); width_mbs * height_mbs];
        if is_idr {
            self.epoch_counter += 1;
        }
        let epoch = self.epoch_counter;
        self.current = Some(CurrentPicture {
            picture,
            sps,
            pps,
            frame_num: sh.frame_num,
            pic_num,
            poc,
            is_idr,
            nal_ref_idc,
            mb_infos,
            width_mbs,
            height_mbs,
            next_slice_id: 0,
            slice_deblock: Vec::new(),
            ref_lists,
            ref_pocs,
            ref_long_term,
            first_slice: sh,
            rbsp: Vec::new(),
            tu_counter: 1,
            epoch,
        });
        Ok(())
    }

    fn finish_current_picture(&mut self) -> Result<Option<Picture>> {
        self.finish_current_picture_inner()?;
        Ok(None)
    }

    /// Finish the current picture and return the next picture that is now
    /// certain to be first in display order, if any.
    fn finish_current_picture_and_emit(&mut self) -> Result<Option<Picture>> {
        self.finish_current_picture_inner()?;
        Ok(self.pop_output_picture())
    }

    fn finish_current_picture_inner(&mut self) -> Result<()> {
        let mut cur = match self.current.take() {
            Some(c) => c,
            None => return Ok(()),
        };
        // Deblocking + reference marking.
        crate::deblock::deblock_picture(&mut cur);
        // Move per-picture metadata into the picture instead of cloning the
        // whole `MbInfo` array (tens of KB per frame).
        let mb_infos = std::mem::take(&mut cur.mb_infos);
        let ref_pocs = std::mem::replace(&mut cur.ref_pocs, [Vec::new(), Vec::new()]);
        let mut picture = std::mem::replace(
            &mut cur.picture,
            Picture::new(0, 0, 0, 0, 8, 1),
        );
        picture.mb_infos = Arc::new(mb_infos);
        picture.ref_poc_l0 = ref_pocs[0].clone();
        picture.ref_poc_l1 = ref_pocs[1].clone();
        cur.ref_pocs = ref_pocs;
        // Update POC/frame_num wrap state for reference pictures.
        let is_ref = cur.nal_ref_idc != 0;
        if is_ref {
            if cur.sps.pic_order_cnt_type == 0 {
                self.prev_ref_poc_lsb = cur.first_slice.pic_order_cnt_lsb;
                self.prev_ref_poc_msb = cur.poc - cur.first_slice.pic_order_cnt_lsb as i32;
            }
            self.prev_ref_poc = cur.poc;
            if cur.is_idr {
                self.prev_ref_frame_num_offset = 0;
            } else if cur.frame_num < self.prev_ref_frame_num && self.has_prev_ref {
                self.prev_ref_frame_num_offset += cur.sps.max_frame_num() as i32;
            }
            self.prev_ref_frame_num = cur.frame_num;
            self.has_prev_ref = true;
        }
        // Push to DPB / output buffer.  The VUI's max_num_reorder_frames is
        // the exact hold-back bound; without it, one more than the reference
        // count is a safe bound for conforming streams (every delayed picture
        // has to be kept until its reference frame arrives).
        let reorder = cur
            .sps
            .max_num_reorder_frames
            .map(|n| n as usize)
            .unwrap_or(cur.sps.max_num_ref_frames as usize + 1)
            .min(16);
        let rc = Arc::new(picture);
        self.output_buffer.push((cur.epoch, rc.clone(), reorder));
        if is_ref {
            self.apply_ref_marking(&cur)?;
            // (Releasing the Rc above was only to keep borrows simple; the
            // entry stores its own clone.)
            let entry = DpbEntry {
                picture: rc,
                frame_num: cur.frame_num,
                pic_num: cur.pic_num,
                poc: cur.poc,
                used_for_reference: true,
                is_long_term: false,
                long_term_frame_idx: 0,
                is_idr: cur.is_idr,
            };
            self.dpb.push(entry);
            if cur.is_idr {
                if cur.first_slice.long_term_reference_flag {
                    let idx = self.dpb.len() - 1;
                    self.dpb[idx].is_long_term = true;
                    self.dpb[idx].long_term_frame_idx = 0;
                    self.max_long_term_frame_idx_plus1 = 1;
                }
            }
            self.apply_mmco(&cur);
            // Sliding-window marking applies only when the picture
            // carries no adaptive reference-picture marking (8.4.3.2).
            if !cur.first_slice.adaptive_ref_pic_marking_mode_flag {
                self.sliding_window(&cur.sps);
            }
        }
        Ok(())
    }

    /// The next picture that is certain to be first in display order, if any.
    ///
    /// The oldest epoch is drained in POC order before anything from a newer
    /// epoch.  Inside the oldest epoch, at most `reorder` decoded pictures are
    /// held back: once a picture would exceed that bound, the one with the
    /// smallest POC can no longer be preceded by a future picture.  A closed
    /// epoch (one with a newer epoch after it) is drained completely.
    fn pop_output_picture(&mut self) -> Option<Picture> {
        let oldest_epoch = self.output_buffer.iter().map(|(e, _, _)| *e).min()?;
        let newest_epoch = self.output_buffer.iter().map(|(e, _, _)| *e).max()?;
        let closed = oldest_epoch < newest_epoch;
        let mut count = 0usize;
        let mut limit = 0usize;
        let mut best: Option<(usize, i32)> = None;
        for (index, (epoch, picture, reorder)) in self.output_buffer.iter().enumerate() {
            if *epoch != oldest_epoch {
                continue;
            }
            count += 1;
            limit = limit.max(*reorder);
            if best.map_or(true, |(_, best_poc)| picture.poc < best_poc) {
                best = Some((index, picture.poc));
            }
        }
        if !closed && count <= limit {
            return None;
        }
        let (index, _) = best?;
        let (_, picture, _) = self.output_buffer.remove(index);
        Some((*picture).clone())
    }

    fn apply_ref_marking(&mut self, cur: &CurrentPicture) -> Result<()> {
        if cur.is_idr {
            // no_output_of_prior_pics_flag only affects output timing in
            // the reference decoder model; our output is POC-sorted at
            // flush, so the pictures already emitted remain correct.
            return Ok(());
        }
        Ok(())
    }

    fn apply_mmco(&mut self, cur: &CurrentPicture) {
        if cur.is_idr || !cur.first_slice.adaptive_ref_pic_marking_mode_flag {
            return;
        }
        // The new picture has not been pushed yet when this runs in
        // finish_current_picture (it is pushed by the caller after this
        // returns? No: caller pushes before calling apply_mmco â€” see
        // finish_current_picture; the entry exists). Operations 1/2 mark
        // older pictures unused; 3 converts a short-term picture;
        // 4 bounds long-term indices; 5 marks everything unused;
        // 6 marks the current picture long-term (handled by caller flag
        // in the general path below via first_slice.mmco scan).
        let cur_pic_num = cur.pic_num;
        for op in &cur.first_slice.mmco {
            match op.op {
                1 => {
                    let target = cur_pic_num - (op.diff_of_pic_nums_minus1 as i32 + 1);
                    for e in self.dpb.iter_mut() {
                        if !e.is_long_term && e.pic_num == target {
                            e.used_for_reference = false;
                        }
                    }
                }
                2 => {
                    for e in self.dpb.iter_mut() {
                        if e.is_long_term && e.long_term_frame_idx == op.long_term_pic_num {
                            e.used_for_reference = false;
                            e.is_long_term = false;
                        }
                    }
                }
                3 => {
                    let target = cur_pic_num - (op.diff_of_pic_nums_minus1 as i32 + 1);
                    // Demote any existing long-term entry with the target idx.
                    for e in self.dpb.iter_mut() {
                        if e.is_long_term && e.long_term_frame_idx == op.long_term_frame_idx {
                            e.used_for_reference = false;
                            e.is_long_term = false;
                        }
                    }
                    let mut converted = false;
                    for e in self.dpb.iter_mut() {
                        if !e.is_long_term && e.pic_num == target {
                            e.is_long_term = true;
                            e.long_term_frame_idx = op.long_term_frame_idx;
                            converted = true;
                        }
                    }
                    let _ = converted;
                }
                4 => {
                    self.max_long_term_frame_idx_plus1 = op.max_long_term_frame_idx_plus1;
                    for e in self.dpb.iter_mut() {
                        if e.is_long_term && e.long_term_frame_idx >= op.max_long_term_frame_idx_plus1 {
                            e.used_for_reference = false;
                            e.is_long_term = false;
                        }
                    }
                }
                5 => {
                    for e in self.dpb.iter_mut() {
                        e.used_for_reference = false;
                    }
                }
                6 => {
                    for e in self.dpb.iter_mut() {
                        if e.is_long_term && e.long_term_frame_idx == op.long_term_frame_idx && e.poc != cur.poc {
                            e.used_for_reference = false;
                            e.is_long_term = false;
                        }
                    }
                    if let Some(last) = self.dpb.last_mut() {
                        last.is_long_term = true;
                        last.long_term_frame_idx = op.long_term_frame_idx;
                    }
                }
                _ => {}
            }
        }
    }

    fn sliding_window(&mut self, sps: &Sps) {
        let max_refs = sps.max_num_ref_frames as usize;
        loop {
            let st_count = self
                .dpb
                .iter()
                .filter(|e| e.used_for_reference && !e.is_long_term)
                .count();
            if st_count <= max_refs || max_refs == 0 && st_count == 0 {
                break;
            }
            if max_refs == 0 {
                break;
            }
            // Mark the short-term reference with the smallest picNum unused.
            let oldest_pic_num = self
                .dpb
                .iter()
                .filter(|e| e.used_for_reference && !e.is_long_term)
                .map(|e| e.pic_num)
                .min();
            match oldest_pic_num {
                Some(p) => {
                    for e in self.dpb.iter_mut() {
                        if e.used_for_reference && !e.is_long_term && e.pic_num == p {
                            e.used_for_reference = false;
                        }
                    }
                }
                None => break,
            }
        }
        // Drop entries that are neither references nor awaiting output.
        let output_pocs: Vec<i32> = self.output_buffer.iter().map(|(_, p, _)| p.poc).collect();
        self.dpb.retain(|e| e.used_for_reference || output_pocs.contains(&e.poc));
    }

    /// Every picture still buffered for reordering, in display (POC) order.
    pub fn flush(&mut self) -> Vec<Picture> {
        let mut out = Vec::new();
        if let Ok(Some(pic)) = self.finish_current_picture() {
            let _ = pic;
        }
        let mut pics: Vec<(u32, Arc<Picture>, usize)> = std::mem::take(&mut self.output_buffer);
        // Display order is decode order across IDR epochs and POC order
        // inside each epoch; a global POC sort would scramble pictures
        // across an IDR boundary (POC resets at IDR).
        pics.sort_by_key(|(epoch, p, _)| (*epoch, p.poc));
        for (_, p, _) in pics.iter() {
            out.push((**p).clone());
        }
        self.output_buffer.clear();
        out
    }

    pub fn current_mut(&mut self) -> Option<&mut CurrentPicture> {
        self.current.as_mut()
    }
    pub fn current(&self) -> Option<&CurrentPicture> {
        self.current.as_ref()
    }
    pub fn params(&self) -> &ParamSets {
        &self.params
    }
}

/// Initial reference picture lists (H.264 8.4.3), before modification.
pub fn build_ref_lists(
    dpb: &[DpbEntry],
    sh: &SliceHeader,
    cur_poc: i32,
    _cur_pic_num: i32,
    max_frame_num: i32,
) -> ([Vec<Arc<Picture>>; 2], [Vec<i32>; 2], [Vec<bool>; 2]) {
    let is_b = sh.slice_type == 1;
    let make = |list: u32| -> Vec<DpbEntry> {
        let mut st_before: Vec<&DpbEntry> = Vec::new();
        let mut st_after: Vec<&DpbEntry> = Vec::new();
        let mut lt: Vec<&DpbEntry> = Vec::new();
        for e in dpb.iter().filter(|e| e.used_for_reference) {
            if e.is_long_term {
                lt.push(e);
            } else {
                st_before.push(e);
            }
        }
        let _ = &mut st_after;
        let _ = list;
        // Short-term first, in the list's preferred POC direction.
        if is_b && list == 0 {
            st_before.sort_by_key(|e| -e.poc);
            // POC > cur pictures belong after POC < cur in list 0? The
            // initial list for B slices places POC<=cur first (descending),
            // then POC>cur (ascending). Sorting by poc descending puts
            // future first, which is wrong; partition instead:
            let mut before: Vec<&DpbEntry> = st_before.iter().copied().filter(|e| e.poc <= cur_poc).collect();
            let mut after: Vec<&DpbEntry> = st_before.iter().copied().filter(|e| e.poc > cur_poc).collect();
            before.sort_by_key(|e| -e.poc);
            after.sort_by_key(|e| e.poc);
            before.extend(after);
            lt.sort_by_key(|e| e.long_term_frame_idx);
            before.into_iter().cloned().chain(lt.into_iter().cloned()).collect()
        } else if is_b && list == 1 {
            let mut before: Vec<&DpbEntry> = st_before.iter().copied().filter(|e| e.poc >= cur_poc).collect();
            let mut after: Vec<&DpbEntry> = st_before.iter().copied().filter(|e| e.poc < cur_poc).collect();
            before.sort_by_key(|e| e.poc);
            after.sort_by_key(|e| -e.poc);
            before.extend(after);
            lt.sort_by_key(|e| e.long_term_frame_idx);
            before.into_iter().cloned().chain(lt.into_iter().cloned()).collect()
        } else {
            let mut v: Vec<&DpbEntry> = st_before.clone();
            v.sort_by_key(|e| -e.pic_num);
            lt.sort_by_key(|e| e.long_term_frame_idx);
            v.into_iter().cloned().chain(lt.into_iter().cloned()).collect()
        }
    };
    let entries0 = make(0);
    let entries1 = if is_b { make(1) } else { Vec::new() };
    let num0 = (sh.num_ref_idx_l0_active_minus1 as usize + 1).min(32);
    let num1 = (sh.num_ref_idx_l1_active_minus1 as usize + 1).min(32);

    // 8.2.4.2/8.2.4.3: initial list truncated/padded with "no reference
    // picture" placeholders to the active size, then modified with the
    // shift/insert/compact procedure for short-term (8.2.4.3.1) and
    // long-term (8.2.4.3.2) entries. A missing entry can be re-inserted
    // (duplicated) at a later index by the modification commands, so the
    // active list may contain the same picture multiple times.
    let max_pic = if max_frame_num > 0 { max_frame_num as i64 } else { 1i64 << 16 };
    let cur_frame_num = sh.frame_num as i64;
    let wrap_pic_num = |e: &DpbEntry| -> i64 {
        if e.frame_num as i64 > cur_frame_num {
            e.frame_num as i64 - max_pic
        } else {
            e.frame_num as i64
        }
    };
    let apply_mod = |initial: &[DpbEntry],
                     mods: &[RefListMod],
                     n: usize|
     -> Vec<DpbEntry> {
        let mut list: Vec<Option<DpbEntry>> = Vec::with_capacity(n + 1);
        for i in 0..n {
            list.push(initial.get(i).cloned());
        }
        list.push(None); // scratch slot at index n
        let mut pic_num_pred: i64 = cur_frame_num.rem_euclid(max_pic);
        let mut ref_idx: usize = 0;
        for m in mods {
            match m.idc {
                3 => break,
                0 | 1 => {
                    let diff = m.abs_diff_pic_num_minus1 as i64 + 1;
                    let no_wrap = if m.idc == 0 {
                        let v = pic_num_pred - diff;
                        if v < 0 { v + max_pic } else { v }
                    } else {
                        let v = pic_num_pred + diff;
                        if v >= max_pic { v - max_pic } else { v }
                    };
                    pic_num_pred = no_wrap;
                    let pic_num_lx = if no_wrap > cur_frame_num {
                        no_wrap - max_pic
                    } else {
                        no_wrap
                    };
                    let target = dpb
                        .iter()
                        .find(|e| {
                            e.used_for_reference
                                && !e.is_long_term
                                && wrap_pic_num(e) == pic_num_lx
                        })
                        .cloned();
                    let target = match target {
                        Some(t) => t,
                        None => continue,
                    };
                    if ref_idx > n {
                        break;
                    }
                    for c in ((ref_idx + 1)..=n).rev() {
                        list[c] = list[c - 1].clone();
                    }
                    list[ref_idx] = Some(target);
                    ref_idx += 1;
                    // Compact: remove earlier copies of the same picture.
                    let mut n_idx = ref_idx;
                    for c in ref_idx..=n {
                        let dup = match &list[c] {
                            Some(e) if !e.is_long_term => wrap_pic_num(e) == pic_num_lx,
                            _ => false,
                        };
                        if !dup {
                            if n_idx <= n {
                                list[n_idx] = list[c].clone();
                                n_idx += 1;
                            }
                        }
                    }
                }
                2 => {
                    let lt_idx = m.long_term_pic_num;
                    let target = dpb
                        .iter()
                        .find(|e| {
                            e.used_for_reference
                                && e.is_long_term
                                && e.long_term_frame_idx == lt_idx
                        })
                        .cloned();
                    let target = match target {
                        Some(t) => t,
                        None => continue,
                    };
                    if ref_idx > n {
                        break;
                    }
                    for c in ((ref_idx + 1)..=n).rev() {
                        list[c] = list[c - 1].clone();
                    }
                    list[ref_idx] = Some(target);
                    ref_idx += 1;
                    let mut n_idx = ref_idx;
                    for c in ref_idx..=n {
                        let dup = match &list[c] {
                            Some(e) if e.is_long_term => e.long_term_frame_idx == lt_idx,
                            _ => false,
                        };
                        if !dup {
                            if n_idx <= n {
                                list[n_idx] = list[c].clone();
                                n_idx += 1;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        list.truncate(n);
        let mut out = Vec::new();
        for x in list {
            match x {
                Some(e) => out.push(e),
                None => break, // trailing "no reference picture" entries
            }
        }
        out
    };
    let l0 = apply_mod(&entries0, &sh.ref_list_mod_l0, num0);
    let l1 = if is_b {
        apply_mod(&entries1, &sh.ref_list_mod_l1, num1)
    } else {
        Vec::new()
    };
    let pocs0: Vec<i32> = l0.iter().map(|e| e.poc).collect();
    let pocs1: Vec<i32> = l1.iter().map(|e| e.poc).collect();
    let lt0: Vec<bool> = l0.iter().map(|e| e.is_long_term).collect();
    let lt1: Vec<bool> = l1.iter().map(|e| e.is_long_term).collect();
    (
        [
            l0.iter().map(|e| e.picture.clone()).collect(),
            l1.iter().map(|e| e.picture.clone()).collect(),
        ],
        [pocs0, pocs1],
        [lt0, lt1],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ref_list_modification_moves_entries_to_mod_index() {
        use std::sync::Arc as StdArc;
        let mk_pic = |poc: i32| {
            let mut pic = Picture::new(16, 16, 16, 16, 8, 1);
            pic.poc = poc;
            StdArc::new(pic)
        };
        let entry = |pic_num: i32, poc: i32| DpbEntry {
            picture: mk_pic(poc),
            frame_num: pic_num as u32,
            pic_num,
            poc,
            used_for_reference: true,
            is_long_term: false,
            long_term_frame_idx: 0,
            is_idr: pic_num == 0,
        };
        // DPB: pic0 (IDR, poc 0) and pic1 (poc 10). CurrPicNum = 2.
        let dpb = vec![entry(0, 0), entry(1, 10)];
        let mk_header = |ops: &[(u32, u32)]| -> SliceHeader {
            let mut sh = SliceHeader::default();
            sh.slice_type = 0; // P
            sh.frame_num = 2; // CurrPicNum = 2 (frame)
            sh.num_ref_idx_l0_active_minus1 = 3; // active = 4 (only 2 refs exist)
            sh.ref_list_mod_l0 = ops
                .iter()
                .map(|&(idc, d)| RefListMod {
                    idc,
                    abs_diff_pic_num_minus1: d,
                    long_term_pic_num: 0,
                })
                .collect();
            sh
        };
        // No mods: initial descending-picNum order [pic1, pic0].
        let sh = mk_header(&[]);
        let (_, pocs, _) = build_ref_lists(&dpb, &sh, 20, 2, 16);
        assert_eq!(pocs[0], vec![10, 0]);
        // Ops (subtract 0), (subtract 15): picNumPred 2->1 (insert
        // pic1 at idx0, unchanged), then 1-16 wraps modulo 16 to 1
        // (insert pic1 again at idx1): [pic1, pic1, pic0]. The spec
        // shift/insert procedure keeps earlier copies and removes only
        // later duplicate entries of the same short-term picture.
        let sh = mk_header(&[(0, 0), (0, 15)]);
        let (_, pocs, _) = build_ref_lists(&dpb, &sh, 20, 2, 16);
        assert_eq!(pocs[0], vec![10, 10, 0]);
        // Full libx264 fade sequence (subtract 0,15,15,0) inserts pic1
        // three times before pic0: [pic1, pic1, pic1, pic0].
        let sh = mk_header(&[(0, 0), (0, 15), (0, 15), (0, 0)]);
        let (_, pocs, _) = build_ref_lists(&dpb, &sh, 20, 2, 16);
        assert_eq!(pocs[0], vec![10, 10, 10, 0]);
    }

    #[test]
    fn poc_lsb_wrap_math() {
        // Directly exercise compute_poc via a decoder with crafted state.
        let mut dec = Decoder::new();
        dec.has_prev_ref = true;
        dec.prev_ref_poc_lsb = 14;
        dec.prev_ref_poc_msb = 0;
        let sps = Sps {
            profile_idc: 66,
            level_idc: 30,
            sps_id: 0,
            chroma_format_idc: 1,
            separate_colour_plane_flag: false,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            qpprime_y_zero_transform_bypass_flag: false,
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            num_ref_frames_in_pic_order_cnt_cycle: 0,
            offset_for_ref_frame: vec![],
            max_num_ref_frames: 4,
            gaps_in_frame_num_value_allowed_flag: false,
            pic_width_in_mbs_minus1: 3,
            pic_height_in_map_units_minus1: 3,
            frame_mbs_only_flag: true,
            mb_adaptive_frame_field_flag: false,
            direct_8x8_inference_flag: true,
            frame_cropping_flag: false,
            frame_crop_left_offset: 0,
            frame_crop_right_offset: 0,
            frame_crop_top_offset: 0,
            frame_crop_bottom_offset: 0,
            vui_parameters_present_flag: false,
            max_num_reorder_frames: None,
            seq_scaling_matrix_present_flag: false,
        };
        let mut sh = SliceHeader::default();
        sh.pic_order_cnt_lsb = 15;
        let hdr = NalHeader { nal_ref_idc: 2, nal_unit_type: 1 };
        // lsb 15, prev 14, max 16: no wrap -> poc 15
        assert_eq!(dec.compute_poc(&sps, &sh, hdr), 15);
        sh.pic_order_cnt_lsb = 1;
        // prev 14, diff 13 >= 8 -> msb wraps to 16 -> poc 17
        assert_eq!(dec.compute_poc(&sps, &sh, hdr), 17);
    }
}
