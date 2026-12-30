//! Sequence and picture parameter sets (H.264 7.3.2.1 / 7.3.2.2).
//!
//! Only the fields the decoder needs are kept. The VUI block is not
//! retained (timing/HRD do not affect reconstruction). Scaling lists
//! (7.3.2.1.1.1) are parsed with the fall-back rules of Table 7-2.
//! Field pictures and MBAFF frames are rejected per slice by name.

use std::collections::HashMap;
use std::sync::Arc;

use crate::bitreader::{ebsp_to_rbsp, BitReader};
use crate::error::{Error, Result};

/// Largest frame of any level (Table A-1, MaxFS of levels 6 to 6.2).
const MAX_FRAME_MBS: u64 = 139_264;
/// Largest frame width and height in macroblocks: Sqrt( MaxFS * 8 )
/// (A.3.1 f and g).
const MAX_FRAME_DIM_MBS: u64 = 1055;
/// Largest decoded picture buffer of any level (Table A-1, MaxDpbMbs).
const MAX_DPB_MBS: u64 = 696_320;

#[derive(Debug, Clone)]
pub struct Sps {
    pub profile_idc: u8,
    pub level_idc: u8,
    pub sps_id: u32,
    pub chroma_format_idc: u32,
    pub separate_colour_plane_flag: bool,
    pub bit_depth_luma: u32,
    pub bit_depth_chroma: u32,
    pub qpprime_y_zero_transform_bypass_flag: bool,
    pub log2_max_frame_num_minus4: u32,
    pub pic_order_cnt_type: u32,
    pub log2_max_pic_order_cnt_lsb_minus4: u32,
    pub delta_pic_order_always_zero_flag: bool,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub num_ref_frames_in_pic_order_cnt_cycle: u32,
    pub offset_for_ref_frame: Vec<i32>,
    pub max_num_ref_frames: u32,
    pub gaps_in_frame_num_value_allowed_flag: bool,
    pub pic_width_in_mbs_minus1: u32,
    pub pic_height_in_map_units_minus1: u32,
    pub frame_mbs_only_flag: bool,
    pub mb_adaptive_frame_field_flag: bool,
    pub direct_8x8_inference_flag: bool,
    pub frame_cropping_flag: bool,
    pub frame_crop_left_offset: u32,
    pub frame_crop_right_offset: u32,
    pub frame_crop_top_offset: u32,
    pub frame_crop_bottom_offset: u32,
    pub vui_parameters_present_flag: bool,
    pub seq_scaling_matrix_present_flag: bool,
    /// VUI bitstream_restriction values, when signalled.
    pub max_num_reorder_frames: Option<u32>,
    pub max_dec_frame_buffering: Option<u32>,
    /// Primaries, transfer characteristics and matrix coefficients (E.2.1),
    /// 2 if there are none, and whether samples use their full range.
    pub color: ([u8; 3], bool),
    /// Sequence-level scaling lists in scan order (Flat_16 when absent).
    pub scaling4: [[u8; 16]; 6],
    pub scaling8: [[u8; 64]; 6],
}

impl Sps {
    pub fn max_frame_num(&self) -> u32 {
        1u32 << (self.log2_max_frame_num_minus4 + 4)
    }
    pub fn max_poc_lsb(&self) -> u32 {
        1u32 << (self.log2_max_pic_order_cnt_lsb_minus4 + 4)
    }
    /// Coded width in luma samples (whole macroblocks).
    pub fn width(&self) -> usize {
        (self.pic_width_in_mbs_minus1 as usize)
            .saturating_add(1)
            .saturating_mul(16)
    }
    /// Coded height in luma samples (whole macroblocks).
    pub fn height(&self) -> usize {
        let map = (self.pic_height_in_map_units_minus1 as usize).saturating_add(1);
        if self.frame_mbs_only_flag {
            map.saturating_mul(16)
        } else {
            map.saturating_mul(32)
        }
    }
    pub fn width_mbs(&self) -> usize {
        self.pic_width_in_mbs_minus1 as usize + 1
    }
    pub fn height_map_units(&self) -> usize {
        self.pic_height_in_map_units_minus1 as usize + 1
    }
    pub fn frame_height_mbs(&self) -> usize {
        if self.frame_mbs_only_flag {
            self.height_map_units()
        } else {
            self.height_map_units().saturating_mul(2)
        }
    }
    /// Visible (cropped) size.
    pub fn visible_size(&self) -> (usize, usize) {
        let (sub_w, sub_h) = crate::picture::Picture::subsampling(self.chroma_format_idc);
        let unit_x = if self.chroma_format_idc == 0 {
            1
        } else {
            sub_w
        };
        let unit_y_factor = if self.frame_mbs_only_flag { 1 } else { 2 };
        let unit_y = if self.chroma_format_idc == 0 {
            unit_y_factor
        } else {
            sub_h * unit_y_factor
        };
        let w = self.width() as i64
            - (self.frame_crop_left_offset + self.frame_crop_right_offset) as i64 * unit_x as i64;
        let h = self.height() as i64
            - (self.frame_crop_top_offset + self.frame_crop_bottom_offset) as i64 * unit_y as i64;
        (w.max(0) as usize, h.max(0) as usize)
    }
    pub fn crop_left(&self) -> usize {
        let (sub_w, _) = crate::picture::Picture::subsampling(self.chroma_format_idc);
        let unit_x = if self.chroma_format_idc == 0 {
            1
        } else {
            sub_w
        };
        self.frame_crop_left_offset as usize * unit_x
    }
    pub fn crop_top(&self) -> usize {
        let (_, sub_h) = crate::picture::Picture::subsampling(self.chroma_format_idc);
        let unit_y_factor = if self.frame_mbs_only_flag { 1 } else { 2 };
        let unit_y = if self.chroma_format_idc == 0 {
            unit_y_factor
        } else {
            sub_h * unit_y_factor
        };
        self.frame_crop_top_offset as usize * unit_y
    }

    /// The crop window must leave at least one sample in each direction
    /// (7.4.2.1.1: CropUnitX * (left + right) < PicWidthInSamplesL, and
    /// the same for rows). Computed in 64 bits: the offsets are ue(v).
    fn check_cropping(&self) -> Result<()> {
        let (sub_w, sub_h) = crate::picture::Picture::subsampling(self.chroma_format_idc);
        let (unit_x, unit_y) = if self.chroma_format_idc == 0 {
            (1u64, 1u64)
        } else {
            (sub_w as u64, sub_h as u64)
        };
        let unit_y = unit_y * if self.frame_mbs_only_flag { 1 } else { 2 };
        let horizontal =
            (self.frame_crop_left_offset as u64 + self.frame_crop_right_offset as u64) * unit_x;
        let vertical =
            (self.frame_crop_top_offset as u64 + self.frame_crop_bottom_offset as u64) * unit_y;
        if horizontal >= self.width() as u64 || vertical >= self.height() as u64 {
            return Err(Error::InvalidParameterSet(
                "frame cropping removes the whole picture",
            ));
        }
        Ok(())
    }

    pub fn parse_nal(nal: &[u8]) -> Result<Sps> {
        if nal.len() < 4 {
            return Err(Error::InvalidParameterSet("SPS too short"));
        }
        let rbsp = ebsp_to_rbsp(&nal[1..]);
        let mut r = BitReader::new(&rbsp);
        let profile_idc = r.u(8)? as u8;
        let _constraint = r.u(8)?;
        let level_idc = r.u(8)? as u8;
        let sps_id = parse_sps_id(&mut r)?;
        let mut chroma_format_idc: u32 = 1;
        let mut separate_colour_plane_flag = false;
        let mut bit_depth_luma = 8u32;
        let mut bit_depth_chroma = 8u32;
        let mut qpprime = false;
        let mut seq_scaling_present = false;
        let mut scaling4 = [[16u8; 16]; 6];
        let mut scaling8 = [[16u8; 64]; 6];
        let is_high = matches!(
            profile_idc,
            100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
        );
        if is_high {
            chroma_format_idc = r.ue()?;
            if chroma_format_idc > 3 {
                return Err(Error::InvalidParameterSet("chroma_format_idc too large"));
            }
            if chroma_format_idc == 3 {
                separate_colour_plane_flag = r.flag()?;
            }
            let bd_luma_minus8 = r.ue()?;
            let bd_chroma_minus8 = r.ue()?;
            if bd_luma_minus8 > 6 || bd_chroma_minus8 > 6 {
                return Err(Error::InvalidParameterSet("bit_depth_minus8 too large"));
            }
            bit_depth_luma = bd_luma_minus8 + 8;
            bit_depth_chroma = bd_chroma_minus8 + 8;
            qpprime = r.flag()?;
            seq_scaling_present = r.flag()?;
            if seq_scaling_present {
                let count = if chroma_format_idc != 3 { 8 } else { 12 };
                (scaling4, scaling8) = ScalingLists::parse(&mut r, count)?.resolve(None);
            }
        }
        let log2_max_frame_num_minus4 = r.ue()?;
        if log2_max_frame_num_minus4 > 12 {
            return Err(Error::InvalidParameterSet(
                "log2_max_frame_num_minus4 too large",
            ));
        }
        let pic_order_cnt_type = r.ue()?;
        let mut log2_max_pic_order_cnt_lsb_minus4 = 0u32;
        let mut delta_pic_order_always_zero_flag = false;
        let mut offset_for_non_ref_pic = 0i32;
        let mut offset_for_top_to_bottom_field = 0i32;
        let mut num_ref_frames_in_pic_order_cnt_cycle = 0u32;
        let mut offset_for_ref_frame: Vec<i32> = Vec::new();
        match pic_order_cnt_type {
            0 => {
                log2_max_pic_order_cnt_lsb_minus4 = r.ue()?;
                if log2_max_pic_order_cnt_lsb_minus4 > 12 {
                    return Err(Error::InvalidParameterSet(
                        "log2_max_pic_order_cnt_lsb_minus4 too large",
                    ));
                }
            }
            1 => {
                delta_pic_order_always_zero_flag = r.flag()?;
                offset_for_non_ref_pic = r.se()?;
                offset_for_top_to_bottom_field = r.se()?;
                num_ref_frames_in_pic_order_cnt_cycle = r.ue()?;
                if num_ref_frames_in_pic_order_cnt_cycle > 255 {
                    // 7.4.2.1.1
                    return Err(Error::InvalidParameterSet(
                        "num_ref_frames_in_pic_order_cnt_cycle > 255",
                    ));
                }
                for _ in 0..num_ref_frames_in_pic_order_cnt_cycle {
                    offset_for_ref_frame.push(r.se()?);
                }
            }
            2 => {}
            other => {
                return Err(Error::InvalidParameterSet(match other {
                    _ => "pic_order_cnt_type > 2",
                }));
            }
        }
        let max_num_ref_frames = r.ue()?;
        let gaps = r.flag()?;
        let pic_width_in_mbs_minus1 = r.ue()?;
        let pic_height_in_map_units_minus1 = r.ue()?;
        let frame_mbs_only_flag = r.flag()?;
        // Bound the frame size before anything is allocated: no level
        // admits more than MaxFS macroblocks or sides longer than
        // Sqrt( MaxFS * 8 ) (A.3.1 e to g). The largest level is used, not
        // level_idc: streams labelled with too low a level are common and
        // decode, and a crafted stream can signal any level it likes.
        // FrameHeightInMbs is twice the map-unit height for field-capable
        // sequences (7-18).
        let width_mbs = pic_width_in_mbs_minus1 as u64 + 1;
        let height_mbs =
            (pic_height_in_map_units_minus1 as u64 + 1) * if frame_mbs_only_flag { 1 } else { 2 };
        if width_mbs > MAX_FRAME_DIM_MBS
            || height_mbs > MAX_FRAME_DIM_MBS
            || width_mbs * height_mbs > MAX_FRAME_MBS
        {
            return Err(Error::InvalidParameterSet(
                "picture size exceeds every level (Table A-1)",
            ));
        }
        // 7.4.2.1.1: 0 to MaxDpbFrames, again of the largest level.
        if max_num_ref_frames > dpb_frames(MAX_DPB_MBS, width_mbs * height_mbs) as u32 {
            return Err(Error::InvalidParameterSet(
                "max_num_ref_frames exceeds MaxDpbFrames",
            ));
        }
        // Field-capable sequences are accepted here; field pictures and
        // MBAFF frames are rejected per slice, so frame pictures of such
        // sequences (e.g. x264 fake-interlaced) still decode.
        let mb_adaptive = if !frame_mbs_only_flag {
            r.flag()?
        } else {
            false
        };
        let direct_8x8 = r.flag()?;
        let frame_cropping_flag = r.flag()?;
        let (mut cl, mut cr, mut ct, mut cb) = (0u32, 0u32, 0u32, 0u32);
        if frame_cropping_flag {
            cl = r.ue()?;
            cr = r.ue()?;
            ct = r.ue()?;
            cb = r.ue()?;
        }
        let vui = r.flag().unwrap_or(false);
        // A malformed VUI never affects reconstruction: keep what parsed.
        let mut color = ([2; 3], false);
        let (max_num_reorder_frames, max_dec_frame_buffering) = if vui {
            parse_vui(&mut r, &mut color).unwrap_or((None, None))
        } else {
            (None, None)
        };
        let sps = Sps {
            profile_idc,
            level_idc,
            sps_id,
            chroma_format_idc,
            separate_colour_plane_flag,
            bit_depth_luma,
            bit_depth_chroma,
            qpprime_y_zero_transform_bypass_flag: qpprime,
            log2_max_frame_num_minus4,
            pic_order_cnt_type,
            log2_max_pic_order_cnt_lsb_minus4,
            delta_pic_order_always_zero_flag,
            offset_for_non_ref_pic,
            offset_for_top_to_bottom_field,
            num_ref_frames_in_pic_order_cnt_cycle,
            offset_for_ref_frame,
            max_num_ref_frames,
            gaps_in_frame_num_value_allowed_flag: gaps,
            pic_width_in_mbs_minus1,
            pic_height_in_map_units_minus1,
            frame_mbs_only_flag,
            mb_adaptive_frame_field_flag: mb_adaptive,
            direct_8x8_inference_flag: direct_8x8,
            frame_cropping_flag,
            frame_crop_left_offset: cl,
            frame_crop_right_offset: cr,
            frame_crop_top_offset: ct,
            frame_crop_bottom_offset: cb,
            vui_parameters_present_flag: vui,
            seq_scaling_matrix_present_flag: seq_scaling_present,
            max_num_reorder_frames,
            max_dec_frame_buffering,
            color,
            scaling4,
            scaling8,
        };
        sps.check_cropping()?;
        Ok(sps)
    }

    /// Pictures that may precede another in decoding order but follow
    /// it in output order: VUI max_num_reorder_frames when present,
    /// otherwise the level's MaxDpbFrames (Table A-1), or 0 when POC
    /// type 2 fixes output order to decoding order.
    pub fn reorder_depth(&self) -> usize {
        if self.pic_order_cnt_type == 2 {
            return 0;
        }
        if let Some(n) = self.max_num_reorder_frames {
            // E.2.1: at most max_dec_frame_buffering, so MaxDpbFrames.
            return (n as usize).min(self.max_dpb_frames());
        }
        let max_dpb_mbs: u64 = match self.level_idc {
            9 | 10 => 396,
            11 => 900,
            12 | 13 | 20 => 2376,
            21 => 4752,
            22 | 30 => 8100,
            31 => 18000,
            32 => 20480,
            40 | 41 => 32768,
            42 => 34816,
            50 => 110400,
            51 | 52 => 184320,
            _ => MAX_DPB_MBS,
        };
        dpb_frames(max_dpb_mbs, self.frame_mbs())
    }

    fn frame_mbs(&self) -> u64 {
        self.width_mbs() as u64 * self.frame_height_mbs() as u64
    }

    /// Frames of this size that the decoded picture buffer of the largest
    /// level holds: the bound for everything kept per picture.
    pub fn max_dpb_frames(&self) -> usize {
        dpb_frames(MAX_DPB_MBS, self.frame_mbs())
    }
}

/// MaxDpbFrames (A.3.1 h), at least one frame.
fn dpb_frames(max_dpb_mbs: u64, frame_mbs: u64) -> usize {
    (max_dpb_mbs / frame_mbs.max(1)).clamp(1, 16) as usize
}

/// seq_parameter_set_id, 0 to 31 (7.4.2.1.1 and 7.4.2.2).
fn parse_sps_id(r: &mut BitReader) -> Result<u32> {
    match r.ue()? {
        id @ 0..=31 => Ok(id),
        _ => Err(Error::InvalidParameterSet("seq_parameter_set_id > 31")),
    }
}

fn parse_hrd(r: &mut BitReader) -> Result<()> {
    let cpb_cnt = r.ue()? + 1;
    if cpb_cnt > 32 {
        return Err(Error::InvalidParameterSet("cpb_cnt_minus1 too large"));
    }
    r.u(8)?;
    for _ in 0..cpb_cnt {
        r.ue()?;
        r.ue()?;
        r.u(1)?;
    }
    r.u(20)?;
    Ok(())
}

/// vui_parameters() (E.1.1): only the colours, which are kept even if the rest
/// is malformed, and bitstream_restriction are retained.
fn parse_vui(
    r: &mut BitReader,
    color: &mut ([u8; 3], bool),
) -> Result<(Option<u32>, Option<u32>)> {
    if r.flag()? {
        let idc = r.u(8)?;
        if idc == 255 {
            r.u(32)?;
        }
    }
    if r.flag()? {
        r.u(1)?;
    }
    if r.flag()? {
        r.u(3)?;
        color.1 = r.flag()?;
        if r.flag()? {
            for value in &mut color.0 {
                *value = r.u(8)? as u8;
            }
        }
    }
    if r.flag()? {
        r.ue()?;
        r.ue()?;
    }
    if r.flag()? {
        r.u(32)?;
        r.u(32)?;
        r.u(1)?;
    }
    let nal_hrd = r.flag()?;
    if nal_hrd {
        parse_hrd(r)?;
    }
    let vcl_hrd = r.flag()?;
    if vcl_hrd {
        parse_hrd(r)?;
    }
    if nal_hrd || vcl_hrd {
        r.u(1)?;
    }
    r.u(1)?;
    if r.flag()? {
        r.u(1)?;
        r.ue()?;
        r.ue()?;
        r.ue()?;
        r.ue()?;
        let reorder = r.ue()?;
        let buffering = r.ue()?;
        return Ok((Some(reorder), Some(buffering)));
    }
    Ok((None, None))
}

/// scaling_list() (7.3.2.1.1.1). Returns false when the list signals
/// useDefaultScalingMatrixFlag.
fn parse_scaling_list(r: &mut BitReader, list: &mut [u8]) -> Result<bool> {
    let mut last: i32 = 8;
    let mut next: i32 = 8;
    for j in 0..list.len() {
        if next != 0 {
            let delta = r.se()?;
            if !(-128..=127).contains(&delta) {
                return Err(Error::InvalidParameterSet("delta_scale out of range"));
            }
            next = (last + delta + 256) % 256;
            if j == 0 && next == 0 {
                return Ok(false);
            }
        }
        list[j] = if next == 0 { last as u8 } else { next as u8 };
        last = list[j] as i32;
    }
    Ok(true)
}

/// The scaling lists of one parameter set as transmitted, in scan order:
/// Sl_4x4_Intra_Y, Cb, Cr, Inter_Y, Cb, Cr and Sl_8x8_Intra_Y, Inter_Y,
/// Intra_Cb, Inter_Cb, Intra_Cr, Inter_Cr. `None` is a list that was not
/// present and takes a fall-back.
#[derive(Debug, Clone, Default)]
pub struct ScalingLists {
    lists4: [Option<[u8; 16]>; 6],
    lists8: [Option<[u8; 64]>; 6],
}

impl ScalingLists {
    /// Parse the presence flags and lists of the first `count` slots.
    fn parse(r: &mut BitReader, count: usize) -> Result<ScalingLists> {
        let mut out = ScalingLists::default();
        for i in 0..count {
            if !r.flag()? {
                continue;
            }
            if i < 6 {
                let mut l = [0u8; 16];
                let signalled = parse_scaling_list(r, &mut l)?;
                out.lists4[i] = Some(if signalled { l } else { default4(i) });
            } else {
                let mut l = [0u8; 64];
                let signalled = parse_scaling_list(r, &mut l)?;
                out.lists8[i - 6] = Some(if signalled { l } else { default8(i - 6) });
            }
        }
        Ok(out)
    }

    /// Fill the absent lists by fall-back rule set A of Table 7-2 (`seq`
    /// is None: the default lists), or B (the sequence-level lists).
    fn resolve(&self, seq: Option<&Sps>) -> ([[u8; 16]; 6], [[u8; 64]; 6]) {
        let mut out4 = [[0u8; 16]; 6];
        let mut out8 = [[0u8; 64]; 6];
        for i in 0..6 {
            out4[i] = match (self.lists4[i], i, seq) {
                (Some(l), _, _) => l,
                (None, 0 | 3, Some(s)) => s.scaling4[i],
                (None, 0 | 3, None) => default4(i),
                _ => out4[i - 1],
            };
            out8[i] = match (self.lists8[i], i, seq) {
                (Some(l), _, _) => l,
                (None, 0 | 1, Some(s)) => s.scaling8[i],
                (None, 0 | 1, None) => default8(i),
                _ => out8[i - 2],
            };
        }
        (out4, out8)
    }
}

/// Default_4x4_Intra for slots 0 to 2, Default_4x4_Inter for 3 to 5.
fn default4(i: usize) -> [u8; 16] {
    if i < 3 {
        crate::transform::DEFAULT_4X4_INTRA
    } else {
        crate::transform::DEFAULT_4X4_INTER
    }
}

/// Default_8x8_Intra for even slots, Default_8x8_Inter for odd ones.
fn default8(i: usize) -> [u8; 64] {
    if i % 2 == 0 {
        crate::transform::DEFAULT_8X8_INTRA
    } else {
        crate::transform::DEFAULT_8X8_INTER
    }
}

#[derive(Debug, Clone)]
pub struct Pps {
    pub pps_id: u32,
    pub sps_id: u32,
    pub entropy_coding_mode_flag: bool,
    pub bottom_field_pic_order_in_frame_present_flag: bool,
    pub num_slice_groups_minus1: u32,
    pub num_ref_idx_l0_default_active_minus1: u32,
    pub num_ref_idx_l1_default_active_minus1: u32,
    pub weighted_pred_flag: bool,
    pub weighted_bipred_idc: u32,
    pub pic_init_qp_minus26: i32,
    pub pic_init_qs_minus26: i32,
    pub chroma_qp_index_offset: i32,
    pub deblocking_filter_control_present_flag: bool,
    pub constrained_intra_pred_flag: bool,
    pub redundant_pic_cnt_present_flag: bool,
    pub transform_8x8_mode_flag: bool,
    pub second_chroma_qp_index_offset: i32,
    /// Picture-level lists, when pic_scaling_matrix_present_flag is set.
    /// Kept as transmitted: their fall-back depends on the SPS active
    /// when the PPS is used, see [`Pps::scaling_matrices`].
    pub scaling_lists: Option<ScalingLists>,
}

impl Pps {
    /// Parse without knowing the SPS, assuming 4:2:0.
    pub fn parse_nal(nal: &[u8]) -> Result<Pps> {
        Self::parse_with(nal, None)
    }

    /// Parse, taking chroma_format_idc (which sets the number of 8x8
    /// scaling lists) from the referenced SPS if it has been received. A
    /// PPS may precede its SPS (7.4.1.2.1 only requires both before they
    /// are activated); 4:2:0 is assumed then, which is wrong only for
    /// 4:4:4, a format whose slices are rejected anyway.
    pub fn parse_with(nal: &[u8], sps_lookup: Option<&HashMap<u32, Arc<Sps>>>) -> Result<Pps> {
        if nal.len() < 2 {
            return Err(Error::InvalidParameterSet("PPS too short"));
        }
        let rbsp = ebsp_to_rbsp(&nal[1..]);
        let mut r = BitReader::new(&rbsp);
        let pps_id = r.ue()?;
        if pps_id > 255 {
            // 7.4.2.2
            return Err(Error::InvalidParameterSet("pic_parameter_set_id > 255"));
        }
        let sps_id = parse_sps_id(&mut r)?;
        let entropy = r.flag()?;
        let bottom = r.flag()?;
        let num_slice_groups_minus1 = r.ue()?;
        if num_slice_groups_minus1 > 0 {
            return Err(Error::Unsupported(
                "FMO slice groups (num_slice_groups_minus1 > 0)",
            ));
        }
        let l0 = r.ue()?;
        let l1 = r.ue()?;
        let weighted_pred = r.flag()?;
        let weighted_bipred_idc = r.u(2)?;
        let pic_init_qp = r.se()?;
        let pic_init_qs = r.se()?;
        let chroma_qp_off = r.se()?;
        if !(-26..=25).contains(&pic_init_qp) || !(-26..=25).contains(&pic_init_qs) {
            return Err(Error::InvalidParameterSet(
                "pic_init_qp/qs_minus26 out of range",
            ));
        }
        if !(-12..=12).contains(&chroma_qp_off) {
            return Err(Error::InvalidParameterSet(
                "chroma_qp_index_offset out of range",
            ));
        }
        if l0 > 31 || l1 > 31 {
            return Err(Error::InvalidParameterSet(
                "num_ref_idx_default_active_minus1 > 31",
            ));
        }
        if weighted_bipred_idc > 2 {
            return Err(Error::InvalidParameterSet("weighted_bipred_idc > 2"));
        }
        let deblock_present = r.flag()?;
        let constrained = r.flag()?;
        let redundant = r.flag()?;
        // second_chroma_qp_index_offset defaults to chroma_qp_index_offset
        // when the PPS extension is absent (7.4.2.2).
        let (mut t8, mut scaling_lists, mut second) = (false, None, chroma_qp_off);
        if r.more_rbsp_data() {
            t8 = r.flag()?;
            if r.flag()? {
                let chroma_format_idc = sps_lookup
                    .and_then(|m| m.get(&sps_id))
                    .map_or(1, |s| s.chroma_format_idc);
                let count = 6 + if chroma_format_idc != 3 { 2 } else { 6 } * t8 as usize;
                scaling_lists = Some(ScalingLists::parse(&mut r, count)?);
            }
            second = r.se()?;
            if !(-12..=12).contains(&second) {
                return Err(Error::InvalidParameterSet(
                    "second_chroma_qp_index_offset out of range",
                ));
            }
        }
        Ok(Pps {
            pps_id,
            sps_id,
            entropy_coding_mode_flag: entropy,
            bottom_field_pic_order_in_frame_present_flag: bottom,
            num_slice_groups_minus1,
            num_ref_idx_l0_default_active_minus1: l0,
            num_ref_idx_l1_default_active_minus1: l1,
            weighted_pred_flag: weighted_pred,
            weighted_bipred_idc,
            pic_init_qp_minus26: pic_init_qp,
            pic_init_qs_minus26: pic_init_qs,
            chroma_qp_index_offset: chroma_qp_off,
            deblocking_filter_control_present_flag: deblock_present,
            constrained_intra_pred_flag: constrained,
            redundant_pic_cnt_present_flag: redundant,
            transform_8x8_mode_flag: t8,
            second_chroma_qp_index_offset: second,
            scaling_lists,
        })
    }

    /// The 4x4 and 8x8 scaling lists (scan order) for a slice using this
    /// PPS with `sps` active: the picture-level lists with fall-back rule
    /// set B if the SPS has a scaling matrix and A if not (Table 7-2), or
    /// the sequence-level lists when the PPS has none.
    pub fn scaling_matrices(&self, sps: &Sps) -> ([[u8; 16]; 6], [[u8; 64]; 6]) {
        match &self.scaling_lists {
            Some(l) => l.resolve(sps.seq_scaling_matrix_present_flag.then_some(sps)),
            None => (sps.scaling4, sps.scaling8),
        }
    }

    /// Chroma QP offset for component 1 (Cb) or 2 (Cr).
    pub fn chroma_qp_index_offset_for(&self, comp: usize) -> i32 {
        if comp == 2 {
            self.second_chroma_qp_index_offset
        } else {
            self.chroma_qp_index_offset
        }
    }
}

/// Parameter set store keyed by id.
#[derive(Debug, Clone, Default)]
pub struct ParamSets {
    pub sps: HashMap<u32, Arc<Sps>>,
    pub pps: HashMap<u32, Arc<Pps>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    struct BitWriter {
        bytes: Vec<u8>,
        nbits: usize,
    }

    impl BitWriter {
        fn new() -> Self {
            BitWriter {
                bytes: Vec::new(),
                nbits: 0,
            }
        }
        fn bit(&mut self, b: u32) {
            if self.nbits % 8 == 0 {
                self.bytes.push(0);
            }
            if b != 0 {
                let idx = self.bytes.len() - 1;
                self.bytes[idx] |= 1 << (7 - (self.nbits % 8));
            }
            self.nbits += 1;
        }
        fn bits(&mut self, v: u32, n: u32) {
            for i in (0..n).rev() {
                self.bit((v >> i) & 1);
            }
        }
        fn ue(&mut self, v: u32) {
            let code = v + 1;
            let lz = 31 - code.leading_zeros();
            for _ in 0..lz {
                self.bit(0);
            }
            self.bits(code, lz + 1);
        }
        fn flag(&mut self, b: bool) {
            self.bit(if b { 1 } else { 0 });
        }
        fn finish(mut self) -> Vec<u8> {
            self.bit(1); // rbsp stop bit
            while self.nbits % 8 != 0 {
                self.bit(0);
            }
            // RBSP -> EBSP emulation prevention.
            let mut out = Vec::with_capacity(self.bytes.len() + 4);
            let mut zeros = 0usize;
            for &byte in &self.bytes {
                if zeros >= 2 && byte <= 0x03 {
                    out.push(0x03);
                    zeros = 0;
                }
                if byte == 0 {
                    zeros += 1;
                } else {
                    zeros = 0;
                }
                out.push(byte);
            }
            out
        }
    }

    /// Baseline-profile SPS NAL with the given dimension/POC fields.
    fn crafted_sps(
        profile: u8,
        log2_poc_lsb_minus4: u32,
        width_minus1: u32,
        height_minus1: u32,
        bd_luma_minus8: u32,
    ) -> Vec<u8> {
        crafted_sps_fmo(
            profile,
            log2_poc_lsb_minus4,
            width_minus1,
            height_minus1,
            bd_luma_minus8,
            true,
        )
    }

    fn crafted_sps_fmo(
        profile: u8,
        log2_poc_lsb_minus4: u32,
        width_minus1: u32,
        height_minus1: u32,
        bd_luma_minus8: u32,
        frame_mbs_only: bool,
    ) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.bits(profile as u32, 8);
        w.bits(0xe0, 8);
        w.bits(30, 8);
        w.ue(0); // sps_id
        if profile >= 100 {
            w.ue(1); // chroma_format_idc = 4:2:0
            w.ue(bd_luma_minus8);
            w.ue(0); // bit_depth_chroma_minus8
            w.flag(false); // qpprime
            w.flag(false); // seq scaling matrix present
        }
        w.ue(0); // log2_max_frame_num_minus4
        w.ue(0); // pic_order_cnt_type = 0
        w.ue(log2_poc_lsb_minus4);
        w.ue(1); // max_num_ref_frames
        w.flag(false); // gaps
        w.ue(width_minus1);
        w.ue(height_minus1);
        w.flag(frame_mbs_only);
        if !frame_mbs_only {
            w.flag(false); // mb_adaptive_frame_field
        }
        w.flag(true); // direct_8x8_inference
        w.flag(false); // cropping
        w.flag(false); // vui
        let mut nal = vec![0x67];
        nal.extend_from_slice(&w.finish());
        nal
    }

    /// Baseline SPS, 2x2 macroblocks, with the given crop offsets.
    fn cropped_sps(left: u32, right: u32, top: u32, bottom: u32) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.bits(66, 8);
        w.bits(0xe0, 8);
        w.bits(30, 8);
        w.ue(0); // sps_id
        w.ue(0); // log2_max_frame_num_minus4
        w.ue(2); // pic_order_cnt_type = 2
        w.ue(1); // max_num_ref_frames
        w.flag(false); // gaps
        w.ue(1); // 32 samples wide
        w.ue(1); // 32 samples high
        w.flag(true); // frame_mbs_only
        w.flag(true); // direct_8x8_inference
        w.flag(true); // cropping
        for v in [left, right, top, bottom] {
            w.ue(v);
        }
        w.flag(false); // vui
        let mut nal = vec![0x67];
        nal.extend_from_slice(&w.finish());
        nal
    }

    #[test]
    fn cropping_must_leave_a_picture() {
        // 4:2:0 crop units are 2 samples: 15 + 0 units leave 2 columns.
        let sps = Sps::parse_nal(&cropped_sps(15, 0, 1, 2)).unwrap();
        assert_eq!(sps.visible_size(), (2, 26));
        assert_eq!((sps.crop_left(), sps.crop_top()), (30, 2));
        // 16 units remove all 32 columns; huge offsets must not overflow.
        assert!(Sps::parse_nal(&cropped_sps(16, 0, 0, 0)).is_err());
        assert!(Sps::parse_nal(&cropped_sps(0, 0, 8, 8)).is_err());
        assert!(Sps::parse_nal(&cropped_sps(u32::MAX - 1, u32::MAX - 1, 0, 0)).is_err());
    }

    #[test]
    fn sps_too_short_is_an_error() {
        assert!(Sps::parse_nal(&[0x67, 0x01]).is_err());
    }

    #[test]
    fn crafted_huge_dimensions_are_rejected_before_allocation() {
        let nal = crafted_sps(66, 0, 99998, 99998, 0);
        match Sps::parse_nal(&nal) {
            Err(Error::InvalidParameterSet(_)) => {}
            other => panic!("expected InvalidParameterSet, got {other:?}"),
        }
        // Each side is within Sqrt( MaxFS * 8 ), the product is not.
        assert!(Sps::parse_nal(&crafted_sps(66, 0, 1054, 1054, 0)).is_err());
        // One side too long for every level, whatever the area.
        assert!(Sps::parse_nal(&crafted_sps(66, 0, 1055, 0, 0)).is_err());
        assert!(Sps::parse_nal(&crafted_sps(66, 0, 0, 1055, 0)).is_err());
    }

    #[test]
    fn largest_level_6_frame_is_accepted() {
        // 512 x 272 macroblocks (8192x4352) is exactly MaxFS, and
        // MaxDpbFrames is then 696320 / 139264 = 5.
        let sps = Sps::parse_nal(&crafted_sps(66, 0, 511, 271, 0)).unwrap();
        assert_eq!((sps.width(), sps.height()), (8192, 4352));
        assert_eq!(sps.max_dpb_frames(), 5);
        assert!(Sps::parse_nal(&crafted_sps(66, 0, 511, 272, 0)).is_err());
    }

    #[test]
    fn field_capable_sps_caps_the_frame_height() {
        // 512 x 272 map units pass as a frame but are 512 x 544
        // macroblocks when frame_mbs_only_flag = 0.
        assert!(Sps::parse_nal(&crafted_sps_fmo(66, 0, 511, 271, 0, false)).is_err());
        let sps = Sps::parse_nal(&crafted_sps_fmo(66, 0, 511, 135, 0, false)).unwrap();
        assert_eq!(sps.frame_height_mbs(), 272);
    }

    /// Baseline SPS with the given id, reference frame count and POC type
    /// 1 cycle length (all offsets 1).
    fn poc1_sps(id: u32, refs: u32, cycle: u32) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.bits(66, 8);
        w.bits(0xe0, 8);
        w.bits(30, 8);
        w.ue(id);
        w.ue(0); // log2_max_frame_num_minus4
        w.ue(1); // pic_order_cnt_type
        w.flag(true); // delta_pic_order_always_zero_flag
        w.ue(0); // offset_for_non_ref_pic
        w.ue(0); // offset_for_top_to_bottom_field
        w.ue(cycle);
        for _ in 0..cycle {
            w.ue(1); // se(v) 1
        }
        w.ue(refs);
        w.flag(false); // gaps
        w.ue(1);
        w.ue(1);
        w.flag(true); // frame_mbs_only
        w.flag(true); // direct_8x8_inference
        w.flag(false); // cropping
        w.flag(false); // vui
        let mut nal = vec![0x67];
        nal.extend_from_slice(&w.finish());
        nal
    }

    #[test]
    fn sps_field_ranges_follow_7_4_2_1_1() {
        let sps = Sps::parse_nal(&poc1_sps(31, 16, 255)).unwrap();
        assert_eq!(sps.offset_for_ref_frame.len(), 255);
        for (id, refs, cycle) in [(0, 1, 256), (0, 1, 300), (32, 1, 1), (0, 17, 1)] {
            assert!(
                matches!(
                    Sps::parse_nal(&poc1_sps(id, refs, cycle)),
                    Err(Error::InvalidParameterSet(_))
                ),
                "id {id}, {refs} reference frames, cycle {cycle}"
            );
        }
    }

    /// High-profile SPS whose matrix sends only list 0, all entries `v`
    /// (or no matrix at all).
    fn matrix_sps(v: Option<u8>) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.bits(100, 8);
        w.bits(0, 8);
        w.bits(30, 8);
        w.ue(0);
        w.ue(1); // 4:2:0
        w.ue(0);
        w.ue(0);
        w.flag(false);
        w.flag(v.is_some());
        if let Some(v) = v {
            w.flag(true);
            flat_list(&mut w, v, 16);
            for _ in 1..8 {
                w.flag(false);
            }
        }
        w.ue(0);
        w.ue(2);
        w.ue(1);
        w.flag(false);
        w.ue(1);
        w.ue(1);
        w.flag(true);
        w.flag(true);
        w.flag(false);
        w.flag(false);
        let mut nal = vec![0x67];
        nal.extend_from_slice(&w.finish());
        nal
    }

    /// scaling_list() with every entry equal to `v` (more than 8).
    fn flat_list(w: &mut BitWriter, v: u8, n: usize) {
        w.ue(2 * (v as u32 - 8) - 1); // se(v - 8)
        for _ in 1..n {
            w.ue(0);
        }
    }

    /// PPS with a scaling matrix that sends only list 3 (Inter Y).
    fn matrix_pps(id: u32, sps_id: u32) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.ue(id);
        w.ue(sps_id);
        w.flag(false);
        w.flag(false);
        w.ue(0); // one slice group
        w.ue(0);
        w.ue(0);
        w.flag(false);
        w.bits(0, 2);
        w.ue(0);
        w.ue(0);
        w.ue(0);
        w.flag(false);
        w.flag(false);
        w.flag(false);
        w.flag(false); // transform_8x8_mode_flag
        w.flag(true); // pic_scaling_matrix_present_flag
        for i in 0..6 {
            w.flag(i == 3);
            if i == 3 {
                flat_list(&mut w, 99, 16);
            }
        }
        w.ue(0); // second_chroma_qp_index_offset
        let mut nal = vec![0x68];
        nal.extend_from_slice(&w.finish());
        nal
    }

    #[test]
    fn pps_scaling_lists_fall_back_to_the_sps_active_at_use() {
        // The PPS arrives before any SPS, and the SPS is later re-sent
        // with another matrix: the fall-back (Table 7-2) must follow the
        // SPS each slice activates, not what was known at PPS time.
        let pps = Pps::parse_with(&matrix_pps(0, 0), Some(&HashMap::new())).unwrap();
        for v in [40, 70] {
            let sps = Sps::parse_nal(&matrix_sps(Some(v))).unwrap();
            let (l4, _) = pps.scaling_matrices(&sps);
            assert_eq!(l4[0], [v; 16], "rule set B: sequence-level list");
            assert_eq!(l4[2], [v; 16], "list 2 follows list 1 follows list 0");
            assert_eq!(l4[3], [99; 16], "signalled in the PPS");
            assert_eq!(l4[5], [99; 16]);
        }
        let sps = Sps::parse_nal(&matrix_sps(None)).unwrap();
        let (l4, l8) = pps.scaling_matrices(&sps);
        assert_eq!(l4[0], crate::transform::DEFAULT_4X4_INTRA, "rule set A");
        assert_eq!(l8[1], crate::transform::DEFAULT_8X8_INTER);
    }

    #[test]
    fn pps_ids_follow_7_4_2_2() {
        assert!(Pps::parse_nal(&matrix_pps(255, 31)).is_ok());
        assert!(Pps::parse_nal(&matrix_pps(256, 0)).is_err());
        assert!(Pps::parse_nal(&matrix_pps(0, 32)).is_err());
    }

    #[test]
    fn crafted_poc_lsb_shift_is_rejected_without_panic() {
        let nal = crafted_sps(66, 28, 3, 3, 0);
        assert!(matches!(
            Sps::parse_nal(&nal),
            Err(Error::InvalidParameterSet(_))
        ));
        let nal = crafted_sps(66, 13, 3, 3, 0);
        assert!(Sps::parse_nal(&nal).is_err());
    }

    #[test]
    fn crafted_huge_bit_depth_is_rejected_without_overflow() {
        let nal = crafted_sps(100, 0, 3, 3, 1_000_000);
        assert!(matches!(
            Sps::parse_nal(&nal),
            Err(Error::InvalidParameterSet(_))
        ));
    }

    #[test]
    fn valid_small_sps_still_parses() {
        let nal = crafted_sps(66, 0, 3, 3, 0);
        let sps = Sps::parse_nal(&nal).expect("small SPS parses");
        assert_eq!((sps.width(), sps.height()), (64, 64));
        assert_eq!(sps.max_poc_lsb(), 16);
    }
}
