//! Sequence and picture parameter sets (H.264 7.3.2.1 / 7.3.2.2).
//!
//! Only the fields the decoder needs are kept. The VUI block is not
//! retained (timing/HRD do not affect reconstruction), custom scaling
//! lists are rejected by name rather than parsed, and interlaced
//! (field / MBAFF) sequences are rejected by name.

use std::collections::HashMap;

use crate::bitreader::{ebsp_to_rbsp, BitReader};
use crate::error::{Error, Result};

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
    /// SPS extension data present (chromatype-specific blocks we do not use).
    pub seq_scaling_matrix_present_flag: bool,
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
        (self.pic_width_in_mbs_minus1 as usize + 1) * 16
    }
    /// Coded height in luma samples (whole macroblocks).
    pub fn height(&self) -> usize {
        let map = self.pic_height_in_map_units_minus1 as usize + 1;
        if self.frame_mbs_only_flag {
            map * 16
        } else {
            map * 16 * 2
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
            self.height_map_units() * 2
        }
    }
    /// Visible (cropped) size.
    pub fn visible_size(&self) -> (usize, usize) {
        let (sub_w, sub_h) = crate::picture::Picture::subsampling(self.chroma_format_idc);
        let unit_x = if self.chroma_format_idc == 0 { 1 } else { sub_w };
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
        let unit_x = if self.chroma_format_idc == 0 { 1 } else { sub_w };
        self.frame_crop_left_offset as usize * unit_x
    }
    pub fn crop_top(&self) -> usize {
        let (_, sub_h) = crate::picture::Picture::subsampling(self.chroma_format_idc);
        let unit_y_factor = if self.frame_mbs_only_flag { 1 } else { 2 };
        let unit_y = if self.chroma_format_idc == 0 { unit_y_factor } else { sub_h * unit_y_factor };
        self.frame_crop_top_offset as usize * unit_y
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
        let sps_id = r.ue()?;
        let mut chroma_format_idc: u32 = 1;
        let mut separate_colour_plane_flag = false;
        let mut bit_depth_luma = 8u32;
        let mut bit_depth_chroma = 8u32;
        let mut qpprime = false;
        let mut seq_scaling_present = false;
        let is_high = matches!(profile_idc, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135);
        if is_high {
            chroma_format_idc = r.ue()?;
            if chroma_format_idc == 3 {
                separate_colour_plane_flag = r.flag()?;
            }
            bit_depth_luma = r.ue()? + 8;
            bit_depth_chroma = r.ue()? + 8;
            qpprime = r.flag()?;
            seq_scaling_present = r.flag()?;
            if seq_scaling_present {
                return Err(Error::Unsupported("SPS seq_scaling_matrix_present (custom scaling lists)"));
            }
        }
        let log2_max_frame_num_minus4 = r.ue()?;
        if log2_max_frame_num_minus4 > 12 {
            return Err(Error::InvalidParameterSet("log2_max_frame_num_minus4 too large"));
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
            }
            1 => {
                delta_pic_order_always_zero_flag = r.flag()?;
                offset_for_non_ref_pic = r.se()?;
                offset_for_top_to_bottom_field = r.se()?;
                num_ref_frames_in_pic_order_cnt_cycle = r.ue()?;
                for _ in 0..num_ref_frames_in_pic_order_cnt_cycle.min(255) {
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
        let mut mb_adaptive = false;
        if !frame_mbs_only_flag {
            let _ = r.flag()?;
            return Err(Error::Unsupported("interlaced sequence (frame_mbs_only_flag=0)"));
        }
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
        Ok(Sps {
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
        })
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
    pub pic_scaling_list_present_flag: bool,
    pub second_chroma_qp_index_offset: i32,
}

impl Pps {
    pub fn parse_nal(nal: &[u8]) -> Result<Pps> {
        if nal.len() < 2 {
            return Err(Error::InvalidParameterSet("PPS too short"));
        }
        let rbsp = ebsp_to_rbsp(&nal[1..]);
        let mut r = BitReader::new(&rbsp);
        let pps_id = r.ue()?;
        let sps_id = r.ue()?;
        let entropy = r.flag()?;
        let bottom = r.flag()?;
        let num_slice_groups_minus1 = r.ue()?;
        if num_slice_groups_minus1 > 0 {
            return Err(Error::Unsupported("FMO slice groups (num_slice_groups_minus1 > 0)"));
        }
        let l0 = r.ue()?;
        let l1 = r.ue()?;
        let weighted_pred = r.flag()?;
        let weighted_bipred_idc = r.u(2)?;
        let pic_init_qp = r.se()?;
        let pic_init_qs = r.se()?;
        let chroma_qp_off = r.se()?;
        let deblock_present = r.flag()?;
        let constrained = r.flag()?;
        let redundant = r.flag()?;
        let (mut t8, mut scaling_present, mut second) = (false, false, 0i32);
        if r.more_rbsp_data() {
            t8 = r.flag()?;
            scaling_present = r.flag()?;
            if scaling_present {
                return Err(Error::Unsupported("PPS pic_scaling_list_present (custom scaling lists)"));
            }
            // second_chroma_qp_index_offset is present when there is more
            // RBSP data with scaling lists in the syntax table; encoders
            // that signal transform_8x8_mode_flag write it after the
            // scaling flag. Only consume it when bits remain beyond the
            // trailing stop bit.
            if r.more_rbsp_data() {
                second = r.se()?;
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
            pic_scaling_list_present_flag: scaling_present,
            second_chroma_qp_index_offset: second,
        })
    }

    pub fn chroma_qp_index_offset_for(&self, _comp: usize) -> i32 {
        self.chroma_qp_index_offset
    }
}

/// Parameter set store keyed by id.
#[derive(Debug, Clone, Default)]
pub struct ParamSets {
    pub sps: HashMap<u32, Sps>,
    pub pps: HashMap<u32, Pps>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sps_too_short_is_an_error() {
        assert!(Sps::parse_nal(&[0x67, 0x01]).is_err());
    }
}
