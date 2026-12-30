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
    /// `max_num_reorder_frames` from the VUI bitstream restriction, when the
    /// stream declares one.  Bounds how many decoded pictures a player may
    /// have to hold before outputting in display order.
    pub max_num_reorder_frames: Option<u32>,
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
        (self.pic_width_in_mbs_minus1 as usize).saturating_add(1).saturating_mul(16)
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
        if max_num_ref_frames > 32 {
            return Err(Error::InvalidParameterSet("max_num_ref_frames too large"));
        }
        let gaps = r.flag()?;
        let pic_width_in_mbs_minus1 = r.ue()?;
        let pic_height_in_map_units_minus1 = r.ue()?;
        // Dimension caps (checked arithmetic, before any allocation):
        // per-dimension limits accept every conforming stream (levels
        // cap frame size far below these), the total-MB cap bounds the
        // picture allocation for crafted inputs.
        if pic_width_in_mbs_minus1 > 8191 {
            return Err(Error::InvalidParameterSet("pic_width_in_mbs_minus1 too large"));
        }
        if pic_height_in_map_units_minus1 > 8191 {
            return Err(Error::InvalidParameterSet("pic_height_in_map_units_minus1 too large"));
        }
        let total_mbs = (pic_width_in_mbs_minus1 as u64 + 1)
            .checked_mul(pic_height_in_map_units_minus1 as u64 + 1)
            .unwrap_or(u64::MAX);
        if total_mbs > (1u64 << 20) {
            return Err(Error::InvalidParameterSet("picture size too large"));
        }
        let frame_mbs_only_flag = r.flag()?;
        let mb_adaptive = false;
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
        // Some streams omit the trailing VUI (or the SPS ends right after the
        // cropping flag); a truncated tail simply leaves the VUI unknown.
        let vui = r.flag().unwrap_or(false);
        let max_num_reorder_frames = if vui {
            parse_vui_max_num_reorder_frames(&mut r).ok().flatten()
        } else {
            None
        };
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
            max_num_reorder_frames,
            seq_scaling_matrix_present_flag: seq_scaling_present,
        })
    }
}

/// Skip one `hrd_parameters()` syntax structure (7.3.2.1.1 / E.1.2).
fn skip_hrd_parameters(r: &mut BitReader) -> Result<()> {
    let cpb_cnt_minus1 = r.ue()?;
    if cpb_cnt_minus1 > 31 {
        return Err(Error::InvalidParameterSet("cpb_cnt_minus1 too large"));
    }
    r.skip(4)?; // bit_rate_scale
    r.skip(4)?; // cpb_size_scale
    for _ in 0..=cpb_cnt_minus1 {
        let _ = r.ue()?; // bit_rate_value_minus1
        let _ = r.ue()?; // cpb_size_value_minus1
        r.skip(1)?; // cbr_flag
    }
    r.skip(5)?; // initial_cpb_removal_delay_length_minus1
    r.skip(5)?; // cpb_removal_delay_length_minus1
    r.skip(5)?; // dpb_output_delay_length_minus1
    r.skip(5)?; // time_offset_length
    Ok(())
}

/// Parse `vui_parameters()` far enough to read the bitstream restriction's
/// `max_num_reorder_frames`.  Returns `None` when the VUI has no restriction.
fn parse_vui_max_num_reorder_frames(r: &mut BitReader) -> Result<Option<u32>> {
    if r.flag()? {
        let aspect_ratio_idc = r.u(8)?;
        if aspect_ratio_idc == 255 {
            r.skip(16)?; // sar_width
            r.skip(16)?; // sar_height
        }
    }
    if r.flag()? {
        r.skip(1)?; // overscan_appropriate_flag
    }
    if r.flag()? {
        r.skip(3)?; // video_format
        r.skip(1)?; // video_full_range_flag
        if r.flag()? {
            r.skip(8)?; // colour_primaries
            r.skip(8)?; // transfer_characteristics
            r.skip(8)?; // matrix_coefficients
        }
    }
    if r.flag()? {
        let _ = r.ue()?; // chroma_sample_loc_type_top_field
        let _ = r.ue()?; // chroma_sample_loc_type_bottom_field
    }
    if r.flag()? {
        r.skip(32)?; // num_units_in_tick
        r.skip(32)?; // time_scale
        r.skip(1)?; // fixed_frame_rate_flag
    }
    let nal_hrd = r.flag()?;
    if nal_hrd {
        skip_hrd_parameters(r)?;
    }
    let vcl_hrd = r.flag()?;
    if vcl_hrd {
        skip_hrd_parameters(r)?;
    }
    if nal_hrd || vcl_hrd {
        r.skip(1)?; // low_delay_hrd_flag
    }
    r.skip(1)?; // pic_struct_present_flag
    if !r.flag()? {
        return Ok(None);
    }
    r.skip(1)?; // motion_vectors_over_pic_boundaries_flag
    let _ = r.ue()?; // max_bytes_per_pic_denom
    let _ = r.ue()?; // max_bits_per_mb_denom
    let _ = r.ue()?; // log2_max_mv_length_horizontal
    let _ = r.ue()?; // log2_max_mv_length_vertical
    let max_num_reorder_frames = r.ue()?;
    let _ = r.ue()?; // max_dec_frame_buffering
    Ok(Some(max_num_reorder_frames))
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
        let (mut t8, mut scaling_present, mut second) = (false, false, chroma_qp_off);
        if r.more_rbsp_data() {
            t8 = r.flag()?;
            scaling_present = r.flag()?;
            if scaling_present {
                return Err(Error::Unsupported("PPS pic_scaling_list_present (custom scaling lists)"));
            }
            // 7.3.2.2: second_chroma_qp_index_offset follows the scaling
            // list flags whenever more_rbsp_data() is true, independent
            // of pic_scaling_matrix_present_flag. When absent it is
            // inferred equal to chroma_qp_index_offset.
            second = r.se()?;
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

    pub fn chroma_qp_index_offset_for(&self, comp: usize) -> i32 {
        // comp 2 (Cr) uses second_chroma_qp_index_offset (inferred equal
        // to chroma_qp_index_offset when not present in the PPS).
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
    pub sps: HashMap<u32, Sps>,
    pub pps: HashMap<u32, Pps>,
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
            BitWriter { bytes: Vec::new(), nbits: 0 }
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
        w.flag(true); // frame_mbs_only
        w.flag(true); // direct_8x8_inference
        w.flag(false); // cropping
        w.flag(false); // vui
        let mut nal = vec![0x67];
        nal.extend_from_slice(&w.finish());
        nal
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
        // Per-dimension cap alone (8192x8192 MBs passes each dimension
        // but exceeds the total-MB cap).
        let nal = crafted_sps(66, 0, 8191, 8191, 0);
        assert!(matches!(
            Sps::parse_nal(&nal),
            Err(Error::InvalidParameterSet(_))
        ));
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
