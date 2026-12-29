//! Sequence and picture parameter sets (H.264 7.3.2.1 / 7.3.2.2).
//!
//! Only the fields the decoder needs are kept. The VUI block is not
//! retained (timing/HRD do not affect reconstruction). Scaling lists
//! (7.3.2.1.1.1) are parsed with the fall-back rules of Table 7-2.
//! Field pictures and MBAFF frames are rejected per slice by name.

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
    pub seq_scaling_matrix_present_flag: bool,
    /// VUI bitstream_restriction values, when signalled.
    pub max_num_reorder_frames: Option<u32>,
    pub max_dec_frame_buffering: Option<u32>,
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
        let sps_id = r.ue()?;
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
                parse_scaling_matrix(&mut r, count, None, &mut scaling4, &mut scaling8)?;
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
            return Err(Error::InvalidParameterSet(
                "pic_width_in_mbs_minus1 too large",
            ));
        }
        if pic_height_in_map_units_minus1 > 8191 {
            return Err(Error::InvalidParameterSet(
                "pic_height_in_map_units_minus1 too large",
            ));
        }
        let frame_mbs_only_flag = r.flag()?;
        // The cap applies to the frame height in macroblocks, which is
        // twice the map-unit height for field-capable sequences.
        let frame_height_mbs =
            (pic_height_in_map_units_minus1 as u64 + 1) * if frame_mbs_only_flag { 1 } else { 2 };
        if frame_height_mbs > 8192 {
            return Err(Error::InvalidParameterSet("frame height too large"));
        }
        let total_mbs = (pic_width_in_mbs_minus1 as u64 + 1)
            .checked_mul(frame_height_mbs)
            .unwrap_or(u64::MAX);
        if total_mbs > (1u64 << 20) {
            return Err(Error::InvalidParameterSet("picture size too large"));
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
        let (max_num_reorder_frames, max_dec_frame_buffering) = if vui {
            parse_vui(&mut r).unwrap_or((None, None))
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
            return n.min(16) as usize;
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
            _ => 696320,
        };
        let frame_mbs = (self.width_mbs() * self.frame_height_mbs()).max(1) as u64;
        (max_dpb_mbs / frame_mbs).clamp(1, 16) as usize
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

/// vui_parameters() (E.1.1): only bitstream_restriction is retained.
fn parse_vui(r: &mut BitReader) -> Result<(Option<u32>, Option<u32>)> {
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
        r.u(4)?;
        if r.flag()? {
            r.u(24)?;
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

/// Parse `count` scaling-list slots, applying fall-back rule A (no
/// sequence lists: `seq` is None) or B (inherit from `seq`) of Table 7-2
/// to the lists that are not present.
fn parse_scaling_matrix(
    r: &mut BitReader,
    count: usize,
    seq: Option<(&[[u8; 16]; 6], &[[u8; 64]; 6])>,
    out4: &mut [[u8; 16]; 6],
    out8: &mut [[u8; 64]; 6],
) -> Result<()> {
    use crate::transform::{
        DEFAULT_4X4_INTER, DEFAULT_4X4_INTRA, DEFAULT_8X8_INTER, DEFAULT_8X8_INTRA,
    };
    for i in 0..12 {
        let present = if i < count { r.flag()? } else { false };
        if i < 6 {
            let default = if i < 3 {
                DEFAULT_4X4_INTRA
            } else {
                DEFAULT_4X4_INTER
            };
            if present {
                let mut l = [0u8; 16];
                out4[i] = if parse_scaling_list(r, &mut l)? {
                    l
                } else {
                    default
                };
            } else {
                out4[i] = match (i, seq) {
                    (0 | 3, None) => default,
                    (0 | 3, Some((s4, _))) => s4[i],
                    _ => out4[i - 1],
                };
            }
        } else {
            let k = i - 6; // 0 IntraY, 1 InterY, 2 IntraCb, 3 InterCb, 4 IntraCr, 5 InterCr
            let default = if k % 2 == 0 {
                DEFAULT_8X8_INTRA
            } else {
                DEFAULT_8X8_INTER
            };
            if present {
                let mut l = [0u8; 64];
                out8[k] = if parse_scaling_list(r, &mut l)? {
                    l
                } else {
                    default
                };
            } else {
                out8[k] = match (k, seq) {
                    (0 | 1, None) => default,
                    (0 | 1, Some((_, s8))) => s8[k],
                    _ => out8[k - 2],
                };
            }
        }
    }
    Ok(())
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
    /// Picture-level scaling lists (scan order) after fall-back; only
    /// meaningful when `pic_scaling_list_present_flag` is set.
    pub scaling4: [[u8; 16]; 6],
    pub scaling8: [[u8; 64]; 6],
}

impl Pps {
    /// Parse assuming a 4:2:0 SPS that carries no scaling matrix.
    pub fn parse_nal(nal: &[u8]) -> Result<Pps> {
        Self::parse_with(nal, None)
    }

    /// Parse against the referenced SPS (needed for the scaling-list
    /// count and fall-back rule of the PPS extension).
    pub fn parse_with(nal: &[u8], sps_lookup: Option<&HashMap<u32, Sps>>) -> Result<Pps> {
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
        let (mut t8, mut scaling_present, mut second) = (false, false, chroma_qp_off);
        let sps = sps_lookup.and_then(|m| m.get(&sps_id));
        let mut scaling4 = [[16u8; 16]; 6];
        let mut scaling8 = [[16u8; 64]; 6];
        if let Some(sps) = sps {
            scaling4 = sps.scaling4;
            scaling8 = sps.scaling8;
        }
        if r.more_rbsp_data() {
            t8 = r.flag()?;
            scaling_present = r.flag()?;
            if scaling_present {
                let chroma_format_idc = sps.map(|s| s.chroma_format_idc).unwrap_or(1);
                let count = 6 + if chroma_format_idc != 3 { 2 } else { 6 } * t8 as usize;
                let seq = match sps {
                    Some(s) if s.seq_scaling_matrix_present_flag => {
                        Some((&s.scaling4, &s.scaling8))
                    }
                    _ => None,
                };
                let (s4, s8) = match seq {
                    Some((a, b)) => (*a, *b),
                    None => ([[16u8; 16]; 6], [[16u8; 64]; 6]),
                };
                parse_scaling_matrix(
                    &mut r,
                    count,
                    seq.map(|_| (&s4, &s8)),
                    &mut scaling4,
                    &mut scaling8,
                )?;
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
            pic_scaling_list_present_flag: scaling_present,
            second_chroma_qp_index_offset: second,
            scaling4,
            scaling8,
        })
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
        // Per-dimension cap alone (8192x8192 MBs passes each dimension
        // but exceeds the total-MB cap).
        let nal = crafted_sps(66, 0, 8191, 8191, 0);
        assert!(matches!(
            Sps::parse_nal(&nal),
            Err(Error::InvalidParameterSet(_))
        ));
    }

    #[test]
    fn field_capable_sps_caps_the_frame_height() {
        // 1024 x 1024 map units would pass a map-unit cap but is a
        // 1024 x 2048 MB frame when frame_mbs_only_flag = 0.
        let nal = crafted_sps_fmo(66, 0, 1023, 1023, 0, false);
        assert!(matches!(
            Sps::parse_nal(&nal),
            Err(Error::InvalidParameterSet(_))
        ));
        // At the boundary: 512 x 1024 map units = 512 x 2048 = 2^20 MBs.
        let nal = crafted_sps_fmo(66, 0, 511, 1023, 0, false);
        let sps = Sps::parse_nal(&nal).expect("2^20 macroblocks is allowed");
        assert_eq!(sps.frame_height_mbs(), 2048);
        let nal = crafted_sps_fmo(66, 0, 3, 4096, 0, false);
        assert!(
            Sps::parse_nal(&nal).is_err(),
            "8194 MB rows exceed the height cap"
        );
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
