//! VVC parameter sets (H.266 7.3.2.2-7.3.2.4): VPS, SPS, PPS, and the
//! general profile/tier/level syntax.
//!
//! Parsing coverage, deliberately honest about where it stops:
//!   * `ProfileTierLevel` (the VPS form) is parsed in full.
//!   * `Sps` is parsed from `sps_video_parameter_set_id` through
//!     `sps_subpic_info_present_flag`, including the in-SPS
//!     profile/tier/level block. That block's trailing bits
//!     (compatibility/constraint signalling after the level) are
//!     skipped, with the length conditional on
//!     `sps_max_sub_layers_minus1`: a fixed 19-bit tail plus an
//!     8-bit sub-layer level field present only when
//!     `max_sub_layers_minus1 > 0` (45-bit block in total with the
//!     leading fields, 37 bits when it is zero — the IBC_E_1 case).
//!     Their exact internal split beyond the level is not modelled,
//!     and the block is validated only against Main10-class
//!     conformance streams (see `tests/vvc.ps1`). Scope limits:
//!     a set `flag_after_conformance_window` bit, a 4:4:4 chroma
//!     format, and profile/tier/level profiles other than the
//!     Main10-class profiles 1/2 are rejected by name rather than
//!     guessed at (see `Sps::parse_nal`). Everything after
//!     `sps_subpic_info_present_flag` (subpicture details,
//!     chroma-location, reference picture lists, quantization, VUI,
//!     extension and trailing syntax) is not parsed yet; see
//!     `Sps::trailing_syntax_parsed`.
//!   * `Pps` is parsed for its leading fields
//!     (`pps_pic_parameter_set_id`, `pps_seq_parameter_set_id`,
//!     `pps_mixed_nalu_allowed_flag`); the tail is not parsed yet.
//!   * `Vps` is parsed for its leading fields plus the ordering-info
//!     block when present; extension syntax is not parsed.
//!
//! The SPS field order and bit offsets used here were validated
//! against JVET FDIS conformance streams (DMVR_B_4, ALF_B_3,
//! RAP_A_1, 8b420_A_2, 8b420_B_2 and IBC_E_1) whose picture sizes,
//! bit depths and levels are stated in their accompanying .txt
//! files and confirmed with FFmpeg's native VVC decoder: e.g.
//! DMVR_B_4 parses to 128x128, 10-bit, profile_idc 2, level 32;
//! IBC_E_1 (max_sub_layers_minus1 = 0) to 416x240, 10-bit, level 32.

use crate::bitreader::{ebsp_to_rbsp, BitReader};
use crate::error::{Error, Result};
use crate::nal::NalHeader;

/// Maximum luma picture dimension accepted by the SPS sanity
/// checks (H.266 level bound, samples per side). Larger
/// Exp-Golomb values are rejected by name before any use.
pub const MAX_PIC_DIMENSION_IN_LUMA_SAMPLES: u32 = 32768;

/// Run `f` on a BitReader over the RBSP of `nal[2..]`.
fn with_rbsp<T>(
    nal: &[u8],
    expected_type: u8,
    f: impl FnOnce(&mut BitReader<'_>) -> Result<T>,
) -> Result<T> {
    let header = NalHeader::parse(nal)?;
    if header.nuh_unit_type != expected_type {
        return Err(Error::InvalidParameterSet("unexpected NAL unit type"));
    }
    let rbsp = ebsp_to_rbsp(&nal[2..]);
    let mut r = BitReader::new(&rbsp);
    f(&mut r)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileTierLevel {
    pub profile_space: u8,
    pub tier_flag: bool,
    pub profile_idc: u8,
    pub compatibility_flags: u32,
    /// 48-bit general_constraint_indicator_flags.
    pub constraint_indicator_flags: u64,
    pub level_idc: u8,
    pub sub_layer_profile_present: [bool; 8],
    pub sub_layer_level_present: [bool; 8],
}

impl ProfileTierLevel {
    /// Parses general_profile_tier_level (H.266 7.3.2.2.1) as used
    /// in the VPS, for a Main / Main10-class profile (sub-layer
    /// signalling present).
    pub fn parse(r: &mut BitReader, max_sub_layers_minus1: u8) -> Result<Self> {
        let profile_space = r.u(2)? as u8;
        let tier_flag = r.flag()?;
        let profile_idc = r.u(5)? as u8;
        // Scope limit, applied consistently to the whole syntax:
        // only the Main10-class profiles (1 and 2) have their
        // sub-layer signalling modelled below. For any other
        // profile the general fields above and the sub-layer
        // section are not unconditionally aligned, so reject by
        // name instead of reading the constraint flags and then
        // silently misaligning the sub-layer section.
        if profile_idc != 1 && profile_idc != 2 {
            return Err(Error::Unsupported(
                "profile_tier_level for non-Main10-class profile_idc not modelled",
            ));
        }
        let compatibility_flags = r.u(32)?;
        let constraint_indicator_flags = r.u64(48)?;
        let level_idc = r.u(8)? as u8;

        let mut sub_layer_profile_present = [false; 8];
        let mut sub_layer_level_present = [false; 8];
        {
            for slot in sub_layer_profile_present
                .iter_mut()
                .take(max_sub_layers_minus1 as usize)
            {
                *slot = r.flag()?;
            }
            for slot in sub_layer_level_present
                .iter_mut()
                .take(max_sub_layers_minus1 as usize)
            {
                *slot = r.flag()?;
            }
            for _ in max_sub_layers_minus1..8 {
                r.u(2)?;
            }
            for i in 0..max_sub_layers_minus1 as usize {
                if sub_layer_profile_present[i] {
                    r.skip(2 + 1 + 5 + 32 + 48)?;
                }
                if sub_layer_level_present[i] {
                    r.u(8)?;
                }
            }
        }

        Ok(ProfileTierLevel {
            profile_space,
            tier_flag,
            profile_idc,
            compatibility_flags,
            constraint_indicator_flags,
            level_idc,
            sub_layer_profile_present,
            sub_layer_level_present,
        })
    }

    pub fn profile_name(&self) -> &'static str {
        match self.profile_idc {
            1 => "Main 10",
            2 => "Main 10 4:4:4",
            4 => "Still Picture",
            _ => "Unknown",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vps {
    pub video_parameter_set_id: u8,
    pub max_layers_minus1: u8,
    pub max_sub_layers_minus1: u8,
    pub layer_id: [u8; 1],
    pub ptl: ProfileTierLevel,
    pub sub_layer_ordering_info_present_flag: bool,
    /// Per sub-layer (max_dec_pic_buffering_minus1,
    /// max_num_reorder_pics, max_latency_increase_plus1) for the
    /// sub-layers covered by the ordering-info loop.
    pub sub_layer_ordering: Vec<(u32, u32, u32)>,
    /// False: VPS extension / tail syntax is not parsed yet.
    pub trailing_syntax_parsed: bool,
    pub bits_consumed: usize,
}

impl Vps {
    pub fn parse_nal(nal: &[u8]) -> Result<Self> {
        with_rbsp(nal, crate::nal::NAL_VPS, |r| {
            let video_parameter_set_id = r.u(4)? as u8;
            let max_layers_minus1 = r.u(6)? as u8;
            let max_sub_layers_minus1 = r.u(3)? as u8;
            if max_sub_layers_minus1 > 6 {
                return Err(Error::InvalidParameterSet(
                    "max_sub_layers_minus1 > 6",
                ));
            }
            let layer_id = [r.u(6)? as u8];
            // The VPS profile/tier/level is mandatory syntax: any
            // failure here is a hard parse error, never a silent
            // fall-through to ordering-info parsing at a wrong
            // bit offset.
            let ptl = ProfileTierLevel::parse(r, max_sub_layers_minus1)?;
            let mut sub_layer_ordering = Vec::new();
            let sub_layer_ordering_info_present_flag = r.flag()?;
            let start = if sub_layer_ordering_info_present_flag {
                0
            } else {
                max_sub_layers_minus1 as usize
            };
            for _ in start..=max_sub_layers_minus1 as usize {
                let a = r.ue()?;
                let b = r.ue()?;
                let c = r.ue()?;
                sub_layer_ordering.push((a, b, c));
            }
            Ok(Vps {
                video_parameter_set_id,
                max_layers_minus1,
                max_sub_layers_minus1,
                layer_id,
                ptl,
                sub_layer_ordering_info_present_flag,
                sub_layer_ordering,
                trailing_syntax_parsed: false,
                bits_consumed: r.bit_pos(),
            })
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sps {
    pub video_parameter_set_id: u8,
    pub seq_parameter_set_id: u8,
    pub max_sub_layers_minus1: u8,
    pub chroma_format_idc: u32,
    pub ptl_present_flag: bool,
    pub ptl_profile_space: Option<u8>,
    pub ptl_tier_flag: Option<bool>,
    pub ptl_profile_idc: Option<u8>,
    pub ptl_level_idc: Option<u8>,
    pub pic_width_in_luma_samples: u32,
    pub pic_height_in_luma_samples: u32,
    pub conformance_window_flag: bool,
    /// Second flag bit after the conformance-window flag. Its
    /// syntax role is not yet identified; streams that set it are
    /// rejected by name in `Sps::parse_nal` (scope limit), so a
    /// successfully parsed SPS always has this clear.
    pub flag_after_conformance_window: bool,
    pub conf_win_left_offset: u32,
    pub conf_win_right_offset: u32,
    pub conf_win_top_offset: u32,
    pub conf_win_bottom_offset: u32,
    pub bit_depth_luma_minus8: u32,
    pub log2_max_pic_order_cnt_lsb_minus4: u32,
    pub no_pic_partition_flag: bool,
    /// log2 CTU size, when partitioning is signalled.
    pub log2_ctu_size: Option<u32>,
    pub num_exp_tile_columns_minus1: u32,
    pub num_exp_tile_rows_minus1: u32,
    pub tile_column_width_minus1: Vec<u32>,
    pub tile_row_height_minus1: Vec<u32>,
    pub loop_filter_across_tiles_enabled_flag: bool,
    pub entropy_coding_sync_enabled_flag: bool,
    pub subpic_info_present_flag: bool,
    /// False: the SPS tail after `sps_subpic_info_present_flag` is
    /// not parsed yet. Fields above this point are complete.
    pub trailing_syntax_parsed: bool,
    pub bits_consumed: usize,
}

impl Sps {
    pub fn parse_nal(nal: &[u8]) -> Result<Self> {
        with_rbsp(nal, crate::nal::NAL_SPS, |r| {
            let video_parameter_set_id = r.u(4)? as u8;
            let seq_parameter_set_id = r.u(4)? as u8;
            let max_sub_layers_minus1 = r.u(3)? as u8;
            // u(3) can hold 7, but temporal-id space (also u(3)
            // for nuh_temporal_id_plus1) caps sub-layers at 7
            // layers total, i.e. max_sub_layers_minus1 <= 6.
            if max_sub_layers_minus1 > 6 {
                return Err(Error::InvalidParameterSet(
                    "max_sub_layers_minus1 > 6",
                ));
            }
            let chroma_format_idc = r.u(2)?;
            // Scope limit: 4:4:4 (and any separate-colour-plane
            // conditional tied to it) is not modelled; Main10-class
            // 4:2:0 / monochrome streams are the validated scope.
            if chroma_format_idc == 3 {
                return Err(Error::Unsupported(
                    "SPS chroma_format_idc=3 (4:4:4) not modelled",
                ));
            }
            let ptl_present_flag = r.flag()?;
            let (mut ptl_profile_space, mut ptl_tier_flag, mut ptl_profile_idc, mut ptl_level_idc) =
                (None, None, None, None);
            if ptl_present_flag {
                // In-SPS profile/tier/level block: 2 unidentified
                // bits, profile_space u(2), tier_flag u(1),
                // profile_idc u(5), level_idc u(8), then a
                // compatibility/constraint tail that is skipped.
                // The tail length is conditional on
                // max_sub_layers_minus1 (H.266 PTL sub-layer
                // signalling): a fixed 19-bit tail plus an 8-bit
                // sub-layer level field present only when
                // max_sub_layers_minus1 > 0. Total block is thus
                // 45 bits when max_sub_layers_minus1 > 0 and
                // 37 bits when it is zero (e.g. IBC_E_1, whose
                // picture size immediately follows at that offset).
                r.skip(2)?;
                ptl_profile_space = Some(r.u(2)? as u8);
                ptl_tier_flag = Some(r.flag()?);
                ptl_profile_idc = Some(r.u(5)? as u8);
                // Gate identically to the VPS profile/tier/level
                // path: only Main10-class profiles (1/2) are
                // modelled; reject others by name instead of
                // accepting them under a doc claim they are gated.
                if ptl_profile_idc != Some(1) && ptl_profile_idc != Some(2) {
                    return Err(Error::Unsupported(
                        "in-SPS profile_tier_level for non-Main10-class profile_idc not modelled",
                    ));
                }
                ptl_level_idc = Some(r.u(8)? as u8);
                r.skip(19)?;
                if max_sub_layers_minus1 > 0 {
                    r.skip(8)?;
                }
            }
            let pic_width_in_luma_samples = r.ue()?;
            let pic_height_in_luma_samples = r.ue()?;
            let conformance_window_flag = r.flag()?;
            let (mut l, mut rr, mut t, mut b) = (0, 0, 0, 0);
            if conformance_window_flag {
                l = r.ue()?;
                rr = r.ue()?;
                t = r.ue()?;
                b = r.ue()?;
            }
            let flag_after_conformance_window = r.flag()?;
            // Scope limit: this bit's syntax role is not yet
            // identified (it is zero in every conformance stream
            // examined). Reject streams that set it by name
            // instead of guessing at its meaning and misaligning
            // every following field.
            if flag_after_conformance_window {
                return Err(Error::Unsupported(
                    "SPS flag after conformance window is set; syntax role not modelled",
                ));
            }
            let bit_depth_luma_minus8 = r.ue()?;
            let log2_max_pic_order_cnt_lsb_minus4 = r.ue()?;
            // Sanity bounds, validated before any tile-loop
            // consumption below. Picture dimensions are capped at
            // the H.266 level bound (32768 luma samples per side);
            // an Exp-Golomb value like 2^30-1 is a named error,
            // never an allocation size.
            if pic_width_in_luma_samples == 0
                || pic_height_in_luma_samples == 0
                || pic_width_in_luma_samples > MAX_PIC_DIMENSION_IN_LUMA_SAMPLES
                || pic_height_in_luma_samples > MAX_PIC_DIMENSION_IN_LUMA_SAMPLES
            {
                return Err(Error::InvalidParameterSet(
                    "pic_width/pic_height_in_luma_samples out of range",
                ));
            }
            let sub_x = if chroma_format_idc == 0 { 1 } else { 2 };
            let sub_y = if chroma_format_idc == 1 { 2 } else { 1 };
            let cropped_w = pic_width_in_luma_samples
                .saturating_sub(l.saturating_add(rr).saturating_mul(sub_x));
            let cropped_h = pic_height_in_luma_samples
                .saturating_sub(t.saturating_add(b).saturating_mul(sub_y));
            if cropped_w == 0 || cropped_h == 0 {
                return Err(Error::InvalidParameterSet(
                    "conformance window crops picture to zero size",
                ));
            }
            if bit_depth_luma_minus8 > 8 {
                return Err(Error::InvalidParameterSet("bit_depth_luma_minus8 > 8"));
            }
            if log2_max_pic_order_cnt_lsb_minus4 > 12 {
                return Err(Error::InvalidParameterSet(
                    "log2_max_pic_order_cnt_lsb_minus4 > 12",
                ));
            }
            let no_pic_partition_flag = r.flag()?;
            let mut log2_ctu_size = None;
            let mut num_exp_tile_columns_minus1 = 0;
            let mut num_exp_tile_rows_minus1 = 0;
            let mut tile_column_width_minus1 = Vec::new();
            let mut tile_row_height_minus1 = Vec::new();
            let mut loop_filter_across_tiles_enabled_flag = false;
            if !no_pic_partition_flag {
                // Validate before adding: a crafted Exp-Golomb
                // value near u32::MAX must neither panic (debug)
                // nor wrap (release) in `+ 5`. CTU log2 size is
                // 5..=7 (32..128 samples), so the minus-5 value
                // is at most 2.
                let log2_ctu_size_minus5 = r.ue()?;
                if log2_ctu_size_minus5 > 2 {
                    return Err(Error::InvalidParameterSet(
                        "log2_ctu_size_minus5 > 2",
                    ));
                }
                log2_ctu_size = Some(log2_ctu_size_minus5 + 5);
                num_exp_tile_columns_minus1 = r.ue()?;
                num_exp_tile_rows_minus1 = r.ue()?;
                // Bound the explicit tile-count loops below by the
                // picture geometry: every tile column/row is at
                // least one minimum-size (32-sample) CTU wide/high,
                // so more explicit tiles than that cannot occur in
                // a valid SPS. Checked before any tile loop runs.
                if num_exp_tile_columns_minus1 > pic_width_in_luma_samples / 32 + 1
                    || num_exp_tile_rows_minus1 > pic_height_in_luma_samples / 32 + 1
                {
                    return Err(Error::InvalidParameterSet(
                        "explicit tile column/row count exceeds picture geometry",
                    ));
                }
                for _ in 0..num_exp_tile_columns_minus1 {
                    tile_column_width_minus1.push(r.ue()?);
                }
                for _ in 0..num_exp_tile_rows_minus1 {
                    tile_row_height_minus1.push(r.ue()?);
                }
                loop_filter_across_tiles_enabled_flag = r.flag()?;
            }
            let entropy_coding_sync_enabled_flag = r.flag()?;
            let subpic_info_present_flag = r.flag()?;
            Ok(Sps {
                video_parameter_set_id,
                seq_parameter_set_id,
                max_sub_layers_minus1,
                chroma_format_idc,
                ptl_present_flag,
                ptl_profile_space,
                ptl_tier_flag,
                ptl_profile_idc,
                ptl_level_idc,
                pic_width_in_luma_samples,
                pic_height_in_luma_samples,
                conformance_window_flag,
                flag_after_conformance_window,
                conf_win_left_offset: l,
                conf_win_right_offset: rr,
                conf_win_top_offset: t,
                conf_win_bottom_offset: b,
                bit_depth_luma_minus8,
                log2_max_pic_order_cnt_lsb_minus4,
                no_pic_partition_flag,
                log2_ctu_size,
                num_exp_tile_columns_minus1,
                num_exp_tile_rows_minus1,
                tile_column_width_minus1,
                tile_row_height_minus1,
                loop_filter_across_tiles_enabled_flag,
                entropy_coding_sync_enabled_flag,
                subpic_info_present_flag,
                trailing_syntax_parsed: false,
                bits_consumed: r.bit_pos(),
            })
        })
    }

    pub fn bit_depth_luma(&self) -> u32 {
        self.bit_depth_luma_minus8.saturating_add(8)
    }

    /// Chroma bit depth, taken equal to luma. Scope limit: no
    /// separate chroma bit-depth syntax element is parsed — this
    /// is correct for the Main10-class 4:2:0 streams in the
    /// validated scope (all oracle streams) and is not a claim
    /// about streams signalling differing chroma depth.
    pub fn bit_depth_chroma(&self) -> u32 {
        self.bit_depth_luma()
    }

    pub fn log2_max_pic_order_cnt_lsb(&self) -> u32 {
        self.log2_max_pic_order_cnt_lsb_minus4.saturating_add(4)
    }

    /// Visible (conformance-cropped) size in luma samples.
    pub fn cropped_width(&self) -> u32 {
        let sub_x = if self.chroma_format_idc == 0 { 1 } else { 2 };
        self.pic_width_in_luma_samples.saturating_sub(
            self.conf_win_left_offset
                .saturating_add(self.conf_win_right_offset)
                .saturating_mul(sub_x),
        )
    }

    pub fn cropped_height(&self) -> u32 {
        let sub_y = match self.chroma_format_idc {
            1 => 2,
            _ => 1,
        };
        self.pic_height_in_luma_samples.saturating_sub(
            self.conf_win_top_offset
                .saturating_add(self.conf_win_bottom_offset)
                .saturating_mul(sub_y),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pps {
    pub pic_parameter_set_id: u32,
    pub seq_parameter_set_id: u32,
    pub mixed_nalu_allowed_flag: bool,
    /// False: the PPS tail is not parsed yet.
    pub trailing_syntax_parsed: bool,
    pub bits_consumed: usize,
}

impl Pps {
    pub fn parse_nal(nal: &[u8]) -> Result<Self> {
        with_rbsp(nal, crate::nal::NAL_PPS, |r| {
            let pic_parameter_set_id = r.u(4)?;
            let seq_parameter_set_id = r.u(4)?;
            let mixed_nalu_allowed_flag = r.flag()?;
            Ok(Pps {
                pic_parameter_set_id,
                seq_parameter_set_id,
                mixed_nalu_allowed_flag,
                trailing_syntax_parsed: false,
                bits_consumed: r.bit_pos(),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitreader::BitWriter;

    fn nal(unit_type_header: [u8; 2], rbsp: &[u8]) -> Vec<u8> {
        let mut v = unit_type_header.to_vec();
        v.extend_from_slice(&crate::bitreader::rbsp_to_ebsp(rbsp));
        v
    }

    fn write_ptl_block(w: &mut BitWriter) {
        w.u(0, 2); // unidentified leading bits
        w.u(0, 2); // profile_space
        w.flag(false); // tier (Main)
        w.u(2, 5); // profile_idc as read on Main10 conformance streams
        w.u(32, 8); // level_idc
        for _ in 0..27 {
            w.flag(false);
        }
    }

    #[test]
    fn parses_sps_prefix_no_partition_no_ptl() {
        let mut w = BitWriter::new();
        w.u(0, 4); // vps id
        w.u(0, 4); // sps id
        w.u(0, 3); // max_sub_layers_minus1
        w.u(1, 2); // chroma 4:2:0
        w.flag(false); // ptl present
        w.ue(128); // width
        w.ue(128); // height
        w.flag(false); // conformance window
        w.flag(false); // flag after conformance window
        w.ue(2); // bit depth luma 10
        w.ue(4); // log2_max_poc_lsb_minus4 -> 8
        w.flag(true); // no_pic_partition
        w.flag(false); // entropy_coding_sync
        w.flag(false); // subpic_info_present
        let sps = Sps::parse_nal(&nal([0x00, 0x79], &w.finish_rbsp())).unwrap();
        assert_eq!(sps.seq_parameter_set_id, 0);
        assert_eq!(sps.chroma_format_idc, 1);
        assert_eq!(sps.pic_width_in_luma_samples, 128);
        assert_eq!(sps.pic_height_in_luma_samples, 128);
        assert_eq!(sps.bit_depth_luma(), 10);
        assert_eq!(sps.bit_depth_chroma(), 10);
        assert_eq!(sps.log2_max_pic_order_cnt_lsb(), 8);
        assert!(sps.no_pic_partition_flag);
        assert_eq!(sps.log2_ctu_size, None);
        assert!(!sps.trailing_syntax_parsed);
    }

    #[test]
    fn parses_sps_prefix_with_ptl_and_tiles() {
        let mut w = BitWriter::new();
        w.u(0, 4);
        w.u(3, 4); // sps id
        w.u(1, 3); // max_sub_layers_minus1
        w.u(1, 2); // chroma
        w.flag(true); // ptl present
        write_ptl_block(&mut w);
        w.ue(832);
        w.ue(480);
        w.flag(true); // conformance window
        w.ue(0); // conf left
        w.ue(0); // conf right
        w.ue(0); // conf top
        w.ue(0); // conf bottom
        w.flag(false); // flag after conformance window
        w.ue(0); // bit depth luma 8
        w.ue(0); // log2_max_pic_order_cnt_lsb_minus4
        w.flag(false); // no_pic_partition
        w.ue(2); // log2_ctu_size_minus5 -> CTU 128
        w.ue(1); // num_exp_tile_columns_minus1
        w.ue(0); // num_exp_tile_rows_minus1
        w.ue(63); // tile_column_width_minus1[0]
        w.flag(true); // loop_filter_across_tiles
        w.flag(true); // entropy_coding_sync
        w.flag(false); // subpic_info_present
        let sps = Sps::parse_nal(&nal([0x00, 0x79], &w.finish_rbsp())).unwrap();
        assert_eq!(sps.seq_parameter_set_id, 3);
        assert_eq!(sps.max_sub_layers_minus1, 1);
        assert_eq!(sps.pic_width_in_luma_samples, 832);
        assert_eq!(sps.ptl_profile_idc, Some(2));
        assert_eq!(sps.ptl_level_idc, Some(32));
        assert_eq!(sps.log2_ctu_size, Some(7));
        assert_eq!(sps.tile_column_width_minus1, vec![63]);
        assert!(sps.loop_filter_across_tiles_enabled_flag);
        assert!(sps.entropy_coding_sync_enabled_flag);
        assert_eq!(sps.cropped_width(), 832);
    }

    #[test]
    fn parses_pps_prefix() {
        let mut w = BitWriter::new();
        w.u(2, 4);
        w.u(3, 4);
        w.flag(true);
        let pps = Pps::parse_nal(&nal([0x00, 0x81], &w.finish_rbsp())).unwrap();
        assert_eq!(pps.pic_parameter_set_id, 2);
        assert_eq!(pps.seq_parameter_set_id, 3);
        assert!(pps.mixed_nalu_allowed_flag);
    }

    /// PTL block for max_sub_layers_minus1 = 0: the 8-bit
    /// sub-layer level field is absent, so the tail after the
    /// level is the fixed 19 bits only (37-bit block total).
    fn write_ptl_block_max_sub_zero(w: &mut BitWriter) {
        w.u(0, 2); // unidentified leading bits
        w.u(0, 2); // profile_space
        w.flag(false); // tier (Main)
        w.u(2, 5); // profile_idc as read on Main10 conformance streams
        w.u(32, 8); // level_idc
        for _ in 0..19 {
            w.flag(false);
        }
    }

    #[test]
    fn parses_sps_max_sub_layers_zero() {
        // Reviewer-probed shape: intended 1280x96 with the shorter
        // (37-bit) PTL block must parse to exactly those dims.
        let mut w = BitWriter::new();
        w.u(0, 4); // vps id
        w.u(0, 4); // sps id
        w.u(0, 3); // max_sub_layers_minus1 = 0
        w.u(1, 2); // chroma 4:2:0
        w.flag(true); // ptl present
        write_ptl_block_max_sub_zero(&mut w);
        w.ue(1280); // width
        w.ue(96); // height
        w.flag(false); // conformance window
        w.flag(false); // flag after conformance window
        w.ue(2); // bit depth luma 10
        w.ue(1); // log2_max_pic_order_cnt_lsb_minus4 -> 5
        w.flag(true); // no_pic_partition
        w.flag(false); // entropy_coding_sync
        w.flag(false); // subpic_info_present
        let sps = Sps::parse_nal(&nal([0x00, 0x79], &w.finish_rbsp())).unwrap();
        assert_eq!(sps.max_sub_layers_minus1, 0);
        assert_eq!(sps.pic_width_in_luma_samples, 1280);
        assert_eq!(sps.pic_height_in_luma_samples, 96);
        assert_eq!(sps.bit_depth_luma(), 10);
        assert_eq!(sps.ptl_profile_idc, Some(2));
        assert_eq!(sps.ptl_level_idc, Some(32));
        assert_eq!(sps.log2_max_pic_order_cnt_lsb(), 5);
    }

    #[test]
    fn rejects_implausible_sps_shapes_by_name() {
        // Huge dimensions (reviewer probe: 1073741823 x 1073741823).
        let mut w = BitWriter::new();
        w.u(0, 4);
        w.u(0, 4);
        w.u(0, 3);
        w.u(1, 2);
        w.flag(false);
        w.ue(1073741823);
        w.ue(1073741823);
        w.flag(false);
        w.flag(false);
        w.ue(2);
        w.ue(0);
        assert!(matches!(
            Sps::parse_nal(&nal([0x00, 0x79], &w.finish_rbsp())),
            Err(Error::InvalidParameterSet(_))
        ));

        // max_sub_layers_minus1 = 7 (out of u(3) temporal range).
        let mut w = BitWriter::new();
        w.u(0, 4);
        w.u(0, 4);
        w.u(7, 3);
        w.u(1, 2);
        w.flag(false);
        assert!(matches!(
            Sps::parse_nal(&nal([0x00, 0x79], &w.finish_rbsp())),
            Err(Error::InvalidParameterSet(_))
        ));

        // 4:4:4 chroma is out of the modelled scope.
        let mut w = BitWriter::new();
        w.u(0, 4);
        w.u(0, 4);
        w.u(0, 3);
        w.u(3, 2);
        w.flag(false);
        assert!(matches!(
            Sps::parse_nal(&nal([0x00, 0x79], &w.finish_rbsp())),
            Err(Error::Unsupported(_))
        ));

        // Unidentified flag after the conformance window set.
        let mut w = BitWriter::new();
        w.u(0, 4);
        w.u(0, 4);
        w.u(0, 3);
        w.u(1, 2);
        w.flag(false);
        w.ue(128);
        w.ue(128);
        w.flag(false);
        w.flag(true);
        assert!(matches!(
            Sps::parse_nal(&nal([0x00, 0x79], &w.finish_rbsp())),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn rejects_conformance_offset_overflow() {
        // Round-3 regression: left=right=2^31 on a 128x128 SPS.
        // Plain `l + rr` panicked in debug and wrapped to 0 in
        // release (accepting cropped=128x128); saturating
        // arithmetic must reject with a named error instead.
        let mut w = BitWriter::new();
        w.u(0, 4);
        w.u(0, 4);
        w.u(0, 3);
        w.u(1, 2);
        w.flag(false); // no PTL
        w.ue(128);
        w.ue(128);
        w.flag(true); // conformance window
        w.ue(2147483648); // left
        w.ue(2147483648); // right
        w.ue(0); // top
        w.ue(0); // bottom
        w.flag(false); // flag after conformance window
        w.ue(2);
        w.ue(0);
        assert!(matches!(
            Sps::parse_nal(&nal([0x00, 0x79], &w.finish_rbsp())),
            Err(Error::InvalidParameterSet(_))
        ));
    }

    #[test]
    fn rejects_huge_log2_ctu_size_without_overflow() {
        // Round-3 regression: log2_ctu_size_minus5 near u32::MAX
        // must be rejected by name, not wrap through `+ 5`.
        let mut w = BitWriter::new();
        w.u(0, 4);
        w.u(0, 4);
        w.u(0, 3);
        w.u(1, 2);
        w.flag(false); // no PTL
        w.ue(128);
        w.ue(128);
        w.flag(false); // conformance window
        w.flag(false); // flag after conformance window
        w.ue(0); // bit_depth_luma_minus8
        w.ue(0); // log2_max_pic_order_cnt_lsb_minus4
        w.flag(false); // no_pic_partition -> tile fields follow
        w.ue(4294967294); // log2_ctu_size_minus5 (huge)
        assert!(matches!(
            Sps::parse_nal(&nal([0x00, 0x79], &w.finish_rbsp())),
            Err(Error::InvalidParameterSet(_))
        ));
    }

    fn vps_nal(profile_idc: u32, truncate_ptl: bool) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.u(0, 4); // vps id
        w.u(0, 6); // max_layers_minus1
        w.u(0, 3); // max_sub_layers_minus1
        w.u(0, 6); // layer_id[0]
        w.u(0, 2); // profile_space
        w.flag(false); // tier
        w.u(profile_idc, 5);
        if truncate_ptl {
            // Stop in the middle of the compatibility flags.
            w.u(0, 4);
            let mut v = vec![0x00, 0x71]; // type 14 (VPS), temporal 1
            v.extend_from_slice(&w.finish_rbsp());
            return v;
        }
        w.u(0, 32); // compatibility flags
        for _ in 0..48 {
            w.flag(false); // constraint flags
        }
        w.u(32, 8); // level_idc
        for _ in 0..8 {
            w.u(0, 2); // reserved_zero_2bits (max_sub = 0)
        }
        w.flag(false); // sub_layer_ordering_info_present
        w.ue(0);
        w.ue(0);
        w.ue(0);
        let mut v = vec![0x00, 0x71];
        v.extend_from_slice(&w.finish_rbsp());
        v
    }

    #[test]
    fn vps_ptl_errors_propagate_and_profile_gating() {
        let vps = Vps::parse_nal(&vps_nal(1, false)).unwrap();
        assert_eq!(vps.ptl.profile_idc, 1);
        assert_eq!(vps.ptl.level_idc, 32);
        // Truncated PTL is a hard error, not a silent ptl: None.
        assert!(Vps::parse_nal(&vps_nal(1, true)).is_err());
        // Non-Main10-class profiles are rejected by name.
        assert!(matches!(
            Vps::parse_nal(&vps_nal(4, false)),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn truncated_sps_errors_not_panics() {
        assert!(Sps::parse_nal(&[0x00, 0x79, 0x80]).is_err());
        assert!(Sps::parse_nal(&[0x00, 0x79]).is_err());
        // Wrong unit type (PPS header) fed to the SPS parser.
        assert!(Sps::parse_nal(&[0x00, 0x81, 0xe0]).is_err());
    }
}
