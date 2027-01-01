//! VVC parameter sets (H.266 7.3.2.2-7.3.2.4): VPS, SPS and PPS RBSP
//! syntax, plus the profile/tier/level, DPB, reference-picture-list
//! structure and HRD parameter syntaxes they invoke (7.3.3-7.3.5).
//!
//! Coverage: the full syntax down to `rbsp_trailing_bits()` for
//! single-layer VPS, SPS and PPS, including subpicture info, QP
//! tables, SPS reference picture list structures, LADF, virtual
//! boundaries, timing/HRD parameters, VUI payload skipping by size,
//! and the SPS range extension flags. Multi-layer VPS
//! (`vps_max_layers_minus1 > 0`) and PPS rectangular-slice
//! partitioning with multiple slices per subpicture are rejected by
//! name at the syntax point where they are signalled.

use crate::bitreader::{ebsp_to_rbsp, BitReader};
use crate::error::{Error, Result};
use crate::nal::NalHeader;

/// Maximum luma picture dimension accepted by the SPS sanity
/// checks (H.266 level bound, samples per side).
pub const MAX_PIC_DIMENSION_IN_LUMA_SAMPLES: u32 = 32768;
/// Larger pictures are refused before memory is taken for them; the largest
/// level has 142 million.
const MAX_PIC_SAMPLES: u32 = 1 << 28;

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

fn byte_align_zero(r: &mut BitReader<'_>) -> Result<()> {
    while r.bit_pos() % 8 != 0 {
        r.bit()?;
    }
    Ok(())
}

fn trailing_bits(r: &mut BitReader<'_>) -> Result<()> {
    // rbsp_trailing_bits: stop bit (must be 1) then zero alignment.
    if r.bits_left() == 0 {
        return Ok(());
    }
    if r.bit()? != 1 {
        return Err(Error::Decode("rbsp_stop_one_bit != 1 (misaligned RBSP)"));
    }
    byte_align_zero(r)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileTierLevel {
    pub profile_idc: u8,
    pub tier_flag: bool,
    pub level_idc: u8,
    pub frame_only_constraint_flag: bool,
    pub multilayer_enabled_flag: bool,
    pub gci_present_flag: bool,
    pub sub_profiles: Vec<u32>,
    pub sublayer_level_present: [bool; 8],
    pub sublayer_level_idc: [u8; 8],
}

impl ProfileTierLevel {
    /// Parses profile_tier_level(profileTierPresentFlag,
    /// MaxNumSubLayersMinus1) (7.3.3.1), including
    /// general_constraints_info (7.3.3.2) when present.
    pub fn parse(
        r: &mut BitReader<'_>,
        profile_tier_present: bool,
        max_num_sub_layers_minus1: u8,
    ) -> Result<Self> {
        let (mut profile_idc, mut tier_flag) = (0u8, false);
        if profile_tier_present {
            profile_idc = r.u(7)? as u8;
            tier_flag = r.flag()?;
        }
        let level_idc = r.u(8)? as u8;
        let frame_only = r.flag()?;
        let multilayer = r.flag()?;
        let mut gci_present = false;
        if profile_tier_present {
            gci_present = r.flag()?;
            if gci_present {
                // general_constraints_info field sequence (7.3.3.2);
                // widths per field in order.
                const WIDTHS: &[u32] = &[
                    1, 1, 1, 4, 2, // intra/all-layers/one-au, bitdepth, chroma
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // NAL-type constraints (10)
                    1, 1, 1, 1, 1, 1, // tile/slice/subpic partitioning (6)
                    2, 1, 1, 1, // CTU/partition constraints (2+3)
                    1, 1, 1, 1, 1, 1, // intra constraints (6)
                    1, 1, 1, 1, 1, // ref resampling etc (5)
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // inter constraints (11)
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // transform/quant (13)
                    1, 1, 1, 1, 1, 1, // loop filter constraints (6)
                ];
                for &w in WIDTHS {
                    r.u(w)?;
                }
                let num_additional = r.u(8)?;
                let mut used = 0u32;
                if num_additional > 5 {
                    for _ in 0..6 {
                        r.flag()?;
                    }
                    used = 6;
                }
                for _ in used..num_additional {
                    r.flag()?;
                }
            }
            byte_align_zero(r)?;
        }
        let mut sublayer_level_present = [false; 8];
        for i in (0..max_num_sub_layers_minus1 as usize).rev() {
            sublayer_level_present[i] = r.flag()?;
        }
        byte_align_zero(r)?;
        let mut sublayer_level_idc = [0u8; 8];
        for i in (0..max_num_sub_layers_minus1 as usize).rev() {
            if sublayer_level_present[i] {
                sublayer_level_idc[i] = r.u(8)? as u8;
            }
        }
        let mut sub_profiles = Vec::new();
        if profile_tier_present {
            let n = r.u(8)?;
            for _ in 0..n {
                sub_profiles.push(r.u(32)?);
            }
        }
        Ok(ProfileTierLevel {
            profile_idc,
            tier_flag,
            level_idc,
            frame_only_constraint_flag: frame_only,
            multilayer_enabled_flag: multilayer,
            gci_present_flag: gci_present,
            sub_profiles,
            sublayer_level_present,
            sublayer_level_idc,
        })
    }
}

/// One entry of a reference picture list structure (7.3.10).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RplEntry {
    pub inter_layer_ref_pic_flag: bool,
    pub st_ref_pic_flag: bool,
    /// AbsDeltaPocSt (abs_delta_poc_st + (i == 0)).
    pub abs_delta_poc_st: u32,
    pub strp_entry_sign_flag: bool,
    pub poc_lsb_lt: Option<u32>,
    pub ilrp_idx: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RplStruct {
    pub num_ref_entries: u32,
    pub ltrp_in_header_flag: bool,
    pub entries: Vec<RplEntry>,
    /// Number of long-term entries (NumLtrpEntries derivation).
    pub num_ltrp_entries: u32,
}

/// Parses ref_pic_list_struct(listIdx, rplsIdx) (7.3.10).
/// `sps_num_ref_pic_lists_list` is sps_num_ref_pic_lists[listIdx] for
/// the ltrp_in_header presence condition.
pub fn parse_ref_pic_list_struct(
    r: &mut BitReader<'_>,
    sps_long_term_ref_pics_flag: bool,
    sps_inter_layer_prediction_enabled_flag: bool,
    sps_weighted_pred_or_bipred_flag: bool,
    log2_max_pic_order_cnt_lsb: u32,
    list_idx: usize,
    rpls_idx: usize,
    sps_num_ref_pic_lists_list: u32,
) -> Result<RplStruct> {
    let _ = list_idx;
    let num_ref_entries = r.ue()?;
    let mut ltrp_in_header_flag = false;
    if sps_long_term_ref_pics_flag
        && (rpls_idx as u32) < sps_num_ref_pic_lists_list
        && num_ref_entries > 0
    {
        ltrp_in_header_flag = r.flag()?;
    }
    let mut entries = Vec::new();
    let mut num_ltrp = 0u32;
    for i in 0..num_ref_entries {
        let mut entry = RplEntry {
            inter_layer_ref_pic_flag: false,
            st_ref_pic_flag: true,
            abs_delta_poc_st: 0,
            strp_entry_sign_flag: false,
            poc_lsb_lt: None,
            ilrp_idx: None,
        };
        if sps_inter_layer_prediction_enabled_flag {
            entry.inter_layer_ref_pic_flag = r.flag()?;
        }
        if !entry.inter_layer_ref_pic_flag {
            if sps_long_term_ref_pics_flag {
                entry.st_ref_pic_flag = r.flag()?;
            }
            if entry.st_ref_pic_flag {
                let abs_delta = r.ue()?;
                // Eq. 150: AbsDeltaPocSt = abs + 1, except when a
                // weighted-prediction flag is set and i != 0.
                entry.abs_delta_poc_st = if sps_weighted_pred_or_bipred_flag && i != 0 {
                    abs_delta
                } else {
                    abs_delta + 1
                };
                if entry.abs_delta_poc_st > 0 {
                    entry.strp_entry_sign_flag = r.flag()?;
                }
            } else if !ltrp_in_header_flag {
                entry.poc_lsb_lt = Some(r.u(log2_max_pic_order_cnt_lsb)?);
                num_ltrp += 1;
            } else {
                num_ltrp += 1;
            }
        } else {
            entry.ilrp_idx = Some(r.ue()?);
        }
        entries.push(entry);
    }
    // Entries with st_ref_pic_flag == false are long-term entries
    // whether or not poc_lsb_lt was signalled in the struct.
    let num_ltrp_entries = entries
        .iter()
        .filter(|e| !e.inter_layer_ref_pic_flag && !e.st_ref_pic_flag)
        .count() as u32;
    let _ = num_ltrp;
    Ok(RplStruct {
        num_ref_entries,
        ltrp_in_header_flag,
        entries,
        num_ltrp_entries,
    })
}

fn dpb_parameters(
    r: &mut BitReader<'_>,
    max_sub_layers_minus1: u8,
    sub_layer_info_flag: bool,
) -> Result<Vec<(u32, u32, u32)>> {
    let start = if sub_layer_info_flag {
        0
    } else {
        max_sub_layers_minus1 as usize
    };
    let mut out = Vec::new();
    for _ in start..=max_sub_layers_minus1 as usize {
        out.push((r.ue()?, r.ue()?, r.ue()?));
    }
    Ok(out)
}

fn sublayer_hrd_parameters(r: &mut BitReader<'_>, hrd_cpb_cnt_minus1: u32, du_present: bool) -> Result<()> {
    for _ in 0..=hrd_cpb_cnt_minus1 {
        r.ue()?;
        r.ue()?;
        if du_present {
            r.ue()?;
            r.ue()?;
        }
        r.flag()?;
    }
    Ok(())
}

fn general_timing_hrd_parameters(r: &mut BitReader<'_>) -> Result<((bool, bool), bool, u32)> {
    r.u(32)?;
    r.u(32)?;
    let nal_hrd = r.flag()?;
    let vcl_hrd = r.flag()?;
    let mut du_present = false;
    let mut cpb_cnt = 0u32;
    if nal_hrd || vcl_hrd {
        r.flag()?;
        du_present = r.flag()?;
        if du_present {
            r.u(8)?;
        }
        r.u(4)?;
        r.u(4)?;
        if du_present {
            r.u(4)?;
        }
        cpb_cnt = r.ue()?;
    }
    Ok(((nal_hrd, vcl_hrd), du_present, cpb_cnt))
}

fn ols_timing_hrd_parameters(
    r: &mut BitReader<'_>,
    first_sub_layer: u32,
    max_sub_layers_val: u32,
    nal_hrd: bool,
    vcl_hrd: bool,
    du_present: bool,
    cpb_cnt: u32,
) -> Result<()> {
    for _ in first_sub_layer..=max_sub_layers_val {
        let fixed_general = r.flag()?;
        let fixed_within = if fixed_general { true } else { r.flag()? };
        if fixed_within {
            r.ue()?;
        } else if (nal_hrd || vcl_hrd) && cpb_cnt == 0 {
            r.flag()?;
        }
        if nal_hrd {
            sublayer_hrd_parameters(r, cpb_cnt, du_present)?;
        }
        if vcl_hrd {
            sublayer_hrd_parameters(r, cpb_cnt, du_present)?;
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vps {
    pub video_parameter_set_id: u8,
    pub max_layers_minus1: u8,
    pub max_sub_layers_minus1: u8,
    pub layer_id: [u8; 1],
    pub ptl: ProfileTierLevel,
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
            if max_layers_minus1 > 0 {
                return Err(Error::Unsupported(
                    "multi-layer VPS (vps_max_layers_minus1 > 0) not implemented",
                ));
            }
            let layer_id = [r.u(6)? as u8];
            // Single layer: vps_num_ptls_minus1 inferred 0,
            // vps_default_ptl_dpb_hrd_max_tid_flag inferred 1 (so
            // vps_ptl_max_tid[0] = vps_max_sublayers_minus1),
            // vps_each_layer_is_an_ols_flag inferred 1 (DPB/HRD
            // blocks below are skipped).
            let ptl = ProfileTierLevel::parse(r, true, max_sub_layers_minus1)?;
            let extension_flag = r.flag()?;
            if extension_flag {
                while r.more_rbsp_data() {
                    r.flag()?;
                }
            }
            let bits_consumed = r.bit_pos();
            trailing_bits(r)?;
            Ok(Vps {
                video_parameter_set_id,
                max_layers_minus1,
                max_sub_layers_minus1,
                layer_id,
                ptl,
                trailing_syntax_parsed: true,
                bits_consumed,
            })
        })
    }
}

/// One chroma QP mapping table as signalled in the SPS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QpTable {
    pub start_minus26: i32,
    /// (delta_qp_in_val_minus1, delta_qp_diff_val) pivot points.
    pub points: Vec<(u32, u32)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sps {
    pub seq_parameter_set_id: u8,
    pub video_parameter_set_id: u8,
    pub max_sublayers_minus1: u8,
    pub chroma_format_idc: u32,
    pub separate_colour_plane_flag: bool,
    pub log2_ctu_size_minus5: u32,
    pub ptl_dpb_hrd_params_present_flag: bool,
    pub ptl: Option<ProfileTierLevel>,
    pub gdr_enabled_flag: bool,
    pub ref_pic_resampling_enabled_flag: bool,
    pub pic_width_max_in_luma_samples: u32,
    pub pic_height_max_in_luma_samples: u32,
    pub conformance_window_flag: bool,
    pub conf_win_left_offset: u32,
    pub conf_win_right_offset: u32,
    pub conf_win_top_offset: u32,
    pub conf_win_bottom_offset: u32,
    pub subpic_info_present_flag: bool,
    pub num_subpics_minus1: u32,
    pub subpic_independent_subpics_flag: bool,
    pub subpic_same_size_flag: bool,
    pub subpic_ctu_top_left_x: Vec<u32>,
    pub subpic_ctu_top_left_y: Vec<u32>,
    pub subpic_width_minus1: Vec<u32>,
    pub subpic_height_minus1: Vec<u32>,
    pub subpic_treated_as_pic_flag: Vec<bool>,
    pub subpic_loop_filter_across_subpic_enabled_flag: Vec<bool>,
    pub subpic_id_len_minus1: u32,
    pub subpic_id_mapping_explicitly_signalled_flag: bool,
    pub subpic_id_mapping_present_flag: bool,
    pub subpic_id: Vec<u32>,
    pub bitdepth_minus8: u32,
    pub entropy_coding_sync_enabled_flag: bool,
    pub entry_point_offsets_present_flag: bool,
    pub log2_max_pic_order_cnt_lsb_minus4: u32,
    pub poc_msb_cycle_flag: bool,
    pub poc_msb_cycle_len_minus1: u32,
    pub num_extra_ph_bytes: u32,
    pub num_extra_ph_bits: u32,
    pub num_extra_sh_bytes: u32,
    pub num_extra_sh_bits: u32,
    pub dpb: Vec<(u32, u32, u32)>,
    pub sublayer_dpb_params_flag: bool,
    pub log2_min_luma_coding_block_size_minus2: u32,
    pub partition_constraints_override_enabled_flag: bool,
    pub log2_diff_min_qt_min_cb_intra_slice_luma: u32,
    pub max_mtt_hierarchy_depth_intra_slice_luma: u32,
    pub log2_diff_max_bt_min_qt_intra_slice_luma: u32,
    pub log2_diff_max_tt_min_qt_intra_slice_luma: u32,
    pub qtbtt_dual_tree_intra_flag: bool,
    pub log2_diff_min_qt_min_cb_intra_slice_chroma: u32,
    pub max_mtt_hierarchy_depth_intra_slice_chroma: u32,
    pub log2_diff_max_bt_min_qt_intra_slice_chroma: u32,
    pub log2_diff_max_tt_min_qt_intra_slice_chroma: u32,
    pub log2_diff_min_qt_min_cb_inter_slice: u32,
    pub max_mtt_hierarchy_depth_inter_slice: u32,
    pub log2_diff_max_bt_min_qt_inter_slice: u32,
    pub log2_diff_max_tt_min_qt_inter_slice: u32,
    pub max_luma_transform_size_64_flag: bool,
    pub transform_skip_enabled_flag: bool,
    pub log2_transform_skip_max_size_minus2: u32,
    pub bdpcm_enabled_flag: bool,
    pub mts_enabled_flag: bool,
    pub explicit_mts_intra_enabled_flag: bool,
    pub explicit_mts_inter_enabled_flag: bool,
    pub lfnst_enabled_flag: bool,
    pub joint_cbcr_enabled_flag: bool,
    pub same_qp_table_for_chroma_flag: bool,
    pub qp_tables: Vec<QpTable>,
    pub sao_enabled_flag: bool,
    pub alf_enabled_flag: bool,
    pub ccalf_enabled_flag: bool,
    pub lmcs_enabled_flag: bool,
    pub weighted_pred_flag: bool,
    pub weighted_bipred_flag: bool,
    pub long_term_ref_pics_flag: bool,
    pub inter_layer_prediction_enabled_flag: bool,
    pub idr_rpl_present_flag: bool,
    pub rpl1_same_as_rpl0_flag: bool,
    pub num_ref_pic_lists: [u32; 2],
    pub ref_pic_lists: [Vec<RplStruct>; 2],
    pub ref_wraparound_enabled_flag: bool,
    pub temporal_mvp_enabled_flag: bool,
    pub sbtmvp_enabled_flag: bool,
    pub amvr_enabled_flag: bool,
    pub bdof_enabled_flag: bool,
    pub bdof_control_present_in_ph_flag: bool,
    pub smvd_enabled_flag: bool,
    pub dmvr_enabled_flag: bool,
    pub dmvr_control_present_in_ph_flag: bool,
    pub mmvd_enabled_flag: bool,
    pub mmvd_fullpel_only_enabled_flag: bool,
    pub six_minus_max_num_merge_cand: u32,
    pub sbt_enabled_flag: bool,
    pub affine_enabled_flag: bool,
    pub five_minus_max_num_subblock_merge_cand: u32,
    pub affine_6param_enabled_flag: bool,
    pub affine_amvr_enabled_flag: bool,
    pub affine_prof_enabled_flag: bool,
    pub prof_control_present_in_ph_flag: bool,
    pub bcw_enabled_flag: bool,
    pub ciip_enabled_flag: bool,
    pub gpm_enabled_flag: bool,
    pub max_num_merge_cand_minus_max_num_gpm_cand: u32,
    pub log2_parallel_merge_level_minus2: u32,
    pub isp_enabled_flag: bool,
    pub mrl_enabled_flag: bool,
    pub mip_enabled_flag: bool,
    pub cclm_enabled_flag: bool,
    pub chroma_horizontal_collocated_flag: bool,
    pub chroma_vertical_collocated_flag: bool,
    pub palette_enabled_flag: bool,
    pub act_enabled_flag: bool,
    pub min_qp_prime_ts: u32,
    pub ibc_enabled_flag: bool,
    pub six_minus_max_num_ibc_merge_cand: u32,
    pub ladf_enabled_flag: bool,
    pub explicit_scaling_list_enabled_flag: bool,
    pub scaling_matrix_for_lfnst_disabled_flag: bool,
    pub scaling_matrix_for_alternative_colour_space_disabled_flag: bool,
    pub dep_quant_enabled_flag: bool,
    pub sign_data_hiding_enabled_flag: bool,
    pub virtual_boundaries_enabled_flag: bool,
    pub virtual_boundaries_present_flag: bool,
    pub timing_hrd_params_present_flag: bool,
    pub field_seq_flag: bool,
    pub vui_parameters_present_flag: bool,
    pub extension_flag: bool,
    pub extended_precision_flag: bool,
    pub ts_residual_coding_rice_present_in_sh_flag: bool,
    pub rrc_rice_extension_flag: bool,
    pub persistent_rice_adaptation_enabled_flag: bool,
    pub reverse_last_sig_coeff_enabled_flag: bool,
    pub trailing_syntax_parsed: bool,
    pub bits_consumed: usize,
}

impl Sps {
    pub fn parse_nal(nal: &[u8]) -> Result<Self> {
        with_rbsp(nal, crate::nal::NAL_SPS, |r| {
            let seq_parameter_set_id = r.u(4)? as u8;
            let video_parameter_set_id = r.u(4)? as u8;
            let max_sublayers_minus1 = r.u(3)? as u8;
            if max_sublayers_minus1 > 6 {
                return Err(Error::InvalidParameterSet(
                    "max_sublayers_minus1 > 6",
                ));
            }
            let chroma_format_idc = r.u(2)?;
            let separate_colour_plane_flag = false;
            if chroma_format_idc == 3 {
                r.flag()?;
                return Err(Error::Unsupported(
                    "SPS chroma_format_idc=3 (4:4:4) not implemented",
                ));
            }
            let _ = separate_colour_plane_flag;
            let log2_ctu_size_minus5 = r.u(2)?;
            if log2_ctu_size_minus5 > 2 {
                return Err(Error::Unsupported(
                    "sps_log2_ctu_size_minus5=3 (reserved, 256 CTU) not implemented",
                ));
            }
            let ctb_size = 1u32 << (log2_ctu_size_minus5 + 5);
            let ptl_dpb_hrd_params_present_flag = r.flag()?;
            let ptl = if ptl_dpb_hrd_params_present_flag {
                Some(ProfileTierLevel::parse(r, true, max_sublayers_minus1)?)
            } else {
                None
            };
            let gdr_enabled_flag = r.flag()?;
            let ref_pic_resampling_enabled_flag = r.flag()?;
            if ref_pic_resampling_enabled_flag {
                r.flag()?; // sps_res_change_in_clvs_allowed_flag
            }
            let pic_width_max_in_luma_samples = r.ue()?;
            let pic_height_max_in_luma_samples = r.ue()?;
            if pic_width_max_in_luma_samples == 0
                || pic_height_max_in_luma_samples == 0
                || pic_width_max_in_luma_samples > MAX_PIC_DIMENSION_IN_LUMA_SAMPLES
                || pic_height_max_in_luma_samples > MAX_PIC_DIMENSION_IN_LUMA_SAMPLES
                || pic_width_max_in_luma_samples * pic_height_max_in_luma_samples > MAX_PIC_SAMPLES
            {
                return Err(Error::InvalidParameterSet(
                    "pic_width_max/pic_height_max_in_luma_samples out of range",
                ));
            }
            let conformance_window_flag = r.flag()?;
            let (mut conf_l, mut conf_r, mut conf_t, mut conf_b) = (0, 0, 0, 0);
            if conformance_window_flag {
                conf_l = r.ue()?;
                conf_r = r.ue()?;
                conf_t = r.ue()?;
                conf_b = r.ue()?;
            }
            let subpic_info_present_flag = r.flag()?;
            let mut num_subpics_minus1 = 0u32;
            let mut subpic_independent = false;
            let mut subpic_same_size = false;
            let mut sp_x = Vec::new();
            let mut sp_y = Vec::new();
            let mut sp_w = Vec::new();
            let mut sp_h = Vec::new();
            let mut sp_treated = Vec::new();
            let mut sp_lf = Vec::new();
            let mut subpic_id_len_minus1 = 0u32;
            let mut subpic_id_mapping_explicit = false;
            let mut subpic_id_mapping_present = false;
            let mut subpic_id = Vec::new();
            if subpic_info_present_flag {
                num_subpics_minus1 = r.ue()?;
                if num_subpics_minus1 > 0 {
                    subpic_independent = r.flag()?;
                    subpic_same_size = r.flag()?;
                }
                let pic_w_ctbs = (pic_width_max_in_luma_samples + ctb_size - 1) / ctb_size;
                let pic_h_ctbs = (pic_height_max_in_luma_samples + ctb_size - 1) / ctb_size;
                let len_x = 32 - pic_w_ctbs.leading_zeros();
                let len_y = 32 - pic_h_ctbs.leading_zeros();
                for i in 0..=num_subpics_minus1 {
                    let mut tx = 0u32;
                    let mut ty = 0u32;
                    let mut tw = 0u32;
                    let mut th = 0u32;
                    if !subpic_same_size || i == 0 {
                        if i > 0 && pic_width_max_in_luma_samples > ctb_size {
                            tx = r.u(len_x)?;
                        }
                        if i > 0 && pic_height_max_in_luma_samples > ctb_size {
                            ty = r.u(len_y)?;
                        }
                        if i < num_subpics_minus1 && pic_width_max_in_luma_samples > ctb_size {
                            tw = r.u(len_x)?;
                        }
                        if i < num_subpics_minus1 && pic_height_max_in_luma_samples > ctb_size {
                            th = r.u(len_y)?;
                        }
                    }
                    sp_x.push(tx);
                    sp_y.push(ty);
                    sp_w.push(tw);
                    sp_h.push(th);
                    if !subpic_independent {
                        sp_treated.push(r.flag()?);
                        sp_lf.push(r.flag()?);
                    } else {
                        sp_treated.push(true);
                        sp_lf.push(true);
                    }
                }
                subpic_id_len_minus1 = r.ue()?;
                subpic_id_mapping_explicit = r.flag()?;
                if subpic_id_mapping_explicit {
                    subpic_id_mapping_present = r.flag()?;
                    if subpic_id_mapping_present {
                        for _ in 0..=num_subpics_minus1 {
                            subpic_id.push(r.u(subpic_id_len_minus1 + 1)?);
                        }
                    }
                }
            }
            let bitdepth_minus8 = r.ue()?;
            if bitdepth_minus8 > 8 {
                return Err(Error::InvalidParameterSet("bit_depth_minus8 > 8"));
            }
            let entropy_coding_sync_enabled_flag = r.flag()?;
            let entry_point_offsets_present_flag = r.flag()?;
            let log2_max_pic_order_cnt_lsb_minus4 = r.u(4)?;
            if log2_max_pic_order_cnt_lsb_minus4 > 12 {
                return Err(Error::InvalidParameterSet(
                    "log2_max_pic_order_cnt_lsb_minus4 > 12",
                ));
            }
            let poc_msb_cycle_flag = r.flag()?;
            let mut poc_msb_cycle_len_minus1 = 0u32;
            if poc_msb_cycle_flag {
                poc_msb_cycle_len_minus1 = r.ue()?;
            }
            let num_extra_ph_bytes = r.u(2)?;
            let mut num_extra_ph_bits = 0u32;
            for _ in 0..num_extra_ph_bytes * 8 {
                if r.flag()? {
                    num_extra_ph_bits += 1;
                }
            }
            let num_extra_sh_bytes = r.u(2)?;
            let mut num_extra_sh_bits = 0u32;
            for _ in 0..num_extra_sh_bytes * 8 {
                if r.flag()? {
                    num_extra_sh_bits += 1;
                }
            }
            let mut sublayer_dpb_params_flag = false;
            let mut dpb = Vec::new();
            if ptl_dpb_hrd_params_present_flag {
                if max_sublayers_minus1 > 0 {
                    sublayer_dpb_params_flag = r.flag()?;
                }
                dpb = dpb_parameters(r, max_sublayers_minus1, sublayer_dpb_params_flag)?;
            }
            let log2_min_luma_coding_block_size_minus2 = r.ue()?;
            let partition_constraints_override_enabled_flag = r.flag()?;
            let log2_diff_min_qt_min_cb_intra_slice_luma = r.ue()?;
            let max_mtt_hierarchy_depth_intra_slice_luma = r.ue()?;
            let (mut ldiff_bt_l, mut ldiff_tt_l) = (0, 0);
            if max_mtt_hierarchy_depth_intra_slice_luma != 0 {
                ldiff_bt_l = r.ue()?;
                ldiff_tt_l = r.ue()?;
            }
            let mut qtbtt_dual_tree_intra_flag = false;
            let (mut ldiff_minqt_c, mut max_mtt_c, mut ldiff_bt_c, mut ldiff_tt_c) = (0, 0, 0, 0);
            if chroma_format_idc != 0 {
                qtbtt_dual_tree_intra_flag = r.flag()?;
                if qtbtt_dual_tree_intra_flag {
                    ldiff_minqt_c = r.ue()?;
                    max_mtt_c = r.ue()?;
                    if max_mtt_c != 0 {
                        ldiff_bt_c = r.ue()?;
                        ldiff_tt_c = r.ue()?;
                    }
                }
            }
            let log2_diff_min_qt_min_cb_inter_slice = r.ue()?;
            let max_mtt_hierarchy_depth_inter_slice = r.ue()?;
            let (mut ldiff_bt_i, mut ldiff_tt_i) = (0, 0);
            if max_mtt_hierarchy_depth_inter_slice != 0 {
                ldiff_bt_i = r.ue()?;
                ldiff_tt_i = r.ue()?;
            }
            let max_luma_transform_size_64_flag = if ctb_size > 32 {
                r.flag()?
            } else {
                false
            };
            let transform_skip_enabled_flag = r.flag()?;
            let (mut log2_ts_max, mut bdpcm_enabled_flag) = (0, false);
            if transform_skip_enabled_flag {
                log2_ts_max = r.ue()?;
                bdpcm_enabled_flag = r.flag()?;
            }
            let mts_enabled_flag = r.flag()?;
            let (mut explicit_mts_intra, mut explicit_mts_inter) = (false, false);
            if mts_enabled_flag {
                explicit_mts_intra = r.flag()?;
                explicit_mts_inter = r.flag()?;
            }
            let lfnst_enabled_flag = r.flag()?;
            let (mut joint_cbcr_enabled_flag, mut same_qp_table) = (false, true);
            let mut qp_tables = Vec::new();
            if chroma_format_idc != 0 {
                joint_cbcr_enabled_flag = r.flag()?;
                same_qp_table = r.flag()?;
                let num_qp_tables = if same_qp_table {
                    1
                } else if joint_cbcr_enabled_flag {
                    3
                } else {
                    2
                };
                for _ in 0..num_qp_tables {
                    let start = r.se()?;
                    let npts = r.ue()?;
                    let mut points = Vec::new();
                    for _ in 0..=npts {
                        points.push((r.ue()?, r.ue()?));
                    }
                    qp_tables.push(QpTable {
                        start_minus26: start,
                        points,
                    });
                }
            }
            let sao_enabled_flag = r.flag()?;
            let alf_enabled_flag = r.flag()?;
            let mut ccalf_enabled_flag = false;
            if alf_enabled_flag && chroma_format_idc != 0 {
                ccalf_enabled_flag = r.flag()?;
            }
            let lmcs_enabled_flag = r.flag()?;
            let weighted_pred_flag = r.flag()?;
            let weighted_bipred_flag = r.flag()?;
            let long_term_ref_pics_flag = r.flag()?;
            let mut inter_layer_prediction_enabled_flag = false;
            if video_parameter_set_id > 0 {
                inter_layer_prediction_enabled_flag = r.flag()?;
            }
            let idr_rpl_present_flag = r.flag()?;
            let rpl1_same_as_rpl0_flag = r.flag()?;
            let log2_max_poc_lsb = log2_max_pic_order_cnt_lsb_minus4 + 4;
            let mut num_ref_pic_lists = [0u32; 2];
            let mut ref_pic_lists: [Vec<RplStruct>; 2] = [Vec::new(), Vec::new()];
            let nlists = if rpl1_same_as_rpl0_flag { 1 } else { 2 };
            for i in 0..nlists {
                let n = r.ue()?;
                num_ref_pic_lists[i] = n;
                for j in 0..n {
                    ref_pic_lists[i].push(parse_ref_pic_list_struct(
                        r,
                        long_term_ref_pics_flag,
                        inter_layer_prediction_enabled_flag,
                        weighted_pred_flag || weighted_bipred_flag,
                        log2_max_poc_lsb,
                        i,
                        j as usize,
                        n,
                    )?);
                }
            }
            if rpl1_same_as_rpl0_flag {
                num_ref_pic_lists[1] = num_ref_pic_lists[0];
                ref_pic_lists[1] = ref_pic_lists[0].clone();
            }
            let ref_wraparound_enabled_flag = r.flag()?;
            let temporal_mvp_enabled_flag = r.flag()?;
            let mut sbtmvp_enabled_flag = false;
            if temporal_mvp_enabled_flag {
                sbtmvp_enabled_flag = r.flag()?;
            }
            let amvr_enabled_flag = r.flag()?;
            let bdof_enabled_flag = r.flag()?;
            let mut bdof_control_present_in_ph_flag = false;
            if bdof_enabled_flag {
                bdof_control_present_in_ph_flag = r.flag()?;
            }
            let smvd_enabled_flag = r.flag()?;
            let dmvr_enabled_flag = r.flag()?;
            let mut dmvr_control_present_in_ph_flag = false;
            if dmvr_enabled_flag {
                dmvr_control_present_in_ph_flag = r.flag()?;
            }
            let mmvd_enabled_flag = r.flag()?;
            let mut mmvd_fullpel_only_enabled_flag = false;
            if mmvd_enabled_flag {
                mmvd_fullpel_only_enabled_flag = r.flag()?;
            }
            let six_minus_max_num_merge_cand = r.ue()?;
            let sbt_enabled_flag = r.flag()?;
            let affine_enabled_flag = r.flag()?;
            let (mut five_minus_sub, mut affine_6param, mut affine_amvr, mut affine_prof, mut prof_control) =
                (0, false, false, false, false);
            if affine_enabled_flag {
                five_minus_sub = r.ue()?;
                affine_6param = r.flag()?;
                if amvr_enabled_flag {
                    affine_amvr = r.flag()?;
                }
                affine_prof = r.flag()?;
                if affine_prof {
                    prof_control = r.flag()?;
                }
            }
            let bcw_enabled_flag = r.flag()?;
            let ciip_enabled_flag = r.flag()?;
            let max_num_merge_cand = 6u32.saturating_sub(six_minus_max_num_merge_cand);
            let (mut gpm_enabled_flag, mut max_merge_minus_gpm) = (false, 0);
            if max_num_merge_cand >= 2 {
                gpm_enabled_flag = r.flag()?;
                if gpm_enabled_flag && max_num_merge_cand >= 3 {
                    max_merge_minus_gpm = r.ue()?;
                }
            }
            let log2_parallel_merge_level_minus2 = r.ue()?;
            let isp_enabled_flag = r.flag()?;
            let mrl_enabled_flag = r.flag()?;
            let mip_enabled_flag = r.flag()?;
            let mut cclm_enabled_flag = false;
            if chroma_format_idc != 0 {
                cclm_enabled_flag = r.flag()?;
            }
            let (mut chroma_h_colloc, mut chroma_v_colloc) = (false, false);
            if chroma_format_idc == 1 {
                chroma_h_colloc = r.flag()?;
                chroma_v_colloc = r.flag()?;
            }
            let palette_enabled_flag = r.flag()?;
            let mut act_enabled_flag = false;
            if chroma_format_idc == 3 && !max_luma_transform_size_64_flag {
                act_enabled_flag = r.flag()?;
            }
            let mut min_qp_prime_ts = 0;
            if transform_skip_enabled_flag || palette_enabled_flag {
                min_qp_prime_ts = r.ue()?;
            }
            let ibc_enabled_flag = r.flag()?;
            let mut six_minus_ibc = 0;
            if ibc_enabled_flag {
                six_minus_ibc = r.ue()?;
            }
            let ladf_enabled_flag = r.flag()?;
            if ladf_enabled_flag {
                let nint = r.u(2)?;
                r.se()?;
                for _ in 0..=nint {
                    r.se()?;
                    r.ue()?;
                }
            }
            let explicit_scaling_list_enabled_flag = r.flag()?;
            let mut scaling_for_lfnst_disabled = false;
            let mut scaling_for_alt_disabled = false;
            if lfnst_enabled_flag && explicit_scaling_list_enabled_flag {
                scaling_for_lfnst_disabled = r.flag()?;
            }
            if act_enabled_flag && explicit_scaling_list_enabled_flag {
                scaling_for_alt_disabled = r.flag()?;
            }
            if scaling_for_alt_disabled {
                r.flag()?;
            }
            let dep_quant_enabled_flag = r.flag()?;
            let sign_data_hiding_enabled_flag = r.flag()?;
            let virtual_boundaries_enabled_flag = r.flag()?;
            let mut virtual_boundaries_present_flag = false;
            if virtual_boundaries_enabled_flag {
                virtual_boundaries_present_flag = r.flag()?;
                if virtual_boundaries_present_flag {
                    let nv = r.ue()?;
                    for _ in 0..nv {
                        r.ue()?;
                    }
                    let nh = r.ue()?;
                    for _ in 0..nh {
                        r.ue()?;
                    }
                }
            }
            let mut timing_hrd_params_present_flag = false;
            if ptl_dpb_hrd_params_present_flag {
                timing_hrd_params_present_flag = r.flag()?;
                if timing_hrd_params_present_flag {
                    let ((nal_hrd, vcl_hrd), du_present, cpb_cnt) =
                        general_timing_hrd_parameters(r)?;
                    let mut sub_cpb = false;
                    if max_sublayers_minus1 > 0 {
                        sub_cpb = r.flag()?;
                    }
                    let first = if sub_cpb {
                        0
                    } else {
                        max_sublayers_minus1 as u32
                    };
                    ols_timing_hrd_parameters(
                        r,
                        first,
                        max_sublayers_minus1 as u32,
                        nal_hrd,
                        vcl_hrd,
                        du_present,
                        cpb_cnt,
                    )?;
                }
            }
            let field_seq_flag = r.flag()?;
            let vui_parameters_present_flag = r.flag()?;
            if vui_parameters_present_flag {
                let payload_size = r.ue()? + 1;
                byte_align_zero(r)?;
                r.skip(payload_size * 8)?;
            }
            let extension_flag = r.flag()?;
            let (mut extended_precision_flag, mut ts_rice_present, mut rrc_rice, mut persistent_rice, mut reverse_last_sig) =
                (false, false, false, false, false);
            let mut extension_7bits = 0u32;
            if extension_flag {
                let range_ext = r.flag()?;
                extension_7bits = r.u(7)?;
                if range_ext {
                    extended_precision_flag = r.flag()?;
                    if transform_skip_enabled_flag {
                        ts_rice_present = r.flag()?;
                    }
                    rrc_rice = r.flag()?;
                    persistent_rice = r.flag()?;
                    reverse_last_sig = r.flag()?;
                }
            }
            if extension_7bits != 0 {
                while r.more_rbsp_data() {
                    r.flag()?;
                }
            }
            let bits_consumed = r.bit_pos();
            trailing_bits(r)?;
            Ok(Sps {
                seq_parameter_set_id,
                video_parameter_set_id,
                max_sublayers_minus1,
                chroma_format_idc,
                separate_colour_plane_flag,
                log2_ctu_size_minus5,
                ptl_dpb_hrd_params_present_flag,
                ptl,
                gdr_enabled_flag,
                ref_pic_resampling_enabled_flag,
                pic_width_max_in_luma_samples,
                pic_height_max_in_luma_samples,
                conformance_window_flag,
                conf_win_left_offset: conf_l,
                conf_win_right_offset: conf_r,
                conf_win_top_offset: conf_t,
                conf_win_bottom_offset: conf_b,
                subpic_info_present_flag,
                num_subpics_minus1,
                subpic_independent_subpics_flag: subpic_independent,
                subpic_same_size_flag: subpic_same_size,
                subpic_ctu_top_left_x: sp_x,
                subpic_ctu_top_left_y: sp_y,
                subpic_width_minus1: sp_w,
                subpic_height_minus1: sp_h,
                subpic_treated_as_pic_flag: sp_treated,
                subpic_loop_filter_across_subpic_enabled_flag: sp_lf,
                subpic_id_len_minus1,
                subpic_id_mapping_explicitly_signalled_flag: subpic_id_mapping_explicit,
                subpic_id_mapping_present_flag: subpic_id_mapping_present,
                subpic_id,
                bitdepth_minus8,
                entropy_coding_sync_enabled_flag,
                entry_point_offsets_present_flag,
                log2_max_pic_order_cnt_lsb_minus4,
                poc_msb_cycle_flag,
                poc_msb_cycle_len_minus1,
                num_extra_ph_bytes,
                num_extra_ph_bits,
                num_extra_sh_bytes,
                num_extra_sh_bits,
                dpb,
                sublayer_dpb_params_flag,
                log2_min_luma_coding_block_size_minus2,
                partition_constraints_override_enabled_flag,
                log2_diff_min_qt_min_cb_intra_slice_luma,
                max_mtt_hierarchy_depth_intra_slice_luma,
                log2_diff_max_bt_min_qt_intra_slice_luma: ldiff_bt_l,
                log2_diff_max_tt_min_qt_intra_slice_luma: ldiff_tt_l,
                qtbtt_dual_tree_intra_flag,
                log2_diff_min_qt_min_cb_intra_slice_chroma: ldiff_minqt_c,
                max_mtt_hierarchy_depth_intra_slice_chroma: max_mtt_c,
                log2_diff_max_bt_min_qt_intra_slice_chroma: ldiff_bt_c,
                log2_diff_max_tt_min_qt_intra_slice_chroma: ldiff_tt_c,
                log2_diff_min_qt_min_cb_inter_slice,
                max_mtt_hierarchy_depth_inter_slice,
                log2_diff_max_bt_min_qt_inter_slice: ldiff_bt_i,
                log2_diff_max_tt_min_qt_inter_slice: ldiff_tt_i,
                max_luma_transform_size_64_flag,
                transform_skip_enabled_flag,
                log2_transform_skip_max_size_minus2: log2_ts_max,
                bdpcm_enabled_flag,
                mts_enabled_flag,
                explicit_mts_intra_enabled_flag: explicit_mts_intra,
                explicit_mts_inter_enabled_flag: explicit_mts_inter,
                lfnst_enabled_flag,
                joint_cbcr_enabled_flag,
                same_qp_table_for_chroma_flag: same_qp_table,
                qp_tables,
                sao_enabled_flag,
                alf_enabled_flag,
                ccalf_enabled_flag,
                lmcs_enabled_flag,
                weighted_pred_flag,
                weighted_bipred_flag,
                long_term_ref_pics_flag,
                inter_layer_prediction_enabled_flag,
                idr_rpl_present_flag,
                rpl1_same_as_rpl0_flag,
                num_ref_pic_lists,
                ref_pic_lists,
                ref_wraparound_enabled_flag,
                temporal_mvp_enabled_flag,
                sbtmvp_enabled_flag,
                amvr_enabled_flag,
                bdof_enabled_flag,
                bdof_control_present_in_ph_flag,
                smvd_enabled_flag,
                dmvr_enabled_flag,
                dmvr_control_present_in_ph_flag,
                mmvd_enabled_flag,
                mmvd_fullpel_only_enabled_flag,
                six_minus_max_num_merge_cand,
                sbt_enabled_flag,
                affine_enabled_flag,
                five_minus_max_num_subblock_merge_cand: five_minus_sub,
                affine_6param_enabled_flag: affine_6param,
                affine_amvr_enabled_flag: affine_amvr,
                affine_prof_enabled_flag: affine_prof,
                prof_control_present_in_ph_flag: prof_control,
                bcw_enabled_flag,
                ciip_enabled_flag,
                gpm_enabled_flag,
                max_num_merge_cand_minus_max_num_gpm_cand: max_merge_minus_gpm,
                log2_parallel_merge_level_minus2,
                isp_enabled_flag,
                mrl_enabled_flag,
                mip_enabled_flag,
                cclm_enabled_flag,
                chroma_horizontal_collocated_flag: chroma_h_colloc,
                chroma_vertical_collocated_flag: chroma_v_colloc,
                palette_enabled_flag,
                act_enabled_flag,
                min_qp_prime_ts,
                ibc_enabled_flag,
                six_minus_max_num_ibc_merge_cand: six_minus_ibc,
                ladf_enabled_flag,
                explicit_scaling_list_enabled_flag,
                scaling_matrix_for_lfnst_disabled_flag: scaling_for_lfnst_disabled,
                scaling_matrix_for_alternative_colour_space_disabled_flag: scaling_for_alt_disabled,
                dep_quant_enabled_flag,
                sign_data_hiding_enabled_flag,
                virtual_boundaries_enabled_flag,
                virtual_boundaries_present_flag,
                timing_hrd_params_present_flag,
                field_seq_flag,
                vui_parameters_present_flag,
                extension_flag,
                extended_precision_flag,
                ts_residual_coding_rice_present_in_sh_flag: ts_rice_present,
                rrc_rice_extension_flag: rrc_rice,
                persistent_rice_adaptation_enabled_flag: persistent_rice,
                reverse_last_sig_coeff_enabled_flag: reverse_last_sig,
                trailing_syntax_parsed: true,
                bits_consumed,
            })
        })
    }

    pub fn bit_depth_luma(&self) -> u32 {
        self.bitdepth_minus8 + 8
    }

    pub fn bit_depth_chroma(&self) -> u32 {
        self.bitdepth_minus8 + 8
    }

    pub fn log2_max_pic_order_cnt_lsb(&self) -> u32 {
        self.log2_max_pic_order_cnt_lsb_minus4 + 4
    }

    pub fn ctb_log2_size(&self) -> u32 {
        self.log2_ctu_size_minus5 + 5
    }

    pub fn ctb_size(&self) -> u32 {
        1u32 << self.ctb_log2_size()
    }

    /// Visible (conformance-cropped) width from the SPS max dims.
    pub fn cropped_width(&self) -> u32 {
        let sub_x = if self.chroma_format_idc == 0 { 1 } else { 2 };
        self.pic_width_max_in_luma_samples.saturating_sub(
            self.conf_win_left_offset
                .saturating_add(self.conf_win_right_offset)
                .saturating_mul(sub_x),
        )
    }

    pub fn cropped_height(&self) -> u32 {
        let sub_y = if self.chroma_format_idc == 1 { 2 } else { 1 };
        self.pic_height_max_in_luma_samples.saturating_sub(
            self.conf_win_top_offset
                .saturating_add(self.conf_win_bottom_offset)
                .saturating_mul(sub_y),
        )
    }

    pub fn max_num_merge_cand(&self) -> u32 {
        6 - self.six_minus_max_num_merge_cand
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pps {
    pub pic_parameter_set_id: u8,
    pub seq_parameter_set_id: u8,
    pub mixed_nalu_types_in_pic_flag: bool,
    pub pic_width_in_luma_samples: u32,
    pub pic_height_in_luma_samples: u32,
    pub conformance_window_flag: bool,
    pub conf_win_left_offset: u32,
    pub conf_win_right_offset: u32,
    pub conf_win_top_offset: u32,
    pub conf_win_bottom_offset: u32,
    pub scaling_window_explicit_signalling_flag: bool,
    pub output_flag_present_flag: bool,
    pub no_pic_partition_flag: bool,
    pub subpic_id_mapping_present_flag: bool,
    pub num_subpics_minus1: u32,
    pub subpic_id_len_minus1: u32,
    pub subpic_id: Vec<u32>,
    pub log2_ctu_size_minus5: Option<u32>,
    pub num_exp_tile_columns_minus1: u32,
    pub num_exp_tile_rows_minus1: u32,
    pub tile_column_width_minus1: Vec<u32>,
    pub tile_row_height_minus1: Vec<u32>,
    pub loop_filter_across_tiles_enabled_flag: bool,
    pub rect_slice_flag: bool,
    pub single_slice_per_subpic_flag: bool,
    pub num_slices_in_pic_minus1: u32,
    pub loop_filter_across_slices_enabled_flag: bool,
    pub cabac_init_present_flag: bool,
    pub num_ref_idx_default_active_minus1: [u32; 2],
    pub rpl1_idx_present_flag: bool,
    pub weighted_pred_flag: bool,
    pub weighted_bipred_flag: bool,
    pub ref_wraparound_enabled_flag: bool,
    pub pic_width_minus_wraparound_offset: u32,
    pub init_qp_minus26: i32,
    pub cu_qp_delta_enabled_flag: bool,
    pub chroma_tool_offsets_present_flag: bool,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    pub joint_cbcr_qp_offset_present_flag: bool,
    pub joint_cbcr_qp_offset_value: i32,
    pub slice_chroma_qp_offsets_present_flag: bool,
    pub cu_chroma_qp_offset_list_enabled_flag: bool,
    pub chroma_qp_offset_list_len_minus1: u32,
    pub cb_qp_offset_list: Vec<i32>,
    pub cr_qp_offset_list: Vec<i32>,
    pub joint_cbcr_qp_offset_list: Vec<i32>,
    pub deblocking_filter_control_present_flag: bool,
    pub deblocking_filter_override_enabled_flag: bool,
    pub deblocking_filter_disabled_flag: bool,
    pub dbf_info_in_ph_flag: bool,
    pub luma_beta_offset_div2: i32,
    pub luma_tc_offset_div2: i32,
    pub cb_beta_offset_div2: i32,
    pub cb_tc_offset_div2: i32,
    pub cr_beta_offset_div2: i32,
    pub cr_tc_offset_div2: i32,
    pub rpl_info_in_ph_flag: bool,
    pub sao_info_in_ph_flag: bool,
    pub alf_info_in_ph_flag: bool,
    pub wp_info_in_ph_flag: bool,
    pub qp_delta_info_in_ph_flag: bool,
    pub picture_header_extension_present_flag: bool,
    pub slice_header_extension_present_flag: bool,
    pub extension_flag: bool,
    pub trailing_syntax_parsed: bool,
    pub bits_consumed: usize,
}

impl Pps {
    pub fn parse_nal(nal: &[u8]) -> Result<Self> {
        with_rbsp(nal, crate::nal::NAL_PPS, |r| {
            let pic_parameter_set_id = r.u(6)? as u8;
            let seq_parameter_set_id = r.u(4)? as u8;
            let mixed_nalu_types_in_pic_flag = r.flag()?;
            let pic_width_in_luma_samples = r.ue()?;
            let pic_height_in_luma_samples = r.ue()?;
            if pic_width_in_luma_samples == 0
                || pic_height_in_luma_samples == 0
                || pic_width_in_luma_samples > MAX_PIC_DIMENSION_IN_LUMA_SAMPLES
                || pic_height_in_luma_samples > MAX_PIC_DIMENSION_IN_LUMA_SAMPLES
                || pic_width_in_luma_samples * pic_height_in_luma_samples > MAX_PIC_SAMPLES
            {
                return Err(Error::InvalidParameterSet(
                    "pps pic_width/pic_height_in_luma_samples out of range",
                ));
            }
            let conformance_window_flag = r.flag()?;
            let (mut conf_l, mut conf_r, mut conf_t, mut conf_b) = (0, 0, 0, 0);
            if conformance_window_flag {
                conf_l = r.ue()?;
                conf_r = r.ue()?;
                conf_t = r.ue()?;
                conf_b = r.ue()?;
            }
            let scaling_window_explicit_signalling_flag = r.flag()?;
            if scaling_window_explicit_signalling_flag {
                r.se()?;
                r.se()?;
                r.se()?;
                r.se()?;
            }
            let output_flag_present_flag = r.flag()?;
            let no_pic_partition_flag = r.flag()?;
            let subpic_id_mapping_present_flag = r.flag()?;
            let mut num_subpics_minus1 = 0u32;
            let mut subpic_id_len_minus1 = 0u32;
            let mut subpic_id = Vec::new();
            if subpic_id_mapping_present_flag {
                if !no_pic_partition_flag {
                    num_subpics_minus1 = r.ue()?;
                }
                subpic_id_len_minus1 = r.ue()?;
                for _ in 0..=num_subpics_minus1 {
                    subpic_id.push(r.u(subpic_id_len_minus1 + 1)?);
                }
            }
            let mut log2_ctu_size_minus5 = None;
            let mut num_exp_tile_columns_minus1 = 0u32;
            let mut num_exp_tile_rows_minus1 = 0u32;
            let mut tile_column_width_minus1 = Vec::new();
            let mut tile_row_height_minus1 = Vec::new();
            let mut loop_filter_across_tiles_enabled_flag = true;
            let mut rect_slice_flag = false;
            let mut single_slice_per_subpic_flag = false;
            let num_slices_in_pic_minus1 = 0u32;
            let mut loop_filter_across_slices_enabled_flag = true;
            if !no_pic_partition_flag {
                log2_ctu_size_minus5 = Some(r.u(2)?);
                let log2_ctu = log2_ctu_size_minus5.unwrap() + 5;
                if log2_ctu_size_minus5.unwrap() > 2 {
                    return Err(Error::Unsupported(
                        "pps_log2_ctu_size_minus5=3 (reserved) not implemented",
                    ));
                }
                num_exp_tile_columns_minus1 = r.ue()?;
                num_exp_tile_rows_minus1 = r.ue()?;
                let ctb_size = 1u32 << log2_ctu;
                let pic_w_ctbs = (pic_width_in_luma_samples + ctb_size - 1) / ctb_size;
                let pic_h_ctbs = (pic_height_in_luma_samples + ctb_size - 1) / ctb_size;
                if num_exp_tile_columns_minus1 >= pic_w_ctbs || num_exp_tile_rows_minus1 >= pic_h_ctbs {
                    return Err(Error::InvalidParameterSet(
                        "explicit tile count exceeds picture geometry",
                    ));
                }
                for _ in 0..=num_exp_tile_columns_minus1 {
                    tile_column_width_minus1.push(r.ue()?);
                }
                for _ in 0..=num_exp_tile_rows_minus1 {
                    tile_row_height_minus1.push(r.ue()?);
                }
                // Validate explicit tile widths against picture size
                // (clause 6.5.1 derivation happens in the decoder
                // layout; reject sums that cannot fit here).
                let sum_w: u64 = tile_column_width_minus1
                    .iter()
                    .take(num_exp_tile_columns_minus1 as usize)
                    .map(|&w| (w as u64) + 1)
                    .sum();
                let sum_h: u64 = tile_row_height_minus1
                    .iter()
                    .take(num_exp_tile_rows_minus1 as usize)
                    .map(|&w| (w as u64) + 1)
                    .sum();
                if sum_w > pic_w_ctbs as u64 || sum_h > pic_h_ctbs as u64 {
                    return Err(Error::InvalidParameterSet(
                        "explicit tile column/row widths exceed picture size in CTBs",
                    ));
                }
                // NumTilesInPic derivation (6.5.1) for the
                // loop-filter-across-tiles / rect-slice presence.
                let num_tile_cols = tile_boundaries(
                    pic_w_ctbs,
                    &tile_column_width_minus1,
                    num_exp_tile_columns_minus1,
                )?
                .len()
                - 1;
                let num_tile_rows = tile_boundaries(
                    pic_h_ctbs,
                    &tile_row_height_minus1,
                    num_exp_tile_rows_minus1,
                )?
                .len()
                - 1;
                let num_tiles_in_pic = num_tile_cols * num_tile_rows;
                if num_tiles_in_pic > 1 {
                    loop_filter_across_tiles_enabled_flag = r.flag()?;
                    rect_slice_flag = r.flag()?;
                }
                if rect_slice_flag {
                    single_slice_per_subpic_flag = r.flag()?;
                }
                if rect_slice_flag && !single_slice_per_subpic_flag {
                    return Err(Error::Unsupported(
                        "PPS rectangular slice partitioning with multiple slices per subpicture not implemented",
                    ));
                }
                if !rect_slice_flag
                    || single_slice_per_subpic_flag
                    || num_slices_in_pic_minus1 > 0
                {
                    loop_filter_across_slices_enabled_flag = r.flag()?;
                }
            }
            let cabac_init_present_flag = r.flag()?;
            let num_ref_idx_default_active_minus1 = [r.ue()?, r.ue()?];
            let rpl1_idx_present_flag = r.flag()?;
            let weighted_pred_flag = r.flag()?;
            let weighted_bipred_flag = r.flag()?;
            let ref_wraparound_enabled_flag = r.flag()?;
            let mut pic_width_minus_wraparound_offset = 0;
            if ref_wraparound_enabled_flag {
                pic_width_minus_wraparound_offset = r.ue()?;
            }
            let init_qp_minus26 = r.se()?;
            let cu_qp_delta_enabled_flag = r.flag()?;
            let chroma_tool_offsets_present_flag = r.flag()?;
            let (mut cb_qp_offset, mut cr_qp_offset, mut joint_qp_present, mut joint_qp_value) =
                (0, 0, false, 0);
            let (mut slice_chroma_qp_offsets_present_flag, mut cu_chroma_list_enabled) =
                (false, false);
            let (mut chroma_list_len, mut cb_list, mut cr_list, mut joint_list) =
                (0u32, Vec::new(), Vec::new(), Vec::new());
            if chroma_tool_offsets_present_flag {
                cb_qp_offset = r.se()?;
                cr_qp_offset = r.se()?;
                joint_qp_present = r.flag()?;
                if joint_qp_present {
                    joint_qp_value = r.se()?;
                }
                slice_chroma_qp_offsets_present_flag = r.flag()?;
                cu_chroma_list_enabled = r.flag()?;
                if cu_chroma_list_enabled {
                    chroma_list_len = r.ue()?;
                    for _ in 0..=chroma_list_len {
                        cb_list.push(r.se()?);
                        cr_list.push(r.se()?);
                        if joint_qp_present {
                            joint_list.push(r.se()?);
                        }
                    }
                }
            }
            let deblocking_filter_control_present_flag = r.flag()?;
            let (mut db_override, mut db_disabled, mut dbf_info_in_ph) = (false, false, false);
            let (mut luma_beta, mut luma_tc, mut cb_beta, mut cb_tc, mut cr_beta, mut cr_tc) =
                (0, 0, 0, 0, 0, 0);
            if deblocking_filter_control_present_flag {
                db_override = r.flag()?;
                db_disabled = r.flag()?;
                if !no_pic_partition_flag && db_override {
                    dbf_info_in_ph = r.flag()?;
                }
                if !db_disabled {
                    luma_beta = r.se()?;
                    luma_tc = r.se()?;
                    if chroma_tool_offsets_present_flag {
                        cb_beta = r.se()?;
                        cb_tc = r.se()?;
                        cr_beta = r.se()?;
                        cr_tc = r.se()?;
                    }
                }
            }
            let (mut rpl_info_in_ph, mut sao_info_in_ph, mut alf_info_in_ph, mut wp_info_in_ph, mut qp_delta_info_in_ph) =
                (false, false, false, false, false);
            if !no_pic_partition_flag {
                rpl_info_in_ph = r.flag()?;
                sao_info_in_ph = r.flag()?;
                alf_info_in_ph = r.flag()?;
                if (weighted_pred_flag || weighted_bipred_flag) && rpl_info_in_ph {
                    wp_info_in_ph = r.flag()?;
                }
                qp_delta_info_in_ph = r.flag()?;
            }
            let picture_header_extension_present_flag = r.flag()?;
            let slice_header_extension_present_flag = r.flag()?;
            let extension_flag = r.flag()?;
            if extension_flag {
                while r.more_rbsp_data() {
                    r.flag()?;
                }
            }
            let bits_consumed = r.bit_pos();
            trailing_bits(r)?;
            Ok(Pps {
                pic_parameter_set_id,
                seq_parameter_set_id,
                mixed_nalu_types_in_pic_flag,
                pic_width_in_luma_samples,
                pic_height_in_luma_samples,
                conformance_window_flag,
                conf_win_left_offset: conf_l,
                conf_win_right_offset: conf_r,
                conf_win_top_offset: conf_t,
                conf_win_bottom_offset: conf_b,
                scaling_window_explicit_signalling_flag,
                output_flag_present_flag,
                no_pic_partition_flag,
                subpic_id_mapping_present_flag,
                num_subpics_minus1,
                subpic_id_len_minus1,
                subpic_id,
                log2_ctu_size_minus5,
                num_exp_tile_columns_minus1,
                num_exp_tile_rows_minus1,
                tile_column_width_minus1,
                tile_row_height_minus1,
                loop_filter_across_tiles_enabled_flag,
                rect_slice_flag,
                single_slice_per_subpic_flag,
                num_slices_in_pic_minus1,
                loop_filter_across_slices_enabled_flag,
                cabac_init_present_flag,
                num_ref_idx_default_active_minus1,
                rpl1_idx_present_flag,
                weighted_pred_flag,
                weighted_bipred_flag,
                ref_wraparound_enabled_flag,
                pic_width_minus_wraparound_offset,
                init_qp_minus26,
                cu_qp_delta_enabled_flag,
                chroma_tool_offsets_present_flag,
                cb_qp_offset,
                cr_qp_offset,
                joint_cbcr_qp_offset_present_flag: joint_qp_present,
                joint_cbcr_qp_offset_value: joint_qp_value,
                slice_chroma_qp_offsets_present_flag,
                cu_chroma_qp_offset_list_enabled_flag: cu_chroma_list_enabled,
                chroma_qp_offset_list_len_minus1: chroma_list_len,
                cb_qp_offset_list: cb_list,
                cr_qp_offset_list: cr_list,
                joint_cbcr_qp_offset_list: joint_list,
                deblocking_filter_control_present_flag,
                deblocking_filter_override_enabled_flag: db_override,
                deblocking_filter_disabled_flag: db_disabled,
                dbf_info_in_ph_flag: dbf_info_in_ph,
                luma_beta_offset_div2: luma_beta,
                luma_tc_offset_div2: luma_tc,
                cb_beta_offset_div2: cb_beta,
                cb_tc_offset_div2: cb_tc,
                cr_beta_offset_div2: cr_beta,
                cr_tc_offset_div2: cr_tc,
                rpl_info_in_ph_flag: rpl_info_in_ph,
                sao_info_in_ph_flag: sao_info_in_ph,
                alf_info_in_ph_flag: alf_info_in_ph,
                wp_info_in_ph_flag: wp_info_in_ph,
                qp_delta_info_in_ph_flag: qp_delta_info_in_ph,
                picture_header_extension_present_flag,
                slice_header_extension_present_flag,
                extension_flag,
                trailing_syntax_parsed: true,
                bits_consumed,
            })
        })
    }

    pub fn cropped_width(&self, sps: &Sps) -> u32 {
        let sub_x = if sps.chroma_format_idc == 0 { 1 } else { 2 };
        self.pic_width_in_luma_samples.saturating_sub(
            self.conf_win_left_offset
                .saturating_add(self.conf_win_right_offset)
                .saturating_mul(sub_x),
        )
    }

    pub fn cropped_height(&self, sps: &Sps) -> u32 {
        let sub_y = if sps.chroma_format_idc == 1 { 2 } else { 1 };
        self.pic_height_in_luma_samples.saturating_sub(
            self.conf_win_top_offset
                .saturating_add(self.conf_win_bottom_offset)
                .saturating_mul(sub_y),
        )
    }
}

/// Tile boundaries in CTB units (clause 6.5.1): explicit widths for
/// indices `0..=num_exp_minus1`, uniform width from the last
/// explicit entry, remainder as final tile. Returns boundaries
/// including a leading 0 and trailing total.
pub fn tile_boundaries(
    total_ctbs: u32,
    explicit_minus1: &[u32],
    num_exp_minus1: u32,
) -> Result<Vec<u32>> {
    let mut bounds = vec![0u32];
    let mut remaining = total_ctbs as i64;
    for &w in explicit_minus1.iter().take(num_exp_minus1 as usize) {
        let width = (w as i64) + 1;
        remaining -= width;
        if remaining < 0 {
            return Err(Error::InvalidParameterSet(
                "tile column/row widths exceed picture size in CTBs",
            ));
        }
        bounds.push(bounds.last().unwrap() + width as u32);
    }
    let uniform = (explicit_minus1
        .get(num_exp_minus1 as usize)
        .copied()
        .unwrap_or(0) as i64)
        + 1;
    if uniform <= 0 {
        return Err(Error::InvalidParameterSet("tile width must be positive"));
    }
    while remaining >= uniform {
        bounds.push(bounds.last().unwrap() + uniform as u32);
        remaining -= uniform;
    }
    if remaining > 0 {
        bounds.push(bounds.last().unwrap() + remaining as u32);
    }
    Ok(bounds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oc_bitstream::BitWriter;

    fn nal(unit_type_header: [u8; 2], rbsp: &[u8]) -> Vec<u8> {
        let mut v = unit_type_header.to_vec();
        v.extend_from_slice(&crate::bitreader::rbsp_to_ebsp(rbsp));
        v
    }

    fn write_ptl(w: &mut BitWriter, max_sub: u32) {
        // profile_tier_level(1, max_sub): profile 1, tier 0, level 32,
        // frame_only 1, multilayer 0, gci_present 0, align, sublayer
        // flags (0), align, num_sub_profiles 0.
        w.u(1, 7);
        w.flag(false);
        w.u(32, 8);
        w.flag(true);
        w.flag(false);
        w.flag(false); // gci_present
        while w.bit_len() % 8 != 0 {
            w.flag(false);
        }
        for _ in 0..max_sub {
            w.flag(false);
        }
        while w.bit_len() % 8 != 0 {
            w.flag(false);
        }
        w.u(0, 8); // num_sub_profiles
    }

    #[test]
    fn parses_sps_full_no_partition() {
        let mut w = BitWriter::new();
        w.u(0, 4); // sps id
        w.u(0, 4); // vps id
        w.u(1, 3); // max_sublayers 1
        w.u(1, 2); // chroma 420
        w.u(2, 2); // log2_ctu 128
        w.flag(true); // ptl present
        write_ptl(&mut w, 1);
        w.flag(true); // gdr
        w.flag(true); // ref resampling
        w.flag(false); // res change allowed
        w.ue(128);
        w.ue(128);
        w.flag(false); // conformance
        w.flag(false); // subpic info
        w.ue(2); // bitdepth 10
        w.flag(false); // entropy sync
        w.flag(false); // entry points
        w.u(4, 4); // log2 poc lsb minus4
        w.flag(false); // poc msb cycle
        w.u(0, 2);
        w.u(0, 2); // extra bytes 0
        w.flag(false); // sublayer dpb
        w.ue(2);
        w.ue(1);
        w.ue(0); // dpb
        w.ue(0); // log2 min cb minus2
        w.flag(false); // partition override enabled
        w.ue(1);
        w.ue(3); // intra luma diffs
        w.ue(2);
        w.ue(2);
        w.flag(true); // dual tree
        w.ue(1);
        w.ue(3);
        w.ue(3);
        w.ue(2); // chroma intra
        w.ue(1);
        w.ue(3);
        w.ue(4);
        w.ue(3); // inter
        w.flag(true); // max luma transform 64
        w.flag(true); // transform skip
        w.ue(3);
        w.flag(false); // bdpcm
        w.flag(false); // mts
        w.flag(false); // lfnst
        w.flag(false); // joint cbcr
        w.flag(true); // same qp table
        w.se(-9);
        w.ue(2);
        w.ue(4); w.ue(2); w.ue(11); w.ue(7); w.ue(7); w.ue(3);
        w.flag(false); // sao
        w.flag(false); // alf
        w.flag(false); // lmcs
        w.flag(false); // weighted pred
        w.flag(false); // weighted bipred
        w.flag(false); // long term
        w.flag(false); // idr rpl
        w.flag(false); // rpl1 same
        w.ue(0); // num ref lists[0]
        w.ue(0); // num ref lists[1]
        w.flag(false); // ref wraparound
        w.flag(false); // temporal mvp
        w.flag(false); // amvr
        w.flag(false); // bdof
        w.flag(false); // smvd
        w.flag(false); // dmvr
        w.flag(false); // mmvd
        w.ue(0); // six minus merge
        w.flag(false); // sbt
        w.flag(false); // affine
        w.flag(false); // bcw
        w.flag(false); // ciip
        w.flag(false); // gpm (max merge 6 >= 2)
        w.ue(0); // log2 parallel merge -2
        w.flag(false); // isp
        w.flag(false); // mrl
        w.flag(false); // mip
        w.flag(false); // cclm
        w.flag(false); // chroma h colloc
        w.flag(false); // chroma v colloc
        w.flag(false); // palette
        w.ue(0); // min qp prime ts (transform skip on)
        w.flag(false); // ibc
        w.flag(false); // ladf
        w.flag(false); // explicit scaling
        w.flag(false); // dep quant
        w.flag(false); // sign hiding
        w.flag(false); // virtual boundaries
        w.flag(false); // timing hrd
        w.flag(false); // field seq
        w.flag(false); // vui
        w.flag(false); // extension
        let sps = Sps::parse_nal(&nal([0x00, 0x79], &w.finish_rbsp())).unwrap();
        assert_eq!(sps.pic_width_max_in_luma_samples, 128);
        assert_eq!(sps.pic_height_max_in_luma_samples, 128);
        assert_eq!(sps.bit_depth_luma(), 10);
        assert_eq!(sps.ctb_size(), 128);
        assert!(sps.qtbtt_dual_tree_intra_flag);
        assert!(sps.trailing_syntax_parsed);
        let ptl = sps.ptl.unwrap();
        assert_eq!(ptl.profile_idc, 1);
        assert_eq!(ptl.level_idc, 32);
    }

    #[test]
    fn parses_pps_full_no_partition() {
        let mut w = BitWriter::new();
        w.u(0, 6);
        w.u(0, 4);
        w.flag(false); // mixed nalu
        w.ue(128);
        w.ue(128);
        w.flag(false); // conformance
        w.flag(false); // scaling window
        w.flag(false); // output flag present
        w.flag(true); // no pic partition
        w.flag(false); // subpic id mapping
        w.flag(true); // cabac init present
        w.ue(0);
        w.ue(0); // num ref idx default
        w.flag(false); // rpl1 idx
        w.flag(false); // weighted pred
        w.flag(false); // weighted bipred
        w.flag(false); // wraparound
        w.se(-14); // init qp
        w.flag(false); // cu qp delta
        w.flag(false); // chroma tool offsets
        w.flag(true); // deblocking control present
        w.flag(false); // override enabled
        w.flag(true); // disabled
        w.flag(false); // ph extension
        w.flag(false); // sh extension
        w.flag(false); // extension
        let pps = Pps::parse_nal(&nal([0x00, 0x81], &w.finish_rbsp())).unwrap();
        assert_eq!(pps.pic_width_in_luma_samples, 128);
        assert!(pps.no_pic_partition_flag);
        assert_eq!(pps.init_qp_minus26, -14);
        assert!(pps.deblocking_filter_disabled_flag);
        assert!(pps.trailing_syntax_parsed);
    }

    #[test]
    fn tile_boundaries_uniform_and_remainder() {
        // 10 CTBs wide, explicit widths [3, uniform 3]: 3,3,3,1
        let b = tile_boundaries(10, &[2, 2], 1).unwrap();
        assert_eq!(b, vec![0, 3, 6, 9, 10]);
        // Explicit widths exceeding picture rejected.
        assert!(tile_boundaries(4, &[4, 0], 1).is_err());
    }

    #[test]
    fn rejects_implausible_sps_dims() {
        let mut w = BitWriter::new();
        w.u(0, 4);
        w.u(0, 4);
        w.u(0, 3);
        w.u(1, 2);
        w.u(2, 2);
        w.flag(false); // no ptl
        w.flag(false);
        w.flag(false);
        w.ue(1073741823);
        w.ue(128);
        assert!(matches!(
            Sps::parse_nal(&nal([0x00, 0x79], &w.finish_rbsp())),
            Err(Error::InvalidParameterSet(_))
        ));
    }
}
