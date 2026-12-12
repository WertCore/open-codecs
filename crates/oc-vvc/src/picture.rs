//! VVC picture header structure (H.266 7.3.2.8), parsed in full
//! against the active SPS/PPS, including reference picture lists
//! (7.3.9) and the weighted prediction table (7.3.8) when signalled.
//! Effective values for fields that are inferred when absent are
//! resolved per clause 7.4.11 semantics.

use crate::bitreader::{ebsp_to_rbsp, BitReader};
use crate::error::{Error, Result};
use crate::nal::{NalHeader, NAL_PH};
use crate::param::{parse_ref_pic_list_struct, Pps, RplStruct, Sps};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PredWeightTable {
    pub luma_log2_weight_denom: u32,
    pub delta_chroma_log2_weight_denom: i32,
    pub num_l0_weights: u32,
    pub num_l1_weights: u32,
    pub luma_weight_l0_flag: Vec<bool>,
    pub chroma_weight_l0_flag: Vec<bool>,
    pub delta_luma_weight_l0: Vec<i32>,
    pub luma_offset_l0: Vec<i32>,
    pub delta_chroma_weight_l0: Vec<[i32; 2]>,
    pub chroma_offset_l0: Vec<[i32; 2]>,
    pub luma_weight_l1_flag: Vec<bool>,
    pub chroma_weight_l1_flag: Vec<bool>,
    pub delta_luma_weight_l1: Vec<i32>,
    pub luma_offset_l1: Vec<i32>,
    pub delta_chroma_weight_l1: Vec<[i32; 2]>,
    pub chroma_offset_l1: Vec<[i32; 2]>,
}

/// Parses pred_weight_table() (7.3.8). `num_weights_l0/l1` are the
/// derived NumWeightsL0/L1 for the calling context (from the header
/// syntax when wp_info_in_ph, else NumRefIdxActive).
pub fn parse_pred_weight_table(
    r: &mut BitReader<'_>,
    sps: &Sps,
    pps: &Pps,
    num_weights_l0: u32,
    num_weights_l1: u32,
    num_ref_entries_l1: u32,
) -> Result<PredWeightTable> {
    let mut t = PredWeightTable::default();
    t.luma_log2_weight_denom = r.ue()?;
    if sps.chroma_format_idc != 0 {
        t.delta_chroma_log2_weight_denom = r.se()?;
    }
    if pps.wp_info_in_ph_flag {
        t.num_l0_weights = r.ue()?;
    } else {
        t.num_l0_weights = num_weights_l0;
    }
    let nl0 = t.num_l0_weights as usize;
    for _ in 0..nl0 {
        t.luma_weight_l0_flag.push(r.flag()?);
    }
    if sps.chroma_format_idc != 0 {
        for _ in 0..nl0 {
            t.chroma_weight_l0_flag.push(r.flag()?);
        }
    }
    for i in 0..nl0 {
        let (mut dw, mut off) = (0, 0);
        if t.luma_weight_l0_flag[i] {
            dw = r.se()?;
            off = r.se()?;
        }
        t.delta_luma_weight_l0.push(dw);
        t.luma_offset_l0.push(off);
        let mut cw = [0i32; 2];
        let mut co = [0i32; 2];
        if sps.chroma_format_idc != 0 && t.chroma_weight_l0_flag[i] {
            for j in 0..2 {
                cw[j] = r.se()?;
                co[j] = r.se()?;
            }
        }
        t.delta_chroma_weight_l0.push(cw);
        t.chroma_offset_l0.push(co);
    }
    if pps.weighted_bipred_flag && pps.wp_info_in_ph_flag && num_ref_entries_l1 > 0 {
        t.num_l1_weights = r.ue()?;
    } else {
        t.num_l1_weights = num_weights_l1;
    }
    let nl1 = t.num_l1_weights as usize;
    for _ in 0..nl1 {
        t.luma_weight_l1_flag.push(r.flag()?);
    }
    if sps.chroma_format_idc != 0 {
        for _ in 0..nl1 {
            t.chroma_weight_l1_flag.push(r.flag()?);
        }
    }
    for i in 0..nl1 {
        let (mut dw, mut off) = (0, 0);
        if t.luma_weight_l1_flag[i] {
            dw = r.se()?;
            off = r.se()?;
        }
        t.delta_luma_weight_l1.push(dw);
        t.luma_offset_l1.push(off);
        let (mut cw, mut co) = ([0i32; 2], [0i32; 2]);
        if sps.chroma_format_idc != 0 && t.chroma_weight_l1_flag[i] {
            for j in 0..2 {
                cw[j] = r.se()?;
                co[j] = r.se()?;
            }
        }
        t.delta_chroma_weight_l1.push(cw);
        t.chroma_offset_l1.push(co);
    }
    Ok(t)
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RefPicLists {
    /// Effective index into the SPS lists, or sps_num_ref_pic_lists[i]
    /// when the struct was signalled in the header.
    pub rpls_idx: [u32; 2],
    pub structs: [Vec<RplStruct>; 2],
    pub ltrp_poc_lsb_lt: [Vec<u32>; 2],
    pub delta_poc_msb_cycle_present_flag: [Vec<bool>; 2],
    pub delta_poc_msb_cycle_lt: [Vec<u32>; 2],
}

/// Parses ref_pic_lists() (7.3.9) against the SPS lists.
pub fn parse_ref_pic_lists(r: &mut BitReader<'_>, sps: &Sps, pps: &Pps) -> Result<RefPicLists> {
    let mut out = RefPicLists::default();
    let mut rpl_sps_flags = [false; 2];
    let mut rpl_idxs = [0u32; 2];
    for i in 0..2usize {
        let rpl_sps_flag;
        if sps.num_ref_pic_lists[i] > 0
            && (i == 0 || (i == 1 && pps.rpl1_idx_present_flag))
        {
            rpl_sps_flag = r.flag()?;
        } else if sps.num_ref_pic_lists[i] == 0 {
            rpl_sps_flag = false;
        } else {
            // i == 1, num > 0, rpl1_idx not present: inferred from list 0.
            rpl_sps_flag = rpl_sps_flags[0];
        }
        rpl_sps_flags[i] = rpl_sps_flag;
        let rpls_idx;
        if rpl_sps_flag {
            let mut idx = 0u32;
            if sps.num_ref_pic_lists[i] > 1 {
                if i == 0 || (i == 1 && pps.rpl1_idx_present_flag) {
                    let nbits = ceil_log2(sps.num_ref_pic_lists[i]);
                    idx = r.u(nbits)?;
                } else {
                    idx = rpl_idxs[0];
                }
            }
            rpl_idxs[i] = idx;
            rpls_idx = idx;
            if (idx as usize) >= sps.ref_pic_lists[i].len() {
                return Err(Error::InvalidParameterSet(
                    "rpl_idx out of range for SPS reference picture lists",
                ));
            }
            out.structs[i] = vec![sps.ref_pic_lists[i][idx as usize].clone()];
        } else {
            out.structs[i] = vec![parse_ref_pic_list_struct(
                r,
                sps.long_term_ref_pics_flag,
                sps.inter_layer_prediction_enabled_flag,
                sps.weighted_pred_flag || sps.weighted_bipred_flag,
                sps.log2_max_pic_order_cnt_lsb(),
                i,
                sps.num_ref_pic_lists[i] as usize,
                sps.num_ref_pic_lists[i],
            )?];
            rpls_idx = sps.num_ref_pic_lists[i];
        }
        out.rpls_idx[i] = rpls_idx;
        let st = &out.structs[i][0];
        for _j in 0..st.num_ltrp_entries {
            if st.ltrp_in_header_flag {
                out.ltrp_poc_lsb_lt[i].push(r.u(sps.log2_max_pic_order_cnt_lsb())?);
            }
            let present = r.flag()?;
            out.delta_poc_msb_cycle_present_flag[i].push(present);
            if present {
                out.delta_poc_msb_cycle_lt[i].push(r.ue()?);
            } else {
                out.delta_poc_msb_cycle_lt[i].push(0);
            }
        }
    }
    Ok(out)
}

fn ceil_log2(n: u32) -> u32 {
    if n <= 1 {
        0
    } else {
        32 - (n - 1).leading_zeros()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PictureHeader {
    pub gdr_or_irap_pic_flag: bool,
    pub non_ref_pic_flag: bool,
    pub gdr_pic_flag: bool,
    pub inter_slice_allowed_flag: bool,
    pub intra_slice_allowed_flag: bool,
    pub pic_parameter_set_id: u32,
    pub pic_order_cnt_lsb: u32,
    pub recovery_poc_cnt: Option<u32>,
    pub alf_enabled_flag: bool,
    pub num_alf_aps_ids_luma: u32,
    pub alf_aps_id_luma: Vec<u8>,
    pub alf_cb_enabled_flag: bool,
    pub alf_cr_enabled_flag: bool,
    pub alf_aps_id_chroma: u8,
    pub alf_cc_cb_enabled_flag: bool,
    pub alf_cc_cb_aps_id: u8,
    pub alf_cc_cr_enabled_flag: bool,
    pub alf_cc_cr_aps_id: u8,
    pub lmcs_enabled_flag: bool,
    pub lmcs_aps_id: u8,
    pub chroma_residual_scale_flag: bool,
    pub explicit_scaling_list_enabled_flag: bool,
    pub scaling_list_aps_id: u8,
    pub pic_output_flag: Option<bool>,
    pub ref_pic_lists: Option<RefPicLists>,
    pub partition_constraints_override_flag: bool,
    // Effective partition constraint values (SPS defaults unless overridden).
    pub log2_diff_min_qt_min_cb_intra_slice_luma: u32,
    pub max_mtt_hierarchy_depth_intra_slice_luma: u32,
    pub log2_diff_max_bt_min_qt_intra_slice_luma: u32,
    pub log2_diff_max_tt_min_qt_intra_slice_luma: u32,
    pub log2_diff_min_qt_min_cb_intra_slice_chroma: u32,
    pub max_mtt_hierarchy_depth_intra_slice_chroma: u32,
    pub log2_diff_max_bt_min_qt_intra_slice_chroma: u32,
    pub log2_diff_max_tt_min_qt_intra_slice_chroma: u32,
    pub log2_diff_min_qt_min_cb_inter_slice: u32,
    pub max_mtt_hierarchy_depth_inter_slice: u32,
    pub log2_diff_max_bt_min_qt_inter_slice: u32,
    pub log2_diff_max_tt_min_qt_inter_slice: u32,
    pub cu_qp_delta_subdiv_intra_slice: u32,
    pub cu_chroma_qp_offset_subdiv_intra_slice: u32,
    pub cu_qp_delta_subdiv_inter_slice: u32,
    pub cu_chroma_qp_offset_subdiv_inter_slice: u32,
    pub temporal_mvp_enabled_flag: bool,
    pub collocated_from_l0_flag: bool,
    pub collocated_ref_idx: u32,
    pub mmvd_fullpel_only_flag: bool,
    pub mvd_l1_zero_flag: bool,
    pub bdof_disabled_flag: bool,
    pub dmvr_disabled_flag: bool,
    pub prof_disabled_flag: bool,
    pub pred_weight_table: Option<PredWeightTable>,
    pub qp_delta: Option<i32>,
    pub joint_cbcr_sign_flag: bool,
    pub sao_luma_enabled_flag: bool,
    pub sao_chroma_enabled_flag: bool,
    pub deblocking_params_present_flag: bool,
    pub deblocking_filter_disabled_flag: bool,
    pub luma_beta_offset_div2: i32,
    pub luma_tc_offset_div2: i32,
    pub cb_beta_offset_div2: i32,
    pub cb_tc_offset_div2: i32,
    pub cr_beta_offset_div2: i32,
    pub cr_tc_offset_div2: i32,
    pub trailing_syntax_parsed: bool,
    pub bits_consumed: usize,
}

impl PictureHeader {
    /// Parses picture_header_structure() (7.3.2.8) from a reader
    /// positioned at its start, against the active SPS/PPS.
    pub fn parse(r: &mut BitReader<'_>, sps: &Sps, pps: &Pps) -> Result<Self> {
        let gdr_or_irap_pic_flag = r.flag()?;
        let non_ref_pic_flag = r.flag()?;
        let mut gdr_pic_flag = false;
        if gdr_or_irap_pic_flag {
            gdr_pic_flag = r.flag()?;
        }
        let inter_slice_allowed_flag = r.flag()?;
        let intra_slice_allowed_flag = if inter_slice_allowed_flag {
            r.flag()?
        } else {
            true // inferred 1 when not present (7.4.11)
        };
        let pic_parameter_set_id = r.ue()?;
        let pic_order_cnt_lsb = r.u(sps.log2_max_pic_order_cnt_lsb())?;
        let recovery_poc_cnt = if gdr_pic_flag {
            Some(r.ue()?)
        } else {
            None
        };
        for _ in 0..sps.num_extra_ph_bits {
            r.flag()?;
        }
        if sps.poc_msb_cycle_flag {
            let present = r.flag()?;
            if present {
                r.u(sps.poc_msb_cycle_len_minus1 + 1)?;
            }
        }
        let mut ph = PictureHeader {
            gdr_or_irap_pic_flag,
            non_ref_pic_flag,
            gdr_pic_flag,
            inter_slice_allowed_flag,
            intra_slice_allowed_flag,
            pic_parameter_set_id,
            pic_order_cnt_lsb,
            recovery_poc_cnt,
            alf_enabled_flag: false,
            num_alf_aps_ids_luma: 0,
            alf_aps_id_luma: Vec::new(),
            alf_cb_enabled_flag: false,
            alf_cr_enabled_flag: false,
            alf_aps_id_chroma: 0,
            alf_cc_cb_enabled_flag: false,
            alf_cc_cb_aps_id: 0,
            alf_cc_cr_enabled_flag: false,
            alf_cc_cr_aps_id: 0,
            lmcs_enabled_flag: false,
            lmcs_aps_id: 0,
            chroma_residual_scale_flag: false,
            explicit_scaling_list_enabled_flag: false,
            scaling_list_aps_id: 0,
            pic_output_flag: None,
            ref_pic_lists: None,
            partition_constraints_override_flag: false,
            log2_diff_min_qt_min_cb_intra_slice_luma: sps
                .log2_diff_min_qt_min_cb_intra_slice_luma,
            max_mtt_hierarchy_depth_intra_slice_luma: sps
                .max_mtt_hierarchy_depth_intra_slice_luma,
            log2_diff_max_bt_min_qt_intra_slice_luma: sps
                .log2_diff_max_bt_min_qt_intra_slice_luma,
            log2_diff_max_tt_min_qt_intra_slice_luma: sps
                .log2_diff_max_tt_min_qt_intra_slice_luma,
            log2_diff_min_qt_min_cb_intra_slice_chroma: sps
                .log2_diff_min_qt_min_cb_intra_slice_chroma,
            max_mtt_hierarchy_depth_intra_slice_chroma: sps
                .max_mtt_hierarchy_depth_intra_slice_chroma,
            log2_diff_max_bt_min_qt_intra_slice_chroma: sps
                .log2_diff_max_bt_min_qt_intra_slice_chroma,
            log2_diff_max_tt_min_qt_intra_slice_chroma: sps
                .log2_diff_max_tt_min_qt_intra_slice_chroma,
            log2_diff_min_qt_min_cb_inter_slice: sps.log2_diff_min_qt_min_cb_inter_slice,
            max_mtt_hierarchy_depth_inter_slice: sps.max_mtt_hierarchy_depth_inter_slice,
            log2_diff_max_bt_min_qt_inter_slice: sps.log2_diff_max_bt_min_qt_inter_slice,
            log2_diff_max_tt_min_qt_inter_slice: sps.log2_diff_max_tt_min_qt_inter_slice,
            cu_qp_delta_subdiv_intra_slice: 0,
            cu_chroma_qp_offset_subdiv_intra_slice: 0,
            cu_qp_delta_subdiv_inter_slice: 0,
            cu_chroma_qp_offset_subdiv_inter_slice: 0,
            temporal_mvp_enabled_flag: false,
            collocated_from_l0_flag: true,
            collocated_ref_idx: 0,
            mmvd_fullpel_only_flag: false,
            mvd_l1_zero_flag: true,
            bdof_disabled_flag: !sps.bdof_enabled_flag,
            dmvr_disabled_flag: !sps.dmvr_enabled_flag,
            prof_disabled_flag: !sps.affine_prof_enabled_flag,
            pred_weight_table: None,
            qp_delta: None,
            joint_cbcr_sign_flag: false,
            sao_luma_enabled_flag: false,
            sao_chroma_enabled_flag: false,
            deblocking_params_present_flag: false,
            deblocking_filter_disabled_flag: pps.deblocking_filter_disabled_flag,
            luma_beta_offset_div2: pps.luma_beta_offset_div2,
            luma_tc_offset_div2: pps.luma_tc_offset_div2,
            cb_beta_offset_div2: pps.cb_beta_offset_div2,
            cb_tc_offset_div2: pps.cb_tc_offset_div2,
            cr_beta_offset_div2: pps.cr_beta_offset_div2,
            cr_tc_offset_div2: pps.cr_tc_offset_div2,
            trailing_syntax_parsed: true,
            bits_consumed: 0,
        };
        if sps.alf_enabled_flag && pps.alf_info_in_ph_flag {
            ph.alf_enabled_flag = r.flag()?;
            if ph.alf_enabled_flag {
                ph.num_alf_aps_ids_luma = r.u(3)?;
                for _ in 0..ph.num_alf_aps_ids_luma {
                    ph.alf_aps_id_luma.push(r.u(3)? as u8);
                }
                if sps.chroma_format_idc != 0 {
                    ph.alf_cb_enabled_flag = r.flag()?;
                    ph.alf_cr_enabled_flag = r.flag()?;
                }
                if ph.alf_cb_enabled_flag || ph.alf_cr_enabled_flag {
                    ph.alf_aps_id_chroma = r.u(3)? as u8;
                }
                if sps.ccalf_enabled_flag {
                    ph.alf_cc_cb_enabled_flag = r.flag()?;
                    if ph.alf_cc_cb_enabled_flag {
                        ph.alf_cc_cb_aps_id = r.u(3)? as u8;
                    }
                    ph.alf_cc_cr_enabled_flag = r.flag()?;
                    if ph.alf_cc_cr_enabled_flag {
                        ph.alf_cc_cr_aps_id = r.u(3)? as u8;
                    }
                }
            }
        }
        if sps.lmcs_enabled_flag {
            ph.lmcs_enabled_flag = r.flag()?;
            if ph.lmcs_enabled_flag {
                ph.lmcs_aps_id = r.u(2)? as u8;
                if sps.chroma_format_idc != 0 {
                    ph.chroma_residual_scale_flag = r.flag()?;
                }
            }
        }
        if sps.explicit_scaling_list_enabled_flag {
            ph.explicit_scaling_list_enabled_flag = r.flag()?;
            if ph.explicit_scaling_list_enabled_flag {
                ph.scaling_list_aps_id = r.u(3)? as u8;
            }
        }
        if sps.virtual_boundaries_enabled_flag && !sps.virtual_boundaries_present_flag {
            let present = r.flag()?;
            if present {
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
        if pps.output_flag_present_flag && !non_ref_pic_flag {
            ph.pic_output_flag = Some(r.flag()?);
        }
        if pps.rpl_info_in_ph_flag {
            ph.ref_pic_lists = Some(parse_ref_pic_lists(r, sps, pps)?);
        }
        if sps.partition_constraints_override_enabled_flag {
            ph.partition_constraints_override_flag = r.flag()?;
        }
        if intra_slice_allowed_flag {
            if ph.partition_constraints_override_flag {
                ph.log2_diff_min_qt_min_cb_intra_slice_luma = r.ue()?;
                ph.max_mtt_hierarchy_depth_intra_slice_luma = r.ue()?;
                if ph.max_mtt_hierarchy_depth_intra_slice_luma != 0 {
                    ph.log2_diff_max_bt_min_qt_intra_slice_luma = r.ue()?;
                    ph.log2_diff_max_tt_min_qt_intra_slice_luma = r.ue()?;
                }
                if sps.qtbtt_dual_tree_intra_flag {
                    ph.log2_diff_min_qt_min_cb_intra_slice_chroma = r.ue()?;
                    ph.max_mtt_hierarchy_depth_intra_slice_chroma = r.ue()?;
                    if ph.max_mtt_hierarchy_depth_intra_slice_chroma != 0 {
                        ph.log2_diff_max_bt_min_qt_intra_slice_chroma = r.ue()?;
                        ph.log2_diff_max_tt_min_qt_intra_slice_chroma = r.ue()?;
                    }
                }
            }
            if pps.cu_qp_delta_enabled_flag {
                ph.cu_qp_delta_subdiv_intra_slice = r.ue()?;
            }
            if pps.cu_chroma_qp_offset_list_enabled_flag {
                ph.cu_chroma_qp_offset_subdiv_intra_slice = r.ue()?;
            }
        }
        if inter_slice_allowed_flag {
            if ph.partition_constraints_override_flag {
                ph.log2_diff_min_qt_min_cb_inter_slice = r.ue()?;
                ph.max_mtt_hierarchy_depth_inter_slice = r.ue()?;
                if ph.max_mtt_hierarchy_depth_inter_slice != 0 {
                    ph.log2_diff_max_bt_min_qt_inter_slice = r.ue()?;
                    ph.log2_diff_max_tt_min_qt_inter_slice = r.ue()?;
                }
            }
            if pps.cu_qp_delta_enabled_flag {
                ph.cu_qp_delta_subdiv_inter_slice = r.ue()?;
            }
            if pps.cu_chroma_qp_offset_list_enabled_flag {
                ph.cu_chroma_qp_offset_subdiv_inter_slice = r.ue()?;
            }
            if sps.temporal_mvp_enabled_flag {
                ph.temporal_mvp_enabled_flag = r.flag()?;
                if ph.temporal_mvp_enabled_flag && pps.rpl_info_in_ph_flag {
                    let lists = ph.ref_pic_lists.as_ref().unwrap();
                    let n1 = num_ref_entries(&lists.structs[1][0]);
                    let mut from_l0 = true;
                    if n1 > 0 {
                        from_l0 = r.flag()?;
                        ph.collocated_from_l0_flag = from_l0;
                    }
                    let n0 = num_ref_entries(&lists.structs[0][0]);
                    if (from_l0 && n0 > 1) || (!from_l0 && n1 > 1) {
                        ph.collocated_ref_idx = r.ue()?;
                    }
                }
            }
            if sps.mmvd_fullpel_only_enabled_flag {
                ph.mmvd_fullpel_only_flag = r.flag()?;
            }
            let mut presence = false;
            if !pps.rpl_info_in_ph_flag {
                presence = true;
            } else if let Some(lists) = &ph.ref_pic_lists {
                if num_ref_entries(&lists.structs[1][0]) > 0 {
                    presence = true;
                }
            }
            if presence {
                ph.mvd_l1_zero_flag = r.flag()?;
                if sps.bdof_control_present_in_ph_flag {
                    ph.bdof_disabled_flag = r.flag()?;
                }
                if sps.dmvr_control_present_in_ph_flag {
                    ph.dmvr_disabled_flag = r.flag()?;
                }
            }
            if sps.prof_control_present_in_ph_flag {
                ph.prof_disabled_flag = r.flag()?;
            }
            if (pps.weighted_pred_flag || pps.weighted_bipred_flag) && pps.wp_info_in_ph_flag {
                let (n0e, n1e) = match &ph.ref_pic_lists {
                    Some(lists) => (
                        num_ref_entries(&lists.structs[0][0]),
                        num_ref_entries(&lists.structs[1][0]),
                    ),
                    None => (0, 0),
                };
                ph.pred_weight_table = Some(parse_pred_weight_table(r, sps, pps, n0e, n1e, n1e)?);
            }
        }
        if pps.qp_delta_info_in_ph_flag {
            ph.qp_delta = Some(r.se()?);
        }
        if sps.joint_cbcr_enabled_flag {
            ph.joint_cbcr_sign_flag = r.flag()?;
        }
        if sps.sao_enabled_flag && pps.sao_info_in_ph_flag {
            ph.sao_luma_enabled_flag = r.flag()?;
            if sps.chroma_format_idc != 0 {
                ph.sao_chroma_enabled_flag = r.flag()?;
            }
        }
        if pps.dbf_info_in_ph_flag {
            ph.deblocking_params_present_flag = r.flag()?;
            if ph.deblocking_params_present_flag {
                if !pps.deblocking_filter_disabled_flag {
                    ph.deblocking_filter_disabled_flag = r.flag()?;
                } else {
                    ph.deblocking_filter_disabled_flag = false;
                }
                if !ph.deblocking_filter_disabled_flag {
                    ph.luma_beta_offset_div2 = r.se()?;
                    ph.luma_tc_offset_div2 = r.se()?;
                    if pps.chroma_tool_offsets_present_flag {
                        ph.cb_beta_offset_div2 = r.se()?;
                        ph.cb_tc_offset_div2 = r.se()?;
                        ph.cr_beta_offset_div2 = r.se()?;
                        ph.cr_tc_offset_div2 = r.se()?;
                    }
                }
            } else if !(pps.deblocking_filter_disabled_flag
                && ph.deblocking_params_present_flag)
            {
                ph.deblocking_filter_disabled_flag = pps.deblocking_filter_disabled_flag;
            }
        }
        if pps.picture_header_extension_present_flag {
            let len = r.ue()?;
            for _ in 0..len {
                r.u(8)?;
            }
        }
        ph.bits_consumed = r.bit_pos();
        Ok(ph)
    }

    pub fn parse_nal_with(
        nal: &[u8],
        sps: &Sps,
        pps: &Pps,
    ) -> Result<Self> {
        let header = NalHeader::parse(nal)?;
        if header.nuh_unit_type != NAL_PH {
            return Err(Error::InvalidParameterSet(
                "unexpected NAL unit type for picture header",
            ));
        }
        let rbsp = ebsp_to_rbsp(&nal[2..]);
        let mut r = BitReader::new(&rbsp);
        Self::parse(&mut r, sps, pps)
    }

    /// Peeks the leading fields up to ph_pic_parameter_set_id (used
    /// to select SPS/PPS for a standalone PH NAL). Returns
    /// (pps_id, bit_pos_after_pps_id).
    pub fn peek_pps_id(nal: &[u8]) -> Result<(u32, usize)> {
        let header = NalHeader::parse(nal)?;
        if header.nuh_unit_type != NAL_PH {
            return Err(Error::InvalidParameterSet(
                "unexpected NAL unit type for picture header",
            ));
        }
        let rbsp = ebsp_to_rbsp(&nal[2..]);
        let mut r = BitReader::new(&rbsp);
        let gdr_or_irap = r.flag()?;
        r.flag()?; // non_ref
        if gdr_or_irap {
            r.flag()?; // gdr_pic
        }
        let inter_allowed = r.flag()?;
        if inter_allowed {
            r.flag()?; // intra_allowed
        }
        let pps_id = r.ue()?;
        Ok((pps_id, r.bit_pos()))
    }
}

fn num_ref_entries(st: &RplStruct) -> u32 {
    st.num_ref_entries
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitreader::BitWriter;
    use crate::param::Sps;

    fn minimal_sps_pps() -> (Sps, Pps) {
        // Build via the same writers used in param tests would be
        // long; instead construct structs directly with defaults
        // relevant to PH parsing.
        let sps = Sps {
            seq_parameter_set_id: 0,
            video_parameter_set_id: 0,
            max_sublayers_minus1: 1,
            chroma_format_idc: 1,
            separate_colour_plane_flag: false,
            log2_ctu_size_minus5: 2,
            ptl_dpb_hrd_params_present_flag: false,
            ptl: None,
            gdr_enabled_flag: false,
            ref_pic_resampling_enabled_flag: false,
            pic_width_max_in_luma_samples: 128,
            pic_height_max_in_luma_samples: 128,
            conformance_window_flag: false,
            conf_win_left_offset: 0,
            conf_win_right_offset: 0,
            conf_win_top_offset: 0,
            conf_win_bottom_offset: 0,
            subpic_info_present_flag: false,
            num_subpics_minus1: 0,
            subpic_independent_subpics_flag: false,
            subpic_same_size_flag: false,
            subpic_ctu_top_left_x: Vec::new(),
            subpic_ctu_top_left_y: Vec::new(),
            subpic_width_minus1: Vec::new(),
            subpic_height_minus1: Vec::new(),
            subpic_treated_as_pic_flag: Vec::new(),
            subpic_loop_filter_across_subpic_enabled_flag: Vec::new(),
            subpic_id_len_minus1: 0,
            subpic_id_mapping_explicitly_signalled_flag: false,
            subpic_id_mapping_present_flag: false,
            subpic_id: Vec::new(),
            bitdepth_minus8: 2,
            entropy_coding_sync_enabled_flag: false,
            entry_point_offsets_present_flag: false,
            log2_max_pic_order_cnt_lsb_minus4: 4,
            poc_msb_cycle_flag: false,
            poc_msb_cycle_len_minus1: 0,
            num_extra_ph_bytes: 0,
            num_extra_ph_bits: 0,
            num_extra_sh_bytes: 0,
            num_extra_sh_bits: 0,
            dpb: Vec::new(),
            sublayer_dpb_params_flag: false,
            log2_min_luma_coding_block_size_minus2: 0,
            partition_constraints_override_enabled_flag: false,
            log2_diff_min_qt_min_cb_intra_slice_luma: 1,
            max_mtt_hierarchy_depth_intra_slice_luma: 3,
            log2_diff_max_bt_min_qt_intra_slice_luma: 2,
            log2_diff_max_tt_min_qt_intra_slice_luma: 2,
            qtbtt_dual_tree_intra_flag: true,
            log2_diff_min_qt_min_cb_intra_slice_chroma: 1,
            max_mtt_hierarchy_depth_intra_slice_chroma: 3,
            log2_diff_max_bt_min_qt_intra_slice_chroma: 3,
            log2_diff_max_tt_min_qt_intra_slice_chroma: 2,
            log2_diff_min_qt_min_cb_inter_slice: 1,
            max_mtt_hierarchy_depth_inter_slice: 3,
            log2_diff_max_bt_min_qt_inter_slice: 4,
            log2_diff_max_tt_min_qt_inter_slice: 3,
            max_luma_transform_size_64_flag: true,
            transform_skip_enabled_flag: true,
            log2_transform_skip_max_size_minus2: 3,
            bdpcm_enabled_flag: false,
            mts_enabled_flag: false,
            explicit_mts_intra_enabled_flag: false,
            explicit_mts_inter_enabled_flag: false,
            lfnst_enabled_flag: false,
            joint_cbcr_enabled_flag: false,
            same_qp_table_for_chroma_flag: true,
            qp_tables: Vec::new(),
            sao_enabled_flag: false,
            alf_enabled_flag: false,
            ccalf_enabled_flag: false,
            lmcs_enabled_flag: false,
            weighted_pred_flag: false,
            weighted_bipred_flag: false,
            long_term_ref_pics_flag: false,
            inter_layer_prediction_enabled_flag: false,
            idr_rpl_present_flag: false,
            rpl1_same_as_rpl0_flag: false,
            num_ref_pic_lists: [0, 0],
            ref_pic_lists: [Vec::new(), Vec::new()],
            ref_wraparound_enabled_flag: false,
            temporal_mvp_enabled_flag: false,
            sbtmvp_enabled_flag: false,
            amvr_enabled_flag: false,
            bdof_enabled_flag: false,
            bdof_control_present_in_ph_flag: false,
            smvd_enabled_flag: false,
            dmvr_enabled_flag: false,
            dmvr_control_present_in_ph_flag: false,
            mmvd_enabled_flag: false,
            mmvd_fullpel_only_enabled_flag: false,
            six_minus_max_num_merge_cand: 0,
            sbt_enabled_flag: false,
            affine_enabled_flag: false,
            five_minus_max_num_subblock_merge_cand: 0,
            affine_6param_enabled_flag: false,
            affine_amvr_enabled_flag: false,
            affine_prof_enabled_flag: false,
            prof_control_present_in_ph_flag: false,
            bcw_enabled_flag: false,
            ciip_enabled_flag: false,
            gpm_enabled_flag: false,
            max_num_merge_cand_minus_max_num_gpm_cand: 0,
            log2_parallel_merge_level_minus2: 0,
            isp_enabled_flag: false,
            mrl_enabled_flag: false,
            mip_enabled_flag: false,
            cclm_enabled_flag: false,
            chroma_horizontal_collocated_flag: false,
            chroma_vertical_collocated_flag: false,
            palette_enabled_flag: false,
            act_enabled_flag: false,
            min_qp_prime_ts: 0,
            ibc_enabled_flag: false,
            six_minus_max_num_ibc_merge_cand: 0,
            ladf_enabled_flag: false,
            explicit_scaling_list_enabled_flag: false,
            scaling_matrix_for_lfnst_disabled_flag: false,
            scaling_matrix_for_alternative_colour_space_disabled_flag: false,
            dep_quant_enabled_flag: false,
            sign_data_hiding_enabled_flag: false,
            virtual_boundaries_enabled_flag: false,
            virtual_boundaries_present_flag: false,
            timing_hrd_params_present_flag: false,
            field_seq_flag: false,
            vui_parameters_present_flag: false,
            extension_flag: false,
            extended_precision_flag: false,
            ts_residual_coding_rice_present_in_sh_flag: false,
            rrc_rice_extension_flag: false,
            persistent_rice_adaptation_enabled_flag: false,
            reverse_last_sig_coeff_enabled_flag: false,
            trailing_syntax_parsed: true,
            bits_consumed: 0,
        };
        let pps = Pps {
            pic_parameter_set_id: 0,
            seq_parameter_set_id: 0,
            mixed_nalu_types_in_pic_flag: false,
            pic_width_in_luma_samples: 128,
            pic_height_in_luma_samples: 128,
            conformance_window_flag: false,
            conf_win_left_offset: 0,
            conf_win_right_offset: 0,
            conf_win_top_offset: 0,
            conf_win_bottom_offset: 0,
            scaling_window_explicit_signalling_flag: false,
            output_flag_present_flag: false,
            no_pic_partition_flag: true,
            subpic_id_mapping_present_flag: false,
            num_subpics_minus1: 0,
            subpic_id_len_minus1: 0,
            subpic_id: Vec::new(),
            log2_ctu_size_minus5: None,
            num_exp_tile_columns_minus1: 0,
            num_exp_tile_rows_minus1: 0,
            tile_column_width_minus1: Vec::new(),
            tile_row_height_minus1: Vec::new(),
            loop_filter_across_tiles_enabled_flag: true,
            rect_slice_flag: false,
            single_slice_per_subpic_flag: false,
            num_slices_in_pic_minus1: 0,
            loop_filter_across_slices_enabled_flag: true,
            cabac_init_present_flag: false,
            num_ref_idx_default_active_minus1: [0, 0],
            rpl1_idx_present_flag: false,
            weighted_pred_flag: false,
            weighted_bipred_flag: false,
            ref_wraparound_enabled_flag: false,
            pic_width_minus_wraparound_offset: 0,
            init_qp_minus26: 0,
            cu_qp_delta_enabled_flag: false,
            chroma_tool_offsets_present_flag: false,
            cb_qp_offset: 0,
            cr_qp_offset: 0,
            joint_cbcr_qp_offset_present_flag: false,
            joint_cbcr_qp_offset_value: 0,
            slice_chroma_qp_offsets_present_flag: false,
            cu_chroma_qp_offset_list_enabled_flag: false,
            chroma_qp_offset_list_len_minus1: 0,
            cb_qp_offset_list: Vec::new(),
            cr_qp_offset_list: Vec::new(),
            joint_cbcr_qp_offset_list: Vec::new(),
            deblocking_filter_control_present_flag: false,
            deblocking_filter_override_enabled_flag: false,
            deblocking_filter_disabled_flag: false,
            dbf_info_in_ph_flag: false,
            luma_beta_offset_div2: 0,
            luma_tc_offset_div2: 0,
            cb_beta_offset_div2: 0,
            cb_tc_offset_div2: 0,
            cr_beta_offset_div2: 0,
            cr_tc_offset_div2: 0,
            rpl_info_in_ph_flag: false,
            sao_info_in_ph_flag: false,
            alf_info_in_ph_flag: false,
            wp_info_in_ph_flag: false,
            qp_delta_info_in_ph_flag: false,
            picture_header_extension_present_flag: false,
            slice_header_extension_present_flag: false,
            extension_flag: false,
            trailing_syntax_parsed: true,
            bits_consumed: 0,
        };
        (sps, pps)
    }

    #[test]
    fn parses_irap_ph_prefix() {
        let (sps, pps) = minimal_sps_pps();
        let mut w = BitWriter::new();
        w.flag(true); // gdr_or_irap
        w.flag(false); // non_ref
        w.flag(false); // gdr_pic
        w.flag(false); // inter allowed (intra inferred 1)
        w.ue(0); // pps id
        w.u(0, 8); // poc lsb
        let mut nal = vec![0x00, 0x99];
        nal.extend_from_slice(&w.finish_rbsp());
        let ph = PictureHeader::parse_nal_with(&nal, &sps, &pps).unwrap();
        assert!(ph.gdr_or_irap_pic_flag);
        assert!(!ph.inter_slice_allowed_flag);
        assert!(ph.intra_slice_allowed_flag);
        assert_eq!(ph.pic_parameter_set_id, 0);
        assert!(ph.trailing_syntax_parsed);
    }
}
