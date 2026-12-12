//! VVC slice header (H.266 7.3.3), parsed in full against the
//! active SPS/PPS/PH and picture tile layout, with effective
//! (post-inference) values for the loop-filter, QP and residual
//! coding flags resolved per clause 7.4.13 semantics.
//!
//! Multi-tile slice addressing is rejected by name immediately
//! after `sh_slice_address` is read, at the syntax point where the
//! tiling is signalled.

use crate::bitreader::{ebsp_to_rbsp, BitReader};
use crate::error::{Error, Result};
use crate::nal::NalHeader;
use crate::param::{Pps, Sps};
use crate::picture::{PictureHeader, PredWeightTable, RefPicLists};

/// Tile layout inputs needed to parse slice headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceLayout {
    pub num_tiles_in_pic: u32,
    pub num_tile_columns: u32,
    pub num_tile_rows: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceHeader {
    pub picture_header_in_slice_header_flag: bool,
    pub pic_parameter_set_id: u32,
    pub subpic_id: Option<u32>,
    pub slice_address: u32,
    pub slice_type: u32,
    pub no_output_of_prior_pics_flag: Option<bool>,
    // ALF (effective)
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
    pub lmcs_used_flag: bool,
    pub explicit_scaling_list_used_flag: bool,
    pub ref_pic_lists: Option<RefPicLists>,
    pub num_ref_idx_active: [u32; 2],
    pub cabac_init_flag: bool,
    pub collocated_from_l0_flag: bool,
    pub collocated_ref_idx: u32,
    pub pred_weight_table: Option<PredWeightTable>,
    pub qp_delta: i32,
    pub slice_qp_y: i32,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    pub joint_cbcr_qp_offset: i32,
    pub cu_chroma_qp_offset_enabled_flag: bool,
    pub sao_luma_used_flag: bool,
    pub sao_chroma_used_flag: bool,
    pub deblocking_params_present_flag: bool,
    pub deblocking_filter_disabled_flag: bool,
    pub luma_beta_offset_div2: i32,
    pub luma_tc_offset_div2: i32,
    pub cb_beta_offset_div2: i32,
    pub cb_tc_offset_div2: i32,
    pub cr_beta_offset_div2: i32,
    pub cr_tc_offset_div2: i32,
    pub dep_quant_used_flag: bool,
    pub sign_data_hiding_used_flag: bool,
    pub ts_residual_coding_disabled_flag: bool,
    pub ts_residual_coding_rice_idx_minus1: u32,
    pub reverse_last_sig_coeff_flag: bool,
    pub trailing_syntax_parsed: bool,
    pub bits_consumed: usize,
}

fn ceil_log2(n: u32) -> u32 {
    if n <= 1 {
        0
    } else {
        32 - (n - 1).leading_zeros()
    }
}

/// Peek at a VCL NAL: returns Some(pps_id) when the slice header
/// carries an inline picture header, None when it relies on a
/// preceding PH NAL.
pub fn peek_inline_pps_id(nal: &[u8]) -> Result<Option<u32>> {
    let _header = NalHeader::parse(nal)?;
    let rbsp = ebsp_to_rbsp(&nal[2..]);
    let mut r = BitReader::new(&rbsp);
    let in_slice = r.flag()?;
    if !in_slice {
        return Ok(None);
    }
    let gdr_or_irap = r.flag()?;
    r.flag()?;
    if gdr_or_irap {
        r.flag()?;
    }
    let inter_allowed = r.flag()?;
    if inter_allowed {
        r.flag()?;
    }
    Ok(Some(r.ue()?))
}

impl SliceHeader {
    /// Parses slice_header() (7.3.3) from a reader at its start.
    /// `stored_ph` is the most recent standalone PH, required when
    /// the slice header has no inline picture header.
    pub fn parse(
        r: &mut BitReader<'_>,
        sps: &Sps,
        pps: &Pps,
        stored_ph: Option<&PictureHeader>,
        nal_type: u8,
        layout: &SliceLayout,
    ) -> Result<Self> {
        let picture_header_in_slice_header_flag = r.flag()?;
        let ph_owned: Option<PictureHeader>;
        let ph: &PictureHeader = if picture_header_in_slice_header_flag {
            ph_owned = Some(PictureHeader::parse(r, sps, pps)?);
            ph_owned.as_ref().unwrap()
        } else {
            match stored_ph {
                Some(ph) => ph,
                None => {
                    return Err(Error::InvalidParameterSet(
                        "slice without picture header and no stored PH",
                    ))
                }
            }
        };
        let pic_parameter_set_id = ph.pic_parameter_set_id;
        let subpic_id = if sps.subpic_info_present_flag {
            Some(r.u(sps.subpic_id_len_minus1 + 1)?)
        } else {
            None
        };
        // sh_slice_address: present for multi-tile (non-rect) or
        // multi-slice-per-subpicture (rect, already rejected in PPS
        // parse for the multi-slice case).
        let mut slice_address = 0u32;
        let addr_present = !pps.rect_slice_flag && layout.num_tiles_in_pic > 1;
        if addr_present {
            let nbits = ceil_log2(layout.num_tiles_in_pic);
            slice_address = r.u(nbits)?;
            return Err(Error::Unsupported(
                "multi-tile picture partitioning (multiple tiles per picture) not implemented",
            ));
        }
        for _ in 0..sps.num_extra_sh_bits {
            r.flag()?;
        }
        let slice_type = if ph.inter_slice_allowed_flag {
            r.ue()?
        } else {
            2
        };
        if slice_type > 2 {
            return Err(Error::InvalidParameterSet("sh_slice_type > 2"));
        }
        let no_output_of_prior_pics_flag = if matches!(nal_type, 7 | 8 | 9 | 10) {
            Some(r.flag()?)
        } else {
            None
        };
        // ALF block
        let mut alf_enabled_flag = ph.alf_enabled_flag;
        let mut num_alf_aps_ids_luma = ph.num_alf_aps_ids_luma;
        let mut alf_aps_id_luma = ph.alf_aps_id_luma.clone();
        let mut alf_cb_enabled_flag = ph.alf_cb_enabled_flag;
        let mut alf_cr_enabled_flag = ph.alf_cr_enabled_flag;
        let mut alf_aps_id_chroma = ph.alf_aps_id_chroma;
        let mut alf_cc_cb_enabled_flag = ph.alf_cc_cb_enabled_flag;
        let mut alf_cc_cb_aps_id = ph.alf_cc_cb_aps_id;
        let mut alf_cc_cr_enabled_flag = ph.alf_cc_cr_enabled_flag;
        let mut alf_cc_cr_aps_id = ph.alf_cc_cr_aps_id;
        if sps.alf_enabled_flag && !pps.alf_info_in_ph_flag {
            alf_enabled_flag = r.flag()?;
            if alf_enabled_flag {
                num_alf_aps_ids_luma = r.u(3)?;
                alf_aps_id_luma = Vec::new();
                for _ in 0..num_alf_aps_ids_luma {
                    alf_aps_id_luma.push(r.u(3)? as u8);
                }
                if sps.chroma_format_idc != 0 {
                    alf_cb_enabled_flag = r.flag()?;
                    alf_cr_enabled_flag = r.flag()?;
                }
                if alf_cb_enabled_flag || alf_cr_enabled_flag {
                    alf_aps_id_chroma = r.u(3)? as u8;
                }
                if sps.ccalf_enabled_flag {
                    alf_cc_cb_enabled_flag = r.flag()?;
                    if alf_cc_cb_enabled_flag {
                        alf_cc_cb_aps_id = r.u(3)? as u8;
                    }
                    alf_cc_cr_enabled_flag = r.flag()?;
                    if alf_cc_cr_enabled_flag {
                        alf_cc_cr_aps_id = r.u(3)? as u8;
                    }
                }
            }
        }
        let lmcs_used_flag = if ph.lmcs_enabled_flag && !picture_header_in_slice_header_flag {
            r.flag()?
        } else if picture_header_in_slice_header_flag {
            ph.lmcs_enabled_flag
        } else {
            false
        };
        let explicit_scaling_list_used_flag = if ph.explicit_scaling_list_enabled_flag
            && !picture_header_in_slice_header_flag
        {
            r.flag()?
        } else if picture_header_in_slice_header_flag {
            ph.explicit_scaling_list_enabled_flag
        } else {
            false
        };
        // Reference picture lists in the slice header.
        let mut ref_pic_lists: Option<RefPicLists> = ph.ref_pic_lists.clone();
        let sps_rpl_for_header = !pps.rpl_info_in_ph_flag
            && ((nal_type != 7 && nal_type != 8) || sps.idr_rpl_present_flag);
        if sps_rpl_for_header {
            ref_pic_lists = Some(crate::picture::parse_ref_pic_lists(r, sps, pps)?);
        }
        // NumRefIdxActive derivation (Eq. 139) needs the effective
        // RPL entry counts.
        let (n_entries0, n_entries1) = match &ref_pic_lists {
            Some(lists) => (
                lists.structs[0][0].num_ref_entries,
                lists.structs[1][0].num_ref_entries,
            ),
            None => (0, 0),
        };
        let mut num_ref_idx_active = [0u32; 2];
        let mut sh_num_ref_idx_active_override = true;
        let mut sh_num_ref_idx_active_minus1 = [0u32; 2];
        if (slice_type != 2 && n_entries0 > 1) || (slice_type == 0 && n_entries1 > 1) {
            sh_num_ref_idx_active_override = r.flag()?;
            if sh_num_ref_idx_active_override {
                for i in 0..(if slice_type == 0 { 2 } else { 1 }) {
                    let entries = if i == 0 { n_entries0 } else { n_entries1 };
                    if entries > 1 {
                        sh_num_ref_idx_active_minus1[i] = r.ue()?;
                    }
                }
            }
        }
        for i in 0..2 {
            if slice_type == 0 || (slice_type == 1 && i == 0) {
                if sh_num_ref_idx_active_override {
                    num_ref_idx_active[i] = sh_num_ref_idx_active_minus1[i] + 1;
                } else {
                    let default = pps.num_ref_idx_default_active_minus1[i] + 1;
                    let entries = if i == 0 { n_entries0 } else { n_entries1 };
                    num_ref_idx_active[i] = default.min(entries);
                }
            } else {
                num_ref_idx_active[i] = 0;
            }
        }
        let mut cabac_init_flag = false;
        let mut collocated_from_l0_flag = true;
        let mut collocated_ref_idx = 0u32;
        let mut pred_weight_table = None;
        if slice_type != 2 {
            if pps.cabac_init_present_flag {
                cabac_init_flag = r.flag()?;
            }
            if ph.temporal_mvp_enabled_flag && !pps.rpl_info_in_ph_flag {
                if slice_type == 0 {
                    collocated_from_l0_flag = r.flag()?;
                }
                let collocated_list =
                    if slice_type == 1 || collocated_from_l0_flag { 0 } else { 1 };
                if num_ref_idx_active[collocated_list] > 1 {
                    collocated_ref_idx = r.ue()?;
                }
            }
            if !pps.wp_info_in_ph_flag
                && ((pps.weighted_pred_flag && slice_type == 1)
                    || (pps.weighted_bipred_flag && slice_type == 0))
            {
                pred_weight_table = Some(crate::picture::parse_pred_weight_table(
                    r,
                    sps,
                    pps,
                    num_ref_idx_active[0],
                    num_ref_idx_active[1],
                    n_entries1,
                )?);
            }
        }
        let qp_delta = if !pps.qp_delta_info_in_ph_flag {
            r.se()?
        } else {
            ph.qp_delta.unwrap_or(0)
        };
        let slice_qp_y = 26 + pps.init_qp_minus26 + qp_delta;
        let (mut cb_qp_offset, mut cr_qp_offset, mut joint_qp_offset) = (0, 0, 0);
        if pps.slice_chroma_qp_offsets_present_flag {
            cb_qp_offset = r.se()?;
            cr_qp_offset = r.se()?;
            if sps.joint_cbcr_enabled_flag {
                joint_qp_offset = r.se()?;
            }
        }
        let cu_chroma_qp_offset_enabled_flag = if pps.cu_chroma_qp_offset_list_enabled_flag {
            r.flag()?
        } else {
            false
        };
        let (mut sao_luma_used_flag, mut sao_chroma_used_flag) =
            (ph.sao_luma_enabled_flag, ph.sao_chroma_enabled_flag);
        if sps.sao_enabled_flag && !pps.sao_info_in_ph_flag {
            sao_luma_used_flag = r.flag()?;
            if sps.chroma_format_idc != 0 {
                sao_chroma_used_flag = r.flag()?;
            }
        }
        let mut deblocking_params_present_flag = false;
        let mut deblocking_filter_disabled_flag = ph.deblocking_filter_disabled_flag;
        let (mut luma_beta, mut luma_tc, mut cb_beta, mut cb_tc, mut cr_beta, mut cr_tc) = (
            ph.luma_beta_offset_div2,
            ph.luma_tc_offset_div2,
            ph.cb_beta_offset_div2,
            ph.cb_tc_offset_div2,
            ph.cr_beta_offset_div2,
            ph.cr_tc_offset_div2,
        );
        if pps.deblocking_filter_override_enabled_flag && !pps.dbf_info_in_ph_flag {
            deblocking_params_present_flag = r.flag()?;
        }
        if deblocking_params_present_flag {
            if !pps.deblocking_filter_disabled_flag {
                deblocking_filter_disabled_flag = r.flag()?;
            } else {
                deblocking_filter_disabled_flag = false;
            }
            if !deblocking_filter_disabled_flag {
                luma_beta = r.se()?;
                luma_tc = r.se()?;
                if pps.chroma_tool_offsets_present_flag {
                    cb_beta = r.se()?;
                    cb_tc = r.se()?;
                    cr_beta = r.se()?;
                    cr_tc = r.se()?;
                }
            }
        } else if !(pps.deblocking_filter_disabled_flag && deblocking_params_present_flag) {
            deblocking_filter_disabled_flag = ph.deblocking_filter_disabled_flag;
        }
        let dep_quant_used_flag = if sps.dep_quant_enabled_flag {
            r.flag()?
        } else {
            false
        };
        let sign_data_hiding_used_flag =
            if sps.sign_data_hiding_enabled_flag && !dep_quant_used_flag {
                r.flag()?
            } else {
                false
            };
        let ts_residual_coding_disabled_flag = if sps.transform_skip_enabled_flag
            && !dep_quant_used_flag
            && !sign_data_hiding_used_flag
        {
            r.flag()?
        } else {
            false
        };
        let ts_residual_coding_rice_idx_minus1 =
            if !ts_residual_coding_disabled_flag && sps.ts_residual_coding_rice_present_in_sh_flag {
                r.u(3)?
            } else {
                0
            };
        let reverse_last_sig_coeff_flag = if sps.reverse_last_sig_coeff_enabled_flag {
            r.flag()?
        } else {
            false
        };
        if pps.slice_header_extension_present_flag {
            let len = r.ue()?;
            for _ in 0..len {
                r.u(8)?;
            }
        }
        // Entry points: NumEntryPoints == 0 for the single-tile
        // scope (multi-tile rejected above).
        // byte_alignment()
        let align_one = r.bit()?;
        if align_one != 1 {
            return Err(Error::Decode("slice header byte_alignment_bit_equal_to_one is 0"));
        }
        while r.bit_pos() % 8 != 0 {
            if r.bit()? != 0 {
                return Err(Error::Decode("slice header byte_alignment_bit_equal_to_zero is 1"));
            }
        }
        let _ = (cabac_init_flag, collocated_ref_idx, collocated_from_l0_flag);
        Ok(SliceHeader {
            picture_header_in_slice_header_flag,
            pic_parameter_set_id,
            subpic_id,
            slice_address,
            slice_type,
            no_output_of_prior_pics_flag,
            alf_enabled_flag,
            num_alf_aps_ids_luma,
            alf_aps_id_luma,
            alf_cb_enabled_flag,
            alf_cr_enabled_flag,
            alf_aps_id_chroma,
            alf_cc_cb_enabled_flag,
            alf_cc_cb_aps_id,
            alf_cc_cr_enabled_flag,
            alf_cc_cr_aps_id,
            lmcs_used_flag,
            explicit_scaling_list_used_flag,
            ref_pic_lists,
            num_ref_idx_active,
            cabac_init_flag,
            collocated_from_l0_flag,
            collocated_ref_idx,
            pred_weight_table,
            qp_delta,
            slice_qp_y,
            cb_qp_offset,
            cr_qp_offset,
            joint_cbcr_qp_offset: joint_qp_offset,
            cu_chroma_qp_offset_enabled_flag,
            sao_luma_used_flag,
            sao_chroma_used_flag,
            deblocking_params_present_flag,
            deblocking_filter_disabled_flag,
            luma_beta_offset_div2: luma_beta,
            luma_tc_offset_div2: luma_tc,
            cb_beta_offset_div2: cb_beta,
            cb_tc_offset_div2: cb_tc,
            cr_beta_offset_div2: cr_beta,
            cr_tc_offset_div2: cr_tc,
            dep_quant_used_flag,
            sign_data_hiding_used_flag,
            ts_residual_coding_disabled_flag,
            ts_residual_coding_rice_idx_minus1,
            reverse_last_sig_coeff_flag,
            trailing_syntax_parsed: true,
            bits_consumed: r.bit_pos(),
        })
    }

    /// Parses the slice header of a VCL NAL given resolved SPS/PPS
    /// and an optional stored PH. Returns the header and the parsed
    /// inline PH when one was present.
    pub fn parse_nal_with(
        nal: &[u8],
        sps: &Sps,
        pps: &Pps,
        stored_ph: Option<&PictureHeader>,
        layout: &SliceLayout,
    ) -> Result<(Self, Option<PictureHeader>)> {
        let header = NalHeader::parse(nal)?;
        let rbsp = ebsp_to_rbsp(&nal[2..]);
        let mut r = BitReader::new(&rbsp);
        // Peek inline PH for return value by re-parsing from the
        // inline position when present (cheap; headers are small).
        let sh = Self::parse(&mut r, sps, pps, stored_ph, header.nuh_unit_type, layout)?;
        let inline_ph = if sh.picture_header_in_slice_header_flag {
            let mut r2 = BitReader::new(&rbsp);
            let _ = r2.flag()?;
            Some(PictureHeader::parse(&mut r2, sps, pps)?)
        } else {
            None
        };
        Ok((sh, inline_ph))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitreader::BitWriter;
    use crate::param::{Pps, Sps};
    use crate::picture::PictureHeader;

    // Minimal SPS/PPS are built in picture::tests helpers; here we
    // only test the inline-PH peek against hand-built bits.
    #[test]
    fn peek_inline_pps_id_both_cases() {
        // Inline PH: sh flag 1, gdr_or_irap 1, non_ref 0, gdr_pic 0,
        // inter_allowed 0, pps ue(0).
        let mut w = BitWriter::new();
        w.flag(true);
        w.flag(true);
        w.flag(false);
        w.flag(false);
        w.flag(false);
        w.ue(0);
        let mut nal = vec![0x00, 0x41];
        nal.extend_from_slice(&w.finish_rbsp());
        assert_eq!(peek_inline_pps_id(&nal).unwrap(), Some(0));
        // Separate PH: first flag 0.
        let mut w = BitWriter::new();
        w.flag(false);
        let mut nal = vec![0x00, 0x01];
        nal.extend_from_slice(&w.finish_rbsp());
        assert_eq!(peek_inline_pps_id(&nal).unwrap(), None);
    }
}
