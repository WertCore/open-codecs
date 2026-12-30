//! Full slice segment header parsing (ITU-T H.265 clause 7.3.6.1).

use crate::bitreader::{ebsp_to_rbsp, BitReader};
use crate::error::{Error, Result};
use crate::nal::NalHeader;
use crate::param::{parse_st_ref_pic_set, Pps, ShortTermRps, Sps};
use crate::slice::SliceType;

#[derive(Debug, Clone, Default)]
pub struct LongTermRef {
    pub poc_lsb: u32,
    pub used: bool,
    /// `delta_poc_msb_present_flag`: without it the picture is identified by
    /// the low bits of its order count alone.
    pub msb_present: bool,
    /// DeltaPocMsbCycleLt (7-52), already accumulated over the entries.
    pub delta_poc_msb_cycle: u32,
}

/// Weighted prediction parameters of clause 7.3.6.3, with the defaults of
/// 8.5.3.3.4 already filled in for every active reference index.
/// Flagged entries are stored as *derived* values (7.4.7.3): weights
/// are the signalled offsets from the default `(1 << denom)` added
/// back (libx265 signals -65 at denom 7 for a 0.5 gain: effective
/// 63/128), and offsets are scaled by `1 << (bd - 8)` and clipped to
/// the spec range (chroma offsets additionally subtract the
/// signalled weight scaled by `1 << ((bd - 1) - chroma_denom)`).
/// Verified bit-exact against libx265 weighted streams (fade and
/// bothfade patterns, differing-0 vs FFmpeg/libde265).
#[derive(Debug, Clone)]
pub struct PredWeight {
    pub luma_log2_weight_denom: u32,
    pub delta_chroma_log2_weight_denom: i32,
    /// `(weight, offset)` of every reference index, per list.
    pub luma: [Vec<(i32, i32)>; 2],
    /// `(weight, offset)` of the Cb and Cr components, per list.
    pub chroma: [Vec<[(i32, i32); 2]>; 2],
}

impl Default for PredWeight {
    fn default() -> Self {
        PredWeight {
            luma_log2_weight_denom: 0,
            delta_chroma_log2_weight_denom: 0,
            luma: [Vec::new(), Vec::new()],
            chroma: [Vec::new(), Vec::new()],
        }
    }
}

#[derive(Debug, Clone)]
pub struct SliceHeader {
    pub nal_unit_type: u8,
    pub first_slice_segment: bool,
    pub dependent: bool,
    pub segment_address: u32,
    pub pps_id: u32,
    pub slice_type: SliceType,
    pub no_output_of_prior_pics: bool,
    pub pic_output_flag: bool,
    pub colour_plane_id: u32,
    pub poc_lsb: u32,
    pub short_term_rps: Option<ShortTermRps>,
    pub long_term_refs: Vec<LongTermRef>,
    pub temporal_mvp: bool,
    pub sao_luma: bool,
    pub sao_chroma: bool,
    pub num_ref_idx_l0: u32,
    pub num_ref_idx_l1: u32,
    pub list_modification_l0: Vec<u32>,
    pub list_modification_l1: Vec<u32>,
    pub mvd_l1_zero: bool,
    pub cabac_init_flag: bool,
    pub collocated_from_l0: bool,
    pub collocated_ref_idx: u32,
    pub pred_weight: Option<PredWeight>,
    pub max_num_merge_cand: u32,
    pub slice_qp_delta: i32,
    pub slice_cb_qp_offset: i32,
    pub slice_cr_qp_offset: i32,
    pub cu_chroma_qp_offset_enabled: bool,
    pub deblocking_override: bool,
    pub deblocking_disabled: bool,
    pub beta_offset_div2: i32,
    pub tc_offset_div2: i32,
    pub loop_filter_across_slices: bool,
    pub num_entry_point_offsets: u32,
    pub entry_point_offsets: Vec<u32>,
    pub header_byte_offset: usize,
}

fn ceil_log2(value: u32) -> u32 {
    if value <= 1 {
        0
    } else {
        32 - (value - 1).leading_zeros()
    }
}

impl SliceHeader {
    /// Parses everything after the NAL unit header. The bit position where the
    /// slice data (CABAC) begins is returned in header_byte_offset.
    pub fn parse(
        nal: &[u8],
        sps: &Sps,
        pps: &Pps,
        pic_size_in_ctbs: u32,
    ) -> Result<SliceHeader> {
        Self::parse_rbsp(&ebsp_to_rbsp(nal), sps, pps, pic_size_in_ctbs)
    }

    /// [`SliceHeader::parse`] for a NAL unit without emulation prevention.
    pub fn parse_rbsp(
        rbsp: &[u8],
        sps: &Sps,
        pps: &Pps,
        pic_size_in_ctbs: u32,
    ) -> Result<SliceHeader> {
        let header = NalHeader::parse(rbsp).ok_or(Error::UnexpectedEof)?;
        let nal_type = header.nal_unit_type;
        let mut r = BitReader::new(rbsp);
        r.skip(16)?;

        let mut h = SliceHeader {
            nal_unit_type: nal_type,
            first_slice_segment: r.flag()?,
            dependent: false,
            segment_address: 0,
            pps_id: 0,
            slice_type: SliceType::I,
            no_output_of_prior_pics: false,
            pic_output_flag: true,
            colour_plane_id: 0,
            poc_lsb: 0,
            short_term_rps: None,
            long_term_refs: Vec::new(),
            temporal_mvp: false,
            sao_luma: false,
            sao_chroma: false,
            num_ref_idx_l0: 0,
            num_ref_idx_l1: 0,
            list_modification_l0: Vec::new(),
            list_modification_l1: Vec::new(),
            mvd_l1_zero: false,
            cabac_init_flag: false,
            collocated_from_l0: true,
            collocated_ref_idx: 0,
            pred_weight: None,
            max_num_merge_cand: 5,
            slice_qp_delta: 0,
            slice_cb_qp_offset: 0,
            slice_cr_qp_offset: 0,
            cu_chroma_qp_offset_enabled: false,
            deblocking_override: false,
            deblocking_disabled: false,
            beta_offset_div2: 0,
            tc_offset_div2: 0,
            loop_filter_across_slices: true,
            num_entry_point_offsets: 0,
            entry_point_offsets: Vec::new(),
            header_byte_offset: 0,
        };

        let irap = crate::nal::is_irap(nal_type);
        if irap {
            h.no_output_of_prior_pics = r.flag()?;
        }
        h.pps_id = r.ue()?;

        if !h.first_slice_segment {
            if pps.dependent_slice_segments_enabled {
                h.dependent = r.flag()?;
            }
            h.segment_address = r.u(ceil_log2(pic_size_in_ctbs))?;
            if h.dependent {
                // The entry points, the extension and the alignment follow
                // the address even here (7.3.6.1).
                h.parse_tail(&mut r, pps)?;
                return Ok(h);
            }
        }

        for _ in 0..pps.num_extra_slice_header_bits {
            r.skip(1)?;
        }
        h.slice_type = SliceType::from_code(r.ue()?);
        if pps.output_flag_present {
            h.pic_output_flag = r.flag()?;
        }
        if sps.separate_colour_plane {
            h.colour_plane_id = r.u(2)?;
        }

        if !crate::nal::is_idr(nal_type) {
            h.poc_lsb = r.u(sps.log2_max_poc_lsb)?;
            let st_rps_sps_flag = r.flag()?;
            if !st_rps_sps_flag {
                let index = sps.num_short_term_ref_pic_sets as usize;
                h.short_term_rps = Some(parse_st_ref_pic_set(
                    &mut r,
                    index,
                    sps.num_short_term_ref_pic_sets,
                    sps.log2_max_poc_lsb,
                    &sps.st_rps,
                )?);
            } else if sps.num_short_term_ref_pic_sets > 1 {
                let idx = r.u(ceil_log2(sps.num_short_term_ref_pic_sets))?;
                let idx = idx.min(sps.num_short_term_ref_pic_sets - 1) as usize;
                h.short_term_rps = sps.st_rps.get(idx).cloned();
            } else if sps.num_short_term_ref_pic_sets == 1 {
                h.short_term_rps = sps.st_rps.first().cloned();
            }

            if sps.long_term_ref_pics_present {
                // H.265 7.3.6.1: num_long_term_sps is always present when long
                // term references are enabled, even with no entries in the SPS,
                // and only num_long_term_pics counts what follows.
                let num_long_term_sps = if sps.num_long_term_ref_pics_sps > 0 {
                    r.ue()?
                } else {
                    0
                };
                let num_long_term = r.ue()?;
                let lt_bits = ceil_log2(sps.num_long_term_ref_pics_sps);
                if num_long_term_sps > 32 || num_long_term > 32 {
                    return Err(Error::Decode("too many long term reference pictures"));
                }
                for i in 0..(num_long_term_sps + num_long_term) {
                    let mut lt = LongTermRef::default();
                    if i < num_long_term_sps {
                        let idx = r.u(lt_bits)? as usize;
                        if let (Some(poc), Some(used)) = (
                            sps.lt_ref_pic_poc_lsb.get(idx),
                            sps.lt_ref_pic_used.get(idx),
                        ) {
                            lt.poc_lsb = *poc;
                            lt.used = *used;
                        }
                    } else {
                        lt.poc_lsb = r.u(sps.log2_max_poc_lsb)?;
                        lt.used = r.flag()?;
                    }
                    lt.msb_present = r.flag()?;
                    if lt.msb_present {
                        lt.delta_poc_msb_cycle = r.ue()?;
                    }
                    // The cycles are coded as differences, separately for the
                    // entries from the SPS and for the ones coded here.
                    if i != 0 && i != num_long_term_sps {
                        let previous = h.long_term_refs[i as usize - 1].delta_poc_msb_cycle;
                        lt.delta_poc_msb_cycle = lt.delta_poc_msb_cycle.wrapping_add(previous);
                    }
                    h.long_term_refs.push(lt);
                }
            }

            if sps.temporal_mvp_enabled {
                h.temporal_mvp = r.flag()?;
            }
        }

        if sps.sao_enabled {
            h.sao_luma = r.flag()?;
            // Chroma SAO is coded for every format with a chroma component.
            if sps.chroma_format_idc != 0 {
                h.sao_chroma = r.flag()?;
            }
        }

        if crate::trace::enabled("OC_SLICE") {
            eprintln!(
                "header pps {} type {:?} poc {} rps_sets {}",
                h.pps_id, h.slice_type, h.poc_lsb, sps.num_short_term_ref_pic_sets
            );
        }
        // H.265 7.3.6.1: the reference index, list modification, weighted
        // prediction and merge candidate syntax is only present for P and B
        // slices, never for I slices (including IRAP pictures).
        if h.slice_type != SliceType::I {
            let mut num_ref_l0 = pps.num_ref_idx_l0_default_active;
            let mut num_ref_l1 = pps.num_ref_idx_l1_default_active;
            if r.flag()? {
                num_ref_l0 = r.ue()?.saturating_add(1);
                if h.slice_type == SliceType::B {
                    num_ref_l1 = r.ue()?.saturating_add(1);
                }
            }
            if num_ref_l0 > 15 || num_ref_l1 > 15 {
                return Err(Error::Decode("too many active reference pictures"));
            }
            h.num_ref_idx_l0 = num_ref_l0;
            h.num_ref_idx_l1 = num_ref_l1;

            // H.265 7.3.6.1: list modification is only coded when more than one
            // picture is available; with a single reference the flag is absent.
            let num_poc_total_curr = h
                .short_term_rps
                .as_ref()
                .map(|set| {
                    set.used_s0.iter().filter(|u| **u).count()
                        + set.used_s1.iter().filter(|u| **u).count()
                })
                .unwrap_or(0)
                + h.long_term_refs.iter().filter(|lt| lt.used).count();
            if pps.lists_modification_present && num_poc_total_curr > 1 {
                let l0_flag = r.flag()?;
                if l0_flag {
                    let bits = ceil_log2(num_poc_total_curr as u32);
                    for _ in 0..num_ref_l0 {
                        h.list_modification_l0.push(r.u(bits)?);
                    }
                }
                if h.slice_type == SliceType::B {
                    let l1_flag = r.flag()?;
                    if l1_flag {
                        let bits = ceil_log2(num_poc_total_curr as u32);
                        for _ in 0..num_ref_l1 {
                            h.list_modification_l1.push(r.u(bits)?);
                        }
                    }
                }
            }
            if h.slice_type == SliceType::B {
                h.mvd_l1_zero = r.flag()?;
            }
            if pps.cabac_init_present {
                h.cabac_init_flag = r.flag()?;
            }
            if h.temporal_mvp {
                if h.slice_type == SliceType::B {
                    h.collocated_from_l0 = r.flag()?;
                }
                if h.collocated_from_l0 {
                    if num_ref_l0 > 1 {
                        h.collocated_ref_idx = r.ue()?;
                    }
                } else if num_ref_l1 > 1 {
                    h.collocated_ref_idx = r.ue()?;
                }
            }
            if (pps.weighted_pred && h.slice_type == SliceType::P)
                || (pps.weighted_bipred && h.slice_type == SliceType::B)
            {
                // ChromaArrayType (7.4.2.1): 0 when monochrome or
                // separate colour planes, else chroma_format_idc.
                let chroma_array_type = if sps.separate_colour_plane {
                    0
                } else {
                    sps.chroma_format_idc
                };
                h.pred_weight = Some(parse_pred_weight_table(
                    &mut r,
                    h.slice_type,
                    num_ref_l0,
                    num_ref_l1,
                    chroma_array_type,
                    sps,
                )?);
            }
            h.max_num_merge_cand = 5u32.saturating_sub(r.ue()?);
            if h.max_num_merge_cand == 0 {
                // 7.4.7.1: five_minus_max_num_merge_cand must leave at
                // least one candidate, so zero names a malformed stream.
                return Err(Error::Decode("max_num_merge_cand is zero"));
            }
        }

        h.slice_qp_delta = r.se()?;
        if pps.slice_chroma_qp_offsets_present {
            h.slice_cb_qp_offset = r.se()?;
            h.slice_cr_qp_offset = r.se()?;
        }
        if pps.chroma_qp_offset_list_enabled {
            h.cu_chroma_qp_offset_enabled = r.flag()?;
        }
        h.deblocking_disabled = pps.deblocking_filter_disabled;
        h.beta_offset_div2 = pps.beta_offset_div2;
        h.tc_offset_div2 = pps.tc_offset_div2;
        if pps.deblocking_filter_control_present {
            if pps.deblocking_filter_override_enabled {
                h.deblocking_override = r.flag()?;
            }
            if h.deblocking_override {
                h.deblocking_disabled = r.flag()?;
                if !h.deblocking_disabled {
                    h.beta_offset_div2 = r.se()?;
                    h.tc_offset_div2 = r.se()?;
                }
            }
        }
        // The loop filter flag is coded whenever the PPS enables filtering
        // across slices and a filter is active, even when the PPS carries no
        // deblocking filter control syntax.
        if pps.loop_filter_across_slices
            && (h.sao_luma || h.sao_chroma || !h.deblocking_disabled)
        {
            h.loop_filter_across_slices = r.flag()?;
        } else {
            h.loop_filter_across_slices = pps.loop_filter_across_slices;
        }
        h.parse_tail(&mut r, pps)?;
        h.validate(sps, pps)?;
        Ok(h)
    }

    /// Checks the ranges of 7.4.7.1 that decoding relies on.
    fn validate(&self, sps: &Sps, pps: &Pps) -> Result<()> {
        let check = |ok: bool, what: &'static str| {
            if ok { Ok(()) } else { Err(Error::Decode(what)) }
        };
        let qp = (26 + pps.init_qp_minus26).saturating_add(self.slice_qp_delta);
        let qp_bd_offset = 6 * (sps.bit_depth_luma as i32 - 8);
        check((-qp_bd_offset..=51).contains(&qp), "slice QP out of range")?;
        for (pps_offset, offset) in
            [(pps.cb_qp_offset, self.slice_cb_qp_offset), (pps.cr_qp_offset, self.slice_cr_qp_offset)]
        {
            check(pps_offset.saturating_add(offset).abs() <= 12, "slice chroma QP offset")?;
        }
        let deblock = [self.beta_offset_div2, self.tc_offset_div2];
        check(deblock.iter().all(|o| (-6..=6).contains(o)), "slice deblocking offset")?;
        if self.slice_type != SliceType::I {
            let used = if self.collocated_from_l0 { self.num_ref_idx_l0 } else { self.num_ref_idx_l1 };
            check(!self.temporal_mvp || self.collocated_ref_idx < used, "collocated_ref_idx")?;
        }
        Ok(())
    }

    /// The end of the header, common to independent and dependent segments.
    fn parse_tail(&mut self, r: &mut BitReader, pps: &Pps) -> Result<()> {
        if pps.tiles_enabled || pps.entropy_coding_sync_enabled {
            self.num_entry_point_offsets = r.ue()?;
            // At most one substream per coding tree block (7.4.7.1).
            if self.num_entry_point_offsets as usize > r.bits_left() {
                return Err(Error::Decode("too many entry points"));
            }
            if self.num_entry_point_offsets > 0 {
                let offset_len = r.ue()?.saturating_add(1);
                for _ in 0..self.num_entry_point_offsets {
                    self.entry_point_offsets.push(r.u(offset_len)?);
                }
            }
        }
        if pps.slice_segment_header_extension_present {
            let len = r.ue()?;
            r.skip(len.saturating_mul(8))?;
        }
        // byte_alignment(): one alignment bit then zero bits to a byte boundary.
        if r.bits_left() > 0 {
            r.bit()?;
            r.byte_align()?;
        }
        self.header_byte_offset = r.bit_pos() / 8;
        Ok(())
    }
}

/// Range of the signalled delta weight / offset syntax elements
/// (7.3.9.3: se(v) in -128..=127 for weights and offsets alike).
fn sig_range(v: i32) -> Result<i32> {
    if (-128..=127).contains(&v) {
        Ok(v)
    } else {
        Err(Error::Decode("pred_weight value out of range"))
    }
}

fn parse_pred_weight_table(
    r: &mut BitReader,
    slice_type: SliceType,
    num_ref_l0: u32,
    num_ref_l1: u32,
    chroma_array_type: u32,
    sps: &Sps,
) -> Result<PredWeight> {
    let mut table = PredWeight::default();
    table.luma_log2_weight_denom = r.ue()?;
    if table.luma_log2_weight_denom > 7 {
        return Err(Error::Decode("luma_log2_weight_denom > 7"));
    }
    let chroma = chroma_array_type != 0;
    if chroma {
        table.delta_chroma_log2_weight_denom = r.se()?;
    }
    // ChromaLog2WeightDenom = Clip3(0, 7, luma + delta) (7.4.7.3).
    let chroma_denom = (table.luma_log2_weight_denom as i32
        + table.delta_chroma_log2_weight_denom)
        .clamp(0, 7) as u32;
    let luma_default_w = 1i32 << table.luma_log2_weight_denom;
    let chroma_default_w = 1i32 << chroma_denom;
    // Offset scaling/clipping of 7.4.7.3, in sample units at the
    // component bit depth; motion::predict consumes the derived
    // (already scaled) offsets directly in both single- and
    // bi-predictive combinations.
    // With high_precision_offsets_enabled_flag the offsets are coded at the
    // bit depth of the samples instead of eight bits.
    let high = sps.high_precision_offsets;
    let depths = [sps.bit_depth_luma, sps.bit_depth_chroma];
    let [sh_l, sh_c] = depths.map(|bd| if high { 0 } else { bd.saturating_sub(8) });
    let [half_l, half_c] = depths.map(|bd| if high { 1i32 << (bd - 1) } else { 128 });
    let in_range = |v: i32, half: i32| {
        if (-half..half).contains(&v) {
            Ok(v)
        } else {
            Err(Error::Decode("pred_weight offset out of range"))
        }
    };

    let num_lists = if slice_type == SliceType::B { 2 } else { 1 };
    let counts = [num_ref_l0, num_ref_l1];
    for list in 0..num_lists {
        let n = counts[list];
        let mut luma_flag = Vec::new();
        for _ in 0..n {
            luma_flag.push(r.flag()?);
        }
        let mut chroma_flag = Vec::new();
        if chroma {
            for _ in 0..n {
                chroma_flag.push(r.flag()?);
            }
        }
        for i in 0..n as usize {
            // 7.4.7.3 derivations: flagged weights are offsets from
            // the component default (1 << denom); offsets scale by
            // 1 << (bd - 8) and clip to the spec range.  The chroma
            // offset additionally subtracts the signalled weight
            // scaled by 1 << ((bd - 1) - chroma_denom) — verified
            // bit-exact against libx265 weighted streams (e.g.
            // signalled (-65, -54) at denom 7, 8-bit, derives to
            // weight 63, offset 11; (30, 0) at denom 5 derives to
            // weight 62, offset -120).
            let luma = if luma_flag[i] {
                let w = sig_range(r.se()?)?;
                let o = in_range(r.se()?, half_l)?;
                (w + luma_default_w, o << sh_l)
            } else {
                (luma_default_w, 0)
            };
            table.luma[list].push(luma);
            let mut pair = [(chroma_default_w, 0); 2];
            if chroma && chroma_flag[i] {
                for c in 0..2 {
                    let w = sig_range(r.se()?)?;
                    // delta_chroma_offset is relative to a prediction from the
                    // weight, so its range is four times that of an offset.
                    let delta = in_range(r.se()?, 4 * half_c)?;
                    let weight = w + chroma_default_w;
                    let predicted = half_c - ((half_c * weight) >> chroma_denom);
                    let offset = (predicted + delta).clamp(-half_c, half_c - 1);
                    pair[c] = (weight, offset << sh_c);
                }
            }
            table.chroma[list].push(pair);
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::param::{Pps, Sps};

    #[test]
    fn parses_dependent_segment_header() {
        // TRAIL_R NAL, first=0, pps_id=0, dependent=1, address=5 (5 bits),
        // then byte alignment.  Dependent headers stop after the address.
        let nal = [0x02, 0x01, 0x65, 0x80];
        let pps = Pps {
            dependent_slice_segments_enabled: true,
            ..Pps::default()
        };
        let sh = SliceHeader::parse(&nal, &Sps::default(), &pps, 20).unwrap();
        assert!(!sh.first_slice_segment);
        assert!(sh.dependent);
        assert_eq!(sh.pps_id, 0);
        assert_eq!(sh.segment_address, 5);
        assert_eq!(sh.header_byte_offset, 4);
    }

    /// A P slice whose reference set leaves a single picture available: the
    /// list modification flags are then absent from the bitstream, so reading
    /// them would shift everything after.  This is the shape Intel's encoder
    /// emits for the first P picture of a B-pyramid.
    #[test]
    fn skips_list_modification_when_one_reference_available() {
        let mut sps = Sps::default();
        sps.bit_depth_luma = 8;
        sps.bit_depth_chroma = 8;
        sps.log2_max_poc_lsb = 7;
        sps.temporal_mvp_enabled = true;
        sps.sao_enabled = false;
        sps.long_term_ref_pics_present = false;
        sps.num_short_term_ref_pic_sets = 1;
        sps.st_rps = vec![crate::param::ShortTermRps {
            num_negative_pics: 1,
            num_positive_pics: 0,
            delta_poc_s0: vec![3],
            used_s0: vec![true],
            ..Default::default()
        }];
        let mut pps = Pps::default();
        pps.lists_modification_present = true;
        pps.num_ref_idx_l0_default_active = 1;

        // Slice data bits after the two byte NAL header:
        //   first_slice_segment_in_pic_flag      1
        //   slice_pic_parameter_set_id           1      (ue "0")
        //   slice_type                           010    (ue "1" = P)
        //   slice_pic_order_cnt_lsb              0000011
        //   short_term_ref_pic_set_sps_flag      1
        //   short_term_ref_pic_set_idx           0
        //   slice_temporal_mvp_enabled_flag      1
        //   num_ref_idx_active_override_flag     1
        //   num_ref_idx_l0_active_minus1         1      (ue "0")
        //   five_minus_max_num_merge_cand        1      (ue "0")
        //   padding to a byte boundary
        // Then the single reference leaves NumPocTotalCurr at 1, so neither
        // list modification flag is coded.
        let mut bytes: Vec<u8> = vec![0x02, 0x01];
        let bitstring = "1 1 010 0000011 1 0 1 1 1 1 1";
        let mut acc = 0u8;
        let mut n = 0;
        for c in bitstring.chars() {
            if c == ' ' {
                continue;
            }
            acc = (acc << 1) | (c as u8 - b'0');
            n += 1;
            if n == 8 {
                bytes.push(acc);
                acc = 0;
                n = 0;
            }
        }
        if n > 0 {
            bytes.push(acc << (8 - n));
        }

        let sh = SliceHeader::parse(&bytes, &sps, &pps, 120).unwrap();
        assert_eq!(sh.max_num_merge_cand, 5);
        assert!(sh.list_modification_l0.is_empty());
        assert!(sh.list_modification_l1.is_empty());
    }


    /// Flagged pred_weight_table entries signal an offset from the
    /// default weight `(1 << denom)`; the derivation (8.5.3.4) adds it
    /// back, so se(31)/se(-16) at denom 5 must land as the effective
    /// weight 63 with offset -16 (libx265 signals exactly this shape).
    #[test]
    fn flagged_weight_is_offset_from_default() {
        let mut sps = Sps::default();
        sps.bit_depth_luma = 8;
        sps.bit_depth_chroma = 8;
        sps.log2_max_poc_lsb = 7;
        sps.chroma_format_idc = 1;
        sps.num_short_term_ref_pic_sets = 1;
        sps.st_rps = vec![crate::param::ShortTermRps {
            num_negative_pics: 1,
            num_positive_pics: 0,
            delta_poc_s0: vec![3],
            used_s0: vec![true],
            ..Default::default()
        }];
        let mut pps = Pps::default();
        pps.weighted_pred = true;
        pps.num_ref_idx_l0_default_active = 1;
        pps.num_ref_idx_l1_default_active = 1;

        // first=1, pps_id ue0, slice_type P ue1, poc_lsb 3 (7 bits),
        // st_rps_sps_flag=1 (single SPS set, no index bits),
        // num_ref_override=0, denom ue(5), delta se(0), luma_flag=1,
        // chroma_flag=0, se(31), se(-16), five_minus ue(0), qp_delta se(0).
        let bitstring = "1 1 010 0000011 1 0 00110 1 1 0 00000111110 00000100001 1 1";
        let mut bytes: Vec<u8> = vec![0x02, 0x01];
        let mut acc = 0u8;
        let mut n = 0;
        for c in bitstring.chars() {
            if c == ' ' {
                continue;
            }
            acc = (acc << 1) | (c as u8 - b'0');
            n += 1;
            if n == 8 {
                bytes.push(acc);
                acc = 0;
                n = 0;
            }
        }
        if n > 0 {
            bytes.push(acc << (8 - n));
        }

        let sh = SliceHeader::parse(&bytes, &sps, &pps, 16).unwrap();
        let pw = sh.pred_weight.expect("weighted table parsed");
        assert_eq!(pw.luma_log2_weight_denom, 5);
        assert_eq!(pw.delta_chroma_log2_weight_denom, 0);
        assert_eq!(pw.luma[0][0], (63, -16), "effective weight = signalled 31 + default 32");
        assert_eq!(pw.chroma[0][0], [(32, 0), (32, 0)], "unflagged chroma keeps the default");
        assert!(pw.luma[1].is_empty(), "P slices carry no L1 table");
    }

    fn push_ue(bits: &mut Vec<bool>, v: u32) {
        let v = v + 1;
        let n = 31 - v.leading_zeros();
        for _ in 0..n {
            bits.push(false);
        }
        for k in (0..=n).rev() {
            bits.push((v >> k) & 1 == 1);
        }
    }

    fn push_se(bits: &mut Vec<bool>, v: i32) {
        let k = if v == 0 {
            0
        } else if v > 0 {
            (2 * v - 1) as u32
        } else {
            (-2 * v) as u32
        };
        push_ue(bits, k);
    }

    fn nal_from_bits(bits: &[bool]) -> Vec<u8> {
        let mut bytes = vec![0x02, 0x01];
        let mut acc = 0u8;
        let mut n = 0;
        for &b in bits {
            acc = (acc << 1) | b as u8;
            n += 1;
            if n == 8 {
                bytes.push(acc);
                acc = 0;
                n = 0;
            }
        }
        if n > 0 {
            bytes.push(acc << (8 - n));
        }
        bytes
    }

    fn weighted_sps(bd: u32) -> Sps {
        let mut sps = Sps::default();
        sps.bit_depth_luma = 8;
        sps.bit_depth_chroma = 8;
        sps.log2_max_poc_lsb = 7;
        sps.chroma_format_idc = 1;
        sps.bit_depth_luma = bd;
        sps.bit_depth_chroma = bd;
        sps.num_short_term_ref_pic_sets = 1;
        sps.st_rps = vec![crate::param::ShortTermRps {
            num_negative_pics: 1,
            num_positive_pics: 0,
            delta_poc_s0: vec![3],
            used_s0: vec![true],
            ..Default::default()
        }];
        sps
    }

    fn weighted_pps(bi: bool) -> Pps {
        let mut pps = Pps::default();
        pps.weighted_pred = !bi;
        pps.weighted_bipred = bi;
        pps.num_ref_idx_l0_default_active = 1;
        pps.num_ref_idx_l1_default_active = 1;
        pps
    }

    /// P-slice header bits up to the pred_weight_table, then the
    /// table body supplied by the caller, then merge/qp trailers.
    fn p_slice_bits(table: &[bool]) -> Vec<bool> {
        let mut b = vec![true];
        push_ue(&mut b, 0);
        push_ue(&mut b, 1); // slice_type P
        b.extend([false, false, false, false, false, true, true]); // poc_lsb 3
        b.push(true); // st_rps_sps_flag (single SPS set, no index bits)
        b.push(false); // num_ref_override
        b.extend_from_slice(table);
        push_ue(&mut b, 0); // five_minus_max_num_merge_cand
        push_se(&mut b, 0); // slice_qp_delta
        b
    }

    #[test]
    fn flagged_chroma_weights_derive_effective() {
        // 7.4.7.3 at 8-bit, denom 5: Cb sig (30, 7) -> (62, 7-30*4=-113);
        // Cr sig (32, -3) -> (64, clip(-3-32*4=-131) = -128).
        let mut t = Vec::new();
        push_ue(&mut t, 5);
        push_se(&mut t, 0);
        t.push(true); // luma flag
        t.push(true); // chroma flag
        push_se(&mut t, 30);
        push_se(&mut t, 7); // luma pair (weight derived, offset plain at bd8)
        push_se(&mut t, 30);
        push_se(&mut t, 7); // Cb pair
        push_se(&mut t, 32);
        push_se(&mut t, -3); // Cr pair
        let nal = nal_from_bits(&p_slice_bits(&t));
        let sh = SliceHeader::parse(&nal, &weighted_sps(8), &weighted_pps(false), 16).unwrap();
        let pw = sh.pred_weight.unwrap();
        assert_eq!(pw.luma[0][0], (62, 7));
        assert_eq!(pw.chroma[0][0], [(62, -113), (64, -128)]);
    }

    #[test]
    fn b_slice_table_parses_both_lists() {
        // B slice, one reference per list, distinct flagged entries
        // per list for luma and chroma.
        // Flags are grouped per list (luma flags, chroma flags,
        // then pairs); with one reference per list that is simply
        // flag, flag, pairs for each list in turn.
        let mut t = Vec::new();
        push_ue(&mut t, 4);
        push_se(&mut t, 1);
        // L0: luma_flag, chroma_flag, luma pair, Cb pair, Cr pair.
        t.extend([true, true]);
        push_se(&mut t, 18);
        push_se(&mut t, -2);
        push_se(&mut t, 20);
        push_se(&mut t, 3);
        push_se(&mut t, 36);
        push_se(&mut t, -5);
        // L1.
        t.extend([true, true]);
        push_se(&mut t, 14);
        push_se(&mut t, 6);
        push_se(&mut t, -34);
        push_se(&mut t, 1);
        push_se(&mut t, 30);
        push_se(&mut t, 2);
        let mut b = vec![true];
        push_ue(&mut b, 0);
        push_ue(&mut b, 0); // slice_type B
        b.extend([false, false, false, false, false, true, true]);
        b.push(true); // st_rps_sps_flag
        b.push(false); // num_ref_override
        b.push(false); // mvd_l1_zero
        b.extend_from_slice(&t);
        push_ue(&mut b, 0);
        push_se(&mut b, 0);
        let nal = nal_from_bits(&b);
        let sh = SliceHeader::parse(&nal, &weighted_sps(8), &weighted_pps(true), 16).unwrap();
        let pw = sh.pred_weight.unwrap();
        assert_eq!(pw.luma_log2_weight_denom, 4);
        assert_eq!(pw.delta_chroma_log2_weight_denom, 1);
        // L0: luma (18+16, -2); Cb (20+32, 3-20*4=-77); Cr (36+32, -5-36*4=-149->-128).
        assert_eq!(pw.luma[0][0], (34, -2));
        assert_eq!(pw.chroma[0][0], [(52, -77), (68, -128)]);
        // L1: luma (14+16, 6); Cb (-34+32, 1-(-34)*4=137->127); Cr (30+32, 2-30*4=-118).
        assert_eq!(pw.luma[1][0], (30, 6));
        assert_eq!(pw.chroma[1][0], [(-2, 127), (62, -118)]);
    }

    #[test]
    fn chroma_denom_clips_to_zero_and_seven() {
        // Unflagged chroma takes the default (1 << clipped denom):
        // luma 5 + delta -9 -> denom 0 (weight 1); luma 5 + delta 5
        // -> denom 7 (weight 128), per Clip3(0, 7, sum).
        for (delta, expect_w) in [(-9, 1), (5, 128)] {
            let mut t = Vec::new();
            push_ue(&mut t, 5);
            push_se(&mut t, delta);
            t.extend([false, false]); // luma/chroma flags clear
            let nal = nal_from_bits(&p_slice_bits(&t));
            let sh = SliceHeader::parse(&nal, &weighted_sps(8), &weighted_pps(false), 16).unwrap();
            let pw = sh.pred_weight.unwrap();
            assert_eq!(pw.chroma[0][0], [(expect_w, 0), (expect_w, 0)], "delta {delta}");
            assert_eq!(pw.luma[0][0], (32, 0));
        }
    }

    #[test]
    fn invalid_luma_denom_rejected() {
        let mut t = Vec::new();
        push_ue(&mut t, 8);
        push_se(&mut t, 0);
        let nal = nal_from_bits(&p_slice_bits(&t));
        match SliceHeader::parse(&nal, &weighted_sps(8), &weighted_pps(false), 16) {
            Err(Error::Decode(_)) => {}
            other => panic!("expected decode error for denom 8, got {:?}", other.map(|h| h.pred_weight.map(|p| p.luma_log2_weight_denom))),
        }
    }

    #[test]
    fn ten_bit_offsets_scale_by_bit_depth() {
        // At bd 10 offsets scale by 4 and clip to +/-128<<2: luma
        // sig offset 5 -> 20; chroma sig (-65, -54) at denom 7 ->
        // weight 63, offset (-54<<2) - (-65 << (9-7)) = -216 + 260 = 44.
        let mut t = Vec::new();
        push_ue(&mut t, 7);
        push_se(&mut t, 0);
        t.extend([true, true]);
        push_se(&mut t, -65);
        push_se(&mut t, 5);
        push_se(&mut t, -65);
        push_se(&mut t, -54);
        push_se(&mut t, -65);
        push_se(&mut t, -54);
        let nal = nal_from_bits(&p_slice_bits(&t));
        let sh = SliceHeader::parse(&nal, &weighted_sps(10), &weighted_pps(false), 16).unwrap();
        let pw = sh.pred_weight.unwrap();
        assert_eq!(pw.luma[0][0], (63, 20));
        assert_eq!(pw.chroma[0][0], [(63, 44), (63, 44)]);
    }

    /// A merge candidate count of zero leaves no candidate to pick, so the
    /// stream is malformed rather than something the decoder cannot do.
    #[test]
    fn rejects_zero_merge_candidates_as_malformed() {
        let mut sps = Sps::default();
        sps.bit_depth_luma = 8;
        sps.bit_depth_chroma = 8;
        sps.log2_max_poc_lsb = 7;
        sps.temporal_mvp_enabled = true;
        sps.sao_enabled = false;
        sps.long_term_ref_pics_present = false;
        sps.num_short_term_ref_pic_sets = 1;
        sps.st_rps = vec![crate::param::ShortTermRps {
            num_negative_pics: 1,
            num_positive_pics: 0,
            delta_poc_s0: vec![3],
            used_s0: vec![true],
            ..Default::default()
        }];
        let mut pps = Pps::default();
        pps.lists_modification_present = true;
        pps.num_ref_idx_l0_default_active = 1;

        let mut bytes: Vec<u8> = vec![0x02, 0x01];
        // Same header as above, but five_minus_max_num_merge_cand = 5.
        let bitstring = "1 1 010 0000011 1 0 1 1 00110";
        let mut acc = 0u8;
        let mut n = 0;
        for c in bitstring.chars() {
            if c == ' ' {
                continue;
            }
            acc = (acc << 1) | (c as u8 - b'0');
            n += 1;
            if n == 8 {
                bytes.push(acc);
                acc = 0;
                n = 0;
            }
        }
        if n > 0 {
            bytes.push(acc << (8 - n));
        }

        match SliceHeader::parse(&bytes, &sps, &pps, 120) {
            Err(Error::Decode(_)) => {}
            other => panic!("expected a decode error, got {:?}", other.map(|h| h.max_num_merge_cand)),
        }
    }

    #[test]
    fn dependent_segment_header_has_entry_points_and_extension() {
        // As above, then num_entry_point_offsets 1 (010), offset_len_minus1 3
        // (00100), the offset 0101, an extension of one byte (010, 0xff) and
        // the alignment bit.
        // 0 1 1 00101 | 010 00100 | 0101 010 1 | 1111111 1
        let nal = [0x02, 0x01, 0x65, 0x44, 0x55, 0xff];
        let pps = Pps {
            dependent_slice_segments_enabled: true,
            entropy_coding_sync_enabled: true,
            slice_segment_header_extension_present: true,
            ..Pps::default()
        };
        let sh = SliceHeader::parse(&nal, &Sps::default(), &pps, 20).unwrap();
        assert_eq!(sh.segment_address, 5);
        assert_eq!(sh.entry_point_offsets, [5]);
        assert_eq!(sh.header_byte_offset, 6);
    }
}
