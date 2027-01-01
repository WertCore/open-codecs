//! Parameter sets, slice headers and messages (H.265 7.3.2, 7.3.6, D.2, E.2).

use oc_bitstream::BitWriter;

use super::filter::Offsets;
use super::motion::Lists;
use super::syntax::Rules;
use super::Weights;
use crate::video::nal;

/// What the parameter sets of a stream say.
#[derive(Clone, Debug)]
pub struct Stream {
    /// Size to show, and of whole coding blocks.
    pub shown: (usize, usize),
    pub coded: (usize, usize),
    pub rules: Rules,
    pub depth: u32,
    pub strong: bool,
    pub temporal: bool,
    pub weighted: bool,
    pub sao: bool,
    pub parallel: u32,
    /// The quantiser that slices tell theirs relative to, and the size of blocks
    /// that can have their own, as a logarithm.
    pub qp: i32,
    pub qp_block: Option<u8>,
    pub chroma_offsets: [i32; 2],
    pub deblock: Option<Offsets>,
    pub slices: bool,
    pub wavefront: bool,
    /// Pictures that a decoder has to hold, with the current one, and how many
    /// can come before one in the stream and after it on the screen.
    pub pictures: usize,
    pub reordered: usize,
    /// Pictures per second, as a fraction.
    pub rate: (u32, u32),
    pub color: Option<[u8; 3]>,
    pub full_range: bool,
    pub aspect: (u16, u16),
    pub level: u8,
    pub high_tier: bool,
    /// Bits per second and size of the buffer of a receiver, and whether the rate
    /// is constant.
    pub buffer: Option<(u64, u64, bool)>,
}

/// Limits of a level (tables A.8 and A.9): samples of a picture and per second,
/// bits per second in 1000s for both tiers.
const LEVELS: [(u8, u64, u64, u64, u64); 13] = [
    (30, 36_864, 552_960, 128, 0),
    (60, 122_880, 3_686_400, 1_500, 0),
    (63, 245_760, 7_372_800, 3_000, 0),
    (90, 552_960, 16_588_800, 6_000, 0),
    (93, 983_040, 33_177_600, 10_000, 0),
    (120, 2_228_224, 66_846_720, 12_000, 30_000),
    (123, 2_228_224, 133_693_440, 20_000, 50_000),
    (150, 8_912_896, 267_386_880, 25_000, 100_000),
    (153, 8_912_896, 534_773_760, 40_000, 160_000),
    (156, 8_912_896, 1_069_547_520, 60_000, 240_000),
    (180, 35_651_584, 1_069_547_520, 60_000, 240_000),
    (183, 35_651_584, 2_139_095_040, 120_000, 480_000),
    (186, 35_651_584, 4_278_190_080, 240_000, 800_000),
];

/// The lowest level and tier for a size, samples and bits per second, and number
/// of pictures held (A.4). The highest one for what has none.
pub fn level((w, h): (usize, usize), fps: f64, bits: u64, buffer: u64, pictures: usize) -> (u8, bool) {
    let samples = (w * h) as u64;
    let rate = (samples as f64 * fps) as u64;
    let need = bits.max(buffer).div_ceil(1000);
    for (level, size, speed, main, high) in LEVELS {
        let held = match samples {
            _ if samples <= size / 4 => 16,
            _ if samples <= size / 2 => 12,
            _ if samples <= size * 3 / 4 => 8,
            _ => 6,
        };
        let side = ((8 * size) as f64).sqrt();
        let fits = samples <= size && w.max(h) as f64 <= side && rate <= speed && pictures <= held;
        if fits && (need <= main || need <= high) {
            return (level, need > main);
        }
    }
    (186, need > 240_000)
}

impl Stream {
    fn profile(&self, w: &mut BitWriter) {
        w.u(0, 2); // general_profile_space
        w.flag(self.high_tier); // general_tier_flag
        let ten = self.depth > 8;
        w.u(1 + ten as u32, 5);
        w.u(if ten { 0x2000_0000 } else { 0x6000_0000 }, 32);
        w.u(0b1011, 4); // progressive, no interlace, not packed, frames only
        w.u(0, 32);
        w.u(0, 12);
        w.u(self.level as u32, 8);
    }

    fn order(&self, w: &mut BitWriter) {
        w.ue(self.pictures as u32 - 1); // max_dec_pic_buffering_minus1
        w.ue(self.reordered as u32); // max_num_reorder_pics
        w.ue(0); // max_latency_increase_plus1
    }

    fn vps(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.u(0, 4); // vps_video_parameter_set_id
        w.u(0b11, 2); // base layer internal and available
        w.u(0, 6); // vps_max_layers_minus1
        w.u(0, 3); // vps_max_sub_layers_minus1
        w.flag(true); // vps_temporal_id_nesting_flag
        w.u(0xffff, 16);
        self.profile(&mut w);
        w.flag(false); // vps_sub_layer_ordering_info_present_flag
        self.order(&mut w);
        w.u(0, 6); // vps_max_layer_id
        w.ue(0); // vps_num_layer_sets_minus1
        w.flag(false); // vps_timing_info_present_flag
        w.flag(false); // vps_extension_flag
        nal(32, w)
    }

    fn sps(&self) -> Vec<u8> {
        let rules = &self.rules;
        let mut w = BitWriter::new();
        w.u(0, 4); // sps_video_parameter_set_id
        w.u(0, 3); // sps_max_sub_layers_minus1
        w.flag(true); // sps_temporal_id_nesting_flag
        self.profile(&mut w);
        w.ue(0); // sps_seq_parameter_set_id
        w.ue(1); // chroma_format_idc
        w.ue(self.coded.0 as u32);
        w.ue(self.coded.1 as u32);
        let extra = (self.coded.0 - self.shown.0, self.coded.1 - self.shown.1);
        w.flag(extra != (0, 0)); // conformance_window_flag
        if extra != (0, 0) {
            w.ue(0);
            w.ue(extra.0 as u32 / 2);
            w.ue(0);
            w.ue(extra.1 as u32 / 2);
        }
        w.ue(self.depth - 8); // bit_depth_luma_minus8
        w.ue(self.depth - 8); // bit_depth_chroma_minus8
        w.ue(4); // log2_max_pic_order_cnt_lsb_minus4
        w.flag(false); // sps_sub_layer_ordering_info_present_flag
        self.order(&mut w);
        w.ue(rules.min_cb as u32 - 3); // log2_min_luma_coding_block_size_minus3
        w.ue((rules.ctb - rules.min_cb) as u32); // log2_diff_max_min_luma_coding_block_size
        w.ue(0); // log2_min_luma_transform_block_size_minus2
        w.ue(rules.max_tb as u32 - 2); // log2_diff_max_min_luma_transform_block_size
        w.ue(rules.depth_inter as u32); // max_transform_hierarchy_depth_inter
        w.ue(rules.depth_intra as u32); // max_transform_hierarchy_depth_intra
        w.flag(false); // scaling_list_enabled_flag
        w.flag(rules.asymmetric); // amp_enabled_flag
        w.flag(self.sao); // sample_adaptive_offset_enabled_flag
        w.flag(false); // pcm_enabled_flag
        w.ue(0); // num_short_term_ref_pic_sets
        w.flag(false); // long_term_ref_pics_present_flag
        w.flag(self.temporal); // sps_temporal_mvp_enabled_flag
        w.flag(self.strong); // strong_intra_smoothing_enabled_flag
        w.flag(true); // vui_parameters_present_flag
        self.vui(&mut w);
        w.flag(false); // sps_extension_present_flag
        nal(33, w)
    }

    fn vui(&self, w: &mut BitWriter) {
        w.flag(self.aspect != (0, 0)); // aspect_ratio_info_present_flag
        match self.aspect {
            (0, 0) => {}
            (1, 1) => w.u(1, 8),
            (x, y) => {
                w.u(255, 8);
                w.u(x as u32, 16);
                w.u(y as u32, 16);
            }
        }
        w.flag(false); // overscan_info_present_flag
        let signal = self.color.is_some() || self.full_range;
        w.flag(signal); // video_signal_type_present_flag
        if signal {
            w.u(5, 3); // video_format: unspecified
            w.flag(self.full_range); // video_full_range_flag
            w.flag(self.color.is_some()); // colour_description_present_flag
            for code in self.color.into_iter().flatten() {
                w.u(code as u32, 8);
            }
        }
        w.flag(false); // chroma_loc_info_present_flag
        w.flag(false); // neutral_chroma_indication_flag
        w.flag(false); // field_seq_flag
        w.flag(false); // frame_field_info_present_flag
        w.flag(false); // default_display_window_flag
        w.flag(true); // vui_timing_info_present_flag
        w.u(self.rate.1, 32); // vui_num_units_in_tick
        w.u(self.rate.0, 32); // vui_time_scale
        w.flag(false); // vui_poc_proportional_to_timing_flag
        w.flag(self.buffer.is_some()); // vui_hrd_parameters_present_flag
        if let Some((rate, size, constant)) = self.buffer {
            w.flag(true); // nal_hrd_parameters_present_flag
            w.flag(false); // vcl_hrd_parameters_present_flag
            w.flag(false); // sub_pic_hrd_params_present_flag
            w.u(RATE_SCALE, 4); // bit_rate_scale
            w.u(SIZE_SCALE, 4); // cpb_size_scale
            w.u(DELAY_BITS - 1, 5); // initial_cpb_removal_delay_length_minus1
            w.u(DELAY_BITS - 1, 5); // au_cpb_removal_delay_length_minus1
            w.u(DELAY_BITS - 1, 5); // dpb_output_delay_length_minus1
            w.flag(true); // fixed_pic_rate_general_flag
            w.ue(0); // elemental_duration_in_tc_minus1
            w.ue(0); // cpb_cnt_minus1
            w.ue((rate >> (6 + RATE_SCALE)).max(1) as u32 - 1); // bit_rate_value_minus1
            w.ue((size >> (4 + SIZE_SCALE)).max(1) as u32 - 1); // cpb_size_value_minus1
            w.flag(constant); // cbr_flag
        }
        w.flag(false); // bitstream_restriction_flag
    }

    /// The second one is for pictures with explicit weights.
    fn pps(&self, weighted: bool) -> Vec<u8> {
        let rules = &self.rules;
        let mut w = BitWriter::new();
        w.ue(weighted as u32); // pps_pic_parameter_set_id
        w.ue(0); // pps_seq_parameter_set_id
        w.flag(false); // dependent_slice_segments_enabled_flag
        w.flag(false); // output_flag_present_flag
        w.u(0, 3); // num_extra_slice_header_bits
        w.flag(rules.hide_signs); // sign_data_hiding_enabled_flag
        w.flag(true); // cabac_init_present_flag
        w.ue(0); // num_ref_idx_l0_default_active_minus1
        w.ue(0); // num_ref_idx_l1_default_active_minus1
        w.se(self.qp - 26); // init_qp_minus26
        w.flag(false); // constrained_intra_pred_flag
        w.flag(rules.transform_skip); // transform_skip_enabled_flag
        w.flag(self.qp_block.is_some()); // cu_qp_delta_enabled_flag
        if let Some(size) = self.qp_block {
            w.ue((rules.ctb - size) as u32); // diff_cu_qp_delta_depth
        }
        w.se(self.chroma_offsets[0]); // pps_cb_qp_offset
        w.se(self.chroma_offsets[1]); // pps_cr_qp_offset
        w.flag(false); // pps_slice_chroma_qp_offsets_present_flag
        w.flag(weighted); // weighted_pred_flag
        w.flag(weighted); // weighted_bipred_flag
        w.flag(rules.bypass); // transquant_bypass_enabled_flag
        w.flag(false); // tiles_enabled_flag
        w.flag(self.wavefront); // entropy_coding_sync_enabled_flag
        w.flag(self.slices); // pps_loop_filter_across_slices_enabled_flag
        let offsets = self.deblock.unwrap_or_default();
        let control = self.deblock != Some(Offsets::default());
        w.flag(control); // deblocking_filter_control_present_flag
        if control {
            w.flag(false); // deblocking_filter_override_enabled_flag
            w.flag(self.deblock.is_none()); // pps_deblocking_filter_disabled_flag
            if self.deblock.is_some() {
                w.se(offsets.beta); // pps_beta_offset_div2
                w.se(offsets.tc); // pps_tc_offset_div2
            }
        }
        w.flag(false); // pps_scaling_list_data_present_flag
        w.flag(false); // lists_modification_present_flag
        w.ue(self.parallel - 2); // log2_parallel_merge_level_minus2
        w.flag(false); // slice_segment_header_extension_present_flag
        w.flag(false); // pps_extension_present_flag
        nal(34, w)
    }

    /// The VPS, SPS and every PPS.
    pub fn parameter_sets(&self) -> Vec<Vec<u8>> {
        let mut sets = vec![self.vps(), self.sps(), self.pps(false)];
        if self.weighted {
            sets.push(self.pps(true));
        }
        sets
    }

    /// The bits per second and buffer size that the parameter sets have room to
    /// say.
    pub fn told_buffer((rate, size): (u64, u64)) -> (u64, u64) {
        let round = |v: u64, shift: u32| (v >> shift).max(1) << shift;
        (round(rate, 6 + RATE_SCALE), round(size, 4 + SIZE_SCALE))
    }

    /// The header of a slice up to its entry points.
    pub fn slice(&self, s: &SliceHeader, row: usize, sao: [bool; 2]) -> BitWriter {
        let mut w = BitWriter::new();
        let idr = s.kind == IDR;
        w.flag(row == 0); // first_slice_segment_in_pic_flag
        if (16..=23).contains(&s.kind) {
            w.flag(false); // no_output_of_prior_pics_flag
        }
        w.ue(s.weights.is_some() as u32); // slice_pic_parameter_set_id
        if row > 0 {
            let ctb = 1usize << self.rules.ctb;
            let (across, down) = (self.coded.0.div_ceil(ctb), self.coded.1.div_ceil(ctb));
            let bits = usize::BITS - (across * down - 1).leading_zeros();
            w.u((row * across) as u32, bits); // slice_segment_address
        }
        let inter = !s.intra;
        let b = s.lists.b_slice;
        w.ue(if s.intra { 2 } else { !b as u32 }); // slice_type
        if !idr {
            w.u(s.lists.current as u32 & 0xff, 8); // slice_pic_order_cnt_lsb
            w.flag(false); // short_term_ref_pic_set_sps_flag
            let current = s.lists.current;
            let mut before: Vec<_> = s.keep.iter().copied().filter(|k| k.0 < current).collect();
            let mut after: Vec<_> = s.keep.iter().copied().filter(|k| k.0 > current).collect();
            before.sort_unstable_by(|a, b| b.cmp(a));
            after.sort_unstable();
            w.ue(before.len() as u32);
            w.ue(after.len() as u32);
            for side in [before, after] {
                let mut last = current;
                for (poc, used) in side {
                    w.ue(poc.abs_diff(last) - 1); // delta_poc_minus1
                    w.flag(used); // used_by_curr_pic_flag
                    last = poc;
                }
            }
            if self.temporal {
                w.flag(s.temporal); // slice_temporal_mvp_enabled_flag
            }
        }
        if self.sao {
            w.flag(sao[0]);
            w.flag(sao[1]);
        }
        if inter {
            let count = s.lists.count;
            let other = count[0] != 1 || (b && count[1] != 1);
            w.flag(other); // num_ref_idx_active_override_flag
            if other {
                w.ue(count[0] as u32 - 1);
                if b {
                    w.ue(count[1] as u32 - 1);
                }
            }
            if b {
                w.flag(false); // mvd_l1_zero_flag
            }
            w.flag(s.init_flag); // cabac_init_flag
            if !idr && self.temporal && s.temporal {
                if b {
                    w.flag(s.from_l0); // collocated_from_l0_flag
                }
                if count[!(s.from_l0 || !b) as usize] > 1 {
                    w.ue(s.collocated as u32); // collocated_ref_idx
                }
            }
            if let Some(weights) = &s.weights {
                weight_table(&mut w, weights, &s.lists, self.depth);
            }
            w.ue(5 - self.rules.max_merge as u32); // five_minus_max_num_merge_cand
        }
        w.se(s.qp - self.qp); // slice_qp_delta
        if self.slices && (sao != [false; 2] || self.deblock.is_some()) {
            w.flag(true); // slice_loop_filter_across_slices_enabled_flag
        }
        w
    }

    /// What a receiver has to know about its buffer at a picture where decoding can
    /// start: for how long to fill it (D.2.2).
    pub fn buffering(&self, delay: u32, offset: u32) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.ue(0); // bp_seq_parameter_set_id
        w.flag(false); // irap_cpb_params_present_flag
        w.flag(false); // concatenation_flag
        w.u(0, DELAY_BITS); // au_cpb_removal_delay_delta_minus1
        w.u(delay, DELAY_BITS); // nal_initial_cpb_removal_delay
        w.u(offset, DELAY_BITS); // nal_initial_cpb_removal_offset
        message(0, w)
    }

    /// When a picture leaves the buffer and is shown, in pictures (D.2.3).
    pub fn timing(&self, removal: u32, output: u32) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.u(removal - 1, DELAY_BITS); // au_cpb_removal_delay_minus1
        w.u(output, DELAY_BITS); // pic_dpb_output_delay
        message(1, w)
    }
}

const RATE_SCALE: u32 = 0;
const SIZE_SCALE: u32 = 0;
const DELAY_BITS: u32 = 24;

pub const IDR: u8 = 19;

fn message(kind: u8, mut payload: BitWriter) -> Vec<u8> {
    // Payloads end with a one and zeros unless they are whole bytes (D.2.1).
    if payload.bit_len() % 8 != 0 {
        payload.trailing();
    }
    let payload = payload.into_bytes();
    let mut w = BitWriter::new();
    w.u(kind as u32, 8);
    w.u(payload.len() as u32, 8);
    for byte in payload {
        w.u(byte as u32, 8);
    }
    nal(39, w)
}

/// What differs from picture to picture.
#[derive(Clone, Debug)]
pub struct SliceHeader {
    /// `nal_unit_type`.
    pub kind: u8,
    pub intra: bool,
    pub lists: Lists,
    /// Order counts of the pictures to keep, and which of them this one uses.
    pub keep: Vec<(i32, bool)>,
    pub temporal: bool,
    pub from_l0: bool,
    pub collocated: usize,
    pub init_flag: bool,
    pub weights: Option<Weights>,
    pub qp: i32,
}

/// 7.3.6.3
fn weight_table(w: &mut BitWriter, weights: &Weights, lists: &Lists, depth: u32) {
    let [luma, chroma] = weights.denominator;
    w.ue(luma); // luma_log2_weight_denom
    w.se(chroma as i32 - luma as i32); // delta_chroma_log2_weight_denom
    for list in 0..1 + lists.b_slice as usize {
        let count = lists.count[list];
        let of = |i: usize, c: usize| weights.of(list, i, c);
        let told = |i: usize, c: usize| of(i, c) != Weights::NEUTRAL(weights.denominator[(c > 0) as usize]);
        for i in 0..count {
            w.flag(told(i, 0));
        }
        for i in 0..count {
            w.flag(told(i, 1) || told(i, 2));
        }
        for i in 0..count {
            if told(i, 0) {
                let (weight, offset) = of(i, 0);
                w.se(weight - (1 << luma));
                w.se(offset >> (depth - 8));
            }
            if told(i, 1) || told(i, 2) {
                for c in 1..3 {
                    let (weight, offset) = of(i, c);
                    w.se(weight - (1 << chroma));
                    w.se((offset >> (depth - 8)) - 128 + ((128 * weight) >> chroma));
                }
            }
        }
    }
}
