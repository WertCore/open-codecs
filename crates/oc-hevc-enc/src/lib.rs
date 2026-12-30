//! HEVC encoder.
//!
//! Intra encoding (single pictures and the IDR frame of a sequence)
//! plus inter prediction (`SequenceEncoder`): fractional-pel motion
//! estimation, merge/skip, AMVP/MVD coding, per-CU mode decision, an
//! I-B-B-P GOP with bi-predictive B slices, and per-slice weighted
//! prediction (luma gain/offset fitted by least squares, identity
//! fallback) applied at the same 14-bit stage as the decoder.
//! Parameter sets, slice header and
//! CU/transform-tree syntax written with a CABAC encoder built from
//! the same clause-9.3 tables the decoder uses.  Each transform unit
//! (32x32 luma / 16x16 chroma quadtree roots, split down to 8x8) runs
//! the decoder's own prediction on the encoder's reconstruction
//! picture, forward-transforms and quantizes the residual, codes the
//! levels with the full residual syntax, and rebuilds the block with
//! the decoder's inverse transform — so FFmpeg, libde265 and our
//! decoder all accept the stream and agree on it sample for sample.

use oc_hevc::cabac::ContextModel;
use oc_hevc::contexts::{
    init_contexts, ABS_MVD, CBF_CHROMA, CBF_LUMA, CU_SKIP, INTER_PRED, INTRA_CHROMA_PRED,
    MERGE_FLAG, MERGE_IDX, MVP_LX, PART_MODE, PRED_MODE, PREV_INTRA_LUMA_PRED, RQT_ROOT_CBF,
    SPLIT_CU, SPLIT_TRANSFORM,
};

/// rangeTabLPS (H.265 table 9-44).
const LPS_TABLE: [[u8; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [95, 116, 137, 158], [90, 110, 130, 150], [85, 104, 123, 142], [81, 99, 117, 135],
    [77, 94, 111, 128], [73, 89, 105, 122], [69, 85, 100, 116], [66, 80, 95, 110],
    [62, 76, 90, 104], [59, 72, 86, 99], [56, 69, 81, 94], [53, 65, 77, 89],
    [51, 62, 73, 85], [48, 59, 69, 80], [46, 56, 66, 76], [43, 53, 63, 72],
    [41, 50, 59, 69], [39, 48, 56, 65], [37, 45, 54, 62], [35, 43, 51, 59],
    [33, 41, 48, 56], [32, 39, 46, 53], [30, 37, 43, 50], [29, 35, 41, 48],
    [27, 33, 39, 45], [26, 31, 37, 43], [24, 30, 35, 41], [23, 28, 33, 39],
    [22, 27, 32, 37], [21, 26, 30, 35], [20, 24, 29, 33], [19, 23, 27, 31],
    [18, 22, 26, 30], [17, 21, 25, 28], [16, 20, 23, 27], [15, 19, 22, 25],
    [14, 18, 21, 24], [14, 17, 20, 23], [13, 16, 19, 22], [12, 15, 18, 21],
    [12, 14, 17, 20], [11, 14, 16, 19], [11, 13, 15, 18], [10, 12, 15, 17],
    [10, 12, 14, 16], [9, 11, 13, 15], [9, 11, 12, 14], [8, 10, 12, 14],
    [8, 9, 11, 13], [7, 9, 11, 12], [7, 9, 10, 12], [7, 8, 10, 11],
    [6, 8, 9, 11], [6, 7, 9, 10], [6, 7, 8, 9], [2, 2, 2, 2],
];

/// transIdxMPS (H.265 table 9-45).
const NEXT_MPS: [u8; 64] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
    49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
];

/// transIdxLPS (H.265 table 9-46).
const NEXT_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12,
    13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33,
    33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// Errors the encoder can return before any bits are written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Width/height not a multiple of the 64x64 coding tree block.
    InvalidSize,
    /// QP outside 0..=51.
    InvalidQp,
    /// Input buffer shorter than one 4:2:0 frame.
    InputTooShort,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidSize => write!(f, "picture dimensions must be multiples of 64"),
            Error::InvalidQp => write!(f, "qp must be in 0..=51"),
            Error::InputTooShort => write!(f, "input does not hold a full frame"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Encoder settings for one picture.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub width: u32,
    pub height: u32,
    /// Slice QP Y, 0..=51.  Carried in the PPS (`init_qp_minus26`) with a
    /// zero slice delta, which also seeds the CABAC context models.
    pub qp: i32,
    /// Emit weighted-prediction syntax (PPS `weighted_pred_flag` /
    /// `weighted_bipred_flag` plus a per-slice `pred_weight_table`).
    /// Per-slice luma gain/offset fitting decides whether a table
    /// carries non-default weights; when it does not help, the table
    /// signals the defaults at denom 0, which reproduces the
    /// unweighted prediction exactly.  `false` writes the pre-stage-6
    /// streams (flags clear, no tables) byte-for-byte.
    pub weighted: bool,
}

/// MSB-first bit writer for the Exp-Golomb header syntax.
struct BitWriter {
    bits: Vec<u8>,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter { bits: Vec::new() }
    }

    fn u(&mut self, v: u32, n: u32) {
        for k in (0..n).rev() {
            self.bits.push(((v >> k) & 1) as u8);
        }
    }

    fn ue(&mut self, v: u32) {
        let v = v + 1;
        let n = 31 - v.leading_zeros();
        for _ in 0..n {
            self.bits.push(0);
        }
        self.u(v, n + 1);
    }

    fn se(&mut self, v: i32) {
        let k = if v == 0 {
            0
        } else if v > 0 {
            2 * v as u32 - 1
        } else {
            (-2 * v) as u32
        };
        self.ue(k);
    }

    fn flag(&mut self, b: bool) {
        self.bits.push(b as u8);
    }

    /// byte_alignment(): one set bit, then zeros to a byte boundary.
    fn align_one(&mut self) {
        self.bits.push(1);
        while self.bits.len() % 8 != 0 {
            self.bits.push(0);
        }
    }

    /// rbsp_trailing_bits(): one set bit, then zeros to a byte boundary.
    fn trailing(&mut self) {
        self.align_one();
    }

    fn into_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity((self.bits.len() + 7) / 8);
        for chunk in self.bits.chunks(8) {
            let mut b = 0u8;
            for &bit in chunk {
                b = (b << 1) | bit;
            }
            b <<= 8 - chunk.len();
            out.push(b);
        }
        out
    }
}

/// CABAC encoder mirroring the decoder's interval process: the low
/// register is 32 bits, the range is the 9-bit spec range scaled by
/// 2^23, renormalisation emits the top bit of `low`, and additions that
/// carry past 32 bits increment the already-emitted bit stream.
struct CabacEncoder<'m> {
    models: &'m mut [ContextModel],
    low: u64,
    width: u64,
    bits: Vec<u8>,
}

const SCALE: u64 = 1 << 23;

impl<'m> CabacEncoder<'m> {
    fn new(models: &'m mut [ContextModel]) -> Self {
        CabacEncoder {
            models,
            low: 0,
            width: 510 * SCALE,
            bits: Vec::new(),
        }
    }

    fn carry(&mut self) {
        let mut i = self.bits.len();
        while i > 0 && self.bits[i - 1] == 1 {
            self.bits[i - 1] = 0;
            i -= 1;
        }
        if i > 0 {
            self.bits[i - 1] = 1;
        } else {
            self.bits.insert(0, 1);
        }
    }

    fn add_low(&mut self, add: u64) {
        self.low += add;
        if self.low >= 1 << 32 {
            self.carry();
            self.low -= 1 << 32;
        }
    }

    fn renorm(&mut self) {
        while self.width < 256 * SCALE {
            self.bits.push(((self.low >> 31) & 1) as u8);
            self.low = (self.low << 1) & 0xffff_ffff;
            self.width <<= 1;
        }
    }

    fn encode_bin(&mut self, ctx: usize, bit: u32) {
        let (state, mps) = {
            let m = &self.models[ctx];
            (m.state, m.mps)
        };
        let range9 = (self.width >> 23) as u32;
        let lps = (LPS_TABLE[state as usize][((range9 >> 6) & 3) as usize] as u64) * SCALE;
        let mut add = 0u64;
        if bit as u8 == mps {
            self.width -= lps;
            self.models[ctx].state = NEXT_MPS[state as usize];
        } else {
            add = self.width - lps;
            self.width = lps;
            let model = &mut self.models[ctx];
            if state == 0 {
                model.mps ^= 1;
            }
            model.state = NEXT_LPS[state as usize];
        }
        if add != 0 {
            self.add_low(add);
        }
        self.renorm();
    }

    fn encode_bypass(&mut self, bit: u32) {
        let half = self.width >> 1;
        if bit != 0 {
            self.add_low(half);
            self.width -= half;
        } else {
            self.width = half;
        }
        self.renorm();
    }

    fn encode_terminate(&mut self, bit: u32) {
        self.width -= 2 * SCALE;
        if bit != 0 {
            let add = self.width;
            self.add_low(add);
        }
        self.renorm();
    }

    /// Flushes `nbytes` from the top of the low register, as every CABAC
    /// termination does (the decoder reads two bytes of lookahead).
    fn flush_bytes(&mut self, nbytes: usize) {
        for _ in 0..nbytes * 8 {
            self.bits.push(((self.low >> 31) & 1) as u8);
            self.low = (self.low << 1) & 0xffff_ffff;
        }
    }

    fn into_bytes(mut self) -> Vec<u8> {
        // cabac_zero_bits + rbsp_trailing_bit: zeros to a byte boundary,
        // a set bit, then zeros to the next boundary.
        while self.bits.len() % 8 != 0 {
            self.bits.push(0);
        }
        self.bits.push(1);
        while self.bits.len() % 8 != 0 {
            self.bits.push(0);
        }
        let mut out = Vec::with_capacity((self.bits.len() + 7) / 8);
        for chunk in self.bits.chunks(8) {
            let mut b = 0u8;
            for &bit in chunk {
                b = (b << 1) | bit;
            }
            b <<= 8 - chunk.len();
            out.push(b);
        }
        out
    }
}

fn nal_unit(nal_type: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = vec![0, 0, 0, 1, nal_type << 1, 0x01];
    out.extend_from_slice(&oc_hevc::bitreader::rbsp_to_ebsp(rbsp));
    out
}

fn write_ptl(w: &mut BitWriter) {
    w.u(0, 2); // general_profile_space
    w.flag(false); // general_tier_flag
    w.u(1, 5); // general_profile_idc (Main)
    w.u(0x6000_0000, 32); // compatibility flags
    for _ in 0..6 {
        w.u(0, 8); // constraint indicator flags
    }
    w.u(120, 8); // general_level_idc (4.0)
}

fn vps_nal() -> Vec<u8> {
    let mut w = BitWriter::new();
    w.u(0, 4); // vps_video_parameter_set_id
    w.flag(true); // vps_base_layer_internal_flag
    w.flag(true); // vps_base_layer_available_flag
    w.u(0, 6); // vps_max_layers_minus1
    w.u(0, 3); // vps_max_sub_layers_minus1
    w.flag(true); // vps_temporal_id_nesting_flag
    w.u(0xffff, 16); // vps_reserved_ffff_16bits
    write_ptl(&mut w);
    w.flag(false); // vps_sub_layer_ordering_info_present_flag
    w.ue(5); // vps_max_dec_pic_buffering_minus1 (mirrors the SPS)
    w.ue(2); // vps_max_num_reorder_pics (mirrors the SPS)
    w.ue(0); // vps_max_latency_increase_plus1
    w.u(0, 6); // vps_max_layer_id
    w.ue(0); // vps_num_layer_sets_minus1
    w.flag(false); // vps_timing_info_present_flag
    w.flag(false); // vps_extension_flag
    w.trailing();
    nal_unit(32, &w.into_bytes())
}

fn sps_nal(cfg: &Config) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.u(0, 4); // sps_video_parameter_set_id
    w.u(0, 3); // sps_max_sub_layers_minus1
    w.flag(true); // sps_temporal_id_nesting_flag
    write_ptl(&mut w);
    w.ue(0); // sps_seq_parameter_set_id
    w.ue(1); // chroma_format_idc (4:2:0)
    w.ue(cfg.width);
    w.ue(cfg.height);
    w.flag(false); // conformance_window_flag
    w.ue(0); // bit_depth_luma_minus8
    w.ue(0); // bit_depth_chroma_minus8
    w.ue(0); // log2_max_pic_order_cnt_lsb_minus4
    w.flag(false); // sps_sub_layer_ordering_info_present_flag
    w.ue(5); // sps_max_dec_pic_buffering_minus1 (both GOP anchors plus B pictures)
    w.ue(2); // sps_max_num_reorder_pics (I-B-B-P GOP depth)
    w.ue(0); // sps_max_latency_increase_plus1
    w.ue(0); // log2_min_luma_coding_block_size_minus3 -> 8
    w.ue(3); // log2_diff_max_min_luma_coding_block_size -> CTB 64
    w.ue(0); // log2_min_luma_transform_block_size_minus2 -> 4
    w.ue(3); // log2_diff_max_min_luma_transform_block_size -> TU 32
    w.ue(3); // max_transform_hierarchy_depth_inter (TU32 -> TU8 splits)
    w.ue(3); // max_transform_hierarchy_depth_intra (TU32 -> TU8 splits)
    w.flag(false); // scaling_list_enabled_flag
    w.flag(false); // amp_enabled_flag
    w.flag(false); // sample_adaptive_offset_enabled_flag
    w.flag(false); // pcm_enabled_flag
    w.ue(0); // num_short_term_ref_pic_sets
    w.flag(false); // long_term_ref_pics_present_flag
    w.flag(false); // sps_temporal_mvp_enabled_flag
    w.flag(false); // strong_intra_smoothing_enabled_flag
    w.flag(false); // vui_parameters_present_flag
    w.flag(false); // sps_extension_present_flag
    w.trailing();
    nal_unit(33, &w.into_bytes())
}

fn pps_nal(cfg: &Config) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.ue(0); // pps_pic_parameter_set_id
    w.ue(0); // pps_seq_parameter_set_id
    w.flag(false); // dependent_slice_segments_enabled_flag
    w.flag(false); // output_flag_present_flag
    w.u(0, 3); // num_extra_slice_header_bits
    w.flag(false); // sign_data_hiding_enabled_flag
    w.flag(false); // cabac_init_present_flag
    w.ue(0); // num_ref_idx_l0_default_active_minus1
    w.ue(0); // num_ref_idx_l1_default_active_minus1
    w.se(cfg.qp - 26); // init_qp_minus26
    w.flag(false); // constrained_intra_pred_flag
    w.flag(false); // transform_skip_enabled_flag
    w.flag(false); // cu_qp_delta_enabled_flag
    w.se(0); // pps_cb_qp_offset
    w.se(0); // pps_cr_qp_offset
    w.flag(false); // pps_slice_chroma_qp_offsets_present_flag
    w.flag(cfg.weighted); // weighted_pred_flag
    w.flag(cfg.weighted); // weighted_bipred_flag
    w.flag(false); // transquant_bypass_enabled_flag
    w.flag(false); // tiles_enabled_flag
    w.flag(false); // entropy_coding_sync_enabled_flag
    w.flag(false); // pps_loop_filter_across_slices_enabled_flag
    w.flag(true); // pps_deblocking_filter_control_present_flag
    w.flag(false); // pps_deblocking_filter_override_enabled_flag
    w.flag(true); // pps_disable_deblocking_filter_flag
    w.flag(false); // pps_scaling_list_data_present_flag
    w.flag(false); // lists_modification_present_flag
    w.ue(0); // log2_parallel_merge_level_minus2
    w.flag(false); // slice_segment_header_extension_present_flag
    w.flag(false); // pps_extension_present_flag
    w.trailing();
    nal_unit(34, &w.into_bytes())
}

/// Per-slice weighted-prediction parameters (H.265 7.3.9.3 / 8.5.3.4)
/// reduced to this encoder's single reference per list: index 0 of
/// each list carries the fitted entry, the other lists/components
/// follow the same rule.  At 8-bit depth the denominators enter the
/// sample combination as `log2wd = denom + 6` (the 14-bit stage of
/// `mc_plane14`); chroma uses `luma_denom + delta_chroma_denom`
/// (clamped at 0, as the decoder derives it).  The identity table
/// (denom 0, weight 1, offset 0) reproduces the unweighted rounding
/// exactly, which the fallback path signals when no gain fit helps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SliceWeights {
    luma_denom: u32,
    delta_chroma_denom: i32,
    /// `(weight, offset)` per list, reference index 0.
    luma: [[(i32, i32); 1]; 2],
    /// `(weight, offset)` of Cb and Cr per list, reference index 0.
    chroma: [[[(i32, i32); 2]; 1]; 2],
}

impl SliceWeights {
    fn identity() -> SliceWeights {
        SliceWeights {
            luma_denom: 0,
            delta_chroma_denom: 0,
            luma: [[(1, 0)], [(1, 0)]],
            chroma: [[[(1, 0), (1, 0)]], [[(1, 0), (1, 0)]]],
        }
    }

    /// Effective (identity-equivalent) table at `denom`: every entry
    /// carries the spec default `(1 << denom_c, 0)` for its component.
    fn defaults_at(luma_denom: u32, delta_chroma_denom: i32) -> SliceWeights {
        let mk = |denom: u32| (1i32 << denom, 0);
        let luma_d = luma_denom;
        let chroma_d = (luma_denom as i32 + delta_chroma_denom).max(0) as u32;
        SliceWeights {
            luma_denom,
            delta_chroma_denom,
            luma: [[mk(luma_d)], [mk(luma_d)]],
            chroma: [[[mk(chroma_d), mk(chroma_d)]], [[mk(chroma_d), mk(chroma_d)]]],
        }
    }

    fn denom_of(&self, c: usize) -> u32 {
        if c == 0 {
            self.luma_denom
        } else {
            (self.luma_denom as i32 + self.delta_chroma_denom).max(0) as u32
        }
    }

    fn weight_of(&self, list: usize, c: usize) -> (i32, i32) {
        if c == 0 {
            self.luma[list][0]
        } else {
            self.chroma[list][0][c - 1]
        }
    }

    /// True when every entry equals its component default, so the
    /// slice table can signal it with all flags clear.
    fn is_default(&self) -> bool {
        let d0 = (1i32 << self.luma_denom, 0);
        let dc = (1i32 << self.denom_of(1), 0);
        self.luma.iter().all(|l| l[0] == d0)
            && self.chroma.iter().all(|l| l[0].iter().all(|&v| v == dc))
    }
}

/// Writes `pred_weight_table()` (7.3.9.3) in the exact order the
/// decoder parses it: `luma_log2_weight_denom` ue(v), then
/// `delta_chroma_log2_weight_denom` se(v) (present whenever the
/// chroma format is non-monochrome; this encoder is always 4:2:0),
/// then per active list the `luma_weight_lX_flag` for the single
/// reference, the `chroma_weight_lX_flag`, and the flagged entries'
/// `(weight, offset)` se(v) pairs (luma, then Cb/Cr when flagged).
/// The signalled weight is an offset from the default `(1 << denom)`:
/// the effective weight is `signalled + (1 << denom)` (libx265
/// signals -65 at denom 7 for a 0.5 gain), so the writer subtracts
/// the default.  Only non-default luma entries are flagged; chroma
/// always keeps its default (flags clear), so with delta 0 its
/// effective weight is 1 at any luma denominator.
fn write_pred_weight_table(w: &mut BitWriter, is_b: bool, wp: &SliceWeights) {
    w.ue(wp.luma_denom);
    w.se(wp.delta_chroma_denom);
    let num_lists = if is_b { 2 } else { 1 };
    for list in 0..num_lists {
        let lw = wp.luma[list][0];
        let lflag = lw != (1i32 << wp.luma_denom, 0);
        w.flag(lflag);
        w.flag(false); // chroma_weight flag: default weights/offsets
        if lflag {
            w.se(lw.0 - (1i32 << wp.luma_denom));
            w.se(lw.1);
        }
    }
}

/// Single-list weighted combination at 8-bit depth (8.5.3.4):
/// `clip(((a*w + (1 << (log2wd-1))) >> log2wd) + offset)` with
/// `log2wd = denom + 6` for the 14-bit `a` (sample << 6); the offset
/// shift is 0 at bit depth 8.
fn weighted_single14(a: i32, wt_off: (i32, i32), denom: u32) -> i32 {
    let log2wd = denom + 6;
    let off = 1i32 << (log2wd - 1);
    (((a * wt_off.0 + off) >> log2wd) + wt_off.1).clamp(0, 255)
}

/// Bi-predictive weighted combination (8.5.3.4):
/// `clip((a*w0 + b*w1 + ((o0+o1+1) << log2wd)) >> (log2wd+1))`.
fn weighted_bi14(a: i32, b: i32, w0: (i32, i32), w1: (i32, i32), denom: u32) -> i32 {
    let log2wd = denom + 6;
    let rnd = (w0.1 + w1.1 + 1) << log2wd;
    ((a * w0.0 + b * w1.0 + rnd) >> (log2wd + 1)).clamp(0, 255)
}

/// Prediction source for one coding unit: an intra mode, or an
/// inter motion vector in quarter-luma-sample units (HEVC syntax
/// units; fractional values use the subpel interpolation filters).
/// Inter prediction parameters: per-list motion vectors in
/// quarter-luma units and which lists are used, plus the slice's
/// weighted-prediction table (identity until a gain fit replaces it).
/// Reference pictures are passed separately as [L0, L1] (index 0/1).
#[derive(Clone, Copy)]
struct InterPred {
    mv: [[i32; 2]; 2],
    used: [bool; 2],
    wp: SliceWeights,
}

impl InterPred {
    fn l0(mv: [i32; 2]) -> InterPred {
        InterPred { mv: [mv, [0, 0]], used: [true, false], wp: SliceWeights::identity() }
    }
    fn l1(mv: [i32; 2]) -> InterPred {
        InterPred { mv: [[0, 0], mv], used: [false, true], wp: SliceWeights::identity() }
    }
    fn bi(mv0: [i32; 2], mv1: [i32; 2]) -> InterPred {
        InterPred { mv: [mv0, mv1], used: [true, true], wp: SliceWeights::identity() }
    }
    fn from_motion(m: &oc_hevc::motion::Motion) -> InterPred {
        InterPred {
            mv: [
                [m.mv[0][0] as i32, m.mv[0][1] as i32],
                [m.mv[1][0] as i32, m.mv[1][1] as i32],
            ],
            used: m.used,
            wp: SliceWeights::identity(),
        }
    }
    fn with_weights(mut self, wp: SliceWeights) -> InterPred {
        self.wp = wp;
        self
    }
}

#[derive(Clone, Copy)]
enum Pred {
    Intra(u8),
    Inter(InterPred),
}

/// Snapshot of a reconstructed picture used as the next frame's P-slice
/// reference (the encoder replica of the decoder DPB's previous picture).
struct RefPic {
    planes: [Vec<u16>; 3],
    pw: [usize; 3],
    ph: [usize; 3],
}

fn snapshot(pic: &oc_hevc::picture::Picture) -> RefPic {
    RefPic {
        planes: [
            pic.plane(0).data.clone(),
            pic.plane(1).data.clone(),
            pic.plane(2).data.clone(),
        ],
        pw: [pic.plane(0).width, pic.plane(1).width, pic.plane(2).width],
        ph: [pic.plane(0).height, pic.plane(1).height, pic.plane(2).height],
    }
}

fn ref_sample(refpic: &RefPic, c: usize, x: i32, y: i32) -> u16 {
    let sx = x.clamp(0, refpic.pw[c] as i32 - 1) as usize;
    let sy = y.clamp(0, refpic.ph[c] as i32 - 1) as usize;
    refpic.planes[c][sy * refpic.pw[c] + sx]
}

/// Luma subpel interpolation taps (H.265 table 8-5), one row per
/// quarter-sample fraction; row 0 is the identity (handled without
/// taps, as in the decoder).
const QPEL_TAPS: [[i32; 8]; 8] = [
    [0; 8],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [1, -5, 17, 58, -10, 4, -1, 0],
    [0; 8],
    [0; 8],
    [0; 8],
    [0; 8],
];
/// Chroma subpel interpolation taps (H.265 table 8-6), eighth-sample
/// fractions, first four coefficients used.
const EPEL_TAPS: [[i32; 8]; 8] = [
    [0; 8],
    [-2, 58, 10, -2, 0, 0, 0, 0],
    [-4, 54, 16, -2, 0, 0, 0, 0],
    [-6, 46, 28, -4, 0, 0, 0, 0],
    [-4, 36, 36, -4, 0, 0, 0, 0],
    [-4, 28, 46, -6, 0, 0, 0, 0],
    [-2, 16, 54, -4, 0, 0, 0, 0],
    [-2, 10, 58, -2, 0, 0, 0, 0],
];
const QPEL_EXTRA_BEFORE: [usize; 8] = [0, 3, 3, 2, 0, 0, 0, 0];
const QPEL_EXTRA_AFTER: [usize; 8] = [0, 3, 4, 4, 0, 0, 0, 0];

/// Motion-compensated prediction samples of one component block at
/// 14-bit precision (sample << 6), mirroring the decoder's mc_plane
/// at 8-bit depth (where the first-pass shift is 0, so the separable
/// two-pass form below is exact).  `mv` is in quarter-luma units;
/// chroma coordinates are the component's own, with the vector
/// rescaled to eighth samples as in 8.5.3.3.2.
fn mc_plane14(refpic: &RefPic, c: usize, x: usize, y: usize, w: usize, h: usize, mv: [i32; 2]) -> Vec<i32> {
    let chroma = c != 0;
    let (xf, yf, xi, yi) = if chroma {
        // Callers pass component coordinates (already halved); the
        // vector rescales to eighth chroma samples (8.5.3.3.2):
        // mv * 2 / sub_w with sub_w = 2 for 4:2:0.
        let mvx = mv[0];
        let mvy = mv[1];
        (
            (mvx & 7) as usize,
            (mvy & 7) as usize,
            x as i32 + (mvx >> 3),
            y as i32 + (mvy >> 3),
        )
    } else {
        (
            (mv[0] & 3) as usize,
            (mv[1] & 3) as usize,
            x as i32 + (mv[0] >> 2),
            y as i32 + (mv[1] >> 2),
        )
    };
    let (taps, nh): (&[[i32; 8]; 8], usize) = if chroma {
        (&EPEL_TAPS, 4)
    } else {
        (&QPEL_TAPS, 8)
    };
    let (before, after): ([usize; 8], [usize; 8]) = if chroma {
        ([0, 1, 1, 1, 1, 1, 1, 1], [0, 2, 2, 2, 2, 2, 2, 2])
    } else {
        (QPEL_EXTRA_BEFORE, QPEL_EXTRA_AFTER)
    };
    let mut out = vec![0i32; w * h];
    if xf == 0 && yf == 0 {
        for j in 0..h {
            for i in 0..w {
                out[j * w + i] = ref_sample(refpic, c, xi + i as i32, yi + j as i32) as i32 * 64;
            }
        }
        return out;
    }
    let (eb, tb, ta) = (before[xf], before[yf], after[yf]);
    let hh = tb + h + ta;
    let mut tmp = vec![0i32; w * hh];
    let ht = &taps[xf];
    for r in 0..hh {
        let sy = yi + r as i32 - tb as i32;
        for i in 0..w {
            tmp[r * w + i] = if xf == 0 {
                ref_sample(refpic, c, xi + i as i32, sy) as i32
            } else {
                let sx = xi + i as i32 - eb as i32;
                let mut acc = 0i32;
                for k in 0..nh {
                    acc += ht[k] * ref_sample(refpic, c, sx + k as i32, sy) as i32;
                }
                acc
            };
        }
    }
    let vshift = if xf == 0 { 0 } else { 6 };
    let vt = &taps[yf];
    for j in 0..h {
        if yf == 0 {
            out[j * w..(j + 1) * w].copy_from_slice(&tmp[j * w..(j + 1) * w]);
            continue;
        }
        for i in 0..w {
            let mut acc = 0i32;
            for k in 0..nh {
                if vt[k] != 0 {
                    acc += vt[k] * tmp[(j + k) * w + i];
                }
            }
            out[j * w + i] = acc >> vshift;
        }
    }
    out
}

/// Final single-reference rounding/clamp of mc_plane14 output
/// (8.5.3.4 at 8-bit depth: (a + 32) >> 6, clipped).
fn mc_round14(v: i32) -> i32 {
    ((v + 32) >> 6).clamp(0, 255)
}

/// Combined prediction sample at 14-bit precision for one list
/// entry, weighted by the slice table carried in `ip` (8.5.3.4 at
/// 8-bit depth).  With the identity table this is the plain
/// single-reference rounding / bi-prediction average.
fn predict_inter_gen(
    pic: &mut oc_hevc::picture::Picture,
    refs: &[&RefPic; 2],
    c: usize,
    x: usize,
    y: usize,
    n: usize,
    ip: InterPred,
) {
    let pw = pic.plane(c).width;
    let plane = pic.plane_mut(c);
    match (ip.used[0], ip.used[1]) {
        (true, false) => {
            let pred = mc_plane14(refs[0], c, x, y, n, n, ip.mv[0]);
            let (w, d) = (ip.wp.weight_of(0, c), ip.wp.denom_of(c));
            for j in 0..n {
                for i in 0..n {
                    plane.data[(y + j) * pw + x + i] = weighted_single14(pred[j * n + i], w, d) as u16;
                }
            }
        }
        (false, true) => {
            let pred = mc_plane14(refs[1], c, x, y, n, n, ip.mv[1]);
            let (w, d) = (ip.wp.weight_of(1, c), ip.wp.denom_of(c));
            for j in 0..n {
                for i in 0..n {
                    plane.data[(y + j) * pw + x + i] = weighted_single14(pred[j * n + i], w, d) as u16;
                }
            }
        }
        (true, true) => {
            let a = mc_plane14(refs[0], c, x, y, n, n, ip.mv[0]);
            let b = mc_plane14(refs[1], c, x, y, n, n, ip.mv[1]);
            let (w0, w1, d) = (
                ip.wp.weight_of(0, c),
                ip.wp.weight_of(1, c),
                ip.wp.denom_of(c),
            );
            for j in 0..n {
                for i in 0..n {
                    let v = weighted_bi14(a[j * n + i], b[j * n + i], w0, w1, d);
                    plane.data[(y + j) * pw + x + i] = v as u16;
                }
            }
        }
        (false, false) => {
            for j in 0..n {
                for i in 0..n {
                    plane.data[(y + j) * pw + x + i] = 0;
                }
            }
        }
    }
}

/// SAD of the 64x64 block at (x, y) under a generalised (possibly
/// bi-predictive) motion spec, using the filtered prediction.
fn block_sad_gen(
    orig: &[(&[u8], usize); 3],
    refs: &[&RefPic; 2],
    x: usize,
    y: usize,
    ip: InterPred,
) -> u64 {
    let mut sad = 0u64;
    for c in 0..3 {
        let (cx, cy, n) = if c == 0 { (x, y, 64usize) } else { (x / 2, y / 2, 32usize) };
        let pa = if ip.used[0] { Some(mc_plane14(refs[0], c, cx, cy, n, n, ip.mv[0])) } else { None };
        let pb = if ip.used[1] { Some(mc_plane14(refs[1], c, cx, cy, n, n, ip.mv[1])) } else { None };
        let (src, stride) = orig[c];
        for j in 0..n {
            for i in 0..n {
                let o = src[(cy + j) * stride + cx + i] as i32;
                let d = ip.wp.denom_of(c);
                let v = match (&pa, &pb) {
                    (Some(a), Some(b)) => weighted_bi14(
                        a[j * n + i],
                        b[j * n + i],
                        ip.wp.weight_of(0, c),
                        ip.wp.weight_of(1, c),
                        d,
                    ),
                    (Some(a), None) => weighted_single14(a[j * n + i], ip.wp.weight_of(0, c), d),
                    (None, Some(b)) => weighted_single14(b[j * n + i], ip.wp.weight_of(1, c), d),
                    (None, None) => 0,
                };
                sad += (o - v).unsigned_abs() as u64;
            }
        }
    }
    sad
}

/// SAD of the 64x64 block at (x, y) against the reference at a
/// fractional (quarter-unit) MV, using the filtered prediction.
/// Motion estimation searches with the identity table; the mode
/// decision rescores its winner under the slice's fitted weights
/// through `block_sad_frac_w`.
fn block_sad_frac(
    orig: &[(&[u8], usize); 3],
    refpic: &RefPic,
    x: usize,
    y: usize,
    mv: [i32; 2],
) -> u64 {
    block_sad_frac_w(orig, refpic, x, y, mv, &SliceWeights::identity())
}

/// As `block_sad_frac`, scoring the weighted prediction of list 0
/// (this encoder's fitted B weights are symmetric across lists, so
/// one table serves either single-list rescoring).
fn block_sad_frac_w(
    orig: &[(&[u8], usize); 3],
    refpic: &RefPic,
    x: usize,
    y: usize,
    mv: [i32; 2],
    wp: &SliceWeights,
) -> u64 {
    let mut sad = 0u64;
    for c in 0..3 {
        let (cx, cy, n) = if c == 0 { (x, y, 64usize) } else { (x / 2, y / 2, 32usize) };
        let pred = mc_plane14(refpic, c, cx, cy, n, n, mv);
        let (w, d) = (wp.weight_of(0, c), wp.denom_of(c));
        let (src, stride) = orig[c];
        for j in 0..n {
            for i in 0..n {
                let o = src[(cy + j) * stride + cx + i] as i32;
                sad += (o - weighted_single14(pred[j * n + i], w, d)).unsigned_abs() as u64;
            }
        }
    }
    sad
}

/// SAD of the 64x64 block at (x, y) against the reference at MV
/// (orig planes are the source picture's tight 4:2:0 planes).
fn block_sad(
    orig: &[(&[u8], usize); 3],
    refpic: &RefPic,
    x: usize,
    y: usize,
    mvx: i32,
    mvy: i32,
) -> u64 {
    let mut sad = 0u64;
    for c in 0..3 {
        let (cx, cy, n, cmvx, cmvy) = if c == 0 {
            (x, y, 64usize, mvx, mvy)
        } else {
            (x / 2, y / 2, 32usize, mvx / 2, mvy / 2)
        };
        let (src, stride) = orig[c];
        for j in 0..n {
            for i in 0..n {
                let o = src[(cy + j) * stride + cx + i] as i32;
                let r = ref_sample(refpic, c, (cx + i) as i32 + cmvx, (cy + j) as i32 + cmvy) as i32;
                sad += (o - r).unsigned_abs() as u64;
            }
        }
    }
    sad
}

/// Hierarchical motion estimation for one 64x64 block: coarse
/// full search at step 8 over ±32 whole samples, even-step then
/// odd-step integer refinement (exact-copy SAD), then a ±3
/// quarter-sample refinement scored with the filtered prediction.
/// Returns the winning MV in quarter-luma units and its SAD.
fn estimate_motion(
    orig: &[(&[u8], usize); 3],
    refpic: &RefPic,
    x: usize,
    y: usize,
) -> (i32, i32, u64) {
    let mut best = (0i32, 0i32, u64::MAX);
    let mut mvx = -32i32;
    while mvx <= 32 {
        let mut mvy = -32i32;
        while mvy <= 32 {
            let sad = block_sad(orig, refpic, x, y, mvx, mvy);
            if sad < best.2 {
                best = (mvx, mvy, sad);
            }
            mvy += 8;
        }
        mvx += 8;
    }
    for &(step, incr) in &[(6i32, 2i32), (2, 1)] {
        let (bx, by, _) = best;
        let mut dx = -step;
        while dx <= step {
            let mut dy = -step;
            while dy <= step {
                let (nx, ny) = (bx + dx, by + dy);
                if nx.abs() <= 32 && ny.abs() <= 32 {
                    let sad = block_sad(orig, refpic, x, y, nx, ny);
                    if sad < best.2 {
                        best = (nx, ny, sad);
                    }
                }
                dy += incr;
            }
            dx += incr;
        }
    }
    // Quarter-sample refinement around the integer winner.
    let (bx, by, _) = best;
    let mut best_q = (bx * 4, by * 4, u64::MAX);
    for dx in -3..=3i32 {
        for dy in -3..=3i32 {
            let q = [bx * 4 + dx, by * 4 + dy];
            let sad = block_sad_frac(orig, refpic, x, y, q);
            if sad < best_q.2 {
                best_q = (q[0], q[1], sad);
            }
        }
    }
    best_q
}

/// AMVP candidate list for the 64x64 PU at (x, y) in the constrained
/// encoder setup (single reference picture at POC-1, so every spatial
/// candidate has the same temporal distance and no MV scaling applies;
/// temporal MVP is disabled in the SPS).  Mirrors the decoder's
/// derivation reduced to that case: A = below-left/left CU motion,
/// B = above-right/above/above-left, B serving as A when no A exists,
/// zero fill to two entries.
fn amvp_candidates(pic: &oc_hevc::picture::Picture, x: usize, y: usize) -> [[i32; 2]; 2] {
    let (w, h) = (pic.plane(0).width as i32, pic.plane(0).height as i32);
    let mv_of = |px: i32, py: i32| -> Option<[i32; 2]> {
        if px < 0 || py < 0 || px >= w || py >= h {
            return None;
        }
        let m = pic.info.motion_at(px as usize, py as usize);
        if m.used[0] {
            Some([m.mv[0][0] as i32, m.mv[0][1] as i32])
        } else {
            None
        }
    };
    let (x, y) = (x as i32, y as i32);
    let a = mv_of(x - 1, y + 64).or_else(|| mv_of(x - 1, y + 63));
    let b = mv_of(x + 64, y - 1)
        .or_else(|| mv_of(x + 63, y - 1))
        .or_else(|| mv_of(x - 1, y - 1));
    let mut out = [[0i32; 2]; 2];
    let mut n = 0usize;
    if let Some(c0) = a.or(b) {
        out[n] = c0;
        n += 1;
        if a.is_some() {
            if let Some(bv) = b {
                if bv != out[0] {
                    out[n] = bv;
                }
            }
        }
    }
    out
}

/// Candidate equality of H.265 8.5.3.1.2 (unused lists uncompared),
/// mirroring the decoder's Motion::same.
fn same_motion(a: &oc_hevc::motion::Motion, b: &oc_hevc::motion::Motion) -> bool {
    for i in 0..2 {
        if a.used[i] != b.used[i] {
            return false;
        }
        if a.used[i] && (a.mv[i] != b.mv[i] || a.ref_idx[i] != b.ref_idx[i]) {
            return false;
        }
    }
    true
}

/// Merge candidate list for a 64x64 P-slice CU (2Nx2N single PU),
/// mirroring the decoder's merge_list for this constrained grid:
/// spatial A1, B1, B0, B2 (A0 is never available in raster CTU order
/// at 64-alignment), no temporal candidate (temporal MVP disabled in
/// the SPS), zero-MV fill to the slice header's five candidates.
fn merge_candidates_p(
    pic: &oc_hevc::picture::Picture,
    x0: usize,
    y0: usize,
    w: usize,
) -> Vec<oc_hevc::motion::Motion> {
    use oc_hevc::picture::{PRED_INTRA, PRED_PCM};
    let mut out: Vec<oc_hevc::motion::Motion> = Vec::with_capacity(5);
    let mut idx_a1: Option<usize> = None;
    let mut idx_b1: Option<usize> = None;
    let spatial = |pic: &oc_hevc::picture::Picture, x: usize, y: usize| -> Option<oc_hevc::motion::Motion> {
        if matches!(pic.info.pred_at(x, y), PRED_INTRA | PRED_PCM) {
            None
        } else {
            Some(pic.info.motion_at(x, y))
        }
    };
    if x0 > 0 {
        if let Some(m) = spatial(pic, x0 - 1, y0 + 63) {
            idx_a1 = Some(out.len());
            out.push(m);
        }
    }
    if y0 > 0 {
        if let Some(b1) = spatial(pic, x0 + 63, y0 - 1) {
            let dup_a1 = idx_a1.map(|i| same_motion(&out[i], &b1)).unwrap_or(false);
            if dup_a1 {
                idx_b1 = idx_a1;
            } else {
                idx_b1 = Some(out.len());
                out.push(b1);
            }
        }
    }
    if y0 > 0 && x0 + 64 < w {
        if let Some(b0) = spatial(pic, x0 + 64, y0 - 1) {
            let dup = idx_b1.map(|i| same_motion(&out[i], &b0)).unwrap_or(false);
            if !dup {
                out.push(b0);
            }
        }
    }
    if x0 > 0 && y0 > 0 && out.len() != 4 {
        if let Some(b2) = spatial(pic, x0 - 1, y0 - 1) {
            let dup_b1 = idx_b1.map(|i| same_motion(&out[i], &b2)).unwrap_or(false);
            let dup_a1 = idx_a1.map(|i| same_motion(&out[i], &b2)).unwrap_or(false);
            if !dup_b1 && !dup_a1 {
                out.push(b2);
            }
        }
    }
    while out.len() < 5 {
        out.push(oc_hevc::motion::Motion {
            mv: [[0, 0], [0, 0]],
            ref_idx: [0, 0],
            used: [true, false],
        });
    }
    out
}

/// CU_SKIP context increment from the left/above neighbours' skip
/// flags (H.265 7.3.8.5), as the decoder derives it.
fn cu_skip_inc(pic: &oc_hevc::picture::Picture, x0: usize, y0: usize) -> usize {
    let mut inc = 0usize;
    if x0 > 0 && pic.info.skip[pic.info.index(x0 - 1, y0)] != 0 {
        inc += 1;
    }
    if y0 > 0 && pic.info.skip[pic.info.index(x0, y0 - 1)] != 0 {
        inc += 1;
    }
    inc
}

/// merge_idx (7.3.8.6): truncated unary, first bin context coded,
/// the rest bypass; no terminator when the index hits max-1.
fn encode_merge_idx(enc: &mut CabacEncoder<'_>, idx: usize, max: usize) {
    if max <= 1 {
        return;
    }
    if idx == 0 {
        enc.encode_bin(MERGE_IDX, 0);
        return;
    }
    enc.encode_bin(MERGE_IDX, 1);
    let mut cur = 1usize;
    while cur < max - 1 {
        if cur < idx {
            enc.encode_bypass(1);
            cur += 1;
        } else {
            enc.encode_bypass(0);
            break;
        }
    }
}

/// Exp-Golomb order-1 bypass coding (the inverse of the decoder's
/// `decode_bypass_egk(1)`).
fn encode_egk1(enc: &mut CabacEncoder<'_>, mut v: u32) {
    let mut n = 1u32;
    while v >= (1u32 << n) {
        enc.encode_bypass(1);
        v -= 1u32 << n;
        n += 1;
    }
    enc.encode_bypass(0);
    for k in (0..n).rev() {
        enc.encode_bypass((v >> k) & 1);
    }
}

/// mvd_coding (7.3.8.7): greater0 flags for x and y, then greater1
/// flags, then per component the Exp-Golomb remainder and sign bin.
fn encode_mvd(enc: &mut CabacEncoder<'_>, mvd: [i32; 2]) {
    let abs = [mvd[0].unsigned_abs(), mvd[1].unsigned_abs()];
    let g0 = [abs[0] > 0, abs[1] > 0];
    enc.encode_bin(ABS_MVD, g0[0] as u32);
    enc.encode_bin(ABS_MVD, g0[1] as u32);
    let g1 = [abs[0] > 1, abs[1] > 1];
    if g0[0] {
        enc.encode_bin(ABS_MVD + 1, g1[0] as u32);
    }
    if g0[1] {
        enc.encode_bin(ABS_MVD + 1, g1[1] as u32);
    }
    for c in 0..2 {
        if !g0[c] {
            continue;
        }
        if g1[c] {
            encode_egk1(enc, abs[c] - 2);
        }
        enc.encode_bypass((mvd[c] < 0) as u32);
    }
}

/// Most-probable-mode candidates for the 64x64 CU at (x, y), mirroring
/// the decoder derivation for a single-slice, tile-free picture.  The
/// encoder always signals index 0, so it needs the same candidate the
/// decoder will derive to run its prediction.
fn mpm_candidates(pic: &oc_hevc::picture::Picture, x: usize, y: usize) -> [u8; 3] {
    let dc = oc_hevc::intra::DC;
    let y0b = y % 64;
    let x0b = x % 64;
    let ctb_up = y >= 64;
    let ctb_left = x >= 64;
    let mut cand_up = if y > 0 && (ctb_up || y0b != 0) {
        pic.info.intra_luma_at(x, y - 1)
    } else {
        dc
    };
    let cand_left = if x > 0 && (ctb_left || x0b != 0) {
        pic.info.intra_luma_at(x - 1, y)
    } else {
        dc
    };
    if y0b == 0 {
        cand_up = dc;
    }
    if cand_left == cand_up {
        if cand_left < 2 {
            [oc_hevc::intra::PLANAR, oc_hevc::intra::DC, 26]
        } else {
            [
                cand_left,
                2 + ((cand_left as i32 - 3 + 32) & 31) as u8,
                2 + ((cand_left as i32 - 1) & 31) as u8,
            ]
        }
    } else {
        let c2 = if cand_left != oc_hevc::intra::PLANAR && cand_up != oc_hevc::intra::PLANAR {
            oc_hevc::intra::PLANAR
        } else if cand_left != oc_hevc::intra::DC && cand_up != oc_hevc::intra::DC {
            oc_hevc::intra::DC
        } else {
            26
        };
        [cand_left, cand_up, c2]
    }
}

/// Chroma QP for 4:2:0 with zero PPS/slice/CU offsets (H.265 table 8-10
/// mapping applied to the luma QP).
fn chroma_qp_420(qp_y: i32) -> i32 {
    const TABLE: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];
    let qp_i = qp_y.clamp(0, 57);
    if qp_i < 30 {
        qp_i
    } else if qp_i > 43 {
        qp_i - 6
    } else {
        TABLE[(qp_i - 30) as usize]
    }
}

/// Inverse (exact, f64) of the sampled DCT32 matrix the decoder's
/// inverse transform applies: M[j][i] = DCT32[(32/n)*j][i].
fn inverse_dct_matrix(n: usize) -> Vec<f64> {
    let fact = 32 / n;
    let mut a = vec![0f64; n * 2 * n];
    for j in 0..n {
        for i in 0..n {
            a[j * 2 * n + i] = oc_hevc::dct_table::DCT32[fact * j][i] as f64;
        }
        a[j * 2 * n + n + j] = 1.0;
    }
    for col in 0..n {
        let mut pivot = col;
        for r in col + 1..n {
            if a[r * 2 * n + col].abs() > a[pivot * 2 * n + col].abs() {
                pivot = r;
            }
        }
        if pivot != col {
            for k in 0..2 * n {
                a.swap(col * 2 * n + k, pivot * 2 * n + k);
            }
        }
        let d = a[col * 2 * n + col];
        for k in 0..2 * n {
            a[col * 2 * n + k] /= d;
        }
        for r in 0..n {
            if r != col {
                let f = a[r * 2 * n + col];
                if f != 0.0 {
                    for k in 0..2 * n {
                        let v = a[col * 2 * n + k] * f;
                        a[r * 2 * n + k] -= v;
                    }
                }
            }
        }
    }
    let mut inv = vec![0f64; n * n];
    for j in 0..n {
        for i in 0..n {
            inv[j * n + i] = a[j * 2 * n + n + i];
        }
    }
    inv
}

/// Forward-transforms one residual block and quantizes it.  The
/// decoder's two passes compute `M^T F M / (128 * 2^(20-bd))` (bd = 8
/// here; its first pass stores the intermediate transposed, which is
/// what makes the map M^T·F·M rather than M·F·M^T), so with A = M^-1
/// the coefficients matching a residual R are `F = A^T (R * scale) A`,
/// quantized by the exact per-level dequantizer step.  Any remaining
/// rounding difference against a "true" forward transform only changes
/// rate/distortion: the encoder reconstructs with the decoder's own
/// inverse transform below.
fn forward_levels(resid: &[i32], n: usize, qp: i32, inv: &[f64]) -> Vec<i32> {
    let log2 = n.trailing_zeros();
    let scale = 128.0 * 4096.0;
    // tmp = R * A, then F = A^T * tmp.
    let mut tmp = vec![0f64; n * n];
    for i in 0..n {
        for k in 0..n {
            let r = resid[i * n + k] as f64 * scale;
            if r != 0.0 {
                for j in 0..n {
                    tmp[i * n + j] += r * inv[k * n + j];
                }
            }
        }
    }
    let dq = oc_hevc::transform::dequantize(1, qp, 8, log2, 16).max(1) as f64;
    let mut levels = vec![0i32; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut f = 0f64;
            for k in 0..n {
                f += inv[k * n + i] * tmp[k * n + j];
            }
            levels[i * n + j] = (f / dq).round().clamp(-32768.0, 32767.0) as i32;
        }
    }
    levels
}

/// Prefix/suffix split of a last-significant coordinate, inverse of the
/// decoder's prefix loop: returns (prefix length, base value, suffix bits).
fn last_sig_split(v: usize, max: u32) -> (u32, usize, u32) {
    if v <= 3 {
        return (v as u32, 0, 0);
    }
    for lx in 4..=max {
        let bits = (lx >> 1) - 1;
        let base = ((1usize << ((lx >> 1) - 1)) * (2 + (lx & 1) as usize)) as usize;
        if v < base + (1usize << bits) {
            return (lx, base, bits);
        }
    }
    (max, 0, 0)
}

fn encode_last_sig_prefix(
    enc: &mut CabacEncoder<'_>,
    v: usize,
    max: u32,
    cidx: usize,
    log2_size: u32,
    y_axis: bool,
) -> (usize, u32) {
    let (lx, base, bits) = last_sig_split(v, max);
    for b in 0..lx {
        let ctx = oc_hevc::residual::last_sig_ctx(cidx, log2_size, b) + if y_axis { 18 } else { 0 };
        enc.encode_bin(ctx, 1);
    }
    if lx < max {
        let ctx = oc_hevc::residual::last_sig_ctx(cidx, log2_size, lx) + if y_axis { 18 } else { 0 };
        enc.encode_bin(ctx, 0);
    }
    (base, bits)
}

fn encode_last_sig_suffix(enc: &mut CabacEncoder<'_>, v: usize, base: usize, bits: u32) {
    let suffix = (v - base) as u32;
    for k in (0..bits).rev() {
        enc.encode_bypass((suffix >> k) & 1);
    }
}

/// Inverse of the decoder's coeff_abs_level_remaining (H.265 9.3.3.2):
/// truncated-Rice prefix for small values, Exp-Golomb order-k style
/// suffix beyond it.
fn encode_abs_remaining(enc: &mut CabacEncoder<'_>, remaining: u32, rice: u32) {
    let r = remaining as u64;
    if r < (3u64 << rice) {
        let prefix = (r >> rice) as u32;
        for _ in 0..prefix {
            enc.encode_bypass(1);
        }
        enc.encode_bypass(0);
        let suffix = (r & ((1u64 << rice) - 1)) as u32;
        for k in (0..rice).rev() {
            enc.encode_bypass((suffix >> k) & 1);
        }
        return;
    }
    let mut pm3 = 0u32;
    let (base, k) = loop {
        let base = ((1u64 << pm3) + 2) << rice;
        let k = pm3 + rice;
        if r < base + (1u64 << k) {
            break (base, k);
        }
        pm3 += 1;
    };
    for _ in 0..pm3 + 3 {
        enc.encode_bypass(1);
    }
    enc.encode_bypass(0);
    let suffix = (r - base) as u32;
    for kk in (0..k).rev() {
        enc.encode_bypass((suffix >> kk) & 1);
    }
}

/// Codes one transform block's quantized levels (raster order) with the
/// exact syntax of residual_coding: last-significant prefix/suffix,
/// coded-sub-block flags, significant flags, greater1/2 flags, signs
/// (sign_data_hiding is off in our PPS) and Rice/Exp-Golomb levels.
/// The block must contain at least one nonzero level.
fn encode_coeffs(
    enc: &mut CabacEncoder<'_>,
    levels: &[i32],
    log2_size: u32,
    cidx: usize,
    scan: u8,
) {
    use oc_hevc::contexts::{CODED_SUB_BLOCK, GT1, GT2, SIG_COEFF};
    let n = 1usize << log2_size;
    let cg_n = n / 4;
    let order = oc_hevc::residual::scan_order(log2_size, scan);

    // Last significant position in scan order.
    let mut num_coeff = 0usize;
    for (pos, &(x, y)) in order.iter().enumerate() {
        if levels[y as usize * n + x as usize] != 0 {
            num_coeff = pos;
        }
    }
    let (rx, ry) = order[num_coeff];
    // Coded last coordinates swap x/y for the vertical scan (the
    // decoder swaps them back after reading the suffixes).
    let (last_x, last_y) = if scan == oc_hevc::residual::SCAN_VERT {
        (ry, rx)
    } else {
        (rx, ry)
    };
    let max = (log2_size << 1) - 1;
    // Syntax order: x prefix, y prefix, x suffix, y suffix.
    let (base_x, bits_x) = encode_last_sig_prefix(enc, last_x as usize, max, cidx, log2_size, false);
    let (base_y, bits_y) = encode_last_sig_prefix(enc, last_y as usize, max, cidx, log2_size, true);
    encode_last_sig_suffix(enc, last_x as usize, base_x, bits_x);
    encode_last_sig_suffix(enc, last_y as usize, base_y, bits_y);

    let num_last_subset = num_coeff >> 4;
    let last_pos_in_cg = num_coeff & 15;
    let (lx_cg, ly_cg) = (rx as usize / 4, ry as usize / 4);

    let mut sig_group = vec![false; cg_n * cg_n];
    let mut greater1_ctx = 1usize;

    for i in (0..=num_last_subset).rev() {
        let (cx, cy) = (order[i * 16].0 as usize / 4, order[i * 16].1 as usize / 4);
        let last_subset = i == num_last_subset;

        // Levels in this coefficient group, by scan position in the group.
        let mut cg_levels = [0i32; 16];
        for pos in 0..16 {
            let (x, y) = order[i * 16 + pos];
            cg_levels[pos] = levels[y as usize * n + x as usize];
        }

        let right_coded = cx + 1 < cg_n && sig_group[cy * cg_n + cx + 1];
        let below_coded = cy + 1 < cg_n && sig_group[(cy + 1) * cg_n + cx];

        let mut implicit_non_zero = false;
        let coded = if !last_subset && i > 0 {
            let ctx_cg = (right_coded as usize) + (below_coded as usize);
            let ctx = CODED_SUB_BLOCK + ctx_cg.min(1) + if cidx > 0 { 2 } else { 0 };
            let flag = cg_levels.iter().any(|&v| v != 0);
            enc.encode_bin(ctx, flag as u32);
            implicit_non_zero = flag;
            flag
        } else {
            (cx == lx_cg && cy == ly_cg) || (cx == 0 && cy == 0)
        };
        sig_group[cy * cg_n + cx] = coded;
        if !coded {
            continue;
        }

        let prev_sig = right_coded as usize + 2 * below_coded as usize;
        let (row, cg_offset) = if log2_size == 2 {
            (0, if cidx != 0 { 27 } else { 0 })
        } else {
            let cg_offset = if cidx == 0 {
                let extra = if cx > 0 || cy > 0 { 3 } else { 0 };
                extra
                    + if log2_size == 3 {
                        if scan == oc_hevc::residual::SCAN_DIAG { 9 } else { 15 }
                    } else {
                        21
                    }
            } else if log2_size == 3 {
                27 + 9
            } else {
                27 + 12
            };
            (prev_sig + 1, cg_offset)
        };

        // Significant positions, descending; the last subset's final
        // position is implicit (it is the last significant coefficient).
        let mut positions: Vec<usize> = Vec::new();
        if last_subset {
            positions.push(last_pos_in_cg);
        }
        let n_end: i32 = if last_subset {
            last_pos_in_cg as i32 - 1
        } else {
            15
        };
        if n_end >= 0 {
            let map = &oc_hevc::residual::CTX_IDX_MAP[scan as usize];
            let base = row * 16;
            let mut pos = n_end as usize;
            while pos > 0 {
                let ctx = SIG_COEFF + map[base + pos] as usize + cg_offset;
                let flag = cg_levels[pos] != 0;
                enc.encode_bin(ctx, flag as u32);
                if flag {
                    positions.push(pos);
                }
                pos -= 1;
            }
            if implicit_non_zero && positions.is_empty() {
                positions.push(0);
            } else {
                let dc_offset = if i == 0 {
                    if cidx == 0 { 0 } else { 27 }
                } else {
                    2 + cg_offset
                };
                let flag = cg_levels[0] != 0;
                enc.encode_bin(SIG_COEFF + dc_offset, flag as u32);
                if flag {
                    positions.push(0);
                }
            }
        }
        if positions.is_empty() {
            // Coded group without coefficients cannot arise from real
            // levels (coded is only signalled when one exists); the
            // implicit groups always contain the last/DC coefficient.
            continue;
        }

        let mut ctx_set = if i > 0 && cidx == 0 { 2 } else { 0 };
        if i != num_last_subset && greater1_ctx == 0 {
            ctx_set += 1;
        }
        greater1_ctx = 1;

        let nb8 = positions.len().min(8);
        let mut gt1 = [0u32; 8];
        for m in 0..nb8 {
            let flag = (cg_levels[positions[m]].abs() > 1) as u32;
            gt1[m] = flag;
            let ctx = GT1 + if cidx > 0 { 16 } else { 0 } + (ctx_set << 2) + greater1_ctx;
            enc.encode_bin(ctx, flag);
            if flag == 1 {
                greater1_ctx = 0;
            } else if greater1_ctx > 0 && greater1_ctx < 3 {
                greater1_ctx += 1;
            }
        }
        let first_gt1 = gt1[..nb8].iter().position(|&f| f == 1);
        let mut gt2 = 0u32;
        if let Some(f) = first_gt1 {
            gt2 = (cg_levels[positions[f]].abs() > 2) as u32;
            let ctx = GT2 + if cidx > 0 { 4 } else { 0 } + ctx_set;
            enc.encode_bin(ctx, gt2);
        }

        for &pos in &positions {
            enc.encode_bypass((cg_levels[pos] < 0) as u32);
        }

        let mut rice = 0u32;
        for (m, &pos) in positions.iter().enumerate() {
            let abs = cg_levels[pos].unsigned_abs();
            if m < 8 {
                let dec = 1 + gt1[m] as i32 + if Some(m) == first_gt1 { gt2 as i32 } else { 0 };
                let escape = if Some(m) == first_gt1 { 3 } else { 2 };
                if dec == escape {
                    encode_abs_remaining(enc, abs - dec as u32, rice);
                    if abs > (3 << rice) {
                        rice = (rice + 1).min(4);
                    }
                }
            } else {
                encode_abs_remaining(enc, abs - 1, rice);
                if abs > (3 << rice) {
                    rice = (rice + 1).min(4);
                }
            }
        }
    }
}

/// Evaluates one component block: saves the rectangle, predicts into
/// it, forward-transforms and quantizes the residual, rebuilds, and
/// scores the reconstruction error against the original.  With
/// `keep_applied` the reconstruction stays in the picture (the caller
/// owns restoring it if a different decision wins); otherwise the
/// rectangle is restored.  Returns (levels, SSE, nonzero count).
#[allow(clippy::too_many_arguments)]
fn eval_component(
    pic: &mut oc_hevc::picture::Picture,
    src: &[u8],
    stride: usize,
    c: usize,
    x: usize,
    y: usize,
    n: usize,
    pred: Pred,
    refs: Option<[&RefPic; 2]>,
    qp: i32,
    inv: &[f64],
    keep_applied: bool,
) -> (Vec<i32>, u64, usize) {
    let pw = pic.plane(c).width;
    let mut saved = vec![0u16; n * n];
    {
        let plane = pic.plane(c);
        for j in 0..n {
            saved[j * n..(j + 1) * n]
                .copy_from_slice(&plane.data[(y + j) * pw + x..(y + j) * pw + x + n]);
        }
    }
    match pred {
        Pred::Intra(mode) => oc_hevc::intra::predict(pic, c, x, y, n, mode, false, false, 6, 2),
        Pred::Inter(ip) => {
            predict_inter_gen(pic, &refs.expect("inter prediction without reference"), c, x, y, n, ip);
        }
    }
    let mut resid = vec![0i32; n * n];
    {
        let plane = pic.plane(c);
        for j in 0..n {
            for i in 0..n {
                resid[j * n + i] =
                    src[(y + j) * stride + x + i] as i32 - plane.get(x + i, y + j) as i32;
            }
        }
    }
    let levels = forward_levels(&resid, n, qp, inv);
    let nnz = levels.iter().filter(|&&v| v != 0).count();
    apply_levels(pic, c, x, y, n, pred, refs, qp, &levels);
    let mut sse = 0u64;
    {
        let plane = pic.plane(c);
        for j in 0..n {
            for i in 0..n {
                let d = plane.get(x + i, y + j) as i64 - src[(y + j) * stride + x + i] as i64;
                sse += (d * d) as u64;
            }
        }
    }
    if !keep_applied {
        let plane = pic.plane_mut(c);
        for j in 0..n {
            plane.data[(y + j) * pw + x..(y + j) * pw + x + n]
                .copy_from_slice(&saved[j * n..(j + 1) * n]);
        }
    }
    (levels, sse, nnz)
}

/// Rebuilds one component block from its coded levels exactly as the
/// decoder does: predict into the plane, then add the inverse-transformed
/// dequantized residual with clamping.
fn apply_levels(
    pic: &mut oc_hevc::picture::Picture,
    c: usize,
    x: usize,
    y: usize,
    n: usize,
    pred: Pred,
    refs: Option<[&RefPic; 2]>,
    qp: i32,
    levels: &[i32],
) {
    match pred {
        Pred::Intra(mode) => oc_hevc::intra::predict(pic, c, x, y, n, mode, false, false, 6, 2),
        Pred::Inter(ip) => {
            predict_inter_gen(pic, &refs.expect("inter prediction without reference"), c, x, y, n, ip);
        }
    }
    let log2 = n.trailing_zeros();
    let deq: Vec<i32> = levels
        .iter()
        .map(|&l| oc_hevc::transform::dequantize(l, qp, 8, log2, 16))
        .collect();
    let mut res = vec![0i32; n * n];
    oc_hevc::transform::idct_add(&deq, n, 8, &mut res);
    let pw = pic.plane(c).width;
    let plane = pic.plane_mut(c);
    for j in 0..n {
        let base = (y + j) * pw + x;
        for i in 0..n {
            let v = plane.data[base + i] as i32 + res[j * n + i];
            plane.data[base + i] = v.clamp(0, 255) as u16;
        }
    }
}

/// One evaluated transform unit (luma + both chroma components).
struct TuEval {
    luma: Vec<i32>,
    cb: Vec<i32>,
    cr: Vec<i32>,
    sse: u64,
    nnz: usize,
}

/// Decision tree for one TU64-root subtree.  Leaf levels were computed
/// during the decision pass (with save/restore), and emission applies
/// exactly those levels, so the cbf flags derived from them stay
/// consistent with the emitted coefficients.
enum TuTree {
    Leaf(TuEval),
    Split {
        log2: u32,
        any_cb: bool,
        any_cr: bool,
        children: [Box<TuTree>; 4],
    },
}

impl TuTree {
    fn any_luma(&self) -> bool {
        match self {
            TuTree::Leaf(e) => e.luma.iter().any(|&v| v != 0),
            TuTree::Split { children, .. } => children.iter().any(|c| c.any_luma()),
        }
    }
    fn any_cb(&self) -> bool {
        match self {
            TuTree::Leaf(e) => e.cb.iter().any(|&v| v != 0),
            TuTree::Split { any_cb, .. } => *any_cb,
        }
    }
    fn any_cr(&self) -> bool {
        match self {
            TuTree::Leaf(e) => e.cr.iter().any(|&v| v != 0),
            TuTree::Split { any_cr, .. } => *any_cr,
        }
    }
}

/// Evaluates one TU as a leaf at its current size.
#[allow(clippy::too_many_arguments)]
fn eval_tu_leaf(
    pic: &mut oc_hevc::picture::Picture,
    orig: &[(&[u8], usize); 3],
    x: usize,
    y: usize,
    log2: u32,
    pred: Pred,
    refs: Option<[&RefPic; 2]>,
    qp: i32,
    qp_c: i32,
    invs: &[(u32, Vec<f64>)],
    keep_applied: bool,
) -> TuEval {
    let inv_for = |l: u32| -> &Vec<f64> {
        &invs.iter().find(|(s, _)| *s == l).unwrap().1
    };
    let n = 1usize << log2;
    let (luma, sse_l, nnz_l) = eval_component(pic, orig[0].0, orig[0].1, 0, x, y, n, pred, refs, qp, inv_for(log2), keep_applied);
    let nc = n / 2;
    let (cb, sse_cb, nnz_cb) = eval_component(pic, orig[1].0, orig[1].1, 1, x / 2, y / 2, nc, pred, refs, qp_c, inv_for(log2 - 1), keep_applied);
    let (cr, sse_cr, nnz_cr) = eval_component(pic, orig[2].0, orig[2].1, 2, x / 2, y / 2, nc, pred, refs, qp_c, inv_for(log2 - 1), keep_applied);
    TuEval {
        luma,
        cb,
        cr,
        sse: sse_l + sse_cb + sse_cr,
        nnz: nnz_l + nnz_cb + nnz_cr,
    }
}

/// Snapshot of one TU rectangle across all three planes, for undoing
/// a trial reconstruction during split evaluation.
struct RectSnap {
    luma: Vec<u16>,
    cb: Vec<u16>,
    cr: Vec<u16>,
}

fn save_rect(pic: &oc_hevc::picture::Picture, x: usize, y: usize, log2: u32) -> RectSnap {
    let grab = |c: usize, cx: usize, cy: usize, n: usize| -> Vec<u16> {
        let plane = pic.plane(c);
        let mut v = vec![0u16; n * n];
        for j in 0..n {
            v[j * n..(j + 1) * n]
                .copy_from_slice(&plane.data[(cy + j) * plane.width + cx..(cy + j) * plane.width + cx + n]);
        }
        v
    };
    let n = 1usize << log2;
    RectSnap {
        luma: grab(0, x, y, n),
        cb: grab(1, x / 2, y / 2, n / 2),
        cr: grab(2, x / 2, y / 2, n / 2),
    }
}

fn restore_rect(pic: &mut oc_hevc::picture::Picture, x: usize, y: usize, log2: u32, snap: &RectSnap) {
    let put = |pic: &mut oc_hevc::picture::Picture, c: usize, cx: usize, cy: usize, n: usize, v: &[u16]| {
        let pw = pic.plane(c).width;
        let plane = pic.plane_mut(c);
        for j in 0..n {
            plane.data[(cy + j) * pw + cx..(cy + j) * pw + cx + n]
                .copy_from_slice(&v[j * n..(j + 1) * n]);
        }
    };
    let n = 1usize << log2;
    put(pic, 0, x, y, n, &snap.luma);
    put(pic, 1, x / 2, y / 2, n / 2, &snap.cb);
    put(pic, 2, x / 2, y / 2, n / 2, &snap.cr);
}

/// Decides the TU split tree for the block at (x, y) of size 2^log2 by
/// minimizing SSE + lambda * (nonzero levels), lambda from the QP
/// dequantizer step.  The chosen path's reconstruction is applied to
/// the picture in stream order (trial paths are undone via rectangle
/// snapshots), so the stored leaf levels were computed against exactly
/// the borders the decoder will predict from.
#[allow(clippy::too_many_arguments)]
fn decide_apply(
    pic: &mut oc_hevc::picture::Picture,
    orig: &[(&[u8], usize); 3],
    x: usize,
    y: usize,
    log2: u32,
    depth: u32,
    pred: Pred,
    refs: Option<[&RefPic; 2]>,
    qp: i32,
    qp_c: i32,
    invs: &[(u32, Vec<f64>)],
    lambda: f64,
) -> (TuTree, f64) {
    let saved = save_rect(pic, x, y, log2);
    let leaf = eval_tu_leaf(pic, orig, x, y, log2, pred, refs, qp, qp_c, invs, true);
    let leaf_cost = leaf.sse as f64 + lambda * leaf.nnz as f64;
    if depth >= 3 || log2 <= 3 {
        return (TuTree::Leaf(leaf), leaf_cost);
    }
    restore_rect(pic, x, y, log2, &saved);
    let half = 1usize << (log2 - 1);
    let mut children = Vec::with_capacity(4);
    let mut split_cost = lambda; // split_transform_flag itself
    for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
        let (tree, cost) = decide_apply(pic, orig, x + dx, y + dy, log2 - 1, depth + 1, pred, refs, qp, qp_c, invs, lambda);
        split_cost += cost;
        children.push(Box::new(tree));
    }
    if split_cost < leaf_cost {
        let any_cb = children.iter().any(|c| c.any_cb());
        let any_cr = children.iter().any(|c| c.any_cr());
        let mut it = children.into_iter();
        let children: [Box<TuTree>; 4] = [
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
        ];
        (TuTree::Split { log2, any_cb, any_cr, children }, split_cost)
    } else {
        restore_rect(pic, x, y, log2, &saved);
        let n = 1usize << log2;
        apply_levels(pic, 0, x, y, n, pred, refs, qp, &leaf.luma);
        apply_levels(pic, 1, x / 2, y / 2, n / 2, pred, refs, qp_c, &leaf.cb);
        apply_levels(pic, 2, x / 2, y / 2, n / 2, pred, refs, qp_c, &leaf.cr);
        (TuTree::Leaf(leaf), leaf_cost)
    }
}

/// Picks the MPM candidate whose prediction best matches the original
/// samples over the whole 64x64 CU (sum of absolute differences over all
/// three planes; chroma uses the derived mode like luma).  Each TU is
/// predicted into the reconstruction picture, scored, and restored, so
/// candidate evaluation leaves the picture untouched.
fn choose_mode(
    pic: &mut oc_hevc::picture::Picture,
    orig: &[(&[u8], usize); 3],
    x0: usize,
    y0: usize,
    cands: &[u8; 3],
) -> (u8, usize, u64) {
    let mut best = (0u8, usize::MAX, 0usize); // (mode, score, idx)
    for (idx, &mode) in cands.iter().enumerate() {
        let mut score = 0u64;
        for tu in 0..4 {
            let (tx, ty) = (x0 + (tu % 2) * 32, y0 + (tu / 2) * 32);
            for c in 0..3 {
                let (cx, cy, n) = if c == 0 {
                    (tx, ty, 32)
                } else {
                    (tx / 2, ty / 2, 16)
                };
                // Save the TU rectangle, predict into it, score, restore.
                let pw = pic.plane(c).width;
                let mut saved = vec![0u16; n * n];
                {
                    let plane = pic.plane(c);
                    for j in 0..n {
                        saved[j * n..(j + 1) * n]
                            .copy_from_slice(&plane.data[(cy + j) * pw + cx..(cy + j) * pw + cx + n]);
                    }
                }
                oc_hevc::intra::predict(pic, c, cx, cy, n, mode, false, false, 6, 2);
                let (src, stride) = orig[c];
                {
                    let plane = pic.plane(c);
                    for j in 0..n {
                        for i in 0..n {
                            let pred = plane.get(cx + i, cy + j) as i32;
                            let orig_v = src[(cy + j) * stride + cx + i] as i32;
                            score += (pred - orig_v).unsigned_abs() as u64;
                        }
                    }
                }
                {
                    let plane = pic.plane_mut(c);
                    for j in 0..n {
                        plane.data[(cy + j) * pw + cx..(cy + j) * pw + cx + n]
                            .copy_from_slice(&saved[j * n..(j + 1) * n]);
                    }
                }
            }
        }
        if (score as usize) < best.1 {
            best = (mode, score as usize, idx);
        }
    }
    (best.0, best.2, best.1 as u64)
}

/// Scan order for one TU's coefficients (H.265 7.4.9.11): angular
/// scans apply only to blocks smaller than 16x16.
fn scan_index(mode: u8, angular_ok: bool) -> u8 {
    if angular_ok {
        if (6..=14).contains(&mode) {
            return oc_hevc::residual::SCAN_VERT;
        }
        if (22..=30).contains(&mode) {
            return oc_hevc::residual::SCAN_HORIZ;
        }
    }
    oc_hevc::residual::SCAN_DIAG
}

/// Emits one decided TU subtree in decoder order: split_transform_flag
/// (when applicable), cbf_chroma at this node when the parent flag is
/// set, then children; at a leaf, cbf_luma and the coefficient bins.
/// Reconstruction is applied per leaf in stream order (luma, Cb, Cr),
/// exactly as the decoder rebuilds it.
#[allow(clippy::too_many_arguments)]
fn emit_tu(
    enc: &mut CabacEncoder<'_>,
    pic: &mut oc_hevc::picture::Picture,
    tree: &TuTree,
    x: usize,
    y: usize,
    log2: u32,
    depth: u32,
    parent_cb: bool,
    parent_cr: bool,
    pred: Pred,
    qp: i32,
    qp_c: i32,
) {
    match tree {
        TuTree::Leaf(ev) => {
            // split_transform_flag = 0 when the hierarchy depth allows a
            // split bin at this node (TU32/TU16); TU8 leaves code none.
            if depth < 3 && log2 > 2 {
                enc.encode_bin(SPLIT_TRANSFORM + (5 - log2) as usize, 0);
            }
            if parent_cb {
                enc.encode_bin(CBF_CHROMA + depth as usize, ev.cb.iter().any(|&v| v != 0) as u32);
            }
            if parent_cr {
                enc.encode_bin(CBF_CHROMA + depth as usize, ev.cr.iter().any(|&v| v != 0) as u32);
            }
            enc.encode_bin(CBF_LUMA, ev.luma.iter().any(|&v| v != 0) as u32);
            // Reconstruction was applied by decide_apply in stream
            // order; pic is unused here beyond that history.
            let _ = (pic, qp, qp_c);
            let scan = match pred {
                Pred::Intra(mode) => scan_index(mode, log2 < 4),
                Pred::Inter(..) => oc_hevc::residual::SCAN_DIAG,
            };
            if ev.luma.iter().any(|&v| v != 0) {
                encode_coeffs(enc, &ev.luma, log2, 0, scan);
            }
            if ev.cb.iter().any(|&v| v != 0) {
                encode_coeffs(enc, &ev.cb, log2 - 1, 1, scan);
            }
            if ev.cr.iter().any(|&v| v != 0) {
                encode_coeffs(enc, &ev.cr, log2 - 1, 2, scan);
            }
        }
        TuTree::Split {
            log2: split_log2,
            any_cb,
            any_cr,
            children,
        } => {
            // split_transform_flag (not forced here: TU32/TU16 nodes with
            // hierarchy depth remaining).
            enc.encode_bin(SPLIT_TRANSFORM + (5 - *split_log2) as usize, 1);
            if parent_cb {
                enc.encode_bin(CBF_CHROMA + depth as usize, *any_cb as u32);
            }
            if parent_cr {
                enc.encode_bin(CBF_CHROMA + depth as usize, *any_cr as u32);
            }
            let half = 1usize << (split_log2 - 1);
            for (i, child) in children.iter().enumerate() {
                let (dx, dy) = [(0, 0), (half, 0), (0, half), (half, half)][i];
                emit_tu(
                    enc,
                    pic,
                    child,
                    x + dx,
                    y + dy,
                    split_log2 - 1,
                    depth + 1,
                    *any_cb,
                    *any_cr,
                    pred,
                    qp,
                    qp_c,
                );
            }
        }
    }
}

fn validate(cfg: &Config, yuv: &[u8]) -> Result<()> {
    if cfg.width == 0 || cfg.height == 0 || cfg.width % 64 != 0 || cfg.height % 64 != 0 {
        return Err(Error::InvalidSize);
    }
    if !(0..=51).contains(&cfg.qp) {
        return Err(Error::InvalidQp);
    }
    let frame_bytes = (cfg.width as usize) * (cfg.height as usize) * 3 / 2;
    if yuv.len() < frame_bytes {
        return Err(Error::InputTooShort);
    }
    Ok(())
}

fn orig_planes<'a>(yuv: &'a [u8], w: usize, h: usize) -> [(&'a [u8], usize); 3] {
    [
        (&yuv[..w * h], w),
        (&yuv[w * h..w * h + (w / 2) * (h / 2)], w / 2),
        (&yuv[w * h + (w / 2) * (h / 2)..], w / 2),
    ]
}

fn tu_invs() -> [(u32, Vec<f64>); 4] {
    [
        (2, inverse_dct_matrix(4)),
        (3, inverse_dct_matrix(8)),
        (4, inverse_dct_matrix(16)),
        (5, inverse_dct_matrix(32)),
    ]
}

fn split_lambda(cfg: &Config) -> f64 {
    let dq1 = oc_hevc::transform::dequantize(1, cfg.qp, 8, 5, 16).max(1) as f64;
    dq1 * dq1 / 4.0
}

/// Decides and emits the four 32x32 blocks of one 64x64 CU under `pred`
/// (the caller has written the CU header bins that precede the
/// transform tree; `root_cbf` is only coded for inter units).
#[allow(clippy::too_many_arguments)]
fn emit_cu_trees(
    enc: &mut CabacEncoder<'_>,
    pic: &mut oc_hevc::picture::Picture,
    orig: &[(&[u8], usize); 3],
    x0: usize,
    y0: usize,
    pred: Pred,
    refs: Option<[&RefPic; 2]>,
    cfg: &Config,
    qp_c: i32,
    invs: &[(u32, Vec<f64>)],
    root_cbf: bool,
) {
    let lambda = split_lambda(cfg);
    let mut trees: Vec<TuTree> = Vec::with_capacity(4);
    for tu in 0..4 {
        let (tx, ty) = (x0 + (tu % 2) * 32, y0 + (tu / 2) * 32);
        let (tree, _cost) = decide_apply(
            pic, orig, tx, ty, 5, 1, pred, refs, cfg.qp, qp_c, invs, lambda,
        );
        trees.push(tree);
    }
    if !root_cbf {
        return;
    }
    let any_cb_cu = trees.iter().any(|t| t.any_cb());
    let any_cr_cu = trees.iter().any(|t| t.any_cr());
    enc.encode_bin(CBF_CHROMA, any_cb_cu as u32);
    enc.encode_bin(CBF_CHROMA, any_cr_cu as u32);
    for (tu, tree) in trees.iter().enumerate() {
        let (tx, ty) = (x0 + (tu % 2) * 32, y0 + (tu / 2) * 32);
        emit_tu(
            enc, pic, tree, tx, ty, 5, 1, any_cb_cu, any_cr_cu, pred, cfg.qp, qp_c,
        );
    }
}

/// IDR slice payload for one picture (see the module docs), returning
/// the slice NAL and the reconstruction snapshot for use as the next
/// P slice's reference.
fn slice_nal_intra(cfg: &Config, yuv: &[u8]) -> (Vec<u8>, RefPic) {
    let mut hw = BitWriter::new();
    hw.flag(true); // first_slice_segment_in_pic_flag
    hw.flag(false); // no_output_of_prior_pics_flag (IRAP)
    hw.ue(0); // slice_pic_parameter_set_id
    hw.ue(2); // slice_type (I)
    hw.se(0); // slice_qp_delta
    hw.align_one();
    let header = hw.into_bytes();

    let (w, h) = (cfg.width as usize, cfg.height as usize);
    let mut pic = oc_hevc::picture::Picture::new(w, h, 8, 1);
    let orig = orig_planes(yuv, w, h);
    let mut models = init_contexts(0, cfg.qp);
    let mut enc = CabacEncoder::new(&mut models);
    let invs = tu_invs();
    let qp_c = chroma_qp_420(cfg.qp);

    for cty in 0..h / 64 {
        for ctx_ in 0..w / 64 {
            let (x0, y0) = (ctx_ * 64, cty * 64);
            // coding_quadtree: split_cu_flag = 0 (context increment is 0
            // for a uniform 64x64 CU grid).
            enc.encode_bin(SPLIT_CU, 0);
            // coding_unit: intra, 2Nx2N implicit; PCM disabled in SPS.
            let cands = mpm_candidates(&pic, x0, y0);
            let (mode, midx, _sad) = choose_mode(&mut pic, &orig, x0, y0, &cands);
            enc.encode_bin(PREV_INTRA_LUMA_PRED, 1);
            match midx {
                0 => enc.encode_bypass(0),
                1 => {
                    enc.encode_bypass(1);
                    enc.encode_bypass(0);
                }
                _ => {
                    enc.encode_bypass(1);
                    enc.encode_bypass(1);
                }
            }
            enc.encode_bin(INTRA_CHROMA_PRED, 0); // derived from luma
            pic.info.set_intra(x0, y0, 64, 64, mode, 0);
            pic.info.set_pred(x0, y0, 64, 64, oc_hevc::picture::PRED_INTRA, 6);
            pic.info.set_qp(x0, y0, 64, 64, cfg.qp as i16);
            emit_cu_trees(
                &mut enc, &mut pic, &orig, x0, y0, Pred::Intra(mode), None, cfg, qp_c, &invs,
                true,
            );
            let last_ctu = cty + 1 == h / 64 && ctx_ + 1 == w / 64;
            enc.encode_terminate(last_ctu as u32);
        }
    }
    enc.flush_bytes(2);
    let cabac = enc.into_bytes();

    let mut rbsp = header;
    rbsp.extend_from_slice(&cabac);
    let recon = snapshot(&pic);
    (nal_unit(19, &rbsp), recon)
}


/// Merge candidate list for a B-slice 64x64 CU, mirroring the decoder
/// for the constrained grid: spatial A1/B1/B0/B2, combined
/// bi-predictive candidates (table 8-19), zero bi-predictive fill.
fn merge_candidates_b(
    pic: &oc_hevc::picture::Picture,
    x0: usize,
    y0: usize,
    w: usize,
    poc_l0: i32,
    poc_l1: i32,
) -> Vec<oc_hevc::motion::Motion> {
    use oc_hevc::picture::{PRED_INTRA, PRED_PCM};
    type Motion = oc_hevc::motion::Motion;
    let mut out: Vec<Motion> = Vec::with_capacity(5);
    let mut idx_a1: Option<usize> = None;
    let mut idx_b1: Option<usize> = None;
    let spatial = |pic: &oc_hevc::picture::Picture, x: usize, y: usize| -> Option<Motion> {
        if matches!(pic.info.pred_at(x, y), PRED_INTRA | PRED_PCM) {
            None
        } else {
            Some(pic.info.motion_at(x, y))
        }
    };
    if x0 > 0 {
        if let Some(m) = spatial(pic, x0 - 1, y0 + 63) {
            idx_a1 = Some(out.len());
            out.push(m);
        }
    }
    if y0 > 0 {
        if let Some(b1) = spatial(pic, x0 + 63, y0 - 1) {
            let dup_a1 = idx_a1.map(|i| same_motion(&out[i], &b1)).unwrap_or(false);
            if dup_a1 {
                idx_b1 = idx_a1;
            } else {
                idx_b1 = Some(out.len());
                out.push(b1);
            }
        }
    }
    if y0 > 0 && x0 + 64 < w {
        if let Some(b0) = spatial(pic, x0 + 64, y0 - 1) {
            let dup = idx_b1.map(|i| same_motion(&out[i], &b0)).unwrap_or(false);
            if !dup {
                out.push(b0);
            }
        }
    }
    if x0 > 0 && y0 > 0 && out.len() != 4 {
        if let Some(b2) = spatial(pic, x0 - 1, y0 - 1) {
            let dup_b1 = idx_b1.map(|i| same_motion(&out[i], &b2)).unwrap_or(false);
            let dup_a1 = idx_a1.map(|i| same_motion(&out[i], &b2)).unwrap_or(false);
            if !dup_b1 && !dup_a1 {
                out.push(b2);
            }
        }
    }
    // Combined bi-predictive candidates (8.5.3.2.4), table 8-19 pairs
    // in decoder order; single reference per list here.
    if out.len() > 1 && out.len() < 5 {
        const TABLE_8_19: [[usize; 12]; 2] = [
            [0, 1, 0, 2, 1, 2, 0, 3, 1, 3, 2, 3],
            [1, 0, 2, 0, 2, 1, 3, 0, 3, 1, 3, 2],
        ];
        let num_orig = out.len();
        let mut comb = 0usize;
        while out.len() < 5 {
            let (c0, c1) = (out[TABLE_8_19[0][comb]], out[TABLE_8_19[1][comb]]);
            if c0.used[0] && c1.used[1] {
                if poc_l0 != poc_l1 || c0.mv[0] != c1.mv[1] {
                    out.push(Motion {
                        mv: [c0.mv[0], c1.mv[1]],
                        ref_idx: [c0.ref_idx[0], c1.ref_idx[1]],
                        used: [true, true],
                    });
                }
            }
            comb += 1;
            if comb == num_orig * (num_orig - 1) || out.len() >= 5 {
                break;
            }
        }
    }
    while out.len() < 5 {
        out.push(Motion {
            mv: [[0, 0], [0, 0]],
            ref_idx: [0, 0],
            used: [true, true],
        });
    }
    out
}

/// AMVP candidates for one list of a B-slice 64x64 PU, mirroring the
/// decoder's amvp_list reduced to one short-term reference per list
/// (spatial groups A = A0/A1, B = B0/B1/B2; same-POC match first, then
/// scaled match, B serving as A when no A exists; no temporal MVP).
fn amvp_b(
    pic: &oc_hevc::picture::Picture,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    list: usize,
    cur_poc: i32,
    poc_l0: i32,
    poc_l1: i32,
) -> [[i32; 2]; 2] {
    use oc_hevc::picture::{PRED_INTRA, PRED_PCM};
    type Motion = oc_hevc::motion::Motion;
    let other = 1 - list;
    let poc_of = |l: usize, _idx: i8| if l == 0 { poc_l0 } else { poc_l1 };
    let target_poc = poc_of(list, 0);
    let neigh = |x: i64, y: i64| -> Option<Motion> {
        if x < 0 || y < 0 || x as usize >= w || y as usize >= h {
            return None;
        }
        let (x, y) = (x as usize, y as usize);
        if matches!(pic.info.pred_at(x, y), PRED_INTRA | PRED_PCM) {
            None
        } else {
            Some(pic.info.motion_at(x, y))
        }
    };
    let (x, y) = (x0 as i64, y0 as i64);
    let pos_a = [(x - 1, y + 64), (x - 1, y + 63)];
    let pos_b = [(x + 64, y - 1), (x + 63, y - 1), (x - 1, y - 1)];
    let scaled_flag = pos_a.iter().any(|&(px, py)| neigh(px, py).is_some());
    let mut avail = [false; 2];
    let mut mv = [[0i16; 2]; 2];
    let mut cand_list = [0usize; 2];
    // First spatial candidate whose motion references the target POC.
    let same_poc_of = |m: &Motion| -> Option<([i16; 2], usize)> {
        if m.used[list] && poc_of(list, m.ref_idx[list]) == target_poc {
            Some((m.mv[list], list))
        } else if m.used[other] && poc_of(other, m.ref_idx[other]) == target_poc {
            Some((m.mv[other], other))
        } else {
            None
        }
    };
    for &(px, py) in &pos_a {
        if avail[0] {
            break;
        }
        if let Some(m) = neigh(px, py) {
            if let Some((cmv, cl)) = same_poc_of(&m) {
                mv[0] = cmv;
                cand_list[0] = cl;
                avail[0] = true;
            }
        }
    }
    // Otherwise the first available A motion, scaled to the target.
    for &(px, py) in &pos_a {
        if avail[0] {
            break;
        }
        if let Some(m) = neigh(px, py) {
            if m.used[list] {
                mv[0] = m.mv[list];
                cand_list[0] = list;
                avail[0] = true;
            } else if m.used[other] {
                mv[0] = m.mv[other];
                cand_list[0] = other;
                avail[0] = true;
            }
            if avail[0] && poc_of(cand_list[0], 0) != target_poc {
                let dist_a = cur_poc - poc_of(cand_list[0], 0);
                mv[0] = oc_hevc::motion::scale_mv(mv[0], dist_a, cur_poc - target_poc);
            }
        }
    }
    for &(px, py) in &pos_b {
        if avail[1] {
            break;
        }
        if let Some(m) = neigh(px, py) {
            if let Some((cmv, cl)) = same_poc_of(&m) {
                mv[1] = cmv;
                cand_list[1] = cl;
                avail[1] = true;
            }
        }
    }
    if !scaled_flag && avail[1] {
        avail[0] = true;
        mv[0] = mv[1];
        cand_list[0] = cand_list[1];
    }
    if !scaled_flag {
        avail[1] = false;
        for &(px, py) in &pos_b {
            if avail[1] {
                break;
            }
            if let Some(m) = neigh(px, py) {
                if m.used[list] {
                    mv[1] = m.mv[list];
                    cand_list[1] = list;
                    avail[1] = true;
                } else if m.used[other] {
                    mv[1] = m.mv[other];
                    cand_list[1] = other;
                    avail[1] = true;
                }
                if avail[1] && poc_of(cand_list[1], 0) != target_poc {
                    let dist_b = cur_poc - poc_of(cand_list[1], 0);
                    mv[1] = oc_hevc::motion::scale_mv(mv[1], dist_b, cur_poc - target_poc);
                }
            }
        }
    }
    let mut out = [[0i32; 2]; 2];
    let mut n = 0usize;
    if avail[0] {
        out[n] = [mv[0][0] as i32, mv[0][1] as i32];
        n += 1;
    }
    if avail[1] && (!avail[0] || mv[0] != mv[1]) {
        out[n] = [mv[1][0] as i32, mv[1][1] as i32];
    }
    out
}

/// Least-squares gain/offset of `orig ~= gain*pred + offset` over
/// sample pairs `(pred, orig)` in ordinary sample units.  Returns
/// `None` when the fit is degenerate (constant prediction) or the
/// gain falls outside the sane fade range (0.02..=2), so the caller
/// falls back to the identity table.
fn lsq_gain_offset(pairs: &[(f64, f64)]) -> Option<(f64, f64)> {
    let n = pairs.len() as f64;
    if pairs.len() < 16 {
        return None;
    }
    let (mut sa, mut so, mut saa, mut sao) = (0f64, 0f64, 0f64, 0f64);
    for &(a, o) in pairs {
        sa += a;
        so += o;
        saa += a * a;
        sao += a * o;
    }
    let det = n * saa - sa * sa;
    if det <= 0.0 {
        return None;
    }
    let gain = (n * sao - sa * so) / det;
    if !(0.02..=2.0).contains(&gain) {
        return None;
    }
    Some((gain, (so - gain * sa) / n))
}

/// Builds the fitted table for one candidate denominator, or `None`
/// when the quantized weight/offset leave the spec value ranges.
/// The stored weight is the *effective* weight; the signalled se(v)
/// is `effective - (1 << denom)` and must lie in -128..=127 (as must
/// the offset), which is what bounds the usable denominators.
fn fitted_table(denom: u32, gain: f64, offset: f64) -> Option<SliceWeights> {
    let wt = (gain * (1u32 << denom) as f64).round() as i32;
    let off = offset.round().clamp(-128.0, 127.0) as i32;
    let sig = wt - (1i32 << denom);
    if !(-128..=127).contains(&sig) {
        return None;
    }
    let mut t = SliceWeights::defaults_at(denom, 0);
    t.luma = [[(wt, off)], [(wt, off)]];
    Some(t)
}

/// Fits per-slice luma weights for a P slice from `(a14, orig)`
/// pairs collected over the frame's motion-compensated luma.  Every
/// denominator 0..=7 is tried with the LSQ gain quantized to it and
/// scored with the exact weighted rounding; the best candidate is
/// kept only when it beats the identity SSE by more than 10%, so
/// near-identity content signals the denom-0 defaults (flags clear)
/// and reconstructs exactly as the unweighted encoder did.  Chroma
/// always keeps its default entry.
fn fit_single_weights(pairs: &[(i32, i32)]) -> SliceWeights {
    let identity_sse: u64 = pairs
        .iter()
        .map(|&(a, o)| {
            let d = mc_round14(a) - o;
            (d * d) as u64
        })
        .sum();
    if identity_sse == 0 || pairs.len() < 16 {
        return SliceWeights::identity();
    }
    let pts: Vec<(f64, f64)> = pairs.iter().map(|&(a, o)| (a as f64 / 64.0, o as f64)).collect();
    let Some((gain, offset)) = lsq_gain_offset(&pts) else {
        return SliceWeights::identity();
    };
    let mut best: Option<(u64, SliceWeights)> = None;
    for denom in 0..=7u32 {
        let Some(t) = fitted_table(denom, gain, offset) else { continue };
        if t.is_default() {
            continue;
        }
        let (w, off) = t.luma[0][0];
        let sse: u64 = pairs
            .iter()
            .map(|&(a, o)| {
                let d = weighted_single14(a, (w, off), denom) - o;
                (d * d) as u64
            })
            .sum();
        if best.as_ref().map_or(true, |(bs, _)| sse < *bs) {
            best = Some((sse, t));
        }
    }
    match best {
        Some((sse, t)) if sse * 10 < identity_sse * 9 => t,
        _ => SliceWeights::identity(),
    }
}

/// As `fit_single_weights`, for a B slice: pairs are `(a14, b14,
/// orig)` and the fitted `(weight, offset)` is applied symmetrically
/// to both lists, so bi-prediction sees gain `wt/2^denom` and offset
/// `off`, and single-list CUs see the same gain/offset on whichever
/// list they use.  Scored with the exact bi-predictive rounding
/// against the unweighted average.
fn fit_bi_weights(pairs: &[(i32, i32, i32)]) -> SliceWeights {
    let identity_sse: u64 = pairs
        .iter()
        .map(|&(a, b, o)| {
            let d = ((a + b + 64) >> 7).clamp(0, 255) - o;
            (d * d) as u64
        })
        .sum();
    if identity_sse == 0 || pairs.len() < 16 {
        return SliceWeights::identity();
    }
    let pts: Vec<(f64, f64)> = pairs
        .iter()
        .map(|&(a, b, o)| ((a + b) as f64 / 128.0, o as f64))
        .collect();
    let Some((gain, offset)) = lsq_gain_offset(&pts) else {
        return SliceWeights::identity();
    };
    let mut best: Option<(u64, SliceWeights)> = None;
    for denom in 0..=7u32 {
        let Some(t) = fitted_table(denom, gain, offset) else { continue };
        if t.is_default() {
            continue;
        }
        let (w, off) = t.luma[0][0];
        let sse: u64 = pairs
            .iter()
            .map(|&(a, b, o)| {
                let d = weighted_bi14(a, b, (w, off), (w, off), denom) - o;
                (d * d) as u64
            })
            .sum();
        if best.as_ref().map_or(true, |(bs, _)| sse < *bs) {
            best = Some((sse, t));
        }
    }
    match best {
        Some((sse, t)) if sse * 10 < identity_sse * 9 => t,
        _ => SliceWeights::identity(),
    }
}

/// Collects luma `(pred14, orig)` pairs for a P slice by running
/// motion estimation once per 64x64 CU (unweighted, as the search
/// itself is gain-insensitive) and fitting the slice weights.
fn fit_p_slice_weights(orig: &[(&[u8], usize); 3], refpic: &RefPic, w: usize, h: usize) -> SliceWeights {
    let (src, stride) = orig[0];
    let mut pairs: Vec<(i32, i32)> = Vec::with_capacity(w * h);
    for cty in 0..h / 64 {
        for ctx_ in 0..w / 64 {
            let (x0, y0) = (ctx_ * 64, cty * 64);
            let (mvx, mvy, _) = estimate_motion(orig, refpic, x0, y0);
            let pred = mc_plane14(refpic, 0, x0, y0, 64, 64, [mvx, mvy]);
            for j in 0..64 {
                for i in 0..64 {
                    pairs.push((pred[j * 64 + i], src[(y0 + j) * stride + x0 + i] as i32));
                }
            }
        }
    }
    fit_single_weights(&pairs)
}

/// As `fit_p_slice_weights` for a B slice, pairing both lists'
/// predictions under their per-list motion estimates.
fn fit_b_slice_weights(
    orig: &[(&[u8], usize); 3],
    ref_l0: &RefPic,
    ref_l1: &RefPic,
    w: usize,
    h: usize,
) -> SliceWeights {
    let (src, stride) = orig[0];
    let mut pairs: Vec<(i32, i32, i32)> = Vec::with_capacity(w * h);
    for cty in 0..h / 64 {
        for ctx_ in 0..w / 64 {
            let (x0, y0) = (ctx_ * 64, cty * 64);
            let (mv0x, mv0y, _) = estimate_motion(orig, ref_l0, x0, y0);
            let (mv1x, mv1y, _) = estimate_motion(orig, ref_l1, x0, y0);
            let pa = mc_plane14(ref_l0, 0, x0, y0, 64, 64, [mv0x, mv0y]);
            let pb = mc_plane14(ref_l1, 0, x0, y0, 64, 64, [mv1x, mv1y]);
            for j in 0..64 {
                for i in 0..64 {
                    pairs.push((
                        pa[j * 64 + i],
                        pb[j * 64 + i],
                        src[(y0 + j) * stride + x0 + i] as i32,
                    ));
                }
            }
        }
    }
    fit_bi_weights(&pairs)
}

/// P slice payload for one picture: the previous anchor reconstruction
/// is the single reference (short-term RPS naming its POC distance).
/// Per 64x64 CU the encoder picks intra (best MPM candidate) or inter
/// (hierarchical integer-pel motion estimation, 2Nx2N, explicit MV via
/// AMVP) by SAD, then codes residuals through the same TU machinery as
/// the IDR slice.
fn slice_nal_inter(cfg: &Config, yuv: &[u8], poc: u32, ref_poc: u32, refpic: &RefPic) -> (Vec<u8>, RefPic) {
    let (w, h) = (cfg.width as usize, cfg.height as usize);
    let orig = orig_planes(yuv, w, h);
    let wp = if cfg.weighted {
        fit_p_slice_weights(&orig, refpic, w, h)
    } else {
        SliceWeights::identity()
    };
    let mut hw = BitWriter::new();
    hw.flag(true); // first_slice_segment_in_pic_flag
    // no_output_of_prior_pics_flag is absent: TRAIL_R is not an IRAP NAL.
    hw.ue(0); // slice_pic_parameter_set_id
    hw.ue(1); // slice_type (P)
    hw.u(poc & 0xF, 4); // pic_order_cnt_lsb (log2_max_poc_lsb = 4)
    hw.flag(false); // short_term_ref_pic_set_sps_flag
    // st_ref_pic_set for the previous picture: one negative entry at
    // distance 1, used by the current picture.
    hw.ue(1); // num_negative_pics
    hw.ue(0); // num_positive_pics
    hw.ue(poc - ref_poc - 1); // delta_poc_s0_minus1[0]
    hw.flag(true); // used_by_curr_pic_s0_flag[0]
    hw.flag(false); // num_ref_idx_active_override_flag
    if cfg.weighted {
        write_pred_weight_table(&mut hw, false, &wp);
    }
    hw.ue(0); // five_minus_max_num_merge_cand (max = 5)
    hw.se(0); // slice_qp_delta
    hw.align_one();
    let header = hw.into_bytes();

    let mut pic = oc_hevc::picture::Picture::new(w, h, 8, 1);
    let mut models = init_contexts(1, cfg.qp);
    let mut enc = CabacEncoder::new(&mut models);
    let invs = tu_invs();
    let qp_c = chroma_qp_420(cfg.qp);

    for cty in 0..h / 64 {
        for ctx_ in 0..w / 64 {
            let (x0, y0) = (ctx_ * 64, cty * 64);
            enc.encode_bin(SPLIT_CU, 0);
            let skip_inc = cu_skip_inc(&pic, x0, y0);

            let cands = mpm_candidates(&pic, x0, y0);
            let (mode, midx, intra_sad) = choose_mode(&mut pic, &orig, x0, y0, &cands);
            let (mvx, mvy, _raw_sad) = estimate_motion(&orig, refpic, x0, y0);
            // Rescore the MV winner and merge candidates under the
            // fitted weights so the mode decision compares the
            // predictions the decoder will actually form.
            let inter_sad = block_sad_frac_w(&orig, refpic, x0, y0, [mvx, mvy], &wp);
            let merge_list = merge_candidates_p(&pic, x0, y0, w);
            let (merge_idx, merge_sad) = merge_list
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    let sad = block_sad_frac_w(&orig, refpic, x0, y0, [m.mv[0][0] as i32, m.mv[0][1] as i32], &wp);
                    (i, sad)
                })
                .min_by_key(|&(_, sad)| sad)
                .unwrap();
            let use_merge = merge_sad <= inter_sad && merge_sad < intra_sad;
            let use_inter = !use_merge && inter_sad < intra_sad;

            if use_merge {
                // Decide the transform trees first: an all-zero residual
                // makes this a skip CU (merge index only, no tree); the
                // reconstruction the trial applied is then already final.
                let mmv = merge_list[merge_idx].mv[0];
                let (mmvx, mmvy) = (mmv[0] as i32, mmv[1] as i32);
                let mpred = Pred::Inter(InterPred::l0([mmvx, mmvy]).with_weights(wp));
                let lambda = split_lambda(cfg);
                let mut trees: Vec<TuTree> = Vec::with_capacity(4);
                for tu in 0..4 {
                    let (tx, ty) = (x0 + (tu % 2) * 32, y0 + (tu / 2) * 32);
                    let (tree, _cost) = decide_apply(
                        &mut pic, &orig, tx, ty, 5, 1, mpred, Some([refpic, refpic]), cfg.qp, qp_c, &invs, lambda,
                    );
                    trees.push(tree);
                }
                let all_zero = trees.iter().all(|t| !t.any_luma() && !t.any_cb() && !t.any_cr());
                enc.encode_bin(CU_SKIP + skip_inc, all_zero as u32);
                pic.info.set_skip(x0, y0, 64, 64, all_zero);
                // Skip and merge both derive motion from merge_idx; the
                // merge candidate carries L0 ref 0 (single reference).
                pic.info.set_motion(x0, y0, 64, 64, merge_list[merge_idx]);
                pic.info.set_pred(
                    x0, y0, 64, 64,
                    if all_zero { oc_hevc::picture::PRED_SKIP } else { oc_hevc::picture::PRED_INTER },
                    6,
                );
                pic.info.set_qp(x0, y0, 64, 64, cfg.qp as i16);
                if all_zero {
                    encode_merge_idx(&mut enc, merge_idx, 5);
                } else {
                    enc.encode_bin(PRED_MODE, 0); // inter
                    enc.encode_bin(PART_MODE, 1); // 2Nx2N
                    enc.encode_bin(MERGE_FLAG, 1);
                    encode_merge_idx(&mut enc, merge_idx, 5);
                    // rqt_root_cbf is inferred 1 for merge 2Nx2N: not coded.
                    let any_cb_cu = trees.iter().any(|t| t.any_cb());
                    let any_cr_cu = trees.iter().any(|t| t.any_cr());
                    enc.encode_bin(CBF_CHROMA, any_cb_cu as u32);
                    enc.encode_bin(CBF_CHROMA, any_cr_cu as u32);
                    for (tu, tree) in trees.iter().enumerate() {
                        let (tx, ty) = (x0 + (tu % 2) * 32, y0 + (tu / 2) * 32);
                        emit_tu(
                            &mut enc, &mut pic, tree, tx, ty, 5, 1, any_cb_cu, any_cr_cu, mpred,
                            cfg.qp, qp_c,
                        );
                    }
                }
                let last_ctu = cty + 1 == h / 64 && ctx_ + 1 == w / 64;
                enc.encode_terminate(last_ctu as u32);
                continue;
            }

            enc.encode_bin(CU_SKIP + skip_inc, 0);

            let (pred, ref_opt, root_cbf) = if use_inter {
                enc.encode_bin(PRED_MODE, 0); // inter
                enc.encode_bin(PART_MODE, 1); // 2Nx2N
                enc.encode_bin(MERGE_FLAG, 0);
                let amvp = amvp_candidates(&pic, x0, y0);
                let mv = [mvx, mvy];
                let cost = |c: [i32; 2]| (mv[0] - c[0]).unsigned_abs() + (mv[1] - c[1]).unsigned_abs();
                let mvp_idx = usize::from(cost(amvp[1]) < cost(amvp[0]));
                let mvd = [mv[0] - amvp[mvp_idx][0], mv[1] - amvp[mvp_idx][1]];
                encode_mvd(&mut enc, mvd);
                enc.encode_bin(MVP_LX, mvp_idx as u32);
                pic.info.set_skip(x0, y0, 64, 64, false);
                pic.info.set_motion(
                    x0,
                    y0,
                    64,
                    64,
                    oc_hevc::motion::Motion {
                        mv: [[mvx as i16, mvy as i16], [0, 0]],
                        ref_idx: [0, 0],
                        used: [true, false],
                    },
                );
                pic.info.set_pred(x0, y0, 64, 64, oc_hevc::picture::PRED_INTER, 6);
                (Pred::Inter(InterPred::l0([mvx, mvy]).with_weights(wp)), Some([refpic, refpic]), true)
            } else {
                enc.encode_bin(PRED_MODE, 1); // intra
                enc.encode_bin(PREV_INTRA_LUMA_PRED, 1);
                match midx {
                    0 => enc.encode_bypass(0),
                    1 => {
                        enc.encode_bypass(1);
                        enc.encode_bypass(0);
                    }
                    _ => {
                        enc.encode_bypass(1);
                        enc.encode_bypass(1);
                    }
                }
                enc.encode_bin(INTRA_CHROMA_PRED, 0);
                pic.info.set_skip(x0, y0, 64, 64, false);
                pic.info.set_intra(x0, y0, 64, 64, mode, 0);
                pic.info.set_pred(x0, y0, 64, 64, oc_hevc::picture::PRED_INTRA, 6);
                (Pred::Intra(mode), None, true)
            };
            pic.info.set_qp(x0, y0, 64, 64, cfg.qp as i16);

            // The TU decision runs (and applies the reconstruction)
            // before the rqt_root_cbf bin is emitted; for inter units
            // that bin gates the whole transform tree.
            let lambda = split_lambda(cfg);
            let mut trees: Vec<TuTree> = Vec::with_capacity(4);
            for tu in 0..4 {
                let (tx, ty) = (x0 + (tu % 2) * 32, y0 + (tu / 2) * 32);
                let (tree, _cost) = decide_apply(
                    &mut pic, &orig, tx, ty, 5, 1, pred, ref_opt, cfg.qp, qp_c, &invs, lambda,
                );
                trees.push(tree);
            }
            let root_coded = if use_inter {
                let any = trees.iter().any(|t| t.any_luma() || t.any_cb() || t.any_cr());
                enc.encode_bin(RQT_ROOT_CBF, any as u32);
                any
            } else {
                root_cbf
            };
            if root_coded {
                let any_cb_cu = trees.iter().any(|t| t.any_cb());
                let any_cr_cu = trees.iter().any(|t| t.any_cr());
                enc.encode_bin(CBF_CHROMA, any_cb_cu as u32);
                enc.encode_bin(CBF_CHROMA, any_cr_cu as u32);
                for (tu, tree) in trees.iter().enumerate() {
                    let (tx, ty) = (x0 + (tu % 2) * 32, y0 + (tu / 2) * 32);
                    emit_tu(
                        &mut enc, &mut pic, tree, tx, ty, 5, 1, any_cb_cu, any_cr_cu, pred,
                        cfg.qp, qp_c,
                    );
                }
            }
            let last_ctu = cty + 1 == h / 64 && ctx_ + 1 == w / 64;
            enc.encode_terminate(last_ctu as u32);
        }
    }
    enc.flush_bytes(2);
    let cabac = enc.into_bytes();

    let mut rbsp = header;
    rbsp.extend_from_slice(&cabac);
    let recon = snapshot(&pic);
    (nal_unit(1, &rbsp), recon)
}

/// Encodes one 4:2:0 8-bit picture as an Annex B stream (VPS, SPS, PPS,
/// one IDR slice) with all-intra 64x64 CTUs and 32x32 luma / 16x16
/// chroma transform units under MPM-0 prediction.
pub fn encode_picture(cfg: &Config, yuv: &[u8]) -> Result<Vec<u8>> {
    validate(cfg, yuv)?;
    let mut out = vps_nal();
    out.extend_from_slice(&sps_nal(cfg));
    out.extend_from_slice(&pps_nal(cfg));
    let (nal, _recon) = slice_nal_intra(cfg, yuv);
    out.extend_from_slice(&nal);
    Ok(out)
}


/// B slice payload for one picture between two anchor reconstructions:
/// L0 is the past anchor at `poc_l0`, L1 the future anchor at
/// `poc_l1`.  Per CU the encoder picks intra, merge (incl. skip),
/// explicit L0/L1, or explicit bi-prediction by SAD, mirroring the
/// decoder's merge/AMVP derivation for the constrained grid.
fn slice_nal_b(
    cfg: &Config,
    yuv: &[u8],
    poc: u32,
    poc_l0: u32,
    ref_l0: &RefPic,
    poc_l1: u32,
    ref_l1: &RefPic,
) -> (Vec<u8>, RefPic) {
    let refs = [ref_l0, ref_l1];
    let (w, h) = (cfg.width as usize, cfg.height as usize);
    let orig = orig_planes(yuv, w, h);
    let wp = if cfg.weighted {
        fit_b_slice_weights(&orig, ref_l0, ref_l1, w, h)
    } else {
        SliceWeights::identity()
    };
    let mut hw = BitWriter::new();
    hw.flag(true); // first_slice_segment_in_pic_flag
    hw.ue(0); // slice_pic_parameter_set_id
    hw.ue(0); // slice_type (B)
    hw.u(poc & 0xF, 4); // pic_order_cnt_lsb
    hw.flag(false); // short_term_ref_pic_set_sps_flag
    hw.ue(1); // num_negative_pics (the L0 anchor)
    hw.ue(1); // num_positive_pics (the L1 anchor)
    hw.ue(poc - poc_l0 - 1); // delta_poc_s0_minus1[0]
    hw.flag(true); // used_by_curr_pic_s0_flag[0]
    hw.ue(poc_l1 - poc - 1); // delta_poc_s1_minus1[0]
    hw.flag(true); // used_by_curr_pic_s1_flag[0]
    hw.flag(false); // num_ref_idx_active_override_flag
    hw.flag(false); // mvd_l1_zero_flag
    if cfg.weighted {
        write_pred_weight_table(&mut hw, true, &wp);
    }
    hw.ue(0); // five_minus_max_num_merge_cand (max = 5)
    hw.se(0); // slice_qp_delta
    hw.align_one();
    let header = hw.into_bytes();

    let mut pic = oc_hevc::picture::Picture::new(w, h, 8, 1);
    let mut models = init_contexts(2, cfg.qp);
    let mut enc = CabacEncoder::new(&mut models);
    let invs = tu_invs();
    let qp_c = chroma_qp_420(cfg.qp);
    let lambda = split_lambda(cfg);

    #[derive(Clone, Copy, PartialEq)]
    enum BChoice {
        Intra,
        Merge(usize),
        L0([i32; 2]),
        L1([i32; 2]),
        Bi([i32; 2], [i32; 2]),
    }

    for cty in 0..h / 64 {
        for ctx_ in 0..w / 64 {
            let (x0, y0) = (ctx_ * 64, cty * 64);
            enc.encode_bin(SPLIT_CU, 0);
            let skip_inc = cu_skip_inc(&pic, x0, y0);

            let cands = mpm_candidates(&pic, x0, y0);
            let (mode, midx, intra_sad) = choose_mode(&mut pic, &orig, x0, y0, &cands);
            let merge_list = merge_candidates_b(&pic, x0, y0, w, poc_l0 as i32, poc_l1 as i32);
            let (merge_idx, merge_sad) = merge_list
                .iter()
                .enumerate()
                .map(|(i, m)| (i, block_sad_gen(&orig, &refs, x0, y0, InterPred::from_motion(m).with_weights(wp))))
                .min_by_key(|&(_, sad)| sad)
                .unwrap();
            let (mv0x, mv0y, _) = estimate_motion(&orig, ref_l0, x0, y0);
            let (mv1x, mv1y, _) = estimate_motion(&orig, ref_l1, x0, y0);
            // Rescore single-list winners under the fitted weights
            // (symmetric across lists, so one table serves both).
            let sad_l0 = block_sad_frac_w(&orig, ref_l0, x0, y0, [mv0x, mv0y], &wp);
            let sad_l1 = block_sad_frac_w(&orig, ref_l1, x0, y0, [mv1x, mv1y], &wp);
            // Bi candidate: independent ME per list, joint quarter
            // refinement of each vector against the other fixed.
            let (mut bmv0, mut bmv1) = ([mv0x, mv0y], [mv1x, mv1y]);
            let mut bi_sad = block_sad_gen(&orig, &refs, x0, y0, InterPred::bi(bmv0, bmv1).with_weights(wp));
            for slot in 0..2 {
                let base = if slot == 0 { bmv0 } else { bmv1 };
                for dx in -2..=2i32 {
                    for dy in -2..=2i32 {
                        let cand = [base[0] + dx, base[1] + dy];
                        let trial = if slot == 0 {
                            InterPred::bi(cand, bmv1).with_weights(wp)
                        } else {
                            InterPred::bi(bmv0, cand).with_weights(wp)
                        };
                        let sad = block_sad_gen(&orig, &refs, x0, y0, trial);
                        if sad < bi_sad {
                            bi_sad = sad;
                            if slot == 0 {
                                bmv0 = cand;
                            } else {
                                bmv1 = cand;
                            }
                        }
                    }
                }
            }

            let mut best = intra_sad;
            let mut choice = BChoice::Intra;
            for (sad, ch) in [
                (sad_l1, BChoice::L1([mv1x, mv1y])),
                (sad_l0, BChoice::L0([mv0x, mv0y])),
                (bi_sad, BChoice::Bi(bmv0, bmv1)),
                (merge_sad, BChoice::Merge(merge_idx)),
            ] {
                if sad <= best {
                    best = sad;
                    choice = ch;
                }
            }

            match choice {
                BChoice::Merge(idx) => {
                    let cand = merge_list[idx];
                    let ip = InterPred::from_motion(&cand).with_weights(wp);
                    let pred = Pred::Inter(ip);
                    let mut trees: Vec<TuTree> = Vec::with_capacity(4);
                    for tu in 0..4 {
                        let (tx, ty) = (x0 + (tu % 2) * 32, y0 + (tu / 2) * 32);
                        let (tree, _cost) = decide_apply(
                            &mut pic, &orig, tx, ty, 5, 1, pred, Some(refs), cfg.qp, qp_c, &invs, lambda,
                        );
                        trees.push(tree);
                    }
                    let all_zero = trees.iter().all(|t| !t.any_luma() && !t.any_cb() && !t.any_cr());
                    enc.encode_bin(CU_SKIP + skip_inc, all_zero as u32);
                    pic.info.set_skip(x0, y0, 64, 64, all_zero);
                    pic.info.set_motion(x0, y0, 64, 64, cand);
                    pic.info.set_pred(
                        x0, y0, 64, 64,
                        if all_zero { oc_hevc::picture::PRED_SKIP } else { oc_hevc::picture::PRED_INTER },
                        6,
                    );
                    pic.info.set_qp(x0, y0, 64, 64, cfg.qp as i16);
                    if all_zero {
                        encode_merge_idx(&mut enc, idx, 5);
                    } else {
                        enc.encode_bin(PRED_MODE, 0);
                        enc.encode_bin(PART_MODE, 1);
                        enc.encode_bin(MERGE_FLAG, 1);
                        encode_merge_idx(&mut enc, idx, 5);
                        let any_cb_cu = trees.iter().any(|t| t.any_cb());
                        let any_cr_cu = trees.iter().any(|t| t.any_cr());
                        enc.encode_bin(CBF_CHROMA, any_cb_cu as u32);
                        enc.encode_bin(CBF_CHROMA, any_cr_cu as u32);
                        for (tu, tree) in trees.iter().enumerate() {
                            let (tx, ty) = (x0 + (tu % 2) * 32, y0 + (tu / 2) * 32);
                            emit_tu(
                                &mut enc, &mut pic, tree, tx, ty, 5, 1, any_cb_cu, any_cr_cu, pred,
                                cfg.qp, qp_c,
                            );
                        }
                    }
                }
                BChoice::L0(_) | BChoice::L1(_) | BChoice::Bi(..) => {
                    let (ip, used_lists): (InterPred, [bool; 2]) = match choice {
                        BChoice::L0(m) => (InterPred::l0(m).with_weights(wp), [true, false]),
                        BChoice::L1(m) => (InterPred::l1(m).with_weights(wp), [false, true]),
                        BChoice::Bi(a, b) => (InterPred::bi(a, b).with_weights(wp), [true, true]),
                        _ => unreachable!(),
                    };
                    let pred = Pred::Inter(ip);
                    enc.encode_bin(CU_SKIP + skip_inc, 0);
                    pic.info.set_skip(x0, y0, 64, 64, false);
                    enc.encode_bin(PRED_MODE, 0); // inter
                    enc.encode_bin(PART_MODE, 1); // 2Nx2N
                    enc.encode_bin(MERGE_FLAG, 0);
                    // inter_pred_idc (64x64 PU, ct_depth 0)
                    match choice {
                        BChoice::Bi(..) => enc.encode_bin(INTER_PRED, 1),
                        BChoice::L1(_) => {
                            enc.encode_bin(INTER_PRED, 0);
                            enc.encode_bin(INTER_PRED + 4, 1);
                        }
                        _ => {
                            enc.encode_bin(INTER_PRED, 0);
                            enc.encode_bin(INTER_PRED + 4, 0);
                        }
                    }
                    let mut motion = oc_hevc::motion::Motion {
                        mv: [[0, 0], [0, 0]],
                        ref_idx: [0, 0],
                        used: used_lists,
                    };
                    for l in 0..2 {
                        if !used_lists[l] {
                            continue;
                        }
                        let amvp = amvp_b(
                            &pic, x0, y0, w, h, l, poc as i32, poc_l0 as i32, poc_l1 as i32,
                        );
                        let target = ip.mv[l];
                        let cost = |c: [i32; 2]| {
                            (target[0] - c[0]).unsigned_abs() + (target[1] - c[1]).unsigned_abs()
                        };
                        let mvp_idx = usize::from(cost(amvp[1]) < cost(amvp[0]));
                        let mvd = [target[0] - amvp[mvp_idx][0], target[1] - amvp[mvp_idx][1]];
                        encode_mvd(&mut enc, mvd);
                        enc.encode_bin(MVP_LX, mvp_idx as u32);
                        motion.mv[l] = [target[0] as i16, target[1] as i16];
                    }
                    pic.info.set_motion(x0, y0, 64, 64, motion);
                    pic.info.set_pred(x0, y0, 64, 64, oc_hevc::picture::PRED_INTER, 6);
                    pic.info.set_qp(x0, y0, 64, 64, cfg.qp as i16);

                    let mut trees: Vec<TuTree> = Vec::with_capacity(4);
                    for tu in 0..4 {
                        let (tx, ty) = (x0 + (tu % 2) * 32, y0 + (tu / 2) * 32);
                        let (tree, _cost) = decide_apply(
                            &mut pic, &orig, tx, ty, 5, 1, pred, Some(refs), cfg.qp, qp_c, &invs, lambda,
                        );
                        trees.push(tree);
                    }
                    let any = trees.iter().any(|t| t.any_luma() || t.any_cb() || t.any_cr());
                    enc.encode_bin(RQT_ROOT_CBF, any as u32);
                    if any {
                        let any_cb_cu = trees.iter().any(|t| t.any_cb());
                        let any_cr_cu = trees.iter().any(|t| t.any_cr());
                        enc.encode_bin(CBF_CHROMA, any_cb_cu as u32);
                        enc.encode_bin(CBF_CHROMA, any_cr_cu as u32);
                        for (tu, tree) in trees.iter().enumerate() {
                            let (tx, ty) = (x0 + (tu % 2) * 32, y0 + (tu / 2) * 32);
                            emit_tu(
                                &mut enc, &mut pic, tree, tx, ty, 5, 1, any_cb_cu, any_cr_cu, pred,
                                cfg.qp, qp_c,
                            );
                        }
                    }
                }
                BChoice::Intra => {
                    enc.encode_bin(CU_SKIP + skip_inc, 0);
                    pic.info.set_skip(x0, y0, 64, 64, false);
                    enc.encode_bin(PRED_MODE, 1); // intra
                    enc.encode_bin(PREV_INTRA_LUMA_PRED, 1);
                    match midx {
                        0 => enc.encode_bypass(0),
                        1 => {
                            enc.encode_bypass(1);
                            enc.encode_bypass(0);
                        }
                        _ => {
                            enc.encode_bypass(1);
                            enc.encode_bypass(1);
                        }
                    }
                    enc.encode_bin(INTRA_CHROMA_PRED, 0);
                    pic.info.set_intra(x0, y0, 64, 64, mode, 0);
                    pic.info.set_pred(x0, y0, 64, 64, oc_hevc::picture::PRED_INTRA, 6);
                    pic.info.set_qp(x0, y0, 64, 64, cfg.qp as i16);
                    emit_cu_trees(
                        &mut enc, &mut pic, &orig, x0, y0, Pred::Intra(mode), None, cfg, qp_c, &invs,
                        true,
                    );
                }
            }
            let last_ctu = cty + 1 == h / 64 && ctx_ + 1 == w / 64;
            enc.encode_terminate(last_ctu as u32);
        }
    }
    enc.flush_bytes(2);
    let cabac = enc.into_bytes();
    let mut rbsp = header;
    rbsp.extend_from_slice(&cabac);
    let recon = snapshot(&pic);
    (nal_unit(1, &rbsp), recon)
}

/// Stateful sequence encoder: I-B-B-P GOP in display order.  The
/// first frame is an IDR picture (with parameter sets); anchors at
/// POC 0, 3, 6, ... are P slices referencing the previous anchor, and
/// the two frames between anchors are buffered and emitted as B
/// slices (L0 previous anchor, L1 next anchor) once the next anchor
/// is encoded.  `encode_frame` returns the bytes to append in decode
/// order (empty while a B frame is buffered); `finish` flushes any
/// trailing buffered frames as P slices chained off the last anchor.
pub struct SequenceEncoder {
    cfg: Config,
    /// Display-order index of the next frame fed by the caller (= POC).
    poc: u32,
    /// Last coded anchor reconstruction and its POC.
    anchor: Option<(RefPic, u32)>,
    /// Buffered B frames awaiting their future anchor: (yuv, poc).
    pending: Vec<(Vec<u8>, u32)>,
}

impl SequenceEncoder {
    pub fn new(cfg: Config) -> Self {
        SequenceEncoder {
            cfg,
            poc: 0,
            anchor: None,
            pending: Vec::new(),
        }
    }

    /// Encodes one frame in display order; the returned bytes are the
    /// decode-order output slice(s) becoming available now (possibly
    /// empty or several pictures).  Parameter sets precede frame 0.
    pub fn encode_frame(&mut self, yuv: &[u8]) -> Result<Vec<u8>> {
        validate(&self.cfg, yuv)?;
        let poc = self.poc;
        self.poc += 1;
        let Some((anchor_pic, anchor_poc)) = &self.anchor else {
            let mut out = vps_nal();
            out.extend_from_slice(&sps_nal(&self.cfg));
            out.extend_from_slice(&pps_nal(&self.cfg));
            let (nal, recon) = slice_nal_intra(&self.cfg, yuv);
            out.extend_from_slice(&nal);
            self.anchor = Some((recon, 0));
            return Ok(out);
        };
        if poc % 3 != 0 {
            self.pending.push((yuv.to_vec(), poc));
            return Ok(Vec::new());
        }
        // Anchor frame: P against the previous anchor, then flush the
        // buffered B frames against (previous anchor, this anchor).
        let (nal, recon) = slice_nal_inter(&self.cfg, yuv, poc, *anchor_poc, anchor_pic);
        let mut out = nal;
        let pending = std::mem::take(&mut self.pending);
        for (byuv, bpoc) in &pending {
            let (bnal, _brecon) = slice_nal_b(
                &self.cfg, byuv, *bpoc, *anchor_poc, anchor_pic, poc, &recon,
            );
            out.extend_from_slice(&bnal);
        }
        self.anchor = Some((recon, poc));
        Ok(out)
    }

    /// Flushes trailing buffered B frames as P slices (each chaining
    /// off the previous reconstruction), in display order.  This is
    /// not terminal: encoding may continue afterwards, with POCs and
    /// the anchor chain simply continuing (a second `finish()` with
    /// nothing pending returns empty bytes).
    pub fn finish(&mut self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let pending = std::mem::take(&mut self.pending);
        for (byuv, bpoc) in &pending {
            let Some((anchor_pic, anchor_poc)) = &self.anchor else {
                break;
            };
            let (nal, recon) = slice_nal_inter(&self.cfg, byuv, *bpoc, *anchor_poc, anchor_pic);
            out.extend_from_slice(&nal);
            self.anchor = Some((recon, *bpoc));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_ok(cfg: &Config, frames: usize) -> Vec<oc_hevc::picture::Picture> {
        let yuv = vec![0u8; (cfg.width * cfg.height * 3 / 2) as usize];
        let mut stream = Vec::new();
        for _ in 0..frames {
            stream.extend_from_slice(&encode_picture(cfg, &yuv).unwrap());
        }
        let mut dec = oc_hevc::Decoder::new();
        dec.decode_annex_b(&stream).unwrap()
    }

    #[test]
    fn single_ctb_picture_round_trips() {
        let cfg = Config {
            width: 64,
            height: 64,
            qp: 30,
            weighted: true,
        };
        let pics = decode_ok(&cfg, 1);
        assert_eq!(pics.len(), 1);
        assert_eq!((pics[0].width, pics[0].height), (64, 64));
    }

    #[test]
    fn coded_samples_are_close_to_the_input() {
        let cfg = Config {
            width: 64,
            height: 64,
            qp: 20,
            weighted: true,
        };
        // Smooth gradient: DC/planar prediction plus coded residual
        // should reconstruct it closely at this QP.
        let mut yuv = vec![0u8; 64 * 64 * 3 / 2];
        for y in 0..64 {
            for x in 0..64 {
                yuv[y * 64 + x] = (100 + x / 2 + y / 4) as u8;
            }
        }
        for i in 64 * 64..yuv.len() {
            yuv[i] = 128;
        }
        let stream = encode_picture(&cfg, &yuv).unwrap();
        let mut dec = oc_hevc::Decoder::new();
        let pics = dec.decode_annex_b(&stream).unwrap();
        assert_eq!(pics.len(), 1);
        let recon = &pics[0].y.data;
        let mut err = 0i64;
        for y in 0..64 {
            for x in 0..64 {
                err += (recon[y * 64 + x] as i64 - yuv[y * 64 + x] as i64).abs();
            }
        }
        // Mean absolute error well under one quantization step's worth
        // of drift for a smooth ramp.
        assert!(err < 64 * 64 * 2, "mean abs error {} too large", err / (64 * 64));
    }

    #[test]
    fn two_ctb_row_and_second_frame_round_trip() {
        let cfg = Config {
            width: 128,
            height: 64,
            qp: 26,
            weighted: true,
        };
        let pics = decode_ok(&cfg, 2);
        assert_eq!(pics.len(), 2);
        assert_eq!((pics[1].width, pics[1].height), (128, 64));
    }

    #[test]
    fn rejects_undersized_input_and_bad_geometry() {
        let cfg = Config {
            width: 64,
            height: 64,
            qp: 30,
            weighted: true,
        };
        assert_eq!(encode_picture(&cfg, &[0u8; 10]), Err(Error::InputTooShort));
        let bad = Config { width: 100, ..cfg };
        assert_eq!(encode_picture(&bad, &[0u8; 10000]), Err(Error::InvalidSize));
    }
    #[test]
    fn sequence_p_frames_track_motion() {
        // Two frames differing only by a translating bright block:
        // frame 1 must arrive as a P slice whose reconstruction follows
        // the block, in far fewer bytes than an all-intra coding.
        let cfg = Config {
            width: 128,
            height: 64,
            qp: 26,
            weighted: true,
        };
        let make = |dx: usize, dy: usize| -> Vec<u8> {
            let mut yuv = vec![0u8; 128 * 64 * 3 / 2];
            for y in 0..64 {
                for x in 0..128 {
                    yuv[y * 128 + x] = (80 + (x + y) / 4) as u8;
                }
            }
            for y in 0..32 {
                for x in 0..32 {
                    yuv[(16 + dy + y) * 128 + 16 + dx + x] = 200;
                }
            }
            for i in 128 * 64..yuv.len() {
                yuv[i] = 128;
            }
            yuv
        };
        let f0 = make(0, 0);
        let f1 = make(8, 4);
        let mut enc = SequenceEncoder::new(cfg);
        let mut stream = enc.encode_frame(&f0).unwrap();
        let p_bytes = enc.encode_frame(&f1).unwrap();
        let p_bytes = [p_bytes, enc.finish().unwrap()].concat();
        stream.extend_from_slice(&p_bytes);
        let intra_alone = encode_picture(&cfg, &f1).unwrap().len();
        assert!(
            p_bytes.len() < intra_alone,
            "P frame {} bytes not smaller than intra {} bytes",
            p_bytes.len(),
            intra_alone
        );
        let mut dec = oc_hevc::Decoder::new();
        let pics = dec.decode_annex_b(&stream).unwrap();
        assert_eq!(pics.len(), 2);
        let mae = |pic: &oc_hevc::picture::Picture, src: &[u8]| -> i64 {
            pic.y.data
                .iter()
                .zip(src[..128 * 64].iter())
                .map(|(a, b)| (*a as i64 - *b as i64).abs())
                .sum::<i64>()
                / (128 * 64) as i64
        };
        let err_moved = mae(&pics[1], &f1);
        let err_static = mae(&pics[1], &f0);
        assert!(err_moved < err_static, "P frame did not track the motion: {err_moved} vs {err_static}");
        assert!(err_moved < 8, "P frame mean abs error {err_moved} too large");
    }

    #[test]
    fn gop_b_frames_decode_in_display_order() {
        // Seven frames (decode order I P B B P B B) with per-frame
        // distinct content: a global luma offset per frame plus a
        // block translating 8 px/frame.  Assertions are order-
        // discriminating by construction: POCs must be 0..7 in
        // output order, slice types in decode order must be exactly
        // I,P,B,B,P,B,B, and every picture must be closer (MAE) to
        // its own source frame than to any other frame's source.
        // (Mutation-checked during review: B-as-P coding and swapped
        // B POC labels both fail these assertions.)
        let cfg = Config {
            width: 128,
            height: 64,
            qp: 26,
            weighted: true,
        };
        let make = |step: usize| -> Vec<u8> {
            let mut yuv = vec![0u8; 128 * 64 * 3 / 2];
            for y in 0..64 {
                for x in 0..128 {
                    yuv[y * 128 + x] = (60 + (x * 5 + y * 3) % 110 + step * 7) as u8;
                }
            }
            let dx = step * 8;
            for y in 0..24 {
                for x in 0..24 {
                    yuv[(20 + y) * 128 + 8 + dx + x] = 210;
                }
            }
            for i in 128 * 64..yuv.len() {
                yuv[i] = (100 + step * 7) as u8;
            }
            yuv
        };
        let mut enc = SequenceEncoder::new(cfg);
        let mut stream = Vec::new();
        for f in 0..7 {
            stream.extend_from_slice(&enc.encode_frame(&make(f)).unwrap());
        }
        stream.extend_from_slice(&enc.finish().unwrap());
        // Slice types in decode order, parsed with the shared header
        // parser (independent of pixel reconstruction).
        let nals = oc_hevc::nal::split_annex_b(&stream);
        let sps_nal = nals.iter().find(|n| !n.is_empty() && (n[0] >> 1) & 0x3f == 33).unwrap();
        let pps_nal = nals.iter().find(|n| !n.is_empty() && (n[0] >> 1) & 0x3f == 34).unwrap();
        let sps = oc_hevc::param::Sps::parse_nal(sps_nal).unwrap();
        let pps = oc_hevc::param::Pps::parse_nal(pps_nal).unwrap();
        let mut letters = String::new();
        for nal in &nals {
            if !nal.is_empty() && matches!((nal[0] >> 1) & 0x3f, 1 | 19) {
                let hdr = oc_hevc::slice_header::SliceHeader::parse(nal, &sps, &pps, 2).unwrap();
                letters.push(hdr.slice_type.letter());
            }
        }
        assert_eq!(letters, "IPBBPBB", "decode-order slice types");
        let mut dec = oc_hevc::Decoder::new();
        let pics = dec.decode_annex_b(&stream).unwrap();
        assert_eq!(pics.len(), 7, "expected 7 pictures in display order");
        let mae_to = |pic: &oc_hevc::picture::Picture, src: &[u8]| -> i64 {
            pic.y.data
                .iter()
                .zip(src[..128 * 64].iter())
                .map(|(a, b)| (*a as i64 - *b as i64).abs())
                .sum::<i64>()
                / (128 * 64) as i64
        };
        for (f, pic) in pics.iter().enumerate() {
            assert_eq!(pic.poc, f as i32, "picture {f} poc");
            let own = mae_to(pic, &make(f));
            assert!(own < 10, "frame {f} mae {own} too large");
            for g in 0..7 {
                if g != f {
                    let other = mae_to(pic, &make(g));
                    assert!(
                        own < other,
                        "frame {f} closer to source {g} ({other}) than own ({own}): order not discriminated"
                    );
                }
            }
        }
    }

    #[test]
    fn fractional_prediction_matches_spec_taps() {
        // Luma mv=(1,0): horizontal 1/4 filter (table 8-5 row 1);
        // chroma mv=(2,2): eighth-sample fraction 2 both ways
        // (table 8-6 row 2).  Expected values are summed directly
        // from the spec taps, per sample, with clamped borders.
        let mk = |w: usize, h: usize, f: &dyn Fn(usize, usize) -> u16| RefPic {
            planes: [
                (0..h * w).map(|i| f(i % w, i / w)).collect(),
                (0..h * w / 4).map(|i| f(i % (w / 2), i / (w / 2))).collect(),
                (0..h * w / 4).map(|i| f(i % (w / 2), i / (w / 2))).collect(),
            ],
            pw: [w, w / 2, w / 2],
            ph: [h, h / 2, h / 2],
        };
        let rp = mk(16, 16, &|x, y| ((x * 11 + y * 7) % 200) as u16);
        let smp = |c: usize, x: i32, y: i32| {
            let plane = &rp.planes[c];
            let w = rp.pw[c] as i32;
            let h = rp.ph[c] as i32;
            plane[y.clamp(0, h - 1) as usize * w as usize + x.clamp(0, w - 1) as usize] as i32
        };
        let ht1 = [-1, 4, -10, 58, 17, -5, 1, 0];
        let pred = mc_plane14(&rp, 0, 4, 4, 4, 4, [1, 0]);
        for j in 0..4 {
            for i in 0..4 {
                let acc: i32 = ht1.iter().enumerate().map(|(k, t)| t * smp(0, 4 + i as i32 - 3 + k as i32, 4 + j as i32)).sum();
                assert_eq!(mc_round14(pred[j * 4 + i]), ((acc + 32) >> 6).clamp(0, 255), "luma ({i},{j})");
            }
        }
        let ht2 = [-1, 4, -11, 40, 40, -11, 4, -1];
        let pred = mc_plane14(&rp, 0, 4, 4, 4, 4, [2, 0]);
        for j in 0..4 {
            for i in 0..4 {
                let acc: i32 = ht2.iter().enumerate().map(|(k, t)| t * smp(0, 4 + i as i32 - 3 + k as i32, 4 + j as i32)).sum();
                assert_eq!(mc_round14(pred[j * 4 + i]), ((acc + 32) >> 6).clamp(0, 255), "luma half ({i},{j})");
            }
        }
        let et2 = [-4, 54, 16, -2];
        let pred = mc_plane14(&rp, 1, 2, 2, 4, 4, [2, 2]);
        for j in 0..4 {
            for i in 0..4 {
                let mut acc = 0i32;
                for (ky, tv) in et2.iter().enumerate() {
                    for (kx, th) in et2.iter().enumerate() {
                        acc += tv * th * smp(1, 2 + i as i32 - 1 + kx as i32, 2 + j as i32 - 1 + ky as i32);
                    }
                }
                assert_eq!(mc_round14(pred[j * 4 + i]), ((acc >> 6) + 32 >> 6).clamp(0, 255), "chroma ({i},{j})");
            }
        }
        // Negative fraction wraps to the previous sample (mv=(-1,0)).
        let pred = mc_plane14(&rp, 0, 4, 4, 2, 2, [-1, 0]);
        let ht3 = [1, -5, 17, 58, -10, 4, -1, 0];
        for j in 0..2 {
            for i in 0..2 {
                let acc: i32 = ht3.iter().enumerate().map(|(k, t)| t * smp(0, 3 + i as i32 - 2 + k as i32, 4 + j as i32)).sum();
                assert_eq!(mc_round14(pred[j * 2 + i]), ((acc + 32) >> 6).clamp(0, 255), "neg ({i},{j})");
            }
        }
    }

    #[test]
    fn estimate_motion_refines_to_fractional_pel() {
        // Direct gate on the quarter-sample ME refinement: the
        // original is the reference ramp shifted by half a sample, so
        // the winner must be mv=(2,0) quarter units with SAD far
        // below the best integer displacement.  (Disabling the
        // refinement loop fails this test.)
        // Hash texture (sharp autocorrelation, no equivalent-shift
        // degeneracies); the original is its exact half-sample
        // shift, produced with the filtered prediction itself (the
        // taps are gated independently by the spec-tap test).
        let mut refl = vec![0u16; 64 * 64];
        let mut seed = 0x9e3779b9u32;
        for v in refl.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = ((seed >> 16) % 200) as u16;
        }
        let chroma = vec![128u16; 32 * 32];
        let origc = vec![128u8; 32 * 32];
        let rp = RefPic {
            planes: [refl, chroma.clone(), chroma],
            pw: [64, 32, 32],
            ph: [64, 32, 32],
        };
        let shifted = mc_plane14(&rp, 0, 0, 0, 64, 64, [2, 0]);
        let origl: Vec<u8> = shifted.iter().map(|&v| mc_round14(v) as u8).collect();
        let orig: [(&[u8], usize); 3] = [(&origl, 64), (&origc, 32), (&origc, 32)];
        let (mvx, mvy, sad) = estimate_motion(&orig, &rp, 0, 0);
        let sad_int = block_sad_frac(&orig, &rp, 0, 0, [0, 0]);
        assert_eq!((mvx, mvy), (2, 0), "fractional winner");
        assert_eq!(sad, 0, "half-shifted original must match exactly");
        assert!(sad_int > 0);
    }

    #[test]
    fn static_second_frame_is_coded_as_skip() {
        // Second frame is bit-identical to the first frame's
        // reconstruction, so the zero-MV merge prediction is exact
        // and every CU must be coded as skip (residual all zero).
        // Asserted on the decoder's per-cell skip flags, which the
        // pre-skip explicit path (and a forced-non-skip mutation)
        // cannot satisfy.  A third identical frame then exercises
        // skip-after-skip neighbour contexts.
        let cfg = Config {
            width: 128,
            height: 128,
            qp: 26,
            weighted: true,
        };
        let mut yuv = vec![0u8; 128 * 128 * 3 / 2];
        for y in 0..128 {
            for x in 0..128 {
                yuv[y * 128 + x] = (70 + (x * 3 + y * 5) % 90) as u8;
            }
        }
        for i in 128 * 128..yuv.len() {
            yuv[i] = (98 + (i % 60)) as u8;
        }
        let mut enc = SequenceEncoder::new(cfg);
        let mut stream = enc.encode_frame(&yuv).unwrap();
        // Decode the IDR to obtain the exact reconstruction the
        // encoder will predict from, and feed that back as frame 1.
        let mut dec0 = oc_hevc::Decoder::new();
        let idr = dec0.decode_annex_b(&stream).unwrap();
        assert_eq!(idr.len(), 1);
        let mut f1 = vec![0u8; 128 * 128 * 3 / 2];
        for (dst, src) in f1.iter_mut().zip(
            idr[0].y.data[..128 * 128]
                .iter()
                .chain(idr[0].u.data[..64 * 64].iter())
                .chain(idr[0].v.data[..64 * 64].iter()),
        ) {
            *dst = *src as u8;
        }
        let mut p_bytes = enc.encode_frame(&f1).unwrap();
        p_bytes.extend_from_slice(&enc.finish().unwrap());
        stream.extend_from_slice(&p_bytes);
        let mut dec = oc_hevc::Decoder::new();
        let pics = dec.decode_annex_b(&stream).unwrap();
        assert_eq!(pics.len(), 2);
        assert!(
            pics[1].info.skip.iter().all(|&s| s == 1),
            "second identical-to-recon frame must be all-skip"
        );
        assert_eq!(pics[1].y.data, idr[0].y.data, "skip frame must reconstruct exactly");
        // Third frame: same again (trailing P flush; skip neighbours).
        let mut p3 = enc.encode_frame(&f1).unwrap();
        p3.extend_from_slice(&enc.finish().unwrap());
        let pics3 = dec.decode_annex_b(&p3).unwrap();
        assert_eq!(pics3.len(), 1);
        assert!(
            pics3[0].info.skip.iter().all(|&s| s == 1),
            "third identical-to-recon frame must be all-skip"
        );
    }

    #[test]
    fn weighted_defaults_match_unweighted_rounding() {
        // At the spec default (weight 1<<denom, offset 0) the weighted
        // combinations must reproduce the unweighted rounding exactly
        // for every denominator, including negative subpel
        // intermediates; a non-default offset then shifts by exactly
        // that many samples at 8-bit depth.
        let samples = [-12345i32, -1000, -129, -1, 0, 1, 31, 32, 63, 64, 999, 100 * 64, 255 * 64, 300 * 64];
        for denom in 0..=7u32 {
            let def = (1i32 << denom, 0);
            for &a in &samples {
                assert_eq!(weighted_single14(a, def, denom), mc_round14(a), "single d={denom} a={a}");
                for &b in &samples {
                    assert_eq!(
                        weighted_bi14(a, b, def, def, denom),
                        ((a + b + 64) >> 7).clamp(0, 255),
                        "bi d={denom} a={a} b={b}"
                    );
                }
            }
            // Same value, negative offset: 100 -> 93 at any denominator.
            assert_eq!(weighted_single14(100 * 64, (def.0, -7), denom), 93, "neg offset d={denom}");
            // Half gain: weight 1<<denom halved is 1<<(denom-1) (d>=1).
            if denom >= 1 {
                assert_eq!(weighted_single14(100 * 64, (def.0 / 2, 0), denom), 50, "half gain d={denom}");
            }
        }
        // Bi offsets: (o0+o1) = 4 on 100/100 at denom 0 adds 2 samples
        // ((12800 + (5<<6)) >> 7 = 102).
        assert_eq!(weighted_bi14(100 * 64, 100 * 64, (1, 2), (1, 2), 0), 102);
        assert_eq!(weighted_bi14(100 * 64, 100 * 64, (1, -3), (1, -3), 0), 97);
        // defaults_at builds the all-default table the writer signals
        // with flags clear.
        let t = SliceWeights::defaults_at(5, 0);
        assert!(t.is_default());
        assert_eq!(t.weight_of(1, 2), (32, 0));
        assert!(SliceWeights::identity().is_default());
    }

    #[test]
    fn gain_fit_recovers_synthetic_fade() {
        // Spread samples under an exact gain/offset fade: the fit
        // must recover both within quantization tolerance, for the
        // single-list and the symmetric bi-predictive forms.
        let mut single = Vec::new();
        let mut bi = Vec::new();
        for i in 0..4096i32 {
            let s = 20 + (i * 37) % 220;
            let a14 = s << 6;
            let o1 = (0.65 * s as f64 + 8.0).round().clamp(0.0, 255.0) as i32;
            single.push((a14, o1));
            let o2 = (0.7 * s as f64 - 5.0).round().clamp(0.0, 255.0) as i32;
            bi.push((a14, a14, o2));
        }
        let t = fit_single_weights(&single);
        assert!(!t.is_default(), "fade fit must signal weights: {t:?}");
        let (w, off) = t.luma[0][0];
        let gain = w as f64 / (1u32 << t.luma_denom) as f64;
        assert!((gain - 0.65).abs() < 0.02, "gain {gain}");
        assert!((off - 8).abs() <= 2, "offset {off}");
        // Chroma keeps defaults at the fitted denominator.
        assert_eq!(t.weight_of(0, 1), (1i32 << t.luma_denom, 0));
        let sse_w: i64 = single.iter().map(|&(a, o)| {
            let d = weighted_single14(a, (w, off), t.luma_denom) as i64 - o as i64;
            d * d
        }).sum();
        let sse_i: i64 = single.iter().map(|&(a, o)| {
            let d = mc_round14(a) as i64 - o as i64;
            d * d
        }).sum();
        assert!(sse_w * 2 < sse_i, "weighted sse {sse_w} vs identity {sse_i}");

        let tb = fit_bi_weights(&bi);
        assert!(!tb.is_default(), "bi fade fit must signal weights: {tb:?}");
        assert_eq!(tb.luma[0][0], tb.luma[1][0], "bi fit is symmetric");
        let (wb, offb) = tb.luma[0][0];
        let gainb = wb as f64 / (1u32 << tb.luma_denom) as f64;
        assert!((gainb - 0.7).abs() < 0.02, "bi gain {gainb}");
        assert!((offb + 5).abs() <= 2, "bi offset {offb}");

        // Identity content falls back to the denom-0 default table.
        let flat: Vec<(i32, i32)> = (0..512i32).map(|i| (((20 + i % 200) << 6), 20 + i % 200)).collect();
        assert_eq!(fit_single_weights(&flat), SliceWeights::identity());
        let flat_bi: Vec<(i32, i32, i32)> = flat.iter().map(|&(a, o)| (a, a, o)).collect();
        assert_eq!(fit_bi_weights(&flat_bi), SliceWeights::identity());
    }

    #[test]
    fn weighted_fade_sequence_smaller_and_closer() {
        // Frame 1 is frame 0 under a global 0.6 gain + 10 offset
        // fade: weighted prediction should near-skip it, coding far
        // fewer bytes and reconstructing closer than the unweighted
        // residual coding of the same fade.
        let (w, h) = (128usize, 64usize);
        let mut base = vec![0u8; w * h];
        for i in 0..w * h {
            base[i] = (((i as u32).wrapping_mul(1103515245).wrapping_add(12345) >> 16) % 170 + 35) as u8;
        }
        let scaled = |f: f64, add: i32, v: u8| (f * v as f64).round().clamp(0.0, 255.0) as i32 + add;
        let frame = |gain: f64, add: i32| -> Vec<u8> {
            let mut yuv = vec![128u8; w * h * 3 / 2];
            for i in 0..w * h {
                yuv[i] = scaled(gain, add, base[i]).clamp(0, 255) as u8;
            }
            for i in w * h..yuv.len() {
                yuv[i] = scaled(gain, add, 128).clamp(0, 255) as u8;
            }
            yuv
        };
        let f0 = frame(1.0, 0);
        let f1 = frame(0.6, 10);
        let run = |weighted: bool| -> (Vec<u8>, i64) {
            let cfg = Config { width: w as u32, height: h as u32, qp: 26, weighted };
            let mut enc = SequenceEncoder::new(cfg);
            let mut stream = enc.encode_frame(&f0).unwrap();
            stream.extend_from_slice(&enc.encode_frame(&f1).unwrap());
            stream.extend_from_slice(&enc.finish().unwrap());
            let mut dec = oc_hevc::Decoder::new();
            let pics = dec.decode_annex_b(&stream).unwrap();
            assert_eq!(pics.len(), 2);
            let mae: i64 = pics[1].y.data.iter().zip(f1[..w * h].iter())
                .map(|(a, b)| (*a as i64 - *b as i64).abs()).sum();
            (stream, mae / (w * h) as i64)
        };
        let (ws, wmae) = run(true);
        let (us, umae) = run(false);
        assert!(ws.len() < us.len(), "weighted {} bytes not smaller than unweighted {}", ws.len(), us.len());
        assert!(wmae <= umae, "weighted mae {wmae} worse than unweighted {umae}");
        assert!(wmae < 6, "weighted mae {wmae} too large");
    }

    #[test]
    fn signalled_table_round_trips_through_decoder_parser() {
        // The writer signals (effective - default) and the decoder
        // parser derives effective weights back by adding the
        // default; a 0.6-gain fade slice must therefore parse to an
        // effective gain of ~0.6 (this is the shape libx265 signals
        // as e.g. -65 at denom 7 for a 0.5 gain).
        let (w, h) = (128usize, 64usize);
        let mut base = vec![0u8; w * h];
        for i in 0..w * h {
            base[i] = (((i as u32).wrapping_mul(1103515245).wrapping_add(12345) >> 16) % 170 + 35) as u8;
        }
        let frame = |gain: f64, add: i32| -> Vec<u8> {
            let mut yuv = vec![128u8; w * h * 3 / 2];
            for i in 0..w * h {
                let v = (gain * base[i] as f64).round() as i32 + add;
                yuv[i] = v.clamp(0, 255) as u8;
            }
            yuv
        };
        let cfg = Config { width: w as u32, height: h as u32, qp: 26, weighted: true };
        let mut enc = SequenceEncoder::new(cfg);
        let mut stream = enc.encode_frame(&frame(1.0, 0)).unwrap();
        stream.extend_from_slice(&enc.encode_frame(&frame(0.6, 10)).unwrap());
        stream.extend_from_slice(&enc.finish().unwrap());
        let nals = oc_hevc::nal::split_annex_b(&stream);
        let sps_nal = nals.iter().find(|n| !n.is_empty() && (n[0] >> 1) & 0x3f == 33).unwrap();
        let pps_nal = nals.iter().find(|n| !n.is_empty() && (n[0] >> 1) & 0x3f == 34).unwrap();
        let sps = oc_hevc::param::Sps::parse_nal(sps_nal).unwrap();
        let pps = oc_hevc::param::Pps::parse_nal(pps_nal).unwrap();
        assert!(pps.weighted_pred && pps.weighted_bipred);
        let mut saw_fitted = false;
        for nal in &nals {
            if !nal.is_empty() && matches!((nal[0] >> 1) & 0x3f, 1 | 19) {
                let hd = oc_hevc::slice_header::SliceHeader::parse(nal, &sps, &pps, 2).unwrap();
                if let Some(pw) = &hd.pred_weight {
                    let (wt, _off) = pw.luma[0][0];
                    let gain = wt as f64 / (1u32 << pw.luma_log2_weight_denom) as f64;
                    if (gain - 0.6).abs() < 0.06 {
                        saw_fitted = true;
                    }
                }
            }
        }
        assert!(saw_fitted, "no slice parsed back to a ~0.6 effective gain");
    }

    #[test]
    fn forward_inverse_round_trip() {
        // The forward transform must invert the decoder's two-pass map
        // (Out = M^T F M / (128 * 2^12)) closely enough that a random
        // residual block survives quantize -> dequantize -> inverse
        // transform with only quantization error.  Random data (not a
        // separable ramp) is used so a transposed forward transform
        // cannot hide.
        let n = 32usize;
        let inv = inverse_dct_matrix(n);
        let mut resid = vec![0i32; n * n];
        let mut seed = 0x12345678u32;
        for v in resid.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = ((seed >> 16) % 61) as i32 - 30;
        }
        let levels = forward_levels(&resid, n, 20, &inv);
        let deq: Vec<i32> = levels
            .iter()
            .map(|&l| oc_hevc::transform::dequantize(l, 20, 8, 5, 16))
            .collect();
        let mut out = vec![0i32; n * n];
        oc_hevc::transform::idct_add(&deq, n, 8, &mut out);
        let mae: i64 = resid
            .iter()
            .zip(out.iter())
            .map(|(a, b)| (*a as i64 - *b as i64).abs())
            .sum::<i64>()
            / (n * n) as i64;
        assert!(mae < 2, "round trip mae {mae}");
    }
}
