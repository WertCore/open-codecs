//! HEVC encoder.
//!
//! Step 1 (current): a conformant all-intra stream skeleton.  Parameter
//! sets, the slice header and the CU/transform-tree syntax are written
//! for real with a CABAC encoder built from the same clause-9.3 tables
//! the decoder uses, but every transform unit is coded with
//! `cbf_* = 0`, so the reconstructed picture is exactly the intra
//! prediction the syntax selects (most probable mode 0).  The input
//! samples are validated for length and otherwise not coded yet;
//! residual coding is the next step.  The point of this stage is that
//! FFmpeg and our own decoder both accept the stream and agree on it
//! sample for sample, which pins the header and entropy syntax before
//! any coefficient coding exists.

use oc_hevc::cabac::ContextModel;
use oc_hevc::contexts::{
    init_contexts, CBF_CHROMA, CBF_LUMA, INTRA_CHROMA_PRED, PREV_INTRA_LUMA_PRED, SPLIT_CU,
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
    w.ue(0); // vps_max_dec_pic_buffering_minus1 (highest sub-layer only)
    w.ue(0); // vps_max_num_reorder_pics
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
    w.ue(0); // sps_max_dec_pic_buffering_minus1 (highest sub-layer only)
    w.ue(0); // sps_max_num_reorder_pics
    w.ue(0); // sps_max_latency_increase_plus1
    w.ue(0); // log2_min_luma_coding_block_size_minus3 -> 8
    w.ue(3); // log2_diff_max_min_luma_coding_block_size -> CTB 64
    w.ue(0); // log2_min_luma_transform_block_size_minus2 -> 4
    w.ue(3); // log2_diff_max_min_luma_transform_block_size -> TU 32
    w.ue(0); // max_transform_hierarchy_depth_inter
    w.ue(0); // max_transform_hierarchy_depth_intra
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
    w.flag(false); // weighted_pred_flag
    w.flag(false); // weighted_bipred_flag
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

fn slice_nal(cfg: &Config) -> Vec<u8> {
    // Slice header bits (byte aligned before the CABAC payload).
    let mut hw = BitWriter::new();
    hw.flag(true); // first_slice_segment_in_pic_flag
    hw.flag(false); // no_output_of_prior_pics_flag (IRAP)
    hw.ue(0); // slice_pic_parameter_set_id
    hw.ue(2); // slice_type (I)
    hw.se(0); // slice_qp_delta
    hw.align_one();
    let header = hw.into_bytes();

    let mut models = init_contexts(0, cfg.qp);
    let mut enc = CabacEncoder::new(&mut models);
    let ctb_cols = (cfg.width / 64) as usize;
    let ctb_rows = (cfg.height / 64) as usize;
    for _ in 0..ctb_cols * ctb_rows {
        // coding_quadtree: split_cu_flag = 0 at depth 0 (all CTUs are the
        // same depth, so the context increment is always 0).
        enc.encode_bin(SPLIT_CU, 0);
        // coding_unit (intra, 2Nx2N implicit, PCM disabled in the SPS):
        // prev_intra_luma_pred_flag = 1, mpm_idx = 0 (single 0 bypass bin).
        enc.encode_bin(PREV_INTRA_LUMA_PRED, 1);
        enc.encode_bypass(0);
        // intra_chroma_pred_mode = 0 (derived from luma).
        enc.encode_bin(INTRA_CHROMA_PRED, 0);
        // transform_tree: TU64 splits forced to four TU32 leaves (max TU
        // size 32, hierarchy depth 0); every cbf is 0.
        for _ in 0..4 {
            enc.encode_bin(CBF_CHROMA + 1, 0);
            enc.encode_bin(CBF_CHROMA + 1, 0);
            enc.encode_bin(CBF_LUMA, 0);
        }
    }
    enc.encode_terminate(1); // end_of_slice_segment_flag
    enc.flush_bytes(2);
    let cabac = enc.into_bytes();

    let mut rbsp = header;
    rbsp.extend_from_slice(&cabac);
    nal_unit(19, &rbsp)
}

/// Encodes one 4:2:0 8-bit picture as an Annex B stream (VPS, SPS, PPS,
/// one IDR slice).  The samples in `yuv` are length-checked but, at this
/// stage, not coded: every CU is prediction-only (`cbf_* = 0`).
pub fn encode_picture(cfg: &Config, yuv: &[u8]) -> Result<Vec<u8>> {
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
    let mut out = vps_nal();
    out.extend_from_slice(&sps_nal(cfg));
    out.extend_from_slice(&pps_nal(cfg));
    out.extend_from_slice(&slice_nal(cfg));
    Ok(out)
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
        };
        let pics = decode_ok(&cfg, 1);
        assert_eq!(pics.len(), 1);
        assert_eq!((pics[0].width, pics[0].height), (64, 64));
    }

    #[test]
    fn two_ctb_row_and_second_frame_round_trip() {
        let cfg = Config {
            width: 128,
            height: 64,
            qp: 26,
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
        };
        assert_eq!(encode_picture(&cfg, &[0u8; 10]), Err(Error::InputTooShort));
        let bad = Config { width: 100, ..cfg };
        assert_eq!(encode_picture(&bad, &[0u8; 10000]), Err(Error::InvalidSize));
    }
}
