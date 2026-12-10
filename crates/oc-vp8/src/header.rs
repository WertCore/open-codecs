//! Frame header parsing (RFC 6386 sections 9.3-9.5): the uncompressed
//! header (tag, keyframe magic, dimensions) and the bool-coded
//! compressed header (segmentation, loop filter, quantiser, partition
//! count, probability updates).

use crate::bitreader::BitReader;
use crate::booldec::BoolDecoder;
use crate::error::{Error, Result};
use crate::probs::FrameProbs;
use crate::tables::{KF_UV_MODE_TREE, KF_Y_MODE_TREE, MB_MODE_TREE, MV_MODE_TREE, MVMAG_TREE, MV_SHORT_TREE, REF_FRAME_TREE, UV_MODE_TREE, Y_MODE_TREE};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameType {
    Key,
    Inter,
}

/// Segmentation features for one segment id.
#[derive(Clone, Copy, Debug)]
pub struct SegFeature {
    pub quant_active: bool,
    pub quant_delta: i32,
    pub filter_active: bool,
    pub filter_delta: i32,
    /// false = feature values are absolute, true = delta from base.
    pub mode_delta: bool,
}

impl SegFeature {
    fn new() -> Self {
        SegFeature {
            quant_active: false,
            quant_delta: 0,
            filter_active: false,
            filter_delta: 0,
            mode_delta: false,
        }
    }
}

/// Parsed compressed-header state carried between frames.
#[derive(Clone, Debug)]
pub struct HeaderState {
    pub probs: FrameProbs,
    /// Saved probability sets for last / golden / altref frames.
    pub last_probs: FrameProbs,
    pub golden_probs: FrameProbs,
    pub altref_probs: FrameProbs,
    pub num_partitions: usize,
    pub seg_features: [SegFeature; 4],
    /// Loop-filter delta adjustments by reference frame / intra mode.
    pub lf_delta_ref: [i32; 3],
    pub lf_delta_mode: [i32; 4],
}

impl HeaderState {
    pub fn new() -> Self {
        let p = FrameProbs::new();
        HeaderState {
            last_probs: p.clone(),
            golden_probs: p.clone(),
            altref_probs: p,
            probs: FrameProbs::new(),
            num_partitions: 1,
            seg_features: [SegFeature::new(); 4],
            lf_delta_ref: [0; 3],
            lf_delta_mode: [0; 4],
        }
    }
}

impl Default for HeaderState {
    fn default() -> Self {
        Self::new()
    }
}

/// Everything needed to decode one frame's macroblocks.
#[derive(Clone, Debug)]
pub struct FrameHeader {
    pub frame_type: FrameType,
    pub show_frame: bool,
    pub width: usize,
    pub height: usize,
    /// Byte offset where the first partition (bool stream) begins.
    pub part1_offset: usize,
    pub part_one_size: usize,
    pub segment_active: bool,
    pub filter_level: i32,
    pub sharpness: i32,
    /// Quantiser indices: [Y_DC, Y_AC, Y2_DC, Y2_AC, U_DC, U_AC, V_DC, V_AC].
    pub qindex: [i32; 8],
    pub num_partitions: usize,
    pub refresh_altref: bool,
    pub refresh_golden: bool,
    /// For a hidden inter frame: copy probabilities from frame kind
    /// 0=last, 1=golden, 2=altref (only when `refresh_entropy` is false).
    pub copy_probs: Option<u32>,
    pub refresh_entropy: bool,
}

fn used_nodes(tree: &[i32]) -> Vec<usize> {
    tree.iter()
        .enumerate()
        .filter(|(_, &t)| t >= 0)
        .map(|(i, _)| i)
        .collect()
}

/// Parse the uncompressed header bits and return the frame tag fields
/// plus (for keyframes) dimensions. The bool-coded first partition is
/// *not* consumed here.
pub fn parse_uncompressed(
    data: &[u8],
) -> Result<(FrameType, bool, usize, usize, usize, usize)> {
    if data.len() < 3 {
        return Err(Error::UnexpectedEof);
    }
    let frame_type = if data[0] & 1 == 0 {
        FrameType::Key
    } else {
        FrameType::Inter
    };
    let _version = (data[0] >> 1) & 0x7;
    let show_frame = (data[0] >> 4) & 1 == 1;
    let part_one_size =
        ((data[0] >> 5) as usize) | ((data[1] as usize) << 3) | ((data[2] as usize) << 11);

    if frame_type == FrameType::Key {
        if data.len() < 11 {
            return Err(Error::UnexpectedEof);
        }
        if data[3] != 0x9d || data[4] != 0x01 || data[5] != 0x2a {
            return Err(Error::Invalid("keyframe magic"));
        }
        let mut br = BitReader::new(&data[6..]);
        let width = br.read_bits(14) as usize;
        let _hscale = br.read_bits(2);
        let height = br.read_bits(14) as usize;
        let _vscale = br.read_bits(2);
        let _color_space = br.read_bits(1);
        let _clamp_type = br.read_bits(1);
        if width == 0 || height == 0 {
            return Err(Error::Invalid("zero frame dimension"));
        }
        // tag(3) + magic(3) + dims(4) + colour/clamp byte(1)
        Ok((frame_type, show_frame, width, height, 11, part_one_size))
    } else {
        Ok((frame_type, show_frame, 0, 0, 3, part_one_size))
    }
}

/// Parse the compressed header from the first partition's bool stream.
/// `state` is updated in place (probabilities, segmentation, loop
/// filter deltas, partition count). `dec` is positioned at the start of
/// the first partition and remains usable for token decoding afterwards
/// (the header and the first token partition share the bool stream).
pub fn parse_compressed_header(
    dec: &mut BoolDecoder,
    frame_type: FrameType,
    show_frame: bool,
    width: usize,
    height: usize,
    part_one_size: usize,
    part1_offset: usize,
    state: &mut HeaderState,
    prev_width: usize,
    prev_height: usize,
) -> Result<FrameHeader> {
    let key = frame_type == FrameType::Key;
    let mut refresh_altref = false;
    let mut refresh_golden = false;
    let mut refresh_entropy = true;
    let mut copy_probs: Option<u32> = None;

    if !key && !show_frame {
        refresh_altref = dec.read_bool(128) == 1;
        refresh_golden = dec.read_bool(128) == 1;
        refresh_entropy = dec.read_bool(128) == 1;
        if !refresh_entropy {
            copy_probs = Some(dec.read_literal(2));
        }
        // Entropy probability source for this frame is decided here,
        // before any probability update in the rest of the header.
        if refresh_entropy {
            state.probs = FrameProbs::new();
        } else {
            state.probs = match copy_probs.unwrap_or(0) {
                1 => state.golden_probs.clone(),
                2 => state.altref_probs.clone(),
                _ => state.last_probs.clone(),
            };
        }
    }

    // --- segmentation -------------------------------------------------
    let segment_active = dec.read_bool(128) == 1;
    if segment_active {
        let update_map = dec.read_bool(128) == 1;
        if update_map {
            for ctx in 0..3 {
                let p = state.probs.segment_id_prob[ctx];
                state.probs.segment_id_prob[ctx] = dec.read_prob_update(p);
            }
        }
        for seg in 0..4 {
            let f = &mut state.seg_features[seg];
            if dec.read_bool(128) == 1 {
                f.quant_active = true;
                f.quant_delta = dec.read_signed_literal();
            }
            if dec.read_bool(128) == 1 {
                f.filter_active = true;
                f.filter_delta = dec.read_signed_literal();
            }
            f.mode_delta = dec.read_bool(128) == 1;
        }
    }

    // --- loop filter --------------------------------------------------
    let (filter_level, sharpness) = if key {
        let fl = dec.read_literal(6) as i32;
        let sh = dec.read_literal(3) as i32;
        (fl, sh)
    } else {
        let sh = dec.read_literal(3) as i32;
        if !segment_active {
            if dec.read_bool(128) == 1 {
                for r in 0..3 {
                    if dec.read_bool(128) == 1 {
                        state.lf_delta_ref[r] += dec.read_signed_literal();
                    }
                }
                for m in 0..4 {
                    if dec.read_bool(128) == 1 {
                        state.lf_delta_mode[m] += dec.read_signed_literal();
                    }
                }
            }
        }
        (0, sh)
    };

    // --- quantiser ----------------------------------------------------
    let base_qindex = dec.read_literal(8) as i32;
    let mut qdelta = [0i32; 8];
    for slot in qdelta.iter_mut() {
        if dec.read_bool(128) == 1 {
            *slot = dec.read_signed_literal();
        }
    }
    let mut qindex = [0i32; 8];
    for i in 0..8 {
        qindex[i] = (base_qindex + qdelta[i]).clamp(0, 127);
    }

    // --- prob_skip_false update (before partition count) --------------
    {
        let p = state.probs.prob_skip_false;
        state.probs.prob_skip_false = dec.read_prob_update(p);
    }

    // --- DCT partitions (keyframe only) -------------------------------
    if key {
        state.num_partitions = dec.read_literal(3) as usize + 1;
    }

    // --- probability updates -------------------------------------------
    if key {
        for ctx in 0..4 {
            for &node in &used_nodes(&KF_Y_MODE_TREE) {
                let p = state.probs.kf_y_mode_prob[ctx][node];
                state.probs.kf_y_mode_prob[ctx][node] = dec.read_prob_update(p);
            }
        }
        for ctx in 0..3 {
            for &node in &used_nodes(&KF_UV_MODE_TREE) {
                let p = state.probs.kf_uv_mode_prob[ctx][node];
                state.probs.kf_uv_mode_prob[ctx][node] = dec.read_prob_update(p);
            }
        }
    } else {
        for ctx in 0..4 {
            for &node in &used_nodes(&Y_MODE_TREE) {
                let p = state.probs.y_mode_prob[ctx][node];
                state.probs.y_mode_prob[ctx][node] = dec.read_prob_update(p);
            }
        }
        for ctx in 0..3 {
            for &node in &used_nodes(&UV_MODE_TREE) {
                let p = state.probs.uv_mode_prob[ctx][node];
                state.probs.uv_mode_prob[ctx][node] = dec.read_prob_update(p);
            }
        }
        for &node in &used_nodes(&MB_MODE_TREE) {
            let p = state.probs.mb_mode_prob[node];
            state.probs.mb_mode_prob[node] = dec.read_prob_update(p);
        }
        for &node in &used_nodes(&REF_FRAME_TREE) {
            let p = state.probs.ref_frame_prob[node];
            state.probs.ref_frame_prob[node] = dec.read_prob_update(p);
        }
        for comp in 0..2 {
            for &node in &used_nodes(&MV_MODE_TREE) {
                let p = state.probs.mv_prob[comp][node];
                state.probs.mv_prob[comp][node] = dec.read_prob_update(p);
            }
        }
        for kind in 0..2 {
            for &node in &used_nodes(&MV_SHORT_TREE) {
                let p = state.probs.mv_short_prob[kind][node];
                state.probs.mv_short_prob[kind][node] = dec.read_prob_update(p);
            }
        }
        for ctx in 0..3 {
            for &node in &used_nodes(&MVMAG_TREE) {
                let p = state.probs.mvmag_prob[ctx][node];
                state.probs.mvmag_prob[ctx][node] = dec.read_prob_update(p);
            }
        }
        for comp in 0..2 {
            let p = state.probs.mvsign_prob[comp];
            state.probs.mvsign_prob[comp] = dec.read_prob_update(p);
        }
    }

    let _ = (width, height, prev_width, prev_height);
    Ok(FrameHeader {
        frame_type,
        show_frame,
        width,
        height,
        part1_offset,
        part_one_size,
        segment_active,
        filter_level,
        sharpness,
        qindex,
        num_partitions: state.num_partitions,
        refresh_altref,
        refresh_golden,
        copy_probs,
        refresh_entropy,
    })
}

/// Apply the entropy-probability refresh rules for a new frame before
/// its compressed header is parsed. For keyframes the probability set
/// resets to defaults; for hidden inter frames it either resets or is
/// copied from the selected reference frame's saved set.
pub fn apply_entropy_refresh(
    state: &mut HeaderState,
    frame_type: FrameType,
    _show_frame: bool,
    refresh_entropy_peek: Option<u32>,
) {
    let _ = refresh_entropy_peek;
    match frame_type {
        FrameType::Key => {
            state.probs = FrameProbs::new();
            state.lf_delta_ref = [0; 3];
            state.lf_delta_mode = [0; 4];
        }
        FrameType::Inter => {
            // Shown inter frames carry the running probability set
            // over; hidden frames choose their source inside
            // `parse_compressed_header` after reading the refresh flags.
        }
    }
}
