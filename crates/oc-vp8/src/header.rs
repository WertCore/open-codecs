//! Frame header parsing (RFC 6386 sections 19.1, 19.2, 9.3-9.11):
//! the uncompressed chunk (frame tag, keyframe start code, dimensions)
//! and the bool-coded compressed header in the first partition.

use crate::booldec::BoolDecoder;
use crate::error::{Error, Result};
use crate::probs::EntropyState;
use crate::spec_tables::{AC_QLOOKUP, COEFF_UPDATE_PROBS, DC_QLOOKUP};
use crate::tables::MV_UPDATE_PROBS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameType {
    Key,
    Inter,
}

/// Reference frame indices (RFC 6386 section 20.5 `reference_frame`).
pub const REF_CURRENT: usize = 0;
pub const REF_LAST: usize = 1;
pub const REF_GOLDEN: usize = 2;
pub const REF_ALTREF: usize = 3;

/// Segmentation header state (section 9.3), persistent across frames,
/// reset at keyframes.
#[derive(Clone, Debug)]
pub struct SegmentHdr {
    pub enabled: bool,
    pub update_map: bool,
    pub update_data: bool,
    /// Feature mode: false = delta from baseline, true = absolute.
    pub abs: bool,
    pub quant_idx: [i32; 4],
    pub lf_level: [i32; 4],
    pub tree_probs: [u8; 3],
}

impl SegmentHdr {
    pub fn new() -> Self {
        SegmentHdr {
            enabled: false,
            update_map: false,
            update_data: false,
            abs: false,
            quant_idx: [0; 4],
            lf_level: [0; 4],
            tree_probs: [0; 3],
        }
    }
}

impl Default for SegmentHdr {
    fn default() -> Self {
        Self::new()
    }
}

/// Loop filter header state (section 9.4), persistent across frames,
/// reset at keyframes.
#[derive(Clone, Debug)]
pub struct LoopFilterHdr {
    pub use_simple: bool,
    pub level: i32,
    pub sharpness: i32,
    pub delta_enabled: bool,
    pub ref_delta: [i32; 4],
    pub mode_delta: [i32; 4],
}

impl LoopFilterHdr {
    pub fn new() -> Self {
        LoopFilterHdr {
            use_simple: false,
            level: 0,
            sharpness: 0,
            delta_enabled: false,
            ref_delta: [0; 4],
            mode_delta: [0; 4],
        }
    }
}

impl Default for LoopFilterHdr {
    fn default() -> Self {
        Self::new()
    }
}

/// Quantiser indices (section 9.6).
#[derive(Clone, Debug)]
pub struct QuantHdr {
    pub q_index: i32,
    pub y1_dc_delta: i32,
    pub y2_dc_delta: i32,
    pub y2_ac_delta: i32,
    pub uv_dc_delta: i32,
    pub uv_ac_delta: i32,
}

impl QuantHdr {
    pub fn new() -> Self {
        QuantHdr {
            q_index: 0,
            y1_dc_delta: 0,
            y2_dc_delta: 0,
            y2_ac_delta: 0,
            uv_dc_delta: 0,
            uv_ac_delta: 0,
        }
    }
}

impl Default for QuantHdr {
    fn default() -> Self {
        Self::new()
    }
}

/// Reference-frame refresh state (sections 9.7, 9.8).
#[derive(Clone, Debug)]
pub struct ReferenceHdr {
    pub refresh_gf: bool,
    pub refresh_arf: bool,
    pub copy_gf: u32,
    pub copy_arf: u32,
    /// Sign bias by reference-frame index (only golden/altref set).
    pub sign_bias: [i32; 4],
    pub refresh_entropy: bool,
    pub refresh_last: bool,
}

impl ReferenceHdr {
    pub fn new() -> Self {
        ReferenceHdr {
            refresh_gf: false,
            refresh_arf: false,
            copy_gf: 0,
            copy_arf: 0,
            sign_bias: [0; 4],
            refresh_entropy: false,
            refresh_last: false,
        }
    }
}

impl Default for ReferenceHdr {
    fn default() -> Self {
        Self::new()
    }
}

/// Persistent across-frame header/entropy state.
#[derive(Clone, Debug)]
pub struct HeaderState {
    pub entropy: EntropyState,
    /// Snapshot taken at frame start when `refresh_entropy == 0`;
    /// restored after the frame (section 19.2 / `dixie.c`).
    pub saved_entropy: Option<EntropyState>,
    pub segment: SegmentHdr,
    pub loopfilter: LoopFilterHdr,
    pub quant: QuantHdr,
    pub reference: ReferenceHdr,
}

impl HeaderState {
    pub fn new() -> Self {
        HeaderState {
            entropy: EntropyState::defaults(),
            saved_entropy: None,
            segment: SegmentHdr::new(),
            loopfilter: LoopFilterHdr::new(),
            quant: QuantHdr::new(),
            reference: ReferenceHdr::new(),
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
    pub version: u32,
    pub show_frame: bool,
    pub width: usize,
    pub height: usize,
    /// Byte offset where the first partition (bool stream) begins.
    pub part1_offset: usize,
    /// Size in bytes of the first partition (control partition).
    pub part_one_size: usize,
    /// Token partition byte ranges within `packet[part1_offset + part_one_size..]`
    /// are given by `partition_sizes` (24-bit sizes for all but the last).
    pub partition_sizes: Vec<usize>,
}

/// Largest coded frame accepted, in luma samples: about twice the 35.7
/// million of level 6.3. The 14-bit header dimensions allow 16383x16383,
/// which a tiny packet could otherwise turn into gigabytes of buffers.
pub const MAX_FRAME_AREA: u64 = 1 << 26;

/// Parse the uncompressed chunk (RFC 6386 section 19.1). Returns
/// (frame type, version, show_frame, width, height, part1 offset,
/// part0 size). For interframes width/height are 0 (inherited).
pub fn parse_uncompressed(data: &[u8]) -> Result<(FrameType, u32, bool, usize, usize, usize, usize)> {
    if data.len() < 3 {
        return Err(Error::UnexpectedEof);
    }
    let raw = data[0] as u32 | ((data[1] as u32) << 8) | ((data[2] as u32) << 16);
    let key = raw & 0x1 == 0;
    let version = (raw >> 1) & 0x7;
    if version > 3 {
        return Err(Error::Unsupported("reserved VP8 bitstream version"));
    }
    let experimental = (raw >> 3) & 0x1;
    if experimental != 0 {
        return Err(Error::Unsupported("experimental VP8 bitstreams"));
    }
    let show_frame = (raw >> 4) & 0x1 == 1;
    let part0_size = ((raw >> 5) & 0x7FFFF) as usize;
    let frame_type = if key { FrameType::Key } else { FrameType::Inter };

    if key {
        if data.len() < 10 {
            return Err(Error::UnexpectedEof);
        }
        if data[3] != 0x9d || data[4] != 0x01 || data[5] != 0x2a {
            return Err(Error::Invalid("keyframe magic"));
        }
        let hw = data[6] as u32 | ((data[7] as u32) << 8);
        let width = (hw & 0x3FFF) as usize;
        let raw2 = data[8] as u32 | ((data[9] as u32) << 8);
        let height = (raw2 & 0x3FFF) as usize;
        if width == 0 || height == 0 {
            return Err(Error::Invalid("zero frame dimension"));
        }
        if width as u64 * height as u64 > MAX_FRAME_AREA {
            return Err(Error::Unsupported("frames larger than 67 million samples"));
        }
        Ok((frame_type, version, show_frame, width, height, 10, part0_size))
    } else {
        Ok((frame_type, version, show_frame, 0, 0, 3, part0_size))
    }
}

/// Dequantisation factors for one macroblock (RFC 6386 section 14.1 /
/// `dequant_init`): [Y1, Y2, UV][DC, AC] resolved through the segment
/// override and the frame quantiser deltas.
#[derive(Clone, Copy, Debug)]
pub struct DequantFactors {
    pub y1_dc: i32,
    pub y1_ac: i32,
    pub y2_dc: i32,
    pub y2_ac: i32,
    pub uv_dc: i32,
    pub uv_ac: i32,
}

fn clamp_q(q: i32) -> usize {
    q.clamp(0, 127) as usize
}

fn dc_q(q: i32) -> i32 {
    DC_QLOOKUP[clamp_q(q)]
}

fn ac_q(q: i32) -> i32 {
    AC_QLOOKUP[clamp_q(q)]
}

impl QuantHdr {
    pub fn factors(&self, segment: &SegmentHdr, seg_id: usize) -> DequantFactors {
        let mut q = self.q_index;
        if segment.enabled {
            q = if segment.abs {
                segment.quant_idx[seg_id]
            } else {
                q + segment.quant_idx[seg_id]
            };
            // The adjusted index is an index like that of the frame, which the
            // deltas start from (sections 9.6 and 14.1).
            q = clamp_q(q) as i32;
        }
        DequantFactors {
            y1_dc: dc_q(q + self.y1_dc_delta),
            y1_ac: ac_q(q),
            y2_dc: dc_q(q + self.y2_dc_delta) * 2,
            y2_ac: (ac_q(q + self.y2_ac_delta) * 155 / 100).max(8),
            uv_dc: dc_q(q + self.uv_dc_delta).min(132),
            uv_ac: ac_q(q + self.uv_ac_delta),
        }
    }
}

/// Compute token partition sizes from the 24-bit little-endian sizes
/// stored after the first partition (RFC 6386 section 9.5). `rest` is
/// the frame bytes after the first partition; sizes for all but the
/// last partition are read from its first 3*(n-1) bytes.
fn parse_partition_sizes(
    rest: &[u8],
    num_partitions: usize,
) -> Result<Vec<usize>> {
    if num_partitions == 1 {
        return Ok(vec![rest.len()]);
    }
    let header_bytes = 3 * (num_partitions - 1);
    if rest.len() < header_bytes {
        return Err(Error::UnexpectedEof);
    }
    let mut sizes = Vec::with_capacity(num_partitions);
    let mut remaining = rest.len() - header_bytes;
    for i in 0..num_partitions - 1 {
        let size = rest[3 * i] as usize
            | ((rest[3 * i + 1] as usize) << 8)
            | ((rest[3 * i + 2] as usize) << 16);
        if size > remaining {
            return Err(Error::Invalid("partition size exceeds frame"));
        }
        sizes.push(size);
        remaining -= size;
    }
    sizes.push(remaining);
    Ok(sizes)
}

/// Parse the compressed header (RFC 6386 section 19.2) from the first
/// partition's bool stream. `dec` is positioned at the start of the
/// first partition and remains usable for macroblock-mode decoding
/// afterwards (header and mode data share the bool stream).
/// `rest_after_part0` is the frame data following the first partition
/// (for the 24-bit partition sizes).
///
/// Persistent state in `state` is updated in place: segment/loopfilter
/// headers (reset at keyframes), quantiser, reference header, and the
/// entropy probability sets (reset to defaults at keyframes, saved
/// for restore when `refresh_entropy` is clear).
pub fn parse_compressed_header(
    dec: &mut BoolDecoder,
    frame_type: FrameType,
    version: u32,
    show_frame: bool,
    width: usize,
    height: usize,
    part_one_size: usize,
    part1_offset: usize,
    rest_after_part0: &[u8],
    state: &mut HeaderState,
) -> Result<FrameHeader> {
    let key = frame_type == FrameType::Key;

    if key {
        // Section 9.2.
        if dec.read_bit() != 0 {
            return Err(Error::Unsupported("reserved colour space 1"));
        }
        // The second bit says that no sample needs clamping. Clamping them
        // then changes nothing.
        dec.read_bit();
        state.segment = SegmentHdr::new();
        state.loopfilter = LoopFilterHdr::new();
    }

    // --- segmentation (section 9.3) -----------------------------------
    {
        let seg = &mut state.segment;
        seg.enabled = dec.read_bit() == 1;
        if seg.enabled {
            seg.update_map = dec.read_bit() == 1;
            seg.update_data = dec.read_bit() == 1;
            if seg.update_data {
                seg.abs = dec.read_bit() == 1;
                for i in 0..4 {
                    seg.quant_idx[i] = dec.read_maybe_int(7);
                }
                for i in 0..4 {
                    seg.lf_level[i] = dec.read_maybe_int(6);
                }
            }
            if seg.update_map {
                for i in 0..3 {
                    seg.tree_probs[i] = if dec.read_bit() == 1 {
                        dec.read_literal(8) as u8
                    } else {
                        255
                    };
                }
            }
        } else {
            seg.update_map = false;
            seg.update_data = false;
        }
    }

    // --- loop filter (section 9.4) ------------------------------------
    {
        let lf = &mut state.loopfilter;
        lf.use_simple = dec.read_bit() == 1;
        lf.level = dec.read_literal(6) as i32;
        lf.sharpness = dec.read_literal(3) as i32;
        lf.delta_enabled = dec.read_bit() == 1;
        if lf.delta_enabled && dec.read_bit() == 1 {
            // One that is not updated stays as it is (section 9.4).
            for delta in lf.ref_delta.iter_mut().chain(&mut lf.mode_delta) {
                if dec.read_bit() == 1 {
                    *delta = dec.read_int(6);
                }
            }
        }
    }

    // --- token partitions (section 9.5) --------------------------------
    let num_partitions = 1usize << dec.read_literal(2);
    let partition_sizes = parse_partition_sizes(rest_after_part0, num_partitions)?;

    // --- quantiser indices (section 9.6) -------------------------------
    {
        let q = &mut state.quant;
        q.q_index = dec.read_literal(7) as i32;
        q.y1_dc_delta = dec.read_maybe_int(4);
        q.y2_dc_delta = dec.read_maybe_int(4);
        q.y2_ac_delta = dec.read_maybe_int(4);
        q.uv_dc_delta = dec.read_maybe_int(4);
        q.uv_ac_delta = dec.read_maybe_int(4);
    }

    // --- reference refresh (sections 9.7, 9.8) -------------------------
    {
        let r = &mut state.reference;
        if key {
            r.refresh_gf = true;
            r.refresh_arf = true;
            r.copy_gf = 0;
            r.copy_arf = 0;
            r.sign_bias = [0; 4];
            r.refresh_entropy = dec.read_bit() == 1;
            r.refresh_last = true;
        } else {
            r.refresh_gf = dec.read_bit() == 1;
            r.refresh_arf = dec.read_bit() == 1;
            r.copy_gf = if !r.refresh_gf { dec.read_literal(2) } else { 0 };
            r.copy_arf = if !r.refresh_arf { dec.read_literal(2) } else { 0 };
            r.sign_bias[REF_GOLDEN] = dec.read_bit() as i32;
            r.sign_bias[REF_ALTREF] = dec.read_bit() as i32;
            r.refresh_entropy = dec.read_bit() == 1;
            r.refresh_last = dec.read_bit() == 1;
        }
    }

    // --- entropy defaults at keyframes, before token-prob updates -----
    if key {
        let saved = state.entropy.clone();
        state.entropy = EntropyState::defaults();
        let _ = saved;
    }
    if !state.reference.refresh_entropy {
        state.saved_entropy = Some(state.entropy.clone());
    } else {
        state.saved_entropy = None;
    }

    // --- entropy header: token prob updates (section 13.4) -------------
    {
        let ent = &mut state.entropy;
        for i in 0..4 {
            for j in 0..8 {
                for k in 0..3 {
                    for l in 0..11 {
                        if dec.read_bool(COEFF_UPDATE_PROBS[i][j][k][l]) == 1 {
                            ent.coeff_probs[i][j][k][l] = dec.read_literal(8) as u8;
                        }
                    }
                }
            }
        }
        ent.coeff_skip_enabled = dec.read_bit() == 1;
        if ent.coeff_skip_enabled {
            ent.coeff_skip_prob = dec.read_literal(8) as u8;
        }
        if !key {
            ent.prob_inter = dec.read_literal(8) as u8;
            ent.prob_last = dec.read_literal(8) as u8;
            ent.prob_gf = dec.read_literal(8) as u8;
            if dec.read_bit() == 1 {
                for i in 0..4 {
                    ent.y_mode_probs[i] = dec.read_literal(8) as u8;
                }
            }
            if dec.read_bit() == 1 {
                for i in 0..3 {
                    ent.uv_mode_probs[i] = dec.read_literal(8) as u8;
                }
            }
            for comp in 0..2 {
                for j in 0..19 {
                    if dec.read_bool(MV_UPDATE_PROBS[comp][j]) == 1 {
                        let x = dec.read_literal(7);
                        ent.mv_probs[comp][j] = if x != 0 {
                            (x << 1) as u8
                        } else {
                            1
                        };
                    }
                }
            }
        }
    }

    let _ = version;
    Ok(FrameHeader {
        frame_type,
        version,
        show_frame,
        width,
        height,
        part1_offset,
        part_one_size,
        partition_sizes,
    })
}

/// Restore the saved entropy set after a frame whose header had
/// `refresh_entropy == 0` (updates applied only to that frame).
pub fn restore_entropy_if_needed(state: &mut HeaderState) {
    if let Some(saved) = state.saved_entropy.take() {
        state.entropy = saved;
    }
}
