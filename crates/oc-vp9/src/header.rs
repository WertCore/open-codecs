//! The VP9 uncompressed header (spec section 6.2).
//!
//! Everything up to and including `header_size_in_bytes` is plain
//! fixed-length syntax read with the `f(n)` process; the parser finishes by
//! consuming the zero trailing bits that byte-align the compressed header
//! partition that follows. Probability-table state (`setup_past_independence`,
//! `save_probs`) has no bits and is left to the frame decoder proper.

use crate::bitreader::BitReader;
use crate::error::{Error, Result};

/// Dimensions derived from a frame, plus the previous frame's type: the
/// state `frame_size_with_refs` and `show_existing_frame` read from.
#[derive(Clone, Debug)]
pub struct HeaderState {
    pub ref_width: [u32; 8],
    pub ref_height: [u32; 8],
    pub last_frame_type: FrameType,
    pub last_frame_is_intra: bool,
    /// Colour-format state signalled by `color_config` (keyframes and
    /// intra-only frames); inter frames inherit it unchanged.
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub bit_depth: u8,
    pub color_space: u8,
}

impl Default for HeaderState {
    fn default() -> Self {
        HeaderState {
            ref_width: [0; 8],
            ref_height: [0; 8],
            last_frame_type: FrameType::Key,
            last_frame_is_intra: false,
            subsampling_x: true,
            subsampling_y: true,
            bit_depth: 8,
            color_space: 1,
        }
    }
}

impl HeaderState {
    /// Record a decoded frame's dimensions in every slot its
    /// `refresh_frame_flags` marked.
    pub fn apply(&mut self, hdr: &FrameHeader) {
        for slot in 0..8 {
            if hdr.refresh_frame_flags & (1 << slot) != 0 {
                self.ref_width[slot] = hdr.frame_width;
                self.ref_height[slot] = hdr.frame_height;
            }
        }
        self.last_frame_type = hdr.frame_type;
        self.last_frame_is_intra = hdr.frame_is_intra;
        self.subsampling_x = hdr.subsampling_x;
        self.subsampling_y = hdr.subsampling_y;
        self.bit_depth = hdr.bit_depth;
        self.color_space = hdr.color_space;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameType {
    Key,
    Inter,
}

/// Interpolation filter enum values (section 7.2.7), plus the
/// switchable marker. The on-the-wire 2-bit literal is mapped through
/// `literal_to_type` in `read_interpolation_filter`.
pub const INTERP_EIGHTTAP: u8 = 0;
pub const INTERP_EIGHTTAP_SMOOTH: u8 = 1;
pub const INTERP_EIGHTTAP_SHARP: u8 = 2;
pub const INTERP_BILINEAR: u8 = 3;
pub const INTERP_SWITCHABLE: u8 = 4;

/// `CS_RGB` colour space value.
pub const CS_RGB: u8 = 7;

const MAX_TILE_WIDTH_B64: u32 = 64;
const MIN_TILE_WIDTH_B64: u32 = 4;
const MAX_SEGMENTS: usize = 8;
const SEG_LVL_MAX: usize = 4;

#[derive(Clone, Debug, Default)]
pub struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub tree_probs: [u8; 7],
    pub temporal_update: bool,
    pub pred_prob: [u8; 3],
    pub update_data: bool,
    pub abs_or_delta_update: bool,
    pub feature_enabled: [[bool; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub feature_data: [[i32; SEG_LVL_MAX]; MAX_SEGMENTS],
}

#[derive(Clone, Debug)]
pub struct FrameHeader {
    pub profile: u8,
    pub show_existing_frame: bool,
    pub frame_to_show_map_idx: u8,
    pub frame_type: FrameType,
    pub show_frame: bool,
    pub error_resilient_mode: bool,
    pub intra_only: bool,
    pub frame_is_intra: bool,
    pub reset_frame_context: u8,
    pub refresh_frame_flags: u8,
    pub ref_frame_idx: [u8; 3],
    pub ref_frame_sign_bias: [bool; 3],
    pub allow_high_precision_mv: bool,
    pub interpolation_filter: u8,
    pub bit_depth: u8,
    pub color_space: u8,
    pub color_range: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub frame_width: u32,
    pub frame_height: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub mi_cols: u32,
    pub mi_rows: u32,
    pub sb64_cols: u32,
    pub sb64_rows: u32,
    pub refresh_frame_context: bool,
    pub frame_parallel_decoding_mode: bool,
    pub frame_context_idx: u8,
    /// The context index as signalled, before the intra/error-resilient
    /// forcing to 0 (used by `setup_past_independence` saves).
    pub frame_context_idx_signalled: u8,
    pub loop_filter_level: u8,
    pub loop_filter_sharpness: u8,
    pub loop_filter_delta_enabled: bool,
    pub loop_filter_delta_update: bool,
    pub loop_filter_ref_deltas: [Option<i32>; 4],
    pub loop_filter_mode_deltas: [Option<i32>; 2],
    pub base_q_idx: u8,
    pub delta_q_y_dc: i32,
    pub delta_q_uv_dc: i32,
    pub delta_q_uv_ac: i32,
    pub lossless: bool,
    pub segmentation: Segmentation,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    /// Size of the compressed header partition that follows, in bytes.
    /// Zero only for a `show_existing_frame` header.
    pub header_size_in_bytes: u16,
    /// Bits consumed including the trailing byte-alignment zeros, i.e.
    /// where the compressed header starts.
    pub header_bits: usize,
}

impl Default for FrameHeader {
    fn default() -> Self {
        FrameHeader {
            profile: 0,
            show_existing_frame: false,
            frame_to_show_map_idx: 0,
            frame_type: FrameType::Key,
            show_frame: false,
            error_resilient_mode: false,
            intra_only: false,
            frame_is_intra: false,
            reset_frame_context: 0,
            refresh_frame_flags: 0,
            ref_frame_idx: [0; 3],
            ref_frame_sign_bias: [false; 3],
            allow_high_precision_mv: false,
            interpolation_filter: INTERP_SWITCHABLE,
            bit_depth: 8,
            color_space: 1,
            color_range: false,
            subsampling_x: true,
            subsampling_y: true,
            frame_width: 0,
            frame_height: 0,
            render_width: 0,
            render_height: 0,
            mi_cols: 0,
            mi_rows: 0,
            sb64_cols: 0,
            sb64_rows: 0,
            refresh_frame_context: false,
            frame_parallel_decoding_mode: false,
            frame_context_idx: 0,
            frame_context_idx_signalled: 0,
            loop_filter_level: 0,
            loop_filter_sharpness: 0,
            loop_filter_delta_enabled: false,
            loop_filter_delta_update: false,
            loop_filter_ref_deltas: [None; 4],
            loop_filter_mode_deltas: [None; 2],
            base_q_idx: 0,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
            segmentation: Segmentation::default(),
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            header_size_in_bytes: 0,
            header_bits: 0,
        }
    }
}

/// Parse one frame's uncompressed header from the start of its frame data.
///
/// `refs` supplies reference dimensions for `frame_size_with_refs` and the
/// previous frame type for `show_existing_frame` headers; the caller folds
/// each parsed header back in with [`HeaderState::apply`].
pub fn parse_frame_header(data: &[u8], refs: &HeaderState) -> Result<FrameHeader> {
    let mut r = BitReader::new(data);
    let mut h = FrameHeader {
        frame_type: refs.last_frame_type,
        frame_is_intra: refs.last_frame_is_intra,
        subsampling_x: refs.subsampling_x,
        subsampling_y: refs.subsampling_y,
        bit_depth: refs.bit_depth,
        color_space: refs.color_space,
        ..Default::default()
    };

    let frame_marker = r.bits(2)?;
    if frame_marker != 2 {
        return Err(Error::Invalid("frame marker is not 2"));
    }
    let profile_low_bit = r.bit()?;
    let profile_high_bit = r.bit()?;
    h.profile = ((profile_high_bit << 1) | profile_low_bit) as u8;
    if h.profile == 3 && r.bit()? != 0 {
        return Err(Error::Invalid("profile 3 reserved bit is set"));
    }
    h.show_existing_frame = r.bit()? != 0;
    if h.show_existing_frame {
        h.frame_to_show_map_idx = r.bits(3)? as u8;
        h.header_bits = r.position();
        return Ok(h);
    }

    h.frame_type = if r.bit()? == 0 {
        FrameType::Key
    } else {
        FrameType::Inter
    };
    h.show_frame = r.bit()? != 0;
    h.error_resilient_mode = r.bit()? != 0;

    if h.frame_type == FrameType::Key {
        frame_sync_code(&mut r)?;
        color_config(&mut r, &mut h, profile_low_bit)?;
        frame_size(&mut r, &mut h)?;
        render_size(&mut r, &mut h)?;
        h.refresh_frame_flags = 0xff;
        h.frame_is_intra = true;
    } else {
        h.intra_only = if h.show_frame {
            false
        } else {
            r.bit()? != 0
        };
        h.frame_is_intra = h.intra_only;
        h.reset_frame_context = if h.error_resilient_mode {
            0
        } else {
            r.bits(2)? as u8
        };
        if h.intra_only {
            frame_sync_code(&mut r)?;
            if h.profile > 0 {
                color_config(&mut r, &mut h, profile_low_bit)?;
            } else {
                h.color_space = 1; // CS_BT_601
                h.subsampling_x = true;
                h.subsampling_y = true;
                h.bit_depth = 8;
            }
            h.refresh_frame_flags = r.bits(8)? as u8;
            frame_size(&mut r, &mut h)?;
            render_size(&mut r, &mut h)?;
        } else {
            h.refresh_frame_flags = r.bits(8)? as u8;
            for pair in h.ref_frame_idx.iter_mut().zip(h.ref_frame_sign_bias.iter_mut()) {
                *pair.0 = r.bits(3)? as u8;
                *pair.1 = r.bit()? != 0;
            }
            frame_size_with_refs(&mut r, &mut h, refs)?;
            h.allow_high_precision_mv = r.bit()? != 0;
            h.interpolation_filter = read_interpolation_filter(&mut r)?;
        }
    }

    if h.error_resilient_mode {
        h.frame_parallel_decoding_mode = true;
    } else {
        h.refresh_frame_context = r.bit()? != 0;
        h.frame_parallel_decoding_mode = r.bit()? != 0;
    }
    h.frame_context_idx = r.bits(2)? as u8;
    h.frame_context_idx_signalled = h.frame_context_idx;
    if h.frame_is_intra || h.error_resilient_mode {
        // setup_past_independence() consumes no bits; the context index
        // is forced to 0 for intra and error-resilient frames.
        h.frame_context_idx = 0;
    }

    loop_filter_params(&mut r, &mut h)?;
    quantization_params(&mut r, &mut h)?;
    segmentation_params(&mut r, &mut h)?;
    tile_info(&mut r, &mut h)?;

    h.header_size_in_bytes = r.bits(16)? as u16;
    r.byte_align()?;
    h.header_bits = r.position();
    Ok(h)
}

fn frame_sync_code(r: &mut BitReader<'_>) -> Result<()> {
    let b0 = r.bits(8)?;
    let b1 = r.bits(8)?;
    let b2 = r.bits(8)?;
    if (b0, b1, b2) != (0x49, 0x83, 0x42) {
        return Err(Error::Invalid("frame sync code mismatch"));
    }
    Ok(())
}

fn color_config(r: &mut BitReader<'_>, h: &mut FrameHeader, profile_low_bit: u32) -> Result<()> {
    h.bit_depth = if h.profile >= 2 {
        if r.bit()? != 0 {
            12
        } else {
            10
        }
    } else {
        8
    };
    h.color_space = r.bits(3)? as u8;
    if h.color_space == CS_RGB && profile_low_bit == 0 {
        return Err(Error::Invalid("CS_RGB with a zero profile low bit"));
    }
    if h.color_space != CS_RGB {
        h.color_range = r.bit()? != 0;
        if h.profile == 1 || h.profile == 3 {
            h.subsampling_x = r.bit()? != 0;
            h.subsampling_y = r.bit()? != 0;
            if r.bit()? != 0 {
                return Err(Error::Invalid("color config reserved bit is set"));
            }
        } else {
            h.subsampling_x = true;
            h.subsampling_y = true;
        }
    } else {
        h.color_range = true;
        if h.profile == 1 || h.profile == 3 {
            h.subsampling_x = false;
            h.subsampling_y = false;
            if r.bit()? != 0 {
                return Err(Error::Invalid("color config reserved bit is set"));
            }
        }
    }
    Ok(())
}

fn compute_image_size(h: &mut FrameHeader) {
    h.mi_cols = (h.frame_width + 7) >> 3;
    h.mi_rows = (h.frame_height + 7) >> 3;
    h.sb64_cols = (h.mi_cols + 7) >> 3;
    h.sb64_rows = (h.mi_rows + 7) >> 3;
}

fn frame_size(r: &mut BitReader<'_>, h: &mut FrameHeader) -> Result<()> {
    h.frame_width = r.bits(16)? + 1;
    h.frame_height = r.bits(16)? + 1;
    // Before memory is taken for it. The largest level has 35 million.
    if h.frame_width as u64 * h.frame_height as u64 > 1 << 28 {
        return Err(Error::Invalid("picture is too large"));
    }
    compute_image_size(h);
    Ok(())
}

fn render_size(r: &mut BitReader<'_>, h: &mut FrameHeader) -> Result<()> {
    if r.bit()? != 0 {
        h.render_width = r.bits(16)? + 1;
        h.render_height = r.bits(16)? + 1;
    } else {
        h.render_width = h.frame_width;
        h.render_height = h.frame_height;
    }
    Ok(())
}

fn frame_size_with_refs(
    r: &mut BitReader<'_>,
    h: &mut FrameHeader,
    refs: &HeaderState,
) -> Result<()> {
    let mut found = false;
    for i in 0..3 {
        if r.bit()? != 0 {
            let slot = h.ref_frame_idx[i] as usize;
            h.frame_width = refs.ref_width[slot];
            h.frame_height = refs.ref_height[slot];
            found = true;
            break;
        }
    }
    if found {
        compute_image_size(h);
    } else {
        frame_size(r, h)?;
    }
    render_size(r, h)
}

fn read_interpolation_filter(r: &mut BitReader<'_>) -> Result<u8> {
    if r.bit()? != 0 {
        Ok(INTERP_SWITCHABLE)
    } else {
        // literal_to_type = { EIGHTTAP_SMOOTH, EIGHTTAP,
        // EIGHTTAP_SHARP, BILINEAR } in enum values.
        const LITERAL_TO_TYPE: [u8; 4] = [
            INTERP_EIGHTTAP_SMOOTH,
            INTERP_EIGHTTAP,
            INTERP_EIGHTTAP_SHARP,
            INTERP_BILINEAR,
        ];
        Ok(LITERAL_TO_TYPE[r.bits(2)? as usize])
    }
}

fn loop_filter_params(r: &mut BitReader<'_>, h: &mut FrameHeader) -> Result<()> {
    h.loop_filter_level = r.bits(6)? as u8;
    h.loop_filter_sharpness = r.bits(3)? as u8;
    h.loop_filter_delta_enabled = r.bit()? != 0;
    if h.loop_filter_delta_enabled {
        h.loop_filter_delta_update = r.bit()? != 0;
        if h.loop_filter_delta_update {
            for delta in h.loop_filter_ref_deltas.iter_mut() {
                if r.bit()? != 0 {
                    *delta = Some(r.signed(6)?);
                }
            }
            for delta in h.loop_filter_mode_deltas.iter_mut() {
                if r.bit()? != 0 {
                    *delta = Some(r.signed(6)?);
                }
            }
        }
    }
    Ok(())
}

fn read_delta_q(r: &mut BitReader<'_>) -> Result<i32> {
    if r.bit()? != 0 {
        r.signed(4)
    } else {
        Ok(0)
    }
}

fn quantization_params(r: &mut BitReader<'_>, h: &mut FrameHeader) -> Result<()> {
    h.base_q_idx = r.bits(8)? as u8;
    h.delta_q_y_dc = read_delta_q(r)?;
    h.delta_q_uv_dc = read_delta_q(r)?;
    h.delta_q_uv_ac = read_delta_q(r)?;
    h.lossless = h.base_q_idx == 0
        && h.delta_q_y_dc == 0
        && h.delta_q_uv_dc == 0
        && h.delta_q_uv_ac == 0;
    Ok(())
}

fn read_prob(r: &mut BitReader<'_>) -> Result<u8> {
    if r.bit()? != 0 {
        Ok(r.bits(8)? as u8)
    } else {
        Ok(255)
    }
}

fn segmentation_params(r: &mut BitReader<'_>, h: &mut FrameHeader) -> Result<()> {
    // segmentation_feature_bits / segmentation_feature_signed
    const FEATURE_BITS: [u32; SEG_LVL_MAX] = [8, 6, 2, 0];
    const FEATURE_SIGNED: [bool; SEG_LVL_MAX] = [true, true, false, false];

    let seg = &mut h.segmentation;
    seg.enabled = r.bit()? != 0;
    if !seg.enabled {
        return Ok(());
    }
    seg.update_map = r.bit()? != 0;
    if seg.update_map {
        for prob in seg.tree_probs.iter_mut() {
            *prob = read_prob(r)?;
        }
        seg.temporal_update = r.bit()? != 0;
        for prob in seg.pred_prob.iter_mut() {
            *prob = if seg.temporal_update {
                read_prob(r)?
            } else {
                255
            };
        }
    }
    seg.update_data = r.bit()? != 0;
    if seg.update_data {
        seg.abs_or_delta_update = r.bit()? != 0;
        for i in 0..MAX_SEGMENTS {
            for j in 0..SEG_LVL_MAX {
                let enabled = r.bit()? != 0;
                seg.feature_enabled[i][j] = enabled;
                if enabled {
                    let mut value = r.bits(FEATURE_BITS[j])? as i32;
                    if FEATURE_SIGNED[j] && r.bit()? != 0 {
                        value = -value;
                    }
                    seg.feature_data[i][j] = value;
                } else {
                    seg.feature_data[i][j] = 0;
                }
            }
        }
    }
    Ok(())
}

fn tile_info(r: &mut BitReader<'_>, h: &mut FrameHeader) -> Result<()> {
    let mut min_log2 = 0u32;
    while (MAX_TILE_WIDTH_B64 << min_log2) < h.sb64_cols {
        min_log2 += 1;
    }
    let mut max_log2 = 1u32;
    while (h.sb64_cols >> max_log2) >= MIN_TILE_WIDTH_B64 {
        max_log2 += 1;
    }
    let max_log2 = max_log2 - 1;

    let mut cols = min_log2;
    while cols < max_log2 {
        if r.bit()? != 0 {
            cols += 1;
        } else {
            break;
        }
    }
    h.tile_cols_log2 = cols as u8;

    let mut rows = r.bits(1)?;
    if rows != 0 {
        rows += r.bits(1)?;
    }
    h.tile_rows_log2 = rows as u8;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kf64() -> Vec<u8> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/kf64.vp9"
        );
        std::fs::read(path).expect("read the committed oc-vp9 keyframe asset")
    }

    #[test]
    fn parses_the_libvpx_keyframe_header() {
        let data = kf64();
        let h = parse_frame_header(&data, &HeaderState::default()).unwrap();
        assert!(!h.show_existing_frame);
        assert_eq!(h.profile, 0);
        assert_eq!(h.frame_type, FrameType::Key);
        assert!(h.show_frame);
        assert!(h.frame_is_intra);
        assert_eq!((h.frame_width, h.frame_height), (64, 64));
        assert_eq!((h.render_width, h.render_height), (64, 64));
        assert_eq!((h.mi_cols, h.mi_rows), (8, 8));
        assert_eq!((h.sb64_cols, h.sb64_rows), (1, 1));
        assert_eq!(h.bit_depth, 8);
        assert!(h.subsampling_x && h.subsampling_y);
        assert_eq!((h.tile_cols_log2, h.tile_rows_log2), (0, 0));
        assert!(!h.lossless);
        assert!(!h.segmentation.enabled);
        assert!(h.header_size_in_bytes > 0);
        assert_eq!(h.header_bits % 8, 0);
        assert!(h.header_bits / 8 + h.header_size_in_bytes as usize <= data.len());
    }

    #[test]
    fn parses_segmentation_update_map_header() {
        // segmap_kf64.vp9 is kf64.vp9 with segmentation enabled,
        // update_map signalling all-default tree probs and no temporal
        // update. Only the header is exercised (tile segment-id syntax
        // follows the map update, which this asset does not carry).
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/segmap_kf64.vp9"
        );
        let data = std::fs::read(path).expect("segmap asset");
        let h = parse_frame_header(&data, &HeaderState::default()).unwrap();
        assert!(h.segmentation.enabled);
        assert!(h.segmentation.update_map);
        assert_eq!(h.segmentation.tree_probs, [255; 7]);
        assert!(!h.segmentation.temporal_update);
        assert_eq!(h.segmentation.pred_prob, [255; 3]);
        assert!(!h.segmentation.update_data);
    }

    #[test]
    fn rejects_a_bad_frame_marker() {
        let mut data = kf64();
        data[0] = 0;
        assert!(matches!(
            parse_frame_header(&data, &HeaderState::default()),
            Err(Error::Invalid("frame marker is not 2"))
        ));
    }

    #[test]
    fn rejects_a_bad_sync_code() {
        // The sync code starts right after the eight bits
        // marker/profile/show_existing/type/show/error_resilient.
        let mut data = kf64();
        data[1] ^= 0xff;
        assert!(matches!(
            parse_frame_header(&data, &HeaderState::default()),
            Err(Error::Invalid("frame sync code mismatch"))
        ));
    }
}
