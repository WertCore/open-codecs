//! `uncompressed_header()` and its sub-processes (AV1 section 5.9.2).
//!
//! This milestone implements the intra/keyframe path in full. Inter frames are
//! parsed up to the point where reconstruction would need reference pictures
//! and then rejected by name, so a caller never gets a silently wrong picture.

use crate::bitreader::BitReader;
use crate::constants::*;
use crate::error::{Error, Result};
use crate::sequence::SequenceHeader;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameType {
    Key,
    Inter,
    IntraOnly,
    Switch,
}

impl FrameType {
    pub fn from_code(code: u8) -> FrameType {
        match code {
            0 => FrameType::Key,
            1 => FrameType::Inter,
            2 => FrameType::IntraOnly,
            3 => FrameType::Switch,
            _ => FrameType::Key,
        }
    }

    pub fn is_intra(self) -> bool {
        matches!(self, FrameType::Key | FrameType::IntraOnly)
    }
}

#[derive(Clone, Debug, Default)]
pub struct FilmGrainParams {
    pub apply_grain: bool,
    pub grain_seed: u16,
    pub num_y_points: u8,
    pub point_y_value: [u8; 16],
    pub point_y_scaling: [u8; 16],
    pub chroma_scaling_from_luma: bool,
    pub num_cb_points: u8,
    pub point_cb_value: [u8; 16],
    pub point_cb_scaling: [u8; 16],
    pub num_cr_points: u8,
    pub point_cr_value: [u8; 16],
    pub point_cr_scaling: [u8; 16],
    pub grain_scaling_minus_8: u8,
    pub ar_coeff_lag: u8,
    pub ar_coeffs_y_plus_128: [i16; 24],
    pub ar_coeffs_cb_plus_128: [i16; 25],
    pub ar_coeffs_cr_plus_128: [i16; 25],
    pub ar_coeff_shift_minus_6: u8,
    pub grain_scale_shift: u8,
    pub cb_mult: u8,
    pub cb_luma_mult: u8,
    pub cb_offset: u16,
    pub cr_mult: u8,
    pub cr_luma_mult: u8,
    pub cr_offset: u16,
    pub overlap_flag: bool,
    pub clip_to_restricted_range: bool,
}

#[derive(Clone, Debug)]
pub struct FrameHeader {
    pub show_existing_frame: bool,
    pub frame_type: FrameType,
    pub show_frame: bool,
    pub showable_frame: bool,
    pub error_resilient_mode: bool,
    pub disable_cdf_update: bool,
    pub disable_frame_end_update_cdf: bool,
    pub allow_screen_content_tools: bool,
    pub force_integer_mv: bool,
    pub allow_intrabc: bool,
    pub current_frame_id: u32,
    pub frame_size_override_flag: bool,
    pub order_hint: u32,
    pub primary_ref_frame: u8,
    pub refresh_frame_flags: u8,

    pub use_superres: bool,
    pub superres_denom: u32,
    pub upscaled_width: u32,
    pub frame_width: u32,
    pub frame_height: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub mi_cols: usize,
    pub mi_rows: usize,

    pub tile_cols: usize,
    pub tile_rows: usize,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    pub tile_size_bytes: usize,
    pub context_update_tile_id: u32,
    pub mi_col_starts: Vec<usize>,
    pub mi_row_starts: Vec<usize>,

    pub base_q_idx: u8,
    pub delta_q_y_dc: i32,
    pub delta_q_u_dc: i32,
    pub delta_q_u_ac: i32,
    pub delta_q_v_dc: i32,
    pub delta_q_v_ac: i32,
    pub using_qmatrix: bool,
    pub qm_y: u8,
    pub qm_u: u8,
    pub qm_v: u8,

    pub segmentation_enabled: bool,
    pub seg_feature_enabled: [[bool; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub seg_feature_data: [[i32; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub seg_id_pre_skip: bool,
    pub last_active_seg_id: u8,

    pub delta_q_present: bool,
    pub delta_q_res: u8,
    pub delta_lf_present: bool,
    pub delta_lf_res: u8,
    pub delta_lf_multi: bool,

    pub coded_lossless: bool,
    pub all_lossless: bool,

    pub loop_filter_level: [u8; 4],
    pub loop_filter_sharpness: u8,
    pub loop_filter_delta_enabled: bool,
    pub loop_filter_ref_deltas: [i32; TOTAL_REFS_PER_FRAME],
    pub loop_filter_mode_deltas: [i32; 2],

    pub cdef_bits: u8,
    pub cdef_damping: u8,
    pub cdef_y_pri_strength: Vec<u8>,
    pub cdef_y_sec_strength: Vec<u8>,
    pub cdef_uv_pri_strength: Vec<u8>,
    pub cdef_uv_sec_strength: Vec<u8>,

    pub frame_restoration_type: [u8; 3],
    pub uses_lr: bool,
    pub uses_chroma_lr: bool,
    pub lr_unit_shift: u8,
    pub lr_uv_shift: u8,
    pub loop_restoration_size: [usize; 3],

    pub tx_mode: TxMode,
    pub reference_select: bool,
    pub skip_mode_present: bool,
    pub allow_warped_motion: bool,
    pub reduced_tx_set: bool,

    pub gm_type: [u8; TOTAL_REFS_PER_FRAME],
    pub gm_params: [[i32; 6]; TOTAL_REFS_PER_FRAME],
    pub film_grain: Option<FilmGrainParams>,

    /// Number of header bits consumed; the caller byte-aligns and then reads
    /// the tile group.
    pub header_bits: usize,
}

const GM_IDENTITY: u8 = 0;
#[allow(dead_code)]
const GM_TRANSLATION: u8 = 1;
#[allow(dead_code)]
const GM_ROTZOOM: u8 = 2;
#[allow(dead_code)]
const GM_AFFINE: u8 = 3;

/// Parse the uncompressed header for an intra frame. `temporal_id` and
/// `spatial_id` come from the OBU extension header.
pub fn parse_uncompressed_header(
    seq: &SequenceHeader,
    data: &[u8],
    temporal_id: u8,
    spatial_id: u8,
) -> Result<FrameHeader> {
    let mut br = BitReader::new(data);

    let reduced = seq.reduced_still_picture_header;
    let id_len = if seq.frame_id_numbers_present {
        seq.additional_frame_id_length_minus_1 as u32
            + seq.delta_frame_id_length_minus_2 as u32
            + 3
    } else {
        0
    };

    let mut show_existing_frame = false;
    let show_frame;
    let mut showable_frame = false;
    let error_resilient_mode;
    let frame_type;
    let mut current_frame_id = 0u32;

    if reduced {
        show_frame = true;
        frame_type = FrameType::Key;
        error_resilient_mode = true;
    } else {
        show_existing_frame = br.flag()?;
        if show_existing_frame {
            return Err(Error::Unsupported("show_existing_frame"));
        }
        frame_type = FrameType::from_code(br.u(2)? as u8);
        show_frame = br.flag()?;
        if show_frame {
            showable_frame = frame_type != FrameType::Key;
        } else {
            showable_frame = br.flag()?;
        }
        error_resilient_mode = if frame_type == FrameType::Switch
            || (frame_type == FrameType::Key && show_frame)
        {
            true
        } else {
            br.flag()?
        };
    }

    if !frame_type.is_intra() {
        return Err(Error::Unsupported("inter frame reconstruction"));
    }

    let all_frames = ((1u32 << NUM_REF_FRAMES) - 1) as u8;
    let refresh_frame_flags = if frame_type == FrameType::Switch
        || (frame_type == FrameType::Key && show_frame)
    {
        all_frames
    } else {
        br.u(8)? as u8
    };

    if !frame_type.is_intra() || refresh_frame_flags != all_frames {
        if error_resilient_mode && seq.enable_order_hint {
            for _ in 0..NUM_REF_FRAMES {
                let _ = br.u(seq.order_hint_bits as u32)?;
            }
        }
    }

    let disable_cdf_update = br.flag()?;

    let allow_screen_content_tools = if seq.seq_force_screen_content_tools
        == SELECT_SCREEN_CONTENT_TOOLS
    {
        br.flag()?
    } else {
        seq.seq_force_screen_content_tools != 0
    };
    let mut force_integer_mv = if allow_screen_content_tools {
        if seq.seq_force_integer_mv == SELECT_INTEGER_MV {
            br.flag()?
        } else {
            seq.seq_force_integer_mv != 0
        }
    } else {
        false
    };
    if frame_type.is_intra() {
        force_integer_mv = true;
    }

    if seq.frame_id_numbers_present {
        current_frame_id = br.u(id_len)?;
    }

    let frame_size_override_flag = if frame_type == FrameType::Switch {
        true
    } else if reduced {
        false
    } else {
        br.flag()?
    };

    let order_hint = br.u(seq.order_hint_bits as u32)?;

    let primary_ref_frame = if frame_type.is_intra() || error_resilient_mode {
        PRIMARY_REF_NONE
    } else {
        br.u(3)? as u8
    };

    if seq.decoder_model_info_present {
        let buffer_removal_time_present_flag = br.flag()?;
        if buffer_removal_time_present_flag {
            let dm = seq.decoder_model.unwrap();
            for op in &seq.operating_points {
                if !op.decoder_model_present {
                    continue;
                }
                let in_temporal = ((op.idc >> temporal_id) & 1) != 0;
                let in_spatial = ((op.idc >> (spatial_id + 8)) & 1) != 0;
                if op.idc == 0 || (in_temporal && in_spatial) {
                    let _ = br.u(dm.buffer_removal_time_length_minus_1 as u32 + 1)?;
                }
            }
        }
    }

    let allow_intrabc;

    let mut use_superres = false;
    let mut superres_denom = SUPERRES_NUM;
    let mut upscaled_width = 0u32;
    let mut frame_width = 0u32;
    let mut frame_height = 0u32;
    let render_width;
    let render_height;

    // FrameIsIntra is guaranteed at this point.
    frame_size(
        &mut br,
        seq,
        frame_size_override_flag,
        &mut use_superres,
        &mut superres_denom,
        &mut upscaled_width,
        &mut frame_width,
        &mut frame_height,
    )?;
    let (rw, rh) = render_size(&mut br, upscaled_width, frame_height)?;
    render_width = rw;
    render_height = rh;
    if allow_screen_content_tools && upscaled_width == frame_width {
        allow_intrabc = br.flag()?;
    } else {
        allow_intrabc = false;
    }

    let disable_frame_end_update_cdf = if reduced || disable_cdf_update {
        true
    } else {
        br.flag()?
    };

    let mi_cols = 2 * ((frame_width as usize + 7) >> 3);
    let mi_rows = 2 * ((frame_height as usize + 7) >> 3);

    let tile = parse_tile_info(&mut br, seq, mi_cols, mi_rows)?;

    let quant = parse_quantization(&mut br, seq)?;

    let seg = parse_segmentation(&mut br, primary_ref_frame)?;

    let (delta_q_present, delta_q_res) = if quant.base_q_idx > 0 {
        let present = br.flag()?;
        let res = if present { br.u(2)? as u8 } else { 0 };
        (present, res)
    } else {
        (false, 0)
    };

    let (delta_lf_present, delta_lf_res, delta_lf_multi) = if delta_q_present {
        let present = if !allow_intrabc { br.flag()? } else { false };
        if present {
            (true, br.u(2)? as u8, br.flag()?)
        } else {
            (false, 0, false)
        }
    } else {
        (false, 0, false)
    };

    let coded_lossless = compute_coded_lossless(&quant, &seg);
    let all_lossless = coded_lossless && frame_width == upscaled_width;

    let lf = parse_loop_filter(
        &mut br,
        seq,
        coded_lossless,
        allow_intrabc,
    )?;

    let cdef = parse_cdef(&mut br, seq, coded_lossless, allow_intrabc)?;

    let lr = parse_lr(&mut br, seq, all_lossless, allow_intrabc)?;

    let tx_mode = if coded_lossless {
        TxMode::Only4x4
    } else if br.flag()? {
        TxMode::Select
    } else {
        TxMode::Largest
    };

    // frame_reference_mode(): intra -> reference_select = 0, no bits.
    let reference_select = false;
    // skip_mode_params(): intra -> skip_mode_present = 0, no bits.
    let skip_mode_present = false;
    // allow_warped_motion: intra -> 0, no bits.
    let allow_warped_motion = false;

    let reduced_tx_set = br.flag()?;

    // global_motion_params(): intra -> identity defaults, no bits.
    let mut gm_type = [GM_IDENTITY; TOTAL_REFS_PER_FRAME];
    let mut gm_params = [[0i32; 6]; TOTAL_REFS_PER_FRAME];
    for (r, params) in gm_params.iter_mut().enumerate() {
        for (i, v) in params.iter_mut().enumerate() {
            *v = if i % 3 == 2 {
                1 << WARPEDMODEL_PREC_BITS
            } else {
                0
            };
        }
        gm_type[r] = GM_IDENTITY;
    }

    let film_grain = parse_film_grain(&mut br, seq, frame_type, show_frame, showable_frame)?;

    let header_bits = br.position();

    // Silence unused-mut warnings for fields reserved for the inter path.
    let _ = force_integer_mv;
    let _ = current_frame_id;
    let _ = order_hint;
    let _ = reference_select;
    let _ = skip_mode_present;
    let _ = allow_warped_motion;

    Ok(FrameHeader {
        show_existing_frame,
        frame_type,
        show_frame,
        showable_frame,
        error_resilient_mode,
        disable_cdf_update,
        disable_frame_end_update_cdf,
        allow_screen_content_tools,
        force_integer_mv,
        allow_intrabc,
        current_frame_id,
        frame_size_override_flag,
        order_hint,
        primary_ref_frame,
        refresh_frame_flags,
        use_superres,
        superres_denom,
        upscaled_width,
        frame_width,
        frame_height,
        render_width,
        render_height,
        mi_cols,
        mi_rows,
        tile_cols: tile.cols,
        tile_rows: tile.rows,
        tile_cols_log2: tile.cols_log2,
        tile_rows_log2: tile.rows_log2,
        tile_size_bytes: tile.size_bytes,
        context_update_tile_id: tile.context_update_tile_id,
        mi_col_starts: tile.mi_col_starts,
        mi_row_starts: tile.mi_row_starts,
        base_q_idx: quant.base_q_idx,
        delta_q_y_dc: quant.delta_q_y_dc,
        delta_q_u_dc: quant.delta_q_u_dc,
        delta_q_u_ac: quant.delta_q_u_ac,
        delta_q_v_dc: quant.delta_q_v_dc,
        delta_q_v_ac: quant.delta_q_v_ac,
        using_qmatrix: quant.using_qmatrix,
        qm_y: quant.qm_y,
        qm_u: quant.qm_u,
        qm_v: quant.qm_v,
        segmentation_enabled: seg.enabled,
        seg_feature_enabled: seg.feature_enabled,
        seg_feature_data: seg.feature_data,
        seg_id_pre_skip: seg.seg_id_pre_skip,
        last_active_seg_id: seg.last_active_seg_id,
        delta_q_present,
        delta_q_res,
        delta_lf_present,
        delta_lf_res,
        delta_lf_multi,
        coded_lossless,
        all_lossless,
        loop_filter_level: lf.level,
        loop_filter_sharpness: lf.sharpness,
        loop_filter_delta_enabled: lf.delta_enabled,
        loop_filter_ref_deltas: lf.ref_deltas,
        loop_filter_mode_deltas: lf.mode_deltas,
        cdef_bits: cdef.bits,
        cdef_damping: cdef.damping,
        cdef_y_pri_strength: cdef.y_pri,
        cdef_y_sec_strength: cdef.y_sec,
        cdef_uv_pri_strength: cdef.uv_pri,
        cdef_uv_sec_strength: cdef.uv_sec,
        frame_restoration_type: lr.types,
        uses_lr: lr.uses_lr,
        uses_chroma_lr: lr.uses_chroma_lr,
        lr_unit_shift: lr.unit_shift,
        lr_uv_shift: lr.uv_shift,
        loop_restoration_size: lr.sizes,
        tx_mode,
        reference_select,
        skip_mode_present,
        allow_warped_motion,
        reduced_tx_set,
        gm_type,
        gm_params,
        film_grain,
        header_bits,
    })
}

#[allow(clippy::too_many_arguments)]
fn frame_size(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    override_flag: bool,
    use_superres: &mut bool,
    superres_denom: &mut u32,
    upscaled_width: &mut u32,
    frame_width: &mut u32,
    frame_height: &mut u32,
) -> Result<()> {
    let (fw, fh) = if override_flag {
        let w = br.u(seq.frame_width_bits_minus_1 as u32 + 1)? + 1;
        let h = br.u(seq.frame_height_bits_minus_1 as u32 + 1)? + 1;
        (w, h)
    } else {
        (seq.max_frame_width, seq.max_frame_height)
    };
    *upscaled_width = fw;
    *frame_height = fh;

    if seq.enable_superres {
        *use_superres = br.flag()?;
    } else {
        *use_superres = false;
    }
    if *use_superres {
        let coded_denom = br.u(SUPERRES_DENOM_BITS)?;
        *superres_denom = coded_denom + SUPERRES_DENOM_MIN;
    } else {
        *superres_denom = SUPERRES_NUM;
    }
    *frame_width = (fw * SUPERRES_NUM + (*superres_denom / 2)) / *superres_denom;
    Ok(())
}

fn render_size(
    br: &mut BitReader<'_>,
    upscaled_width: u32,
    frame_height: u32,
) -> Result<(u32, u32)> {
    if br.flag()? {
        let w = br.u(16)? + 1;
        let h = br.u(16)? + 1;
        Ok((w, h))
    } else {
        Ok((upscaled_width, frame_height))
    }
}

struct TileInfo {
    cols: usize,
    rows: usize,
    cols_log2: u8,
    rows_log2: u8,
    size_bytes: usize,
    context_update_tile_id: u32,
    mi_col_starts: Vec<usize>,
    mi_row_starts: Vec<usize>,
}

fn parse_tile_info(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    mi_cols: usize,
    mi_rows: usize,
) -> Result<TileInfo> {
    let sb_shift = seq.sb_shift();
    let sb_size = sb_shift + 2;
    let sb_cols = if seq.use_128x128_superblock {
        (mi_cols + 31) >> 5
    } else {
        (mi_cols + 15) >> 4
    };
    let sb_rows = if seq.use_128x128_superblock {
        (mi_rows + 31) >> 5
    } else {
        (mi_rows + 15) >> 4
    };

    let max_tile_width_sb = MAX_TILE_WIDTH >> sb_size;
    let mut max_tile_area_sb = MAX_TILE_AREA >> (2 * sb_size);
    let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_tile_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS));
    let max_log2_tile_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS));
    let min_log2_tiles = min_log2_tile_cols.max(tile_log2(max_tile_area_sb, sb_rows * sb_cols));

    let uniform = br.flag()?;
    let mut mi_col_starts;
    let mut mi_row_starts;
    let cols_log2;
    let rows_log2;

    if uniform {
        let mut tile_cols_log2 = min_log2_tile_cols;
        while tile_cols_log2 < max_log2_tile_cols {
            if br.flag()? {
                tile_cols_log2 += 1;
            } else {
                break;
            }
        }
        let tile_width_sb = (sb_cols + (1 << tile_cols_log2) - 1) >> tile_cols_log2;
        mi_col_starts = Vec::new();
        let mut start = 0usize;
        while start < sb_cols {
            mi_col_starts.push(start << sb_shift);
            start += tile_width_sb;
        }
        mi_col_starts.push(mi_cols);
        let tile_cols = mi_col_starts.len() - 1;

        let min_log2_tile_rows = min_log2_tiles.saturating_sub(tile_cols_log2);
        let mut tile_rows_log2 = min_log2_tile_rows;
        while tile_rows_log2 < max_log2_tile_rows {
            if br.flag()? {
                tile_rows_log2 += 1;
            } else {
                break;
            }
        }
        let tile_height_sb = (sb_rows + (1 << tile_rows_log2) - 1) >> tile_rows_log2;
        mi_row_starts = Vec::new();
        let mut start = 0usize;
        while start < sb_rows {
            mi_row_starts.push(start << sb_shift);
            start += tile_height_sb;
        }
        mi_row_starts.push(mi_rows);
        let tile_rows = mi_row_starts.len() - 1;

        cols_log2 = tile_cols_log2 as u8;
        rows_log2 = tile_rows_log2 as u8;
        debug_assert_eq!(tile_cols, 1 << cols_log2);
        debug_assert_eq!(tile_rows, 1 << rows_log2);
    } else {
        let mut widest_tile_sb = 0usize;
        mi_col_starts = Vec::new();
        let mut start = 0usize;
        while start < sb_cols {
            mi_col_starts.push(start << sb_shift);
            let max_width = (sb_cols - start).min(max_tile_width_sb);
            let width = br.ns(max_width as u32)? as usize + 1;
            widest_tile_sb = widest_tile_sb.max(width);
            start += width;
        }
        mi_col_starts.push(mi_cols);
        let tile_cols = mi_col_starts.len() - 1;
        let tile_cols_log2 = tile_log2(1, tile_cols);

        if min_log2_tiles > 0 {
            max_tile_area_sb = (sb_rows * sb_cols) >> (min_log2_tiles + 1);
        } else {
            max_tile_area_sb = sb_rows * sb_cols;
        }
        let max_tile_height_sb = (max_tile_area_sb / widest_tile_sb).max(1);
        mi_row_starts = Vec::new();
        let mut start = 0usize;
        while start < sb_rows {
            mi_row_starts.push(start << sb_shift);
            let max_height = (sb_rows - start).min(max_tile_height_sb);
            let height = br.ns(max_height as u32)? as usize + 1;
            start += height;
        }
        mi_row_starts.push(mi_rows);
        let tile_rows = mi_row_starts.len() - 1;
        let tile_rows_log2 = tile_log2(1, tile_rows);

        cols_log2 = tile_cols_log2 as u8;
        rows_log2 = tile_rows_log2 as u8;
        debug_assert_eq!(tile_cols, 1 << cols_log2);
        debug_assert_eq!(tile_rows, 1 << rows_log2);
    }

    let cols = mi_col_starts.len() - 1;
    let rows = mi_row_starts.len() - 1;
    let (context_update_tile_id, size_bytes) = if cols_log2 > 0 || rows_log2 > 0 {
        let id = br.u(cols_log2 as u32 + rows_log2 as u32)?;
        let bytes = br.u(2)? as usize + 1;
        (id, bytes)
    } else {
        (0, 0)
    };

    Ok(TileInfo {
        cols,
        rows,
        cols_log2,
        rows_log2,
        size_bytes,
        context_update_tile_id,
        mi_col_starts,
        mi_row_starts,
    })
}

struct Quant {
    base_q_idx: u8,
    delta_q_y_dc: i32,
    delta_q_u_dc: i32,
    delta_q_u_ac: i32,
    delta_q_v_dc: i32,
    delta_q_v_ac: i32,
    using_qmatrix: bool,
    qm_y: u8,
    qm_u: u8,
    qm_v: u8,
}

fn read_delta_q(br: &mut BitReader<'_>) -> Result<i32> {
    if br.flag()? {
        br.su(7)
    } else {
        Ok(0)
    }
}

fn parse_quantization(br: &mut BitReader<'_>, seq: &SequenceHeader) -> Result<Quant> {
    let base_q_idx = br.u(8)? as u8;
    let delta_q_y_dc = read_delta_q(br)?;
    let (mut delta_q_u_dc, mut delta_q_u_ac, mut delta_q_v_dc, mut delta_q_v_ac) = (0, 0, 0, 0);
    if seq.color.num_planes > 1 {
        let diff_uv_delta = if seq.color.separate_uv_delta_q {
            br.flag()?
        } else {
            false
        };
        delta_q_u_dc = read_delta_q(br)?;
        delta_q_u_ac = read_delta_q(br)?;
        if diff_uv_delta {
            delta_q_v_dc = read_delta_q(br)?;
            delta_q_v_ac = read_delta_q(br)?;
        } else {
            delta_q_v_dc = delta_q_u_dc;
            delta_q_v_ac = delta_q_u_ac;
        }
    }
    let using_qmatrix = br.flag()?;
    let (mut qm_y, mut qm_u, mut qm_v) = (0u8, 0u8, 0u8);
    if using_qmatrix {
        qm_y = br.u(4)? as u8;
        qm_u = br.u(4)? as u8;
        qm_v = if !seq.color.separate_uv_delta_q {
            qm_u
        } else {
            br.u(4)? as u8
        };
    }
    Ok(Quant {
        base_q_idx,
        delta_q_y_dc,
        delta_q_u_dc,
        delta_q_u_ac,
        delta_q_v_dc,
        delta_q_v_ac,
        using_qmatrix,
        qm_y,
        qm_u,
        qm_v,
    })
}

struct Seg {
    enabled: bool,
    feature_enabled: [[bool; SEG_LVL_MAX]; MAX_SEGMENTS],
    feature_data: [[i32; SEG_LVL_MAX]; MAX_SEGMENTS],
    seg_id_pre_skip: bool,
    last_active_seg_id: u8,
}

fn parse_segmentation(br: &mut BitReader<'_>, primary_ref_frame: u8) -> Result<Seg> {
    let enabled = br.flag()?;
    let mut feature_enabled = [[false; SEG_LVL_MAX]; MAX_SEGMENTS];
    let mut feature_data = [[0i32; SEG_LVL_MAX]; MAX_SEGMENTS];
    if enabled {
        let update_data = if primary_ref_frame == PRIMARY_REF_NONE {
            true
        } else {
            let _update_map = br.flag()?;
            if _update_map {
                let _temporal_update = br.flag()?;
            }
            br.flag()?
        };
        if update_data {
            for i in 0..MAX_SEGMENTS {
                for j in 0..SEG_LVL_MAX {
                    let feature = br.flag()?;
                    feature_enabled[i][j] = feature;
                    let mut value = 0;
                    if feature {
                        let bits = SEG_FEATURE_BITS[j];
                        let limit = SEG_FEATURE_MAX[j];
                        if SEG_FEATURE_SIGNED[j] {
                            let v = br.su(bits + 1)?;
                            value = v.clamp(-limit, limit);
                        } else {
                            let v = br.u(bits)? as i32;
                            value = v.clamp(0, limit);
                        }
                    }
                    feature_data[i][j] = value;
                }
            }
        }
    }
    let mut seg_id_pre_skip = false;
    let mut last_active_seg_id = 0u8;
    for i in 0..MAX_SEGMENTS {
        for j in 0..SEG_LVL_MAX {
            if feature_enabled[i][j] {
                last_active_seg_id = i as u8;
                if j >= SEG_LVL_REF_FRAME {
                    seg_id_pre_skip = true;
                }
            }
        }
    }
    Ok(Seg {
        enabled,
        feature_enabled,
        feature_data,
        seg_id_pre_skip,
        last_active_seg_id,
    })
}

fn compute_coded_lossless(quant: &Quant, seg: &Seg) -> bool {
    for segment in 0..MAX_SEGMENTS {
        let mut qindex = quant.base_q_idx as i32;
        if seg.enabled && seg.feature_enabled[segment][SEG_LVL_ALT_Q] {
            qindex += seg.feature_data[segment][SEG_LVL_ALT_Q];
            qindex = qindex.clamp(0, 255);
        }
        let lossless = qindex == 0
            && quant.delta_q_y_dc == 0
            && quant.delta_q_u_ac == 0
            && quant.delta_q_u_dc == 0
            && quant.delta_q_v_ac == 0
            && quant.delta_q_v_dc == 0;
        if !lossless {
            return false;
        }
    }
    true
}

struct LoopFilter {
    level: [u8; 4],
    sharpness: u8,
    delta_enabled: bool,
    ref_deltas: [i32; TOTAL_REFS_PER_FRAME],
    mode_deltas: [i32; 2],
}

fn parse_loop_filter(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    coded_lossless: bool,
    allow_intrabc: bool,
) -> Result<LoopFilter> {
    let mut level = [0u8; 4];
    let mut sharpness = 0;
    let mut delta_enabled = false;
    let mut ref_deltas = [0i32; TOTAL_REFS_PER_FRAME];
    let mut mode_deltas = [0i32; 2];
    ref_deltas[INTRA_FRAME as usize] = 1;
    ref_deltas[GOLDEN_FRAME as usize] = -1;
    ref_deltas[ALTREF_FRAME as usize] = -1;
    ref_deltas[ALTREF2_FRAME as usize] = -1;

    if coded_lossless || allow_intrabc {
        return Ok(LoopFilter {
            level,
            sharpness,
            delta_enabled,
            ref_deltas,
            mode_deltas,
        });
    }
    level[0] = br.u(6)? as u8;
    level[1] = br.u(6)? as u8;
    if seq.color.num_planes > 1 && (level[0] != 0 || level[1] != 0) {
        level[2] = br.u(6)? as u8;
        level[3] = br.u(6)? as u8;
    }
    sharpness = br.u(3)? as u8;
    delta_enabled = br.flag()?;
    if delta_enabled && br.flag()? {
        for i in 0..TOTAL_REFS_PER_FRAME {
            if br.flag()? {
                ref_deltas[i] = br.su(7)?;
            }
        }
        for i in 0..2 {
            if br.flag()? {
                mode_deltas[i] = br.su(7)?;
            }
        }
    }
    Ok(LoopFilter {
        level,
        sharpness,
        delta_enabled,
        ref_deltas,
        mode_deltas,
    })
}

struct Cdef {
    bits: u8,
    damping: u8,
    y_pri: Vec<u8>,
    y_sec: Vec<u8>,
    uv_pri: Vec<u8>,
    uv_sec: Vec<u8>,
}

fn parse_cdef(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    coded_lossless: bool,
    allow_intrabc: bool,
) -> Result<Cdef> {
    if coded_lossless || allow_intrabc || !seq.enable_cdef {
        return Ok(Cdef {
            bits: 0,
            damping: 3,
            y_pri: vec![0],
            y_sec: vec![0],
            uv_pri: vec![0],
            uv_sec: vec![0],
        });
    }
    let damping = br.u(2)? as u8 + 3;
    let bits = br.u(2)? as u8;
    let n = 1usize << bits;
    let mut y_pri = vec![0u8; n];
    let mut y_sec = vec![0u8; n];
    let mut uv_pri = vec![0u8; n];
    let mut uv_sec = vec![0u8; n];
    for i in 0..n {
        y_pri[i] = br.u(4)? as u8;
        let mut sec = br.u(2)? as u8;
        if sec == 3 {
            sec += 1;
        }
        y_sec[i] = sec;
        if seq.color.num_planes > 1 {
            uv_pri[i] = br.u(4)? as u8;
            let mut usec = br.u(2)? as u8;
            if usec == 3 {
                usec += 1;
            }
            uv_sec[i] = usec;
        }
    }
    Ok(Cdef {
        bits,
        damping,
        y_pri,
        y_sec,
        uv_pri,
        uv_sec,
    })
}

struct Lr {
    types: [u8; 3],
    uses_lr: bool,
    uses_chroma_lr: bool,
    unit_shift: u8,
    uv_shift: u8,
    sizes: [usize; 3],
}

fn parse_lr(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    all_lossless: bool,
    allow_intrabc: bool,
) -> Result<Lr> {
    let mut lr = Lr {
        types: [RESTORE_NONE; 3],
        uses_lr: false,
        uses_chroma_lr: false,
        unit_shift: 0,
        uv_shift: 0,
        sizes: [RESTORATION_TILESIZE_MAX; 3],
    };
    if all_lossless || allow_intrabc || !seq.enable_restoration {
        return Ok(lr);
    }
    for i in 0..seq.color.num_planes {
        let lr_type = br.u(2)? as usize;
        lr.types[i] = REMAP_LR_TYPE[lr_type];
        if lr.types[i] != RESTORE_NONE {
            lr.uses_lr = true;
            if i > 0 {
                lr.uses_chroma_lr = true;
            }
        }
    }
    if lr.uses_lr {
        if seq.use_128x128_superblock {
            lr.unit_shift = br.u(1)? as u8 + 1;
        } else {
            lr.unit_shift = br.u(1)? as u8;
            if lr.unit_shift != 0 {
                lr.unit_shift += br.u(1)? as u8;
            }
        }
        lr.sizes[0] = RESTORATION_TILESIZE_MAX >> (2 - lr.unit_shift);
        if seq.color.subsampling_x && seq.color.subsampling_y && lr.uses_chroma_lr {
            lr.uv_shift = br.u(1)? as u8;
        }
        lr.sizes[1] = lr.sizes[0] >> lr.uv_shift;
        lr.sizes[2] = lr.sizes[0] >> lr.uv_shift;
    }
    Ok(lr)
}

fn parse_film_grain(
    br: &mut BitReader<'_>,
    seq: &SequenceHeader,
    frame_type: FrameType,
    show_frame: bool,
    showable_frame: bool,
) -> Result<Option<FilmGrainParams>> {
    if !seq.film_grain_params_present || (!show_frame && !showable_frame) {
        return Ok(None);
    }
    if !br.flag()? {
        return Ok(None);
    }
    let mut g = FilmGrainParams {
        apply_grain: true,
        grain_seed: br.u(16)? as u16,
        ..Default::default()
    };
    let update_grain = if frame_type == FrameType::Inter {
        br.flag()?
    } else {
        true
    };
    if !update_grain {
        return Err(Error::Unsupported("film grain reuse across frames"));
    }
    g.num_y_points = br.u(4)? as u8;
    for i in 0..g.num_y_points as usize {
        g.point_y_value[i] = br.u(8)? as u8;
        g.point_y_scaling[i] = br.u(8)? as u8;
    }
    g.chroma_scaling_from_luma = if seq.color.mono_chrome { false } else { br.flag()? };
    if seq.color.mono_chrome
        || g.chroma_scaling_from_luma
        || (seq.color.subsampling_x && seq.color.subsampling_y && g.num_y_points == 0)
    {
        g.num_cb_points = 0;
        g.num_cr_points = 0;
    } else {
        g.num_cb_points = br.u(4)? as u8;
        for i in 0..g.num_cb_points as usize {
            g.point_cb_value[i] = br.u(8)? as u8;
            g.point_cb_scaling[i] = br.u(8)? as u8;
        }
        g.num_cr_points = br.u(4)? as u8;
        for i in 0..g.num_cr_points as usize {
            g.point_cr_value[i] = br.u(8)? as u8;
            g.point_cr_scaling[i] = br.u(8)? as u8;
        }
    }
    g.grain_scaling_minus_8 = br.u(2)? as u8;
    g.ar_coeff_lag = br.u(2)? as u8;
    let num_pos_luma = 2 * g.ar_coeff_lag as usize * (g.ar_coeff_lag as usize + 1);
    let num_pos_chroma = if g.num_y_points != 0 {
        num_pos_luma + 1
    } else {
        num_pos_luma
    };
    if g.num_y_points != 0 {
        for i in 0..num_pos_luma {
            g.ar_coeffs_y_plus_128[i] = br.u(8)? as i16 - 128;
        }
    }
    if g.chroma_scaling_from_luma || g.num_cb_points != 0 {
        for i in 0..num_pos_chroma {
            g.ar_coeffs_cb_plus_128[i] = br.u(8)? as i16 - 128;
        }
    }
    if g.chroma_scaling_from_luma || g.num_cr_points != 0 {
        for i in 0..num_pos_chroma {
            g.ar_coeffs_cr_plus_128[i] = br.u(8)? as i16 - 128;
        }
    }
    g.ar_coeff_shift_minus_6 = br.u(2)? as u8;
    g.grain_scale_shift = br.u(2)? as u8;
    if g.num_cb_points != 0 {
        g.cb_mult = br.u(8)? as u8;
        g.cb_luma_mult = br.u(8)? as u8;
        g.cb_offset = br.u(9)? as u16;
    }
    if g.num_cr_points != 0 {
        g.cr_mult = br.u(8)? as u8;
        g.cr_luma_mult = br.u(8)? as u8;
        g.cr_offset = br.u(9)? as u16;
    }
    g.overlap_flag = br.flag()?;
    g.clip_to_restricted_range = br.flag()?;
    Ok(Some(g))
}
