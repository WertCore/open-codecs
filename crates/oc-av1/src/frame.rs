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
    pub frame_to_show_idx: u8,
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
    pub ref_frame_idx: [u8; REFS_PER_FRAME],
    pub frame_refs_short_signaling: bool,
    pub ref_order_hints: [u32; NUM_REF_FRAMES],
    pub is_filter_switchable: bool,
    pub interpolation_filter: u8,
    pub is_motion_mode_switchable: bool,
    pub use_ref_frame_mvs: bool,
    pub allow_high_precision_mv: bool,
    pub skip_mode_frame: [u8; 2],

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
    pub seg_update_map: bool,
    pub seg_temporal_update: bool,
    pub seg_update_data: bool,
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

pub(crate) const GM_IDENTITY: u8 = 0;
#[allow(dead_code)]
pub(crate) const GM_TRANSLATION: u8 = 1;
#[allow(dead_code)]
pub(crate) const GM_ROTZOOM: u8 = 2;
#[allow(dead_code)]
pub(crate) const GM_AFFINE: u8 = 3;

/// Reference-frame context needed to complete inter frame header parsing
/// (set_frame_refs, frame_size_with_refs, skip_mode_params, global motion
/// predictors). All-zero dims/hints represent "no reference frames".
#[derive(Clone, Debug)]
pub struct RefContext {
    pub ref_order_hint: [u32; NUM_REF_FRAMES],
    pub ref_upscaled_width: [u32; NUM_REF_FRAMES],
    pub ref_frame_height: [u32; NUM_REF_FRAMES],
    pub ref_render_width: [u32; NUM_REF_FRAMES],
    pub ref_render_height: [u32; NUM_REF_FRAMES],
    pub ref_gm_params: [[[i32; 6]; TOTAL_REFS_PER_FRAME]; NUM_REF_FRAMES],
    pub seg_feature_enabled: [[[bool; SEG_LVL_MAX]; MAX_SEGMENTS]; NUM_REF_FRAMES],
    pub seg_feature_data: [[[i32; SEG_LVL_MAX]; MAX_SEGMENTS]; NUM_REF_FRAMES],
    pub ref_film_grain_params: [Option<FilmGrainParams>; NUM_REF_FRAMES],
    pub ref_lf_ref_deltas: [[i32; TOTAL_REFS_PER_FRAME]; NUM_REF_FRAMES],
    pub ref_lf_mode_deltas: [[i32; 2]; NUM_REF_FRAMES],
}

/// `loop_filter_ref_deltas` as `setup_past_independence()` leaves them.
pub(crate) const DEFAULT_LF_REF_DELTAS: [i32; TOTAL_REFS_PER_FRAME] = [1, 0, 0, 0, -1, 0, -1, -1];

impl Default for RefContext {
    fn default() -> Self {
        let mut gm = [[[0i32; 6]; TOTAL_REFS_PER_FRAME]; NUM_REF_FRAMES];
        for buf in gm.iter_mut() {
            for params in buf.iter_mut() {
                for (i, v) in params.iter_mut().enumerate() {
                    *v = if i % 3 == 2 {
                        1 << WARPEDMODEL_PREC_BITS
                    } else {
                        0
                    };
                }
            }
        }
        Self {
            ref_order_hint: [0; NUM_REF_FRAMES],
            ref_upscaled_width: [0; NUM_REF_FRAMES],
            ref_frame_height: [0; NUM_REF_FRAMES],
            ref_render_width: [0; NUM_REF_FRAMES],
            ref_render_height: [0; NUM_REF_FRAMES],
            ref_gm_params: gm,
            seg_feature_enabled: [[[false; SEG_LVL_MAX]; MAX_SEGMENTS]; NUM_REF_FRAMES],
            seg_feature_data: [[[0; SEG_LVL_MAX]; MAX_SEGMENTS]; NUM_REF_FRAMES],
            ref_film_grain_params: std::array::from_fn(|_| None),
            ref_lf_ref_deltas: [DEFAULT_LF_REF_DELTAS; NUM_REF_FRAMES],
            ref_lf_mode_deltas: [[0; 2]; NUM_REF_FRAMES],
        }
    }
}

/// Peek at the first header bits: if this is a `show_existing_frame`
/// header, return the `frame_to_show_map_idx` buffer slot.
pub fn peek_show_existing(seq: &SequenceHeader, data: &[u8]) -> Option<u8> {
    if seq.reduced_still_picture_header || data.len() < 1 {
        return None;
    }
    let b0 = data[0];
    if b0 & 0x80 == 0 {
        return None;
    }
    // frame_to_show_map_idx follows immediately (3 bits).
    let v = ((b0 & 0x70) >> 4) as u8;
    Some(v)
}

/// Parse the uncompressed header for an intra frame. `temporal_id` and
/// `spatial_id` come from the OBU extension header.
pub fn parse_uncompressed_header(
    seq: &SequenceHeader,
    data: &[u8],
    temporal_id: u8,
    spatial_id: u8,
) -> Result<FrameHeader> {
    parse_uncompressed_header_with_refs(seq, data, temporal_id, spatial_id, &RefContext::default())
}

pub fn parse_uncompressed_header_with_refs(
    seq: &SequenceHeader,
    data: &[u8],
    temporal_id: u8,
    spatial_id: u8,
    refs: &RefContext,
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
        // temporal_point_info() is present unless pictures are equally spaced.
        let time_bits = match (seq.decoder_model, seq.timing) {
            (Some(model), Some(timing)) if !timing.equal_picture_interval => {
                model.frame_presentation_time_length_minus_1 as u32 + 1
            }
            _ => 0,
        };
        show_existing_frame = br.flag()?;
        if show_existing_frame {
            let frame_to_show_idx = br.u(3)? as u8;
            let _frame_presentation_time = br.u(time_bits)?;
            if seq.frame_id_numbers_present {
                let _display_frame_id = br.u(id_len)?;
            }
            return Ok(FrameHeader {
        frame_to_show_idx,
        show_existing_frame: true,
        frame_type: FrameType::Key,
        show_frame: true,
        showable_frame: Default::default(),
        error_resilient_mode: Default::default(),
        disable_cdf_update: Default::default(),
        disable_frame_end_update_cdf: Default::default(),
        allow_screen_content_tools: Default::default(),
        force_integer_mv: Default::default(),
        allow_intrabc: Default::default(),
        current_frame_id: Default::default(),
        frame_size_override_flag: Default::default(),
        order_hint: Default::default(),
        primary_ref_frame: Default::default(),
        refresh_frame_flags: Default::default(),
        ref_frame_idx: Default::default(),
        frame_refs_short_signaling: Default::default(),
        ref_order_hints: Default::default(),
        is_filter_switchable: Default::default(),
        interpolation_filter: Default::default(),
        is_motion_mode_switchable: Default::default(),
        use_ref_frame_mvs: Default::default(),
        allow_high_precision_mv: Default::default(),
        skip_mode_frame: Default::default(),
        use_superres: Default::default(),
        superres_denom: Default::default(),
        upscaled_width: refs.ref_upscaled_width[frame_to_show_idx as usize],
        frame_width: refs.ref_upscaled_width[frame_to_show_idx as usize],
        frame_height: refs.ref_frame_height[frame_to_show_idx as usize],
        render_width: refs.ref_render_width[frame_to_show_idx as usize],
        render_height: refs.ref_render_height[frame_to_show_idx as usize],
        mi_cols: Default::default(),
        mi_rows: Default::default(),
        tile_cols: Default::default(),
        tile_rows: Default::default(),
        tile_cols_log2: Default::default(),
        tile_rows_log2: Default::default(),
        tile_size_bytes: Default::default(),
        context_update_tile_id: Default::default(),
        mi_col_starts: Default::default(),
        mi_row_starts: Default::default(),
        base_q_idx: Default::default(),
        delta_q_y_dc: Default::default(),
        delta_q_u_dc: Default::default(),
        delta_q_u_ac: Default::default(),
        delta_q_v_dc: Default::default(),
        delta_q_v_ac: Default::default(),
        using_qmatrix: Default::default(),
        qm_y: Default::default(),
        qm_u: Default::default(),
        qm_v: Default::default(),
        segmentation_enabled: Default::default(),
        seg_feature_enabled: Default::default(),
        seg_feature_data: Default::default(),
        seg_update_map: Default::default(),
        seg_temporal_update: Default::default(),
        seg_update_data: Default::default(),
        seg_id_pre_skip: Default::default(),
        last_active_seg_id: Default::default(),
        delta_q_present: Default::default(),
        delta_q_res: Default::default(),
        delta_lf_present: Default::default(),
        delta_lf_res: Default::default(),
        delta_lf_multi: Default::default(),
        coded_lossless: Default::default(),
        all_lossless: Default::default(),
        loop_filter_level: Default::default(),
        loop_filter_sharpness: Default::default(),
        loop_filter_delta_enabled: Default::default(),
        loop_filter_ref_deltas: Default::default(),
        loop_filter_mode_deltas: Default::default(),
        cdef_bits: Default::default(),
        cdef_damping: Default::default(),
        cdef_y_pri_strength: Default::default(),
        cdef_y_sec_strength: Default::default(),
        cdef_uv_pri_strength: Default::default(),
        cdef_uv_sec_strength: Default::default(),
        frame_restoration_type: Default::default(),
        uses_lr: Default::default(),
        uses_chroma_lr: Default::default(),
        lr_unit_shift: Default::default(),
        lr_uv_shift: Default::default(),
        loop_restoration_size: Default::default(),
        tx_mode: crate::constants::TxMode::Only4x4,
        reference_select: Default::default(),
        skip_mode_present: Default::default(),
        allow_warped_motion: Default::default(),
        reduced_tx_set: Default::default(),
        gm_type: Default::default(),
        gm_params: Default::default(),
        film_grain: Default::default(),
        header_bits: br.position(),
    });
        }
        frame_type = FrameType::from_code(br.u(2)? as u8);
        show_frame = br.flag()?;
        if show_frame {
            let _frame_presentation_time = br.u(time_bits)?;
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

    let all_frames = ((1u32 << NUM_REF_FRAMES) - 1) as u8;
    let refresh_frame_flags = if frame_type == FrameType::Switch
        || (frame_type == FrameType::Key && show_frame)
    {
        all_frames
    } else {
        br.u(8)? as u8
    };

    let mut ref_order_hints = [0u32; NUM_REF_FRAMES];
    if !frame_type.is_intra() || refresh_frame_flags != all_frames {
        if error_resilient_mode && seq.enable_order_hint {
            for slot in ref_order_hints.iter_mut() {
                *slot = br.u(seq.order_hint_bits as u32)?;
            }
        }
    }

    let allow_intrabc;

    let mut use_superres = false;
    let mut superres_denom = SUPERRES_NUM;
    let mut upscaled_width = 0u32;
    let mut frame_width = 0u32;
    let mut frame_height = 0u32;
    let mut render_width = 0u32;
    let mut render_height = 0u32;

    let mut ref_frame_idx = [0u8; REFS_PER_FRAME];
    let mut frame_refs_short_signaling = false;
    let mut is_filter_switchable = false;
    let mut interpolation_filter = 0u8;
    let mut is_motion_mode_switchable = false;
    let mut use_ref_frame_mvs = false;
    let mut allow_high_precision_mv = false;
    if frame_type.is_intra() {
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
    } else {
        allow_intrabc = false;
        frame_refs_short_signaling = if !seq.enable_order_hint {
            false
        } else {
            br.flag()?
        };
        if frame_refs_short_signaling {
            let last_frame_idx = br.u(3)? as u8;
            let gold_frame_idx = br.u(3)? as u8;
            ref_frame_idx = set_frame_refs(
                last_frame_idx,
                gold_frame_idx,
                order_hint,
                seq.order_hint_bits as u32,
                &refs.ref_order_hint,
            );
        }
        for slot in ref_frame_idx.iter_mut() {
            if !frame_refs_short_signaling {
                *slot = br.u(3)? as u8;
            }
            if seq.frame_id_numbers_present {
                let _ = br.u(seq.delta_frame_id_length_minus_2 as u32 + 2)?;
            }
        }
        if frame_size_override_flag && !error_resilient_mode {
            // frame_size_with_refs()
            let mut found = false;
            for i in 0..REFS_PER_FRAME {
                if br.flag()? {
                    let b = ref_frame_idx[i] as usize;
                    upscaled_width = refs.ref_upscaled_width[b];
                    frame_height = refs.ref_frame_height[b];
                    render_width = refs.ref_render_width[b];
                    render_height = refs.ref_render_height[b];
                    if upscaled_width == 0 || frame_height == 0 {
                        return Err(Error::Invalid("frame size taken from a missing reference"));
                    }
                    found = true;
                    break;
                }
            }
            if found {
                // superres_params() + compute_image_size() for the found ref.
                if seq.enable_superres {
                    use_superres = br.flag()?;
                }
                if use_superres {
                    let coded_denom = br.u(SUPERRES_DENOM_BITS)?;
                    superres_denom = coded_denom + SUPERRES_DENOM_MIN;
                } else {
                    superres_denom = SUPERRES_NUM;
                }
                frame_width = (upscaled_width * SUPERRES_NUM + (superres_denom / 2))
                    / superres_denom;
            } else {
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
            }
        } else {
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
        }
        allow_high_precision_mv = if force_integer_mv {
            false
        } else {
            br.flag()?
        };
        // read_interpolation_filter()
        is_filter_switchable = br.flag()?;
        interpolation_filter = if is_filter_switchable {
            4
        } else {
            br.u(2)? as u8
        };
        is_motion_mode_switchable = br.flag()?;
        use_ref_frame_mvs = if error_resilient_mode || !seq.enable_ref_frame_mvs {
            false
        } else {
            br.flag()?
        };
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

    let seg = parse_segmentation(&mut br, primary_ref_frame, refs, &ref_frame_idx)?;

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

    // The deltas carry over from the primary reference (load_previous()).
    let (prev_ref_deltas, prev_mode_deltas) = if primary_ref_frame == PRIMARY_REF_NONE {
        (DEFAULT_LF_REF_DELTAS, [0; 2])
    } else {
        let buf = ref_frame_idx[primary_ref_frame as usize] as usize;
        (refs.ref_lf_ref_deltas[buf], refs.ref_lf_mode_deltas[buf])
    };
    let lf = parse_loop_filter(
        &mut br,
        seq,
        coded_lossless,
        allow_intrabc,
        prev_ref_deltas,
        prev_mode_deltas,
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

    // frame_reference_mode()
    let reference_select = if frame_type.is_intra() {
        false
    } else {
        br.flag()?
    };
    // skip_mode_params()
    let (skip_mode_present, skip_mode_frame) = if frame_type.is_intra()
        || !reference_select
        || !seq.enable_order_hint
    {
        (false, [LAST_FRAME, LAST_FRAME])
    } else {
        match compute_skip_mode_frames(order_hint, seq.order_hint_bits as u32, refs, &ref_frame_idx) {
            Some(frames) => (br.flag()?, frames),
            None => (false, [LAST_FRAME, LAST_FRAME]),
        }
    };
    // allow_warped_motion
    let allow_warped_motion = if frame_type.is_intra()
        || error_resilient_mode
        || !seq.enable_warped_motion
    {
        false
    } else {
        br.flag()?
    };

    let reduced_tx_set = br.flag()?;

    // global_motion_params()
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
    if !frame_type.is_intra() {
        for r in LAST_FRAME..=ALTREF_FRAME {
            let r = r as usize;
            let is_global = br.flag()?;
            let ty = if is_global {
                let is_rot_zoom = br.flag()?;
                if is_rot_zoom {
                    GM_ROTZOOM
                } else if br.flag()? {
                    GM_TRANSLATION
                } else {
                    GM_AFFINE
                }
            } else {
                GM_IDENTITY
            };
            gm_type[r] = ty;
            if ty >= GM_ROTZOOM {
                read_global_param(&mut br, ty, r, 2, primary_ref_frame, refs, &ref_frame_idx, allow_high_precision_mv, &mut gm_params)?;
                read_global_param(&mut br, ty, r, 3, primary_ref_frame, refs, &ref_frame_idx, allow_high_precision_mv, &mut gm_params)?;
                if ty == GM_AFFINE {
                    read_global_param(&mut br, ty, r, 4, primary_ref_frame, refs, &ref_frame_idx, allow_high_precision_mv, &mut gm_params)?;
                    read_global_param(&mut br, ty, r, 5, primary_ref_frame, refs, &ref_frame_idx, allow_high_precision_mv, &mut gm_params)?;
                } else {
                    gm_params[r][4] = -gm_params[r][3];
                    gm_params[r][5] = gm_params[r][2];
                }
            }
            if ty >= GM_TRANSLATION {
                read_global_param(&mut br, ty, r, 0, primary_ref_frame, refs, &ref_frame_idx, allow_high_precision_mv, &mut gm_params)?;
                read_global_param(&mut br, ty, r, 1, primary_ref_frame, refs, &ref_frame_idx, allow_high_precision_mv, &mut gm_params)?;
            }
        }
    }

    let film_grain = parse_film_grain(
        &mut br,
        seq,
        frame_type,
        show_frame,
        showable_frame,
        refs,
        &ref_frame_idx,
    )?;

    let header_bits = br.position();

    // Silence unused-mut warnings for fields reserved for the inter path.
    let _ = force_integer_mv;
    let _ = current_frame_id;

    Ok(FrameHeader {
        show_existing_frame,
        frame_to_show_idx: 0,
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
        ref_frame_idx,
        frame_refs_short_signaling,
        ref_order_hints,
        is_filter_switchable,
        interpolation_filter,
        is_motion_mode_switchable,
        use_ref_frame_mvs,
        allow_high_precision_mv,
        skip_mode_frame,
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
        seg_update_map: seg.seg_update_map,
        seg_temporal_update: seg.seg_temporal_update,
        seg_update_data: seg.seg_update_data,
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
    // Before memory is taken for it: two bytes a sample, and 2^30 in all. The
    // largest level has 35 million pixels.
    let half_samples = match seq.color {
        color if color.mono_chrome => 2,
        color if color.subsampling_x && color.subsampling_y => 3,
        color if color.subsampling_x => 4,
        _ => 6,
    };
    if fw as u64 * fh as u64 > (1 << 30) / half_samples {
        return Err(Error::Invalid("picture is too large"));
    }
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
        debug_assert!(tile_cols <= 1 << cols_log2);
        debug_assert!(tile_rows <= 1 << rows_log2);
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
        debug_assert!(tile_cols <= 1 << cols_log2);
        debug_assert!(tile_rows <= 1 << rows_log2);
    }

    let cols = mi_col_starts.len() - 1;
    let rows = mi_row_starts.len() - 1;
    if cols > MAX_TILE_COLS || rows > MAX_TILE_ROWS {
        return Err(Error::Invalid("frame has too many tiles"));
    }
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
    seg_update_map: bool,
    seg_temporal_update: bool,
    seg_update_data: bool,
}

fn parse_segmentation(
    br: &mut BitReader<'_>,
    primary_ref_frame: u8,
    refs: &RefContext,
    ref_frame_idx: &[u8; REFS_PER_FRAME],
) -> Result<Seg> {
    let enabled = br.flag()?;
    let mut feature_enabled = [[false; SEG_LVL_MAX]; MAX_SEGMENTS];
    let mut feature_data = [[0i32; SEG_LVL_MAX]; MAX_SEGMENTS];
    let (mut seg_update_map, mut seg_temporal_update, mut seg_update_data) = (false, false, false);
    if enabled {
        let update_data = if primary_ref_frame == PRIMARY_REF_NONE {
            seg_update_map = true;
            true
        } else {
            seg_update_map = br.flag()?;
            if seg_update_map {
                seg_temporal_update = br.flag()?;
            }
            br.flag()?
        };
        seg_update_data = update_data;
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
    if enabled && !seg_update_data && primary_ref_frame != PRIMARY_REF_NONE {
        let buf = ref_frame_idx[primary_ref_frame as usize] as usize;
        feature_enabled = refs.seg_feature_enabled[buf];
        feature_data = refs.seg_feature_data[buf];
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
        seg_update_map,
        seg_temporal_update,
        seg_update_data,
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
    mut ref_deltas: [i32; TOTAL_REFS_PER_FRAME],
    mut mode_deltas: [i32; 2],
) -> Result<LoopFilter> {
    let mut level = [0u8; 4];
    let mut sharpness = 0;
    let mut delta_enabled = false;

    if coded_lossless || allow_intrabc {
        return Ok(LoopFilter {
            level,
            sharpness,
            delta_enabled,
            ref_deltas: DEFAULT_LF_REF_DELTAS,
            mode_deltas: [0; 2],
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
    refs: &RefContext,
    ref_frame_idx: &[u8; REFS_PER_FRAME],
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
        // load_grain_params(): everything but the seed, including whether
        // grain is applied at all, comes from the named reference.
        let idx = br.u(3)? as u8;
        if !ref_frame_idx.contains(&idx) {
            return Err(Error::Invalid("film grain taken from a frame that is not a reference"));
        }
        return Ok(refs.ref_film_grain_params[idx as usize].clone().map(|prev| {
            FilmGrainParams { grain_seed: g.grain_seed, ..prev }
        }));
    }
    g.num_y_points = br.u(4)? as u8;
    if g.num_y_points > 14 {
        return Err(Error::Invalid("num_y_points exceeds 14"));
    }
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
        if g.num_cb_points > 10 {
            return Err(Error::Invalid("num_cb_points exceeds 10"));
        }
        for i in 0..g.num_cb_points as usize {
            g.point_cb_value[i] = br.u(8)? as u8;
            g.point_cb_scaling[i] = br.u(8)? as u8;
        }
        g.num_cr_points = br.u(4)? as u8;
        if g.num_cr_points > 10 {
            return Err(Error::Invalid("num_cr_points exceeds 10"));
        }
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

/// `get_relative_dist(a, b)` from section 5.9.
pub fn get_relative_dist(a: u32, b: u32, bits: u32) -> i32 {
    if bits == 0 {
        return 0;
    }
    let m = 1i64 << (bits - 1);
    let d = a as i64 - b as i64;
    ((d & (m - 1)) - (d & m)) as i32
}

/// `set_frame_refs()` process (section 7.4): compute ref_frame_idx from
/// last/gold indices and the stored RefOrderHint array.
fn set_frame_refs(
    last_frame_idx: u8,
    gold_frame_idx: u8,
    order_hint: u32,
    order_hint_bits: u32,
    ref_order_hint: &[u32; NUM_REF_FRAMES],
) -> [u8; REFS_PER_FRAME] {
    let mut idx = [-1i32; REFS_PER_FRAME];
    idx[0] = last_frame_idx as i32;
    idx[(GOLDEN_FRAME - LAST_FRAME) as usize] = gold_frame_idx as i32;
    let mut used = [false; NUM_REF_FRAMES];
    used[last_frame_idx as usize] = true;
    used[gold_frame_idx as usize] = true;
    let cur = 1i32 << (order_hint_bits - 1);
    let shifted: [i32; NUM_REF_FRAMES] = std::array::from_fn(|i| {
        cur + get_relative_dist(ref_order_hint[i], order_hint, order_hint_bits)
    });
    let find_latest_backward = |used: &[bool; NUM_REF_FRAMES]| -> i32 {
        let (mut r, mut latest) = (-1i32, i32::MIN);
        for i in 0..NUM_REF_FRAMES {
            let h = shifted[i];
            if !used[i] && h >= cur && (r < 0 || h >= latest) {
                r = i as i32;
                latest = h;
            }
        }
        r
    };
    let find_earliest_backward = |used: &[bool; NUM_REF_FRAMES]| -> i32 {
        let (mut r, mut earliest) = (-1i32, i32::MAX);
        for i in 0..NUM_REF_FRAMES {
            let h = shifted[i];
            if !used[i] && h >= cur && (r < 0 || h < earliest) {
                r = i as i32;
                earliest = h;
            }
        }
        r
    };
    let find_latest_forward = |used: &[bool; NUM_REF_FRAMES]| -> i32 {
        let (mut r, mut latest) = (-1i32, i32::MIN);
        for i in 0..NUM_REF_FRAMES {
            let h = shifted[i];
            if !used[i] && h < cur && (r < 0 || h >= latest) {
                r = i as i32;
                latest = h;
            }
        }
        r
    };
    let r = find_latest_backward(&used);
    if r >= 0 {
        idx[(ALTREF_FRAME - LAST_FRAME) as usize] = r;
        used[r as usize] = true;
    }
    let r = find_earliest_backward(&used);
    if r >= 0 {
        idx[(BWDREF_FRAME - LAST_FRAME) as usize] = r;
        used[r as usize] = true;
    }
    let r = find_earliest_backward(&used);
    if r >= 0 {
        idx[(ALTREF2_FRAME - LAST_FRAME) as usize] = r;
        used[r as usize] = true;
    }
    const REF_FRAME_LIST: [u8; REFS_PER_FRAME - 2] = [
        LAST2_FRAME,
        LAST3_FRAME,
        BWDREF_FRAME,
        ALTREF2_FRAME,
        ALTREF_FRAME,
    ];
    for &ref_frame in &REF_FRAME_LIST {
        let slot = (ref_frame - LAST_FRAME) as usize;
        if idx[slot] < 0 {
            let r = find_latest_forward(&used);
            if r >= 0 {
                idx[slot] = r;
                used[r as usize] = true;
            }
        }
    }
    let (mut smallest, mut earliest) = (-1i32, i32::MAX);
    for i in 0..NUM_REF_FRAMES {
        if smallest < 0 || shifted[i] < earliest {
            smallest = i as i32;
            earliest = shifted[i];
        }
    }
    let mut out = [0u8; REFS_PER_FRAME];
    for i in 0..REFS_PER_FRAME {
        out[i] = if idx[i] < 0 { smallest as u8 } else { idx[i] as u8 };
    }
    out
}

/// `skip_mode_params()` forward/backward selection (section 5.11.41).
fn compute_skip_mode_frames(
    order_hint: u32,
    order_hint_bits: u32,
    refs: &RefContext,
    ref_frame_idx: &[u8; REFS_PER_FRAME],
) -> Option<[u8; 2]> {
    let (mut forward_idx, mut forward_hint) = (-1i32, 0i32);
    let (mut backward_idx, mut backward_hint) = (-1i32, 0i32);
    for i in 0..REFS_PER_FRAME {
        let hint = refs.ref_order_hint[ref_frame_idx[i] as usize];
        let rel = get_relative_dist(hint, order_hint, order_hint_bits);
        if rel < 0 {
            if forward_idx < 0
                || get_relative_dist(hint, forward_hint as u32, order_hint_bits) > 0
            {
                forward_idx = i as i32;
                forward_hint = hint as i32;
            }
        } else if rel > 0 {
            if backward_idx < 0
                || get_relative_dist(hint, backward_hint as u32, order_hint_bits) < 0
            {
                backward_idx = i as i32;
                backward_hint = hint as i32;
            }
        }
    }
    if forward_idx < 0 {
        return None;
    }
    if backward_idx >= 0 {
        let (a, b) = (forward_idx.min(backward_idx), forward_idx.max(backward_idx));
        return Some([LAST_FRAME + a as u8, LAST_FRAME + b as u8]);
    }
    let (mut second_idx, mut second_hint) = (-1i32, 0i32);
    for i in 0..REFS_PER_FRAME {
        let hint = refs.ref_order_hint[ref_frame_idx[i] as usize];
        if get_relative_dist(hint, forward_hint as u32, order_hint_bits) < 0 {
            if second_idx < 0
                || get_relative_dist(hint, second_hint as u32, order_hint_bits) > 0
            {
                second_idx = i as i32;
                second_hint = hint as i32;
            }
        }
    }
    if second_idx < 0 {
        return None;
    }
    let (a, b) = (forward_idx.min(second_idx), forward_idx.max(second_idx));
    Some([LAST_FRAME + a as u8, LAST_FRAME + b as u8])
}

/// `read_global_param(type, ref, idx)` (section 5.11.44).
#[allow(clippy::too_many_arguments)]
fn read_global_param(
    br: &mut BitReader<'_>,
    ty: u8,
    r: usize,
    idx: usize,
    primary_ref_frame: u8,
    refs: &RefContext,
    ref_frame_idx: &[u8; REFS_PER_FRAME],
    allow_high_precision_mv: bool,
    gm_params: &mut [[i32; 6]; TOTAL_REFS_PER_FRAME],
) -> Result<()> {
    let (mut abs_bits, mut prec_bits) = (GM_ABS_ALPHA_BITS, GM_ALPHA_PREC_BITS);
    if idx < 2 {
        if ty == GM_TRANSLATION {
            abs_bits = GM_ABS_TRANS_ONLY_BITS - (!allow_high_precision_mv) as u32;
            prec_bits = GM_TRANS_ONLY_PREC_BITS - (!allow_high_precision_mv) as u32;
        } else {
            abs_bits = GM_ABS_TRANS_BITS;
            prec_bits = GM_TRANS_PREC_BITS;
        }
    }
    let prec_diff = WARPEDMODEL_PREC_BITS - prec_bits;
    let round = if idx % 3 == 2 {
        1 << WARPEDMODEL_PREC_BITS
    } else {
        0
    };
    let sub = if idx % 3 == 2 { 1 << prec_bits } else { 0 };
    let mx = 1i32 << abs_bits;
    let prev = if primary_ref_frame == PRIMARY_REF_NONE {
        if idx % 3 == 2 {
            1 << WARPEDMODEL_PREC_BITS
        } else {
            0
        }
    } else {
        let buf = ref_frame_idx[primary_ref_frame as usize] as usize;
        refs.ref_gm_params[buf][r][idx]
    };
    let rr = (prev >> prec_diff) - sub;
    let v = decode_signed_subexp_with_ref(br, -mx, mx + 1, rr)?;
    gm_params[r][idx] = (v << prec_diff) + round;
    Ok(())
}

fn decode_signed_subexp_with_ref(
    br: &mut BitReader<'_>,
    low: i32,
    high: i32,
    r: i32,
) -> Result<i32> {
    let x = decode_unsigned_subexp_with_ref(br, (high - low) as u32, r - low)?;
    Ok(x as i32 + low)
}

fn decode_unsigned_subexp_with_ref(br: &mut BitReader<'_>, mx: u32, r: i32) -> Result<u32> {
    let v = br.subexp(mx)? as i32;
    if (r << 1) <= mx as i32 {
        Ok(inverse_recenter(r, v) as u32)
    } else {
        Ok((mx as i32 - 1 - inverse_recenter(mx as i32 - 1 - r, v)) as u32)
    }
}

/// `inverse_recenter(r, v)` from section 5.11.39.
pub(crate) fn inverse_recenter(r: i32, v: i32) -> i32 {
    if v > 2 * r {
        v
    } else if v & 1 != 0 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}
