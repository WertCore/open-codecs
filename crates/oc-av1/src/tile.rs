//! Tile decoding (AV1 specification sections 5.11 and 7): partition, mode
//! information, residual coding, reconstruction and the per-superblock state.

use crate::cdf::CdfContext;
use crate::constants::*;
use crate::error::{Error, Result};
use crate::geom::*;
use crate::predict::{predict_chroma_from_luma, predict_intra, Planes};
use crate::scans::*;
use crate::sequence::SequenceHeader;
use crate::symbol::SymbolDecoder;
use crate::tables::*;
use crate::transform::{clip3, inv_2d, round2, round2_signed};
use crate::frame::{FrameHeader, GM_IDENTITY, GM_TRANSLATION};



fn reset_cdf_counts(cdf: &mut CdfContext) {
    cdf.mv_joint_ib[4] = 0;
    for i0 in 0..2 {
        cdf.mv_sign_ib[i0][2] = 0;
        cdf.mv_class_ib[i0][11] = 0;
        cdf.mv_class0_bit_ib[i0][2] = 0;
        cdf.mv_class0_hp_ib[i0][2] = 0;
        cdf.mv_hp_ib[i0][2] = 0;
        cdf.mv_fr_ib[i0][4] = 0;
        for i1 in 0..2 {
            cdf.mv_class0_fr_ib[i0][i1][4] = 0;
        }
        for i1 in 0..10 {
            cdf.mv_bit_ib[i0][i1][2] = 0;
        }
    }
    for i0 in 0..8 {
        cdf.angle_delta[i0][7] = 0;
    }
    for i0 in 0..6 {
        cdf.cfl_alpha[i0][16] = 0;
    }
    cdf.cfl_sign[8] = 0;
    for cdf in &mut cdf.delta_lf_multi {
        cdf[4] = 0;
    }
    for i0 in 0..4 {
        for i1 in 0..5 {
            for i2 in 0..2 {
                for i3 in 0..42 {
                    cdf.coeff_base[i0][i1][i2][i3][4] = 0;
                }
            }
        }
    }
    for i0 in 0..4 {
        for i1 in 0..5 {
            for i2 in 0..2 {
                for i3 in 0..4 {
                    cdf.coeff_base_eob[i0][i1][i2][i3][3] = 0;
                }
            }
        }
    }
    for i0 in 0..4 {
        for i1 in 0..5 {
            for i2 in 0..2 {
                for i3 in 0..21 {
                    cdf.coeff_br[i0][i1][i2][i3][4] = 0;
                }
            }
        }
    }
    for i0 in 0..3 {
        for i1 in 0..2 {
            cdf.comp_bwd_ref[i0][i1][2] = 0;
        }
    }
    for i0 in 0..6 {
        cdf.comp_group_idx[i0][2] = 0;
    }
    for i0 in 0..5 {
        cdf.comp_mode[i0][2] = 0;
    }
    for i0 in 0..3 {
        for i1 in 0..3 {
            cdf.comp_ref[i0][i1][2] = 0;
        }
    }
    for i0 in 0..5 {
        cdf.comp_ref_type[i0][2] = 0;
    }
    for i0 in 0..6 {
        cdf.compound_idx[i0][2] = 0;
    }
    for i0 in 0..8 {
        cdf.compound_mode[i0][8] = 0;
    }
    for i0 in 0..22 {
        cdf.compound_type[i0][2] = 0;
    }
    for i0 in 0..4 {
        for i1 in 0..2 {
            for i2 in 0..3 {
                cdf.dc_sign[i0][i1][i2][2] = 0;
            }
        }
    }
    cdf.delta_lf[4] = 0;
    cdf.delta_q[4] = 0;
    for i0 in 0..3 {
        cdf.drl_mode[i0][2] = 0;
    }
    for i0 in 0..4 {
        for i1 in 0..5 {
            for i2 in 0..2 {
                for i3 in 0..9 {
                    cdf.eob_extra[i0][i1][i2][i3][2] = 0;
                }
            }
        }
    }
    for i0 in 0..4 {
        for i1 in 0..2 {
            cdf.eob_pt_1024[i0][i1][11] = 0;
        }
    }
    for i0 in 0..4 {
        for i1 in 0..2 {
            for i2 in 0..2 {
                cdf.eob_pt_128[i0][i1][i2][8] = 0;
            }
        }
    }
    for i0 in 0..4 {
        for i1 in 0..2 {
            for i2 in 0..2 {
                cdf.eob_pt_16[i0][i1][i2][5] = 0;
            }
        }
    }
    for i0 in 0..4 {
        for i1 in 0..2 {
            for i2 in 0..2 {
                cdf.eob_pt_256[i0][i1][i2][9] = 0;
            }
        }
    }
    for i0 in 0..4 {
        for i1 in 0..2 {
            for i2 in 0..2 {
                cdf.eob_pt_32[i0][i1][i2][6] = 0;
            }
        }
    }
    for i0 in 0..4 {
        for i1 in 0..2 {
            cdf.eob_pt_512[i0][i1][10] = 0;
        }
    }
    for i0 in 0..4 {
        for i1 in 0..2 {
            for i2 in 0..2 {
                cdf.eob_pt_64[i0][i1][i2][7] = 0;
            }
        }
    }
    for i0 in 0..22 {
        cdf.filter_intra[i0][2] = 0;
    }
    cdf.filter_intra_mode[5] = 0;
    for i0 in 0..3 {
        cdf.inter_intra[i0][2] = 0;
    }
    for i0 in 0..3 {
        cdf.inter_intra_mode[i0][4] = 0;
    }
    for i0 in 0..2 {
        cdf.inter_tx_type_set1[i0][16] = 0;
    }
    cdf.inter_tx_type_set2[12] = 0;
    for i0 in 0..4 {
        cdf.inter_tx_type_set3[i0][2] = 0;
    }
    for i0 in 0..16 {
        cdf.interp_filter[i0][3] = 0;
    }
    for i0 in 0..5 {
        for i1 in 0..5 {
            cdf.intra_frame_y_mode[i0][i1][13] = 0;
        }
    }
    for i0 in 0..2 {
        for i1 in 0..13 {
            cdf.intra_tx_type_set1[i0][i1][7] = 0;
        }
    }
    for i0 in 0..3 {
        for i1 in 0..13 {
            cdf.intra_tx_type_set2[i0][i1][5] = 0;
        }
    }
    cdf.intrabc[2] = 0;
    for i0 in 0..4 {
        cdf.is_inter[i0][2] = 0;
    }
    for i0 in 0..22 {
        cdf.motion_mode[i0][3] = 0;
    }
    for i0 in 0..2 {
        for i1 in 0..10 {
            cdf.mv_bit[i0][i1][2] = 0;
        }
    }
    for i0 in 0..2 {
        cdf.mv_class0_bit[i0][2] = 0;
    }
    for i0 in 0..2 {
        for i1 in 0..2 {
            cdf.mv_class0_fr[i0][i1][4] = 0;
        }
    }
    for i0 in 0..2 {
        cdf.mv_class0_hp[i0][2] = 0;
    }
    for i0 in 0..2 {
        cdf.mv_class[i0][11] = 0;
    }
    for i0 in 0..2 {
        cdf.mv_fr[i0][4] = 0;
    }
    for i0 in 0..2 {
        cdf.mv_hp[i0][2] = 0;
    }
    cdf.mv_joint[4] = 0;
    for i0 in 0..2 {
        cdf.mv_sign[i0][2] = 0;
    }
    for i0 in 0..6 {
        cdf.new_mv[i0][2] = 0;
    }
    for i0 in 0..5 {
        cdf.palette_size_2_uv_color[i0][2] = 0;
    }
    for i0 in 0..5 {
        cdf.palette_size_2_y_color[i0][2] = 0;
    }
    for i0 in 0..5 {
        cdf.palette_size_3_uv_color[i0][3] = 0;
    }
    for i0 in 0..5 {
        cdf.palette_size_3_y_color[i0][3] = 0;
    }
    for i0 in 0..5 {
        cdf.palette_size_4_uv_color[i0][4] = 0;
    }
    for i0 in 0..5 {
        cdf.palette_size_4_y_color[i0][4] = 0;
    }
    for i0 in 0..5 {
        cdf.palette_size_5_uv_color[i0][5] = 0;
    }
    for i0 in 0..5 {
        cdf.palette_size_5_y_color[i0][5] = 0;
    }
    for i0 in 0..5 {
        cdf.palette_size_6_uv_color[i0][6] = 0;
    }
    for i0 in 0..5 {
        cdf.palette_size_6_y_color[i0][6] = 0;
    }
    for i0 in 0..5 {
        cdf.palette_size_7_uv_color[i0][7] = 0;
    }
    for i0 in 0..5 {
        cdf.palette_size_7_y_color[i0][7] = 0;
    }
    for i0 in 0..5 {
        cdf.palette_size_8_uv_color[i0][8] = 0;
    }
    for i0 in 0..5 {
        cdf.palette_size_8_y_color[i0][8] = 0;
    }
    for i0 in 0..2 {
        cdf.palette_uv_mode[i0][2] = 0;
    }
    for i0 in 0..7 {
        cdf.palette_uv_size[i0][7] = 0;
    }
    for i0 in 0..7 {
        for i1 in 0..3 {
            cdf.palette_y_mode[i0][i1][2] = 0;
        }
    }
    for i0 in 0..7 {
        cdf.palette_y_size[i0][7] = 0;
    }
    for i0 in 0..4 {
        cdf.partition_w128[i0][8] = 0;
    }
    for i0 in 0..4 {
        cdf.partition_w16[i0][10] = 0;
    }
    for i0 in 0..4 {
        cdf.partition_w32[i0][10] = 0;
    }
    for i0 in 0..4 {
        cdf.partition_w64[i0][10] = 0;
    }
    for i0 in 0..4 {
        cdf.partition_w8[i0][4] = 0;
    }
    for i0 in 0..6 {
        cdf.ref_mv[i0][2] = 0;
    }
    cdf.restoration_type[3] = 0;
    for i0 in 0..3 {
        cdf.segment_id[i0][8] = 0;
    }
    for i0 in 0..3 {
        cdf.segment_id_predicted[i0][2] = 0;
    }
    for i0 in 0..3 {
        for i1 in 0..6 {
            cdf.single_ref[i0][i1][2] = 0;
        }
    }
    for i0 in 0..3 {
        cdf.skip[i0][2] = 0;
    }
    for i0 in 0..3 {
        cdf.skip_mode[i0][2] = 0;
    }
    for i0 in 0..3 {
        cdf.tx_16x16[i0][3] = 0;
    }
    for i0 in 0..3 {
        cdf.tx_32x32[i0][3] = 0;
    }
    for i0 in 0..3 {
        cdf.tx_64x64[i0][3] = 0;
    }
    for i0 in 0..3 {
        cdf.tx_8x8[i0][2] = 0;
    }
    for i0 in 0..4 {
        for i1 in 0..5 {
            for i2 in 0..13 {
                cdf.txb_skip[i0][i1][i2][2] = 0;
            }
        }
    }
    for i0 in 0..21 {
        cdf.txfm_split[i0][2] = 0;
    }
    for i0 in 0..3 {
        for i1 in 0..3 {
            cdf.uni_comp_ref[i0][i1][2] = 0;
        }
    }
    for i0 in 0..22 {
        cdf.use_obmc[i0][2] = 0;
    }
    cdf.use_sgrproj[2] = 0;
    cdf.use_wiener[2] = 0;
    for i0 in 0..13 {
        cdf.uv_mode_cfl_allowed[i0][14] = 0;
    }
    for i0 in 0..13 {
        cdf.uv_mode_cfl_not_allowed[i0][13] = 0;
    }
    for i0 in 0..22 {
        cdf.wedge_index[i0][16] = 0;
    }
    for i0 in 0..22 {
        cdf.wedge_inter_intra[i0][2] = 0;
    }
    for i0 in 0..4 {
        cdf.y_mode[i0][13] = 0;
    }
    for i0 in 0..2 {
        cdf.zero_mv[i0][2] = 0;
    }
}

/// A decoded frame: the colour planes plus their luma dimensions.
#[derive(Clone)]
pub struct Decoded {
    pub planes: Planes,
    pub width: usize,
    pub height: usize,
}

/// A stored reference frame: post-filter coded-resolution planes plus the
/// per-4x4 motion/segmentation fields and saved CDFs needed by later frames.
#[derive(Clone)]
pub struct RefFrameData {
    pub planes: Planes,
    pub mi_cols: usize,
    pub mi_rows: usize,
    pub frame_width: u32,
    pub frame_height: u32,
    pub upscaled_width: u32,
    pub order_hint: u32,
    pub frame_id: u32,
    pub segment_ids: Vec<u8>,
    pub mv: Vec<[[i32; 2]; 2]>,
    pub ref_frames_mv: Vec<[u8; 2]>,
    /// Motion-field storage (section 7.19): per-4x4 stored ref/MV.
    pub mf_refs: Vec<u8>,
    pub mf_mvs: Vec<[i32; 2]>,
    pub y_modes: Vec<u8>,
    pub comp_groups: Vec<u8>,
    pub compound_idxs: Vec<u8>,
    pub cdfs: CdfContext,
    pub gm_params: [[i32; 6]; TOTAL_REFS_PER_FRAME],
    pub seg_feature_enabled: [[bool; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub seg_feature_data: [[i32; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub plane_strides: [usize; 3],
    pub saved_order_hints: [u32; TOTAL_REFS_PER_FRAME],
    pub frame_type_code: u8,
    pub film_grain: Option<crate::frame::FilmGrainParams>,
    pub render_width: u32,
    pub render_height: u32,
    /// Sample format of `planes`; a frame may only refer to its own format.
    pub color: crate::sequence::ColorConfig,
    pub loop_filter_ref_deltas: [i32; TOTAL_REFS_PER_FRAME],
    pub loop_filter_mode_deltas: [i32; 2],
}

/// The samples motion compensation reads: one stored frame, or the current
/// one for intra block copy.
#[derive(Clone, Copy)]
struct RefPlanes<'r> {
    planes: &'r Planes,
    strides: [usize; 3],
    /// Luma size that sample positions are clamped to.
    width: u32,
    height: u32,
}

impl RefFrameData {
    fn view(&self) -> RefPlanes<'_> {
        RefPlanes {
            planes: &self.planes,
            strides: self.plane_strides,
            width: self.upscaled_width,
            height: self.frame_height,
        }
    }
}

impl<'r> RefPlanes<'r> {
    /// One plane with its stride and its last column and row. The SIMD
    /// kernels read any sample up to those without further checks, so this
    /// is where the plane is proven to hold them.
    fn plane(self, plane: usize, subx: usize, suby: usize) -> (&'r [u16], usize, i64, i64) {
        let width = (self.width as usize + subx) >> subx;
        let height = (self.height as usize + suby) >> suby;
        let (samples, stride) = (&self.planes[plane][..], self.strides[plane]);
        assert!(
            width > 0 && height > 0 && width <= stride && (height - 1) * stride + width <= samples.len(),
            "reference plane is smaller than its frame"
        );
        (samples, stride, width as i64 - 1, height as i64 - 1)
    }
}

const MAG_REF_OFFSET: [[[i32; 2]; 3]; 3] = [
    [[0, 1], [1, 0], [1, 1]],
    [[0, 1], [1, 0], [0, 2]],
    [[0, 1], [1, 0], [2, 0]],
];

/// `count_units_in_frame(unitSize, frameSize)` from section 5.11.39.
fn count_units_in_frame(unit_size: usize, frame_size: usize) -> usize {
    ((frame_size + (unit_size >> 1)) / unit_size).max(1)
}

/// `neg_deinterleave(diff, ref, max)` from section 5.11.26.
fn neg_deinterleave(diff: i32, reference: i32, max: i32) -> i32 {
    if reference == 0 {
        return diff;
    }
    if reference >= max - 1 {
        return max - diff - 1;
    }
    if 2 * reference < max {
        if diff <= 2 * reference {
            if diff & 1 != 0 {
                return reference + ((diff + 1) >> 1);
            }
            return reference - (diff >> 1);
        }
        return diff;
    }
    if diff <= 2 * (max - reference - 1) {
        if diff & 1 != 0 {
            return reference + ((diff + 1) >> 1);
        }
        return reference - (diff >> 1);
    }
    max - (diff + 1)
}

/// `Round2` on i64 (the SGRProj box filter accumulates beyond i32 range).
fn round2_i64(x: i64, n: u32) -> i64 {
    if n == 0 {
        x
    } else {
        (x + (1i64 << (n - 1))) >> n
    }
}

/// Wiener coefficient process (section 7.17.5): expand 3 taps to a symmetric
/// 7-tap filter with unit DC gain.
fn wiener_coeffs(coeff: [i32; 3]) -> [i32; 7] {
    let mut filter = [0i32; 7];
    filter[3] = 128;
    for i in 0..3 {
        filter[i] = coeff[i];
        filter[6 - i] = coeff[i];
        filter[3] -= 2 * coeff[i];
    }
    filter
}

pub struct TileDecoder<'a> {
    seq: SequenceHeader,
    hdr: FrameHeader,
    cdf: CdfContext,
    frame_cdf: Box<CdfContext>,
    motion_field: Vec<i32>,
    sd: SymbolDecoder<'a>,
    planes: Planes,
    /// Luma stride after superres upscaling (None before upscaling).
    upscaled_stride: Option<usize>,
    /// Reusable dequant/residual scratch for the inverse transform.
    dq_scratch: [[i32; 64]; 64],
    res_scratch: [[i32; 64]; 64],

    mi_cols: usize,
    mi_rows: usize,
    mi_col_start: usize,
    mi_col_end: usize,
    mi_row_start: usize,
    mi_row_end: usize,
    sb_size4: usize,

    // Per-4x4-block state.
    y_modes: Vec<u8>,
    uv_modes: Vec<u8>,
    mi_sizes: Vec<u8>,
    segment_ids: Vec<u8>,
    /// Per-4x4 motion field (`Mv`, `RefFrames`, `CompGroupIdxs`,
    /// `CompoundIdxs`), indexed by mi index.
    mv: Vec<[[i32; 2]; 2]>,
    ref_frames_mv: Vec<[u8; 2]>,
    comp_groups: Vec<u8>,
    compound_idxs: Vec<u8>,
    interp_filters_mv: Vec<[u8; 2]>,
    prev_segment_ids: Vec<u8>,
    ref_frame: [u8; 2],
    mv_cur: [[i32; 2]; 2],
    interp_cur: [u8; 2],
    comp_group_idx: u8,
    compound_idx: u8,
    above_ref_frame: [u8; 2],
    left_ref_frame: [u8; 2],
    ref_sign_bias: [bool; 8],
    use_intrabc: bool,
    inter_scratch: Vec<i32>,
    pred_scratch: Vec<i32>,
    pred_scratch2: Vec<i32>,
    obmc_scratch: Vec<u16>,
    is_compound: bool,
    motion_mode: u8,
    compound_type: u8,
    interintra_mode: u8,
    wedge_interintra: bool,
    wedge_index: u8,
    wedge_sign: bool,
    mask_type: u8,
    interintra: bool,
    /// Reference frames by buffer slot (only slots this frame references).
    refs: Vec<Option<std::sync::Arc<RefFrameData>> >,
    skips: Vec<u8>,
    is_inters: Vec<u8>,
    skip_modes: Vec<u8>,
    tx_sizes: Vec<u8>,
    inter_tx_sizes: Vec<u8>,
    palette_sizes_y: Vec<u8>,
    palette_sizes_uv: Vec<u8>,
    /// Per-4x4-cell palette colors for the cache merge (`PaletteColors`).
    pal_colors_y_cell: Vec<[u16; 8]>,
    pal_colors_u_cell: Vec<[u16; 8]>,
    cdef_idx: Vec<i8>,
    tx_types: Vec<u8>,
    /// Per-4x4-block loop-filter delta values (`DeltaLFs`).
    delta_lfs: Vec<[i8; FRAME_LF_COUNT]>,
    /// Per-plane transform size at 4x4 granularity (`LoopfilterTxSizes`).
    lf_tx_sizes: [Vec<u8>; 3],
    /// Per-unit loop restoration state (`LrType`, `LrWiener`, `LrSgrSet`,
    /// `LrSgrXqd`), indexed by unit row * unit cols + unit col.
    lr_types: [Vec<u8>; 3],
    lr_wiener: [Vec<[[i32; 3]; 2]>; 3],
    lr_sgr_set: [Vec<u8>; 3],
    lr_sgr_xqd: [Vec<[i32; 2]>; 3],
    /// Reference predictors, reset at each tile (`decode_tile`).
    ref_lr_wiener: [[[i32; 3]; 2]; 3],
    ref_sgr_xqd: [[i32; 2]; 3],

    // Context arrays.
    above_level: [Vec<i32>; 3],
    above_dc: [Vec<i32>; 3],
    above_seg_pred: Vec<i32>,
    left_level: [Vec<i32>; 3],
    left_dc: [Vec<i32>; 3],
    left_seg_pred: Vec<i32>,

    block_decoded: [Vec<Vec<u8>>; 3],

    // Current block.
    mi_row: usize,
    mi_col: usize,
    mi_size: usize,
    has_chroma: bool,
    avail_u: bool,
    avail_l: bool,
    avail_u_chroma: bool,
    avail_l_chroma: bool,
    is_inter: bool,
    skip: bool,
    skip_mode: bool,
    segment_id: usize,
    lossless: bool,
    y_mode: usize,
    uv_mode: usize,
    angle_delta_y: i32,
    angle_delta_uv: i32,
    use_filter_intra: bool,
    filter_intra_mode: usize,
    palette_size_y: usize,
    palette_size_uv: usize,
    palette_colors_y: [i32; 8],
    palette_colors_u: [i32; 8],
    palette_colors_v: [i32; 8],
    color_map_y: Vec<u8>,
    color_map_uv: Vec<u8>,
    tx_size: usize,
    plane_tx_type: usize,
    read_deltas: bool,
    current_qindex: i32,
    delta_lf: [i32; FRAME_LF_COUNT],
    quant: Vec<i32>,
    cfl_alpha_u: i32,
    cfl_alpha_v: i32,
    max_luma_w: usize,
    max_luma_h: usize,
}

const FRAME_LF_COUNT: usize = 4;

#[derive(Clone, Copy)]
struct MvStack {
    mvs: [[[i32; 2]; 2]; MAX_REF_MV_STACK_SIZE],
    weights: [i32; MAX_REF_MV_STACK_SIZE],
    found: usize,
    new_mv_count: i32,
    global_mvs: [[i32; 2]; 2],
    new_mv_ctx: usize,
    ref_mv_ctx: usize,
    zero_mv_ctx: usize,
    drl_ctx: [usize; MAX_REF_MV_STACK_SIZE],
}

impl Default for MvStack {
    fn default() -> Self {
        Self {
            mvs: [[[0; 2]; 2]; MAX_REF_MV_STACK_SIZE],
            weights: [0; MAX_REF_MV_STACK_SIZE],
            found: 0,
            new_mv_count: 0,
            global_mvs: [[0; 2]; 2],
            new_mv_ctx: 0,
            ref_mv_ctx: 0,
            zero_mv_ctx: 0,
            drl_ctx: [0; MAX_REF_MV_STACK_SIZE],
        }
    }
}

fn sort_mv_stack(st: &mut MvStack, start: usize, end_in: usize) {
    let mut end = end_in;
    while end > start {
        let mut new_end = start;
        for idx in (start + 1)..end {
            if st.weights[idx - 1] < st.weights[idx] {
                st.weights.swap(idx - 1, idx);
                st.mvs.swap(idx - 1, idx);
                new_end = idx;
            }
        }
        end = new_end;
    }
}

fn round2_signed_i64(x: i64, n: u32) -> i64 {
    if n == 0 {
        x
    } else if x < 0 {
        -(((-x) + (1i64 << (n - 1))) >> n)
    } else {
        (x + (1i64 << (n - 1))) >> n
    }
}

/// `get_mv_projection()` (section 7.9.3).
fn get_mv_projection(mv: [i32; 2], numerator: i32, denominator: i32) -> [i32; 2] {
    let clipped_den = denominator.min(crate::constants::MAX_FRAME_DISTANCE);
    let clipped_num = clip3(
        -crate::constants::MAX_FRAME_DISTANCE,
        crate::constants::MAX_FRAME_DISTANCE,
        numerator,
    );
    let mult = if clipped_den >= 0 {
        DIV_MULT[clipped_den as usize]
    } else {
        0
    };
    let mut out = [0i32; 2];
    for i in 0..2 {
        let scaled = round2_signed_i64(mv[i] as i64 * clipped_num as i64 * mult as i64, 14);
        out[i] = clip3(-16383, 16383, scaled as i32);
    }
    out
}

/// `project()` helper of the get-block-position process (section 7.9.4).
fn project_pos(
    v8: i32,
    delta: i32,
    dst_sign: i32,
    max8: i32,
    max_off8: i32,
    valid: &mut bool,
) -> i32 {
    let base8 = (v8 >> 3) << 3;
    let offset8 = if delta >= 0 {
        delta >> (3 + 1 + 2)
    } else {
        -((-delta) >> (3 + 1 + 2))
    };
    let v = v8 + dst_sign * offset8;
    if v < 0 || v >= max8 || v < base8 - max_off8 || v >= base8 + 8 + max_off8 {
        *valid = false;
    }
    v
}

/// Motion field estimation + projection processes (sections 7.9.1/7.9.2).
/// Returns the flat MotionFieldMvs array indexed by
/// ((ref * h8) + y8) * w8 * 2 + (x8 * 2) + comp, sentinel-filled.
fn estimate_motion_field(
    hdr: &FrameHeader,
    refs: &[Option<std::sync::Arc<RefFrameData>>],
    bits: u32,
) -> Vec<i32> {
    let w8 = (hdr.mi_cols >> 1) as i32;
    let h8 = (hdr.mi_rows >> 1) as i32;
    let mut field =
        vec![-32768i32; TOTAL_REFS_PER_FRAME * (h8.max(0) as usize) * (w8.max(0) as usize) * 2];
    if w8 <= 0 || h8 <= 0 {
        return field;
    }
    let mut order_hints = [0u32; TOTAL_REFS_PER_FRAME];
    for slot in LAST_FRAME..=ALTREF_FRAME {
        let buf = hdr.ref_frame_idx[(slot - LAST_FRAME) as usize] as usize;
        order_hints[slot as usize] = refs
            .get(buf)
            .and_then(|o| o.as_ref())
            .map(|r| r.order_hint)
            .unwrap_or(0);
    }
    let rel = |a: u32, b: u32| crate::frame::get_relative_dist(a, b, bits);
    let project = |src: u8, dst_sign: i32, field: &mut [i32]| -> bool {
        let src_idx = hdr.ref_frame_idx[(src - LAST_FRAME) as usize] as usize;
        let Some(src_ref) = refs.get(src_idx).and_then(|o| o.as_ref()) else {
            return false;
        };
        if src_ref.mi_cols != hdr.mi_cols
            || src_ref.mi_rows != hdr.mi_rows
            || src_ref.frame_type_code == KEY_FRAME
            || src_ref.frame_type_code == INTRA_ONLY_FRAME
        {
            return false;
        }
        for y8 in 0..h8 {
            for x8 in 0..w8 {
                let row = 2 * y8 + 1;
                let col = 2 * x8 + 1;
                let idx = (row as usize) * hdr.mi_cols + col as usize;
                let src_ref_frame = src_ref.mf_refs[idx];
                if src_ref_frame <= INTRA_FRAME || src_ref_frame == NONE_REF_FRAME {
                    continue;
                }
                let ref_to_cur = rel(order_hints[src as usize], hdr.order_hint);
                let ref_offset = rel(
                    order_hints[src as usize],
                    src_ref.saved_order_hints[src_ref_frame as usize],
                );
                let pos_valid0 = ref_to_cur.abs() <= MAX_FRAME_DISTANCE
                    && ref_offset.abs() <= MAX_FRAME_DISTANCE
                    && ref_offset > 0;
                if !pos_valid0 {
                    continue;
                }
                let mv = src_ref.mf_mvs[idx];
                let proj_mv = get_mv_projection(mv, ref_to_cur * dst_sign, ref_offset);
                let mut valid = true;
                let pos_y = project_pos(
                    y8,
                    proj_mv[0],
                    dst_sign,
                    hdr.mi_rows as i32 >> 1,
                    MAX_OFFSET_HEIGHT,
                    &mut valid,
                );
                let pos_x = project_pos(
                    x8,
                    proj_mv[1],
                    dst_sign,
                    hdr.mi_cols as i32 >> 1,
                    MAX_OFFSET_WIDTH,
                    &mut valid,
                );
                if !valid {
                    continue;
                }
                for dst in LAST_FRAME..=ALTREF_FRAME {
                    let ref_to_dst = rel(hdr.order_hint, order_hints[dst as usize]);
                    let proj2 = get_mv_projection(mv, ref_to_dst, ref_offset);
                    let fi = (((dst as usize) * (h8 as usize) + pos_y as usize) * (w8 as usize)
                        + pos_x as usize)
                        * 2;
                    field[fi] = proj2[0];
                    field[fi + 1] = proj2[1];
                }
            }
        }
        true
    };
    let last_idx = hdr.ref_frame_idx[0] as usize;
    let last_alt_hint = refs
        .get(last_idx)
        .and_then(|o| o.as_ref())
        .map(|r| r.saved_order_hints[ALTREF_FRAME as usize])
        .unwrap_or(0);
    let use_last = last_alt_hint != order_hints[GOLDEN_FRAME as usize];
    if use_last {
        let _ = project(LAST_FRAME, -1, &mut field);
    }
    let mut ref_stamp = MFMV_STACK_SIZE - 2;
    if rel(order_hints[BWDREF_FRAME as usize], hdr.order_hint) > 0 {
        if project(BWDREF_FRAME, 1, &mut field) {
            ref_stamp -= 1;
        }
    }
    if rel(order_hints[ALTREF2_FRAME as usize], hdr.order_hint) > 0 {
        if project(ALTREF2_FRAME, 1, &mut field) {
            ref_stamp -= 1;
        }
    }
    if rel(order_hints[ALTREF_FRAME as usize], hdr.order_hint) > 0 && ref_stamp >= 0 {
        if project(ALTREF_FRAME, 1, &mut field) {
            ref_stamp -= 1;
        }
    }
    if ref_stamp >= 0 {
        let _ = project(LAST2_FRAME, -1, &mut field);
    }
    field
}

/// Copy a rectangular region (in cell coordinates with the given row
/// stride) from one per-cell array into another.
fn copy_rect<T: Copy>(
    dst: &mut [T],
    src: &[T],
    cols: usize,
    c0: usize,
    c1: usize,
    r0: usize,
    r1: usize,
) {
    for r in r0..r1 {
        let base = r * cols;
        dst[base + c0..base + c1].copy_from_slice(&src[base + c0..base + c1]);
    }
}

/// A block predicted by intra block copy, with all in units of four samples.
struct BlockCopy {
    row: usize,
    col: usize,
    size: usize,
    /// Whether the block has chroma that is subsampled.
    chroma_x: bool,
    chroma_y: bool,
    /// The tile.
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    sb128: bool,
}

impl BlockCopy {
    /// Whether the source lies in the part of the tile that is decoded and
    /// far enough behind (the second half of `is_mv_valid()`).
    fn allows(&self, mv: [i32; 2]) -> bool {
        // INTRABC_DELAY_SB64: distance in 64x64 blocks.
        const DELAY: i32 = 4;
        if mv[0] & 7 != 0 || mv[1] & 7 != 0 {
            return false;
        }
        let scale = |v: usize| (v * MI_SIZE) as i32;
        let (w, h) = (block_w(self.size) as i32, block_h(self.size) as i32);
        let (mut top, mut left) = (scale(self.row) + (mv[0] >> 3), scale(self.col) + (mv[1] >> 3));
        let (bottom, right) = (top + h, left + w);
        if w < 8 && self.chroma_x {
            left -= 4;
        }
        if h < 8 && self.chroma_y {
            top -= 4;
        }
        if top < scale(self.rows.start)
            || left < scale(self.cols.start)
            || bottom > scale(self.rows.end)
            || right > scale(self.cols.end)
        {
            return false;
        }
        let sb_shift = 6 + self.sb128 as u32;
        let (row, col) = (scale(self.row) >> sb_shift, scale(self.col) >> 6);
        let (from_row, from_col) = ((bottom - 1) >> sb_shift, (right - 1) >> 6);
        let per_row = ((self.cols.len() as i32 - 1) >> 4) + 1;
        if from_row * per_row + from_col >= row * per_row + col - DELAY {
            return false;
        }
        let gradient = 1 + DELAY + self.sb128 as i32;
        from_row <= row && from_col < col - DELAY + gradient * (row - from_row)
    }
}

impl<'a> TileDecoder<'a> {
    pub fn new(
        seq: &SequenceHeader,
        hdr: &FrameHeader,
        tile_data: &'a [u8],
        mi_col_start: usize,
        mi_col_end: usize,
        mi_row_start: usize,
        mi_row_end: usize,
        refs: Vec<Option<std::sync::Arc<RefFrameData>>>,
    ) -> Result<Self> {
        let mi_cols = hdr.mi_cols;
        let mi_rows = hdr.mi_rows;
        let n = mi_cols * mi_rows;
        let sb_size4 = if seq.use_128x128_superblock { 32 } else { 16 };
        let bd = sb_size4 + 2;
        let mut block_decoded: [Vec<Vec<u8>>; 3] = [vec![], vec![], vec![]];
        for p in 0..3 {
            block_decoded[p] = vec![vec![0u8; bd]; bd];
        }
        // A transform block that starts inside the frame is predicted and
        // reconstructed whole, and chroma from luma reads the part outside
        // (section 7.11.5), so planes extend to whole 64x64 blocks.
        let luma_w = (mi_cols * MI_SIZE).next_multiple_of(64);
        let luma_h = (mi_rows * MI_SIZE).next_multiple_of(64);
        let subx = if seq.color.subsampling_x { 1 } else { 0 };
        let suby = if seq.color.subsampling_y { 1 } else { 0 };
        let chroma_w = luma_w >> subx;
        let chroma_h = luma_h >> suby;
        let lf_w = mi_cols >> subx;
        let lf_h = mi_rows >> suby;
        let mut sd = SymbolDecoder::new(tile_data)?;
        sd.disable_cdf_update = hdr.disable_cdf_update;
        // Loop restoration unit grids (section 5.11.39).
        let mut lr_types: [Vec<u8>; 3] = [vec![], vec![], vec![]];
        let mut lr_wiener: [Vec<[[i32; 3]; 2]>; 3] = [vec![], vec![], vec![]];
        let mut lr_sgr_set: [Vec<u8>; 3] = [vec![], vec![], vec![]];
        let mut lr_sgr_xqd: [Vec<[i32; 2]>; 3] = [vec![], vec![], vec![]];
        for p in 0..3 {
            let (psx, psy) = if p > 0 { (subx, suby) } else { (0, 0) };
            let unit = hdr.loop_restoration_size[p].max(1);
            let display_w = if hdr.use_superres {
                hdr.upscaled_width as usize
            } else {
                hdr.frame_width as usize
            };
            let pw = (display_w + (1 << psx) - 1) >> psx;
            let ph = (hdr.frame_height as usize + (1 << psy) - 1) >> psy;
            let units = count_units_in_frame(unit, pw) * count_units_in_frame(unit, ph);
            lr_types[p] = vec![0; units];
            lr_wiener[p] = vec![[[0; 3]; 2]; units];
            lr_sgr_set[p] = vec![0; units];
            lr_sgr_xqd[p] = vec![[0; 2]; units];
        }
        let prev_segment_ids = if hdr.primary_ref_frame != PRIMARY_REF_NONE {
            let buf = hdr.ref_frame_idx[hdr.primary_ref_frame as usize] as usize;
            // load_previous_segment_ids()
            refs.get(buf)
                .and_then(|o| o.as_ref())
                .filter(|r| {
                    hdr.segmentation_enabled && r.mi_cols == mi_cols && r.mi_rows == mi_rows
                })
                .map(|r| r.segment_ids.clone())
                .unwrap_or_else(|| vec![0; n])
        } else {
            vec![0; n]
        };
        let mut ref_sign_bias = [false; 8];
        for slot in LAST_FRAME..=ALTREF_FRAME {
            let buf = hdr.ref_frame_idx[(slot - LAST_FRAME) as usize] as usize;
            let hint = refs
                .get(buf)
                .and_then(|o| o.as_ref())
                .map(|r| r.order_hint)
                .unwrap_or(0);
            ref_sign_bias[slot as usize] = crate::frame::get_relative_dist(
                hint,
                hdr.order_hint,
                seq.order_hint_bits as u32,
            ) > 0;
        }
        // Section 5.11: when primary_ref_frame is set, the frame CDFs are
        // loaded from the saved context of that reference buffer (with
        // adaptation counts reset); otherwise the defaults are used.
        let initial_cdf = if hdr.primary_ref_frame != PRIMARY_REF_NONE {
            let buf = hdr.ref_frame_idx[hdr.primary_ref_frame as usize] as usize;
            refs.get(buf)
                .and_then(|o| o.as_ref())
                .map(|r| {
                    let mut c = r.cdfs.clone();
                    reset_cdf_counts(&mut c);
                    c
                })
                .unwrap_or_default()
        } else {
            let mut c = CdfContext::default();
            c.init_coeff_cdfs(hdr.base_q_idx);
            c
        };
        let motion_field = if hdr.use_ref_frame_mvs {
            estimate_motion_field(hdr, &refs, seq.order_hint_bits as u32)
        } else {
            Vec::new()
        };
        Ok(Self {
            seq: seq.clone(),
            hdr: hdr.clone(),
            cdf: initial_cdf.clone(),
            frame_cdf: Box::new(initial_cdf),
            motion_field,
            sd,
            planes: [
                vec![0u16; luma_w * luma_h],
                vec![0u16; chroma_w * chroma_h],
                vec![0u16; chroma_w * chroma_h],
            ],
            upscaled_stride: None,
            dq_scratch: [[0; 64]; 64],
            res_scratch: [[0; 64]; 64],
            mi_cols,
            mi_rows,
            mi_col_start,
            mi_col_end,
            mi_row_start,
            mi_row_end,
            sb_size4,
            y_modes: vec![0; n],
            uv_modes: vec![0; n],
            mi_sizes: vec![0; n],
            segment_ids: vec![0; n],
            mv: vec![[[0; 2]; 2]; n],
            ref_frames_mv: vec![[INTRA_FRAME, NONE_REF_FRAME]; n],
            comp_groups: vec![0; n],
            compound_idxs: vec![1; n],
            refs,
            interp_filters_mv: vec![[0; 2]; n],
            prev_segment_ids,
            ref_frame: [INTRA_FRAME, NONE_REF_FRAME],
            mv_cur: [[0; 2]; 2],
            interp_cur: [0; 2],
            comp_group_idx: 0,
            compound_idx: 1,
            above_ref_frame: [INTRA_FRAME, NONE_REF_FRAME],
            left_ref_frame: [INTRA_FRAME, NONE_REF_FRAME],
            ref_sign_bias,
            use_intrabc: false,
            inter_scratch: Vec::new(),
            pred_scratch: Vec::new(),
            pred_scratch2: Vec::new(),
            obmc_scratch: Vec::new(),
            is_compound: false,
            motion_mode: 0,
            compound_type: COMPOUND_AVERAGE,
            wedge_index: 0,
            wedge_sign: false,
            mask_type: 0,
            interintra: false,
            interintra_mode: 0,
            wedge_interintra: false,
            skips: vec![0; n],
            is_inters: vec![0; n],
            skip_modes: vec![0; n],
            tx_sizes: vec![0; n],
            inter_tx_sizes: vec![0; n],
            palette_sizes_y: vec![0; n],
            palette_sizes_uv: vec![0; n],
            pal_colors_y_cell: vec![[0u16; 8]; n],
            pal_colors_u_cell: vec![[0u16; 8]; n],
            cdef_idx: vec![-1; n],
            tx_types: vec![0; n],
            delta_lfs: vec![[0; FRAME_LF_COUNT]; n],
            lf_tx_sizes: [
                vec![0; mi_cols * mi_rows],
                vec![0; lf_w * lf_h],
                vec![0; lf_w * lf_h],
            ],
            lr_types,
            lr_wiener,
            lr_sgr_set,
            lr_sgr_xqd,
            ref_lr_wiener: [[WIENER_TAPS_MID; 2]; 3],
            ref_sgr_xqd: [SGRPROJ_XQD_MID; 3],
            above_level: [vec![0; mi_cols], vec![0; mi_cols], vec![0; mi_cols]],
            above_dc: [vec![0; mi_cols], vec![0; mi_cols], vec![0; mi_cols]],
            above_seg_pred: vec![0; mi_cols],
            left_level: [vec![0; mi_rows], vec![0; mi_rows], vec![0; mi_rows]],
            left_dc: [vec![0; mi_rows], vec![0; mi_rows], vec![0; mi_rows]],
            left_seg_pred: vec![0; mi_rows],
            block_decoded,
            mi_row: 0,
            mi_col: 0,
            mi_size: BLOCK_4X4,
            has_chroma: false,
            avail_u: false,
            avail_l: false,
            avail_u_chroma: false,
            avail_l_chroma: false,
            is_inter: false,
            skip: false,
            skip_mode: false,
            segment_id: 0,
            lossless: false,
            y_mode: DC_PRED,
            uv_mode: DC_PRED,
            angle_delta_y: 0,
            angle_delta_uv: 0,
            use_filter_intra: false,
            filter_intra_mode: 0,
            palette_size_y: 0,
            palette_size_uv: 0,
            palette_colors_y: [0; 8],
            palette_colors_u: [0; 8],
            palette_colors_v: [0; 8],
            color_map_y: vec![0; 64 * 64],
            color_map_uv: vec![0; 64 * 64],
            tx_size: TX_4X4,
            plane_tx_type: DCT_DCT,
            read_deltas: false,
            current_qindex: hdr.base_q_idx as i32,
            delta_lf: [0; FRAME_LF_COUNT],
            quant: vec![0; 1024],
            cfl_alpha_u: 0,
            cfl_alpha_v: 0,
            max_luma_w: 0,
            max_luma_h: 0,
        })
    }

    fn bit_depth(&self) -> u8 {
        self.seq.color.bit_depth
    }

    fn subsampling_x(&self) -> bool {
        self.seq.color.subsampling_x
    }

    fn subsampling_y(&self) -> bool {
        self.seq.color.subsampling_y
    }

    fn num_planes(&self) -> usize {
        self.seq.color.num_planes
    }

    pub(crate) fn plane_stride(&self, plane: usize) -> usize {
        let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
        if let Some(w) = self.upscaled_stride {
            (w + subx) >> subx
        } else {
            (self.mi_cols * MI_SIZE).next_multiple_of(64) >> subx
        }
    }

    fn is_inside(&self, r: i32, c: i32) -> bool {
        c >= self.mi_col_start as i32
            && c < self.mi_col_end as i32
            && r >= self.mi_row_start as i32
            && r < self.mi_row_end as i32
    }

    fn clip1(&self, x: i32) -> i32 {
        clip3(0, (1 << self.bit_depth()) - 1, x)
    }

    // ---- context clearing -------------------------------------------------

    fn clear_above_context(&mut self) {
        for p in 0..3 {
            for i in 0..self.mi_cols {
                self.above_level[p][i] = 0;
                self.above_dc[p][i] = 0;
            }
        }
        for i in 0..self.mi_cols {
            self.above_seg_pred[i] = 0;
        }
    }

    fn clear_left_context(&mut self) {
        for p in 0..3 {
            for i in 0..self.mi_rows {
                self.left_level[p][i] = 0;
                self.left_dc[p][i] = 0;
            }
        }
        for i in 0..self.mi_rows {
            self.left_seg_pred[i] = 0;
        }
    }

    fn clear_block_decoded_flags(&mut self, r: usize, c: usize) {
        let sb = self.sb_size4;
        for plane in 0..self.num_planes() {
            let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
            let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
            let sb_width4 = (self.mi_col_end - c) >> subx;
            let sb_height4 = (self.mi_row_end - r) >> suby;
            for y in -1i32..=(sb >> suby) as i32 {
                for x in -1i32..=(sb >> subx) as i32 {
                    let v = if y < 0 && (x as usize) < sb_width4 {
                        1
                    } else if x < 0 && (y as usize) < sb_height4 {
                        1
                    } else {
                        0
                    };
                    self.block_decoded[plane][(y + 1) as usize][(x + 1) as usize] = v;
                }
            }
            self.block_decoded[plane][(sb >> suby) + 1][0] = 0;
        }
    }

    /// `reset_block_context(bw4, bh4)`. A block may extend past the frame
    /// edge; contexts out there are never read, so none are kept for them.
    fn reset_block_context(&mut self, bw4: usize, bh4: usize) {
        for plane in 0..self.num_planes() {
            if plane > 0 && !self.has_chroma {
                continue;
            }
            let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
            let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
            let col_end = ((self.mi_col + bw4) >> subx).min(self.above_level[plane].len());
            let row_end = ((self.mi_row + bh4) >> suby).min(self.left_level[plane].len());
            let cols = (self.mi_col >> subx)..col_end;
            let rows = (self.mi_row >> suby)..row_end;
            self.above_level[plane][cols.clone()].fill(0);
            self.above_dc[plane][cols].fill(0);
            self.left_level[plane][rows.clone()].fill(0);
            self.left_dc[plane][rows].fill(0);
        }
    }

    // ---- tile / superblock ------------------------------------------------

    /// Merge one tile's decoded state (planes and per-cell/unit arrays for
    /// the tile rectangle) into this decoder. Used after parallel tile
    /// decoding; tiles are independent per the spec, so each region was
    /// written only by its owning tile decoder.
    pub fn merge_tile(
        &mut self,
        other: &TileDecoder<'_>,
        mc0: usize,
        mc1: usize,
        mr0: usize,
        mr1: usize,
    ) {
        for p in 0..3 {
            let subx = if p > 0 && self.subsampling_x() { 1 } else { 0 };
            let suby = if p > 0 && self.subsampling_y() { 1 } else { 0 };
            let stride = self.plane_stride(p);
            let (x0, x1) = ((mc0 * MI_SIZE) >> subx, (mc1 * MI_SIZE) >> subx);
            let (y0, y1) = ((mr0 * MI_SIZE) >> suby, (mr1 * MI_SIZE) >> suby);
            for yy in y0..y1 {
                self.planes[p][yy * stride + x0..yy * stride + x1]
                    .copy_from_slice(&other.planes[p][yy * stride + x0..yy * stride + x1]);
            }
            let lf_w = self.mi_cols >> subx;
            copy_rect(
                &mut self.lf_tx_sizes[p],
                &other.lf_tx_sizes[p],
                lf_w,
                mc0 >> subx,
                mc1 >> subx,
                mr0 >> suby,
                mr1 >> suby,
            );
        }
        let cols = self.mi_cols;
        copy_rect(&mut self.y_modes, &other.y_modes, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.uv_modes, &other.uv_modes, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.mi_sizes, &other.mi_sizes, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.segment_ids, &other.segment_ids, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.mv, &other.mv, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.ref_frames_mv, &other.ref_frames_mv, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.comp_groups, &other.comp_groups, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.compound_idxs, &other.compound_idxs, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.interp_filters_mv, &other.interp_filters_mv, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.skips, &other.skips, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.is_inters, &other.is_inters, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.skip_modes, &other.skip_modes, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.tx_sizes, &other.tx_sizes, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.inter_tx_sizes, &other.inter_tx_sizes, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.palette_sizes_y, &other.palette_sizes_y, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.palette_sizes_uv, &other.palette_sizes_uv, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.pal_colors_y_cell, &other.pal_colors_y_cell, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.pal_colors_u_cell, &other.pal_colors_u_cell, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.delta_lfs, &other.delta_lfs, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.tx_types, &other.tx_types, cols, mc0, mc1, mr0, mr1);
        copy_rect(&mut self.cdef_idx, &other.cdef_idx, cols, mc0, mc1, mr0, mr1);
        // Loop-restoration units: take the first tile (raster order) that
        // actually read each unit; straddling units carry identical params
        // in every tile that read them.
        for p in 0..3 {
            for idx in 0..self.lr_types[p].len() {
                let src_type = other.lr_types[p][idx];
                if self.lr_types[p][idx] == RESTORE_NONE && src_type != RESTORE_NONE {
                    self.lr_types[p][idx] = src_type;
                    self.lr_wiener[p][idx] = other.lr_wiener[p][idx];
                    self.lr_sgr_set[p][idx] = other.lr_sgr_set[p][idx];
                    self.lr_sgr_xqd[p][idx] = other.lr_sgr_xqd[p][idx];
                }
            }
        }
    }

    pub fn decode_tile(&mut self) -> Result<()> {
        self.clear_above_context();
        self.current_qindex = self.hdr.base_q_idx as i32;
        for p in 0..3 {
            for pass in 0..2 {
                self.ref_sgr_xqd[p][pass] = SGRPROJ_XQD_MID[pass];
                self.ref_lr_wiener[p][pass] = WIENER_TAPS_MID;
            }
        }
        for d in self.delta_lf.iter_mut() {
            *d = 0;
        }
        let sb = self.sb_size4;
        let mut r = self.mi_row_start;
        while r < self.mi_row_end {
            self.clear_left_context();
            let mut c = self.mi_col_start;
            while c < self.mi_col_end {
                self.read_deltas = self.hdr.delta_q_present;
                self.clear_cdef(r, c);
                self.clear_block_decoded_flags(r, c);
                self.read_lr(r, c);
                self.decode_partition(r, c, if sb == 32 { BLOCK_128X128 } else { BLOCK_64X64 })?;
                c += sb;
            }
            r += sb;
        }
        Ok(())
    }

    /// `clear_cdef(r, c)`, for the 64x64 blocks that lie in the frame.
    fn clear_cdef(&mut self, r: usize, c: usize) {
        for row in (r..(r + self.sb_size4).min(self.mi_rows)).step_by(16) {
            for col in (c..(c + self.sb_size4).min(self.mi_cols)).step_by(16) {
                self.cdef_idx[row * self.mi_cols + col] = -1;
            }
        }
    }

    /// `read_lr(r, c, bSize)`: loop restoration units for this superblock.
    fn read_lr(&mut self, r: usize, c: usize) {
        // `allow_intrabc` is false on the intra path implemented here.
        let sb = self.sb_size4;
        for plane in 0..self.num_planes() {
            if self.hdr.frame_restoration_type[plane] == RESTORE_NONE {
                continue;
            }
            let (subx, suby) = if plane > 0 {
                (self.subsampling_x() as usize, self.subsampling_y() as usize)
            } else {
                (0, 0)
            };
            let unit_size = self.hdr.loop_restoration_size[plane].max(1);
            let display_w = if self.hdr.use_superres {
                self.hdr.upscaled_width as usize
            } else {
                self.hdr.frame_width as usize
            };
            let pw = (display_w + (1 << subx) - 1) >> subx;
            let ph = (self.hdr.frame_height as usize + (1 << suby) - 1) >> suby;
            let unit_rows = count_units_in_frame(unit_size, ph);
            let unit_cols = count_units_in_frame(unit_size, pw);
            let unit_row_start = (r * (MI_SIZE >> suby) + unit_size - 1) / unit_size;
            let unit_row_end = ((r + sb) * (MI_SIZE >> suby) + unit_size - 1) / unit_size;
            let (numerator, denominator) = if self.hdr.use_superres {
                (
                    (MI_SIZE >> subx) * self.hdr.superres_denom as usize,
                    unit_size * SUPERRES_NUM as usize,
                )
            } else {
                (MI_SIZE >> subx, unit_size)
            };
            let unit_col_start = (c * numerator + denominator - 1) / denominator;
            let unit_col_end = ((c + sb) * numerator + denominator - 1) / denominator;
            for unit_row in unit_row_start..unit_row_end.min(unit_rows) {
                for unit_col in unit_col_start..unit_col_end.min(unit_cols) {
                    self.read_lr_unit(plane, unit_row, unit_col, unit_cols);
                }
            }
        }
    }

    fn read_lr_unit(&mut self, plane: usize, unit_row: usize, unit_col: usize, unit_cols: usize) {
        let idx = unit_row * unit_cols + unit_col;
        let frame_type = self.hdr.frame_restoration_type[plane];
        let restoration_type = match frame_type {
            RESTORE_WIENER => {
                if self.sd.read_symbol(&mut self.cdf.use_wiener) != 0 {
                    RESTORE_WIENER
                } else {
                    RESTORE_NONE
                }
            }
            RESTORE_SGRPROJ => {
                if self.sd.read_symbol(&mut self.cdf.use_sgrproj) != 0 {
                    RESTORE_SGRPROJ
                } else {
                    RESTORE_NONE
                }
            }
            _ => self.sd.read_symbol(&mut self.cdf.restoration_type),
        };
        self.lr_types[plane][idx] = restoration_type;
        if restoration_type == RESTORE_WIENER {
            for pass in 0..2 {
                if plane > 0 {
                    self.lr_wiener[plane][idx][pass][0] = 0;
                }
                let first = if plane > 0 { 1 } else { 0 };
                for j in first..WIENER_COEFFS {
                    let v = self.sd.decode_signed_subexp_with_ref_bool(
                        WIENER_TAPS_MIN[j],
                        WIENER_TAPS_MAX[j] + 1,
                        WIENER_TAPS_K[j],
                        self.ref_lr_wiener[plane][pass][j],
                    );
                    self.lr_wiener[plane][idx][pass][j] = v;
                    self.ref_lr_wiener[plane][pass][j] = v;
                }
            }
        } else if restoration_type == RESTORE_SGRPROJ {
            let set = self.sd.read_literal(SGRPROJ_PARAMS_BITS) as u8;
            self.lr_sgr_set[plane][idx] = set;
            for i in 0..2 {
                let radius = SGR_PARAMS[set as usize][i * 2];
                let (min, max) = (SGRPROJ_XQD_MIN[i], SGRPROJ_XQD_MAX[i]);
                let v = if radius != 0 {
                    self.sd.decode_signed_subexp_with_ref_bool(
                        min,
                        max + 1,
                        SGRPROJ_PRJ_SUBEXP_K,
                        self.ref_sgr_xqd[plane][i],
                    )
                } else if i == 1 {
                    clip3(min, max, (1 << SGRPROJ_PRJ_BITS) - self.ref_sgr_xqd[plane][0])
                } else {
                    0
                };
                self.lr_sgr_xqd[plane][idx][i] = v;
                self.ref_sgr_xqd[plane][i] = v;
            }
        }
    }

    // ---- partition / block ------------------------------------------------

    fn decode_partition(&mut self, r: usize, c: usize, b_size: usize) -> Result<()> {
        if r >= self.mi_rows || c >= self.mi_cols {
            return Ok(());
        }
        self.avail_u = self.is_inside(r as i32 - 1, c as i32);
        self.avail_l = self.is_inside(r as i32, c as i32 - 1);
        let num4x4 = bw4(b_size);
        let half = num4x4 >> 1;
        let quarter = half >> 1;
        let has_rows = r + half < self.mi_rows;
        let has_cols = c + half < self.mi_cols;

        let partition;
        if b_size < BLOCK_8X8 {
            partition = PARTITION_NONE;
        } else if has_rows && has_cols {
            partition = self.read_partition(b_size, r, c)?;
        } else if has_cols {
            let split_or_horz = self.read_split_or_horz(b_size, r, c)?;
            partition = if split_or_horz {
                PARTITION_SPLIT
            } else {
                PARTITION_HORZ
            };
        } else if has_rows {
            let split_or_vert = self.read_split_or_vert(b_size, r, c)?;
            partition = if split_or_vert {
                PARTITION_SPLIT
            } else {
                PARTITION_VERT
            };
        } else {
            partition = PARTITION_SPLIT;
        }

        let sub_size = partition_subsize(partition, b_size)
            .ok_or(Error::Invalid("partition is not allowed for the block size"))?;
        if self.num_planes() > 1
            && !has_subsampled_size(
                sub_size,
                self.subsampling_x() as usize,
                self.subsampling_y() as usize,
            )
        {
            return Err(Error::Invalid("partition has no matching chroma block"));
        }
        let split_size = partition_subsize(PARTITION_SPLIT, b_size).unwrap_or(sub_size);

        match partition {
            PARTITION_NONE => self.decode_block(r, c, sub_size)?,
            PARTITION_HORZ => {
                self.decode_block(r, c, sub_size)?;
                if has_rows {
                    self.decode_block(r + half, c, sub_size)?;
                }
            }
            PARTITION_VERT => {
                self.decode_block(r, c, sub_size)?;
                if has_cols {
                    self.decode_block(r, c + half, sub_size)?;
                }
            }
            PARTITION_SPLIT => {
                self.decode_partition(r, c, sub_size)?;
                self.decode_partition(r, c + half, sub_size)?;
                self.decode_partition(r + half, c, sub_size)?;
                self.decode_partition(r + half, c + half, sub_size)?;
            }
            PARTITION_HORZ_A => {
                self.decode_block(r, c, split_size)?;
                self.decode_block(r, c + half, split_size)?;
                self.decode_block(r + half, c, sub_size)?;
            }
            PARTITION_HORZ_B => {
                self.decode_block(r, c, sub_size)?;
                self.decode_block(r + half, c, split_size)?;
                self.decode_block(r + half, c + half, split_size)?;
            }
            PARTITION_VERT_A => {
                self.decode_block(r, c, split_size)?;
                self.decode_block(r + half, c, split_size)?;
                self.decode_block(r, c + half, sub_size)?;
            }
            PARTITION_VERT_B => {
                self.decode_block(r, c, sub_size)?;
                self.decode_block(r, c + half, split_size)?;
                self.decode_block(r + half, c + half, split_size)?;
            }
            PARTITION_HORZ_4 => {
                self.decode_block(r, c, sub_size)?;
                self.decode_block(r + quarter, c, sub_size)?;
                self.decode_block(r + 2 * quarter, c, sub_size)?;
                if r + 3 * quarter < self.mi_rows {
                    self.decode_block(r + 3 * quarter, c, sub_size)?;
                }
            }
            _ => {
                self.decode_block(r, c, sub_size)?;
                self.decode_block(r, c + quarter, sub_size)?;
                self.decode_block(r, c + 2 * quarter, sub_size)?;
                if c + 3 * quarter < self.mi_cols {
                    self.decode_block(r, c + 3 * quarter, sub_size)?;
                }
            }
        }
        Ok(())
    }

    fn decode_block(&mut self, r: usize, c: usize, sub_size: usize) -> Result<()> {
        self.mi_row = r;
        self.mi_col = c;
        self.mi_size = sub_size;
        let bw = bw4(sub_size);
        let bh = bh4(sub_size);
        if bh == 1 && self.subsampling_y() && (r & 1) == 0 {
            self.has_chroma = false;
        } else if bw == 1 && self.subsampling_x() && (c & 1) == 0 {
            self.has_chroma = false;
        } else {
            self.has_chroma = self.num_planes() > 1;
        }
        self.avail_u = self.is_inside(r as i32 - 1, c as i32);
        self.avail_l = self.is_inside(r as i32, c as i32 - 1);
        self.avail_u_chroma = self.avail_u;
        self.avail_l_chroma = self.avail_l;
        if self.has_chroma {
            if self.subsampling_y() && bh == 1 {
                self.avail_u_chroma = self.is_inside(r as i32 - 2, c as i32);
            }
            if self.subsampling_x() && bw == 1 {
                self.avail_l_chroma = self.is_inside(r as i32, c as i32 - 2);
            }
        } else {
            self.avail_u_chroma = false;
            self.avail_l_chroma = false;
        }

        self.mode_info()?;
        self.palette_tokens()?;
        self.read_block_tx_size()?;
        if self.skip {
            self.reset_block_context(bw, bh);
        }
        let is_compound = false;
        for y in 0..bh {
            for x in 0..bw {
                // Per-4x4 arrays are frame-sized here (the specification
                // conceptually pads them); edge blocks may extend past the
                // frame, and those entries are never read.
                if r + y >= self.mi_rows || c + x >= self.mi_cols {
                    continue;
                }
                let idx = (r + y) * self.mi_cols + (c + x);
                self.y_modes[idx] = self.y_mode as u8;
                if self.ref_frame[0] == INTRA_FRAME && self.has_chroma {
                    self.uv_modes[idx] = self.uv_mode as u8;
                }
                self.ref_frames_mv[idx] = self.ref_frame;
                if self.is_inter {
                    self.comp_groups[idx] = self.comp_group_idx;
                    self.compound_idxs[idx] = self.compound_idx;
                    self.interp_filters_mv[idx] = self.interp_cur;
                    self.mv[idx] = self.mv_cur;
                }
                let _ = is_compound;
            }
        }
        self.compute_prediction()?;
        self.residual()?;
        for y in 0..bh {
            for x in 0..bw {
                if r + y >= self.mi_rows || c + x >= self.mi_cols {
                    continue;
                }
                let idx = (r + y) * self.mi_cols + (c + x);
                self.is_inters[idx] = self.is_inter as u8;
                self.skip_modes[idx] = self.skip_mode as u8;
                self.skips[idx] = self.skip as u8;
                self.tx_sizes[idx] = self.tx_size as u8;
                self.mi_sizes[idx] = sub_size as u8;
                self.segment_ids[idx] = self.segment_id as u8;
                self.delta_lfs[idx] = [
                    self.delta_lf[0] as i8,
                    self.delta_lf[1] as i8,
                    self.delta_lf[2] as i8,
                    self.delta_lf[3] as i8,
                ];
                self.palette_sizes_y[idx] = self.palette_size_y as u8;
                self.palette_sizes_uv[idx] = self.palette_size_uv as u8;
                if self.palette_size_y > 0 {
                    self.pal_colors_y_cell[idx] =
                        self.palette_colors_y.map(|v| v.max(0) as u16);
                }
                if self.palette_size_uv > 0 {
                    self.pal_colors_u_cell[idx] =
                        self.palette_colors_u.map(|v| v.max(0) as u16);
                }
            }
        }
        Ok(())
    }

    // ---- partition syntax -------------------------------------------------

    fn partition_ctx(&self, b_size: usize, r: usize, c: usize) -> usize {
        let bsl = mi_w_log2(b_size);
        let above = self.avail_u
            && (mi_w_log2(self.mi_sizes[(r - 1) * self.mi_cols + c] as usize) < bsl);
        let left = self.avail_l
            && (mi_h_log2(self.mi_sizes[r * self.mi_cols + c - 1] as usize) < bsl);
        (left as usize) * 2 + above as usize
    }

    fn read_partition(&mut self, b_size: usize, r: usize, c: usize) -> Result<usize> {
        let ctx = self.partition_ctx(b_size, r, c);
        let bsl = mi_w_log2(b_size);
        let cdf: &mut [u16] = match bsl {
            1 => &mut self.cdf.partition_w8[ctx],
            2 => &mut self.cdf.partition_w16[ctx],
            3 => &mut self.cdf.partition_w32[ctx],
            4 => &mut self.cdf.partition_w64[ctx],
            _ => &mut self.cdf.partition_w128[ctx],
        };
        Ok(self.sd.read_symbol(cdf) as usize)
    }

    fn read_split_or_horz(&mut self, b_size: usize, r: usize, c: usize) -> Result<bool> {
        let ctx = self.partition_ctx(b_size, r, c);
        let bsl = mi_w_log2(b_size);
        let cdf: &mut [u16] = match bsl {
            2 => &mut self.cdf.partition_w16[ctx],
            3 => &mut self.cdf.partition_w32[ctx],
            4 => &mut self.cdf.partition_w64[ctx],
            _ => &mut self.cdf.partition_w128[ctx],
        };
        let psum = (cdf[PARTITION_VERT] - cdf[PARTITION_VERT - 1])
            + (cdf[PARTITION_SPLIT] - cdf[PARTITION_SPLIT - 1])
            + (cdf[PARTITION_HORZ_A] - cdf[PARTITION_HORZ_A - 1])
            + (cdf[PARTITION_VERT_A] - cdf[PARTITION_VERT_A - 1])
            + (cdf[PARTITION_VERT_B] - cdf[PARTITION_VERT_B - 1]);
        let psum = if b_size != BLOCK_128X128 {
            psum + (cdf[PARTITION_VERT_4] - cdf[PARTITION_VERT_4 - 1])
        } else {
            psum
        };
        let mut cdf2: [u16; 3] = [0, 1 << 15, 0];
        cdf2[0] = ((1 << 15) - psum) as u16;
        Ok(self.sd.read_symbol(&mut cdf2) != 0)
    }

    fn read_split_or_vert(&mut self, b_size: usize, r: usize, c: usize) -> Result<bool> {
        let ctx = self.partition_ctx(b_size, r, c);
        let bsl = mi_w_log2(b_size);
        let cdf: &mut [u16] = match bsl {
            2 => &mut self.cdf.partition_w16[ctx],
            3 => &mut self.cdf.partition_w32[ctx],
            4 => &mut self.cdf.partition_w64[ctx],
            _ => &mut self.cdf.partition_w128[ctx],
        };
        let psum = (cdf[PARTITION_HORZ] - cdf[PARTITION_HORZ - 1])
            + (cdf[PARTITION_SPLIT] - cdf[PARTITION_SPLIT - 1])
            + (cdf[PARTITION_HORZ_A] - cdf[PARTITION_HORZ_A - 1])
            + (cdf[PARTITION_HORZ_B] - cdf[PARTITION_HORZ_B - 1])
            + (cdf[PARTITION_VERT_A] - cdf[PARTITION_VERT_A - 1]);
        let psum = if b_size != BLOCK_128X128 {
            psum + (cdf[PARTITION_HORZ_4] - cdf[PARTITION_HORZ_4 - 1])
        } else {
            psum
        };
        let mut cdf2: [u16; 3] = [0, 1 << 15, 0];
        cdf2[0] = ((1 << 15) - psum) as u16;
        Ok(self.sd.read_symbol(&mut cdf2) != 0)
    }

    // ---- mode info --------------------------------------------------------

    fn mode_info(&mut self) -> Result<()> {
        if self.hdr.frame_type.is_intra() {
            self.intra_frame_mode_info()
        } else {
            self.inter_frame_mode_info()
        }
    }

    fn intra_mode_ctx(mode: u8) -> usize {
        let m = mode as usize;
        if m < INTRA_MODE_CONTEXT.len() {
            INTRA_MODE_CONTEXT[m] as usize
        } else {
            0
        }
    }

    fn intra_frame_mode_info(&mut self) -> Result<()> {
        self.skip = false;
        if self.hdr.seg_id_pre_skip {
            self.intra_segment_id();
        }
        self.skip_mode = false;
        self.read_skip()?;
        if !self.hdr.seg_id_pre_skip {
            self.intra_segment_id();
        }
        self.read_cdef()?;
        self.read_delta_qindex()?;
        self.read_delta_lf()?;
        self.read_deltas = false;
        self.use_intrabc = if self.hdr.allow_intrabc {
            self.sd.read_symbol(&mut self.cdf.intrabc) != 0
        } else {
            false
        };
        if self.use_intrabc {
            // Intra block copy (section 5.11.19): treated as inter with
            // NEWMV against the current frame.
            self.is_inter = true;
            self.y_mode = DC_PRED;
            self.uv_mode = DC_PRED;
            self.motion_mode = 0;
            self.compound_type = COMPOUND_AVERAGE;
            self.palette_size_y = 0;
            self.palette_size_uv = 0;
            self.interp_cur = [3, 3]; // BILINEAR
            self.ref_frame = [INTRA_FRAME, NONE_REF_FRAME];
            self.is_compound = false;
            let st = self.find_mv_stack()?;
            self.assign_mv(&st, 0);
            return self.check_mv();
        }
        self.intra_block_mode_info()
    }

    fn intra_block_mode_info(&mut self) -> Result<()> {
        self.is_inter = false;
        self.ref_frame = [INTRA_FRAME, NONE_REF_FRAME];
        self.mv_cur = [[0; 2]; 2];
        let abovemode = if self.avail_u {
            Self::intra_mode_ctx(self.y_modes[(self.mi_row - 1) * self.mi_cols + self.mi_col])
        } else {
            INTRA_MODE_CONTEXT[DC_PRED] as usize
        };
        let leftmode = if self.avail_l {
            Self::intra_mode_ctx(self.y_modes[self.mi_row * self.mi_cols + self.mi_col - 1])
        } else {
            INTRA_MODE_CONTEXT[DC_PRED] as usize
        };
        let sym = if self.hdr.frame_type.is_intra() {
            self.sd
                .read_symbol(&mut self.cdf.intra_frame_y_mode[abovemode][leftmode])
        } else {
            let ctx = size_group(self.mi_size);
            self.sd.read_symbol(&mut self.cdf.y_mode[ctx])
        };
        self.y_mode = sym as usize;
        self.intra_angle_info_y()?;
        if self.has_chroma {
            let uv_allowed = if self.lossless {
                plane_residual_size(self.mi_size, 1, self.subsampling_x() as usize, self.subsampling_y() as usize)
                    == BLOCK_4X4
            } else {
                block_w(self.mi_size).max(block_h(self.mi_size)) <= 32
            };
            let sym = if uv_allowed {
                self.sd.read_symbol(&mut self.cdf.uv_mode_cfl_allowed[self.y_mode])
            } else {
                self.sd.read_symbol(&mut self.cdf.uv_mode_cfl_not_allowed[self.y_mode])
            };
            self.uv_mode = sym as usize;
            if self.uv_mode == UV_CFL_PRED {
                self.read_cfl_alphas()?;
            }
            self.intra_angle_info_uv()?;
        }
        self.palette_size_y = 0;
        self.palette_size_uv = 0;
        if self.mi_size >= BLOCK_8X8
            && block_w(self.mi_size) <= 64
            && block_h(self.mi_size) <= 64
            && self.hdr.allow_screen_content_tools
        {
            self.palette_mode_info()?;
        }
        self.filter_intra_mode_info()?;
        Ok(())
    }

    fn intra_segment_id(&mut self) {
        self.segment_id = self.read_segment_id_value();
        self.lossless = self.lossless_for_segment(self.segment_id);
    }

    fn read_segment_id_value(&mut self) -> usize {
        if !self.hdr.segmentation_enabled {
            return 0;
        }
        let prev_ul: i32 = if self.avail_u && self.avail_l {
            self.segment_ids[(self.mi_row - 1) * self.mi_cols + self.mi_col - 1] as i32
        } else {
            -1
        };
        let prev_u: i32 = if self.avail_u {
            self.segment_ids[(self.mi_row - 1) * self.mi_cols + self.mi_col] as i32
        } else {
            -1
        };
        let prev_l: i32 = if self.avail_l {
            self.segment_ids[self.mi_row * self.mi_cols + self.mi_col - 1] as i32
        } else {
            -1
        };
        let pred: i32 = if prev_u == -1 {
            if prev_l == -1 { 0 } else { prev_l }
        } else if prev_l == -1 {
            prev_u
        } else if prev_ul == prev_u {
            prev_u
        } else {
            prev_l
        };
        if self.skip {
            return pred as usize;
        }
        let ctx = if prev_ul < 0 {
            0
        } else if prev_ul == prev_u && prev_ul == prev_l {
            2
        } else if prev_ul == prev_u || prev_ul == prev_l || prev_u == prev_l {
            1
        } else {
            0
        };
        let diff = self.sd.read_symbol(&mut self.cdf.segment_id[ctx]) as i32;
        let last = self.hdr.last_active_seg_id as i32;
        // Conforming streams stay in range; the clamp keeps others from
        // indexing past the feature tables.
        clip3(0, last, neg_deinterleave(diff, pred, last + 1)) as usize
    }

    fn get_segment_id_pred(&self) -> usize {
        let bw4v = bw4(self.mi_size);
        let bh4v = bh4(self.mi_size);
        let xmis = bw4v.min(self.mi_cols - self.mi_col);
        let ymis = bh4v.min(self.mi_rows - self.mi_row);
        let mut seg = 7usize;
        for y in 0..ymis {
            for x in 0..xmis {
                seg = seg.min(
                    self.prev_segment_ids[(self.mi_row + y) * self.mi_cols + self.mi_col + x]
                        as usize,
                );
            }
        }
        seg
    }

    fn set_seg_pred_contexts(&mut self, v: i32) {
        for i in 0..bw4(self.mi_size) {
            let c = self.mi_col + i;
            if c < self.mi_cols {
                self.above_seg_pred[c] = v;
            }
        }
        for i in 0..bh4(self.mi_size) {
            let r = self.mi_row + i;
            if r < self.mi_rows {
                self.left_seg_pred[r] = v;
            }
        }
    }

    fn inter_segment_id(&mut self, pre_skip: bool) {
        self.segment_id = 0;
        if !self.hdr.segmentation_enabled {
            return;
        }
        let predicted = self.get_segment_id_pred();
        if !self.hdr.seg_update_map {
            self.segment_id = predicted;
            return;
        }
        if pre_skip && !self.hdr.seg_id_pre_skip {
            self.segment_id = 0;
            return;
        }
        if !pre_skip && self.skip {
            self.set_seg_pred_contexts(0);
            self.segment_id = self.read_segment_id_value();
            return;
        }
        if self.hdr.seg_temporal_update {
            let ctx = (self.left_seg_pred[self.mi_row] + self.above_seg_pred[self.mi_col]) as usize;
            let pred_flag = self.sd.read_symbol(&mut self.cdf.segment_id_predicted[ctx]);
            self.segment_id = if pred_flag != 0 {
                predicted
            } else {
                self.read_segment_id_value()
            };
            self.set_seg_pred_contexts(pred_flag as i32);
        } else {
            self.segment_id = self.read_segment_id_value();
        }
    }

    fn lossless_for_segment(&self, seg: usize) -> bool {
        let mut qindex = self.hdr.base_q_idx as i32;
        if self.seg_feature_active_idx(seg, SEG_LVL_ALT_Q) {
            qindex += self.hdr.seg_feature_data[seg][SEG_LVL_ALT_Q];
        }
        clip3(0, 255, qindex) == 0
            && self.hdr.delta_q_y_dc == 0
            && self.hdr.delta_q_u_dc == 0
            && self.hdr.delta_q_u_ac == 0
            && self.hdr.delta_q_v_dc == 0
            && self.hdr.delta_q_v_ac == 0
    }

    fn read_skip_mode(&mut self) {
        self.skip_mode = false;
        if self.seg_feature_active_idx(self.segment_id, SEG_LVL_SKIP)
            || self.seg_feature_active_idx(self.segment_id, SEG_LVL_REF_FRAME)
            || self.seg_feature_active_idx(self.segment_id, SEG_LVL_GLOBALMV)
            || !self.hdr.skip_mode_present
            || block_w(self.mi_size) < 8
            || block_h(self.mi_size) < 8
        {
            return;
        }
        let mut ctx = 0usize;
        if self.avail_u {
            ctx += self.skip_modes[(self.mi_row - 1) * self.mi_cols + self.mi_col] as usize;
        }
        if self.avail_l {
            ctx += self.skip_modes[self.mi_row * self.mi_cols + self.mi_col - 1] as usize;
        }
        self.skip_mode = self.sd.read_symbol(&mut self.cdf.skip_mode[ctx]) != 0;
    }

    fn read_is_inter(&mut self) {
        if self.skip_mode {
            self.is_inter = true;
            return;
        }
        if self.seg_feature_active_idx(self.segment_id, SEG_LVL_REF_FRAME) {
            self.is_inter =
                self.hdr.seg_feature_data[self.segment_id][SEG_LVL_REF_FRAME] != INTRA_FRAME as i32;
            return;
        }
        if self.seg_feature_active_idx(self.segment_id, SEG_LVL_GLOBALMV) {
            self.is_inter = true;
            return;
        }
        let left_intra = self.left_ref_frame[0] <= INTRA_FRAME;
        let above_intra = self.above_ref_frame[0] <= INTRA_FRAME;
        let ctx = if self.avail_u && self.avail_l {
            if left_intra && above_intra {
                3
            } else {
                (left_intra || above_intra) as usize
            }
        } else if self.avail_u || self.avail_l {
            2 * (if self.avail_u { above_intra } else { left_intra }) as usize
        } else {
            0
        };
        self.is_inter = self.sd.read_symbol(&mut self.cdf.is_inter[ctx]) != 0;
    }

    fn inter_frame_mode_info(&mut self) -> Result<()> {
        self.use_intrabc = false;
        self.left_ref_frame = if self.avail_l {
            self.ref_frames_mv[self.mi_row * self.mi_cols + self.mi_col - 1]
        } else {
            [INTRA_FRAME, NONE_REF_FRAME]
        };
        self.above_ref_frame = if self.avail_u {
            self.ref_frames_mv[(self.mi_row - 1) * self.mi_cols + self.mi_col]
        } else {
            [INTRA_FRAME, NONE_REF_FRAME]
        };
        self.skip = false;
        self.inter_segment_id(true);
        self.read_skip_mode();
        if self.skip_mode {
            self.skip = true;
        } else {
            self.read_skip()?;
        }
        if !self.hdr.seg_id_pre_skip {
            self.inter_segment_id(false);
        }
        self.lossless = self.lossless_for_segment(self.segment_id);
        self.read_cdef()?;
        self.read_delta_qindex()?;
        self.read_delta_lf()?;
        self.read_deltas = false;
        self.read_is_inter();
        if self.is_inter {
            self.inter_block_mode_info()
        } else {
            self.intra_block_mode_info()
        }
    }

    fn count_refs(&self, frame_type: u8) -> usize {
        let mut c = 0usize;
        if self.avail_u {
            if self.above_ref_frame[0] == frame_type { c += 1; }
            if self.above_ref_frame[1] == frame_type { c += 1; }
        }
        if self.avail_l {
            if self.left_ref_frame[0] == frame_type { c += 1; }
            if self.left_ref_frame[1] == frame_type { c += 1; }
        }
        c
    }

    fn ref_count_ctx(a: usize, b: usize) -> usize {
        if a < b { 0 } else if a == b { 1 } else { 2 }
    }

    fn check_backward(ref_frame: u8) -> bool {
        ref_frame >= BWDREF_FRAME && ref_frame <= ALTREF_FRAME
    }

    fn comp_mode_ctx(&self) -> usize {
        let above_single = self.above_ref_frame[1] == NONE_REF_FRAME
            || self.above_ref_frame[1] <= INTRA_FRAME;
        let left_single = self.left_ref_frame[1] == NONE_REF_FRAME
            || self.left_ref_frame[1] <= INTRA_FRAME;
        let above_intra = self.above_ref_frame[0] <= INTRA_FRAME;
        let left_intra = self.left_ref_frame[0] <= INTRA_FRAME;
        if self.avail_u && self.avail_l {
            if above_single && left_single {
                (Self::check_backward(self.above_ref_frame[0])
                    ^ Self::check_backward(self.left_ref_frame[0])) as usize
            } else if above_single {
                2 + (Self::check_backward(self.above_ref_frame[0]) || above_intra) as usize
            } else if left_single {
                2 + (Self::check_backward(self.left_ref_frame[0]) || left_intra) as usize
            } else {
                4
            }
        } else if self.avail_u {
            if above_single {
                Self::check_backward(self.above_ref_frame[0]) as usize
            } else {
                3
            }
        } else if self.avail_l {
            if left_single {
                Self::check_backward(self.left_ref_frame[0]) as usize
            } else {
                3
            }
        } else {
            1
        }
    }

    fn comp_ref_type_ctx(&self) -> usize {
        // Section 8.3 `comp_ref_type` CDF selection.
        let samedir = |a: u8, b: u8| (a >= BWDREF_FRAME) == (b >= BWDREF_FRAME);
        let above_intra = self.above_ref_frame[0] <= INTRA_FRAME;
        let left_intra = self.left_ref_frame[0] <= INTRA_FRAME;
        let above_single = self.above_ref_frame[1] == NONE_REF_FRAME
            || self.above_ref_frame[1] <= INTRA_FRAME;
        let left_single = self.left_ref_frame[1] == NONE_REF_FRAME
            || self.left_ref_frame[1] <= INTRA_FRAME;
        let above_comp = self.avail_u && !above_intra && !above_single;
        let left_comp = self.avail_l && !left_intra && !left_single;
        let above_uni = above_comp
            && samedir(self.above_ref_frame[0], self.above_ref_frame[1]);
        let left_uni = left_comp
            && samedir(self.left_ref_frame[0], self.left_ref_frame[1]);
        if self.avail_u && !above_intra && self.avail_l && !left_intra {
            let sd = samedir(self.above_ref_frame[0], self.left_ref_frame[0]) as usize;
            if !above_comp && !left_comp {
                1 + 2 * sd
            } else if !above_comp {
                if !left_uni { 1 } else { 3 + sd }
            } else if !left_comp {
                if !above_uni { 1 } else { 3 + sd }
            } else if !above_uni && !left_uni {
                0
            } else if !above_uni || !left_uni {
                2
            } else {
                3 + ((self.above_ref_frame[0] == BWDREF_FRAME)
                    == (self.left_ref_frame[0] == BWDREF_FRAME)) as usize
            }
        } else if self.avail_u && self.avail_l {
            if above_comp {
                1 + 2 * above_uni as usize
            } else if left_comp {
                1 + 2 * left_uni as usize
            } else {
                2
            }
        } else if above_comp {
            4 * above_uni as usize
        } else if left_comp {
            4 * left_uni as usize
        } else {
            2
        }
    }

    fn read_ref_frames(&mut self) -> Result<()> {
        if self.skip_mode {
            self.ref_frame = self.hdr.skip_mode_frame;
            return Ok(());
        }
        if self.seg_feature_active_idx(self.segment_id, SEG_LVL_REF_FRAME) {
            self.ref_frame = [
                self.hdr.seg_feature_data[self.segment_id][SEG_LVL_REF_FRAME] as u8,
                NONE_REF_FRAME,
            ];
            return Ok(());
        }
        if self.seg_feature_active_idx(self.segment_id, SEG_LVL_SKIP)
            || self.seg_feature_active_idx(self.segment_id, SEG_LVL_GLOBALMV)
        {
            self.ref_frame = [LAST_FRAME, NONE_REF_FRAME];
            return Ok(());
        }
        let bw4v = bw4(self.mi_size);
        let bh4v = bh4(self.mi_size);
        let comp_mode = if self.hdr.reference_select && bw4v.min(bh4v) >= 2 {
            let ctx = self.comp_mode_ctx();
            let v = self.sd.read_symbol(&mut self.cdf.comp_mode[ctx]);
            v
        } else {
            0
        };
        if comp_mode != 0 {
            // Compound-reference tree (section 5.11.24).
            let crt_ctx = self.comp_ref_type_ctx();
            let crt = self.sd.read_symbol(&mut self.cdf.comp_ref_type[crt_ctx]);
            if crt == 0 {
                // UNIDIR_COMP_REFERENCE
                let ctx = Self::ref_count_ctx(
                    self.count_refs(LAST_FRAME)
                        + self.count_refs(LAST2_FRAME)
                        + self.count_refs(LAST3_FRAME)
                        + self.count_refs(GOLDEN_FRAME),
                    self.count_refs(BWDREF_FRAME)
                        + self.count_refs(ALTREF2_FRAME)
                        + self.count_refs(ALTREF_FRAME),
                );
                let u = self.sd.read_symbol(&mut self.cdf.uni_comp_ref[ctx][0]);
                if u != 0 {
                    self.ref_frame = [BWDREF_FRAME, ALTREF_FRAME];
                } else {
                    let ctx1 = Self::ref_count_ctx(
                        self.count_refs(LAST2_FRAME),
                        self.count_refs(LAST3_FRAME) + self.count_refs(GOLDEN_FRAME),
                    );
                    let p1 = self.sd.read_symbol(&mut self.cdf.uni_comp_ref[ctx1][1]);
                    if p1 != 0 {
                        let ctx2 = Self::ref_count_ctx(
                            self.count_refs(LAST3_FRAME),
                            self.count_refs(GOLDEN_FRAME),
                        );
                        let p2 = self.sd.read_symbol(&mut self.cdf.uni_comp_ref[ctx2][2]);
                        self.ref_frame = if p2 != 0 {
                            [LAST_FRAME, GOLDEN_FRAME]
                        } else {
                            [LAST_FRAME, LAST3_FRAME]
                        };
                    } else {
                        self.ref_frame = [LAST_FRAME, LAST2_FRAME];
                    }
                }
            } else {
                // BIDIR compound.
                let ctx = Self::ref_count_ctx(
                    self.count_refs(LAST_FRAME) + self.count_refs(LAST2_FRAME),
                    self.count_refs(LAST3_FRAME) + self.count_refs(GOLDEN_FRAME),
                );
                let cr = self.sd.read_symbol(&mut self.cdf.comp_ref[ctx][0]);
                let ref0 = if cr == 0 {
                    let c1 = Self::ref_count_ctx(
                        self.count_refs(LAST_FRAME),
                        self.count_refs(LAST2_FRAME),
                    );
                    let p1 = self.sd.read_symbol(&mut self.cdf.comp_ref[c1][1]);
                    if p1 != 0 { LAST2_FRAME } else { LAST_FRAME }
                } else {
                    let c2 = Self::ref_count_ctx(
                        self.count_refs(LAST3_FRAME),
                        self.count_refs(GOLDEN_FRAME),
                    );
                    let p2 = self.sd.read_symbol(&mut self.cdf.comp_ref[c2][2]);
                    if p2 != 0 { GOLDEN_FRAME } else { LAST3_FRAME }
                };
                let cb_ctx = Self::ref_count_ctx(
                    self.count_refs(BWDREF_FRAME) + self.count_refs(ALTREF2_FRAME),
                    self.count_refs(ALTREF_FRAME),
                );
                let cb = self.sd.read_symbol(&mut self.cdf.comp_bwd_ref[cb_ctx][0]);
                let ref1 = if cb == 0 {
                    let c1 = Self::ref_count_ctx(
                        self.count_refs(BWDREF_FRAME),
                        self.count_refs(ALTREF2_FRAME),
                    );
                    let p1 = self.sd.read_symbol(&mut self.cdf.comp_bwd_ref[c1][1]);
                    if p1 != 0 { ALTREF2_FRAME } else { BWDREF_FRAME }
                } else {
                    ALTREF_FRAME
                };
                self.ref_frame = [ref0, ref1];
            }
            return Ok(());
        }
        // Single-reference tree (section 5.11.24).
        let ctx_p1 = Self::ref_count_ctx(
            self.count_refs(LAST_FRAME)
                + self.count_refs(LAST2_FRAME)
                + self.count_refs(LAST3_FRAME)
                + self.count_refs(GOLDEN_FRAME),
            self.count_refs(BWDREF_FRAME)
                + self.count_refs(ALTREF2_FRAME)
                + self.count_refs(ALTREF_FRAME),
        );
        let p1 = self.sd.read_symbol(&mut self.cdf.single_ref[ctx_p1][0]);
        let r = if p1 != 0 {
            let ctx_p2 = Self::ref_count_ctx(
                self.count_refs(BWDREF_FRAME) + self.count_refs(ALTREF2_FRAME),
                self.count_refs(ALTREF_FRAME),
            );
            let p2 = self.sd.read_symbol(&mut self.cdf.single_ref[ctx_p2][1]);
            if p2 == 0 {
                let ctx_p6 = Self::ref_count_ctx(
                    self.count_refs(BWDREF_FRAME),
                    self.count_refs(ALTREF2_FRAME),
                );
                let p6 = self.sd.read_symbol(&mut self.cdf.single_ref[ctx_p6][5]);
                if p6 != 0 { ALTREF2_FRAME } else { BWDREF_FRAME }
            } else {
                ALTREF_FRAME
            }
        } else {
            let ctx_p3 = Self::ref_count_ctx(
                self.count_refs(LAST_FRAME) + self.count_refs(LAST2_FRAME),
                self.count_refs(LAST3_FRAME) + self.count_refs(GOLDEN_FRAME),
            );
            let p3 = self.sd.read_symbol(&mut self.cdf.single_ref[ctx_p3][2]);
            if p3 != 0 {
                let ctx_p5 = Self::ref_count_ctx(
                    self.count_refs(LAST3_FRAME),
                    self.count_refs(GOLDEN_FRAME),
                );
                let p5 = self.sd.read_symbol(&mut self.cdf.single_ref[ctx_p5][4]);
                if p5 != 0 { GOLDEN_FRAME } else { LAST3_FRAME }
            } else {
                let ctx_p4 = Self::ref_count_ctx(
                    self.count_refs(LAST_FRAME),
                    self.count_refs(LAST2_FRAME),
                );
                let p4 = self.sd.read_symbol(&mut self.cdf.single_ref[ctx_p4][3]);
                if p4 != 0 { LAST2_FRAME } else { LAST_FRAME }
            }
        };
        self.ref_frame = [r, NONE_REF_FRAME];
        Ok(())
    }

    fn clamp_mv_row(&self, mvec: i32, border: i32) -> i32 {
        let bh4v = bh4(self.mi_size) as i32;
        let to_top = -((self.mi_row as i32 * MI_SIZE as i32) * 8);
        let to_bottom = ((self.mi_rows as i32 - bh4v - self.mi_row as i32) * MI_SIZE as i32) * 8;
        clip3(to_top - border, to_bottom + border, mvec)
    }

    fn clamp_mv_col(&self, mvec: i32, border: i32) -> i32 {
        let bw4v = bw4(self.mi_size) as i32;
        let to_left = -((self.mi_col as i32 * MI_SIZE as i32) * 8);
        let to_right = ((self.mi_cols as i32 - bw4v - self.mi_col as i32) * MI_SIZE as i32) * 8;
        clip3(to_left - border, to_right + border, mvec)
    }

    fn lower_precision(&self, mv: &mut [i32; 2]) {
        if self.hdr.allow_high_precision_mv {
            return;
        }
        for c in 0..2 {
            if self.hdr.force_integer_mv {
                let a = mv[c].abs();
                let ai = (a + 3) >> 3;
                mv[c] = if mv[c] > 0 { ai << 3 } else { -(ai << 3) };
            } else if mv[c] & 1 != 0 {
                if mv[c] > 0 {
                    mv[c] -= 1;
                } else {
                    mv[c] += 1;
                }
            }
        }
    }

    fn setup_global_mv(&self, ref_list: usize) -> [i32; 2] {
        let r = self.ref_frame[ref_list];
        if r == INTRA_FRAME {
            return [0, 0];
        }
        let ty = self.hdr.gm_type[r as usize];
        if ty == GM_IDENTITY {
            return [0, 0];
        }
        let gm = self.hdr.gm_params[r as usize];
        let bw_ = block_w(self.mi_size) as i32;
        let bh_ = block_h(self.mi_size) as i32;
        let mut mv = if ty == GM_TRANSLATION {
            [
                gm[0] >> (WARPEDMODEL_PREC_BITS - 3),
                gm[1] >> (WARPEDMODEL_PREC_BITS - 3),
            ]
        } else {
            let x = self.mi_col as i32 * MI_SIZE as i32 + bw_ / 2 - 1;
            let y = self.mi_row as i32 * MI_SIZE as i32 + bh_ / 2 - 1;
            let xc = (gm[2] - (1 << WARPEDMODEL_PREC_BITS)) * x + gm[3] * y + gm[0];
            let yc = gm[4] * x + (gm[5] - (1 << WARPEDMODEL_PREC_BITS)) * y + gm[1];
            if self.hdr.allow_high_precision_mv {
                [
                    round2_signed(yc, WARPEDMODEL_PREC_BITS - 3),
                    round2_signed(xc, WARPEDMODEL_PREC_BITS - 3),
                ]
            } else {
                [
                    round2_signed(yc, WARPEDMODEL_PREC_BITS - 2) * 2,
                    round2_signed(xc, WARPEDMODEL_PREC_BITS - 2) * 2,
                ]
            }
        };
        self.lower_precision(&mut mv);
        mv
    }

    fn search_stack(
        &mut self,
        st: &mut MvStack,
        mv_row: usize,
        mv_col: usize,
        weight: i32,
        cand_list: usize,
        found_match: &mut bool,
    ) {
        let idx = mv_row * self.mi_cols + mv_col;
        let cand_mode = self.y_modes[idx] as usize;
        let large = block_w(self.mi_sizes[idx] as usize).min(block_h(self.mi_sizes[idx] as usize)) >= 8;
        let mut cand_mv = if (cand_mode == GLOBALMV || cand_mode == GLOBAL_GLOBALMV)
            && self.hdr.gm_type[self.ref_frame[0] as usize] > GM_TRANSLATION
            && large
        {
            st.global_mvs[0]
        } else {
            self.mv[idx][cand_list]
        };
        self.lower_precision(&mut cand_mv);
        if matches!(
            cand_mode,
            NEWMV | NEW_NEWMV | NEAR_NEWMV | NEW_NEARMV | NEAREST_NEWMV | NEW_NEARESTMV
        ) {
            st.new_mv_count += 1;
        }
        *found_match = true;
        for i in 0..st.found {
            if st.mvs[i][0] == cand_mv {
                st.weights[i] += weight;
                return;
            }
        }
        if st.found < MAX_REF_MV_STACK_SIZE {
            st.mvs[st.found][0] = cand_mv;
            st.weights[st.found] = weight;
            st.found += 1;
        }
    }

    /// Compound search stack process (section 7.10.2.9).
    fn search_stack_compound(
        &mut self,
        st: &mut MvStack,
        mv_row: usize,
        mv_col: usize,
        weight: i32,
        found_match: &mut bool,
    ) {
        let idx = mv_row * self.mi_cols + mv_col;
        let cand_mode = self.y_modes[idx] as usize;
        let mut cand_mvs = self.mv[idx];
        if cand_mode == GLOBAL_GLOBALMV {
            for list in 0..2 {
                if self.hdr.gm_type[self.ref_frame[list] as usize] > GM_TRANSLATION {
                    cand_mvs[list] = st.global_mvs[list];
                }
            }
        }
        for list in 0..2 {
            self.lower_precision(&mut cand_mvs[list]);
        }
        *found_match = true;
        for i in 0..st.found {
            if st.mvs[i] == cand_mvs {
                st.weights[i] += weight;
                break;
            }
            if i + 1 == st.found && st.found < MAX_REF_MV_STACK_SIZE {
                st.mvs[st.found] = cand_mvs;
                st.weights[st.found] = weight;
                st.found += 1;
            }
        }
        if st.found == 0 && MAX_REF_MV_STACK_SIZE > 0 {
            st.mvs[0] = cand_mvs;
            st.weights[0] = weight;
            st.found = 1;
        }
        if matches!(
            cand_mode,
            NEWMV | NEW_NEWMV | NEAR_NEWMV | NEW_NEARMV | NEAREST_NEWMV | NEW_NEARESTMV
        ) {
            st.new_mv_count += 1;
        }
    }

    fn add_ref_mv_candidate(
        &mut self,
        st: &mut MvStack,
        mv_row: usize,
        mv_col: usize,
        weight: i32,
        found_match: &mut bool,
    ) {
        let idx = mv_row * self.mi_cols + mv_col;
        if self.is_inters[idx] == 0 {
            return;
        }
        if self.is_compound {
            if self.ref_frames_mv[idx][0] == self.ref_frame[0]
                && self.ref_frames_mv[idx][1] == self.ref_frame[1]
            {
                self.search_stack_compound(st, mv_row, mv_col, weight, found_match);
            }
            return;
        }
        for cand_list in 0..2 {
            if self.ref_frames_mv[idx][cand_list] == self.ref_frame[0] {
                self.search_stack(st, mv_row, mv_col, weight, cand_list, found_match);
            }
        }
    }

    fn scan_row(&mut self, st: &mut MvStack, delta_row_in: i32, found_match: &mut bool) {
        let bw4v = bw4(self.mi_size) as i32;
        let end4 = bw4v.min(self.mi_cols as i32 - self.mi_col as i32).min(16);
        let (mut delta_row, mut delta_col) = (delta_row_in, 0i32);
        if delta_row.abs() > 1 {
            delta_row += (self.mi_row & 1) as i32;
            delta_col = 1 - (self.mi_col & 1) as i32;
        }
        let use_step16 = bw4v >= 16;
        let mut i = 0i32;
        while i < end4 {
            let mv_row = self.mi_row as i32 + delta_row;
            let mv_col = self.mi_col as i32 + delta_col + i;
            if !self.is_inside(mv_row, mv_col) {
                break;
            }
            let (mr, mc) = (mv_row as usize, mv_col as usize);
            let mut len = bw4v.min(
                bw4(self.mi_sizes[mr * self.mi_cols + mc] as usize) as i32,
            );
            if delta_row.abs() > 1 {
                len = len.max(2);
            }
            if use_step16 {
                len = len.max(4);
            }
            let weight = len * 2;
            self.add_ref_mv_candidate(st, mr, mc, weight, found_match);
            i += len;
        }
    }

    fn scan_col(&mut self, st: &mut MvStack, delta_col_in: i32, found_match: &mut bool) {
        let bh4v = bh4(self.mi_size) as i32;
        let end4 = bh4v.min(self.mi_rows as i32 - self.mi_row as i32).min(16);
        let (mut delta_row, mut delta_col) = (0i32, delta_col_in);
        if delta_col.abs() > 1 {
            delta_row = 1 - (self.mi_row & 1) as i32;
            delta_col += (self.mi_col & 1) as i32;
        }
        let use_step16 = bh4v >= 16;
        let mut i = 0i32;
        while i < end4 {
            let mv_row = self.mi_row as i32 + delta_row + i;
            let mv_col = self.mi_col as i32 + delta_col;
            if !self.is_inside(mv_row, mv_col) {
                break;
            }
            let (mr, mc) = (mv_row as usize, mv_col as usize);
            let mut len = bh4v.min(
                bh4(self.mi_sizes[mr * self.mi_cols + mc] as usize) as i32,
            );
            if delta_col.abs() > 1 {
                len = len.max(2);
            }
            if use_step16 {
                len = len.max(4);
            }
            let weight = len * 2;
            self.add_ref_mv_candidate(st, mr, mc, weight, found_match);
            i += len;
        }
    }

    fn scan_point(&mut self, st: &mut MvStack, delta_row: i32, delta_col: i32, found_match: &mut bool) {
        let mv_row = self.mi_row as i32 + delta_row;
        let mv_col = self.mi_col as i32 + delta_col;
        if self.is_inside(mv_row, mv_col) {
            self.add_ref_mv_candidate(st, mv_row as usize, mv_col as usize, 4, found_match);
        }
    }

    fn add_extra_mv_candidate(&mut self, st: &mut MvStack, mv_row: usize, mv_col: usize) {
        let idx = mv_row * self.mi_cols + mv_col;
        for cand_list in 0..2 {
            let cand_ref = self.ref_frames_mv[idx][cand_list];
            if cand_ref > INTRA_FRAME && cand_ref != NONE_REF_FRAME {
                let mut cand_mv = self.mv[idx][cand_list];
                if self.ref_sign_bias[cand_ref as usize]
                    != self.ref_sign_bias[self.ref_frame[0] as usize]
                {
                    cand_mv[0] *= -1;
                    cand_mv[1] *= -1;
                }
                if !st.mvs[..st.found].iter().any(|m| m[0] == cand_mv)
                    && st.found < MAX_REF_MV_STACK_SIZE
                {
                    st.mvs[st.found][0] = cand_mv;
                    st.weights[st.found] = 2;
                    st.found += 1;
                }
            }
        }
    }

    /// Add extra MV candidate process, compound form (section 7.10.2.13).
    fn add_extra_mv_candidate_compound(
        &self,
        mv_row: usize,
        mv_col: usize,
        ref_id: &mut [[[i32; 2]; 2]; 2],
        id_count: &mut [usize; 2],
        ref_diff: &mut [[[i32; 2]; 2]; 2],
        diff_count: &mut [usize; 2],
    ) {
        let idx = mv_row * self.mi_cols + mv_col;
        for cand_list in 0..2 {
            let cand_ref = self.ref_frames_mv[idx][cand_list];
            if cand_ref <= INTRA_FRAME || cand_ref == NONE_REF_FRAME {
                continue;
            }
            for list in 0..2 {
                let mut cand_mv = self.mv[idx][cand_list];
                if cand_ref == self.ref_frame[list] && id_count[list] < 2 {
                    ref_id[list][id_count[list]] = cand_mv;
                    id_count[list] += 1;
                } else if diff_count[list] < 2 {
                    if self.ref_sign_bias[cand_ref as usize]
                        != self.ref_sign_bias[self.ref_frame[list] as usize]
                    {
                        cand_mv[0] *= -1;
                        cand_mv[1] *= -1;
                    }
                    ref_diff[list][diff_count[list]] = cand_mv;
                    diff_count[list] += 1;
                }
            }
        }
    }

    /// Temporal scan process (section 7.10.2.5), single-reference form.
    fn temporal_scan(&mut self, st: &mut MvStack) {
        let bw4v = bw4(self.mi_size);
        let bh4v = bh4(self.mi_size);
        let step_w = if bw4v >= 16 { 4 } else { 2 };
        let step_h = if bh4v >= 16 { 4 } else { 2 };
        let mut dr = 0usize;
        while dr < bh4v.min(16) {
            let mut dc = 0usize;
            while dc < bw4v.min(16) {
                self.add_tpl_ref_mv(st, dr as i32, dc as i32);
                dc += step_w;
            }
            dr += step_h;
        }
        let allow_ext = bh4v >= 2 && bh4v < 16 && bw4v >= 2 && bw4v < 16;
        if allow_ext {
            // check_sb_border (section 7.10.2.5): 64x64 block, mask 15.
            for &(dr, dc) in &[
                (bh4v as i32, -2),
                (bh4v as i32, bw4v as i32),
                (bh4v as i32 - 2, bw4v as i32),
            ] {
                let row = (self.mi_row as i32 & 15) + dr;
                let col = (self.mi_col as i32 & 15) + dc;
                if row >= 0 && row < 16 && col >= 0 && col < 16 {
                    self.add_tpl_ref_mv(st, dr, dc);
                }
            }
        }
    }

    /// Temporal sample process (section 7.10.2.6), single-reference form.
    fn add_tpl_ref_mv(&mut self, st: &mut MvStack, delta_row: i32, delta_col: i32) {
        let mv_row = (self.mi_row as i32 + delta_row) | 1;
        let mv_col = (self.mi_col as i32 + delta_col) | 1;
        if !self.is_inside(mv_row, mv_col) {
            return;
        }
        let x8 = (mv_col >> 1) as usize;
        let y8 = (mv_row >> 1) as usize;
        if delta_row == 0 && delta_col == 0 {
            st.zero_mv_ctx = 1;
        }
        let w8 = self.mi_cols >> 1;
        let field_at = |field: &[i32], r: usize, y8: usize, x8: usize| -> [i32; 2] {
            let fi = ((r * (self.mi_rows >> 1) + y8) * w8 + x8) * 2;
            if fi + 1 >= field.len() {
                [-32768, -32768]
            } else {
                [field[fi], field[fi + 1]]
            }
        };
        if self.is_compound {
            let mut cand0 = field_at(&self.motion_field, self.ref_frame[0] as usize, y8, x8);
            if cand0[0] == -32768 {
                return;
            }
            let mut cand1 = field_at(&self.motion_field, self.ref_frame[1] as usize, y8, x8);
            if cand1[0] == -32768 {
                return;
            }
            self.lower_precision(&mut cand0);
            self.lower_precision(&mut cand1);
            if delta_row == 0 && delta_col == 0 {
                let g0 = st.global_mvs[0];
                let g1 = st.global_mvs[1];
                st.zero_mv_ctx = if (cand0[0] - g0[0]).abs() >= 16
                    || (cand0[1] - g0[1]).abs() >= 16
                    || (cand1[0] - g1[0]).abs() >= 16
                    || (cand1[1] - g1[1]).abs() >= 16
                {
                    1
                } else {
                    0
                };
            }
            let pair = [cand0, cand1];
            for idx in 0..st.found {
                if st.mvs[idx] == pair {
                    st.weights[idx] += 2;
                    return;
                }
            }
            if st.found < MAX_REF_MV_STACK_SIZE {
                st.mvs[st.found] = pair;
                st.weights[st.found] = 2;
                st.found += 1;
            }
            return;
        }
        let fi = (((self.ref_frame[0] as usize) * (self.mi_rows >> 1) + y8) * w8 + x8) * 2;
        if fi + 1 >= self.motion_field.len() {
            return;
        }
        let mut cand = [self.motion_field[fi], self.motion_field[fi + 1]];
        if cand[0] == -32768 {
            return;
        }
        self.lower_precision(&mut cand);
        if delta_row == 0 && delta_col == 0 {
            let g = st.global_mvs[0];
            st.zero_mv_ctx = if (cand[0] - g[0]).abs() >= 16 || (cand[1] - g[1]).abs() >= 16 {
                1
            } else {
                0
            };
        }
        for idx in 0..st.found {
            if st.mvs[idx][0] == cand {
                st.weights[idx] += 2;
                return;
            }
        }
        if st.found < MAX_REF_MV_STACK_SIZE {
            st.mvs[st.found][0] = cand;
            st.weights[st.found] = 2;
            st.found += 1;
        }
    }

    fn find_mv_stack(&mut self) -> Result<MvStack> {
        let bw4v = bw4(self.mi_size);
        let bh4v = bh4(self.mi_size);
        let mut st = MvStack::default();
        st.global_mvs[0] = self.setup_global_mv(0);
        if self.is_compound {
            st.global_mvs[1] = self.setup_global_mv(1);
        }
        let mut found_match = false;
        self.scan_row(&mut st, -1, &mut found_match);
        let mut found_above = found_match as i32;
        found_match = false;
        self.scan_col(&mut st, -1, &mut found_match);
        let mut found_left = found_match as i32;
        found_match = false;
        if bw4v.max(bh4v) <= 16 {
            self.scan_point(&mut st, -1, bw4v as i32, &mut found_match);
            if found_match {
                found_above = 1;
            }
            found_match = false;
        }
        let close_matches = found_above + found_left;
        let num_nearest = st.found;
        let num_new = st.new_mv_count;
        if num_nearest > 0 {
            for w in st.weights[..num_nearest].iter_mut() {
                *w += REF_CAT_LEVEL;
            }
        }
        st.zero_mv_ctx = 0;
        if self.hdr.use_ref_frame_mvs {
            self.temporal_scan(&mut st);
        }
        self.scan_point(&mut st, -1, -1, &mut found_match);
        if found_match {
            found_above = 1;
        }
        found_match = false;
        self.scan_row(&mut st, -3, &mut found_match);
        if found_match {
            found_above = 1;
        }
        found_match = false;
        self.scan_col(&mut st, -3, &mut found_match);
        if found_match {
            found_left = 1;
        }
        found_match = false;
        if bh4v > 1 {
            self.scan_row(&mut st, -5, &mut found_match);
            if found_match {
                found_above = 1;
            }
            found_match = false;
        }
        if bw4v > 1 {
            self.scan_col(&mut st, -5, &mut found_match);
            if found_match {
                found_left = 1;
            }
            found_match = false;
        }
        let total_matches = found_above + found_left;
        let total_found = st.found;
        sort_mv_stack(&mut st, 0, num_nearest);
        sort_mv_stack(&mut st, num_nearest, total_found);
        if st.found < 2 {
            // Extra search process (section 7.10.2.12).
            let w4v = bw4v.min(16).min(self.mi_cols - self.mi_col);
            let h4v = bh4v.min(16).min(self.mi_rows - self.mi_row);
            let num4x4 = w4v.min(h4v);
            if self.is_compound {
                let mut ref_id = [[[0i32; 2]; 2]; 2];
                let mut ref_diff = [[[0i32; 2]; 2]; 2];
                let (mut id_count, mut diff_count) = ([0usize; 2], [0usize; 2]);
                for pass in 0..2 {
                    let mut idx = 0usize;
                    while idx < num4x4 {
                        let (mr, mc) = if pass == 0 {
                            (self.mi_row as i32 - 1, self.mi_col as i32 + idx as i32)
                        } else {
                            (self.mi_row as i32 + idx as i32, self.mi_col as i32 - 1)
                        };
                        if !self.is_inside(mr, mc) {
                            break;
                        }
                        let (mr, mc) = (mr as usize, mc as usize);
                        self.add_extra_mv_candidate_compound(
                            mr,
                            mc,
                            &mut ref_id,
                            &mut id_count,
                            &mut ref_diff,
                            &mut diff_count,
                        );
                        idx += if pass == 0 {
                            bw4(self.mi_sizes[mr * self.mi_cols + mc] as usize)
                        } else {
                            bh4(self.mi_sizes[mr * self.mi_cols + mc] as usize)
                        };
                    }
                }
                let mut combined = [[[0i32; 2]; 2]; 2];
                for list in 0..2 {
                    let mut cc = 0usize;
                    for i in 0..id_count[list] {
                        combined[cc][list] = ref_id[list][i];
                        cc += 1;
                    }
                    for i in 0..diff_count[list] {
                        if cc >= 2 {
                            break;
                        }
                        combined[cc][list] = ref_diff[list][i];
                        cc += 1;
                    }
                    while cc < 2 {
                        combined[cc][list] = st.global_mvs[list];
                        cc += 1;
                    }
                }
                if st.found == 1 {
                    let pick = if combined[0][0] == st.mvs[0][0] && combined[0][1] == st.mvs[0][1] {
                        1
                    } else {
                        0
                    };
                    st.mvs[1] = combined[pick];
                    st.weights[1] = 2;
                    st.found = 2;
                } else {
                    for i in 0..2 {
                        st.mvs[st.found] = combined[i];
                        st.weights[st.found] = 2;
                        st.found += 1;
                    }
                }
            } else {
                for pass in 0..2 {
                    let mut idx = 0usize;
                    while idx < num4x4 && st.found < 2 {
                        let (mr, mc) = if pass == 0 {
                            (self.mi_row as i32 - 1, self.mi_col as i32 + idx as i32)
                        } else {
                            (self.mi_row as i32 + idx as i32, self.mi_col as i32 - 1)
                        };
                        if !self.is_inside(mr, mc) {
                            break;
                        }
                        let (mr, mc) = (mr as usize, mc as usize);
                        self.add_extra_mv_candidate(&mut st, mr, mc);
                        idx += if pass == 0 {
                            bw4(self.mi_sizes[mr * self.mi_cols + mc] as usize)
                        } else {
                            bh4(self.mi_sizes[mr * self.mi_cols + mc] as usize)
                        };
                    }
                }
                for idx in st.found..2 {
                    st.mvs[idx][0] = st.global_mvs[0];
                }
            }
        }
        // Context and clamping process.
        for idx in 0..st.found {
            st.drl_ctx[idx] = if idx + 1 < st.found {
                let (w0, w1) = (st.weights[idx], st.weights[idx + 1]);
                if w0 >= REF_CAT_LEVEL {
                    if w1 < REF_CAT_LEVEL { 1 } else { 0 }
                } else {
                    2
                }
            } else {
                0
            };
        }
        let bw_ = block_w(self.mi_size) as i32;
        let bh_ = block_h(self.mi_size) as i32;
        let num_lists = if self.is_compound { 2 } else { 1 };
        for list in 0..num_lists {
            for idx in 0..st.found {
                st.mvs[idx][list][0] =
                    self.clamp_mv_row(st.mvs[idx][list][0], MV_BORDER + bh_ * 8);
                st.mvs[idx][list][1] =
                    self.clamp_mv_col(st.mvs[idx][list][1], MV_BORDER + bw_ * 8);
            }
        }
        let (new_ctx, ref_ctx) = if close_matches == 0 {
            ((total_matches.min(1)) as usize, total_matches as usize)
        } else if close_matches == 1 {
            ((3 - (num_new.min(1))) as usize, (2 + total_matches) as usize)
        } else {
            ((5 - (num_new.min(1))) as usize, 5usize)
        };
        st.new_mv_ctx = new_ctx;
        st.ref_mv_ctx = ref_ctx;
        Ok(st)
    }

    fn read_mv_component(&mut self, comp: usize) -> i32 {
        // MvCtx is MV_INTRABC_CONTEXT (separate CDF adaptation state) for
        // intra block copy, 0 otherwise (section 5.11.32).
        if self.use_intrabc {
            let sign = self.sd.read_symbol(&mut self.cdf.mv_sign_ib[comp]);
            let class = self.sd.read_symbol(&mut self.cdf.mv_class_ib[comp]) as i32;
            let mag = if class == 0 {
                let bit = self.sd.read_symbol(&mut self.cdf.mv_class0_bit_ib[comp]) as i32;
                let fr = if self.hdr.force_integer_mv {
                    3
                } else {
                    self.sd.read_symbol(&mut self.cdf.mv_class0_fr_ib[comp][bit as usize]) as i32
                };
                let hp = if self.hdr.allow_high_precision_mv {
                    self.sd.read_symbol(&mut self.cdf.mv_class0_hp_ib[comp]) as i32
                } else {
                    1
                };
                ((bit << 3) | (fr << 1) | hp) + 1
            } else {
                let mut d = 0i32;
                for i in 0..class as usize {
                    let bit = self.sd.read_symbol(&mut self.cdf.mv_bit_ib[comp][i]) as i32;
                    d |= bit << i;
                }
                let mut m = CLASS0_SIZE << (class + 2);
                let fr = if self.hdr.force_integer_mv {
                    3
                } else {
                    self.sd.read_symbol(&mut self.cdf.mv_fr_ib[comp]) as i32
                };
                let hp = if self.hdr.allow_high_precision_mv {
                    self.sd.read_symbol(&mut self.cdf.mv_hp_ib[comp]) as i32
                } else {
                    1
                };
                m += ((d << 3) | (fr << 1) | hp) + 1;
                m
            };
            return if sign != 0 { -mag } else { mag };
        }
        let sign = self.sd.read_symbol(&mut self.cdf.mv_sign[comp]);
        let class = self.sd.read_symbol(&mut self.cdf.mv_class[comp]) as i32;
        let mag = if class == 0 {
            let bit = self.sd.read_symbol(&mut self.cdf.mv_class0_bit[comp]) as i32;
            let fr = if self.hdr.force_integer_mv {
                3
            } else {
                self.sd.read_symbol(&mut self.cdf.mv_class0_fr[comp][bit as usize]) as i32
            };
            let hp = if self.hdr.allow_high_precision_mv {
                self.sd.read_symbol(&mut self.cdf.mv_class0_hp[comp]) as i32
            } else {
                1
            };
            ((bit << 3) | (fr << 1) | hp) + 1
        } else {
            let mut d = 0i32;
            for i in 0..class as usize {
                let bit = self.sd.read_symbol(&mut self.cdf.mv_bit[comp][i]) as i32;
                d |= bit << i;
            }
            let mut m = CLASS0_SIZE << (class + 2);
            let fr = if self.hdr.force_integer_mv {
                3
            } else {
                self.sd.read_symbol(&mut self.cdf.mv_fr[comp]) as i32
            };
            let hp = if self.hdr.allow_high_precision_mv {
                self.sd.read_symbol(&mut self.cdf.mv_hp[comp]) as i32
            } else {
                1
            };
            m += ((d << 3) | (fr << 1) | hp) + 1;
            m
        };
        let out = if sign != 0 { -mag } else { mag };
        out
    }


    fn read_mv(&mut self, list: usize, pred: [i32; 2]) {
        let joint = if self.use_intrabc {
            self.sd.read_symbol(&mut self.cdf.mv_joint_ib)
        } else {
            self.sd.read_symbol(&mut self.cdf.mv_joint)
        };
        let mut diff = [0i32; 2];
        if joint == 2 || joint == 3 {
            diff[0] = self.read_mv_component(0);
        }
        if joint == 1 || joint == 3 {
            diff[1] = self.read_mv_component(1);
        }
        self.mv_cur[list] = [pred[0] + diff[0], pred[1] + diff[1]];
    }

    fn get_mode(&self, ref_list: usize) -> usize {
        let ym = self.y_mode;
        if ref_list == 0 {
            if ym < NEAREST_NEARESTMV {
                ym
            } else if ym == NEW_NEWMV || ym == NEW_NEARESTMV || ym == NEW_NEARMV {
                NEWMV
            } else if ym == NEAREST_NEARESTMV || ym == NEAREST_NEWMV {
                NEARESTMV
            } else if ym == NEAR_NEARMV || ym == NEAR_NEWMV {
                NEARMV
            } else {
                GLOBALMV
            }
        } else if ym == NEW_NEWMV || ym == NEAREST_NEWMV || ym == NEAR_NEWMV {
            NEWMV
        } else if ym == NEAREST_NEARESTMV || ym == NEW_NEARESTMV {
            NEARESTMV
        } else if ym == NEAR_NEARMV || ym == NEW_NEARMV {
            NEARMV
        } else {
            GLOBALMV
        }
    }

    fn assign_mv(&mut self, st: &MvStack, ref_mv_idx: usize) {
        if self.use_intrabc {
            let mut pred = if st.found > 0 { st.mvs[0][0] } else { [0, 0] };
            if pred == [0, 0] && st.found > 1 {
                pred = st.mvs[1][0];
            }
            if pred == [0, 0] {
                let sb4 = self.sb_size4 as i32;
                if (self.mi_row as i32) - sb4 < self.mi_row_start as i32 {
                    pred = [0, -(sb4 * MI_SIZE as i32 + INTRABC_DELAY_PIXELS) * 8];
                } else {
                    pred = [-(sb4 * MI_SIZE as i32 * 8), 0];
                }
            }
            self.read_mv(0, pred);
            return;
        }
        let lists = if self.is_compound { 2 } else { 1 };
        for list in 0..lists {
            let comp_mode = self.get_mode(list);
            let pred = if comp_mode == GLOBALMV {
                st.global_mvs[list]
            } else {
                let mut pos = if comp_mode == NEARESTMV { 0 } else { ref_mv_idx };
                if comp_mode == NEWMV && st.found <= 1 {
                    pos = 0;
                }
                st.mvs[pos][list]
            };
            if comp_mode == NEWMV {
                self.read_mv(list, pred);
            } else {
                self.mv_cur[list] = pred;
            }
        }
    }

    /// `is_mv_valid()` (section 6.10.25), without which intra block copy could
    /// read samples that another tile is still decoding.
    fn check_mv(&self) -> Result<()> {
        let mvs = &self.mv_cur[..1 + self.is_compound as usize];
        if mvs.iter().flatten().any(|v| v.abs() >= 1 << 14) {
            return Err(Error::Invalid("motion vector is out of range"));
        }
        let at = BlockCopy {
            row: self.mi_row,
            col: self.mi_col,
            size: self.mi_size,
            chroma_x: self.has_chroma && self.subsampling_x(),
            chroma_y: self.has_chroma && self.subsampling_y(),
            rows: self.mi_row_start..self.mi_row_end,
            cols: self.mi_col_start..self.mi_col_end,
            sb128: self.sb_size4 == 32,
        };
        if self.use_intrabc && !at.allows(self.mv_cur[0]) {
            return Err(Error::Invalid("block copy from samples that are not available"));
        }
        Ok(())
    }

    fn has_overlappable_candidates(&self) -> bool {
        if self.avail_u {
            let w4v = bw4(self.mi_size);
            let mut x4 = self.mi_col;
            while x4 < (self.mi_cols).min(self.mi_col + w4v) {
                if self.ref_frames_mv[(self.mi_row - 1) * self.mi_cols + (x4 | 1)][0]
                    > INTRA_FRAME
                {
                    return true;
                }
                x4 += 2;
            }
        }
        if self.avail_l {
            let h4v = bh4(self.mi_size);
            let mut y4 = self.mi_row;
            while y4 < (self.mi_rows).min(self.mi_row + h4v) {
                if self.ref_frames_mv[(y4 | 1) * self.mi_cols + self.mi_col - 1][0]
                    > INTRA_FRAME
                {
                    return true;
                }
                y4 += 2;
            }
        }
        false
    }

    fn is_scaled_ref(&self, ref_frame: u8) -> bool {
        let buf = self.hdr.ref_frame_idx[(ref_frame - LAST_FRAME) as usize] as usize;
        let Some(r) = self.refs.get(buf).and_then(|o| o.as_ref()) else {
            return false;
        };
        let x_scale = ((r.upscaled_width << REF_SCALE_SHIFT)
            + (self.hdr.frame_width / 2))
            / self.hdr.frame_width.max(1);
        let y_scale = ((r.frame_height << REF_SCALE_SHIFT)
            + (self.hdr.frame_height / 2))
            / self.hdr.frame_height.max(1);
        let no_scale = 1u32 << REF_SCALE_SHIFT;
        x_scale != no_scale || y_scale != no_scale
    }

    fn read_motion_mode(&mut self) -> Result<()> {
        self.motion_mode = 0;
        if self.skip_mode || !self.hdr.is_motion_mode_switchable {
            return Ok(());
        }
        if block_w(self.mi_size).min(block_h(self.mi_size)) < 8 {
            return Ok(());
        }
        if !self.hdr.force_integer_mv
            && (self.y_mode == GLOBALMV || self.y_mode == GLOBAL_GLOBALMV)
            && self.hdr.gm_type[self.ref_frame[0] as usize] > GM_TRANSLATION
        {
            return Ok(());
        }
        if self.is_compound
            || self.ref_frame[1] == INTRA_FRAME
            || !self.has_overlappable_candidates()
        {
            return Ok(());
        }
        let (_, num_warp_samples) = self.find_warp_samples();
        if self.hdr.force_integer_mv
            || num_warp_samples == 0
            || !self.hdr.allow_warped_motion
            || self.is_scaled_ref(self.ref_frame[0])
        {
            let use_obmc = self.sd.read_symbol(&mut self.cdf.use_obmc[self.mi_size]);
            if use_obmc != 0 {
                self.motion_mode = 1;
            }
            return Ok(());
        }
        // motion_mode (0=SIMPLE, 1=OBMC, 2=LOCALWARP).
        let mm = self.sd.read_symbol(&mut self.cdf.motion_mode[self.mi_size]);
        self.motion_mode = mm;
        Ok(())
    }

    fn needs_interp_filter(&self) -> bool {
        let large = block_w(self.mi_size).min(block_h(self.mi_size)) >= 8;
        if self.skip_mode || self.motion_mode == 2 {
            return false;
        }
        if large && self.y_mode == GLOBALMV {
            return self.hdr.gm_type[self.ref_frame[0] as usize] == GM_TRANSLATION;
        }
        if large && self.y_mode == GLOBAL_GLOBALMV {
            return self.hdr.gm_type[self.ref_frame[0] as usize] == GM_TRANSLATION
                || self.hdr.gm_type[self.ref_frame[1] as usize] == GM_TRANSLATION;
        }
        true
    }

    fn interp_filter_ctx(&self, dir: usize) -> usize {
        let mut left_type = 3usize;
        let mut above_type = 3usize;
        if self.avail_l {
            let idx = self.mi_row * self.mi_cols + self.mi_col - 1;
            if self.ref_frames_mv[idx][0] == self.ref_frame[0]
                || self.ref_frames_mv[idx][1] == self.ref_frame[0]
            {
                left_type = self.interp_filters_mv[idx][dir] as usize;
            }
        }
        if self.avail_u {
            let idx = (self.mi_row - 1) * self.mi_cols + self.mi_col;
            if self.ref_frames_mv[idx][0] == self.ref_frame[0]
                || self.ref_frames_mv[idx][1] == self.ref_frame[0]
            {
                above_type = self.interp_filters_mv[idx][dir] as usize;
            }
        }
        let base = ((dir & 1) * 2 + (self.ref_frame[1] != NONE_REF_FRAME && self.ref_frame[1] > INTRA_FRAME) as usize) * 4;
        if left_type == above_type {
            base + left_type
        } else if left_type == 3 {
            base + above_type
        } else if above_type == 3 {
            base + left_type
        } else {
            base + 3
        }
    }

    fn comp_group_idx_ctx(&self) -> usize {
        let mut ctx = 0usize;
        if self.avail_u {
            let above_single = self.above_ref_frame[1] == NONE_REF_FRAME
                || self.above_ref_frame[1] <= INTRA_FRAME;
            if !above_single {
                ctx += self.comp_groups[(self.mi_row - 1) * self.mi_cols + self.mi_col] as usize;
            } else if self.above_ref_frame[0] == ALTREF_FRAME {
                ctx += 3;
            }
        }
        if self.avail_l {
            let left_single = self.left_ref_frame[1] == NONE_REF_FRAME
                || self.left_ref_frame[1] <= INTRA_FRAME;
            if !left_single {
                ctx += self.comp_groups[self.mi_row * self.mi_cols + self.mi_col - 1] as usize;
            } else if self.left_ref_frame[0] == ALTREF_FRAME {
                ctx += 3;
            }
        }
        ctx.min(5)
    }

    fn compound_idx_ctx(&self) -> usize {
        let hint = |r: u8| -> u32 {
            if r == INTRA_FRAME {
                self.hdr.order_hint
            } else {
                let buf = self.hdr.ref_frame_idx[(r - LAST_FRAME) as usize] as usize;
                self.refs
                    .get(buf)
                    .and_then(|o| o.as_ref())
                    .map(|x| x.order_hint)
                    .unwrap_or(0)
            }
        };
        let bits = self.seq.order_hint_bits as u32;
        let fwd = crate::frame::get_relative_dist(hint(self.ref_frame[0]), self.hdr.order_hint, bits).abs();
        let bck = crate::frame::get_relative_dist(hint(self.ref_frame[1]), self.hdr.order_hint, bits).abs();
        let mut ctx = if fwd == bck { 3usize } else { 0 };
        if self.avail_u {
            let above_single = self.above_ref_frame[1] == NONE_REF_FRAME
                || self.above_ref_frame[1] <= INTRA_FRAME;
            if !above_single {
                ctx += self.compound_idxs[(self.mi_row - 1) * self.mi_cols + self.mi_col] as usize;
            } else if self.above_ref_frame[0] == ALTREF_FRAME {
                ctx += 1;
            }
        }
        if self.avail_l {
            let left_single = self.left_ref_frame[1] == NONE_REF_FRAME
                || self.left_ref_frame[1] <= INTRA_FRAME;
            if !left_single {
                ctx += self.compound_idxs[self.mi_row * self.mi_cols + self.mi_col - 1] as usize;
            } else if self.left_ref_frame[0] == ALTREF_FRAME {
                ctx += 1;
            }
        }
        ctx
    }

    /// `read_compound_type()` (section 5.11.28).
    fn read_compound_type(&mut self) -> Result<()> {
        self.comp_group_idx = 0;
        self.compound_idx = 1;
        self.compound_type = COMPOUND_AVERAGE;
        if self.skip_mode {
            return Ok(());
        }
        if self.is_compound {
            let n = WEDGE_BITS[self.mi_size];
            if self.seq.enable_masked_compound {
                let ctx = self.comp_group_idx_ctx();
                self.comp_group_idx = self.sd.read_symbol(&mut self.cdf.comp_group_idx[ctx]) as u8;
            }
            if self.comp_group_idx == 0 {
                if self.seq.enable_jnt_comp {
                    let ctx = self.compound_idx_ctx();
                    self.compound_idx = self.sd.read_symbol(&mut self.cdf.compound_idx[ctx]) as u8;
                    self.compound_type = if self.compound_idx != 0 {
                        COMPOUND_AVERAGE
                    } else {
                        COMPOUND_DISTANCE
                    };
                }
            } else if n == 0 {
                self.compound_type = COMPOUND_DIFFWTD;
            } else {
                self.compound_type =
                    self.sd.read_symbol(&mut self.cdf.compound_type[self.mi_size]);
            }
            if self.compound_type == COMPOUND_WEDGE {
                self.wedge_index =
                    self.sd.read_symbol(&mut self.cdf.wedge_index[self.mi_size]) as u8;
                self.wedge_sign = self.sd.read_literal(1) != 0;
            } else if self.compound_type == COMPOUND_DIFFWTD {
                self.mask_type = self.sd.read_literal(1) as u8;
            }
        } else if self.interintra {
            self.compound_type = if self.wedge_interintra {
                COMPOUND_WEDGE
            } else {
                COMPOUND_INTRA
            };
        }
        Ok(())
    }

    fn inter_block_mode_info(&mut self) -> Result<()> {
        self.palette_size_y = 0;
        self.palette_size_uv = 0;
        self.read_ref_frames()?;
        self.is_compound = self.ref_frame[1] != NONE_REF_FRAME && self.ref_frame[1] > INTRA_FRAME;
        let st = self.find_mv_stack()?;
        if self.skip_mode {
            self.y_mode = NEAREST_NEARESTMV;
        } else if self.seg_feature_active_idx(self.segment_id, SEG_LVL_SKIP)
            || self.seg_feature_active_idx(self.segment_id, SEG_LVL_GLOBALMV)
        {
            self.y_mode = GLOBALMV;
        } else if self.is_compound {
            const COMPOUND_MODE_CTX_MAP: [[usize; 5]; 3] = [
                [0, 1, 1, 1, 1],
                [1, 2, 3, 4, 4],
                [4, 4, 5, 6, 7],
            ];
            let ctx = COMPOUND_MODE_CTX_MAP[(st.ref_mv_ctx >> 1).min(2)][st.new_mv_ctx.min(4)];
            let cm = self.sd.read_symbol(&mut self.cdf.compound_mode[ctx]);
            self.y_mode = NEAREST_NEARESTMV + cm as usize;
        } else {
            let new_mv = self.sd.read_symbol(&mut self.cdf.new_mv[st.new_mv_ctx]);
            if new_mv == 0 {
                self.y_mode = NEWMV;
            } else {
                let zero_mv = self.sd.read_symbol(&mut self.cdf.zero_mv[st.zero_mv_ctx]);
                if zero_mv == 0 {
                    self.y_mode = GLOBALMV;
                } else {
                    let ref_mv = self.sd.read_symbol(&mut self.cdf.ref_mv[st.ref_mv_ctx]);
                    self.y_mode = if ref_mv == 0 { NEARESTMV } else { NEARMV };
                }
            }
        }
        let mut ref_mv_idx = 0usize;
        if self.y_mode == NEWMV || self.y_mode == NEW_NEWMV {
            for idx in 0..2 {
                if st.found > idx + 1 {
                    let d = self.sd.read_symbol(&mut self.cdf.drl_mode[st.drl_ctx[idx]]);
                    if d == 0 {
                        ref_mv_idx = idx;
                        break;
                    }
                    ref_mv_idx = idx + 1;
                }
            }
        } else if self.y_mode == NEARMV
            || self.y_mode == NEAR_NEARMV
            || self.y_mode == NEAR_NEWMV
            || self.y_mode == NEW_NEARMV
        {
            ref_mv_idx = 1;
            for idx in 1..3 {
                if st.found > idx + 1 {
                    let d = self.sd.read_symbol(&mut self.cdf.drl_mode[st.drl_ctx[idx]]);
                    if d == 0 {
                        ref_mv_idx = idx;
                        break;
                    }
                    ref_mv_idx = idx + 1;
                }
            }
        }
        self.assign_mv(&st, ref_mv_idx);
        self.check_mv()?;
        // read_interintra_mode (section 5.11.27).
        self.interintra = false;
        self.wedge_interintra = false;
        if !self.skip_mode
            && self.seq.enable_interintra_compound
            && !self.is_compound
            && self.mi_size >= BLOCK_8X8
            && self.mi_size <= BLOCK_32X32
        {
            let ctx = (SIZE_GROUP[self.mi_size] - 1) as usize;
            if self.sd.read_symbol(&mut self.cdf.inter_intra[ctx]) != 0 {
                self.interintra = true;
                self.interintra_mode =
                    self.sd.read_symbol(&mut self.cdf.inter_intra_mode[ctx]) as u8;
                self.ref_frame[1] = INTRA_FRAME;
                self.angle_delta_y = 0;
                self.angle_delta_uv = 0;
                self.use_filter_intra = false;
                self.wedge_interintra =
                    self.sd.read_symbol(&mut self.cdf.wedge_inter_intra[self.mi_size]) != 0;
                if self.wedge_interintra {
                    self.wedge_index =
                        self.sd.read_symbol(&mut self.cdf.wedge_index[self.mi_size]) as u8;
                    self.wedge_sign = false;
                }
            }
        }
        self.read_motion_mode()?;
        self.read_compound_type()?;
        if self.hdr.is_filter_switchable {
            let dirs = if self.seq.enable_dual_filter { 2 } else { 1 };
            for dir in 0..dirs {
                self.interp_cur[dir] = if self.needs_interp_filter() {
                    let ctx = self.interp_filter_ctx(dir);
                    let v = self.sd.read_symbol(&mut self.cdf.interp_filter[ctx]);
                    v
                } else {
                    0
                };
            }
            if dirs == 1 {
                self.interp_cur[1] = self.interp_cur[0];
            }
        } else {
            self.interp_cur = [self.hdr.interpolation_filter; 2];
        }
        Ok(())
    }

    fn read_skip(&mut self) -> Result<()> {
        if self.hdr.seg_id_pre_skip
            && self.seg_feature_active_idx(self.segment_id, SEG_LVL_SKIP)
        {
            self.skip = true;
            return Ok(());
        }
        let above = if self.avail_u {
            self.skips[(self.mi_row - 1) * self.mi_cols + self.mi_col] as usize
        } else {
            0
        };
        let left = if self.avail_l {
            self.skips[self.mi_row * self.mi_cols + self.mi_col - 1] as usize
        } else {
            0
        };
        let sym = self.sd.read_symbol(&mut self.cdf.skip[above + left]);
        self.skip = sym != 0;
        Ok(())
    }

    fn read_cdef(&mut self) -> Result<()> {
        if self.skip || self.hdr.coded_lossless || !self.seq.enable_cdef || self.hdr.allow_intrabc {
            return Ok(());
        }
        // Section 5.11.55: one index per 64x64 luma block, coded once and
        // copied to every 64-aligned position covered by this block.
        let cdef_size4 = 16;
        let cdef_mask4 = !(cdef_size4 - 1);
        let r = self.mi_row & cdef_mask4;
        let c = self.mi_col & cdef_mask4;
        if self.cdef_idx[r * self.mi_cols + c] == -1 {
            let idx = self.sd.read_literal(self.hdr.cdef_bits as u32) as i8;
            let w4 = bw4(self.mi_size);
            let h4 = bh4(self.mi_size);
            let mut i = r;
            while i < r + h4 {
                let mut j = c;
                while j < c + w4 {
                    if i < self.mi_rows && j < self.mi_cols {
                        self.cdef_idx[i * self.mi_cols + j] = idx;
                    }
                    j += cdef_size4;
                }
                i += cdef_size4;
            }
        }
        Ok(())
    }

    fn read_delta_qindex(&mut self) -> Result<()> {
        let sb = if self.seq.use_128x128_superblock { BLOCK_128X128 } else { BLOCK_64X64 };
        if self.mi_size == sb && self.skip {
            return Ok(());
        }
        if !self.read_deltas {
            return Ok(());
        }
        let mut delta_q_abs = self.sd.read_symbol(&mut self.cdf.delta_q) as i32;
        if delta_q_abs == DELTA_Q_SMALL {
            let rem = self.sd.read_literal(3) as i32 + 1;
            delta_q_abs = self.sd.read_literal(rem as u32) as i32 + (1 << rem) + 1;
        }
        if delta_q_abs != 0 {
            let sign = self.sd.read_bool();
            let reduced = if sign != 0 { -delta_q_abs } else { delta_q_abs };
            self.current_qindex = clip3(
                1,
                255,
                self.current_qindex + (reduced << self.hdr.delta_q_res),
            );
        }
        Ok(())
    }

    fn read_delta_lf(&mut self) -> Result<()> {
        let sb = if self.seq.use_128x128_superblock { BLOCK_128X128 } else { BLOCK_64X64 };
        if self.mi_size == sb && self.skip {
            return Ok(());
        }
        if !(self.read_deltas && self.hdr.delta_lf_present) {
            return Ok(());
        }
        let frame_lf_count = if self.hdr.delta_lf_multi {
            if self.num_planes() > 1 { FRAME_LF_COUNT } else { FRAME_LF_COUNT - 2 }
        } else {
            1
        };
        for i in 0..frame_lf_count {
            let cdf = if self.hdr.delta_lf_multi {
                &mut self.cdf.delta_lf_multi[i]
            } else {
                &mut self.cdf.delta_lf
            };
            let mut delta_lf_abs = self.sd.read_symbol(cdf) as i32;
            if delta_lf_abs == DELTA_LF_SMALL {
                let rem = self.sd.read_literal(3) as i32 + 1;
                delta_lf_abs = self.sd.read_literal(rem as u32) as i32 + (1 << rem) + 1;
            }
            if delta_lf_abs != 0 {
                let sign = self.sd.read_bool();
                let reduced = if sign != 0 { -delta_lf_abs } else { delta_lf_abs };
                self.delta_lf[i] = clip3(
                    -MAX_LOOP_FILTER,
                    MAX_LOOP_FILTER,
                    self.delta_lf[i] + (reduced << self.hdr.delta_lf_res),
                );
            }
        }
        Ok(())
    }

    fn intra_angle_info_y(&mut self) -> Result<()> {
        self.angle_delta_y = 0;
        if self.mi_size >= BLOCK_8X8 && is_directional_mode(self.y_mode) {
            let sym = self
                .sd
                .read_symbol(&mut self.cdf.angle_delta[self.y_mode - V_PRED]);
            self.angle_delta_y = sym as i32 - MAX_ANGLE_DELTA;
        }
        Ok(())
    }

    fn intra_angle_info_uv(&mut self) -> Result<()> {
        self.angle_delta_uv = 0;
        if self.has_chroma && self.mi_size >= BLOCK_8X8 && is_directional_mode(self.uv_mode) {
            let sym = self
                .sd
                .read_symbol(&mut self.cdf.angle_delta[self.uv_mode - V_PRED]);
            self.angle_delta_uv = sym as i32 - MAX_ANGLE_DELTA;
        }
        Ok(())
    }

    fn read_cfl_alphas(&mut self) -> Result<()> {
        // Section 5.11.33 and CDF selection: the U and V alphas use
        // different contexts, (signU-1)*3+signV and (signV-1)*3+signU.
        let signs = self.sd.read_symbol(&mut self.cdf.cfl_sign) as i32;
        let sign_u = (signs + 1) / 3;
        let sign_v = (signs + 1) % 3;
        if sign_u != 0 {
            let ctx = ((sign_u - 1) * 3 + sign_v) as usize;
            let a = self.sd.read_symbol(&mut self.cdf.cfl_alpha[ctx]) as i32;
            self.cfl_alpha_u = if sign_u == 1 { -(1 + a) } else { 1 + a };
        } else {
            self.cfl_alpha_u = 0;
        }
        if sign_v != 0 {
            let ctx = ((sign_v - 1) * 3 + sign_u) as usize;
            let a = self.sd.read_symbol(&mut self.cdf.cfl_alpha[ctx]) as i32;
            self.cfl_alpha_v = if sign_v == 1 { -(1 + a) } else { 1 + a };
        } else {
            self.cfl_alpha_v = 0;
        }
        Ok(())
    }

    fn palette_mode_info(&mut self) -> Result<()> {
        // Section 5.11.32: palette mode is only coded for blocks between
        // 8x8 and 64x64 samples when screen content tools are allowed.
        if !self.hdr.allow_screen_content_tools
            || self.mi_size < BLOCK_8X8
            || block_w(self.mi_size) > 64
            || block_h(self.mi_size) > 64
        {
            return Ok(());
        }
        let bsize_ctx = mi_w_log2(self.mi_size) + mi_h_log2(self.mi_size) - 2;
        let bit_depth = self.bit_depth() as u32;
        if self.y_mode == DC_PRED {
            let above = if self.avail_u {
                (self.palette_sizes_y[(self.mi_row - 1) * self.mi_cols + self.mi_col] > 0)
                    as usize
            } else {
                0
            };
            let left = if self.avail_l {
                (self.palette_sizes_y[self.mi_row * self.mi_cols + self.mi_col - 1] > 0)
                    as usize
            } else {
                0
            };
            let ctx = above + left;
            let has = self
                .sd
                .read_symbol(&mut self.cdf.palette_y_mode[bsize_ctx][ctx]);
            if has != 0 {
                let size = self.sd.read_symbol(&mut self.cdf.palette_y_size[bsize_ctx]) as usize + 2;
                self.palette_colors_y = self.read_palette_colors(0, size, true);
                self.palette_size_y = size;
            }
        }
        if self.has_chroma && self.uv_mode == DC_PRED {
            let ctx = (self.palette_size_y > 0) as usize;
            let has = self.sd.read_symbol(&mut self.cdf.palette_uv_mode[ctx]);
            if has != 0 {
                let size =
                    self.sd.read_symbol(&mut self.cdf.palette_uv_size[bsize_ctx]) as usize + 2;
                self.palette_colors_u = self.read_palette_colors(1, size, false);
                self.palette_size_uv = size;
                // V colors: delta coded against the previous V color, or
                // literals when delta_encode_palette_colors_v is 0.
                if self.sd.read_literal(1) != 0 {
                    let max_val = 1i32 << bit_depth;
                    let mut palette_bits = (bit_depth as i32 - 4)
                        + self.sd.read_literal(2) as i32;
                    let _ = &mut palette_bits;
                    self.palette_colors_v[0] = self.sd.read_literal(bit_depth) as i32;
                    for idx in 1..size {
                        let mut delta = self.sd.read_literal(palette_bits as u32) as i32;
                        if delta != 0 && self.sd.read_literal(1) != 0 {
                            delta = -delta;
                        }
                        let mut val = self.palette_colors_v[idx - 1] + delta;
                        if val < 0 {
                            val += max_val;
                        }
                        if val >= max_val {
                            val -= max_val;
                        }
                        self.palette_colors_v[idx] = self.clip1(val);
                    }
                } else {
                    for idx in 0..size {
                        self.palette_colors_v[idx] = self.sd.read_literal(bit_depth) as i32;
                    }
                }
            }
        }
        Ok(())
    }

    /// `get_palette_cache(plane)`: merge the sorted unique colors of the
    /// above and left blocks (section 5.11.32).
    fn get_palette_cache(&self, plane: usize) -> Vec<i32> {
        let mut above_colors: &[u16] = &[];
        let mut left_colors: &[u16] = &[];
        if (self.mi_row * MI_SIZE) % 64 != 0 && self.mi_row > 0 {
            let (sizes, colors) = if plane == 0 {
                (
                    &self.palette_sizes_y,
                    &self.pal_colors_y_cell,
                )
            } else {
                (
                    &self.palette_sizes_uv,
                    &self.pal_colors_u_cell,
                )
            };
            let idx = (self.mi_row - 1) * self.mi_cols + self.mi_col;
            let n = sizes[idx] as usize;
            if n > 0 {
                above_colors = &colors[idx][..n];
            }
        }
        if self.avail_l {
            let (sizes, colors) = if plane == 0 {
                (
                    &self.palette_sizes_y,
                    &self.pal_colors_y_cell,
                )
            } else {
                (
                    &self.palette_sizes_uv,
                    &self.pal_colors_u_cell,
                )
            };
            let idx = self.mi_row * self.mi_cols + self.mi_col - 1;
            let n = sizes[idx] as usize;
            if n > 0 {
                left_colors = &colors[idx][..n];
            }
        }
        let mut out: Vec<i32> = Vec::new();
        let (mut a, mut l) = (0usize, 0usize);
        while a < above_colors.len() && l < left_colors.len() {
            let (av, lv) = (above_colors[a] as i32, left_colors[l] as i32);
            if lv < av {
                if out.last() != Some(&lv) {
                    out.push(lv);
                }
                l += 1;
            } else {
                if out.last() != Some(&av) {
                    out.push(av);
                }
                a += 1;
                if lv == av {
                    l += 1;
                }
            }
        }
        while a < above_colors.len() {
            let v = above_colors[a] as i32;
            a += 1;
            if out.last() != Some(&v) {
                out.push(v);
            }
        }
        while l < left_colors.len() {
            let v = left_colors[l] as i32;
            l += 1;
            if out.last() != Some(&v) {
                out.push(v);
            }
        }
        out
    }

    /// Read `size` palette colors for Y (`is_y`) or U, from cache hits,
    /// one literal, and delta-coded literals; returns them sorted.
    fn read_palette_colors(&mut self, plane: usize, size: usize, is_y: bool) -> [i32; 8] {
        let bit_depth = self.bit_depth() as u32;
        let cache = self.get_palette_cache(plane);
        let mut colors = [0i32; 8];
        let mut idx = 0usize;
        for &c in cache.iter() {
            if idx >= size {
                break;
            }
            if self.sd.read_literal(1) != 0 {
                colors[idx] = c;
                idx += 1;
            }
        }
        if idx < size {
            colors[idx] = self.sd.read_literal(bit_depth) as i32;
            idx += 1;
        }
        let mut palette_bits = 0i32;
        if idx < size {
            palette_bits = (bit_depth as i32 - 3) + self.sd.read_literal(2) as i32;
        }
        while idx < size {
            // Y deltas are incremented by one; U deltas are not (5.11.32).
            let delta =
                self.sd.read_literal(palette_bits as u32) as i32 + if is_y { 1 } else { 0 };
            colors[idx] = self.clip1(colors[idx - 1] + delta);
            let mut range = (1i32 << bit_depth) - colors[idx];
            if is_y {
                range -= 1;
            }
            let ceil_log2 = if range <= 1 {
                0
            } else {
                floor_log2((range - 1) as u32) as i32 + 1
            };
            palette_bits = palette_bits.min(ceil_log2);
            idx += 1;
        }
        colors[..size].sort_unstable();
        colors
    }

    fn filter_intra_mode_info(&mut self) -> Result<()> {
        self.use_filter_intra = false;
        if self.seq.enable_filter_intra
            && self.y_mode == DC_PRED
            && self.palette_size_y == 0
            && block_w(self.mi_size).max(block_h(self.mi_size)) <= 32
        {
            let sym = self
                .sd
                .read_symbol(&mut self.cdf.filter_intra[self.mi_size]);
            self.use_filter_intra = sym != 0;
            if self.use_filter_intra {
                self.filter_intra_mode =
                    self.sd.read_symbol(&mut self.cdf.filter_intra_mode) as usize;
            }
        }
        Ok(())
    }

    fn palette_tokens(&mut self) -> Result<()> {
        // Section 5.11.33: diagonal (anti-diagonal) scan of color indices.
        let block_h = block_h(self.mi_size);
        let block_w = block_w(self.mi_size);
        let onscreen_h = block_h.min((self.mi_rows - self.mi_row) * MI_SIZE);
        let onscreen_w = block_w.min((self.mi_cols - self.mi_col) * MI_SIZE);
        if self.palette_size_y > 0 {
            let size = self.palette_size_y;
            self.color_map_y[0] = self.read_ns_arith(size) as u8;
            for i in 1..onscreen_h + onscreen_w - 1 {
                let j_start = i.min(onscreen_w - 1);
                let j_end = (i as i32 - onscreen_h as i32 + 1).max(0) as usize;
                for j in (j_end..=j_start).rev() {
                    let (order, ctx) = self.palette_color_context(&self.color_map_y, i - j, j, size);
                    let sym = self.read_palette_color_y(size, ctx);
                    self.color_map_y[(i - j) * 64 + j] = order[sym as usize];
                }
            }
            for i in 0..onscreen_h {
                for j in onscreen_w..block_w {
                    self.color_map_y[i * 64 + j] = self.color_map_y[i * 64 + onscreen_w - 1];
                }
            }
            for i in onscreen_h..block_h {
                for j in 0..block_w {
                    self.color_map_y[i * 64 + j] = self.color_map_y[(onscreen_h - 1) * 64 + j];
                }
            }
        }
        if self.palette_size_uv > 0 {
            let size = self.palette_size_uv;
            let subx = self.subsampling_x() as usize;
            let suby = self.subsampling_y() as usize;
            let mut bh = block_h >> suby;
            let mut bw = block_w >> subx;
            let mut oh = onscreen_h >> suby;
            let mut ow = onscreen_w >> subx;
            if bw < 4 {
                bw += 2;
                ow += 2;
            }
            if bh < 4 {
                bh += 2;
                oh += 2;
            }
            self.color_map_uv[0] = self.read_ns_arith(size) as u8;
            for i in 1..oh + ow - 1 {
                let j_start = i.min(ow - 1);
                let j_end = (i as i32 - oh as i32 + 1).max(0) as usize;
                for j in (j_end..=j_start).rev() {
                    let (order, ctx) =
                        self.palette_color_context(&self.color_map_uv, i - j, j, size);
                    let sym = self.read_palette_color_uv(size, ctx);
                    self.color_map_uv[(i - j) * 64 + j] = order[sym as usize];
                }
            }
            for i in 0..oh {
                for j in ow..bw {
                    self.color_map_uv[i * 64 + j] = self.color_map_uv[i * 64 + ow - 1];
                }
            }
            for i in oh..bh {
                for j in 0..bw {
                    self.color_map_uv[i * 64 + j] = self.color_map_uv[(oh - 1) * 64 + j];
                }
            }
        }
        Ok(())
    }

    /// `NS(n)` with arithmetic-coded bits (section 5.4.2).
    fn read_ns_arith(&mut self, n: usize) -> usize {
        let w = floor_log2(n as u32) + 1;
        let m = (1 << w) - n as u32;
        let v = self.sd.read_literal(w - 1);
        if v < m {
            return v as usize;
        }
        let extra = self.sd.read_literal(1);
        ((v << 1) - m + extra) as usize
    }

    /// `get_palette_color_context()` (section 5.11.33): score the neighbors,
    /// produce the color order and the CDF context for the next index.
    fn palette_color_context(&self, map: &[u8], r: usize, c: usize, n: usize) -> ([u8; 8], usize) {
        let mut scores = [0i32; 8];
        let mut order = [0u8, 1, 2, 3, 4, 5, 6, 7];
        if c > 0 {
            scores[map[r * 64 + c - 1] as usize] += 2;
        }
        if r > 0 && c > 0 {
            scores[map[(r - 1) * 64 + c - 1] as usize] += 1;
        }
        if r > 0 {
            scores[map[(r - 1) * 64 + c] as usize] += 2;
        }
        for i in 0..3 {
            let mut max_score = scores[i];
            let mut max_idx = i;
            for j in i + 1..n {
                if scores[j] > max_score {
                    max_score = scores[j];
                    max_idx = j;
                }
            }
            if max_idx != i {
                let max_color_order = order[max_idx];
                for k in (i + 1..=max_idx).rev() {
                    scores[k] = scores[k - 1];
                    order[k] = order[k - 1];
                }
                scores[i] = max_score;
                order[i] = max_color_order;
            }
        }
        let hash = (scores[0] + scores[1] * 2 + scores[2] * 2) as usize;
        const PALETTE_COLOR_CONTEXT: [i32; 9] = [-1, -1, 0, -1, -1, 4, 3, 2, 1];
        let ctx = PALETTE_COLOR_CONTEXT[hash.min(8)].max(0) as usize;
        (order, ctx)
    }

    fn read_palette_color_y(&mut self, size: usize, ctx: usize) -> u8 {
        let cdf: &mut [u16] = match size {
            2 => &mut self.cdf.palette_size_2_y_color[ctx],
            3 => &mut self.cdf.palette_size_3_y_color[ctx],
            4 => &mut self.cdf.palette_size_4_y_color[ctx],
            5 => &mut self.cdf.palette_size_5_y_color[ctx],
            6 => &mut self.cdf.palette_size_6_y_color[ctx],
            7 => &mut self.cdf.palette_size_7_y_color[ctx],
            _ => &mut self.cdf.palette_size_8_y_color[ctx],
        };
        self.sd.read_symbol(cdf)
    }

    fn read_palette_color_uv(&mut self, size: usize, ctx: usize) -> u8 {
        let cdf: &mut [u16] = match size {
            2 => &mut self.cdf.palette_size_2_uv_color[ctx],
            3 => &mut self.cdf.palette_size_3_uv_color[ctx],
            4 => &mut self.cdf.palette_size_4_uv_color[ctx],
            5 => &mut self.cdf.palette_size_5_uv_color[ctx],
            6 => &mut self.cdf.palette_size_6_uv_color[ctx],
            7 => &mut self.cdf.palette_size_7_uv_color[ctx],
            _ => &mut self.cdf.palette_size_8_uv_color[ctx],
        };
        self.sd.read_symbol(cdf)
    }

    fn read_block_tx_size(&mut self) -> Result<()> {
        // Section 5.11.34: inter blocks in TX-select mode use the variable
        // transform-size tree (`read_var_tx_size`, `txfm_split` symbols).
        // Every other block (including all intra blocks) takes the single
        // TxSize via `read_tx_size` and records it in InterTxSizes for
        // later tx-depth contexts.
        if self.hdr.tx_mode == TxMode::Select
            && self.mi_size > BLOCK_4X4
            && self.is_inter
            && !self.skip
            && !self.lossless
        {
            let max_tx_sz = max_tx_size_rect(self.mi_size);
            let tx_w4 = tx_w(max_tx_sz) / MI_SIZE;
            let tx_h4 = tx_h(max_tx_sz) / MI_SIZE;
            let bw = bw4(self.mi_size);
            let bh = bh4(self.mi_size);
            let mut row = self.mi_row;
            while row < self.mi_row + bh {
                let mut col = self.mi_col;
                while col < self.mi_col + bw {
                    self.read_var_tx_size(row, col, max_tx_sz, 0)?;
                    col += tx_w4;
                }
                row += tx_h4;
            }
        } else {
            self.read_tx_size(!self.skip || !self.is_inter)?;
            let bw = bw4(self.mi_size);
            let bh = bh4(self.mi_size);
            for y in 0..bh {
                for x in 0..bw {
                    if self.mi_row + y >= self.mi_rows || self.mi_col + x >= self.mi_cols {
                        continue;
                    }
                    self.inter_tx_sizes[(self.mi_row + y) * self.mi_cols + (self.mi_col + x)] =
                        self.tx_size as u8;
                }
            }
        }
        Ok(())
    }

    fn read_var_tx_size(&mut self, row: usize, col: usize, tx_sz: usize, depth: usize) -> Result<()> {
        // Section 5.11.34 `read_var_tx_size`.
        const MAX_VARTX_DEPTH: usize = 2;
        if row >= self.mi_rows || col >= self.mi_cols {
            return Ok(());
        }
        let txfm_split = if tx_sz == TX_4X4 || depth == MAX_VARTX_DEPTH {
            false
        } else {
            let ctx = self.txfm_split_ctx(row, col, tx_sz);
            self.sd.read_symbol(&mut self.cdf.txfm_split[ctx]) != 0
        };
        let w4 = tx_w(tx_sz) / MI_SIZE;
        let h4 = tx_h(tx_sz) / MI_SIZE;
        if txfm_split {
            let sub_tx_sz = split_tx_size(tx_sz);
            let step_w = tx_w(sub_tx_sz) / MI_SIZE;
            let step_h = tx_h(sub_tx_sz) / MI_SIZE;
            let mut i = 0;
            while i < h4 {
                let mut j = 0;
                while j < w4 {
                    self.read_var_tx_size(row + i, col + j, sub_tx_sz, depth + 1)?;
                    j += step_w;
                }
                i += step_h;
            }
        } else {
            for i in 0..h4 {
                for j in 0..w4 {
                    let r = row + i;
                    let c = col + j;
                    if r < self.mi_rows && c < self.mi_cols {
                        self.inter_tx_sizes[r * self.mi_cols + c] = tx_sz as u8;
                    }
                }
            }
            self.tx_size = tx_sz;
        }
        Ok(())
    }

    fn txfm_split_ctx(&self, row: usize, col: usize, tx_sz: usize) -> usize {
        // Section 8.3 `txfm_split` CDF selection.
        let above = (self.get_above_tx_width(row, col) < tx_w(tx_sz)) as usize;
        let left = (self.get_left_tx_height(row, col) < tx_h(tx_sz)) as usize;
        let size = block_w(self.mi_size).max(block_h(self.mi_size)).min(64);
        let max_tx_sz = if size <= 4 {
            0
        } else {
            size.trailing_zeros() as usize - 2
        };
        let sqr_up_diff = (tx_size_sqr_up(tx_sz) != max_tx_sz) as usize;
        sqr_up_diff * 3 + (TX_SIZES - 1 - max_tx_sz) * 6 + above + left
    }

    fn read_tx_size(&mut self, allow_select: bool) -> Result<()> {
        if self.lossless {
            self.tx_size = TX_4X4;
            return Ok(());
        }
        let max_rect = max_tx_size_rect(self.mi_size);
        let max_tx_depth = max_tx_depth(self.mi_size);
        self.tx_size = max_rect;
        if self.mi_size > BLOCK_4X4 && allow_select && self.hdr.tx_mode == TxMode::Select {
            let ctx = self.tx_depth_ctx(max_rect);
            let cdf: &mut [u16] = match max_tx_depth {
                4 => &mut self.cdf.tx_64x64[ctx],
                3 => &mut self.cdf.tx_32x32[ctx],
                2 => &mut self.cdf.tx_16x16[ctx],
                _ => &mut self.cdf.tx_8x8[ctx],
            };
            let depth = self.sd.read_symbol(cdf);
            for _ in 0..depth {
                self.tx_size = split_tx_size(self.tx_size);
            }
        }
        Ok(())
    }

    fn tx_depth_ctx(&self, max_rect: usize) -> usize {
        let max_w = tx_w(max_rect);
        let max_h = tx_h(max_rect);
        let above_w = if self.avail_u && self.is_inters[(self.mi_row - 1) * self.mi_cols + self.mi_col] != 0 {
            block_w(self.mi_sizes[(self.mi_row - 1) * self.mi_cols + self.mi_col] as usize)
        } else if self.avail_u {
            self.get_above_tx_width(self.mi_row, self.mi_col)
        } else {
            0
        };
        let left_h = if self.avail_l && self.is_inters[self.mi_row * self.mi_cols + self.mi_col - 1] != 0 {
            block_h(self.mi_sizes[self.mi_row * self.mi_cols + self.mi_col - 1] as usize)
        } else if self.avail_l {
            self.get_left_tx_height(self.mi_row, self.mi_col)
        } else {
            0
        };
        (above_w >= max_w) as usize + (left_h >= max_h) as usize
    }

    fn get_above_tx_width(&self, row: usize, col: usize) -> usize {
        if row == self.mi_row {
            if !self.avail_u {
                return 64;
            } else if self.skips[(row - 1) * self.mi_cols + col] != 0
                && self.is_inters[(row - 1) * self.mi_cols + col] != 0
            {
                return block_w(self.mi_sizes[(row - 1) * self.mi_cols + col] as usize);
            }
        }
        tx_w(self.inter_tx_sizes[(row - 1) * self.mi_cols + col] as usize)
    }

    fn get_left_tx_height(&self, row: usize, col: usize) -> usize {
        if col == self.mi_col {
            if !self.avail_l {
                return 64;
            } else if self.skips[row * self.mi_cols + col - 1] != 0
                && self.is_inters[row * self.mi_cols + col - 1] != 0
            {
                return block_h(self.mi_sizes[row * self.mi_cols + col - 1] as usize);
            }
        }
        tx_h(self.inter_tx_sizes[row * self.mi_cols + col - 1] as usize)
    }

    // ---- prediction -------------------------------------------------------


    /// `resolve_divisor()` (section 7.11.3.7).
    fn resolve_divisor(d: i64) -> (u32, i64) {
        let ad = d.abs();
        let n = if ad == 0 {
            0
        } else {
            63 - ad.leading_zeros()
        };
        let e = ad - (1i64 << n);
        let f = if n > DIV_LUT_BITS {
            ((e + (1i64 << (n - DIV_LUT_BITS - 1))) >> (n - DIV_LUT_BITS)) as usize
        } else {
            (e << (DIV_LUT_BITS - n)) as usize
        };
        let div_shift = n + DIV_LUT_PREC_BITS;
        let factor = DIV_LUT[f.min(256)] as i64;
        (div_shift, if d < 0 { -factor } else { factor })
    }

    /// `setup_shear()` (section 7.11.3.6). Returns (valid, [alpha,beta,gamma,delta]).
    fn setup_shear(params: [i32; 6]) -> (bool, [i32; 4]) {
        let ws = WARPEDMODEL_PREC_BITS as i32;
        let alpha0 = clip3(-32768, 32767, params[2] - (1 << ws));
        let beta0 = clip3(-32768, 32767, params[3]);
        let (div_shift, div_factor) = Self::resolve_divisor(params[2] as i64);
        let v = (params[4] as i64) << ws;
        let gamma0 = clip3(
            -32768,
            32767,
            round2_signed_i64(v * div_factor, div_shift) as i32,
        );
        let w = params[3] as i64 * params[4] as i64;
        let delta0 = clip3(
            -32768,
            32767,
            params[5] - round2_signed_i64(w * div_factor, div_shift) as i32 - (1 << ws),
        );
        let red = |x: i32| {
            (round2_signed_i64(x as i64, WARP_PARAM_REDUCE_BITS) as i32)
                << WARP_PARAM_REDUCE_BITS
        };
        let alpha = red(alpha0);
        let beta = red(beta0);
        let gamma = red(gamma0);
        let delta = red(delta0);
        let valid = 4 * alpha.abs() + 7 * beta.abs() < (1 << ws)
            && 4 * gamma.abs() + 4 * delta.abs() < (1 << ws);
        (valid, [alpha, beta, gamma, delta])
    }

    /// `add_sample()` (section 7.10.4.2) for find-warp-samples.
    fn add_warp_sample(
        &self,
        cand_list: &mut [[i32; 4]; LEAST_SQUARES_SAMPLES_MAX],
        num_samples: &mut usize,
        num_scanned: &mut usize,
        delta_row: i32,
        delta_col: i32,
    ) {
        if *num_scanned >= LEAST_SQUARES_SAMPLES_MAX {
            return;
        }
        let mv_row = self.mi_row as i32 + delta_row;
        let mv_col = self.mi_col as i32 + delta_col;
        if !self.is_inside(mv_row, mv_col) {
            return;
        }
        let cand_idx = (mv_row as usize) * self.mi_cols + mv_col as usize;
        if self.ref_frames_mv[cand_idx][0] != self.ref_frame[0] {
            return;
        }
        if self.ref_frames_mv[cand_idx][1] != NONE_REF_FRAME {
            return;
        }
        let cand_sz = self.mi_sizes[cand_idx] as usize;
        let cand_w4 = bw4(cand_sz) as i32;
        let cand_h4 = bh4(cand_sz) as i32;
        let cand_row = mv_row & !(cand_h4 - 1);
        let cand_col = mv_col & !(cand_w4 - 1);
        let cand_tl = (cand_row as usize) * self.mi_cols + cand_col as usize;
        let mid_y = cand_row * 4 + cand_h4 * 2 - 1;
        let mid_x = cand_col * 4 + cand_w4 * 2 - 1;
        let threshold = clip3(
            16,
            112,
            block_w(self.mi_size).max(block_h(self.mi_size)) as i32,
        );
        let cand_mv = self.mv[cand_tl][0];
        let cur_mv = self.mv_cur[0];
        let diff_row = (cand_mv[0] - cur_mv[0]).abs();
        let diff_col = (cand_mv[1] - cur_mv[1]).abs();
        let valid = diff_row + diff_col <= threshold;
        let cand = [
            mid_y * 8,
            mid_x * 8,
            mid_y * 8 + cand_mv[0],
            mid_x * 8 + cand_mv[1],
        ];
        *num_scanned += 1;
        if !valid && *num_scanned > 1 {
            return;
        }
        if *num_samples < LEAST_SQUARES_SAMPLES_MAX {
            cand_list[*num_samples] = cand;
        }
        if valid {
            *num_samples += 1;
        }
    }

    /// `find_warp_samples()` (section 7.10.4.1).
    fn find_warp_samples(&self) -> ([[i32; 4]; LEAST_SQUARES_SAMPLES_MAX], usize) {
        let mut cand_list = [[0i32; 4]; LEAST_SQUARES_SAMPLES_MAX];
        let mut num_samples = 0usize;
        let mut num_scanned = 0usize;
        let w4 = bw4(self.mi_size) as i32;
        let h4 = bh4(self.mi_size) as i32;
        let mut do_top_left = true;
        let mut do_top_right = true;
        if self.avail_u {
            let src_size = self.mi_sizes[(self.mi_row - 1) * self.mi_cols + self.mi_col] as usize;
            let src_w = bw4(src_size) as i32;
            if w4 <= src_w {
                let col_offset = -((self.mi_col as i32) & (src_w - 1));
                if col_offset < 0 {
                    do_top_left = false;
                }
                if col_offset + src_w > w4 {
                    do_top_right = false;
                }
                self.add_warp_sample(&mut cand_list, &mut num_samples, &mut num_scanned, -1, 0);
            } else {
                let mut i = 0i32;
                let end = w4.min(self.mi_cols as i32 - self.mi_col as i32);
                while i < end {
                    let sz = self.mi_sizes[(self.mi_row - 1) * self.mi_cols + self.mi_col + i as usize] as usize;
                    let sw = bw4(sz) as i32;
                    let mi_step = w4.min(sw);
                    self.add_warp_sample(&mut cand_list, &mut num_samples, &mut num_scanned, -1, i);
                    i += mi_step.max(1);
                }
            }
        }
        if self.avail_l {
            let src_size = self.mi_sizes[self.mi_row * self.mi_cols + self.mi_col - 1] as usize;
            let src_h = bh4(src_size) as i32;
            if h4 <= src_h {
                let row_offset = -((self.mi_row as i32) & (src_h - 1));
                if row_offset < 0 {
                    do_top_left = false;
                }
                self.add_warp_sample(&mut cand_list, &mut num_samples, &mut num_scanned, 0, -1);
            } else {
                let mut i = 0i32;
                let end = h4.min(self.mi_rows as i32 - self.mi_row as i32);
                while i < end {
                    let sz = self.mi_sizes[(self.mi_row + i as usize) * self.mi_cols + self.mi_col - 1] as usize;
                    let sh = bh4(sz) as i32;
                    let mi_step = h4.min(sh);
                    self.add_warp_sample(&mut cand_list, &mut num_samples, &mut num_scanned, i, -1);
                    i += mi_step.max(1);
                }
            }
        }
        if do_top_left {
            self.add_warp_sample(&mut cand_list, &mut num_samples, &mut num_scanned, -1, -1);
        }
        if do_top_right && w4.max(h4) <= 16 {
            self.add_warp_sample(&mut cand_list, &mut num_samples, &mut num_scanned, -1, w4);
        }
        if num_samples == 0 && num_scanned > 0 {
            num_samples = 1;
        }
        (cand_list, num_samples)
    }

    /// `warp_estimation()` (section 7.11.3.8): least-squares local warp fit.
    fn warp_estimation(
        &self,
        cand_list: &[[i32; 4]; LEAST_SQUARES_SAMPLES_MAX],
        num_samples: usize,
    ) -> ([i32; 6], bool) {
        let w4 = bw4(self.mi_size) as i64;
        let h4 = bh4(self.mi_size) as i64;
        let mid_y = self.mi_row as i64 * 4 + h4 * 2 - 1;
        let mid_x = self.mi_col as i64 * 4 + w4 * 2 - 1;
        let suy = mid_y * 8;
        let sux = mid_x * 8;
        let duy = suy + self.mv_cur[0][0] as i64;
        let dux = sux + self.mv_cur[0][1] as i64;
        let ls = |a: i64, b: i64| -> i64 { ((a * b) >> 2) + (a + b) };
        let (mut a00, mut a01, mut a11) = (0i64, 0i64, 0i64);
        let (mut bx0, mut bx1) = (0i64, 0i64);
        let (mut by0, mut by1) = (0i64, 0i64);
        for i in 0..num_samples {
            let sy = cand_list[i][0] as i64 - suy;
            let sx = cand_list[i][1] as i64 - sux;
            let dy = cand_list[i][2] as i64 - duy;
            let dx = cand_list[i][3] as i64 - dux;
            if (sx - dx).abs() < LS_MV_MAX as i64 && (sy - dy).abs() < LS_MV_MAX as i64 {
                a00 += ls(sx, sx) + 8;
                a01 += ls(sx, sy) + 4;
                a11 += ls(sy, sy) + 8;
                bx0 += ls(sx, dx) + 8;
                bx1 += ls(sy, dx) + 4;
                by0 += ls(sx, dy) + 4;
                by1 += ls(sy, dy) + 8;
            }
        }
        let det = a00 * a11 - a01 * a01;
        let identity = [0, 0, 1 << WARPEDMODEL_PREC_BITS, 0, 0, 1 << WARPEDMODEL_PREC_BITS];
        if det == 0 {
            return (identity, false);
        }
        let (div_shift0, mut div_factor) = Self::resolve_divisor(det);
        let mut div_shift_i = div_shift0 as i32 - WARPEDMODEL_PREC_BITS as i32;
        if div_shift_i < 0 {
            div_factor <<= (-div_shift_i) as u32;
            div_shift_i = 0;
        }
        let div_shift = div_shift_i as u32;
        let clamp_nc = WARPEDMODEL_NONDIAGAFFINE_CLAMP;
        let diag = |v: i64| -> i32 {
            clip3(
                (1 << WARPEDMODEL_PREC_BITS) - clamp_nc + 1,
                (1 << WARPEDMODEL_PREC_BITS) + clamp_nc - 1,
                round2_signed_i64(v * div_factor, div_shift) as i32,
            )
        };
        let nondiag = |v: i64| -> i32 {
            clip3(
                -clamp_nc + 1,
                clamp_nc - 1,
                round2_signed_i64(v * div_factor, div_shift) as i32,
            )
        };
        let p2 = diag(a11 * bx0 - a01 * bx1);
        let p3 = nondiag(-a01 * bx0 + a00 * bx1);
        let p4 = nondiag(a11 * by0 - a01 * by1);
        let p5 = diag(-a01 * by0 + a00 * by1);
        let prec = 1i64 << WARPEDMODEL_PREC_BITS;
        let vx = self.mv_cur[0][1] as i64 * (1 << (WARPEDMODEL_PREC_BITS - 3))
            - (mid_x * (p2 as i64 - prec) + mid_y * p3 as i64);
        let vy = self.mv_cur[0][0] as i64 * (1 << (WARPEDMODEL_PREC_BITS - 3))
            - (mid_x * p4 as i64 + mid_y * (p5 as i64 - prec));
        let tc = WARPEDMODEL_TRANS_CLAMP;
        let params = [
            vx.clamp(-tc, tc - 1) as i32,
            vy.clamp(-tc, tc - 1) as i32,
            p2,
            p3,
            p4,
            p5,
        ];
        (params, true)
    }

    fn local_warp_params(&self) -> ([i32; 6], bool) {
        let (cand_list, num_samples) = self.find_warp_samples();
        let (params, valid) = self.warp_estimation(&cand_list, num_samples);
        if !valid {
            return (params, false);
        }
        let (shear_valid, _) = Self::setup_shear(params);
        (params, shear_valid)
    }

    /// Block warp prediction (section 7.11.3.5) for one region.
    #[allow(clippy::too_many_arguments)]
    fn predict_warp_plane(
        &mut self,
        plane: usize,
        ref_rc: &std::sync::Arc<RefFrameData>,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        warp_params: [i32; 6],
    ) {
        let mut buf = std::mem::take(&mut self.pred_scratch);
        buf.clear();
        buf.reserve(w * h);
        // SAFETY: capacity ensured above; predict_warp_plane_buf writes
        // every output sample of the (multiple-of-8) region.
        unsafe {
            buf.set_len(w * h);
        }
        let round1 = if self.bit_depth() == 12 { 9 } else { 11 };
        self.predict_warp_plane_buf(plane, ref_rc, x, y, w, h, warp_params, round1, &mut buf);
        self.store_prediction(plane, x, y, w, &buf);
        self.pred_scratch = buf;
    }

    #[allow(clippy::too_many_arguments)]
    /// AVX2 warp horizontal row with per-lane taps gathered from the
    /// warped-filter table (general shear).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn warp_h_row_gen_avx2(
        src: &[u16],
        row_off: usize,
        ix4: i64,
        sx_base: i32,
        alpha: i32,
        inter_row: &mut [i32; 8],
        inter_round0: u32,
    ) {
        use std::arch::x86_64::*;
        let ramp = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        let sxv = _mm256_add_epi32(
            _mm256_set1_epi32(sx_base),
            _mm256_mullo_epi32(ramp, _mm256_set1_epi32(alpha)),
        );
        let offs = _mm256_min_epi32(
            _mm256_max_epi32(
                _mm256_add_epi32(
                    _mm256_srai_epi32(
                        _mm256_add_epi32(sxv, _mm256_set1_epi32(1 << (WARPEDDIFF_PREC_BITS - 1))),
                        WARPEDDIFF_PREC_BITS as i32,
                    ),
                    _mm256_set1_epi32(WARPEDPIXEL_PREC_SHIFTS),
                ),
                _mm256_setzero_si256(),
            ),
            _mm256_set1_epi32(192),
        );
        let idx0 = _mm256_mullo_epi32(offs, _mm256_set1_epi32(8));
        let mut acc = _mm256_setzero_si256();
        for t in 0..8 {
            let idx = _mm256_add_epi32(idx0, _mm256_set1_epi32(t as i32));
            let tapsv = _mm256_i32gather_epi32(WARPED_FILTERS.as_ptr() as *const i32, idx, 4);
            let ptr = src.as_ptr().add(row_off + (ix4 - 7 + t as i64) as usize);
            let v = _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr as *const __m128i));
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v, tapsv));
        }
        let round_add = if inter_round0 == 0 {
            0
        } else {
            1 << (inter_round0 - 1)
        };
        let acc = _mm256_srav_epi32(
            _mm256_add_epi32(acc, _mm256_set1_epi32(round_add)),
            _mm256_set1_epi32(inter_round0 as i32),
        );
        _mm256_storeu_si256(inter_row.as_mut_ptr() as *mut __m256i, acc);
    }

    /// AVX2 warp vertical row with per-lane taps gathered from the
    /// warped-filter table (general shear).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn warp_v_row_gen_avx2(
        intermediate: &[[i32; 8]; 15],
        out: &mut [i32],
        out_base: usize,
        i1: i64,
        sy_base: i32,
        gamma: i32,
        inter_round1: u32,
    ) {
        use std::arch::x86_64::*;
        let ramp = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        let syv = _mm256_add_epi32(
            _mm256_set1_epi32(sy_base),
            _mm256_mullo_epi32(ramp, _mm256_set1_epi32(gamma)),
        );
        let offs = _mm256_min_epi32(
            _mm256_max_epi32(
                _mm256_add_epi32(
                    _mm256_srai_epi32(
                        _mm256_add_epi32(syv, _mm256_set1_epi32(1 << (WARPEDDIFF_PREC_BITS - 1))),
                        WARPEDDIFF_PREC_BITS as i32,
                    ),
                    _mm256_set1_epi32(WARPEDPIXEL_PREC_SHIFTS),
                ),
                _mm256_setzero_si256(),
            ),
            _mm256_set1_epi32(192),
        );
        let idx0 = _mm256_mullo_epi32(offs, _mm256_set1_epi32(8));
        let mut acc = _mm256_setzero_si256();
        for t in 0..8 {
            let idx = _mm256_add_epi32(idx0, _mm256_set1_epi32(t as i32));
            let tapsv = _mm256_i32gather_epi32(WARPED_FILTERS.as_ptr() as *const i32, idx, 4);
            let row = &intermediate[(i1 + t as i64 + 4) as usize];
            let v = _mm256_loadu_si256(row.as_ptr() as *const __m256i);
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v, tapsv));
        }
        let round_add = if inter_round1 == 0 {
            0
        } else {
            1 << (inter_round1 - 1)
        };
        let acc = _mm256_srav_epi32(
            _mm256_add_epi32(acc, _mm256_set1_epi32(round_add)),
            _mm256_set1_epi32(inter_round1 as i32),
        );
        _mm256_storeu_si256(out.as_mut_ptr().add(out_base) as *mut __m256i, acc);
    }

    /// AVX2 warp horizontal row with constant taps (alpha == 0).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn warp_h_row_avx2(
        src: &[u16],
        row_off: usize,
        ix4: i64,
        taps: &[i32; 8],
        inter_row: &mut [i32; 8],
        inter_round0: u32,
    ) {
        use std::arch::x86_64::*;
        let round_add = if inter_round0 == 0 {
            0
        } else {
            1 << (inter_round0 - 1)
        };
        let mut acc = _mm256_setzero_si256();
        for t in 0..8 {
            let ptr = src.as_ptr().add(row_off + (ix4 - 7 + t as i64) as usize);
            let v = _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr as *const __m128i));
            acc = _mm256_add_epi32(
                acc,
                _mm256_mullo_epi32(v, _mm256_set1_epi32(taps[t])),
            );
        }
        let acc = _mm256_srav_epi32(
            _mm256_add_epi32(acc, _mm256_set1_epi32(round_add)),
            _mm256_set1_epi32(inter_round0 as i32),
        );
        _mm256_storeu_si256(inter_row.as_mut_ptr() as *mut __m256i, acc);
    }

    /// AVX2 warp vertical row with constant taps (gamma == 0).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn warp_v_row_avx2(
        intermediate: &[[i32; 8]; 15],
        out: &mut [i32],
        out_base: usize,
        i1: i64,
        taps: &[i32; 8],
        inter_round1: u32,
    ) {
        use std::arch::x86_64::*;
        let round_add = if inter_round1 == 0 {
            0
        } else {
            1 << (inter_round1 - 1)
        };
        let mut acc = _mm256_setzero_si256();
        for t in 0..8 {
            let row = &intermediate[(i1 + t as i64 + 4) as usize];
            let v = _mm256_loadu_si256(row.as_ptr() as *const __m256i);
            acc = _mm256_add_epi32(
                acc,
                _mm256_mullo_epi32(v, _mm256_set1_epi32(taps[t])),
            );
        }
        let acc = _mm256_srav_epi32(
            _mm256_add_epi32(acc, _mm256_set1_epi32(round_add)),
            _mm256_set1_epi32(inter_round1 as i32),
        );
        _mm256_storeu_si256(out.as_mut_ptr().add(out_base) as *mut __m256i, acc);
    }

    fn predict_warp_plane_buf(
        &self,
        plane: usize,
        ref_rc: &std::sync::Arc<RefFrameData>,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        warp_params: [i32; 6],
        inter_round1: u32,
        out: &mut [i32],
    ) {
        let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
        let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
        let (src_plane, ref_stride, last_x, last_y) = ref_rc.view().plane(plane, subx, suby);
        let bit_depth = self.bit_depth() as u32;
        let mut inter_round0: u32 = 3;
        if bit_depth == 12 {
            inter_round0 += 2;
        }
        let (_, shear) = Self::setup_shear(warp_params);
        let (alpha, beta, gamma, delta) = (shear[0] as i64, shear[1] as i64, shear[2] as i64, shear[3] as i64);
        let wp = WARPEDMODEL_PREC_BITS;
        let stride = self.plane_stride(plane);
        let plane_h = self.plane_height(plane);
        let max_val = (1i32 << bit_depth) - 1;
        let rnd_floor = |v: i64, n: u32| -> i64 {
            if n == 0 {
                v
            } else {
                (v + (1i64 << (n - 1))) >> n
            }
        };
        let mut j8 = 0usize;
        while j8 * 8 < w {
            let mut i8 = 0usize;
            while i8 * 8 < h {
                let src_x = ((x + j8 * 8 + 4) << subx) as i64;
                let src_y = ((y + i8 * 8 + 4) << suby) as i64;
                let dst_x = warp_params[2] as i64 * src_x
                    + warp_params[3] as i64 * src_y
                    + warp_params[0] as i64;
                let dst_y = warp_params[4] as i64 * src_x
                    + warp_params[5] as i64 * src_y
                    + warp_params[1] as i64;
                let x4 = dst_x >> subx;
                let y4 = dst_y >> suby;
                let ix4 = x4 >> wp;
                let sx4 = x4 & ((1i64 << wp) - 1);
                let iy4 = y4 >> wp;
                let sy4 = y4 & ((1i64 << wp) - 1);
                let mut intermediate = [[0i32; 8]; 15];
                #[cfg(target_arch = "x86_64")]
                let use_avx2_wh = alpha == 0
                    && ix4 >= 7
                    && ix4 + 7 <= last_x
                    && is_x86_feature_detected!("avx2");
                #[cfg(not(target_arch = "x86_64"))]
                let use_avx2_wh = false;
                if use_avx2_wh {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        for i1 in -7i64..8 {
                            let ref_row = clip3(0, last_y as i32, (iy4 + i1) as i32) as usize;
                            let row_off = ref_row * ref_stride;
                            let sx = sx4 + beta * i1;
                            let offs = clip3(
                                0,
                                192,
                                (rnd_floor(sx, WARPEDDIFF_PREC_BITS)
                                    + WARPEDPIXEL_PREC_SHIFTS as i64)
                                    as i32,
                            ) as usize;
                            Self::warp_h_row_avx2(
                                src_plane,
                                row_off,
                                ix4,
                                &WARPED_FILTERS[offs],
                                &mut intermediate[(i1 + 7) as usize],
                                inter_round0,
                            );
                        }
                    }
                }
                #[cfg(target_arch = "x86_64")]
                let use_avx2_wgen = alpha != 0
                    && ix4 >= 7
                    && ix4 + 7 <= last_x
                    && is_x86_feature_detected!("avx2");
                #[cfg(not(target_arch = "x86_64"))]
                let use_avx2_wgen = false;
                if use_avx2_wgen {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        for i1 in -7i64..8 {
                            let ref_row = clip3(0, last_y as i32, (iy4 + i1) as i32) as usize;
                            let row_off = ref_row * ref_stride;
                            let sx_base = (sx4 + beta * i1 - 4 * alpha) as i32;
                            Self::warp_h_row_gen_avx2(
                                src_plane,
                                row_off,
                                ix4,
                                sx_base,
                                alpha as i32,
                                &mut intermediate[(i1 + 7) as usize],
                                inter_round0,
                            );
                        }
                    }
                }
                if !use_avx2_wh && !use_avx2_wgen {
                for i1 in -7i64..8 {
                    let ref_row = clip3(0, last_y as i32, (iy4 + i1) as i32) as usize;
                    let row_off = ref_row * ref_stride;
                    let mut sx = sx4 + beta * i1 - 4 * alpha;
                    for i2 in -4i64..4 {
                        let offs = clip3(
                            0,
                            192,
                            (rnd_floor(sx, WARPEDDIFF_PREC_BITS) + WARPEDPIXEL_PREC_SHIFTS as i64) as i32,
                        ) as usize;
                        let taps = &WARPED_FILTERS[offs];
                        let base_col = ix4 + i2 - 3;
                        let mut s: i32 = 0;
                        if base_col >= 0 && base_col + 7 <= last_x {
                            let bc = row_off + base_col as usize;
                            for (t, tap) in taps.iter().enumerate() {
                                s += tap * src_plane[bc + t] as i32;
                            }
                        } else {
                            for (t, tap) in taps.iter().enumerate() {
                                let col = clip3(0, last_x as i32, (base_col + t as i64) as i32) as usize;
                                s += tap * src_plane[row_off + col] as i32;
                            }
                        }
                        intermediate[(i1 + 7) as usize][(i2 + 4) as usize] = round2(s, inter_round0);
                        sx += alpha;
                    }
                }
                }
                let i1_hi = (4i64).min(h as i64 - (i8 as i64) * 8 - 4);
                let i2_hi = (4i64).min(w as i64 - (j8 as i64) * 8 - 4);
                #[cfg(target_arch = "x86_64")]
                let use_avx2_wv = gamma == 0 && i2_hi == 4 && is_x86_feature_detected!("avx2");
                #[cfg(not(target_arch = "x86_64"))]
                let use_avx2_wv = false;
                if use_avx2_wv {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        for i1 in -4i64..i1_hi {
                            let sy = sy4 + delta * i1;
                            let offs = clip3(
                                0,
                                192,
                                (rnd_floor(sy, WARPEDDIFF_PREC_BITS)
                                    + WARPEDPIXEL_PREC_SHIFTS as i64)
                                    as i32,
                            ) as usize;
                            Self::warp_v_row_avx2(
                                &intermediate,
                                out,
                                (i8 * 8 + (i1 + 4) as usize) * w + j8 * 8,
                                i1,
                                &WARPED_FILTERS[offs],
                                inter_round1,
                            );
                        }
                    }
                }
                #[cfg(target_arch = "x86_64")]
                let use_avx2_wgenv = gamma != 0
                    && i2_hi == 4
                    && is_x86_feature_detected!("avx2");
                #[cfg(not(target_arch = "x86_64"))]
                let use_avx2_wgenv = false;
                if use_avx2_wgenv {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        for i1 in -4i64..i1_hi {
                            let sy_base = (sy4 + delta * i1 - 4 * gamma) as i32;
                            Self::warp_v_row_gen_avx2(
                                &intermediate,
                                out,
                                (i8 * 8 + (i1 + 4) as usize) * w + j8 * 8,
                                i1,
                                sy_base,
                                gamma as i32,
                                inter_round1,
                            );
                        }
                    }
                }
                if !use_avx2_wv && !use_avx2_wgenv {
                for i1 in -4i64..i1_hi {
                    let mut sy = sy4 + delta * i1 - 4 * gamma;
                    for i2 in -4i64..i2_hi {
                        let offs = clip3(
                            0,
                            192,
                            (rnd_floor(sy, WARPEDDIFF_PREC_BITS) + WARPEDPIXEL_PREC_SHIFTS as i64) as i32,
                        ) as usize;
                        let taps = &WARPED_FILTERS[offs];
                        let mut s: i32 = 0;
                        for (t, tap) in taps.iter().enumerate() {
                            s += tap * intermediate[(i1 + t as i64 + 4) as usize][(i2 + 4) as usize];
                        }
                        let _ = (stride, plane_h, max_val);
                        out[(i8 * 8 + (i1 + 4) as usize) * w + (j8 * 8 + (i2 + 4) as usize)] =
                            round2(s, inter_round1);
                        sy += gamma;
                    }
                }
                }
                i8 += 1;
            }
            j8 += 1;
        }
    }

    fn obmc_mask(length: usize) -> &'static [i32] {
        match length {
            2 => &OBMC_MASK_2,
            4 => &OBMC_MASK_4,
            8 => &OBMC_MASK_8,
            16 => &OBMC_MASK_16,
            _ => &OBMC_MASK_32,
        }
    }

    /// AVX2 OBMC blend for one row segment: `round2(m*orig+(64-m)*obmc,6)`
    /// with per-column masks (pass 1) or a broadcast row mask (pass 0).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn obmc_blend_row_avx2(
        plane_data: &mut [u16],
        stride: usize,
        dx0: usize,
        dy: usize,
        saved_row: &[u16],
        mask_row: Option<&[i32]>,
        mask_val: i32,
        cols: usize,
    ) {
        use std::arch::x86_64::*;
        let zero = _mm256_setzero_si256();
        let base = dy * stride + dx0;
        let mut j = 0usize;
        while j + 8 <= cols {
            let orig_v = _mm256_cvtepu16_epi32(_mm_loadu_si128(
                saved_row.as_ptr().add(j) as *const __m128i,
            ));
            let obmc_v = _mm256_cvtepu16_epi32(_mm_loadu_si128(
                plane_data.as_ptr().add(base + j) as *const __m128i,
            ));
            let mv = match mask_row {
                Some(m) => _mm256_loadu_si256(m.as_ptr().add(j) as *const __m256i),
                None => _mm256_set1_epi32(mask_val),
            };
            let ommv = _mm256_sub_epi32(_mm256_set1_epi32(64), mv);
            let sum = _mm256_add_epi32(
                _mm256_mullo_epi32(mv, orig_v),
                _mm256_mullo_epi32(ommv, obmc_v),
            );
            let v = _mm256_srai_epi32(_mm256_add_epi32(sum, _mm256_set1_epi32(32)), 6);
            let packed = _mm256_packus_epi32(v, zero);
            let packed = _mm256_permute4x64_epi64(packed, 0xd8);
            _mm_storeu_si128(
                plane_data.as_mut_ptr().add(base + j) as *mut __m128i,
                _mm256_castsi256_si128(packed),
            );
            j += 8;
        }
        while j < cols {
            let m = match mask_row {
                Some(m) => m[j],
                None => mask_val,
            };
            let orig = saved_row[j] as i32;
            let obmc = plane_data[base + j] as i32;
            let v = round2(m * orig + (64 - m) * obmc, 6);
            plane_data[base + j] = v as u16;
            j += 1;
        }
    }

    fn obmc_blend(
        &mut self,
        plane: usize,
        pred_x: usize,
        pred_y: usize,
        pred_w: usize,
        pred_h: usize,
        pass: usize,
        mask: &[i32],
        cand_idx: usize,
    ) -> Result<()> {
        let cand_ref = self.ref_frames_mv[cand_idx][0];
        let buf = self.hdr.ref_frame_idx[(cand_ref - LAST_FRAME) as usize] as usize;
        let ref_rc = self
            .refs
            .get(buf)
            .and_then(|o| o.clone())
            .ok_or(Error::Invalid("missing reference frame"))?;
        let mv = self.mv[cand_idx][0];
        let interp = self.interp_filters_mv[cand_idx];
        let stride = self.plane_stride(plane);
        let plane_h = self.plane_height(plane);
        let mut saved = std::mem::take(&mut self.obmc_scratch);
        saved.clear();
        saved.reserve(pred_w * pred_h);
        // SAFETY: capacity ensured above; entries are read only where the
        // copy loop below wrote them (same in-bounds condition).
        unsafe {
            saved.set_len(pred_w * pred_h);
        }
        for i in 0..pred_h {
            for j in 0..pred_w {
                let (dx, dy) = (pred_x + j, pred_y + i);
                if dx < stride && dy < plane_h {
                    saved[i * pred_w + j] = self.planes[plane][dy * stride + dx];
                }
            }
        }
        let pred_res = self.predict_inter_plane(plane, &ref_rc, pred_x, pred_y, pred_w, pred_h, mv, interp);
        if let Err(e) = pred_res {
            self.obmc_scratch = saved;
            return Err(e);
        }
        #[cfg(target_arch = "x86_64")]
        let use_avx2_obmc = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2_obmc = false;
        if use_avx2_obmc {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                for i in 0..pred_h {
                    let dy = pred_y + i;
                    if dy >= plane_h {
                        continue;
                    }
                    let cols = pred_w.min(stride.saturating_sub(pred_x));
                    if cols == 0 {
                        continue;
                    }
                    if pass == 0 {
                        let m = mask[i.min(mask.len() - 1)];
                        Self::obmc_blend_row_avx2(
                            &mut self.planes[plane],
                            stride,
                            pred_x,
                            dy,
                            &saved[i * pred_w..i * pred_w + cols],
                            None,
                            m,
                            cols,
                        );
                    } else {
                        Self::obmc_blend_row_avx2(
                            &mut self.planes[plane],
                            stride,
                            pred_x,
                            dy,
                            &saved[i * pred_w..i * pred_w + cols],
                            Some(mask),
                            0,
                            cols,
                        );
                    }
                }
            }
        } else {
            for i in 0..pred_h {
                for j in 0..pred_w {
                    let (dx, dy) = (pred_x + j, pred_y + i);
                    if dx < stride && dy < plane_h {
                        let m = if pass == 0 {
                            mask[i.min(mask.len() - 1)]
                        } else {
                            mask[j.min(mask.len() - 1)]
                        } as i32;
                        let orig = saved[i * pred_w + j] as i32;
                        let obmc = self.planes[plane][dy * stride + dx] as i32;
                        let v = round2(m * orig + (64 - m) * obmc, 6);
                        self.planes[plane][dy * stride + dx] = v as u16;
                    }
                }
            }
        }
        self.obmc_scratch = saved;
        Ok(())
    }

    /// Overlapped motion compensation (section 7.11.3.9) for one plane region.
    fn apply_obmc(
        &mut self,
        plane: usize,
        w_region: usize,
        h_region: usize,
    ) -> Result<()> {
        let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
        let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
        if self.avail_u
            && plane_residual_size(
                self.mi_size,
                plane,
                self.subsampling_x() as usize,
                self.subsampling_y() as usize,
            ) >= BLOCK_8X8
        {
            let w4v = bw4(self.mi_size);
            let mut x4 = self.mi_col;
            let mut n_count = 0usize;
            let n_limit = 4.min(mi_w_log2(self.mi_size));
            while n_count < n_limit && x4 < self.mi_cols.min(self.mi_col + w4v) {
                let cand_row = self.mi_row - 1;
                let cand_col = (x4 | 1).min(self.mi_cols - 1);
                let cand_idx = cand_row * self.mi_cols + cand_col;
                let cand_sz = self.mi_sizes[cand_idx] as usize;
                let step4 = bw4(cand_sz).clamp(2, 16);
                if self.ref_frames_mv[cand_idx][0] > INTRA_FRAME {
                    n_count += 1;
                    let pred_w = w_region.min((step4 * MI_SIZE) >> subx);
                    let pred_h = (h_region >> 1).min(32 >> suby);
                    let pred_x = (x4 * MI_SIZE) >> subx;
                    let pred_y = (self.mi_row * MI_SIZE) >> suby;
                    let mask = Self::obmc_mask(pred_h);
                    self.obmc_blend(plane, pred_x, pred_y, pred_w, pred_h, 0, mask, cand_idx)?;
                }
                x4 += step4;
            }
        }
        if self.avail_l {
            let h4v = bh4(self.mi_size);
            let mut y4 = self.mi_row;
            let mut n_count = 0usize;
            let n_limit = 4.min(mi_h_log2(self.mi_size));
            while n_count < n_limit && y4 < self.mi_rows.min(self.mi_row + h4v) {
                let cand_col = self.mi_col - 1;
                let cand_row = (y4 | 1).min(self.mi_rows - 1);
                let cand_idx = cand_row * self.mi_cols + cand_col;
                let cand_sz = self.mi_sizes[cand_idx] as usize;
                let step4 = bh4(cand_sz).clamp(2, 16);
                if self.ref_frames_mv[cand_idx][0] > INTRA_FRAME {
                    n_count += 1;
                    let pred_w = (w_region >> 1).min(32 >> subx);
                    let pred_h = h_region.min((step4 * MI_SIZE) >> suby);
                    let pred_x = (self.mi_col * MI_SIZE) >> subx;
                    let pred_y = (y4 * MI_SIZE) >> suby;
                    let mask = Self::obmc_mask(pred_w);
                    self.obmc_blend(plane, pred_x, pred_y, pred_w, pred_h, 1, mask, cand_idx)?;
                }
                y4 += step4;
            }
        }
        Ok(())
    }

    /// Wedge mask sample from the generated master table (section 7.11.3.11).
    fn wedge_mask_value(&self, ly: usize, lx: usize) -> i32 {
        let bs = self.mi_size;
        let w = block_w(bs) as i32;
        let h = block_h(bs) as i32;
        let w4 = bw4(bs) as i32;
        let h4 = bh4(bs) as i32;
        let shape = if h4 > w4 {
            0
        } else if h4 < w4 {
            1
        } else {
            2
        } as usize;
        let entry = WEDGE_CODEBOOK[shape][self.wedge_index as usize];
        let (dir, xoff0, yoff0) = (entry[0] as usize, entry[1], entry[2]);
        let xoff = 32 - ((xoff0 * w) >> 3);
        let yoff = 32 - ((yoff0 * h) >> 3);
        let master = &WEDGE_MASTER[dir];
        let mut sum: i32 = 0;
        for i in 0..w {
            sum += master[yoff as usize][(xoff + i) as usize];
        }
        for i in 1..h {
            sum += master[(yoff + i) as usize][xoff as usize];
        }
        let avg = (sum + (w + h - 1) / 2) / (w + h - 1);
        let flip = avg < 32;
        let v = master[(yoff as usize + ly).min(63)][(xoff as usize + lx).min(63)];
        if self.wedge_sign == flip {
            v
        } else {
            64 - v
        }
    }

    /// Per-sample compound mask for wedge/diff-weighted blending.
    /// `luma_mask` holds the plane-0 diff-weighted mask (region-local) when
    /// the compound type is COMPOUND_DIFFWTD.
    fn compound_mask(
        &self,
        plane: usize,
        subx: usize,
        suby: usize,
        lx: usize,
        ly: usize,
        p0: i32,
        p1: i32,
        post_round: u32,
        luma_mask: &[i32],
        luma_mask_w: usize,
        wedge_pre: &[i32],
    ) -> i32 {
        if self.compound_type == COMPOUND_WEDGE {
            if wedge_pre.is_empty() {
                if plane == 0 || (subx == 0 && suby == 0) {
                    return self.wedge_mask_value(ly, lx);
                }
                if subx == 1 && suby == 0 {
                    let a = self.wedge_mask_value(ly, (2 * lx).min(block_w(self.mi_size) - 1));
                    let b = self.wedge_mask_value(ly, (2 * lx + 1).min(block_w(self.mi_size) - 1));
                    return round2(a + b, 1);
                }
                let mut s = 0i32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let mx = (2 * lx + dx).min(block_w(self.mi_size) - 1);
                        let my = (2 * ly + dy).min(block_h(self.mi_size) - 1);
                        s += self.wedge_mask_value(my, mx);
                    }
                }
                return round2(s, 2);
            }
            let bw_ = block_w(self.mi_size);
            let bh_ = block_h(self.mi_size);
            if plane == 0 || (subx == 0 && suby == 0) {
                return wedge_pre[ly * bw_ + lx];
            }
            if subx == 1 && suby == 0 {
                let a = wedge_pre[ly * bw_ + (2 * lx).min(bw_ - 1)];
                let b = wedge_pre[ly * bw_ + (2 * lx + 1).min(bw_ - 1)];
                return round2(a + b, 1);
            }
            let mut s = 0i32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let mx = (2 * lx + dx).min(bw_ - 1);
                    let my = (2 * ly + dy).min(bh_ - 1);
                    s += wedge_pre[my * bw_ + mx];
                }
            }
            return round2(s, 2);
        }
        // COMPOUND_DIFFWTD
        let diff = (p0 - p1).abs();
        let shift = (self.bit_depth() as i32 - 8).max(0) as u32 + post_round;
        let diff = round2(diff, shift);
        let m0 = clip3(0, 64, 38 + diff / 16);
        let m = if self.mask_type != 0 { 64 - m0 } else { m0 };
        if plane == 0 || luma_mask.is_empty() {
            return m;
        }
        // Derive from the luma mask at the corresponding luma coordinates.
        if subx == 0 && suby == 0 {
            let idx = ly * luma_mask_w + lx;
            return if idx < luma_mask.len() { luma_mask[idx] } else { m };
        }
        if subx == 1 && suby == 0 {
            let y = ly;
            let x0 = (2 * lx).min(luma_mask_w - 1);
            let x1 = (2 * lx + 1).min(luma_mask_w - 1);
            return round2(luma_mask[y * luma_mask_w + x0] + luma_mask[y * luma_mask_w + x1], 1);
        }
        let mut s = 0i32;
        for dy in 0..2 {
            for dx in 0..2 {
                let mx = (2 * lx + dx).min(luma_mask_w - 1);
                let my = (2 * ly + dy).min(self.luma_mask_rows(luma_mask_w));
                s += luma_mask[my * luma_mask_w + mx];
            }
        }
        round2(s, 2)
    }

    fn luma_mask_rows(&self, w: usize) -> usize {
        if w == 0 {
            0
        } else {
            (block_h(self.mi_size) as usize).max(1)
        }
    }

    fn distance_weights(&self, cand_idx: usize) -> (i32, i32) {
        // Distance weights process (section 7.11.3.15).
        let hint = |r: u8| -> u32 {
            let buf = self.hdr.ref_frame_idx[(r - LAST_FRAME) as usize] as usize;
            self.refs
                .get(buf)
                .and_then(|o| o.as_ref())
                .map(|x| x.order_hint)
                .unwrap_or(0)
        };
        let bits = self.seq.order_hint_bits as u32;
        let dist = |list: usize| -> i32 {
            let r = self.ref_frames_mv[cand_idx][list];
            clip3(
                0,
                MAX_FRAME_DISTANCE,
                crate::frame::get_relative_dist(hint(r), self.hdr.order_hint, bits).abs(),
            )
        };
        let d0 = dist(1);
        let d1 = dist(0);
        let order = (d0 <= d1) as usize;
        const QDW: [[i32; 2]; 4] = [[2, 3], [2, 5], [2, 7], [1, MAX_FRAME_DISTANCE]];
        const QDL: [[i32; 2]; 4] = [[9, 7], [11, 5], [12, 4], [13, 3]];
        if d0 == 0 || d1 == 0 {
            return (QDL[3][order], QDL[3][1 - order]);
        }
        let mut i = 0usize;
        while i < 3 {
            let c0 = QDW[i][order];
            let c1 = QDW[i][1 - order];
            if order == 1 {
                if d0 * c0 > d1 * c1 {
                    break;
                }
            } else if d0 * c0 < d1 * c1 {
                break;
            }
            i += 1;
        }
        (QDL[i][order], QDL[i][1 - order])
    }

    /// Intra mode variant mask (section 7.11.3.13) for COMPOUND_INTRA.
    fn ii_mask_value(&self, ly: usize, lx: usize, full_w: usize, full_h: usize) -> i32 {
        let size_scale = 128 / full_w.max(full_h).max(1);
        match self.interintra_mode {
            II_V_PRED => II_WEIGHTS_1D[(ly * size_scale).min(127)],
            II_H_PRED => II_WEIGHTS_1D[(lx * size_scale).min(127)],
            II_SMOOTH_PRED => II_WEIGHTS_1D[(ly.min(lx) * size_scale).min(127)],
            _ => 32,
        }
    }

    /// Whole-block intra prediction for interintra blending (section 7.11.3.1).
    fn intra_predict_interintra(
        &mut self,
        plane: usize,
        plane_sz: usize,
        base_x: usize,
        base_y: usize,
    ) -> Result<()> {
        let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
        let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
        let num4x4w = bw4(plane_sz);
        let num4x4h = bh4(plane_sz);
        let mode = match self.interintra_mode {
            II_DC_PRED => DC_PRED,
            II_V_PRED => V_PRED,
            II_H_PRED => H_PRED,
            _ => SMOOTH_PRED,
        };
        let sb_mask = self.sb_size4 - 1;
        let r0 = (self.mi_row & sb_mask) >> suby;
        let c0 = (self.mi_col & sb_mask) >> subx;
        let have_above_right = self.block_decoded[plane][r0][c0 + num4x4w + 1] != 0;
        let have_below_left = self.block_decoded[plane][r0 + num4x4h + 1][c0] != 0;
        let have_left = if plane == 0 { self.avail_l } else { self.avail_l_chroma };
        let have_above = if plane == 0 { self.avail_u } else { self.avail_u_chroma };
        let stride = self.plane_stride(plane);
        let bit_depth = self.bit_depth();
        let ssx = self.subsampling_x();
        let ssy = self.subsampling_y();
        let mi_cols = self.mi_cols;
        let mi_rows = self.mi_rows;
        let enable_edge = self.seq.enable_intra_edge_filter;
        let log2w = block_w(plane_sz).trailing_zeros() as usize;
        let log2h = block_h(plane_sz).trailing_zeros() as usize;
        let filter_type = self.get_filter_type(plane);
        predict_intra(
            &mut self.planes,
            plane,
            base_x,
            base_y,
            have_left,
            have_above,
            have_above_right,
            have_below_left,
            mode,
            log2w,
            log2h,
            bit_depth,
            ssx,
            ssy,
            mi_cols,
            mi_rows,
            stride,
            0,
            0,
            false,
            0,
            enable_edge,
            filter_type,
        )
    }

    /// Intra block copy prediction (section 7.11.3.1 with refIdx = -1):
    /// block inter prediction from the current frame's decoded samples.
    fn compute_prediction_intrabc(&mut self) -> Result<()> {
        let mv = self.mv_cur[0];
        let round1 = if self.bit_depth() == 12 { 9 } else { 11 };
        let max_val = (1i32 << self.bit_depth()) - 1;
        let strides = [self.plane_stride(0), self.plane_stride(1), self.plane_stride(2)];
        let plane_count = 1 + if self.has_chroma { 2 } else { 0 };
        for plane in 0..plane_count {
            let subx = (plane > 0 && self.subsampling_x()) as usize;
            let suby = (plane > 0 && self.subsampling_y()) as usize;
            let base_x = (self.mi_col >> subx) * MI_SIZE;
            let base_y = (self.mi_row >> suby) * MI_SIZE;
            // The candidate counts as intra, so chroma of a block narrower
            // than 8 samples is predicted whole with this block's vector.
            let plane_sz = plane_residual_size(self.mi_size, plane, subx, suby);
            let (pred_w, pred_h) = (block_w(plane_sz), block_h(plane_sz));
            let mut buf = std::mem::take(&mut self.pred_scratch);
            buf.clear();
            buf.resize(pred_w * pred_h, 0);
            let mut planes = std::mem::take(&mut self.planes);
            // The source is the coded area, not cropped to the frame.
            let source = RefPlanes {
                planes: &planes,
                strides,
                width: (self.mi_cols * MI_SIZE) as u32,
                height: (self.mi_rows * MI_SIZE) as u32,
            };
            let result = self.predict_inter_plane_buf(
                plane,
                source,
                base_x,
                base_y,
                pred_w,
                pred_h,
                mv,
                [3, 3],
                round1,
                &mut buf,
                self.hdr.frame_width as i64,
                self.hdr.frame_height as i64,
            );
            let stride = strides[plane];
            let width = pred_w.min(stride - base_x);
            let rows = planes[plane].chunks_exact_mut(stride).skip(base_y);
            for (row, pred) in rows.zip(buf.chunks_exact(pred_w)) {
                for (sample, &v) in row[base_x..base_x + width].iter_mut().zip(pred) {
                    *sample = clip3(0, max_val, v) as u16;
                }
            }
            self.planes = planes;
            self.pred_scratch = buf;
            result?;
        }
        Ok(())
    }

    fn compute_prediction(&mut self) -> Result<()> {
        if !self.is_inter {
            return Ok(());
        }
        if self.use_intrabc {
            return self.compute_prediction_intrabc();
        }
        // Single-reference translation prediction (sections 7.11.3.3/7.11.3.4).
        // Compound, warped (local/global) and OBMC paths are rejected in
        // mode info; global warp with a non-translation model is rejected
        // here.
        // Local warp parameters (section 7.11.3.8), computed once for the block.
        let (local_warp_params, local_warp_valid) = if self.motion_mode == 2 {
            self.local_warp_params()
        } else {
            ([0; 6], false)
        };
        let plane_count = 1 + if self.has_chroma { 2 } else { 0 };
        let mut luma_diff_mask: Vec<i32> = Vec::new();
        let mut luma_mask_w = 0usize;
        let wedge_pre: Vec<i32> = if self.compound_type == COMPOUND_WEDGE {
            let bw_ = block_w(self.mi_size);
            let bh_ = block_h(self.mi_size);
            let mut v = vec![0i32; bw_ * bh_];
            for ly in 0..bh_ {
                for lx in 0..bw_ {
                    v[ly * bw_ + lx] = self.wedge_mask_value(ly, lx);
                }
            }
            v
        } else {
            Vec::new()
        };
        for plane in 0..plane_count {
            let plane_sz = plane_residual_size(
                self.mi_size,
                plane,
                self.subsampling_x() as usize,
                self.subsampling_y() as usize,
            );
            let num4x4w = bw4(plane_sz);
            let num4x4h = bh4(plane_sz);
            let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
            let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
            let base_x = (self.mi_col >> subx) * MI_SIZE;
            let base_y = (self.mi_row >> suby) * MI_SIZE;
            let mut cand_row = (self.mi_row >> suby) << suby;
            let mut cand_col = (self.mi_col >> subx) << subx;
            let mut pred_w = block_w(self.mi_size) >> subx;
            let mut pred_h = block_h(self.mi_size) >> suby;
            // Section 7.11.3.1: if any candidate in the region is intra,
            // predict the whole plane residual region with this block's MV.
            let mut some_use_intra = false;
            for r in 0..(num4x4h << suby) {
                for c in 0..(num4x4w << subx) {
                    let (cr, cc) = (cand_row + r, cand_col + c);
                    if cr < self.mi_rows
                        && cc < self.mi_cols
                        && self.ref_frames_mv[cr * self.mi_cols + cc][0] == INTRA_FRAME
                    {
                        some_use_intra = true;
                    }
                }
            }
            if some_use_intra {
                pred_w = num4x4w * 4;
                pred_h = num4x4h * 4;
                cand_row = self.mi_row;
                cand_col = self.mi_col;
            }
            // Interintra: intra-predict the whole plane region first and
            // save it; the inter prediction below blends against it.
            let (full_w, full_h) = (num4x4w * 4, num4x4h * 4);
            let mut intra_saved: Vec<u16> = Vec::new();
            if self.interintra {
                self.intra_predict_interintra(plane, plane_sz, base_x, base_y)?;
                let stride = self.plane_stride(plane);
                let plane_h = self.plane_height(plane);
                intra_saved = vec![0u16; full_w * full_h];
                for i in 0..full_h {
                    for j in 0..full_w {
                        let (dx, dy) = (base_x + j, base_y + i);
                        if dx < stride && dy < plane_h {
                            intra_saved[i * full_w + j] = self.planes[plane][dy * stride + dx];
                        }
                    }
                }
            }
            let mut r = 0usize;
            let mut yy = 0usize;
            while yy < num4x4h * 4 {
                let mut c = 0usize;
                let mut xx = 0usize;
                while xx < num4x4w * 4 {
                    let cr = (cand_row + r).min(self.mi_rows - 1);
                    let cc = (cand_col + c).min(self.mi_cols - 1);
                    let cand_idx = cr * self.mi_cols + cc;
                    let mv = self.mv[cand_idx][0];
                    let cand_ref = self.ref_frames_mv[cand_idx][0];
                    if cand_ref <= INTRA_FRAME {
                        return Err(Error::Unsupported(
                            "inter prediction from an intra candidate is not implemented",
                        ));
                    }
                    // useWarp derivation (section 7.11.3.1).
                    let use_warp: u8 = if pred_w < 8
                        || pred_h < 8
                        || self.hdr.force_integer_mv
                    {
                        0
                    } else if self.motion_mode == 2 && local_warp_valid {
                        1
                    } else if (self.y_mode == GLOBALMV || self.y_mode == GLOBAL_GLOBALMV)
                        && self.hdr.gm_type[cand_ref as usize] > GM_TRANSLATION
                        && !self.is_scaled_ref(cand_ref)
                        && Self::setup_shear(self.hdr.gm_params[cand_ref as usize]).0
                    {
                        2
                    } else {
                        0
                    };
                    let buf = self.hdr.ref_frame_idx[(cand_ref - LAST_FRAME) as usize] as usize;
                    let ref_rc = self
                        .refs
                        .get(buf)
                        .and_then(|o| o.clone())
                        .ok_or(Error::Invalid("missing reference frame"))?;
                    let interp = self.interp_filters_mv[cand_idx];
                    let ref1_pre = self.ref_frames_mv[cand_idx][1];
                    let warp2_pre = pred_w >= 8
                        && pred_h >= 8
                        && !self.hdr.force_integer_mv
                        && (self.y_mode == GLOBALMV || self.y_mode == GLOBAL_GLOBALMV)
                        && ref1_pre > INTRA_FRAME && ref1_pre != NONE_REF_FRAME
                        && self.hdr.gm_type[ref1_pre as usize] > GM_TRANSLATION
                        && !self.is_scaled_ref(ref1_pre)
                        && Self::setup_shear(self.hdr.gm_params[ref1_pre as usize]).0;
                    if self.is_compound && use_warp != 1 && ref1_pre > INTRA_FRAME && ref1_pre != NONE_REF_FRAME {
                        let buf1 = self.hdr.ref_frame_idx[(ref1_pre - LAST_FRAME) as usize] as usize;
                        let ref_rc1 = self
                            .refs
                            .get(buf1)
                            .and_then(|o| o.clone())
                            .ok_or(Error::Invalid("missing reference frame"))?;
                        let mut buf0 = std::mem::take(&mut self.pred_scratch);
                        buf0.clear();
                        buf0.reserve(pred_w * pred_h);
                        // SAFETY: capacity ensured above; both buffers are
                        // fully written by the prediction calls below.
                        unsafe {
                            buf0.set_len(pred_w * pred_h);
                        }
                        let mut buf1v = std::mem::take(&mut self.pred_scratch2);
                        buf1v.clear();
                        buf1v.reserve(pred_w * pred_h);
                        unsafe {
                            buf1v.set_len(pred_w * pred_h);
                        }
                        if use_warp == 2 {
                            self.predict_warp_plane_buf(
                                plane, &ref_rc, base_x + xx, base_y + yy, pred_w, pred_h,
                                self.hdr.gm_params[cand_ref as usize], 7, &mut buf0,
                            );
                        } else {
                            self.predict_inter_plane_buf(
                                plane, ref_rc.view(), base_x + xx, base_y + yy, pred_w, pred_h, mv, interp, 7, &mut buf0,
                                ref_rc.upscaled_width as i64, ref_rc.frame_height as i64,
                            )?;
                        }
                        if warp2_pre {
                            self.predict_warp_plane_buf(
                                plane, &ref_rc1, base_x + xx, base_y + yy, pred_w, pred_h,
                                self.hdr.gm_params[ref1_pre as usize], 7, &mut buf1v,
                            );
                        } else {
                            self.predict_inter_plane_buf(
                                plane, ref_rc1.view(), base_x + xx, base_y + yy, pred_w, pred_h,
                                self.mv[cand_idx][1], interp, 7, &mut buf1v,
                                ref_rc1.upscaled_width as i64, ref_rc1.frame_height as i64,
                            )?;
                        }
                        let stride = self.plane_stride(plane);
                        let plane_h = self.plane_height(plane);
                        let bit_depth = self.bit_depth() as u32;
                        let mut round0: u32 = 3;
                        let round1: u32 = 7;
                        if bit_depth == 12 {
                            round0 += 2;
                        }
                        let post_round = 2 * FILTER_BITS - (round0 + round1);
                        let max_val = (1i32 << bit_depth) - 1;
                        if self.compound_type == COMPOUND_AVERAGE {
                            for (p0, &p1) in buf0.iter_mut().zip(&buf1v) {
                                *p0 = round2(*p0 + p1, 1 + post_round);
                            }
                            self.store_prediction(plane, base_x + xx, base_y + yy, pred_w, &buf0);
                        }
                        let rows = if self.compound_type == COMPOUND_AVERAGE { 0 } else { pred_h };
                        for i in 0..rows {
                            for j in 0..pred_w {
                                let (dx, dy) = (base_x + xx + j, base_y + yy + i);
                                if dx < stride && dy < plane_h {
                                    let p0 = buf0[i * pred_w + j];
                                    let p1 = buf1v[i * pred_w + j];
                                    let v = if self.compound_type == COMPOUND_DISTANCE {
                                        let (fwd, bck) = self.distance_weights(cand_idx);
                                        round2(fwd * p0 + bck * p1, 4 + post_round)
                                    } else if self.compound_type == COMPOUND_WEDGE
                                        || self.compound_type == COMPOUND_DIFFWTD
                                    {
                                        if plane == 0
                                            && self.compound_type == COMPOUND_DIFFWTD
                                            && luma_diff_mask.is_empty()
                                        {
                                            luma_mask_w = num4x4w * 4;
                                            luma_diff_mask = vec![0i32; luma_mask_w * num4x4h * 4];
                                        }
                                        let m = self.compound_mask(
                                            plane, subx, suby, xx + j, yy + i, p0, p1,
                                            post_round, &luma_diff_mask, luma_mask_w, &wedge_pre,
                                        );
                                        if plane == 0 && self.compound_type == COMPOUND_DIFFWTD {
                                            let mi = (yy + i) * luma_mask_w + (xx + j);
                                            if mi < luma_diff_mask.len() {
                                                luma_diff_mask[mi] = m;
                                            }
                                        }
                                        round2(m * p0 + (64 - m) * p1, 6 + post_round)
                                    } else {
                                        round2(p0 + p1, 1 + post_round)
                                    };
                                    self.planes[plane][dy * stride + dx] =
                                        clip3(0, max_val, v) as u16;
                                }
                            }
                        }
                        self.pred_scratch = buf0;
                        self.pred_scratch2 = buf1v;
                    } else {
                        if use_warp == 1 {
                            self.predict_warp_plane(
                                plane,
                                &ref_rc,
                                base_x + xx,
                                base_y + yy,
                                pred_w,
                                pred_h,
                                local_warp_params,
                            );
                        } else if use_warp == 2 {
                            self.predict_warp_plane(
                                plane,
                                &ref_rc,
                                base_x + xx,
                                base_y + yy,
                                pred_w,
                                pred_h,
                                self.hdr.gm_params[cand_ref as usize],
                            );
                        } else {
                            self.predict_inter_plane(
                                plane,
                                &ref_rc,
                                base_x + xx,
                                base_y + yy,
                                pred_w,
                                pred_h,
                                mv,
                                interp,
                            )?;
                        }
                        if self.is_compound {
                            let x0 = base_x + xx;
                            let y0 = base_y + yy;
                            let stride = self.plane_stride(plane);
                            let plane_h = self.plane_height(plane);
                            let mut saved = vec![0u16; pred_w * pred_h];
                            for i in 0..pred_h {
                                for j in 0..pred_w {
                                    let (dx, dy) = (x0 + j, y0 + i);
                                    if dx < stride && dy < plane_h {
                                        saved[i * pred_w + j] = self.planes[plane][dy * stride + dx];
                                    }
                                }
                            }
                            let ref1 = self.ref_frames_mv[cand_idx][1];
                            let mv1 = self.mv[cand_idx][1];
                            let buf1 = self.hdr.ref_frame_idx[(ref1 - LAST_FRAME) as usize] as usize;
                            let ref_rc1 = self
                                .refs
                                .get(buf1)
                                .and_then(|o| o.clone())
                                .ok_or(Error::Invalid("missing reference frame"))?;
                            let warp2 = pred_w >= 8
                                && pred_h >= 8
                                && !self.hdr.force_integer_mv
                                && (self.y_mode == GLOBALMV || self.y_mode == GLOBAL_GLOBALMV)
                                && ref1 != NONE_REF_FRAME && self.hdr.gm_type[ref1 as usize] > GM_TRANSLATION
                                && !self.is_scaled_ref(ref1)
                                && Self::setup_shear(self.hdr.gm_params[ref1 as usize]).0;
                            if warp2 {
                                self.predict_warp_plane(
                                    plane,
                                    &ref_rc1,
                                    x0,
                                    y0,
                                    pred_w,
                                    pred_h,
                                    self.hdr.gm_params[ref1 as usize],
                                );
                            } else {
                                self.predict_inter_plane(
                                    plane,
                                    &ref_rc1,
                                    x0,
                                    y0,
                                    pred_w,
                                    pred_h,
                                    mv1,
                                    interp,
                                )?;
                            }
                            let bit_depth = self.bit_depth() as u32;
                            let mut round0: u32 = 3;
                            let round1: u32 = 7;
                            if bit_depth == 12 {
                                round0 += 2;
                            }
                            let post_round = 2 * FILTER_BITS - (round0 + round1);
                            let max_val = (1i32 << bit_depth) - 1;
                            for i in 0..pred_h {
                                for j in 0..pred_w {
                                    let (dx, dy) = (x0 + j, y0 + i);
                                    if dx < stride && dy < plane_h {
                                        let p0 = saved[i * pred_w + j] as i32;
                                        let p1 = self.planes[plane][dy * stride + dx] as i32;
                                        let v = if self.compound_type == COMPOUND_DISTANCE {
                                            let (fwd, bck) = self.distance_weights(cand_idx);
                                            round2(fwd * p0 + bck * p1, 4 + post_round)
                                        } else if self.compound_type == COMPOUND_WEDGE
                                            || self.compound_type == COMPOUND_DIFFWTD
                                        {
                                            if plane == 0
                                                && self.compound_type == COMPOUND_DIFFWTD
                                                && luma_diff_mask.is_empty()
                                            {
                                                luma_mask_w = num4x4w * 4;
                                                luma_diff_mask = vec![
                                                    0i32;
                                                    luma_mask_w * num4x4h * 4
                                                ];
                                            }
                                            let m = self.compound_mask(
                                                plane,
                                                subx,
                                                suby,
                                                xx + j,
                                                yy + i,
                                                p0,
                                                p1,
                                                post_round,
                                                &luma_diff_mask,
                                                luma_mask_w,
                                                &wedge_pre,
                                            );
                                            if plane == 0
                                                && self.compound_type == COMPOUND_DIFFWTD
                                            {
                                                let mi = (yy + i) * luma_mask_w + (xx + j);
                                                if mi < luma_diff_mask.len() {
                                                    luma_diff_mask[mi] = m;
                                                }
                                            }
                                            round2(m * p0 + (64 - m) * p1, 6 + post_round)
                                        } else {
                                            round2(p0 + p1, 1 + post_round)
                                        };
                                        self.planes[plane][dy * stride + dx] =
                                            clip3(0, max_val, v) as u16;
                                    }
                                }
                            }
                        }
                    }
                    if self.interintra {
                        let stride = self.plane_stride(plane);
                        let plane_h = self.plane_height(plane);
                        let max_val = (1i32 << self.bit_depth()) - 1;
                        for i in 0..pred_h {
                            for j in 0..pred_w {
                                let (dx, dy) = (base_x + xx + j, base_y + yy + i);
                                let (lx, ly) = (xx + j, yy + i);
                                if dx < stride && dy < plane_h {
                                    let pred0 = self.planes[plane][dy * stride + dx] as i32;
                                    let intra = intra_saved[ly * full_w + lx] as i32;
                                    let m = if self.compound_type == COMPOUND_INTRA {
                                        self.ii_mask_value(ly, lx, full_w, full_h)
                                    } else {
                                        self.compound_mask(
                                            plane, subx, suby, lx, ly, pred0, intra, 0, &[], 0, &wedge_pre,
                                        )
                                    };
                                    let v = round2(m * intra + (64 - m) * pred0, 6);
                                    self.planes[plane][dy * stride + dx] =
                                        clip3(0, max_val, v) as u16;
                                }
                            }
                        }
                    }
                    xx += pred_w;
                    c += 1;
                }
                yy += pred_h;
                r += 1;
            }
            if self.motion_mode == 1 {
                self.apply_obmc(plane, num4x4w * 4, num4x4h * 4)?;
            }
        }
        Ok(())
    }

    /// Write a prediction of `w` samples a row, clipped to the bit depth. The
    /// part of a 128 sample block that lies outside the plane is dropped.
    fn store_prediction(&mut self, plane: usize, x: usize, y: usize, w: usize, pred: &[i32]) {
        let max_val = (1i32 << self.bit_depth()) - 1;
        let stride = self.plane_stride(plane);
        let end = stride.min(x + w);
        let rows = self.planes[plane].chunks_exact_mut(stride).skip(y);
        for (row, pred) in rows.zip(pred.chunks_exact(w)) {
            for (sample, &v) in row[x..end].iter_mut().zip(pred) {
                *sample = v.clamp(0, max_val) as u16;
            }
        }
    }

    fn remap_interp_filter(filter: usize, dim: usize) -> usize {
        if dim <= 4 {
            if filter == 0 || filter == 2 {
                4
            } else if filter == 1 {
                5
            } else {
                filter
            }
        } else {
            filter
        }
    }

    fn predict_inter_plane(
        &mut self,
        plane: usize,
        ref_rc: &std::sync::Arc<RefFrameData>,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        mv: [i32; 2],
        interp_cur: [u8; 2],
    ) -> Result<()> {
        let mut buf = std::mem::take(&mut self.pred_scratch);
        buf.clear();
        buf.reserve(w * h);
        // SAFETY: capacity ensured above; predict_inter_plane_buf writes
        // every output sample.
        unsafe {
            buf.set_len(w * h);
        }
        let round1 = if self.bit_depth() == 12 { 9 } else { 11 };
        let res = self.predict_inter_plane_buf(
            plane,
            ref_rc.view(),
            x,
            y,
            w,
            h,
            mv,
            interp_cur,
            round1,
            &mut buf,
            ref_rc.upscaled_width as i64,
            ref_rc.frame_height as i64,
        );
        if res.is_err() {
            self.pred_scratch = buf;
            return res;
        }
        self.store_prediction(plane, x, y, w, &buf);
        self.pred_scratch = buf;
        Ok(())
    }

    /// Block inter prediction (section 7.11.3.4) into an unclipped
    /// intermediate buffer (values scaled by the vertical rounding).
    /// AVX2 horizontal subpel pass for unit step (scale 1.0): identical
    /// arithmetic to the scalar loop's interior path.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn horizontal_pass_avx2(
        intermediate: &mut [i32],
        src_plane: &[u16],
        w: usize,
        intermediate_h: usize,
        base_sample_y: i64,
        last_y: i32,
        ref_stride: usize,
        last_x: i32,
        start_x: i64,
        filt_h: usize,
        inter_round0: u32,
    ) {
        use std::arch::x86_64::*;
        let phase = ((start_x >> 6) & 15) as usize;
        let taps = &SUBPEL_FILTERS[filt_h][phase];
        let base_col0 = (start_x >> 10) - 3;
        let round_add = if inter_round0 == 0 {
            0
        } else {
            1 << (inter_round0 - 1)
        };
        let round_vec = _mm256_set1_epi32(round_add);
        let shift_vec = _mm256_set1_epi32(inter_round0 as i32);
        for r in 0..intermediate_h {
            let ref_row = clip3(0, last_y, (base_sample_y + r as i64 - 3) as i32) as usize;
            let row_off = ref_row * ref_stride;
            let mut c = 0usize;
            while c + 8 <= w {
                let bc = base_col0 + c as i64;
                if bc >= 0 && bc + 7 + 7 <= last_x as i64 {
                    let mut acc = _mm256_setzero_si256();
                    for t in 0..8 {
                        let ptr = src_plane.as_ptr().add(row_off + bc as usize + t);
                        let v = _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr as *const __m128i));
                        let tapv = _mm256_set1_epi32(taps[t]);
                        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v, tapv));
                    }
                    let acc = _mm256_srav_epi32(_mm256_add_epi32(acc, round_vec), shift_vec);
                    _mm256_storeu_si256(
                        intermediate.as_mut_ptr().add(r * w + c) as *mut __m256i,
                        acc,
                    );
                    c += 8;
                } else {
                    break;
                }
            }
            while c < w {
                let bc = base_col0 + c as i64;
                let mut sum: i32 = 0;
                if bc >= 0 && bc + 7 <= last_x as i64 {
                    for (t, tap) in taps.iter().enumerate() {
                        sum += tap * src_plane[row_off + bc as usize + t] as i32;
                    }
                } else {
                    for (t, tap) in taps.iter().enumerate() {
                        let col = clip3(0, last_x, (bc + t as i64) as i32) as usize;
                        sum += tap * src_plane[row_off + col] as i32;
                    }
                }
                intermediate[r * w + c] = round2(sum, inter_round0);
                c += 1;
            }
        }
    }

    /// AVX2 vertical subpel pass: identical arithmetic to the scalar loop.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn vertical_pass_avx2(
        intermediate: &[i32],
        out: &mut [i32],
        w: usize,
        h: usize,
        filt_v: usize,
        frac_y: i64,
        step_y: i64,
        inter_round1: u32,
    ) {
        use std::arch::x86_64::*;
        let round_add = if inter_round1 == 0 {
            0
        } else {
            1 << (inter_round1 - 1)
        };
        let round_vec = _mm256_set1_epi32(round_add);
        let shift_vec = _mm256_set1_epi32(inter_round1 as i32);
        for r in 0..h {
            let p = frac_y + step_y * r as i64;
            let phase = ((p >> 6) & 15) as usize;
            let taps = &SUBPEL_FILTERS[filt_v][phase];
            let base_row = (p >> 10) as usize;
            let mut c = 0usize;
            while c + 8 <= w {
                let mut acc = _mm256_setzero_si256();
                for t in 0..8 {
                    let row_ptr = intermediate.as_ptr().add((base_row + t) * w + c);
                    let v = _mm256_loadu_si256(row_ptr as *const __m256i);
                    let tapv = _mm256_set1_epi32(taps[t]);
                    acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v, tapv));
                }
                let acc = _mm256_srav_epi32(_mm256_add_epi32(acc, round_vec), shift_vec);
                _mm256_storeu_si256(out.as_mut_ptr().add(r * w + c) as *mut __m256i, acc);
                c += 8;
            }
            while c < w {
                let mut s: i32 = 0;
                for (t, tap) in taps.iter().enumerate() {
                    s += tap * intermediate[(base_row + t) * w + c];
                }
                out[r * w + c] = round2(s, inter_round1);
                c += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_inter_plane_buf(
        &mut self,
        plane: usize,
        ref_rc: RefPlanes<'_>,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        mv: [i32; 2],
        interp_cur: [u8; 2],
        inter_round1: u32,
        out: &mut [i32],
        scale_ref_w: i64,
        scale_ref_h: i64,
    ) -> Result<()> {
        let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
        let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
        let frame_w = self.hdr.frame_width.max(1) as i64;
        let frame_h = self.hdr.frame_height.max(1) as i64;
        // xScale/yScale per section 7.11.3.3.
        let sh = REF_SCALE_SHIFT as u32;
        let x_scale = ((scale_ref_w << sh) + (frame_w / 2)) / frame_w;
        let y_scale = ((scale_ref_h << sh) + (frame_h / 2)) / frame_h;
        let half_sample: i64 = 1 << (SUBPEL_BITS - 1);
        let orig_x = ((x as i64) << SUBPEL_BITS) + (((2 * mv[1] as i64) >> subx)) + half_sample;
        let orig_y = ((y as i64) << SUBPEL_BITS) + (((2 * mv[0] as i64) >> suby)) + half_sample;
        let base_x = orig_x * x_scale - (half_sample << sh);
        let base_y = orig_y * y_scale - (half_sample << sh);
        let off: i64 = (1 << (SCALE_SUBPEL_BITS - SUBPEL_BITS)) / 2;
        let rnd_shift = (REF_SCALE_SHIFT + SUBPEL_BITS - SCALE_SUBPEL_BITS) as u32;
        let start_x = round2_signed_i64(base_x, rnd_shift) + off;
        let start_y = round2_signed_i64(base_y, rnd_shift) + off;
        let step_x = round2_signed_i64(x_scale, (REF_SCALE_SHIFT - SCALE_SUBPEL_BITS) as u32);
        let step_y = round2_signed_i64(y_scale, (REF_SCALE_SHIFT - SCALE_SUBPEL_BITS) as u32);

        let (src_plane, ref_stride, last_x, last_y) = ref_rc.plane(plane, subx, suby);
        let bit_depth = self.bit_depth() as u32;
        let mut inter_round0: u32 = 3;
        if bit_depth == 12 {
            inter_round0 += 2;
        }
        let filt_h = Self::remap_interp_filter(interp_cur[1] as usize, w);
        let filt_v = Self::remap_interp_filter(interp_cur[0] as usize, h);
        let intermediate_h = (((h as i64 - 1) * step_y + (1 << SCALE_SUBPEL_BITS) - 1)
            >> SCALE_SUBPEL_BITS)
            + 8;
        let intermediate_h = intermediate_h.max(0) as usize;
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;
        if step_x == 1024 && step_y == 1024 && !has_avx2 {
            let phase = |start: i64| ((start >> 6) & 15) as usize;
            filter_unscaled(
                (src_plane, ref_stride, last_x, last_y),
                (start_x >> 10, start_y >> 10),
                (w, h),
                &SUBPEL_FILTERS[filt_h][phase(start_x)],
                &SUBPEL_FILTERS[filt_v][phase(start_y)],
                (inter_round0, inter_round1),
                &mut self.inter_scratch,
                out,
            );
            return Ok(());
        }
        let mut intermediate = std::mem::take(&mut self.inter_scratch);
        intermediate.clear();
        intermediate.reserve(intermediate_h * w);
        // SAFETY: capacity ensured above; every element is written by
        // the horizontal pass below before any read in the vertical pass.
        unsafe {
            intermediate.set_len(intermediate_h * w);
        }
        let base_sample_y = start_y >> 10;
        // Per-column phase/base precomputed once (rows share them).
        let mut col_phase = [0usize; 128];
        let mut col_base = [0i64; 128];
        let mut col_interior = [false; 128];
        for c in 0..w.min(128) {
            let p = start_x + step_x * c as i64;
            col_phase[c] = ((p >> 6) & 15) as usize;
            let bc = (p >> 10) - 3;
            col_base[c] = bc;
            col_interior[c] = bc >= 0 && bc + 7 <= last_x;
        }
        #[cfg(target_arch = "x86_64")]
        let use_avx2_h = step_x == 1024 && is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2_h = false;
        if use_avx2_h {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                Self::horizontal_pass_avx2(
                    &mut intermediate,
                    src_plane,
                    w,
                    intermediate_h,
                    base_sample_y,
                    last_y as i32,
                    ref_stride,
                    last_x as i32,
                    start_x,
                    filt_h,
                    inter_round0,
                );
            }
        }
        if !use_avx2_h {
        for r in 0..intermediate_h {
            let ref_row = clip3(
                0,
                last_y as i32,
                (base_sample_y + r as i64 - 3) as i32,
            ) as usize;
            let row_off = ref_row * ref_stride;
            let dst_row = &mut intermediate[r * w..(r + 1) * w];
            for c in 0..w {
                let taps = &SUBPEL_FILTERS[filt_h][col_phase[c]];
                let mut s: i32 = 0;
                if col_interior[c] {
                    let bc = col_base[c] as usize + row_off;
                    for (t, tap) in taps.iter().enumerate() {
                        s += tap * src_plane[bc + t] as i32;
                    }
                } else {
                    let base_col = col_base[c];
                    for (t, tap) in taps.iter().enumerate() {
                        let col = clip3(0, last_x as i32, (base_col + t as i64) as i32) as usize;
                        s += tap * src_plane[row_off + col] as i32;
                    }
                }
                dst_row[c] = round2(s, inter_round0);
            }
        }
        }
        let frac_y = start_y & 1023;
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        if use_avx2 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                Self::vertical_pass_avx2(
                    &intermediate,
                    out,
                    w,
                    h,
                    filt_v,
                    frac_y,
                    step_y,
                    inter_round1,
                )
            }
        } else {
            for r in 0..h {
                let p = frac_y + step_y * r as i64;
                let phase = ((p >> 6) & 15) as usize;
                let taps = &SUBPEL_FILTERS[filt_v][phase];
                let base_row = (p >> 10) as usize;
                for c in 0..w {
                    let mut s: i32 = 0;
                    for (t, tap) in taps.iter().enumerate() {
                        s += tap * intermediate[(base_row + t) * w + c];
                    }
                    out[r * w + c] = round2(s, inter_round1);
                }
            }
        }
        self.inter_scratch = intermediate;
        Ok(())
    }

    fn is_smooth(&self, row: usize, col: usize, plane: usize) -> bool {
        let mode = if plane == 0 {
            self.y_modes[row * self.mi_cols + col]
        } else {
            self.uv_modes[row * self.mi_cols + col]
        } as usize;
        matches!(mode, SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED)
    }

    fn get_filter_type(&self, plane: usize) -> u8 {
        let mut above_smooth = false;
        let mut left_smooth = false;
        if plane == 0 && self.avail_u || plane > 0 && self.avail_u_chroma {
            let mut r = self.mi_row - 1;
            let mut c = self.mi_col;
            if plane > 0 {
                if self.subsampling_x() && (self.mi_col & 1) == 0 {
                    c += 1;
                }
                if self.subsampling_y() && (self.mi_row & 1) == 1 {
                    r -= 1;
                }
            }
            above_smooth = self.is_smooth(r, c, plane);
        }
        if plane == 0 && self.avail_l || plane > 0 && self.avail_l_chroma {
            let mut r = self.mi_row;
            let mut c = self.mi_col - 1;
            if plane > 0 {
                if self.subsampling_x() && (self.mi_col & 1) == 1 {
                    c -= 1;
                }
                if self.subsampling_y() && (self.mi_row & 1) == 0 {
                    r += 1;
                }
            }
            left_smooth = self.is_smooth(r, c, plane);
        }
        (above_smooth || left_smooth) as u8
    }

    // ---- residual ---------------------------------------------------------

    fn residual(&mut self) -> Result<()> {
        let width_chunks = (block_w(self.mi_size) >> 6).max(1);
        let height_chunks = (block_h(self.mi_size) >> 6).max(1);
        let mi_size_chunk = if width_chunks > 1 || height_chunks > 1 {
            BLOCK_64X64
        } else {
            self.mi_size
        };
        let plane_count = 1 + if self.has_chroma { 2 } else { 0 };
        for chunk_y in 0..height_chunks {
            for chunk_x in 0..width_chunks {
                let mi_row_chunk = self.mi_row + (chunk_y << 4);
                let mi_col_chunk = self.mi_col + (chunk_x << 4);
                for plane in 0..plane_count {
                    let tx_sz = if self.lossless { TX_4X4 } else { self.get_plane_tx_size(plane) };
                    let step_x = tx_w(tx_sz) >> 2;
                    let step_y = tx_h(tx_sz) >> 2;
                    let plane_sz = plane_residual_size(
                        mi_size_chunk,
                        plane,
                        self.subsampling_x() as usize,
                        self.subsampling_y() as usize,
                    );
                    let num4x4w = bw4(plane_sz);
                    let num4x4h = bh4(plane_sz);
                    if plane == 0 && self.is_inter && !self.lossless {
                        self.transform_tree_inter(
                            mi_col_chunk * MI_SIZE,
                            mi_row_chunk * MI_SIZE,
                            num4x4w * 4,
                            num4x4h * 4,
                        )?;
                        continue;
                    }
                    let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
                    let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
                    let base_x_block = (self.mi_col >> subx) * MI_SIZE;
                    let base_y_block = (self.mi_row >> suby) * MI_SIZE;
                    let mut y = 0;
                    while y < num4x4h {
                        let mut x = 0;
                        while x < num4x4w {
                            self.transform_block(
                                plane,
                                base_x_block,
                                base_y_block,
                                tx_sz,
                                x + ((chunk_x << 4) >> subx),
                                y + ((chunk_y << 4) >> suby),
                            )?;
                            x += step_x;
                        }
                        y += step_y;
                    }
                }
                let _ = (mi_row_chunk, mi_col_chunk);
            }
        }
        Ok(())
    }

    fn transform_tree_inter(
        &mut self,
        start_x: usize,
        start_y: usize,
        w: usize,
        h: usize,
    ) -> Result<()> {
        // Section 7.10 `transform_tree`: luma sizes come from InterTxSizes.
        if start_x >= self.mi_cols * MI_SIZE || start_y >= self.mi_rows * MI_SIZE {
            return Ok(());
        }
        let row = start_y >> 2;
        let col = start_x >> 2;
        let luma_tx = self.inter_tx_sizes[row * self.mi_cols + col] as usize;
        if w <= tx_w(luma_tx) && h <= tx_h(luma_tx) {
            let mut tx_sz = luma_tx;
            for cand in 0..TX_SIZES_ALL {
                if tx_w(cand) == w && tx_h(cand) == h {
                    tx_sz = cand;
                    break;
                }
            }
            return self.transform_block(0, start_x, start_y, tx_sz, 0, 0);
        }
        if w > h {
            self.transform_tree_inter(start_x, start_y, w / 2, h)?;
            self.transform_tree_inter(start_x + w / 2, start_y, w / 2, h)?;
        } else if w < h {
            self.transform_tree_inter(start_x, start_y, w, h / 2)?;
            self.transform_tree_inter(start_x, start_y + h / 2, w, h / 2)?;
        } else {
            self.transform_tree_inter(start_x, start_y, w / 2, h / 2)?;
            self.transform_tree_inter(start_x + w / 2, start_y, w / 2, h / 2)?;
            self.transform_tree_inter(start_x, start_y + h / 2, w / 2, h / 2)?;
            self.transform_tree_inter(start_x + w / 2, start_y + h / 2, w / 2, h / 2)?;
        }
        Ok(())
    }

    fn get_plane_tx_size(&self, plane: usize) -> usize {
        plane_tx_size(
            plane,
            self.tx_size,
            self.mi_size,
            self.subsampling_x() as usize,
            self.subsampling_y() as usize,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_block(
        &mut self,
        plane: usize,
        base_x: usize,
        base_y: usize,
        tx_sz: usize,
        x: usize,
        y: usize,
    ) -> Result<()> {
        let start_x = base_x + 4 * x;
        let start_y = base_y + 4 * y;
        let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
        let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
        let row = (start_y << suby) >> MI_SIZE_LOG2;
        let col = (start_x << subx) >> MI_SIZE_LOG2;
        let sb_mask = self.sb_size4 - 1;
        let sub_block_mi_row = row & sb_mask;
        let sub_block_mi_col = col & sb_mask;
        let step_x = tx_w(tx_sz) >> MI_SIZE_LOG2;
        let step_y = tx_h(tx_sz) >> MI_SIZE_LOG2;
        let max_x = (self.mi_cols * MI_SIZE) >> subx;
        let max_y = (self.mi_rows * MI_SIZE) >> suby;
        if start_x >= max_x || start_y >= max_y {
            return Ok(());
        }

        let mode = if plane == 0 {
            self.y_mode
        } else if self.uv_mode == UV_CFL_PRED {
            DC_PRED
        } else {
            self.uv_mode
        };
        let have_left = (if plane == 0 { self.avail_l } else { self.avail_l_chroma }) || x > 0;
        let have_above = (if plane == 0 { self.avail_u } else { self.avail_u_chroma }) || y > 0;
        let bd = self.sb_size4 + 2;
        let r0 = sub_block_mi_row >> suby;
        let c0 = sub_block_mi_col >> subx;
        let have_above_right = self.block_decoded[plane][r0][c0 + step_x + 1] != 0;
        let have_below_left = self.block_decoded[plane][r0 + step_y + 1][c0] != 0;
        let _ = bd;
        let filter_type = self.get_filter_type(plane);
        let bit_depth = self.bit_depth();
        let ssx = self.subsampling_x();
        let ssy = self.subsampling_y();
        let enable_edge = self.seq.enable_intra_edge_filter;
        let stride = self.plane_stride(plane);
        let is_palette = (plane == 0 && self.palette_size_y > 0)
            || (plane > 0 && self.palette_size_uv > 0);
        if self.is_inter {
            // Prediction already filled by `compute_prediction`.
        } else if is_palette {
            // Palette prediction (section 7.11.4).
            for i in 0..tx_h(tx_sz) {
                for j in 0..tx_w(tx_sz) {
                    let idx = if plane == 0 {
                        self.color_map_y[(y * 4 + i) * 64 + (x * 4 + j)] as usize
                    } else {
                        self.color_map_uv[(y * 4 + i) * 64 + (x * 4 + j)] as usize
                    };
                    let v = match plane {
                        0 => self.palette_colors_y[idx],
                        1 => self.palette_colors_u[idx],
                        _ => self.palette_colors_v[idx],
                    };
                    self.planes[plane][(start_y + i) * stride + (start_x + j)] = v as u16;
                }
            }
        } else {
            predict_intra(
            &mut self.planes,
            plane,
            start_x,
            start_y,
            have_left,
            have_above,
            have_above_right,
            have_below_left,
            mode,
            tx_w_log2(tx_sz),
            tx_h_log2(tx_sz),
            bit_depth,
            ssx,
            ssy,
            self.mi_cols,
            self.mi_rows,
            stride,
            self.angle_delta_y,
            self.angle_delta_uv,
            self.use_filter_intra,
            self.filter_intra_mode,
            enable_edge,
            filter_type,
        )?;
        }

        if plane > 0 && !self.is_inter && self.uv_mode == UV_CFL_PRED {
            let cfl_luma_stride = self.plane_stride(0);
            let cfl_bit_depth = self.bit_depth();
            let cfl_ssx = self.subsampling_x();
            let cfl_ssy = self.subsampling_y();
            predict_chroma_from_luma(
                &mut self.planes,
                plane,
                start_x,
                start_y,
                tx_sz,
                self.cfl_alpha_u,
                self.cfl_alpha_v,
                self.max_luma_w,
                self.max_luma_h,
                cfl_bit_depth,
                cfl_ssx,
                cfl_ssy,
                cfl_luma_stride,
                stride,
            )?;
        }
        if plane == 0 && !self.is_inter {
            self.max_luma_w = start_x + step_x * 4;
            self.max_luma_h = start_y + step_y * 4;
        }

        if !self.skip {
            let eob = self.coeffs(plane, start_x, start_y, tx_sz)?;
            if eob > 0 {
                self.reconstruct(plane, start_x, start_y, tx_sz)?;
            }
        }
        // `BlockDecoded` is indexed in plane coordinates: the specification
        // writes at `(subBlockMiRow >> subY) + i`, so subsampled planes use
        // the shifted grid here too.
        let br = (sub_block_mi_row >> suby) + 1;
        let bc = (sub_block_mi_col >> subx) + 1;
        for i in 0..step_y {
            for j in 0..step_x {
                self.block_decoded[plane][(br + i) % (self.sb_size4 + 2)]
                    [(bc + j) % (self.sb_size4 + 2)] = 1;
            }
        }
        // `LoopfilterTxSizes` is stored at plane 4x4 granularity; `row`/`col`
        // are luma 4x4 coordinates scaled by the subsampling factors.
        let lf_w = self.mi_cols >> subx;
        let lf_h = self.mi_rows >> suby;
        let lf_row = row >> suby;
        let lf_col = col >> subx;
        for i in 0..step_y {
            for j in 0..step_x {
                if lf_row + i < lf_h && lf_col + j < lf_w {
                    self.lf_tx_sizes[plane][(lf_row + i) * lf_w + (lf_col + j)] = tx_sz as u8;
                }
            }
        }
        Ok(())
    }

    // ---- coefficient decoding --------------------------------------------

    fn get_qindex(&self, ignore_delta_q: bool, segment_id: usize) -> i32 {
        let mut qindex = if ignore_delta_q {
            self.hdr.base_q_idx as i32
        } else {
            self.current_qindex
        };
        if self.seg_feature_active_idx(segment_id, SEG_LVL_ALT_Q) {
            qindex += self.hdr.seg_feature_data[segment_id][SEG_LVL_ALT_Q];
        }
        clip3(0, 255, qindex)
    }

    /// `SegQMLevel[plane][segment_id]` from section 5.10: 15 (flat) when
    /// qmatrix is unused or the segment is lossless, else qm_y/qm_u/qm_v.
    fn seg_qm_level(&self, plane: usize) -> u8 {
        if !self.hdr.using_qmatrix {
            return 15;
        }
        if self.lossless_for_segment(self.segment_id) {
            15
        } else {
            match plane {
                0 => self.hdr.qm_y,
                1 => self.hdr.qm_u,
                _ => self.hdr.qm_v,
            }
        }
    }

    fn get_dc_quant(&self, plane: usize) -> i32 {
        let qindex = self.get_qindex(false, self.segment_id);
        let b = match plane {
            0 => qindex + self.hdr.delta_q_y_dc,
            1 => qindex + self.hdr.delta_q_u_dc,
            _ => qindex + self.hdr.delta_q_v_dc,
        };
        let bd = ((self.bit_depth() - 8) >> 1) as usize;
        DC_QLOOKUP[bd][clip3(0, 255, b) as usize]
    }

    fn get_ac_quant(&self, plane: usize) -> i32 {
        let qindex = self.get_qindex(false, self.segment_id);
        let b = match plane {
            0 => qindex,
            1 => qindex + self.hdr.delta_q_u_ac,
            _ => qindex + self.hdr.delta_q_v_ac,
        };
        let bd = ((self.bit_depth() - 8) >> 1) as usize;
        AC_QLOOKUP[bd][clip3(0, 255, b) as usize]
    }

    fn get_tx_set(&self, tx_sz: usize) -> usize {
        let tx_sz_sqr = tx_size_sqr(tx_sz);
        let tx_sz_sqr_up = tx_size_sqr_up(tx_sz);
        if tx_sz_sqr_up > TX_32X32 {
            return TX_SET_DCTONLY;
        }
        if self.is_inter {
            if self.hdr.reduced_tx_set || tx_sz_sqr_up == TX_32X32 {
                TX_SET_INTER_3
            } else if tx_sz_sqr == TX_16X16 {
                TX_SET_INTER_2
            } else {
                TX_SET_INTER_1
            }
        } else if tx_sz_sqr_up == TX_32X32 {
            TX_SET_DCTONLY
        } else if self.hdr.reduced_tx_set {
            TX_SET_INTRA_2
        } else if tx_sz_sqr == TX_16X16 {
            TX_SET_INTRA_2
        } else {
            TX_SET_INTRA_1
        }
    }

    fn transform_type(&mut self, x4: usize, y4: usize, tx_sz: usize) {
        let set = self.get_tx_set(tx_sz);
        let qindex = self.get_qindex(true, self.segment_id);
        let tx_type = if set > 0 && qindex > 0 {
            let sqr = tx_size_sqr(tx_sz);
            if self.is_inter {
                let sym = if set == TX_SET_INTER_1 {
                    self.sd.read_symbol(&mut self.cdf.inter_tx_type_set1[sqr.min(1)])
                } else if set == TX_SET_INTER_2 {
                    self.sd.read_symbol(&mut self.cdf.inter_tx_type_set2)
                } else {
                    self.sd.read_symbol(&mut self.cdf.inter_tx_type_set3[sqr])
                };
                if set == TX_SET_INTER_1 {
                    TX_TYPE_INTER_INV_SET1[sym as usize] as usize
                } else if set == TX_SET_INTER_2 {
                    TX_TYPE_INTER_INV_SET2[sym as usize] as usize
                } else {
                    TX_TYPE_INTER_INV_SET3[sym as usize] as usize
                }
            } else {
                let intra_dir = if self.use_filter_intra {
                    FILTER_INTRA_MODE_TO_INTRA_DIR[self.filter_intra_mode]
                } else {
                    self.y_mode
                };
                let sym = if set == TX_SET_INTRA_1 {
                    self.sd
                        .read_symbol(&mut self.cdf.intra_tx_type_set1[sqr][intra_dir])
                } else {
                    self.sd
                        .read_symbol(&mut self.cdf.intra_tx_type_set2[sqr][intra_dir])
                };
                if set == TX_SET_INTRA_1 {
                    TX_TYPE_INTRA_INV_SET1[sym as usize] as usize
                } else {
                    TX_TYPE_INTRA_INV_SET2[sym as usize] as usize
                }
            }
        } else {
            DCT_DCT
        };
        for i in 0..(tx_w(tx_sz) >> 2) {
            for j in 0..(tx_h(tx_sz) >> 2) {
                if y4 + j < self.mi_rows && x4 + i < self.mi_cols {
                    self.tx_types[(y4 + j) * self.mi_cols + (x4 + i)] = tx_type as u8;
                }
            }
        }
    }

    fn get_tx_class(tx_type: usize) -> usize {
        if matches!(tx_type, V_DCT | V_ADST | V_FLIPADST) {
            TX_CLASS_VERT
        } else if matches!(tx_type, H_DCT | H_ADST | H_FLIPADST) {
            TX_CLASS_HORIZ
        } else {
            TX_CLASS_2D
        }
    }

    fn compute_tx_type(&self, plane: usize, tx_sz: usize, block_x: usize, block_y: usize) -> usize {
        if self.lossless || tx_size_sqr_up(tx_sz) > TX_32X32 {
            return DCT_DCT;
        }
        let tx_set = self.get_tx_set(tx_sz);
        if plane == 0 {
            return self.tx_types[block_y * self.mi_cols + block_x] as usize;
        }
        if self.is_inter {
            let x4 = block_x << self.subsampling_x() as usize;
            let y4 = block_y << self.subsampling_y() as usize;
            let x4 = x4.max(self.mi_col);
            let y4 = y4.max(self.mi_row);
            let tx_type = self.tx_types[y4 * self.mi_cols + x4] as usize;
            if !is_tx_type_in_set(tx_set, tx_type, self.is_inter) {
                return DCT_DCT;
            }
            return tx_type;
        }
        // Chroma intra: the transform type is derived from the UV mode.
        let tx_type = MODE_TO_TXFM[self.uv_mode.min(MODE_TO_TXFM.len() - 1)] as usize;
        if !is_tx_type_in_set(tx_set, tx_type, self.is_inter) {
            return DCT_DCT;
        }
        tx_type
    }

    fn get_scan(&self, tx_sz: usize) -> &'static [u16] {
        let tx_type = self.plane_tx_type;
        if tx_sz == TX_16X64 {
            return &DEFAULT_SCAN_16X32;
        }
        if tx_sz == TX_64X16 {
            return &DEFAULT_SCAN_32X16;
        }
        if tx_size_sqr_up(tx_sz) == TX_64X64 {
            return &DEFAULT_SCAN_32X32;
        }
        if tx_type == IDTX {
            return default_scan(tx_sz);
        }
        let prefer_row = matches!(tx_type, V_DCT | V_ADST | V_FLIPADST);
        let prefer_col = matches!(tx_type, H_DCT | H_ADST | H_FLIPADST);
        if prefer_row {
            mrow_scan(tx_sz)
        } else if prefer_col {
            mcol_scan(tx_sz)
        } else {
            default_scan(tx_sz)
        }
    }

    fn get_coeff_base_ctx(
        &self,
        tx_sz: usize,
        tx_class: usize,
        pos: usize,
        c: usize,
        is_eob: bool,
        bwl: usize,
        width: usize,
        height: usize,
    ) -> usize {
        if is_eob {
            if c == 0 {
                return SIG_COEF_CONTEXTS - 4;
            }
            if c <= (height << bwl) / 8 {
                return SIG_COEF_CONTEXTS - 3;
            }
            if c <= (height << bwl) / 4 {
                return SIG_COEF_CONTEXTS - 2;
            }
            return SIG_COEF_CONTEXTS - 1;
        }
        let row = pos >> bwl;
        let col = pos - (row << bwl);
        let mut mag = 0i32;
        for idx in 0..SIG_REF_DIFF_OFFSET_NUM {
            let ref_row = row as i32 + SIG_REF_DIFF_OFFSET[tx_class][idx][0];
            let ref_col = col as i32 + SIG_REF_DIFF_OFFSET[tx_class][idx][1];
            if ref_row >= 0 && ref_col >= 0 && (ref_row as usize) < height && (ref_col as usize) < width
            {
                mag += (self.quant[ref_row as usize * width + ref_col as usize].abs()).min(3);
            }
        }
        let ctx = ((mag + 1) >> 1).min(4) as usize;
        if tx_class == TX_CLASS_2D {
            if row == 0 && col == 0 {
                return 0;
            }
            return ctx + COEFF_BASE_CTX_OFFSET[tx_sz][row.min(4)][col.min(4)] as usize;
        }
        let idx = if tx_class == TX_CLASS_VERT { row } else { col };
        ctx + COEFF_BASE_POS_CTX_OFFSET[idx.min(2)] as usize
    }

    fn coeff_br_ctx(&self, tx_class: usize, pos: usize, bwl: usize, txw: usize, txh: usize) -> usize {
        let row = pos >> bwl;
        let col = pos - (row << bwl);
        let mut mag = 0i32;
        for idx in 0..3 {
            let ref_row = row as i32 + MAG_REF_OFFSET[tx_class][idx][0];
            let ref_col = col as i32 + MAG_REF_OFFSET[tx_class][idx][1];
            if ref_row >= 0 && ref_col >= 0 && (ref_row as usize) < txh && (ref_col as usize) < txw {
                mag += self.quant[ref_row as usize * txw + ref_col as usize]
                    .min(COEFF_BASE_RANGE as i32 + NUM_BASE_LEVELS as i32 + 1);
            }
        }
        let mag = ((mag + 1) >> 1).min(6) as usize;
        if pos == 0 {
            mag
        } else if tx_class == 0 {
            if row < 2 && col < 2 {
                mag + 7
            } else {
                mag + 14
            }
        } else if tx_class == 1 {
            if col == 0 {
                mag + 7
            } else {
                mag + 14
            }
        } else if row == 0 {
            mag + 7
        } else {
            mag + 14
        }
    }

    fn all_zero_ctx(&self, plane: usize, tx_sz: usize, x4: usize, y4: usize) -> usize {
        let mut max_x4 = self.mi_cols;
        let mut max_y4 = self.mi_rows;
        if plane > 0 {
            if self.subsampling_x() {
                max_x4 >>= 1;
            }
            if self.subsampling_y() {
                max_y4 >>= 1;
            }
        }
        let w = tx_w(tx_sz);
        let h = tx_h(tx_sz);
        let w4 = w >> 2;
        let h4 = h >> 2;
        let bsize = plane_residual_size(
            self.mi_size,
            plane,
            self.subsampling_x() as usize,
            self.subsampling_y() as usize,
        );
        let bw = block_w(bsize);
        let bh = block_h(bsize);
        if plane == 0 {
            let mut top = 0i32;
            let mut left = 0i32;
            for k in 0..w4 {
                if x4 + k < max_x4 {
                    top = top.max(self.above_level[plane][x4 + k]);
                }
            }
            for k in 0..h4 {
                if y4 + k < max_y4 {
                    left = left.max(self.left_level[plane][y4 + k]);
                }
            }
            top = top.min(255);
            left = left.min(255);
            if bw == w && bh == h {
                0
            } else if top == 0 && left == 0 {
                1
            } else if top == 0 || left == 0 {
                2 + (top.max(left) > 3) as usize
            } else if top.max(left) <= 3 {
                4
            } else if top.min(left) <= 3 {
                5
            } else {
                6
            }
        } else {
            let mut above = 0i32;
            let mut left = 0i32;
            for i in 0..w4 {
                if x4 + i < max_x4 {
                    above |= self.above_level[plane][x4 + i];
                    above |= self.above_dc[plane][x4 + i];
                }
            }
            for i in 0..h4 {
                if y4 + i < max_y4 {
                    left |= self.left_level[plane][y4 + i];
                    left |= self.left_dc[plane][y4 + i];
                }
            }
            let mut ctx = (above != 0) as usize + (left != 0) as usize;
            ctx += 7;
            if bw * bh > w * h {
                ctx += 3;
            }
            ctx
        }
    }

    fn dc_sign_ctx(&self, plane: usize, tx_sz: usize, x4: usize, y4: usize) -> usize {
        let mut max_x4 = self.mi_cols;
        let mut max_y4 = self.mi_rows;
        if plane > 0 {
            if self.subsampling_x() {
                max_x4 >>= 1;
            }
            if self.subsampling_y() {
                max_y4 >>= 1;
            }
        }
        let w4 = tx_w(tx_sz) >> 2;
        let h4 = tx_h(tx_sz) >> 2;
        let mut dc_sign = 0i32;
        for k in 0..w4 {
            if x4 + k < max_x4 {
                let sign = self.above_dc[plane][x4 + k];
                if sign == 1 {
                    dc_sign -= 1;
                } else if sign == 2 {
                    dc_sign += 1;
                }
            }
        }
        for k in 0..h4 {
            if y4 + k < max_y4 {
                let sign = self.left_dc[plane][y4 + k];
                if sign == 1 {
                    dc_sign -= 1;
                } else if sign == 2 {
                    dc_sign += 1;
                }
            }
        }
        if dc_sign < 0 {
            1
        } else if dc_sign > 0 {
            2
        } else {
            0
        }
    }
    fn coeffs(&mut self, plane: usize, start_x: usize, start_y: usize, tx_sz: usize) -> Result<usize> {
        let x4 = start_x >> 2;
        let y4 = start_y >> 2;
        let w4 = tx_w(tx_sz) >> 2;
        let h4 = tx_h(tx_sz) >> 2;
        let tx_sz_ctx = (tx_size_sqr(tx_sz) + tx_size_sqr_up(tx_sz) + 1) >> 1;
        let ptype = (plane > 0) as usize;
        let seg_eob = if tx_sz == TX_16X64 || tx_sz == TX_64X16 {
            512
        } else {
            (tx_w(tx_sz) * tx_h(tx_sz)).min(1024)
        };
        for c in self.quant[..seg_eob].iter_mut() {
            *c = 0;
        }
        let mut cul_level = 0i32;
        let mut dc_category = 0i32;

        let ctx = self.all_zero_ctx(plane, tx_sz, x4, y4);
        let all_zero = self.sd.read_symbol(&mut self.cdf.txb_skip[0][tx_sz_ctx][ctx]) != 0;
        if all_zero {
            // Section 5.11.39: even a skipped transform block writes its
            // (zero) level and DC-sign contexts for the neighbouring blocks,
            // and luma transform types default to DCT_DCT.
            if plane == 0 {
                for i in 0..w4 {
                    for j in 0..h4 {
                        if y4 + j < self.mi_rows && x4 + i < self.mi_cols {
                            self.tx_types[(y4 + j) * self.mi_cols + (x4 + i)] = DCT_DCT as u8;
                        }
                    }
                }
            }
            for i in 0..w4 {
                if x4 + i < self.above_level[plane].len() {
                    self.above_level[plane][x4 + i] = 0;
                    self.above_dc[plane][x4 + i] = 0;
                }
            }
            for i in 0..h4 {
                if y4 + i < self.left_level[plane].len() {
                    self.left_level[plane][y4 + i] = 0;
                    self.left_dc[plane][y4 + i] = 0;
                }
            }
            return Ok(0);
        }

        if plane == 0 {
            self.transform_type(x4, y4, tx_sz);
        }
        self.plane_tx_type = self.compute_tx_type(plane, tx_sz, x4, y4);
        let tx_class = Self::get_tx_class(self.plane_tx_type);
        let scan = self.get_scan(tx_sz);
        let adj_tx = adjusted_tx_size(tx_sz);
        let bwl = tx_w_log2(adj_tx);
        let adj_w = 1usize << bwl;
        let adj_h = tx_h(adj_tx);

        let eob_multisize =
            tx_w_log2(tx_sz).min(5) + tx_h_log2(tx_sz).min(5) - 4;
        let eob_ctx = if Self::get_tx_class(self.plane_tx_type) == TX_CLASS_2D {
            0
        } else {
            1
        };
        let eob_pt = match eob_multisize {
            0 => self.sd.read_symbol(&mut self.cdf.eob_pt_16[0][ptype][eob_ctx]) as usize + 1,
            1 => self.sd.read_symbol(&mut self.cdf.eob_pt_32[0][ptype][eob_ctx]) as usize + 1,
            2 => self.sd.read_symbol(&mut self.cdf.eob_pt_64[0][ptype][eob_ctx]) as usize + 1,
            3 => self.sd.read_symbol(&mut self.cdf.eob_pt_128[0][ptype][eob_ctx]) as usize + 1,
            4 => self.sd.read_symbol(&mut self.cdf.eob_pt_256[0][ptype][eob_ctx]) as usize + 1,
            5 => self.sd.read_symbol(&mut self.cdf.eob_pt_512[0][ptype]) as usize + 1,
            _ => self.sd.read_symbol(&mut self.cdf.eob_pt_1024[0][ptype]) as usize + 1,
        };

        let mut eob = if eob_pt < 2 {
            eob_pt as i32
        } else {
            (1 << (eob_pt - 2)) + 1
        };
        let eob_shift = (eob_pt as i32 - 3).max(-1);
        if eob_shift >= 0 {
            let sym = self
                .sd
                .read_symbol(&mut self.cdf.eob_extra[0][tx_sz_ctx][ptype][(eob_pt - 3) as usize]);
            if sym != 0 {
                eob += 1 << eob_shift;
            }
            for i in 1..(eob_pt as i32 - 2).max(0) {
                let shift = (eob_pt as i32 - 2).max(0) - 1 - i;
                let bit = self.sd.read_literal(1);
                if bit != 0 {
                    eob += 1 << shift;
                }
            }
        }

        let mut c = eob as i32 - 1;
        while c >= 0 {
            let pos = scan[c as usize] as usize;
            let level;
            if c == eob as i32 - 1 {
                let ctx = self.get_coeff_base_ctx(tx_sz, tx_class, pos, c as usize, true, bwl, adj_w, adj_h)
                    + SIG_COEF_CONTEXTS_EOB
                    - SIG_COEF_CONTEXTS;
                let sym = self
                    .sd
                    .read_symbol(&mut self.cdf.coeff_base_eob[0][tx_sz_ctx][ptype][ctx]);
                level = sym as i32 + 1;
            } else {
                let ctx = self.get_coeff_base_ctx(tx_sz, tx_class, pos, c as usize, false, bwl, adj_w, adj_h);
                level = self
                    .sd
                    .read_symbol(&mut self.cdf.coeff_base[0][tx_sz_ctx][ptype][ctx])
                    as i32;
            }
            let mut level = level;
            if level > NUM_BASE_LEVELS as i32 {
                for _ in 0..COEFF_BASE_RANGE / (BR_CDF_SIZE - 1) {
                    let ctx = self.coeff_br_ctx(tx_class, pos, bwl, adj_w, adj_h);
                    let sym = self.sd.read_symbol(
                        &mut self.cdf.coeff_br[0][tx_sz_ctx.min(TX_32X32)][ptype][ctx],
                    );
                    level += sym as i32;
                    if sym < (BR_CDF_SIZE - 1) as u8 {
                        break;
                    }
                }
            }
            self.quant[pos] = level;
            c -= 1;
        }

        for c in 0..eob {
            let pos = scan[c as usize] as usize;
            let sign;
            if self.quant[pos] != 0 {
                if c == 0 {
                    let ctx = self.dc_sign_ctx(plane, tx_sz, x4, y4);
                    sign = self.sd.read_symbol(&mut self.cdf.dc_sign[0][ptype][ctx]) as i32;
                } else {
                    sign = self.sd.read_literal(1) as i32;
                }
            } else {
                sign = 0;
            }
            if self.quant[pos] > (NUM_BASE_LEVELS + COEFF_BASE_RANGE) as i32 {
                let mut length = 0;
                loop {
                    length += 1;
                    // Levels keep 20 bits, so a longer code has no meaning.
                    if length > 20 {
                        return Err(Error::Invalid("coefficient level overflow"));
                    }
                    let bit = self.sd.read_literal(1);
                    if bit != 0 {
                        break;
                    }
                }
                let mut x = 1i32;
                let mut i = length - 2;
                while i >= 0 {
                    let bit = self.sd.read_literal(1) as i32;
                    x = (x << 1) | bit;
                    i -= 1;
                }
                self.quant[pos] = x + COEFF_BASE_RANGE as i32 + NUM_BASE_LEVELS as i32;
            }
            self.quant[pos] &= 0xFFFFF;
            if pos == 0 && self.quant[pos] > 0 {
                dc_category = if sign != 0 { 1 } else { 2 };
            }
            cul_level += self.quant[pos];
            if sign != 0 {
                self.quant[pos] = -self.quant[pos];
            }
        }
        cul_level = cul_level.min(63);

        for i in 0..w4 {
            if x4 + i < self.above_level[plane].len() {
                self.above_level[plane][x4 + i] = cul_level;
                self.above_dc[plane][x4 + i] = dc_category;
            }
        }
        for i in 0..h4 {
            if y4 + i < self.left_level[plane].len() {
                self.left_level[plane][y4 + i] = cul_level;
                self.left_dc[plane][y4 + i] = dc_category;
            }
        }
        Ok(eob as usize)
    }

    /// AVX2 prediction-plus-residual add with clipping (non-flipped,
    /// fully in-bounds blocks only).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn reconstruct_add_avx2(
        pred: &mut [u16],
        stride: usize,
        sx: usize,
        sy: usize,
        w: usize,
        h: usize,
        res: &[[i32; 64]; 64],
        maxval: i32,
    ) {
        use std::arch::x86_64::*;
        let zero = _mm256_setzero_si256();
        let maxv = _mm256_set1_epi32(maxval);
        for i in 0..h {
            let base = (sy + i) * stride + sx;
            let mut j = 0usize;
            while j + 8 <= w {
                let p = _mm256_cvtepu16_epi32(_mm_loadu_si128(
                    pred.as_ptr().add(base + j) as *const __m128i,
                ));
                let r = _mm256_loadu_si256(res[i].as_ptr().add(j) as *const __m256i);
                let v = _mm256_min_epi32(
                    _mm256_max_epi32(_mm256_add_epi32(p, r), zero),
                    maxv,
                );
                let packed = _mm256_packus_epi32(v, zero);
                let packed = _mm256_permute4x64_epi64(packed, 0xd8);
                _mm_storeu_si128(
                    pred.as_mut_ptr().add(base + j) as *mut __m128i,
                    _mm256_castsi256_si128(packed),
                );
                j += 8;
            }
            while j < w {
                let v = clip3(0, maxval, pred[base + j] as i32 + res[i][j]);
                pred[base + j] = v as u16;
                j += 1;
            }
        }
    }

    fn reconstruct(&mut self, plane: usize, start_x: usize, start_y: usize, tx_sz: usize) -> Result<()> {
        let dq_shift: u32 = match tx_sz {
            TX_32X32 | TX_16X32 | TX_32X16 | TX_16X64 | TX_64X16 => 1,
            TX_64X64 | TX_32X64 | TX_64X32 => 2,
            _ => 0,
        };
        let w = tx_w(tx_sz);
        let h = tx_h(tx_sz);
        let tw = w.min(32);
        let th = h.min(32);
        let flip_ud = matches!(
            self.plane_tx_type,
            FLIPADST_DCT | FLIPADST_ADST | V_FLIPADST | FLIPADST_FLIPADST
        );
        let flip_lr = matches!(
            self.plane_tx_type,
            DCT_FLIPADST | ADST_FLIPADST | H_FLIPADST | FLIPADST_FLIPADST
        );
        let lo = -(1 << (7 + self.bit_depth()));
        let hi = (1 << (7 + self.bit_depth())) - 1;
        let q_dc = self.get_dc_quant(plane);
        let q_ac = self.get_ac_quant(plane);
        let qm_level = if self.hdr.using_qmatrix && self.plane_tx_type < IDTX {
            let level = self.seg_qm_level(plane);
            if level < 15 { Some(level as usize) } else { None }
        } else {
            None
        };
        for i in 0..th {
            for j in 0..tw {
                let q = if i == 0 && j == 0 { q_dc } else { q_ac };
                let q2 = if let Some(level) = qm_level {
                    let m = QUANTIZER_MATRIX[level][(plane > 0) as usize]
                        [QM_OFFSET[tx_sz] + i * tw + j] as i32;
                    round2(q * m, 5)
                } else {
                    q
                };
                // A 20-bit level times the quantiser needs more than 32 bits.
                let dq = self.quant[i * tw + j] as i64 * q2 as i64;
                let magnitude = ((dq.abs() & 0xFFFFFF) >> dq_shift) as i32;
                let dq2 = if dq < 0 { -magnitude } else { magnitude };
                self.dq_scratch[i][j] = clip3(lo, hi, dq2);
            }
        }
        inv_2d(
            tx_sz,
            self.plane_tx_type,
            self.lossless,
            self.bit_depth(),
            &self.dq_scratch,
            &mut self.res_scratch,
        );
        let stride = self.plane_stride(plane);
        let plane_h = self.plane_height(plane);
        #[cfg(target_arch = "x86_64")]
        let use_avx2_add = !flip_lr
            && !flip_ud
            && start_x + w <= stride
            && start_y + h <= plane_h
            && is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2_add = false;
        if use_avx2_add {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                let maxval = (1i32 << self.bit_depth()) - 1;
            Self::reconstruct_add_avx2(
                    &mut self.planes[plane],
                    stride,
                    start_x,
                    start_y,
                    w,
                    h,
                    &self.res_scratch,
                    maxval,
                );
            }
            return Ok(());
        }
        for i in 0..h {
            for j in 0..w {
                let xx = if flip_lr { w - j - 1 } else { j };
                let yy = if flip_ud { h - i - 1 } else { i };
                let py = start_y + yy;
                let px = start_x + xx;
                if py >= plane_h || px >= stride {
                    continue;
                }
                let v = self.planes[plane][py * stride + px] as i32 + self.res_scratch[i][j];
                self.planes[plane][py * stride + px] = self.clip1(v) as u16;
            }
        }
        Ok(())
    }

    // ---- post filters (sections 7.14 and 7.15) ---------------------------

    /// Run the frame-level post filters: deblocking, CDEF, then loop
    /// restoration (sections 7.14, 7.15, 7.17).
    pub fn apply_filters(&mut self) -> Result<()> {
        self.loop_filter();
        if self.hdr.uses_lr {
            // Samples outside the current restoration stripe are taken from
            // the pre-CDEF frame, so keep a copy.
            let curr = self.planes.clone();
            self.cdef();
            self.loop_restoration(&curr);
        } else {
            self.cdef();
        }
        Ok(())
    }

    /// Upscaling process (section 7.15.4): horizontally upscale the coded
    /// planes to UpscaledWidth when superres is used. Runs after CDEF and
    /// before film grain; loop restoration at upscaled resolution is not
    /// supported (rejected in `decode_frame`).
    pub fn apply_superres(&mut self) {
        if !self.hdr.use_superres {
            return;
        }
        const SCALE_BITS: i32 = 14;
        const EXTRA_BITS: i32 = 8;
        let fw = self.hdr.frame_width as i32;
        let uw = self.hdr.upscaled_width as i32;
        let fh = self.hdr.frame_height as i32;
        for plane in 0..3 {
            let (subx, suby) = if plane > 0 {
                (self.subsampling_x() as i32, self.subsampling_y() as i32)
            } else {
                (0, 0)
            };
            // Round2(w, sub) = ceil(w / 2^sub) for plane sizes.
            let down_w = (fw + ((1 << subx) - 1)) >> subx;
            let up_w = (uw + ((1 << subx) - 1)) >> subx;
            let plane_h = (fh + ((1 << suby) - 1)) >> suby;
            let step_x = ((down_w << SCALE_BITS) + (up_w / 2)) / up_w;
            let err = up_w * step_x - (down_w << SCALE_BITS);
            let initial = (-(((up_w - down_w) << (SCALE_BITS - 1))) + up_w / 2) / up_w
                + (1 << (EXTRA_BITS - 1))
                - err / 2;
            let initial = initial & ((1 << SCALE_BITS) - 1);
            let coded_stride = self.plane_stride(plane);
            let max_x = ((self.mi_cols >> subx) * MI_SIZE) as i32 - 1;
            let src = std::mem::take(&mut self.planes[plane]);
            let mut out = vec![0u16; (up_w * plane_h) as usize];
            for y in 0..plane_h {
                for x in 0..up_w {
                    let src_x = -(1 << SCALE_BITS) + initial + x * step_x;
                    let src_px = src_x >> SCALE_BITS;
                    let subpel = ((src_x & ((1 << SCALE_BITS) - 1)) >> EXTRA_BITS) as usize;
                    let mut sum = 0i32;
                    for k in 0..8 {
                        let sx = clip3(0, max_x, src_px + k - 3) as usize;
                        sum += src[y as usize * coded_stride + sx] as i32
                            * UPSCALE_FILTER[subpel][k as usize];
                    }
                    out[(y * up_w + x) as usize] = self.clip1(round2(sum, 7)) as u16;
                }
            }
            self.planes[plane] = out;
        }
        self.upscaled_stride = Some(uw as usize);
    }

    /// Frame post-processing in spec order (section 7.18): loop filter,
    /// CDEF, superres upscaling of both frames, then loop restoration at
    /// the upscaled resolution. Returns the reference-frame snapshot
    /// (post-LR planes at display resolution).
    pub fn apply_filters_with_superres(&mut self) -> RefFrameData {
        self.loop_filter();
        let precdef = if self.hdr.uses_lr {
            self.planes.clone()
        } else {
            [Vec::new(), Vec::new(), Vec::new()]
        };
        self.cdef();
        if self.hdr.use_superres {
            self.apply_superres();
            if self.hdr.uses_lr {
                let up_cdef = self.planes.clone();
                let saved_stride = self.upscaled_stride.take();
                let _ = std::mem::replace(&mut self.planes, precdef);
                self.apply_superres();
                let curr_up = std::mem::take(&mut self.planes);
                self.planes = up_cdef;
                self.upscaled_stride = saved_stride;
                self.loop_restoration(&curr_up);
            }
        } else if self.hdr.uses_lr {
            self.loop_restoration(&precdef);
        }
        self.take_ref_data()
    }

    /// `get_source_sample()` from section 7.17.6.
    #[allow(clippy::too_many_arguments)]
    fn lr_source_sample(
        &self,
        curr: &Planes,
        cdef: &Planes,
        plane: usize,
        x: i32,
        y: i32,
        stripe_start_y: i32,
        stripe_end_y: i32,
        plane_end_x: i32,
        plane_end_y: i32,
    ) -> i32 {
        let x = x.clamp(0, plane_end_x);
        let mut y = y.clamp(0, plane_end_y);
        let stride = self.plane_stride(plane);
        if y < stripe_start_y {
            y = y.max(stripe_start_y - 2);
            curr[plane][y as usize * stride + x as usize] as i32
        } else if y > stripe_end_y {
            y = y.min(stripe_end_y + 2);
            curr[plane][y as usize * stride + x as usize] as i32
        } else {
            cdef[plane][y as usize * stride + x as usize] as i32
        }
    }

    /// Loop restoration process (section 7.17): filter each 4x4 block whose
    /// plane has a restoration type. Reads come from the pre/post-CDEF
    /// snapshots; writes go to a fresh copy of the CDEF frame.
    fn loop_restoration(&mut self, curr: &Planes) {
        let cdef = std::mem::take(&mut self.planes);
        let mut out = cdef.clone();
        let fw = if self.hdr.use_superres {
            self.hdr.upscaled_width as usize
        } else {
            self.hdr.frame_width as usize
        };
        let fh = self.hdr.frame_height as usize;
        for plane in 0..self.num_planes() {
            if self.hdr.frame_restoration_type[plane] == RESTORE_NONE {
                continue;
            }
            let (subx, suby) = if plane > 0 {
                (self.subsampling_x() as usize, self.subsampling_y() as usize)
            } else {
                (0, 0)
            };
            let unit_size = self.hdr.loop_restoration_size[plane].max(1);
            let pw = (fw + (1 << subx) - 1) >> subx;
            let ph = (fh + (1 << suby) - 1) >> suby;
            let unit_rows = count_units_in_frame(unit_size, ph);
            let unit_cols = count_units_in_frame(unit_size, pw);
            // Blocks are assigned to units by
            // `Min(unitRows-1, (((row*MI_SIZE+8) >> subY) / unitSize))`
            // (section 7.17.1): group band rows by assigned unit row.
            let bh_px = (MI_SIZE >> suby) as i32;
            let mut band_y = 0i32;
            while band_y < ph as i32 {
                let b = band_y / bh_px;
                let ur = ((((b * 4) + 8) >> suby) / unit_size as i32).min(unit_rows as i32 - 1);
                let mut y1 = band_y + bh_px;
                while y1 < ph as i32 {
                    let b2 = y1 / bh_px;
                    let ur2 = ((((b2 * 4) + 8) >> suby) / unit_size as i32).min(unit_rows as i32 - 1);
                    if ur2 != ur {
                        break;
                    }
                    y1 += bh_px;
                }
                let y1 = y1.min(ph as i32);
                for uc in 0..unit_cols {
                    let idx = ur as usize * unit_cols + uc;
                    let x = (uc * unit_size) as i32;
                    // The last unit also takes what is left of the row.
                    let w = if uc + 1 == unit_cols { pw - x as usize } else { unit_size };
                    let h = (y1 - band_y) as usize;
                    if w == 0 || h == 0 {
                        continue;
                    }
                    match self.lr_types[plane][idx] {
                        RESTORE_WIENER => self.wiener_filter(
                            curr, &cdef, &mut out, plane, x, band_y, w, h, idx, suby,
                            pw as i32 - 1, ph as i32 - 1,
                        ),
                        RESTORE_SGRPROJ => self.sgrproj_filter(
                            curr, &cdef, &mut out, plane, x, band_y, w, h, idx, suby,
                            pw as i32 - 1, ph as i32 - 1,
                        ),
                        _ => {}
                    }
                }
                band_y = y1;
            }
        }
        self.planes = out;
    }

    /// AVX2 Wiener horizontal pass for one row (interior columns only in
    /// the vector part; scalar tail for the remaining columns).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn wiener_h_row_avx2(
        src: &[u16],
        row_off: usize,
        x: usize,
        w: usize,
        hfilter: &[i32; 7],
        inter_row: &mut [i32],
        inter0: u32,
        lo: i32,
        hi: i32,
    ) {
        use std::arch::x86_64::*;
        let round_add = if inter0 == 0 {
            0
        } else {
            1 << (inter0 - 1)
        };
        let round_vec = _mm256_set1_epi32(round_add);
        let shift_vec = _mm256_set1_epi32(inter0 as i32);
        let lo_vec = _mm256_set1_epi32(lo);
        let hi_vec = _mm256_set1_epi32(hi);
        let mut c = 0usize;
        while c + 8 <= w {
            let mut acc = _mm256_setzero_si256();
            for t in 0..7 {
                let ptr = src.as_ptr().add(row_off + x + c + t - 3);
                let v = _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr as *const __m128i));
                acc = _mm256_add_epi32(
                    acc,
                    _mm256_mullo_epi32(v, _mm256_set1_epi32(hfilter[t])),
                );
            }
            let acc = _mm256_srav_epi32(_mm256_add_epi32(acc, round_vec), shift_vec);
            let acc = _mm256_min_epi32(_mm256_max_epi32(acc, lo_vec), hi_vec);
            _mm256_storeu_si256(inter_row.as_mut_ptr().add(c) as *mut __m256i, acc);
            c += 8;
        }
        while c < w {
            let cx = x + c;
            let mut sum = 0i32;
            for t in 0..7 {
                sum += hfilter[t] * src[row_off + cx + t - 3] as i32;
            }
            inter_row[c] = clip3(lo, hi, round2(sum, inter0));
            c += 1;
        }
    }

    /// AVX2 Wiener vertical pass for one stripe chunk.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn wiener_v_avx2(
        inter: &[i32],
        out_plane: &mut [u16],
        w: usize,
        ch: usize,
        vfilter: &[i32; 7],
        inter1: u32,
        maxval: i32,
        stride: usize,
        out_row0: usize,
        x: usize,
    ) {
        use std::arch::x86_64::*;
        let round_add = if inter1 == 0 {
            0
        } else {
            1 << (inter1 - 1)
        };
        let round_vec = _mm256_set1_epi32(round_add);
        let shift_vec = _mm256_set1_epi32(inter1 as i32);
        let max_vec = _mm256_set1_epi32(maxval);
        let zero = _mm256_setzero_si256();
        for r in 0..ch {
            let mut c = 0usize;
            while c + 8 <= w {
                let mut acc = zero;
                for t in 0..7 {
                    let v = _mm256_loadu_si256(
                        inter.as_ptr().add((r + t) * w + c) as *const __m256i
                    );
                    acc = _mm256_add_epi32(
                        acc,
                        _mm256_mullo_epi32(v, _mm256_set1_epi32(vfilter[t])),
                    );
                }
                let acc = _mm256_srav_epi32(_mm256_add_epi32(acc, round_vec), shift_vec);
                let acc = _mm256_min_epi32(_mm256_max_epi32(acc, zero), max_vec);
                let packed = _mm256_packus_epi32(acc, zero);
                let packed = _mm256_permute4x64_epi64(packed, 0xd8);
                _mm_storeu_si128(
                    out_plane.as_mut_ptr().add(out_row0 + r * stride + x + c) as *mut __m128i,
                    _mm256_castsi256_si128(packed),
                );
                c += 8;
            }
            while c < w {
                let mut sum = 0i32;
                for t in 0..7 {
                    sum += vfilter[t] * inter[(r + t) * w + c];
                }
                let v = clip3(0, maxval, round2(sum, inter1));
                out_plane[out_row0 + r * stride + x + c] = v as u16;
                c += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn wiener_filter(
        &self,
        curr: &Planes,
        cdef: &Planes,
        out: &mut Planes,
        plane: usize,
        x: i32,
        y: i32,
        w: usize,
        h: usize,
        idx: usize,
        suby: usize,
        plane_end_x: i32,
        plane_end_y: i32,
    ) {
        let bd = self.bit_depth() as i32;
        let inter0: u32 = if bd == 12 { 5 } else { 3 };
        let inter1: u32 = if bd == 12 { 9 } else { 11 };
        let vfilter = wiener_coeffs(self.lr_wiener[plane][idx][0]);
        let hfilter = wiener_coeffs(self.lr_wiener[plane][idx][1]);
        let offset = 1i32 << (bd + FILTER_BITS as i32 - inter0 as i32 - 1);
        let limit = (1i32 << (bd + 1 + FILTER_BITS as i32 - inter0 as i32)) - 1;
        let stride = self.plane_stride(plane);
        let interior = x >= 3 && x + w as i32 + 2 <= plane_end_x;
        let cend = y + h as i32;
        let mut cy = y;
        while cy < cend {
            let luma_y = cy << suby;
            let stripe_num = (luma_y + 8) / 64;
            let stripe_start_y = (-8 + stripe_num * 64) >> suby;
            let stripe_end_y = stripe_start_y + (64 >> suby) as i32 - 1;
            let chunk_end = (stripe_end_y + 1).min(cend);
            let ch = (chunk_end - cy) as usize;
            let ih = ch + 6;
            let mut inter = vec![0i32; w * ih];
            for r in 0..ih {
                let sy = (cy - 3 + r as i32).clamp(0, plane_end_y);
                let (src, row_off) = if sy < stripe_start_y {
                    (&curr[plane], sy.max(stripe_start_y - 2) as usize * stride)
                } else if sy > stripe_end_y {
                    (&curr[plane], sy.min(stripe_end_y + 2) as usize * stride)
                } else {
                    (&cdef[plane], sy as usize * stride)
                };
                #[cfg(target_arch = "x86_64")]
                let use_avx2_w = interior && is_x86_feature_detected!("avx2");
                #[cfg(not(target_arch = "x86_64"))]
                let use_avx2_w = false;
                if use_avx2_w {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        Self::wiener_h_row_avx2(
                            src,
                            row_off,
                            x as usize,
                            w,
                            &hfilter,
                            &mut inter[r * w..(r + 1) * w],
                            inter0,
                            -offset,
                            limit - offset,
                        );
                    }
                } else {
                    for c in 0..w {
                        let mut sum = 0i32;
                        if interior {
                            let cx = x as usize + c;
                            for t in 0..7 {
                                sum += hfilter[t] * src[row_off + cx + t - 3] as i32;
                            }
                        } else {
                            for t in 0..7 {
                                let cx = (x + c as i32 + t as i32 - 3).clamp(0, plane_end_x) as usize;
                                sum += hfilter[t] * src[row_off + cx] as i32;
                            }
                        }
                        inter[r * w + c] = clip3(-offset, limit - offset, round2(sum, inter0));
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            let use_avx2_wv = is_x86_feature_detected!("avx2");
            #[cfg(not(target_arch = "x86_64"))]
            let use_avx2_wv = false;
            if use_avx2_wv {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    Self::wiener_v_avx2(
                        &inter,
                        &mut out[plane],
                        w,
                        ch,
                        &vfilter,
                        inter1,
                        (1i32 << bd) - 1,
                        stride,
                        cy as usize * stride,
                        x as usize,
                    );
                }
            } else {
                for r in 0..ch {
                    for c in 0..w {
                        let mut sum = 0i32;
                        for t in 0..7 {
                            sum += vfilter[t] * inter[(r + t) * w + c];
                        }
                        let v = self.clip1(round2(sum, inter1));
                        out[plane][(cy as usize + r) * stride + x as usize + c] = v as u16;
                    }
                }
            }
            cy = chunk_end;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sgrproj_filter(
        &self,
        curr: &Planes,
        cdef: &Planes,
        out: &mut Planes,
        plane: usize,
        x: i32,
        y: i32,
        w: usize,
        h: usize,
        idx: usize,
        suby: usize,
        plane_end_x: i32,
        plane_end_y: i32,
    ) {
        let set = self.lr_sgr_set[plane][idx] as usize;
        let w0 = self.lr_sgr_xqd[plane][idx][0];
        let w1 = self.lr_sgr_xqd[plane][idx][1];
        let w2 = (1 << SGRPROJ_PRJ_BITS) - w0 - w1;
        let r0 = SGR_PARAMS[set][0];
        let r1 = SGR_PARAMS[set][2];
        let stride = self.plane_stride(plane);
        let cend = y + h as i32;
        let mut cy = y;
        while cy < cend {
            let luma_y = cy << suby;
            let stripe_num = (luma_y + 8) / 64;
            let stripe_start_y = (-8 + stripe_num * 64) >> suby;
            let stripe_end_y = stripe_start_y + (64 >> suby) as i32 - 1;
            let chunk_end = (stripe_end_y + 1).min(cend);
            let ch = (chunk_end - cy) as usize;
            let flt0 = self.sgr_box_filter(
                curr, cdef, plane, x, cy, w, ch, set, 0, stripe_start_y, stripe_end_y,
                plane_end_x, plane_end_y,
            );
            let flt1 = self.sgr_box_filter(
                curr, cdef, plane, x, cy, w, ch, set, 1, stripe_start_y, stripe_end_y,
                plane_end_x, plane_end_y,
            );
            for i in 0..ch {
                for j in 0..w {
                    let u = (cdef[plane][(cy as usize + i) * stride + x as usize + j] as i32)
                        << SGRPROJ_RST_BITS;
                    let mut v = w1 * u;
                    v += if r0 != 0 { w0 * flt0[i * w + j] } else { w0 * u };
                    v += if r1 != 0 { w2 * flt1[i * w + j] } else { w2 * u };
                    let sv = round2(v, SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS);
                    out[plane][(cy as usize + i) * stride + x as usize + j] = self.clip1(sv) as u16;
                }
            }
            cy = chunk_end;
        }
    }

    /// AVX2 SGRProj box accumulation for one row band (interior columns).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sgr_accum_row_avx2(
        acc_a: &mut [i32],
        acc_b: &mut [i32],
        src: &[u16],
        row_off: usize,
        x: i32,
        w: usize,
        aw: usize,
        arow: usize,
        r: i32,
    ) {
        use std::arch::x86_64::*;
        let mut j = -1i32;
        let j_end = w as i32;
        while j + 8 <= j_end {
            let aidx = arow + (j + 1) as usize;
            let mut acca = _mm256_loadu_si256(acc_a.as_ptr().add(aidx) as *const __m256i);
            let mut accb = _mm256_loadu_si256(acc_b.as_ptr().add(aidx) as *const __m256i);
            for dx in -r..=r {
                let ptr = src.as_ptr().add((row_off as i32 + x + j + dx) as usize);
                let v = _mm256_cvtepu16_epi32(_mm_loadu_si128(ptr as *const __m128i));
                accb = _mm256_add_epi32(accb, v);
                acca = _mm256_add_epi32(acca, _mm256_mullo_epi32(v, v));
            }
            _mm256_storeu_si256(acc_a.as_mut_ptr().add(aidx) as *mut __m256i, acca);
            _mm256_storeu_si256(acc_b.as_mut_ptr().add(aidx) as *mut __m256i, accb);
            j += 8;
        }
        while j <= j_end {
            let aidx = arow + (j + 1) as usize;
            let base = row_off as i32 + x + j;
            for dx in -r..=r {
                let c = src[(base + dx) as usize] as i32;
                acc_a[aidx] += c * c;
                acc_b[aidx] += c;
            }
            j += 1;
        }
        let _ = aw;
    }

const SGR_A2_TABLE: [i32; 255] = {
    let mut t = [0i32; 255];
    let mut z = 0usize;
    while z < 255 {
        t[z] = if z == 0 {
            1
        } else {
            ((((z as i64) << SGRPROJ_SGR_BITS) + (z as i64 / 2)) / (z as i64 + 1)) as i32
        };
        z += 1;
    }
    t
};

    /// Box filter process (section 7.17.3) for one SGRProj pass.
    #[allow(clippy::too_many_arguments)]
    fn sgr_box_filter(
        &self,
        curr: &Planes,
        cdef: &Planes,
        plane: usize,
        x: i32,
        y: i32,
        w: usize,
        h: usize,
        set: usize,
        pass: usize,
        stripe_start_y: i32,
        stripe_end_y: i32,
        plane_end_x: i32,
        plane_end_y: i32,
    ) -> Vec<i32> {
        let r = SGR_PARAMS[set][pass * 2];
        if r == 0 {
            return vec![0; w * h];
        }
        let eps = SGR_PARAMS[set][pass * 2 + 1] as i64;
        let bd = self.bit_depth() as i64;
        let n = (2 * r + 1) * (2 * r + 1);
        let n_i = n as i64;
        let n2e = n_i * n_i * eps;
        let s = (((1i64 << SGRPROJ_MTABLE_BITS) + n2e / 2) / n2e) as i64;
        let aw = w + 2;
        let mut a_arr = vec![0i32; aw * (h + 2)];
        let mut b_arr = vec![0i32; aw * (h + 2)];
        let one_over_n = ((1i64 << SGRPROJ_RECIP_BITS) + (n_i / 2)) / n_i;
        let stride = self.plane_stride(plane);
        let interior_x = x - 1 - r >= 0 && x + w as i32 + r <= plane_end_x;
        // Phase 1: accumulate per-position sums of c and c*c over the box,
        // hoisting the per-row source selection out of the tap loop.
        for i in -1..=(h as i32) {
            for dy in -r..=r {
                let sy = (y + i + dy).clamp(0, plane_end_y);
                let (src, row_off) = if sy < stripe_start_y {
                    (&curr[plane], sy.max(stripe_start_y - 2) as usize * stride)
                } else if sy > stripe_end_y {
                    (&curr[plane], sy.min(stripe_end_y + 2) as usize * stride)
                } else {
                    (&cdef[plane], sy as usize * stride)
                };
                #[cfg(target_arch = "x86_64")]
                let use_avx2_sgr = interior_x && is_x86_feature_detected!("avx2");
                #[cfg(not(target_arch = "x86_64"))]
                let use_avx2_sgr = false;
                if use_avx2_sgr {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        Self::sgr_accum_row_avx2(
                            &mut a_arr,
                            &mut b_arr,
                            src,
                            row_off,
                            x,
                            w,
                            aw,
                            (i + 1) as usize * aw,
                            r,
                        );
                    }
                } else {
                    for j in -1..=(w as i32) {
                        let aidx = (i + 1) as usize * aw + (j + 1) as usize;
                        if interior_x {
                            let base = row_off as i32 + x + j;
                            for dx in -r..=r {
                                let c = src[(base + dx) as usize] as i32;
                                a_arr[aidx] += c * c;
                                b_arr[aidx] += c;
                            }
                        } else {
                            for dx in -r..=r {
                                let cx = (x + j + dx).clamp(0, plane_end_x) as usize;
                                let c = src[row_off + cx] as i32;
                                a_arr[aidx] += c * c;
                                b_arr[aidx] += c;
                            }
                        }
                    }
                }
            }
        }
        // Phase 2: per-position variance scaling (in place over phase 1 sums).
        for i in -1..=(h as i32) {
            for j in -1..=(w as i32) {
                let aidx = (i + 1) as usize * aw + (j + 1) as usize;
                let a = a_arr[aidx] as i64;
                let b = b_arr[aidx] as i64;
                let a_r = round2_i64(a, (2 * (bd - 8)) as u32);
                let d = round2_i64(b, (bd - 8) as u32);
                let p = (a_r * n_i - d * d).max(0);
                let z = round2_i64(p * s, SGRPROJ_MTABLE_BITS);
                let a2 = if z >= 255 {
                    256
                } else {
                    Self::SGR_A2_TABLE[z as usize] as i64
                };
                let b2 = ((1i64 << SGRPROJ_SGR_BITS) - a2) * b * one_over_n;
                a_arr[aidx] = a2 as i32;
                b_arr[aidx] = round2_i64(b2, SGRPROJ_RECIP_BITS) as i32;
            }
        }
        let stride = self.plane_stride(plane);
        let mut f = vec![0i32; w * h];
        for i in 0..h as i32 {
            let shift: u32 = if pass == 0 && (i & 1) != 0 { 4 } else { 5 };
            for j in 0..w as i32 {
                let (mut a, mut b) = (0i64, 0i64);
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let weight: i64 = if pass == 0 {
                            if (i + dy) & 1 != 0 {
                                if dx == 0 { 6 } else { 5 }
                            } else {
                                0
                            }
                        } else if dx == 0 || dy == 0 {
                            4
                        } else {
                            3
                        };
                        let aidx = (i + dy + 1) as usize * aw + (j + dx + 1) as usize;
                        a += weight * a_arr[aidx] as i64;
                        b += weight * b_arr[aidx] as i64;
                    }
                }
                let center = cdef[plane][(y + i) as usize * stride + (x + j) as usize] as i64;
                let v = a * center + b;
                f[(i as usize) * w + j as usize] =
                    round2_i64(v, SGRPROJ_SGR_BITS + shift - SGRPROJ_RST_BITS) as i32;
            }
        }
        f
    }

    /// Film grain synthesis (section 7.18), applied on the reconstructed
    /// frame at FrameWidth x FrameHeight before cropping.
    pub fn apply_film_grain(&mut self) {
        let fg = match self.hdr.film_grain.clone() {
            Some(fg) if fg.apply_grain => fg,
            _ => return,
        };
        let bd = self.bit_depth() as i32;
        let w = if self.hdr.use_superres {
            self.hdr.upscaled_width as usize
        } else {
            self.hdr.frame_width as usize
        };
        let h = self.hdr.frame_height as usize;
        let subx = self.subsampling_x() as usize;
        let suby = self.subsampling_y() as usize;
        let num_planes = self.num_planes();
        let grain_center = 128 << (bd - 8);
        let grain_min = -grain_center;
        let grain_max = (256 << (bd - 8)) - 1 - grain_center;
        let lag = fg.ar_coeff_lag as i32;
        let shift = (12 - bd + fg.grain_scale_shift as i32) as u32;
        let ar_shift = (fg.ar_coeff_shift_minus_6 as i32 + 6) as u32;

        // Generate grain (7.18.3.3).
        let mut rr: u32 = fg.grain_seed as u32;
        let mut luma_grain = vec![0i32; 73 * 82];
        for y in 0..73 {
            for x in 0..82 {
                let g = if fg.num_y_points > 0 {
                    GAUSSIAN_SEQUENCE[grain_random_number(&mut rr, 11) as usize]
                } else {
                    0
                };
                luma_grain[y * 82 + x] = round2(g, shift);
            }
        }
        for y in 3..73 {
            for x in 3..79 {
                let mut s = 0i32;
                let mut pos = 0usize;
                for dr in -lag..=0 {
                    for dc in -lag..=lag {
                        if dr == 0 && dc == 0 {
                            break;
                        }
                        let c = fg.ar_coeffs_y_plus_128[pos] as i32;
                        s += luma_grain[(y as i32 + dr) as usize * 82 + (x as i32 + dc) as usize]
                            * c;
                        pos += 1;
                    }
                }
                let v = luma_grain[y * 82 + x] + round2(s, ar_shift);
                luma_grain[y * 82 + x] = clip3(grain_min, grain_max, v);
            }
        }
        let chroma_w = if subx != 0 { 44 } else { 82 };
        let chroma_h = if suby != 0 { 38 } else { 73 };
        let mut cb_grain = vec![0i32; chroma_w * chroma_h];
        let mut cr_grain = vec![0i32; chroma_w * chroma_h];
        if num_planes > 1 {
            rr = (fg.grain_seed ^ 0xb524) as u32;
            for y in 0..chroma_h {
                for x in 0..chroma_w {
                    let g = if fg.num_cb_points > 0 || fg.chroma_scaling_from_luma {
                        GAUSSIAN_SEQUENCE[grain_random_number(&mut rr, 11) as usize]
                    } else {
                        0
                    };
                    cb_grain[y * chroma_w + x] = round2(g, shift);
                }
            }
            rr = (fg.grain_seed ^ 0x49d8) as u32;
            for y in 0..chroma_h {
                for x in 0..chroma_w {
                    let g = if fg.num_cr_points > 0 || fg.chroma_scaling_from_luma {
                        GAUSSIAN_SEQUENCE[grain_random_number(&mut rr, 11) as usize]
                    } else {
                        0
                    };
                    cr_grain[y * chroma_w + x] = round2(g, shift);
                }
            }
            for y in 3..chroma_h {
                for x in 3..chroma_w - 3 {
                    let (mut s0, mut s1) = (0i32, 0i32);
                    let mut pos = 0usize;
                    for dr in -lag..=0 {
                        for dc in -lag..=lag {
                            let c0 = fg.ar_coeffs_cb_plus_128[pos] as i32;
                            let c1 = fg.ar_coeffs_cr_plus_128[pos] as i32;
                            if dr == 0 && dc == 0 {
                                if fg.num_y_points > 0 {
                                    let luma_x = ((x - 3) << subx) + 3;
                                    let luma_y = ((y - 3) << suby) + 3;
                                    let mut luma = 0i32;
                                    for i in 0..=suby {
                                        for j in 0..=subx {
                                            luma += luma_grain[(luma_y + i) * 82 + (luma_x + j)];
                                        }
                                    }
                                    luma = round2(luma, (subx + suby) as u32);
                                    s0 += luma * c0;
                                    s1 += luma * c1;
                                }
                                break;
                            }
                            s0 += cb_grain
                                [(y as i32 + dr) as usize * chroma_w + (x as i32 + dc) as usize]
                                * c0;
                            s1 += cr_grain
                                [(y as i32 + dr) as usize * chroma_w + (x as i32 + dc) as usize]
                                * c1;
                            pos += 1;
                        }
                    }
                    let idx = y * chroma_w + x;
                    cb_grain[idx] =
                        clip3(grain_min, grain_max, cb_grain[idx] + round2(s0, ar_shift));
                    cr_grain[idx] =
                        clip3(grain_min, grain_max, cr_grain[idx] + round2(s1, ar_shift));
                }
            }
        }

        // Scaling lookup tables (7.18.3.4).
        let get_xy = |plane: usize, i: usize| -> (i32, i32) {
            if plane == 0 || fg.chroma_scaling_from_luma {
                (fg.point_y_value[i] as i32, fg.point_y_scaling[i] as i32)
            } else if plane == 1 {
                (fg.point_cb_value[i] as i32, fg.point_cb_scaling[i] as i32)
            } else {
                (fg.point_cr_value[i] as i32, fg.point_cr_scaling[i] as i32)
            }
        };
        let mut scaling_lut = [[0i32; 256]; 3];
        for plane in 0..num_planes {
            let num_points = if plane == 0 || fg.chroma_scaling_from_luma {
                fg.num_y_points as usize
            } else if plane == 1 {
                fg.num_cb_points as usize
            } else {
                fg.num_cr_points as usize
            };
            if num_points == 0 {
                continue;
            }
            let (x0, y0) = get_xy(plane, 0);
            for lut in scaling_lut[plane][..x0 as usize].iter_mut() {
                *lut = y0;
            }
            for i in 0..num_points - 1 {
                let (xi, yi) = get_xy(plane, i);
                let (xj, yj) = get_xy(plane, i + 1);
                let (dx, dy) = (xj - xi, yj - yi);
                if dx == 0 {
                    continue;
                }
                let delta = dy * ((65536 + (dx >> 1)) / dx);
                for x in 0..dx {
                    scaling_lut[plane][(xi + x) as usize] = yi + ((x * delta + 32768) >> 16);
                }
            }
            let (xe, ye) = get_xy(plane, num_points - 1);
            for lut in scaling_lut[plane][xe as usize..].iter_mut() {
                *lut = ye;
            }
        }
        let scale_lut = |plane: usize, index: i32| -> i32 {
            let shift = (bd - 8) as u32;
            let x = (index >> shift) as usize;
            let rem = index - ((x as i32) << shift);
            if bd == 8 || x == 255 {
                scaling_lut[plane][x.min(255)]
            } else {
                let start = scaling_lut[plane][x];
                let end = scaling_lut[plane][x + 1];
                start + round2((end - start) * rem, shift)
            }
        };

        // Noise stripes (7.18.3.5).
        let num_stripes = ((h + 1) / 2 + 15) / 16;
        let stripe_w = w + 34;
        let chroma_stripe_w = ((w + (1 << subx) - 1) >> subx) + 34;
        let mut stripes: Vec<[Vec<i32>; 3]> = Vec::with_capacity(num_stripes);
        for luma_num in 0..num_stripes {
            let mut stripe: [Vec<i32>; 3] = [
                vec![0i32; 34 * stripe_w],
                vec![0i32; (34 >> suby) * chroma_stripe_w],
                vec![0i32; (34 >> suby) * chroma_stripe_w],
            ];
            rr = fg.grain_seed as u32;
            rr ^= (((luma_num * 37 + 178) & 255) << 8) as u32;
            rr ^= ((luma_num * 173 + 105) & 255) as u32;
            let mut grain_x = 0usize;
            while grain_x < (w + 1) / 2 {
                let rand = grain_random_number(&mut rr, 8);
                let offset_x = (rand >> 4) as usize;
                let offset_y = (rand & 15) as usize;
                for plane in 0..num_planes {
                    let (psx, psy) = if plane > 0 { (subx, suby) } else { (0, 0) };
                    let pox = if psx != 0 {
                        6 + offset_x
                    } else {
                        9 + offset_x * 2
                    };
                    let poy = if psy != 0 {
                        6 + offset_y
                    } else {
                        9 + offset_y * 2
                    };
                    let sw = if plane == 0 {
                        stripe_w
                    } else {
                        chroma_stripe_w
                    };
                    for i in 0..(34 >> psy) {
                        for j in 0..(34 >> psx) {
                            let mut g = match plane {
                                0 => luma_grain[(poy + i) * 82 + (pox + j)],
                                1 => cb_grain[(poy + i) * chroma_w + (pox + j)],
                                _ => cr_grain[(poy + i) * chroma_w + (pox + j)],
                            };
                            if psx == 0 {
                                let col = grain_x * 2 + j;
                                if j < 2 && fg.overlap_flag && grain_x > 0 {
                                    let old = stripe[plane][i * sw + col];
                                    g = if j == 0 {
                                        old * 27 + g * 17
                                    } else {
                                        old * 17 + g * 27
                                    };
                                    g = clip3(grain_min, grain_max, round2(g, 5));
                                }
                                stripe[plane][i * sw + col] = g;
                            } else {
                                let col = grain_x + j;
                                if j == 0 && fg.overlap_flag && grain_x > 0 {
                                    let old = stripe[plane][i * sw + col];
                                    g = old * 23 + g * 22;
                                    g = clip3(grain_min, grain_max, round2(g, 5));
                                }
                                stripe[plane][i * sw + col] = g;
                            }
                        }
                    }
                }
                grain_x += 16;
            }
            stripes.push(stripe);
        }

        // Noise image.
        let mut noise_image: [Vec<i32>; 3] = Default::default();
        for plane in 0..num_planes {
            let (psx, psy) = if plane > 0 { (subx, suby) } else { (0, 0) };
            let pw = (w + psx) >> psx;
            let ph = (h + psy) >> psy;
            let sw = if plane == 0 {
                stripe_w
            } else {
                chroma_stripe_w
            };
            let mut img = vec![0i32; pw * ph];
            for y in 0..ph {
                let luma_num = y >> (5 - psy);
                let i = y - (luma_num << (5 - psy));
                for x in 0..pw {
                    let mut g = stripes[luma_num][plane][i * sw + x];
                    if psy == 0 {
                        if i < 2 && luma_num > 0 && fg.overlap_flag {
                            let old = stripes[luma_num - 1][plane][(i + 32) * sw + x];
                            g = if i == 0 {
                                old * 27 + g * 17
                            } else {
                                old * 17 + g * 27
                            };
                            g = clip3(grain_min, grain_max, round2(g, 5));
                        }
                    } else if i < 1 && luma_num > 0 && fg.overlap_flag {
                        let old = stripes[luma_num - 1][plane][(i + 16) * sw + x];
                        g = old * 23 + g * 22;
                        g = clip3(grain_min, grain_max, round2(g, 5));
                    }
                    img[y * pw + x] = g;
                }
            }
            noise_image[plane] = img;
        }

        // Blend with the picture: chroma first (uses original luma), then luma.
        let (min_value, max_luma, max_chroma) = if fg.clip_to_restricted_range {
            let max_chroma = if self.seq.color.matrix_coefficients == 0 {
                235 << (bd - 8)
            } else {
                240 << (bd - 8)
            };
            (16 << (bd - 8), 235 << (bd - 8), max_chroma)
        } else {
            let max_all = (256 << (bd - 8)) - 1;
            (0, max_all, max_all)
        };
        let scaling_shift = (fg.grain_scaling_minus_8 as i32 + 8) as u32;
        let stride0 = self.plane_stride(0);
        let stride1 = self.plane_stride(1);
        if num_planes > 1 {
            let cw = (w + subx) >> subx;
            let ch = (h + suby) >> suby;
            for y in 0..ch {
                for x in 0..cw {
                    let luma_x = x << subx;
                    let luma_y = y << suby;
                    let next_x = (luma_x + 1).min(w - 1);
                    let average_luma = if subx != 0 {
                        round2(
                            self.planes[0][luma_y * stride0 + luma_x] as i32
                                + self.planes[0][luma_y * stride0 + next_x] as i32,
                            1,
                        )
                    } else {
                        self.planes[0][luma_y * stride0 + luma_x] as i32
                    };
                    if fg.num_cb_points > 0 || fg.chroma_scaling_from_luma {
                        let idx = y * stride1 + x;
                        let orig = self.planes[1][idx] as i32;
                        let merged = if fg.chroma_scaling_from_luma {
                            average_luma
                        } else {
                            let combined = average_luma * (fg.cb_luma_mult as i32 - 128)
                                + orig * (fg.cb_mult as i32 - 128);
                            self.clip1((combined >> 6) + ((fg.cb_offset as i32 - 256) << (bd - 8)))
                        };
                        let noise = round2(
                            scale_lut(1, merged) * noise_image[1][y * cw + x],
                            scaling_shift,
                        );
                        self.planes[1][idx] = clip3(min_value, max_chroma, orig + noise) as u16;
                    }
                    if fg.num_cr_points > 0 || fg.chroma_scaling_from_luma {
                        let idx = y * stride1 + x;
                        let orig = self.planes[2][idx] as i32;
                        let merged = if fg.chroma_scaling_from_luma {
                            average_luma
                        } else {
                            let combined = average_luma * (fg.cr_luma_mult as i32 - 128)
                                + orig * (fg.cr_mult as i32 - 128);
                            self.clip1((combined >> 6) + ((fg.cr_offset as i32 - 256) << (bd - 8)))
                        };
                        let noise = round2(
                            scale_lut(2, merged) * noise_image[2][y * cw + x],
                            scaling_shift,
                        );
                        self.planes[2][idx] = clip3(min_value, max_chroma, orig + noise) as u16;
                    }
                }
            }
        }
        if fg.num_y_points > 0 {
            for y in 0..h {
                for x in 0..w {
                    let idx = y * stride0 + x;
                    let orig = self.planes[0][idx] as i32;
                    let noise = round2(
                        scale_lut(0, orig) * noise_image[0][y * w + x],
                        scaling_shift,
                    );
                    self.planes[0][idx] = clip3(min_value, max_luma, orig + noise) as u16;
                }
            }
        }
    }

    fn plane_height(&self, plane: usize) -> usize {
        let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
        (self.mi_rows * MI_SIZE).next_multiple_of(64) >> suby
    }

    #[inline]
    fn sample(&self, plane: usize, y: usize, x: usize) -> i32 {
        self.planes[plane][y * self.plane_stride(plane) + x] as i32
    }

    #[inline]
    fn set_sample(&mut self, plane: usize, y: usize, x: usize, v: i32) {
        let stride = self.plane_stride(plane);
        self.planes[plane][y * stride + x] = v as u16;
    }

    #[inline]
    fn skip_at(&self, r: usize, c: usize) -> bool {
        r < self.mi_rows && c < self.mi_cols && self.skips[r * self.mi_cols + c] != 0
    }

    fn seg_feature_active_idx(&self, segment: usize, feature: usize) -> bool {
        self.hdr.segmentation_enabled && self.hdr.seg_feature_enabled[segment][feature]
    }

    fn loop_filter(&mut self) {
        let bd_shift = (self.bit_depth() - 8) as i32;
        for plane in 0..self.num_planes() {
            if plane == 0 && self.hdr.loop_filter_level[0] == 0 && self.hdr.loop_filter_level[1] == 0 {
                continue;
            }
            if plane != 0 && self.hdr.loop_filter_level[1 + plane] == 0 {
                continue;
            }
            let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
            let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
            for pass in 0..2usize {
                let mut str_cache: Vec<Option<[i32; 4]>> = vec![None; self.mi_cols * self.mi_rows];
                let (dx, dy) = if pass == 0 { (1usize, 0usize) } else { (0usize, 1usize) };
                let row_step = if plane == 0 { 1 } else { 1 << suby };
                let col_step = if plane == 0 { 1 } else { 1 << subx };
                let mut row = 0;
                while row < self.mi_rows {
                    let mut col = 0;
                    while col < self.mi_cols {
                        self.loop_filter_edge(plane, pass, row, col, dx, dy, subx, suby, bd_shift, &mut str_cache);
                        col += col_step;
                    }
                    row += row_step;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn loop_filter_edge(
        &mut self,
        plane: usize,
        pass: usize,
        row0: usize,
        col0: usize,
        dx: usize,
        dy: usize,
        subx: usize,
        suby: usize,
        bd_shift: i32,
        str_cache: &mut [Option<[i32; 4]>],
    ) {
        let x = col0 * MI_SIZE;
        let y = row0 * MI_SIZE;
        let on_screen = if x >= self.hdr.frame_width as usize || y >= self.hdr.frame_height as usize {
            false
        } else if pass == 0 && x == 0 {
            false
        } else if pass == 1 && y == 0 {
            false
        } else {
            true
        };
        if !on_screen {
            return;
        }
        let x_p = x >> subx;
        let y_p = y >> suby;
        let row = row0 | suby;
        let col = col0 | subx;
        if row >= self.mi_rows || col >= self.mi_cols {
            return;
        }
        let prev_row = row - (dy << suby);
        let prev_col = col - (dx << subx);
        let mi_idx = row * self.mi_cols + col;
        let mi_size = self.mi_sizes[mi_idx] as usize;
        let lf_w = self.mi_cols >> subx;
        let tx_sz = self.lf_tx_sizes[plane][(row >> suby) * lf_w + (col >> subx)] as usize;
        let prev_tx_sz =
            self.lf_tx_sizes[plane][(prev_row >> suby) * lf_w + (prev_col >> subx)] as usize;
        let plane_size = plane_residual_size(mi_size, plane, subx, suby);
        let skip = self.skips[mi_idx] != 0;
        let is_intra = self.is_inters[mi_idx] == 0;
        // Block/tx dimensions are powers of two, so the edge tests are
        // mask operations rather than divisions.
        let is_block_edge = if pass == 0 {
            x_p & (block_w(plane_size) - 1) == 0
        } else {
            y_p & (block_h(plane_size) - 1) == 0
        };
        let is_tx_edge = if pass == 0 {
            x_p & (tx_w(tx_sz) - 1) == 0
        } else {
            y_p & (tx_h(tx_sz) - 1) == 0
        };
        let apply_filter = if !is_tx_edge {
            false
        } else {
            is_block_edge || !skip || is_intra
        };
        let base_size = if pass == 0 {
            tx_w(prev_tx_sz).min(tx_w(tx_sz))
        } else {
            tx_h(prev_tx_sz).min(tx_h(tx_sz))
        };
        let filter_size = if plane == 0 {
            16.min(base_size)
        } else {
            8.min(base_size)
        };
        let strength_of = |this: &Self, r: usize, c: usize, cache: &mut [Option<[i32; 4]>]| {
            let ci = r * this.mi_cols + c;
            match cache[ci] {
                Some(v) => v,
                None => {
                    let t = this.adaptive_filter_strength(r, c, plane, pass);
                    let v = [t.0, t.1, t.2, t.3];
                    cache[ci] = Some(v);
                    v
                }
            }
        };
        let [mut lvl, mut limit, mut blimit, mut thresh] = strength_of(self, row, col, str_cache);
        if lvl == 0 {
            let [l, lim, bl, th] = strength_of(self, prev_row, prev_col, str_cache);
            lvl = l;
            limit = lim;
            blimit = bl;
            thresh = th;
        }
        let filter_len = if filter_size == 4 {
            4
        } else if plane != 0 {
            6
        } else if filter_size == 8 {
            8
        } else {
            16
        };
        #[cfg(target_arch = "x86_64")]
        let use_sse_narrow = filter_size == 4
            && apply_filter
            && lvl > 0
            && is_x86_feature_detected!("sse4.1");
        #[cfg(not(target_arch = "x86_64"))]
        let use_sse_narrow = false;
        if use_sse_narrow && pass == 1 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                let stride = self.plane_stride(plane);
                Self::narrow_row_sse41(
                    &mut self.planes[plane],
                    stride,
                    x_p,
                    y_p,
                    thresh << bd_shift,
                    limit << bd_shift,
                    blimit << bd_shift,
                    bd_shift,
                );
            }
        } else if use_sse_narrow {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                let stride = self.plane_stride(plane);
                Self::narrow_col_sse41(
                    &mut self.planes[plane],
                    stride,
                    x_p,
                    y_p,
                    thresh << bd_shift,
                    limit << bd_shift,
                    blimit << bd_shift,
                    bd_shift,
                );
            }
        } else {
            for i in 0..MI_SIZE {
                if apply_filter && lvl > 0 {
                    let sx = x_p + dy * i;
                    let sy = y_p + dx * i;
                    if pass == 1 {
                        self.sample_filter::<true>(plane, sx, sy, limit, blimit, thresh, filter_size, filter_len, bd_shift);
                    } else {
                        self.sample_filter::<false>(plane, sx, sy, limit, blimit, thresh, filter_size, filter_len, bd_shift);
                    }
                }
            }
        }
    }

    fn adaptive_filter_strength(
        &self,
        row: usize,
        col: usize,
        plane: usize,
        pass: usize,
    ) -> (i32, i32, i32, i32) {
        // When both luma levels are zero the loop filter is disabled for
        // luma (the intra ref delta does not re-enable it).
        if plane == 0 && self.hdr.loop_filter_level[0] == 0 && self.hdr.loop_filter_level[1] == 0 {
            return (0, 1, 7, 0);
        }
        let idx = row * self.mi_cols + col;
        let segment = self.segment_ids[idx] as usize;
        let delta_lf_i = if self.hdr.delta_lf_multi {
            if plane == 0 {
                pass
            } else {
                plane + 1
            }
        } else {
            0
        };
        let delta_lf = self.delta_lfs[idx][delta_lf_i] as i32;
        let i = if plane == 0 { pass } else { plane + 1 };
        let base = clip3(
            0,
            MAX_LOOP_FILTER,
            delta_lf + self.hdr.loop_filter_level[i] as i32,
        );
        let mut lvl_seg = base;
        let feature = SEG_LVL_ALT_LF_Y_V + i;
        if self.seg_feature_active_idx(segment, feature) {
            lvl_seg += self.hdr.seg_feature_data[segment][feature];
            lvl_seg = clip3(0, MAX_LOOP_FILTER, lvl_seg);
        }
        if self.hdr.loop_filter_delta_enabled {
            let n_shift = lvl_seg >> 5;
            let ref_frame = self.ref_frames_mv[idx][0];
            if ref_frame == INTRA_FRAME {
                lvl_seg += self.hdr.loop_filter_ref_deltas[INTRA_FRAME as usize] << n_shift;
            } else {
                let mode = self.y_modes[idx] as usize;
                
                let mode_type = if mode >= NEARESTMV && mode != GLOBALMV && mode != GLOBAL_GLOBALMV {
                    1
                } else {
                    0
                };
                lvl_seg += (self.hdr.loop_filter_ref_deltas[ref_frame as usize] << n_shift)
                    + (self.hdr.loop_filter_mode_deltas[mode_type] << n_shift);
            }
            lvl_seg = clip3(0, MAX_LOOP_FILTER, lvl_seg);
        }
        let sharpness = self.hdr.loop_filter_sharpness as i32;
        let shift = if sharpness > 4 {
            2
        } else if sharpness > 0 {
            1
        } else {
            0
        };
        let limit = if sharpness > 0 {
            clip3(1, 9 - sharpness, lvl_seg >> shift)
        } else {
            (lvl_seg >> shift).max(1)
        };
        let blimit = 2 * (lvl_seg + 2) + limit;
        let thresh = lvl_seg >> 4;
        (lvl_seg, limit, blimit, thresh)
    }

    /// SSE4.1 narrow loop-filter for one horizontal-edge segment of 4
    /// samples (filter_size == 4): identical arithmetic to the scalar
    /// mask decision plus `narrow_filter`.
    /// Shared narrow-filter arithmetic on four sample lanes; returns the
    /// final (mask-blended) q0/p0/q1/p1 vectors.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn narrow4_sse41(
        q0v: std::arch::x86_64::__m128i,
        q1v: std::arch::x86_64::__m128i,
        p0v: std::arch::x86_64::__m128i,
        p1v: std::arch::x86_64::__m128i,
        thresh_bd: i32,
        limit_bd: i32,
        blimit_bd: i32,
        bd_shift: i32,
    ) -> (
        std::arch::x86_64::__m128i,
        std::arch::x86_64::__m128i,
        std::arch::x86_64::__m128i,
        std::arch::x86_64::__m128i,
    ) {
        use std::arch::x86_64::*;
        let zero = _mm_setzero_si128();
        let absdiff = |a: __m128i, b: __m128i| _mm_abs_epi32(_mm_sub_epi32(a, b));
        let thresh_v = _mm_set1_epi32(thresh_bd);
        let hev = _mm_or_si128(
            _mm_cmpgt_epi32(absdiff(p1v, p0v), thresh_v),
            _mm_cmpgt_epi32(absdiff(q1v, q0v), thresh_v),
        );
        let limit_v = _mm_set1_epi32(limit_bd);
        let mask = _mm_or_si128(
            _mm_or_si128(
                _mm_cmpgt_epi32(absdiff(p1v, p0v), limit_v),
                _mm_cmpgt_epi32(absdiff(q1v, q0v), limit_v),
            ),
            _mm_cmpgt_epi32(
                _mm_add_epi32(
                    _mm_slli_epi32(absdiff(p0v, q0v), 1),
                    _mm_srai_epi32(absdiff(p1v, q1v), 1),
                ),
                _mm_set1_epi32(blimit_bd),
            ),
        );
        let bd = bd_shift + 8;
        let fc_lo = _mm_set1_epi32(-(1 << (bd - 1)));
        let fc_hi = _mm_set1_epi32((1 << (bd - 1)) - 1);
        let fc = |v: __m128i| _mm_min_epi32(_mm_max_epi32(v, fc_lo), fc_hi);
        let bias = _mm_set1_epi32(0x80 << bd_shift);
        let ps1 = _mm_sub_epi32(p1v, bias);
        let ps0 = _mm_sub_epi32(p0v, bias);
        let qs0 = _mm_sub_epi32(q0v, bias);
        let qs1 = _mm_sub_epi32(q1v, bias);
        let filt0 = _mm_blendv_epi8(zero, fc(_mm_sub_epi32(ps1, qs1)), hev);
        let filt = fc(_mm_add_epi32(
            filt0,
            _mm_mullo_epi32(_mm_sub_epi32(qs0, ps0), _mm_set1_epi32(3)),
        ));
        let filter1 = _mm_srai_epi32(fc(_mm_add_epi32(filt, _mm_set1_epi32(4))), 3);
        let filter2 = _mm_srai_epi32(fc(_mm_add_epi32(filt, _mm_set1_epi32(3))), 3);
        let oq0 = _mm_add_epi32(fc(_mm_sub_epi32(qs0, filter1)), bias);
        let op0 = _mm_add_epi32(fc(_mm_add_epi32(ps0, filter2)), bias);
        let f = _mm_srai_epi32(_mm_add_epi32(filter1, _mm_set1_epi32(1)), 1);
        let oq1 = _mm_add_epi32(fc(_mm_sub_epi32(qs1, f)), bias);
        let op1 = _mm_add_epi32(fc(_mm_add_epi32(ps1, f)), bias);
        let skip_mask = _mm_or_si128(mask, hev);
        (
            _mm_blendv_epi8(oq0, q0v, mask),
            _mm_blendv_epi8(op0, p0v, mask),
            _mm_blendv_epi8(oq1, q1v, skip_mask),
            _mm_blendv_epi8(op1, p1v, skip_mask),
        )
    }

    /// Horizontal-edge narrow filter (pass 1): contiguous loads/stores.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn narrow_row_sse41(
        plane_data: &mut [u16],
        stride: usize,
        x: usize,
        y: usize,
        thresh_bd: i32,
        limit_bd: i32,
        blimit_bd: i32,
        bd_shift: i32,
    ) {
        use std::arch::x86_64::*;
        let load4 = |row: isize| -> __m128i {
            let ptr = plane_data.as_ptr().add((row as usize) * stride + x);
            _mm_cvtepu16_epi32(_mm_loadl_epi64(ptr as *const __m128i))
        };
        let (q0f, p0f, q1f, p1f) = Self::narrow4_sse41(
            load4(y as isize),
            load4(y as isize + 1),
            load4(y as isize - 1),
            load4(y as isize - 2),
            thresh_bd,
            limit_bd,
            blimit_bd,
            bd_shift,
        );
        let zero = _mm_setzero_si128();
        let mut store_row = |row: isize, vals: __m128i| {
            let packed = _mm_packus_epi32(vals, zero);
            _mm_storel_epi64(
                plane_data.as_mut_ptr().add((row as usize) * stride + x) as *mut __m128i,
                packed,
            );
        };
        store_row(y as isize, q0f);
        store_row(y as isize - 1, p0f);
        store_row(y as isize + 1, q1f);
        store_row(y as isize - 2, p1f);
    }

    /// Vertical-edge narrow filter (pass 0): strided samples gathered via
    /// scalar loads into lanes, scattered back via a stack staging array.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.1")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn narrow_col_sse41(
        plane_data: &mut [u16],
        stride: usize,
        x: usize,
        y: usize,
        thresh_bd: i32,
        limit_bd: i32,
        blimit_bd: i32,
        bd_shift: i32,
    ) {
        use std::arch::x86_64::*;
        let g = |dx: isize| -> __m128i {
            let c = (x as isize + dx) as usize;
            _mm_set_epi32(
                plane_data[(y + 3) * stride + c] as i32,
                plane_data[(y + 2) * stride + c] as i32,
                plane_data[(y + 1) * stride + c] as i32,
                plane_data[y * stride + c] as i32,
            )
        };
        let (q0f, p0f, q1f, p1f) = Self::narrow4_sse41(
            g(0),
            g(1),
            g(-1),
            g(-2),
            thresh_bd,
            limit_bd,
            blimit_bd,
            bd_shift,
        );
        let mut tmp = [0i32; 4];
        let put = |vals: __m128i, tmp: &mut [i32; 4]| {
            _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, vals);
        };
        put(q0f, &mut tmp);
        for i in 0..4 {
            plane_data[(y + i) * stride + x] = tmp[i] as u16;
        }
        put(p0f, &mut tmp);
        for i in 0..4 {
            plane_data[(y + i) * stride + x - 1] = tmp[i] as u16;
        }
        put(q1f, &mut tmp);
        for i in 0..4 {
            plane_data[(y + i) * stride + x + 1] = tmp[i] as u16;
        }
        put(p1f, &mut tmp);
        for i in 0..4 {
            plane_data[(y + i) * stride + x - 2] = tmp[i] as u16;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn sample_filter<const HORIZ: bool>(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        limit: i32,
        blimit: i32,
        thresh: i32,
        filter_size: usize,
        filter_len: usize,
        bd_shift: i32,
    ) {
        let dx: usize = if HORIZ { 0 } else { 1 };
        let dy: usize = if HORIZ { 1 } else { 0 };
        let stride = self.plane_stride(plane);
        let q0 = self.planes[plane][y * stride + x] as i32;
        let q1 = self.planes[plane][(y + dy) * stride + x + dx] as i32;
        let p0 = self.planes[plane][(y - dy) * stride + x - dx] as i32;
        let p1 = self.planes[plane][(y - dy * 2) * stride + x - dx * 2] as i32;

        let thresh_bd = thresh << bd_shift;
        let mut hev_mask = 0;
        if (p1 - p0).abs() > thresh_bd {
            hev_mask = 1;
        }
        if (q1 - q0).abs() > thresh_bd {
            hev_mask = 1;
        }

        let limit_bd = limit << bd_shift;
        let blimit_bd = blimit << bd_shift;
        let mut mask = 0;
        if (p1 - p0).abs() > limit_bd {
            mask = 1;
        }
        if (q1 - q0).abs() > limit_bd {
            mask = 1;
        }
        if (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 > blimit_bd {
            mask = 1;
        }
        let mut p2 = 0;
        let mut q2 = 0;
        let mut p3 = 0;
        let mut q3 = 0;
        if filter_len >= 6 {
            p2 = self.planes[plane][(y - dy * 3) * stride + x - dx * 3] as i32;
            q2 = self.planes[plane][(y + dy * 2) * stride + x + dx * 2] as i32;
            if (p2 - p1).abs() > limit_bd {
                mask = 1;
            }
            if (q2 - q1).abs() > limit_bd {
                mask = 1;
            }
        }
        if filter_len >= 8 {
            p3 = self.planes[plane][(y - dy * 4) * stride + x - dx * 4] as i32;
            q3 = self.planes[plane][(y + dy * 3) * stride + x + dx * 3] as i32;
            if (p3 - p2).abs() > limit_bd {
                mask = 1;
            }
            if (q3 - q2).abs() > limit_bd {
                mask = 1;
            }
        }
        if mask != 0 {
            return;
        }

        let threshold_bd = 1 << bd_shift;
        let mut flat_mask = true;
        if filter_size >= 8 {
            let mut fmask = 0;
            if (p1 - p0).abs() > threshold_bd {
                fmask = 1;
            }
            if (q1 - q0).abs() > threshold_bd {
                fmask = 1;
            }
            if (p2 - p0).abs() > threshold_bd {
                fmask = 1;
            }
            if (q2 - q0).abs() > threshold_bd {
                fmask = 1;
            }
            if filter_len >= 8 {
                if (p3 - p0).abs() > threshold_bd {
                    fmask = 1;
                }
                if (q3 - q0).abs() > threshold_bd {
                    fmask = 1;
                }
            }
            flat_mask = fmask == 0;
        }
        let mut flat_mask2 = true;
        if filter_size >= 16 {
            let p4 = self.planes[plane][(y - dy * 5) * stride + x - dx * 5] as i32;
            let q4 = self.planes[plane][(y + dy * 4) * stride + x + dx * 4] as i32;
            let p5 = self.planes[plane][(y - dy * 6) * stride + x - dx * 6] as i32;
            let q5 = self.planes[plane][(y + dy * 5) * stride + x + dx * 5] as i32;
            let p6 = self.planes[plane][(y - dy * 7) * stride + x - dx * 7] as i32;
            let q6 = self.planes[plane][(y + dy * 6) * stride + x + dx * 6] as i32;
            let mut fmask = 0;
            if (p6 - p0).abs() > threshold_bd {
                fmask = 1;
            }
            if (q6 - q0).abs() > threshold_bd {
                fmask = 1;
            }
            if (p5 - p0).abs() > threshold_bd {
                fmask = 1;
            }
            if (q5 - q0).abs() > threshold_bd {
                fmask = 1;
            }
            if (p4 - p0).abs() > threshold_bd {
                fmask = 1;
            }
            if (q4 - q0).abs() > threshold_bd {
                fmask = 1;
            }
            flat_mask2 = fmask == 0;
        }

        if filter_size == 4 || !flat_mask {
            self.narrow_filter(plane, x, y, dx, dy, q0, q1, p0, p1, hev_mask, bd_shift);
        } else {
            let log2_size = if filter_size == 8 || !flat_mask2 {
                3
            } else {
                4
            };
            self.wide_filter(plane, x, y, dx, dy, log2_size);
        }
    }

    #[inline]
    fn narrow_filter(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        dx: usize,
        dy: usize,
        q0: i32,
        q1: i32,
        p0: i32,
        p1: i32,
        hev_mask: i32,
        bd_shift: i32,
    ) {
        let bias = 0x80 << bd_shift;
        let ps1 = p1 - bias;
        let ps0 = p0 - bias;
        let qs0 = q0 - bias;
        let qs1 = q1 - bias;
        let mut filter = if hev_mask != 0 {
            filter4_clamp(ps1 - qs1, bd_shift)
        } else {
            0
        };
        filter = filter4_clamp(filter + 3 * (qs0 - ps0), bd_shift);
        let filter1 = filter4_clamp(filter + 4, bd_shift) >> 3;
        let filter2 = filter4_clamp(filter + 3, bd_shift) >> 3;
        let oq0 = filter4_clamp(qs0 - filter1, bd_shift) + bias;
        let op0 = filter4_clamp(ps0 + filter2, bd_shift) + bias;
        self.set_sample(plane, y, x, oq0);
        self.set_sample(plane, y - dy, x - dx, op0);
        if hev_mask == 0 {
            let filter = round2(filter1, 1);
            let oq1 = filter4_clamp(qs1 - filter, bd_shift) + bias;
            let op1 = filter4_clamp(ps1 + filter, bd_shift) + bias;
            self.set_sample(plane, y + dy, x + dx, oq1);
            self.set_sample(plane, y - dy * 2, x - dx * 2, op1);
        }
    }

    #[inline]
    fn wide_filter(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        dx: usize,
        dy: usize,
        log2_size: u32,
    ) {
        let (n, n2) = if log2_size == 4 {
            (6i32, 1i32)
        } else if plane == 0 {
            (3, 0)
        } else {
            (2, 1)
        };
        // Cache the 2n+2 distinct samples along the filter line once;
        // every tap position clamps into this range.
        let mut line = [0i32; 16];
        for (k, p) in (-(n + 1)..=n).enumerate() {
            let sy = (y as i32 + p * dy as i32) as usize;
            let sx = (x as i32 + p * dx as i32) as usize;
            line[k] = self.sample(plane, sy, sx);
        }
        // Prefix sums turn each output's 2n+1-tap convolution (with the
        // central taps weighted 2 and edge replication from clamping)
        // into O(1) range sums: base weight-1 window + central extra +
        // replicated end taps carrying their full weights.
        let mut pref = [0i32; 17];
        for k in 0..(2 * n + 2) as usize {
            pref[k + 1] = pref[k] + line[k];
        }
        let range_sum = |pref: &[i32; 17], a: i32, b: i32, n: i32| -> i32 {
            pref[(b + n + 2) as usize] - pref[(a + n + 1) as usize]
        };
        let mut wpref = [0i32; 14];
        for (k, j) in (-n..=n).enumerate() {
            wpref[k + 1] = wpref[k] + if j.abs() <= n2 { 2 } else { 1 };
        }
        let mut f = [0i32; 16];
        for i in -n..n {
            let mut t = range_sum(&pref, (i - n).max(-(n + 1)), (i + n).min(n), n);
            t += range_sum(&pref, (i - n2).max(-(n + 1)), (i + n2).min(n), n);
            let low_j_hi = -(n + 2) - i;
            if low_j_hi >= -n {
                let wsum = wpref[(low_j_hi + n + 1) as usize];
                t += wsum * line[0];
            }
            let high_j_lo = n + 1 - i;
            if high_j_lo <= n {
                let wsum = wpref[(2 * n + 1) as usize] - wpref[(high_j_lo + n) as usize];
                t += wsum * line[(2 * n + 1) as usize];
            }
            f[(i + n) as usize] = round2(t, log2_size);
        }
        for i in -n..n {
            let sy = (y as i32 + i * dy as i32) as usize;
            let sx = (x as i32 + i * dx as i32) as usize;
            self.set_sample(plane, sy, sx, f[(i + n) as usize]);
        }
    }

    // ---- CDEF -------------------------------------------------------------

    fn cdef(&mut self) {
        let orig = self.planes.clone();
        let step4 = 2usize; // Num_4x4_Blocks_Wide[ BLOCK_8X8 ]
        let cdef_size4 = 16usize;
        let cdef_mask4 = !(cdef_size4 - 1);
        let mut r = 0;
        while r < self.mi_rows {
            let mut c = 0;
            while c < self.mi_cols {
                let base_r = r & cdef_mask4;
                let base_c = c & cdef_mask4;
                let idx = self.cdef_idx[base_r * self.mi_cols + base_c];
                self.cdef_block(r, c, idx, &orig);
                c += step4;
            }
            r += step4;
        }
    }

    fn cdef_block(&mut self, r: usize, c: usize, idx: i8, orig: &Planes) {
        let subx = self.subsampling_x() as usize;
        let suby = self.subsampling_y() as usize;
        // The 8x8 blocks are disjoint and `planes` still holds the original
        // samples in this block's region, so no copy is needed.
        if idx < 0 {
            return;
        }
        let idx = idx as usize;
        let skip = self.skip_at(r, c)
            && self.skip_at(r + 1, c)
            && self.skip_at(r, c + 1)
            && self.skip_at(r + 1, c + 1);
        let coeff_shift = (self.bit_depth() - 8) as i32;
        if !skip {
            let uv_pri_raw = if self.num_planes() > 1 {
                self.hdr.cdef_uv_pri_strength[idx]
            } else {
                0
            };
            let (y_dir, var) = if self.hdr.cdef_y_pri_strength[idx] != 0 || uv_pri_raw != 0 {
                self.cdef_direction(r, c, orig)
            } else {
                (0, 0)
            };
            let mut pri_str = (self.hdr.cdef_y_pri_strength[idx] as i32) << coeff_shift;
            let sec_str = (self.hdr.cdef_y_sec_strength[idx] as i32) << coeff_shift;
            let dir = if pri_str == 0 { 0 } else { y_dir };
            let var_str = if (var >> 6) != 0 {
                floor_log2((var >> 6) as u32).min(12) as i32
            } else {
                0
            };
            pri_str = if var != 0 {
                (pri_str * (4 + var_str) + 8) >> 4
            } else {
                0
            };
            let damping = self.hdr.cdef_damping as i32 + coeff_shift;
            self.cdef_filter(0, r, c, pri_str, sec_str, damping, dir, orig);

            if self.num_planes() > 1 {
                let pri_str = (self.hdr.cdef_uv_pri_strength[idx] as i32) << coeff_shift;
                let sec_str = (self.hdr.cdef_uv_sec_strength[idx] as i32) << coeff_shift;
                let dir = if pri_str == 0 {
                    0
                } else {
                    CDEF_UV_DIR[subx][suby][y_dir]
                };
                // Unlike luma, chroma primary strength is not variance-scaled.
                let damping = self.hdr.cdef_damping as i32 + coeff_shift - 1;
                self.cdef_filter(1, r, c, pri_str, sec_str, damping, dir, orig);
                self.cdef_filter(2, r, c, pri_str, sec_str, damping, dir, orig);
            }
        }
    }

    fn cdef_direction(&self, r: usize, c: usize, orig: &Planes) -> (usize, i32) {
        let stride = self.plane_stride(0);
        let bd_shift = (self.bit_depth() - 8) as i32;
        let x0 = c * MI_SIZE;
        let y0 = r * MI_SIZE;
        let mut partial = [[0i32; 15]; 8];
        for i in 0..8 {
            for j in 0..8 {
                let x = ((orig[0][(y0 + i) * stride + x0 + j] as i32) >> bd_shift) - 128;
                partial[0][i + j] += x;
                partial[1][i + j / 2] += x;
                partial[2][i] += x;
                partial[3][3 + i - j / 2] += x;
                partial[4][7 + i - j] += x;
                partial[5][3 - i / 2 + j] += x;
                partial[6][j] += x;
                partial[7][i / 2 + j] += x;
            }
        }
        let mut cost = [0i64; 8];
        for i in 0..8 {
            cost[2] += (partial[2][i] as i64) * (partial[2][i] as i64);
            cost[6] += (partial[6][i] as i64) * (partial[6][i] as i64);
        }
        cost[2] *= DIV_TABLE[8] as i64;
        cost[6] *= DIV_TABLE[8] as i64;
        for i in 0..7 {
            cost[0] += ((partial[0][i] as i64) * (partial[0][i] as i64)
                + (partial[0][14 - i] as i64) * (partial[0][14 - i] as i64))
                * DIV_TABLE[i + 1] as i64;
            cost[4] += ((partial[4][i] as i64) * (partial[4][i] as i64)
                + (partial[4][14 - i] as i64) * (partial[4][14 - i] as i64))
                * DIV_TABLE[i + 1] as i64;
        }
        cost[0] += (partial[0][7] as i64) * (partial[0][7] as i64) * DIV_TABLE[8] as i64;
        cost[4] += (partial[4][7] as i64) * (partial[4][7] as i64) * DIV_TABLE[8] as i64;
        let mut i = 1;
        while i < 8 {
            for j in 0..5 {
                cost[i] += (partial[i][3 + j] as i64) * (partial[i][3 + j] as i64);
            }
            cost[i] *= DIV_TABLE[8] as i64;
            for j in 0..3 {
                cost[i] += ((partial[i][j] as i64) * (partial[i][j] as i64)
                    + (partial[i][10 - j] as i64) * (partial[i][10 - j] as i64))
                    * DIV_TABLE[2 * j + 2] as i64;
            }
            i += 2;
        }
        let mut best_cost = 0i64;
        let mut y_dir = 0usize;
        for i in 0..8 {
            if cost[i] > best_cost {
                best_cost = cost[i];
                y_dir = i;
            }
        }
        let var = ((best_cost - cost[(y_dir + 4) & 7]) >> 10) as i32;
        (y_dir, var)
    }

    #[allow(clippy::too_many_arguments)]
    /// AVX2 CDEF interior filtering: identical arithmetic to the scalar
    /// interior path in `cdef_filter`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cdef_filter_avx2(
        orig_plane: &[u16],
        out_plane: &mut [u16],
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        stride: usize,
        taps: &[(i32, i32, i32, i32); 12],
    ) {
        use std::arch::x86_64::*;
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi32(1);
        for i in 0..h {
            let mut j = 0usize;
            while j + 8 <= w {
                let base = (y0 + i) * stride + x0 + j;
                let xv = _mm256_cvtepu16_epi32(_mm_loadu_si128(
                    orig_plane.as_ptr().add(base) as *const __m128i,
                ));
                let mut acc = zero;
                let mut mn = xv;
                let mut mx = xv;
                for &(off, tap, thr, adj) in taps.iter() {
                    let pv = _mm256_cvtepu16_epi32(_mm_loadu_si128(
                        orig_plane.as_ptr().add((base as i32 + off) as usize) as *const __m128i,
                    ));
                    mn = _mm256_min_epi32(mn, pv);
                    mx = _mm256_max_epi32(mx, pv);
                    if thr == 0 {
                        continue;
                    }
                    let diff = _mm256_sub_epi32(pv, xv);
                    let a = _mm256_abs_epi32(diff);
                    let lim0 = _mm256_sub_epi32(
                        _mm256_set1_epi32(thr),
                        _mm256_srav_epi32(a, _mm256_set1_epi32(adj)),
                    );
                    let lim = _mm256_min_epi32(_mm256_max_epi32(lim0, zero), a);
                    let signed = _mm256_sign_epi32(lim, diff);
                    acc = _mm256_add_epi32(
                        acc,
                        _mm256_mullo_epi32(signed, _mm256_set1_epi32(tap)),
                    );
                }
                let neg01 = _mm256_and_si256(_mm256_srai_epi32(acc, 31), one);
                let t1 = _mm256_add_epi32(_mm256_sub_epi32(acc, neg01), _mm256_set1_epi32(8));
                let v = _mm256_add_epi32(xv, _mm256_srai_epi32(t1, 4));
                let v = _mm256_min_epi32(_mm256_max_epi32(v, mn), mx);
                let packed = _mm256_packus_epi32(v, zero);
                let packed = _mm256_permute4x64_epi64(packed, 0xd8);
                _mm_storeu_si128(
                    out_plane.as_mut_ptr().add(base) as *mut __m128i,
                    _mm256_castsi256_si128(packed),
                );
                j += 8;
            }
            while j < w {
                let base = (y0 + i) * stride + x0 + j;
                let x = orig_plane[base] as i32;
                let mut sum = 0i32;
                let mut max = x;
                let mut min = x;
                for &(off, tap, thr, adj) in taps.iter() {
                    let p = orig_plane[(base as i32 + off) as usize] as i32;
                    sum += tap * cdef_constrain_adj(p - x, thr, adj);
                    if p > max {
                        max = p;
                    }
                    if p < min {
                        min = p;
                    }
                }
                let v = x + ((8 + sum - (sum < 0) as i32) >> 4);
                out_plane[base] = clip3(min, max, v) as u16;
                j += 1;
            }
        }
    }

    fn cdef_filter(
        &mut self,
        plane: usize,
        r: usize,
        c: usize,
        pri_str: i32,
        sec_str: i32,
        damping: i32,
        dir: usize,
        orig: &Planes,
    ) {
        if pri_str == 0 && sec_str == 0 {
            return;
        }
        let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
        let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
        let x0 = (c * MI_SIZE) >> subx;
        let y0 = (r * MI_SIZE) >> suby;
        let w = 8 >> subx;
        let h = 8 >> suby;
        let stride = self.plane_stride(plane);
        let coeff_shift = (self.bit_depth() - 8) as i32;
        let pri_adj = if pri_str == 0 {
            0
        } else {
            (damping - floor_log2(pri_str as u32) as i32).max(0)
        };
        let sec_adj = if sec_str == 0 {
            0
        } else {
            (damping - floor_log2(sec_str as u32) as i32).max(0)
        };
        let tap_set = ((pri_str >> coeff_shift) & 1) as usize;
        let pri_taps = CDEF_PRI_TAPS[tap_set];
        let sec_taps = CDEF_SEC_TAPS[tap_set];
        // Interior blocks: every tap sample is available, so the per-tap
        // bounds checks can be skipped.
        let plane_w = (self.mi_cols * MI_SIZE) >> subx;
        let plane_h = (self.mi_rows * MI_SIZE) >> suby;
        if x0 >= 2 && y0 >= 2 && x0 + w + 1 < plane_w && y0 + h + 1 < plane_h {
            let mut taps = [(0i32, 0i32, 0i32, 0i32); 12];
            let mut ti = 0;
            for k in 0..2usize {
                for sign in [-1i32, 1i32] {
                    let dd = CDEF_DIRECTIONS[dir][k];
                    taps[ti] = (
                        sign * dd[0] * stride as i32 + sign * dd[1],
                        pri_taps[k],
                        pri_str,
                        pri_adj,
                    );
                    ti += 1;
                    for dir_off in [-2i32, 2i32] {
                        let d = ((dir as i32 + dir_off) & 7) as usize;
                        let dd = CDEF_DIRECTIONS[d][k];
                        taps[ti] = (
                            sign * dd[0] * stride as i32 + sign * dd[1],
                            sec_taps[k],
                            sec_str,
                            sec_adj,
                        );
                        ti += 1;
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            let use_avx2_cdef = is_x86_feature_detected!("avx2");
            #[cfg(not(target_arch = "x86_64"))]
            let use_avx2_cdef = false;
            if use_avx2_cdef {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    Self::cdef_filter_avx2(
                        &orig[plane],
                        &mut self.planes[plane],
                        x0,
                        y0,
                        w,
                        h,
                        stride,
                        &taps,
                    );
                }
                return;
            }
            // Row by row, so that each tap is a plain loop over samples. A
            // tap of strength 0 adds nothing, and cannot matter to the final
            // clip either: the sum never leaves the range of the other taps.
            for i in 0..h {
                let base = (y0 + i) * stride + x0;
                let mut x = [0i32; 8];
                for (x, &v) in x[..w].iter_mut().zip(&orig[plane][base..]) {
                    *x = v as i32;
                }
                let (mut sum, mut min, mut max) = ([0i32; 8], x, x);
                for &(off, tap, threshold, adj) in taps.iter().filter(|tap| tap.2 != 0) {
                    let from = (base as i32 + off) as usize;
                    let source = &orig[plane][from..from + w];
                    for j in 0..w {
                        let p = source[j] as i32;
                        let diff = p - x[j];
                        let size = diff.abs();
                        let limited = size.min((threshold - (size >> adj)).max(0));
                        sum[j] += tap * if diff < 0 { -limited } else { limited };
                        min[j] = min[j].min(p);
                        max[j] = max[j].max(p);
                    }
                }
                let out = &mut self.planes[plane][base..base + w];
                for j in 0..w {
                    let v = x[j] + ((8 + sum[j] - (sum[j] < 0) as i32) >> 4);
                    out[j] = v.clamp(min[j], max[j]) as u16;
                }
            }
            return;
        }
        for i in 0..h {
            for j in 0..w {
                let x = orig[plane][(y0 + i) * stride + x0 + j] as i32;
                let mut sum = 0i32;
                let mut max = x;
                let mut min = x;
                for k in 0..2usize {
                    for sign in [-1i32, 1i32] {
                        let (p, available) = cdef_get_at(
                            orig, plane, x0, y0, i, j, dir, k, sign, subx, suby,
                            self.mi_cols, self.mi_rows, stride,
                        );
                        if available {
                            sum += pri_taps[k] * cdef_constrain_adj(p - x, pri_str, pri_adj);
                            max = max.max(p);
                            min = min.min(p);
                        }
                        for dir_off in [-2i32, 2i32] {
                            let d = ((dir as i32 + dir_off) & 7) as usize;
                            let (s, available) = cdef_get_at(
                                orig, plane, x0, y0, i, j, d, k, sign, subx, suby,
                                self.mi_cols, self.mi_rows, stride,
                            );
                            if available {
                                sum += sec_taps[k] * cdef_constrain_adj(s - x, sec_str, sec_adj);
                                max = max.max(s);
                                min = min.min(s);
                            }
                        }
                    }
                }
                let v = x + ((8 + sum - (sum < 0) as i32) >> 4);
                self.planes[plane][(y0 + i) * stride + x0 + j] = clip3(min, max, v) as u16;
            }
        }
    }

    /// Snapshot this frame's post-filter coded planes and per-block fields
    /// for storage as a reference frame. Call after `apply_filters` and
    /// before superres upscaling / film grain.
    pub fn take_ref_data(&mut self) -> RefFrameData {
        let mut saved_order_hints = [0u32; TOTAL_REFS_PER_FRAME];
        for slot in LAST_FRAME..=ALTREF_FRAME {
            let buf = self.hdr.ref_frame_idx[(slot - LAST_FRAME) as usize] as usize;
            saved_order_hints[slot as usize] = self
                .refs
                .get(buf)
                .and_then(|o| o.as_ref())
                .map(|r| r.order_hint)
                .unwrap_or(0);
        }
        // Motion field motion vector storage process (section 7.19).
        let n_cells = self.mi_cols * self.mi_rows;
        let mut mf_refs = vec![NONE_REF_FRAME; n_cells];
        let mut mf_mvs = vec![[0i32; 2]; n_cells];
        for idx in 0..n_cells {
            for list in 0..2 {
                let r = self.ref_frames_mv[idx][list];
                if r > INTRA_FRAME && r != NONE_REF_FRAME {
                    let buf = self.hdr.ref_frame_idx[(r - LAST_FRAME) as usize] as usize;
                    let ref_hint = self
                        .refs
                        .get(buf)
                        .and_then(|o| o.as_ref())
                        .map(|x| x.order_hint)
                        .unwrap_or(0);
                    let dist = crate::frame::get_relative_dist(
                        ref_hint,
                        self.hdr.order_hint,
                        self.seq.order_hint_bits as u32,
                    );
                    if dist < 0 {
                        let mv = self.mv[idx][list];
                        if mv[0].abs() <= 4095 && mv[1].abs() <= 4095 {
                            mf_refs[idx] = r;
                            mf_mvs[idx] = mv;
                        }
                    }
                }
            }
        }
        let frame_type_code = match self.hdr.frame_type {
            crate::frame::FrameType::Key => KEY_FRAME,
            crate::frame::FrameType::Inter => INTER_FRAME,
            crate::frame::FrameType::IntraOnly => INTRA_ONLY_FRAME,
            crate::frame::FrameType::Switch => SWITCH_FRAME,
        };
        RefFrameData {
            planes: self.planes.clone(),
            mi_cols: self.mi_cols,
            mi_rows: self.mi_rows,
            frame_width: self.hdr.frame_width,
            frame_height: self.hdr.frame_height,
            upscaled_width: self.hdr.upscaled_width,
            order_hint: self.hdr.order_hint,
            frame_id: self.hdr.current_frame_id,
            // Without a new map, the previous one is carried on unchanged.
            segment_ids: if self.hdr.segmentation_enabled && !self.hdr.seg_update_map {
                self.prev_segment_ids.clone()
            } else {
                self.segment_ids.clone()
            },
            mv: self.mv.clone(),
            ref_frames_mv: self.ref_frames_mv.clone(),
            mf_refs,
            mf_mvs,
            y_modes: self.y_modes.clone(),
            comp_groups: self.comp_groups.clone(),
            compound_idxs: self.compound_idxs.clone(),
            cdfs: if self.hdr.disable_frame_end_update_cdf {
                (*self.frame_cdf).clone()
            } else {
                self.cdf.clone()
            },
            gm_params: self.hdr.gm_params,
            seg_feature_enabled: self.hdr.seg_feature_enabled,
            seg_feature_data: self.hdr.seg_feature_data,
            plane_strides: [
                self.plane_stride(0),
                self.plane_stride(1),
                self.plane_stride(2),
            ],
            saved_order_hints,
            frame_type_code,
            film_grain: self.hdr.film_grain.clone(),
            render_width: self.hdr.render_width,
            render_height: self.hdr.render_height,
            color: self.seq.color,
            loop_filter_ref_deltas: self.hdr.loop_filter_ref_deltas,
            loop_filter_mode_deltas: self.hdr.loop_filter_mode_deltas,
        }
    }

    pub fn into_decoded(self: Box<Self>) -> Decoded {
        let width = self
            .upscaled_stride
            .unwrap_or_else(|| self.plane_stride(0));
        Decoded {
            planes: self.planes,
            width,
            height: self.mi_rows * MI_SIZE,
        }
    }

    /// `exit_symbol()`: consume and verify the tile-group trailing bits.
    pub fn finish(&mut self) -> Result<()> {
        self.sd.exit_symbol()
    }

    /// Point this decoder at another tile of the same frame (section
    /// 5.11.1): CDFs restart from the saved frame CDFs, the symbol decoder
    /// is reinitialised on the tile bytes, and above/left contexts are
    /// cleared by `decode_tile`.
    /// Snapshot the current tile CDF state (for `save_cdfs` of the
    /// context-update tile, section 5.11 / 7.20).
    pub fn snapshot_cdf(&self) -> Box<CdfContext> {
        Box::new(self.cdf.clone())
    }

    /// Restore a previously snapshotted CDF state.
    pub fn restore_cdf(&mut self, cdf: &CdfContext) {
        self.cdf.clone_from(cdf);
    }

    pub fn set_tile_range(
        &mut self,
        data: &'a [u8],
        mi_col_start: usize,
        mi_col_end: usize,
        mi_row_start: usize,
        mi_row_end: usize,
    ) -> Result<()> {
        self.mi_col_start = mi_col_start;
        self.mi_col_end = mi_col_end;
        self.mi_row_start = mi_row_start;
        self.mi_row_end = mi_row_end;
        self.cdf.clone_from(&self.frame_cdf);
        self.sd = SymbolDecoder::new(data)?;
        self.sd.disable_cdf_update = self.hdr.disable_cdf_update;
        Ok(())
    }
}

/// Block inter prediction (section 7.11.3.4) for a reference of the frame's
/// own size: the sample position then steps by one, so a block uses a single
/// filter in each direction and rows and columns can be whole loops.
///
/// `source` is the plane with its stride, last column and last row; `at` the
/// integer part of the position. The result matches the scaled path exactly.
#[allow(clippy::too_many_arguments)]
fn filter_unscaled(
    source: (&[u16], usize, i64, i64),
    at: (i64, i64),
    size: (usize, usize),
    taps_h: &[i32; 8],
    taps_v: &[i32; 8],
    round: (u32, u32),
    scratch: &mut Vec<i32>,
    out: &mut [i32],
) {
    let (samples, stride, last_x, last_y) = source;
    let (w, h) = size;
    // Rows that only zero taps would read are not filtered at all.
    let used = |tap: &i32| *tap != 0;
    let first = taps_v.iter().position(used).unwrap_or(0);
    let last = taps_v.iter().rposition(used).unwrap_or(0);
    let rows = h + last - first;
    scratch.clear();
    scratch.resize(rows * w, (1 << round.0) >> 1);
    let col = at.0 - 3;
    let mut edge = [0u16; 128 + 7];
    for (r, line) in scratch.chunks_exact_mut(w).enumerate() {
        let row = (at.1 - 3 + (first + r) as i64).clamp(0, last_y) as usize * stride;
        let line_in = if col >= 0 && col + w as i64 + 6 <= last_x {
            &samples[row + col as usize..][..w + 7]
        } else {
            for (c, sample) in edge[..w + 7].iter_mut().enumerate() {
                *sample = samples[row + (col + c as i64).clamp(0, last_x) as usize];
            }
            &edge[..w + 7]
        };
        for (t, &tap) in taps_h.iter().enumerate().filter(|(_, tap)| used(tap)) {
            for (sum, &sample) in line.iter_mut().zip(&line_in[t..]) {
                *sum += tap * sample as i32;
            }
        }
        for sum in line {
            *sum >>= round.0;
        }
    }
    for (r, line) in out.chunks_exact_mut(w).take(h).enumerate() {
        line.fill((1 << round.1) >> 1);
        for (t, &tap) in taps_v[first..=last].iter().enumerate() {
            for (sum, &v) in line.iter_mut().zip(&scratch[(r + t) * w..]) {
                *sum += tap * v;
            }
        }
        for sum in line {
            *sum >>= round.1;
        }
    }
}

/// `get_random_number()` from section 7.18.3.2.
fn grain_random_number(rr: &mut u32, bits: u32) -> i32 {
    let bit = (((*rr >> 0) ^ (*rr >> 1) ^ (*rr >> 3) ^ (*rr >> 12)) & 1) as i32;
    *rr = (*rr >> 1) | ((bit as u32) << 15);
    ((*rr >> (16 - bits)) & ((1 << bits) - 1)) as i32
}

/// `filter4_clamp()` from section 7.14.6.3.
fn filter4_clamp(value: i32, bd_shift: i32) -> i32 {
    let bd = bd_shift + 8;
    clip3(-(1 << (bd - 1)), (1 << (bd - 1)) - 1, value)
}

/// `constrain()` from section 7.15.3 with precomputed damping adjustment.
#[inline]
fn cdef_constrain_adj(diff: i32, threshold: i32, damping_adj: i32) -> i32 {
    if threshold == 0 {
        return 0;
    }
    let sign = if diff < 0 { -1 } else { 1 };
    sign * clip3(0, diff.abs(), threshold - (diff.abs() >> damping_adj))
}

/// `cdef_get_at()` from section 7.15.3.
#[allow(clippy::too_many_arguments)]
fn cdef_get_at(
    orig: &Planes,
    plane: usize,
    x0: usize,
    y0: usize,
    i: usize,
    j: usize,
    dir: usize,
    k: usize,
    sign: i32,
    subx: usize,
    suby: usize,
    mi_cols: usize,
    mi_rows: usize,
    stride: usize,
) -> (i32, bool) {
    let dir_table = CDEF_DIRECTIONS[dir][k];
    let dy = dir_table[0];
    let dx = dir_table[1];
    let y = y0 as i32 + i as i32 + sign * dy;
    let x = x0 as i32 + j as i32 + sign * dx;
    if y < 0 || x < 0 {
        return (0, false);
    }
    let candidate_r = ((y as usize) << suby) >> MI_SIZE_LOG2;
    let candidate_c = ((x as usize) << subx) >> MI_SIZE_LOG2;
    if candidate_c < mi_cols && candidate_r < mi_rows {
        (orig[plane][y as usize * stride + x as usize] as i32, true)
    } else {
        (0, false)
    }
}

/// `Cdef_Pri_Taps` (section 7.15.3).
const CDEF_PRI_TAPS: [[i32; 2]; 2] = [[4, 2], [3, 3]];
/// `Cdef_Sec_Taps` (section 7.15.3).
const CDEF_SEC_TAPS: [[i32; 2]; 2] = [[2, 1], [2, 1]];
/// `Cdef_Directions` (section 7.15.3): `[dir][k][dy, dx]`.
const CDEF_DIRECTIONS: [[[i32; 2]; 2]; 8] = [
    [[-1, 1], [-2, 2]],
    [[0, 1], [-1, 2]],
    [[0, 1], [0, 2]],
    [[0, 1], [1, 2]],
    [[1, 1], [2, 2]],
    [[1, 0], [2, 1]],
    [[1, 0], [2, 0]],
    [[1, 0], [2, -1]],
];
/// `Cdef_Uv_Dir` (section 7.15.1): `[subx][suby][yDir]`.
const CDEF_UV_DIR: [[[usize; 8]; 2]; 2] = [
    [[0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 2, 2, 3, 4, 6, 0]],
    [[7, 0, 2, 4, 5, 6, 6, 6], [0, 1, 2, 3, 4, 5, 6, 7]],
];
/// `Div_Table` (section 7.15.2).
const DIV_TABLE: [i32; 9] = [0, 840, 420, 280, 210, 168, 140, 120, 105];

fn is_tx_type_in_set(tx_set: usize, tx_type: usize, is_inter: bool) -> bool {
    if is_inter {
        // Tx_Type_In_Set_Inter: all sixteen types, all but the
        // one-dimensional ADSTs, or DCT_DCT and IDTX alone.
        match tx_set {
            TX_SET_INTER_1 => true,
            TX_SET_INTER_2 => tx_type < V_ADST,
            TX_SET_INTER_3 => tx_type == DCT_DCT || tx_type == IDTX,
            _ => tx_type == DCT_DCT,
        }
    } else {
        TX_TYPE_IN_SET_INTRA[tx_set][tx_type] != 0
    }
}

fn default_scan(tx_sz: usize) -> &'static [u16] {
    match tx_sz {
        TX_4X4 => &DEFAULT_SCAN_4X4,
        TX_8X8 => &DEFAULT_SCAN_8X8,
        TX_16X16 => &DEFAULT_SCAN_16X16,
        TX_32X32 => &DEFAULT_SCAN_32X32,
        TX_64X64 => &DEFAULT_SCAN_32X32,
        TX_4X8 => &DEFAULT_SCAN_4X8,
        TX_8X4 => &DEFAULT_SCAN_8X4,
        TX_8X16 => &DEFAULT_SCAN_8X16,
        TX_16X8 => &DEFAULT_SCAN_16X8,
        TX_16X32 => &DEFAULT_SCAN_16X32,
        TX_32X16 => &DEFAULT_SCAN_32X16,
        TX_32X64 => &DEFAULT_SCAN_32X32,
        TX_64X32 => &DEFAULT_SCAN_32X32,
        TX_4X16 => &DEFAULT_SCAN_4X16,
        TX_16X4 => &DEFAULT_SCAN_16X4,
        TX_8X32 => &DEFAULT_SCAN_8X32,
        TX_32X8 => &DEFAULT_SCAN_32X8,
        _ => &DEFAULT_SCAN_4X4,
    }
}

fn mrow_scan(tx_sz: usize) -> &'static [u16] {
    match tx_sz {
        TX_4X4 => &MROW_SCAN_4X4,
        TX_8X8 => &MROW_SCAN_8X8,
        TX_16X16 => &MROW_SCAN_16X16,
        TX_4X8 => &MROW_SCAN_4X8,
        TX_8X4 => &MROW_SCAN_8X4,
        TX_8X16 => &MROW_SCAN_8X16,
        TX_16X8 => &MROW_SCAN_16X8,
        TX_16X32 => &MROW_SCAN_16X16,
        TX_32X16 => &MROW_SCAN_16X16,
        TX_4X16 => &MROW_SCAN_4X16,
        TX_16X4 => &MROW_SCAN_16X4,
        _ => &MROW_SCAN_4X4,
    }
}

fn mcol_scan(tx_sz: usize) -> &'static [u16] {
    match tx_sz {
        TX_4X4 => &MCOL_SCAN_4X4,
        TX_8X8 => &MCOL_SCAN_8X8,
        TX_16X16 => &MCOL_SCAN_16X16,
        TX_4X8 => &MCOL_SCAN_4X8,
        TX_8X4 => &MCOL_SCAN_8X4,
        TX_8X16 => &MCOL_SCAN_8X16,
        TX_16X8 => &MCOL_SCAN_16X8,
        TX_16X32 => &MCOL_SCAN_16X16,
        TX_32X16 => &MCOL_SCAN_16X16,
        TX_4X16 => &MCOL_SCAN_4X16,
        TX_16X4 => &MCOL_SCAN_16X4,
        _ => &MCOL_SCAN_4X4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_copy_reads_decoded_samples_of_its_tile_only() {
        // A 16x16 block at (256, 640) of a tile from (128, 64) to (512, 1024),
        // in superblocks of 64 samples.
        let block = |size, row, col| BlockCopy {
            row,
            col,
            size,
            chroma_x: true,
            chroma_y: true,
            rows: 32..128,
            cols: 16..256,
            sb128: false,
        };
        let allows = |dy: i32, dx: i32| block(BLOCK_16X16, 64, 160).allows([dy * 8, dx * 8]);
        // The last column that is 256 samples behind, and the next.
        assert!(allows(0, -272) && !allows(0, -271));
        // Each superblock row further up allows 320 samples more.
        assert!(allows(-16, 48) && !allows(-16, 49));
        assert!(allows(-80, 368) && !allows(-80, 369));
        // The edges of the tile.
        assert!(allows(-128, 0) && !allows(-129, 0));
        assert!(allows(0, -576) && !allows(0, -577));
        assert!(!allows(240, -576) && !allows(241, -576));
        // Not itself, not below, no fractions.
        assert!(!allows(0, 0) && !allows(64, -576));
        assert!(!block(BLOCK_16X16, 64, 160).allows([4, -8 * 400]));
        // Chroma of a 4x4 block starts four samples earlier.
        let small = |row, col, dy, dx| block(BLOCK_4X4, row, col).allows([dy * 8, dx * 8]);
        assert!(small(65, 161, -128, 0) && !small(65, 161, -132, 0));
        assert!(small(65, 161, 0, -576) && !small(65, 161, 0, -580));
    }

    #[test]
    fn unscaled_filter_matches_its_definition() {
        // A plane wider than its frame, with samples outside it that must
        // never be read.
        let (stride, width, height) = (48usize, 37i64, 21i64);
        let mut plane = vec![u16::MAX; stride * height as usize];
        for y in 0..height as usize {
            for x in 0..width as usize {
                plane[y * stride + x] = ((x * 97 + y * 389) % 1024) as u16;
            }
        }
        let sample = |x: i64, y: i64| {
            let (x, y) = (x.clamp(0, width - 1), y.clamp(0, height - 1));
            plane[y as usize * stride + x as usize] as i32
        };
        // Inside, across each edge, and fully outside the frame.
        for (x0, y0) in [(8, 6), (-5, -3), (30, 14), (-60, 5), (70, 40), (10, 0)] {
            for (h_filter, v_filter) in [(0, 0), (0, 7), (3, 0), (8, 11)] {
                for (set, (w, h)) in [(0, (16, 8)), (2, (8, 16)), (4, (4, 4)), (5, (2, 4))] {
                    let taps_h = &SUBPEL_FILTERS[set][h_filter];
                    let taps_v = &SUBPEL_FILTERS[set][v_filter];
                    let mut out = vec![0; w * h];
                    filter_unscaled(
                        (&plane, stride, width - 1, height - 1),
                        (x0, y0),
                        (w, h),
                        taps_h,
                        taps_v,
                        (3, 11),
                        &mut vec![7; 3],
                        &mut out,
                    );
                    for (i, &got) in out.iter().enumerate() {
                        let (x, y) = (x0 + (i % w) as i64, y0 + (i / w) as i64);
                        let row = |t: i64| {
                            let sum = (0..8).map(|k| taps_h[k as usize] * sample(x + k - 3, y + t - 3));
                            round2(sum.sum(), 3)
                        };
                        let sum: i32 = (0..8).map(|t| taps_v[t as usize] * row(t)).sum();
                        assert_eq!(got, round2(sum, 11), "at {x},{y} filters {h_filter},{v_filter}");
                    }
                }
            }
        }
    }
}
