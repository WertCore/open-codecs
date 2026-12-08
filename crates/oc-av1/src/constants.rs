//! Constants and small derived tables from the AV1 specification
//! (AV1 Bitstream & Decoding Process Specification v1.0.0 with erratum 1).

/// `MI_SIZE`: the size of a 4x4 block in samples.
pub const MI_SIZE: usize = 4;
/// `MI_SIZE_LOG2`.
pub const MI_SIZE_LOG2: usize = 2;
/// `INTRA_EDGE_TAPS`.
pub const INTRA_EDGE_TAPS: usize = 5;

/// Coefficient CDF context counts.
pub const SIG_COEF_CONTEXTS: usize = 42;
pub const SIG_COEF_CONTEXTS_2D: usize = 26;
pub const SIG_COEF_CONTEXTS_EOB: usize = 4;
pub const TXB_SKIP_CONTEXTS: usize = 13;
pub const LEVEL_CONTEXTS: usize = 21;
pub const EOB_COEF_CONTEXTS: usize = 9;
pub const DC_SIGN_CONTEXTS: usize = 3;
pub const NUM_BASE_LEVELS: usize = 2;
pub const COEFF_BASE_RANGE: usize = 12;
pub const BR_CDF_SIZE: usize = 4;
pub const SIG_REF_DIFF_OFFSET_NUM: usize = 5;
pub const COEFF_CDF_Q_CTXS: usize = 4;

/// `TX_SET_*`.
pub const TX_SET_DCTONLY: usize = 0;
pub const TX_SET_INTRA_1: usize = 1;
pub const TX_SET_INTRA_2: usize = 2;
pub const TX_SET_INTER_1: usize = 3;
pub const TX_SET_INTER_2: usize = 4;
pub const TX_SET_INTER_3: usize = 5;

/// `TX_CLASS_*`.
pub const TX_CLASS_2D: usize = 0;
pub const TX_CLASS_HORIZ: usize = 1;
pub const TX_CLASS_VERT: usize = 2;

/// `Filter_Intra_Mode_To_Intra_Dir`.
pub const FILTER_INTRA_MODE_TO_INTRA_DIR: [usize; 5] = [
    DC_PRED,
    V_PRED,
    H_PRED,
    D157_PRED,
    DC_PRED,
];

/// Delta quantizer / loop filter constants.
pub const DELTA_Q_SMALL: i32 = 3;
pub const DELTA_LF_SMALL: i32 = 3;
pub const MAX_LOOP_FILTER: i32 = 63;

/// Number of reference frame slots.
pub const NUM_REF_FRAMES: usize = 8;
/// Reference frames used by one inter frame (LAST..ALTREF).
pub const REFS_PER_FRAME: usize = 7;
/// Reference frames including INTRA_FRAME.
pub const TOTAL_REFS_PER_FRAME: usize = 8;
/// Segmentation map entries.
pub const MAX_SEGMENTS: usize = 8;
/// Segmentation features.
pub const SEG_LVL_MAX: usize = 8;

/// Frame types.
pub const KEY_FRAME: u8 = 0;
pub const INTER_FRAME: u8 = 1;
pub const INTRA_ONLY_FRAME: u8 = 2;
pub const SWITCH_FRAME: u8 = 3;

/// Reference frame slots, in bitstream order.
pub const INTRA_FRAME: u8 = 0;
pub const LAST_FRAME: u8 = 1;
pub const LAST2_FRAME: u8 = 2;
pub const LAST3_FRAME: u8 = 3;
pub const GOLDEN_FRAME: u8 = 4;
pub const BWDREF_FRAME: u8 = 5;
pub const ALTREF2_FRAME: u8 = 6;
pub const ALTREF_FRAME: u8 = 7;

pub const PRIMARY_REF_NONE: u8 = 7;
/// `NONE` reference frame value (single-reference blocks).
pub const NONE_REF_FRAME: u8 = 8;

/// Extended mode values (INTRA_MODES_EXTENDED) for inter blocks.
pub const NEARESTMV: usize = 14;
pub const NEARMV: usize = 15;
pub const GLOBALMV: usize = 16;
pub const NEWMV: usize = 17;
pub const NEAREST_NEARESTMV: usize = 18;
pub const NEAR_NEARMV: usize = 19;
pub const NEAREST_NEWMV: usize = 20;
pub const NEW_NEARESTMV: usize = 21;
pub const NEAR_NEWMV: usize = 22;
pub const NEW_NEARMV: usize = 23;
pub const GLOBAL_GLOBALMV: usize = 24;
pub const NEW_NEWMV: usize = 25;
/// Compound types.
pub const COMPOUND_WEDGE: u8 = 0;
pub const COMPOUND_DIFFWTD: u8 = 1;
pub const COMPOUND_AVERAGE: u8 = 2;
pub const COMPOUND_INTRA: u8 = 3;
pub const COMPOUND_DISTANCE: u8 = 4;

pub const II_DC_PRED: u8 = 0;
pub const II_V_PRED: u8 = 1;
pub const II_H_PRED: u8 = 2;
pub const II_SMOOTH_PRED: u8 = 3;
pub const REF_CAT_LEVEL: i32 = 640;
pub const MV_BORDER: i32 = 128;
pub const CLASS0_SIZE: i32 = 2;
pub const MAX_REF_MV_STACK_SIZE: usize = 8;
pub const REF_SCALE_SHIFT: u32 = 14;
pub const SUBPEL_BITS: u32 = 4;
pub const SCALE_SUBPEL_BITS: u32 = 10;
pub const SUBPEL_MASK: i32 = 15;
pub const MAX_FRAME_DISTANCE: i32 = 31;
pub const MAX_OFFSET_WIDTH: i32 = 8;
pub const MAX_OFFSET_HEIGHT: i32 = 0;
pub const MFMV_STACK_SIZE: i32 = 3;
pub const WARPEDDIFF_PREC_BITS: u32 = 10;
pub const WARPEDPIXEL_PREC_SHIFTS: i32 = 64;
pub const DIV_LUT_BITS: u32 = 8;
pub const DIV_LUT_PREC_BITS: u32 = 14;
pub const WARPEDMODEL_TRANS_CLAMP: i64 = 1 << 23;
pub const WARPEDMODEL_NONDIAGAFFINE_CLAMP: i32 = 1 << 13;
pub const WARP_PARAM_REDUCE_BITS: u32 = 6;
pub const LEAST_SQUARES_SAMPLES_MAX: usize = 8;
pub const LS_MV_MAX: i32 = 256;
pub const SELECT_SCREEN_CONTENT_TOOLS: u8 = 2;
pub const SELECT_INTEGER_MV: u8 = 2;

/// Colour primaries / transfer / matrix values used by `color_config`.
pub const CP_UNSPECIFIED: u8 = 2;
pub const CP_BT_709: u8 = 1;
pub const TC_UNSPECIFIED: u8 = 2;
pub const TC_SRGB: u8 = 13;
pub const MC_UNSPECIFIED: u8 = 2;
pub const MC_IDENTITY: u8 = 0;

pub const CSP_UNKNOWN: u8 = 0;

/// Super-resolution constants.
pub const SUPERRES_NUM: u32 = 8;
pub const SUPERRES_DENOM_MIN: u32 = 9;
pub const SUPERRES_DENOM_BITS: u32 = 3;

/// Tile limits.
pub const MAX_TILE_WIDTH: usize = 4096;
pub const MAX_TILE_AREA: usize = 4096 * 2304;
pub const MAX_TILE_COLS: usize = 64;
pub const MAX_TILE_ROWS: usize = 64;

/// Loop restoration unit size (luma) before shifting.
pub const RESTORATION_TILESIZE_MAX: usize = 256;

/// Global motion precision.
pub const WARPEDMODEL_PREC_BITS: u32 = 16;
pub const GM_ABS_ALPHA_BITS: u32 = 12;
pub const GM_ALPHA_PREC_BITS: u32 = 15;
pub const GM_ABS_TRANS_ONLY_BITS: u32 = 9;
pub const GM_TRANS_ONLY_PREC_BITS: u32 = 3;
pub const GM_ABS_TRANS_BITS: u32 = 12;
pub const GM_TRANS_PREC_BITS: u32 = 6;

/// Restoration types (FrameRestorationType values).
pub const RESTORE_NONE: u8 = 0;
pub const RESTORE_WIENER: u8 = 1;
pub const RESTORE_SGRPROJ: u8 = 2;
pub const RESTORE_SWITCHABLE: u8 = 3;

/// `Remap_Lr_Type` from the spec: lr_type -> FrameRestorationType.
pub const REMAP_LR_TYPE: [u8; 4] = [RESTORE_NONE, RESTORE_SWITCHABLE, RESTORE_WIENER, RESTORE_SGRPROJ];

/// Loop restoration constants (sections 5.11.39, 7.17).
pub const WIENER_COEFFS: usize = 3;
pub const WIENER_TAPS_MIN: [i32; 3] = [-5, -23, -17];
pub const WIENER_TAPS_MAX: [i32; 3] = [10, 8, 46];
pub const WIENER_TAPS_K: [u32; 3] = [1, 2, 3];
pub const WIENER_TAPS_MID: [i32; 3] = [3, -7, 15];
pub const SGRPROJ_PARAMS_BITS: u32 = 4;
pub const SGRPROJ_PRJ_SUBEXP_K: u32 = 4;
pub const SGRPROJ_PRJ_BITS: u32 = 7;
pub const SGRPROJ_RST_BITS: u32 = 4;
pub const SGRPROJ_MTABLE_BITS: u32 = 20;
pub const SGRPROJ_RECIP_BITS: u32 = 12;
pub const SGRPROJ_SGR_BITS: u32 = 8;
pub const FILTER_BITS: u32 = 7;
pub const SGRPROJ_XQD_MIN: [i32; 2] = [-96, -32];
pub const SGRPROJ_XQD_MAX: [i32; 2] = [31, 95];
pub const SGRPROJ_XQD_MID: [i32; 2] = [-32, 31];

/// `Sgr_Params` from section 7.17.3.
pub const SGR_PARAMS: [[i32; 4]; 16] = [
    [2, 12, 1, 4],
    [2, 15, 1, 6],
    [2, 18, 1, 8],
    [2, 21, 1, 9],
    [2, 24, 1, 10],
    [2, 29, 1, 11],
    [2, 36, 1, 12],
    [2, 45, 1, 13],
    [2, 56, 1, 14],
    [2, 68, 1, 15],
    [0, 0, 1, 5],
    [0, 0, 1, 8],
    [0, 0, 1, 11],
    [0, 0, 1, 14],
    [2, 30, 0, 0],
    [2, 75, 0, 0],
];

/// `Segmentation_Feature_Bits`.
pub const SEG_FEATURE_BITS: [u32; SEG_LVL_MAX] = [8, 6, 6, 6, 6, 3, 0, 0];
/// `Segmentation_Feature_Max`.
pub const SEG_FEATURE_MAX: [i32; SEG_LVL_MAX] = [255, 63, 63, 63, 63, 7, 0, 0];
/// `Segmentation_Feature_Signed`.
pub const SEG_FEATURE_SIGNED: [bool; SEG_LVL_MAX] = [true, true, true, true, true, false, false, false];

/// Segmentation feature indices.
pub const SEG_LVL_ALT_Q: usize = 0;
pub const SEG_LVL_ALT_LF_Y_V: usize = 1;
pub const SEG_LVL_REF_FRAME: usize = 5;
pub const SEG_LVL_SKIP: usize = 6;
pub const SEG_LVL_GLOBALMV: usize = 7;

/// Transform modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxMode {
    Only4x4,
    Largest,
    Select,
}

/// Intra prediction modes (`INTRA_MODES`).
pub const DC_PRED: usize = 0;
pub const V_PRED: usize = 1;
pub const H_PRED: usize = 2;
pub const D45_PRED: usize = 3;
pub const D135_PRED: usize = 4;
pub const D113_PRED: usize = 5;
pub const D157_PRED: usize = 6;
pub const D203_PRED: usize = 7;
pub const D67_PRED: usize = 8;
pub const SMOOTH_PRED: usize = 9;
pub const SMOOTH_V_PRED: usize = 10;
pub const SMOOTH_H_PRED: usize = 11;
pub const PAETH_PRED: usize = 12;
pub const UV_CFL_PRED: usize = 13;
pub const INTRA_MODES: usize = 13;

/// `is_directional_mode(mode)`.
pub fn is_directional_mode(mode: usize) -> bool {
    (V_PRED..=D67_PRED).contains(&mode)
}

/// Transform types (`TX_TYPES`).
pub const DCT_DCT: usize = 0;
pub const ADST_DCT: usize = 1;
pub const DCT_ADST: usize = 2;
pub const ADST_ADST: usize = 3;
pub const FLIPADST_DCT: usize = 4;
pub const DCT_FLIPADST: usize = 5;
pub const FLIPADST_FLIPADST: usize = 6;
pub const ADST_FLIPADST: usize = 7;
pub const FLIPADST_ADST: usize = 8;
pub const IDTX: usize = 9;
pub const V_DCT: usize = 10;
pub const H_DCT: usize = 11;
pub const V_ADST: usize = 12;
pub const H_ADST: usize = 13;
pub const V_FLIPADST: usize = 14;
pub const H_FLIPADST: usize = 15;

/// Partition types (`PARTITION_*`).
pub const PARTITION_NONE: usize = 0;
pub const PARTITION_HORZ: usize = 1;
pub const PARTITION_VERT: usize = 2;
pub const PARTITION_SPLIT: usize = 3;
pub const PARTITION_HORZ_A: usize = 4;
pub const PARTITION_HORZ_B: usize = 5;
pub const PARTITION_VERT_A: usize = 6;
pub const PARTITION_VERT_B: usize = 7;
pub const PARTITION_HORZ_4: usize = 8;
pub const PARTITION_VERT_4: usize = 9;

/// `MAX_ANGLE_DELTA` and `ANGLE_STEP`.
pub const MAX_ANGLE_DELTA: i32 = 3;
pub const ANGLE_STEP: i32 = 3;

/// `INTRA_FILTER_SCALE_BITS`.
pub const INTRA_FILTER_SCALE_BITS: u32 = 4;

/// Block size indices (`BLOCK_*`).
pub const BLOCK_4X4: usize = 0;
pub const BLOCK_4X8: usize = 1;
pub const BLOCK_8X4: usize = 2;
pub const BLOCK_8X8: usize = 3;
pub const BLOCK_8X16: usize = 4;
pub const BLOCK_16X8: usize = 5;
pub const BLOCK_16X16: usize = 6;
pub const BLOCK_16X32: usize = 7;
pub const BLOCK_32X16: usize = 8;
pub const BLOCK_32X32: usize = 9;
pub const BLOCK_32X64: usize = 10;
pub const BLOCK_64X32: usize = 11;
pub const BLOCK_64X64: usize = 12;
pub const BLOCK_64X128: usize = 13;
pub const BLOCK_128X64: usize = 14;
pub const BLOCK_128X128: usize = 15;
pub const BLOCK_4X16: usize = 16;
pub const BLOCK_16X4: usize = 17;
pub const BLOCK_8X32: usize = 18;
pub const BLOCK_32X8: usize = 19;
pub const BLOCK_16X64: usize = 20;
pub const BLOCK_64X16: usize = 21;

/// Transform size indices (`TX_*`).
pub const TX_4X4: usize = 0;
pub const TX_8X8: usize = 1;
pub const TX_16X16: usize = 2;
pub const TX_32X32: usize = 3;
pub const TX_64X64: usize = 4;
pub const TX_4X8: usize = 5;
pub const TX_8X4: usize = 6;
pub const TX_8X16: usize = 7;
pub const TX_16X8: usize = 8;
pub const TX_16X32: usize = 9;
pub const TX_32X16: usize = 10;
pub const TX_32X64: usize = 11;
pub const TX_64X32: usize = 12;
pub const TX_4X16: usize = 13;
pub const TX_16X4: usize = 14;
pub const TX_8X32: usize = 15;
pub const TX_32X8: usize = 16;
pub const TX_16X64: usize = 17;
pub const TX_64X16: usize = 18;
pub const TX_SIZES: usize = 5;
pub const TX_SIZES_ALL: usize = 19;

/// FloorLog2 as defined by the specification (0 for 0).
pub fn floor_log2(x: u32) -> u32 {
    if x == 0 {
        0
    } else {
        31 - x.leading_zeros()
    }
}

/// `tile_log2` from the specification.
pub fn tile_log2(blk_size: usize, target: usize) -> u32 {
    let mut k = 0u32;
    while (blk_size << k) < target {
        k += 1;
    }
    k
}

pub const INTRABC_DELAY_PIXELS: i32 = 256;
