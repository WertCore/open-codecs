//! Constants and small derived tables from the AV1 specification
//! (AV1 Bitstream & Decoding Process Specification v1.0.0 with erratum 1).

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
