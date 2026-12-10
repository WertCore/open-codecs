//! Constant tables from RFC 6386: token trees (section 8.1 layout),
//! mode enumerations, zig-zag/band orders, sub-pel filters and the
//! fixed probability sets. Large numeric tables live in
//! [`crate::spec_tables`] (transcribed from RFC sections 11.5, 13.4,
//! 13.5, 14.1).

/// Zig-zag scan order for 4x4 blocks: raster index per scan position
/// (RFC 6386 section 13.3 reference `zigzag`).
pub const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Coefficient band per zig-zag position (RFC 6386 section 13.3
/// `coeff_bands`).
pub const COEF_BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];

/// Luma/chroma intra modes (RFC 6386 section 11.2).
pub const DC_PRED: u32 = 0;
pub const V_PRED: u32 = 1;
pub const H_PRED: u32 = 2;
pub const TM_PRED: u32 = 3;
pub const B_PRED: u32 = 4;

/// 4x4 subblock modes (RFC 6386 section 11.2 `intra_bmode`).
pub const B_DC: u32 = 0;
pub const B_TM: u32 = 1;
pub const B_VE: u32 = 2;
pub const B_HE: u32 = 3;
pub const B_LD: u32 = 4;
pub const B_RD: u32 = 5;
pub const B_VR: u32 = 6;
pub const B_VL: u32 = 7;
pub const B_HD: u32 = 8;
pub const B_HU: u32 = 9;

/// Keyframe luma mode tree (RFC 6386 section 11.2 `kf_ymode_tree`),
/// leaf values are the mode numbers above.
pub const KF_YMODE_TREE: [i32; 8] = [-4, 2, 4, 6, 0, -1, -2, -3];

/// Keyframe luma mode probabilities (fixed, section 11.2).
pub const KF_YMODE_PROB: [u8; 4] = [145, 156, 163, 128];

/// Interframe luma mode tree (RFC 6386 section 16.1 `ymode_tree`).
pub const YMODE_TREE: [i32; 8] = [0, 2, 4, 6, -1, -2, -3, -4];

/// Interframe luma mode default probabilities (section 16.1).
pub const DEFAULT_YMODE_PROB: [u8; 4] = [112, 86, 140, 37];

/// Chroma mode tree (RFC 6386 section 11.4 `uv_mode_tree`).
pub const UV_MODE_TREE: [i32; 6] = [0, 2, -1, 4, -2, -3];

/// Keyframe chroma mode probabilities (fixed, section 11.4).
pub const KF_UV_PROB: [u8; 3] = [142, 114, 183];

/// Interframe chroma mode default probabilities (section 16.1).
pub const DEFAULT_UV_PROB: [u8; 3] = [162, 101, 204];

/// Subblock (B) mode tree (RFC 6386 section 11.2 `bmode_tree`).
pub const BMODE_TREE: [i32; 18] = [
    0, 2, -1, 4, -2, 6, 8, 12, -3, 10, -5, -6, -4, 14, -7, 16, -8, -9,
];

/// Interframe subblock mode probabilities (fixed, section 16.1).
pub const DEFAULT_BMODE_PROB: [u8; 9] = [120, 90, 79, 133, 87, 85, 80, 111, 151];

/// Coefficient token tree (RFC 6386 section 13.2 `coeff_tree`).
/// Token values: 0..=4 = DCT_0..DCT_4, 5..=10 = cat1..cat6, 11 = EOB.
pub const COEFF_TREE: [i32; 22] = [
    -11, 2, 0, 4, -1, 6, 8, 12, -2, 10, -3, -4, 14, 16, -5, -6, 18, 20, -7, -8, -9, -10,
];

/// Coefficient token values.
pub const TOK_DCT_0: u32 = 0;
pub const TOK_EOB: u32 = 11;

/// Category bases for tokens cat1..cat6 (RFC 6386 section 13.3).
pub const CATEGORY_BASE: [i32; 6] = [5, 7, 11, 19, 35, 67];

/// Extra-bit probability tables per category (RFC 6386 section 13.2,
/// read order MSB first).
pub const PCAT1: [u8; 1] = [159];
pub const PCAT2: [u8; 2] = [165, 145];
pub const PCAT3: [u8; 3] = [173, 148, 140];
pub const PCAT4: [u8; 4] = [176, 155, 140, 135];
pub const PCAT5: [u8; 5] = [180, 157, 141, 134, 130];
pub const PCAT6: [u8; 11] = [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129];

/// Inter MB mode tokens (RFC 6386 section 16.2 `mv_ref`).
pub const MV_ZERO: u32 = 0;
pub const MV_NEAREST: u32 = 1;
pub const MV_NEAR: u32 = 2;
pub const MV_NEW: u32 = 3;
pub const MV_SPLIT: u32 = 4;

/// MV reference tree (section 16.2 `mv_ref_tree`), leaves MV_* above.
pub const MV_REF_TREE: [i32; 8] = [0, 2, -1, 4, -2, 6, -3, -4];

/// MV mode context probabilities by census counts (section 16.3
/// `vp8_mode_contexts`): `MV_CONTEXTS[cnt[c]][c]` for c in 0..4
/// (zero, nearest, near, splitmv).
pub const MV_CONTEXTS: [[u8; 4]; 6] = [
    [7, 1, 1, 143],
    [14, 18, 14, 107],
    [135, 64, 57, 68],
    [60, 56, 128, 65],
    [159, 134, 128, 34],
    [234, 188, 128, 28],
];

/// Split-MV partition tokens (section 16.4).
pub const MV_TOP_BOTTOM: u32 = 0;
pub const MV_LEFT_RIGHT: u32 = 1;
pub const MV_QUARTERS: u32 = 2;
pub const MV_16: u32 = 3;

/// Split partition tree (section 16.4 `mvpartition_tree`).
pub const SPLIT_MV_TREE: [i32; 6] = [-3, 2, -2, 4, 0, -1];

/// Split partition probabilities (section 16.4).
pub const SPLIT_MV_PROBS: [u8; 3] = [110, 111, 150];

/// Subblock MV reference tokens (section 16.4).
pub const SUBMV_LEFT: u32 = 0;
pub const SUBMV_ABOVE: u32 = 1;
pub const SUBMV_ZERO: u32 = 2;
pub const SUBMV_NEW: u32 = 3;

/// Subblock MV reference tree (section 16.4 `sub_mv_ref_tree`).
pub const SUBMV_REF_TREE: [i32; 6] = [0, 2, -1, 4, -2, -3];

/// Subblock MV reference probabilities by context (section 16.4
/// `sub_mv_ref_prob`): context 0=normal, 1=left zero, 2=above zero,
/// 3=left==above, 4=left==above==zero.
pub const SUBMV_REF_PROBS: [[u8; 3]; 5] = [
    [147, 136, 18],
    [106, 145, 1],
    [179, 121, 1],
    [223, 1, 34],
    [208, 1, 1],
];

/// MV partition layouts: partition index per 4x4 subblock for each
/// split token (section 16.4 `mv_partitions`).
pub const MV_PARTITIONS: [[u8; 16]; 4] = [
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
];

/// Small MV magnitude tree (RFC 6386 section 17.1 `small_mvtree`).
pub const SMALL_MV_TREE: [i32; 14] = [2, 8, 4, 6, 0, -1, -2, -3, 10, 12, -4, -5, -6, -7];

/// Default MV component probabilities (section 17.2
/// `default_mv_context`): [row, col][19].
pub const DEFAULT_MV_CONTEXT: [[u8; 19]; 2] = [
    [162, 128, 225, 146, 172, 147, 214, 39, 156, 128, 129, 132, 75, 145, 178, 206, 239, 254, 254],
    [164, 128, 204, 170, 119, 235, 140, 230, 228, 128, 130, 130, 74, 148, 180, 203, 236, 254, 254],
];

/// MV probability update probabilities (section 17.2
/// `vp8_mv_update_probs`): [row, col][19].
pub const MV_UPDATE_PROBS: [[u8; 19]; 2] = [
    [237, 246, 253, 253, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 250, 250, 252, 254, 254],
    [231, 243, 245, 253, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 251, 251, 254, 254, 254],
];

/// Segment id tree (RFC 6386 section 10 `mb_segment_tree`).
pub const SEGMENT_TREE: [i32; 6] = [2, 4, 0, -1, -2, -3];

/// Bicubic sub-pel filter taps by 1/8 fraction (section 18.3
/// `filters`), taps sum to 128, applied at offsets -2..=+3.
pub const SUBPEL_BICUBIC: [[i32; 6]; 8] = [
    [0, 0, 128, 0, 0, 0],
    [0, -6, 123, 12, -1, 0],
    [2, -11, 108, 36, -8, 1],
    [0, -9, 93, 50, -6, 0],
    [3, -16, 77, 77, -16, 3],
    [0, -6, 50, 93, -9, 0],
    [1, -8, 36, 108, -11, 2],
    [0, -1, 12, 123, -6, 0],
];

/// Bilinear sub-pel filter taps by 1/8 fraction (section 18.3
/// `BilinearFilters`).
pub const SUBPEL_BILINEAR: [[i32; 6]; 8] = [
    [0, 0, 128, 0, 0, 0],
    [0, 0, 112, 16, 0, 0],
    [0, 0, 96, 32, 0, 0],
    [0, 0, 80, 48, 0, 0],
    [0, 0, 64, 64, 0, 0],
    [0, 0, 48, 80, 0, 0],
    [0, 0, 32, 96, 0, 0],
    [0, 0, 16, 112, 0, 0],
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trees_are_well_formed() {
        fn check(tree: &[i32]) {
            for &t in tree {
                if t > 0 {
                    assert!((t as usize) < tree.len(), "child index in range");
                }
            }
        }
        check(&KF_YMODE_TREE);
        check(&YMODE_TREE);
        check(&UV_MODE_TREE);
        check(&BMODE_TREE);
        check(&COEFF_TREE);
        check(&MV_REF_TREE);
        check(&SPLIT_MV_TREE);
        check(&SUBMV_REF_TREE);
        check(&SMALL_MV_TREE);
        check(&SEGMENT_TREE);
        assert_eq!(COEFF_TREE.len(), 22);
        assert_eq!(BMODE_TREE.len(), 18);
    }
}
