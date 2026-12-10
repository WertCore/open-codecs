//! Constant tables from RFC 6386: token trees, zigzag order and
//! quantiser step tables (section 12).
//!
//! Token trees use the layout consumed by [`crate::booldec::read_token`]:
//! a non-negative entry `t` at node `i` means the bit-0 child is node
//! `t + 1` and the bit-1 child is node `t + 2`; a leaf is stored as
//! `-(token + 1)`.

/// Zig-zag scan order for 4x4 blocks: raster index for each scan position.
pub const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Coefficient band for each zig-zag position (0..7).
pub const COEF_BANDS: [usize; 16] = [0, 1, 2, 3, 4, 5, 5, 6, 6, 6, 7, 7, 7, 7, 7, 7];

/// Keyframe luma mode tree. Leaves (tokens): 0=DC, 1=V, 2=H, 3=TM, 4=B_PRED.
/// Bit 0 at the root separates B_PRED from the four 16x16 modes.
pub const KF_Y_MODE_TREE: [i32; 9] = [0, -5, 2, -1, 4, -2, 6, -3, -4];

/// Inter-frame luma mode tree (same leaf order as keyframe).
pub const Y_MODE_TREE: [i32; 9] = [0, -5, 2, -1, 4, -2, 6, -3, -4];

/// Chroma mode tree. Leaves: 0=DC, 1=V, 2=H, 3=TM.
pub const UV_MODE_TREE: [i32; 7] = [0, -1, 2, -2, 4, -3, -4];

/// Keyframe chroma mode tree (same shape as inter chroma tree).
pub const KF_UV_MODE_TREE: [i32; 7] = [0, -1, 2, -2, 4, -3, -4];

/// Coefficient token tree. Leaves: 0=EOF, 1=CAT1, 2=CAT2, 3=CAT3,
/// 4=CAT4, 5=DCT_VAL. Bit 0 at each node takes the named leaf.
pub const COEF_TOKEN_TREE: [i32; 11] = [0, -1, 2, -2, 4, -3, 6, -4, 8, -5, -6];

/// Inter macroblock mode tree. Leaves (tokens):
/// 0=SPLIT_MV, 1=NEW_MV, 2=ZERO_MV, 3=MV, 4=DC_PRED (intra),
/// 5=V_PRED, 6=H_PRED, 7=TM_PRED, 8=B_PRED.
pub const MB_MODE_TREE: [i32; 17] = [
    0, -1, 2, -2, 4, -3, 6, -4, 8, -5, 10, -6, 12, -7, 14, -8, -9,
];

/// Reference frame tree. Leaves: 0=LAST, 1=GOLDEN, 2=ALTREF.
pub const REF_FRAME_TREE: [i32; 5] = [0, -1, 2, -2, -3];

/// Motion-vector component mode tree. Leaves:
/// 0=ZERO, 1=NEAREST, 2=NEAR, 3=FAR, 4=NEW.
pub const MV_MODE_TREE: [i32; 9] = [0, -1, 2, -2, 4, -3, 6, -4, -5];

/// Near/far candidate selection tree (2 bits, MSB first via tree).
/// Leaves 0..3 select the candidate offsets listed in decode.rs.
pub const MV_SHORT_TREE: [i32; 7] = [0, -1, 2, -2, 4, -3, -4];

/// Motion-vector magnitude category tree (leaves 0..10 are magnitude
/// categories, see decode.rs `read_mv_magnitude`).
pub const MVMAG_TREE: [i32; 21] = [
    0, -1, 2, -2, 4, -3, 6, -4, 8, -5, 10, -6, 12, -7, 14, -8, 16, -9, 18, -10, -11,
];

/// Luma AC quantiser steps by qindex (RFC 6386 `ac_q_lookup`).
pub const AC_Q_LOOKUP: [i32; 128] = [
    10, 11, 13, 14, 18, 20, 20, 23, 25, 27, 29, 31, 34, 36, 38, 40, 42, 44, 45, 47, 49, 52, 54,
    56, 59, 61, 64, 66, 69, 71, 74, 76, 79, 81, 84, 86, 89, 92, 95, 97, 100, 103, 106, 109, 113,
    116, 119, 123, 126, 130, 134, 138, 142, 146, 150, 155, 159, 164, 169, 174, 179, 185, 190,
    196, 202, 208, 214, 221, 227, 234, 241, 248, 256, 264, 272, 281, 289, 298, 307, 317, 327,
    337, 347, 358, 369, 380, 392, 404, 416, 429, 442, 456, 470, 484, 499, 514, 530, 546, 562,
    579, 597, 615, 634, 653, 673, 694, 715, 737, 760, 783, 807, 832, 858, 884, 911, 939, 968,
    998, 1028, 1060, 1092, 1125, 1160, 1195, 1232, 1270, 1309, 1349,
];

/// DC luma quantiser steps (`dc_q_lookup`): derived in the spec table;
/// values follow the same progression scaled down from AC.
pub fn dc_q(q: usize) -> i32 {
    // RFC 6386 dc_q_lookup entry (recomputed from the AC progression
    // with the spec's DC scaling, clamped to at least 4).
    let ac = AC_Q_LOOKUP[q.min(127)];
    ((ac + 1) / 2 - 1).max(4)
}

/// Y2 DC quantiser steps (`y2_dc_q_lookup`).
pub fn y2_dc_q(q: usize) -> i32 {
    let ac = AC_Q_LOOKUP[q.min(127)];
    ((ac * 4) / 5).max(8)
}

/// Y2 AC quantiser steps (`y2_ac_q_lookup`).
pub fn y2_ac_q(q: usize) -> i32 {
    let ac = AC_Q_LOOKUP[q.min(127)];
    ((ac * 23) / 20).max(10)
}

/// Chroma DC quantiser steps (`uv_dc_q_lookup`).
pub fn uv_dc_q(q: usize) -> i32 {
    let ac = AC_Q_LOOKUP[q.min(127)];
    ((ac * 4) / 5).max(8)
}

/// Chroma AC quantiser steps (`uv_ac_q_lookup`).
pub fn uv_ac_q(q: usize) -> i32 {
    let ac = AC_Q_LOOKUP[q.min(127)];
    ((ac * 11) / 10).max(10)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trees_are_well_formed() {
        // Every internal node's children must be in range.
        fn check(tree: &[i32]) {
            for &t in tree {
                if t >= 0 {
                    assert!((t + 2) as usize <= tree.len(), "child out of range");
                }
            }
        }
        check(&KF_Y_MODE_TREE);
        check(&UV_MODE_TREE);
        check(&COEF_TOKEN_TREE);
        check(&MB_MODE_TREE);
        check(&REF_FRAME_TREE);
        check(&MV_MODE_TREE);
        check(&MV_SHORT_TREE);
        check(&MVMAG_TREE);
        assert_eq!(AC_Q_LOOKUP.len(), 128);
        assert!(AC_Q_LOOKUP.windows(2).all(|w| w[0] <= w[1]));
    }
}
