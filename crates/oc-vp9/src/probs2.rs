//! Probability tables for partition, mode, interpolation filter
//! and motion-vector coding.
//!
//! Generated from the normative VP9 specification text (draft
//! v0.7, sections 10.4 and 10.5) by the scratch extraction script
//! `gen_probs2.py`; do not edit numbers by hand — regenerate
//! from the spec instead.
//!
//! The scalar constants below are from the constants table in
//! section 3 (only those not already defined in `probs.rs`), and
//! the table dimensions follow the dimension expressions in the
//! section 10.4/10.5 declarations, cross-checked against the
//! probability-update syntax in sections 6.3.9-6.3.16.

/// Partition contexts and types (sections 3, 6.3.15, 10.4, 10.5).
pub const PARTITION_CONTEXTS: usize = 16;
pub const PARTITION_TYPES: usize = 4;

/// Intra-mode counts (sections 3, 6.3.14, 10.4, 10.5).
pub const INTRA_MODES: usize = 10;
pub const BLOCK_SIZE_GROUPS: usize = 4;

/// Inter reference-mode contexts (sections 3, 6.3.11, 6.3.13).
pub const IS_INTER_CONTEXTS: usize = 4;
pub const COMP_MODE_CONTEXTS: usize = 5;
pub const REF_CONTEXTS: usize = 5;

/// Inter-mode and interpolation-filter counts (sections 3, 6.3.9,
/// 6.3.10).
pub const INTER_MODE_CONTEXTS: usize = 7;
pub const INTER_MODES: usize = 4;
pub const INTERP_FILTER_CONTEXTS: usize = 4;
pub const SWITCHABLE_FILTERS: usize = 3;

/// Motion-vector coding counts (sections 3, 6.3.16).
pub const MV_JOINTS: usize = 4;
pub const MV_CLASSES: usize = 11;
pub const MV_OFFSET_BITS: usize = 10;
pub const CLASS0_SIZE: usize = 2;
pub const MV_FR_SIZE: usize = 4;

// Fixed probability tables (section 10.4).

/// Fixed keyframe partition probabilities (section 10.4).
pub const KF_PARTITION_PROBS: [[u8; 3]; PARTITION_CONTEXTS] = [
    [ 158, 97, 94 ],
    [ 93, 24, 99 ],
    [ 85, 119, 44 ],
    [ 62, 59, 67 ],
    [ 149, 53, 53 ],
    [ 94, 20, 48 ],
    [ 83, 53, 24 ],
    [ 52, 18, 18 ],
    [ 150, 40, 39 ],
    [ 78, 12, 26 ],
    [ 67, 33, 11 ],
    [ 24, 7, 5 ],
    [ 174, 35, 49 ],
    [ 68, 11, 27 ],
    [ 57, 15, 9 ],
    [ 12, 3, 3 ],
];

/// Fixed keyframe Y-mode probabilities (section 10.4), indexed
/// `[above_mode][left_mode][node]`.
pub const KF_Y_MODE_PROBS: [[[u8; 9]; INTRA_MODES]; INTRA_MODES] = [
    [
        [ 137, 30, 42, 148, 151, 207, 70, 52, 91 ],
        [ 92, 45, 102, 136, 116, 180, 74, 90, 100 ],
        [ 73, 32, 19, 187, 222, 215, 46, 34, 100 ],
        [ 91, 30, 32, 116, 121, 186, 93, 86, 94 ],
        [ 72, 35, 36, 149, 68, 206, 68, 63, 105 ],
        [ 73, 31, 28, 138, 57, 124, 55, 122, 151 ],
        [ 67, 23, 21, 140, 126, 197, 40, 37, 171 ],
        [ 86, 27, 28, 128, 154, 212, 45, 43, 53 ],
        [ 74, 32, 27, 107, 86, 160, 63, 134, 102 ],
        [ 59, 67, 44, 140, 161, 202, 78, 67, 119 ],
    ],
    [
        [ 63, 36, 126, 146, 123, 158, 60, 90, 96 ],
        [ 43, 46, 168, 134, 107, 128, 69, 142, 92 ],
        [ 44, 29, 68, 159, 201, 177, 50, 57, 77 ],
        [ 58, 38, 76, 114, 97, 172, 78, 133, 92 ],
        [ 46, 41, 76, 140, 63, 184, 69, 112, 57 ],
        [ 38, 32, 85, 140, 46, 112, 54, 151, 133 ],
        [ 39, 27, 61, 131, 110, 175, 44, 75, 136 ],
        [ 52, 30, 74, 113, 130, 175, 51, 64, 58 ],
        [ 47, 35, 80, 100, 74, 143, 64, 163, 74 ],
        [ 36, 61, 116, 114, 128, 162, 80, 125, 82 ],
    ],
    [
        [ 82, 26, 26, 171, 208, 204, 44, 32, 105 ],
        [ 55, 44, 68, 166, 179, 192, 57, 57, 108 ],
        [ 42, 26, 11, 199, 241, 228, 23, 15, 85 ],
        [ 68, 42, 19, 131, 160, 199, 55, 52, 83 ],
        [ 58, 50, 25, 139, 115, 232, 39, 52, 118 ],
        [ 50, 35, 33, 153, 104, 162, 64, 59, 131 ],
        [ 44, 24, 16, 150, 177, 202, 33, 19, 156 ],
        [ 55, 27, 12, 153, 203, 218, 26, 27, 49 ],
        [ 53, 49, 21, 110, 116, 168, 59, 80, 76 ],
        [ 38, 72, 19, 168, 203, 212, 50, 50, 107 ],
    ],
    [
        [ 103, 26, 36, 129, 132, 201, 83, 80, 93 ],
        [ 59, 38, 83, 112, 103, 162, 98, 136, 90 ],
        [ 62, 30, 23, 158, 200, 207, 59, 57, 50 ],
        [ 67, 30, 29, 84, 86, 191, 102, 91, 59 ],
        [ 60, 32, 33, 112, 71, 220, 64, 89, 104 ],
        [ 53, 26, 34, 130, 56, 149, 84, 120, 103 ],
        [ 53, 21, 23, 133, 109, 210, 56, 77, 172 ],
        [ 77, 19, 29, 112, 142, 228, 55, 66, 36 ],
        [ 61, 29, 29, 93, 97, 165, 83, 175, 162 ],
        [ 47, 47, 43, 114, 137, 181, 100, 99, 95 ],
    ],
    [
        [ 69, 23, 29, 128, 83, 199, 46, 44, 101 ],
        [ 53, 40, 55, 139, 69, 183, 61, 80, 110 ],
        [ 40, 29, 19, 161, 180, 207, 43, 24, 91 ],
        [ 60, 34, 19, 105, 61, 198, 53, 64, 89 ],
        [ 52, 31, 22, 158, 40, 209, 58, 62, 89 ],
        [ 44, 31, 29, 147, 46, 158, 56, 102, 198 ],
        [ 35, 19, 12, 135, 87, 209, 41, 45, 167 ],
        [ 55, 25, 21, 118, 95, 215, 38, 39, 66 ],
        [ 51, 38, 25, 113, 58, 164, 70, 93, 97 ],
        [ 47, 54, 34, 146, 108, 203, 72, 103, 151 ],
    ],
    [
        [ 64, 19, 37, 156, 66, 138, 49, 95, 133 ],
        [ 46, 27, 80, 150, 55, 124, 55, 121, 135 ],
        [ 36, 23, 27, 165, 149, 166, 54, 64, 118 ],
        [ 53, 21, 36, 131, 63, 163, 60, 109, 81 ],
        [ 40, 26, 35, 154, 40, 185, 51, 97, 123 ],
        [ 35, 19, 34, 179, 19, 97, 48, 129, 124 ],
        [ 36, 20, 26, 136, 62, 164, 33, 77, 154 ],
        [ 45, 18, 32, 130, 90, 157, 40, 79, 91 ],
        [ 45, 26, 28, 129, 45, 129, 49, 147, 123 ],
        [ 38, 44, 51, 136, 74, 162, 57, 97, 121 ],
    ],
    [
        [ 75, 17, 22, 136, 138, 185, 32, 34, 166 ],
        [ 56, 39, 58, 133, 117, 173, 48, 53, 187 ],
        [ 35, 21, 12, 161, 212, 207, 20, 23, 145 ],
        [ 56, 29, 19, 117, 109, 181, 55, 68, 112 ],
        [ 47, 29, 17, 153, 64, 220, 59, 51, 114 ],
        [ 46, 16, 24, 136, 76, 147, 41, 64, 172 ],
        [ 34, 17, 11, 108, 152, 187, 13, 15, 209 ],
        [ 51, 24, 14, 115, 133, 209, 32, 26, 104 ],
        [ 55, 30, 18, 122, 79, 179, 44, 88, 116 ],
        [ 37, 49, 25, 129, 168, 164, 41, 54, 148 ],
    ],
    [
        [ 82, 22, 32, 127, 143, 213, 39, 41, 70 ],
        [ 62, 44, 61, 123, 105, 189, 48, 57, 64 ],
        [ 47, 25, 17, 175, 222, 220, 24, 30, 86 ],
        [ 68, 36, 17, 106, 102, 206, 59, 74, 74 ],
        [ 57, 39, 23, 151, 68, 216, 55, 63, 58 ],
        [ 49, 30, 35, 141, 70, 168, 82, 40, 115 ],
        [ 51, 25, 15, 136, 129, 202, 38, 35, 139 ],
        [ 68, 26, 16, 111, 141, 215, 29, 28, 28 ],
        [ 59, 39, 19, 114, 75, 180, 77, 104, 42 ],
        [ 40, 61, 26, 126, 152, 206, 61, 59, 93 ],
    ],
    [
        [ 78, 23, 39, 111, 117, 170, 74, 124, 94 ],
        [ 48, 34, 86, 101, 92, 146, 78, 179, 134 ],
        [ 47, 22, 24, 138, 187, 178, 68, 69, 59 ],
        [ 56, 25, 33, 105, 112, 187, 95, 177, 129 ],
        [ 48, 31, 27, 114, 63, 183, 82, 116, 56 ],
        [ 43, 28, 37, 121, 63, 123, 61, 192, 169 ],
        [ 42, 17, 24, 109, 97, 177, 56, 76, 122 ],
        [ 58, 18, 28, 105, 139, 182, 70, 92, 63 ],
        [ 46, 23, 32, 74, 86, 150, 67, 183, 88 ],
        [ 36, 38, 48, 92, 122, 165, 88, 137, 91 ],
    ],
    [
        [ 65, 70, 60, 155, 159, 199, 61, 60, 81 ],
        [ 44, 78, 115, 132, 119, 173, 71, 112, 93 ],
        [ 39, 38, 21, 184, 227, 206, 42, 32, 64 ],
        [ 58, 47, 36, 124, 137, 193, 80, 82, 78 ],
        [ 49, 50, 35, 144, 95, 205, 63, 78, 59 ],
        [ 41, 53, 52, 148, 71, 142, 65, 128, 51 ],
        [ 40, 36, 28, 143, 143, 202, 40, 55, 137 ],
        [ 52, 34, 29, 129, 183, 227, 42, 35, 43 ],
        [ 42, 44, 44, 104, 105, 164, 64, 130, 80 ],
        [ 43, 81, 53, 140, 169, 204, 68, 84, 72 ],
    ],
];

/// Fixed keyframe UV-mode probabilities (section 10.4), indexed
/// `[y_mode][node]`.
pub const KF_UV_MODE_PROBS: [[u8; 9]; INTRA_MODES] = [
    [ 144, 11, 54, 157, 195, 130, 46, 58, 108 ],
    [ 118, 15, 123, 148, 131, 101, 44, 93, 131 ],
    [ 113, 12, 23, 188, 226, 142, 26, 32, 125 ],
    [ 120, 11, 50, 123, 163, 135, 64, 77, 103 ],
    [ 113, 9, 36, 155, 111, 157, 32, 44, 161 ],
    [ 116, 9, 55, 176, 76, 96, 37, 61, 149 ],
    [ 115, 9, 28, 141, 161, 167, 21, 25, 193 ],
    [ 120, 12, 32, 145, 195, 142, 32, 38, 86 ],
    [ 116, 12, 64, 120, 140, 125, 49, 115, 121 ],
    [ 102, 19, 66, 162, 182, 122, 35, 59, 128 ],
];

// Default probability tables (section 10.5).

/// Default partition probabilities (section 10.5).
pub const DEFAULT_PARTITION_PROBS: [[u8; 3]; PARTITION_CONTEXTS] = [
    [ 199, 122, 141 ],
    [ 147, 63, 159 ],
    [ 148, 133, 118 ],
    [ 121, 104, 114 ],
    [ 174, 73, 87 ],
    [ 92, 41, 83 ],
    [ 82, 99, 50 ],
    [ 53, 39, 39 ],
    [ 177, 58, 59 ],
    [ 68, 26, 63 ],
    [ 52, 79, 25 ],
    [ 17, 14, 12 ],
    [ 222, 34, 30 ],
    [ 72, 16, 44 ],
    [ 58, 32, 12 ],
    [ 10, 7, 6 ],
];

/// Default Y-mode probabilities (section 10.5).
pub const DEFAULT_Y_MODE_PROBS: [[u8; 9]; BLOCK_SIZE_GROUPS] = [
    [ 65, 32, 18, 144, 162, 194, 41, 51, 98 ],
    [ 132, 68, 18, 165, 217, 196, 45, 40, 78 ],
    [ 173, 80, 19, 176, 240, 193, 64, 35, 46 ],
    [ 221, 135, 38, 194, 248, 121, 96, 85, 29 ],
];

/// Default UV-mode probabilities (section 10.5), indexed `[y_mode][node]`.
pub const DEFAULT_UV_MODE_PROBS: [[u8; 9]; INTRA_MODES] = [
    [ 120, 7, 76, 176, 208, 126, 28, 54, 103 ],
    [ 48, 12, 154, 155, 139, 90, 34, 117, 119 ],
    [ 67, 6, 25, 204, 243, 158, 13, 21, 96 ],
    [ 97, 5, 44, 131, 176, 139, 48, 68, 97 ],
    [ 83, 5, 42, 156, 111, 152, 26, 49, 152 ],
    [ 80, 5, 58, 178, 74, 83, 33, 62, 145 ],
    [ 86, 5, 32, 154, 192, 168, 14, 22, 163 ],
    [ 85, 5, 32, 156, 216, 148, 19, 29, 73 ],
    [ 77, 7, 64, 116, 132, 122, 37, 126, 120 ],
    [ 101, 21, 107, 181, 192, 103, 19, 67, 125 ],
];

/// Default is-inter probabilities (section 10.5).
pub const DEFAULT_IS_INTER_PROB: [u8; IS_INTER_CONTEXTS] = [ 9, 102, 187, 225 ];

/// Default compound-mode probabilities (section 10.5).
pub const DEFAULT_COMP_MODE_PROB: [u8; COMP_MODE_CONTEXTS] = [ 239, 183, 119, 96, 41 ];

/// Default compound-reference probabilities (section 10.5).
pub const DEFAULT_COMP_REF_PROB: [u8; REF_CONTEXTS] = [ 50, 126, 123, 221, 226 ];

/// Default single-reference probabilities (section 10.5).
pub const DEFAULT_SINGLE_REF_PROB: [[u8; 2]; REF_CONTEXTS] = [
    [ 33, 16 ],
    [ 77, 74 ],
    [ 142, 142 ],
    [ 172, 170 ],
    [ 238, 247 ],
];

/// Default motion-vector sign probabilities (section 10.5).
pub const DEFAULT_MV_SIGN_PROB: [u8; 2] = [ 128, 128 ];

/// Default motion-vector bit probabilities (section 10.5).
pub const DEFAULT_MV_BITS_PROB: [[u8; MV_OFFSET_BITS]; 2] = [
    [ 136, 140, 148, 160, 176, 192, 224, 234, 234, 240 ],
    [ 136, 140, 148, 160, 176, 192, 224, 234, 234, 240 ],
];

/// Default motion-vector class-0 bit probabilities (section 10.5).
pub const DEFAULT_MV_CLASS0_BIT_PROB: [u8; 2] = [ 216, 208 ];

/// Default inter-mode probabilities (section 10.5).
pub const DEFAULT_INTER_MODE_PROBS: [[u8; 3]; INTER_MODE_CONTEXTS] = [
    [ 2, 173, 34 ],
    [ 7, 145, 85 ],
    [ 7, 166, 63 ],
    [ 7, 94, 66 ],
    [ 8, 64, 46 ],
    [ 17, 81, 31 ],
    [ 25, 29, 30 ],
];

/// Default interpolation-filter probabilities (section 10.5).
pub const DEFAULT_INTERP_FILTER_PROBS: [[u8; 2]; INTERP_FILTER_CONTEXTS] = [
    [ 235, 162 ],
    [ 36, 255 ],
    [ 34, 3 ],
    [ 149, 144 ],
];

/// Default motion-vector joint probabilities (section 10.5).
pub const DEFAULT_MV_JOINT_PROBS: [u8; 3] = [ 32, 64, 96 ];

/// Default motion-vector class probabilities (section 10.5).
pub const DEFAULT_MV_CLASS_PROBS: [[u8; 10]; 2] = [
    [ 224, 144, 192, 168, 192, 176, 192, 198, 198, 245 ],
    [ 216, 128, 176, 160, 176, 176, 192, 198, 198, 208 ],
];

/// Default class-0 motion-vector fractional probabilities (section 10.5),
/// indexed `[component][class0_bit][node]`.
pub const DEFAULT_MV_CLASS0_FR_PROBS: [[[u8; 3]; CLASS0_SIZE]; 2] = [
    [
        [ 128, 128, 64 ],
        [ 96, 112, 64 ],
    ],
    [
        [ 128, 128, 64 ],
        [ 96, 112, 64 ],
    ],
];

/// Default class-0 motion-vector high-precision probabilities (section 10.5).
pub const DEFAULT_MV_CLASS0_HP_PROB: [u8; 2] = [ 160, 160 ];

/// Default motion-vector fractional probabilities (section 10.5).
pub const DEFAULT_MV_FR_PROBS: [[u8; 3]; 2] = [
    [ 64, 96, 64 ],
    [ 64, 96, 64 ],
];

/// Default motion-vector high-precision probabilities (section 10.5).
pub const DEFAULT_MV_HP_PROB: [u8; 2] = [ 128, 128 ];
