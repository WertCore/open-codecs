//! HEVC context model initialisation (H.265 clause 9.3.2, tables 9-5 to 9-42).
//!
//! initType is 0 for I slices, cabac_init_flag for P slices and
//! 2 - cabac_init_flag for B slices.

use crate::cabac::ContextModel;

pub const SAO_MERGE: usize = 0;
pub const SAO_TYPE: usize = SAO_MERGE + 1;
pub const SPLIT_CU: usize = SAO_TYPE + 1;
pub const CU_SKIP: usize = SPLIT_CU + 3;
pub const PART_MODE: usize = CU_SKIP + 3;
pub const PREV_INTRA_LUMA_PRED: usize = PART_MODE + 4;
pub const INTRA_CHROMA_PRED: usize = PREV_INTRA_LUMA_PRED + 1;
pub const CBF_LUMA: usize = INTRA_CHROMA_PRED + 1;
pub const CBF_CHROMA: usize = CBF_LUMA + 2;
pub const SPLIT_TRANSFORM: usize = CBF_CHROMA + 4;
pub const CU_CHROMA_QP_FLAG: usize = SPLIT_TRANSFORM + 3;
pub const CU_CHROMA_QP_IDX: usize = CU_CHROMA_QP_FLAG + 1;
pub const LAST_SIG_X: usize = CU_CHROMA_QP_IDX + 1;
pub const LAST_SIG_Y: usize = LAST_SIG_X + 18;
pub const CODED_SUB_BLOCK: usize = LAST_SIG_Y + 18;
pub const SIG_COEFF: usize = CODED_SUB_BLOCK + 4;
pub const GT1: usize = SIG_COEFF + 44;
pub const GT2: usize = GT1 + 24;
pub const CU_QP_DELTA: usize = GT2 + 6;
pub const TRANSFORM_SKIP: usize = CU_QP_DELTA + 2;
pub const RDPCM: usize = TRANSFORM_SKIP + 2;
pub const RDPCM_DIR: usize = RDPCM + 2;
pub const MERGE_FLAG: usize = RDPCM_DIR + 2;
pub const MERGE_IDX: usize = MERGE_FLAG + 1;
pub const PRED_MODE: usize = MERGE_IDX + 1;
pub const ABS_MVD: usize = PRED_MODE + 1;
pub const MVP_LX: usize = ABS_MVD + 2;
pub const RQT_ROOT_CBF: usize = MVP_LX + 1;
pub const REF_IDX: usize = RQT_ROOT_CBF + 1;
pub const INTER_PRED: usize = REF_IDX + 2;
pub const TRANSQUANT: usize = INTER_PRED + 5;
pub const RES_SCALE_ABS: usize = TRANSQUANT + 1;
pub const RES_SCALE_SIGN: usize = RES_SCALE_ABS + 8;
/// StatCoeff (persistent_rice_adaptation_enabled_flag, 9.3.3.11) is no probability model, but
/// it is reset, stored and synchronised with them, so its four counters live
/// in the `state` of the last four entries.
pub const RICE_STAT: usize = RES_SCALE_SIGN + 2;
const USED_CONTEXTS: usize = RICE_STAT + 4;

/// Room for the context models: more than are used, so that any index of eight
/// bits is one of them.
pub const NUM_CONTEXTS: usize = 256;
const _: () = assert!(USED_CONTEXTS <= NUM_CONTEXTS);

const SPLIT_CU_INIT: [[u8; 3]; 3] = [[139, 141, 157], [107, 139, 126], [107, 139, 126]];
const CU_SKIP_INIT: [[u8; 3]; 2] = [[197, 185, 201], [197, 185, 201]];
const PART_MODE_INIT: [u8; 9] = [184, 154, 139, 154, 154, 154, 139, 154, 154];
const PREV_INTRA_INIT: [u8; 3] = [184, 154, 183];
const INTRA_CHROMA_INIT: [u8; 3] = [63, 152, 152];
const CBF_LUMA_INIT: [u8; 4] = [111, 141, 153, 111];
const CBF_CHROMA_INIT: [u8; 12] = [94, 138, 182, 154, 149, 107, 167, 154, 149, 92, 167, 154];
const SPLIT_TRANSFORM_INIT: [u8; 9] = [153, 138, 138, 124, 138, 94, 224, 167, 122];

const LAST_SIG_INIT: [u8; 54] = [
    110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
    125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
    125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
];

const CODED_SUB_INIT: [u8; 12] = [91, 171, 134, 141, 121, 140, 61, 154, 121, 140, 61, 154];

const SIG_COEFF_INIT: [[u8; 42]; 3] = [
    [
        111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107, 125, 141,
        179, 153, 125, 107, 125, 141, 179, 153, 125, 140, 139, 182, 182, 152, 136, 152, 136, 153,
        136, 139, 111, 136, 139, 111,
    ],
    [
        155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, 154, 166, 183, 140,
        136, 153, 154, 166, 183, 140, 136, 153, 154, 170, 153, 123, 123, 107, 121, 107, 121, 167,
        151, 183, 140, 151, 183, 140,
    ],
    [
        170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, 154, 166, 183, 140,
        136, 153, 154, 166, 183, 140, 136, 153, 154, 170, 153, 138, 138, 122, 121, 122, 121, 167,
        151, 183, 140, 151, 183, 140,
    ],
];

const SIG_COEFF_SKIP_INIT: [[u8; 2]; 3] = [[141, 111], [140, 140], [140, 140]];

const GT1_INIT: [u8; 72] = [
    140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, 139, 107, 122, 152, 140, 179, 166,
    182, 140, 227, 122, 197, 154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121,
    136, 137, 169, 194, 166, 167, 154, 167, 137, 182, 154, 196, 167, 167, 154, 152, 167, 182, 182,
    134, 149, 136, 153, 121, 136, 122, 169, 208, 166, 167, 154, 152, 167, 182,
];

const GT2_INIT: [u8; 18] = [
    138, 153, 136, 167, 152, 152, 107, 167, 91, 122, 107, 167, 107, 167, 91, 107, 107, 167,
];

const SAO_MERGE_INIT: [u8; 3] = [153, 153, 153];
const SAO_TYPE_INIT: [u8; 3] = [200, 185, 160];
const QP_DELTA_INIT: [u8; 2] = [154, 154];
const TRANSFORM_SKIP_INIT: [u8; 2] = [139, 139];
const MERGE_FLAG_INIT: [u8; 2] = [110, 154];
const MERGE_IDX_INIT: [u8; 2] = [122, 137];
const PRED_MODE_INIT: [u8; 2] = [149, 134];
const ABS_MVD_INIT: [u8; 4] = [140, 198, 169, 198];
const MVP_LX_INIT: [u8; 1] = [168];
const RQT_ROOT_CBF_INIT: [u8; 1] = [79];
const REF_IDX_INIT: [u8; 2] = [153, 153];
const INTER_PRED_INIT: [u8; 5] = [95, 79, 63, 31, 31];
const TRANSQUANT_INIT: [u8; 3] = [154, 154, 154];

fn set(model: &mut ContextModel, init_value: u32, qp: i32) {
    model.init(init_value, qp);
}

fn fill(models: &mut [ContextModel], values: &[u8], qp: i32) {
    for (model, value) in models.iter_mut().zip(values.iter()) {
        set(model, *value as u32, qp);
    }
}

fn fill_const(models: &mut [ContextModel], value: u8, qp: i32) {
    for model in models.iter_mut() {
        set(model, value as u32, qp);
    }
}

/// Builds the full initial context model set for a slice.
pub fn init_contexts(init_type: usize, qp: i32) -> [ContextModel; NUM_CONTEXTS] {
    let mut models = [ContextModel::default(); NUM_CONTEXTS];
    let it = init_type.min(2);

    if it > 0 {
        fill(&mut models[CU_SKIP..CU_SKIP + 3], &CU_SKIP_INIT[it - 1], qp);
        fill(&mut models[PRED_MODE..PRED_MODE + 1], &PRED_MODE_INIT[it - 1..it], qp);
        fill(&mut models[MERGE_FLAG..MERGE_FLAG + 1], &MERGE_FLAG_INIT[it - 1..it], qp);
        fill(&mut models[MERGE_IDX..MERGE_IDX + 1], &MERGE_IDX_INIT[it - 1..it], qp);
        fill(&mut models[INTER_PRED..INTER_PRED + 5], &INTER_PRED_INIT, qp);
        fill(&mut models[REF_IDX..REF_IDX + 2], &REF_IDX_INIT, qp);
        fill(&mut models[ABS_MVD..ABS_MVD + 2], &ABS_MVD_INIT[if it == 1 { 0 } else { 2 }..], qp);
        fill(&mut models[MVP_LX..MVP_LX + 1], &MVP_LX_INIT, qp);
        fill(&mut models[RQT_ROOT_CBF..RQT_ROOT_CBF + 1], &RQT_ROOT_CBF_INIT, qp);
        fill_const(&mut models[RDPCM..RDPCM + 2], 139, qp);
        fill_const(&mut models[RDPCM_DIR..RDPCM_DIR + 2], 139, qp);
    }

    fill(&mut models[SPLIT_CU..SPLIT_CU + 3], &SPLIT_CU_INIT[it], qp);
    // The reference table stores the three init types in nine overlapping
    // entries; B slices start at entry five rather than at entry two.
    let part_off = if it == 2 { 5 } else { it };
    fill(&mut models[PART_MODE..PART_MODE + 4], &PART_MODE_INIT[part_off..], qp);
    fill(&mut models[PREV_INTRA_LUMA_PRED..PREV_INTRA_LUMA_PRED + 1], &PREV_INTRA_INIT[it..it + 1], qp);
    fill(&mut models[INTRA_CHROMA_PRED..INTRA_CHROMA_PRED + 1], &INTRA_CHROMA_INIT[it..it + 1], qp);
    fill(&mut models[CBF_LUMA..CBF_LUMA + 2], &CBF_LUMA_INIT[if it == 0 { 0 } else { 2 }..], qp);
    fill(&mut models[CBF_CHROMA..CBF_CHROMA + 4], &CBF_CHROMA_INIT[it * 4..it * 4 + 4], qp);
    fill(&mut models[SPLIT_TRANSFORM..SPLIT_TRANSFORM + 3], &SPLIT_TRANSFORM_INIT[it * 3..it * 3 + 3], qp);
    fill(&mut models[LAST_SIG_X..LAST_SIG_X + 18], &LAST_SIG_INIT[it * 18..it * 18 + 18], qp);
    fill(&mut models[LAST_SIG_Y..LAST_SIG_Y + 18], &LAST_SIG_INIT[it * 18..it * 18 + 18], qp);
    fill(&mut models[CODED_SUB_BLOCK..CODED_SUB_BLOCK + 4], &CODED_SUB_INIT[it * 4..it * 4 + 4], qp);
    fill(&mut models[SIG_COEFF..SIG_COEFF + 42], &SIG_COEFF_INIT[it], qp);
    fill(&mut models[SIG_COEFF + 42..SIG_COEFF + 44], &SIG_COEFF_SKIP_INIT[it], qp);
    fill(&mut models[GT1..GT1 + 24], &GT1_INIT[it * 24..it * 24 + 24], qp);
    fill(&mut models[GT2..GT2 + 6], &GT2_INIT[it * 6..it * 6 + 6], qp);
    fill(&mut models[SAO_MERGE..SAO_MERGE + 1], &SAO_MERGE_INIT[it..it + 1], qp);
    fill(&mut models[SAO_TYPE..SAO_TYPE + 1], &SAO_TYPE_INIT[it..it + 1], qp);
    fill(&mut models[CU_QP_DELTA..CU_QP_DELTA + 2], &QP_DELTA_INIT, qp);
    fill(&mut models[TRANSFORM_SKIP..TRANSFORM_SKIP + 2], &TRANSFORM_SKIP_INIT, qp);
    fill(&mut models[TRANSQUANT..TRANSQUANT + 1], &TRANSQUANT_INIT[it..it + 1], qp);
    fill_const(&mut models[CU_CHROMA_QP_FLAG..CU_CHROMA_QP_FLAG + 1], 154, qp);
    fill_const(&mut models[CU_CHROMA_QP_IDX..CU_CHROMA_QP_IDX + 1], 154, qp);
    // Tables 9-36/9-37: every res_scale context inits to 154.
    fill_const(&mut models[RES_SCALE_ABS..RES_SCALE_ABS + 8], 154, qp);
    fill_const(&mut models[RES_SCALE_SIGN..RES_SCALE_SIGN + 2], 154, qp);

    models
}
