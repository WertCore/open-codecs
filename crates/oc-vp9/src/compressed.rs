//! The VP9 compressed header (spec section 6.3).
//!
//! After the uncompressed header, each frame's compressed header lives in
//! its own boolean-coded partition (`header_size_in_bytes`). It carries
//! the tx mode plus diff-updates to the tx, coefficient, skip and (for
//! inter frames) mode/MV probability tables, parsed here against the
//! section 10.5 defaults loaded for the frame. This module also owns the
//! syntax-element counts (section 9.3.4) and the end-of-frame probability
//! adaptation processes (section 8.4) that refresh frame contexts.

use crate::bitreader::BoolDecoder;
use crate::error::{Error, Result};
use crate::header::FrameHeader;
use crate::probs::*;
use crate::probs2::*;

/// tx mode values (section 7.3.1).
pub const ONLY_4X4: u8 = 0;
pub const ALLOW_8X8: u8 = 1;
pub const ALLOW_16X16: u8 = 2;
pub const ALLOW_32X32: u8 = 3;
pub const TX_MODE_SELECT: u8 = 4;

/// Reference mode values (section 7.3.12).
pub const SINGLE_REFERENCE: u8 = 0;
pub const COMPOUND_REFERENCE: u8 = 1;
pub const REFERENCE_MODE_SELECT: u8 = 2;

/// The probability tables a compressed header can update, plus the
/// frame-level reference-mode state derived from it.
#[derive(Clone)]
pub struct FrameProbs {
    pub tx_mode: u8,
    pub tx_probs_8x8: [[u8; TX_SIZES - 3]; TX_SIZE_CONTEXTS],
    pub tx_probs_16x16: [[u8; TX_SIZES - 2]; TX_SIZE_CONTEXTS],
    pub tx_probs_32x32: [[u8; TX_SIZES - 1]; TX_SIZE_CONTEXTS],
    pub coef_probs:
        [[[[[[u8; UNCONSTRAINED_NODES]; PREV_COEF_CONTEXTS]; COEF_BANDS]; REF_TYPES];
          BLOCK_TYPES]; TX_SIZES],
    pub skip_prob: [u8; SKIP_CONTEXTS],
    pub partition_probs: [[u8; 3]; 16],
    pub y_mode_probs: [[u8; 9]; BLOCK_SIZE_GROUPS],
    pub uv_mode_probs: [[u8; 9]; INTRA_MODES],
    pub is_inter_prob: [u8; IS_INTER_CONTEXTS],
    pub comp_mode_prob: [u8; COMP_MODE_CONTEXTS],
    pub comp_ref_prob: [u8; REF_CONTEXTS],
    pub single_ref_prob: [[u8; 2]; REF_CONTEXTS],
    pub inter_mode_probs: [[u8; INTER_MODES - 1]; INTER_MODE_CONTEXTS],
    pub interp_filter_probs: [[u8; SWITCHABLE_FILTERS - 1]; INTERP_FILTER_CONTEXTS],
    pub mv_joint_probs: [u8; MV_JOINTS - 1],
    pub mv_sign_prob: [u8; 2],
    pub mv_class_probs: [[u8; MV_CLASSES - 1]; 2],
    pub mv_class0_bit_prob: [u8; 2],
    pub mv_bits_prob: [[u8; MV_OFFSET_BITS]; 2],
    pub mv_class0_fr_probs: [[[u8; MV_FR_SIZE - 1]; CLASS0_SIZE]; 2],
    pub mv_class0_hp_prob: [u8; 2],
    pub mv_fr_probs: [[u8; MV_FR_SIZE - 1]; 2],
    pub mv_hp_prob: [u8; 2],
    pub reference_mode: u8,
    pub comp_fixed_ref: i32,
    pub comp_var_ref: [i32; 2],
}

impl FrameProbs {
    /// Tables at their section 10.5 defaults: the state every keyframe
    /// (and every intra frame after `setup_past_independence`) loads.
    pub fn new_defaults() -> Self {
        let mut probs = FrameProbs {
            tx_mode: ONLY_4X4,
            tx_probs_8x8: [[0; TX_SIZES - 3]; TX_SIZE_CONTEXTS],
            tx_probs_16x16: [[0; TX_SIZES - 2]; TX_SIZE_CONTEXTS],
            tx_probs_32x32: [[0; TX_SIZES - 1]; TX_SIZE_CONTEXTS],
            coef_probs: DEFAULT_COEF_PROBS,
            skip_prob: DEFAULT_SKIP_PROB,
            partition_probs: DEFAULT_PARTITION_PROBS,
            y_mode_probs: DEFAULT_Y_MODE_PROBS,
            uv_mode_probs: DEFAULT_UV_MODE_PROBS,
            is_inter_prob: DEFAULT_IS_INTER_PROB,
            comp_mode_prob: DEFAULT_COMP_MODE_PROB,
            comp_ref_prob: DEFAULT_COMP_REF_PROB,
            single_ref_prob: DEFAULT_SINGLE_REF_PROB,
            inter_mode_probs: DEFAULT_INTER_MODE_PROBS,
            interp_filter_probs: DEFAULT_INTERP_FILTER_PROBS,
            mv_joint_probs: DEFAULT_MV_JOINT_PROBS,
            mv_sign_prob: DEFAULT_MV_SIGN_PROB,
            mv_class_probs: DEFAULT_MV_CLASS_PROBS,
            mv_class0_bit_prob: DEFAULT_MV_CLASS0_BIT_PROB,
            mv_bits_prob: DEFAULT_MV_BITS_PROB,
            mv_class0_fr_probs: DEFAULT_MV_CLASS0_FR_PROBS,
            mv_class0_hp_prob: DEFAULT_MV_CLASS0_HP_PROB,
            mv_fr_probs: DEFAULT_MV_FR_PROBS,
            mv_hp_prob: DEFAULT_MV_HP_PROB,
            reference_mode: SINGLE_REFERENCE,
            comp_fixed_ref: 1,
            comp_var_ref: [2, 3],
        };
        for ctx in 0..TX_SIZE_CONTEXTS {
            probs.tx_probs_8x8[ctx] = DEFAULT_TX_PROBS[TX_8X8][ctx][..TX_SIZES - 3].try_into().unwrap();
            probs.tx_probs_16x16[ctx] =
                DEFAULT_TX_PROBS[TX_16X16][ctx][..TX_SIZES - 2].try_into().unwrap();
            probs.tx_probs_32x32[ctx] =
                DEFAULT_TX_PROBS[TX_32X32][ctx][..TX_SIZES - 1].try_into().unwrap();
        }
        probs
    }
}

#[derive(Clone, Debug)]
pub struct CompressedHeader {
    pub tx_mode: u8,
    /// Bits consumed in the partition, including the initial byte and
    /// exit padding.
    pub bits_consumed: usize,
    /// Renormalisation bits read past the partition end (diagnostic;
    /// zero on conforming streams).
    pub phantom_bits: u32,
}

fn inv_recenter_nonneg(v: i32, m: i32) -> i32 {
    if v > 2 * m {
        v
    } else if v & 1 != 0 {
        m - ((v + 1) >> 1)
    } else {
        m + (v >> 1)
    }
}

fn inv_remap_prob(delta_prob: u32, prob: u8) -> Result<u8> {
    if delta_prob as usize >= MAX_PROB {
        return Err(Error::Invalid("deltaProb not less than MAX_PROB"));
    }
    let v = INV_MAP_TABLE[delta_prob as usize] as i32;
    let m = prob as i32 - 1;
    let out = if (m << 1) <= 255 {
        1 + inv_recenter_nonneg(v, m)
    } else {
        255 - inv_recenter_nonneg(v, 255 - 1 - m)
    };
    Ok(out.clamp(0, 255) as u8)
}

fn decode_term_subexp(dec: &mut BoolDecoder<'_>) -> Result<u32> {
    if dec.read_literal(1)? == 0 {
        return dec.read_literal(4);
    }
    if dec.read_literal(1)? == 0 {
        return Ok(dec.read_literal(4)? + 16);
    }
    if dec.read_literal(1)? == 0 {
        return Ok(dec.read_literal(5)? + 32);
    }
    let v = dec.read_literal(7)?;
    if v < 65 {
        return Ok(v + 64);
    }
    let bit = dec.read_literal(1)?;
    Ok((v << 1) - 1 + bit)
}

fn diff_update_prob(dec: &mut BoolDecoder<'_>, prob: u8) -> Result<u8> {
    if dec.read_bool(252)? == 1 {
        let delta = decode_term_subexp(dec)?;
        inv_remap_prob(delta, prob)
    } else {
        Ok(prob)
    }
}

fn read_tx_mode(dec: &mut BoolDecoder<'_>, lossless: bool) -> Result<u8> {
    if lossless {
        return Ok(ONLY_4X4);
    }
    let mut tx_mode = dec.read_literal(2)? as u8;
    if tx_mode == ALLOW_32X32 {
        tx_mode += dec.read_literal(1)? as u8;
    }
    Ok(tx_mode)
}

fn tx_mode_probs(dec: &mut BoolDecoder<'_>, probs: &mut FrameProbs) -> Result<()> {
    for entry in probs.tx_probs_8x8.iter_mut().flatten() {
        *entry = diff_update_prob(dec, *entry)?;
    }
    for entry in probs.tx_probs_16x16.iter_mut().flatten() {
        *entry = diff_update_prob(dec, *entry)?;
    }
    for entry in probs.tx_probs_32x32.iter_mut().flatten() {
        *entry = diff_update_prob(dec, *entry)?;
    }
    Ok(())
}

fn read_coef_probs(
    dec: &mut BoolDecoder<'_>,
    probs: &mut FrameProbs,
    tx_mode: u8,
) -> Result<()> {
    let max_tx_size = TX_MODE_TO_BIGGEST_TX_SIZE[tx_mode as usize];
    for tx_sz in 0..=max_tx_size {
        if dec.read_literal(1)? == 1 {
            for i in 0..BLOCK_TYPES {
                for j in 0..REF_TYPES {
                    for k in 0..COEF_BANDS {
                        let max_l = if k == 0 { 3 } else { PREV_COEF_CONTEXTS };
                        for l in 0..max_l {
                            for m in 0..UNCONSTRAINED_NODES {
                                let entry = &mut probs.coef_probs[tx_sz][i][j][k][l][m];
                                *entry = diff_update_prob(dec, *entry)?;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn read_skip_prob(dec: &mut BoolDecoder<'_>, probs: &mut FrameProbs) -> Result<()> {
    for entry in probs.skip_prob.iter_mut() {
        *entry = diff_update_prob(dec, *entry)?;
    }
    Ok(())
}

/// Syntax-element counters (section 9.3.4), accumulated during tile
/// decoding and consumed by the section 8.4 adaptation processes.
#[derive(Clone, Default)]
pub struct Counts {
    pub partition: [[u32; 4]; 16],
    pub intra_mode: [[u32; 10]; 4],
    pub uv_mode: [[u32; 10]; 10],
    pub skip: [[u32; 2]; 3],
    pub is_inter: [[u32; 2]; 4],
    pub comp_mode: [[u32; 2]; 5],
    pub comp_ref: [[u32; 2]; 5],
    pub single_ref: [[[u32; 2]; 2]; 5],
    pub mv_sign: [[u32; 2]; 2],
    pub mv_class0_bit: [[u32; 2]; 2],
    pub mv_bits: [[[u32; 2]; 10]; 2],
    pub tx_size: [[[u32; 4]; 2]; 4],
    pub inter_mode: [[u32; 4]; 7],
    pub interp_filter: [[u32; 3]; 4],
    pub mv_joint: [u32; 4],
    pub mv_class: [[u32; 11]; 2],
    pub mv_class0_fr: [[[u32; 4]; 2]; 2],
    pub mv_class0_hp: [[u32; 2]; 2],
    pub mv_fr: [[u32; 4]; 2],
    pub mv_hp: [[u32; 2]; 2],
    pub token: [[[[[[u32; 3]; 6]; 6]; 2]; 2]; 4],
    pub more_coefs: [[[[[[u32; 2]; 6]; 6]; 2]; 2]; 4],
}

const COUNT_SAT: u32 = 20;
const MAX_UPDATE_FACTOR: u32 = 128;

/// Element-wise addition for nested count arrays (parallel tile merge).
trait AddV {
    fn addv(&mut self, other: &Self);
}

impl AddV for u32 {
    fn addv(&mut self, other: &u32) {
        *self += *other;
    }
}

impl<const N: usize, T: AddV> AddV for [T; N] {
    fn addv(&mut self, other: &[T; N]) {
        for (a, b) in self.iter_mut().zip(other.iter()) {
            a.addv(b);
        }
    }
}

impl Counts {
    /// Fold another tile's counts into these (parallel tile merge).
    pub fn add(&mut self, other: &Counts) {
        self.partition.addv(&other.partition);
        self.intra_mode.addv(&other.intra_mode);
        self.uv_mode.addv(&other.uv_mode);
        self.skip.addv(&other.skip);
        self.is_inter.addv(&other.is_inter);
        self.comp_mode.addv(&other.comp_mode);
        self.comp_ref.addv(&other.comp_ref);
        self.single_ref.addv(&other.single_ref);
        self.mv_sign.addv(&other.mv_sign);
        self.mv_class0_bit.addv(&other.mv_class0_bit);
        self.mv_bits.addv(&other.mv_bits);
        self.tx_size.addv(&other.tx_size);
        self.inter_mode.addv(&other.inter_mode);
        self.interp_filter.addv(&other.interp_filter);
        self.mv_joint.addv(&other.mv_joint);
        self.mv_class.addv(&other.mv_class);
        self.mv_class0_fr.addv(&other.mv_class0_fr);
        self.mv_class0_hp.addv(&other.mv_class0_hp);
        self.mv_fr.addv(&other.mv_fr);
        self.mv_hp.addv(&other.mv_hp);
        self.token.addv(&other.token);
        self.more_coefs.addv(&other.more_coefs);
    }
}

pub(crate) const BINARY_TREE: [i32; 2] = [0, -1];
pub(crate) const SMALL_TOKEN_TREE: [i32; 6] = [0, 0, -0, 4, -1, -2];
pub(crate) const INTER_MODE_TREE: [i32; 6] = [-2, 2, -0, 4, -1, -3];
pub(crate) const INTERP_FILTER_TREE: [i32; 4] = [-0, 2, -1, -2];
pub(crate) const INTRA_MODE_TREE_ADAPT: [i32; 18] = [
    -0, 2, -9, 4, -1, 6, 8, 12, -2, 10, -4, -5, -3, 14, -8, 16, -6, -7,
];
pub(crate) const PARTITION_TREE_ADAPT: [i32; 6] = [-0, 2, -1, 4, -2, -3];
pub(crate) const TX_SIZE_8_TREE_ADAPT: [i32; 2] = [-0, -1];
pub(crate) const TX_SIZE_16_TREE_ADAPT: [i32; 4] = [-0, 2, -1, -2];
pub(crate) const TX_SIZE_32_TREE_ADAPT: [i32; 6] = [-0, 2, -1, 4, -2, -3];
pub(crate) const MV_JOINT_TREE: [i32; 6] = [-0, 2, -1, 4, -2, -3];
pub(crate) const MV_CLASS_TREE: [i32; 20] = [
    -0, 2, -1, 4, 6, 8, -2, -3, 10, 12, -4, -5, -6, 14, 16, 18, -7, -8, -9, -10,
];
pub(crate) const MV_FR_TREE: [i32; 6] = [-0, 2, -1, 4, -2, -3];

/// `merge_prob` (section 8.4.1).
fn merge_prob(pre_prob: u8, ct0: u32, ct1: u32, count_sat: u32, max_update_factor: u32) -> u8 {
    let den = ct0 + ct1;
    let prob: i32 = if den == 0 {
        128
    } else {
        (((ct0 as i64 * 256 + (den as i64 >> 1)) / den as i64) as i32).clamp(1, 255)
    };
    let count = den.min(count_sat);
    let factor = (max_update_factor * count / count_sat) as i32;
    crate::transform::round2(pre_prob as i32 * (256 - factor) + prob * factor, 8) as u8
}

/// `merge_probs` (section 8.4.2): update `probs` at tree node `i` from
/// child counts, returning the subtree's total count.
fn merge_probs(
    tree: &[i32],
    i: usize,
    probs: &mut [u8],
    counts: &[u32],
    count_sat: u32,
    max_update_factor: u32,
) -> u32 {
    let s = tree[i];
    let left = if s <= 0 {
        counts[(-s) as usize]
    } else {
        merge_probs(tree, s as usize, probs, counts, count_sat, max_update_factor)
    };
    let r = tree[i + 1];
    let right = if r <= 0 {
        counts[(-r) as usize]
    } else {
        merge_probs(tree, r as usize, probs, counts, count_sat, max_update_factor)
    };
    probs[i >> 1] = merge_prob(probs[i >> 1], left, right, count_sat, max_update_factor);
    left + right
}

fn adapt_prob(prob: u8, counts: &[u32; 2]) -> u8 {
    merge_prob(prob, counts[0], counts[1], COUNT_SAT, MAX_UPDATE_FACTOR)
}

fn adapt_probs(tree: &[i32], probs: &mut [u8], counts: &[u32]) {
    merge_probs(tree, 0, probs, counts, COUNT_SAT, MAX_UPDATE_FACTOR);
}

/// Coefficient probability adaptation (section 8.4.3).
pub fn adapt_coef_probs(probs: &mut FrameProbs, counts: &Counts, frame_is_intra: bool, last_was_key: bool) {
    let update_factor = if frame_is_intra {
        112
    } else if last_was_key {
        128
    } else {
        112
    };
    for t in 0..4 {
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..6 {
                    let max_l = if k == 0 { 3 } else { 6 };
                    for l in 0..max_l {
                        merge_probs(
                            &SMALL_TOKEN_TREE,
                            2,
                            &mut probs.coef_probs[t][i][j][k][l],
                            &counts.token[t][i][j][k][l],
                            24,
                            update_factor,
                        );
                        merge_probs(
                            &BINARY_TREE,
                            0,
                            &mut probs.coef_probs[t][i][j][k][l],
                            &counts.more_coefs[t][i][j][k][l],
                            24,
                            update_factor,
                        );
                    }
                }
            }
        }
    }
}

/// Non-coefficient probability adaptation (section 8.4.4).
pub fn adapt_noncoef_probs(probs: &mut FrameProbs, counts: &Counts, hdr: &FrameHeader) {
    for i in 0..IS_INTER_CONTEXTS {
        probs.is_inter_prob[i] = adapt_prob(probs.is_inter_prob[i], &counts.is_inter[i]);
    }
    for i in 0..COMP_MODE_CONTEXTS {
        probs.comp_mode_prob[i] = adapt_prob(probs.comp_mode_prob[i], &counts.comp_mode[i]);
    }
    for i in 0..REF_CONTEXTS {
        probs.comp_ref_prob[i] = adapt_prob(probs.comp_ref_prob[i], &counts.comp_ref[i]);
    }
    for i in 0..REF_CONTEXTS {
        for j in 0..2 {
            probs.single_ref_prob[i][j] =
                adapt_prob(probs.single_ref_prob[i][j], &counts.single_ref[i][j]);
        }
    }
    for i in 0..INTER_MODE_CONTEXTS {
        adapt_probs(&INTER_MODE_TREE, &mut probs.inter_mode_probs[i], &counts.inter_mode[i]);
    }
    for i in 0..BLOCK_SIZE_GROUPS {
        adapt_probs(&INTRA_MODE_TREE_ADAPT, &mut probs.y_mode_probs[i], &counts.intra_mode[i]);
    }
    for i in 0..INTRA_MODES {
        adapt_probs(&INTRA_MODE_TREE_ADAPT, &mut probs.uv_mode_probs[i], &counts.uv_mode[i]);
    }
    for i in 0..PARTITION_CONTEXTS {
        adapt_probs(&PARTITION_TREE_ADAPT, &mut probs.partition_probs[i], &counts.partition[i]);
    }
    for i in 0..SKIP_CONTEXTS {
        probs.skip_prob[i] = adapt_prob(probs.skip_prob[i], &counts.skip[i]);
    }
    if hdr.interpolation_filter == crate::header::INTERP_SWITCHABLE {
        for i in 0..INTERP_FILTER_CONTEXTS {
            adapt_probs(&INTERP_FILTER_TREE,
                &mut probs.interp_filter_probs[i],
                &counts.interp_filter[i],
            );
        }
    }
    if probs.tx_mode == TX_MODE_SELECT {
        for i in 0..TX_SIZE_CONTEXTS {
            adapt_probs(
                &TX_SIZE_8_TREE_ADAPT,
                &mut probs.tx_probs_8x8[i],
                &counts.tx_size[TX_8X8][i],
            );
            adapt_probs(
                &TX_SIZE_16_TREE_ADAPT,
                &mut probs.tx_probs_16x16[i],
                &counts.tx_size[TX_16X16][i],
            );
            adapt_probs(
                &TX_SIZE_32_TREE_ADAPT,
                &mut probs.tx_probs_32x32[i],
                &counts.tx_size[TX_32X32][i],
            );
        }
    }
    adapt_probs(&MV_JOINT_TREE, &mut probs.mv_joint_probs, &counts.mv_joint);
    for i in 0..2 {
        probs.mv_sign_prob[i] = adapt_prob(probs.mv_sign_prob[i], &counts.mv_sign[i]);
        adapt_probs(&MV_CLASS_TREE, &mut probs.mv_class_probs[i], &counts.mv_class[i]);
        probs.mv_class0_bit_prob[i] =
            adapt_prob(probs.mv_class0_bit_prob[i], &counts.mv_class0_bit[i]);
        for j in 0..MV_OFFSET_BITS {
            probs.mv_bits_prob[i][j] = adapt_prob(probs.mv_bits_prob[i][j], &counts.mv_bits[i][j]);
        }
        for j in 0..CLASS0_SIZE {
            adapt_probs(&MV_FR_TREE,
                &mut probs.mv_class0_fr_probs[i][j],
                &counts.mv_class0_fr[i][j],
            );
        }
        adapt_probs(&MV_FR_TREE, &mut probs.mv_fr_probs[i], &counts.mv_fr[i]);
        if hdr.allow_high_precision_mv {
            probs.mv_class0_hp_prob[i] =
                adapt_prob(probs.mv_class0_hp_prob[i], &counts.mv_class0_hp[i]);
            probs.mv_hp_prob[i] = adapt_prob(probs.mv_hp_prob[i], &counts.mv_hp[i]);
        }
    }
}

fn update_mv_prob(dec: &mut BoolDecoder<'_>, prob: u8) -> Result<u8> {
    if dec.read_bool(252)? == 1 {
        let mv_prob = dec.read_literal(7)?;
        Ok(((mv_prob << 1) | 1) as u8)
    } else {
        Ok(prob)
    }
}

fn diff_update_all(dec: &mut BoolDecoder<'_>, entries: &mut [u8]) -> Result<()> {
    for entry in entries.iter_mut() {
        *entry = diff_update_prob(dec, *entry)?;
    }
    Ok(())
}

fn setup_compound_reference_mode(hdr: &FrameHeader, probs: &mut FrameProbs) {
    // ref_frame_sign_bias is stored indexed by (symbolic ref - LAST_FRAME):
    // [LAST_FRAME, GOLDEN_FRAME, ALTREF_FRAME].
    let bias = |logical: i32| hdr.ref_frame_sign_bias[(logical - 1) as usize];
    if bias(1) == bias(2) {
        probs.comp_fixed_ref = 3; // ALTREF_FRAME
        probs.comp_var_ref = [1, 2];
    } else if bias(1) == bias(3) {
        probs.comp_fixed_ref = 2; // GOLDEN_FRAME
        probs.comp_var_ref = [1, 3];
    } else {
        probs.comp_fixed_ref = 1; // LAST_FRAME
        probs.comp_var_ref = [2, 3];
    }
}

fn frame_reference_mode(
    dec: &mut BoolDecoder<'_>,
    hdr: &FrameHeader,
    probs: &mut FrameProbs,
) -> Result<()> {
    let bias = |logical: i32| hdr.ref_frame_sign_bias[(logical - 1) as usize];
    let allowed = bias(2) != bias(1) || bias(3) != bias(1);
    if allowed {
        if dec.read_literal(1)? == 0 {
            probs.reference_mode = SINGLE_REFERENCE;
        } else {
            let select = dec.read_literal(1)?;
            probs.reference_mode = if select == 0 {
                COMPOUND_REFERENCE
            } else {
                REFERENCE_MODE_SELECT
            };
            setup_compound_reference_mode(hdr, probs);
        }
    } else {
        probs.reference_mode = SINGLE_REFERENCE;
    }
    Ok(())
}

fn mv_probs(dec: &mut BoolDecoder<'_>, probs: &mut FrameProbs, hdr: &FrameHeader) -> Result<()> {
    for entry in probs.mv_joint_probs.iter_mut() {
        *entry = update_mv_prob(dec, *entry)?;
    }
    for i in 0..2 {
        probs.mv_sign_prob[i] = update_mv_prob(dec, probs.mv_sign_prob[i])?;
        for j in 0..(MV_CLASSES - 1) {
            probs.mv_class_probs[i][j] = update_mv_prob(dec, probs.mv_class_probs[i][j])?;
        }
        probs.mv_class0_bit_prob[i] = update_mv_prob(dec, probs.mv_class0_bit_prob[i])?;
        for j in 0..MV_OFFSET_BITS {
            probs.mv_bits_prob[i][j] = update_mv_prob(dec, probs.mv_bits_prob[i][j])?;
        }
    }
    for i in 0..2 {
        for j in 0..CLASS0_SIZE {
            for k in 0..(MV_FR_SIZE - 1) {
                probs.mv_class0_fr_probs[i][j][k] =
                    update_mv_prob(dec, probs.mv_class0_fr_probs[i][j][k])?;
            }
        }
        for k in 0..(MV_FR_SIZE - 1) {
            probs.mv_fr_probs[i][k] = update_mv_prob(dec, probs.mv_fr_probs[i][k])?;
        }
    }
    if hdr.allow_high_precision_mv {
        for i in 0..2 {
            probs.mv_class0_hp_prob[i] = update_mv_prob(dec, probs.mv_class0_hp_prob[i])?;
            probs.mv_hp_prob[i] = update_mv_prob(dec, probs.mv_hp_prob[i])?;
        }
    }
    Ok(())
}
/// Parse a frame's compressed header from its partition
/// (`header_size_in_bytes` bytes following the uncompressed header),
/// applying its probability updates to `probs` in place (section 6.3).
pub fn parse_compressed_header(
    hdr: &FrameHeader,
    probs: &mut FrameProbs,
    partition: &[u8],
) -> Result<CompressedHeader> {
    let mut dec = BoolDecoder::new(partition)?;
    let tx_mode = read_tx_mode(&mut dec, hdr.lossless)?;
    probs.tx_mode = tx_mode;
    if tx_mode == TX_MODE_SELECT {
        tx_mode_probs(&mut dec, probs)?;
    }
    read_coef_probs(&mut dec, probs, tx_mode)?;
    read_skip_prob(&mut dec, probs)?;
    if !hdr.frame_is_intra {
        for i in 0..INTER_MODE_CONTEXTS {
            diff_update_all(&mut dec, &mut probs.inter_mode_probs[i])?;
        }
        if hdr.interpolation_filter == crate::header::INTERP_SWITCHABLE {
            for i in 0..INTERP_FILTER_CONTEXTS {
                diff_update_all(&mut dec, &mut probs.interp_filter_probs[i])?;
            }
        }
        diff_update_all(&mut dec, &mut probs.is_inter_prob)?;
        frame_reference_mode(&mut dec, hdr, probs)?;
        if probs.reference_mode == REFERENCE_MODE_SELECT {
            diff_update_all(&mut dec, &mut probs.comp_mode_prob)?;
        }
        if probs.reference_mode != COMPOUND_REFERENCE {
            for i in 0..REF_CONTEXTS {
                probs.single_ref_prob[i][0] =
                    diff_update_prob(&mut dec, probs.single_ref_prob[i][0])?;
                probs.single_ref_prob[i][1] =
                    diff_update_prob(&mut dec, probs.single_ref_prob[i][1])?;
            }
        }
        if probs.reference_mode != SINGLE_REFERENCE {
            diff_update_all(&mut dec, &mut probs.comp_ref_prob)?;
        }
        for i in 0..BLOCK_SIZE_GROUPS {
            diff_update_all(&mut dec, &mut probs.y_mode_probs[i])?;
        }
        for i in 0..PARTITION_CONTEXTS {
            diff_update_all(&mut dec, &mut probs.partition_probs[i])?;
        }
        mv_probs(&mut dec, probs, hdr)?;
    }
    dec.exit()?;
    Ok(CompressedHeader {
        tx_mode,
        bits_consumed: dec.position(),
        phantom_bits: dec.exhausted_reads,
    })
}

/// Intra-only entry point retained for callers that have not yet grown
/// inter support; inter frames are rejected by name.
pub fn parse_compressed_header_intra(
    hdr: &FrameHeader,
    probs: &mut FrameProbs,
    partition: &[u8],
) -> Result<CompressedHeader> {
    if !hdr.frame_is_intra {
        return Err(Error::Unsupported("inter compressed header"));
    }
    parse_compressed_header(hdr, probs, partition)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::{parse_frame_header, HeaderState};

    fn kf64() -> Vec<u8> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/kf64.vp9");
        std::fs::read(path).expect("read the committed oc-vp9 keyframe asset")
    }

    #[test]
    fn inv_remap_prob_matches_spec_arithmetic() {
        // delta 0 -> inv_map_table[0] = 7; prob 128 -> m = 127;
        // 7 is odd and not > 2*127, so 1 + (127 - 4) = 124.
        assert_eq!(inv_remap_prob(0, 128).unwrap(), 124);
        // delta 254 -> inv_map_table[254] = 253; 1 + (127 - 127) = 1.
        assert_eq!(inv_remap_prob(254, 128).unwrap(), 1);
        assert!(inv_remap_prob(255, 128).is_err());
    }

    #[test]
    fn parses_the_libvpx_keyframe_compressed_header() {
        let data = kf64();
        let hdr = parse_frame_header(&data, &HeaderState::default()).unwrap();
        let start = hdr.header_bits / 8;
        let end = start + hdr.header_size_in_bytes as usize;
        assert!(end <= data.len());
        let mut probs = FrameProbs::new_defaults();
        let ch = parse_compressed_header_intra(&hdr, &mut probs, &data[start..end]).unwrap();
        assert!(ch.tx_mode <= TX_MODE_SELECT);
        assert!(ch.bits_consumed <= hdr.header_size_in_bytes as usize * 8);
    }

    #[test]
    fn inter_compressed_header_is_unsupported_not_guessed() {
        let data = kf64();
        let mut hdr = parse_frame_header(&data, &HeaderState::default()).unwrap();
        hdr.frame_is_intra = false;
        let mut probs = FrameProbs::new_defaults();
        assert_eq!(
            parse_compressed_header_intra(&hdr, &mut probs, &data).err(),
            Some(Error::Unsupported("inter compressed header"))
        );
    }
}
