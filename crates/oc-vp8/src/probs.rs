//! Entropy probability state (RFC 6386 sections 9.9, 13.4, 16.1,
//! 17.2).
//!
//! Probabilities are constant during macroblock decoding (tree reads
//! do not adapt them, section 8.1); they change only through the
//! header updates of section 19.2. The coefficient/MV/mode sets are
//! reset to their defaults on every keyframe and otherwise persist
//! across frames, subject to the `refresh_entropy` save/restore rule
//! (section 19.2 / reference `dixie.c`): updates made in a frame with
//! `refresh_entropy == 0` apply to that frame only.

use crate::spec_tables::DEFAULT_COEFF_PROBS;
use crate::tables::{DEFAULT_MV_CONTEXT, DEFAULT_UV_PROB, DEFAULT_YMODE_PROB};

/// Coefficient block types (third index of `coeff_probs`, RFC 6386
/// section 13.3): 0 = Y after Y2 (from coefficient 1), 1 = Y2,
/// 2 = U/V, 3 = Y without Y2 (from coefficient 0).
pub const BT_Y_AC: usize = 0;
pub const BT_Y2: usize = 1;
pub const BT_UV: usize = 2;
pub const BT_Y_NOY2: usize = 3;

#[derive(Clone, Debug)]
pub struct EntropyState {
    /// [block type][band][context][tree node], 11 nodes per token tree.
    pub coeff_probs: [[[[u8; 11]; 3]; 8]; 4],
    /// Interframe luma mode probabilities (section 16.1 defaults).
    pub y_mode_probs: [u8; 4],
    /// Interframe chroma mode probabilities (section 16.1 defaults).
    pub uv_mode_probs: [u8; 3],
    /// MV component probabilities [row, col][19] (section 17.2).
    pub mv_probs: [[u8; 19]; 2],
    /// Probability of an intra macroblock (interframes).
    pub prob_inter: u8,
    /// Probability of selecting the last frame (interframes).
    pub prob_last: u8,
    /// Probability of selecting golden over altref (interframes).
    pub prob_gf: u8,
    /// Whether coefficient skipping is enabled for this frame.
    pub coeff_skip_enabled: bool,
    /// Probability that a macroblock is *not* skipped.
    pub coeff_skip_prob: u8,
}

impl EntropyState {
    /// The default set installed at every keyframe.
    pub fn defaults() -> Self {
        EntropyState {
            coeff_probs: DEFAULT_COEFF_PROBS,
            y_mode_probs: DEFAULT_YMODE_PROB,
            uv_mode_probs: DEFAULT_UV_PROB,
            mv_probs: DEFAULT_MV_CONTEXT,
            prob_inter: 128,
            prob_last: 128,
            prob_gf: 128,
            coeff_skip_enabled: false,
            coeff_skip_prob: 128,
        }
    }
}

impl Default for EntropyState {
    fn default() -> Self {
        Self::defaults()
    }
}
