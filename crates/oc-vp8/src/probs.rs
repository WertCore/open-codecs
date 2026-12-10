//! Frame probability state (RFC 6386 section 12 probability tables and
//! the adaptation rules of section 9.2). All probabilities default to
//! 128 (an even split) and adapt as symbols are decoded; the compressed
//! header may replace individual entries with literal values.

/// Coefficient block types used to index `coef_probs`.
pub const BT_Y2DC: usize = 0;
pub const BT_YAC: usize = 1;
pub const BT_UVAC: usize = 2;
pub const BT_UVDC: usize = 3;

#[derive(Clone, Debug)]
pub struct FrameProbs {
    pub kf_y_mode_prob: [[u8; 9]; 4],
    pub kf_uv_mode_prob: [[u8; 7]; 3],
    pub y_mode_prob: [[u8; 19]; 4],
    pub uv_mode_prob: [[u8; 7]; 3],
    /// Inter macroblock mode tree probabilities (by tree node index).
    pub mb_mode_prob: [u8; 17],
    /// Reference-frame selection tree probabilities.
    pub ref_frame_prob: [u8; 5],
    /// Motion-vector mode selection probabilities, per component (x, y).
    pub mv_prob: [[u8; 9]; 2],
    /// Near/far candidate selection: [near/far][tree node].
    pub mv_short_prob: [[u8; 7]; 2],
    /// MV magnitude-category probabilities, per context.
    pub mvmag_prob: [[u8; 21]; 3],
    /// MV sign probabilities, per component.
    pub mvsign_prob: [u8; 2],
    /// Probability that a macroblock is *not* skipped.
    pub prob_skip_false: u8,
    /// Segmentation map probabilities by context.
    pub segment_id_prob: [u8; 4],
    /// The probability set carried across frames (refreshed per spec rules).
    pub coef_probs: [[[[u8; 11]; 3]; 8]; 4],
}

impl FrameProbs {
    pub fn new() -> Self {
        FrameProbs {
            kf_y_mode_prob: [[128; 9]; 4],
            kf_uv_mode_prob: [[128; 7]; 3],
            y_mode_prob: [[128; 19]; 4],
            uv_mode_prob: [[128; 7]; 3],
            mb_mode_prob: [128; 17],
            ref_frame_prob: [128; 5],
            mv_prob: [[128; 9]; 2],
            mv_short_prob: [[128; 7]; 2],
            mvmag_prob: [[128; 21]; 3],
            mvsign_prob: [128; 2],
            prob_skip_false: 128,
            segment_id_prob: [128; 4],
            coef_probs: [[[[128; 11]; 3]; 8]; 4],
        }
    }
}

impl Default for FrameProbs {
    fn default() -> Self {
        Self::new()
    }
}
