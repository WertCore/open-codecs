//! Per-macroblock state kept for the whole picture: everything later
//! macroblocks need for neighbour-dependent parsing (CAVLC nC, CABAC
//! context selection), prediction (intra modes, motion vectors) and
//! deblocking, and everything a later picture needs for direct-mode
//! collocated motion.
//!
//! 4x4 block arrays are raster order inside the macroblock
//! (index = y4 * 4 + x4); 8x8 arrays are raster order of the four
//! 8x8 quadrants.

#[derive(Debug, Clone, Copy)]
pub struct MbInfo {
    /// Slice number inside the picture; `u32::MAX` while not decoded.
    pub slice: u32,
    pub intra: bool,
    pub pcm: bool,
    /// P_Skip or B_Skip.
    pub skip: bool,
    pub intra16: bool,
    /// Intra_4x4 or Intra_8x8 (mb_type I_NxN).
    pub intra_nxn: bool,
    /// B_Skip or B_Direct_16x16.
    pub direct16: bool,
    pub transform8: bool,
    /// coded_block_pattern: luma bits 0..3, chroma in bits 4..5.
    pub cbp: u8,
    /// QPY (0 for I_PCM) and QPC for Cb / Cr.
    pub qp: i8,
    pub qpc: [i8; 2],
    /// Intra4x4PredMode per 4x4 block (Intra8x8 modes replicated over
    /// the block's four 4x4 cells).
    pub intra_modes: [u8; 16],
    pub chroma_pred_mode: u8,
    /// Luma TotalCoeff (CAVLC) / coded_block_flag (CABAC) per 4x4 block.
    pub nz: [u8; 16],
    /// Chroma AC TotalCoeff / coded_block_flag per component and block.
    pub nz_c: [[u8; 4]; 2],
    /// CABAC coded_block_flag of the DC blocks: bit 0 luma, 1 Cb, 2 Cr.
    pub cbf_dc: u8,
    /// Any non-zero luma coefficient per 4x4 (8x8-wide when transform8),
    /// for the deblocking bS = 2 test.
    pub nonzero: [bool; 16],
    pub mv: [[[i32; 2]; 16]; 2],
    /// refIdxLX per 8x8 (-1 when list X is not used).
    pub ref_idx: [[i8; 4]; 2],
    /// Identity of the referenced picture per 8x8 and list (-1: none).
    pub ref_pic: [[i32; 4]; 2],
    /// CABAC ref_idx condTermFlag per 8x8: list used, not direct, ref_idx > 0.
    pub ref_gt0: [[bool; 4]; 2],
    /// CABAC absolute mvd per 4x4 (0 where not coded), saturated.
    pub mvd: [[[u8; 2]; 16]; 2],
}

impl Default for MbInfo {
    fn default() -> Self {
        MbInfo {
            slice: u32::MAX,
            intra: false,
            pcm: false,
            skip: false,
            intra16: false,
            intra_nxn: false,
            direct16: false,
            transform8: false,
            cbp: 0,
            qp: 0,
            qpc: [0, 0],
            intra_modes: [2; 16],
            chroma_pred_mode: 0,
            nz: [0; 16],
            nz_c: [[0; 4]; 2],
            cbf_dc: 0,
            nonzero: [false; 16],
            mv: [[[0; 2]; 16]; 2],
            ref_idx: [[-1; 4]; 2],
            ref_pic: [[-1; 4]; 2],
            ref_gt0: [[false; 4]; 2],
            mvd: [[[0; 2]; 16]; 2],
        }
    }
}

impl MbInfo {
    pub fn decoded(&self) -> bool {
        self.slice != u32::MAX
    }
}

/// 8x8 quadrant (raster) containing 4x4 block `b4` (raster).
#[inline]
pub fn quad_of(b4: usize) -> usize {
    (b4 / 8) * 2 + (b4 % 4) / 2
}

/// Raster 4x4 index of z-order (luma4x4BlkIdx) block `z`.
pub const ZORDER_TO_RASTER: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];
/// z-order (luma4x4BlkIdx) of raster 4x4 block.
pub const RASTER_TO_ZORDER: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zorder_tables_are_inverse() {
        for z in 0..16 {
            assert_eq!(RASTER_TO_ZORDER[ZORDER_TO_RASTER[z]], z);
        }
        assert_eq!(quad_of(ZORDER_TO_RASTER[7]), 1);
        assert_eq!(quad_of(ZORDER_TO_RASTER[11]), 2);
    }
}
