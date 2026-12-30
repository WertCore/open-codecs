//! Macroblock state that outlives the macroblock.
//!
//! [`MbInfo`] is what deblocking and the entropy coder's context selection
//! ask about a neighbour, [`Motion`] what motion prediction, deblocking and
//! the direct modes of later pictures need. What only the next macroblocks
//! to the right and below need is in [`EdgeCtx`], one per column and one for
//! the left neighbour.
//!
//! 4x4 block arrays are raster order inside the macroblock
//! (index = y4 * 4 + x4); 8x8 arrays are raster order of the four
//! 8x8 quadrants.

/// Bits of [`MbInfo::flags`].
pub mod flag {
    pub const INTRA: u16 = 1;
    pub const PCM: u16 = 2;
    /// P_Skip or B_Skip.
    pub const SKIP: u16 = 4;
    pub const INTRA16: u16 = 8;
    /// Intra_4x4 or Intra_8x8 (mb_type I_NxN).
    pub const INTRA_NXN: u16 = 16;
    /// B_Skip or B_Direct_16x16.
    pub const DIRECT16: u16 = 32;
    pub const TRANSFORM8: u16 = 64;
    /// Set in every decoded macroblock, so that the flags of an unavailable
    /// neighbour are 0.
    pub const AVAILABLE: u16 = 128;
    /// The whole macroblock has one motion.
    pub const UNIFORM: u16 = 256;
    /// No motion changes inside an 8x8 quadrant.
    pub const WHOLE_8X8: u16 = 512;
}

#[derive(Debug, Clone, Copy)]
pub struct MbInfo {
    /// Slice number inside the picture; `u32::MAX` while not decoded.
    pub slice: u32,
    pub flags: u16,
    /// Blocks with a non-zero luma coefficient, one bit per 4x4 block (all
    /// four of an 8x8 transform), for the deblocking bS = 2 test.
    pub nonzero: u16,
    /// coded_block_pattern: luma bits 0..3, chroma in bits 4..5. All set
    /// for I_PCM, which is how context selection treats it.
    pub cbp: u8,
    /// QPY (0 for I_PCM) and QPC for Cb / Cr.
    pub qp: i8,
    pub qpc: [i8; 2],
    pub chroma_pred_mode: u8,
    /// CABAC coded_block_flag of the DC blocks: bit 0 luma, 1 Cb, 2 Cr.
    pub cbf_dc: u8,
}

impl MbInfo {
    pub const NONE: MbInfo = MbInfo {
        slice: u32::MAX,
        flags: 0,
        nonzero: 0,
        cbp: 0,
        qp: 0,
        qpc: [0; 2],
        chroma_pred_mode: 0,
        cbf_dc: 0,
    };

    #[inline]
    pub fn decoded(&self) -> bool {
        self.slice != u32::MAX
    }

    #[inline]
    pub fn is(&self, flags: u16) -> bool {
        self.flags & flags != 0
    }
}

/// A motion vector in quarter samples: horizontal, vertical.
pub type Mv = [i16; 2];

/// Motion of one macroblock. Vectors of an unused list are zero.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct Motion {
    pub mv: [[Mv; 16]; 2],
    /// refIdxLX per 8x8 (-1 when list X is not used, as in intra
    /// macroblocks).
    pub ref_idx: [[i8; 4]; 2],
    /// Identity of the referenced picture per 8x8 and list.
    pub ref_pic: [[u8; 4]; 2],
}

/// [`Motion::ref_pic`] of an unused list.
pub const NO_PIC: u8 = u8::MAX;

impl Motion {
    pub const INTRA: Motion = Motion {
        mv: [[[0; 2]; 16]; 2],
        ref_idx: [[-1; 4]; 2],
        ref_pic: [[NO_PIC; 4]; 2],
    };

    #[inline]
    pub fn is_intra(&self) -> bool {
        self.ref_idx[0][0] < 0 && self.ref_idx[1][0] < 0
    }
}

/// The side of a macroblock facing the next one: its bottom blocks from left
/// to right, or its right ones from top to bottom.
#[derive(Debug, Clone, Copy)]
pub struct EdgeCtx {
    /// Luma TotalCoeff (CAVLC) or coded_block_flag (CABAC) per 4x4 block.
    pub nz: [u8; 4],
    /// The same for chroma AC, per component.
    pub nz_c: [[u8; 2]; 2],
    /// Intra4x4PredMode; 2 where another prediction applies.
    pub modes: [i8; 4],
    /// CABAC absolute mvd per list (0 where not coded), saturated.
    pub mvd: [[[u8; 2]; 4]; 2],
    /// CABAC ref_idx condTermFlag per list and 8x8: list used, not direct
    /// and ref_idx > 0.
    pub ref_gt0: [[u8; 2]; 2],
}

impl EdgeCtx {
    pub const NONE: EdgeCtx = EdgeCtx {
        nz: [0; 4],
        nz_c: [[0; 2]; 2],
        modes: [2; 4],
        mvd: [[[0; 2]; 4]; 2],
        ref_gt0: [[0; 2]; 2],
    };
}

/// 8x8 quadrant (raster) containing 4x4 block `b4` (raster).
#[inline]
pub fn quad_of(b4: usize) -> usize {
    (b4 / 8) * 2 + (b4 % 4) / 2
}

/// Raster 4x4 index of z-order (luma4x4BlkIdx) block `z`. The mapping is
/// its own inverse.
pub const ZORDER_TO_RASTER: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zorder_is_an_involution() {
        for z in 0..16 {
            assert_eq!(ZORDER_TO_RASTER[ZORDER_TO_RASTER[z]], z);
        }
        assert_eq!(quad_of(ZORDER_TO_RASTER[7]), 1);
        assert_eq!(quad_of(ZORDER_TO_RASTER[11]), 2);
    }
}
