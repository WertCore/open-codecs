//! Per-macroblock metadata retained for prediction availability,
//! motion-vector prediction and deblocking.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MbKind {
    Intra,
    Inter,
    Skip,
}

/// Motion parameters of one 4x4 cell (shared by every cell of a partition).
#[derive(Debug, Clone, Copy)]
pub struct CellMotion {
    pub mv0: [i32; 2],
    pub mv1: [i32; 2],
    pub ref0: i8,
    pub ref1: i8,
    pub used0: bool,
    pub used1: bool,
}

impl Default for CellMotion {
    fn default() -> Self {
        CellMotion { mv0: [0, 0], mv1: [0, 0], ref0: -1, ref1: -1, used0: false, used1: false }
    }
}

#[derive(Debug, Clone)]
pub struct MbInfo {
    pub decoded: bool,
    pub slice_id: u32,
    pub kind: MbKind,
    pub skip: bool,
    pub intra: bool,
    /// Luma 4x4 intra modes per 4x4 cell (6.4.3 scan order), Intra_4x4 only.
    pub intra4_mode: [u8; 16],
    /// Luma 8x8 intra modes per 8x8 block (raster order), Intra_8x8 only.
    pub intra8_mode: [u8; 4],
    /// Intra_16x16 luma prediction mode (0..3).
    pub intra16_mode: u8,
    pub intra16_luma_cbp: bool,
    pub intra16_chroma_cbp: u8,
    /// Chroma intra prediction mode (0..3) for the MB.
    pub chroma_intra_mode: u8,
    pub qp: i32,
    /// Coded-block-pattern luma: bit per 4x4 block in raster order.
    pub cbp_luma: [bool; 16],
    /// Coded-block-pattern chroma idc: 0 none, 1 DC only, 2 AC+DC.
    pub cbp_chroma: u8,
    pub transform_8x8: bool,
    /// Transform unit id per 4x4 cell (incremented per coded 8x8/4x4 TU).
    pub tu_id: [u32; 16],
    /// Any non-zero coefficient in the cell's luma block.
    pub coeff_luma: [bool; 16],
    /// TotalCoeff of the cell's luma block (for nC derivation, 9.2.1).
    pub tc_luma: [u8; 16],
    /// Any non-zero coefficient in the chroma block covering the cell.
    pub coeff_chroma: [bool; 16],
    /// TotalCoeff of the chroma AC block per component (0 = Cb, 1 = Cr),
    /// index = chroma 4x4 block raster within the MB (for nC, 9.2.1).
    pub tc_chroma: [[u8; 4]; 2],
    pub motion: [CellMotion; 16],
    /// Partition size code for deblocking neighbours:
    /// 0 = 16x16, 1 = 16x8, 2 = 8x16, 3 = NxN (sub-partitions), 4 = intra16, 5 = intraNxN
    pub part_mode: u8,
    /// CABAC metadata for slice-level reconstruction.
    pub mb_type_raw: u8,
    pub slice_type: u8,
    pub mb_qp_delta: i32,
    pub cbp_luma_pattern: u8,
    pub sub_mb_type: [u8; 4],
    pub ref_idx: [[i8; 4]; 2],
    pub mvd: [[[[i32; 2]; 4]; 4]; 2],
    pub cbf_luma_dc: bool,
    pub cbf_luma4: [bool; 16],
    pub cbf_luma8: [bool; 4],
    pub cbf_chroma_dc: [bool; 2],
    pub cbf_chroma_ac: [[bool; 4]; 2],
}

impl Default for MbInfo {
    fn default() -> Self {
        MbInfo {
            decoded: false,
            slice_id: u32::MAX,
            kind: MbKind::Intra,
            skip: false,
            intra: true,
            intra4_mode: [2; 16],
            intra8_mode: [2; 4],
            intra16_mode: 0,
            intra16_luma_cbp: false,
            intra16_chroma_cbp: 0,
            chroma_intra_mode: 0,
            qp: 26,
            cbp_luma: [false; 16],
            cbp_chroma: 0,
            transform_8x8: false,
            tu_id: [0; 16],
            coeff_luma: [false; 16],
            tc_luma: [0; 16],
            coeff_chroma: [false; 16],
            tc_chroma: [[0; 4]; 2],
            motion: [CellMotion::default(); 16],
            part_mode: 5,
            mb_type_raw: 0,
            slice_type: 2,
            mb_qp_delta: 0,
            cbp_luma_pattern: 0,
            sub_mb_type: [0; 4],
            ref_idx: [[-1; 4]; 2],
            mvd: [[[[0; 2]; 4]; 4]; 2],
            cbf_luma_dc: false,
            cbf_luma4: [false; 16],
            cbf_luma8: [false; 4],
            cbf_chroma_dc: [false; 2],
            cbf_chroma_ac: [[false; 4]; 2],
        }
    }
}

pub const PART_16X16: u8 = 0;
pub const PART_16X8: u8 = 1;
pub const PART_8X16: u8 = 2;
pub const PART_NXN: u8 = 3;
pub const PART_INTRA16: u8 = 4;
pub const PART_INTRA_NXN: u8 = 5;
pub const PART_INTRA8X8: u8 = 6;
