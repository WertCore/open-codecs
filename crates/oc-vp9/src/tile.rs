//! Tile decoding (spec section 6.4): partitions, blocks, mode info,
//! residual coefficient decoding and reconstruction.
//!
//! Intra frames are fully decoded here. Inter mode info and motion
//! compensation arrive with the inter milestone; until then inter
//! blocks are rejected by name at the mode-info stage.

use crate::bitreader::BoolDecoder;
use crate::compressed::{FrameProbs, TX_MODE_SELECT};
use crate::error::{Error, Result};
use crate::header::FrameHeader;
use crate::predict::{predict_intra, DC_PRED};
use crate::probs::*;
use crate::probs2::*;
use crate::tables::*;
use crate::transform::inverse_transform_2d;

/// Symbolic `ref_frame` slot values (section 7.4.5 table).
pub const INTRA_FRAME: i32 = 0;
pub const LAST_FRAME: i32 = 1;
pub const GOLDEN_FRAME: i32 = 2;
pub const ALTREF_FRAME: i32 = 3;
/// `ref_frame[1]` value for single prediction.
pub const NONE_REF: i32 = 0;

pub const PARTITION_NONE: i32 = 0;
pub const PARTITION_HORZ: i32 = 1;
pub const PARTITION_VERT: i32 = 2;
pub const PARTITION_SPLIT: i32 = 3;

const SEG_LVL_ALT_Q: usize = 0;
const SEG_LVL_SKIP: usize = 3;

const MAX_TXSIZE_LOOKUP: [usize; 13] = [
    TX_4X4, TX_4X4, TX_4X4, TX_8X8, TX_8X8, TX_8X8, TX_16X16, TX_16X16, TX_16X16, TX_32X32,
    TX_32X32, TX_32X32, TX_32X32,
];

const PARTITION_TREE: [i32; 6] = [-0, 2, -1, 4, -2, -3];
const COLS_PARTITION_TREE: [i32; 2] = [-1, -3];
const ROWS_PARTITION_TREE: [i32; 2] = [-2, -3];
const BINARY_TREE: [i32; 2] = [0, -1];
const SEGMENT_TREE: [i32; 14] = [2, 4, 6, 8, 10, 12, 0, -1, -2, -3, -4, -5, -6, -7];
const INTRA_MODE_TREE: [i32; 18] = [
    -0, 2, -9, 4, -1, 6, 8, 12, -2, 10, -4, -5, -3, 14, -8, 16, -6, -7,
];
const TX_SIZE_8_TREE: [i32; 2] = [-0, -1];
const TX_SIZE_16_TREE: [i32; 4] = [-0, 2, -1, -2];
const TX_SIZE_32_TREE: [i32; 6] = [-0, 2, -1, 4, -2, -3];
const TOKEN_TREE: [i32; 20] = [
    -0, 2, -1, 4, 6, 10, -2, 8, -3, -4, 12, 14, -5, -6, 16, 18, -7, -8, -9, -10,
];

fn tree_decode<F: FnMut(i32) -> Result<u32>>(
    dec: &mut BoolDecoder<'_>,
    tree: &[i32],
    mut prob: F,
) -> Result<i32> {
    let mut n: i32 = 0;
    loop {
        let p = prob(n >> 1)?;
        let bit = dec.read_bool(p)? as i32;
        n = tree[(n + bit) as usize];
        if n <= 0 {
            return Ok(-n);
        }
    }
}

fn pareto(node: i32, prob: u8) -> u32 {
    if node < 2 {
        return prob as u32;
    }
    let x = ((prob as i32 - 1) / 2) as usize;
    let table = &PARETO_TABLE[x];
    let v = table[(node - 2) as usize] as u32;
    if prob & 1 != 0 {
        v
    } else {
        (v + PARETO_TABLE[x + 1][(node - 2) as usize] as u32) >> 1
    }
}

pub struct TileDecoder<'a> {
    hdr: &'a FrameHeader,
    probs: &'a mut FrameProbs,
    /// Working planes at MI-padded dimensions, i32 samples.
    pub planes: [Vec<i32>; 3],
    pub plane_w: [usize; 3],
    pub plane_h: [usize; 3],
    mi_cols: usize,
    mi_rows: usize,
    above_partition: Vec<u8>,
    left_partition: Vec<u8>,
    above_nonzero: [Vec<u8>; 3],
    left_nonzero: [Vec<u8>; 3],
    above_seg_pred: Vec<u8>,
    left_seg_pred: Vec<u8>,
    pub skips: Vec<u8>,
    pub tx_sizes: Vec<u8>,
    pub mi_sizes: Vec<u8>,
    pub y_modes: Vec<u8>,
    pub segment_ids: Vec<u8>,
    pub ref_frames: Vec<[i32; 2]>,
    sub_modes: Vec<[u8; 4]>,
    tile_col_start: usize,
    mi_row: usize,
    mi_col: usize,
    mi_size: usize,
    avail_u: bool,
    avail_l: bool,
    segment_id: u8,
    skip: bool,
    tx_size: usize,
    y_mode: u8,
    uv_mode: u8,
    sub_modes_cur: [u8; 4],
    ref_frame: [i32; 2],
    is_inter: bool,
    tokens: [i32; 1024],
    token_cache: [u8; 1024],
    eob_total: i32,
}

impl<'a> TileDecoder<'a> {
    pub fn new(hdr: &'a FrameHeader, probs: &'a mut FrameProbs) -> Self {
        let mi_cols = hdr.mi_cols as usize;
        let mi_rows = hdr.mi_rows as usize;
        let mut plane_w = [0usize; 3];
        let mut plane_h = [0usize; 3];
        let mut planes: [Vec<i32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for plane in 0..3 {
            let (subx, suby) = plane_subsampling(hdr, plane);
            plane_w[plane] = (mi_cols * 8) >> subx;
            plane_h[plane] = (mi_rows * 8) >> suby;
            planes[plane] = vec![0; plane_w[plane] * plane_h[plane]];
        }
        let sb64_cols = hdr.sb64_cols as usize;
        let sb64_rows = hdr.sb64_rows as usize;
        TileDecoder {
            hdr,
            probs,
            planes,
            plane_w,
            plane_h,
            mi_cols,
            mi_rows,
            above_partition: vec![0; sb64_cols * 8 + 16],
            left_partition: vec![0; sb64_rows * 8 + 16],
            above_nonzero: [
                vec![0; mi_cols * 2 + 16],
                vec![0; mi_cols * 2 + 16],
                vec![0; mi_cols * 2 + 16],
            ],
            left_nonzero: [
                vec![0; mi_rows * 2 + 16],
                vec![0; mi_rows * 2 + 16],
                vec![0; mi_rows * 2 + 16],
            ],
            above_seg_pred: vec![0; mi_cols + 16],
            left_seg_pred: vec![0; mi_rows + 16],
            skips: vec![0; mi_cols * mi_rows],
            tx_sizes: vec![0; mi_cols * mi_rows],
            mi_sizes: vec![0; mi_cols * mi_rows],
            y_modes: vec![0; mi_cols * mi_rows],
            segment_ids: vec![0; mi_cols * mi_rows],
            ref_frames: vec![[INTRA_FRAME, NONE_REF]; mi_cols * mi_rows],
            sub_modes: vec![[0; 4]; mi_cols * mi_rows],
            tile_col_start: 0,
            mi_row: 0,
            mi_col: 0,
            mi_size: BLOCK_8X8,
            avail_u: false,
            avail_l: false,
            segment_id: 0,
            skip: false,
            tx_size: TX_4X4,
            y_mode: DC_PRED,
            uv_mode: DC_PRED,
            sub_modes_cur: [DC_PRED; 4],
            ref_frame: [INTRA_FRAME, NONE_REF],
            is_inter: false,
            tokens: [0; 1024],
            token_cache: [0; 1024],
            eob_total: 0,
        }
    }

    pub fn decode_tiles(&mut self, data: &[u8]) -> Result<()> {
        let tile_cols = 1usize << self.hdr.tile_cols_log2;
        let tile_rows = 1usize << self.hdr.tile_rows_log2;
        self.clear_above_context();
        let mut rest = data;
        for tile_row in 0..tile_rows {
            for tile_col in 0..tile_cols {
                let last = tile_row == tile_rows - 1 && tile_col == tile_cols - 1;
                let tile_size = if last {
                    rest.len()
                } else {
                    if rest.len() < 4 {
                        return Err(Error::UnexpectedEof);
                    }
                    let size = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]) as usize;
                    rest = &rest[4..];
                    size
                };
                if tile_size > rest.len() {
                    return Err(Error::Invalid("tile partition overruns the frame"));
                }
                let row_start = get_tile_offset(tile_row, self.mi_rows, self.hdr.tile_rows_log2 as u32);
                let row_end = get_tile_offset(tile_row + 1, self.mi_rows, self.hdr.tile_rows_log2 as u32);
                let col_start = get_tile_offset(tile_col, self.mi_cols, self.hdr.tile_cols_log2 as u32);
                let col_end = get_tile_offset(tile_col + 1, self.mi_cols, self.hdr.tile_cols_log2 as u32);
                self.tile_col_start = col_start;
                let mut dec = BoolDecoder::new(&rest[..tile_size])?;
                self.decode_tile(&mut dec, row_start, row_end, col_start, col_end)?;
                dec.exit()?;
                rest = &rest[tile_size..];
            }
        }
        Ok(())
    }

    fn clear_above_context(&mut self) {
        for arr in self.above_nonzero.iter_mut() {
            arr.fill(0);
        }
        self.above_partition.fill(0);
        self.above_seg_pred.fill(0);
    }

    fn clear_left_context(&mut self) {
        for arr in self.left_nonzero.iter_mut() {
            arr.fill(0);
        }
        self.left_partition.fill(0);
        self.left_seg_pred.fill(0);
    }

    fn decode_tile(
        &mut self,
        dec: &mut BoolDecoder<'_>,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    ) -> Result<()> {
        let mut r = row_start;
        while r < row_end {
            self.clear_left_context();
            let mut c = col_start;
            while c < col_end {
                self.decode_partition(dec, r, c, BLOCK_64X64)?;
                c += 8;
            }
            r += 8;
        }
        Ok(())
    }

    fn partition_ctx(&self, r: usize, c: usize, bsize: usize) -> usize {
        let bsl = MI_WIDTH_LOG2_LOOKUP[bsize];
        let boffset = MI_WIDTH_LOG2_LOOKUP[BLOCK_64X64] - bsl;
        let num8x8 = NUM_8X8_BLOCKS_WIDE_LOOKUP[bsize];
        let mut above = 0u8;
        let mut left = 0u8;
        for i in 0..num8x8 {
            above |= self.above_partition[c + i];
            left |= self.left_partition[r + i];
        }
        let above_bit = ((above >> boffset) & 1) as usize;
        let left_bit = ((left >> boffset) & 1) as usize;
        bsl * 4 + left_bit * 2 + above_bit
    }

    fn decode_partition(
        &mut self,
        dec: &mut BoolDecoder<'_>,
        r: usize,
        c: usize,
        bsize: usize,
    ) -> Result<()> {
        if r >= self.mi_rows || c >= self.mi_cols {
            return Ok(());
        }
        let num8x8 = NUM_8X8_BLOCKS_WIDE_LOOKUP[bsize];
        let half = num8x8 >> 1;
        let has_rows = r + half < self.mi_rows;
        let has_cols = c + half < self.mi_cols;
        let partition = if has_rows && has_cols {
            let ctx = self.partition_ctx(r, c, bsize);
            if self.hdr.frame_is_intra {
                tree_decode(dec, &PARTITION_TREE, |node| {
                    Ok(KF_PARTITION_PROBS[ctx][node as usize] as u32)
                })?
            } else {
                tree_decode(dec, &PARTITION_TREE, |node| {
                    Ok(self.probs.partition_probs[ctx][node as usize] as u32)
                })?
            }
        } else if has_cols {
            let ctx = self.partition_ctx(r, c, bsize);
            if self.hdr.frame_is_intra {
                tree_decode(dec, &COLS_PARTITION_TREE, |_| Ok(KF_PARTITION_PROBS[ctx][1] as u32))?
            } else {
                tree_decode(dec, &COLS_PARTITION_TREE, |_| {
                    Ok(self.probs.partition_probs[ctx][1] as u32)
                })?
            }
        } else if has_rows {
            let ctx = self.partition_ctx(r, c, bsize);
            if self.hdr.frame_is_intra {
                tree_decode(dec, &ROWS_PARTITION_TREE, |_| Ok(KF_PARTITION_PROBS[ctx][2] as u32))?
            } else {
                tree_decode(dec, &ROWS_PARTITION_TREE, |_| {
                    Ok(self.probs.partition_probs[ctx][2] as u32)
                })?
            }
        } else {
            PARTITION_SPLIT
        };
        let subsize = SUBSIZE_LOOKUP[partition as usize][bsize];
        if subsize < BLOCK_8X8 || partition == PARTITION_NONE {
            self.decode_block(dec, r, c, subsize)?;
        } else if partition == PARTITION_HORZ {
            self.decode_block(dec, r, c, subsize)?;
            if has_rows {
                self.decode_block(dec, r + half, c, subsize)?;
            }
        } else if partition == PARTITION_VERT {
            self.decode_block(dec, r, c, subsize)?;
            if has_cols {
                self.decode_block(dec, r, c + half, subsize)?;
            }
        } else {
            self.decode_partition(dec, r, c, subsize)?;
            self.decode_partition(dec, r, c + half, subsize)?;
            self.decode_partition(dec, r + half, c, subsize)?;
            self.decode_partition(dec, r + half, c + half, subsize)?;
        }
        if bsize == BLOCK_8X8 || partition != PARTITION_SPLIT {
            for i in 0..num8x8 {
                self.above_partition[c + i] = 15 >> B_WIDTH_LOG2_LOOKUP[subsize];
                self.left_partition[r + i] = 15 >> B_HEIGHT_LOG2_LOOKUP[subsize];
            }
        }
        Ok(())
    }

    fn seg_feature_active(&self, feature: usize) -> bool {
        self.hdr.segmentation.enabled
            && self.hdr.segmentation.feature_enabled[self.segment_id as usize][feature]
    }

    fn idx(&self, r: usize, c: usize) -> usize {
        r * self.mi_cols + c
    }

    fn decode_block(
        &mut self,
        dec: &mut BoolDecoder<'_>,
        r: usize,
        c: usize,
        subsize: usize,
    ) -> Result<()> {
        self.mi_row = r;
        self.mi_col = c;
        self.mi_size = subsize;
        self.avail_u = r > 0;
        self.avail_l = c > self.tile_col_start;
        self.mode_info_intra(dec)?;
        self.eob_total = 0;
        self.residual(dec)?;
        let wide = NUM_8X8_BLOCKS_WIDE_LOOKUP[subsize];
        let high = NUM_8X8_BLOCKS_HIGH_LOOKUP[subsize];
        for y in 0..high {
            for x in 0..wide {
                let (rr, cc) = (r + y, c + x);
                if rr < self.mi_rows && cc < self.mi_cols {
                    let i = self.idx(rr, cc);
                    self.skips[i] = self.skip as u8;
                    self.tx_sizes[i] = self.tx_size as u8;
                    self.mi_sizes[i] = subsize as u8;
                    self.y_modes[i] = self.y_mode;
                    self.segment_ids[i] = self.segment_id;
                    self.ref_frames[i] = self.ref_frame;
                    self.sub_modes[i] = self.sub_modes_cur;
                }
            }
        }
        Ok(())
    }

    fn default_intra_mode(
        &self,
        dec: &mut BoolDecoder<'_>,
        above_mode: u8,
        left_mode: u8,
    ) -> Result<u8> {
        Ok(tree_decode(dec, &INTRA_MODE_TREE, |node| {
            Ok(KF_Y_MODE_PROBS[above_mode as usize][left_mode as usize][node as usize] as u32)
        })? as u8)
    }

    fn mode_info_intra(&mut self, dec: &mut BoolDecoder<'_>) -> Result<()> {
        // intra_segment_id
        self.segment_id =
            if self.hdr.segmentation.enabled && self.hdr.segmentation.update_map {
                let tree_probs = self.hdr.segmentation.tree_probs;
                tree_decode(dec, &SEGMENT_TREE, |node| Ok(tree_probs[node as usize] as u32))?
                    as u8
            } else {
                0
            };
        // read_skip
        self.skip = if self.seg_feature_active(SEG_LVL_SKIP) {
            true
        } else {
            let mut ctx = 0usize;
            if self.avail_u {
                ctx += self.skips[self.idx(self.mi_row - 1, self.mi_col)] as usize;
            }
            if self.avail_l {
                ctx += self.skips[self.idx(self.mi_row, self.mi_col - 1)] as usize;
            }
            let skip_prob = self.probs.skip_prob[ctx];
            tree_decode(dec, &BINARY_TREE, |_| Ok(skip_prob as u32))? != 0
        };
        // read_tx_size(true)
        self.tx_size = self.read_tx_size(dec, true)?;
        self.ref_frame = [INTRA_FRAME, NONE_REF];
        self.is_inter = false;
        if self.mi_size >= BLOCK_8X8 {
            let above_mode = if self.avail_u {
                self.sub_modes[self.idx(self.mi_row - 1, self.mi_col)][2]
            } else {
                DC_PRED
            };
            let left_mode = if self.avail_l {
                self.sub_modes[self.idx(self.mi_row, self.mi_col - 1)][1]
            } else {
                DC_PRED
            };
            self.y_mode = self.default_intra_mode(dec, above_mode, left_mode)?;
            self.sub_modes_cur = [self.y_mode; 4];
        } else {
            let num4x4w = NUM_4X4_BLOCKS_WIDE_LOOKUP[self.mi_size];
            let num4x4h = NUM_4X4_BLOCKS_HIGH_LOOKUP[self.mi_size];
            let mut idy = 0;
            while idy < 2 {
                let mut idx = 0;
                while idx < 2 {
                    let above_mode = if idy > 0 {
                        self.sub_modes_cur[idx]
                    } else if self.avail_u {
                        self.sub_modes[self.idx(self.mi_row - 1, self.mi_col)][2 + idx]
                    } else {
                        DC_PRED
                    };
                    let left_mode = if idx > 0 {
                        self.sub_modes_cur[idy * 2]
                    } else if self.avail_l {
                        self.sub_modes[self.idx(self.mi_row, self.mi_col - 1)][1 + idy * 2]
                    } else {
                        DC_PRED
                    };
                    let mode = self.default_intra_mode(dec, above_mode, left_mode)?;
                    for y2 in 0..num4x4h {
                        for x2 in 0..num4x4w {
                            self.sub_modes_cur[(idy + y2) * 2 + idx + x2] = mode;
                        }
                    }
                    self.y_mode = mode;
                    idx += num4x4w;
                }
                idy += num4x4h;
            }
        }
        // default_uv_mode
        let y_mode = self.y_mode;
        self.uv_mode = tree_decode(dec, &INTRA_MODE_TREE, |node| {
            Ok(KF_UV_MODE_PROBS[y_mode as usize][node as usize] as u32)
        })? as u8;
        Ok(())
    }

    fn read_tx_size(&self, dec: &mut BoolDecoder<'_>, allow_select: bool) -> Result<usize> {
        let max_tx = MAX_TXSIZE_LOOKUP[self.mi_size];
        if allow_select
            && self.probs.tx_mode == TX_MODE_SELECT
            && self.mi_size >= BLOCK_8X8
        {
            let mut above = max_tx;
            let mut left = max_tx;
            if self.avail_u
                && self.skips[self.idx(self.mi_row - 1, self.mi_col)] == 0
            {
                above = self.tx_sizes[self.idx(self.mi_row - 1, self.mi_col)] as usize;
            }
            if self.avail_l
                && self.skips[self.idx(self.mi_row, self.mi_col - 1)] == 0
            {
                left = self.tx_sizes[self.idx(self.mi_row, self.mi_col - 1)] as usize;
            }
            if !self.avail_l {
                left = above;
            }
            if !self.avail_u {
                above = left;
            }
            let ctx = usize::from(above + left > max_tx);
            let probs = &self.probs;
            let value = match max_tx {
                TX_8X8 => tree_decode(dec, &TX_SIZE_8_TREE, |node| {
                    Ok(probs.tx_probs_8x8[ctx][node as usize] as u32)
                })?,
                TX_16X16 => tree_decode(dec, &TX_SIZE_16_TREE, |node| {
                    Ok(probs.tx_probs_16x16[ctx][node as usize] as u32)
                })?,
                _ => tree_decode(dec, &TX_SIZE_32_TREE, |node| {
                    Ok(probs.tx_probs_32x32[ctx][node as usize] as u32)
                })?,
            };
            Ok(value as usize)
        } else {
            Ok(max_tx.min(TX_MODE_TO_BIGGEST_TX_SIZE[self.probs.tx_mode as usize]))
        }
    }

    fn get_qindex(&self) -> i32 {
        if self.seg_feature_active(SEG_LVL_ALT_Q) {
            let mut data = self.hdr.segmentation.feature_data[self.segment_id as usize]
                [SEG_LVL_ALT_Q];
            if !self.hdr.segmentation.abs_or_delta_update {
                data += self.hdr.base_q_idx as i32;
            }
            data.clamp(0, 255)
        } else {
            self.hdr.base_q_idx as i32
        }
    }

    fn dc_quant(&self, plane: usize) -> i32 {
        let delta = if plane == 0 {
            self.hdr.delta_q_y_dc
        } else {
            self.hdr.delta_q_uv_dc
        };
        let q = (self.get_qindex() + delta).clamp(0, 255) as usize;
        DC_QLOOKUP[((self.hdr.bit_depth - 8) >> 1) as usize][q] as i32
    }

    fn ac_quant(&self, plane: usize) -> i32 {
        let delta = if plane == 0 { 0 } else { self.hdr.delta_q_uv_ac };
        let q = (self.get_qindex() + delta).clamp(0, 255) as usize;
        AC_QLOOKUP[((self.hdr.bit_depth - 8) >> 1) as usize][q] as i32
    }

    fn get_uv_tx_size(&self) -> usize {
        if self.mi_size < BLOCK_8X8 {
            TX_4X4
        } else {
            let plane_sz = get_plane_block_size(self.mi_size, 1, self.hdr.subsampling_x, self.hdr.subsampling_y);
            self.tx_size.min(MAX_TXSIZE_LOOKUP[plane_sz])
        }
    }

    fn get_tx_type(&self, plane: usize, tx_sz: usize, block_idx: usize) -> usize {
        if plane > 0 || tx_sz == TX_32X32 {
            DCT_DCT
        } else if tx_sz == TX_4X4 {
            if self.hdr.lossless || self.is_inter {
                DCT_DCT
            } else {
                let mode = if self.mi_size < BLOCK_8X8 {
                    self.sub_modes_cur[block_idx]
                } else {
                    self.y_mode
                };
                MODE2TXFM_MAP[mode as usize]
            }
        } else {
            MODE2TXFM_MAP[self.y_mode as usize]
        }
    }

    fn get_scan(&self, plane: usize, tx_sz: usize, block_idx: usize) -> &'static [u16] {
        let tx_type = self.get_tx_type(plane, tx_sz, block_idx);
        match tx_sz {
            TX_4X4 => {
                if tx_type == ADST_DCT {
                    &ROW_SCAN_4X4
                } else if tx_type == DCT_ADST {
                    &COL_SCAN_4X4
                } else {
                    &DEFAULT_SCAN_4X4
                }
            }
            TX_8X8 => {
                if tx_type == ADST_DCT {
                    &ROW_SCAN_8X8
                } else if tx_type == DCT_ADST {
                    &COL_SCAN_8X8
                } else {
                    &DEFAULT_SCAN_8X8
                }
            }
            TX_16X16 => {
                if tx_type == ADST_DCT {
                    &ROW_SCAN_16X16
                } else if tx_type == DCT_ADST {
                    &COL_SCAN_16X16
                } else {
                    &DEFAULT_SCAN_16X16
                }
            }
            _ => &DEFAULT_SCAN_32X32,
        }
    }

    fn coef_ctx(
        &self,
        plane: usize,
        start_x: usize,
        start_y: usize,
        tx_sz: usize,
        c: usize,
        pos: usize,
        tx_type: usize,
    ) -> usize {
        if c == 0 {
            let (subx, suby) = plane_subsampling(self.hdr, plane);
            let max_x = (2 * self.mi_cols) >> subx;
            let max_y = (2 * self.mi_rows) >> suby;
            let numpts = 1usize << tx_sz;
            let x4 = start_x >> 2;
            let y4 = start_y >> 2;
            let mut above = 0usize;
            let mut left = 0usize;
            for i in 0..numpts {
                if x4 + i < max_x {
                    above |= self.above_nonzero[plane][x4 + i] as usize;
                }
                if y4 + i < max_y {
                    left |= self.left_nonzero[plane][y4 + i] as usize;
                }
            }
            above + left
        } else {
            let n = 4 << tx_sz;
            let i = pos / n;
            let j = pos % n;
            let (nb0, nb1) = if i > 0 && j > 0 {
                let a = (i - 1) * n + j;
                let a2 = i * n + j - 1;
                match tx_type {
                    DCT_ADST => (a, a),
                    ADST_DCT => (a2, a2),
                    _ => (a, a2),
                }
            } else if i > 0 {
                let v = (i - 1) * n + j;
                (v, v)
            } else {
                let v = i * n + j - 1;
                (v, v)
            };
            ((1 + self.token_cache[nb0] as usize + self.token_cache[nb1] as usize) >> 1) as usize
        }
    }

    fn read_coef(&self, dec: &mut BoolDecoder<'_>, token: usize) -> Result<i32> {
        let cat = EXTRA_BITS[token][0] as usize;
        let num_extra = EXTRA_BITS[token][1] as i32;
        let mut coef = EXTRA_BITS[token][2] as i32;
        if token == 10 {
            // DCT_VAL_CATEGORY6: high bits for bit depths above 8.
            let bd = self.hdr.bit_depth as i32;
            for e in 0..(bd - 8) {
                let high_bit = dec.read_bool(255)? as i32;
                coef += high_bit << (5 + bd - e);
            }
        }
        for e in 0..num_extra {
            let bit = dec.read_bool(CAT_PROBS[cat][e as usize] as u32)? as i32;
            coef += bit << (num_extra - 1 - e);
        }
        Ok(coef)
    }

    fn tokens(
        &mut self,
        dec: &mut BoolDecoder<'_>,
        plane: usize,
        start_x: usize,
        start_y: usize,
        tx_sz: usize,
        block_idx: usize,
    ) -> Result<u8> {
        let seg_eob = 16usize << (tx_sz << 1);
        let scan = self.get_scan(plane, tx_sz, block_idx).to_vec();
        let tx_type = self.get_tx_type(plane, tx_sz, block_idx);
        self.tokens[..seg_eob].fill(0);
        let mut check_eob = true;
        let mut c = 0usize;
        while c < seg_eob {
            let pos = scan[c] as usize;
            let band = if tx_sz == TX_4X4 {
                COEFBAND_4X4[c] as usize
            } else {
                COEFBAND_8X8PLUS[c] as usize
            };
            if check_eob {
                let ctx = self.coef_ctx(plane, start_x, start_y, tx_sz, c, pos, tx_type);
                let is_inter = self.is_inter as usize;
                let p = self.probs.coef_probs[tx_sz][usize::from(plane > 0)][is_inter][band]
                    [ctx][0] as u32;
                let more = tree_decode(dec, &BINARY_TREE, |_| Ok(p))?;
                if more == 0 {
                    break;
                }
            }
            let ctx = self.coef_ctx(plane, start_x, start_y, tx_sz, c, pos, tx_type);
            let is_inter = self.is_inter as usize;
            let cp = &self.probs.coef_probs[tx_sz][usize::from(plane > 0)][is_inter][band][ctx];
            let token = tree_decode(dec, &TOKEN_TREE, |node| {
                Ok(pareto(node, cp[(1 + node).min(2) as usize]))
            })? as usize;
            self.token_cache[pos] = ENERGY_CLASS[token] as u8;
            if token == 0 {
                self.tokens[pos] = 0;
                check_eob = false;
            } else {
                let coef = self.read_coef(dec, token)?;
                let sign = dec.read_literal(1)?;
                self.tokens[pos] = if sign != 0 { -coef } else { coef };
                check_eob = true;
            }
            c += 1;
        }
        let nonzero = u8::from(c > 0);
        self.eob_total += nonzero as i32;
        Ok(nonzero)
    }

    fn reconstruct(
        &mut self,
        plane: usize,
        start_x: usize,
        start_y: usize,
        tx_sz: usize,
        block_idx: usize,
    ) {
        let n = (tx_sz + 2) as u32;
        let n0 = 1usize << n;
        let dq_denom = if tx_sz == TX_32X32 { 2 } else { 1 };
        let ac_q = self.ac_quant(plane);
        let dc_q = self.dc_quant(plane);
        let mut dequant = vec![0i32; n0 * n0];
        for i in 0..n0 * n0 {
            dequant[i] = self.tokens[i] * ac_q / dq_denom;
        }
        dequant[0] = self.tokens[0] * dc_q / dq_denom;
        let tx_type = self.get_tx_type(plane, tx_sz, block_idx);
        inverse_transform_2d(&mut dequant, n, tx_type, self.hdr.lossless);
        let pw = self.plane_w[plane];
        let max_val = (1i32 << self.hdr.bit_depth) - 1;
        for i in 0..n0 {
            for j in 0..n0 {
                if start_x + j >= pw || start_y + i >= self.plane_h[plane] {
                    continue;
                }
                let idx = (start_y + i) * pw + start_x + j;
                self.planes[plane][idx] =
                    (self.planes[plane][idx] + dequant[i * n0 + j]).clamp(0, max_val);
            }
        }
    }

    fn residual(&mut self, dec: &mut BoolDecoder<'_>) -> Result<()> {
        let bsize = if self.mi_size < BLOCK_8X8 {
            BLOCK_8X8
        } else {
            self.mi_size
        };
        for plane in 0..3 {
            let (subx, suby) = plane_subsampling(self.hdr, plane);
            let tx_sz = if plane > 0 {
                self.get_uv_tx_size()
            } else {
                self.tx_size
            };
            let plane_sz = get_plane_block_size(bsize, plane, self.hdr.subsampling_x, self.hdr.subsampling_y);
            let num4x4w = NUM_4X4_BLOCKS_WIDE_LOOKUP[plane_sz];
            let num4x4h = NUM_4X4_BLOCKS_HIGH_LOOKUP[plane_sz];
            let step = 1usize << tx_sz;
            let base_x = (self.mi_col * 8) >> subx;
            let base_y = (self.mi_row * 8) >> suby;
            let maxx = (self.mi_cols * 8) >> subx;
            let maxy = (self.mi_rows * 8) >> suby;
            let mut block_idx = 0usize;
            let mut y = 0usize;
            while y < num4x4h {
                let mut x = 0usize;
                while x < num4x4w {
                    let start_x = base_x + 4 * x;
                    let start_y = base_y + 4 * y;
                    let mut nonzero = 0u8;
                    if start_x < maxx && start_y < maxy {
                        let mode = if plane > 0 {
                            self.uv_mode
                        } else if self.mi_size >= BLOCK_8X8 {
                            self.y_mode
                        } else {
                            self.sub_modes_cur[block_idx]
                        };
                        predict_intra(
                            &mut self.planes[plane],
                            self.plane_w[plane],
                            start_x,
                            start_y,
                            self.avail_l || x > 0,
                            self.avail_u || y > 0,
                            x + step < num4x4w,
                            tx_sz,
                            mode,
                            self.hdr.bit_depth,
                        );
                        if !self.skip {
                            nonzero = self.tokens(dec, plane, start_x, start_y, tx_sz, block_idx)?;
                            self.reconstruct(plane, start_x, start_y, tx_sz, block_idx);
                        }
                    }
                    for i in 0..step {
                        self.above_nonzero[plane][(start_x >> 2) + i] = nonzero;
                        self.left_nonzero[plane][(start_y >> 2) + i] = nonzero;
                    }
                    block_idx += 1;
                    x += step;
                }
                y += step;
            }
        }
        Ok(())
    }
}

pub fn plane_subsampling(hdr: &FrameHeader, plane: usize) -> (usize, usize) {
    if plane > 0 {
        (
            usize::from(hdr.subsampling_x),
            usize::from(hdr.subsampling_y),
        )
    } else {
        (0, 0)
    }
}

pub fn get_plane_block_size(bsize: usize, plane: usize, subsampling_x: bool, subsampling_y: bool) -> usize {
    let (subx, suby) = if plane > 0 {
        (usize::from(subsampling_x), usize::from(subsampling_y))
    } else {
        (0, 0)
    };
    SS_SIZE_LOOKUP[bsize * 2 + subx][suby]
}

fn get_tile_offset(tile_num: usize, mis: usize, tile_sz_log2: u32) -> usize {
    let sbs = (mis + 7) >> 3;
    (((tile_num * sbs) >> tile_sz_log2) << 3).min(mis)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::{parse_frame_header, HeaderState};

    #[test]
    fn kf64_decodes_all_tiles() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/kf64.vp9");
        let data = std::fs::read(path).expect("asset");
        let hdr = parse_frame_header(&data, &HeaderState::default()).unwrap();
        let start = hdr.header_bits / 8;
        let mut probs = FrameProbs::new_defaults();
        crate::compressed::parse_compressed_header_intra(
            &hdr,
            &mut probs,
            &data[start..start + hdr.header_size_in_bytes as usize],
        )
        .unwrap();
        // parse_compressed_header_intra already applied updates into
        // `probs` (tx_mode is read from it by tile decoding).
        let mut td = TileDecoder::new(&hdr, &mut probs);
        td.decode_tiles(&data[start + hdr.header_size_in_bytes as usize..])
            .unwrap();
    }
}
