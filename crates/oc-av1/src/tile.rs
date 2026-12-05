//! Tile decoding (AV1 specification sections 5.11 and 7): partition, mode
//! information, residual coding, reconstruction and the per-superblock state.

use crate::cdf::CdfContext;
use crate::constants::*;
use crate::error::{Error, Result};
use crate::geom::*;
use crate::predict::{predict_chroma_from_luma, predict_intra, Planes};
use crate::scans::*;
use crate::sequence::SequenceHeader;
use crate::symbol::SymbolDecoder;
use crate::tables::*;
use crate::transform::{clip3, inv_2d};
use crate::FrameHeader;

/// A decoded frame: the colour planes plus their luma dimensions.
pub struct Decoded {
    pub planes: Planes,
    pub width: usize,
    pub height: usize,
}

const MAG_REF_OFFSET: [[[i32; 2]; 3]; 3] = [
    [[0, 1], [1, 0], [1, 1]],
    [[0, 1], [1, 0], [0, 2]],
    [[0, 1], [1, 0], [2, 0]],
];

pub struct TileDecoder<'a> {
    seq: SequenceHeader,
    hdr: FrameHeader,
    cdf: CdfContext,
    sd: SymbolDecoder<'a>,
    planes: Planes,

    mi_cols: usize,
    mi_rows: usize,
    mi_col_start: usize,
    mi_col_end: usize,
    mi_row_start: usize,
    mi_row_end: usize,
    sb_size4: usize,

    // Per-4x4-block state.
    y_modes: Vec<u8>,
    uv_modes: Vec<u8>,
    mi_sizes: Vec<u8>,
    segment_ids: Vec<u8>,
    skips: Vec<u8>,
    is_inters: Vec<u8>,
    skip_modes: Vec<u8>,
    tx_sizes: Vec<u8>,
    inter_tx_sizes: Vec<u8>,
    palette_sizes_y: Vec<u8>,
    palette_sizes_uv: Vec<u8>,
    cdef_idx: Vec<i8>,
    tx_types: Vec<u8>,

    // Context arrays.
    above_level: [Vec<i32>; 3],
    above_dc: [Vec<i32>; 3],
    above_seg_pred: Vec<i32>,
    left_level: [Vec<i32>; 3],
    left_dc: [Vec<i32>; 3],
    left_seg_pred: Vec<i32>,

    block_decoded: [Vec<Vec<u8>>; 3],

    // Current block.
    mi_row: usize,
    mi_col: usize,
    mi_size: usize,
    has_chroma: bool,
    avail_u: bool,
    avail_l: bool,
    avail_u_chroma: bool,
    avail_l_chroma: bool,
    is_inter: bool,
    skip: bool,
    skip_mode: bool,
    segment_id: usize,
    lossless: bool,
    y_mode: usize,
    uv_mode: usize,
    angle_delta_y: i32,
    angle_delta_uv: i32,
    use_filter_intra: bool,
    filter_intra_mode: usize,
    palette_size_y: usize,
    palette_size_uv: usize,
    tx_size: usize,
    plane_tx_type: usize,
    read_deltas: bool,
    current_qindex: i32,
    delta_lf: [i32; FRAME_LF_COUNT],
    quant: Vec<i32>,
    qctx: usize,
    cfl_alpha_u: i32,
    cfl_alpha_v: i32,
    max_luma_w: usize,
    max_luma_h: usize,
}

const FRAME_LF_COUNT: usize = 4;

impl<'a> TileDecoder<'a> {
    pub fn new(
        seq: &SequenceHeader,
        hdr: &FrameHeader,
        tile_data: &'a [u8],
        mi_col_start: usize,
        mi_col_end: usize,
        mi_row_start: usize,
        mi_row_end: usize,
    ) -> Result<Self> {
        let mi_cols = hdr.mi_cols;
        let mi_rows = hdr.mi_rows;
        let n = mi_cols * mi_rows;
        let sb_size4 = if seq.use_128x128_superblock { 32 } else { 16 };
        let bd = sb_size4 + 2;
        let mut block_decoded: [Vec<Vec<u8>>; 3] = [vec![], vec![], vec![]];
        for p in 0..3 {
            block_decoded[p] = vec![vec![0u8; bd]; bd];
        }
        let luma_w = mi_cols * MI_SIZE;
        let luma_h = mi_rows * MI_SIZE;
        let subx = if seq.color.subsampling_x { 1 } else { 0 };
        let suby = if seq.color.subsampling_y { 1 } else { 0 };
        let chroma_w = luma_w >> subx;
        let chroma_h = luma_h >> suby;
        let sd = SymbolDecoder::new(tile_data)?;
        Ok(Self {
            seq: seq.clone(),
            hdr: hdr.clone(),
            cdf: CdfContext::default(),
            sd,
            planes: [
                vec![0u16; luma_w * luma_h],
                vec![0u16; chroma_w * chroma_h],
                vec![0u16; chroma_w * chroma_h],
            ],
            mi_cols,
            mi_rows,
            mi_col_start,
            mi_col_end,
            mi_row_start,
            mi_row_end,
            sb_size4,
            y_modes: vec![0; n],
            uv_modes: vec![0; n],
            mi_sizes: vec![0; n],
            segment_ids: vec![0; n],
            skips: vec![0; n],
            is_inters: vec![0; n],
            skip_modes: vec![0; n],
            tx_sizes: vec![0; n],
            inter_tx_sizes: vec![0; n],
            palette_sizes_y: vec![0; n],
            palette_sizes_uv: vec![0; n],
            cdef_idx: vec![-1; n],
            tx_types: vec![0; n],
            above_level: [vec![0; mi_cols], vec![0; mi_cols], vec![0; mi_cols]],
            above_dc: [vec![0; mi_cols], vec![0; mi_cols], vec![0; mi_cols]],
            above_seg_pred: vec![0; mi_cols],
            left_level: [vec![0; mi_rows], vec![0; mi_rows], vec![0; mi_rows]],
            left_dc: [vec![0; mi_rows], vec![0; mi_rows], vec![0; mi_rows]],
            left_seg_pred: vec![0; mi_rows],
            block_decoded,
            mi_row: 0,
            mi_col: 0,
            mi_size: BLOCK_4X4,
            has_chroma: false,
            avail_u: false,
            avail_l: false,
            avail_u_chroma: false,
            avail_l_chroma: false,
            is_inter: false,
            skip: false,
            skip_mode: false,
            segment_id: 0,
            lossless: false,
            y_mode: DC_PRED,
            uv_mode: DC_PRED,
            angle_delta_y: 0,
            angle_delta_uv: 0,
            use_filter_intra: false,
            filter_intra_mode: 0,
            palette_size_y: 0,
            palette_size_uv: 0,
            tx_size: TX_4X4,
            plane_tx_type: DCT_DCT,
            read_deltas: false,
            current_qindex: 0,
            delta_lf: [0; FRAME_LF_COUNT],
            quant: vec![0; 1024],
            qctx: match hdr.base_q_idx {
                0..=20 => 0,
                21..=60 => 1,
                61..=120 => 2,
                _ => 3,
            },
            cfl_alpha_u: 0,
            cfl_alpha_v: 0,
            max_luma_w: 0,
            max_luma_h: 0,
        })
    }

    fn bit_depth(&self) -> u8 {
        self.seq.color.bit_depth
    }

    fn subsampling_x(&self) -> bool {
        self.seq.color.subsampling_x
    }

    fn subsampling_y(&self) -> bool {
        self.seq.color.subsampling_y
    }

    fn num_planes(&self) -> usize {
        self.seq.color.num_planes
    }

    fn plane_stride(&self, plane: usize) -> usize {
        let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
        (self.mi_cols * MI_SIZE) >> subx
    }

    fn plane_rows(&self, plane: usize) -> usize {
        let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
        (self.mi_rows * MI_SIZE) >> suby
    }

    fn is_inside(&self, r: i32, c: i32) -> bool {
        c >= self.mi_col_start as i32
            && c < self.mi_col_end as i32
            && r >= self.mi_row_start as i32
            && r < self.mi_row_end as i32
    }

    fn clip1(&self, x: i32) -> i32 {
        clip3(0, (1 << self.bit_depth()) - 1, x)
    }

    // ---- context clearing -------------------------------------------------

    fn clear_above_context(&mut self) {
        for p in 0..3 {
            for i in 0..self.mi_cols {
                self.above_level[p][i] = 0;
                self.above_dc[p][i] = 0;
            }
        }
        for i in 0..self.mi_cols {
            self.above_seg_pred[i] = 0;
        }
    }

    fn clear_left_context(&mut self) {
        for p in 0..3 {
            for i in 0..self.mi_rows {
                self.left_level[p][i] = 0;
                self.left_dc[p][i] = 0;
            }
        }
        for i in 0..self.mi_rows {
            self.left_seg_pred[i] = 0;
        }
    }

    fn clear_block_decoded_flags(&mut self, r: usize, c: usize) {
        let sb = self.sb_size4;
        for plane in 0..self.num_planes() {
            let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
            let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
            let sb_width4 = (self.mi_col_end - c) >> subx;
            let sb_height4 = (self.mi_row_end - r) >> suby;
            for y in -1i32..=(sb >> suby) as i32 {
                for x in -1i32..=(sb >> subx) as i32 {
                    let v = if y < 0 && (x as usize) < sb_width4 {
                        1
                    } else if x < 0 && (y as usize) < sb_height4 {
                        1
                    } else {
                        0
                    };
                    self.block_decoded[plane][(y + 1) as usize][(x + 1) as usize] = v;
                }
            }
            self.block_decoded[plane][(sb >> suby) + 1][0] = 0;
        }
    }

    fn reset_block_context(&mut self, bw4: usize, bh4: usize) {
        for plane in 0..self.num_planes() {
            let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
            let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
            for i in (self.mi_col >> subx)..((self.mi_col + bw4) >> subx) {
                self.above_level[plane][i] = 0;
                self.above_dc[plane][i] = 0;
            }
            for i in (self.mi_row >> suby)..((self.mi_row + bh4) >> suby) {
                self.left_level[plane][i] = 0;
                self.left_dc[plane][i] = 0;
            }
        }
    }

    // ---- tile / superblock ------------------------------------------------

    pub fn decode_tile(&mut self) -> Result<()> {
        self.clear_above_context();
        for d in self.delta_lf.iter_mut() {
            *d = 0;
        }
        let sb = self.sb_size4;
        let mut r = self.mi_row_start;
        while r < self.mi_row_end {
            self.clear_left_context();
            let mut c = self.mi_col_start;
            while c < self.mi_col_end {
                self.read_deltas = self.hdr.delta_q_present;
                self.clear_cdef(r, c);
                self.clear_block_decoded_flags(r, c);
                self.read_lr(r, c);
                self.decode_partition(r, c, if sb == 32 { BLOCK_128X128 } else { BLOCK_64X64 })?;
                c += sb;
            }
            r += sb;
        }
        Ok(())
    }

    fn clear_cdef(&mut self, r: usize, c: usize) {
        let size4 = 16;
        if self.seq.use_128x128_superblock {
            self.cdef_idx[r * self.mi_cols + c] = -1;
            self.cdef_idx[r * self.mi_cols + c + size4] = -1;
            self.cdef_idx[(r + size4) * self.mi_cols + c] = -1;
            self.cdef_idx[(r + size4) * self.mi_cols + c + size4] = -1;
        } else {
            self.cdef_idx[r * self.mi_cols + c] = -1;
        }
    }

    fn read_lr(&mut self, _r: usize, _c: usize) {
        // Loop restoration is disabled for the lossless/intra path.
    }

    // ---- partition / block ------------------------------------------------

    fn decode_partition(&mut self, r: usize, c: usize, b_size: usize) -> Result<()> {
        if r >= self.mi_rows || c >= self.mi_cols {
            return Ok(());
        }
        self.avail_u = self.is_inside(r as i32 - 1, c as i32);
        self.avail_l = self.is_inside(r as i32, c as i32 - 1);
        let num4x4 = bw4(b_size);
        let half = num4x4 >> 1;
        let quarter = half >> 1;
        let has_rows = r + half < self.mi_rows;
        let has_cols = c + half < self.mi_cols;

        let partition;
        if std::env::var("OCAV1_DEBUG").is_ok() && self.mi_row == 0 && self.mi_col == 0 && b_size == 12 {
            eprintln!("before part state={:?}", self.sd.debug_state());
        }
        if b_size < BLOCK_8X8 {
            partition = PARTITION_NONE;
        } else if has_rows && has_cols {
            partition = self.read_partition(b_size, r, c)?;
        } else if has_cols {
            let split_or_horz = self.read_split_or_horz(b_size, r, c)?;
            partition = if split_or_horz {
                PARTITION_SPLIT
            } else {
                PARTITION_HORZ
            };
        } else if has_rows {
            let split_or_vert = self.read_split_or_vert(b_size, r, c)?;
            partition = if split_or_vert {
                PARTITION_SPLIT
            } else {
                PARTITION_VERT
            };
        } else {
            partition = PARTITION_SPLIT;
        }

        let sub_size = partition_subsize(partition, b_size).unwrap();
        let split_size = partition_subsize(PARTITION_SPLIT, b_size).unwrap_or(sub_size);
        if std::env::var("OCAV1_DEBUG").is_ok() && self.mi_row == 0 && self.mi_col == 0 && b_size == 12 {
            eprintln!("after part state={:?}", self.sd.debug_state());
        }
        if std::env::var("OCAV1_DEBUG").is_ok() && std::env::var("OCAV1_DEBUG_PART").is_ok() {
            eprintln!("part r={} c={} bs={} -> {}", r, c, b_size, partition);
        }

        match partition {
            PARTITION_NONE => self.decode_block(r, c, sub_size)?,
            PARTITION_HORZ => {
                self.decode_block(r, c, sub_size)?;
                if has_rows {
                    self.decode_block(r + half, c, sub_size)?;
                }
            }
            PARTITION_VERT => {
                self.decode_block(r, c, sub_size)?;
                if has_cols {
                    self.decode_block(r, c + half, sub_size)?;
                }
            }
            PARTITION_SPLIT => {
                self.decode_partition(r, c, sub_size)?;
                self.decode_partition(r, c + half, sub_size)?;
                self.decode_partition(r + half, c, sub_size)?;
                self.decode_partition(r + half, c + half, sub_size)?;
            }
            PARTITION_HORZ_A => {
                self.decode_block(r, c, split_size)?;
                self.decode_block(r, c + half, split_size)?;
                self.decode_block(r + half, c, sub_size)?;
            }
            PARTITION_HORZ_B => {
                self.decode_block(r, c, sub_size)?;
                self.decode_block(r + half, c, split_size)?;
                self.decode_block(r + half, c + half, split_size)?;
            }
            PARTITION_VERT_A => {
                self.decode_block(r, c, split_size)?;
                self.decode_block(r + half, c, split_size)?;
                self.decode_block(r, c + half, sub_size)?;
            }
            PARTITION_VERT_B => {
                self.decode_block(r, c, sub_size)?;
                self.decode_block(r, c + half, split_size)?;
                self.decode_block(r + half, c + half, split_size)?;
            }
            PARTITION_HORZ_4 => {
                self.decode_block(r, c, sub_size)?;
                self.decode_block(r + quarter, c, sub_size)?;
                self.decode_block(r + 2 * quarter, c, sub_size)?;
                if r + 3 * quarter < self.mi_rows {
                    self.decode_block(r + 3 * quarter, c, sub_size)?;
                }
            }
            _ => {
                self.decode_block(r, c + quarter, sub_size)?;
                self.decode_block(r, c + 2 * quarter, sub_size)?;
                self.decode_block(r, c + 3 * quarter, sub_size)?;
                if c + 3 * quarter < self.mi_cols {
                    self.decode_block(r, c + 3 * quarter, sub_size)?;
                }
            }
        }
        Ok(())
    }

    fn decode_block(&mut self, r: usize, c: usize, sub_size: usize) -> Result<()> {
        self.mi_row = r;
        self.mi_col = c;
        self.mi_size = sub_size;
        let bw = bw4(sub_size);
        let bh = bh4(sub_size);
        if bh == 1 && self.subsampling_y() && (r & 1) == 0 {
            self.has_chroma = false;
        } else if bw == 1 && self.subsampling_x() && (c & 1) == 0 {
            self.has_chroma = false;
        } else {
            self.has_chroma = self.num_planes() > 1;
        }
        self.avail_u = self.is_inside(r as i32 - 1, c as i32);
        self.avail_l = self.is_inside(r as i32, c as i32 - 1);
        self.avail_u_chroma = self.avail_u;
        self.avail_l_chroma = self.avail_l;
        if self.has_chroma {
            if self.subsampling_y() && bh == 1 {
                self.avail_u_chroma = self.is_inside(r as i32 - 2, c as i32);
            }
            if self.subsampling_x() && bw == 1 {
                self.avail_l_chroma = self.is_inside(r as i32, c as i32 - 2);
            }
        } else {
            self.avail_u_chroma = false;
            self.avail_l_chroma = false;
        }

        self.mode_info()?;
        if std::env::var("OCAV1_DEBUG").is_ok() && self.mi_row == 0 && self.mi_col == 0 {
            eprintln!(
                "modeinfo mi={},{} size={} y={} uv={} state={:?}",
                self.mi_row, self.mi_col, self.mi_size, self.y_mode, self.uv_mode, self.sd.debug_state()
            );
        }
        self.palette_tokens()?;
        self.read_block_tx_size()?;
        if self.skip {
            self.reset_block_context(bw, bh);
        }
        let is_compound = false;
        for y in 0..bh {
            for x in 0..bw {
                let idx = (r + y) * self.mi_cols + (c + x);
                self.y_modes[idx] = self.y_mode as u8;
                if self.has_chroma {
                    self.uv_modes[idx] = self.uv_mode as u8;
                }
                let _ = is_compound;
            }
        }
        self.compute_prediction()?;
        self.residual()?;
        for y in 0..bh {
            for x in 0..bw {
                let idx = (r + y) * self.mi_cols + (c + x);
                self.is_inters[idx] = self.is_inter as u8;
                self.skip_modes[idx] = self.skip_mode as u8;
                self.skips[idx] = self.skip as u8;
                self.tx_sizes[idx] = self.tx_size as u8;
                self.mi_sizes[idx] = sub_size as u8;
                self.segment_ids[idx] = self.segment_id as u8;
                self.palette_sizes_y[idx] = self.palette_size_y as u8;
                self.palette_sizes_uv[idx] = self.palette_size_uv as u8;
            }
        }
        Ok(())
    }

    // ---- partition syntax -------------------------------------------------

    fn partition_ctx(&self, b_size: usize, r: usize, c: usize) -> usize {
        let bsl = mi_w_log2(b_size);
        let above = self.avail_u
            && (mi_w_log2(self.mi_sizes[(r - 1) * self.mi_cols + c] as usize) < bsl);
        let left = self.avail_l
            && (mi_h_log2(self.mi_sizes[r * self.mi_cols + c - 1] as usize) < bsl);
        (left as usize) * 2 + above as usize
    }

    fn read_partition(&mut self, b_size: usize, r: usize, c: usize) -> Result<usize> {
        let ctx = self.partition_ctx(b_size, r, c);
        let bsl = mi_w_log2(b_size);
        let cdf: &mut [u16] = match bsl {
            1 => &mut self.cdf.partition_w8[ctx],
            2 => &mut self.cdf.partition_w16[ctx],
            3 => &mut self.cdf.partition_w32[ctx],
            4 => &mut self.cdf.partition_w64[ctx],
            _ => &mut self.cdf.partition_w128[ctx],
        };
        if std::env::var("OCAV1_DEBUG").is_ok() && self.mi_row == 0 && self.mi_col == 0 {
            eprintln!("read_partition bs={} ctx={} row={:?}", b_size, ctx, cdf);
        }
        Ok(self.sd.read_symbol(cdf) as usize)
    }

    fn read_split_or_horz(&mut self, b_size: usize, r: usize, c: usize) -> Result<bool> {
        let ctx = self.partition_ctx(b_size, r, c);
        let bsl = mi_w_log2(b_size);
        let cdf: &mut [u16] = match bsl {
            2 => &mut self.cdf.partition_w16[ctx],
            3 => &mut self.cdf.partition_w32[ctx],
            4 => &mut self.cdf.partition_w64[ctx],
            _ => &mut self.cdf.partition_w128[ctx],
        };
        let psum = (cdf[PARTITION_VERT] - cdf[PARTITION_VERT - 1])
            + (cdf[PARTITION_SPLIT] - cdf[PARTITION_SPLIT - 1])
            + (cdf[PARTITION_HORZ_A] - cdf[PARTITION_HORZ_A - 1])
            + (cdf[PARTITION_VERT_A] - cdf[PARTITION_VERT_A - 1])
            + (cdf[PARTITION_VERT_B] - cdf[PARTITION_VERT_B - 1]);
        let psum = if b_size != BLOCK_128X128 {
            psum + (cdf[PARTITION_VERT_4] - cdf[PARTITION_VERT_4 - 1])
        } else {
            psum
        };
        let mut cdf2: [u16; 3] = [0, 1 << 15, 0];
        cdf2[0] = ((1 << 15) - psum) as u16;
        Ok(self.sd.read_symbol(&mut cdf2) != 0)
    }

    fn read_split_or_vert(&mut self, b_size: usize, r: usize, c: usize) -> Result<bool> {
        let ctx = self.partition_ctx(b_size, r, c);
        let bsl = mi_w_log2(b_size);
        let cdf: &mut [u16] = match bsl {
            2 => &mut self.cdf.partition_w16[ctx],
            3 => &mut self.cdf.partition_w32[ctx],
            4 => &mut self.cdf.partition_w64[ctx],
            _ => &mut self.cdf.partition_w128[ctx],
        };
        let psum = (cdf[PARTITION_HORZ] - cdf[PARTITION_HORZ - 1])
            + (cdf[PARTITION_SPLIT] - cdf[PARTITION_SPLIT - 1])
            + (cdf[PARTITION_HORZ_A] - cdf[PARTITION_HORZ_A - 1])
            + (cdf[PARTITION_HORZ_B] - cdf[PARTITION_HORZ_B - 1])
            + (cdf[PARTITION_VERT_A] - cdf[PARTITION_VERT_A - 1]);
        let psum = if b_size != BLOCK_128X128 {
            psum + (cdf[PARTITION_HORZ_4] - cdf[PARTITION_HORZ_4 - 1])
        } else {
            psum
        };
        let mut cdf2: [u16; 3] = [0, 1 << 15, 0];
        cdf2[0] = ((1 << 15) - psum) as u16;
        Ok(self.sd.read_symbol(&mut cdf2) != 0)
    }

    // ---- mode info --------------------------------------------------------

    fn mode_info(&mut self) -> Result<()> {
        // FrameIsIntra for the keyframe path.
        self.intra_frame_mode_info()
    }

    fn intra_frame_mode_info(&mut self) -> Result<()> {
        self.skip = false;
        if self.hdr.seg_id_pre_skip {
            self.intra_segment_id();
        }
        self.skip_mode = false;
        self.read_skip()?;
        if std::env::var("OCAV1_DEBUG").is_ok() && self.mi_row == 0 && self.mi_col == 0 {
            eprintln!("after skip state={:?}", self.sd.debug_state());
        }
        if !self.hdr.seg_id_pre_skip {
            self.intra_segment_id();
        }
        self.read_cdef()?;
        self.read_delta_qindex()?;
        self.read_delta_lf()?;
        self.read_deltas = false;
        let use_intrabc = if self.hdr.allow_intrabc {
            self.sd.read_symbol(&mut self.cdf.intrabc) != 0
        } else {
            false
        };
        if use_intrabc {
            return Err(Error::Unsupported("intrabc is not implemented"));
        }
        self.is_inter = false;
        let abovemode = if self.avail_u {
            INTRA_MODE_CONTEXT[self.y_modes[(self.mi_row - 1) * self.mi_cols + self.mi_col] as usize]
                as usize
        } else {
            INTRA_MODE_CONTEXT[DC_PRED] as usize
        };
        let leftmode = if self.avail_l {
            INTRA_MODE_CONTEXT[self.y_modes[self.mi_row * self.mi_cols + self.mi_col - 1] as usize]
                as usize
        } else {
            INTRA_MODE_CONTEXT[DC_PRED] as usize
        };
        let sym = self
            .sd
            .read_symbol(&mut self.cdf.intra_frame_y_mode[abovemode][leftmode]);
        self.y_mode = sym as usize;
        self.intra_angle_info_y()?;
        if self.has_chroma {
            let uv_allowed = if self.lossless {
                plane_residual_size(self.mi_size, 1, self.subsampling_x() as usize, self.subsampling_y() as usize)
                    == BLOCK_4X4
            } else {
                block_w(self.mi_size).max(block_h(self.mi_size)) <= 32
            };
            let sym = if uv_allowed {
                self.sd.read_symbol(&mut self.cdf.uv_mode_cfl_allowed[self.y_mode])
            } else {
                self.sd.read_symbol(&mut self.cdf.uv_mode_cfl_not_allowed[self.y_mode])
            };
            self.uv_mode = sym as usize;
            if self.uv_mode == UV_CFL_PRED {
                self.read_cfl_alphas()?;
            }
            self.intra_angle_info_uv()?;
        }
        self.palette_size_y = 0;
        self.palette_size_uv = 0;
        if self.mi_size >= BLOCK_8X8
            && block_w(self.mi_size) <= 64
            && block_h(self.mi_size) <= 64
            && self.hdr.allow_screen_content_tools
        {
            self.palette_mode_info()?;
        }
        self.filter_intra_mode_info()?;
        Ok(())
    }

    fn intra_segment_id(&mut self) {
        if self.hdr.segmentation_enabled {
            // Segmentation is not supported by this decoder yet.
            self.segment_id = 0;
        } else {
            self.segment_id = 0;
        }
        self.lossless = self.hdr.all_lossless;
    }

    fn read_skip(&mut self) -> Result<()> {
        let above = if self.avail_u {
            self.skips[(self.mi_row - 1) * self.mi_cols + self.mi_col] as usize
        } else {
            0
        };
        let left = if self.avail_l {
            self.skips[self.mi_row * self.mi_cols + self.mi_col - 1] as usize
        } else {
            0
        };
        let sym = self.sd.read_symbol(&mut self.cdf.skip[above + left]);
        self.skip = sym != 0;
        Ok(())
    }

    fn read_cdef(&mut self) -> Result<()> {
        if self.skip || self.hdr.coded_lossless || !self.seq.enable_cdef || self.hdr.allow_intrabc {
            return Ok(());
        }
        Err(Error::Unsupported("CDEF is not implemented"))
    }

    fn read_delta_qindex(&mut self) -> Result<()> {
        let sb = if self.seq.use_128x128_superblock { BLOCK_128X128 } else { BLOCK_64X64 };
        if self.mi_size == sb && self.skip {
            return Ok(());
        }
        if !self.read_deltas {
            return Ok(());
        }
        let mut delta_q_abs = self.sd.read_symbol(&mut self.cdf.delta_q) as i32;
        if delta_q_abs == DELTA_Q_SMALL {
            let rem = self.sd.read_literal(3) as i32 + 1;
            delta_q_abs = self.sd.read_literal(rem as u32) as i32 + (1 << rem) + 1;
        }
        if delta_q_abs != 0 {
            let sign = self.sd.read_bool();
            let reduced = if sign != 0 { -delta_q_abs } else { delta_q_abs };
            self.current_qindex = clip3(
                1,
                255,
                self.current_qindex + (reduced << self.hdr.delta_q_res),
            );
        }
        Ok(())
    }

    fn read_delta_lf(&mut self) -> Result<()> {
        let sb = if self.seq.use_128x128_superblock { BLOCK_128X128 } else { BLOCK_64X64 };
        if self.mi_size == sb && self.skip {
            return Ok(());
        }
        if !(self.read_deltas && self.hdr.delta_lf_present) {
            return Ok(());
        }
        let frame_lf_count = if self.hdr.delta_lf_multi {
            if self.num_planes() > 1 { FRAME_LF_COUNT } else { FRAME_LF_COUNT - 2 }
        } else {
            1
        };
        for i in 0..frame_lf_count {
            let mut delta_lf_abs = self.sd.read_symbol(&mut self.cdf.delta_lf) as i32;
            if delta_lf_abs == DELTA_LF_SMALL {
                let rem = self.sd.read_literal(3) as i32 + 1;
                delta_lf_abs = self.sd.read_literal(rem as u32) as i32 + (1 << rem) + 1;
            }
            if delta_lf_abs != 0 {
                let sign = self.sd.read_bool();
                let reduced = if sign != 0 { -delta_lf_abs } else { delta_lf_abs };
                self.delta_lf[i] = clip3(
                    -MAX_LOOP_FILTER,
                    MAX_LOOP_FILTER,
                    self.delta_lf[i] + (reduced << self.hdr.delta_lf_res),
                );
            }
        }
        Ok(())
    }

    fn intra_angle_info_y(&mut self) -> Result<()> {
        self.angle_delta_y = 0;
        if self.mi_size >= BLOCK_8X8 && is_directional_mode(self.y_mode) {
            let sym = self
                .sd
                .read_symbol(&mut self.cdf.angle_delta[self.y_mode - V_PRED]);
            self.angle_delta_y = sym as i32 - MAX_ANGLE_DELTA;
        }
        Ok(())
    }

    fn intra_angle_info_uv(&mut self) -> Result<()> {
        self.angle_delta_uv = 0;
        if self.has_chroma && self.mi_size >= BLOCK_8X8 && is_directional_mode(self.uv_mode) {
            let sym = self
                .sd
                .read_symbol(&mut self.cdf.angle_delta[self.uv_mode - V_PRED]);
            self.angle_delta_uv = sym as i32 - MAX_ANGLE_DELTA;
        }
        Ok(())
    }

    fn read_cfl_alphas(&mut self) -> Result<()> {
        let signs = self.sd.read_symbol(&mut self.cdf.cfl_sign) as i32;
        let sign_u = (signs + 1) / 3;
        let sign_v = (signs + 1) % 3;
        let ctx = (signs - 2) as usize;
        if sign_u != 0 {
            let a = self.sd.read_symbol(&mut self.cdf.cfl_alpha[ctx]) as i32;
            self.cfl_alpha_u = if sign_u == 1 { -(1 + a) } else { 1 + a };
        } else {
            self.cfl_alpha_u = 0;
        }
        if sign_v != 0 {
            let a = self.sd.read_symbol(&mut self.cdf.cfl_alpha[ctx]) as i32;
            self.cfl_alpha_v = if sign_v == 1 { -(1 + a) } else { 1 + a };
        } else {
            self.cfl_alpha_v = 0;
        }
        Ok(())
    }

    fn palette_mode_info(&mut self) -> Result<()> {
        let bsize_ctx = mi_w_log2(self.mi_size) + mi_h_log2(self.mi_size) - 2;
        if self.y_mode == DC_PRED {
            let above = if self.avail_u {
                (self.palette_sizes_y[(self.mi_row - 1) * self.mi_cols + self.mi_col] > 0)
                    as usize
            } else {
                0
            };
            let left = if self.avail_l {
                (self.palette_sizes_y[self.mi_row * self.mi_cols + self.mi_col - 1] > 0)
                    as usize
            } else {
                0
            };
            let ctx = above + left;
            let has = self
                .sd
                .read_symbol(&mut self.cdf.palette_y_mode[bsize_ctx][ctx]);
            if has != 0 {
                return Err(Error::Unsupported("palette is not implemented"));
            }
        }
        if self.has_chroma && self.uv_mode == DC_PRED {
            let ctx = (self.palette_size_y > 0) as usize;
            let has = self.sd.read_symbol(&mut self.cdf.palette_uv_mode[ctx]);
            if has != 0 {
                return Err(Error::Unsupported("palette is not implemented"));
            }
        }
        Ok(())
    }

    fn filter_intra_mode_info(&mut self) -> Result<()> {
        self.use_filter_intra = false;
        if self.seq.enable_filter_intra
            && self.y_mode == DC_PRED
            && self.palette_size_y == 0
            && block_w(self.mi_size).max(block_h(self.mi_size)) <= 32
        {
            let sym = self
                .sd
                .read_symbol(&mut self.cdf.filter_intra[self.mi_size]);
            self.use_filter_intra = sym != 0;
            if self.use_filter_intra {
                self.filter_intra_mode =
                    self.sd.read_symbol(&mut self.cdf.filter_intra_mode) as usize;
            }
        }
        Ok(())
    }

    fn palette_tokens(&mut self) -> Result<()> {
        if self.palette_size_y != 0 || self.palette_size_uv != 0 {
            return Err(Error::Unsupported("palette is not implemented"));
        }
        Ok(())
    }

    fn read_block_tx_size(&mut self) -> Result<()> {
        self.read_tx_size(true)
    }

    fn read_tx_size(&mut self, _allow_select: bool) -> Result<()> {
        if self.lossless {
            self.tx_size = TX_4X4;
            return Ok(());
        }
        let max_rect = max_tx_size_rect(self.mi_size);
        let max_tx_depth = max_tx_depth(self.mi_size);
        self.tx_size = max_rect;
        if self.mi_size > BLOCK_4X4
            && self.hdr.tx_mode == TxMode::Select
            && self.is_inter
            && !self.skip
            && !self.lossless
        {
            let ctx = self.tx_depth_ctx(max_rect);
            let cdf: &mut [u16] = match max_tx_depth {
                4 => &mut self.cdf.tx_64x64[ctx],
                3 => &mut self.cdf.tx_32x32[ctx],
                2 => &mut self.cdf.tx_16x16[ctx],
                _ => &mut self.cdf.tx_8x8[ctx],
            };
            let depth = self.sd.read_symbol(cdf);
            for _ in 0..depth {
                self.tx_size = split_tx_size(self.tx_size);
            }
        }
        Ok(())
    }

    fn tx_depth_ctx(&self, max_rect: usize) -> usize {
        let max_w = tx_w(max_rect);
        let max_h = tx_h(max_rect);
        let above_w = if self.avail_u && self.is_inters[(self.mi_row - 1) * self.mi_cols + self.mi_col] != 0 {
            block_w(self.mi_sizes[(self.mi_row - 1) * self.mi_cols + self.mi_col] as usize)
        } else if self.avail_u {
            self.get_above_tx_width(self.mi_row, self.mi_col)
        } else {
            0
        };
        let left_h = if self.avail_l && self.is_inters[self.mi_row * self.mi_cols + self.mi_col - 1] != 0 {
            block_h(self.mi_sizes[self.mi_row * self.mi_cols + self.mi_col - 1] as usize)
        } else if self.avail_l {
            self.get_left_tx_height(self.mi_row, self.mi_col)
        } else {
            0
        };
        (above_w >= max_w) as usize + (left_h >= max_h) as usize
    }

    fn get_above_tx_width(&self, row: usize, col: usize) -> usize {
        if row == self.mi_row {
            if !self.avail_u {
                return 64;
            } else if self.skips[(row - 1) * self.mi_cols + col] != 0
                && self.is_inters[(row - 1) * self.mi_cols + col] != 0
            {
                return block_w(self.mi_sizes[(row - 1) * self.mi_cols + col] as usize);
            }
        }
        tx_w(self.inter_tx_sizes[(row - 1) * self.mi_cols + col] as usize)
    }

    fn get_left_tx_height(&self, row: usize, col: usize) -> usize {
        if col == self.mi_col {
            if !self.avail_l {
                return 64;
            } else if self.skips[row * self.mi_cols + col - 1] != 0
                && self.is_inters[row * self.mi_cols + col - 1] != 0
            {
                return block_h(self.mi_sizes[row * self.mi_cols + col - 1] as usize);
            }
        }
        tx_h(self.inter_tx_sizes[row * self.mi_cols + col - 1] as usize)
    }

    // ---- prediction -------------------------------------------------------

    fn compute_prediction(&mut self) -> Result<()> {
        // Pure intra prediction is performed per transform block in
        // `transform_block`; nothing to do here for the intra path.
        Ok(())
    }

    fn is_smooth(&self, row: usize, col: usize, plane: usize) -> bool {
        let mode = if plane == 0 {
            self.y_modes[row * self.mi_cols + col]
        } else {
            self.uv_modes[row * self.mi_cols + col]
        } as usize;
        matches!(mode, SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED)
    }

    fn get_filter_type(&self, plane: usize) -> u8 {
        let mut above_smooth = false;
        let mut left_smooth = false;
        if plane == 0 && self.avail_u || plane > 0 && self.avail_u_chroma {
            let mut r = self.mi_row - 1;
            let mut c = self.mi_col;
            if plane > 0 {
                if self.subsampling_x() && (self.mi_col & 1) == 0 {
                    c += 1;
                }
                if self.subsampling_y() && (self.mi_row & 1) == 1 {
                    r -= 1;
                }
            }
            above_smooth = self.is_smooth(r, c, plane);
        }
        if plane == 0 && self.avail_l || plane > 0 && self.avail_l_chroma {
            let mut r = self.mi_row;
            let mut c = self.mi_col - 1;
            if plane > 0 {
                if self.subsampling_x() && (self.mi_col & 1) == 1 {
                    c -= 1;
                }
                if self.subsampling_y() && (self.mi_row & 1) == 0 {
                    r += 1;
                }
            }
            left_smooth = self.is_smooth(r, c, plane);
        }
        (above_smooth || left_smooth) as u8
    }

    // ---- residual ---------------------------------------------------------

    fn residual(&mut self) -> Result<()> {
        let width_chunks = (block_w(self.mi_size) >> 6).max(1);
        let height_chunks = (block_h(self.mi_size) >> 6).max(1);
        let mi_size_chunk = if width_chunks > 1 || height_chunks > 1 {
            BLOCK_64X64
        } else {
            self.mi_size
        };
        let plane_count = 1 + if self.has_chroma { 2 } else { 0 };
        for chunk_y in 0..height_chunks {
            for chunk_x in 0..width_chunks {
                let mi_row_chunk = self.mi_row + (chunk_y << 4);
                let mi_col_chunk = self.mi_col + (chunk_x << 4);
                for plane in 0..plane_count {
                    let tx_sz = if self.lossless { TX_4X4 } else { self.get_plane_tx_size(plane) };
                    let step_x = tx_w(tx_sz) >> 2;
                    let step_y = tx_h(tx_sz) >> 2;
                    let plane_sz = plane_residual_size(
                        mi_size_chunk,
                        plane,
                        self.subsampling_x() as usize,
                        self.subsampling_y() as usize,
                    );
                    let num4x4w = bw4(plane_sz);
                    let num4x4h = bh4(plane_sz);
                    let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
                    let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
                    let base_x_block = (self.mi_col >> subx) * MI_SIZE;
                    let base_y_block = (self.mi_row >> suby) * MI_SIZE;
                    let mut y = 0;
                    while y < num4x4h {
                        let mut x = 0;
                        while x < num4x4w {
                            self.transform_block(
                                plane,
                                base_x_block,
                                base_y_block,
                                tx_sz,
                                x + ((chunk_x << 4) >> subx),
                                y + ((chunk_y << 4) >> suby),
                            )?;
                            x += step_x;
                        }
                        y += step_y;
                    }
                }
                let _ = (mi_row_chunk, mi_col_chunk);
            }
        }
        Ok(())
    }

    fn get_plane_tx_size(&self, plane: usize) -> usize {
        plane_tx_size(
            plane,
            self.tx_size,
            self.mi_size,
            self.subsampling_x() as usize,
            self.subsampling_y() as usize,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_block(
        &mut self,
        plane: usize,
        base_x: usize,
        base_y: usize,
        tx_sz: usize,
        x: usize,
        y: usize,
    ) -> Result<()> {
        let start_x = base_x + 4 * x;
        let start_y = base_y + 4 * y;
        let subx = if plane > 0 && self.subsampling_x() { 1 } else { 0 };
        let suby = if plane > 0 && self.subsampling_y() { 1 } else { 0 };
        let row = (start_y << suby) >> MI_SIZE_LOG2;
        let col = (start_x << subx) >> MI_SIZE_LOG2;
        let sb_mask = self.sb_size4 - 1;
        let sub_block_mi_row = row & sb_mask;
        let sub_block_mi_col = col & sb_mask;
        let step_x = tx_w(tx_sz) >> MI_SIZE_LOG2;
        let step_y = tx_h(tx_sz) >> MI_SIZE_LOG2;
        let max_x = (self.mi_cols * MI_SIZE) >> subx;
        let max_y = (self.mi_rows * MI_SIZE) >> suby;
        if start_x >= max_x || start_y >= max_y {
            return Ok(());
        }

        let mode = if plane == 0 {
            self.y_mode
        } else if self.uv_mode == UV_CFL_PRED {
            DC_PRED
        } else {
            self.uv_mode
        };
        let have_left = (if plane == 0 { self.avail_l } else { self.avail_l_chroma }) || x > 0;
        let have_above = (if plane == 0 { self.avail_u } else { self.avail_u_chroma }) || y > 0;
        let bd = self.sb_size4 + 2;
        let r0 = sub_block_mi_row >> suby;
        let c0 = sub_block_mi_col >> subx;
        let have_above_right = self.block_decoded[plane][r0][c0 + step_x + 1] != 0;
        let have_below_left = self.block_decoded[plane][r0 + step_y + 1][c0] != 0;
        let _ = bd;
        let filter_type = self.get_filter_type(plane);
        let bit_depth = self.bit_depth();
        let ssx = self.subsampling_x();
        let ssy = self.subsampling_y();
        let enable_edge = self.seq.enable_intra_edge_filter;
        let stride = self.plane_stride(plane);
        predict_intra(
            &mut self.planes,
            plane,
            start_x,
            start_y,
            have_left,
            have_above,
            have_above_right,
            have_below_left,
            mode,
            tx_w_log2(tx_sz),
            tx_h_log2(tx_sz),
            bit_depth,
            ssx,
            ssy,
            self.mi_cols,
            self.mi_rows,
            stride,
            self.angle_delta_y,
            self.angle_delta_uv,
            self.use_filter_intra,
            self.filter_intra_mode,
            enable_edge,
            filter_type,
        )?;

        if plane > 0 && self.uv_mode == UV_CFL_PRED {
            let cfl_luma_stride = self.plane_stride(0);
            let cfl_bit_depth = self.bit_depth();
            let cfl_ssx = self.subsampling_x();
            let cfl_ssy = self.subsampling_y();
            predict_chroma_from_luma(
                &mut self.planes,
                plane,
                start_x,
                start_y,
                tx_sz,
                self.cfl_alpha_u,
                self.cfl_alpha_v,
                self.max_luma_w,
                self.max_luma_h,
                cfl_bit_depth,
                cfl_ssx,
                cfl_ssy,
                cfl_luma_stride,
                stride,
            )?;
        }
        if plane == 0 {
            self.max_luma_w = start_x + step_x * 4;
            self.max_luma_h = start_y + step_y * 4;
        }

        if !self.skip {
            let eob = self.coeffs(plane, start_x, start_y, tx_sz)?;
            if eob > 0 {
                self.reconstruct(plane, start_x, start_y, tx_sz)?;
            }
        }
        for i in 0..step_y {
            for j in 0..step_x {
                self.block_decoded[plane][(sub_block_mi_row + i + 1) % (self.sb_size4 + 2)]
                    [(sub_block_mi_col + j + 1) % (self.sb_size4 + 2)] = 1;
            }
        }
        Ok(())
    }

    // ---- coefficient decoding --------------------------------------------

    fn get_qindex(&self, _ignore_delta_q: bool, _segment_id: usize) -> i32 {
        if self.hdr.segmentation_enabled {
            self.hdr.base_q_idx as i32
        } else {
            self.current_qindex
        }
    }

    fn get_dc_quant(&self, plane: usize) -> i32 {
        let qindex = self.get_qindex(false, self.segment_id);
        let b = match plane {
            0 => qindex + self.hdr.delta_q_y_dc,
            1 => qindex + self.hdr.delta_q_u_dc,
            _ => qindex + self.hdr.delta_q_v_dc,
        };
        let bd = ((self.bit_depth() - 8) >> 1) as usize;
        DC_QLOOKUP[bd][clip3(0, 255, b) as usize]
    }

    fn get_ac_quant(&self, plane: usize) -> i32 {
        let qindex = self.get_qindex(false, self.segment_id);
        let b = match plane {
            0 => qindex,
            1 => qindex + self.hdr.delta_q_u_ac,
            _ => qindex + self.hdr.delta_q_v_ac,
        };
        let bd = ((self.bit_depth() - 8) >> 1) as usize;
        AC_QLOOKUP[bd][clip3(0, 255, b) as usize]
    }

    fn get_tx_set(&self, tx_sz: usize) -> usize {
        let tx_sz_sqr = tx_size_sqr(tx_sz);
        let tx_sz_sqr_up = tx_size_sqr_up(tx_sz);
        if tx_sz_sqr_up > TX_32X32 {
            return TX_SET_DCTONLY;
        }
        if self.is_inter {
            if self.hdr.reduced_tx_set || tx_sz_sqr_up == TX_32X32 {
                TX_SET_INTER_3
            } else if tx_sz_sqr == TX_16X16 {
                TX_SET_INTER_2
            } else {
                TX_SET_INTER_1
            }
        } else if tx_sz_sqr_up == TX_32X32 {
            TX_SET_DCTONLY
        } else if self.hdr.reduced_tx_set {
            TX_SET_INTRA_2
        } else if tx_sz_sqr == TX_16X16 {
            TX_SET_INTRA_2
        } else {
            TX_SET_INTRA_1
        }
    }

    fn transform_type(&mut self, x4: usize, y4: usize, tx_sz: usize) {
        let set = self.get_tx_set(tx_sz);
        let qindex = self.get_qindex(false, self.segment_id);
        let tx_type = if set > 0 && qindex > 0 && !self.is_inter {
            let intra_dir = if self.use_filter_intra {
                FILTER_INTRA_MODE_TO_INTRA_DIR[self.filter_intra_mode]
            } else {
                self.y_mode
            };
            let sqr = tx_size_sqr(tx_sz);
            let sym = if set == TX_SET_INTRA_1 {
                self.sd
                    .read_symbol(&mut self.cdf.intra_tx_type_set1[sqr][intra_dir])
            } else {
                self.sd
                    .read_symbol(&mut self.cdf.intra_tx_type_set2[sqr][intra_dir])
            };
            if set == TX_SET_INTRA_1 {
                TX_TYPE_INTRA_INV_SET1[sym as usize] as usize
            } else {
                TX_TYPE_INTRA_INV_SET2[sym as usize] as usize
            }
        } else {
            DCT_DCT
        };
        for i in 0..(tx_w(tx_sz) >> 2) {
            for j in 0..(tx_h(tx_sz) >> 2) {
                self.tx_types[(y4 + j) * self.mi_cols + (x4 + i)] = tx_type as u8;
            }
        }
    }

    fn get_tx_class(tx_type: usize) -> usize {
        if matches!(tx_type, V_DCT | V_ADST | V_FLIPADST) {
            TX_CLASS_VERT
        } else if matches!(tx_type, H_DCT | H_ADST | H_FLIPADST) {
            TX_CLASS_HORIZ
        } else {
            TX_CLASS_2D
        }
    }

    fn compute_tx_type(&self, plane: usize, tx_sz: usize, block_x: usize, block_y: usize) -> usize {
        if self.lossless || tx_size_sqr_up(tx_sz) > TX_32X32 {
            return DCT_DCT;
        }
        let tx_set = self.get_tx_set(tx_sz);
        if plane == 0 {
            return self.tx_types[block_y * self.mi_cols + block_x] as usize;
        }
        if self.is_inter {
            let x4 = block_x << self.subsampling_x() as usize;
            let y4 = block_y << self.subsampling_y() as usize;
            let x4 = x4.max(self.mi_col);
            let y4 = y4.max(self.mi_row);
            let tx_type = self.tx_types[y4 * self.mi_cols + x4] as usize;
            if !is_tx_type_in_set(tx_set, tx_type, self.is_inter) {
                return DCT_DCT;
            }
            return tx_type;
        }
        DCT_DCT
    }

    fn get_scan(&self, tx_sz: usize) -> &'static [u16] {
        let tx_type = self.plane_tx_type;
        if tx_sz == TX_16X64 {
            return &DEFAULT_SCAN_16X32;
        }
        if tx_sz == TX_64X16 {
            return &DEFAULT_SCAN_32X16;
        }
        if tx_size_sqr_up(tx_sz) == TX_64X64 {
            return &DEFAULT_SCAN_32X32;
        }
        if tx_type == IDTX {
            return default_scan(tx_sz);
        }
        let prefer_row = matches!(tx_type, V_DCT | V_ADST | V_FLIPADST);
        let prefer_col = matches!(tx_type, H_DCT | H_ADST | H_FLIPADST);
        if prefer_row {
            mrow_scan(tx_sz)
        } else if prefer_col {
            mcol_scan(tx_sz)
        } else {
            default_scan(tx_sz)
        }
    }

    fn get_coeff_base_ctx(
        &self,
        tx_sz: usize,
        plane: usize,
        block_x: usize,
        block_y: usize,
        pos: usize,
        c: usize,
        is_eob: bool,
    ) -> usize {
        let adj = adjusted_tx_size(tx_sz);
        let bwl = tx_w_log2(adj);
        let width = 1usize << bwl;
        let height = tx_h(adj);
        let tx_type = self.compute_tx_type(plane, tx_sz, block_x, block_y);
        if is_eob {
            if c == 0 {
                return SIG_COEF_CONTEXTS - 4;
            }
            if c <= (height << bwl) / 8 {
                return SIG_COEF_CONTEXTS - 3;
            }
            if c <= (height << bwl) / 4 {
                return SIG_COEF_CONTEXTS - 2;
            }
            return SIG_COEF_CONTEXTS - 1;
        }
        let tx_class = Self::get_tx_class(tx_type);
        let row = pos >> bwl;
        let col = pos - (row << bwl);
        let mut mag = 0i32;
        for idx in 0..SIG_REF_DIFF_OFFSET_NUM {
            let ref_row = row as i32 + SIG_REF_DIFF_OFFSET[tx_class][idx][0];
            let ref_col = col as i32 + SIG_REF_DIFF_OFFSET[tx_class][idx][1];
            if ref_row >= 0 && ref_col >= 0 && (ref_row as usize) < height && (ref_col as usize) < width
            {
                mag += (self.quant[ref_row as usize * width + ref_col as usize].abs()).min(3);
            }
        }
        let ctx = ((mag + 1) >> 1).min(4) as usize;
        if tx_class == TX_CLASS_2D {
            if row == 0 && col == 0 {
                return 0;
            }
            return ctx + COEFF_BASE_CTX_OFFSET[tx_sz][row.min(4)][col.min(4)] as usize;
        }
        let idx = if tx_class == TX_CLASS_VERT { row } else { col };
        ctx + COEFF_BASE_POS_CTX_OFFSET[idx.min(2)] as usize
    }

    fn coeff_br_ctx(&self, tx_sz: usize, plane: usize, block_x: usize, block_y: usize, pos: usize) -> usize {
        let adj = adjusted_tx_size(tx_sz);
        let bwl = tx_w_log2(adj);
        let txw = tx_w(adj);
        let txh = tx_h(adj);
        let row = pos >> bwl;
        let col = pos - (row << bwl);
        let tx_type = self.compute_tx_type(plane, tx_sz, block_x, block_y);
        let tx_class = Self::get_tx_class(tx_type);
        let mut mag = 0i32;
        for idx in 0..3 {
            let ref_row = row as i32 + MAG_REF_OFFSET[tx_class][idx][0];
            let ref_col = col as i32 + MAG_REF_OFFSET[tx_class][idx][1];
            if ref_row >= 0 && ref_col >= 0 && (ref_row as usize) < txh && (ref_col as usize) < txw {
                mag += self.quant[ref_row as usize * txw + ref_col as usize]
                    .min(COEFF_BASE_RANGE as i32 + NUM_BASE_LEVELS as i32 + 1);
            }
        }
        let mag = ((mag + 1) >> 1).min(6) as usize;
        if pos == 0 {
            mag
        } else if tx_class == 0 {
            if row < 2 && col < 2 {
                mag + 7
            } else {
                mag + 14
            }
        } else if tx_class == 1 {
            if col == 0 {
                mag + 7
            } else {
                mag + 14
            }
        } else if row == 0 {
            mag + 7
        } else {
            mag + 14
        }
    }

    fn all_zero_ctx(&self, plane: usize, tx_sz: usize, x4: usize, y4: usize) -> usize {
        let mut max_x4 = self.mi_cols;
        let mut max_y4 = self.mi_rows;
        if plane > 0 {
            if self.subsampling_x() {
                max_x4 >>= 1;
            }
            if self.subsampling_y() {
                max_y4 >>= 1;
            }
        }
        let w = tx_w(tx_sz);
        let h = tx_h(tx_sz);
        let w4 = w >> 2;
        let h4 = h >> 2;
        let bsize = plane_residual_size(
            self.mi_size,
            plane,
            self.subsampling_x() as usize,
            self.subsampling_y() as usize,
        );
        let bw = block_w(bsize);
        let bh = block_h(bsize);
        if plane == 0 {
            let mut top = 0i32;
            let mut left = 0i32;
            for k in 0..w4 {
                if x4 + k < max_x4 {
                    top = top.max(self.above_level[plane][x4 + k]);
                }
            }
            for k in 0..h4 {
                if y4 + k < max_y4 {
                    left = left.max(self.left_level[plane][y4 + k]);
                }
            }
            top = top.min(255);
            left = left.min(255);
            if bw == w && bh == h {
                0
            } else if top == 0 && left == 0 {
                if std::env::var("OCAV1_FORCE_CTX0").is_ok() { 0 } else { 1 }
            } else if top == 0 || left == 0 {
                2 + (top.max(left) > 3) as usize
            } else if top.max(left) <= 3 {
                4
            } else if top.min(left) <= 3 {
                5
            } else {
                6
            }
        } else {
            let mut above = 0i32;
            let mut left = 0i32;
            for i in 0..w4 {
                if x4 + i < max_x4 {
                    above |= self.above_level[plane][x4 + i];
                    above |= self.above_dc[plane][x4 + i];
                }
            }
            for i in 0..h4 {
                if y4 + i < max_y4 {
                    left |= self.left_level[plane][y4 + i];
                    left |= self.left_dc[plane][y4 + i];
                }
            }
            let mut ctx = (above != 0) as usize + (left != 0) as usize;
            ctx += 7;
            if bw * bh > w * h {
                ctx += 3;
            }
            ctx
        }
    }

    fn dc_sign_ctx(&self, plane: usize, tx_sz: usize, x4: usize, y4: usize) -> usize {
        let mut max_x4 = self.mi_cols;
        let mut max_y4 = self.mi_rows;
        if plane > 0 {
            if self.subsampling_x() {
                max_x4 >>= 1;
            }
            if self.subsampling_y() {
                max_y4 >>= 1;
            }
        }
        let w4 = tx_w(tx_sz) >> 2;
        let h4 = tx_h(tx_sz) >> 2;
        let mut dc_sign = 0i32;
        for k in 0..w4 {
            if x4 + k < max_x4 {
                let sign = self.above_dc[plane][x4 + k];
                if sign == 1 {
                    dc_sign -= 1;
                } else if sign == 2 {
                    dc_sign += 1;
                }
            }
        }
        for k in 0..h4 {
            if y4 + k < max_y4 {
                let sign = self.left_dc[plane][y4 + k];
                if sign == 1 {
                    dc_sign -= 1;
                } else if sign == 2 {
                    dc_sign += 1;
                }
            }
        }
        if dc_sign < 0 {
            1
        } else if dc_sign > 0 {
            2
        } else {
            0
        }
    }

    fn coeffs(&mut self, plane: usize, start_x: usize, start_y: usize, tx_sz: usize) -> Result<usize> {
        let x4 = start_x >> 2;
        let y4 = start_y >> 2;
        let w4 = tx_w(tx_sz) >> 2;
        let h4 = tx_h(tx_sz) >> 2;
        let tx_sz_ctx = (tx_size_sqr(tx_sz) + tx_size_sqr_up(tx_sz) + 1) >> 1;
        let ptype = (plane > 0) as usize;
        let seg_eob = if tx_sz == TX_16X64 || tx_sz == TX_64X16 {
            512
        } else {
            (tx_w(tx_sz) * tx_h(tx_sz)).min(1024)
        };
        for c in self.quant[..seg_eob].iter_mut() {
            *c = 0;
        }
        let mut cul_level = 0i32;
        let mut dc_category = 0i32;

        let ctx = self.all_zero_ctx(plane, tx_sz, x4, y4);
        let all_zero = self.sd.read_symbol(&mut self.cdf.txb_skip[self.qctx][tx_sz_ctx][ctx]) != 0;
        if std::env::var("OCAV1_DEBUG").is_ok() && self.mi_row == 0 && self.mi_col == 0 && plane == 0 {
            eprintln!("az={} state={:?}", all_zero, self.sd.debug_state());
        }
        if all_zero {
            return Ok(0);
        }

        if plane == 0 {
            self.transform_type(x4, y4, tx_sz);
        }
        self.plane_tx_type = self.compute_tx_type(plane, tx_sz, x4, y4);
        let scan = self.get_scan(tx_sz);

        let eob_multisize =
            tx_w_log2(tx_sz).min(5) + tx_h_log2(tx_sz).min(5) - 4;
        let eob_ctx = if Self::get_tx_class(self.plane_tx_type) == TX_CLASS_2D {
            0
        } else {
            1
        };
        let eob_pt = match eob_multisize {
            0 => self.sd.read_symbol(&mut self.cdf.eob_pt_16[self.qctx][ptype][eob_ctx]) as usize + 1,
            1 => self.sd.read_symbol(&mut self.cdf.eob_pt_32[self.qctx][ptype][eob_ctx]) as usize + 1,
            2 => self.sd.read_symbol(&mut self.cdf.eob_pt_64[self.qctx][ptype][eob_ctx]) as usize + 1,
            3 => self.sd.read_symbol(&mut self.cdf.eob_pt_128[self.qctx][ptype][eob_ctx]) as usize + 1,
            4 => self.sd.read_symbol(&mut self.cdf.eob_pt_256[self.qctx][ptype][eob_ctx]) as usize + 1,
            5 => self.sd.read_symbol(&mut self.cdf.eob_pt_512[self.qctx][ptype]) as usize + 1,
            _ => self.sd.read_symbol(&mut self.cdf.eob_pt_1024[self.qctx][ptype]) as usize + 1,
        };

        let mut eob = if eob_pt < 2 {
            eob_pt
        } else {
            (1 << (eob_pt - 2)) + 1
        };
        let eob_shift = (eob_pt as i32 - 3).max(-1);
        if std::env::var("OCAV1_DEBUG").is_ok() && self.mi_row == 0 && self.mi_col == 0 && plane == 0 {
            eprintln!("eob_pt={} state={:?}", eob_pt, self.sd.debug_state());
        }
        if eob_shift >= 0 {
            let sym = self
                .sd
                .read_symbol(&mut self.cdf.eob_extra[self.qctx][tx_sz_ctx][ptype][(eob_pt - 3) as usize]);
            if sym != 0 {
                eob += 1 << eob_shift;
            }
            for i in 1..(eob_pt as i32 - 2).max(0) {
                let shift = (eob_pt as i32 - 2).max(0) - 1 - i;
                let bit = self.sd.read_literal(1);
                if bit != 0 {
                    eob += 1 << shift;
                }
            }
        }

        let mut c = eob as i32 - 1;
        while c >= 0 {
            let pos = scan[c as usize] as usize;
            let level;
            if c == eob as i32 - 1 {
                let ctx = self.get_coeff_base_ctx(tx_sz, plane, x4, y4, pos, c as usize, true)
                    + SIG_COEF_CONTEXTS_EOB
                    - SIG_COEF_CONTEXTS;
                let sym = self
                    .sd
                    .read_symbol(&mut self.cdf.coeff_base_eob[self.qctx][tx_sz_ctx][ptype][ctx]);
                level = sym as i32 + 1;
                if std::env::var("OCAV1_DEBUG").is_ok() && self.mi_row == 0 && self.mi_col == 0 && plane == 0 {
                    eprintln!("cbeob c={} pos={} ctx={} sym={} level={} state={:?}", c, pos, ctx, sym, level, self.sd.debug_state());
                }
            } else {
                let ctx = self.get_coeff_base_ctx(tx_sz, plane, x4, y4, pos, c as usize, false);
                level = self
                    .sd
                    .read_symbol(&mut self.cdf.coeff_base[self.qctx][tx_sz_ctx][ptype][ctx])
                    as i32;
            }
            let mut level = level;
            if level > NUM_BASE_LEVELS as i32 {
                for _ in 0..COEFF_BASE_RANGE / (BR_CDF_SIZE - 1) {
                    let ctx = self.coeff_br_ctx(tx_sz, plane, x4, y4, pos);
                    let sym = self.sd.read_symbol(
                        &mut self.cdf.coeff_br[self.qctx][tx_sz_ctx.min(TX_32X32)][ptype][ctx],
                    );
                    if std::env::var("OCAV1_DEBUG").is_ok() && self.mi_row == 0 && self.mi_col == 0 && plane == 0 {
                        eprintln!(
                            "coeff_br c={} pos={} ctx={} sym={} state={:?} row={:?}",
                            c, pos, ctx, sym, self.sd.debug_state(),
                            &self.cdf.coeff_br[self.qctx][tx_sz_ctx.min(TX_32X32)][ptype][ctx]
                        );
                    }
                    level += sym as i32;
                    if sym < (BR_CDF_SIZE - 1) as u8 {
                        break;
                    }
                }
            }
            self.quant[pos] = level;
            if std::env::var("OCAV1_DEBUG").is_ok() && self.mi_row == 0 && self.mi_col == 0 && plane == 0 {
                eprintln!("coeff c={} pos={} level={}", c, pos, level);
            }
            c -= 1;
        }

        for c in 0..eob {
            let pos = scan[c as usize] as usize;
            let sign;
            if self.quant[pos] != 0 {
                if c == 0 {
                    let ctx = self.dc_sign_ctx(plane, tx_sz, x4, y4);
                    sign = self.sd.read_symbol(&mut self.cdf.dc_sign[self.qctx][ptype][ctx]) as i32;
                } else {
                    sign = self.sd.read_literal(1) as i32;
                }
            } else {
                sign = 0;
            }
            if self.quant[pos] > (NUM_BASE_LEVELS + COEFF_BASE_RANGE) as i32 {
                let mut length = 0;
                if std::env::var("OCAV1_DEBUG").is_ok() && self.mi_row == 0 && self.mi_col == 0 && plane == 0 {
                    eprintln!("golomb start pos={} state={:?}", self.sd.position(), self.sd.debug_state());
                }
                loop {
                    length += 1;
                    let bit = self.sd.read_literal(1);
                    if bit != 0 {
                        break;
                    }
                }
                let mut x = 1i32;
                let mut i = length - 2;
                while i >= 0 {
                    let bit = self.sd.read_literal(1) as i32;
                    x = (x << 1) | bit;
                    i -= 1;
                }
                self.quant[pos] = x + COEFF_BASE_RANGE as i32 + NUM_BASE_LEVELS as i32;
                if std::env::var("OCAV1_DEBUG").is_ok() && self.mi_row == 0 && self.mi_col == 0 && plane == 0 {
                    eprintln!("golomb pos={} length={} x={} quant={}", pos, length, x, self.quant[pos]);
                }
            }
            self.quant[pos] &= 0xFFFFF;
            if pos == 0 && self.quant[pos] > 0 {
                dc_category = if sign != 0 { 1 } else { 2 };
            }
            cul_level += self.quant[pos];
            if sign != 0 {
                self.quant[pos] = -self.quant[pos];
            }
        }
        cul_level = cul_level.min(63);

        for i in 0..w4 {
            self.above_level[plane][x4 + i] = cul_level;
            self.above_dc[plane][x4 + i] = dc_category;
        }
        for i in 0..h4 {
            self.left_level[plane][y4 + i] = cul_level;
            self.left_dc[plane][y4 + i] = dc_category;
        }
        Ok(eob)
    }

    fn reconstruct(&mut self, plane: usize, start_x: usize, start_y: usize, tx_sz: usize) -> Result<()> {
        let dq_denom = match tx_sz {
            TX_32X32 | TX_16X32 | TX_32X16 | TX_16X64 | TX_64X16 => 2,
            TX_64X64 | TX_32X64 | TX_64X32 => 4,
            _ => 1,
        };
        let w = tx_w(tx_sz);
        let h = tx_h(tx_sz);
        let tw = w.min(32);
        let th = h.min(32);
        let flip_ud = matches!(
            self.plane_tx_type,
            FLIPADST_DCT | FLIPADST_ADST | V_FLIPADST | FLIPADST_FLIPADST
        );
        let flip_lr = matches!(
            self.plane_tx_type,
            DCT_FLIPADST | ADST_FLIPADST | H_FLIPADST | FLIPADST_FLIPADST
        );
        let mut dequant = [[0i32; 64]; 64];
        let lo = -(1 << (7 + self.bit_depth()));
        let hi = (1 << (7 + self.bit_depth())) - 1;
        for i in 0..th {
            for j in 0..tw {
                let q = if i == 0 && j == 0 {
                    self.get_dc_quant(plane)
                } else {
                    self.get_ac_quant(plane)
                };
                let dq = self.quant[i * tw + j] * q;
                let sign = if dq < 0 { -1 } else { 1 };
                let dq2 = sign * ((dq.abs() & 0xFFFFFF) / dq_denom);
                dequant[i][j] = clip3(lo, hi, dq2);
            }
        }
        let residual = inv_2d(tx_sz, self.plane_tx_type, self.lossless, self.bit_depth(), &mut dequant);
        if std::env::var("OCAV1_DEBUG").is_ok() && self.mi_row == 0 && self.mi_col == 0 && plane == 0 && start_x == 0 && start_y == 0 {
            eprintln!(
                "recon quant0={} dequant00={} residual00={} pred={}",
                self.quant[0], dequant[0][0], residual[0][0],
                self.planes[plane][0]
            );
        }
        let stride = self.plane_stride(plane);
        for i in 0..h {
            for j in 0..w {
                let xx = if flip_lr { w - j - 1 } else { j };
                let yy = if flip_ud { h - i - 1 } else { i };
                let py = start_y + yy;
                let px = start_x + xx;
                let v = self.planes[plane][py * stride + px] as i32 + residual[i][j];
                self.planes[plane][py * stride + px] = self.clip1(v) as u16;
            }
        }
        Ok(())
    }

    pub fn into_decoded(self) -> Decoded {
        Decoded {
            planes: self.planes,
            width: self.mi_cols * MI_SIZE,
            height: self.mi_rows * MI_SIZE,
        }
    }

    /// `exit_symbol()`: consume and verify the tile-group trailing bits.
    pub fn finish(&mut self) -> Result<()> {
        self.sd.exit_symbol()
    }
}

fn is_tx_type_in_set(tx_set: usize, tx_type: usize, is_inter: bool) -> bool {
    if is_inter {
        // Inter sets are not needed for the intra path.
        let _ = (tx_set, tx_type);
        true
    } else {
        TX_TYPE_IN_SET_INTRA[tx_set][tx_type] != 0
    }
}

fn default_scan(tx_sz: usize) -> &'static [u16] {
    match tx_sz {
        TX_4X4 => &DEFAULT_SCAN_4X4,
        TX_8X8 => &DEFAULT_SCAN_8X8,
        TX_16X16 => &DEFAULT_SCAN_16X16,
        TX_32X32 => &DEFAULT_SCAN_32X32,
        TX_64X64 => &DEFAULT_SCAN_32X32,
        TX_4X8 => &DEFAULT_SCAN_4X8,
        TX_8X4 => &DEFAULT_SCAN_8X4,
        TX_8X16 => &DEFAULT_SCAN_8X16,
        TX_16X8 => &DEFAULT_SCAN_16X8,
        TX_16X32 => &DEFAULT_SCAN_16X32,
        TX_32X16 => &DEFAULT_SCAN_32X16,
        TX_32X64 => &DEFAULT_SCAN_32X32,
        TX_64X32 => &DEFAULT_SCAN_32X32,
        TX_4X16 => &DEFAULT_SCAN_4X16,
        TX_16X4 => &DEFAULT_SCAN_16X4,
        TX_8X32 => &DEFAULT_SCAN_8X32,
        TX_32X8 => &DEFAULT_SCAN_32X8,
        _ => &DEFAULT_SCAN_4X4,
    }
}

fn mrow_scan(tx_sz: usize) -> &'static [u16] {
    match tx_sz {
        TX_4X4 => &MROW_SCAN_4X4,
        TX_8X8 => &MROW_SCAN_8X8,
        TX_16X16 => &MROW_SCAN_16X16,
        TX_4X8 => &MROW_SCAN_4X8,
        TX_8X4 => &MROW_SCAN_8X4,
        TX_8X16 => &MROW_SCAN_8X16,
        TX_16X8 => &MROW_SCAN_16X8,
        TX_16X32 => &MROW_SCAN_16X16,
        TX_32X16 => &MROW_SCAN_16X16,
        TX_4X16 => &MROW_SCAN_4X16,
        TX_16X4 => &MROW_SCAN_16X4,
        _ => &MROW_SCAN_4X4,
    }
}

fn mcol_scan(tx_sz: usize) -> &'static [u16] {
    match tx_sz {
        TX_4X4 => &MCOL_SCAN_4X4,
        TX_8X8 => &MCOL_SCAN_8X8,
        TX_16X16 => &MCOL_SCAN_16X16,
        TX_4X8 => &MCOL_SCAN_4X8,
        TX_8X4 => &MCOL_SCAN_8X4,
        TX_8X16 => &MCOL_SCAN_8X16,
        TX_16X8 => &MCOL_SCAN_16X8,
        TX_16X32 => &MCOL_SCAN_16X16,
        TX_32X16 => &MCOL_SCAN_16X16,
        TX_4X16 => &MCOL_SCAN_4X16,
        TX_16X4 => &MCOL_SCAN_16X4,
        _ => &MCOL_SCAN_4X4,
    }
}