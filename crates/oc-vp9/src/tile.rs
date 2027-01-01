//! Tile decoding (spec section 6.4): partitions, blocks, mode info,
//! residual coefficient decoding and reconstruction, for intra and
//! inter frames.

use crate::bitreader::BoolDecoder;
use crate::compressed::{
    Counts, FrameProbs, TX_MODE_SELECT,
};
use crate::error::{Error, Result};
use crate::header::FrameHeader;
use crate::predict::{predict_intra, DC_PRED};
use crate::probs::*;
use crate::probs2::*;
use crate::tables::*;
use crate::transform::{inverse_transform_2d, round2};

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
const INTER_MODE_TREE_TILE: [i32; 6] = [-2, 2, -0, 4, -1, -3];
const INTERP_FILTER_TREE_TILE: [i32; 4] = [-0, 2, -1, -2];
const MV_JOINT_TREE_TILE: [i32; 6] = [-0, 2, -1, 4, -2, -3];
const MV_CLASS_TREE_TILE: [i32; 20] = [
    -0, 2, -1, 4, 6, 8, -2, -3, 10, 12, -4, -5, -6, 14, 16, 18, -7, -8, -9, -10,
];
const MV_FR_TREE_TILE: [i32; 6] = [-0, 2, -1, 4, -2, -3];

pub const NEARESTMV: u8 = 10;
pub const NEARMV: u8 = 11;
pub const ZEROMV: u8 = 12;
pub const NEWMV: u8 = 13;
const NEARESTMV_I: i32 = 10;

const MV_JOINT_HNZVZ: i32 = 1;
const MV_JOINT_HZVNZ: i32 = 2;
const MV_JOINT_HNZVNZ: i32 = 3;

const SEG_LVL_REF_FRAME: usize = 2;

const MV_REF_BLOCKS: [[[i32; 2]; 8]; 13] = [
    [[-1, 0], [0, -1], [-1, -1], [-2, 0], [0, -2], [-2, -1], [-1, -2], [-2, -2]],
    [[-1, 0], [0, -1], [-1, -1], [-2, 0], [0, -2], [-2, -1], [-1, -2], [-2, -2]],
    [[-1, 0], [0, -1], [-1, -1], [-2, 0], [0, -2], [-2, -1], [-1, -2], [-2, -2]],
    [[-1, 0], [0, -1], [-1, -1], [-2, 0], [0, -2], [-2, -1], [-1, -2], [-2, -2]],
    [[0, -1], [-1, 0], [1, -1], [-1, -1], [0, -2], [-2, 0], [-2, -1], [-1, -2]],
    [[-1, 0], [0, -1], [-1, 1], [-1, -1], [-2, 0], [0, -2], [-1, -2], [-2, -1]],
    [[-1, 0], [0, -1], [-1, 1], [1, -1], [-1, -1], [-3, 0], [0, -3], [-3, -3]],
    [[0, -1], [-1, 0], [2, -1], [-1, -1], [-1, 1], [0, -3], [-3, 0], [-3, -3]],
    [[-1, 0], [0, -1], [-1, 2], [-1, -1], [1, -1], [-3, 0], [0, -3], [-3, -3]],
    [[-1, 1], [1, -1], [-1, 2], [2, -1], [-1, -1], [-3, 0], [0, -3], [-3, -3]],
    [[0, -1], [-1, 0], [4, -1], [-1, 2], [-1, -1], [0, -3], [-3, 0], [2, -1]],
    [[-1, 0], [0, -1], [-1, 4], [2, -1], [-1, -1], [-3, 0], [0, -3], [-1, 2]],
    [[-1, 3], [3, -1], [-1, 4], [4, -1], [-1, -1], [-1, 0], [0, -1], [-1, 6]],
];
const MODE_2_COUNTER: [u32; 14] = [9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 3, 1];
const COUNTER_TO_CONTEXT: [u8; 19] = [2, 3, 4, 1, 3, 9, 0, 9, 9, 5, 5, 9, 5, 9, 9, 9, 9, 9, 6];
const IDX_N_COLUMN_TO_SUBBLOCK: [[usize; 2]; 4] = [[1, 2], [1, 3], [3, 2], [3, 3]];

fn use_mv_hp(mv: [i32; 2]) -> bool {
    (mv[0].abs() >> 3) < 8 && (mv[1].abs() >> 3) < 8
}

fn round_mv_q2(value: i32) -> i32 {
    (if value < 0 { value - 1 } else { value + 1 }) / 2
}

fn round_mv_q4(value: i32) -> i32 {
    (if value < 0 { value - 2 } else { value + 2 }) / 4
}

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

#[inline(always)]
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

/// Unrolled token-tree decode (section 9.3.1 `token_tree`) with the
/// section 9.3.2 pareto probabilities; identical reads to `tree_decode`
/// over `TOKEN_TREE` with prob `pareto(node, cp[min(2, 1+node)])`.
#[inline]
fn decode_token(dec: &mut BoolDecoder<'_>, cp: &[u8; 3]) -> Result<usize> {
    if dec.read_bool(cp[1] as u32)? == 0 {
        return Ok(0);
    }
    if dec.read_bool(cp[2] as u32)? == 0 {
        return Ok(1);
    }
    if dec.read_bool(pareto(2, cp[2]))? == 0 {
        if dec.read_bool(pareto(3, cp[2]))? == 0 {
            return Ok(2);
        }
        if dec.read_bool(pareto(4, cp[2]))? == 0 {
            return Ok(3);
        }
        return Ok(4);
    }
    if dec.read_bool(pareto(5, cp[2]))? == 0 {
        if dec.read_bool(pareto(6, cp[2]))? == 0 {
            return Ok(5);
        }
        return Ok(6);
    }
    if dec.read_bool(pareto(7, cp[2]))? == 0 {
        if dec.read_bool(pareto(8, cp[2]))? == 0 {
            return Ok(7);
        }
        return Ok(8);
    }
    if dec.read_bool(pareto(9, cp[2]))? == 0 {
        return Ok(9);
    }
    Ok(10)
}

/// A stored reference frame: post-loop-filter planes at MI-padded
/// dimensions plus the display dimensions.
#[derive(Clone)]
pub struct StoredFrame {
    pub planes: [Vec<i32>; 3],
    pub plane_w: [usize; 3],
    pub plane_h: [usize; 3],
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub color_space: u8,
    pub color_range: bool,
}

/// A `Vec` shared between the sequential decoder and its parallel tile
/// forks without copying: clones are Arc bumps on one allocation.
///
/// # Safety contract
/// Forks write only inside their own tile rectangle (disjoint from every
/// other fork's rectangle) and read only their own writes, completed
/// previous bands, and the read-only reference frames.  Bands are
/// separated by `thread::scope` joins, so band N+1 forks only start after
/// band N's writes are visible.  No element is ever accessed by two forks
/// concurrently, which is what makes the unsafe interior mutability sound.
pub struct SharedVec<T>(std::sync::Arc<std::cell::UnsafeCell<Vec<T>>>);

impl<T> SharedVec<T> {
    pub fn new(v: Vec<T>) -> Self {
        Self(std::sync::Arc::new(std::cell::UnsafeCell::new(v)))
    }

    /// Takes the owned Vec back out.  At frame end every fork clone has
    /// been dropped, so the Arc unwraps without copying; the fallback
    /// clone only fires if a clone somehow outlives the decoder.
    pub fn into_vec(self) -> Vec<T>
    where
        T: Clone,
    {
        match std::sync::Arc::try_unwrap(self.0) {
            Ok(cell) => cell.into_inner(),
            Err(arc) => {
                // SAFETY: no other clone is accessed concurrently here;
                // the caller owns the last TileDecoder for this frame.
                unsafe { (*arc.get()).clone() }
            }
        }
    }
}

impl<T> Clone for SharedVec<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> Default for SharedVec<T> {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

// SAFETY: see the contract on SharedVec — element access is restricted to
// disjoint rectangles per fork, ordered by scope joins between bands.
unsafe impl<T: Send> Sync for SharedVec<T> {}
unsafe impl<T: Send> Send for SharedVec<T> {}

impl<T> std::ops::Deref for SharedVec<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        // SAFETY: per the SharedVec contract, no concurrent access to the
        // same element; reads of above-band rows happen after the scope
        // barrier that completed those writes.
        unsafe { &*self.0.get() }
    }
}

impl<T> std::ops::DerefMut for SharedVec<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        // SAFETY: as above; &mut self additionally guarantees this fork
        // holds the only wrapper reference it writes through.
        unsafe { &mut *self.0.get() }
    }
}

impl<T> std::ops::Index<usize> for SharedVec<T> {
    type Output = T;
    fn index(&self, idx: usize) -> &T {
        &(**self)[idx]
    }
}

impl<T> std::ops::IndexMut<usize> for SharedVec<T> {
    fn index_mut(&mut self, idx: usize) -> &mut T {
        &mut (**self)[idx]
    }
}

pub struct TileDecoder<'a> {
    hdr: &'a FrameHeader,
    probs: &'a mut FrameProbs,
    /// Working planes at MI-padded dimensions, i32 samples.
    pub planes: [SharedVec<i32>; 3],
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
    pub skips: SharedVec<u8>,
    pub tx_sizes: SharedVec<u8>,
    pub mi_sizes: SharedVec<u8>,
    pub y_modes: SharedVec<u8>,
    pub segment_ids: SharedVec<u8>,
    pub ref_frames: SharedVec<[i32; 2]>,
    pub mvs: SharedVec<[[i32; 2]; 2]>,
    pub sub_mvs: SharedVec<[[[i32; 2]; 4]; 2]>,
    pub interp_filters: SharedVec<u8>,
    sub_modes: SharedVec<[u8; 4]>,
    refs: &'a [Option<std::sync::Arc<StoredFrame>>],
    ref_width: [u32; 8],
    ref_height: [u32; 8],
    prev_mvs: std::sync::Arc<Vec<[[i32; 2]; 2]>>,
    prev_ref_frames: std::sync::Arc<Vec<[i32; 2]>>,
    prev_segment_ids: std::sync::Arc<Vec<u8>>,
    use_prev_mvs: bool,
    pub counts: Counts,
    tile_col_start: usize,
    tile_col_end: usize,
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
    is_compound: bool,
    interp_filter: u8,
    above_ref_frame: [i32; 2],
    left_ref_frame: [i32; 2],
    mode_context: [u8; 4],
    block_mvs: [[[i32; 2]; 4]; 2],
    mv_cur: [[i32; 2]; 2],
    best_mv: [[i32; 2]; 2],
    nearest_mv: [[i32; 2]; 2],
    near_mv: [[i32; 2]; 2],
    ref_list_mv: [[i32; 2]; 2],
    candidate_mv: [[i32; 2]; 2],
    candidate_frame: [i32; 2],
    ref_mv_count: usize,
    tokens: [i32; 1024],
    token_cache: [u8; 1024],
    eob_total: i32,
    scratch_pred: [Vec<i32>; 2],
    scratch_inter: Vec<i32>,
}

/// Owned results of one parallel tile, merged back by rect.  Plane and
/// mode-array writes already landed in the shared buffers, so only the
/// per-tile context rows and probability counts travel back.
struct TileResult {
    above_nonzero: [Vec<u8>; 3],
    above_partition: Vec<u8>,
    above_seg_pred: Vec<u8>,
    counts: Counts,
}

impl<'a> TileDecoder<'a> {
    pub fn new(
        hdr: &'a FrameHeader,
        probs: &'a mut FrameProbs,
        refs: &'a [Option<std::sync::Arc<StoredFrame>>],
        ref_width: [u32; 8],
        ref_height: [u32; 8],
        prev_mvs: Vec<[[i32; 2]; 2]>,
        prev_ref_frames: Vec<[i32; 2]>,
        prev_segment_ids: Vec<u8>,
        mvs: Vec<[[i32; 2]; 2]>,
        sub_mvs: Vec<[[[i32; 2]; 4]; 2]>,
        use_prev_mvs: bool,
    ) -> Self {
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
        let planes = [
            SharedVec::new(std::mem::take(&mut planes[0])),
            SharedVec::new(std::mem::take(&mut planes[1])),
            SharedVec::new(std::mem::take(&mut planes[2])),
        ];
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
            skips: SharedVec::new(vec![0; mi_cols * mi_rows]),
            tx_sizes: SharedVec::new(vec![0; mi_cols * mi_rows]),
            mi_sizes: SharedVec::new(vec![0; mi_cols * mi_rows]),
            y_modes: SharedVec::new(vec![0; mi_cols * mi_rows]),
            segment_ids: SharedVec::new(vec![0; mi_cols * mi_rows]),
            ref_frames: SharedVec::new(vec![[INTRA_FRAME, NONE_REF]; mi_cols * mi_rows]),
            mvs: SharedVec::new(mvs),
            sub_mvs: SharedVec::new(sub_mvs),
            interp_filters: SharedVec::new(vec![0; mi_cols * mi_rows]),
            sub_modes: SharedVec::new(vec![[0; 4]; mi_cols * mi_rows]),
            refs,
            ref_width,
            ref_height,
            prev_mvs: std::sync::Arc::new(prev_mvs),
            prev_ref_frames: std::sync::Arc::new(prev_ref_frames),
            prev_segment_ids: std::sync::Arc::new(prev_segment_ids),
            use_prev_mvs,
            counts: Counts::default(),
            tile_col_start: 0,
            tile_col_end: 0,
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
            is_compound: false,
            interp_filter: 0,
            above_ref_frame: [INTRA_FRAME, NONE_REF],
            left_ref_frame: [INTRA_FRAME, NONE_REF],
            mode_context: [0; 4],
            block_mvs: [[[0, 0]; 4]; 2],
            mv_cur: [[0, 0]; 2],
            best_mv: [[0, 0]; 2],
            nearest_mv: [[0, 0]; 2],
            near_mv: [[0, 0]; 2],
            ref_list_mv: [[0, 0]; 2],
            candidate_mv: [[0, 0]; 2],
            candidate_frame: [INTRA_FRAME, NONE_REF],
            ref_mv_count: 0,
            tokens: [0; 1024],
            token_cache: [0; 1024],
            eob_total: 0,
            scratch_pred: [Vec::new(), Vec::new()],
            scratch_inter: Vec::new(),
        }
    }

    pub fn decode_tiles(&mut self, data: &[u8]) -> Result<()> {
        let tile_cols = 1usize << self.hdr.tile_cols_log2;
        let tile_rows = 1usize << self.hdr.tile_rows_log2;
        // Split the tile partitions up front (sizes are explicit except
        // for the final tile, which takes the remainder).
        let mut slices: Vec<&[u8]> = Vec::with_capacity(tile_cols * tile_rows);
        let mut rest = data;
        for idx in 0..tile_cols * tile_rows {
            let last = idx == tile_cols * tile_rows - 1;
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
            slices.push(&rest[..tile_size]);
            rest = &rest[tile_size..];
        }
        self.clear_above_context();
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        if tile_cols * tile_rows > 1 && threads > 1 && self.mi_cols * self.mi_rows >= 4096 {
            self.decode_tiles_parallel(&slices, tile_cols, tile_rows, threads)
        } else {
            for tile_row in 0..tile_rows {
                for tile_col in 0..tile_cols {
                    let row_start =
                        get_tile_offset(tile_row, self.mi_rows, self.hdr.tile_rows_log2 as u32);
                    let row_end = get_tile_offset(
                        tile_row + 1,
                        self.mi_rows,
                        self.hdr.tile_rows_log2 as u32,
                    );
                    let col_start = get_tile_offset(
                        tile_col,
                        self.mi_cols,
                        self.hdr.tile_cols_log2 as u32,
                    );
                    let col_end = get_tile_offset(
                        tile_col + 1,
                        self.mi_cols,
                        self.hdr.tile_cols_log2 as u32,
                    );
                    self.tile_col_start = col_start;
                    self.tile_col_end = col_end;
                    let mut dec = BoolDecoder::new(slices[tile_row * tile_cols + tile_col])?;
                    self.decode_tile(&mut dec, row_start, row_end, col_start, col_end)?;
                    dec.exit()?;
                }
            }
            Ok(())
        }
    }

    /// Decode one tile row band in parallel: each tile runs on a forked
    /// decoder holding a band-start snapshot (above contexts, mode
    /// arrays, planes), then its rectangular results are merged back.
    /// Tiles in a band only read above-band state and their own writes,
    /// so the merged result is identical to sequential decoding.
    fn decode_tiles_parallel(
        &mut self,
        slices: &[&[u8]],
        tile_cols: usize,
        tile_rows: usize,
        threads: usize,
    ) -> Result<()> {
        for tile_row in 0..tile_rows {
            let row_start = get_tile_offset(tile_row, self.mi_rows, self.hdr.tile_rows_log2 as u32);
            let row_end =
                get_tile_offset(tile_row + 1, self.mi_rows, self.hdr.tile_rows_log2 as u32);
            let mut chunk_start = 0usize;
            while chunk_start < tile_cols {
                let this: &TileDecoder<'a> = self;
                let chunk_end = (chunk_start + threads).min(tile_cols);
                let results: Vec<Result<TileResult>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = (chunk_start..chunk_end)
                        .map(|tile_col| {
                            let col_start = get_tile_offset(
                                tile_col,
                                self.mi_cols,
                                self.hdr.tile_cols_log2 as u32,
                            );
                            let col_end = get_tile_offset(
                                tile_col + 1,
                                self.mi_cols,
                                self.hdr.tile_cols_log2 as u32,
                            );
                            let slice = slices[tile_row * tile_cols + tile_col];
                            scope.spawn(move || -> Result<TileResult> {
                                let mut probs_clone = this.probs.clone();
                                let mut td = this.fork_tile(&mut probs_clone);
                                td.tile_col_start = col_start;
                                td.tile_col_end = col_end;
                                let mut dec = BoolDecoder::new(slice)?;
                                td.decode_tile(&mut dec, row_start, row_end, col_start, col_end)?;
                                dec.exit()?;
                                Ok(td.into_result())
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                for (offset, res) in results.into_iter().enumerate() {
                    let tile_col = chunk_start + offset;
                    let col_start =
                        get_tile_offset(tile_col, self.mi_cols, self.hdr.tile_cols_log2 as u32);
                    let col_end = get_tile_offset(
                        tile_col + 1,
                        self.mi_cols,
                        self.hdr.tile_cols_log2 as u32,
                    );
                    let out = res?;
                    self.merge_tile(out, row_start, row_end, col_start, col_end);
                }
                chunk_start = chunk_end;
            }
        }
        Ok(())
    }

    /// Fork a decoder for one tile: fresh state from `new`, then the
    /// band-start snapshot of above contexts cloned over it (previous
    /// bands' results included, exactly as sequential decoding would see
    /// them).  Planes and mode arrays are shared with the parent decoder
    /// (see `SharedVec`): the fork writes only inside its tile rectangle,
    /// so no per-tile copies of the frame planes are made.
    fn fork_tile<'p>(&self, probs: &'p mut FrameProbs) -> TileDecoder<'p>
    where
        'a: 'p,
    {
        // Direct construction with cloned snapshot state (avoids the
        // double allocation of `new` followed by overwriting clones).
        let sb64_rows = self.hdr.sb64_rows as usize;
        TileDecoder {
            hdr: self.hdr,
            probs,
            planes: self.planes.clone(),
            plane_w: self.plane_w,
            plane_h: self.plane_h,
            mi_cols: self.mi_cols,
            mi_rows: self.mi_rows,
            above_partition: self.above_partition.clone(),
            left_partition: vec![0; sb64_rows * 8 + 16],
            above_nonzero: self.above_nonzero.clone(),
            left_nonzero: [
                vec![0; self.mi_rows * 2 + 16],
                vec![0; self.mi_rows * 2 + 16],
                vec![0; self.mi_rows * 2 + 16],
            ],
            above_seg_pred: self.above_seg_pred.clone(),
            left_seg_pred: vec![0; self.mi_rows + 16],
            skips: self.skips.clone(),
            tx_sizes: self.tx_sizes.clone(),
            mi_sizes: self.mi_sizes.clone(),
            y_modes: self.y_modes.clone(),
            segment_ids: self.segment_ids.clone(),
            ref_frames: self.ref_frames.clone(),
            mvs: self.mvs.clone(),
            sub_mvs: self.sub_mvs.clone(),
            interp_filters: self.interp_filters.clone(),
            sub_modes: self.sub_modes.clone(),
            refs: self.refs,
            ref_width: self.ref_width,
            ref_height: self.ref_height,
            prev_mvs: self.prev_mvs.clone(),
            prev_ref_frames: self.prev_ref_frames.clone(),
            prev_segment_ids: self.prev_segment_ids.clone(),
            use_prev_mvs: self.use_prev_mvs,
            counts: Counts::default(),
            tile_col_start: 0,
            tile_col_end: 0,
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
            is_compound: false,
            interp_filter: 0,
            above_ref_frame: [INTRA_FRAME, NONE_REF],
            left_ref_frame: [INTRA_FRAME, NONE_REF],
            mode_context: [0; 4],
            block_mvs: [[[0, 0]; 4]; 2],
            mv_cur: [[0, 0]; 2],
            best_mv: [[0, 0]; 2],
            nearest_mv: [[0, 0]; 2],
            near_mv: [[0, 0]; 2],
            ref_list_mv: [[0, 0]; 2],
            candidate_mv: [[0, 0]; 2],
            candidate_frame: [INTRA_FRAME, NONE_REF],
            ref_mv_count: 0,
            tokens: [0; 1024],
            token_cache: [0; 1024],
            eob_total: 0,
            scratch_pred: [Vec::new(), Vec::new()],
            scratch_inter: Vec::new(),
        }
    }

    fn into_result(self) -> TileResult {
        let TileDecoder {
            above_nonzero,
            above_partition,
            above_seg_pred,
            counts,
            ..
        } = self;
        TileResult {
            above_nonzero,
            above_partition,
            above_seg_pred,
            counts,
        }
    }

    fn merge_tile(&mut self, res: TileResult, r0: usize, r1: usize, c0: usize, c1: usize) {
        // Plane and mode-array writes already landed in the shared buffers
        // (see SharedVec); only the per-tile context rows travel back.
        let _ = (r0, r1);
        for plane in 0..3 {
            let (subx, _suby) = plane_subsampling(self.hdr, plane);
            let a0 = ((c0 * 8) >> subx) >> 2;
            let a1 = ((c1 * 8) >> subx) >> 2;
            self.above_nonzero[plane][a0..a1].copy_from_slice(&res.above_nonzero[plane][a0..a1]);
        }
        self.above_partition[c0..c1].copy_from_slice(&res.above_partition[c0..c1]);
        self.above_seg_pred[c0..c1].copy_from_slice(&res.above_seg_pred[c0..c1]);
        self.counts.add(&res.counts);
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
        let pctx = self.partition_ctx(r, c, bsize);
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
        self.counts.partition[pctx][partition as usize] += 1;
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
        if self.hdr.frame_is_intra {
            self.mode_info_intra(dec)?;
        } else {
            self.mode_info_inter(dec)?;
        }
        self.eob_total = 0;
        self.residual(dec)?;
        if self.is_inter && subsize >= BLOCK_8X8 && self.eob_total == 0 {
            self.skip = true;
        }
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
                    self.interp_filters[i] = self.interp_filter;
                    if self.is_inter {
                        for rl in 0..2 {
                            self.mvs[i][rl] = self.block_mvs[rl][3];
                            self.sub_mvs[i][rl] = self.block_mvs[rl];
                        }
                    }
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
        self.read_skip(dec)?;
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

    fn read_skip(&mut self, dec: &mut BoolDecoder<'_>) -> Result<()> {
        if self.seg_feature_active(SEG_LVL_SKIP) {
            self.skip = true;
            return Ok(());
        }
        let mut ctx = 0usize;
        if self.avail_u {
            ctx += self.skips[self.idx(self.mi_row - 1, self.mi_col)] as usize;
        }
        if self.avail_l {
            ctx += self.skips[self.idx(self.mi_row, self.mi_col - 1)] as usize;
        }
        let skip_prob = self.probs.skip_prob[ctx];
        let value = tree_decode(dec, &BINARY_TREE, |_| Ok(skip_prob as u32))?;
        self.counts.skip[ctx][value as usize] += 1;
        self.skip = value != 0;
        Ok(())
    }

    fn sign_bias(&self, logical: i32) -> i32 {
        self.hdr.ref_frame_sign_bias[(logical - 1) as usize] as i32
    }

    fn get_segment_id(&self) -> u8 {
        let bw = NUM_8X8_BLOCKS_WIDE_LOOKUP[self.mi_size];
        let bh = NUM_8X8_BLOCKS_HIGH_LOOKUP[self.mi_size];
        let xmis = bw.min(self.mi_cols - self.mi_col);
        let ymis = bh.min(self.mi_rows - self.mi_row);
        let mut seg = 7u8;
        for y in 0..ymis {
            for x in 0..xmis {
                let v = self
                    .prev_segment_ids
                    .get((self.mi_row + y) * self.mi_cols + self.mi_col + x)
                    .copied()
                    .unwrap_or(0);
                seg = seg.min(v);
            }
        }
        seg
    }

    fn inter_segment_id(&mut self, dec: &mut BoolDecoder<'_>) -> Result<()> {
        if !self.hdr.segmentation.enabled {
            self.segment_id = 0;
            return Ok(());
        }
        let predicted = self.get_segment_id();
        if self.hdr.segmentation.update_map {
            if self.hdr.segmentation.temporal_update {
                let ctx = (self.left_seg_pred[self.mi_row] + self.above_seg_pred[self.mi_col]) as usize;
                let pred_prob = self.hdr.segmentation.pred_prob[ctx];
                let seg_id_predicted =
                    tree_decode(dec, &BINARY_TREE, |_| Ok(pred_prob as u32))? as u8;
                self.segment_id = if seg_id_predicted != 0 {
                    predicted
                } else {
                    let tree_probs = self.hdr.segmentation.tree_probs;
                    tree_decode(dec, &SEGMENT_TREE, |node| Ok(tree_probs[node as usize] as u32))?
                        as u8
                };
                for i in 0..NUM_8X8_BLOCKS_WIDE_LOOKUP[self.mi_size] {
                    self.above_seg_pred[self.mi_col + i] = seg_id_predicted;
                }
                for i in 0..NUM_8X8_BLOCKS_HIGH_LOOKUP[self.mi_size] {
                    self.left_seg_pred[self.mi_row + i] = seg_id_predicted;
                }
            } else {
                let tree_probs = self.hdr.segmentation.tree_probs;
                self.segment_id =
                    tree_decode(dec, &SEGMENT_TREE, |node| Ok(tree_probs[node as usize] as u32))?
                        as u8;
            }
        } else {
            self.segment_id = predicted;
        }
        Ok(())
    }

    fn read_is_inter(&mut self, dec: &mut BoolDecoder<'_>) -> Result<()> {
        if self.seg_feature_active(SEG_LVL_REF_FRAME) {
            self.is_inter =
                self.hdr.segmentation.feature_data[self.segment_id as usize][SEG_LVL_REF_FRAME]
                    != INTRA_FRAME;
            return Ok(());
        }
        let above_intra = self.above_ref_frame[0] <= INTRA_FRAME;
        let left_intra = self.left_ref_frame[0] <= INTRA_FRAME;
        let ctx = if self.avail_u && self.avail_l {
            if left_intra && above_intra {
                3
            } else {
                usize::from(left_intra || above_intra)
            }
        } else if self.avail_u || self.avail_l {
            2 * usize::from(if self.avail_u { above_intra } else { left_intra })
        } else {
            0
        };
        let p = self.probs.is_inter_prob[ctx];
        let value = tree_decode(dec, &BINARY_TREE, |_| Ok(p as u32))?;
        self.counts.is_inter[ctx][value as usize] += 1;
        self.is_inter = value != 0;
        Ok(())
    }

    fn intra_block_mode_info(&mut self, dec: &mut BoolDecoder<'_>) -> Result<()> {
        self.ref_frame = [INTRA_FRAME, NONE_REF];
        self.is_inter = false;
        self.is_compound = false;
        if self.mi_size >= BLOCK_8X8 {
            let ctx = SIZE_GROUP_LOOKUP[self.mi_size];
            let probs = &self.probs.y_mode_probs[ctx];
            self.y_mode = tree_decode(dec, &INTRA_MODE_TREE, |node| {
                Ok(probs[node as usize] as u32)
            })? as u8;
            self.counts.intra_mode[ctx][self.y_mode as usize] += 1;
            self.sub_modes_cur = [self.y_mode; 4];
        } else {
            let num4x4w = NUM_4X4_BLOCKS_WIDE_LOOKUP[self.mi_size];
            let num4x4h = NUM_4X4_BLOCKS_HIGH_LOOKUP[self.mi_size];
            let mut idy = 0;
            while idy < 2 {
                let mut idx = 0;
                while idx < 2 {
                    let probs = &self.probs.y_mode_probs[0];
                    let mode = tree_decode(dec, &INTRA_MODE_TREE, |node| {
                        Ok(probs[node as usize] as u32)
                    })? as u8;
                    self.counts.intra_mode[0][mode as usize] += 1;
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
        let y_mode = self.y_mode;
        let probs = &self.probs.uv_mode_probs[y_mode as usize];
        self.uv_mode = tree_decode(dec, &INTRA_MODE_TREE, |node| {
            Ok(probs[node as usize] as u32)
        })? as u8;
        self.counts.uv_mode[y_mode as usize][self.uv_mode as usize] += 1;
        Ok(())
    }

    fn comp_mode_ctx(&self) -> usize {
        let above_intra = self.above_ref_frame[0] <= INTRA_FRAME;
        let left_intra = self.left_ref_frame[0] <= INTRA_FRAME;
        let above_single = self.above_ref_frame[1] <= NONE_REF;
        let left_single = self.left_ref_frame[1] <= NONE_REF;
        let fixed = self.probs.comp_fixed_ref;
        if self.avail_u && self.avail_l {
            if above_single && left_single {
                usize::from(
                    (self.above_ref_frame[0] == fixed) ^ (self.left_ref_frame[0] == fixed),
                )
            } else if above_single {
                2 + usize::from(self.above_ref_frame[0] == fixed || above_intra)
            } else if left_single {
                2 + usize::from(self.left_ref_frame[0] == fixed || left_intra)
            } else {
                4
            }
        } else if self.avail_u {
            if above_single {
                usize::from(self.above_ref_frame[0] == fixed)
            } else {
                3
            }
        } else if self.avail_l {
            if left_single {
                usize::from(self.left_ref_frame[0] == fixed)
            } else {
                3
            }
        } else {
            1
        }
    }

    fn comp_ref_ctx(&self) -> usize {
        let above_intra = self.above_ref_frame[0] <= INTRA_FRAME;
        let left_intra = self.left_ref_frame[0] <= INTRA_FRAME;
        let above_single = self.above_ref_frame[1] <= NONE_REF;
        let left_single = self.left_ref_frame[1] <= NONE_REF;
        let fixed = self.probs.comp_fixed_ref;
        let var1 = self.probs.comp_var_ref[1];
        let fix_idx = self.sign_bias(fixed) as usize;
        let var_idx = 1 - fix_idx;
        if self.avail_u && self.avail_l {
            if above_intra && left_intra {
                2
            } else if left_intra {
                if above_single {
                    1 + 2 * usize::from(self.above_ref_frame[0] != var1)
                } else {
                    1 + 2 * usize::from(self.above_ref_frame[var_idx] != var1)
                }
            } else if above_intra {
                if left_single {
                    1 + 2 * usize::from(self.left_ref_frame[0] != var1)
                } else {
                    1 + 2 * usize::from(self.left_ref_frame[var_idx] != var1)
                }
            } else {
                let vrfa = if above_single {
                    self.above_ref_frame[0]
                } else {
                    self.above_ref_frame[var_idx]
                };
                let vrfl = if left_single {
                    self.left_ref_frame[0]
                } else {
                    self.left_ref_frame[var_idx]
                };
                if vrfa == vrfl && var1 == vrfa {
                    0
                } else if left_single && above_single {
                    if (vrfa == fixed && vrfl == self.probs.comp_var_ref[0])
                        || (vrfl == fixed && vrfa == self.probs.comp_var_ref[0])
                    {
                        4
                    } else if vrfa == vrfl {
                        3
                    } else {
                        1
                    }
                } else if left_single || above_single {
                    let vrfc = if left_single { vrfa } else { vrfl };
                    let rfs = if above_single { vrfa } else { vrfl };
                    if vrfc == var1 && rfs != var1 {
                        1
                    } else if rfs == var1 && vrfc != var1 {
                        2
                    } else {
                        4
                    }
                } else if vrfa == vrfl {
                    4
                } else {
                    2
                }
            }
        } else if self.avail_u {
            if above_intra {
                2
            } else if above_single {
                3 * usize::from(self.above_ref_frame[0] != var1)
            } else {
                4 * usize::from(self.above_ref_frame[var_idx] != var1)
            }
        } else if self.avail_l {
            if left_intra {
                2
            } else if left_single {
                3 * usize::from(self.left_ref_frame[0] != var1)
            } else {
                4 * usize::from(self.left_ref_frame[var_idx] != var1)
            }
        } else {
            2
        }
    }

    fn single_ref_p1_ctx(&self) -> usize {
        let above_intra = self.above_ref_frame[0] <= INTRA_FRAME;
        let left_intra = self.left_ref_frame[0] <= INTRA_FRAME;
        let above_single = self.above_ref_frame[1] <= NONE_REF;
        let left_single = self.left_ref_frame[1] <= NONE_REF;
        if self.avail_u && self.avail_l {
            if above_intra && left_intra {
                2
            } else if left_intra {
                if above_single {
                    4 * usize::from(self.above_ref_frame[0] == LAST_FRAME)
                } else {
                    1 + usize::from(
                        self.above_ref_frame[0] == LAST_FRAME
                            || self.above_ref_frame[1] == LAST_FRAME,
                    )
                }
            } else if above_intra {
                if left_single {
                    4 * usize::from(self.left_ref_frame[0] == LAST_FRAME)
                } else {
                    1 + usize::from(
                        self.left_ref_frame[0] == LAST_FRAME
                            || self.left_ref_frame[1] == LAST_FRAME,
                    )
                }
            } else if above_single && left_single {
                2 * usize::from(self.above_ref_frame[0] == LAST_FRAME)
                    + 2 * usize::from(self.left_ref_frame[0] == LAST_FRAME)
            } else if !above_single && !left_single {
                1 + usize::from(
                    self.above_ref_frame[0] == LAST_FRAME
                        || self.above_ref_frame[1] == LAST_FRAME
                        || self.left_ref_frame[0] == LAST_FRAME
                        || self.left_ref_frame[1] == LAST_FRAME,
                )
            } else {
                let (rfs, crf1, crf2) = if above_single {
                    (
                        self.above_ref_frame[0],
                        self.left_ref_frame[0],
                        self.left_ref_frame[1],
                    )
                } else {
                    (
                        self.left_ref_frame[0],
                        self.above_ref_frame[0],
                        self.above_ref_frame[1],
                    )
                };
                if rfs == LAST_FRAME {
                    3 + usize::from(crf1 == LAST_FRAME || crf2 == LAST_FRAME)
                } else {
                    usize::from(crf1 == LAST_FRAME || crf2 == LAST_FRAME)
                }
            }
        } else if self.avail_u {
            if above_intra {
                2
            } else if above_single {
                4 * usize::from(self.above_ref_frame[0] == LAST_FRAME)
            } else {
                1 + usize::from(
                    self.above_ref_frame[0] == LAST_FRAME
                        || self.above_ref_frame[1] == LAST_FRAME,
                )
            }
        } else if self.avail_l {
            if left_intra {
                2
            } else if left_single {
                4 * usize::from(self.left_ref_frame[0] == LAST_FRAME)
            } else {
                1 + usize::from(
                    self.left_ref_frame[0] == LAST_FRAME
                        || self.left_ref_frame[1] == LAST_FRAME,
                )
            }
        } else {
            2
        }
    }

    fn single_ref_p2_ctx(&self) -> usize {
        let above_intra = self.above_ref_frame[0] <= INTRA_FRAME;
        let left_intra = self.left_ref_frame[0] <= INTRA_FRAME;
        let above_single = self.above_ref_frame[1] <= NONE_REF;
        let left_single = self.left_ref_frame[1] <= NONE_REF;
        if self.avail_u && self.avail_l {
            if above_intra && left_intra {
                2
            } else if left_intra {
                if above_single {
                    if self.above_ref_frame[0] == LAST_FRAME {
                        3
                    } else {
                        4 * usize::from(self.above_ref_frame[0] == GOLDEN_FRAME)
                    }
                } else {
                    1 + 2 * usize::from(
                        self.above_ref_frame[0] == GOLDEN_FRAME
                            || self.above_ref_frame[1] == GOLDEN_FRAME,
                    )
                }
            } else if above_intra {
                if left_single {
                    if self.left_ref_frame[0] == LAST_FRAME {
                        3
                    } else {
                        4 * usize::from(self.left_ref_frame[0] == GOLDEN_FRAME)
                    }
                } else {
                    1 + 2 * usize::from(
                        self.left_ref_frame[0] == GOLDEN_FRAME
                            || self.left_ref_frame[1] == GOLDEN_FRAME,
                    )
                }
            } else if above_single && left_single {
                if self.above_ref_frame[0] == LAST_FRAME
                    && self.left_ref_frame[0] == LAST_FRAME
                {
                    3
                } else if self.above_ref_frame[0] == LAST_FRAME {
                    4 * usize::from(self.left_ref_frame[0] == GOLDEN_FRAME)
                } else if self.left_ref_frame[0] == LAST_FRAME {
                    4 * usize::from(self.above_ref_frame[0] == GOLDEN_FRAME)
                } else {
                    2 * usize::from(self.above_ref_frame[0] == GOLDEN_FRAME)
                        + 2 * usize::from(self.left_ref_frame[0] == GOLDEN_FRAME)
                }
            } else if !above_single && !left_single {
                if self.above_ref_frame == self.left_ref_frame {
                    3 * usize::from(
                        self.above_ref_frame[0] == GOLDEN_FRAME
                            || self.above_ref_frame[1] == GOLDEN_FRAME,
                    )
                } else {
                    2
                }
            } else {
                let (rfs, crf1, crf2) = if above_single {
                    (
                        self.above_ref_frame[0],
                        self.left_ref_frame[0],
                        self.left_ref_frame[1],
                    )
                } else {
                    (
                        self.left_ref_frame[0],
                        self.above_ref_frame[0],
                        self.above_ref_frame[1],
                    )
                };
                if rfs == GOLDEN_FRAME {
                    3 + usize::from(crf1 == GOLDEN_FRAME || crf2 == GOLDEN_FRAME)
                } else if rfs == ALTREF_FRAME {
                    usize::from(crf1 == GOLDEN_FRAME || crf2 == GOLDEN_FRAME)
                } else {
                    1 + 2 * usize::from(crf1 == GOLDEN_FRAME || crf2 == GOLDEN_FRAME)
                }
            }
        } else if self.avail_u {
            if above_intra
                || (self.above_ref_frame[0] == LAST_FRAME && above_single)
            {
                2
            } else if above_single {
                4 * usize::from(self.above_ref_frame[0] == GOLDEN_FRAME)
            } else {
                3 * usize::from(
                    self.above_ref_frame[0] == GOLDEN_FRAME
                        || self.above_ref_frame[1] == GOLDEN_FRAME,
                )
            }
        } else if self.avail_l {
            if left_intra || (self.left_ref_frame[0] == LAST_FRAME && left_single) {
                2
            } else if left_single {
                4 * usize::from(self.left_ref_frame[0] == GOLDEN_FRAME)
            } else {
                3 * usize::from(
                    self.left_ref_frame[0] == GOLDEN_FRAME
                        || self.left_ref_frame[1] == GOLDEN_FRAME,
                )
            }
        } else {
            2
        }
    }

    fn read_ref_frames(&mut self, dec: &mut BoolDecoder<'_>) -> Result<()> {
        if self.seg_feature_active(SEG_LVL_REF_FRAME) {
            self.ref_frame[0] = self.hdr.segmentation.feature_data[self.segment_id as usize]
                [SEG_LVL_REF_FRAME];
            self.ref_frame[1] = NONE_REF;
            return Ok(());
        }
        let comp_mode = if self.probs.reference_mode == crate::compressed::REFERENCE_MODE_SELECT {
            let ctx = self.comp_mode_ctx();
            let p = self.probs.comp_mode_prob[ctx];
            let v = tree_decode(dec, &BINARY_TREE, |_| Ok(p as u32))?;
            self.counts.comp_mode[ctx][v as usize] += 1;
            v as u8
        } else {
            self.probs.reference_mode
        };
        if comp_mode == crate::compressed::COMPOUND_REFERENCE {
            let idx = self.sign_bias(self.probs.comp_fixed_ref) as usize;
            let ctx = self.comp_ref_ctx();
            let p = self.probs.comp_ref_prob[ctx];
            let comp_ref = tree_decode(dec, &BINARY_TREE, |_| Ok(p as u32))?;
            self.counts.comp_ref[ctx][comp_ref as usize] += 1;
            self.ref_frame[idx] = self.probs.comp_fixed_ref;
            self.ref_frame[1 - idx] = self.probs.comp_var_ref[comp_ref as usize];
        } else {
            let ctx1 = self.single_ref_p1_ctx();
            let p1p = self.probs.single_ref_prob[ctx1][0];
            let p1 = tree_decode(dec, &BINARY_TREE, |_| Ok(p1p as u32))?;
            self.counts.single_ref[ctx1][0][p1 as usize] += 1;
            if p1 != 0 {
                let ctx2 = self.single_ref_p2_ctx();
                let p2p = self.probs.single_ref_prob[ctx2][1];
                let p2 = tree_decode(dec, &BINARY_TREE, |_| Ok(p2p as u32))?;
                self.counts.single_ref[ctx2][1][p2 as usize] += 1;
                self.ref_frame[0] = if p2 != 0 { ALTREF_FRAME } else { GOLDEN_FRAME };
            } else {
                self.ref_frame[0] = LAST_FRAME;
            }
            self.ref_frame[1] = NONE_REF;
        }
        Ok(())
    }

    fn is_inside(&self, cr: i32, cc: i32) -> bool {
        cr >= 0
            && (cr as usize) < self.mi_rows
            && cc >= self.tile_col_start as i32
            && (cc as usize) < self.tile_col_end
    }

    fn clamp_mv_row(&self, mvec: i32, border: i32) -> i32 {
        let bh = NUM_8X8_BLOCKS_HIGH_LOOKUP[self.mi_size] as i32;
        let top = -((self.mi_row as i32 * 8) * 8);
        let bottom = ((self.mi_rows as i32 - bh - self.mi_row as i32) * 8) * 8;
        mvec.clamp(top - border, bottom + border)
    }

    fn clamp_mv_col(&self, mvec: i32, border: i32) -> i32 {
        let bw = NUM_8X8_BLOCKS_WIDE_LOOKUP[self.mi_size] as i32;
        let left = -((self.mi_col as i32 * 8) * 8);
        let right = ((self.mi_cols as i32 - bw - self.mi_col as i32) * 8) * 8;
        mvec.clamp(left - border, right + border)
    }

    fn clamp_mv_ref(&mut self, i: usize) {
        self.ref_list_mv[i][0] = self.clamp_mv_row(self.ref_list_mv[i][0], 128);
        self.ref_list_mv[i][1] = self.clamp_mv_col(self.ref_list_mv[i][1], 128);
    }

    fn add_mv_ref_list(&mut self, ref_list: usize) {
        if self.ref_mv_count >= 2 {
            return;
        }
        if self.ref_mv_count > 0 && self.candidate_mv[ref_list] == self.ref_list_mv[0] {
            return;
        }
        self.ref_list_mv[self.ref_mv_count] = self.candidate_mv[ref_list];
        self.ref_mv_count += 1;
    }

    fn get_block_mv(&mut self, cr: usize, cc: usize, ref_list: usize, use_prev: bool) {
        let idx = self.idx(cr, cc);
        if use_prev {
            self.candidate_mv[ref_list] =
                self.prev_mvs.get(idx).copied().unwrap_or([[0, 0], [0, 0]])[ref_list];
            self.candidate_frame[ref_list] =
                self.prev_ref_frames.get(idx).copied().unwrap_or([INTRA_FRAME, NONE_REF])[ref_list];
        } else {
            self.candidate_mv[ref_list] = self.mvs[idx][ref_list];
            self.candidate_frame[ref_list] = self.ref_frames[idx][ref_list];
        }
    }

    fn get_sub_block_mv(
        &mut self,
        cr: usize,
        cc: usize,
        ref_list: usize,
        delta_col: i32,
        block: i32,
    ) {
        let idx = if block >= 0 {
            IDX_N_COLUMN_TO_SUBBLOCK[block as usize][usize::from(delta_col == 0)]
        } else {
            3
        };
        self.candidate_mv[ref_list] = self.sub_mvs[self.idx(cr, cc)][ref_list][idx];
    }

    fn if_same_ref_frame_add_mv(
        &mut self,
        cr: usize,
        cc: usize,
        ref_frame: i32,
        use_prev: bool,
    ) {
        for j in 0..2 {
            self.get_block_mv(cr, cc, j, use_prev);
            if self.candidate_frame[j] == ref_frame {
                self.add_mv_ref_list(j);
                return;
            }
        }
    }

    fn sign_flip_mv(&mut self, ref_list: usize, ref_frame: i32) {
        let cand_frame = self.candidate_frame[ref_list];
        if cand_frame > INTRA_FRAME && self.sign_bias(cand_frame) != self.sign_bias(ref_frame) {
            self.candidate_mv[ref_list][0] = -self.candidate_mv[ref_list][0];
            self.candidate_mv[ref_list][1] = -self.candidate_mv[ref_list][1];
        }
    }

    fn if_diff_ref_frame_add_mv(
        &mut self,
        cr: usize,
        cc: usize,
        ref_frame: i32,
        use_prev: bool,
    ) {
        for j in 0..2 {
            self.get_block_mv(cr, cc, j, use_prev);
        }
        let mvs_same = self.candidate_mv[0] == self.candidate_mv[1];
        if self.candidate_frame[0] > INTRA_FRAME && self.candidate_frame[0] != ref_frame {
            self.sign_flip_mv(0, ref_frame);
            self.add_mv_ref_list(0);
        }
        if self.candidate_frame[1] > INTRA_FRAME
            && self.candidate_frame[1] != ref_frame
            && !mvs_same
        {
            self.sign_flip_mv(1, ref_frame);
            self.add_mv_ref_list(1);
        }
    }

    fn find_mv_refs(&mut self, ref_frame: i32, block: i32) {
        self.ref_mv_count = 0;
        let mut different_ref = false;
        let mut context_counter = 0i32;
        self.ref_list_mv = [[0, 0], [0, 0]];
        let search = MV_REF_BLOCKS[self.mi_size];
        for i in 0..2 {
            let cr = self.mi_row as i32 + search[i][0];
            let cc = self.mi_col as i32 + search[i][1];
            if self.is_inside(cr, cc) {
                different_ref = true;
                let (cr_u, cc_u) = (cr as usize, cc as usize);
                context_counter +=
                    MODE_2_COUNTER[self.y_modes[self.idx(cr_u, cc_u)] as usize] as i32;
                for j in 0..2 {
                    if self.ref_frames[self.idx(cr_u, cc_u)][j] == ref_frame {
                        self.get_sub_block_mv(cr_u, cc_u, j, search[i][1], block);
                        self.add_mv_ref_list(j);
                        break;
                    }
                }
            }
        }
        for i in 2..8 {
            let cr = self.mi_row as i32 + search[i][0];
            let cc = self.mi_col as i32 + search[i][1];
            if self.is_inside(cr, cc) {
                different_ref = true;
                if self.ref_mv_count < 2 {
                    self.if_same_ref_frame_add_mv(cr as usize, cc as usize, ref_frame, false);
                }
            }
        }
        if self.use_prev_mvs && self.ref_mv_count < 2 {
            self.if_same_ref_frame_add_mv(self.mi_row, self.mi_col, ref_frame, true);
        }
        if different_ref {
            for i in 0..8 {
                if self.ref_mv_count >= 2 {
                    break;
                }
                let cr = self.mi_row as i32 + search[i][0];
                let cc = self.mi_col as i32 + search[i][1];
                if self.is_inside(cr, cc) {
                    self.if_diff_ref_frame_add_mv(cr as usize, cc as usize, ref_frame, false);
                }
            }
        }
        if self.use_prev_mvs && self.ref_mv_count < 2 {
            self.if_diff_ref_frame_add_mv(self.mi_row, self.mi_col, ref_frame, true);
        }
        self.mode_context[ref_frame as usize] =
            COUNTER_TO_CONTEXT[context_counter.clamp(0, 18) as usize];
        for i in 0..2 {
            self.clamp_mv_ref(i);
        }
    }

    fn find_best_ref_mvs(&mut self, ref_list: usize) {
        for i in 0..2 {
            let (mut drow, mut dcol) = (self.ref_list_mv[i][0], self.ref_list_mv[i][1]);
            if !self.hdr.allow_high_precision_mv || !use_mv_hp(self.ref_list_mv[i]) {
                if drow & 1 != 0 {
                    drow += if drow > 0 { -1 } else { 1 };
                }
                if dcol & 1 != 0 {
                    dcol += if dcol > 0 { -1 } else { 1 };
                }
            }
            self.ref_list_mv[i][0] = self.clamp_mv_row(drow, (160 - 4) << 3);
            self.ref_list_mv[i][1] = self.clamp_mv_col(dcol, (160 - 4) << 3);
        }
        self.nearest_mv[ref_list] = self.ref_list_mv[0];
        self.near_mv[ref_list] = self.ref_list_mv[1];
        self.best_mv[ref_list] = self.ref_list_mv[0];
    }

    fn append_sub8x8_mvs(&mut self, block: usize, ref_list: usize) {
        let rf = self.ref_frame[ref_list];
        self.find_mv_refs(rf, block as i32);
        let mut sub: [[i32; 2]; 2] = [[0, 0], [0, 0]];
        let mut dst = 0usize;
        if block == 0 {
            for item in self.ref_list_mv.iter() {
                let v = *item;
                sub[dst] = v;
                dst += 1;
            }
        } else if block <= 2 {
            sub[dst] = self.block_mvs[ref_list][0];
            dst += 1;
        } else {
            sub[dst] = self.block_mvs[ref_list][2];
            dst += 1;
            for idx in (0..2).rev() {
                if dst < 2 && self.block_mvs[ref_list][idx] != sub[0] {
                    sub[dst] = self.block_mvs[ref_list][idx];
                    dst += 1;
                }
            }
        }
        for n in 0..2 {
            if dst < 2 && self.ref_list_mv[n] != sub[0] {
                sub[dst] = self.ref_list_mv[n];
                dst += 1;
            }
        }
        if dst < 2 {
            sub[dst] = [0, 0];
        }
        self.nearest_mv[ref_list] = sub[0];
        self.near_mv[ref_list] = sub[1];
    }

    fn read_mv_component(
        &mut self,
        dec: &mut BoolDecoder<'_>,
        comp: usize,
        use_hp: bool,
    ) -> Result<i32> {
        let sign_prob = self.probs.mv_sign_prob[comp];
        let sign = tree_decode(dec, &BINARY_TREE, |_| Ok(sign_prob as u32))?;
        self.counts.mv_sign[comp][sign as usize] += 1;
        let class_probs = &self.probs.mv_class_probs[comp];
        let class = tree_decode(dec, &MV_CLASS_TREE_TILE, |node| {
            Ok(class_probs[node as usize] as u32)
        })?;
        self.counts.mv_class[comp][class as usize] += 1;
        let mag: i32 = if class == 0 {
            let bit_p = self.probs.mv_class0_bit_prob[comp];
            let bit = tree_decode(dec, &BINARY_TREE, |_| Ok(bit_p as u32))?;
            self.counts.mv_class0_bit[comp][bit as usize] += 1;
            let fr_probs = &self.probs.mv_class0_fr_probs[comp][bit as usize];
            let fr = tree_decode(dec, &MV_FR_TREE_TILE, |node| {
                Ok(fr_probs[node as usize] as u32)
            })?;
            self.counts.mv_class0_fr[comp][bit as usize][fr as usize] += 1;
            let hp = if use_hp {
                let hp_p = self.probs.mv_class0_hp_prob[comp];
                let v = tree_decode(dec, &BINARY_TREE, |_| Ok(hp_p as u32))?;
                v
            } else {
                1
            };
            self.counts.mv_class0_hp[comp][hp as usize] += 1;
            ((bit << 3) | (fr << 1) | hp) + 1
        } else {
            let mut d: i32 = 0;
            for i in 0..class {
                let bit_p = self.probs.mv_bits_prob[comp][i as usize];
                let bit = tree_decode(dec, &BINARY_TREE, |_| Ok(bit_p as u32))?;
                self.counts.mv_bits[comp][i as usize][bit as usize] += 1;
                d |= bit << i;
            }
            let mut mag = 2 << (class + 2);
            let fr_probs = &self.probs.mv_fr_probs[comp];
            let fr = tree_decode(dec, &MV_FR_TREE_TILE, |node| {
                Ok(fr_probs[node as usize] as u32)
            })?;
            self.counts.mv_fr[comp][fr as usize] += 1;
            let hp = if use_hp {
                let hp_p = self.probs.mv_hp_prob[comp];
                tree_decode(dec, &BINARY_TREE, |_| Ok(hp_p as u32))?
            } else {
                1
            };
            self.counts.mv_hp[comp][hp as usize] += 1;
            mag += ((d << 3) | (fr << 1) | hp) + 1;
            mag
        };
        Ok(if sign != 0 { -mag } else { mag })
    }

    fn read_mv(&mut self, dec: &mut BoolDecoder<'_>, ref_list: usize) -> Result<()> {
        let use_hp = self.hdr.allow_high_precision_mv && use_mv_hp(self.best_mv[ref_list]);
        let joint_probs: [u8; 3] = self.probs.mv_joint_probs;
        let joint = tree_decode(dec, &MV_JOINT_TREE_TILE, |node| {
            Ok(joint_probs[node as usize] as u32)
        })?;
        self.counts.mv_joint[joint as usize] += 1;
        let mut diff = [0i32; 2];
        if joint == MV_JOINT_HZVNZ || joint == MV_JOINT_HNZVNZ {
            diff[0] = self.read_mv_component(dec, 0, use_hp)?;
        }
        if joint == MV_JOINT_HNZVZ || joint == MV_JOINT_HNZVNZ {
            diff[1] = self.read_mv_component(dec, 1, use_hp)?;
        }
        self.mv_cur[ref_list] = [
            self.best_mv[ref_list][0] + diff[0],
            self.best_mv[ref_list][1] + diff[1],
        ];
        Ok(())
    }

    fn assign_mv(&mut self, dec: &mut BoolDecoder<'_>, is_compound: bool) -> Result<()> {
        self.mv_cur[1] = [0, 0];
        for i in 0..1 + is_compound as usize {
            if self.y_mode == NEWMV {
                self.read_mv(dec, i)?;
            } else if self.y_mode == NEARESTMV {
                self.mv_cur[i] = self.nearest_mv[i];
            } else if self.y_mode == NEARMV {
                self.mv_cur[i] = self.near_mv[i];
            } else {
                self.mv_cur[i] = [0, 0];
            }
        }
        Ok(())
    }

    fn inter_block_mode_info(&mut self, dec: &mut BoolDecoder<'_>) -> Result<()> {
        self.read_ref_frames(dec)?;
        for j in 0..2 {
            if self.ref_frame[j] > INTRA_FRAME {
                let rf = self.ref_frame[j];
                self.find_mv_refs(rf, -1);
                self.find_best_ref_mvs(j);
            }
        }
        self.is_compound = self.ref_frame[1] > INTRA_FRAME;
        if self.seg_feature_active(SEG_LVL_SKIP) {
            self.y_mode = ZEROMV;
        } else if self.mi_size >= BLOCK_8X8 {
            let ctx = (self.mode_context[self.ref_frame[0] as usize] as usize).min(6);
            let probs = &self.probs.inter_mode_probs[ctx];
            let im = tree_decode(dec, &INTER_MODE_TREE_TILE, |node| {
                Ok(probs[node as usize] as u32)
            })?;
            self.counts.inter_mode[ctx][im as usize] += 1;
            self.y_mode = (NEARESTMV_I + im) as u8;
        }
        if self.hdr.interpolation_filter == crate::header::INTERP_SWITCHABLE {
            let left_interp = if self.avail_l && self.left_ref_frame[0] > INTRA_FRAME {
                self.interp_filters[self.idx(self.mi_row, self.mi_col - 1)] as i32
            } else {
                3
            };
            let above_interp = if self.avail_u && self.above_ref_frame[0] > INTRA_FRAME {
                self.interp_filters[self.idx(self.mi_row - 1, self.mi_col)] as i32
            } else {
                3
            };
            let ctx = if left_interp == above_interp {
                left_interp as usize
            } else if left_interp == 3 && above_interp != 3 {
                above_interp as usize
            } else if left_interp != 3 && above_interp == 3 {
                left_interp as usize
            } else {
                3
            };
            let probs = &self.probs.interp_filter_probs[ctx];
            let v = tree_decode(dec, &INTERP_FILTER_TREE_TILE, |node| {
                Ok(probs[node as usize] as u32)
            })?;
            self.counts.interp_filter[ctx][v as usize] += 1;
            self.interp_filter = v as u8;
        } else {
            self.interp_filter = self.hdr.interpolation_filter;
        }
        if self.mi_size < BLOCK_8X8 {
            let num4x4w = NUM_4X4_BLOCKS_WIDE_LOOKUP[self.mi_size];
            let num4x4h = NUM_4X4_BLOCKS_HIGH_LOOKUP[self.mi_size];
            let mut idy = 0;
            while idy < 2 {
                let mut idx = 0;
                while idx < 2 {
                    let ctx = (self.mode_context[self.ref_frame[0] as usize] as usize).min(6);
                    let probs = &self.probs.inter_mode_probs[ctx];
                    let im = tree_decode(dec, &INTER_MODE_TREE_TILE, |node| {
                        Ok(probs[node as usize] as u32)
                    })?;
                    self.counts.inter_mode[ctx][im as usize] += 1;
                    self.y_mode = (NEARESTMV_I + im) as u8;
                    if self.y_mode == NEARESTMV || self.y_mode == NEARMV {
                        for j in 0..1 + self.is_compound as usize {
                            self.append_sub8x8_mvs(idy * 2 + idx, j);
                        }
                    }
                    self.assign_mv(dec, self.is_compound)?;
                    for y2 in 0..num4x4h {
                        for x2 in 0..num4x4w {
                            let block = (idy + y2) * 2 + idx + x2;
                            for rl in 0..1 + self.is_compound as usize {
                                self.block_mvs[rl][block] = self.mv_cur[rl];
                            }
                        }
                    }
                    idx += num4x4w;
                }
                idy += num4x4h;
            }
        } else {
            self.assign_mv(dec, self.is_compound)?;
            for rl in 0..1 + self.is_compound as usize {
                for b in 0..4 {
                    self.block_mvs[rl][b] = self.mv_cur[rl];
                }
            }
        }
        Ok(())
    }

    fn mode_info_inter(&mut self, dec: &mut BoolDecoder<'_>) -> Result<()> {
        self.left_ref_frame = [
            if self.avail_l {
                self.ref_frames[self.idx(self.mi_row, self.mi_col - 1)][0]
            } else {
                INTRA_FRAME
            },
            if self.avail_l {
                self.ref_frames[self.idx(self.mi_row, self.mi_col - 1)][1]
            } else {
                NONE_REF
            },
        ];
        self.above_ref_frame = [
            if self.avail_u {
                self.ref_frames[self.idx(self.mi_row - 1, self.mi_col)][0]
            } else {
                INTRA_FRAME
            },
            if self.avail_u {
                self.ref_frames[self.idx(self.mi_row - 1, self.mi_col)][1]
            } else {
                NONE_REF
            },
        ];
        self.inter_segment_id(dec)?;
        self.read_skip(dec)?;
        self.read_is_inter(dec)?;
        let allow_select = !self.skip || !self.is_inter;
        self.tx_size = self.read_tx_size(dec, allow_select)?;
        if self.is_inter {
            self.inter_block_mode_info(dec)
        } else {
            self.intra_block_mode_info(dec)
        }
    }

    /// AVX2 copy of predicted samples into the plane for fully
    /// in-bounds blocks: clamp (and compound-average) 8 samples at a
    /// time, scalar-identical results.  The caller guarantees the
    /// block rectangle lies inside the plane.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn write_pred_avx2(
        preds: &[Vec<i32>],
        compound: bool,
        plane_dst: &mut [i32],
        pw: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        max_val: i32,
    ) {
        use std::arch::x86_64::*;
        let zero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(max_val);
        let one = _mm256_set1_epi32(1);
        for i in 0..h {
            let src0 = &preds[0][i * w..i * w + w];
            let dst = &mut plane_dst[(y + i) * pw + x..(y + i) * pw + x + w];
            let mut c = 0usize;
            while c + 8 <= w {
                let mut v = _mm256_loadu_si256(src0.as_ptr().add(c) as *const __m256i);
                if compound {
                    let v1 = _mm256_loadu_si256(preds[1].as_ptr().add(i * w + c) as *const __m256i);
                    v = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(v, v1), one), 1);
                }
                v = _mm256_max_epi32(zero, _mm256_min_epi32(v, vmax));
                _mm256_storeu_si256(dst.as_mut_ptr().add(c) as *mut __m256i, v);
                c += 8;
            }
            for j in c..w {
                let v = if compound {
                    round2(src0[j] + preds[1][i * w + j], 1)
                } else {
                    src0[j]
                };
                dst[j] = v.clamp(0, max_val);
            }
        }
    }

    fn predict_inter(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        block_idx: usize,
    ) -> Result<()> {
        let mut preds = std::mem::take(&mut self.scratch_pred);
        let mut intermediate = std::mem::take(&mut self.scratch_inter);
        for p in preds.iter_mut() {
            p.resize(w * h, 0);
        }
        let mut result = Ok(());
        for ref_list in 0..1 + self.is_compound as usize {
            let mv = self.select_mv(plane, ref_list, block_idx);
            let clamped = self.clamp_mv_prediction(plane, mv);
            let (start_x, start_y, step_x, step_y) =
                self.scale_mv_positions(plane, ref_list, x, y, clamped);
            result = self.block_predict(
                &mut preds[ref_list],
                &mut intermediate,
                plane,
                ref_list,
                start_x,
                start_y,
                step_x,
                step_y,
                w,
                h,
            );
            if result.is_err() {
                break;
            }
        }
        if result.is_ok() {
            let pw = self.plane_w[plane];
            let ph = self.plane_h[plane];
            let max_val = (1i32 << self.hdr.bit_depth) - 1;
            #[cfg(target_arch = "x86_64")]
            let fast = x + w <= pw && y + h <= ph && is_x86_feature_detected!("avx2");
            #[cfg(not(target_arch = "x86_64"))]
            let fast = false;
            if fast {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    Self::write_pred_avx2(
                        &preds,
                        self.is_compound,
                        &mut self.planes[plane],
                        pw,
                        x,
                        y,
                        w,
                        h,
                        max_val,
                    )
                }
            } else {
                for i in 0..h {
                    for j in 0..w {
                        if x + j >= pw || y + i >= ph {
                            continue;
                        }
                        let v = if self.is_compound {
                            round2(
                                preds[0][i * w + j] + preds[1][i * w + j],
                                1,
                            )
                        } else {
                            preds[0][i * w + j]
                        };
                        self.planes[plane][(y + i) * pw + x + j] = v.clamp(0, max_val);
                    }
                }
            }
        }
        self.scratch_pred = preds;
        self.scratch_inter = intermediate;
        result
    }

    fn select_mv(&self, plane: usize, ref_list: usize, block_idx: usize) -> [i32; 2] {
        let subx = usize::from(self.hdr.subsampling_x);
        let suby = usize::from(self.hdr.subsampling_y);
        if plane == 0 || self.mi_size >= BLOCK_8X8 || (subx == 0 && suby == 0) {
            return self.block_mvs[ref_list][block_idx];
        }
        let avg2 = |a: [i32; 2], b: [i32; 2]| {
            [
                round_mv_q2(a[0] + b[0]),
                round_mv_q2(a[1] + b[1]),
            ]
        };
        if subx == 0 && suby == 1 {
            avg2(
                self.block_mvs[ref_list][block_idx],
                self.block_mvs[ref_list][block_idx + 2],
            )
        } else if subx == 1 && suby == 0 {
            avg2(
                self.block_mvs[ref_list][block_idx],
                self.block_mvs[ref_list][block_idx + 1],
            )
        } else {
            [
                round_mv_q4(
                    self.block_mvs[ref_list][0][0]
                        + self.block_mvs[ref_list][1][0]
                        + self.block_mvs[ref_list][2][0]
                        + self.block_mvs[ref_list][3][0],
                ),
                round_mv_q4(
                    self.block_mvs[ref_list][0][1]
                        + self.block_mvs[ref_list][1][1]
                        + self.block_mvs[ref_list][2][1]
                        + self.block_mvs[ref_list][3][1],
                ),
            ]
        }
    }

    fn clamp_mv_prediction(&self, plane: usize, mv: [i32; 2]) -> [i32; 2] {
        let (sx, sy) = plane_subsampling(self.hdr, plane);
        let bh = NUM_8X8_BLOCKS_HIGH_LOOKUP[self.mi_size] as i32;
        let bw = NUM_8X8_BLOCKS_WIDE_LOOKUP[self.mi_size] as i32;
        let top = -((self.mi_row as i32 * 8) * 16) >> sy;
        let bottom = (((self.mi_rows as i32 - bh - self.mi_row as i32) * 8) * 16) >> sy;
        let left = -((self.mi_col as i32 * 8) * 16) >> sx;
        let right = (((self.mi_cols as i32 - bw - self.mi_col as i32) * 8) * 16) >> sx;
        let spel_left = (4 + ((bw * 8) >> sx)) << 4;
        let spel_right = spel_left - 16;
        let spel_top = (4 + ((bh * 8) >> sy)) << 4;
        let spel_bottom = spel_top - 16;
        [
            ((2 * mv[0]) >> sy).clamp(top - spel_top, bottom + spel_bottom),
            ((2 * mv[1]) >> sx).clamp(left - spel_left, right + spel_right),
        ]
    }

    fn scale_mv_positions(
        &self,
        plane: usize,
        ref_list: usize,
        x: usize,
        y: usize,
        clamped: [i32; 2],
    ) -> (i32, i32, i32, i32) {
        let ref_idx = self.hdr.ref_frame_idx[(self.ref_frame[ref_list] - LAST_FRAME) as usize] as usize;
        let ref_w = self.ref_width[ref_idx] as i64;
        let ref_h = self.ref_height[ref_idx] as i64;
        let frame_w = self.hdr.frame_width as i64;
        let frame_h = self.hdr.frame_height as i64;
        let x_scale = (ref_w << 14) / frame_w;
        let y_scale = (ref_h << 14) / frame_h;
        let (subx, suby) = plane_subsampling(self.hdr, plane);
        let base_x = (x as i64 * x_scale) >> 14;
        let base_y = (y as i64 * y_scale) >> 14;
        let luma_x = if plane > 0 { (x << subx) as i64 } else { x as i64 };
        let luma_y = if plane > 0 { (y << suby) as i64 } else { y as i64 };
        let frac_x = ((16 * luma_x * x_scale) >> 14) & 15;
        let frac_y = ((16 * luma_y * y_scale) >> 14) & 15;
        let d_x = ((clamped[1] as i64 * x_scale) >> 14) + frac_x;
        let d_y = ((clamped[0] as i64 * y_scale) >> 14) + frac_y;
        let step_x = (16 * x_scale) >> 14;
        let step_y = (16 * y_scale) >> 14;
        let start_x = ((base_x << 4) + d_x).clamp(-1_000_000_000, 1_000_000_000) as i32;
        let start_y = ((base_y << 4) + d_y).clamp(-1_000_000_000, 1_000_000_000) as i32;
        (start_x, start_y, step_x as i32, step_y as i32)
    }

    /// AVX2 horizontal 8-tap filter over an in-bounds source row slice
    /// (`src.len() == out.len() + 7`); identical integer results to the
    /// scalar loop (addition is exact at these magnitudes).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn hfilter_avx2(
        src: &[i32],
        taps: &[i32; 8],
        tapv: &[std::arch::x86_64::__m256i; 8],
        out: &mut [i32],
        max_val: i32,
    ) {
        use std::arch::x86_64::*;
        let w = out.len();
        let bias = _mm256_set1_epi32(64);
        let zero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(max_val);
        let mut c = 0usize;
        while c + 16 <= w {
            let mut acc0 = zero;
            let mut acc1 = zero;
            for t in 0..8 {
                let v0 = _mm256_loadu_si256(src.as_ptr().add(c + t) as *const __m256i);
                let v1 = _mm256_loadu_si256(src.as_ptr().add(c + 8 + t) as *const __m256i);
                acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(v0, tapv[t]));
                acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(v1, tapv[t]));
            }
            let acc0 = _mm256_max_epi32(zero, _mm256_min_epi32(_mm256_srai_epi32(_mm256_add_epi32(acc0, bias), 7), vmax));
            let acc1 = _mm256_max_epi32(zero, _mm256_min_epi32(_mm256_srai_epi32(_mm256_add_epi32(acc1, bias), 7), vmax));
            _mm256_storeu_si256(out.as_mut_ptr().add(c) as *mut __m256i, acc0);
            _mm256_storeu_si256(out.as_mut_ptr().add(c + 8) as *mut __m256i, acc1);
            c += 16;
        }
        while c + 8 <= w {
            let mut acc = zero;
            for t in 0..8 {
                let v = _mm256_loadu_si256(src.as_ptr().add(c + t) as *const __m256i);
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v, tapv[t]));
            }
            acc = _mm256_srai_epi32(_mm256_add_epi32(acc, bias), 7);
            acc = _mm256_max_epi32(zero, _mm256_min_epi32(acc, vmax));
            _mm256_storeu_si256(out.as_mut_ptr().add(c) as *mut __m256i, acc);
            c += 8;
        }
        for c in c..w {
            let mut sum = 0i32;
            for t in 0..8 {
                sum += taps[t] * src[c + t];
            }
            out[c] = round2(sum, 7).clamp(0, max_val);
        }
    }

    /// AVX2 vertical 8-tap filter pass for step-16 prediction: output row
    /// `r` reads intermediate rows `r..r+8` with constant taps.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn vfilter_avx2(
        intermediate: &[i32],
        taps: &[i32; 8],
        pred: &mut [i32],
        w: usize,
        h: usize,
        max_val: i32,
    ) {
        use std::arch::x86_64::*;
        let tapv: [_; 8] = [
            _mm256_set1_epi32(taps[0]),
            _mm256_set1_epi32(taps[1]),
            _mm256_set1_epi32(taps[2]),
            _mm256_set1_epi32(taps[3]),
            _mm256_set1_epi32(taps[4]),
            _mm256_set1_epi32(taps[5]),
            _mm256_set1_epi32(taps[6]),
            _mm256_set1_epi32(taps[7]),
        ];
        let bias = _mm256_set1_epi32(64);
        let zero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(max_val);
        for r in 0..h {
            let mut c = 0usize;
            while c + 16 <= w {
                let mut acc0 = zero;
                let mut acc1 = zero;
                for t in 0..8 {
                    let v0 = _mm256_loadu_si256(
                        intermediate
                            .as_ptr()
                            .add((r + t) * w + c) as *const __m256i,
                    );
                    let v1 = _mm256_loadu_si256(
                        intermediate
                            .as_ptr()
                            .add((r + t) * w + c + 8) as *const __m256i,
                    );
                    acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(v0, tapv[t]));
                    acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(v1, tapv[t]));
                }
                let acc0 = _mm256_max_epi32(zero, _mm256_min_epi32(_mm256_srai_epi32(_mm256_add_epi32(acc0, bias), 7), vmax));
                let acc1 = _mm256_max_epi32(zero, _mm256_min_epi32(_mm256_srai_epi32(_mm256_add_epi32(acc1, bias), 7), vmax));
                _mm256_storeu_si256(pred.as_mut_ptr().add(r * w + c) as *mut __m256i, acc0);
                _mm256_storeu_si256(pred.as_mut_ptr().add(r * w + c + 8) as *mut __m256i, acc1);
                c += 16;
            }
            while c + 8 <= w {
                let mut acc = zero;
                for t in 0..8 {
                    let v = _mm256_loadu_si256(
                        intermediate
                            .as_ptr()
                            .add((r + t) * w + c) as *const __m256i,
                    );
                    acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v, tapv[t]));
                }
                acc = _mm256_srai_epi32(_mm256_add_epi32(acc, bias), 7);
                acc = _mm256_max_epi32(zero, _mm256_min_epi32(acc, vmax));
                _mm256_storeu_si256(pred.as_mut_ptr().add(r * w + c) as *mut __m256i, acc);
                c += 8;
            }
            for c in c..w {
                let mut s = 0i32;
                for t in 0..8 {
                    s += taps[t] * intermediate[(r + t) * w + c];
                }
                pred[r * w + c] = round2(s, 7).clamp(0, max_val);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn block_predict(
        &self,
        pred: &mut [i32],
        intermediate_scratch: &mut Vec<i32>,
        plane: usize,
        ref_list: usize,
        start_x: i32,
        start_y: i32,
        step_x: i32,
        step_y: i32,
        w: usize,
        h: usize,
    ) -> Result<()> {
        let ref_idx = self.hdr.ref_frame_idx[(self.ref_frame[ref_list] - LAST_FRAME) as usize] as usize;
        let frame = self
            .refs
            .get(ref_idx)
            .and_then(|f| f.as_ref())
            .map(|rc| rc.as_ref())
            .ok_or(Error::Invalid("reference frame missing"))?;
        let (subx, suby) = plane_subsampling(self.hdr, plane);
        let last_x = ((frame.width as i32 + subx as i32) >> subx) - 1;
        let last_y = ((frame.height as i32 + suby as i32) >> suby) - 1;
        let ref_pw = frame.plane_w[plane];
        let filt = &SUBPEL_FILTERS[self.interp_filter as usize];
        let max_val = (1i32 << self.hdr.bit_depth) - 1;
        let inter_h = ((((h as i32 - 1) * step_y + 15) >> 4) + 8).max(0) as usize;
        intermediate_scratch.resize(inter_h * w, 0);
        let intermediate = &mut intermediate_scratch[..];
        if step_x == 16 {
            // Constant phase: slice-based filtering without per-tap clamps
            // when the taps stay inside the reference row.
            let phase = (start_x & 15) as usize;
            let taps = &filt[phase];
            let src_x0 = (start_x >> 4) - 3;
            #[cfg(target_arch = "x86_64")]
            let tapv = if phase != 0 && w >= 8 && is_x86_feature_detected!("avx2") {
                use std::arch::x86_64::*;
                // SAFETY: AVX2 availability checked above.
                Some(unsafe {
                    [
                        _mm256_set1_epi32(taps[0]),
                        _mm256_set1_epi32(taps[1]),
                        _mm256_set1_epi32(taps[2]),
                        _mm256_set1_epi32(taps[3]),
                        _mm256_set1_epi32(taps[4]),
                        _mm256_set1_epi32(taps[5]),
                        _mm256_set1_epi32(taps[6]),
                        _mm256_set1_epi32(taps[7]),
                    ]
                })
            } else {
                None
            };
            for r in 0..inter_h {
                let sy = ((start_y >> 4) + r as i32 - 3).clamp(0, last_y) as usize;
                let row = &frame.planes[plane][sy * ref_pw..(sy + 1) * ref_pw];
                let out = &mut intermediate[r * w..(r + 1) * w];
                if phase == 0 {
                    let s0 = src_x0 + 3;
                    if s0 >= 0 && (s0 as usize) + w <= ref_pw {
                        out.copy_from_slice(&row[s0 as usize..s0 as usize + w]);
                    } else {
                        for c in 0..w {
                            out[c] = row[(s0 + c as i32).clamp(0, last_x) as usize];
                        }
                    }
                } else if src_x0 >= 0 && (src_x0 as usize) + w + 7 <= ref_pw {
                    let src = &row[src_x0 as usize..src_x0 as usize + w + 7];
                    #[cfg(target_arch = "x86_64")]
                    if let Some(tapv) = &tapv {
                        // SAFETY: AVX2 checked; src/out lengths as contracted.
                        unsafe { Self::hfilter_avx2(src, taps, tapv, out, max_val) }
                    } else {
                        for c in 0..w {
                            let mut s = 0i32;
                            for t in 0..8 {
                                s += taps[t] * src[c + t];
                            }
                            out[c] = round2(s, 7).clamp(0, max_val);
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    for c in 0..w {
                        let mut s = 0i32;
                        for t in 0..8 {
                            s += taps[t] * src[c + t];
                        }
                        out[c] = round2(s, 7).clamp(0, max_val);
                    }
                } else {
                    for c in 0..w {
                        let p = start_x + 16 * c as i32;
                        let mut s = 0i32;
                        for t in 0..8 {
                            let sx = ((p >> 4) + t as i32 - 3).clamp(0, last_x) as usize;
                            s += taps[t] * frame.planes[plane][sy * ref_pw + sx];
                        }
                        out[c] = round2(s, 7).clamp(0, max_val);
                    }
                }
            }
        } else {
            for r in 0..inter_h {
                let sy = ((start_y >> 4) + r as i32 - 3).clamp(0, last_y) as usize;
                for c in 0..w {
                    let p = start_x + step_x * c as i32;
                    let phase = (p & 15) as usize;
                    let mut s = 0i32;
                    for t in 0..8 {
                        let sx = ((p >> 4) + t as i32 - 3).clamp(0, last_x) as usize;
                        s += filt[phase][t] * frame.planes[plane][sy * ref_pw + sx];
                    }
                    intermediate[r * w + c] = round2(s, 7).clamp(0, max_val);
                }
            }
        }
        if step_y == 16 && (start_y & 15) == 0 {
            // Vertical identity phase: copy rows straight through. The
            // generic path's base row here is just `r` (the fractional
            // part is zero), independent of start_y's sign; the centre
            // tap (index 3) selects intermediate row r+3.
            for r in 0..h {
                pred[r * w..(r + 1) * w]
                    .copy_from_slice(&intermediate[(r + 3) * w..(r + 4) * w]);
            }
        } else {
            #[cfg(target_arch = "x86_64")]
            let used_avx2 = if step_y == 16
                && w >= 8
                && is_x86_feature_detected!("avx2")
            {
                let taps = &filt[(start_y & 15) as usize];
                // SAFETY: AVX2 checked; row indices bounded as contracted.
                unsafe { Self::vfilter_avx2(intermediate, taps, pred, w, h, max_val) }
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let used_avx2 = false;
            if !used_avx2 {
            for r in 0..h {
                for c in 0..w {
                    let p = (start_y & 15) + step_y * r as i32;
                    let phase = (p & 15) as usize;
                    let base_row = (p >> 4) as usize;
                    let mut s = 0i32;
                    for t in 0..8 {
                        s += filt[phase][t] * intermediate[(base_row + t) * w + c];
                    }
                    pred[r * w + c] = round2(s, 7).clamp(0, max_val);
                }
            }
            }
        }
        Ok(())
    }

    fn read_tx_size(&mut self, dec: &mut BoolDecoder<'_>, allow_select: bool) -> Result<usize> {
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
            self.counts.tx_size[max_tx][ctx][value as usize] += 1;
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
            if plane_sz >= BLOCK_SIZES {
                return TX_4X4;
            }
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
        above_nonzero: &[Vec<u8>; 3],
        left_nonzero: &[Vec<u8>; 3],
        token_cache: &[u8; 1024],
        mi_cols: usize,
        mi_rows: usize,
        hdr: &FrameHeader,
        plane: usize,
        start_x: usize,
        start_y: usize,
        tx_sz: usize,
        c: usize,
        pos: usize,
        tx_type: usize,
    ) -> usize {
        if c == 0 {
            let (subx, suby) = plane_subsampling(hdr, plane);
            let max_x = (2 * mi_cols) >> subx;
            let max_y = (2 * mi_rows) >> suby;
            let numpts = 1usize << tx_sz;
            let x4 = start_x >> 2;
            let y4 = start_y >> 2;
            let mut above = 0usize;
            let mut left = 0usize;
            for i in 0..numpts {
                if x4 + i < max_x {
                    above |= above_nonzero[plane][x4 + i] as usize;
                }
                if y4 + i < max_y {
                    left |= left_nonzero[plane][y4 + i] as usize;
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
            ((1 + token_cache[nb0] as usize + token_cache[nb1] as usize) >> 1) as usize
        }
    }

    fn read_coef(dec: &mut BoolDecoder<'_>, token: usize, bit_depth: u8) -> Result<i32> {
        let cat = EXTRA_BITS[token][0] as usize;
        let num_extra = EXTRA_BITS[token][1] as i32;
        let mut coef = EXTRA_BITS[token][2] as i32;
        if token == 10 {
            // DCT_VAL_CATEGORY6: high bits for bit depths above 8.
            let bd = bit_depth as i32;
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
        let scan = self.get_scan(plane, tx_sz, block_idx);
        let tx_type = self.get_tx_type(plane, tx_sz, block_idx);
        self.tokens[..seg_eob].fill(0);
        let plane_i = usize::from(plane > 0);
        let is_inter = self.is_inter as usize;
        let prob_rows = &self.probs.coef_probs[tx_sz][plane_i][is_inter];
        let more_counts = &mut self.counts.more_coefs[tx_sz][plane_i][is_inter];
        let token_counts = &mut self.counts.token[tx_sz][plane_i][is_inter];
        let mut check_eob = true;
        let mut c = 0usize;
        while c < seg_eob {
            let pos = scan[c] as usize;
            let band = if tx_sz == TX_4X4 {
                COEFBAND_4X4[c] as usize
            } else {
                COEFBAND_8X8PLUS[c] as usize
            };
            let ctx = Self::coef_ctx(
                &self.above_nonzero,
                &self.left_nonzero,
                &self.token_cache,
                self.mi_cols,
                self.mi_rows,
                self.hdr,
                plane,
                start_x,
                start_y,
                tx_sz,
                c,
                pos,
                tx_type,
            );
            if check_eob {
                let p = prob_rows[band][ctx][0] as u32;
                let more = dec.read_bool(p)? as i32;
                more_counts[band][ctx][more as usize] += 1;
                if more == 0 {
                    break;
                }
            }
            let cp = &prob_rows[band][ctx];
            let token = decode_token(dec, cp)?;
            token_counts[band][ctx][token.min(2)] += 1;
            self.token_cache[pos] = ENERGY_CLASS[token] as u8;
            if token == 0 {
                self.tokens[pos] = 0;
                check_eob = false;
            } else {
                let coef = Self::read_coef(dec, token, self.hdr.bit_depth)?;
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
        let mut dequant_buf = [0i32; 1024];
        let dequant = &mut dequant_buf[..n0 * n0];
        if dq_denom == 1 {
            for i in 0..n0 * n0 {
                dequant[i] = self.tokens[i].wrapping_mul(ac_q);
            }
            dequant[0] = self.tokens[0].wrapping_mul(dc_q);
        } else {
            for i in 0..n0 * n0 {
                dequant[i] = self.tokens[i].wrapping_mul(ac_q) / dq_denom;
            }
            dequant[0] = self.tokens[0].wrapping_mul(dc_q) / dq_denom;
        }
        let tx_type = self.get_tx_type(plane, tx_sz, block_idx);
        inverse_transform_2d(dequant, n, tx_type, self.hdr.lossless);
        let pw = self.plane_w[plane];
        let max_val = (1i32 << self.hdr.bit_depth) - 1;
        for i in 0..n0 {
            for j in 0..n0 {
                if start_x + j >= pw || start_y + i >= self.plane_h[plane] {
                    continue;
                }
                let idx = (start_y + i) * pw + start_x + j;
                self.planes[plane][idx] =
                    self.planes[plane][idx].saturating_add(dequant[i * n0 + j]).clamp(0, max_val);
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
            if plane_sz >= BLOCK_SIZES {
                return Err(Error::Invalid(
                    "plane block size invalid for this subsampling",
                ));
            }
            let num4x4w = NUM_4X4_BLOCKS_WIDE_LOOKUP[plane_sz];
            let num4x4h = NUM_4X4_BLOCKS_HIGH_LOOKUP[plane_sz];
            let step = 1usize << tx_sz;
            let base_x = (self.mi_col * 8) >> subx;
            let base_y = (self.mi_row * 8) >> suby;
            let maxx = (self.mi_cols * 8) >> subx;
            let maxy = (self.mi_rows * 8) >> suby;
            if self.is_inter {
                if self.mi_size < BLOCK_8X8 {
                    for yy in 0..num4x4h {
                        for xx in 0..num4x4w {
                            self.predict_inter(
                                plane,
                                base_x + 4 * xx,
                                base_y + 4 * yy,
                                4,
                                4,
                                yy * num4x4w + xx,
                            )?;
                        }
                    }
                } else {
                    self.predict_inter(plane, base_x, base_y, num4x4w * 4, num4x4h * 4, 0)?;
                }
            }
            let mut block_idx = 0usize;
            let mut y = 0usize;
            while y < num4x4h {
                let mut x = 0usize;
                while x < num4x4w {
                    let start_x = base_x + 4 * x;
                    let start_y = base_y + 4 * y;
                    let mut nonzero = 0u8;
                    if start_x < maxx && start_y < maxy {
                        if !self.is_inter {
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
                        }
                        if !self.skip {
                            nonzero = self.tokens(dec, plane, start_x, start_y, tx_sz, block_idx)?;
                            // An all-zero transform block dequantizes to
                            // zeros, transforms to zeros and adds zeros:
                            // skip the whole reconstruction.
                            if nonzero != 0 {
                                self.reconstruct(plane, start_x, start_y, tx_sz, block_idx);
                            }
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
        let mut td = TileDecoder::new(
            &hdr,
            &mut probs,
            &[],
            [0; 8],
            [0; 8],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            false,
        );
        td.decode_tiles(&data[start + hdr.header_size_in_bytes as usize..])
            .unwrap();
    }
}
