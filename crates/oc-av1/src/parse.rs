//! Tile parsing (sections 5.11 and 8.3): bits in, [`Records`] out.
//!
//! Parsing touches no samples. What later symbols depend on is kept in two
//! forms: a small byte per column above and per row to the left for the
//! contexts that are read all the time, and for everything else one [`Info`]
//! per block with a grid of indices that say which block covers a cell.

use std::ops::Deref;

use crate::cdfs::Cdfs;
use crate::constants::*;
use crate::error::{Error, Result};
use crate::frame::GM_TRANSLATION;
use crate::frame_data::FrameData;
use crate::geom::*;
use crate::grid::Writer;
use crate::msac::{Cdf, Msac};
use crate::residual::Residual;
use crate::restore::Unit;
use crate::side::{edge_class, restoration_units, SavedMv};
use crate::syntax::*;
use crate::tables::*;
use crate::warp;

/// What a block leaves behind for the blocks after it.
#[derive(Clone, Copy)]
pub struct Info {
    pub mv: [Mv; 2],
    /// 0 is intra (or intra block copy), 8 is none.
    pub refs: [u8; 2],
    pub filters: [u8; 2],
    pub size: u8,
    pub y_mode: u8,
    /// 0 for inter blocks and for blocks without chroma.
    pub uv_mode: u8,
    pub segment: u8,
    pub palette: [u8; 2],
    pub skip: bool,
    pub skip_mode: bool,
    /// Predicted by motion, which includes intra block copy.
    pub inter: bool,
    pub comp_group: u8,
    pub compound_idx: u8,
    /// Index of the palette colours, with the same meaning as cell values.
    colors: u32,
}

const NO_BLOCK: Info = Info {
    mv: [Mv { y: 0, x: 0 }; 2],
    refs: [INTRA_FRAME, NONE_REF_FRAME],
    filters: [0; 2],
    size: 0,
    y_mode: 0,
    uv_mode: 0,
    segment: 0,
    palette: [0; 2],
    skip: false,
    skip_mode: false,
    inter: false,
    comp_group: 0,
    compound_idx: 1,
    colors: 0,
};

/// Where a block is.
#[derive(Clone, Copy)]
struct Place {
    row: usize,
    col: usize,
    size: usize,
}

/// The block being parsed.
pub struct Current {
    pub row: usize,
    pub col: usize,
    pub size: usize,
    pub w4: usize,
    pub h4: usize,
    pub has_above: bool,
    pub has_left: bool,
    pub above: Info,
    pub left: Info,
    pub refs: [u8; 2],
    pub mv: [Mv; 2],
    has_chroma: bool,
    /// The same as `has_above` and `has_left` for the chroma block.
    has_above_chroma: bool,
    has_left_chroma: bool,
    inter: bool,
    intrabc: bool,
    skip: bool,
    skip_mode: bool,
    segment: usize,
    lossless: bool,
    y_mode: usize,
    uv_mode: usize,
    angle: [i8; 2],
    filter_intra: u8,
    cfl_alpha: [i8; 2],
    palette: [u8; 2],
    palette_colors: [[u16; 8]; 3],
    tx_size: usize,
    /// Transform sizes are in `TileParser::tx_map`.
    split_tx: bool,
    filters: [u8; 2],
    motion: u8,
    warp: Option<[i32; 6]>,
    comp_group: u8,
    compound_idx: u8,
    compound: u8,
    wedge_index: u8,
    wedge_sign: bool,
    mask_type: u8,
    interintra: u8,
    wedge_interintra: bool,
}

impl Current {
    pub fn is_compound(&self) -> bool {
        self.refs[1] != INTRA_FRAME && self.refs[1] != NONE_REF_FRAME
    }
}

/// Bytes of context along one side of a block, on the largest superblock.
type Side32 = [u8; 32];

/// Contexts from above or from the left, in units of four samples.
struct Contexts<T> {
    /// Per plane: level sum up to 63, and the sign category of the DC
    /// coefficient in the top two bits.
    coef: [T; 3],
    /// Logarithm of the block size in units of four samples.
    partition: T,
    /// Logarithm of the transform size, or of the block size after a
    /// skipped inter block.
    tx: T,
    segment_predicted: T,
    /// Per plane, the measure of `Side::edges`.
    edge: [T; 3],
}

fn new_left() -> Contexts<Side32> {
    Contexts {
        coef: [[0; 32]; 3],
        partition: [7; 32],
        tx: [6; 32],
        segment_predicted: [0; 32],
        edge: [[0; 32]; 3],
    }
}

/// Fills a small run without calling `memset`.
#[inline(always)]
fn span(cells: &mut [u8], at: usize, len: usize, value: u8) {
    let cells = &mut cells[at..at + len];
    match len {
        1 => cells[0] = value,
        2 => cells.copy_from_slice(&[value; 2]),
        4 => cells.copy_from_slice(&[value; 4]),
        8 => cells.copy_from_slice(&[value; 8]),
        16 => cells.copy_from_slice(&[value; 16]),
        _ => cells.fill(value),
    }
}

/// Write access to the frame-wide arrays, for one superblock row of a tile.
struct Writers<'a> {
    levels: Writer<'a, [u8; 4]>,
    edges: [[Writer<'a, u8>; 2]; 3],
    coded: Writer<'a, u8>,
    saved: Writer<'a, SavedMv>,
    segments: Option<Writer<'a, u8>>,
}

pub struct TileParser<D> {
    msac: Msac<D>,
    cdf: Box<Cdfs>,
    pub row_start: usize,
    pub row_end: usize,
    pub col_start: usize,
    pub col_end: usize,
    pub frame_rows: usize,
    pub frame_cols: usize,
    /// Number of the tile column and row.
    tile: [usize; 2],
    /// The next superblock row to parse, in units of four samples.
    next_row: usize,

    /// Which block covers a cell, for the last 64 rows: an index into
    /// `infos` times two, plus which half of it.
    cells: Vec<u32>,
    stride: usize,
    /// Blocks of the current and of the previous superblock row.
    infos: [Vec<Info>; 2],
    colors: [Vec<[[u16; 8]; 2]>; 2],
    half: usize,
    above: Contexts<Vec<u8>>,
    left: Contexts<Side32>,
    /// `BlockDecoded` by plane and row, with bit 0 for the column to the
    /// left of the superblock and row 0 for the one above it.
    decoded: [[u64; 34]; 3],
    /// Transform sizes and types of the current block by position in the
    /// superblock.
    tx_map: Box<[[u8; 32]; 32]>,
    tx_types: Box<[[u8; 32]; 32]>,
    color_map: Box<[u8; 64 * 64]>,
    residual: Residual,

    read_deltas: bool,
    qindex: i32,
    delta_lf: [i32; 4],
    cdef_idx: [Option<u8>; 4],
    ref_wiener: [[[i32; 3]; 2]; 3],
    ref_xqd: [[i32; 2]; 3],
}

/// A block predicted by intra block copy, with all in units of four samples.
struct BlockCopy {
    row: usize,
    col: usize,
    size: usize,
    /// Whether the block has chroma that is subsampled.
    chroma_x: bool,
    chroma_y: bool,
    /// The tile.
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    sb128: bool,
}

impl BlockCopy {
    /// Whether the source lies in the part of the tile that is decoded and
    /// far enough behind (the second half of `is_mv_valid()`).
    fn allows(&self, mv: Mv) -> bool {
        // INTRABC_DELAY_SB64: distance in 64x64 blocks.
        const DELAY: i32 = 4;
        if mv.y & 7 != 0 || mv.x & 7 != 0 {
            return false;
        }
        let scale = |v: usize| (v * MI_SIZE) as i32;
        let (w, h) = (block_w(self.size) as i32, block_h(self.size) as i32);
        let (mut top, mut left) = (
            scale(self.row) + (mv.y as i32 >> 3),
            scale(self.col) + (mv.x as i32 >> 3),
        );
        let (bottom, right) = (top + h, left + w);
        if w < 8 && self.chroma_x {
            left -= 4;
        }
        if h < 8 && self.chroma_y {
            top -= 4;
        }
        if top < scale(self.rows.start)
            || left < scale(self.cols.start)
            || bottom > scale(self.rows.end)
            || right > scale(self.cols.end)
        {
            return false;
        }
        let sb_shift = 6 + self.sb128 as u32;
        let (row, col) = (scale(self.row) >> sb_shift, scale(self.col) >> 6);
        let (from_row, from_col) = ((bottom - 1) >> sb_shift, (right - 1) >> 6);
        let per_row = ((self.cols.len() as i32 - 1) >> 4) + 1;
        if from_row * per_row + from_col >= row * per_row + col - DELAY {
            return false;
        }
        let gradient = 1 + DELAY + self.sb128 as i32;
        from_row <= row && from_col < col - DELAY + gradient * (row - from_row)
    }
}

impl<D: Deref<Target = [u8]> + Copy> TileParser<D> {
    pub fn new(
        frame: &FrameData,
        data: D,
        cdf: &Cdfs,
        tile_row: usize,
        tile_col: usize,
    ) -> Result<Self> {
        let hdr = &frame.params.hdr;
        let (row_start, row_end) = (hdr.mi_row_starts[tile_row], hdr.mi_row_starts[tile_row + 1]);
        let (col_start, col_end) = (hdr.mi_col_starts[tile_col], hdr.mi_col_starts[tile_col + 1]);
        // Blocks may stick out of the frame, but not by a whole superblock.
        let stride = col_end - col_start + 32;
        let zeros = || vec![0; stride];
        Ok(TileParser {
            msac: Msac::new(data, !hdr.disable_cdf_update)?,
            cdf: Box::new(cdf.clone()),
            row_start,
            row_end,
            col_start,
            col_end,
            frame_rows: hdr.mi_rows,
            frame_cols: hdr.mi_cols,
            tile: [tile_col, tile_row],
            next_row: row_start,
            cells: vec![0; stride * 64],
            stride,
            infos: [vec![NO_BLOCK], vec![NO_BLOCK]],
            colors: Default::default(),
            half: 0,
            above: Contexts {
                coef: [zeros(), zeros(), zeros()],
                partition: vec![7; stride],
                tx: vec![6; stride],
                segment_predicted: zeros(),
                edge: [zeros(), zeros(), zeros()],
            },
            left: new_left(),
            decoded: [[0; 34]; 3],
            tx_map: Box::new([[0; 32]; 32]),
            tx_types: Box::new([[0; 32]; 32]),
            color_map: Box::new([0; 64 * 64]),
            residual: Residual::new(),
            read_deltas: false,
            qindex: hdr.base_q_idx as i32,
            delta_lf: [0; 4],
            cdef_idx: [None; 4],
            ref_wiener: [[WIENER_TAPS_MID; 2]; 3],
            ref_xqd: [SGRPROJ_XQD_MID; 3],
        })
    }

    /// The CDFs as adapted so far.
    pub fn cdfs(&self) -> &Cdfs {
        &self.cdf
    }

    /// Whether every superblock row is parsed.
    pub fn is_done(&self) -> bool {
        self.next_row >= self.row_end
    }

    /// Checks what follows the last symbol.
    pub fn finish(self) -> Result<()> {
        self.msac.finish()
    }

    pub fn is_inside(&self, row: i32, col: i32) -> bool {
        row >= self.row_start as i32
            && row < self.row_end as i32
            && col >= self.col_start as i32
            && col < self.col_end as i32
    }

    /// The block that covers a cell of this tile, at most 32 rows up.
    #[inline(always)]
    pub fn info(&self, row: usize, col: usize) -> &Info {
        let cell = self.cells[(row & 63) * self.stride + col - self.col_start] as usize;
        &self.infos[cell & 1][cell >> 1]
    }

    /// Parses the next superblock row.
    ///
    /// # Safety
    /// Nothing else may read or write the parts of `frame` that belong to
    /// this superblock row of the tile until this returns, and the motion
    /// field and the previous segment map must be complete.
    pub unsafe fn parse_row(&mut self, frame: &FrameData, out: &mut Records) -> Result<()> {
        let sb4 = frame.params.sb4;
        let row = self.next_row;
        self.next_row = row + sb4;
        out.clear();
        self.half ^= 1;
        self.infos[self.half].truncate(1);
        self.colors[self.half].clear();
        for r in row..row + sb4 {
            self.cells[(r & 63) * self.stride..][..self.stride].fill(0);
        }
        self.left = new_left();
        let side = &frame.side;
        // SAFETY: the caller keeps others away from this superblock row, and
        // tiles are disjoint. Tiles start at even columns.
        let mut w = unsafe {
            let cols = |on: usize, shift: usize| {
                (self.col_start >> shift).min(on)..(self.col_end >> shift).min(on)
            };
            let edges = |plane: usize| {
                let shift = frame.params.sub(plane).0;
                std::array::from_fn(|pass| {
                    let grid = &side.edges[plane][pass];
                    grid.writer(cols(grid.cols(), shift))
                })
            };
            Writers {
                levels: side.levels.writer(cols(side.levels.cols(), 0)),
                edges: [edges(0), edges(1), edges(2)],
                coded: side.coded.writer(cols(side.coded.cols(), 1)),
                saved: frame
                    .motion
                    .saved
                    .writer(cols(frame.motion.saved.cols(), 1)),
                segments: match &frame.segments {
                    Some(grid) if frame.params.hdr.seg_update_map => {
                        Some(grid.writer(self.col_start..self.col_end))
                    }
                    _ => None,
                },
            }
        };
        let size = if sb4 == 32 {
            BLOCK_128X128
        } else {
            BLOCK_64X64
        };
        for col in (self.col_start..self.col_end).step_by(sb4) {
            self.read_deltas = frame.params.hdr.delta_q_present;
            self.cdef_idx = [None; 4];
            self.clear_decoded(frame.params, row, col);
            self.read_lr(frame, row, col);
            self.partition(frame, &mut w, out, Place { row, col, size })?;
            self.store_cdef(frame, row, col);
        }
        self.store_tile_edges(frame, row);
        Ok(())
    }

    /// `clear_block_decoded_flags()`.
    fn clear_decoded(&mut self, params: &Params, row: usize, col: usize) {
        for plane in 0..params.planes {
            let (subx, suby) = params.sub(plane);
            let (w, h) = ((self.col_end - col) >> subx, (self.row_end - row) >> suby);
            let size = params.sb4 >> suby;
            let rows = &mut self.decoded[plane];
            // Columns -1 to w - 1 of the row above.
            rows[0] = (2u64 << w.min(33)) - 1;
            for (y, row) in rows[1..=size + 1].iter_mut().enumerate() {
                *row = (y < h && y < size) as u64;
            }
        }
    }

    /// Stores the transform sizes at the far edges of the tile for the tiles
    /// to the right of it and below it.
    fn store_tile_edges(&mut self, frame: &FrameData, row: usize) {
        let params = &frame.params;
        let last_row = self.is_done();
        for plane in 0..params.planes {
            let (subx, suby) = params.sub(plane);
            let [left, above] = &frame.side.tile_edges[plane];
            let [tile_col, tile_row] = self.tile;
            // SAFETY: this tile alone writes its row of the arrays, and the
            // caller keeps readers away.
            unsafe {
                if left.cols() > 0 {
                    let rows = row >> suby..((row + params.sb4).min(self.row_end)) >> suby;
                    let to = left.row_mut(tile_col, rows);
                    let from = &self.left.edge[plane][(row & 31) >> suby..][..to.len()];
                    to.copy_from_slice(from);
                }
                if above.cols() > 0 && last_row {
                    let to = above.row_mut(tile_row, self.col_start >> subx..self.col_end >> subx);
                    let from = &self.above.edge[plane][..to.len()];
                    to.copy_from_slice(from);
                }
            }
        }
    }

    fn store_cdef(&mut self, frame: &FrameData, row: usize, col: usize) {
        let grid = &frame.side.cdef;
        for (i, idx) in self.cdef_idx.iter().enumerate() {
            let (row, col) = ((row >> 4) + (i >> 1), (col >> 4) + (i & 1));
            let (Some(idx), true) = (idx, row < grid.rows() && col < grid.cols()) else {
                continue;
            };
            // SAFETY: only this tile writes the cells of its superblocks.
            unsafe { grid.set(col, row, idx + 1) };
        }
    }

    /// `read_lr()`: the restoration units that start in this superblock.
    fn read_lr(&mut self, frame: &FrameData, row: usize, col: usize) {
        let params = &frame.params;
        let hdr = &params.hdr;
        for plane in 0..params.planes {
            if hdr.frame_restoration_type[plane] == RESTORE_NONE {
                continue;
            }
            let (subx, suby) = params.sub(plane);
            let unit = hdr.loop_restoration_size[plane].max(1);
            let (unit_cols, unit_rows) = restoration_units(params, plane);
            let (mul, div) = if hdr.use_superres {
                (
                    (MI_SIZE >> subx) * hdr.superres_denom as usize,
                    unit * SUPERRES_NUM as usize,
                )
            } else {
                (MI_SIZE >> subx, unit)
            };
            let first_row = |row: usize| (row * (MI_SIZE >> suby)).div_ceil(unit).min(unit_rows);
            let first_col = |col: usize| (col * mul).div_ceil(div).min(unit_cols);
            for r in first_row(row)..first_row(row + params.sb4) {
                for c in first_col(col)..first_col(col + params.sb4) {
                    let unit = self.read_lr_unit(plane, hdr.frame_restoration_type[plane]);
                    // SAFETY: a unit belongs to the one superblock that its
                    // start lies in, which is in this tile.
                    unsafe { frame.side.units[plane].set(c, r, unit) };
                }
            }
        }
    }

    fn read_lr_unit(&mut self, plane: usize, frame_type: u8) -> Unit {
        let (msac, cdf) = (&mut self.msac, &mut *self.cdf);
        let kind = match frame_type {
            RESTORE_WIENER if msac.bool(&mut cdf.use_wiener) => RESTORE_WIENER,
            RESTORE_SGRPROJ if msac.bool(&mut cdf.use_sgrproj) => RESTORE_SGRPROJ,
            RESTORE_SWITCHABLE => msac.symbol4(&mut cdf.restoration_type, 3) as u8,
            _ => RESTORE_NONE,
        };
        let mut unit = Unit {
            kind,
            ..Unit::default()
        };
        if kind == RESTORE_WIENER {
            for pass in 0..2 {
                for i in (plane > 0) as usize..WIENER_COEFFS {
                    let reference = &mut self.ref_wiener[plane][pass][i];
                    let (low, high) = (WIENER_TAPS_MIN[i], WIENER_TAPS_MAX[i] + 1);
                    *reference = msac.signed_subexp(low, high, WIENER_TAPS_K[i], *reference);
                    unit.wiener[pass][i] = *reference as i8;
                }
            }
        } else if kind == RESTORE_SGRPROJ {
            unit.set = msac.literal(SGRPROJ_PARAMS_BITS) as u8;
            for i in 0..2 {
                let (min, max) = (SGRPROJ_XQD_MIN[i], SGRPROJ_XQD_MAX[i]);
                let reference = self.ref_xqd[plane];
                let value = if SGR_PARAMS[unit.set as usize][i * 2] != 0 {
                    msac.signed_subexp(min, max + 1, SGRPROJ_PRJ_SUBEXP_K, reference[i])
                } else if i == 1 {
                    ((1 << SGRPROJ_PRJ_BITS) - reference[0]).clamp(min, max)
                } else {
                    0
                };
                self.ref_xqd[plane][i] = value;
                unit.xqd[i] = value as i8;
            }
        }
        unit
    }

    // ---- partition ---------------------------------------------------------

    fn read_partition(&mut self, at: Place, has_rows: bool, has_cols: bool) -> usize {
        let log2 = mi_w_log2(at.size);
        let above = self.above.partition[at.col - self.col_start] < log2 as u8;
        let left = self.left.partition[at.row & 31] < log2 as u8;
        let ctx = 2 * left as usize + above as usize;
        let (msac, cdf) = (&mut self.msac, &mut *self.cdf);
        if !has_rows || !has_cols {
            // The chance of any partition that splits the block the way the
            // frame edge does. Entries are inverted and the last one, where
            // the counter may be, stands for 0.
            let (cdf, count) = match log2 {
                2 => (&cdf.partition_w16[ctx].0[..], 10),
                3 => (&cdf.partition_w32[ctx].0[..], 10),
                4 => (&cdf.partition_w64[ctx].0[..], 10),
                _ => (&cdf.partition_w128[ctx].0[..], 8),
            };
            let entry = |i: usize| if i + 1 < count { cdf[i] } else { 0 };
            let sum = |partitions: &[usize]| -> u16 {
                partitions
                    .iter()
                    .filter(|&&p| p < count)
                    .map(|&p| entry(p - 1) - entry(p))
                    .sum()
            };
            let (other, split) = if has_cols {
                use self::PARTITION_VERT as VERT;
                let of = [
                    VERT,
                    PARTITION_SPLIT,
                    PARTITION_HORZ_A,
                    PARTITION_VERT_A,
                    PARTITION_VERT_B,
                    PARTITION_VERT_4,
                ];
                (PARTITION_HORZ, sum(&of))
            } else {
                use self::PARTITION_HORZ as HORZ;
                let of = [
                    HORZ,
                    PARTITION_SPLIT,
                    PARTITION_HORZ_A,
                    PARTITION_HORZ_B,
                    PARTITION_VERT_A,
                    PARTITION_HORZ_4,
                ];
                (PARTITION_VERT, sum(&of))
            };
            return if msac.bool(&mut Cdf([split, 0])) {
                PARTITION_SPLIT
            } else {
                other
            };
        }
        match log2 {
            1 => msac.symbol4(&mut cdf.partition_w8[ctx], 4),
            2 => msac.symbol(&mut cdf.partition_w16[ctx], 10),
            3 => msac.symbol(&mut cdf.partition_w32[ctx], 10),
            4 => msac.symbol(&mut cdf.partition_w64[ctx], 10),
            _ => msac.symbol(&mut cdf.partition_w128[ctx], 8),
        }
    }

    fn partition(
        &mut self,
        frame: &FrameData,
        w: &mut Writers,
        out: &mut Records,
        at: Place,
    ) -> Result<()> {
        let Place { row, col, size } = at;
        if row >= self.frame_rows || col >= self.frame_cols {
            return Ok(());
        }
        let half = bw4(size) >> 1;
        let quarter = half >> 1;
        let has_rows = row + half < self.frame_rows;
        let has_cols = col + half < self.frame_cols;
        let kind = if size < BLOCK_8X8 {
            PARTITION_NONE
        } else if has_rows || has_cols {
            self.read_partition(at, has_rows, has_cols)
        } else {
            PARTITION_SPLIT
        };
        let sub = partition_subsize(kind, size).ok_or(Error::Invalid(
            "partition is not allowed for the block size",
        ))?;
        let params = &frame.params;
        if params.planes > 1 && !has_subsampled_size(sub, params.subx, params.suby) {
            return Err(Error::Invalid("partition has no matching chroma block"));
        }
        let split = partition_subsize(PARTITION_SPLIT, size).unwrap_or(sub);
        let mut block = |down: usize, right: usize, size: usize| {
            self.block(
                frame,
                w,
                out,
                Place {
                    row: row + down,
                    col: col + right,
                    size,
                },
            )
        };
        match kind {
            PARTITION_NONE => block(0, 0, sub)?,
            PARTITION_HORZ => {
                block(0, 0, sub)?;
                if has_rows {
                    block(half, 0, sub)?;
                }
            }
            PARTITION_VERT => {
                block(0, 0, sub)?;
                if has_cols {
                    block(0, half, sub)?;
                }
            }
            PARTITION_SPLIT => {
                for (down, right) in [(0, 0), (0, half), (half, 0), (half, half)] {
                    self.partition(
                        frame,
                        w,
                        out,
                        Place {
                            row: row + down,
                            col: col + right,
                            size: sub,
                        },
                    )?;
                }
            }
            PARTITION_HORZ_A => {
                block(0, 0, split)?;
                block(0, half, split)?;
                block(half, 0, sub)?;
            }
            PARTITION_HORZ_B => {
                block(0, 0, sub)?;
                block(half, 0, split)?;
                block(half, half, split)?;
            }
            PARTITION_VERT_A => {
                block(0, 0, split)?;
                block(half, 0, split)?;
                block(0, half, sub)?;
            }
            PARTITION_VERT_B => {
                block(0, 0, sub)?;
                block(0, half, split)?;
                block(half, half, split)?;
            }
            PARTITION_HORZ_4 => {
                for i in 0..4 {
                    if i < 3 || row + 3 * quarter < self.frame_rows {
                        self.block(
                            frame,
                            w,
                            out,
                            Place {
                                row: row + i * quarter,
                                col,
                                size: sub,
                            },
                        )?;
                    }
                }
            }
            _ => {
                for i in 0..4 {
                    if i < 3 || col + 3 * quarter < self.frame_cols {
                        self.block(
                            frame,
                            w,
                            out,
                            Place {
                                row,
                                col: col + i * quarter,
                                size: sub,
                            },
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    // ---- block -------------------------------------------------------------

    fn block(
        &mut self,
        frame: &FrameData,
        w: &mut Writers,
        out: &mut Records,
        at: Place,
    ) -> Result<()> {
        let Place { row, col, size } = at;
        let params = &frame.params;
        let (w4, h4) = (bw4(size), bh4(size));
        // Chroma of a block narrower than eight samples goes with the last
        // block that covers its area.
        let has_chroma = params.planes > 1
            && !(params.suby == 1 && h4 == 1 && row & 1 == 0)
            && !(params.subx == 1 && w4 == 1 && col & 1 == 0);
        let has_above = row > self.row_start;
        let has_left = col > self.col_start;
        let mut b = Current {
            row,
            col,
            size,
            w4,
            h4,
            has_above,
            has_left,
            above: if has_above {
                *self.info(row - 1, col)
            } else {
                NO_BLOCK
            },
            left: if has_left {
                *self.info(row, col - 1)
            } else {
                NO_BLOCK
            },
            refs: [INTRA_FRAME, NONE_REF_FRAME],
            mv: Default::default(),
            has_chroma,
            has_above_chroma: row > self.row_start + (params.suby == 1 && h4 == 1) as usize,
            has_left_chroma: col > self.col_start + (params.subx == 1 && w4 == 1) as usize,
            inter: false,
            intrabc: false,
            skip: false,
            skip_mode: false,
            segment: 0,
            lossless: false,
            y_mode: DC_PRED,
            uv_mode: DC_PRED,
            angle: [0; 2],
            filter_intra: 0,
            cfl_alpha: [0; 2],
            palette: [0; 2],
            palette_colors: [[0; 8]; 3],
            tx_size: TX_4X4,
            split_tx: false,
            filters: [0; 2],
            motion: 0,
            warp: None,
            comp_group: 0,
            compound_idx: 1,
            compound: COMPOUND_AVERAGE,
            wedge_index: 0,
            wedge_sign: false,
            mask_type: 0,
            interintra: 0,
            wedge_interintra: false,
        };
        if params.hdr.frame_type.is_intra() {
            self.intra_frame_mode_info(frame, &mut b)?;
        } else {
            self.inter_frame_mode_info(frame, &mut b)?;
        }
        if b.palette != [0; 2] {
            self.palette_tokens(params, &b, out);
        }
        self.block_tx_size(params, &mut b);
        if b.skip {
            self.reset_coef_contexts(params, &b);
        }
        self.store_info(&b);
        let mut record = self.record(params, &b, out);
        let first = out.transforms.len();
        self.transforms(frame, w, out, &b)?;
        record.transforms = (out.transforms.len() - first) as u16;
        out.blocks.push(record);
        self.store_frame_data(frame, w, &b);
        Ok(())
    }

    /// Leaves the block for its successors to look at.
    fn store_info(&mut self, b: &Current) {
        let half = self.half;
        let mut colors = 0;
        if b.palette != [0; 2] {
            colors = (self.colors[half].len() << 1 | half) as u32;
            self.colors[half].push([b.palette_colors[0], b.palette_colors[1]]);
        }
        let cell = (self.infos[half].len() << 1 | half) as u32;
        self.infos[half].push(Info {
            mv: b.mv,
            refs: b.refs,
            filters: b.filters,
            size: b.size as u8,
            y_mode: b.y_mode as u8,
            uv_mode: if b.has_chroma && !b.inter {
                b.uv_mode as u8
            } else {
                0
            },
            segment: b.segment as u8,
            palette: b.palette,
            skip: b.skip,
            skip_mode: b.skip_mode,
            inter: b.inter,
            comp_group: b.comp_group,
            compound_idx: b.compound_idx,
            colors,
        });
        let at = b.col - self.col_start;
        for row in b.row..b.row + b.h4 {
            let row = &mut self.cells[(row & 63) * self.stride + at..][..b.w4];
            match b.w4 {
                1 => row[0] = cell,
                2 => row.copy_from_slice(&[cell; 2]),
                4 => row.copy_from_slice(&[cell; 4]),
                _ => row.fill(cell),
            }
        }
        span(&mut self.above.partition, at, b.w4, mi_w_log2(b.size) as u8);
        span(
            &mut self.left.partition,
            b.row & 31,
            b.h4,
            mi_h_log2(b.size) as u8,
        );
        if b.skip && b.inter {
            span(&mut self.above.tx, at, b.w4, mi_w_log2(b.size) as u8 + 2);
            span(
                &mut self.left.tx,
                b.row & 31,
                b.h4,
                mi_h_log2(b.size) as u8 + 2,
            );
        }
    }

    /// Fills the frame-wide arrays that go by block.
    fn store_frame_data(&mut self, frame: &FrameData, w: &mut Writers, b: &Current) {
        let params = &frame.params;
        if params.filter_levels {
            let levels = self.filter_levels(params, b);
            w.levels.fill(b.col, b.row, b.w4, b.h4, levels);
        }
        if params.cdef && !b.skip {
            let (col, row) = (b.col >> 1, b.row >> 1);
            w.coded.fill(
                col,
                row,
                (b.col + b.w4).div_ceil(2) - col,
                (b.row + b.h4).div_ceil(2) - row,
                1,
            );
        }
        if let Some(segments) = &mut w.segments {
            segments.fill(b.col, b.row, b.w4, b.h4, b.segment as u8);
        }
        // Motion field motion vector storage (section 7.19), which samples
        // the odd rows and columns.
        let mut saved = SavedMv::default();
        for list in 0..2 {
            let r = b.refs[list];
            if r != INTRA_FRAME && r != NONE_REF_FRAME && params.saves_mv[r as usize] {
                let mv = b.mv[list];
                if (mv.y as i32).abs() <= 4095 && (mv.x as i32).abs() <= 4095 {
                    saved = SavedMv { mv, reference: r };
                }
            }
        }
        if saved.reference != 0 {
            let (col, row) = (b.col >> 1, b.row >> 1);
            w.saved.fill(
                col,
                row,
                (b.col + b.w4) / 2 - col,
                (b.row + b.h4) / 2 - row,
                saved,
            );
        }
    }

    /// The filter levels of section 7.14.4: luma for both directions, U, V.
    fn filter_levels(&self, params: &Params, b: &Current) -> [u8; 4] {
        let hdr = &params.hdr;
        std::array::from_fn(|i| {
            let on = if i < 2 {
                hdr.loop_filter_level[0] != 0 || hdr.loop_filter_level[1] != 0
            } else {
                hdr.loop_filter_level[i] != 0
            };
            if !on {
                return 0;
            }
            let delta = self.delta_lf[if hdr.delta_lf_multi { i } else { 0 }];
            let clamp = |level: i32| level.clamp(0, MAX_LOOP_FILTER);
            let mut level = clamp(delta + hdr.loop_filter_level[i] as i32);
            if let Some(delta) = params.segment_feature(b.segment, SEG_LVL_ALT_LF_Y_V + i) {
                level = clamp(level + delta);
            }
            if hdr.loop_filter_delta_enabled {
                let shift = level >> 5;
                let mut delta = hdr.loop_filter_ref_deltas[b.refs[0] as usize];
                if b.refs[0] != INTRA_FRAME {
                    let moving = !matches!(b.y_mode, GLOBALMV | GLOBAL_GLOBALMV);
                    delta += hdr.loop_filter_mode_deltas[moving as usize];
                }
                level = clamp(level + (delta << shift));
            }
            level as u8
        })
    }

    /// `reset_block_context()`.
    fn reset_coef_contexts(&mut self, params: &Params, b: &Current) {
        for plane in 0..if b.has_chroma { 3 } else { 1 } {
            let (subx, suby) = params.sub(plane);
            let col = (b.col >> subx) - (self.col_start >> subx);
            let row = b.row >> suby & (31 >> suby);
            let w = ((b.col + b.w4) >> subx) - (b.col >> subx);
            let h = ((b.row + b.h4) >> suby) - (b.row >> suby);
            span(&mut self.above.coef[plane], col, w, 0);
            span(&mut self.left.coef[plane], row, h, 0);
        }
    }

    /// The block as reconstruction sees it, with what it needs of others.
    fn record(&mut self, params: &Params, b: &Current, out: &mut Records) -> Block {
        let mut record = Block {
            col: b.col as u16,
            row: b.row as u16,
            size: b.size as u8,
            has_chroma: b.has_chroma,
            inter: b.inter,
            intrabc: b.intrabc,
            lossless: b.lossless,
            y_mode: b.y_mode as u8,
            uv_mode: b.uv_mode as u8,
            angle: b.angle,
            filter_intra: b.filter_intra,
            cfl_alpha: b.cfl_alpha,
            smooth: [false; 2],
            palette: b.palette,
            refs: b.refs,
            mv: b.mv,
            filters: b.filters,
            motion: b.motion,
            compound: b.compound,
            wedge_index: b.wedge_index,
            wedge_sign: b.wedge_sign,
            mask_type: b.mask_type,
            interintra: b.interintra,
            wedge_interintra: b.wedge_interintra,
            interintra_edge: [0; 3],
            neighbours: [0; 2],
            transforms: 0,
        };
        if !b.inter {
            if is_directional_mode(b.y_mode) {
                record.smooth[0] = is_smooth(b.above.y_mode) || is_smooth(b.left.y_mode);
            }
            if b.has_chroma && is_directional_mode(b.uv_mode) {
                let (odd_row, odd_col) = (params.suby & b.row, params.subx & !b.col);
                let above = b.has_above_chroma
                    && is_smooth(self.info(b.row - 1 - odd_row, b.col + odd_col).uv_mode);
                let (odd_row, odd_col) = (params.suby & !b.row, params.subx & b.col);
                let left = b.has_left_chroma
                    && is_smooth(self.info(b.row + odd_row, b.col - 1 - odd_col).uv_mode);
                record.smooth[1] = above || left;
            }
            for (i, &size) in b.palette.iter().enumerate() {
                if size > 0 {
                    out.palettes.extend_from_slice(&b.palette_colors[i..=2 * i]);
                }
            }
            return record;
        }
        if b.intrabc {
            return record;
        }
        if b.interintra != 0 {
            for plane in 0..if b.has_chroma { 3 } else { 1 } {
                let (subx, suby) = params.sub(plane);
                let size = plane_residual_size(b.size, plane, subx, suby);
                record.interintra_edge[plane] = self.edge_flags(
                    params,
                    b,
                    plane,
                    b.col >> subx,
                    b.row >> suby,
                    bw4(size),
                    bh4(size),
                );
            }
        }
        match b.motion {
            MOTION_OBMC => record.neighbours = self.overlaps(params, b, out),
            MOTION_WARP => match b.warp {
                Some(model) => out.warps.push(model),
                None => record.motion = 0,
            },
            _ => {}
        }
        let narrow = b.w4 == 1 && params.subx == 1;
        let flat = b.h4 == 1 && params.suby == 1;
        if b.has_chroma && (narrow || flat) {
            // The blocks that share the chroma block, unless one is intra.
            let first = out.neighbours.len();
            let mut inter = true;
            for row in b.row - flat as usize..=b.row {
                for col in b.col - narrow as usize..=b.col {
                    let info = self.info(row, col);
                    inter &= info.refs[0] != INTRA_FRAME;
                    out.neighbours.push(Neighbour {
                        mv: info.mv[0],
                        reference: info.refs[0],
                        filters: info.filters,
                        at: 0,
                        len: 0,
                    });
                }
            }
            if inter {
                record.neighbours[0] = (out.neighbours.len() - first) as u8;
            } else {
                out.neighbours.truncate(first);
            }
        }
        self.record_need(params, b, &record, out);
        record
    }

    /// The neighbours whose motion overlaps the block (section 7.11.3.10).
    fn overlaps(&self, params: &Params, b: &Current, out: &mut Records) -> [u8; 2] {
        let _ = params;
        let mut counts = [0; 2];
        let mut push = |info: &Info, at: usize, len: usize, count: &mut u8| {
            if info.refs[0] != INTRA_FRAME {
                *count += 1;
                out.neighbours.push(Neighbour {
                    mv: info.mv[0],
                    reference: info.refs[0],
                    filters: info.filters,
                    at: at as u8,
                    len: len as u8,
                });
            }
        };
        let limit = |log2: usize| log2.min(4) as u8;
        if b.has_above {
            let end = b.w4.min(self.frame_cols - b.col);
            let mut at = 0;
            while at < end && counts[0] < limit(mi_w_log2(b.size)) {
                let info = self.info(b.row - 1, (b.col + at) | 1);
                let len = bw4(info.size as usize).clamp(2, 16);
                push(info, at, len, &mut counts[0]);
                at += len;
            }
        }
        if b.has_left {
            let end = b.h4.min(self.frame_rows - b.row);
            let mut at = 0;
            while at < end && counts[1] < limit(mi_h_log2(b.size)) {
                let info = self.info((b.row + at) | 1, b.col - 1);
                let len = bh4(info.size as usize).clamp(2, 16);
                push(info, at, len, &mut counts[1]);
                at += len;
            }
        }
        counts
    }

    /// Notes how far down in its references the block reads.
    fn record_need(&self, params: &Params, b: &Current, record: &Block, out: &mut Records) {
        let height = params.hdr.frame_height as i32;
        let bottom = (b.row + b.h4) as i32 * 4;
        // Eight-tap filters read four samples below the block, which are
        // eight luma rows in subsampled chroma; rounding adds up to two.
        let mut need = |reference: u8, row: i32| {
            let row = if params.scaled[reference as usize] {
                height
            } else {
                row
            };
            let need = &mut out.need[reference as usize];
            *need = (*need).max(row.clamp(1, height));
        };
        let translated = |mv: Mv| bottom + (mv.y as i32 >> 3) + 11;
        let warped = |model: &[i32; 6]| {
            let row = |x: usize, y: usize| {
                model[4] as i64 * x as i64 + model[5] as i64 * y as i64 + model[1] as i64
            };
            let (x0, x1) = (b.col * 4, (b.col + b.w4) * 4);
            let y = bottom as usize;
            let row = row(x0, y).max(row(x1, y)) >> WARPEDMODEL_PREC_BITS;
            // Seven more rows are read, and the shear adds up to eight.
            row.clamp(0, height as i64) as i32 + 32
        };
        for list in 0..2 {
            let r = b.refs[list];
            if r == INTRA_FRAME || r == NONE_REF_FRAME {
                continue;
            }
            need(r, translated(b.mv[list]));
            if matches!(b.y_mode, GLOBALMV | GLOBAL_GLOBALMV) && params.global_warp[r as usize] {
                need(r, warped(&params.hdr.gm_params[r as usize]));
            }
        }
        if record.motion == MOTION_WARP {
            need(b.refs[0], warped(out.warps.last().unwrap()));
        }
        let count = record.neighbours[0] as usize + record.neighbours[1] as usize;
        let first = out.neighbours.len() - count;
        for i in first..out.neighbours.len() {
            let Neighbour { mv, reference, .. } = out.neighbours[i];
            need(reference, translated(mv));
        }
    }

    // ---- mode info ---------------------------------------------------------

    fn intra_frame_mode_info(&mut self, frame: &FrameData, b: &mut Current) -> Result<()> {
        let params = &frame.params;
        let hdr = &params.hdr;
        if hdr.seg_id_pre_skip {
            b.segment = self.read_segment_id(params, b);
        }
        self.read_skip(params, b);
        if !hdr.seg_id_pre_skip {
            b.segment = self.read_segment_id(params, b);
        }
        b.lossless = params.lossless[b.segment];
        self.read_cdef(params, b);
        self.read_deltas(params, b);
        if hdr.allow_intrabc && self.msac.bool(&mut self.cdf.intrabc) {
            b.intrabc = true;
            b.inter = true;
            b.filters = [3, 3];
            let stack = self.mv_stack(frame, b);
            let mut pred = stack.mvs[0][0];
            if stack.found == 0 {
                pred = Mv::default();
            } else if pred.is_zero() && stack.found > 1 {
                pred = stack.mvs[1][0];
            }
            if pred.is_zero() {
                let sb = params.sb4 as i32 * 32;
                pred = if b.row < params.sb4 + self.row_start {
                    Mv::new(0, -sb - INTRABC_DELAY_PIXELS * 8)
                } else {
                    Mv::new(-sb, 0)
                };
            }
            b.mv[0] = self.read_mv(params, pred, true);
            self.check_mv(params, b)?;
        } else {
            self.intra_block_mode_info(params, b);
        }
        Ok(())
    }

    /// `is_mv_valid()` (section 6.10.25), without which intra block copy could
    /// read samples that are not decoded or that another tile is writing.
    fn check_mv(&self, params: &Params, b: &Current) -> Result<()> {
        let valid = |mv: Mv| (mv.y as i32).abs().max((mv.x as i32).abs()) < 1 << 14;
        if !valid(b.mv[0]) || !valid(b.mv[1]) {
            return Err(Error::Invalid("motion vector is out of range"));
        }
        let at = BlockCopy {
            row: b.row,
            col: b.col,
            size: b.size,
            chroma_x: b.has_chroma && params.subx == 1,
            chroma_y: b.has_chroma && params.suby == 1,
            rows: self.row_start..self.row_end,
            cols: self.col_start..self.col_end,
            sb128: params.sb4 == 32,
        };
        if b.intrabc && !at.allows(b.mv[0]) {
            return Err(Error::Invalid(
                "block copy from samples that are not available",
            ));
        }
        Ok(())
    }

    fn inter_frame_mode_info(&mut self, frame: &FrameData, b: &mut Current) -> Result<()> {
        let params = &frame.params;
        self.inter_segment_id(frame, b, true);
        self.read_skip_mode(params, b);
        if b.skip_mode {
            b.skip = true;
        } else {
            self.read_skip(params, b);
        }
        if !params.hdr.seg_id_pre_skip {
            self.inter_segment_id(frame, b, false);
        }
        b.lossless = params.lossless[b.segment];
        self.read_cdef(params, b);
        self.read_deltas(params, b);
        self.read_is_inter(params, b);
        if b.inter {
            self.inter_block_mode_info(frame, b)?;
        } else {
            self.intra_block_mode_info(params, b);
        }
        Ok(())
    }

    fn intra_block_mode_info(&mut self, params: &Params, b: &mut Current) {
        let hdr = &params.hdr;
        let (msac, cdf) = (&mut self.msac, &mut *self.cdf);
        b.y_mode = if hdr.frame_type.is_intra() {
            let ctx = |mode: u8| INTRA_MODE_CONTEXT[mode as usize] as usize;
            let modes = &mut cdf.intra_frame_y_mode[ctx(b.above.y_mode)][ctx(b.left.y_mode)];
            msac.symbol(modes, 13)
        } else {
            msac.symbol(&mut cdf.y_mode[size_group(b.size)], 13)
        };
        let mut angle = |msac: &mut Msac<D>, mode: usize| {
            if b.size >= BLOCK_8X8 && is_directional_mode(mode) {
                msac.symbol(&mut cdf.angle_delta[mode - V_PRED], 7) as i8 - MAX_ANGLE_DELTA as i8
            } else {
                0
            }
        };
        b.angle[0] = angle(msac, b.y_mode);
        let small = b.w4.max(b.h4) <= 8;
        if b.has_chroma {
            let cfl_allowed = if b.lossless {
                plane_residual_size(b.size, 1, params.subx, params.suby) == BLOCK_4X4
            } else {
                small
            };
            b.uv_mode = if cfl_allowed {
                msac.symbol(&mut cdf.uv_mode_cfl_allowed[b.y_mode], 14)
            } else {
                msac.symbol(&mut cdf.uv_mode_cfl_not_allowed[b.y_mode], 13)
            };
            if b.uv_mode == UV_CFL_PRED {
                let signs = msac.symbol(&mut cdf.cfl_sign, 8) + 1;
                let signs = [signs / 3, signs % 3];
                for i in 0..2 {
                    if signs[i] != 0 {
                        let ctx = (signs[i] - 1) * 3 + signs[1 - i];
                        let alpha = 1 + msac.symbol(&mut cdf.cfl_alpha[ctx], 16) as i8;
                        b.cfl_alpha[i] = if signs[i] == 1 { -alpha } else { alpha };
                    }
                }
            } else {
                b.angle[1] = angle(msac, b.uv_mode);
            }
        }
        if b.size >= BLOCK_8X8 && b.w4.max(b.h4) <= 16 && hdr.allow_screen_content_tools {
            self.palette_mode_info(params, b);
        }
        if params.seq.enable_filter_intra
            && b.y_mode == DC_PRED
            && b.palette[0] == 0
            && small
            && self.msac.bool(&mut self.cdf.filter_intra[b.size])
        {
            b.filter_intra = 1 + self.msac.symbol(&mut self.cdf.filter_intra_mode, 5) as u8;
        }
    }

    /// `read_segment_id()`, with the prediction from the blocks around.
    fn read_segment_id(&mut self, params: &Params, b: &Current) -> usize {
        if !params.hdr.segmentation_enabled {
            return 0;
        }
        let above = if b.has_above {
            b.above.segment as i32
        } else {
            -1
        };
        let left = if b.has_left {
            b.left.segment as i32
        } else {
            -1
        };
        let corner = if b.has_above && b.has_left {
            self.info(b.row - 1, b.col - 1).segment as i32
        } else {
            -1
        };
        let pred = if above == -1 {
            left.max(0)
        } else if left == -1 || corner == above {
            above
        } else {
            left
        };
        if b.skip {
            return pred as usize;
        }
        let ctx = if corner < 0 {
            0
        } else if corner == above && corner == left {
            2
        } else {
            (corner == above || corner == left || above == left) as usize
        };
        let diff = self.msac.symbol(&mut self.cdf.segment_id[ctx], 8) as i32;
        let last = params.hdr.last_active_seg_id as i32;
        neg_deinterleave(diff, pred, last + 1).clamp(0, last) as usize
    }

    fn inter_segment_id(&mut self, frame: &FrameData, b: &mut Current, pre_skip: bool) {
        let hdr = &frame.params.hdr;
        b.segment = 0;
        if !hdr.segmentation_enabled || (hdr.seg_update_map && pre_skip && !hdr.seg_id_pre_skip) {
            return;
        }
        let predicted = match &frame.prev_segments {
            Some(prev) => {
                let cols = b.col..(b.col + b.w4).min(self.frame_cols);
                (b.row..(b.row + b.h4).min(self.frame_rows))
                    // SAFETY: the map of an earlier frame is complete.
                    .flat_map(|row| unsafe { prev.row(row, cols.clone()) })
                    .fold(7, |least, &id| least.min(id)) as usize
            }
            None => 0,
        };
        if !hdr.seg_update_map {
            b.segment = predicted;
            return;
        }
        let (at, row) = (b.col - self.col_start, b.row & 31);
        let mut flag = false;
        if !pre_skip && b.skip {
            b.segment = self.read_segment_id(frame.params, b);
        } else if hdr.seg_temporal_update {
            let ctx = self.left.segment_predicted[row] + self.above.segment_predicted[at];
            flag = self
                .msac
                .bool(&mut self.cdf.segment_id_predicted[ctx as usize]);
            b.segment = if flag {
                predicted
            } else {
                self.read_segment_id(frame.params, b)
            };
        } else {
            b.segment = self.read_segment_id(frame.params, b);
            return;
        }
        span(&mut self.above.segment_predicted, at, b.w4, flag as u8);
        span(&mut self.left.segment_predicted, row, b.h4, flag as u8);
    }

    fn read_skip_mode(&mut self, params: &Params, b: &mut Current) {
        let active = |feature| params.segment_feature(b.segment, feature).is_some();
        if !params.hdr.skip_mode_present
            || active(SEG_LVL_SKIP)
            || active(SEG_LVL_REF_FRAME)
            || active(SEG_LVL_GLOBALMV)
            || b.w4 < 2
            || b.h4 < 2
        {
            return;
        }
        let ctx = b.above.skip_mode as usize + b.left.skip_mode as usize;
        b.skip_mode = self.msac.bool(&mut self.cdf.skip_mode[ctx]);
    }

    fn read_skip(&mut self, params: &Params, b: &mut Current) {
        if params.hdr.seg_id_pre_skip && params.segment_feature(b.segment, SEG_LVL_SKIP).is_some() {
            b.skip = true;
        } else {
            let ctx = b.above.skip as usize + b.left.skip as usize;
            b.skip = self.msac.bool(&mut self.cdf.skip[ctx]);
        }
    }

    fn read_is_inter(&mut self, params: &Params, b: &mut Current) {
        b.inter = if b.skip_mode {
            true
        } else if let Some(reference) = params.segment_feature(b.segment, SEG_LVL_REF_FRAME) {
            reference != INTRA_FRAME as i32
        } else if params
            .segment_feature(b.segment, SEG_LVL_GLOBALMV)
            .is_some()
        {
            true
        } else {
            let (above, left) = (
                b.above.refs[0] == INTRA_FRAME,
                b.left.refs[0] == INTRA_FRAME,
            );
            let ctx = match (b.has_above, b.has_left) {
                (true, true) if above && left => 3,
                (true, true) => (above || left) as usize,
                (true, false) => 2 * above as usize,
                (false, true) => 2 * left as usize,
                (false, false) => 0,
            };
            self.msac.bool(&mut self.cdf.is_inter[ctx])
        };
    }

    fn read_cdef(&mut self, params: &Params, b: &Current) {
        if b.skip || !params.cdef {
            return;
        }
        // One index for each 64x64 block, copied to all that this one covers.
        let index = (b.row >> 4 & 1) * 2 + (b.col >> 4 & 1);
        // Superblocks of 64 samples use the first entry only.
        let index = if params.sb4 == 16 { 0 } else { index };
        if self.cdef_idx[index].is_none() {
            let value = Some(self.msac.literal(params.hdr.cdef_bits as u32) as u8);
            for down in 0..b.h4.div_ceil(16) {
                for right in 0..b.w4.div_ceil(16) {
                    self.cdef_idx[index + 2 * down + right] = value;
                }
            }
        }
    }

    /// `read_delta_qindex()` and `read_delta_lf()`.
    fn read_deltas(&mut self, params: &Params, b: &Current) {
        let hdr = &params.hdr;
        let read = std::mem::take(&mut self.read_deltas);
        if !read || (b.skip && b.w4 == params.sb4 && b.h4 == params.sb4) {
            return;
        }
        let msac = &mut self.msac;
        let mut delta = |cdf: &mut Cdf<4>| -> i32 {
            let mut magnitude = msac.symbol4(cdf, 4) as i32;
            if magnitude == DELTA_Q_SMALL {
                let bits = msac.literal(3) + 1;
                magnitude = msac.literal(bits) as i32 + (1 << bits) + 1;
            }
            if magnitude != 0 && msac.bit() {
                -magnitude
            } else {
                magnitude
            }
        };
        let step = delta(&mut self.cdf.delta_q);
        if step != 0 {
            self.qindex = (self.qindex + (step << hdr.delta_q_res)).clamp(1, 255);
        }
        if !hdr.delta_lf_present {
            return;
        }
        let count = match (hdr.delta_lf_multi, params.planes > 1) {
            (false, _) => 1,
            (true, false) => 2,
            (true, true) => 4,
        };
        for i in 0..count {
            let cdf = if hdr.delta_lf_multi {
                &mut self.cdf.delta_lf_multi[i]
            } else {
                &mut self.cdf.delta_lf
            };
            let step = delta(cdf);
            let level = &mut self.delta_lf[i];
            *level = (*level + (step << hdr.delta_lf_res)).clamp(-MAX_LOOP_FILTER, MAX_LOOP_FILTER);
        }
    }

    // ---- inter mode info ---------------------------------------------------

    fn inter_block_mode_info(&mut self, frame: &FrameData, b: &mut Current) -> Result<()> {
        let params = &frame.params;
        let hdr = &params.hdr;
        self.read_ref_frames(params, b);
        let compound = b.is_compound();
        let stack = self.mv_stack(frame, b);
        let active = |feature| params.segment_feature(b.segment, feature).is_some();
        let (msac, cdf) = (&mut self.msac, &mut *self.cdf);
        b.y_mode = if b.skip_mode {
            NEAREST_NEARESTMV
        } else if active(SEG_LVL_SKIP) || active(SEG_LVL_GLOBALMV) {
            GLOBALMV
        } else if compound {
            const CONTEXTS: [[usize; 5]; 3] = [[0, 1, 1, 1, 1], [1, 2, 3, 4, 4], [4, 4, 5, 6, 7]];
            let ctx = CONTEXTS[(stack.ref_mv_ctx >> 1).min(2)][stack.new_mv_ctx.min(4)];
            NEAREST_NEARESTMV + msac.symbol(&mut cdf.compound_mode[ctx], 8)
        } else if !msac.bool(&mut cdf.new_mv[stack.new_mv_ctx]) {
            NEWMV
        } else if !msac.bool(&mut cdf.zero_mv[stack.zero_mv_ctx]) {
            GLOBALMV
        } else if !msac.bool(&mut cdf.ref_mv[stack.ref_mv_ctx]) {
            NEARESTMV
        } else {
            NEARMV
        };
        let first = match b.y_mode {
            NEWMV | NEW_NEWMV => Some(0),
            NEARMV | NEAR_NEARMV | NEAR_NEWMV | NEW_NEARMV => Some(1),
            _ => None,
        };
        let mut index = first.unwrap_or(0);
        if let Some(first) = first {
            for i in first..first + 2 {
                if stack.found > i + 1 {
                    index = i;
                    if !msac.bool(&mut cdf.drl_mode[stack.drl_ctx[i]]) {
                        break;
                    }
                    index = i + 1;
                }
            }
        }
        for list in 0..1 + compound as usize {
            let mode = mode_of(b.y_mode, list);
            let pred = match mode {
                GLOBALMV => stack.global[list],
                NEARESTMV => stack.mvs[0][list],
                NEWMV if stack.found <= 1 => stack.mvs[0][list],
                _ => stack.mvs[index][list],
            };
            b.mv[list] = if mode == NEWMV {
                self.read_mv(params, pred, false)
            } else {
                pred
            };
        }
        self.check_mv(params, b)?;
        self.read_interintra(params, b);
        self.read_motion_mode(params, b);
        self.read_compound_type(params, b);
        if hdr.is_filter_switchable {
            let warped = |r: u8| hdr.gm_type[r as usize] != GM_TRANSLATION;
            let large = b.w4.min(b.h4) >= 2;
            let coded = match b.y_mode {
                _ if b.skip_mode || b.motion == MOTION_WARP => false,
                GLOBALMV if large => !warped(b.refs[0]),
                GLOBAL_GLOBALMV if large => !warped(b.refs[0]) || !warped(b.refs[1]),
                _ => true,
            };
            if coded {
                let dirs = 1 + params.seq.enable_dual_filter as usize;
                for dir in 0..dirs {
                    let ctx = interp_filter_ctx(b, dir);
                    b.filters[dir] = self.msac.symbol4(&mut self.cdf.interp_filter[ctx], 3) as u8;
                }
                if dirs == 1 {
                    b.filters[1] = b.filters[0];
                }
            }
        } else {
            b.filters = [hdr.interpolation_filter; 2];
        }
        Ok(())
    }

    fn read_ref_frames(&mut self, params: &Params, b: &mut Current) {
        if b.skip_mode {
            b.refs = params.hdr.skip_mode_frame;
            return;
        }
        if let Some(reference) = params.segment_feature(b.segment, SEG_LVL_REF_FRAME) {
            b.refs = [reference as u8, NONE_REF_FRAME];
            return;
        }
        let active = |feature| params.segment_feature(b.segment, feature).is_some();
        if active(SEG_LVL_SKIP) || active(SEG_LVL_GLOBALMV) {
            b.refs = [LAST_FRAME, NONE_REF_FRAME];
            return;
        }
        let (msac, cdf) = (&mut self.msac, &mut *self.cdf);
        // How often the blocks above and to the left use each reference.
        let mut counts = [0u8; 9];
        for r in b.above.refs.into_iter().chain(b.left.refs) {
            counts[r as usize] += 1;
        }
        let count = |refs: &[u8]| refs.iter().map(|&r| counts[r as usize]).sum::<u8>();
        let ctx = |a: &[u8], b: &[u8]| match count(a).cmp(&count(b)) {
            std::cmp::Ordering::Less => 0,
            std::cmp::Ordering::Equal => 1,
            std::cmp::Ordering::Greater => 2,
        };
        const LAST: u8 = LAST_FRAME;
        const LAST2: u8 = LAST2_FRAME;
        const LAST3: u8 = LAST3_FRAME;
        const GOLD: u8 = GOLDEN_FRAME;
        const BWD: u8 = BWDREF_FRAME;
        const ALT2: u8 = ALTREF2_FRAME;
        const ALT: u8 = ALTREF_FRAME;
        let backward = |ctx: &dyn Fn(&[u8], &[u8]) -> usize| {
            ctx(&[LAST, LAST2, LAST3, GOLD], &[BWD, ALT2, ALT])
        };
        if params.hdr.reference_select
            && b.w4.min(b.h4) >= 2
            && msac.bool(&mut cdf.comp_mode[comp_mode_ctx(b)])
        {
            if !msac.bool(&mut cdf.comp_ref_type[comp_ref_type_ctx(b)]) {
                b.refs = if msac.bool(&mut cdf.uni_comp_ref[backward(&ctx)][0]) {
                    [BWD, ALT]
                } else if !msac.bool(&mut cdf.uni_comp_ref[ctx(&[LAST2], &[LAST3, GOLD])][1]) {
                    [LAST, LAST2]
                } else if !msac.bool(&mut cdf.uni_comp_ref[ctx(&[LAST3], &[GOLD])][2]) {
                    [LAST, LAST3]
                } else {
                    [LAST, GOLD]
                };
                return;
            }
            let first = if !msac.bool(&mut cdf.comp_ref[ctx(&[LAST, LAST2], &[LAST3, GOLD])][0]) {
                if msac.bool(&mut cdf.comp_ref[ctx(&[LAST], &[LAST2])][1]) {
                    LAST2
                } else {
                    LAST
                }
            } else if msac.bool(&mut cdf.comp_ref[ctx(&[LAST3], &[GOLD])][2]) {
                GOLD
            } else {
                LAST3
            };
            let second = if msac.bool(&mut cdf.comp_bwd_ref[ctx(&[BWD, ALT2], &[ALT])][0]) {
                ALT
            } else if msac.bool(&mut cdf.comp_bwd_ref[ctx(&[BWD], &[ALT2])][1]) {
                ALT2
            } else {
                BWD
            };
            b.refs = [first, second];
            return;
        }
        let single = if msac.bool(&mut cdf.single_ref[backward(&ctx)][0]) {
            if msac.bool(&mut cdf.single_ref[ctx(&[BWD, ALT2], &[ALT])][1]) {
                ALT
            } else if msac.bool(&mut cdf.single_ref[ctx(&[BWD], &[ALT2])][5]) {
                ALT2
            } else {
                BWD
            }
        } else if msac.bool(&mut cdf.single_ref[ctx(&[LAST, LAST2], &[LAST3, GOLD])][2]) {
            if msac.bool(&mut cdf.single_ref[ctx(&[LAST3], &[GOLD])][4]) {
                GOLD
            } else {
                LAST3
            }
        } else if msac.bool(&mut cdf.single_ref[ctx(&[LAST], &[LAST2])][3]) {
            LAST2
        } else {
            LAST
        };
        b.refs = [single, NONE_REF_FRAME];
    }

    /// `read_mv()` on top of the prediction.
    fn read_mv(&mut self, params: &Params, pred: Mv, intrabc: bool) -> Mv {
        let hdr = &params.hdr;
        let msac = &mut self.msac;
        let c = &mut *self.cdf;
        let joint = msac.symbol4(
            if intrabc {
                &mut c.mv_joint_ib
            } else {
                &mut c.mv_joint
            },
            4,
        );
        let mut component = |comp: usize| -> i32 {
            let (sign, classes, class0_bit, class0_fr, class0_hp, bits, fr, hp) = if intrabc {
                (
                    &mut c.mv_sign_ib[comp],
                    &mut c.mv_class_ib[comp],
                    &mut c.mv_class0_bit_ib[comp],
                    &mut c.mv_class0_fr_ib[comp],
                    &mut c.mv_class0_hp_ib[comp],
                    &mut c.mv_bit_ib[comp],
                    &mut c.mv_fr_ib[comp],
                    &mut c.mv_hp_ib[comp],
                )
            } else {
                (
                    &mut c.mv_sign[comp],
                    &mut c.mv_class[comp],
                    &mut c.mv_class0_bit[comp],
                    &mut c.mv_class0_fr[comp],
                    &mut c.mv_class0_hp[comp],
                    &mut c.mv_bit[comp],
                    &mut c.mv_fr[comp],
                    &mut c.mv_hp[comp],
                )
            };
            let negative = msac.bool(sign);
            let class = msac.symbol(classes, 11);
            let (base, whole, fr, hp) = if class == 0 {
                let bit = msac.bool(class0_bit) as i32;
                (0, bit, &mut class0_fr[bit as usize], class0_hp)
            } else {
                let mut whole = 0;
                for (i, cdf) in bits[..class].iter_mut().enumerate() {
                    whole |= (msac.bool(cdf) as i32) << i;
                }
                (CLASS0_SIZE << (class + 2), whole, fr, hp)
            };
            let fr = if hdr.force_integer_mv {
                3
            } else {
                msac.symbol4(fr, 4) as i32
            };
            let hp = if hdr.allow_high_precision_mv {
                msac.bool(hp) as i32
            } else {
                1
            };
            let magnitude = base + (whole << 3 | fr << 1 | hp) + 1;
            if negative {
                -magnitude
            } else {
                magnitude
            }
        };
        let y = if joint >= 2 { component(0) } else { 0 };
        let x = if joint & 1 != 0 { component(1) } else { 0 };
        Mv::new(pred.y as i32 + y, pred.x as i32 + x)
    }

    fn read_interintra(&mut self, params: &Params, b: &mut Current) {
        if b.skip_mode
            || !params.seq.enable_interintra_compound
            || b.is_compound()
            || !(BLOCK_8X8..=BLOCK_32X32).contains(&b.size)
        {
            return;
        }
        let (msac, cdf) = (&mut self.msac, &mut *self.cdf);
        let ctx = size_group(b.size) - 1;
        if msac.bool(&mut cdf.inter_intra[ctx]) {
            b.interintra = 1 + msac.symbol4(&mut cdf.inter_intra_mode[ctx], 4) as u8;
            b.refs[1] = INTRA_FRAME;
            b.wedge_interintra = msac.bool(&mut cdf.wedge_inter_intra[b.size]);
            if b.wedge_interintra {
                b.wedge_index = msac.symbol(&mut cdf.wedge_index[b.size], 16) as u8;
            }
        }
    }

    fn read_motion_mode(&mut self, params: &Params, b: &mut Current) {
        let hdr = &params.hdr;
        if b.skip_mode
            || !hdr.is_motion_mode_switchable
            || b.w4.min(b.h4) < 2
            || b.refs[1] != NONE_REF_FRAME
            || (!hdr.force_integer_mv
                && b.y_mode == GLOBALMV
                && hdr.gm_type[b.refs[0] as usize] > GM_TRANSLATION)
            || !self.has_overlappable_candidates(b)
        {
            return;
        }
        let mut samples = Default::default();
        let mut count = 0;
        if !hdr.force_integer_mv && hdr.allow_warped_motion && !params.scaled[b.refs[0] as usize] {
            count = self.warp_samples(b, &mut samples);
        }
        if count == 0 {
            b.motion = self.msac.bool(&mut self.cdf.use_obmc[b.size]) as u8 * MOTION_OBMC;
            return;
        }
        b.motion = self.msac.symbol4(&mut self.cdf.motion_mode[b.size], 3) as u8;
        if b.motion == MOTION_WARP {
            let mid_y = (b.row * 4 + b.h4 * 2) as i32 - 1;
            let mid_x = (b.col * 4 + b.w4 * 2) as i32 - 1;
            b.warp = warp::estimate(&samples[..count], mid_y, mid_x, b.mv[0])
                .filter(|model| warp::shear(model).is_some());
        }
    }

    fn has_overlappable_candidates(&self, b: &Current) -> bool {
        let inter = |row: usize, col: usize| self.info(row, col).refs[0] != INTRA_FRAME;
        (b.has_above
            && (b.col..(b.col + b.w4).min(self.frame_cols))
                .step_by(2)
                .any(|col| inter(b.row - 1, col | 1)))
            || (b.has_left
                && (b.row..(b.row + b.h4).min(self.frame_rows))
                    .step_by(2)
                    .any(|row| inter(row | 1, b.col - 1)))
    }

    fn read_compound_type(&mut self, params: &Params, b: &mut Current) {
        if b.skip_mode {
            return;
        }
        if !b.is_compound() {
            if b.interintra != 0 {
                b.compound = if b.wedge_interintra {
                    COMPOUND_WEDGE
                } else {
                    COMPOUND_INTRA
                };
            }
            return;
        }
        // Blocks around that are single predicted count by their reference.
        let context = |of: fn(&Info) -> u8, alone: u8| {
            let one = |info: &Info| {
                if info.refs[1] != INTRA_FRAME && info.refs[1] != NONE_REF_FRAME {
                    of(info)
                } else if info.refs[0] == ALTREF_FRAME {
                    alone
                } else {
                    0
                }
            };
            (one(&b.above) + one(&b.left)) as usize
        };
        let (msac, cdf) = (&mut self.msac, &mut *self.cdf);
        if params.seq.enable_masked_compound {
            let ctx = context(|info| info.comp_group, 3).min(5);
            b.comp_group = msac.bool(&mut cdf.comp_group_idx[ctx]) as u8;
        }
        if b.comp_group == 0 {
            if params.seq.enable_jnt_comp {
                let distance = b.refs.map(|r| params.distance[r as usize].abs());
                let ctx = context(|info| info.compound_idx, 1)
                    + if distance[0] == distance[1] { 3 } else { 0 };
                b.compound_idx = msac.bool(&mut cdf.compound_idx[ctx]) as u8;
                if b.compound_idx == 0 {
                    b.compound = COMPOUND_DISTANCE;
                }
            }
            return;
        }
        b.compound = COMPOUND_DIFFWTD;
        if WEDGE_BITS[b.size] != 0 && !msac.bool(&mut cdf.compound_type[b.size]) {
            b.compound = COMPOUND_WEDGE;
            b.wedge_index = msac.symbol(&mut cdf.wedge_index[b.size], 16) as u8;
            b.wedge_sign = msac.bit();
        } else {
            b.mask_type = msac.bit() as u8;
        }
    }

    // ---- palettes ----------------------------------------------------------

    fn palette_mode_info(&mut self, params: &Params, b: &mut Current) {
        let size_ctx = mi_w_log2(b.size) + mi_h_log2(b.size) - 2;
        let bits = params.bit_depth;
        if b.y_mode == DC_PRED {
            let ctx = (b.above.palette[0] > 0) as usize + (b.left.palette[0] > 0) as usize;
            if self.msac.bool(&mut self.cdf.palette_y_mode[size_ctx][ctx]) {
                let size = 2 + self.msac.symbol(&mut self.cdf.palette_y_size[size_ctx], 7);
                b.palette_colors[0] = self.palette_colors(bits, b, 0, size);
                b.palette[0] = size as u8;
            }
        }
        if !b.has_chroma || b.uv_mode != DC_PRED {
            return;
        }
        let ctx = (b.palette[0] > 0) as usize;
        if !self.msac.bool(&mut self.cdf.palette_uv_mode[ctx]) {
            return;
        }
        let size = 2 + self.msac.symbol(&mut self.cdf.palette_uv_size[size_ctx], 7);
        b.palette_colors[1] = self.palette_colors(bits, b, 1, size);
        b.palette[1] = size as u8;
        let msac = &mut self.msac;
        let colors = &mut b.palette_colors[2][..size];
        if msac.bit() {
            let delta_bits = bits - 4 + msac.literal(2);
            let range = 1i32 << bits;
            let mut value = msac.literal(bits) as i32;
            colors[0] = value as u16;
            for color in &mut colors[1..] {
                let mut delta = msac.literal(delta_bits) as i32;
                if delta != 0 && msac.bit() {
                    delta = -delta;
                }
                value += delta;
                if value < 0 {
                    value += range;
                }
                if value >= range {
                    value -= range;
                }
                value = value.clamp(0, range - 1);
                *color = value as u16;
            }
        } else {
            colors
                .iter_mut()
                .for_each(|color| *color = msac.literal(bits) as u16);
        }
    }

    /// The colours of the blocks above and to the left, sorted and without
    /// repetitions (`get_palette_cache()`).
    fn palette_cache(&self, b: &Current, plane: usize) -> ([u16; 16], usize) {
        let colors = |info: &Info, used: bool| {
            let size = info.palette[plane] as usize;
            if !used || size == 0 {
                return ([0; 8], 0);
            }
            (
                self.colors[info.colors as usize & 1][info.colors as usize >> 1][plane],
                size,
            )
        };
        let (above, above_len) = colors(&b.above, b.row & 15 != 0);
        let (left, left_len) = colors(&b.left, true);
        let mut out = [0; 16];
        let (mut n, mut a, mut l) = (0, 0, 0);
        while a < above_len || l < left_len {
            let color = if l < left_len && (a >= above_len || left[l] < above[a]) {
                l += 1;
                left[l - 1]
            } else {
                a += 1;
                if l < left_len && left[l] == above[a - 1] {
                    l += 1;
                }
                above[a - 1]
            };
            if n == 0 || out[n - 1] != color {
                out[n] = color;
                n += 1;
            }
        }
        (out, n)
    }

    fn palette_colors(&mut self, bits: u32, b: &Current, plane: usize, size: usize) -> [u16; 8] {
        let (cache, cached) = self.palette_cache(b, plane);
        let msac = &mut self.msac;
        let mut colors = [0u16; 8];
        let mut n = 0;
        for &color in &cache[..cached] {
            if n >= size {
                break;
            }
            if msac.bit() {
                colors[n] = color;
                n += 1;
            }
        }
        if n < size {
            colors[n] = msac.literal(bits) as u16;
            n += 1;
        }
        if n < size {
            // Colours of luma differ, those of U may repeat.
            let step = (plane == 0) as i32;
            let mut delta_bits = bits - 3 + msac.literal(2);
            while n < size {
                let value = colors[n - 1] as i32 + msac.literal(delta_bits) as i32 + step;
                let value = value.min((1 << bits) - 1);
                colors[n] = value as u16;
                let range = ((1 << bits) - value - step).max(1) as u32;
                delta_bits = delta_bits.min(range.next_power_of_two().trailing_zeros());
                n += 1;
            }
        }
        colors[..size].sort_unstable();
        colors
    }

    /// `palette_tokens()`: the colour index of every sample.
    fn palette_tokens(&mut self, params: &Params, b: &Current, out: &mut Records) {
        let (width, height) = (b.w4 * 4, b.h4 * 4);
        let seen_w = width.min((self.frame_cols - b.col) * 4);
        let seen_h = height.min((self.frame_rows - b.row) * 4);
        for plane in 0..2 {
            let size = b.palette[plane] as usize;
            if size == 0 {
                continue;
            }
            let (subx, suby) = params.sub(plane);
            let (mut w, mut h) = (width >> subx, height >> suby);
            let (mut sw, mut sh) = (seen_w >> subx, seen_h >> suby);
            // Chroma of a 4x16 or 16x4 block covers the one before it too.
            if w < 4 {
                (w, sw) = (w + 2, sw + 2);
            }
            if h < 4 {
                (h, sh) = (h + 2, sh + 2);
            }
            self.color_indices(plane, size, sw, sh);
            for row in 0..h {
                let from = &self.color_map[row.min(sh - 1) * 64..][..sw];
                out.color_maps.extend_from_slice(from);
                let length = out.color_maps.len() + w - sw;
                out.color_maps.resize(length, from[sw - 1]);
            }
        }
    }

    fn color_indices(&mut self, plane: usize, size: usize, w: usize, h: usize) {
        let (msac, c) = (&mut self.msac, &mut *self.cdf);
        let map = &mut self.color_map[..];
        map[0] = msac.non_symmetric(size as u32) as u8;
        for i in 1..w + h - 1 {
            for col in (i.saturating_sub(h - 1)..=i.min(w - 1)).rev() {
                let row = i - col;
                let (order, ctx) = color_context(map, row, col);
                let symbol = match (size, plane) {
                    (2, 0) => msac.bool(&mut c.palette_size_2_y_color[ctx]) as usize,
                    (3, 0) => msac.symbol(&mut c.palette_size_3_y_color[ctx], 3),
                    (4, 0) => msac.symbol(&mut c.palette_size_4_y_color[ctx], 4),
                    (5, 0) => msac.symbol(&mut c.palette_size_5_y_color[ctx], 5),
                    (6, 0) => msac.symbol(&mut c.palette_size_6_y_color[ctx], 6),
                    (7, 0) => msac.symbol(&mut c.palette_size_7_y_color[ctx], 7),
                    (_, 0) => msac.symbol(&mut c.palette_size_8_y_color[ctx], 8),
                    (2, _) => msac.bool(&mut c.palette_size_2_uv_color[ctx]) as usize,
                    (3, _) => msac.symbol(&mut c.palette_size_3_uv_color[ctx], 3),
                    (4, _) => msac.symbol(&mut c.palette_size_4_uv_color[ctx], 4),
                    (5, _) => msac.symbol(&mut c.palette_size_5_uv_color[ctx], 5),
                    (6, _) => msac.symbol(&mut c.palette_size_6_uv_color[ctx], 6),
                    (7, _) => msac.symbol(&mut c.palette_size_7_uv_color[ctx], 7),
                    _ => msac.symbol(&mut c.palette_size_8_uv_color[ctx], 8),
                };
                map[row * 64 + col] = order[symbol & 7];
            }
        }
    }

    // ---- transform sizes ---------------------------------------------------

    fn block_tx_size(&mut self, params: &Params, b: &mut Current) {
        let (at, row) = (b.col - self.col_start, b.row & 31);
        let select = params.hdr.tx_mode == TxMode::Select && b.size > BLOCK_4X4 && !b.lossless;
        let largest = max_tx_size_rect(b.size);
        if select && b.inter && !b.skip {
            b.split_tx = true;
            let end = (b.row + b.h4, b.col + b.w4);
            for row in (b.row..end.0).step_by(tx_h(largest) / 4) {
                for col in (b.col..end.1).step_by(tx_w(largest) / 4) {
                    self.var_tx_size(b, row, col, largest, 0);
                }
            }
            return;
        }
        b.tx_size = if b.lossless { TX_4X4 } else { largest };
        if select && !(b.skip && b.inter) {
            let above = if b.above.inter {
                bw4(b.above.size as usize) * 4
            } else {
                1 << self.above.tx[at]
            };
            let left = if b.left.inter {
                bh4(b.left.size as usize) * 4
            } else {
                1 << self.left.tx[row]
            };
            let ctx = (b.has_above && above >= tx_w(largest)) as usize
                + (b.has_left && left >= tx_h(largest)) as usize;
            let (msac, cdf) = (&mut self.msac, &mut *self.cdf);
            let depth = match max_tx_depth(b.size) {
                4 => msac.symbol4(&mut cdf.tx_64x64[ctx], 3),
                3 => msac.symbol4(&mut cdf.tx_32x32[ctx], 3),
                2 => msac.symbol4(&mut cdf.tx_16x16[ctx], 3),
                _ => msac.bool(&mut cdf.tx_8x8[ctx]) as usize,
            };
            for _ in 0..depth {
                b.tx_size = split_tx_size(b.tx_size);
            }
        }
        span(&mut self.above.tx, at, b.w4, tx_w_log2(b.tx_size) as u8);
        span(&mut self.left.tx, row, b.h4, tx_h_log2(b.tx_size) as u8);
    }

    /// `read_var_tx_size()`.
    fn var_tx_size(&mut self, b: &mut Current, row: usize, col: usize, size: usize, depth: usize) {
        if row >= self.frame_rows || col >= self.frame_cols {
            return;
        }
        let at = col - self.col_start;
        if size != TX_4X4 && depth < 2 {
            let above = self.above.tx[at] < tx_w_log2(size) as u8;
            let left = self.left.tx[row & 31] < tx_h_log2(size) as u8;
            let largest = (b.w4.max(b.h4).min(16)).trailing_zeros() as usize;
            let ctx = (tx_size_sqr_up(size) != largest) as usize * 3
                + (TX_SIZES - 1 - largest) * 6
                + above as usize
                + left as usize;
            if self.msac.bool(&mut self.cdf.txfm_split[ctx]) {
                let sub = split_tx_size(size);
                for r in (row..row + tx_h(size) / 4).step_by(tx_h(sub) / 4) {
                    for c in (col..col + tx_w(size) / 4).step_by(tx_w(sub) / 4) {
                        self.var_tx_size(b, r, c, sub, depth + 1);
                    }
                }
                return;
            }
        }
        self.tx_map[row & 31][col & 31] = size as u8;
        span(
            &mut self.above.tx,
            at,
            tx_w(size) / 4,
            tx_w_log2(size) as u8,
        );
        span(
            &mut self.left.tx,
            row & 31,
            tx_h(size) / 4,
            tx_h_log2(size) as u8,
        );
    }

    // ---- residual ----------------------------------------------------------

    /// `residual()`: every transform block of the block, in 64x64 pieces.
    fn transforms(
        &mut self,
        frame: &FrameData,
        w: &mut Writers,
        out: &mut Records,
        b: &Current,
    ) -> Result<()> {
        let params = &frame.params;
        self.residual.set_quantiser(params, b.segment, self.qindex);
        let planes = if b.has_chroma { 3 } else { 1 };
        if b.inter {
            // Inter blocks are predicted before any of their residual.
            for plane in 0..planes {
                self.mark_decoded(params, b, plane);
            }
        }
        for down in (0..b.h4).step_by(16) {
            for right in (0..b.w4).step_by(16) {
                let (row, col) = (b.row + down, b.col + right);
                let (w4, h4) = (b.w4.min(16), b.h4.min(16));
                for plane in 0..planes {
                    let (subx, suby) = params.sub(plane);
                    if plane == 0 && b.split_tx {
                        self.transform_tree(frame, w, out, b, row, col, w4, h4)?;
                        continue;
                    }
                    let size = if b.lossless {
                        TX_4X4
                    } else {
                        plane_tx_size(plane, b.tx_size, b.size, subx, suby)
                    };
                    let (x0, y0) = (col >> subx, row >> suby);
                    let x1 = (x0 + (w4 >> subx).max(1)).min(self.frame_cols >> subx);
                    let y1 = (y0 + (h4 >> suby).max(1)).min(self.frame_rows >> suby);
                    for y in (y0..y1).step_by(tx_h(size) / 4) {
                        for x in (x0..x1).step_by(tx_w(size) / 4) {
                            self.transform(frame, w, out, b, plane, x, y, size)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The luma transforms of an inter block with sizes of their own.
    #[allow(clippy::too_many_arguments)]
    fn transform_tree(
        &mut self,
        frame: &FrameData,
        w: &mut Writers,
        out: &mut Records,
        b: &Current,
        row: usize,
        col: usize,
        w4: usize,
        h4: usize,
    ) -> Result<()> {
        if row >= self.frame_rows || col >= self.frame_cols {
            return Ok(());
        }
        let size = self.tx_map[row & 31][col & 31] as usize;
        if w4 * 4 <= tx_w(size) && h4 * 4 <= tx_h(size) {
            return self.transform(frame, w, out, b, 0, col, row, size);
        }
        let (w2, h2) = (
            if w4 >= h4 { w4 / 2 } else { w4 },
            if h4 >= w4 { h4 / 2 } else { h4 },
        );
        for r in (row..row + h4).step_by(h2) {
            for c in (col..col + w4).step_by(w2) {
                self.transform_tree(frame, w, out, b, r, c, w2, h2)?;
            }
        }
        Ok(())
    }

    /// `HaveAboveRt` and the like for a block at (`x`, `y`) of a plane, in
    /// units of four samples.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn edge_flags(
        &self,
        params: &Params,
        b: &Current,
        plane: usize,
        x: usize,
        y: usize,
        w4: usize,
        h4: usize,
    ) -> u8 {
        let (subx, suby) = params.sub(plane);
        let (up, left) = if plane == 0 {
            (b.has_above, b.has_left)
        } else {
            (b.has_above_chroma, b.has_left_chroma)
        };
        let mask = params.sb4 - 1;
        let (row, col) = (y & (mask >> suby), x & (mask >> subx));
        let decoded = &self.decoded[plane];
        let up_right = (decoded[row] >> (col + w4 + 1)) & 1 != 0;
        let down_left = (decoded[row + h4 + 1] >> col) & 1 != 0;
        (up || y > b.row >> suby) as u8 * EDGE_UP
            | (left || x > b.col >> subx) as u8 * EDGE_LEFT
            | up_right as u8 * EDGE_UP_RIGHT
            | down_left as u8 * EDGE_DOWN_LEFT
    }

    fn mark_decoded(&mut self, params: &Params, b: &Current, plane: usize) {
        let (subx, suby) = params.sub(plane);
        let (w4, h4) = ((b.w4 >> subx).max(1), (b.h4 >> suby).max(1));
        self.mark(params, plane, b.col >> subx, b.row >> suby, w4, h4);
    }

    #[inline]
    fn mark(&mut self, params: &Params, plane: usize, x: usize, y: usize, w4: usize, h4: usize) {
        let (subx, suby) = params.sub(plane);
        let mask = params.sb4 - 1;
        let (row, col) = (y & (mask >> suby), x & (mask >> subx));
        let bits = ((1u64 << w4) - 1) << (col + 1);
        for row in &mut self.decoded[plane][row + 1..row + 1 + h4] {
            *row |= bits;
        }
    }

    /// `transform_block()` without the reconstruction.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn transform(
        &mut self,
        frame: &FrameData,
        w: &mut Writers,
        out: &mut Records,
        b: &Current,
        plane: usize,
        x: usize,
        y: usize,
        size: usize,
    ) -> Result<()> {
        let params = &frame.params;
        let (subx, suby) = params.sub(plane);
        let (w4, h4) = (tx_w(size) / 4, tx_h(size) / 4);
        let mut record = Transform {
            x: x as u16,
            y: y as u16,
            plane: plane as u8,
            size: size as u8,
            ..Transform::default()
        };
        if !b.inter {
            record.edge = self.edge_flags(params, b, plane, x, y, w4, h4);
            self.mark(params, plane, x, y, w4, h4);
        }
        let above = x - (self.col_start >> subx);
        let left = y & (31 >> suby);
        if !b.skip {
            self.coefficients(params, out, b, &mut record, above, left)?;
        }
        if !b.inter || record.coefs > 0 {
            out.transforms.push(record);
        }
        if params.filter_levels {
            // Inside of a skipped inter block nothing is filtered.
            let inside = b.skip && b.inter;
            let (wc, hc) = (
                edge_class(tx_w_log2(size) - 2),
                edge_class(tx_h_log2(size) - 2),
            );
            let [vertical, horizontal] = &mut w.edges[plane];
            if !inside || x == b.col >> subx {
                for (i, &before) in self.left.edge[plane][left..left + h4].iter().enumerate() {
                    let before = if x == 0 {
                        0
                    } else if above == 0 {
                        3
                    } else {
                        before
                    };
                    vertical.set(x, y + i, wc.min(before));
                }
            }
            if !inside || y == b.row >> suby {
                let top = y == self.row_start >> suby;
                for (i, &before) in self.above.edge[plane][above..above + w4].iter().enumerate() {
                    let before = if y == 0 {
                        0
                    } else if top {
                        3
                    } else {
                        before
                    };
                    horizontal.set(x + i, y, hc.min(before));
                }
            }
            span(&mut self.left.edge[plane], left, h4, wc);
            span(&mut self.above.edge[plane], above, w4, hc);
        }
        Ok(())
    }

    /// `coeffs()` with the contexts it uses and leaves.
    fn coefficients(
        &mut self,
        params: &Params,
        out: &mut Records,
        b: &Current,
        record: &mut Transform,
        above: usize,
        left: usize,
    ) -> Result<()> {
        let (plane, size) = (record.plane as usize, record.size as usize);
        let (subx, suby) = params.sub(plane);
        let (w4, h4) = (tx_w(size) / 4, tx_h(size) / 4);
        let up = load(&self.above.coef[plane][above..above + w4]);
        let side = load(&self.left.coef[plane][left..left + h4]);
        let (up_any, side_any) = (fold(up), fold(side));
        let block = plane_residual_size(b.size, plane, subx, suby);
        let whole = bw4(block) == w4 && bh4(block) == h4;
        let ctx = if plane == 0 {
            let (some, large) = (
                (up_any != 0, side_any != 0),
                (up_any & 0x3c != 0, side_any & 0x3c != 0),
            );
            match (some, large) {
                _ if whole => 0,
                ((false, false), _) => 1,
                ((true, true), (false, false)) => 4,
                ((true, true), (true, true)) => 6,
                ((true, true), _) => 5,
                (_, (l0, l1)) => 2 + (l0 || l1) as usize,
            }
        } else {
            let smaller = bw4(block) * bh4(block) > w4 * h4;
            7 + (up_any != 0) as usize + (side_any != 0) as usize + if smaller { 3 } else { 0 }
        };
        let size_ctx = (tx_size_sqr(size) + tx_size_sqr_up(size) + 1) >> 1;
        let all_zero = self.msac.bool(&mut self.cdf.txb_skip[size_ctx][ctx]);
        let mut kind = DCT_DCT;
        if !all_zero {
            kind = if plane == 0 {
                self.transform_type(params, b, size)
            } else {
                self.chroma_type(params, b, record)
            };
        }
        let (row, col) = (record.y as usize, record.x as usize);
        if plane == 0 && b.inter && b.has_chroma {
            for cells in &mut self.tx_types[row & 31..(row & 31) + h4] {
                span(cells, col & 31, w4, kind as u8);
            }
        }
        let mut level = 0;
        if !all_zero {
            record.kind = kind as u8;
            let sign_ctx = {
                const NEGATIVE: u128 = u128::from_ne_bytes([0x40; 16]);
                const POSITIVE: u128 = u128::from_ne_bytes([0x80; 16]);
                let count = |mask: u128| (up & mask).count_ones() + (side & mask).count_ones();
                match count(POSITIVE).cmp(&count(NEGATIVE)) {
                    std::cmp::Ordering::Less => 1,
                    std::cmp::Ordering::Equal => 0,
                    std::cmp::Ordering::Greater => 2,
                }
            };
            level = self.residual.read(
                &mut self.msac,
                &mut self.cdf,
                record,
                size_ctx,
                sign_ctx,
                &mut out.coefs,
            )?;
        }
        // Outside of the frame the contexts stay zero.
        let seen_w = w4.min((self.frame_cols >> subx) - col);
        let seen_h = h4.min((self.frame_rows >> suby) - row);
        span(&mut self.above.coef[plane], above, w4, level);
        span(&mut self.left.coef[plane], left, h4, level);
        if seen_w < w4 {
            self.above.coef[plane][above + seen_w..above + w4].fill(0);
        }
        if seen_h < h4 {
            self.left.coef[plane][left + seen_h..left + h4].fill(0);
        }
        Ok(())
    }

    fn transform_type(&mut self, params: &Params, b: &Current, size: usize) -> usize {
        let set = tx_set(params, b.inter, size);
        if set == TX_SET_DCTONLY || params.segment_qidx[b.segment] == 0 {
            return DCT_DCT;
        }
        let (msac, cdf) = (&mut self.msac, &mut *self.cdf);
        let square = tx_size_sqr(size);
        let kind = if b.inter {
            match set {
                TX_SET_INTER_1 => {
                    TX_TYPE_INTER_INV_SET1
                        [msac.symbol(&mut cdf.inter_tx_type_set1[square.min(1)], 16)]
                }
                TX_SET_INTER_2 => {
                    TX_TYPE_INTER_INV_SET2[msac.symbol(&mut cdf.inter_tx_type_set2, 12)]
                }
                _ => {
                    TX_TYPE_INTER_INV_SET3[msac.bool(&mut cdf.inter_tx_type_set3[square]) as usize]
                }
            }
        } else {
            let direction = match b.filter_intra {
                0 => b.y_mode,
                mode => FILTER_INTRA_MODE_TO_INTRA_DIR[mode as usize - 1],
            };
            if set == TX_SET_INTRA_1 {
                TX_TYPE_INTRA_INV_SET1
                    [msac.symbol(&mut cdf.intra_tx_type_set1[square][direction], 7)]
            } else {
                TX_TYPE_INTRA_INV_SET2
                    [msac.symbol(&mut cdf.intra_tx_type_set2[square][direction], 5)]
            }
        };
        kind as usize
    }

    /// `compute_tx_type()` for chroma, which has no type of its own.
    fn chroma_type(&self, params: &Params, b: &Current, record: &Transform) -> usize {
        let size = record.size as usize;
        if b.lossless || tx_size_sqr_up(size) > TX_32X32 {
            return DCT_DCT;
        }
        let kind = if b.inter {
            let col = ((record.x as usize) << params.subx).max(b.col);
            let row = ((record.y as usize) << params.suby).max(b.row);
            self.tx_types[row & 31][col & 31] as usize
        } else {
            MODE_TO_TXFM[b.uv_mode] as usize
        };
        let allowed = match tx_set(params, b.inter, size) {
            TX_SET_INTER_1 => true,
            TX_SET_INTER_2 => kind < V_ADST,
            TX_SET_INTER_3 => kind == DCT_DCT || kind == IDTX,
            set => TX_TYPE_IN_SET_INTRA[set][kind] != 0,
        };
        if allowed {
            kind
        } else {
            DCT_DCT
        }
    }
}

/// Up to 16 context bytes in one register.
#[inline(always)]
fn load(bytes: &[u8]) -> u128 {
    match *bytes {
        [a] => a as u128,
        [a, b] => u16::from_ne_bytes([a, b]) as u128,
        [a, b, c, d] => u32::from_ne_bytes([a, b, c, d]) as u128,
        _ => match bytes.try_into() {
            Ok(bytes) => u64::from_ne_bytes(bytes) as u128,
            Err(_) => u128::from_ne_bytes(bytes.try_into().unwrap()),
        },
    }
}

/// All bytes of a register or'ed together.
#[inline(always)]
fn fold(x: u128) -> u8 {
    let x = (x >> 64) as u64 | x as u64;
    let x = x | x >> 32;
    let x = x | x >> 16;
    (x | x >> 8) as u8
}

/// `get_tx_set()`.
fn tx_set(params: &Params, inter: bool, size: usize) -> usize {
    let (square, up) = (tx_size_sqr(size), tx_size_sqr_up(size));
    let reduced = params.hdr.reduced_tx_set;
    if up > TX_32X32 {
        TX_SET_DCTONLY
    } else if inter {
        if reduced || up == TX_32X32 {
            TX_SET_INTER_3
        } else if square == TX_16X16 {
            TX_SET_INTER_2
        } else {
            TX_SET_INTER_1
        }
    } else if up == TX_32X32 {
        TX_SET_DCTONLY
    } else if reduced || square == TX_16X16 {
        TX_SET_INTRA_2
    } else {
        TX_SET_INTRA_1
    }
}

fn is_smooth(mode: u8) -> bool {
    matches!(mode as usize, SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED)
}

/// `get_mode()`: the mode of one vector of a pair.
fn mode_of(mode: usize, list: usize) -> usize {
    match (mode, list) {
        (NEAREST_NEARESTMV, _) | (NEAREST_NEWMV, 0) | (NEW_NEARESTMV, 1) => NEARESTMV,
        (NEAR_NEARMV, _) | (NEAR_NEWMV, 0) | (NEW_NEARMV, 1) => NEARMV,
        (GLOBAL_GLOBALMV, _) => GLOBALMV,
        (NEAREST_NEARESTMV.., _) => NEWMV,
        _ => mode,
    }
}

/// `neg_deinterleave()` (section 5.11.9).
fn neg_deinterleave(diff: i32, reference: i32, max: i32) -> i32 {
    if reference == 0 {
        return diff;
    }
    if reference >= max - 1 {
        return max - diff - 1;
    }
    let near = |diff: i32| {
        if diff & 1 != 0 {
            reference + ((diff + 1) >> 1)
        } else {
            reference - (diff >> 1)
        }
    };
    if 2 * reference < max {
        if diff <= 2 * reference {
            near(diff)
        } else {
            diff
        }
    } else if diff <= 2 * (max - reference - 1) {
        near(diff)
    } else {
        max - (diff + 1)
    }
}

fn is_single(info: &Info) -> bool {
    info.refs[1] == INTRA_FRAME || info.refs[1] == NONE_REF_FRAME
}

fn comp_mode_ctx(b: &Current) -> usize {
    let backward = |info: &Info| (BWDREF_FRAME..=ALTREF_FRAME).contains(&info.refs[0]);
    let intra = |info: &Info| info.refs[0] == INTRA_FRAME;
    let (above, left) = (&b.above, &b.left);
    match (b.has_above, b.has_left) {
        (true, true) => match (is_single(above), is_single(left)) {
            (true, true) => (backward(above) ^ backward(left)) as usize,
            (true, false) => 2 + (backward(above) || intra(above)) as usize,
            (false, true) => 2 + (backward(left) || intra(left)) as usize,
            (false, false) => 4,
        },
        (false, false) => 1,
        (has_above, _) => {
            let info = if has_above { above } else { left };
            if is_single(info) {
                backward(info) as usize
            } else {
                3
            }
        }
    }
}

fn comp_ref_type_ctx(b: &Current) -> usize {
    let backward = |r: u8| r >= BWDREF_FRAME;
    let intra = |info: &Info| info.refs[0] == INTRA_FRAME;
    let compound = |used: bool, info: &Info| used && !intra(info) && !is_single(info);
    let (above, left) = (&b.above, &b.left);
    let above_comp = compound(b.has_above, above);
    let left_comp = compound(b.has_left, left);
    let one_way = |info: &Info| backward(info.refs[0]) == backward(info.refs[1]);
    let above_uni = above_comp && one_way(above);
    let left_uni = left_comp && one_way(left);
    if b.has_above && !intra(above) && b.has_left && !intra(left) {
        let same = (backward(above.refs[0]) == backward(left.refs[0])) as usize;
        match (above_comp, left_comp) {
            (false, false) => 1 + 2 * same,
            (false, true) => {
                if left_uni {
                    3 + same
                } else {
                    1
                }
            }
            (true, false) => {
                if above_uni {
                    3 + same
                } else {
                    1
                }
            }
            (true, true) => match (above_uni, left_uni) {
                (false, false) => 0,
                (true, true) => {
                    3 + ((above.refs[0] == BWDREF_FRAME) == (left.refs[0] == BWDREF_FRAME)) as usize
                }
                _ => 2,
            },
        }
    } else if b.has_above && b.has_left {
        if above_comp {
            1 + 2 * above_uni as usize
        } else if left_comp {
            1 + 2 * left_uni as usize
        } else {
            2
        }
    } else if above_comp {
        4 * above_uni as usize
    } else if left_comp {
        4 * left_uni as usize
    } else {
        2
    }
}

fn interp_filter_ctx(b: &Current, dir: usize) -> usize {
    let kind = |info: &Info| {
        if info.refs.contains(&b.refs[0]) {
            info.filters[dir] as usize
        } else {
            3
        }
    };
    let (above, left) = (kind(&b.above), kind(&b.left));
    let base = (dir * 2 + b.is_compound() as usize) * 4;
    base + if left == above || above == 3 {
        left
    } else if left == 3 {
        above
    } else {
        3
    }
}

/// `get_palette_color_context()`: the colours around a sample, most likely
/// first, and the context for coding its place in that list.
fn color_context(map: &[u8], row: usize, col: usize) -> ([u8; 8], usize) {
    let at = row * 64 + col;
    // Colours of the neighbours with their scores, in order of colour.
    let mut found = [(0u8, 0u8); 3];
    let mut count = 0;
    let mut add = |color: u8, score: u8| {
        for (c, s) in &mut found[..count] {
            if *c == color {
                *s += score;
                return;
            }
        }
        found[count] = (color, score);
        count += 1;
    };
    if col > 0 {
        add(map[at - 1], 2);
    }
    if row > 0 && col > 0 {
        add(map[at - 65], 1);
    }
    if row > 0 {
        add(map[at - 64], 2);
    }
    let found = &mut found[..count];
    // Highest score first, then lowest colour.
    found.sort_unstable_by_key(|&(color, score)| (std::cmp::Reverse(score), color));
    let mut order = [0; 8];
    let mut used = 0u32;
    let mut hash = 0;
    for (i, &(color, score)) in found.iter().enumerate() {
        order[i] = color;
        used |= 1 << color;
        hash += score as usize * if i == 0 { 1 } else { 2 };
    }
    let mut n = found.len();
    for color in 0..8 {
        if used >> color & 1 == 0 {
            order[n] = color;
            n += 1;
        }
    }
    const CONTEXTS: [u8; 9] = [0, 0, 0, 0, 0, 4, 3, 2, 1];
    (order, CONTEXTS[hash.min(8)] as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_copy_reads_decoded_samples_of_its_tile_only() {
        // A 16x16 block at (256, 640) of a tile from (128, 64) to (512, 1024),
        // in superblocks of 64 samples.
        let block = |size, row, col| BlockCopy {
            row,
            col,
            size,
            chroma_x: true,
            chroma_y: true,
            rows: 32..128,
            cols: 16..256,
            sb128: false,
        };
        let allows = |dy: i32, dx: i32| block(BLOCK_16X16, 64, 160).allows(Mv::new(dy * 8, dx * 8));
        // The last column that is 256 samples behind, and the next.
        assert!(allows(0, -272) && !allows(0, -271));
        // Each superblock row further up allows 320 samples more.
        assert!(allows(-16, 48) && !allows(-16, 49));
        assert!(allows(-80, 368) && !allows(-80, 369));
        // The edges of the tile.
        assert!(allows(-128, 0) && !allows(-129, 0));
        assert!(allows(0, -576) && !allows(0, -577));
        assert!(!allows(240, -576) && !allows(241, -576));
        // Not itself, not below, no fractions.
        assert!(!allows(0, 0) && !allows(64, -576));
        assert!(!block(BLOCK_16X16, 64, 160).allows(Mv::new(4, -8 * 400)));
        // Chroma of a 4x4 block starts four samples earlier.
        let small = |row, col, dy, dx| block(BLOCK_4X4, row, col).allows(Mv::new(dy * 8, dx * 8));
        assert!(small(65, 161, -128, 0) && !small(65, 161, -132, 0));
        assert!(small(65, 161, 0, -576) && !small(65, 161, 0, -580));
    }
}
