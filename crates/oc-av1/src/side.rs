//! Side information of a frame that later stages and later frames use.

use crate::constants::*;
use crate::grid::Grid;
use crate::restore::Unit;
use crate::syntax::{Mv, Params};

/// A stored motion vector (section 7.19). Reference 0 means there is none.
#[derive(Clone, Copy, Default, PartialEq)]
pub struct SavedMv {
    pub mv: Mv,
    pub reference: u8,
}

#[derive(Default)]
pub struct Side {
    /// Deblocking levels of each 4x4 block: luma across vertical and
    /// horizontal edges, then U and V.
    pub levels: Grid<[u8; 4]>,
    /// What to filter on the left and on the top side of each 4x4 block of
    /// each plane: 0 nothing, else 1 plus the binary logarithm of the smaller
    /// transform in units of four samples, at most 3.
    pub edges: [[Grid<u8>; 2]; 3],
    /// Transform sizes in the same measure to the left of each column of
    /// tiles, and above each row of them, where the tile itself cannot know.
    pub tile_edges: [[Grid<u8>; 2]; 3],
    /// Whether an 8x8 block has a block that is not skipped.
    pub coded: Grid<u8>,
    /// CDEF index plus one of each 64x64 block; 0 leaves it alone.
    pub cdef: Grid<u8>,
    pub units: [Grid<Unit>; 3],
}

impl<T: Copy + Default> Default for Grid<T> {
    fn default() -> Self {
        Grid::new(0, 0)
    }
}

impl Side {
    pub fn reset(&mut self, params: &Params) {
        let hdr = &params.hdr;
        let (cols, rows) = (hdr.mi_cols, hdr.mi_rows);
        let filter = params.filter_levels;
        let size = |on: bool, cols: usize, rows: usize| if on { (cols, rows) } else { (0, 0) };
        let (c, r) = size(filter, cols, rows);
        self.levels.reset(c, r);
        for plane in 0..3 {
            let (subx, suby) = params.sub(plane);
            let (c, r) = size(filter && plane < params.planes, cols >> subx, rows >> suby);
            self.edges[plane]
                .iter_mut()
                .for_each(|grid| grid.reset(c, r));
            let used = c > 0;
            let [left, above] = &mut self.tile_edges[plane];
            let (c0, r0) = size(used && hdr.tile_cols > 1, hdr.tile_cols, r);
            left.reset(r0, c0);
            let (c0, r0) = size(used && hdr.tile_rows > 1, c, hdr.tile_rows);
            above.reset(c0, r0);
            let (c, r) = match hdr.frame_restoration_type[plane] {
                RESTORE_NONE => (0, 0),
                _ if plane >= params.planes => (0, 0),
                _ => restoration_units(params, plane),
            };
            self.units[plane].reset(c, r);
        }
        let (c, r) = size(params.cdef, cols.div_ceil(2), rows.div_ceil(2));
        self.coded.reset(c, r);
        let (c, r) = size(params.cdef, cols.div_ceil(16), rows.div_ceil(16));
        self.cdef.reset(c, r);
    }
}

/// Size of a plane after superresolution.
pub fn plane_size(params: &Params, plane: usize) -> (usize, usize) {
    let (subx, suby) = params.sub(plane);
    let (w, h) = (
        params.hdr.upscaled_width as usize,
        params.hdr.frame_height as usize,
    );
    ((w + subx) >> subx, (h + suby) >> suby)
}

/// Columns and rows of loop restoration units (`unitCols`, `unitRows`).
pub fn restoration_units(params: &Params, plane: usize) -> (usize, usize) {
    let unit = params.hdr.loop_restoration_size[plane].max(1);
    let count = |size: usize| ((size + (unit >> 1)) / unit).max(1);
    let (w, h) = plane_size(params, plane);
    (count(w), count(h))
}

/// The measure of [`Side::edges`] for a transform of `4 << log2` samples.
pub fn edge_class(log2: usize) -> u8 {
    1 + log2.min(2) as u8
}
