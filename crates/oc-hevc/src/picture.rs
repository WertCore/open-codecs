//! Picture storage and the per-block metadata a decoder needs.

use crate::frame::{Format, Rows, Strip};
use crate::simd::Sample;

/// One image plane. Samples are kept in 16 bit words so 8 and 10 bit
/// streams share the same representation; only the low bits are used.
#[derive(Clone, Debug)]
pub struct Plane {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u16>,
}

impl Plane {
    pub fn new(width: usize, height: usize) -> Plane {
        Plane { width, height, data: vec![0; width * height] }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> u16 {
        self.data[y * self.width + x]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: u16) {
        if let Some((wx, wy)) = crate::trace::watch_target() {
            if wx == x && wy == y {
                eprintln!(
                    "WATCH ptr {:p} {}x{} ({},{}) = {}",
                    self.data.as_ptr(),
                    self.width,
                    self.height,
                    x,
                    y,
                    v
                );
            }
        }
        self.data[y * self.width + x] = v;
    }

    /// Reads with clamping, used by the motion compensator at picture edges.
    pub fn get_clamped(&self, x: isize, y: isize) -> u16 {
        let x = x.clamp(0, self.width as isize - 1) as usize;
        let y = y.clamp(0, self.height as isize - 1) as usize;
        self.get(x, y)
    }
}

/// What the loop filters and later pictures need to know about one slice.
#[derive(Debug, Clone, Default)]
pub struct SliceParams {
    /// Picture order counts of the slice's reference picture lists, which
    /// give its reference indices a meaning outside the slice.
    pub ref_poc: [Vec<i32>; 2],
    /// Long term flags matching `ref_poc`.
    pub lt_ref: [Vec<bool>; 2],
    pub deblock: bool,
    /// Twice `slice_beta_offset_div2` and `slice_tc_offset_div2`.
    pub beta_offset: i32,
    pub tc_offset: i32,
    /// `slice_loop_filter_across_slices_enabled_flag`.
    pub filter_across: bool,
}

/// Prediction mode of a coding block (H.265 7.4.9.5).
pub const PRED_INTRA: u8 = 0;
pub const PRED_INTER: u8 = 1;
pub const PRED_SKIP: u8 = 2;
/// Pulse code modulation, stored as intra for prediction purposes but
/// flagged separately so deblocking can be disabled at its edges.
pub const PRED_PCM: u8 = 3;

/// Edge of a transform block, for [`PicInfo::edges`].
pub const EDGE_TU: u8 = 1;
/// Edge of a prediction block that need not be one of a transform block.
pub const EDGE_PU: u8 = 2;

/// Per 4x4 luma cell metadata.
///
/// The decoder writes one entry per 4x4 cell of every coding block, which is
/// the granularity used by merge candidate derivation, deblocking and
/// filtering.
#[derive(Clone)]
pub struct PicInfo {
    pub width4: usize,
    pub height4: usize,
    /// First luma row that the cells describe, zero for a whole picture. While
    /// it is decoded a picture needs only a few rows of coding tree blocks:
    /// those that the in-loop filters have not finished.
    first_row: usize,
    pub log2_cb: Vec<u8>,
    pub pred_mode: Vec<u8>,
    pub skip: Vec<u8>,
    pub intra_luma: Vec<u8>,
    pub intra_chroma: Vec<u8>,
    /// Whether the cell's chroma mode was signalled as derived from
    /// luma (intra_chroma_pred_mode == 4), which gates the
    /// cross-component residual syntax (H.265 7.3.8.10).
    pub intra_chroma_dm: Vec<u8>,
    pub cbf_luma: Vec<u8>,
    pub qp: Vec<i16>,
    /// Motion parameters per reference list, shared by every 4x4 cell of a
    /// prediction block (H.265 8.5.3.1).
    pub mv: Vec<[[i16; 2]; 2]>,
    pub ref_idx: Vec<[i8; 2]>,
    /// Bit mask of the reference lists a cell actually predicts from.
    pub pred_flag: Vec<u8>,
    /// Block edges at the left and top side of each cell: [`EDGE_TU`] and
    /// [`EDGE_PU`], shifted by two for the top side.
    pub edges: Vec<u8>,
    /// Cells whose residuals were coded with cu_transquant_bypass_flag.
    pub bypass: Vec<u8>,
    /// Cells belonging to a PCM coding unit (H.265 8.4.4.4).
    pub pcm: Vec<u8>,
    /// Whether any cell is set in `bypass` or `pcm`.
    pub any_lossless: bool,
    /// Slice each cell belongs to, as an index into [`Picture::slices`].
    /// Dependent slice segments share the slice they continue. Neighbouring
    /// samples from a different slice are unavailable for prediction (6.4.1).
    pub slice_id: Vec<u32>,
    /// Tile each cell belongs to.  Neighbouring samples from a different
    /// tile are unavailable for prediction (H.265 6.4.1 / 8.4.2).
    pub tile_id: Vec<u32>,
}

impl PicInfo {
    pub fn new(width: usize, height: usize) -> PicInfo {
        PicInfo::with_rows(width.div_ceil(4), height.div_ceil(4), height.div_ceil(4))
    }

    /// Metadata that holds `rows` rows of cells at a time.
    pub(crate) fn with_rows(width4: usize, height4: usize, rows: usize) -> PicInfo {
        let n = width4 * rows;
        PicInfo {
            width4,
            height4,
            first_row: 0,
            log2_cb: vec![0; n],
            pred_mode: vec![PRED_INTRA; n],
            skip: vec![0; n],
            intra_luma: vec![1; n],
            intra_chroma: vec![0; n],
            intra_chroma_dm: vec![0; n],
            cbf_luma: vec![0; n],
            qp: vec![26; n],
            mv: vec![[[0, 0]; 2]; n],
            ref_idx: vec![[-1; 2]; n],
            pred_flag: vec![0; n],
            edges: vec![0; n],
            bypass: vec![0; n],
            pcm: vec![0; n],
            any_lossless: false,
            slice_id: vec![u32::MAX; n],
            tile_id: vec![u32::MAX; n],
        }
    }

    /// Metadata of a picture that needs none, such as one that is returned.
    pub fn empty() -> PicInfo {
        PicInfo::new(0, 0)
    }

    /// Makes the metadata of an earlier picture of the same size ready for the
    /// next one. Cells that no slice owns are never read, and those a slice
    /// decodes are written, except for the flags that few pictures use.
    pub fn reuse(&mut self) {
        self.first_row = 0;
        self.slice_id.fill(u32::MAX);
        if self.any_lossless {
            self.bypass.fill(0);
            self.pcm.fill(0);
            self.any_lossless = false;
        }
    }

    #[inline]
    pub fn index(&self, x: usize, y: usize) -> usize {
        ((y - self.first_row) / 4) * self.width4 + (x / 4)
    }

    /// The cell at the top of the coding tree block at (x, y), or the highest
    /// one of it that is still here. All of them have the same owner.
    #[inline]
    pub(crate) fn index_of_owner(&self, x: usize, y: usize) -> usize {
        self.index(x, y.max(self.first_row))
    }

    /// Rows of cells held at a time.
    pub(crate) fn rows(&self) -> usize {
        self.slice_id.len() / self.width4.max(1)
    }

    /// Makes room for the luma rows before `end`, by moving the cells from the
    /// row `keep` on, which is a multiple of 8, to the start.
    pub(crate) fn slide_window(&mut self, keep: usize, end: usize) {
        let keep = keep.max(self.first_row);
        let held = 4 * self.rows();
        if end > self.first_row + held {
            debug_assert!(keep % 8 == 0 && end <= keep + held);
            self.slide(keep);
        }
    }

    /// Moves the cells from the luma row `keep` on to the start. Those that
    /// follow them belong to no slice yet.
    fn slide(&mut self, keep: usize) {
        let from = self.index(0, keep);
        macro_rules! slide {
            ($($field:ident)*) => { $(self.$field.copy_within(from.., 0);)* };
        }
        slide!(log2_cb pred_mode skip intra_luma intra_chroma intra_chroma_dm cbf_luma qp mv);
        slide!(ref_idx pred_flag edges bypass pcm slice_id tile_id);
        let end = self.slice_id.len() - from;
        self.slice_id[end..].fill(u32::MAX);
        if self.any_lossless {
            self.bypass[end..].fill(0);
            self.pcm[end..].fill(0);
        }
        self.first_row = keep;
    }

    /// Restores the cell rectangle `[x0, x1) x [y0, y1)` (in 4x4 cell units)
    /// to the state of a fresh `PicInfo`.  A worker picture is reused across
    /// pictures when tiles are decoded in parallel; stale flags (skip, cbf,
    /// pcm, bypass, ...) must not survive into the next picture.  Only the
    /// worker's own tile columns are reset.
    pub fn reset_rect(&mut self, x0: usize, y0: usize, x1: usize, y1: usize) {
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        macro_rules! fill_field {
            ($field:ident, $value:expr) => {{
                let value = $value;
                for yy in y0..y1 {
                    let base = yy * self.width4;
                    self.$field[base + x0..base + x1].fill(value);
                }
            }};
        }
        fill_field!(log2_cb, 0);
        fill_field!(pred_mode, PRED_INTRA);
        fill_field!(skip, 0);
        fill_field!(intra_luma, 1);
        fill_field!(intra_chroma, 0);
        fill_field!(intra_chroma_dm, 0);
        fill_field!(cbf_luma, 0);
        fill_field!(qp, 26);
        fill_field!(mv, [[0, 0]; 2]);
        fill_field!(ref_idx, [-1; 2]);
        fill_field!(pred_flag, 0);
        fill_field!(edges, 0);
        fill_field!(bypass, 0);
        fill_field!(pcm, 0);
        fill_field!(slice_id, u32::MAX);
        fill_field!(tile_id, u32::MAX);
    }

    /// Copies the cell rectangle `[x0, x1) x [y0, y1)` (in 4x4 cell units)
    /// from a `PicInfo` of the same dimensions.
    pub fn copy_rect_from(
        &mut self,
        src: &PicInfo,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
    ) {
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        macro_rules! copy_field {
            ($field:ident) => {
                for yy in y0..y1 {
                    let base = yy * self.width4;
                    self.$field[base + x0..base + x1]
                        .copy_from_slice(&src.$field[base + x0..base + x1]);
                }
            };
        }
        copy_field!(log2_cb);
        copy_field!(pred_mode);
        copy_field!(skip);
        copy_field!(intra_luma);
        copy_field!(intra_chroma);
        copy_field!(intra_chroma_dm);
        copy_field!(cbf_luma);
        copy_field!(qp);
        copy_field!(mv);
        copy_field!(ref_idx);
        copy_field!(pred_flag);
        copy_field!(edges);
        copy_field!(bypass);
        copy_field!(pcm);
        copy_field!(slice_id);
        copy_field!(tile_id);
        self.any_lossless |= src.any_lossless;
    }

    /// The rows of cells that a rectangle of samples covers, each as a range
    /// of indices.
    #[inline]
    fn rows_of(&self, x: usize, y: usize, w: usize, h: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
        let x1 = ((x + w + 3) / 4).min(self.width4);
        let y1 = ((y + h + 3) / 4).min(self.height4);
        let (x0, width4, first) = (x / 4, self.width4, self.first_row / 4);
        (y / 4 - first..y1 - first).map(move |row| row * width4 + x0..row * width4 + x1)
    }

    /// Fills a rectangle of cells with a constant value of one field.
    pub fn fill_rect<F: Fn(&mut PicInfo, usize)>(&mut self, x: usize, y: usize, w: usize, h: usize, f: F) {
        for row in self.rows_of(x, y, w, h) {
            for i in row {
                f(self, i);
            }
        }
    }

    /// Records the slice and tile that a coding tree block belongs to.
    pub fn set_owner(&mut self, x: usize, y: usize, size: usize, slice: u32, tile: u32) {
        for row in self.rows_of(x, y, size, size) {
            self.slice_id[row.clone()].fill(slice);
            self.tile_id[row].fill(tile);
        }
    }

    pub fn set_pred(&mut self, x: usize, y: usize, w: usize, h: usize, pred: u8, log2_cb: u8) {
        for row in self.rows_of(x, y, w, h) {
            self.pred_mode[row.clone()].fill(pred);
            self.log2_cb[row].fill(log2_cb);
        }
    }

    pub fn set_skip(&mut self, x: usize, y: usize, w: usize, h: usize, skip: bool) {
        let v = skip as u8;
        for row in self.rows_of(x, y, w, h) {
            self.skip[row].fill(v);
        }
    }

    pub fn set_pcm(&mut self, x: usize, y: usize, w: usize, h: usize) {
        self.any_lossless = true;
        self.fill_rect(x, y, w, h, |s, i| s.pcm[i] = 1);
    }

    pub fn set_intra(&mut self, x: usize, y: usize, w: usize, h: usize, luma: u8, chroma: u8) {
        self.fill_rect(x, y, w, h, |s, i| {
            s.intra_luma[i] = luma;
            s.intra_chroma[i] = chroma;
        });
    }

    /// Chroma intra mode is coded once per coding unit, so it is stored over
    /// the whole unit while the luma modes stay per prediction block.
    pub fn set_chroma_mode(&mut self, x: usize, y: usize, w: usize, h: usize, mode: u8) {
        self.fill_rect(x, y, w, h, |s, i| s.intra_chroma[i] = mode);
    }

    pub fn set_chroma_dm(&mut self, x: usize, y: usize, w: usize, h: usize, dm: bool) {
        let v = dm as u8;
        self.fill_rect(x, y, w, h, |s, i| s.intra_chroma_dm[i] = v);
    }

    pub fn intra_chroma_dm_at(&self, x: usize, y: usize) -> bool {
        self.intra_chroma_dm[self.index(x, y)] != 0
    }

    pub fn set_qp(&mut self, x: usize, y: usize, w: usize, h: usize, qp: i16) {
        for row in self.rows_of(x, y, w, h) {
            self.qp[row].fill(qp);
        }
    }

    /// Records the motion parameters of one prediction block.
    pub fn set_motion(&mut self, x: usize, y: usize, w: usize, h: usize, m: crate::motion::Motion) {
        let flag = m.used[0] as u8 | ((m.used[1] as u8) << 1);
        for row in self.rows_of(x, y, w, h) {
            self.mv[row.clone()].fill(m.mv);
            self.ref_idx[row.clone()].fill(m.ref_idx);
            self.pred_flag[row].fill(flag);
        }
    }

    /// Motion parameters stored for the 4x4 cell containing (x, y).
    pub fn motion_at(&self, x: usize, y: usize) -> crate::motion::Motion {
        let i = self.index(x, y);
        crate::motion::Motion {
            mv: self.mv[i],
            ref_idx: self.ref_idx[i],
            used: [self.pred_flag[i] & 1 != 0, self.pred_flag[i] & 2 != 0],
        }
    }

    /// Records a transform block, or a coding unit without any: its edges,
    /// and whether it has luma coefficients.
    pub fn set_tu(&mut self, x: usize, y: usize, size: usize, cbf_luma: bool) {
        let mut top = EDGE_TU << 2;
        for row in self.rows_of(x, y, size, size) {
            self.cbf_luma[row.clone()].fill(cbf_luma as u8);
            let edges = &mut self.edges[row];
            edges.fill(top);
            if let Some(first) = edges.first_mut() {
                *first |= EDGE_TU;
            }
            top = 0;
        }
    }

    /// Records the edge of a prediction block inside a coding unit: `w` or
    /// `h` is zero, and the edge starts at `(x, y)`.
    pub fn set_pu_edge(&mut self, x: usize, y: usize, w: usize, h: usize) {
        let mark = if w == 0 { EDGE_PU } else { EDGE_PU << 2 };
        for row in self.rows_of(x, y, w.max(4), h.max(4)) {
            self.edges[row].iter_mut().for_each(|edges| *edges |= mark);
        }
    }

    pub fn set_bypass(&mut self, x: usize, y: usize, w: usize, h: usize) {
        self.any_lossless = true;
        self.fill_rect(x, y, w, h, |s, i| s.bypass[i] = 1);
    }

    #[inline]
    pub fn pred_at(&self, x: usize, y: usize) -> u8 {
        self.pred_mode[self.index(x, y)]
    }

    #[inline]
    pub fn intra_luma_at(&self, x: usize, y: usize) -> u8 {
        self.intra_luma[self.index(x, y)]
    }

    #[inline]
    pub fn qp_at(&self, x: usize, y: usize) -> i16 {
        self.qp[self.index(x, y)]
    }
}

/// A fully decoded picture plus its metadata.
#[derive(Clone)]
pub struct Picture {
    /// Size of the stored planes, which is the coded size rounded up to whole
    /// coding tree blocks.
    pub width: usize,
    pub height: usize,
    /// Size to display, which is the coded size minus the conformance window.
    pub visible_width: usize,
    pub visible_height: usize,
    pub bit_depth: u32,
    /// Bit depth of the chroma planes, which few streams choose differently.
    pub bit_depth_chroma: u32,
    /// Chroma format from the SPS: 0 monochrome, 1 4:2:0, 2 4:2:2, 3 4:4:4.
    pub chroma_format_idc: u32,
    /// Chroma subsampling factors, which follow from the chroma format.
    pub sub_w: usize,
    pub sub_h: usize,
    pub y: Plane,
    pub u: Plane,
    pub v: Plane,
    pub info: PicInfo,
    pub poc: i32,
    /// The slices of the picture in decoding order.
    pub slices: Vec<SliceParams>,
    /// `constrained_intra_pred_flag`: inter samples are unavailable for intra
    /// prediction (8.4.4.2.2).
    pub constrained_intra: bool,
    /// `intra_smoothing_disabled_flag` (8.4.4.2.3).
    pub intra_smoothing_disabled: bool,
}

impl Picture {
    pub fn new(
        width: usize,
        height: usize,
        bit_depth: u32,
        chroma_format_idc: u32,
    ) -> Picture {
        let (sub_w, sub_h) = Picture::subsampling(chroma_format_idc);
        let cw = width.div_ceil(sub_w);
        let ch = height.div_ceil(sub_h);
        Picture {
            width,
            height,
            visible_width: width,
            visible_height: height,
            bit_depth,
            bit_depth_chroma: bit_depth,
            chroma_format_idc,
            sub_w,
            sub_h,
            y: Plane::new(width, height),
            u: Plane::new(cw, ch),
            v: Plane::new(cw, ch),
            info: PicInfo::new(width, height),
            poc: 0,
            slices: Vec::new(),
            constrained_intra: false,
            intra_smoothing_disabled: false,
        }
    }

    /// Bit depth of component `c`.
    #[inline]
    pub fn depth(&self, c: usize) -> u32 {
        if c == 0 { self.bit_depth } else { self.bit_depth_chroma }
    }

    /// Scales the samples of the shallower component up when luma and chroma
    /// have different bit depths, for users that know only one.
    pub fn equalize_depths(&mut self) {
        let depth = self.bit_depth.max(self.bit_depth_chroma);
        for c in 0..3 {
            let shift = depth - self.depth(c);
            if shift != 0 {
                self.plane_mut(c).data.iter_mut().for_each(|v| *v <<= shift);
            }
        }
        (self.bit_depth, self.bit_depth_chroma) = (depth, depth);
    }

    pub fn plane(&self, c: usize) -> &Plane {
        match c { 0 => &self.y, 1 => &self.u, _ => &self.v }
    }

    pub fn plane_mut(&mut self, c: usize) -> &mut Plane {
        match c { 0 => &mut self.y, 1 => &mut self.u, _ => &mut self.v }
    }

    /// Chroma subsampling factors for a chroma format (H.265 6.4.1).
    pub fn subsampling(chroma_format_idc: u32) -> (usize, usize) {
        match chroma_format_idc {
            0 => (1, 1),
            2 => (2, 1),
            3 => (1, 1),
            _ => (2, 2),
        }
    }

    /// Horizontal and vertical shift from luma to component `c` coordinates.
    #[inline]
    pub fn shift_x(&self, c: usize) -> u32 {
        if c == 0 { 0 } else { self.sub_w.trailing_zeros() }
    }

    #[inline]
    pub fn shift_y(&self, c: usize) -> u32 {
        if c == 0 { 0 } else { self.sub_h.trailing_zeros() }
    }

    /// Runs `f` on this picture as the decoder sees one.
    pub(crate) fn with_canvas<R>(&mut self, f: impl FnOnce(&mut Canvas<u16>) -> R) -> R {
        let Picture { y, u, v, info, .. } = self;
        let planes = [y, u, v].map(|p| Strip::new(&mut p.data, p.width, p.height));
        let mut canvas = Canvas {
            rows: Rows::of(planes),
            info: std::mem::replace(info, PicInfo::empty()),
            slices: Vec::new(),
            format: Format {
                width: self.width,
                height: self.height,
                bit_depth: [self.bit_depth, self.bit_depth_chroma],
                chroma_format_idc: self.chroma_format_idc,
            },
            sub_w: self.sub_w,
            sub_h: self.sub_h,
            poc: self.poc,
            constrained_intra: self.constrained_intra,
            intra_smoothing_disabled: self.intra_smoothing_disabled,
        };
        let result = f(&mut canvas);
        *info = canvas.info;
        result
    }
}

/// A picture while it is decoded: the samples that no thread may read yet,
/// which are those of its frame, with all that prediction and the in-loop
/// filters need to know.
pub struct Canvas<'p, T> {
    pub rows: Rows<'p, T>,
    pub info: PicInfo,
    /// The slices of the picture in decoding order.
    pub slices: Vec<SliceParams>,
    pub format: Format,
    /// Chroma subsampling factors.
    pub sub_w: usize,
    pub sub_h: usize,
    pub poc: i32,
    /// See the fields of [`Picture`].
    pub constrained_intra: bool,
    pub intra_smoothing_disabled: bool,
}

impl<'p, T: Sample> Canvas<'p, T> {
    #[inline(always)]
    pub fn plane(&self, c: usize) -> &Strip<'p, T> {
        &self.rows.planes[c]
    }

    #[inline(always)]
    pub fn plane_mut(&mut self, c: usize) -> &mut Strip<'p, T> {
        &mut self.rows.planes[c]
    }

    /// Bit depth of component `c`.
    #[inline(always)]
    pub fn depth(&self, c: usize) -> u32 {
        self.format.bit_depth[(c != 0) as usize]
    }

    /// Horizontal and vertical shift from luma to component `c` coordinates.
    #[inline(always)]
    pub fn shift_x(&self, c: usize) -> u32 {
        if c == 0 { 0 } else { self.sub_w.trailing_zeros() }
    }

    #[inline(always)]
    pub fn shift_y(&self, c: usize) -> u32 {
        if c == 0 { 0 } else { self.sub_h.trailing_zeros() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_depths_keep_the_deeper_component() {
        let mut picture = Picture::new(16, 16, 10, 1);
        picture.bit_depth_chroma = 9;
        picture.y.data.fill(700);
        picture.v.data.fill(300);
        picture.equalize_depths();
        assert_eq!((picture.bit_depth, picture.bit_depth_chroma), (10, 10));
        assert_eq!((picture.y.data[0], picture.v.data[0]), (700, 600));
    }
}
