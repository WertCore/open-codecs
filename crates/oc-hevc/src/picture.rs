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
    /// Which entries of the reference picture lists are long term.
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
/// The transform block of a cell has luma coefficients. The edges at the top
/// are two bits above those at the left, and this is above both.
pub const CODED: u8 = 16;

/// Bits of [`PicInfo::modes`]: the prediction mode, PCM being intra too, the
/// size of the coding block, and whether it bypasses transform and filters.
pub const MODE_INTRA: u8 = 1;
pub const MODE_SKIP: u8 = 2;
pub const MODE_PCM: u8 = 4;
const MODE_SIZE: u32 = 3;
pub const MODE_BYPASS: u8 = 64;

/// Motion of a cell. A list that is not used has a zero vector, so that two
/// cells that move alike are equal.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CellMotion {
    pub mv: [[i16; 2]; 2],
    /// The reference index of each list, and then the numbers of the pictures:
    /// one word, as many of these are written.
    refs: u32,
}

impl CellMotion {
    const NONE: CellMotion = CellMotion::new([[0; 2]; 2], [-1; 2], [NO_PICTURE; 2]);

    const fn new(mv: [[i16; 2]; 2], ref_idx: [i8; 2], pictures: [u8; 2]) -> CellMotion {
        let refs = [ref_idx[0] as u8, ref_idx[1] as u8, pictures[0], pictures[1]];
        CellMotion { mv, refs: u32::from_le_bytes(refs) }
    }

    /// Reference index of each list, -1 if it is not used.
    #[inline(always)]
    pub fn ref_idx(&self) -> [i8; 2] {
        [self.refs as i8, (self.refs >> 8) as i8]
    }

    /// Number of the picture that each list refers to, see
    /// [`Canvas::ref_poc`].
    #[inline(always)]
    pub fn pictures(&self) -> [u8; 2] {
        [(self.refs >> 16) as u8, (self.refs >> 24) as u8]
    }
}

/// The picture number of a list that is not used.
pub const NO_PICTURE: u8 = u8::MAX;

/// Slice and tile of a coding tree block: the slice as an index into the
/// slices of the picture. Dependent slice segments share the slice they
/// continue. Neither samples nor other data of another slice or tile are
/// available for prediction (6.4.1).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Owner {
    pub slice: u32,
    pub tile: u32,
}

impl Owner {
    /// Of a block that is not decoded.
    pub const NONE: Owner = Owner { slice: u32::MAX, tile: u32::MAX };
}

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
    log2_ctb: u32,
    /// Coding tree blocks in a row.
    wctb: usize,
    pub modes: Vec<u8>,
    pub intra_luma: Vec<u8>,
    /// Chroma mode, and at the top bit whether it was signalled as derived
    /// from luma (intra_chroma_pred_mode == 4), which gates the
    /// cross-component residual syntax (H.265 7.3.8.10).
    intra_chroma: Vec<u8>,
    pub qp: Vec<i8>,
    /// Motion parameters per reference list, shared by every 4x4 cell of a
    /// prediction block (H.265 8.5.3.1).
    pub motion: Vec<CellMotion>,
    /// Block edges at the left and top side of each cell: [`EDGE_TU`] and
    /// [`EDGE_PU`], shifted by two for the top side, and [`CODED`].
    pub edges: Vec<u8>,
    /// Whether any cell is PCM or bypasses the transform.
    pub any_lossless: bool,
    /// Owner of every coding tree block of the picture.
    owners: Vec<Owner>,
}

/// Fills `h` rows of `w` cells, `width` apart, from index `at` on.
#[inline(always)]
fn fill<T: Copy>(cells: &mut [T], width: usize, at: usize, w: usize, h: usize, value: T) {
    let cells = &mut cells[at..at + (h - 1) * width + w];
    let mut row = 0;
    // Blocks are small and mostly a power of two wide, and a call to fill a
    // few bytes costs more than the bytes.
    macro_rules! rows {
        ($w:expr) => {
            for _ in 0..h {
                for cell in &mut cells[row..row + $w] {
                    *cell = value;
                }
                row += width;
            }
        };
    }
    match w {
        1 => rows!(1),
        2 => rows!(2),
        4 => rows!(4),
        _ if w % 4 == 0 => {
            // Four at a time is a whole number of vectors, of any type.
            let four = [value; 4];
            for _ in 0..h {
                for cells in cells[row..row + w].chunks_exact_mut(4) {
                    cells.copy_from_slice(&four);
                }
                row += width;
            }
        }
        _ => rows!(w),
    }
}

impl PicInfo {
    pub fn new(width: usize, height: usize) -> PicInfo {
        let (width4, height4) = (width.div_ceil(4), height.div_ceil(4));
        PicInfo::with_rows(width4, height4, height4, 6)
    }

    /// Metadata that holds `rows` rows of cells at a time.
    pub(crate) fn with_rows(width4: usize, height4: usize, rows: usize, log2_ctb: u32) -> PicInfo {
        let n = width4 * rows;
        let ctb4 = 1usize << (log2_ctb - 2);
        let wctb = width4.div_ceil(ctb4);
        PicInfo {
            width4,
            height4,
            first_row: 0,
            log2_ctb,
            wctb,
            modes: vec![MODE_INTRA; n],
            intra_luma: vec![1; n],
            intra_chroma: vec![0; n],
            qp: vec![26; n],
            motion: vec![CellMotion::NONE; n],
            edges: vec![0; n],
            any_lossless: false,
            owners: vec![Owner::NONE; wctb * height4.div_ceil(ctb4)],
        }
    }

    /// Whether [`PicInfo::with_rows`] with these arguments gives the same.
    pub(crate) fn fits(&self, width4: usize, height4: usize, rows: usize, log2_ctb: u32) -> bool {
        (self.width4, self.height4, self.modes.len(), self.log2_ctb)
            == (width4, height4, width4 * rows, log2_ctb)
    }

    /// Metadata of a picture that needs none, such as one that is returned.
    pub fn empty() -> PicInfo {
        PicInfo::new(0, 0)
    }

    /// Makes the metadata of an earlier picture of the same size ready for the
    /// next one. Cells of blocks that nobody owns are never read, and those a
    /// slice decodes are written.
    pub fn reuse(&mut self) {
        self.first_row = 0;
        self.owners.fill(Owner::NONE);
        self.any_lossless = false;
    }

    #[inline(always)]
    pub fn index(&self, x: usize, y: usize) -> usize {
        ((y - self.first_row) / 4) * self.width4 + (x / 4)
    }

    /// The owner of the coding tree block at the luma position.
    #[inline(always)]
    pub fn owner(&self, x: usize, y: usize) -> Owner {
        self.owners[(y >> self.log2_ctb) * self.wctb + (x >> self.log2_ctb)]
    }

    /// Whether the coding tree blocks at two positions have the same owner.
    #[inline(always)]
    pub fn same_owner(&self, (x0, y0): (usize, usize), (x1, y1): (usize, usize)) -> bool {
        // Most neighbours are in the same coding tree block.
        ((x0 ^ x1) | (y0 ^ y1)) >> self.log2_ctb == 0 || self.owner(x0, y0) == self.owner(x1, y1)
    }

    /// Records the slice and tile that a coding tree block belongs to.
    pub fn set_owner(&mut self, x: usize, y: usize, owner: Owner) {
        self.owners[(y >> self.log2_ctb) * self.wctb + (x >> self.log2_ctb)] = owner;
    }

    /// Makes room for the luma rows before `end`, by moving the cells from the
    /// row `keep` on, which is a multiple of 8, to the start.
    pub(crate) fn slide_window(&mut self, keep: usize, end: usize) {
        let keep = keep.max(self.first_row);
        let held = 4 * (self.modes.len() / self.width4.max(1));
        if end <= self.first_row + held {
            return;
        }
        debug_assert!(keep % 8 == 0 && end <= keep + held);
        let from = self.index(0, keep);
        macro_rules! slide {
            ($($field:ident)*) => { $(self.$field.copy_within(from.., 0);)* };
        }
        slide!(modes intra_luma intra_chroma qp motion edges);
        self.first_row = keep;
    }

    /// Copies the cell rectangle `[x0, x1) x [y0, y1)` (in 4x4 cell units)
    /// from a `PicInfo` of the same dimensions, with the owners of its blocks.
    pub fn copy_rect_from(&mut self, src: &PicInfo, x0: usize, y0: usize, x1: usize, y1: usize) {
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        macro_rules! copy {
            ($($field:ident)*) => {
                for y in y0..y1 {
                    let row = y * self.width4 + x0..y * self.width4 + x1;
                    $(self.$field[row.clone()].copy_from_slice(&src.$field[row.clone()]);)*
                }
            };
        }
        copy!(modes intra_luma intra_chroma qp motion edges);
        let ctb4 = 1 << (self.log2_ctb - 2);
        for y in (y0..y1).step_by(ctb4) {
            for x in (x0..x1).step_by(ctb4) {
                self.set_owner(4 * x, 4 * y, src.owner(4 * x, 4 * y));
            }
        }
        self.any_lossless |= src.any_lossless;
    }

    /// The cells that a rectangle of samples covers: the first, and how many
    /// there are in both directions.
    #[inline(always)]
    fn cells(&self, x: usize, y: usize, w: usize, h: usize) -> (usize, usize, usize) {
        let w4 = ((x + w + 3) / 4).min(self.width4) - x / 4;
        let h4 = ((y + h + 3) / 4).min(self.height4) - y / 4;
        (self.index(x, y), w4, h4)
    }

    /// Records the prediction mode and size of a coding block.
    pub fn set_pred(&mut self, x: usize, y: usize, w: usize, h: usize, pred: u8, log2_cb: u8) {
        self.set_mode(x, y, w, h, pred, log2_cb, false);
    }

    /// [`PicInfo::set_pred`], with `bypass` for a block without transform and
    /// in-loop filters.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn set_mode(&mut self, x: usize, y: usize, w: usize, h: usize, pred: u8, log2_cb: u8, bypass: bool) {
        let mode = match pred {
            PRED_INTRA => MODE_INTRA,
            PRED_SKIP => MODE_SKIP,
            PRED_PCM => MODE_INTRA | MODE_PCM,
            _ => 0,
        };
        self.any_lossless |= bypass || pred == PRED_PCM;
        let mode = mode | log2_cb << MODE_SIZE | if bypass { MODE_BYPASS } else { 0 };
        let (at, w, h) = self.cells(x, y, w, h);
        fill(&mut self.modes, self.width4, at, w, h, mode);
    }

    pub fn set_intra(&mut self, x: usize, y: usize, w: usize, h: usize, luma: u8) {
        let (at, w, h) = self.cells(x, y, w, h);
        fill(&mut self.intra_luma, self.width4, at, w, h, luma);
    }

    /// Records the chroma mode of a prediction block, and whether it was
    /// signalled as that of luma. Only 4:4:4 has more than one in a unit.
    pub fn set_chroma_mode(&mut self, x: usize, y: usize, w: usize, h: usize, mode: u8, derived: bool) {
        let (at, w, h) = self.cells(x, y, w, h);
        fill(&mut self.intra_chroma, self.width4, at, w, h, mode | (derived as u8) << 7);
    }

    /// What [`PicInfo::set_chroma_mode`] has recorded.
    pub fn chroma_mode_at(&self, x: usize, y: usize) -> (u8, bool) {
        let mode = self.intra_chroma[self.index(x, y)];
        (mode & 0x7f, mode >> 7 != 0)
    }

    #[inline]
    pub fn set_qp(&mut self, x: usize, y: usize, w: usize, h: usize, qp: i8) {
        let (at, w, h) = self.cells(x, y, w, h);
        fill(&mut self.qp, self.width4, at, w, h, qp);
    }

    /// Records the motion parameters of one prediction block.
    pub fn set_motion(&mut self, x: usize, y: usize, w: usize, h: usize, m: crate::motion::Motion) {
        self.set_cell_motion(x, y, w, h, m, [0; 2]);
    }

    /// [`PicInfo::set_motion`] with the numbers of the pictures referred to.
    #[inline]
    pub fn set_cell_motion(
        &mut self,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        m: crate::motion::Motion,
        pictures: [u8; 2],
    ) {
        let (mut mv, mut ref_idx, mut numbers) = ([[0; 2]; 2], [-1; 2], [NO_PICTURE; 2]);
        for l in 0..2 {
            if m.used[l] {
                (mv[l], ref_idx[l], numbers[l]) = (m.mv[l], m.ref_idx[l], pictures[l]);
            }
        }
        let cell = CellMotion::new(mv, ref_idx, numbers);
        let (at, w, h) = self.cells(x, y, w, h);
        fill(&mut self.motion, self.width4, at, w, h, cell);
    }

    /// Motion parameters stored for the 4x4 cell containing (x, y).
    #[inline]
    pub fn motion_at(&self, x: usize, y: usize) -> crate::motion::Motion {
        let cell = &self.motion[self.index(x, y)];
        crate::motion::Motion {
            mv: cell.mv,
            ref_idx: cell.ref_idx(),
            used: cell.ref_idx().map(|idx| idx >= 0),
        }
    }

    /// Records a transform block, or a coding unit without any: its edges,
    /// and whether it has luma coefficients.
    #[inline]
    pub fn set_tu(&mut self, x: usize, y: usize, size: usize, cbf_luma: bool) {
        let (at, w, h) = self.cells(x, y, size, size);
        let coded = if cbf_luma { CODED } else { 0 };
        fill(&mut self.edges, self.width4, at, w, h, coded);
        for edges in &mut self.edges[at..at + w] {
            *edges |= EDGE_TU << 2;
        }
        for row in 0..h {
            self.edges[at + row * self.width4] |= EDGE_TU;
        }
    }

    /// Records the edge of a prediction block inside a coding unit: `w` or
    /// `h` is zero, and the edge starts at `(x, y)`.
    pub fn set_pu_edge(&mut self, x: usize, y: usize, w: usize, h: usize) {
        let mark = if w == 0 { EDGE_PU } else { EDGE_PU << 2 };
        let (at, w, h) = self.cells(x, y, w.max(4), h.max(4));
        for row in 0..h {
            for edges in &mut self.edges[at + row * self.width4..][..w] {
                *edges |= mark;
            }
        }
    }

    #[inline]
    pub fn is_intra(&self, x: usize, y: usize) -> bool {
        self.modes[self.index(x, y)] & MODE_INTRA != 0
    }

    #[inline]
    pub fn is_skipped(&self, x: usize, y: usize) -> bool {
        self.modes[self.index(x, y)] & MODE_SKIP != 0
    }

    /// Size of the coding block that covers a position, as a logarithm.
    #[inline]
    pub fn log2_cb_at(&self, x: usize, y: usize) -> u32 {
        (self.modes[self.index(x, y)] >> MODE_SIZE & 7) as u32
    }

    /// The luma mode of a neighbour as a candidate for that of a block: DC
    /// unless it has one of its own (8.4.2).
    #[inline]
    pub fn intra_luma_at(&self, x: usize, y: usize) -> u8 {
        let i = self.index(x, y);
        if self.modes[i] & (MODE_INTRA | MODE_PCM) == MODE_INTRA {
            self.intra_luma[i]
        } else {
            crate::intra::DC
        }
    }

    #[inline]
    pub fn qp_at(&self, x: usize, y: usize) -> i32 {
        self.qp[self.index(x, y)] as i32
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
            ref_poc: Vec::new(),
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
    /// Order counts of the pictures that slices refer to, by the number that
    /// the cells have for them.
    pub ref_poc: Vec<i32>,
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
