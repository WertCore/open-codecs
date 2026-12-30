//! Picture storage and the per-block metadata a decoder needs.

/// Splits plane data into mutable row slices. The ranges must be contiguous
/// and start at row zero: filters partition a picture into disjoint row
/// bands and hand each worker only the rows it may write.
pub fn split_rows<'a>(
    data: &'a mut [u16],
    width: usize,
    ranges: &[(usize, usize)],
) -> Vec<&'a mut [u16]> {
    let mut rest = data;
    let mut out = Vec::with_capacity(ranges.len());
    for &(y0, y1) in ranges {
        let n = y1.saturating_sub(y0) * width;
        let (head, tail) = rest.split_at_mut(n);
        out.push(head);
        rest = tail;
    }
    out
}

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

    /// Copies the rectangle `[x0, x1) x [y0, y1)` from a plane with the same
    /// dimensions.  Used to stitch the tiles decoded by worker threads back
    /// into the picture.
    pub fn copy_rect_from(&mut self, src: &Plane, x0: usize, y0: usize, x1: usize, y1: usize) {
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        for y in y0..y1 {
            let base = y * self.width;
            self.data[base + x0..base + x1].copy_from_slice(&src.data[base + x0..base + x1]);
        }
    }

    /// Clears the rectangle `[x0, x1) x [y0, y1)` to zero.
    pub fn clear_rect(&mut self, x0: usize, y0: usize, x1: usize, y1: usize) {
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        for y in y0..y1 {
            let base = y * self.width;
            self.data[base + x0..base + x1].fill(0);
        }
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

/// Per 4x4 luma cell metadata.
///
/// The decoder writes one entry per 4x4 cell of every coding block, which is
/// the granularity used by merge candidate derivation, deblocking and
/// filtering.
#[derive(Clone)]
pub struct PicInfo {
    pub width4: usize,
    pub height4: usize,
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
    pub cbf_chroma: Vec<u8>,
    pub qp: Vec<i16>,
    /// Motion parameters per reference list, shared by every 4x4 cell of a
    /// prediction block (H.265 8.5.3.1).
    pub mv: Vec<[[i16; 2]; 2]>,
    pub ref_idx: Vec<[i8; 2]>,
    /// Bit mask of the reference lists a cell actually predicts from.
    pub pred_flag: Vec<u8>,
    /// Part mode of the coding unit the cell belongs to.
    pub part_mode: Vec<u8>,
    pub deblock_off: Vec<u8>,
    /// Identifier of the transform block each cell belongs to, used to tell
    /// transform block boundaries from prediction block boundaries.
    pub tu_id: Vec<u32>,
    /// Cells whose residuals were coded with cu_transquant_bypass_flag.
    pub bypass: Vec<u8>,
    /// Cells belonging to a PCM coding unit (H.265 8.4.4.4).
    pub pcm: Vec<u8>,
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
        let width4 = (width + 3) / 4;
        let height4 = (height + 3) / 4;
        let n = width4 * height4;
        PicInfo {
            width4,
            height4,
            log2_cb: vec![0; n],
            pred_mode: vec![PRED_INTRA; n],
            skip: vec![0; n],
            intra_luma: vec![1; n],
            intra_chroma: vec![0; n],
            intra_chroma_dm: vec![0; n],
            cbf_luma: vec![0; n],
            cbf_chroma: vec![0; n],
            qp: vec![26; n],
            mv: vec![[[0, 0]; 2]; n],
            ref_idx: vec![[-1; 2]; n],
            pred_flag: vec![0; n],
            part_mode: vec![0; n],
            deblock_off: vec![0; n],
            tu_id: vec![0; n],
            bypass: vec![0; n],
            pcm: vec![0; n],
            slice_id: vec![u32::MAX; n],
            tile_id: vec![u32::MAX; n],
        }
    }

    #[inline]
    pub fn index(&self, x: usize, y: usize) -> usize {
        (y / 4) * self.width4 + (x / 4)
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
        fill_field!(cbf_chroma, 0);
        fill_field!(qp, 26);
        fill_field!(mv, [[0, 0]; 2]);
        fill_field!(ref_idx, [-1; 2]);
        fill_field!(pred_flag, 0);
        fill_field!(part_mode, 0);
        fill_field!(deblock_off, 0);
        fill_field!(tu_id, 0);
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
        copy_field!(cbf_chroma);
        copy_field!(qp);
        copy_field!(mv);
        copy_field!(ref_idx);
        copy_field!(pred_flag);
        copy_field!(part_mode);
        copy_field!(deblock_off);
        copy_field!(tu_id);
        copy_field!(bypass);
        copy_field!(pcm);
        copy_field!(slice_id);
        copy_field!(tile_id);
    }

    /// Fills a rectangle of cells with a constant value of one field.
    pub fn fill_rect<F: Fn(&mut PicInfo, usize)>(&mut self, x: usize, y: usize, w: usize, h: usize, f: F) {
        let x1 = ((x + w + 3) / 4).min(self.width4);
        let y1 = ((y + h + 3) / 4).min(self.height4);
        for yy in y / 4..y1 {
            for xx in x / 4..x1 {
                let i = yy * self.width4 + xx;
                f(self, i);
            }
        }
    }

    pub fn set_pred(&mut self, x: usize, y: usize, w: usize, h: usize, pred: u8, log2_cb: u8) {
        let width4 = self.width4;
        let height4 = self.height4;
        let x1 = ((x + w + 3) / 4).min(width4);
        let y1 = ((y + h + 3) / 4).min(height4);
        for yy in y / 4..y1 {
            for xx in x / 4..x1 {
                let i = yy * width4 + xx;
                self.pred_mode[i] = pred;
                self.log2_cb[i] = log2_cb;
            }
        }
    }

    pub fn set_skip(&mut self, x: usize, y: usize, w: usize, h: usize, skip: bool) {
        let v = skip as u8;
        self.fill_rect(x, y, w, h, |s, i| s.skip[i] = v);
    }

    pub fn set_pcm(&mut self, x: usize, y: usize, w: usize, h: usize) {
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
        self.fill_rect(x, y, w, h, |s, i| s.qp[i] = qp);
    }

    /// Records the motion parameters of one prediction block.
    pub fn set_motion(&mut self, x: usize, y: usize, w: usize, h: usize, m: crate::motion::Motion) {
        let flag = m.used[0] as u8 | ((m.used[1] as u8) << 1);
        self.fill_rect(x, y, w, h, |s, i| {
            s.mv[i] = m.mv;
            s.ref_idx[i] = m.ref_idx;
            s.pred_flag[i] = flag;
        });
    }

    /// Motion parameters stored for the 4x4 cell containing (x, y).
    pub fn motion_at(&self, x: usize, y: usize) -> crate::motion::Motion {
        let i = (y / 4) * self.width4 + x / 4;
        crate::motion::Motion {
            mv: self.mv[i],
            ref_idx: self.ref_idx[i],
            used: [self.pred_flag[i] & 1 != 0, self.pred_flag[i] & 2 != 0],
        }
    }

    pub fn set_part_mode(&mut self, x: usize, y: usize, w: usize, h: usize, part: u8) {
        self.fill_rect(x, y, w, h, |s, i| s.part_mode[i] = part);
    }

    #[inline]
    pub fn part_at(&self, x: usize, y: usize) -> u8 {
        self.part_mode[(y / 4) * self.width4 + x / 4]
    }

    pub fn set_cbf(&mut self, x: usize, y: usize, w: usize, h: usize, luma: bool, chroma: bool) {
        let l = luma as u8;
        let c = chroma as u8;
        self.fill_rect(x, y, w, h, |s, i| {
            s.cbf_luma[i] = l;
            s.cbf_chroma[i] = c;
        });
    }

    pub fn set_tu(&mut self, x: usize, y: usize, w: usize, h: usize, id: u32) {
        self.fill_rect(x, y, w, h, |s, i| s.tu_id[i] = id);
    }

    pub fn set_bypass(&mut self, x: usize, y: usize, w: usize, h: usize) {
        self.fill_rect(x, y, w, h, |s, i| s.bypass[i] = 1);
    }

    #[inline]
    pub fn pred_at(&self, x: usize, y: usize) -> u8 {
        self.pred_mode[(y / 4) * self.width4 + x / 4]
    }

    #[inline]
    pub fn intra_luma_at(&self, x: usize, y: usize) -> u8 {
        self.intra_luma[(y / 4) * self.width4 + x / 4]
    }

    #[inline]
    pub fn qp_at(&self, x: usize, y: usize) -> i16 {
        self.qp[(y / 4) * self.width4 + x / 4]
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
    /// Chroma format from the SPS: 0 monochrome, 1 4:2:0, 2 4:2:2, 3 4:4:4.
    pub chroma_format_idc: u32,
    /// Chroma subsampling factors, which follow from the chroma format.
    pub sub_w: usize,
    pub sub_h: usize,
    pub y: Plane,
    pub u: Plane,
    pub v: Plane,
    pub info: PicInfo,
    /// Per-plane PicInfo snapshots for separate-colour-plane pictures:
    /// each monochrome slice decodes with its own info (TU partitioning,
    /// modes, QP) which the loop filters then apply plane by plane.
    /// Empty for ordinary pictures.
    pub infos: [Option<PicInfo>; 3],
    pub poc: i32,
    /// Top left luma sample of the conformance window. The decoder moves the
    /// window to the origin before it returns a picture.
    pub(crate) window_origin: (usize, usize),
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
            chroma_format_idc,
            sub_w,
            sub_h,
            y: Plane::new(width, height),
            u: Plane::new(cw, ch),
            v: Plane::new(cw, ch),
            info: PicInfo::new(width, height),
            infos: [None, None, None],
            poc: 0,
            window_origin: (0, 0),
            slices: Vec::new(),
            constrained_intra: false,
            intra_smoothing_disabled: false,
        }
    }

    /// Moves the conformance window to the origin of the planes, so that a
    /// caller needs only its size.
    pub(crate) fn align_window(&mut self) {
        let (x, y) = std::mem::take(&mut self.window_origin);
        if x == 0 && y == 0 {
            return;
        }
        for c in 0..3 {
            let (x, y) = (x >> self.shift_x(c), y >> self.shift_y(c));
            let plane = self.plane_mut(c);
            let (w, h) = (plane.width, plane.height);
            for row in 0..h.saturating_sub(y) {
                plane.data.copy_within((row + y) * w + x..(row + y + 1) * w, row * w);
            }
        }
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
}
