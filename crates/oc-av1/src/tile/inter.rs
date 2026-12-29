//! Inter prediction of whole blocks (section 7.11.3): which samples come from
//! where. The arithmetic is in [`crate::mc`].

use std::sync::OnceLock;

use super::*;
use crate::mc::{self, Fetch, Source, Target};

/// `Wedge_Bits` is not zero for blocks up to 32x32, so masks fit this.
type Wedge = Box<[u8]>;

/// The wedge mask of a block size, by rows (section 7.11.3.11).
fn wedge_mask(size: usize, index: usize, sign: bool) -> &'static [u8] {
    static MASKS: [[[OnceLock<Wedge>; 2]; 16]; 22] =
        [const { [const { [const { OnceLock::new() }; 2] }; 16] }; 22];
    MASKS[size][index][sign as usize].get_or_init(|| {
        let (w, h) = (block_w(size), block_h(size));
        let shape = match h.cmp(&w) {
            std::cmp::Ordering::Greater => 0,
            std::cmp::Ordering::Less => 1,
            std::cmp::Ordering::Equal => 2,
        };
        let [direction, x, y] = WEDGE_CODEBOOK[shape][index].map(|v| v as usize);
        let (x, y) = (32 - ((x * w) >> 3), 32 - ((y * h) >> 3));
        let master = &WEDGE_MASTER[direction as usize];
        let top: i32 = master[y][x..x + w].iter().sum();
        let left: i32 = master[y + 1..y + h].iter().map(|row| row[x]).sum();
        let count = (w + h - 1) as i32;
        let flip = (top + left + count / 2) / count < 32;
        let rows = master[y..y + h].iter().flat_map(|row| &row[x..x + w]);
        rows.map(|&v| if sign == flip { v } else { 64 - v } as u8).collect()
    })
}

/// Where the prediction of one part of a block goes: position in the plane
/// and the part of its size that lies inside of the plane.
#[derive(Clone, Copy)]
struct Area {
    plane: usize,
    x: usize,
    y: usize,
    /// Uncut size, which chooses the filters.
    full_w: usize,
    full_h: usize,
    w: usize,
    h: usize,
}

/// One reference of a block.
#[derive(Clone, Copy)]
struct Motion {
    reference: u8,
    mv: [i32; 2],
    filters: [u8; 2],
    /// The model to warp by instead of moving by `mv`.
    warp: Option<[i32; 6]>,
}

#[derive(Clone, Copy)]
enum Output {
    /// The plane itself.
    Plane,
    /// `TileDecoder::other`, to blend it over the plane.
    Other,
    /// Half of a compound prediction.
    List(usize),
}

impl TileDecoder<'_> {
    pub(super) fn subsampling(&self, plane: usize) -> (usize, usize) {
        if plane == 0 {
            (0, 0)
        } else {
            (self.subsampling_x() as usize, self.subsampling_y() as usize)
        }
    }

    fn area(&self, plane: usize, x: usize, y: usize, w: usize, h: usize) -> Area {
        let (width, height) = (self.plane_stride(plane), self.plane_height(plane));
        // Blocks of 128 samples can reach past the 64x64 blocks of the frame.
        Area { plane, x, y, full_w: w, full_h: h, w: w.min(width - x), h: h.min(height - y) }
    }

    fn target<'p>(planes: &'p mut Planes, stride: usize, area: &Area) -> Target<'p, u16> {
        Target { samples: &mut planes[area.plane][area.y * stride + area.x..], stride }
    }

    /// Predicts `area` from one reference (sections 7.11.3.3 to 7.11.3.5).
    fn predict_motion(&mut self, area: Area, motion: Motion, output: Output) -> Result<()> {
        let slot = self.hdr.ref_frame_idx[(motion.reference - LAST_FRAME) as usize] as usize;
        let reference = self.refs[slot].clone().ok_or(Error::Invalid("missing reference frame"))?;
        let compound = matches!(output, Output::List(_));
        let (subx, suby) = self.subsampling(area.plane);
        let stride = self.plane_stride(area.plane);
        let bit_depth = self.bit_depth() as u32;
        if let Some(model) = motion.warp {
            let round1 = if compound { 7 } else if bit_depth == 12 { 9 } else { 11 };
            let mut wide = std::mem::take(&mut self.wide);
            wide.resize(area.w * area.h, 0);
            self.predict_warp_plane_buf(
                area.plane, &reference, area.x, area.y, area.w, area.h, model, round1, &mut wide,
            );
            self.store_wide(area, &wide, output);
            self.wide = wide;
            return Ok(());
        }
        if self.is_scaled_ref(motion.reference) {
            let mut wide = std::mem::take(&mut self.wide);
            wide.resize(area.w * area.h, 0);
            self.predict_scaled(area, &reference, motion, compound, &mut wide);
            self.store_wide(area, &wide, output);
            self.wide = wide;
            return Ok(());
        }
        let (samples, from_stride, last_x, last_y) =
            reference.view().plane(area.plane, subx, suby);
        let source = Source {
            samples,
            stride: from_stride,
            width: last_x as usize + 1,
            height: last_y as usize + 1,
        };
        let fetch = Fetch {
            x: ((area.x as i32) << SUBPEL_BITS) + ((2 * motion.mv[1]) >> subx),
            y: ((area.y as i32) << SUBPEL_BITS) + ((2 * motion.mv[0]) >> suby),
            w: area.w,
            h: area.h,
            filter_x: remap_interp_filter(motion.filters[1] as usize, area.full_w),
            filter_y: remap_interp_filter(motion.filters[0] as usize, area.full_h),
            bit_depth,
        };
        match output {
            Output::Plane => {
                let target = Self::target(&mut self.planes, stride, &area);
                mc::put(source, fetch, &mut self.mc, target);
            }
            Output::Other => {
                let target = Target { samples: &mut self.other[..], stride: mc::STRIDE };
                mc::put(source, fetch, &mut self.mc, target);
            }
            Output::List(list) => mc::prepare(source, fetch, &mut self.mc, list),
        }
        Ok(())
    }

    /// Stores a prediction that was made in 32 bits.
    fn store_wide(&mut self, area: Area, wide: &[i32], output: Output) {
        let max = (1i32 << self.bit_depth()) - 1;
        let stride = self.plane_stride(area.plane);
        let rows = wide.chunks_exact(area.w);
        let (to, stride) = match output {
            Output::List(list) => {
                for (to, from) in self.mc.lists[list].chunks_exact_mut(mc::STRIDE).zip(rows) {
                    for (to, &v) in to.iter_mut().zip(from) {
                        *to = (v - mc::BIAS) as i16;
                    }
                }
                return;
            }
            Output::Plane => (&mut self.planes[area.plane][area.y * stride + area.x..], stride),
            Output::Other => (&mut self.other[..], mc::STRIDE),
        };
        for (to, from) in to.chunks_mut(stride).zip(rows) {
            for (to, &v) in to.iter_mut().zip(from) {
                *to = v.clamp(0, max) as u16;
            }
        }
    }

    /// Block inter prediction from a reference of another size, where every
    /// row and column has a filter of its own.
    fn predict_scaled(
        &mut self,
        area: Area,
        reference: &RefFrameData,
        motion: Motion,
        compound: bool,
        out: &mut [i32],
    ) {
        let Area { plane, w, h, .. } = area;
        let (subx, suby) = self.subsampling(plane);
        // Motion vector scaling process (section 7.11.3.3).
        let half_sample = 1i64 << (SUBPEL_BITS - 1);
        let position = |at: usize, mv: i32, sub: usize, from: u32, to: u32| {
            let to = to.max(1) as i64;
            let scale = (((from as i64) << REF_SCALE_SHIFT) + to / 2) / to;
            let at = ((at as i64) << SUBPEL_BITS) + ((2 * mv as i64) >> sub) + half_sample;
            let base = at * scale - (half_sample << REF_SCALE_SHIFT);
            let offset = (1 << (SCALE_SUBPEL_BITS - SUBPEL_BITS)) / 2;
            let start =
                round2_signed_i64(base, REF_SCALE_SHIFT + SUBPEL_BITS - SCALE_SUBPEL_BITS) + offset;
            (start, round2_signed_i64(scale, REF_SCALE_SHIFT - SCALE_SUBPEL_BITS))
        };
        let (start_x, step_x) =
            position(area.x, motion.mv[1], subx, reference.upscaled_width, self.hdr.frame_width);
        let (start_y, step_y) =
            position(area.y, motion.mv[0], suby, reference.frame_height, self.hdr.frame_height);

        let (samples, stride, last_x, last_y) = reference.view().plane(plane, subx, suby);
        let twelve = self.bit_depth() == 12;
        let round0 = if twelve { 5 } else { 3 };
        let round1 = if compound { 7 } else if twelve { 9 } else { 11 };
        let filter_x = remap_interp_filter(motion.filters[1] as usize, area.full_w);
        let filter_y = remap_interp_filter(motion.filters[0] as usize, area.full_h);
        let one = 1i64 << SCALE_SUBPEL_BITS;
        let rows = (((h as i64 - 1) * step_y + one - 1) >> SCALE_SUBPEL_BITS) as usize + 8;
        let mut lines = vec![0i32; rows * w];
        let mut columns = [0usize; 8];
        for x in 0..w {
            let at = start_x + step_x * x as i64;
            let taps = &SUBPEL_FILTERS[filter_x][(at >> 6 & 15) as usize];
            for (k, column) in (-3..).zip(&mut columns) {
                *column = ((at >> SCALE_SUBPEL_BITS) + k).clamp(0, last_x) as usize;
            }
            for y in 0..rows {
                let row = ((start_y >> SCALE_SUBPEL_BITS) + y as i64 - 3).clamp(0, last_y) as usize;
                let row = &samples[row * stride..];
                let sum = taps.iter().zip(&columns).map(|(tap, &c)| tap * row[c] as i32).sum();
                lines[y * w + x] = round2(sum, round0);
            }
        }
        for (y, line) in out.chunks_exact_mut(w).enumerate() {
            let at = (start_y & (one - 1)) + step_y * y as i64;
            let taps = &SUBPEL_FILTERS[filter_y][(at >> 6 & 15) as usize];
            let row = (at >> SCALE_SUBPEL_BITS) as usize;
            for (x, v) in line.iter_mut().enumerate() {
                let sum = taps.iter().enumerate().map(|(k, tap)| tap * lines[(row + k) * w + x]).sum();
                *v = round2(sum, round1);
            }
        }
    }

    /// Intra block copy (section 7.11.3.2): prediction from the current
    /// frame before its filters.
    fn predict_block_copy(&mut self) {
        let mv = self.mv_cur[0];
        for plane in 0..if self.has_chroma { 3 } else { 1 } {
            let (subx, suby) = self.subsampling(plane);
            let (x, y) = ((self.mi_col >> subx) * MI_SIZE, (self.mi_row >> suby) * MI_SIZE);
            // The candidate counts as intra, so chroma of a block narrower
            // than 8 samples is predicted whole with this block's vector.
            let size = plane_residual_size(self.mi_size, plane, subx, suby);
            let area = self.area(plane, x, y, block_w(size), block_h(size));
            // The source is the coded area, not cropped to the frame. It is
            // copied, with the rows and columns that a filter may add, since
            // it lies in the plane that is written.
            let (width, height) = ((self.mi_cols * 4) >> subx, (self.mi_rows * 4) >> suby);
            let stride = self.plane_stride(plane);
            let (dx, dy) = ((2 * mv[1]) >> subx, (2 * mv[0]) >> suby);
            // Vectors are whole samples in luma, so half ones in chroma.
            let from_x = (x as i32 + (dx >> 4)).clamp(0, width as i32 - 1) as usize;
            let from_y = (y as i32 + (dy >> 4)).clamp(0, height as i32 - 1) as usize;
            let (copy_w, copy_h) = ((area.w + 1).min(width - from_x), (area.h + 1).min(height - from_y));
            let mut copy = std::mem::take(&mut self.copy);
            copy.clear();
            for row in self.planes[plane][from_y * stride..].chunks(stride).take(copy_h) {
                copy.extend_from_slice(&row[from_x..from_x + copy_w]);
            }
            let source = Source { samples: &copy, stride: copy_w, width: copy_w, height: copy_h };
            let fetch = Fetch {
                x: dx & 15,
                y: dy & 15,
                w: area.w,
                h: area.h,
                filter_x: BILINEAR,
                filter_y: BILINEAR,
                bit_depth: self.bit_depth() as u32,
            };
            let target = Self::target(&mut self.planes, stride, &area);
            mc::put(source, fetch, &mut self.mc, target);
            self.copy = copy;
        }
    }

    /// `compute_prediction()` for inter blocks.
    pub(super) fn compute_prediction(&mut self) -> Result<()> {
        if !self.is_inter {
            return Ok(());
        }
        if self.use_intrabc {
            self.predict_block_copy();
            return Ok(());
        }
        let local_warp = (self.motion_mode == 2)
            .then(|| self.local_warp_params())
            .and_then(|(model, valid)| valid.then_some(model));
        for plane in 0..if self.has_chroma { 3 } else { 1 } {
            let (subx, suby) = self.subsampling(plane);
            let size = plane_residual_size(self.mi_size, plane, subx, suby);
            let (x, y) = ((self.mi_col >> subx) * MI_SIZE, (self.mi_row >> suby) * MI_SIZE);
            let (w, h) = (block_w(size), block_h(size));
            // Chroma of blocks narrower than eight samples is predicted in
            // parts, each with the motion of the luma block it belongs to,
            // unless one of those is intra.
            let part_w = block_w(self.mi_size) >> subx;
            let part_h = block_h(self.mi_size) >> suby;
            if (part_w < w || part_h < h) && !self.shares_chroma_with_intra(w / part_w, h / part_h) {
                let (rows, cols) = (h / part_h, w / part_w);
                for (row, col) in (0..rows * cols).map(|i| (i / cols, i % cols)) {
                    let cell = (self.mi_row + 1 + row - rows) * self.mi_cols + self.mi_col + 1 + col - cols;
                    let motion = Motion {
                        reference: self.ref_frames_mv[cell][0],
                        mv: self.mv[cell][0],
                        filters: self.interp_filters_mv[cell],
                        warp: None,
                    };
                    let area = self.area(plane, x + col * part_w, y + row * part_h, part_w, part_h);
                    self.predict_motion(area, motion, Output::Plane)?;
                }
                continue;
            }
            let area = self.area(plane, x, y, w, h);
            // Rounding variables and useWarp of section 7.11.3.1.
            let global = matches!(self.y_mode, GLOBALMV | GLOBAL_GLOBALMV);
            let motion = |list: usize| {
                let reference = self.ref_frame[list];
                let model = self.hdr.gm_params[reference as usize];
                let warp = if w < 8 || h < 8 || self.hdr.force_integer_mv {
                    None
                } else if local_warp.is_some() {
                    local_warp
                } else {
                    let warped = global
                        && self.hdr.gm_type[reference as usize] > GM_TRANSLATION
                        && !self.is_scaled_ref(reference)
                        && Self::setup_shear(model).0;
                    warped.then_some(model)
                };
                Motion { reference, mv: self.mv_cur[list], filters: self.interp_cur, warp }
            };
            if self.is_compound {
                let (first, second) = (motion(0), motion(1));
                self.predict_motion(area, first, Output::List(0))?;
                self.predict_motion(area, second, Output::List(1))?;
                self.combine_lists(area);
            } else if self.interintra {
                let motion = motion(0);
                self.intra_predict_interintra(plane, size, x, y)?;
                self.predict_motion(area, motion, Output::Other)?;
                self.blend_interintra(area);
            } else {
                let motion = motion(0);
                self.predict_motion(area, motion, Output::Plane)?;
            }
            if self.motion_mode == 1 {
                self.overlap_neighbours(plane, w, h)?;
            }
        }
        Ok(())
    }

    /// Whether one of the blocks that share the chroma of this one, `cols` by
    /// `rows` with it as the last, is intra.
    fn shares_chroma_with_intra(&self, cols: usize, rows: usize) -> bool {
        (0..rows * cols).any(|i| {
            let row = self.mi_row - i / cols;
            self.ref_frames_mv[row * self.mi_cols + self.mi_col - i % cols][0] == INTRA_FRAME
        })
    }

    /// Combines the two predictions of a compound block.
    fn combine_lists(&mut self, area: Area) {
        let bit_depth = self.bit_depth() as u32;
        let stride = self.plane_stride(area.plane);
        let weights = (self.compound_type == COMPOUND_DISTANCE).then(|| self.distance_weights());
        if self.compound_type == COMPOUND_DIFFWTD && area.plane == 0 {
            let inverse = self.mask_type != 0;
            mc::difference_mask(&self.mc.lists, inverse, bit_depth, area.w, area.h, &mut self.mc.mask);
        }
        let masked = matches!(self.compound_type, COMPOUND_WEDGE | COMPOUND_DIFFWTD);
        if masked {
            self.prepare_mask(area);
        }
        let target = Self::target(&mut self.planes, stride, &area);
        if masked {
            mc::combine_masked(&self.mc.lists, &self.mc.mask, bit_depth, area.w, area.h, target);
        } else {
            mc::combine(&self.mc.lists, weights, bit_depth, area.w, area.h, target);
        }
    }

    /// Makes `mc.mask` the mask of this plane. It is called for each plane in
    /// turn, and chroma derives its mask from that of luma once.
    fn prepare_mask(&mut self, area: Area) {
        let (subx, suby) = self.subsampling(area.plane);
        if area.plane == 0 && self.compound_type == COMPOUND_WEDGE {
            let mask = wedge_mask(self.mi_size, self.wedge_index as usize, self.wedge_sign);
            let rows = mask.chunks_exact(block_w(self.mi_size));
            for (to, from) in self.mc.mask.chunks_exact_mut(mc::STRIDE).zip(rows) {
                to[..from.len()].copy_from_slice(from);
            }
        } else if area.plane == 1 && subx == 1 {
            mc::subsample_mask(&mut self.mc.mask, suby, area.w, area.h);
        }
    }

    /// Blends the inter prediction in `other` over the intra prediction in
    /// the plane (sections 7.11.3.13 and 7.11.3.14).
    fn blend_interintra(&mut self, area: Area) {
        let stride = self.plane_stride(area.plane);
        if self.compound_type == COMPOUND_WEDGE {
            if area.plane == 0 {
                self.prepare_mask(area);
                // The mask weighs the intra prediction, `blend` the other.
                for row in self.mc.mask.chunks_exact_mut(mc::STRIDE).take(area.h) {
                    row[..area.w].iter_mut().for_each(|m| *m = 64 - *m);
                }
            } else {
                self.prepare_inverse_chroma(area);
            }
        } else {
            let scale = 128 / area.full_w.max(area.full_h);
            let mode = self.interintra_mode;
            for (y, row) in self.mc.mask.chunks_exact_mut(mc::STRIDE).take(area.h).enumerate() {
                for (x, m) in row[..area.w].iter_mut().enumerate() {
                    let intra = match mode {
                        II_V_PRED => II_WEIGHTS_1D[y * scale],
                        II_H_PRED => II_WEIGHTS_1D[x * scale],
                        II_SMOOTH_PRED => II_WEIGHTS_1D[x.min(y) * scale],
                        _ => 32,
                    };
                    *m = 64 - intra as u8;
                }
            }
        }
        let target = Self::target(&mut self.planes, stride, &area);
        mc::blend(&self.other[..], &self.mc.mask, area.w, area.h, target);
    }

    /// The inverse wedge mask for chroma. The mean is rounded before it is
    /// inverted, so it cannot be taken from the inverse mask of luma.
    fn prepare_inverse_chroma(&mut self, area: Area) {
        if area.plane == 2 {
            return;
        }
        self.prepare_mask(Area { plane: 0, ..area });
        self.prepare_mask(area);
        for row in self.mc.mask.chunks_exact_mut(mc::STRIDE).take(area.h) {
            row[..area.w].iter_mut().for_each(|m| *m = 64 - *m);
        }
    }

    /// Distance weights process (section 7.11.3.15).
    fn distance_weights(&self) -> [i16; 2] {
        const WEIGHT: [[i32; 2]; 3] = [[2, 3], [2, 5], [2, 7]];
        const LOOKUP: [[i16; 2]; 4] = [[9, 7], [11, 5], [12, 4], [13, 3]];
        let bits = self.seq.order_hint_bits as u32;
        let distance = self.ref_frame.map(|r| {
            let slot = self.hdr.ref_frame_idx[(r - LAST_FRAME) as usize] as usize;
            let hint = self.refs[slot].as_ref().map_or(0, |frame| frame.order_hint);
            let distance = crate::frame::get_relative_dist(hint, self.hdr.order_hint, bits);
            distance.abs().min(MAX_FRAME_DISTANCE)
        });
        let [d1, d0] = distance;
        let order = (d0 <= d1) as usize;
        let row = if d0 == 0 || d1 == 0 {
            3
        } else {
            let done = |weight: &[i32; 2]| {
                let (a, b) = (d0 * weight[order], d1 * weight[1 - order]);
                if order == 1 { a > b } else { a < b }
            };
            WEIGHT.iter().position(done).unwrap_or(3)
        };
        [LOOKUP[row][order], LOOKUP[row][1 - order]]
    }

    /// Overlapped motion compensation (section 7.11.3.10) for one plane of
    /// `w` by `h` samples.
    fn overlap_neighbours(&mut self, plane: usize, w: usize, h: usize) -> Result<()> {
        let (subx, suby) = self.subsampling(plane);
        let size = plane_residual_size(self.mi_size, plane, subx, suby);
        if self.avail_u && size >= BLOCK_8X8 {
            let end = self.mi_cols.min(self.mi_col + bw4(self.mi_size));
            let (mut col, mut count) = (self.mi_col, 0);
            while count < mi_w_log2(self.mi_size).min(4) && col < end {
                let cell = (self.mi_row - 1) * self.mi_cols + (col | 1);
                let step = bw4(self.mi_sizes[cell] as usize).clamp(2, 16);
                if self.ref_frames_mv[cell][0] > INTRA_FRAME {
                    count += 1;
                    let (x, y) = ((col * MI_SIZE) >> subx, (self.mi_row * MI_SIZE) >> suby);
                    let area = self.area(plane, x, y, w.min((step * MI_SIZE) >> subx), (h >> 1).min(32 >> suby));
                    let weights = Self::obmc_mask(area.full_h);
                    for (row, &m) in self.mc.mask.chunks_exact_mut(mc::STRIDE).zip(weights) {
                        row[..area.w].fill(64 - m as u8);
                    }
                    self.blend_neighbour(area, cell)?;
                }
                col += step;
            }
        }
        if self.avail_l {
            let end = self.mi_rows.min(self.mi_row + bh4(self.mi_size));
            let (mut row, mut count) = (self.mi_row, 0);
            while count < mi_h_log2(self.mi_size).min(4) && row < end {
                let cell = (row | 1) * self.mi_cols + self.mi_col - 1;
                let step = bh4(self.mi_sizes[cell] as usize).clamp(2, 16);
                if self.ref_frames_mv[cell][0] > INTRA_FRAME {
                    count += 1;
                    let (x, y) = ((self.mi_col * MI_SIZE) >> subx, (row * MI_SIZE) >> suby);
                    let area = self.area(plane, x, y, (w >> 1).min(32 >> subx), h.min((step * MI_SIZE) >> suby));
                    let weights = Self::obmc_mask(area.full_w);
                    for row in self.mc.mask.chunks_exact_mut(mc::STRIDE).take(area.h) {
                        for (to, &m) in row.iter_mut().zip(weights) {
                            *to = 64 - m as u8;
                        }
                    }
                    self.blend_neighbour(area, cell)?;
                }
                row += step;
            }
        }
        Ok(())
    }

    /// Predicts `area` with the motion of another block and blends that over
    /// the plane by `mc.mask`.
    fn blend_neighbour(&mut self, area: Area, cell: usize) -> Result<()> {
        let motion = Motion {
            reference: self.ref_frames_mv[cell][0],
            mv: self.mv[cell][0],
            filters: self.interp_filters_mv[cell],
            warp: None,
        };
        self.predict_motion(area, motion, Output::Other)?;
        let stride = self.plane_stride(area.plane);
        let target = Self::target(&mut self.planes, stride, &area);
        mc::blend(&self.other[..], &self.mc.mask, area.w, area.h, target);
        Ok(())
    }
}

const BILINEAR: usize = 3;

/// `interpFilter` for a block of `size` samples in the filter's direction.
fn remap_interp_filter(filter: usize, size: usize) -> usize {
    match filter {
        0 | 2 if size <= 4 => 4,
        1 if size <= 4 => 5,
        _ => filter,
    }
}
