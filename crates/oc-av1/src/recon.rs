//! Reconstruction: samples from what [`crate::parse`] recorded (sections
//! 7.11 and 7.12).

use std::sync::{Arc, OnceLock};

use crate::constants::*;
use crate::error::Result;
use crate::frame_data::FrameData;
use crate::geom::*;
use crate::intra::{self, Edges, Mode, Place};
use crate::itx;
use crate::mc::{self, Fetch, Source};
use crate::picture::{Picture, INCOMPLETE};
use crate::simd::Pixel;
use crate::syntax::*;
use crate::tables::*;
use crate::warp::{round2_signed, shear};

/// The reference pictures by reference frame, LAST_FRAME first.
pub type References = [Option<Arc<Picture>>; REFS_PER_FRAME];

/// The part of the current picture that is being reconstructed.
pub struct Target<'a, P> {
    pub planes: [&'a mut [P]; 3],
    pub stride: [usize; 3],
    /// The row of the plane that `planes` start with.
    pub first: [usize; 3],
}

impl<P> Target<'_, P> {
    fn at(&self, plane: usize, x: usize, y: usize) -> usize {
        (y - self.first[plane]) * self.stride[plane] + x
    }
}

/// Buffers for reconstructing one superblock row after the other.
pub struct Recon<P> {
    mc: mc::Scratch<P>,
    itx: itx::Scratch,
    /// A second prediction, to blend with the one in the picture.
    other: Box<[P; mc::STRIDE * mc::STRIDE]>,
    /// Predictions in 32 bits, of warped blocks and from scaled references.
    wide: Vec<i32>,
    /// Source samples of intra block copy.
    copy: Vec<P>,
    /// The last row of the superblocks above, before the in-loop filters.
    top: [Vec<P>; 3],
    /// Where the luma decoded for chroma from luma ends.
    luma_end: [usize; 2],
}

impl<P: Pixel> Default for Recon<P> {
    fn default() -> Self {
        Recon {
            mc: Default::default(),
            itx: Default::default(),
            other: Box::new([P::default(); mc::STRIDE * mc::STRIDE]),
            wide: Vec::new(),
            copy: Vec::new(),
            top: Default::default(),
            luma_end: [0; 2],
        }
    }
}

/// The wedge mask of a block size, by rows (section 7.11.3.11).
fn wedge_mask(size: usize, index: usize, sign: bool) -> &'static [u8] {
    type Mask = OnceLock<Box<[u8]>>;
    #[allow(clippy::declare_interior_mutable_const)] // Only to fill the array.
    const EMPTY: [[Mask; 2]; 16] = {
        const EMPTY: Mask = OnceLock::new();
        const PAIR: [Mask; 2] = [EMPTY; 2];
        [PAIR; 16]
    };
    static MASKS: [[[Mask; 2]; 16]; 22] = [EMPTY; 22];
    MASKS[size][index][sign as usize].get_or_init(|| {
        let (w, h) = (block_w(size), block_h(size));
        let shape = match h.cmp(&w) {
            std::cmp::Ordering::Greater => 0,
            std::cmp::Ordering::Less => 1,
            std::cmp::Ordering::Equal => 2,
        };
        let [direction, x, y] = WEDGE_CODEBOOK[shape][index].map(|v| v as usize);
        let (x, y) = (32 - ((x * w) >> 3), 32 - ((y * h) >> 3));
        let master = &WEDGE_MASTER[direction];
        let top: i32 = master[y][x..x + w].iter().sum();
        let left: i32 = master[y + 1..y + h].iter().map(|row| row[x]).sum();
        let count = (w + h - 1) as i32;
        let flip = (top + left + count / 2) / count < 32;
        let rows = master[y..y + h].iter().flat_map(|row| &row[x..x + w]);
        rows.map(|&v| if sign == flip { v } else { 64 - v } as u8)
            .collect()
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
    mv: Mv,
    filters: [u8; 2],
    /// The model to warp by instead of moving by `mv`.
    warp: Option<[i32; 6]>,
}

#[derive(Clone, Copy)]
enum Output {
    /// The picture.
    Picture,
    /// `Recon::other`, to blend it over the picture.
    Other,
    /// Half of a compound prediction.
    List(usize),
}

const BILINEAR: usize = 3;

/// `interpFilter` for a block of `size` samples in the filter's direction.
fn remap_filter(filter: u8, size: usize) -> usize {
    match filter {
        0 | 2 if size <= 4 => 4,
        1 if size <= 4 => 5,
        _ => filter as usize,
    }
}

fn round2(v: i32, n: u32) -> i32 {
    (v + ((1 << n) >> 1)) >> n
}

/// The records of a superblock row that are left, front to back.
struct Cursor<'a> {
    transforms: &'a [Transform],
    coefs: &'a [u32],
    neighbours: &'a [Neighbour],
    warps: &'a [[i32; 6]],
    palettes: &'a [[u16; 8]],
    color_maps: &'a [u8],
}

fn split<'a, T>(from: &mut &'a [T], count: usize) -> &'a [T] {
    let (first, rest) = from.split_at(count);
    *from = rest;
    first
}

/// What all blocks of a superblock row share.
struct Scene<'a> {
    frame: &'a FrameData<'a>,
    references: &'a References,
    /// The first luma row of the superblock row.
    start: usize,
}

impl<P: Pixel> Recon<P> {
    /// Reconstructs one superblock row of a tile. `row` is its first row in
    /// units of four luma samples.
    pub fn tile_row(
        &mut self,
        frame: &FrameData,
        references: &References,
        row: usize,
        records: &Records,
        target: &mut Target<P>,
    ) -> Result<()> {
        let scene = Scene {
            frame,
            references,
            start: row * MI_SIZE,
        };
        let mut cursor = Cursor {
            transforms: &records.transforms,
            coefs: &records.coefs,
            neighbours: &records.neighbours,
            warps: &records.warps,
            palettes: &records.palettes,
            color_maps: &records.color_maps,
        };
        for block in &records.blocks {
            if !block.inter {
                self.intra_block(&scene, block, &mut cursor, target);
                continue;
            }
            if block.intrabc {
                self.predict_block_copy(&scene, block, target);
            } else {
                self.predict_inter(&scene, block, &mut cursor, target)?;
            }
            for transform in split(&mut cursor.transforms, block.transforms as usize) {
                self.residual(&scene, block, transform, &mut cursor.coefs, target);
            }
        }
        Ok(())
    }

    /// Keeps the last row of a superblock row for the intra prediction of the
    /// next one, before filters change it. `end` is the luma row after it.
    pub fn save_top(&mut self, frame: &FrameData, end: usize, target: &Target<P>) {
        for plane in 0..frame.params.planes {
            let (_, suby) = frame.params.sub(plane);
            let at = target.at(plane, 0, (end >> suby) - 1);
            self.top[plane].clear();
            self.top[plane].extend_from_slice(&target.planes[plane][at..at + target.stride[plane]]);
        }
    }

    // ---- intra ---------------------------------------------------------------

    fn intra_block(
        &mut self,
        scene: &Scene,
        block: &Block,
        cursor: &mut Cursor,
        target: &mut Target<P>,
    ) {
        let params = &scene.frame.params;
        let (mut palettes, mut maps): ([&[[u16; 8]]; 2], [&[u8]; 2]) = Default::default();
        for i in 0..2 {
            if block.palette[i] > 0 {
                let (subx, suby) = params.sub(i);
                let size = plane_residual_size(block.size as usize, i, subx, suby);
                palettes[i] = split(&mut cursor.palettes, 1 + i);
                maps[i] = split(&mut cursor.color_maps, block_w(size) * block_h(size));
            }
        }
        for transform in split(&mut cursor.transforms, block.transforms as usize) {
            let plane = transform.plane as usize;
            let (subx, suby) = params.sub(plane);
            let chroma = plane > 0;
            let size = transform.size as usize;
            let (x, y) = (transform.x as usize * 4, transform.y as usize * 4);
            let (w, h) = (tx_w(size), tx_h(size));
            let stride = target.stride[plane];
            let at = target.at(plane, x, y);
            if block.palette[chroma as usize] > 0 {
                // Palette prediction process (section 7.11.4).
                let colors = &palettes[chroma as usize][plane.saturating_sub(1)];
                let map = maps[chroma as usize];
                let map_stride =
                    block_w(plane_residual_size(block.size as usize, plane, subx, suby));
                let from = (y - (block.row as usize >> suby) * 4) * map_stride + x
                    - (block.col as usize >> subx) * 4;
                let rows = target.planes[plane][at..]
                    .chunks_mut(stride)
                    .zip(map[from..].chunks(map_stride));
                for (row, map) in rows.take(h) {
                    for (d, &index) in row[..w].iter_mut().zip(map) {
                        *d = P::put(colors[index as usize & 7] as i32);
                    }
                }
            } else {
                let coded = if chroma { block.uv_mode } else { block.y_mode } as usize;
                let from_luma = chroma && coded == UV_CFL_PRED;
                let mode = Mode {
                    mode: if from_luma { DC_PRED } else { coded },
                    angle: MODE_TO_ANGLE[if from_luma { DC_PRED } else { coded }]
                        + block.angle[chroma as usize] as i32 * ANGLE_STEP,
                    filter: (!chroma && block.filter_intra > 0)
                        .then(|| block.filter_intra as usize - 1),
                    edge_filter: params.seq.enable_intra_edge_filter,
                    smooth: block.smooth[chroma as usize],
                    bit_depth: params.bit_depth,
                };
                self.predict_intra(scene, target, plane, [x, y, w, h], transform.edge, mode);
                if from_luma {
                    let (lx, ly) = (x << subx, y << suby);
                    let from = target.at(0, lx, ly);
                    let seen = [
                        self.luma_end[0].saturating_sub(lx).max(1 << subx),
                        self.luma_end[1].saturating_sub(ly).max(1 << suby),
                    ];
                    let luma_stride = target.stride[0];
                    let (luma, planes) = target.planes.split_first_mut().expect("three planes");
                    intra::chroma_from_luma(
                        &luma[from..],
                        luma_stride,
                        seen,
                        [subx, suby],
                        [w, h],
                        block.cfl_alpha[plane - 1] as i32,
                        params.bit_depth,
                        &mut planes[plane - 1][at..],
                        stride,
                    );
                }
            }
            if !chroma {
                self.luma_end = [x + w, y + h];
            }
            if transform.coefs > 0 {
                self.residual(scene, block, transform, &mut cursor.coefs, target);
            }
        }
    }

    fn predict_intra(
        &mut self,
        scene: &Scene,
        target: &mut Target<P>,
        plane: usize,
        [x, y, w, h]: [usize; 4],
        flags: u8,
        mode: Mode,
    ) {
        let params = &scene.frame.params;
        let (subx, suby) = params.sub(plane);
        let place = Place {
            x,
            y,
            w,
            h,
            width: (params.hdr.mi_cols * MI_SIZE) >> subx,
            height: (params.hdr.mi_rows * MI_SIZE) >> suby,
        };
        let stride = target.stride[plane];
        let samples = &target.planes[plane];
        let at = (y - target.first[plane]) * stride;
        let top = if flags & EDGE_UP == 0 {
            &[][..]
        } else if y == scene.start >> suby {
            &self.top[plane][..]
        } else {
            &samples[at - stride..at]
        };
        let mut edges = Edges::new(top, &samples[at..], stride, place, flags, params.bit_depth);
        intra::predict(
            &mut edges,
            place,
            mode,
            &mut target.planes[plane][at + x..],
            stride,
        );
    }

    /// Adds the inverse transform of the next coefficients.
    fn residual(
        &mut self,
        scene: &Scene,
        block: &Block,
        transform: &Transform,
        coefs: &mut &[u32],
        target: &mut Target<P>,
    ) {
        let mut sum = 0u32;
        for &coef in split(coefs, transform.coefs as usize) {
            let v = coef as i32 >> 10;
            self.itx.coefs[coef as usize & 1023] = v;
            sum = sum.saturating_add(v.unsigned_abs());
        }
        let plane = transform.plane as usize;
        let at = target.at(plane, transform.x as usize * 4, transform.y as usize * 4);
        let shape = itx::Block {
            size: transform.size as usize,
            kind: transform.kind as usize,
            rows: transform.rows as usize,
            cols: transform.cols as usize,
            sum,
        };
        let stride = target.stride[plane];
        let depth = scene.frame.params.bit_depth;
        itx::add(
            &mut self.itx,
            shape,
            block.lossless,
            depth,
            &mut target.planes[plane][at..],
            stride,
        );
    }

    // ---- inter ---------------------------------------------------------------

    fn area(scene: &Scene, plane: usize, x: usize, y: usize, w: usize, h: usize) -> Area {
        // Blocks of 128 samples can reach past the 64x64 blocks of the frame.
        let (subx, suby) = scene.frame.params.sub(plane);
        let hdr = &scene.frame.params.hdr;
        let width = (hdr.mi_cols * MI_SIZE).next_multiple_of(64) >> subx;
        let height = (hdr.mi_rows * MI_SIZE).next_multiple_of(64) >> suby;
        Area {
            plane,
            x,
            y,
            full_w: w,
            full_h: h,
            w: w.min(width - x),
            h: h.min(height - y),
        }
    }

    /// The samples and the row stride that a prediction goes to.
    fn output<'t>(
        target: &'t mut Target<P>,
        other: &'t mut [P],
        area: &Area,
        output: Output,
    ) -> mc::Target<'t, P> {
        if let Output::Picture = output {
            let at = target.at(area.plane, area.x, area.y);
            let stride = target.stride[area.plane];
            mc::Target {
                samples: &mut target.planes[area.plane][at..],
                stride,
            }
        } else {
            mc::Target {
                samples: other,
                stride: mc::STRIDE,
            }
        }
    }

    /// Predicts `area` from one reference (sections 7.11.3.3 to 7.11.3.5).
    fn predict_motion(
        &mut self,
        scene: &Scene,
        area: Area,
        motion: Motion,
        output: Output,
        target: &mut Target<P>,
    ) -> Result<()> {
        let params = &scene.frame.params;
        let picture = scene.references[motion.reference as usize - 1]
            .as_ref()
            .ok_or(INCOMPLETE)?;
        let compound = matches!(output, Output::List(_));
        if motion.warp.is_some() || params.scaled[motion.reference as usize] {
            let mut wide = std::mem::take(&mut self.wide);
            wide.resize(area.w * area.h, 0);
            let done = match motion.warp {
                Some(model) => self.warp(scene, picture, area, model, compound, &mut wide),
                None => predict_scaled::<P>(scene, picture, area, motion, compound, &mut wide),
            };
            self.store_wide(area, &wide, params.bit_depth, output, target);
            self.wide = wide;
            return done;
        }
        let (source, fetch) = fetch(scene, picture, area, motion)?;
        if let Output::List(list) = output {
            mc::prepare(source, fetch, &mut self.mc, list);
        } else {
            let to = Self::output(target, &mut self.other[..], &area, output);
            mc::put(source, fetch, &mut self.mc, to);
        }
        Ok(())
    }

    /// Stores a prediction that was made in 32 bits.
    fn store_wide(
        &mut self,
        area: Area,
        wide: &[i32],
        bit_depth: u32,
        output: Output,
        target: &mut Target<P>,
    ) {
        let max = (1i32 << bit_depth) - 1;
        let rows = wide.chunks_exact(area.w);
        if let Output::List(list) = output {
            for (to, from) in self.mc.lists[list].chunks_exact_mut(mc::STRIDE).zip(rows) {
                for (to, &v) in to.iter_mut().zip(from) {
                    *to = (v - P::BIAS as i32) as i16;
                }
            }
            return;
        }
        let to = Self::output(target, &mut self.other[..], &area, output);
        for (to, from) in to.samples.chunks_mut(to.stride).zip(rows) {
            for (to, &v) in to.iter_mut().zip(from) {
                *to = P::put(v.clamp(0, max));
            }
        }
    }

    /// Warps `area`, whose size is a multiple of eight unless it is cut.
    fn warp(
        &mut self,
        scene: &Scene,
        picture: &Picture,
        area: Area,
        model: [i32; 6],
        compound: bool,
        out: &mut [i32],
    ) -> Result<()> {
        let (subx, suby) = scene.frame.params.sub(area.plane);
        let (width, height) = picture.size(area.plane);
        let shear = shear(&model).unwrap_or_default();
        let model = model.map(i64::from);
        // Where the middle of the 8x8 block at (x, y) comes from.
        let position = |x: usize, y: usize| {
            let x = ((area.x + x + 4) << subx) as i64;
            let y = ((area.y + y + 4) << suby) as i64;
            [
                (model[2] * x + model[3] * y + model[0]) >> subx,
                (model[4] * x + model[5] * y + model[1]) >> suby,
            ]
        };
        let (last_x, last_y) = ((area.w - 1) & !7, (area.h - 1) & !7);
        // The position is linear, so the corners need the outermost rows.
        let corners = [(0, 0), (last_x, 0), (0, last_y), (last_x, last_y)]
            .map(|(x, y)| position(x, y)[1] >> 16);
        let range = [
            corners.into_iter().min().unwrap_or(0),
            corners.into_iter().max().unwrap_or(0),
        ];
        let rows = mc::warp_rows_needed(range, height);
        let source = Source {
            first: rows.start,
            samples: picture.rows(area.plane, rows).ok_or(INCOMPLETE)?,
            stride: picture.stride(area.plane),
            width,
            height,
        };
        let mut block = [0; 64];
        for y in (0..area.h).step_by(8) {
            for x in (0..area.w).step_by(8) {
                let depth = scene.frame.params.bit_depth;
                mc::warp(
                    source,
                    position(x, y),
                    shear,
                    depth,
                    compound,
                    &mut self.mc.edges[0],
                    &mut block,
                );
                let w = (area.w - x).min(8);
                for (to, from) in out[y * area.w..]
                    .chunks_mut(area.w)
                    .zip(block.chunks_exact(8))
                {
                    to[x..x + w].copy_from_slice(&from[..w]);
                }
            }
        }
        Ok(())
    }

    /// Intra block copy (section 7.11.3.2): prediction from the current
    /// picture before its filters.
    fn predict_block_copy(&mut self, scene: &Scene, block: &Block, target: &mut Target<P>) {
        let params = &scene.frame.params;
        for plane in 0..if block.has_chroma { 3 } else { 1 } {
            let (subx, suby) = params.sub(plane);
            let (x, y) = (
                (block.col as usize >> subx) * MI_SIZE,
                (block.row as usize >> suby) * MI_SIZE,
            );
            // The candidate counts as intra, so chroma of a block narrower
            // than 8 samples is predicted whole with this block's vector.
            let size = plane_residual_size(block.size as usize, plane, subx, suby);
            let area = Self::area(scene, plane, x, y, block_w(size), block_h(size));
            // The source is copied, with the row and the column that a filter
            // may add, since it lies in the plane that is written.
            let hdr = &params.hdr;
            let (width, height) = (
                (hdr.mi_cols * MI_SIZE) >> subx,
                (hdr.mi_rows * MI_SIZE) >> suby,
            );
            let (dx, dy) = (
                (2 * block.mv[0].x as i32) >> subx,
                (2 * block.mv[0].y as i32) >> suby,
            );
            let from_x = (x as i32 + (dx >> 4)).clamp(0, width as i32 - 1) as usize;
            let from_y = (y as i32 + (dy >> 4)).clamp(0, height as i32 - 1) as usize;
            let (copy_w, copy_h) = (
                (area.w + 1).min(width - from_x),
                (area.h + 1).min(height - from_y),
            );
            self.copy.clear();
            let start = target.at(plane, 0, from_y);
            for row in target.planes[plane][start..]
                .chunks(target.stride[plane])
                .take(copy_h)
            {
                self.copy.extend_from_slice(&row[from_x..from_x + copy_w]);
            }
            let source = Source {
                samples: &self.copy,
                first: 0,
                stride: copy_w,
                width: copy_w,
                height: copy_h,
            };
            let fetch = Fetch {
                x: dx & 15,
                y: dy & 15,
                w: area.w,
                h: area.h,
                filter_x: BILINEAR,
                filter_y: BILINEAR,
                bit_depth: params.bit_depth,
            };
            let to = Self::output(target, &mut self.other[..], &area, Output::Picture);
            mc::put(source, fetch, &mut self.mc, to);
        }
    }

    /// Inter prediction process (section 7.11.3.1) for a whole block.
    fn predict_inter(
        &mut self,
        scene: &Scene,
        block: &Block,
        cursor: &mut Cursor,
        target: &mut Target<P>,
    ) -> Result<()> {
        let params = &scene.frame.params;
        let size = block.size as usize;
        let local_warp = (block.motion == MOTION_WARP).then(|| split(&mut cursor.warps, 1)[0]);
        let count = block.neighbours[0] as usize + block.neighbours[1] as usize;
        let neighbours = split(&mut cursor.neighbours, count);
        let compound = block.refs[1] != INTRA_FRAME && block.refs[1] != NONE_REF_FRAME;
        for plane in 0..if block.has_chroma { 3 } else { 1 } {
            let (subx, suby) = params.sub(plane);
            let plane_size = plane_residual_size(size, plane, subx, suby);
            let (x, y) = (
                (block.col as usize >> subx) * MI_SIZE,
                (block.row as usize >> suby) * MI_SIZE,
            );
            let (w, h) = (block_w(plane_size), block_h(plane_size));
            if plane > 0 && block.motion != MOTION_OBMC && !neighbours.is_empty() {
                // Chroma of blocks narrower than eight samples is predicted in
                // parts, each with the motion of the luma block it belongs to.
                let (part_w, part_h) = (block_w(size) >> subx, block_h(size) >> suby);
                let cols = w / part_w;
                for (i, part) in neighbours.iter().enumerate() {
                    let motion = Motion {
                        reference: part.reference,
                        mv: part.mv,
                        filters: part.filters,
                        warp: None,
                    };
                    let (px, py) = (x + i % cols * part_w, y + i / cols * part_h);
                    let area = Self::area(scene, plane, px, py, part_w, part_h);
                    self.predict_motion(scene, area, motion, Output::Picture, target)?;
                }
                continue;
            }
            let area = Self::area(scene, plane, x, y, w, h);
            // `globalValid` and `warpValid` of section 7.11.3.1.
            let global = matches!(block.y_mode as usize, GLOBALMV | GLOBAL_GLOBALMV);
            let motion = |list: usize| {
                let reference = block.refs[list];
                let warp = if w < 8 || h < 8 || params.hdr.force_integer_mv {
                    None
                } else if local_warp.is_some() {
                    local_warp
                } else {
                    (global && params.global_warp[reference as usize])
                        .then(|| params.hdr.gm_params[reference as usize])
                };
                Motion {
                    reference,
                    mv: block.mv[list],
                    filters: block.filters,
                    warp,
                }
            };
            if compound && self.predict_mean(scene, block, area, [motion(0), motion(1)], target)? {
                continue;
            }
            if compound {
                self.predict_motion(scene, area, motion(0), Output::List(0), target)?;
                self.predict_motion(scene, area, motion(1), Output::List(1), target)?;
                self.combine(scene, block, area, target);
            } else if block.interintra > 0 {
                let mode = [DC_PRED, V_PRED, H_PRED, SMOOTH_PRED][block.interintra as usize - 1];
                let mode = Mode {
                    mode,
                    angle: MODE_TO_ANGLE[mode],
                    filter: None,
                    edge_filter: params.seq.enable_intra_edge_filter,
                    smooth: false,
                    bit_depth: params.bit_depth,
                };
                self.predict_intra(
                    scene,
                    target,
                    plane,
                    [x, y, w, h],
                    block.interintra_edge[plane],
                    mode,
                );
                self.predict_motion(scene, area, motion(0), Output::Other, target)?;
                self.blend_interintra(scene, block, area, target);
            } else {
                self.predict_motion(scene, area, motion(0), Output::Picture, target)?;
            }
            if block.motion == MOTION_OBMC {
                self.overlap(scene, block, plane, neighbours, target)?;
            }
        }
        Ok(())
    }

    /// Predicts a compound block from the mean of two references, if that is
    /// what it takes and both only have to be moved.
    fn predict_mean(
        &mut self,
        scene: &Scene,
        block: &Block,
        area: Area,
        motions: [Motion; 2],
        target: &mut Target<P>,
    ) -> Result<bool> {
        let picture = |motion: Motion| scene.references[motion.reference as usize - 1].as_deref();
        let moved = |motion: Motion| {
            motion.warp.is_none() && !scene.frame.params.scaled[motion.reference as usize]
        };
        if block.compound != COMPOUND_AVERAGE || !motions.into_iter().all(moved) {
            return Ok(false);
        }
        let [a, b] = motions.map(|motion| {
            let picture = picture(motion).ok_or(INCOMPLETE)?;
            fetch(scene, picture, area, motion)
        });
        let ((a, fetch_a), (b, fetch_b)) = (a?, b?);
        let to = Self::output(target, &mut [], &area, Output::Picture);
        mc::mean([a, b], [fetch_a, fetch_b], &mut self.mc, to);
        Ok(true)
    }

    /// Combines the two predictions of a compound block.
    fn combine(&mut self, scene: &Scene, block: &Block, area: Area, target: &mut Target<P>) {
        let params = &scene.frame.params;
        let depth = params.bit_depth;
        let to = Self::output(target, &mut [], &area, Output::Picture);
        match block.compound {
            COMPOUND_WEDGE | COMPOUND_DIFFWTD => {
                if area.plane == 0 && block.compound == COMPOUND_DIFFWTD {
                    let (lists, mask) = (&self.mc.lists, &mut self.mc.mask);
                    mc::difference_mask(lists, block.mask_type != 0, depth, area.w, area.h, mask);
                } else {
                    self.prepare_mask(scene, block, area);
                }
                mc::combine_masked(&self.mc.lists, &self.mc.mask, depth, area.w, area.h, to);
            }
            compound => {
                let weights = (compound == COMPOUND_DISTANCE).then(|| {
                    distance_weights(
                        block
                            .refs
                            .map(|r| params.distance[r as usize].abs().min(MAX_FRAME_DISTANCE)),
                    )
                });
                mc::combine(&self.mc.lists, weights, depth, area.w, area.h, to);
            }
        }
    }

    /// Makes `mc.mask` the mask of this plane. It is called for each plane in
    /// turn, and chroma derives its mask from that of luma once.
    fn prepare_mask(&mut self, scene: &Scene, block: &Block, area: Area) {
        let (subx, suby) = scene.frame.params.sub(area.plane);
        if area.plane == 0 {
            let size = block.size as usize;
            let mask = wedge_mask(size, block.wedge_index as usize, block.wedge_sign);
            let rows = mask.chunks_exact(block_w(size));
            for (to, from) in self.mc.mask.chunks_exact_mut(mc::STRIDE).zip(rows) {
                to[..from.len()].copy_from_slice(from);
            }
        } else if area.plane == 1 && subx == 1 {
            mc::subsample_mask(&mut self.mc.mask, suby, area.w, area.h);
        }
    }

    /// Blends the inter prediction in `other` over the intra prediction in
    /// the picture (sections 7.11.3.13 and 7.11.3.14).
    fn blend_interintra(
        &mut self,
        scene: &Scene,
        block: &Block,
        area: Area,
        target: &mut Target<P>,
    ) {
        if block.wedge_interintra {
            if area.plane < 2 {
                // The mean for chroma is rounded before it is inverted, so it
                // cannot be taken from the inverse mask of luma.
                self.prepare_mask(scene, block, Area { plane: 0, ..area });
                self.prepare_mask(scene, block, area);
                for row in self.mc.mask.chunks_exact_mut(mc::STRIDE).take(area.h) {
                    // The mask weighs the intra prediction, `blend` the other.
                    row[..area.w].iter_mut().for_each(|m| *m = 64 - *m);
                }
            }
        } else {
            let scale = 128 / area.full_w.max(area.full_h);
            for (y, row) in self
                .mc
                .mask
                .chunks_exact_mut(mc::STRIDE)
                .take(area.h)
                .enumerate()
            {
                for (x, m) in row[..area.w].iter_mut().enumerate() {
                    let intra = match block.interintra - 1 {
                        II_V_PRED => II_WEIGHTS_1D[y * scale],
                        II_H_PRED => II_WEIGHTS_1D[x * scale],
                        II_SMOOTH_PRED => II_WEIGHTS_1D[x.min(y) * scale],
                        _ => 32,
                    };
                    *m = 64 - intra as u8;
                }
            }
        }
        self.blend(area, target);
    }

    /// Blends `other` over the picture by `mc.mask`.
    fn blend(&mut self, area: Area, target: &mut Target<P>) {
        let to = Self::output(target, &mut [], &area, Output::Picture);
        mc::blend(&self.other[..], &self.mc.mask, area.w, area.h, to);
    }

    /// Overlapped motion compensation (section 7.11.3.10) for one plane.
    fn overlap(
        &mut self,
        scene: &Scene,
        block: &Block,
        plane: usize,
        neighbours: &[Neighbour],
        target: &mut Target<P>,
    ) -> Result<()> {
        let (subx, suby) = scene.frame.params.sub(plane);
        let size = plane_residual_size(block.size as usize, plane, subx, suby);
        let (w, h) = (block_w(size), block_h(size));
        let (x, y) = (
            (block.col as usize * MI_SIZE) >> subx,
            (block.row as usize * MI_SIZE) >> suby,
        );
        for (i, neighbour) in neighbours.iter().enumerate() {
            let above = i < block.neighbours[0] as usize;
            let (at, len) = (
                neighbour.at as usize * MI_SIZE,
                neighbour.len as usize * MI_SIZE,
            );
            let area = if above {
                if size < BLOCK_8X8 {
                    continue;
                }
                Self::area(
                    scene,
                    plane,
                    x + (at >> subx),
                    y,
                    w.min(len >> subx),
                    (h >> 1).min(32 >> suby),
                )
            } else {
                Self::area(
                    scene,
                    plane,
                    x,
                    y + (at >> suby),
                    (w >> 1).min(32 >> subx),
                    h.min(len >> suby),
                )
            };
            let weights: &[i32] = match if above { area.full_h } else { area.full_w } {
                2 => &OBMC_MASK_2,
                4 => &OBMC_MASK_4,
                8 => &OBMC_MASK_8,
                16 => &OBMC_MASK_16,
                _ => &OBMC_MASK_32,
            };
            for (y, row) in self
                .mc
                .mask
                .chunks_exact_mut(mc::STRIDE)
                .take(area.h)
                .enumerate()
            {
                if above {
                    row[..area.w].fill(64 - weights[y] as u8);
                } else {
                    for (to, &m) in row[..area.w].iter_mut().zip(weights) {
                        *to = 64 - m as u8;
                    }
                }
            }
            let motion = Motion {
                reference: neighbour.reference,
                mv: neighbour.mv,
                filters: neighbour.filters,
                warp: None,
            };
            self.predict_motion(scene, area, motion, Output::Other, target)?;
            self.blend(area, target);
        }
        Ok(())
    }
}

/// Where a prediction from a reference of the frame's own size comes from.
fn fetch<'a, P: Pixel>(
    scene: &Scene,
    picture: &'a Picture,
    area: Area,
    motion: Motion,
) -> Result<(Source<'a, P>, Fetch)> {
    let params = &scene.frame.params;
    let (subx, suby) = params.sub(area.plane);
    let (width, height) = picture.size(area.plane);
    let fetch = Fetch {
        x: ((area.x as i32) << SUBPEL_BITS) + ((2 * motion.mv.x as i32) >> subx),
        y: ((area.y as i32) << SUBPEL_BITS) + ((2 * motion.mv.y as i32) >> suby),
        w: area.w,
        h: area.h,
        filter_x: remap_filter(motion.filters[1], area.full_w),
        filter_y: remap_filter(motion.filters[0], area.full_h),
        bit_depth: params.bit_depth,
    };
    let rows = mc::rows_needed(fetch.y, area.h, height);
    let source = Source {
        first: rows.start,
        samples: picture.rows(area.plane, rows).ok_or(INCOMPLETE)?,
        stride: picture.stride(area.plane),
        width,
        height,
    };
    Ok((source, fetch))
}

/// Distance weights process (section 7.11.3.15).
fn distance_weights([d1, d0]: [i32; 2]) -> [i16; 2] {
    const WEIGHT: [[i32; 2]; 3] = [[2, 3], [2, 5], [2, 7]];
    const LOOKUP: [[i16; 2]; 4] = [[9, 7], [11, 5], [12, 4], [13, 3]];
    let order = (d0 <= d1) as usize;
    let row = if d0 == 0 || d1 == 0 {
        3
    } else {
        let done = |weight: &[i32; 2]| {
            let (a, b) = (d0 * weight[order], d1 * weight[1 - order]);
            if order == 1 {
                a > b
            } else {
                a < b
            }
        };
        WEIGHT.iter().position(done).unwrap_or(3)
    };
    [LOOKUP[row][order], LOOKUP[row][1 - order]]
}

/// Block inter prediction from a reference of another size (sections 7.11.3.3
/// and 7.11.3.4), where every row and column has a filter of its own.
fn predict_scaled<P: Pixel>(
    scene: &Scene,
    picture: &Picture,
    area: Area,
    motion: Motion,
    compound: bool,
    out: &mut [i32],
) -> Result<()> {
    let params = &scene.frame.params;
    let Area { plane, w, h, .. } = area;
    let (subx, suby) = params.sub(plane);
    let half_sample = 1i64 << (SUBPEL_BITS - 1);
    let position = |at: usize, mv: i16, sub: usize, from: u32, to: u32| {
        let to = to.max(1) as i64;
        let scale = (((from as i64) << REF_SCALE_SHIFT) + to / 2) / to;
        let at = ((at as i64) << SUBPEL_BITS) + ((2 * mv as i64) >> sub) + half_sample;
        let base = at * scale - (half_sample << REF_SCALE_SHIFT);
        let offset = (1 << (SCALE_SUBPEL_BITS - SUBPEL_BITS)) / 2;
        let start = round2_signed(base, REF_SCALE_SHIFT + SUBPEL_BITS - SCALE_SUBPEL_BITS) + offset;
        (
            start,
            round2_signed(scale, REF_SCALE_SHIFT - SCALE_SUBPEL_BITS),
        )
    };
    let (from, to) = (&picture.hdr, &params.hdr);
    let (start_x, step_x) = position(
        area.x,
        motion.mv.x,
        subx,
        from.upscaled_width,
        to.frame_width,
    );
    let (start_y, step_y) = position(
        area.y,
        motion.mv.y,
        suby,
        from.frame_height,
        to.frame_height,
    );
    let (width, height) = picture.size(plane);
    let (last_x, last_y) = (width as i64 - 1, height as i64 - 1);
    let round0 = if params.bit_depth == 12 { 5 } else { 3 };
    let round1 = if compound {
        7
    } else if params.bit_depth == 12 {
        9
    } else {
        11
    };
    let filter_x = remap_filter(motion.filters[1], area.full_w);
    let filter_y = remap_filter(motion.filters[0], area.full_h);
    let one = 1i64 << SCALE_SUBPEL_BITS;
    let rows = (((h as i64 - 1) * step_y + one - 1) >> SCALE_SUBPEL_BITS) as usize + 8;
    let row_of =
        |y: usize| ((start_y >> SCALE_SUBPEL_BITS) + y as i64 - 3).clamp(0, last_y) as usize;
    let first = row_of(0);
    let samples: &[P] = picture
        .rows(plane, first..row_of(rows - 1) + 1)
        .ok_or(INCOMPLETE)?;
    let stride = picture.stride(plane);
    let mut lines = vec![0i32; rows * w];
    let mut columns = [0usize; 8];
    for x in 0..w {
        let at = start_x + step_x * x as i64;
        let taps = &SUBPEL_FILTERS[filter_x][(at >> 6 & 15) as usize];
        for (k, column) in (-3..).zip(&mut columns) {
            *column = ((at >> SCALE_SUBPEL_BITS) + k).clamp(0, last_x) as usize;
        }
        for y in 0..rows {
            let row = &samples[(row_of(y) - first) * stride..];
            let sum = taps
                .iter()
                .zip(&columns)
                .map(|(tap, &c)| tap * row[c].get())
                .sum();
            lines[y * w + x] = round2(sum, round0);
        }
    }
    for (y, line) in out.chunks_exact_mut(w).enumerate() {
        let at = (start_y & (one - 1)) + step_y * y as i64;
        let taps = &SUBPEL_FILTERS[filter_y][(at >> 6 & 15) as usize];
        let row = (at >> SCALE_SUBPEL_BITS) as usize;
        for (x, v) in line.iter_mut().enumerate() {
            let sum = taps
                .iter()
                .enumerate()
                .map(|(k, tap)| tap * lines[(row + k) * w + x])
                .sum();
            *v = round2(sum, round1);
        }
    }
    Ok(())
}
