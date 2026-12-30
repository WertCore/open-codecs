//! The in-loop filters of a frame (sections 7.14 to 7.17), one superblock row
//! at a time and right after its reconstruction.
//!
//! Deblocking the next row changes up to seven rows above it, and CDEF reads
//! two more, so CDEF and loop restoration stay eight luma rows behind. That is
//! also where the stripes of loop restoration end.

use crate::cdef::{self, Strength, BORDER, MISSING, ORIGIN};
use crate::constants::*;
use crate::deblock::{self, Limits, Row};
use crate::frame_data::FrameData;
use crate::picture::Writer;
use crate::recon::Target;
use crate::restore::{self, Lines};
use crate::side::restoration_units;
use crate::simd::Pixel;
use crate::syntax::Params;
use crate::tables::UPSCALE_FILTER;

/// Rows of a 64x64 block that wait for the superblock row below.
const LAG: usize = 8;

/// Buffers for filtering one superblock row after the other.
pub struct Filters<P> {
    /// The last two rows before CDEF of the 8x8 blocks above, by plane.
    above: [Vec<P>; 3],
    next_above: [Vec<P>; 3],
    /// Four deblocked rows around the end of each stripe of loop restoration
    /// that is under way, and those of the stripe before.
    lines: [Vec<P>; 3],
    restore: restore::Scratch,
    classes: Vec<u8>,
    levels: Vec<u8>,
    /// The luma row up to which everything is done.
    done: usize,
}

impl<P: Pixel> Default for Filters<P> {
    fn default() -> Self {
        Filters {
            above: Default::default(),
            next_above: Default::default(),
            lines: Default::default(),
            restore: Default::default(),
            classes: Vec::new(),
            levels: Vec::new(),
            done: 0,
        }
    }
}

/// Whether any filter runs that holds back rows.
fn is_active(params: &Params) -> bool {
    params.filter_levels || params.cdef || params.hdr.uses_lr
}

impl<P: Pixel> Filters<P> {
    pub fn start(&mut self) {
        self.done = 0;
    }

    /// Filters what the superblock row that ends before luma row `end` makes
    /// possible, in `target`. Superresolution writes to `writer` instead.
    /// Returns the luma row up to which the picture is final.
    ///
    /// # Safety
    /// Nothing may write the parts of `frame.side` that belong to this
    /// superblock row and those above it.
    pub unsafe fn superblock_row(
        &mut self,
        frame: &FrameData,
        start: usize,
        end: usize,
        target: &mut Target<P>,
        writer: Option<&mut Writer>,
    ) -> usize {
        let params = &frame.params;
        let coded_height = params.hdr.mi_rows * MI_SIZE;
        let last = end >= coded_height;
        if params.filter_levels {
            // SAFETY: passed on to the caller.
            unsafe {
                self.deblock(
                    frame,
                    start / MI_SIZE,
                    end.min(coded_height) / MI_SIZE,
                    target,
                )
            };
        }
        let to = if last {
            coded_height
        } else if is_active(params) {
            end - LAG
        } else {
            end
        };
        let from = std::mem::replace(&mut self.done, to);
        let restores = params.hdr.uses_lr;
        if restores {
            let kept = match &writer {
                Some(writer) => [0, 1, 2].map(|plane| writer.picture().stride(plane)),
                None => target.stride,
            };
            self.save_lines(params, from, to, target, kept);
        }
        if params.cdef {
            for row in (from / MI_SIZE..to / MI_SIZE).step_by(2) {
                // SAFETY: passed on to the caller.
                unsafe { self.cdef_row(frame, row, target) };
            }
        }
        match writer {
            Some(writer) => {
                for plane in 0..params.planes {
                    self.upscale(params, plane, from, to, target, writer);
                }
                if restores {
                    let stride = [0, 1, 2].map(|plane| writer.picture().stride(plane));
                    let first = [0, 1, 2].map(|plane| writer.first_row(plane));
                    let mut target = Target {
                        planes: writer.planes(),
                        stride,
                        first,
                    };
                    // SAFETY: passed on to the caller.
                    unsafe { self.restore(frame, from, to, &mut target) };
                }
            }
            // SAFETY: passed on to the caller.
            None if restores => unsafe { self.restore(frame, from, to, target) },
            None => {}
        }
        to
    }

    /// Deblocking filter process for the rows `rows`, in units of four luma
    /// samples: all columns, then all rows.
    unsafe fn deblock(
        &mut self,
        frame: &FrameData,
        from: usize,
        to: usize,
        target: &mut Target<P>,
    ) {
        let (params, side) = (&frame.params, &frame.side);
        let hdr = &params.hdr;
        let limits = Limits::new(hdr.loop_filter_sharpness, params.bit_depth);
        for plane in 0..params.planes {
            let on = if plane == 0 {
                hdr.loop_filter_level[0] != 0 || hdr.loop_filter_level[1] != 0
            } else {
                hdr.loop_filter_level[1 + plane] != 0
            };
            if !on {
                continue;
            }
            let (subx, suby) = params.sub(plane);
            let cols = side.edges[plane][0].cols();
            // Cells past the frame's own size are not filtered.
            let seen_cols = (hdr.frame_width as usize)
                .div_ceil(MI_SIZE << subx)
                .min(cols);
            let seen_rows = (hdr.frame_height as usize)
                .div_ceil(MI_SIZE << suby)
                .min(to >> suby);
            let stride = target.stride[plane];
            self.classes.resize(2 * cols, 0);
            self.levels.resize(2 * cols, 0);
            for pass in 0..2 {
                let channel = if plane == 0 { pass } else { plane + 1 };
                for r in (from >> suby..seen_rows).step_by(2 - pass) {
                    if pass == 1 && r == 0 {
                        continue;
                    }
                    for (i, r) in (r..seen_rows.min(r + 2 - pass)).enumerate() {
                        let classes = &mut self.classes[i * cols..][..cols];
                        let levels = &mut self.levels[i * cols..][..cols];
                        let row = r << suby | suby;
                        // SAFETY: passed on to the caller.
                        unsafe {
                            classes.copy_from_slice(side.edges[plane][pass].row(r, 0..cols));
                            clip_tile_edges(frame, plane, pass, r, classes);
                            let own = side.levels.row(row, 0..hdr.mi_cols);
                            let before = if pass == 0 { row } else { row - (1 << suby) };
                            let before = side.levels.row(before, 0..hdr.mi_cols);
                            let back = if pass == 0 { 1 << subx } else { 0 };
                            classes[seen_cols..].fill(0);
                            for at in (0..cols).step_by(8) {
                                if deblock::is_empty(classes, at) {
                                    continue;
                                }
                                for c in at..(at + 8).min(cols) {
                                    let col = c << subx | subx;
                                    levels[c] = match own[col][channel] {
                                        0 if classes[c] > 0 => before[col - back][channel],
                                        level => level,
                                    };
                                    if levels[c] == 0 {
                                        classes[c] = 0;
                                    }
                                }
                            }
                        }
                    }
                    if pass == 0 && r + 1 >= seen_rows {
                        self.classes[cols..].fill(0);
                    }
                    let line = |i: usize| Row {
                        classes: &self.classes[i * cols..][..cols],
                        levels: &self.levels[i * cols..][..cols],
                    };
                    let y = r * 4 - target.first[plane];
                    if pass == 0 {
                        let samples = &mut target.planes[plane][y * stride..];
                        deblock::columns(samples, stride, [line(0), line(1)], plane == 0, &limits);
                    } else {
                        let before = if r > 1 { 8 } else { 4 };
                        // Chroma reaches no further than four rows.
                        let before = if plane == 0 { before } else { 4 };
                        let samples = &mut target.planes[plane][(y - before) * stride..];
                        deblock::rows(samples, stride, before, line(0), plane == 0, &limits);
                    }
                }
            }
        }
    }

    /// Keeps the deblocked rows around the end of each stripe between two luma
    /// rows, before CDEF changes them. The first four rows in `lines` are
    /// those of the stripe that ended at `from`, with rows of `kept` samples.
    fn save_lines(
        &mut self,
        params: &Params,
        from: usize,
        to: usize,
        target: &Target<P>,
        kept: [usize; 3],
    ) {
        for plane in 0..params.planes {
            let (_, suby) = params.sub(plane);
            let stride = target.stride[plane];
            let lines = &mut self.lines[plane];
            if from == 0 {
                lines.clear();
                lines.resize(4 * stride, P::default());
            } else {
                lines.drain(..lines.len() - 4 * kept[plane]);
            }
            let mut end = stripe_end(from);
            while end <= to && end < params.hdr.mi_rows * MI_SIZE {
                let at = ((end >> suby) - 2 - target.first[plane]) * stride;
                lines.extend_from_slice(&target.planes[plane][at..at + 4 * stride]);
                end += 64;
            }
        }
    }

    /// Loop restoration process for the stripes between two luma rows.
    unsafe fn restore(
        &mut self,
        frame: &FrameData,
        from: usize,
        to: usize,
        target: &mut Target<P>,
    ) {
        let params = &frame.params;
        let hdr = &params.hdr;
        for plane in 0..params.planes {
            if hdr.frame_restoration_type[plane] == RESTORE_NONE {
                continue;
            }
            let (subx, suby) = params.sub(plane);
            let width = (hdr.upscaled_width as usize + subx) >> subx;
            let height = (hdr.frame_height as usize + suby) >> suby;
            let stride = target.stride[plane];
            let unit_size = hdr.loop_restoration_size[plane];
            let (unit_cols, unit_rows) = restoration_units(params, plane);
            let lines: Vec<&[P]> = self.lines[plane]
                .chunks_exact(stride)
                .map(|line| &line[..width])
                .collect();
            let mut start = from;
            for stripe in 0.. {
                let y = start >> suby;
                if start >= to || y >= height {
                    break;
                }
                let end = (stripe_end(start) >> suby).min(height);
                let row = ((y + (8 >> suby)) / unit_size).min(unit_rows - 1);
                let above = if start > 0 {
                    &lines[4 * stripe..4 * stripe + 2]
                } else {
                    &[]
                };
                let below = if end < height {
                    &lines[4 * stripe + 6..4 * stripe + 6 + (height - end).min(2)]
                } else {
                    &[]
                };
                restore::stripe(
                    &mut target.planes[plane][(y - target.first[plane]) * stride..],
                    stride,
                    width,
                    end - y,
                    Lines { above, below },
                    // SAFETY: passed on to the caller.
                    unsafe { frame.side.units[plane].row(row, 0..unit_cols) },
                    unit_size,
                    params.bit_depth,
                    &mut self.restore,
                );
                start = stripe_end(start);
            }
        }
    }

    /// Upscaling process (section 7.16) for the rows between two luma rows,
    /// and for the rows in `lines` that loop restoration takes from them.
    fn upscale(
        &mut self,
        params: &Params,
        plane: usize,
        from: usize,
        to: usize,
        target: &Target<P>,
        writer: &mut Writer,
    ) {
        let (_, suby) = params.sub(plane);
        let hdr = &params.hdr;
        let row = Upscaler::new(params, plane);
        let first = writer.first_row(plane);
        let stride = writer.picture().stride(plane);
        let (_, height) = writer.picture().size(plane);
        let coded = target.stride[plane];
        {
            let out = &mut writer.planes::<P>()[plane];
            for y in from >> suby..(to >> suby).min(height) {
                let source = &target.planes[plane][(y - target.first[plane]) * coded..];
                row.run(source, &mut out[(y - first) * stride..]);
            }
        }
        if hdr.uses_lr {
            // The first four rows are upscaled already, unless they are unset.
            let lines = std::mem::take(&mut self.lines[plane]);
            let kept = 4 * if from == 0 { coded } else { stride };
            let mut out = vec![P::default(); 4 * stride];
            if from > 0 {
                out.copy_from_slice(&lines[..kept]);
            }
            for line in lines[kept..].chunks_exact(coded) {
                let at = out.len();
                out.resize(at + stride, P::default());
                row.run(line, &mut out[at..]);
            }
            self.lines[plane] = out;
        }
    }

    /// CDEF process (section 7.15) for a row of 8x8 blocks; `row` is its first
    /// one in units of four luma samples.
    unsafe fn cdef_row(&mut self, frame: &FrameData, row: usize, target: &mut Target<P>) {
        let params = &frame.params;
        let hdr = &params.hdr;
        let (mi_rows, mi_cols, planes) = (hdr.mi_rows, hdr.mi_cols, params.planes);
        let depth_shift = params.bit_depth - 8;
        let damping = hdr.cdef_damping as i32 + depth_shift as i32;
        for plane in 0..planes {
            let stride = target.stride[plane];
            let (_, suby) = params.sub(plane);
            let end = ((((row + 2) * MI_SIZE) >> suby) - target.first[plane]) * stride;
            let last = &target.planes[plane][end - 2 * stride..end];
            self.next_above[plane].clear();
            self.next_above[plane].extend_from_slice(last);
        }
        // SAFETY: passed on to the caller.
        let (indices, coded_blocks) = unsafe {
            (
                frame.side.cdef.row(row >> 4, 0..mi_cols.div_ceil(16)),
                frame.side.coded.row(row >> 1, 0..mi_cols.div_ceil(2)),
            )
        };
        let mut copy = [MISSING; cdef::LENGTH];
        // The same for samples of bytes where none is missing.
        let mut bytes = [0u8; cdef::LENGTH];
        // The last two unfiltered columns of the 64x64 block to the left.
        let mut left = [[[P::default(); BORDER]; 8]; 3];
        for (unit, (&index, coded)) in indices.iter().zip(coded_blocks.chunks(8)).enumerate() {
            let unit = unit * 16;
            let end = (unit + 16).min(mi_cols);
            let any = coded.iter().any(|&coded| coded != 0);
            let mut blocks = [(0usize, 0i32); 8];
            for plane in 0..planes {
                let (subx, suby) = params.sub(plane);
                let stride = target.stride[plane];
                let samples = &mut *target.planes[plane];
                let (x0, y0) = ((unit * MI_SIZE) >> subx, (row * MI_SIZE) >> suby);
                let start = (y0 - target.first[plane]) * stride;
                let (w, h) = (((end - unit) * MI_SIZE) >> subx, 8 >> suby);
                let mut left_next = [[P::default(); BORDER]; 8];
                for (y, two) in left_next[..h].iter_mut().enumerate() {
                    let at = start + y * stride + x0 + w;
                    two.copy_from_slice(&samples[at - BORDER..at]);
                }
                let left = std::mem::replace(&mut left[plane], left_next);
                if index == 0 || !any {
                    continue;
                }
                let index = index as usize - 1;
                let strengths = if plane == 0 {
                    (
                        hdr.cdef_y_pri_strength[index],
                        hdr.cdef_y_sec_strength[index],
                    )
                } else {
                    (
                        hdr.cdef_uv_pri_strength[index],
                        hdr.cdef_uv_sec_strength[index],
                    )
                };
                let primary = (strengths.0 as i32) << depth_shift;
                let secondary = (strengths.1 as i32) << depth_shift;
                // The direction is found in luma, for all planes.
                let direct = plane == 0
                    && (primary != 0 || (planes > 1 && hdr.cdef_uv_pri_strength[index] != 0));
                if primary == 0 && secondary == 0 && !direct {
                    continue;
                }
                // Copy the blocks with what is around them.
                let from = x0 - BORDER * (unit > 0) as usize;
                let to = x0 + w + BORDER * (end < mi_cols) as usize;
                let whole = P::bytes(&mut []).is_some()
                    && (unit > 0 && end < mi_cols && row > 0 && row + 2 < mi_rows);
                for y in 0..h + 2 * BORDER {
                    let source = if y < BORDER {
                        (row > 0).then(|| &self.above[plane][y * stride..])
                    } else {
                        let y = y - BORDER;
                        (y0 + y < (mi_rows * MI_SIZE) >> suby)
                            .then(|| &samples[start + y * stride..])
                    };
                    let left =
                        (unit > 0 && (BORDER..h + BORDER).contains(&y)).then(|| &left[y - BORDER]);
                    let line = y * cdef::STRIDE..(y + 1) * cdef::STRIDE;
                    if whole {
                        let line = &mut bytes[line];
                        let source = source.map_or(&[][..], |source| &source[from..]);
                        // Whole vectors, which can be more than is needed.
                        for (to, v) in line
                            .iter_mut()
                            .zip(&source[..source.len().min(cdef::STRIDE)])
                        {
                            *to = v.get() as u8;
                        }
                        for (to, v) in line.iter_mut().zip(left.into_iter().flatten()) {
                            *to = v.get() as u8;
                        }
                        continue;
                    }
                    let line = &mut copy[line];
                    let Some(source) = source else {
                        line[..w + 2 * BORDER].fill(MISSING);
                        continue;
                    };
                    line[..BORDER].fill(MISSING);
                    line[w + BORDER..w + 2 * BORDER].fill(MISSING);
                    let line = &mut line[BORDER - (x0 - from)..];
                    for (to, v) in line.iter_mut().zip(&source[from..to]) {
                        *to = v.get() as i16;
                    }
                    for (to, v) in line.iter_mut().zip(left.into_iter().flatten()) {
                        *to = v.get() as i16;
                    }
                }
                for (i, _) in coded.iter().enumerate().filter(|(_, &coded)| coded != 0) {
                    let at = i * (8 >> subx);
                    if direct && whole {
                        cdef::direction(&bytes, ORIGIN + at, depth_shift, &mut blocks[i]);
                    } else if direct {
                        cdef::direction(&copy, ORIGIN + at, depth_shift, &mut blocks[i]);
                    }
                    let (direction, variance) = blocks[i];
                    let strength = if plane == 0 {
                        // The primary strength of luma follows the variance.
                        let level = (variance >> 6).max(1).ilog2().min(12) as i32;
                        let adjusted = if variance != 0 {
                            (primary * (4 + level) + 8) >> 4
                        } else {
                            0
                        };
                        let direction = if primary == 0 { 0 } else { direction };
                        Strength {
                            primary: adjusted,
                            secondary,
                            damping,
                            direction,
                            depth_shift,
                        }
                    } else {
                        let direction = if primary == 0 {
                            0
                        } else {
                            UV_DIRECTION[subx][suby][direction]
                        };
                        Strength {
                            primary,
                            secondary,
                            damping: damping - 1,
                            direction,
                            depth_shift,
                        }
                    };
                    let to = &mut samples[start + x0 + at..];
                    match P::bytes(to) {
                        Some(to) if whole => {
                            cdef::filter_bytes(
                                &bytes,
                                ORIGIN + at,
                                8 >> subx,
                                h,
                                strength,
                                to,
                                stride,
                            );
                        }
                        _ => cdef::filter(&copy, ORIGIN + at, 8 >> subx, h, strength, to, stride),
                    }
                }
            }
        }
        std::mem::swap(&mut self.above, &mut self.next_above);
    }
}

/// `Cdef_Uv_Dir`: `[subx][suby][yDir]`.
const UV_DIRECTION: [[[usize; 8]; 2]; 2] = [
    [[0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 2, 2, 3, 4, 6, 0]],
    [[7, 0, 2, 4, 5, 6, 6, 6], [0, 1, 2, 3, 4, 5, 6, 7]],
];

/// The luma row after the stripe of loop restoration that `row` is in.
fn stripe_end(row: usize) -> usize {
    (row + LAG) / 64 * 64 + 64 - LAG
}

/// Limits the classes of a row of edges by the transforms on the other side of
/// tile boundaries, which the tiles themselves could not know.
///
/// # Safety
/// As for [`Filters::superblock_row`].
unsafe fn clip_tile_edges(
    frame: &FrameData,
    plane: usize,
    pass: usize,
    r: usize,
    classes: &mut [u8],
) {
    let hdr = &frame.params.hdr;
    let (subx, suby) = frame.params.sub(plane);
    let known = &frame.side.tile_edges[plane][pass];
    if known.cols() == 0 {
        return;
    }
    if pass == 0 {
        for (tile, &col) in hdr.mi_col_starts[..hdr.tile_cols]
            .iter()
            .enumerate()
            .skip(1)
        {
            // SAFETY: passed on to the caller.
            let before = unsafe { known.row(tile - 1, r..r + 1) }[0];
            let class = &mut classes[col >> subx];
            *class = (*class).min(before);
        }
    } else if let Some(tile) = hdr.mi_row_starts[1..hdr.tile_rows]
        .iter()
        .position(|&row| row >> suby == r)
    {
        // SAFETY: passed on to the caller.
        let before = unsafe { known.row(tile, 0..classes.len()) };
        for (class, &before) in classes.iter_mut().zip(before) {
            *class = (*class).min(before);
        }
    }
}

/// The horizontal upscaler for one plane.
struct Upscaler {
    down_width: usize,
    up_width: usize,
    step: i32,
    initial: i32,
    max: i32,
}

impl Upscaler {
    fn new(params: &Params, plane: usize) -> Upscaler {
        const SCALE_BITS: i32 = 14;
        const EXTRA_BITS: i32 = 8;
        let (subx, _) = params.sub(plane);
        let size = |width: u32| (width as i32 + subx as i32) >> subx;
        let (down, up) = (
            size(params.hdr.frame_width),
            size(params.hdr.upscaled_width),
        );
        let step = ((down << SCALE_BITS) + up / 2) / up;
        let error = up * step - (down << SCALE_BITS);
        let initial = (-((up - down) << (SCALE_BITS - 1)) + up / 2) / up + (1 << (EXTRA_BITS - 1))
            - error / 2;
        Upscaler {
            down_width: (params.hdr.mi_cols >> subx) * MI_SIZE,
            up_width: up as usize,
            step,
            initial: initial & ((1 << SCALE_BITS) - 1),
            max: (1 << params.bit_depth) - 1,
        }
    }

    fn run<P: Pixel>(&self, from: &[P], to: &mut [P]) {
        let last = self.down_width as i32 - 1;
        let mut position = self.initial - (1 << 14);
        for to in &mut to[..self.up_width] {
            let (at, taps) = (
                position >> 14,
                &UPSCALE_FILTER[((position & 0x3fff) >> 8) as usize],
            );
            let first = at - 3;
            let sum: i32 = if first >= 0 && first + 7 <= last {
                let window = &from[first as usize..first as usize + 8];
                window.iter().zip(taps).map(|(v, t)| v.get() * t).sum()
            } else {
                (0..8)
                    .map(|k| from[(first + k).clamp(0, last) as usize].get() * taps[k as usize])
                    .sum()
            };
            *to = P::put(((sum + 64) >> 7).clamp(0, self.max));
            position += self.step;
        }
    }
}
