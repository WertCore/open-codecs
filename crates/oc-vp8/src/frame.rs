//! Decoding one frame: headers, tokens, reconstruction (RFC 6386 sections 12
//! to 18) and the loop filter (section 15), which follows one macroblock row
//! behind.

use std::ops::Range;
use std::sync::Arc;

use crate::booldec::BoolDecoder;
use crate::error::Result;
use crate::header::{HeaderState, REF_LAST};
use crate::inter::{self, Block};
use crate::intra::{predict_block, predict_subblock};
use crate::loopfilter::{normal_macroblock, simple_macroblock, Limits};
use crate::modes::{chroma_mv, chroma_split_mv, Header, Kind, Modes, Mv, Place};
use crate::shared::{mb_size, FrameWriter, Reference, Row, SegmentMap, SharedFrame};
use crate::simd::{Arrays, Native, Simd};
use crate::tables::B_PRED;
use crate::tokens::{Context, Levels, U, V, Y2};
use crate::transform::{
    add_block, add_dc_block, add_dc_pair, add_pair, add_wide, dequantise, fits, iwht4x4,
};

/// Everything a thread needs to decode a frame.
pub struct FrameJob {
    pub hs: HeaderState,
    pub key: bool,
    pub version: u32,
    /// Bytes of the packet where the headers of the macroblocks begin and
    /// where the token partitions are.
    pub modes: ModeStream,
    pub tokens: Vec<Range<usize>>,
    /// Last, golden and altref frame, for a frame that is not a key frame.
    pub refs: [Option<Arc<SharedFrame>>; 3],
    pub segments: Segments,
    pub writer: FrameWriter,
    /// Do without vector instructions, to compare with them.
    pub scalar: bool,
}

/// The first partition after the frame header, as the decoder of that left it.
pub struct ModeStream {
    pub bytes: Range<usize>,
    pub state: crate::booldec::Position,
}

pub enum Segments {
    /// All macroblocks are in segment 0.
    None,
    /// The map of an earlier frame.
    Keep(Arc<SegmentMap>),
    Update(SegmentWriter),
}

/// Ends the map even if the thread does not come that far.
pub struct SegmentWriter(pub Arc<SegmentMap>);

impl Drop for SegmentWriter {
    fn drop(&mut self) {
        self.0.end();
    }
}

/// Buffers a thread keeps from one frame to the next.
#[derive(Default)]
pub struct Scratch {
    modes: Modes,
    levels: Levels,
    /// Contexts for the tokens of the macroblocks below.
    above: Vec<Context>,
    /// The line above a row before it was filtered, which intra prediction
    /// reads: its corner, the line, and four samples past its end.
    top: [Vec<u8>; 3],
    /// How to filter each macroblock of a row, and whether inside it, too.
    filters: Vec<(Limits, bool)>,
}

impl FrameJob {
    /// Decodes the frame from its packet. An error is one of the frames that
    /// it depends on.
    pub fn run(self, data: &[u8], scratch: &mut Scratch) -> Result<()> {
        if self.scalar {
            return self.decode::<Arrays>(data, scratch);
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"))]
        if crate::simd::avx2_available() {
            /// # Safety
            /// The CPU has the features.
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
            unsafe fn with_avx2(job: FrameJob, data: &[u8], scratch: &mut Scratch) -> Result<()> {
                job.decode::<crate::simd::Avx2>(data, scratch)
            }
            // SAFETY: it says so.
            return unsafe { with_avx2(self, data, scratch) };
        }
        self.decode::<Native>(data, scratch)
    }

    #[inline(always)]
    fn decode<S: Simd>(mut self, data: &[u8], scratch: &mut Scratch) -> Result<()> {
        let size = self.writer.size();
        let hs = &self.hs;
        let mut mode_dec = BoolDecoder::resume(&data[self.modes.bytes.clone()], self.modes.state);
        let mut partitions: Vec<BoolDecoder> = self
            .tokens
            .iter()
            .map(|range| BoolDecoder::new(&data[range.clone()]))
            .collect();

        let refs = self.refs.clone();
        let mut mb = Macroblocks {
            refs: [0, 1, 2].map(|i| refs[i].as_deref().map(Reference::new)),
            quant: [0, 1, 2, 3].map(|segment| Factors::new(hs, segment)),
            six_taps: self.version == 0,
            full_pixel: self.version == 3,
            levels: &mut scratch.levels,
        };
        mb.levels.clear();
        let filter_limits = FilterLimits::new(hs, self.key);
        let modes = &mut scratch.modes;
        modes.start_frame(size.cols);
        scratch.above.clear();
        scratch.above.resize(size.cols, Context::default());
        for (plane, top) in scratch.top.iter_mut().enumerate() {
            // Section 12.2: above the frame everything is 127.
            top.clear();
            top.resize(1 + size.stride(plane) + 4, 127);
        }

        for row in 0..size.rows {
            let tokens = &mut partitions[row % self.tokens.len()];
            let mut pixels = self.writer.row();
            let mut left = Context::default();
            modes.start_row();
            scratch.filters.clear();
            if let Segments::Keep(map) = &self.segments {
                map.wait(row + 1)?;
            }
            for col in 0..size.cols {
                let at = row * size.cols + col;
                let segment = match &self.segments {
                    Segments::Keep(map) => map.get(at),
                    _ => 0,
                };
                let place = Place {
                    col,
                    row,
                    cols: size.cols,
                    rows: size.rows,
                };
                let header = modes.read(&mut mode_dec, hs, self.key, segment, place);
                if let Segments::Update(map) = &self.segments {
                    map.0.set(at, header.segment);
                }
                let has_y2 = header.kind.has_y2();
                let above = &mut scratch.above[col];
                let mut any = false;
                if header.skip {
                    // The context of Y2 is that of the last block there was.
                    for context in [&mut *above, &mut left] {
                        context[..8].fill(0);
                        if has_y2 {
                            context[8] = 0;
                        }
                    }
                } else {
                    let probs = &hs.entropy.coeff_probs;
                    any = mb.levels.read(tokens, probs, has_y2, above, &mut left);
                }
                mb.reconstruct::<S>(&mut pixels, &scratch.top, &header, modes, place)?;
                if mb.levels.coded != 0 {
                    mb.levels.clear();
                }
                let inside = any || !has_y2;
                scratch.filters.push((filter_limits.of(&header), inside));
            }
            if let Segments::Update(map) = &self.segments {
                map.0.publish(row + 1);
            }
            for (plane, top) in scratch.top.iter_mut().enumerate() {
                let (n, stride) = (mb_size(plane), size.stride(plane));
                let last = &pixels.planes[plane][(pixels.above + n - 1) * stride..];
                // Left of the frame everything is 129, and to the right the
                // last sample goes on.
                top[0] = 129;
                top[1..=stride].copy_from_slice(last);
                let end = top[stride];
                top[1 + stride..].fill(end);
            }
            if hs.loopfilter.level != 0 {
                filter_row::<S>(&mut pixels, &scratch.filters, hs.loopfilter.use_simple, row > 0);
            }
            self.writer.publish();
        }
        Ok(())
    }
}

#[inline(always)]
fn filter_row<S: Simd>(row: &mut Row, filters: &[(Limits, bool)], simple: bool, top: bool) {
    let strides = [0, 1].map(|plane| filters.len() * mb_size(plane));
    for (col, (limits, inside)) in filters.iter().enumerate() {
        if limits.level == 0 {
            continue;
        }
        let edges = (col > 0, top, *inside);
        let at = [0, 1].map(|plane| row.above * strides[plane] + col * mb_size(plane));
        let [y, u, v] = &mut row.planes;
        if simple {
            simple_macroblock::<S>(y, at[0], strides[0], edges, limits);
        } else {
            normal_macroblock::<S>([y, u, v], at, strides, edges, limits);
        }
    }
}

/// How to filter the macroblocks by their segment, reference frame and kind
/// (section 9.3, 9.6 and 15.1).
struct FilterLimits([[[Limits; 5]; 4]; 4]);

impl FilterLimits {
    fn new(hs: &HeaderState, key: bool) -> FilterLimits {
        let lf = &hs.loopfilter;
        let mut out = [[[Limits::default(); 5]; 4]; 4];
        for (segment, out) in out.iter_mut().enumerate() {
            let mut base = lf.level;
            if hs.segment.enabled {
                let level = hs.segment.lf_level[segment];
                base = if hs.segment.abs { level } else { base + level };
            }
            let base = base.clamp(0, 63);
            for (ref_frame, out) in out.iter_mut().enumerate() {
                for (kind, out) in out.iter_mut().enumerate() {
                    let mut level = base;
                    if lf.delta_enabled {
                        level += lf.ref_delta[ref_frame];
                        // The last kind is that of whole intra blocks.
                        level += lf.mode_delta.get(kind).unwrap_or(&0);
                    }
                    *out = Limits::new(level.clamp(0, 63), lf.sharpness, key);
                }
            }
        }
        FilterLimits(out)
    }

    #[inline(always)]
    fn of(&self, header: &Header) -> Limits {
        // In the order of the deltas in the frame header.
        let kind = match header.kind {
            Kind::Subblocks => 0,
            Kind::Zero => 1,
            Kind::Vector => 2,
            Kind::Split => 3,
            Kind::Intra(_) => 4,
        };
        self.0[header.segment as usize & 3][header.ref_frame as usize & 3][kind]
    }
}

/// Dequantisation factors of a segment (section 14.1), DC first.
struct Factors {
    y: [i16; 2],
    y2: [i16; 2],
    uv: [i16; 8],
}

impl Factors {
    fn new(hs: &HeaderState, segment: usize) -> Factors {
        let f = hs.quant.factors(&hs.segment, segment);
        let mut uv = [f.uv_ac as i16; 8];
        uv[0] = f.uv_dc as i16;
        Factors {
            y: [f.y1_dc as i16, f.y1_ac as i16],
            y2: [f.y2_dc as i16, f.y2_ac as i16],
            uv,
        }
    }
}

struct Macroblocks<'a> {
    refs: [Option<Reference<'a>>; 3],
    quant: [Factors; 4],
    six_taps: bool,
    full_pixel: bool,
    levels: &'a mut Levels,
}

impl Macroblocks<'_> {
    #[inline(always)]
    fn reconstruct<S: Simd>(
        &mut self,
        row: &mut Row,
        top: &[Vec<u8>; 3],
        header: &Header,
        modes: &Modes,
        place: Place,
    ) -> Result<()> {
        let strides = [0, 1].map(|plane| place.cols * mb_size(plane));
        let at = [0, 1].map(|plane| row.above * strides[plane] + place.col * mb_size(plane));
        let edges = (place.row > 0, place.col > 0);
        let dc = self.luma_dc(header);
        match header.kind {
            Kind::Subblocks => {
                let top = &top[0][16 * place.col..][..21];
                self.subblocks::<S>(row.planes[0], at[0], strides[0], top, edges.1, header, modes, &dc);
            }
            Kind::Intra(mode) => {
                predict_plane::<16>(mode, row.planes[0], at[0], strides[0], &top[0], place.col, edges);
                self.add_luma::<S>(row.planes[0], at[0], strides[0], header, &dc);
            }
            _ => {
                self.predict_inter::<S>(row, at, strides, header, modes, place)?;
                self.add_luma::<S>(row.planes[0], at[0], strides[0], header, &dc);
            }
        }
        for plane in 1..3 {
            let (pixels, top) = (&mut *row.planes[plane], &top[plane]);
            if header.ref_frame == 0 {
                predict_plane::<8>(header.uv_mode, pixels, at[1], strides[1], top, place.col, edges);
            }
            let first = if plane == 1 { U } else { V };
            self.add_chroma::<S>(pixels, at[1], strides[1], header, first);
        }
        Ok(())
    }

    /// The dequantised DC coefficients of the luma blocks, which may come from
    /// Y2 (section 14.2).
    #[inline(always)]
    fn luma_dc(&self, header: &Header) -> [i16; 16] {
        let l = &self.levels;
        let mut dc = [0; 16];
        if header.kind.has_y2() {
            if l.coded >> Y2 & 1 != 0 {
                let f = self.quant[header.segment as usize & 3].y2;
                let levels = &l.levels[Y2];
                if l.ac >> Y2 & 1 == 0 {
                    let only = dequantise(levels[0], f[0]) as i32;
                    return [((only + 3) >> 3) as i16; 16];
                }
                let mut coeff = levels.map(|level| dequantise(level, f[1]));
                coeff[0] = dequantise(levels[0], f[0]);
                dc = iwht4x4(&coeff);
            }
        } else if l.coded & 0xffff != 0 {
            let factor = self.quant[header.segment as usize & 3].y[0];
            for i in 0..16 {
                dc[i] = dequantise(l.levels[i][0], factor);
            }
        }
        dc
    }

    /// Whether all luma blocks fit the fast transform.
    #[inline(always)]
    fn luma_fits(&self, factor: i16, dc: &[i16; 16]) -> bool {
        let largest = dc.iter().fold(0, |most, dc| most.max(dc.unsigned_abs() as u32));
        fits(self.levels.sum[0], factor, largest)
    }

    /// Section 14.5 for a macroblock whose prediction is complete.
    #[inline(always)]
    fn add_luma<S: Simd>(
        &mut self,
        dst: &mut [u8],
        at: usize,
        stride: usize,
        header: &Header,
        dc: &[i16; 16],
    ) {
        let l = &mut *self.levels;
        if l.coded & (0xffff | 1 << Y2) == 0 {
            return;
        }
        let ac = l.ac & 0xffff;
        let factor = self.quant[header.segment as usize & 3].y[1];
        if ac != 0 && !self.luma_fits(factor, dc) {
            return self.add_wide_luma(dst, at, stride, factor, dc);
        }
        let l = &mut *self.levels;
        let mut factors = [factor; 8];
        factors[0] = 1;
        for i in (0..16).step_by(2) {
            let at = at + i / 4 * 4 * stride + i % 4 * 4;
            if ac >> i & 3 != 0 {
                l.levels[i][0] = dc[i];
                l.levels[i + 1][0] = dc[i + 1];
                // Blocks are cleared if they are coded.
                l.coded |= 3 << i;
                let pair = [&l.levels[i], &l.levels[i + 1]];
                add_pair::<S>(pair, &factors, dst, at, stride);
            } else if dc[i] | dc[i + 1] != 0 {
                add_dc_pair::<S>([dc[i], dc[i + 1]], dst, at, stride);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn add_wide_luma(
        &self,
        dst: &mut [u8],
        at: usize,
        stride: usize,
        factor: i16,
        dc: &[i16; 16],
    ) {
        for i in 0..16 {
            let at = at + i / 4 * 4 * stride + i % 4 * 4;
            add_wide(&self.wide(i, factor, dc[i]), dst, at, stride);
        }
    }

    fn wide(&self, block: usize, factor: i16, dc: i16) -> [i16; 16] {
        let levels = &self.levels.levels[block];
        let mut coeff = levels.map(|level| dequantise(level, factor));
        coeff[0] = dc;
        coeff
    }

    #[inline(always)]
    fn add_chroma<S: Simd>(
        &mut self,
        dst: &mut [u8],
        at: usize,
        stride: usize,
        header: &Header,
        first: usize,
    ) {
        let l = &*self.levels;
        if l.coded >> first & 15 == 0 {
            return;
        }
        let f = &self.quant[header.segment as usize & 3].uv;
        let fits = fits(l.sum[1], f[0].max(f[1]), 0);
        for i in [first, first + 2] {
            let at = at + (i - first) / 2 * 4 * stride;
            let dc = [0, 1].map(|k| dequantise(l.levels[i + k][0], f[0]));
            if l.ac >> i & 3 != 0 {
                if fits {
                    add_pair::<S>([&l.levels[i], &l.levels[i + 1]], f, dst, at, stride);
                } else {
                    for k in 0..2 {
                        add_wide(&self.wide(i + k, f[1], dc[k]), dst, at + 4 * k, stride);
                    }
                }
            } else if dc[0] | dc[1] != 0 {
                add_dc_pair::<S>(dc, dst, at, stride);
            }
        }
    }

    /// B_PRED (section 12.3), where each subblock needs those before it. `top`
    /// starts at the corner.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn subblocks<S: Simd>(
        &mut self,
        dst: &mut [u8],
        at: usize,
        stride: usize,
        top: &[u8],
        has_left: bool,
        header: &Header,
        modes: &Modes,
        dc: &[i16; 16],
    ) {
        let factor = self.quant[header.segment as usize & 3].y[1];
        let fits = self.luma_fits(factor, dc);
        let l = &mut *self.levels;
        let mut factors = [factor; 8];
        factors[0] = 1;
        for i in 0..16 {
            let (x, y) = (i % 4 * 4, i / 4 * 4);
            let at = at + y * stride + x;
            // The array E of section 12.3.
            let mut edge = [129u8; 13];
            if y == 0 {
                edge[4..].copy_from_slice(&top[x..x + 9]);
            } else {
                let above = at - stride;
                edge[5..9].copy_from_slice(&dst[above..above + 4]);
                if x == 12 {
                    // For all four rows these are from the macroblock above.
                    edge[9..].copy_from_slice(&top[17..21]);
                } else {
                    edge[9..].copy_from_slice(&dst[above + 4..above + 8]);
                }
            }
            if x > 0 || has_left {
                for k in 0..4 {
                    edge[3 - k] = dst[at + k * stride - 1];
                }
                if y > 0 {
                    edge[4] = dst[at - stride - 1];
                }
            }
            predict_subblock(modes.b_modes[i], &edge, &mut dst[at..], stride);
            if l.ac >> i & 1 != 0 {
                if fits {
                    l.levels[i][0] = dc[i];
                    add_block::<S>(&l.levels[i], &factors, dst, at, stride);
                } else {
                    let mut coeff = l.levels[i].map(|level| dequantise(level, factor));
                    coeff[0] = dc[i];
                    add_wide(&coeff, dst, at, stride);
                }
            } else if dc[i] != 0 {
                add_dc_block::<S>(dc[i], dst, at, stride);
            }
        }
    }

    /// Section 18.
    #[inline(always)]
    fn predict_inter<S: Simd>(
        &mut self,
        row: &mut Row,
        at: [usize; 2],
        strides: [usize; 2],
        header: &Header,
        modes: &Modes,
        place: Place,
    ) -> Result<()> {
        let (six_taps, full_pixel) = (self.six_taps, self.full_pixel);
        let reference = self.refs[header.ref_frame as usize - REF_LAST]
            .as_mut()
            .expect("checked before the frame is started");
        let mut predict = |plane: usize, x: usize, y: usize, size: usize, mv: Mv| -> Result<()> {
            let n = mb_size(plane);
            let block = Block {
                x: (place.col * n + x) as i32 + (mv.x >> 3),
                y: (place.row * n + y) as i32 + (mv.y >> 3),
                fraction: ((mv.x & 7) as u8, (mv.y & 7) as u8),
                size,
            };
            let lines = block.lines(reference.height(plane));
            let src = reference.plane(plane, lines)?;
            let (at, stride) = (at[plane.min(1)], strides[plane.min(1)]);
            let dst = &mut *row.planes[plane];
            inter::predict::<S>(src, block, six_taps, dst, at + y * stride + x, stride);
            Ok(())
        };
        if header.kind != Kind::Split {
            predict(0, 0, 0, 16, header.mv)?;
            let mv = chroma_mv(header.mv, full_pixel);
            predict(1, 0, 0, 8, mv)?;
            return predict(2, 0, 0, 8, mv);
        }
        for quarter in 0..4 {
            let (x, y) = (quarter % 2 * 2, quarter / 2 * 2);
            let first = 4 * y + x;
            if header.quarters {
                predict(0, 4 * x, 4 * y, 8, modes.mvs[first])?;
            } else {
                for i in 0..4 {
                    let (x, y) = (x + i % 2, y + i / 2);
                    predict(0, 4 * x, 4 * y, 4, modes.mvs[4 * y + x])?;
                }
            }
            let mv = chroma_split_mv(&modes.mvs, first, full_pixel);
            predict(1, 2 * x, 2 * y, 4, mv)?;
            predict(2, 2 * x, 2 * y, 4, mv)?;
        }
        Ok(())
    }
}

/// Intra prediction of a macroblock in one plane, except for B_PRED.
#[inline(always)]
fn predict_plane<const N: usize>(
    mode: u8,
    dst: &mut [u8],
    at: usize,
    stride: usize,
    top: &[u8],
    col: usize,
    edges: (bool, bool),
) {
    debug_assert!(mode != B_PRED);
    let mut left = [129; N];
    if edges.1 {
        for (y, left) in left.iter_mut().enumerate() {
            *left = dst[at + y * stride - 1];
        }
    }
    let top = &top[col * N..][..N + 1];
    let above: &[u8; N] = top[1..].try_into().unwrap();
    predict_block(mode, above, &left, top[0], edges, &mut dst[at..], stride);
}
