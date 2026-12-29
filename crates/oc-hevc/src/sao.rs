//! Sample adaptive offset (H.265 7.3.8.3 and 8.7.3).
//!
//! The syntax is read per coding tree block before its quadtree, and the
//! offsets are applied to the deblocked picture afterwards. Filtering always
//! reads the picture as it was before any offset was added, so it goes from
//! the picture being decoded to the finished frame, in rows of samples.

use crate::picture::{PicInfo, Plane, SliceParams};
use crate::simd::{with_avx2, Sample};

/// Sample adaptive offset parameters of one coding tree block.
#[derive(Clone, Copy, Default)]
pub struct SaoInfo {
    /// Offset type of each component, two bits per component.
    /// 0 disables the offset, 1 selects band offset, 2 edge offset.
    pub type_idx: u8,
    /// Edge offset class of each component, two bits per component.
    pub eo_class: u8,
    /// Offsets of the four classes of each component.
    pub offsets: [[i32; 4]; 3],
    /// First band of the band offset of each component.
    pub band_position: [u8; 3],
}

impl SaoInfo {
    pub fn offset_type(&self, c: usize) -> u8 {
        (self.type_idx >> (2 * c)) & 3
    }

    pub fn set_offset_type(&mut self, c: usize, value: u8) {
        let shift = 2 * c;
        self.type_idx = (self.type_idx & !(3 << shift)) | ((value & 3) << shift);
    }

    pub fn edge_class(&self, c: usize) -> u8 {
        (self.eo_class >> (2 * c)) & 3
    }

    pub fn set_edge_class(&mut self, c: usize, value: u8) {
        let shift = 2 * c;
        self.eo_class = (self.eo_class & !(3 << shift)) | ((value & 3) << shift);
    }
}

/// Everything the filter reads.
pub struct Input<'a> {
    /// Parameters of the coding tree blocks in raster order, and which of
    /// their components belongs to the plane being filtered.
    pub params: &'a [SaoInfo],
    pub component: usize,
    pub info: &'a PicInfo,
    pub slices: &'a [SliceParams],
    pub filter_across_tiles: bool,
    /// PCM blocks keep their samples (pcm_loop_filter_disabled_flag).
    pub keep_pcm: bool,
    pub log2_ctb: u32,
    /// Subsampling of the plane.
    pub sub_w: usize,
    pub sub_h: usize,
    pub bit_depth: u32,
    /// First row of the component that the source plane holds.
    pub first_row: usize,
}

impl Input<'_> {
    /// Whether a sample of CTB `at` may be compared with one of CTB `other`
    /// (8.7.3.2). Slices and tiles only change between CTBs, and of two slices
    /// the one decoded later decides.
    fn comparable(&self, at: (usize, usize), other: (usize, usize)) -> bool {
        let info = self.info;
        let id = |(x, y)| info.index_of_owner(x << self.log2_ctb, y << self.log2_ctb);
        let (a, b) = (id(at), id(other));
        let (sa, sb) = (info.slice_id[a], info.slice_id[b]);
        (sa == sb
            || self
                .slices
                .get(sa.max(sb) as usize)
                .is_some_and(|s| s.filter_across))
            && (self.filter_across_tiles || info.tile_id[a] == info.tile_id[b])
    }

    /// Writes the finished rows `rows` of the plane to `dst`, whose first row
    /// is `rows.start`. In `source` these rows and the one after them have to
    /// be deblocked.
    pub fn filter<T: Sample>(&self, source: &Plane, dst: &mut [T], rows: std::ops::Range<usize>) {
        let ctb_h = (1usize << self.log2_ctb) / self.sub_h;
        let mut y = rows.start;
        while y < rows.end {
            let ctb_y = y / ctb_h;
            let end = ((ctb_y + 1) * ctb_h).min(rows.end);
            let part = &mut dst[(y - rows.start) * source.width..(end - rows.start) * source.width];
            self.filter_ctb_row(source, part, ctb_y, y..end);
            y = end;
        }
    }

    fn filter_ctb_row<T: Sample>(
        &self,
        source: &Plane,
        dst: &mut [T],
        ctb_y: usize,
        rows: std::ops::Range<usize>,
    ) {
        let ctb = 1usize << self.log2_ctb;
        let (ctb_w, ctb_h) = (ctb / self.sub_w, ctb / self.sub_h);
        let width = source.width;
        let wctb = width.div_ceil(ctb_w);
        let params = &self.params[ctb_y * wctb..][..wctb];
        // A row of one block is computed in 16 bits and stored from there.
        let mut line = [0u16; 64];
        // Neighbours without an offset are copied together.
        let mut plain = 0;
        for ctb_x in 0..=wctb {
            let filtered = params
                .get(ctb_x)
                .filter(|sao| sao.offset_type(self.component) != 0);
            if filtered.is_none() && ctb_x < wctb {
                continue;
            }
            let (from, to) = (plain * ctb_w, (ctb_x * ctb_w).min(width));
            if from < to {
                for (y, row) in rows.clone().zip(dst.chunks_exact_mut(width)) {
                    store(
                        &mut row[from..to],
                        &source.data[(y - self.first_row) * width..][from..to],
                    );
                }
            }
            plain = ctb_x + 1;
            let Some(sao) = filtered else { continue };
            let columns = ctb_x * ctb_w..((ctb_x + 1) * ctb_w).min(width);
            if sao.offset_type(self.component) == 2 {
                self.edge(
                    source,
                    dst,
                    (ctb_x, ctb_y),
                    columns.clone(),
                    rows.clone(),
                    ctb_h,
                    sao,
                );
            } else {
                let offsets = sao.offsets[self.component].map(|v| v as i16);
                let first = sao.band_position[self.component] as u16;
                let shift = self.bit_depth - 5;
                let max = (1i16 << self.bit_depth) - 1;
                for (y, row) in rows.clone().zip(dst.chunks_exact_mut(width)) {
                    let p = &source.data[(y - self.first_row) * width..][columns.clone()];
                    let out = &mut line[..columns.len()];
                    band_row(out, p, &offsets, first, shift, max);
                    store(&mut row[columns.clone()], out);
                }
            }
            if self.info.any_lossless {
                self.restore_lossless(source, dst, columns, rows.clone());
            }
        }
    }

    /// Edge offsets for the part of one CTB that lies in `rows`.
    #[allow(clippy::too_many_arguments)]
    fn edge<T: Sample>(
        &self,
        source: &Plane,
        dst: &mut [T],
        (ctb_x, ctb_y): (usize, usize),
        columns: std::ops::Range<usize>,
        rows: std::ops::Range<usize>,
        ctb_h: usize,
        sao: &SaoInfo,
    ) {
        let (width, height) = (source.width, source.height);
        let offsets = sao.offsets[self.component].map(|v| v as i16);
        let max = (1i16 << self.bit_depth) - 1;
        // The second neighbour mirrors the first.
        let (dx, dy): (isize, isize) = match sao.edge_class(self.component) {
            0 => (-1, 0),
            1 => (0, -1),
            2 => (-1, -1),
            _ => (1, -1),
        };
        let ctb_w = (1usize << self.log2_ctb) / self.sub_w;
        // Whether the CTB at an offset of -1, 0 or 1 in each direction exists
        // and may be used.
        let usable = |ox: isize, oy: isize| -> bool {
            let (nx, ny) = (ctb_x as isize + ox, ctb_y as isize + oy);
            nx >= 0
                && ny >= 0
                && (nx as usize) * ctb_w < width
                && (ny as usize) * ctb_h < height
                && ((ox, oy) == (0, 0)
                    || self.comparable((ctb_x, ctb_y), (nx as usize, ny as usize)))
        };
        let around: [[bool; 3]; 3] = std::array::from_fn(|y| {
            std::array::from_fn(|x| usable(x as isize - 1, y as isize - 1))
        });
        let (top, bottom) = (ctb_y * ctb_h, ((ctb_y + 1) * ctb_h).min(height));
        for (y, row) in rows.clone().zip(dst.chunks_exact_mut(width)) {
            let line = |at: usize| &source.data[(at - self.first_row) * width..][..width];
            let here = line(y);
            // Which CTB row each neighbour is in, as an index into `around`.
            let above = if dy != 0 && y == top { 0 } else { 1 };
            let below = if dy != 0 && y + 1 == bottom { 2 } else { 1 };
            let allowed = |x: usize| {
                let column = |step: isize| {
                    let x = x as isize + step;
                    if x < columns.start as isize {
                        0
                    } else {
                        1 + (x >= columns.end as isize) as usize
                    }
                };
                around[above][column(dx)] && around[below][column(-dx)]
            };
            let mut buffer = [0u16; 64];
            let out = &mut buffer[..columns.len()];
            out.copy_from_slice(&here[columns.clone()]);
            // Only the first and the last column can differ from the others.
            let (mut first, mut last) = (columns.start, columns.end);
            let inner = columns.len() <= 2 || allowed(columns.start + 1);
            if !inner || !allowed(first) {
                first += 1;
            }
            if last > first && (!inner || !allowed(last - 1)) {
                last -= 1;
            }
            let (up, down) = if dy == 0 {
                (here, here)
            } else {
                (
                    line(y.saturating_sub(1).max(self.first_row)),
                    line((y + 1).min(height - 1)),
                )
            };
            let mut apply = |from: usize, to: usize| {
                let shifted =
                    |step: isize| (from as isize + step) as usize..(to as isize + step) as usize;
                edge_row(
                    &mut out[from - columns.start..to - columns.start],
                    &here[from..to],
                    &up[shifted(dx)],
                    &down[shifted(-dx)],
                    &offsets,
                    max,
                );
            };
            if inner {
                if first < last {
                    apply(first, last);
                }
            } else {
                // The middle has no usable neighbours, the corners may.
                for x in [columns.start, columns.end - 1] {
                    if allowed(x) {
                        apply(x, x + 1);
                    }
                }
            }
            store(&mut row[columns.clone()], out);
        }
    }

    /// Puts back the samples of units that no in-loop filter may change
    /// (cu_transquant_bypass_flag and pcm_loop_filter_disabled_flag).
    fn restore_lossless<T: Sample>(
        &self,
        source: &Plane,
        dst: &mut [T],
        columns: std::ops::Range<usize>,
        rows: std::ops::Range<usize>,
    ) {
        for (y, row) in rows.zip(dst.chunks_exact_mut(source.width)) {
            let cells = self.info.index(0, y * self.sub_h);
            for x in columns.clone() {
                let i = cells + x * self.sub_w / 4;
                if self.info.bypass[i] != 0 || (self.keep_pcm && self.info.pcm[i] != 0) {
                    row[x] = T::narrow(source.data[(y - self.first_row) * source.width + x]);
                }
            }
        }
    }
}

/// Stores finished samples in the type of the frame.
pub fn store<T: Sample>(dst: &mut [T], src: &[u16]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = T::narrow(s);
    }
}

with_avx2! {
    /// Edge offsets of a row whose neighbours `a` and `b` are all usable. The
    /// signs of the two differences add up to the category (8.7.3.2).
    pub fn edge_row / edge_row_body / edge_row_avx2 (
        dst: &mut [u16],
        p: &[u16],
        a: &[u16],
        b: &[u16],
        offsets: &[i16; 4],
        max: i16,
    )
}

#[inline(always)]
fn edge_row_body(dst: &mut [u16], p: &[u16], a: &[u16], b: &[u16], offsets: &[i16; 4], max: i16) {
    let [o0, o1, o2, o3] = *offsets;
    for (((d, &p), &a), &b) in dst.iter_mut().zip(p).zip(a).zip(b) {
        // Samples have at most 12 bits here, so they compare as signed.
        let (p, a, b) = (p as i16, a as i16, b as i16);
        let sign = |n: i16| (p > n) as i16 - (p < n) as i16;
        let sum = sign(a) + sign(b);
        // Selections instead of a table look-up, which would not vectorise.
        let mut offset = 0;
        offset = if sum == -2 { o0 } else { offset };
        offset = if sum == -1 { o1 } else { offset };
        offset = if sum == 1 { o2 } else { offset };
        offset = if sum == 2 { o3 } else { offset };
        *d = (p + offset).clamp(0, max) as u16;
    }
}

with_avx2! {
    /// Band offsets of a row: samples in the four bands from `first` on, which
    /// wrap around, get the offset of their band.
    pub fn band_row / band_row_body / band_row_avx2 (
        dst: &mut [u16],
        p: &[u16],
        offsets: &[i16; 4],
        first: u16,
        shift: u32,
        max: i16,
    )
}

#[inline(always)]
fn band_row_body(dst: &mut [u16], p: &[u16], offsets: &[i16; 4], first: u16, shift: u32, max: i16) {
    let [o0, o1, o2, o3] = *offsets;
    for (d, &p) in dst.iter_mut().zip(p) {
        let band = (p >> shift).wrapping_sub(first) & 31;
        let mut offset = 0;
        offset = if band == 0 { o0 } else { offset };
        offset = if band == 1 { o1 } else { offset };
        offset = if band == 2 { o2 } else { offset };
        offset = if band == 3 { o3 } else { offset };
        *d = (p as i16 + offset).clamp(0, max) as u16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples(len: usize, seed: &mut u32, max: u16) -> Vec<u16> {
        let mut next = || {
            *seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            *seed >> 16
        };
        // Few distinct values, so that all three signs occur.
        (0..len)
            .map(|_| [0, 1, max / 2, max - 1, max][next() as usize % 5])
            .collect()
    }

    #[test]
    fn edge_rows_match_the_definition() {
        let mut seed = 1;
        for (max, offsets) in [(255, [7, 3, -2, -7]), (4095, [31, 1, -1, -31])] {
            for len in [1, 7, 16, 33, 64] {
                let [p, a, b] = [0; 3].map(|_| samples(len, &mut seed, max));
                let mut got = vec![0; len];
                edge_row(&mut got, &p, &a, &b, &offsets, max as i16);
                for i in 0..len {
                    let sign = |n: u16| (p[i] as i32 - n as i32).signum();
                    let offset = match sign(a[i]) + sign(b[i]) {
                        -2 => offsets[0],
                        -1 => offsets[1],
                        1 => offsets[2],
                        2 => offsets[3],
                        _ => 0,
                    };
                    let want = (p[i] as i32 + offset as i32).clamp(0, max as i32);
                    assert_eq!(got[i] as i32, want, "len {len} at {i}");
                }
            }
        }
    }

    #[test]
    fn bands_wrap_around() {
        let p: Vec<u16> = (0..1024).collect();
        let mut got = vec![0; 1024];
        // Bands 30, 31, 0 and 1 of 10-bit samples.
        band_row(&mut got, &p, &[5, -6, 7, -8], 30, 5, 1023);
        for (p, got) in p.iter().zip(got) {
            let offset = match p >> 5 {
                30 => 5,
                31 => -6,
                0 => 7,
                1 => -8,
                _ => 0,
            };
            assert_eq!(got as i32, (*p as i32 + offset).clamp(0, 1023));
        }
    }
}
