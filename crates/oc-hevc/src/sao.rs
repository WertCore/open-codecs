//! Sample adaptive offset (H.265 7.3.8.3 and 8.7.3).
//!
//! The syntax is read per coding tree block before its quadtree, and the
//! offsets are applied to the deblocked picture afterwards. Filtering always
//! reads the picture as it was before any offset was added. It works in place,
//! row by row, and keeps copies of the last two rows it has changed.

use crate::frame::Strip;
use crate::picture::{PicInfo, SliceParams};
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
}

/// Where the filter is in one plane, with the rows it needs to go on.
#[derive(Default)]
pub struct Progress<T> {
    /// Rows that are finished.
    pub done: usize,
    /// The last finished row and the current one without offsets.
    above: Vec<T>,
    here: Vec<T>,
    /// What to do with each coding tree block of the current row of them.
    blocks: Vec<Block>,
}

/// The offsets of one coding tree block, for the component being filtered.
#[derive(Clone, Copy)]
enum Block {
    None,
    Band { offsets: [i16; 4], first: u16 },
    Edge { offsets: [i16; 4], dx: isize, dy: isize, around: [[bool; 3]; 3] },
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

    /// Finishes the rows of the plane before `to`, which with the row after
    /// them have to be deblocked.
    pub fn filter<T: Sample>(&self, plane: &mut Strip<T>, state: &mut Progress<T>, to: usize) {
        let ctb_h = (1usize << self.log2_ctb) / self.sub_h;
        while state.done < to {
            let ctb_y = state.done / ctb_h;
            let end = ((ctb_y + 1) * ctb_h).min(to);
            self.filter_ctb_row(plane, state, ctb_y, end);
            state.done = end;
        }
    }

    /// Finishes the rows from `state.done` to `end`, which all belong to one
    /// row of coding tree blocks.
    fn filter_ctb_row<T: Sample>(
        &self,
        plane: &mut Strip<T>,
        state: &mut Progress<T>,
        ctb_y: usize,
        end: usize,
    ) {
        let ctb = 1usize << self.log2_ctb;
        let (ctb_w, ctb_h) = (ctb / self.sub_w, ctb / self.sub_h);
        let (width, height) = (plane.width(), plane.height());
        let wctb = width.div_ceil(ctb_w);
        let params = &self.params[ctb_y * wctb..][..wctb];
        let Progress { done, above, here, blocks } = state;
        above.resize(width, T::default());
        here.resize(width, T::default());
        if params.iter().all(|sao| sao.offset_type(self.component) == 0) {
            let last = plane.at(0, end - 1);
            above.copy_from_slice(&plane.data()[last..][..width]);
            return;
        }
        blocks.clear();
        blocks.extend((0..wctb).map(|x| self.block(&params[x], (x, ctb_y), (wctb, height.div_ceil(ctb_h)))));
        let (top, bottom) = (ctb_y * ctb_h, ((ctb_y + 1) * ctb_h).min(height));
        let max = (1i16 << self.bit_depth) - 1;
        for y in *done..end {
            let (at, next) = (plane.at(0, y), plane.at(0, y + 1));
            let (row, below) = plane.data_mut().split_at_mut(next);
            let row = &mut row[at..];
            here.copy_from_slice(row);
            for (x, block) in blocks.iter().enumerate() {
                let columns = x * ctb_w..((x + 1) * ctb_w).min(width);
                match *block {
                    Block::None => continue,
                    Block::Band { offsets, first } => band_row(
                        &mut row[columns.clone()],
                        &here[columns.clone()],
                        &offsets,
                        first,
                        self.bit_depth - 5,
                        max,
                    ),
                    Block::Edge { offsets, dx, dy, around } => {
                        // Which CTB row each neighbour is in, as an index
                        // into `around`.
                        let up = &around[(dy == 0 || y != top) as usize];
                        let down = &around[1 + (dy != 0 && y + 1 == bottom) as usize];
                        // Without a row below, `down` allows nothing.
                        let (above, below) = match dy {
                            0 => (&here[..], &here[..]),
                            _ => (&above[..], below.get(..width).unwrap_or(&here[..])),
                        };
                        edge_columns(row, here, above, below, columns.clone(), dx, up, down, &offsets, max);
                    }
                }
                if self.info.any_lossless {
                    self.restore_lossless(row, here, columns, y);
                }
            }
            std::mem::swap(here, above);
        }
    }

    /// Prepares the offsets of the CTB `at` in a picture of `size` of them.
    fn block(&self, sao: &SaoInfo, at: (usize, usize), size: (usize, usize)) -> Block {
        let offsets = sao.offsets[self.component].map(|v| v as i16);
        match sao.offset_type(self.component) {
            0 => return Block::None,
            2 => {}
            _ => {
                let first = sao.band_position[self.component] as u16;
                return Block::Band { offsets, first };
            }
        }
        // The second neighbour mirrors the first.
        let (dx, dy) = match sao.edge_class(self.component) {
            0 => (-1, 0),
            1 => (0, -1),
            2 => (-1, -1),
            _ => (1, -1),
        };
        // Whether the CTB at an offset of -1, 0 or 1 in each direction exists
        // and may be used.
        let usable = |x: usize, y: usize| {
            let (nx, ny) = ((at.0 + x).wrapping_sub(1), (at.1 + y).wrapping_sub(1));
            nx < size.0 && ny < size.1 && ((x, y) == (1, 1) || self.comparable(at, (nx, ny)))
        };
        let around = std::array::from_fn(|y| std::array::from_fn(|x| usable(x, y)));
        Block::Edge { offsets, dx, dy, around }
    }

    /// Puts back the samples of units that no in-loop filter may change
    /// (cu_transquant_bypass_flag and pcm_loop_filter_disabled_flag).
    fn restore_lossless<T: Sample>(
        &self,
        row: &mut [T],
        here: &[T],
        columns: std::ops::Range<usize>,
        y: usize,
    ) {
        let cells = self.info.index(0, y * self.sub_h);
        for x in columns {
            let i = cells + x * self.sub_w / 4;
            if self.info.bypass[i] != 0 || (self.keep_pcm && self.info.pcm[i] != 0) {
                row[x] = here[x];
            }
        }
    }
}

/// Edge offsets for the part of one row that lies in one CTB. `up` and `down`
/// tell for the CTBs left of it, at it and right of it whether the first and
/// the second neighbour may lie there.
#[allow(clippy::too_many_arguments)]
fn edge_columns<T: Sample>(
    row: &mut [T],
    here: &[T],
    above: &[T],
    below: &[T],
    columns: std::ops::Range<usize>,
    dx: isize,
    up: &[bool; 3],
    down: &[bool; 3],
    offsets: &[i16; 4],
    max: i16,
) {
    let allowed = |x: usize| {
        let column = |step: isize| {
            let x = x as isize + step;
            if x < columns.start as isize {
                0
            } else {
                1 + (x >= columns.end as isize) as usize
            }
        };
        up[column(dx)] && down[column(-dx)]
    };
    let mut apply = |from: usize, to: usize| {
        let shifted = |step: isize| (from as isize + step) as usize..(to as isize + step) as usize;
        let (a, b) = (&above[shifted(dx)], &below[shifted(-dx)]);
        edge_row(&mut row[from..to], &here[from..to], a, b, offsets, max);
    };
    // Only the first and the last column can differ from the others.
    let (mut first, mut last) = (columns.start, columns.end);
    if columns.len() > 2 && !allowed(first + 1) {
        // The middle has no usable neighbours, the corners may.
        for x in [first, last - 1] {
            if allowed(x) {
                apply(x, x + 1);
            }
        }
        return;
    }
    first += !allowed(first) as usize;
    last -= (last > first && !allowed(last - 1)) as usize;
    if first < last {
        apply(first, last);
    }
}

with_avx2! {
    /// Edge offsets of a row whose neighbours `a` and `b` are all usable. The
    /// signs of the two differences add up to the category (8.7.3.2).
    pub fn edge_row / edge_row_body / edge_row_avx2 <T: Sample> (
        dst: &mut [T],
        p: &[T],
        a: &[T],
        b: &[T],
        offsets: &[i16; 4],
        max: i16,
    )
}

#[inline(always)]
fn edge_row_body<T: Sample>(
    dst: &mut [T],
    p: &[T],
    a: &[T],
    b: &[T],
    offsets: &[i16; 4],
    max: i16,
) {
    let [o0, o1, o2, o3] = *offsets;
    for (((d, &p), &a), &b) in dst.iter_mut().zip(p).zip(a).zip(b) {
        // Samples have at most 12 bits here, so they compare as signed.
        let (p, a, b) = (p.wide() as i16, a.wide() as i16, b.wide() as i16);
        let sign = |n: i16| (p > n) as i16 - (p < n) as i16;
        let sum = sign(a) + sign(b);
        // Selections instead of a table look-up, which would not vectorise.
        let mut offset = 0;
        offset = if sum == -2 { o0 } else { offset };
        offset = if sum == -1 { o1 } else { offset };
        offset = if sum == 1 { o2 } else { offset };
        offset = if sum == 2 { o3 } else { offset };
        *d = T::narrow((p + offset).clamp(0, max) as u16);
    }
}

with_avx2! {
    /// Band offsets of a row: samples in the four bands from `first` on, which
    /// wrap around, get the offset of their band.
    pub fn band_row / band_row_body / band_row_avx2 <T: Sample> (
        dst: &mut [T],
        p: &[T],
        offsets: &[i16; 4],
        first: u16,
        shift: u32,
        max: i16,
    )
}

#[inline(always)]
fn band_row_body<T: Sample>(
    dst: &mut [T],
    p: &[T],
    offsets: &[i16; 4],
    first: u16,
    shift: u32,
    max: i16,
) {
    let [o0, o1, o2, o3] = *offsets;
    for (d, &p) in dst.iter_mut().zip(p) {
        let p = p.wide();
        let band = (p >> shift).wrapping_sub(first) & 31;
        let mut offset = 0;
        offset = if band == 0 { o0 } else { offset };
        offset = if band == 1 { o1 } else { offset };
        offset = if band == 2 { o2 } else { offset };
        offset = if band == 3 { o3 } else { offset };
        *d = T::narrow((p as i16 + offset).clamp(0, max) as u16);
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
