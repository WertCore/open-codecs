//! Sample adaptive offset (H.265 7.3.8.3 and 8.7.3).
//!
//! The syntax is read per coding tree block before its quadtree, and the
//! offsets are applied to the deblocked picture afterwards. Filtering always
//! reads the picture as it was before any offset was added, so a copy of the
//! deblocked planes is kept as the input.

use crate::picture::{PicInfo, Picture, SliceParams};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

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

#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_available() -> bool {
    std::is_x86_feature_detected!("avx2")
}

/// Edge offsets for as many whole groups of 16 samples as fit; returns how
/// many samples that was. Samples of up to 15 bits compare as signed.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn edge_row_avx2(
    dst: &mut [u16],
    p: &[u16],
    a: &[u16],
    b: &[u16],
    table: &[i32; 5],
    max: i32,
) -> usize {
    let n = dst.len() / 16 * 16;
    assert!(p.len() >= n && a.len() >= n && b.len() >= n);
    // Table entries by index 0 to 4; both bytes of a 16-bit offset are looked
    // up with one shuffle whose control holds the pair of byte positions.
    let mut bytes = [0i8; 16];
    for (k, &offset) in table.iter().enumerate() {
        let [lo, hi] = (offset as i16).to_le_bytes();
        bytes[2 * k] = lo as i8;
        bytes[2 * k + 1] = hi as i8;
    }
    let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(bytes.as_ptr() as *const __m128i));
    let two = _mm256_set1_epi16(2);
    let pair = _mm256_set1_epi16(0x0202);
    let high = _mm256_set1_epi16(0x0100);
    let limit = _mm256_set1_epi16(max as i16);
    for i in (0..n).step_by(16) {
        // SAFETY: i + 16 <= n, which is within all four slices.
        let load = |s: &[u16]| _mm256_loadu_si256(s.as_ptr().add(i) as *const __m256i);
        let (vp, va, vb) = (load(p), load(a), load(b));
        // cmpgt is -1 for true, so this order gives sign(p - neighbour).
        let sign = |n: __m256i| _mm256_sub_epi16(_mm256_cmpgt_epi16(n, vp), _mm256_cmpgt_epi16(vp, n));
        let index = _mm256_add_epi16(_mm256_add_epi16(sign(va), sign(vb)), two);
        let control = _mm256_add_epi16(_mm256_mullo_epi16(index, pair), high);
        let sum = _mm256_add_epi16(vp, _mm256_shuffle_epi8(lut, control));
        let out = _mm256_min_epi16(_mm256_max_epi16(sum, _mm256_setzero_si256()), limit);
        _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, out);
    }
    n
}

/// Applies one component of SAO to a contiguous group of CTB rows.
///
/// `source` is the deblocked plane shared immutably by every worker; `dst`
/// is this worker's exclusive row range of the same plane. SAO always reads
/// the deblocked input, never a sample already offset by another CTB, so the
/// source planes can be shared without synchronization.
#[allow(clippy::too_many_arguments)]
fn apply_band(
    infos: &[SaoInfo],
    c: usize,
    ctb_row: (usize, usize),
    wctb: usize,
    ctb: usize,
    sub_w: usize,
    sub_h: usize,
    bit_depth: u32,
    max: i32,
    source: &crate::picture::Plane,
    dst: &mut [u16],
    dst_y0: usize,
    bypass: &[u8],
    info: &PicInfo,
    slices: &[SliceParams],
    filter_across_tiles: bool,
    use_simd: bool,
) {
    // Chroma CTBs cover ctb / SubWidthC by ctb / SubHeightC samples.
    let (sx, sy) = if c == 0 { (1, 1) } else { (sub_w, sub_h) };
    let (cs_x, cs_y) = (ctb / sx, ctb / sy);
    let pw = source.width;
    let ph = source.height;
    let width4 = info.width4;
    let bypass_at = |x: usize, y: usize| -> bool { bypass[(y / 4) * width4 + x / 4] != 0 };
    let any_bypass = bypass.iter().any(|&b| b != 0);
    // Whether a sample of CTB `at` may be compared with one of CTB `other`
    // (8.7.3.2). Slices and tiles only change between CTBs, and of two slices
    // the one decoded later decides.
    let cell = ctb / 4;
    let comparable = |at: (usize, usize), other: (usize, usize)| -> bool {
        let id = |(x, y): (usize, usize)| y * cell * width4 + x * cell;
        let (a, b) = (id(at), id(other));
        let (sa, sb) = (info.slice_id[a], info.slice_id[b]);
        (sa == sb || slices.get(sa.max(sb) as usize).is_some_and(|s| s.filter_across))
            && (filter_across_tiles || info.tile_id[a] == info.tile_id[b])
    };
    for ctb_y in ctb_row.0..ctb_row.1 {
        for ctb_x in 0..wctb {
            let addr = ctb_y * wctb + ctb_x;
            if addr >= infos.len() {
                continue;
            }
            let sao = infos[addr];
            let ty = sao.offset_type(c);
            if ty == 0 {
                continue;
            }
            let x0 = ctb_x * cs_x;
            let y0 = ctb_y * cs_y;
            if x0 >= pw || y0 >= ph {
                continue;
            }
            let cw = cs_x.min(pw - x0);
            let ch = cs_y.min(ph - y0);
            if ty == 2 {
                // Edge offset compares the sample with two neighbours.
                let (h, v): ([isize; 2], [isize; 2]) = match sao.edge_class(c) {
                    0 => ([-1, 1], [0, 0]),
                    1 => ([0, 0], [-1, 1]),
                    2 => ([-1, 1], [-1, 1]),
                    _ => ([1, -1], [-1, 1]),
                };
                let table = [
                    sao.offsets[c][0],
                    sao.offsets[c][1],
                    0,
                    sao.offsets[c][2],
                    sao.offsets[c][3],
                ];
                // Rows and columns whose neighbour lies in a CTB that may not
                // be used, or outside the picture, are left alone.
                let hctb = info.height4.div_ceil(cell);
                let mut allowed = [[true; 3]; 3];
                for (dy, row) in allowed.iter_mut().enumerate() {
                    for (dx, ok) in row.iter_mut().enumerate() {
                        let (nx, ny) = (ctb_x + dx, ctb_y + dy);
                        *ok = nx > 0
                            && ny > 0
                            && nx <= wctb
                            && ny <= hctb
                            && comparable((ctb_x, ctb_y), (nx - 1, ny - 1));
                    }
                }
                let usable = |i: usize, j: usize| {
                    (0..2).all(|k| {
                        let (x, y) = (i as isize + h[k], j as isize + v[k]);
                        let side = |p: isize, size: usize| {
                            if p < 0 {
                                0
                            } else {
                                1 + (p >= size as isize) as usize
                            }
                        };
                        allowed[side(y, ch)][side(x, cw)]
                    })
                };
                for j in 0..ch {
                    let y = y0 + j;
                    // Only the first and last column can differ from the rest.
                    let mut first = 0;
                    let mut last = cw;
                    if !usable(0, j) {
                        first = 1;
                    }
                    if cw > 1 && !usable(cw - 1, j) {
                        last = cw - 1;
                    }
                    if first >= last || (cw > 2 && !usable(1, j)) {
                        // The middle is unusable; the corners may still be.
                        first = 0;
                        last = 0;
                        for i in [0, cw - 1] {
                            if usable(i, j) {
                                let at = y * pw + x0 + i;
                                let near = |k: usize| {
                                    source.data[(at as isize + v[k] * pw as isize + h[k]) as usize]
                                };
                                dst[(y - dst_y0) * pw + x0 + i] =
                                    edge_sample(source.data[at], near(0), near(1), &table, max);
                            }
                        }
                    }
                    let n = last - first;
                    if n > 0 {
                        let at = y * pw + x0 + first;
                        let row = |k: usize| {
                            let from = (at as isize + v[k] * pw as isize + h[k]) as usize;
                            &source.data[from..from + n]
                        };
                        let to = (y - dst_y0) * pw + x0 + first;
                        edge_row(
                            &mut dst[to..to + n],
                            &source.data[at..at + n],
                            row(0),
                            row(1),
                            &table,
                            max,
                            use_simd,
                        );
                    }
                }
            } else {
                // Band offset shifts samples that fall into four bands.
                let shift = bit_depth.saturating_sub(5);
                let first = sao.band_position[c] as usize;
                let mut band_table = [0i32; 32];
                for k in 0..4 {
                    band_table[(k + first) & 31] = k as i32 + 1;
                }
                let offsets: [i32; 32] = std::array::from_fn(|band| match band_table[band] {
                    0 => 0,
                    k => sao.offsets[c][k as usize - 1],
                });
                for y in y0..y0 + ch {
                    let from = y * pw + x0;
                    let to = (y - dst_y0) * pw + x0;
                    for (d, &p) in dst[to..to + cw].iter_mut().zip(&source.data[from..from + cw]) {
                        let band = (p >> shift) as usize & 31;
                        *d = (p as i32 + offsets[band]).clamp(0, max) as u16;
                    }
                }
            }
            // Lossless units keep their samples (pcm_loop_filter and
            // cu_transquant_bypass_flag, 8.7.3.2).
            if any_bypass {
                for y in y0..y0 + ch {
                    for x in x0..x0 + cw {
                        if bypass_at(x * sx, y * sy) {
                            dst[(y - dst_y0) * pw + x] = source.data[y * pw + x];
                        }
                    }
                }
            }
        }
    }
}

/// The edge offset of one sample, from the signs of its differences with two
/// neighbours (8.7.3.2).
#[inline(always)]
fn edge_sample(p: u16, a: u16, b: u16, table: &[i32; 5], max: i32) -> u16 {
    let sign = |n: u16| (p > n) as i32 - (p < n) as i32;
    (p as i32 + table[(sign(a) + sign(b) + 2) as usize]).clamp(0, max) as u16
}

/// [`edge_sample`] over a row whose neighbours are all usable.
fn edge_row(
    dst: &mut [u16],
    p: &[u16],
    a: &[u16],
    b: &[u16],
    table: &[i32; 5],
    max: i32,
    use_simd: bool,
) {
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if use_simd {
        // SAFETY: the caller checked for AVX2.
        done = unsafe { edge_row_avx2(dst, p, a, b, table, max) };
    }
    let _ = use_simd;
    for i in done..dst.len() {
        dst[i] = edge_sample(p[i], a[i], b[i], table, max);
    }
}

/// Applies the sample adaptive offset to every coding tree block of a picture.
///
/// `infos` holds one entry per coding tree block in raster scan order, and
/// `log2_ctb` is the size of a coding tree block in luma samples. CTB rows are
/// split into worker groups; every worker reads the same deblocked snapshot
/// and writes only its own rows of the destination planes.
#[allow(clippy::too_many_arguments)]
pub fn apply(
    pic: &mut Picture,
    infos: &[SaoInfo],
    log2_ctb: u32,
    filter_across_tiles: bool,
    only: Option<usize>,
    info_override: Option<&crate::picture::PicInfo>,
) {
    let ctb = 1usize << log2_ctb;
    let width = pic.width;
    let height = pic.height;
    let wctb = width.div_ceil(ctb);
    let hctb = height.div_ceil(ctb);
    let bit_depth = pic.bit_depth;
    let max = (1i32 << bit_depth) - 1;
    let info_ref = info_override.unwrap_or(&pic.info);
    let bypass = &info_ref.bypass;
    let slices = &pic.slices;
    // Components no CTB filters are neither copied nor visited.
    let active: [bool; 3] = std::array::from_fn(|c| {
        only.map_or(true, |o| o == c) && infos.iter().any(|sao| sao.offset_type(c) != 0)
    });
    if active == [false; 3] {
        return;
    }
    let (sub_w, sub_h) = (pic.sub_w, pic.sub_h);
    // Keep the scalar path when tracing individual samples so Plane::set can
    // report them; release builds compile watch_target() to None.
    #[cfg(target_arch = "x86_64")]
    let use_simd = avx2_available() && crate::trace::watch_target().is_none();
    #[cfg(not(target_arch = "x86_64"))]
    let use_simd = false;
    // Input of the filter: the picture as it stands after deblocking.
    let input: [Option<crate::picture::Plane>; 3] =
        std::array::from_fn(|c| active[c].then(|| pic.plane(c).clone()));
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16);
    let per = hctb.div_ceil(workers).max(1);
    let groups = hctb.div_ceil(per).max(1);
    let bands: Vec<(usize, usize)> = (0..groups)
        .map(|g| (g * per, ((g + 1) * per).min(hctb)))
        .collect();
    let y_ranges: Vec<_> = bands
        .iter()
        .map(|&(a, b)| (a * ctb, (b * ctb).min(pic.y.height)))
        .collect();
    let c_ranges: Vec<_> = bands
        .iter()
        .map(|&(a, b)| (a * (ctb / sub_h), (b * (ctb / sub_h)).min(pic.u.height)))
        .collect();
    let y_chunks = crate::picture::split_rows(&mut pic.y.data, pic.y.width, &y_ranges);
    let u_chunks = crate::picture::split_rows(&mut pic.u.data, pic.u.width, &c_ranges);
    let v_chunks = crate::picture::split_rows(&mut pic.v.data, pic.v.width, &c_ranges);
    let info: &PicInfo = info_override.unwrap_or(&pic.info);
    let filter = |band: (usize, usize), planes: [(&mut [u16], usize); 3]| {
        for (c, (dst, dst_y0)) in planes.into_iter().enumerate() {
            let Some(source) = &input[c] else {
                continue;
            };
            apply_band(
                infos, c, band, wctb, ctb, sub_w, sub_h, bit_depth, max, source, dst, dst_y0,
                bypass, info, slices, filter_across_tiles, use_simd,
            );
        }
    };
    let filter = &filter;
    std::thread::scope(|scope| {
        let chunks = y_chunks.into_iter().zip(u_chunks).zip(v_chunks);
        for (g, (&band, ((y, u), v))) in bands.iter().zip(chunks).enumerate() {
            let planes = [(y, y_ranges[g].0), (u, c_ranges[g].0), (v, c_ranges[g].0)];
            if groups == 1 {
                filter(band, planes);
            } else {
                scope.spawn(move || filter(band, planes));
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition of 8.7.3.2, one sample at a time.
    fn edge_reference(p: u16, a: u16, b: u16, table: &[i32; 5], max: i32) -> u16 {
        let sign = |v: i32| v.signum();
        let index = 2 + sign(p as i32 - a as i32) + sign(p as i32 - b as i32);
        (p as i32 + table[index as usize]).clamp(0, max) as u16
    }

    #[test]
    fn edge_rows_match_the_definition() {
        let mut seed = 1u32;
        let mut next = |range: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 16) % range
        };
        for (max, table) in [(255, [7, 3, 0, -2, -7]), (4095, [31, 1, 0, -1, -31])] {
            for len in [1usize, 15, 16, 17, 64] {
                // Neighbouring values, so that all three signs occur.
                let mut row = || -> Vec<u16> {
                    (0..len).map(|_| [0, 1, 2, max as u16 - 1, max as u16][next(5) as usize]).collect()
                };
                let (p, a, b) = (row(), row(), row());
                let want: Vec<u16> =
                    (0..len).map(|i| edge_reference(p[i], a[i], b[i], &table, max)).collect();
                #[cfg(target_arch = "x86_64")]
                let modes = [false, avx2_available()];
                #[cfg(not(target_arch = "x86_64"))]
                let modes = [false];
                for simd in modes {
                    let mut dst = vec![0; len];
                    edge_row(&mut dst, &p, &a, &b, &table, max, simd);
                    assert_eq!(dst, want, "len {len} simd {simd}");
                }
            }
        }
    }
}
