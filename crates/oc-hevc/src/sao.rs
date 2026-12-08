//! Sample adaptive offset (H.265 7.3.8.3 and 8.7.3).
//!
//! The syntax is read per coding tree block before its quadtree, and the
//! offsets are applied to the deblocked picture afterwards. Filtering always
//! reads the picture as it was before any offset was added, so a copy of the
//! deblocked planes is kept as the input.

use crate::picture::Picture;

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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn band_chunk_avx2(
    source: &[u16],
    dst: &mut [u16],
    src_base: usize,
    dst_base: usize,
    shift: i32,
    first: usize,
    offsets: &[i32; 4],
    max: i32,
    bypass: &[bool; 16],
) {
    let vp = _mm256_loadu_si256(source.as_ptr().add(src_base) as *const __m256i);
    let bands = _mm256_and_si256(
        _mm256_sra_epi16(vp, _mm_cvtsi32_si128(shift)),
        _mm256_set1_epi16(31),
    );
    let mut result = vp;
    for k in 0..4 {
        if offsets[k] == 0 {
            continue;
        }
        let target = _mm256_set1_epi16(((k + first) & 31) as i16);
        let mask = _mm256_cmpeq_epi16(bands, target);
        let add = _mm256_and_si256(mask, _mm256_set1_epi16(offsets[k] as i16));
        result = _mm256_add_epi16(result, add);
    }
    let zero = _mm256_set1_epi16(0);
    let limit = _mm256_set1_epi16(max as i16);
    result = _mm256_min_epi16(_mm256_max_epi16(result, zero), limit);

    let mut blend = [0i16; 16];
    for (i, flag) in bypass.iter().enumerate() {
        blend[i] = if *flag { 0 } else { -1 };
    }
    let mask = _mm256_loadu_si256(blend.as_ptr() as *const __m256i);
    result = _mm256_blendv_epi8(vp, result, mask);
    _mm256_storeu_si256(dst.as_mut_ptr().add(dst_base) as *mut __m256i, result);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn edge_chunk_avx2(
    dst: &mut [u16],
    base: usize,
    p: [i16; 16],
    a: [i16; 16],
    b: [i16; 16],
    valid: [bool; 16],
    bypass: [bool; 16],
    table: &[i32; 5],
    max: i32,
) {
    let vp = _mm256_loadu_si256(p.as_ptr() as *const __m256i);
    let va = _mm256_loadu_si256(a.as_ptr() as *const __m256i);
    let vb = _mm256_loadu_si256(b.as_ptr() as *const __m256i);
    // cmpgt returns all ones or zero; subtracting the two comparisons gives
    // the same -1 / 0 / +1 sign function as the scalar path.
    // cmpgt yields -1 for true, so subtract in the opposite order to obtain
    // sign(p - neighbour) = +1 / 0 / -1.
    let s1 = _mm256_sub_epi16(
        _mm256_cmpgt_epi16(va, vp),
        _mm256_cmpgt_epi16(vp, va),
    );
    let s2 = _mm256_sub_epi16(
        _mm256_cmpgt_epi16(vb, vp),
        _mm256_cmpgt_epi16(vp, vb),
    );
    let idx = _mm256_add_epi16(_mm256_add_epi16(s1, s2), _mm256_set1_epi16(2));
    let mut result = vp;
    for n in 0..5 {
        if table[n] == 0 {
            continue;
        }
        let mask = _mm256_cmpeq_epi16(idx, _mm256_set1_epi16(n as i16));
        let add = _mm256_and_si256(mask, _mm256_set1_epi16(table[n] as i16));
        result = _mm256_add_epi16(result, add);
    }
    let zero = _mm256_set1_epi16(0);
    let limit = _mm256_set1_epi16(max as i16);
    result = _mm256_min_epi16(_mm256_max_epi16(result, zero), limit);

    let mut blend = [0i16; 16];
    for i in 0..16 {
        blend[i] = if valid[i] && !bypass[i] { -1 } else { 0 };
    }
    let mask = _mm256_loadu_si256(blend.as_ptr() as *const __m256i);
    result = _mm256_blendv_epi8(vp, result, mask);
    _mm256_storeu_si256(dst.as_mut_ptr().add(base) as *mut __m256i, result);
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
    slice_id: &[u32],
    width4: usize,
    filter_across_slices: bool,
    use_simd: bool,
) {
    // Chroma CTBs cover ctb / SubWidthC by ctb / SubHeightC samples.
    let (sx, sy) = if c == 0 { (1, 1) } else { (sub_w, sub_h) };
    let (cs_x, cs_y) = (ctb / sx, ctb / sy);
    let pw = source.width;
    let ph = source.height;
    let bypass_at = |x: usize, y: usize| -> bool { bypass[(y / 4) * width4 + x / 4] != 0 };
    let slice_at = |x: usize, y: usize| -> u32 { slice_id[(y / 4) * width4 + x / 4] };
    let put = |d: &mut [u16], x: usize, y: usize, v: u16| {
        d[(y - dst_y0) * pw + x] = v;
    };
    for ctb_y in ctb_row.0..ctb_row.1 {
        for ctb_x in 0..wctb {
            let addr = ctb_y * wctb + ctb_x;
            if addr >= infos.len() {
                continue;
            }
            let info = infos[addr];
            let ty = info.offset_type(c);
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
                let (h, v): ([isize; 2], [isize; 2]) = match info.edge_class(c) {
                    0 => ([-1, 1], [0, 0]),
                    1 => ([0, 0], [-1, 1]),
                    2 => ([-1, 1], [-1, 1]),
                    _ => ([1, -1], [-1, 1]),
                };
                let table = [
                    info.offsets[c][0],
                    info.offsets[c][1],
                    0,
                    info.offsets[c][2],
                    info.offsets[c][3],
                ];
                for j in 0..ch {
                    let y = y0 + j;
                    let mut i = 0usize;
                    while i < cw {
                        #[cfg(target_arch = "x86_64")]
                        if use_simd && i + 16 <= cw {
                            let mut pv = [0i16; 16];
                            let mut av = [0i16; 16];
                            let mut bv = [0i16; 16];
                            let mut valid = [true; 16];
                            let mut byp = [false; 16];
                            for k in 0..16 {
                                let x = x0 + i + k;
                                pv[k] = source.get(x, y) as i16;
                                byp[k] = bypass_at(x * sx, y * sy);
                                let luma_id = slice_at(x * sx, y * sy);
                                for n in 0..2 {
                                    let xs = x as isize + h[n];
                                    let ys = y as isize + v[n];
                                    let mut ok =
                                        xs >= 0 && ys >= 0 && xs < pw as isize && ys < ph as isize;
                                    if ok && !filter_across_slices {
                                        ok = slice_at((xs as usize) * sx, (ys as usize) * sy)
                                            == luma_id;
                                    }
                                    if !ok {
                                        valid[k] = false;
                                        continue;
                                    }
                                    let value = source.get(xs as usize, ys as usize) as i16;
                                    if n == 0 {
                                        av[k] = value
                                    } else {
                                        bv[k] = value
                                    }
                                }
                            }
                            unsafe {
                                edge_chunk_avx2(
                                    dst,
                                    (y - dst_y0) * pw + x0 + i,
                                    pv,
                                    av,
                                    bv,
                                    valid,
                                    byp,
                                    &table,
                                    max,
                                );
                            }
                            i += 16;
                            continue;
                        }
                        let x = x0 + i;
                        if bypass_at(x * sx, y * sy) {
                            i += 1;
                            continue;
                        }
                        let mut outside = false;
                        let luma_id = slice_at(x * sx, y * sy);
                        for k in 0..2 {
                            let xs = x as isize + h[k];
                            let ys = y as isize + v[k];
                            if xs < 0 || ys < 0 || xs >= pw as isize || ys >= ph as isize {
                                outside = true;
                                break;
                            }
                            // SAO edge offsets may not use a neighbour from a
                            // different slice when cross slice filtering is
                            // disabled (H.265 8.7.3, edge classification).
                            if !filter_across_slices
                                && slice_at((xs as usize) * sx, (ys as usize) * sy) != luma_id
                            {
                                outside = true;
                                break;
                            }
                        }
                        if outside {
                            i += 1;
                            continue;
                        }
                        let p = source.get(x, y) as i32;
                        let a = source.get((x as isize + h[0]) as usize, (y as isize + v[0]) as usize)
                            as i32;
                        let b = source.get((x as isize + h[1]) as usize, (y as isize + v[1]) as usize)
                            as i32;
                        let off = table[(sign(p - a) + sign(p - b) + 2) as usize];
                        if off != 0 {
                            put(dst, x, y, (p + off).clamp(0, max) as u16);
                        }
                        i += 1;
                    }
                }
            } else {
                // Band offset shifts samples that fall into four bands.
                let shift = bit_depth.saturating_sub(5);
                let first = info.band_position[c] as usize;
                let mut band_table = [0i32; 32];
                for k in 0..4 {
                    band_table[(k + first) & 31] = k as i32 + 1;
                }
                for j in 0..ch {
                    let y = y0 + j;
                    let mut i = 0usize;
                    while i < cw {
                        #[cfg(target_arch = "x86_64")]
                        if use_simd && i + 16 <= cw {
                            let mut byp = [false; 16];
                            let mut any = false;
                            for k in 0..16 {
                                byp[k] = bypass_at((x0 + i + k) * sx, y * sy);
                                any |= byp[k];
                            }
                            if !any {
                                unsafe {
                                    band_chunk_avx2(
                                        &source.data,
                                        dst,
                                        y * pw + x0 + i,
                                        (y - dst_y0) * pw + x0 + i,
                                        shift as i32,
                                        first,
                                        &info.offsets[c],
                                        max,
                                        &byp,
                                    );
                                }
                                i += 16;
                                continue;
                            }
                        }
                        let x = x0 + i;
                        if bypass_at(x * sx, y * sy) {
                            i += 1;
                            continue;
                        }
                        let p = source.get(x, y) as i32;
                        let band = band_table[(p >> shift).min(31) as usize];
                        if band > 0 {
                            let off = info.offsets[c][(band - 1) as usize];
                            put(dst, x, y, (p + off).clamp(0, max) as u16);
                        }
                        i += 1;
                    }
                }
            }
        }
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
    sao_luma: bool,
    sao_chroma: bool,
    filter_across_slices: bool,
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
    let bypass = info_ref.bypass.clone();
    let slice_id = info_ref.slice_id.clone();
    let width4 = info_ref.width4;
    let (sub_w, sub_h) = (pic.sub_w, pic.sub_h);
    // Keep the scalar path when tracing individual samples so Plane::set can
    // report them; release builds compile watch_target() to None.
    #[cfg(target_arch = "x86_64")]
    let use_simd = avx2_available() && crate::trace::watch_target().is_none();
    #[cfg(not(target_arch = "x86_64"))]
    let use_simd = false;
    // Input of the filter: the picture as it stands after deblocking.
    let input = [pic.y.clone(), pic.u.clone(), pic.v.clone()];
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16);
    let per = hctb.div_ceil(workers).max(1);
    let groups = hctb.div_ceil(per).max(1);
    let bands: Vec<(usize, usize)> = (0..groups)
        .map(|g| (g * per, ((g + 1) * per).min(hctb)))
        .collect();
    if workers <= 1 || groups <= 1 || only.is_some() || crate::trace::watch_target().is_some() {
        for c in 0..3 {
            if (c == 0 && !sao_luma) || (c > 0 && !sao_chroma) || only.map_or(false, |o| o != c) {
                continue;
            }
            let dst = pic.plane_mut(c);
            apply_band(
                infos,
                c,
                (0, hctb),
                wctb,
                ctb,
                sub_w,
                sub_h,
                bit_depth,
                max,
                &input[c],
                &mut dst.data,
                0,
                &bypass,
                &slice_id,
                width4,
                filter_across_slices,
                use_simd,
            );
        }
        return;
    }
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
    // Borrow before spawning: the closures are `move` so each loop iteration
    // must capture a Copy reference rather than move the owned allocation.
    let input = &input;
    let bypass = &bypass;
    let slice_id = &slice_id;
    let y_ranges = &y_ranges;
    let c_ranges = &c_ranges;
    std::thread::scope(|scope| {
        for (g, (((band, yd), ud), vd)) in bands
            .iter()
            .zip(y_chunks)
            .zip(u_chunks)
            .zip(v_chunks)
            .enumerate()
        {
            scope.spawn(move || {
                for c in 0..3 {
                    if (c == 0 && !sao_luma) || (c > 0 && !sao_chroma) {
                        continue;
                    }
                    let (d, dst_y0) = match c {
                        0 => (&mut *yd, y_ranges[g].0),
                        1 => (&mut *ud, c_ranges[g].0),
                        _ => (&mut *vd, c_ranges[g].0),
                    };
                    apply_band(
                        infos,
                        c,
                        *band,
                        wctb,
                        ctb,
                        sub_w,
                        sub_h,
                        bit_depth,
                        max,
                        &input[c],
                        d,
                        dst_y0,
                        &bypass,
                        &slice_id,
                        width4,
                        filter_across_slices,
                        use_simd,
                    );
                }
            });
        }
    });
}

fn sign(v: i32) -> i32 {
    if v < 0 {
        -1
    } else if v > 0 {
        1
    } else {
        0
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn avx2_band_matches_scalar() {
        if !avx2_available() {
            return;
        }
        // The source is a full plane row band while dst is a worker slice,
        // so the two bases deliberately differ. Reading from dst_base here
        // silently produced the deblocked value instead of the offset one.
        let source: Vec<u16> = (0..32).map(|i| 300 + i * 17).collect();
        let mut dst = vec![0u16; 16];
        let offsets = [1, -2, 0, 4];
        let bypass = [false; 16];
        unsafe {
            band_chunk_avx2(&source, &mut dst, 16, 0, 5, 3, &offsets, 1023, &bypass);
        }
        for i in 0..16 {
            let p = source[16 + i] as i32;
            let band = (p >> 5).min(31) as usize;
            let mut expected = p;
            for k in 0..4 {
                if (k + 3) & 31 == band {
                    expected += offsets[k];
                }
            }
            assert_eq!(dst[i], expected.clamp(0, 1023) as u16);
        }
    }

    #[test]
    fn avx2_edge_matches_scalar() {
        if !avx2_available() {
            return;
        }
        let p: [i16; 16] = core::array::from_fn(|i| 100 + i as i16);
        let a: [i16; 16] = core::array::from_fn(|i| 100 + (i % 3) as i16);
        let b: [i16; 16] = core::array::from_fn(|i| 100 + (i % 5) as i16);
        let valid = [true; 16];
        let bypass = [false; 16];
        let table = [1, 2, 0, -3, 4];
        let mut dst = vec![0u16; 16];
        unsafe {
            edge_chunk_avx2(&mut dst, 0, p, a, b, valid, bypass, &table, 1023);
        }
        for i in 0..16 {
            let idx = (sign(p[i] as i32 - a[i] as i32)
                + sign(p[i] as i32 - b[i] as i32)
                + 2) as usize;
            let expected = (p[i] as i32 + table[idx]).clamp(0, 1023) as u16;
            assert_eq!(dst[i], expected);
        }
    }
}