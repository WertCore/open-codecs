//! Loop filtering (spec section 8.8), applied in place on the
//! reconstructed MI-padded planes.

use crate::header::FrameHeader;
use crate::probs::*;
use crate::tables::*;
use crate::tile::{get_plane_block_size, INTRA_FRAME};

const MAX_LOOP_FILTER: i32 = 63;
const SEG_LVL_ALT_L: usize = 1;

pub struct LoopFilterArrays<'a> {
    pub skips: &'a [u8],
    pub tx_sizes: &'a [u8],
    pub mi_sizes: &'a [u8],
    pub segment_ids: &'a [u8],
    pub y_modes: &'a [u8],
    pub ref_frames: &'a [[i32; 2]],
    pub mi_cols: usize,
    pub mi_rows: usize,
}

fn clip3(lo: i32, hi: i32, x: i32) -> i32 {
    x.clamp(lo, hi)
}

#[inline(always)]
#[allow(dead_code)]
fn sample_plane(data: &[i32], w: usize, h: usize, x: i32, y: i32) -> i32 {
    let cx = x.clamp(0, w as i32 - 1) as usize;
    let cy = y.clamp(0, h as i32 - 1) as usize;
    data[cy * w + cx]
}

#[inline(always)]
fn set_plane(data: &mut [i32], w: usize, h: usize, x: i32, y: i32, v: i32) {
    if x < 0 || y < 0 || x as usize >= w || y as usize >= h {
        return;
    }
    data[y as usize * w + x as usize] = v;
}

fn filter4_clamp(value: i32, bit_depth: u8) -> i32 {
    let bd = bit_depth as i32;
    clip3(-(1 << (bd - 1)), (1 << (bd - 1)) - 1, value)
}

/// Build the per-segment filter-strength lookup (section 8.8.1).
fn lvl_lookup(hdr: &FrameHeader) -> [[[i32; 2]; 4]; 8] {
    let n_shift = (hdr.loop_filter_level >> 5) as i32;
    // setup_past_independence defaults, overlaid with signalled updates.
    let default_ref = [1, 0, -1, -1];
    let mut ref_deltas = default_ref;
    for i in 0..4 {
        if let Some(v) = hdr.loop_filter_ref_deltas[i] {
            ref_deltas[i] = v;
        }
    }
    let mut mode_deltas = [0i32; 2];
    for i in 0..2 {
        if let Some(v) = hdr.loop_filter_mode_deltas[i] {
            mode_deltas[i] = v;
        }
    }
    let mut table = [[[0i32; 2]; 4]; 8];
    for seg in 0..8 {
        let mut lvl_seg = hdr.loop_filter_level as i32;
        if hdr.segmentation.enabled && hdr.segmentation.feature_enabled[seg][SEG_LVL_ALT_L] {
            let feature = hdr.segmentation.feature_data[seg][SEG_LVL_ALT_L];
            lvl_seg = if hdr.segmentation.abs_or_delta_update {
                feature
            } else {
                feature + lvl_seg
            };
            lvl_seg = clip3(0, MAX_LOOP_FILTER, lvl_seg);
        }
        for entry in table[seg].iter_mut() {
            entry.fill(lvl_seg);
        }
        if hdr.loop_filter_delta_enabled {
            table[seg][INTRA_FRAME as usize][0] = clip3(
                0,
                MAX_LOOP_FILTER,
                lvl_seg + (ref_deltas[INTRA_FRAME as usize] << n_shift),
            );
            table[seg][INTRA_FRAME as usize][1] = table[seg][INTRA_FRAME as usize][0];
            for r in 1..4 {
                for mode in 0..2 {
                    table[seg][r][mode] = clip3(
                        0,
                        MAX_LOOP_FILTER,
                        lvl_seg + (ref_deltas[r] << n_shift) + (mode_deltas[mode] << n_shift),
                    );
                }
            }
        }
    }
    table
}

fn filter_size_process(
    tx_sz: usize,
    is32_edge: bool,
    pass: usize,
    x: i32,
    y: i32,
    subx: usize,
    suby: usize,
    mi_cols: usize,
    mi_rows: usize,
) -> usize {
    let base = if tx_sz == TX_4X4 && is32_edge {
        TX_8X8
    } else {
        tx_sz.min(TX_16X16)
    };
    if pass == 0
        && subx == 1
        && base == TX_16X16
        && (x >> 3) as usize == mi_cols - 1
    {
        return TX_8X8;
    }
    if pass == 1
        && suby == 1
        && base == TX_16X16
        && (y >> 3) as usize == mi_rows - 1
    {
        return TX_8X8;
    }
    base
}

/// Gather samples for k in `k0..=k1` along the filter direction into the
/// line buffer (slot k+8), clamping to the plane bounds.
#[inline]
fn gather_line(
    pl: &[i32],
    pw: usize,
    ph: usize,
    x: i32,
    y: i32,
    dx: i32,
    line: &mut [i32; 17],
    k0: i32,
    k1: i32,
) {
    for k in k0..=k1 {
        line[(k + 8) as usize] = if dx == 1 {
            let row_base = y.clamp(0, ph as i32 - 1) as usize * pw;
            pl[row_base + (x + k).clamp(0, pw as i32 - 1) as usize]
        } else {
            let xx = x.clamp(0, pw as i32 - 1) as usize;
            pl[(y + k).clamp(0, ph as i32 - 1) as usize * pw + xx]
        };
    }
}

fn sample_filtering(
    data: &mut [i32],
    pw: usize,
    ph: usize,
    bit_depth: u8,
    x: i32,
    y: i32,
    limit: i32,
    blimit: i32,
    thresh: i32,
    dx: i32,
    dy: i32,
    filter_size: usize,
) {
    let bd_shift = bit_depth as i32 - 8;
    // Gather the samples along the filter direction into a line buffer
    // (index k+8). Only k = -4..=3 are needed for the mask tests and the
    // narrow/wide-8 filters; the rest are fetched lazily below.
    let mut line = [0i32; 17];
    {
        let pl = &data[..];
        gather_line(pl, pw, ph, x, y, dx, &mut line, -4, 3);
    }
    let at = |k: i32| line[(k + 8) as usize];
    let (q0, q1, q2, q3) = (at(0), at(1), at(2), at(3));
    let (p0, p1, p2, p3) = (at(-1), at(-2), at(-3), at(-4));
    let thresh_bd = thresh << bd_shift;
    let hev_mask = (p1 - p0).abs() > thresh_bd || (q1 - q0).abs() > thresh_bd;
    let limit_bd = limit << bd_shift;
    let blimit_bd = blimit << bd_shift;
    let mask = (p3 - p2).abs() > limit_bd
        || (p2 - p1).abs() > limit_bd
        || (p1 - p0).abs() > limit_bd
        || (q1 - q0).abs() > limit_bd
        || (q2 - q1).abs() > limit_bd
        || (q3 - q2).abs() > limit_bd
        || (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 > blimit_bd;
    if mask {
        return;
    }
    let threshold_bd = 1i32 << bd_shift;
    let flat_mask = if filter_size >= TX_8X8 {
        !((p1 - p0).abs() > threshold_bd
            || (q1 - q0).abs() > threshold_bd
            || (p2 - p0).abs() > threshold_bd
            || (q2 - q0).abs() > threshold_bd
            || (p3 - p0).abs() > threshold_bd
            || (q3 - q0).abs() > threshold_bd)
    } else {
        true
    };
    if filter_size == TX_4X4 || !flat_mask {
        narrow_filter(data, pw, ph, bit_depth, x, y, dx, dy, hev_mask, q0, q1, p0, p1);
        return;
    }
    let flat_mask2 = if filter_size >= TX_16X16 {
        {
            let pl = &data[..];
            gather_line(pl, pw, ph, x, y, dx, &mut line, -8, -5);
            gather_line(pl, pw, ph, x, y, dx, &mut line, 4, 7);
        }
        let (q4, q5, q6, q7) = (line[12], line[13], line[14], line[15]);
        let (p4, p5, p6, p7) = (line[3], line[2], line[1], line[0]);
        !((p7 - p0).abs() > threshold_bd
            || (q7 - q0).abs() > threshold_bd
            || (p6 - p0).abs() > threshold_bd
            || (q6 - q0).abs() > threshold_bd
            || (p5 - p0).abs() > threshold_bd
            || (q5 - q0).abs() > threshold_bd
            || (p4 - p0).abs() > threshold_bd
            || (q4 - q0).abs() > threshold_bd)
    } else {
        true
    };
    if filter_size == TX_8X8 || !flat_mask2 {
        wide_filter(data, pw, ph, x, y, dx, dy, 3, &line);
    } else {
        wide_filter(data, pw, ph, x, y, dx, dy, 4, &line);
    }
}

fn narrow_filter(
    data: &mut [i32],
    pw: usize,
    ph: usize,
    bit_depth: u8,
    x: i32,
    y: i32,
    dx: i32,
    dy: i32,
    hev_mask: bool,
    q0: i32,
    q1: i32,
    p0: i32,
    p1: i32,
) {
    let bias = 0x80 << (bit_depth as i32 - 8);
    let (ps1, ps0, qs0, qs1) = (p1 - bias, p0 - bias, q0 - bias, q1 - bias);
    let mut filter = if hev_mask {
        filter4_clamp(ps1 - qs1, bit_depth)
    } else {
        0
    };
    filter = filter4_clamp(filter + 3 * (qs0 - ps0), bit_depth);
    let filter1 = filter4_clamp(filter + 4, bit_depth) >> 3;
    let filter2 = filter4_clamp(filter + 3, bit_depth) >> 3;
    let oq0 = filter4_clamp(qs0 - filter1, bit_depth) + bias;
    let op0 = filter4_clamp(ps0 + filter2, bit_depth) + bias;
    set_plane(data, pw, ph, x, y, oq0);
    set_plane(data, pw, ph, x - dx, y - dy, op0);
    if !hev_mask {
        let f = crate::transform::round2(filter1, 1);
        let oq1 = filter4_clamp(qs1 - f, bit_depth) + bias;
        let op1 = filter4_clamp(ps1 + f, bit_depth) + bias;
        set_plane(data, pw, ph, x + dx, y + dy, oq1);
        set_plane(data, pw, ph, x - dx * 2, y - dy * 2, op1);
    }
}

fn wide_filter(
    data: &mut [i32],
    pw: usize,
    ph: usize,
    x: i32,
    y: i32,
    dx: i32,
    dy: i32,
    log2_size: u32,
    line: &[i32; 17],
) {
    let n = (1i32 << (log2_size - 1)) - 1;
    // Base samples B[k] for k = -(n+1)..=n, taken from the gathered line.
    // Each output is a windowed sum over the edge-replicated extension
    // V(m) = B[clamp(m, -(n+1), n)], computed for all outputs from prefix
    // sums of V.
    let mut base = [0i32; 16];
    for (idx, slot) in base.iter_mut().enumerate() {
        let k = idx as i32 - (n + 1);
        if k <= n {
            *slot = line[(k + 8) as usize];
        }
    }
    let mut prefix = [0i32; 64];
    let mut acc = 0i32;
    for (idx, slot) in prefix.iter_mut().enumerate() {
        let m = idx as i32 - 2 * n;
        acc += base[(m.clamp(-(n + 1), n) + n + 1) as usize];
        *slot = acc;
    }
    let mut f = [0i32; 16];
    for i in -n..n {
        let hi = prefix[(i + n + 2 * n) as usize];
        let lo = if i - n - 1 + 2 * n >= 0 {
            prefix[(i - n - 1 + 2 * n) as usize]
        } else {
            0
        };
        let t = base[(i + n + 1) as usize] + (hi - lo);
        f[(i + n) as usize] = crate::transform::round2(t, log2_size);
    }
    for i in -n..n {
        set_plane(data, pw, ph, x + dx * i, y + dy * i, f[(i + n) as usize]);
    }
}

/// Apply the frame loop filter in place (section 8.8).
#[cfg(target_arch = "x86_64")]
macro_rules! lf_clamp4 {
    ($v:expr, $lo:expr, $hi:expr) => {
        _mm256_max_epi32($lo, _mm256_min_epi32($v, $hi))
    };
}

/// AVX2 chunk path for horizontal-edge (pass 1) loop filtering over 8
/// consecutive along-edge samples sharing block parameters. Returns
/// true when the whole chunk was handled here (rejected lanes left
/// untouched, uniform narrow/wide lanes filtered by vector code);
/// false means the caller must run the scalar path per lane. All
/// integer results are identical to the scalar paths.
#[cfg(target_arch = "x86_64")]
fn simd_lf_chunk_pass1(
    data: &mut [i32],
    pw: usize,
    ph: usize,
    bit_depth: u8,
    x: i32,
    y: i32,
    limit: i32,
    blimit: i32,
    thresh: i32,
    filter_size: usize,
) -> bool {
    if !is_x86_feature_detected!("avx2") {
        return false;
    }
    if x < 0 || x + 7 >= pw as i32 || y < 4 || y + 3 >= ph as i32 {
        return false;
    }
    // SAFETY: AVX2 checked; loads bounded by the checks above and the
    // wide-16 extension check inside.
    unsafe {
        simd_lf_chunk_pass1_avx2(
            data, pw, ph, bit_depth, x, y, limit, blimit, thresh, filter_size,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn simd_lf_chunk_pass1_avx2(
    data: &mut [i32],
    pw: usize,
    ph: usize,
    bit_depth: u8,
    x: i32,
    y: i32,
    limit: i32,
    blimit: i32,
    thresh: i32,
    filter_size: usize,
) -> bool {
    use std::arch::x86_64::*;
    macro_rules! load_row {
        ($r:expr) => {
            _mm256_loadu_si256(
                data.as_ptr().add(($r) as usize * pw + x as usize) as *const __m256i,
            )
        };
    }
    macro_rules! absdiff {
        ($a:expr, $b:expr) => {
            _mm256_abs_epi32(_mm256_sub_epi32($a, $b))
        };
    }
    macro_rules! gt {
        ($v:expr, $t:expr) => {
            _mm256_cmpgt_epi32($v, _mm256_set1_epi32($t))
        };
    }
    let bd_shift = bit_depth as i32 - 8;
    let limit_bd = limit << bd_shift;
    let blimit_bd = blimit << bd_shift;
    let thresh_bd = thresh << bd_shift;
    let flat_thresh = 1i32 << bd_shift;
    // Rows y-4..y+3 (guaranteed in bounds by the caller).
    let p3 = load_row!(y - 4);
    let p2 = load_row!(y - 3);
    let p1 = load_row!(y - 2);
    let p0 = load_row!(y - 1);
    let q0 = load_row!(y);
    let q1 = load_row!(y + 1);
    let q2 = load_row!(y + 2);
    let q3 = load_row!(y + 3);
    let mut maskv = gt!(absdiff!(p3, p2), limit_bd);
    maskv = _mm256_or_si256(maskv, gt!(absdiff!(p2, p1), limit_bd));
    maskv = _mm256_or_si256(maskv, gt!(absdiff!(p1, p0), limit_bd));
    maskv = _mm256_or_si256(maskv, gt!(absdiff!(q1, q0), limit_bd));
    maskv = _mm256_or_si256(maskv, gt!(absdiff!(q2, q1), limit_bd));
    maskv = _mm256_or_si256(maskv, gt!(absdiff!(q3, q2), limit_bd));
    let bl = _mm256_add_epi32(
        _mm256_add_epi32(absdiff!(p0, q0), absdiff!(p0, q0)),
        _mm256_srai_epi32(absdiff!(p1, q1), 1),
    );
    maskv = _mm256_or_si256(maskv, gt!(bl, blimit_bd));
    let rej_bits = (_mm256_movemask_ps(_mm256_castsi256_ps(maskv)) as u32) & 0xFF;
    if rej_bits == 0xFF {
        return true;
    }
    let pass_bits = !rej_bits & 0xFF;
    let hevv = _mm256_or_si256(
        gt!(absdiff!(p1, p0), thresh_bd),
        gt!(absdiff!(q1, q0), thresh_bd),
    );

    // Narrow filter for all lanes (reject lanes blended back to their
    // original samples), identical to the scalar narrow_filter.
    macro_rules! do_narrow {
        () => {{
            let bd = bit_depth as i32;
            let bias_v = _mm256_set1_epi32(0x80 << bd_shift);
            let lo = _mm256_set1_epi32(-(1 << (bd - 1)));
            let hi = _mm256_set1_epi32((1 << (bd - 1)) - 1);
            let ps1 = _mm256_sub_epi32(p1, bias_v);
            let ps0 = _mm256_sub_epi32(p0, bias_v);
            let qs0 = _mm256_sub_epi32(q0, bias_v);
            let qs1 = _mm256_sub_epi32(q1, bias_v);
            let mut filt = _mm256_blendv_epi8(
                _mm256_setzero_si256(),
                lf_clamp4!(_mm256_sub_epi32(ps1, qs1), lo, hi),
                hevv,
            );
            let three = _mm256_set1_epi32(3);
            filt = lf_clamp4!(_mm256_add_epi32(
                filt,
                _mm256_mullo_epi32(three, _mm256_sub_epi32(qs0, ps0))
            ), lo, hi);
            let filter1 = _mm256_srai_epi32(
                lf_clamp4!(_mm256_add_epi32(filt, _mm256_set1_epi32(4)), lo, hi),
                3,
            );
            let filter2 = _mm256_srai_epi32(
                lf_clamp4!(_mm256_add_epi32(filt, three), lo, hi),
                3,
            );
            let oq0 = lf_clamp4!(_mm256_sub_epi32(qs0, filter1), lo, hi);
            let op0 = lf_clamp4!(_mm256_add_epi32(ps0, filter2), lo, hi);
            let f = _mm256_srai_epi32(_mm256_add_epi32(filter1, _mm256_set1_epi32(1)), 1);
            let oq1 = lf_clamp4!(_mm256_sub_epi32(qs1, f), lo, hi);
            let op1 = lf_clamp4!(_mm256_add_epi32(ps1, f), lo, hi);
            let oq0 = _mm256_blendv_epi8(_mm256_add_epi32(oq0, bias_v), q0, maskv);
            let op0 = _mm256_blendv_epi8(_mm256_add_epi32(op0, bias_v), p0, maskv);
            let hev_or_rej = _mm256_or_si256(hevv, maskv);
            let oq1 = _mm256_blendv_epi8(_mm256_add_epi32(oq1, bias_v), q1, hev_or_rej);
            let op1 = _mm256_blendv_epi8(_mm256_add_epi32(op1, bias_v), p1, hev_or_rej);
            macro_rules! store_row {
                ($r:expr, $v:expr) => {
                    _mm256_storeu_si256(
                        data.as_mut_ptr().add($r as usize * pw + x as usize) as *mut __m256i,
                        $v,
                    )
                };
            }
            store_row!(y, oq0);
            store_row!(y - 1, op0);
            store_row!(y + 1, oq1);
            store_row!(y - 2, op1);
        }};
    }

    if filter_size == TX_4X4 {
        do_narrow!();
        return true;
    }
    // Flat-mask lanes (wide candidates) among passing lanes.
    let mut unionv = gt!(absdiff!(p1, p0), flat_thresh);
    unionv = _mm256_or_si256(unionv, gt!(absdiff!(q1, q0), flat_thresh));
    unionv = _mm256_or_si256(unionv, gt!(absdiff!(p2, p0), flat_thresh));
    unionv = _mm256_or_si256(unionv, gt!(absdiff!(q2, q0), flat_thresh));
    unionv = _mm256_or_si256(unionv, gt!(absdiff!(p3, p0), flat_thresh));
    unionv = _mm256_or_si256(unionv, gt!(absdiff!(q3, q0), flat_thresh));
    let flat_bits = !((_mm256_movemask_ps(_mm256_castsi256_ps(unionv)) as u32) & 0xFF) & 0xFF;
    if flat_bits & pass_bits == 0 {
        do_narrow!();
        return true;
    }
    if flat_bits & pass_bits != pass_bits {
        return false;
    }
    // All passing lanes are wide candidates.
    if filter_size == TX_8X8 {
        let mut b = [_mm256_setzero_si256(); 16];
        b[4] = p3;
        b[5] = p2;
        b[6] = p1;
        b[7] = p0;
        b[8] = q0;
        b[9] = q1;
        b[10] = q2;
        b[11] = q3;
        lf_wide_avx2(data, pw, x as usize, y as usize, 3, &b, maskv);
        return true;
    }
    // TX_16X16: need the flat2 decision from extension rows.
    if y < 8 || y + 7 >= ph as i32 {
        return false;
    }
    let [p7, p6, p5, p4, q4, q5, q6, q7] = [
        load_row!(y - 8),
        load_row!(y - 7),
        load_row!(y - 6),
        load_row!(y - 5),
        load_row!(y + 4),
        load_row!(y + 5),
        load_row!(y + 6),
        load_row!(y + 7),
    ];
    let mut union2 = gt!(absdiff!(p7, p0), flat_thresh);
    union2 = _mm256_or_si256(union2, gt!(absdiff!(q7, q0), flat_thresh));
    union2 = _mm256_or_si256(union2, gt!(absdiff!(p6, p0), flat_thresh));
    union2 = _mm256_or_si256(union2, gt!(absdiff!(q6, q0), flat_thresh));
    union2 = _mm256_or_si256(union2, gt!(absdiff!(p5, p0), flat_thresh));
    union2 = _mm256_or_si256(union2, gt!(absdiff!(q5, q0), flat_thresh));
    union2 = _mm256_or_si256(union2, gt!(absdiff!(p4, p0), flat_thresh));
    union2 = _mm256_or_si256(union2, gt!(absdiff!(q4, q0), flat_thresh));
    let flat2_bits = !((_mm256_movemask_ps(_mm256_castsi256_ps(union2)) as u32) & 0xFF) & 0xFF;
    let mut b = [_mm256_setzero_si256(); 16];
    b[0] = p7;
    b[1] = p6;
    b[2] = p5;
    b[3] = p4;
    b[4] = p3;
    b[5] = p2;
    b[6] = p1;
    b[7] = p0;
    b[8] = q0;
    b[9] = q1;
    b[10] = q2;
    b[11] = q3;
    b[12] = q4;
    b[13] = q5;
    b[14] = q6;
    b[15] = q7;
    if flat2_bits & pass_bits == pass_bits {
        lf_wide_avx2(data, pw, x as usize, y as usize, 4, &b, maskv);
        true
    } else if flat2_bits & pass_bits == 0 {
        lf_wide_avx2(data, pw, x as usize, y as usize, 3, &b, maskv);
        true
    } else {
        false
    }
}

/// Vectorized wide filter over 8 along-edge lanes: identical integer
/// results to the scalar prefix-sum `wide_filter`, with rejected lanes
/// (maskv set) blended back to their original samples.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lf_wide_avx2(
    data: &mut [i32],
    pw: usize,
    x: usize,
    y: usize,
    log2_size: u32,
    b: &[std::arch::x86_64::__m256i; 16],
    maskv: std::arch::x86_64::__m256i,
) {
    use std::arch::x86_64::*;
    let n: i32 = (1 << (log2_size - 1)) - 1;
    let zero = _mm256_setzero_si256();
    let mut pref = [zero; 29];
    let mut acc = zero;
    for idx in 0..(4 * n + 1) as usize {
        let m = idx as i32 - 2 * n;
        let cl = m.clamp(-(n + 1), n);
        acc = _mm256_add_epi32(acc, b[(cl + 8) as usize]);
        pref[idx] = acc;
    }
    let bias = _mm256_set1_epi32(1 << (log2_size - 1));
    for o in -n..n {
        let hi = pref[(o + 3 * n) as usize];
        let lo = if o - n - 1 + 2 * n >= 0 {
            pref[(o - n - 1 + 2 * n) as usize]
        } else {
            zero
        };
        let t = _mm256_add_epi32(b[(o + 8) as usize], _mm256_sub_epi32(hi, lo));
        let v = _mm256_add_epi32(t, bias);
        let f = if log2_size == 3 {
            _mm256_srai_epi32(v, 3)
        } else {
            _mm256_srai_epi32(v, 4)
        };
        let outv = _mm256_blendv_epi8(f, b[(o + 8) as usize], maskv);
        _mm256_storeu_si256(
            data.as_mut_ptr().add((y as i32 + o) as usize * pw + x) as *mut __m256i,
            outv,
        );
    }
}

/// AVX2 chunk path for vertical-edge (pass 0) loop filtering over 8
/// consecutive along-edge samples; see `simd_lf_chunk_pass1`.
#[cfg(target_arch = "x86_64")]
fn simd_lf_chunk_pass0(
    data: &mut [i32],
    pw: usize,
    ph: usize,
    bit_depth: u8,
    x: i32,
    y: i32,
    limit: i32,
    blimit: i32,
    thresh: i32,
    filter_size: usize,
) -> bool {
    if !is_x86_feature_detected!("avx2") {
        return false;
    }
    if y < 0 || y + 7 >= ph as i32 || x < 4 || x + 3 >= pw as i32 {
        return false;
    }
    // SAFETY: AVX2 checked; loads bounded by the checks above and the
    // wide-16 extension check inside.
    unsafe {
        simd_lf_chunk_pass0_avx2(
            data, pw, ph, bit_depth, x, y, limit, blimit, thresh, filter_size,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn simd_lf_chunk_pass0_avx2(
    data: &mut [i32],
    pw: usize,
    _ph: usize,
    bit_depth: u8,
    x: i32,
    y: i32,
    limit: i32,
    blimit: i32,
    thresh: i32,
    filter_size: usize,
) -> bool {
    use std::arch::x86_64::*;
    macro_rules! load_col {
        ($k:expr) => {{
            let cx = (x + $k) as usize;
            _mm256_set_epi32(
                data[(y + 7) as usize * pw + cx],
                data[(y + 6) as usize * pw + cx],
                data[(y + 5) as usize * pw + cx],
                data[(y + 4) as usize * pw + cx],
                data[(y + 3) as usize * pw + cx],
                data[(y + 2) as usize * pw + cx],
                data[(y + 1) as usize * pw + cx],
                data[y as usize * pw + cx],
            )
        }};
    }
    macro_rules! absdiff {
        ($a:expr, $b:expr) => {
            _mm256_abs_epi32(_mm256_sub_epi32($a, $b))
        };
    }
    macro_rules! gt {
        ($v:expr, $t:expr) => {
            _mm256_cmpgt_epi32($v, _mm256_set1_epi32($t))
        };
    }
    let bd_shift = bit_depth as i32 - 8;
    let limit_bd = limit << bd_shift;
    let blimit_bd = blimit << bd_shift;
    let thresh_bd = thresh << bd_shift;
    let flat_thresh = 1i32 << bd_shift;
    // Rows y-4..y+3 (guaranteed in bounds by the caller).
    let p3 = load_col!(-4);
    let p2 = load_col!(-3);
    let p1 = load_col!(-2);
    let p0 = load_col!(-1);
    let q0 = load_col!(0);
    let q1 = load_col!(1);
    let q2 = load_col!(2);
    let q3 = load_col!(3);
    let mut maskv = gt!(absdiff!(p3, p2), limit_bd);
    maskv = _mm256_or_si256(maskv, gt!(absdiff!(p2, p1), limit_bd));
    maskv = _mm256_or_si256(maskv, gt!(absdiff!(p1, p0), limit_bd));
    maskv = _mm256_or_si256(maskv, gt!(absdiff!(q1, q0), limit_bd));
    maskv = _mm256_or_si256(maskv, gt!(absdiff!(q2, q1), limit_bd));
    maskv = _mm256_or_si256(maskv, gt!(absdiff!(q3, q2), limit_bd));
    let bl = _mm256_add_epi32(
        _mm256_add_epi32(absdiff!(p0, q0), absdiff!(p0, q0)),
        _mm256_srai_epi32(absdiff!(p1, q1), 1),
    );
    maskv = _mm256_or_si256(maskv, gt!(bl, blimit_bd));
    let rej_bits = (_mm256_movemask_ps(_mm256_castsi256_ps(maskv)) as u32) & 0xFF;
    if rej_bits == 0xFF {
        return true;
    }
    let pass_bits = !rej_bits & 0xFF;
    let hevv = _mm256_or_si256(
        gt!(absdiff!(p1, p0), thresh_bd),
        gt!(absdiff!(q1, q0), thresh_bd),
    );

    // Narrow filter for all lanes (reject lanes blended back to their
    // original samples), identical to the scalar narrow_filter.
    macro_rules! do_narrow {
        () => {{
            let bd = bit_depth as i32;
            let bias_v = _mm256_set1_epi32(0x80 << bd_shift);
            let lo = _mm256_set1_epi32(-(1 << (bd - 1)));
            let hi = _mm256_set1_epi32((1 << (bd - 1)) - 1);
            let ps1 = _mm256_sub_epi32(p1, bias_v);
            let ps0 = _mm256_sub_epi32(p0, bias_v);
            let qs0 = _mm256_sub_epi32(q0, bias_v);
            let qs1 = _mm256_sub_epi32(q1, bias_v);
            let mut filt = _mm256_blendv_epi8(
                _mm256_setzero_si256(),
                lf_clamp4!(_mm256_sub_epi32(ps1, qs1), lo, hi),
                hevv,
            );
            let three = _mm256_set1_epi32(3);
            filt = lf_clamp4!(_mm256_add_epi32(
                filt,
                _mm256_mullo_epi32(three, _mm256_sub_epi32(qs0, ps0))
            ), lo, hi);
            let filter1 = _mm256_srai_epi32(
                lf_clamp4!(_mm256_add_epi32(filt, _mm256_set1_epi32(4)), lo, hi),
                3,
            );
            let filter2 = _mm256_srai_epi32(
                lf_clamp4!(_mm256_add_epi32(filt, three), lo, hi),
                3,
            );
            let oq0 = lf_clamp4!(_mm256_sub_epi32(qs0, filter1), lo, hi);
            let op0 = lf_clamp4!(_mm256_add_epi32(ps0, filter2), lo, hi);
            let f = _mm256_srai_epi32(_mm256_add_epi32(filter1, _mm256_set1_epi32(1)), 1);
            let oq1 = lf_clamp4!(_mm256_sub_epi32(qs1, f), lo, hi);
            let op1 = lf_clamp4!(_mm256_add_epi32(ps1, f), lo, hi);
            let oq0 = _mm256_blendv_epi8(_mm256_add_epi32(oq0, bias_v), q0, maskv);
            let op0 = _mm256_blendv_epi8(_mm256_add_epi32(op0, bias_v), p0, maskv);
            let hev_or_rej = _mm256_or_si256(hevv, maskv);
            let oq1 = _mm256_blendv_epi8(_mm256_add_epi32(oq1, bias_v), q1, hev_or_rej);
            let op1 = _mm256_blendv_epi8(_mm256_add_epi32(op1, bias_v), p1, hev_or_rej);
            macro_rules! store_row {
                ($r:expr, $v:expr) => {{
                    let mut tmp = [0i32; 8];
                    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, $v);
                    let cx = (x + ($r - y)) as usize;
                    for lane in 0..8 {
                        data[(y as usize + lane) * pw + cx] = tmp[lane];
                    }
                }};
            }
            store_row!(y, oq0);
            store_row!(y - 1, op0);
            store_row!(y + 1, oq1);
            store_row!(y - 2, op1);
        }};
    }

    if filter_size == TX_4X4 {
        do_narrow!();
        return true;
    }
    // Flat-mask lanes (wide candidates) among passing lanes.
    let mut unionv = gt!(absdiff!(p1, p0), flat_thresh);
    unionv = _mm256_or_si256(unionv, gt!(absdiff!(q1, q0), flat_thresh));
    unionv = _mm256_or_si256(unionv, gt!(absdiff!(p2, p0), flat_thresh));
    unionv = _mm256_or_si256(unionv, gt!(absdiff!(q2, q0), flat_thresh));
    unionv = _mm256_or_si256(unionv, gt!(absdiff!(p3, p0), flat_thresh));
    unionv = _mm256_or_si256(unionv, gt!(absdiff!(q3, q0), flat_thresh));
    let flat_bits = !((_mm256_movemask_ps(_mm256_castsi256_ps(unionv)) as u32) & 0xFF) & 0xFF;
    if flat_bits & pass_bits == 0 {
        do_narrow!();
        return true;
    }
    if flat_bits & pass_bits != pass_bits {
        return false;
    }
    // All passing lanes are wide candidates.
    if filter_size == TX_8X8 {
        let mut b = [_mm256_setzero_si256(); 16];
        b[4] = p3;
        b[5] = p2;
        b[6] = p1;
        b[7] = p0;
        b[8] = q0;
        b[9] = q1;
        b[10] = q2;
        b[11] = q3;
        lf_wide_avx2_p0(data, pw, x as usize, y as usize, 3, &b, maskv);
        return true;
    }
    // TX_16X16: need the flat2 decision from extension rows.
    if x < 8 || x + 7 >= pw as i32 {
        return false;
    }
    let [p7, p6, p5, p4, q4, q5, q6, q7] = [
        load_col!(-8),
        load_col!(-7),
        load_col!(-6),
        load_col!(-5),
        load_col!(4),
        load_col!(5),
        load_col!(6),
        load_col!(7),
    ];
    let mut union2 = gt!(absdiff!(p7, p0), flat_thresh);
    union2 = _mm256_or_si256(union2, gt!(absdiff!(q7, q0), flat_thresh));
    union2 = _mm256_or_si256(union2, gt!(absdiff!(p6, p0), flat_thresh));
    union2 = _mm256_or_si256(union2, gt!(absdiff!(q6, q0), flat_thresh));
    union2 = _mm256_or_si256(union2, gt!(absdiff!(p5, p0), flat_thresh));
    union2 = _mm256_or_si256(union2, gt!(absdiff!(q5, q0), flat_thresh));
    union2 = _mm256_or_si256(union2, gt!(absdiff!(p4, p0), flat_thresh));
    union2 = _mm256_or_si256(union2, gt!(absdiff!(q4, q0), flat_thresh));
    let flat2_bits = !((_mm256_movemask_ps(_mm256_castsi256_ps(union2)) as u32) & 0xFF) & 0xFF;
    let mut b = [_mm256_setzero_si256(); 16];
    b[0] = p7;
    b[1] = p6;
    b[2] = p5;
    b[3] = p4;
    b[4] = p3;
    b[5] = p2;
    b[6] = p1;
    b[7] = p0;
    b[8] = q0;
    b[9] = q1;
    b[10] = q2;
    b[11] = q3;
    b[12] = q4;
    b[13] = q5;
    b[14] = q6;
    b[15] = q7;
    if flat2_bits & pass_bits == pass_bits {
        lf_wide_avx2_p0(data, pw, x as usize, y as usize, 4, &b, maskv);
        true
    } else if flat2_bits & pass_bits == 0 {
        lf_wide_avx2_p0(data, pw, x as usize, y as usize, 3, &b, maskv);
        true
    } else {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lf_wide_avx2_p0(
    data: &mut [i32],
    pw: usize,
    x: usize,
    y: usize,
    log2_size: u32,
    b: &[std::arch::x86_64::__m256i; 16],
    maskv: std::arch::x86_64::__m256i,
) {
    use std::arch::x86_64::*;
    let n: i32 = (1 << (log2_size - 1)) - 1;
    let zero = _mm256_setzero_si256();
    let mut pref = [zero; 29];
    let mut acc = zero;
    for idx in 0..(4 * n + 1) as usize {
        let m = idx as i32 - 2 * n;
        let cl = m.clamp(-(n + 1), n);
        acc = _mm256_add_epi32(acc, b[(cl + 8) as usize]);
        pref[idx] = acc;
    }
    let bias = _mm256_set1_epi32(1 << (log2_size - 1));
    for o in -n..n {
        let hi = pref[(o + 3 * n) as usize];
        let lo = if o - n - 1 + 2 * n >= 0 {
            pref[(o - n - 1 + 2 * n) as usize]
        } else {
            zero
        };
        let t = _mm256_add_epi32(b[(o + 8) as usize], _mm256_sub_epi32(hi, lo));
        let v = _mm256_add_epi32(t, bias);
        let f = if log2_size == 3 {
            _mm256_srai_epi32(v, 3)
        } else {
            _mm256_srai_epi32(v, 4)
        };
        let outv = _mm256_blendv_epi8(f, b[(o + 8) as usize], maskv);
        let mut tmp = [0i32; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, outv);
        let cx = (x as i32 + o) as usize;
        for lane in 0..8 {
            data[(y + lane) * pw + cx] = tmp[lane];
        }
    }
}

const MAX_TXSIZE_TABLE_LF: [usize; 13] = [
    TX_4X4, TX_4X4, TX_4X4, TX_8X8, TX_8X8, TX_8X8, TX_16X16, TX_16X16, TX_16X16,
    TX_32X32, TX_32X32, TX_32X32, TX_32X32,
];

pub fn apply_loop_filter(
    planes: &mut [Vec<i32>; 3],
    plane_w: [usize; 3],
    plane_h: [usize; 3],
    hdr: &FrameHeader,
    arrays: &LoopFilterArrays<'_>,
) {
    if hdr.loop_filter_level == 0 {
        return;
    }
    let lookup = lvl_lookup(hdr);
    let sharpness = hdr.loop_filter_sharpness as i32;
    let shift: u32 = if sharpness > 4 {
        2
    } else if sharpness > 0 {
        1
    } else {
        0
    };
    // Planes never read each other's samples, so they filter in parallel
    // on scoped threads (the per-plane superblock/pass order is unchanged).
    if plane_w[0] * plane_h[0] >= 1 << 16 {
        std::thread::scope(|scope| {
            let datas: Vec<&mut Vec<i32>> = planes.iter_mut().collect();
            for (plane, data) in datas.into_iter().enumerate() {
                scope.spawn(move || {
                    filter_plane(
                        plane,
                        data,
                        plane_w[plane],
                        plane_h[plane],
                        hdr,
                        arrays,
                        &lookup,
                        sharpness,
                        shift,
                    );
                });
            }
        });
    } else {
        for plane in 0..3 {
            filter_plane(
                plane,
                &mut planes[plane],
                plane_w[plane],
                plane_h[plane],
                hdr,
                arrays,
                &lookup,
                sharpness,
                shift,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_plane(
    plane: usize,
    data: &mut Vec<i32>,
    pw: usize,
    ph: usize,
    hdr: &FrameHeader,
    arrays: &LoopFilterArrays<'_>,
    lookup: &[[[i32; 2]; 4]; 8],
    sharpness: i32,
    shift: u32,
) {
    let mi_cols = arrays.mi_cols;
    let mi_rows = arrays.mi_rows;
    let (subx, suby) = if plane > 0 {
        (
            usize::from(hdr.subsampling_x),
            usize::from(hdr.subsampling_y),
        )
    } else {
        (0, 0)
    };
    let data: &mut [i32] = &mut data[..];
    for row in (0..mi_rows).step_by(8) {
        for col in (0..mi_cols).step_by(8) {
            for pass in 0..2usize {
                let (dx, dy, sub, edge_len): (i32, i32, usize, usize) = if pass == 0 {
                    (1, 0, subx, 64 >> suby)
                } else {
                    (0, 1, suby, 64 >> subx)
                };
                let mut cached_aidx = usize::MAX;
                let mut c_tx_sz = 0usize;
                let mut c_skip = false;
                let mut c_is_intra = false;
                let mut c_block_w_mask = 0usize;
                let mut c_block_h_mask = 0usize;
                let mut c_lvl = 0i32;
                let mut c_limit = 0i32;
                let mut c_blimit = 0i32;
                let mut c_thresh = 0i32;
                for edge in 0..(16 >> sub) {
                    let mut i = 0usize;
                    while i < edge_len {
                        let (x, y): (i32, i32) = if pass == 0 {
                            (
                                (col * 8 + edge * (4 << subx)) as i32,
                                (row * 8 + (i << suby)) as i32,
                            )
                        } else {
                            (
                                (col * 8 + (i << subx)) as i32,
                                (row * 8 + edge * (4 << suby)) as i32,
                            )
                        };
                        let loop_col = (((x >> 3) as usize) >> subx) << subx;
                        let loop_row = (((y >> 3) as usize) >> suby) << suby;
                        if loop_col >= mi_cols || loop_row >= mi_rows {
                            i += 1;
                            continue;
                        }
                        let aidx = loop_row * mi_cols + loop_col;
                        if aidx != cached_aidx {
                            cached_aidx = aidx;
                            let mi_size = arrays.mi_sizes[aidx] as usize;
                            let tx_arr = arrays.tx_sizes[aidx] as usize;
                            c_tx_sz = if plane > 0 {
                                if mi_size < BLOCK_8X8 {
                                    TX_4X4
                                } else {
                                    let psz = get_plane_block_size(
                                        mi_size,
                                        1,
                                        hdr.subsampling_x,
                                        hdr.subsampling_y,
                                    );
                                    let max_tx = if psz >= BLOCK_SIZES {
                                        TX_4X4
                                    } else {
                                        MAX_TXSIZE_TABLE_LF[psz]
                                    };
                                    tx_arr.min(max_tx)
                                }
                            } else {
                                tx_arr
                            };
                            let sb_size = if sub == 0 {
                                mi_size
                            } else {
                                mi_size.max(BLOCK_16X16)
                            };
                            c_block_w_mask =
                                (8 * NUM_8X8_BLOCKS_WIDE_LOOKUP[sb_size]) - 1;
                            c_block_h_mask =
                                (8 * NUM_8X8_BLOCKS_HIGH_LOOKUP[sb_size]) - 1;
                            c_skip = arrays.skips[aidx] != 0;
                            c_is_intra = arrays.ref_frames[aidx][0] <= INTRA_FRAME;
                            let seg = arrays.segment_ids[aidx] as usize;
                            let mode = arrays.y_modes[aidx];
                            let mode_type =
                                usize::from(mode == 10 || mode == 11 || mode == 13);
                            let refv = arrays.ref_frames[aidx][0].clamp(0, 3) as usize;
                            c_lvl = lookup[seg][refv][mode_type];
                            c_limit = if sharpness > 0 {
                                clip3(1, 9 - sharpness, c_lvl >> shift)
                            } else {
                                (c_lvl >> shift).max(1)
                            };
                            c_blimit = 2 * (c_lvl + 2) + c_limit;
                            c_thresh = c_lvl >> 4;
                        }
                        let tx_sz = c_tx_sz;
                        let skip = c_skip;
                        let is_intra = c_is_intra;
                        let is_block_edge = if pass == 0 {
                            (x as usize & c_block_w_mask) == 0
                        } else {
                            (y as usize & c_block_h_mask) == 0
                        };
                        let is_tx_edge = if pass == 1
                            && subx == 1
                            && mi_cols % 2 == 1
                            && edge % 2 == 1
                            && x + 8 >= (mi_cols * 8) as i32
                        {
                            false
                        } else {
                            edge & ((1usize << tx_sz) - 1) == 0
                        };
                        let is32_edge = edge % 8 == 0;
                        let on_screen = !(x as usize >= 8 * mi_cols
                            || y as usize >= 8 * mi_rows
                            || (pass == 0 && x == 0)
                            || (pass == 1 && y == 0));
                        let apply = on_screen
                            && (is_block_edge || (is_tx_edge && is_intra) || (is_tx_edge && !skip));
                        if !apply {
                            i += 1;
                            continue;
                        }
                        let filter_size = filter_size_process(
                            tx_sz, is32_edge, pass, x, y, subx, suby, mi_cols, mi_rows,
                        );
                        if c_lvl <= 0 {
                            i += 1;
                            continue;
                        }
                        let limit = c_limit;
                        let blimit = c_blimit;
                        let thresh = c_thresh;
                        #[cfg(target_arch = "x86_64")]
                        if pass == 1
                            && subx == 0
                            && i % 8 == 0
                            && i + 8 <= edge_len
                            && simd_lf_chunk_pass1(
                                data,
                                pw,
                                ph,
                                hdr.bit_depth,
                                x,
                                y >> suby as i32,
                                limit,
                                blimit,
                                thresh,
                                filter_size,
                            )
                        {
                            i += 8;
                            continue;
                        }
                        #[cfg(target_arch = "x86_64")]
                        if pass == 0
                            && suby == 0
                            && i % 8 == 0
                            && i + 8 <= edge_len
                            && simd_lf_chunk_pass0(
                                data,
                                pw,
                                ph,
                                hdr.bit_depth,
                                x >> subx as i32,
                                y,
                                limit,
                                blimit,
                                thresh,
                                filter_size,
                            )
                        {
                            i += 8;
                            continue;
                        }
                        sample_filtering(
                            data,
                            pw,
                            ph,
                            hdr.bit_depth,
                            x >> subx as i32,
                            y >> suby as i32,
                            limit,
                            blimit,
                            thresh,
                            dx,
                            dy,
                            filter_size,
                        );
                        i += 1;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_wide(plane: &[i32], x: i32, y: i32, dx: i32, dy: i32, log2_size: u32) -> Vec<i32> {
        let n = (1i32 << (log2_size - 1)) - 1;
        let mut f = Vec::new();
        for i in -n..n {
            let mut t = sample_plane(plane, 32, 32, x + dx * i, y + dy * i);
            for j in -n..=n {
                let p = (i + j).clamp(-(n + 1), n);
                t += sample_plane(plane, 32, 32, x + dx * p, y + dy * p);
            }
            f.push(crate::transform::round2(t, log2_size));
        }
        f
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_chunk_matches_scalar() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // Smooth-ish plane (gradients + noise) so narrow, wide and
        // mask-reject lanes all occur across the parameter sweep.
        let mut seed = 0x2545_f491u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) & 0xff
        };
        let mut base = vec![0i32; 64 * 64];
        for y in 0..64 {
            for x in 0..64 {
                base[y * 64 + x] = (x as i32 * 2 + y as i32 + rnd() as i32 % 17 - 8).clamp(0, 255);
            }
        }
        let mut handled = 0;
        for &(x, y) in &[(8i32, 12i32), (16, 20), (24, 33), (32, 40), (40, 16)] {
            for &filter_size in &[TX_4X4, TX_8X8, TX_16X16] {
                for &(limit, blimit, thresh) in &[(3i32, 12i32, 1i32), (7, 30, 2), (15, 80, 4)] {
                    let mut scalar = base.clone();
                    for lane in 0..8 {
                        sample_filtering(
                            &mut scalar,
                            64,
                            64,
                            8,
                            x + lane,
                            y,
                            limit,
                            blimit,
                            thresh,
                            0,
                            1,
                            filter_size,
                        );
                    }
                    let mut vecp = base.clone();
                    let done = simd_lf_chunk_pass1(
                        &mut vecp,
                        64,
                        64,
                        8,
                        x,
                        y,
                        limit,
                        blimit,
                        thresh,
                        filter_size,
                    );
                    if done {
                        handled += 1;
                        assert_eq!(
                            vecp, scalar,
                            "chunk mismatch at x={x} y={y} fs={filter_size} lim={limit}"
                        );
                    }
                }
            }
        }
        assert!(handled > 0, "expected some chunks to take the SIMD path");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn simd_chunk_pass0_matches_scalar() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x2545_f491u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) & 0xff
        };
        let mut base = vec![0i32; 64 * 64];
        for y in 0..64 {
            for x in 0..64 {
                base[y * 64 + x] = (x as i32 * 2 + y as i32 + rnd() as i32 % 17 - 8).clamp(0, 255);
            }
        }
        let mut handled = 0;
        for &(x, y) in &[(12i32, 8i32), (20, 16), (33, 24), (40, 32), (16, 40)] {
            for &filter_size in &[TX_4X4, TX_8X8, TX_16X16] {
                for &(limit, blimit, thresh) in &[(3i32, 12i32, 1i32), (7, 30, 2), (15, 80, 4)] {
                    let mut scalar = base.clone();
                    for lane in 0..8 {
                        sample_filtering(
                            &mut scalar,
                            64,
                            64,
                            8,
                            x,
                            y + lane,
                            limit,
                            blimit,
                            thresh,
                            1,
                            0,
                            filter_size,
                        );
                    }
                    let mut vecp = base.clone();
                    let done = simd_lf_chunk_pass0(
                        &mut vecp,
                        64,
                        64,
                        8,
                        x,
                        y,
                        limit,
                        blimit,
                        thresh,
                        filter_size,
                    );
                    if done {
                        handled += 1;
                        assert_eq!(
                            vecp, scalar,
                            "pass0 chunk mismatch at x={x} y={y} fs={filter_size} lim={limit}"
                        );
                    }
                }
            }
        }
        assert!(handled > 0, "expected some chunks to take the SIMD path");
    }

    #[test]
    fn wide_filter_matches_naive() {
        // Pseudo-random 32x32 plane from a simple LCG.
        let mut seed = 0x1234_5678u32;
        let mut plane0 = vec![0i32; 32 * 32];
        for v in plane0.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = ((seed >> 16) & 0xff) as i32;
        }
        for &(x, y, dx, dy) in &[(14i32, 10i32, 1i32, 0i32), (11, 16, 0, 1), (12, 13, 1, 0), (20, 18, 0, 1)] {
            for log2_size in [3u32, 4] {
                let expected = naive_wide(&plane0, x, y, dx, dy, log2_size);
                let mut plane = plane0.clone();
                let mut line = [0i32; 17];
                for (idx, slot) in line.iter_mut().enumerate() {
                    let k = idx as i32 - 8;
                    *slot = sample_plane(&plane, 32, 32, x + dx * k, y + dy * k);
                }
                wide_filter(&mut plane, 32, 32, x, y, dx, dy, log2_size, &line);
                let n = (1i32 << (log2_size - 1)) - 1;
                for (idx, &exp) in expected.iter().enumerate() {
                    let i = idx as i32 - n;
                    let got = sample_plane(&plane, 32, 32, x + dx * i, y + dy * i);
                    assert_eq!(
                        got, exp,
                        "log2={log2_size} at x={x} y={y} i={i} expected={expected:?}"
                    );
                }
            }
        }
    }
}
