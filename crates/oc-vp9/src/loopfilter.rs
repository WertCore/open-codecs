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
                    for i in 0..edge_len {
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
                            continue;
                        }
                        let filter_size = filter_size_process(
                            tx_sz, is32_edge, pass, x, y, subx, suby, mi_cols, mi_rows,
                        );
                        if c_lvl <= 0 {
                            continue;
                        }
                        let limit = c_limit;
                        let blimit = c_blimit;
                        let thresh = c_thresh;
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
