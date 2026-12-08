//! Intra prediction (AV1 specification section 7.11.2): DC, directional,
//! smooth and Paeth modes, with the optional intra edge filter.

use crate::constants::*;
use crate::error::Result;
use crate::tables::*;
use crate::transform::{clip3, round2, round2_signed};

/// A mutable prediction target: the three colour planes.
pub type Planes = [Vec<u16>; 3];

fn clip1(x: i32, bit_depth: u8) -> i32 {
    clip3(0, (1 << bit_depth) - 1, x)
}

/// `intra edge filter strength selection` (section 7.11.2.9).
fn edge_filter_strength(w: usize, h: usize, filter_type: u8, delta: i32) -> u32 {
    let d = delta.abs();
    let blk_wh = (w + h) as i32;
    let mut strength = 0u32;
    if filter_type == 0 {
        if blk_wh <= 8 {
            if d >= 56 {
                strength = 1;
            }
        } else if blk_wh <= 12 {
            if d >= 40 {
                strength = 1;
            }
        } else if blk_wh <= 16 {
            if d >= 40 {
                strength = 1;
            }
        } else if blk_wh <= 24 {
            if d >= 8 {
                strength = 1;
            }
            if d >= 16 {
                strength = 2;
            }
            if d >= 32 {
                strength = 3;
            }
        } else if blk_wh <= 32 {
            strength = 1;
            if d >= 4 {
                strength = 2;
            }
            if d >= 32 {
                strength = 3;
            }
        } else {
            strength = 3;
        }
    } else if blk_wh <= 8 {
        if d >= 40 {
            strength = 1;
        }
        if d >= 64 {
            strength = 2;
        }
    } else if blk_wh <= 16 {
        if d >= 20 {
            strength = 1;
        }
        if d >= 48 {
            strength = 2;
        }
    } else if blk_wh <= 24 {
        if d >= 4 {
            strength = 3;
        }
    } else {
        strength = 3;
    }
    strength
}

/// `intra edge upsample selection` (section 7.11.2.10).
fn edge_upsample_selected(w: usize, h: usize, filter_type: u8, delta: i32) -> bool {
    let d = delta.abs();
    if d <= 0 || d >= 40 {
        return false;
    }
    let blk_wh = w + h;
    if filter_type == 0 {
        blk_wh <= 16
    } else {
        blk_wh <= 8
    }
}

/// `intra edge filter` (section 7.11.2.12). `buf` is indexed with `off`.
fn edge_filter(buf: &mut [i32], off: usize, sz: usize, strength: u32, left: bool) {
    if strength == 0 {
        return;
    }
    let mut edge = vec![0i32; sz];
    for i in 0..sz {
        edge[i] = buf[off + i - 1];
    }
    let kernel = &INTRA_EDGE_KERNEL[(strength - 1) as usize];
    for i in 1..sz {
        let mut s = 0i32;
        for j in 0..INTRA_EDGE_TAPS {
            let k = clip3(0, sz as i32 - 1, i as i32 - 2 + j as i32) as usize;
            s += kernel[j] * edge[k];
        }
        let v = (s + 8) >> 4;
        if left {
            buf[off + i - 1] = v;
        } else {
            buf[off + i - 1] = v;
        }
    }
}

/// `intra edge upsample` (section 7.11.2.11). `buf` is indexed with `off`.
fn edge_upsample(buf: &mut [i32], off: usize, num_px: usize, bit_depth: u8) {
    let mut dup = vec![0i32; num_px + 3];
    dup[0] = buf[off - 1];
    for i in -1i32..num_px as i32 {
        dup[(i + 2) as usize] = buf[(off as i32 + i) as usize];
    }
    dup[num_px + 2] = buf[off + num_px - 1];
    buf[off - 2] = dup[0];
    for i in 0..num_px {
        let s = -dup[i] + 9 * dup[i + 1] + 9 * dup[i + 2] - dup[i + 3];
        let s = clip1(round2(s, 4), bit_depth);
        buf[off + 2 * i - 1] = s;
        buf[off + 2 * i] = dup[i + 2];
    }
}

/// `predict_intra` (section 7.11.2.1). `filter_type` is `get_filter_type()`.
#[allow(clippy::too_many_arguments)]
pub fn predict_intra(
    planes: &mut Planes,
    plane: usize,
    x: usize,
    y: usize,
    have_left: bool,
    have_above: bool,
    have_above_right: bool,
    have_below_left: bool,
    mode: usize,
    log2w: usize,
    log2h: usize,
    bit_depth: u8,
    subsampling_x: bool,
    subsampling_y: bool,
    mi_cols: usize,
    mi_rows: usize,
    stride: usize,
    angle_delta_y: i32,
    angle_delta_uv: i32,
    use_filter_intra: bool,
    filter_intra_mode: usize,
    enable_intra_edge_filter: bool,
    filter_type: u8,
) -> Result<()> {
    let w = 1usize << log2w;
    let h = 1usize << log2h;
    let subx = if plane > 0 && subsampling_x { 1 } else { 0 };
    let suby = if plane > 0 && subsampling_y { 1 } else { 0 };
    let max_x = (mi_cols * MI_SIZE >> subx) - 1;
    let max_y = (mi_rows * MI_SIZE >> suby) - 1;
    // Transform blocks at the bottom/right frame edge may extend past the
    // padded plane; only the in-frame samples are written (the samples
    // beyond are discarded by the output crop).
    let plane_w = max_x + 1;
    let plane_h = max_y + 1;

    let span = w + h;
    let off = 2 * span + 4;
    let size = 4 * span + 16;
    let _ = size;
    // Fixed-size scratch (max tx 64x64: span<=128, indices stay below 640).
    let mut above = [0i32; 640];
    let mut left = [0i32; 640];
    let idx = |i: i32| (i + off as i32) as usize;

    // AboveRow.
    if !have_above && have_left {
        let v = planes[plane][y * stride + (x - 1)] as i32;
        for i in 0..span {
            above[idx(i as i32)] = v;
        }
    } else if !have_above && !have_left {
        let v = (1 << (bit_depth - 1)) - 1;
        for i in 0..span {
            above[idx(i as i32)] = v;
        }
    } else {
        let extra = if have_above_right { 2 * w } else { w };
        let above_limit = (x + extra - 1).min(max_x);
        let unclamped = (above_limit - x + 1).min(span);
        for i in 0..unclamped {
            above[idx(i as i32)] = planes[plane][(y - 1) * stride + x + i] as i32;
        }
        if unclamped < span {
            let v = planes[plane][(y - 1) * stride + above_limit] as i32;
            for i in unclamped..span {
                above[idx(i as i32)] = v;
            }
        }
    }
    // LeftCol.
    if !have_left && have_above {
        let v = planes[plane][(y - 1) * stride + x] as i32;
        for i in 0..span {
            left[idx(i as i32)] = v;
        }
    } else if !have_left && !have_above {
        let v = (1 << (bit_depth - 1)) + 1;
        for i in 0..span {
            left[idx(i as i32)] = v;
        }
    } else {
        let extra = if have_below_left { 2 * h } else { h };
        let left_limit = (y + extra - 1).min(max_y);
        for i in 0..span {
            left[idx(i as i32)] = planes[plane][(y + i).min(left_limit) * stride + (x - 1)] as i32;
        }
    }
    // Corner.
    let corner = if have_above && have_left {
        planes[plane][(y - 1) * stride + (x - 1)] as i32
    } else if have_above {
        planes[plane][(y - 1) * stride + x] as i32
    } else if have_left {
        planes[plane][y * stride + (x - 1)] as i32
    } else {
        1 << (bit_depth - 1)
    };
    above[idx(-1)] = corner;
    left[idx(-1)] = corner;

    if plane == 0 && use_filter_intra {
        // Recursive intra prediction (section 7.11.2.3).
        let w4 = w >> 2;
        let h2 = h >> 1;
        let mut pred = vec![0i32; w * h];
        for i2 in 0..h2 {
            for j4 in 0..w4 {
                let mut p = [0i32; 7];
                for i in 0..7 {
                    p[i] = if i < 5 {
                        if i2 == 0 {
                            above[idx(((j4 as i32) << 2) + i as i32 - 1)]
                        } else if j4 == 0 && i == 0 {
                            left[idx(((i2 << 1) - 1) as i32)]
                        } else {
                            pred[((i2 << 1) - 1) * w + (j4 << 2) + i - 1]
                        }
                    } else if j4 == 0 {
                        left[idx(((i2 << 1) + i - 5) as i32)]
                    } else {
                        pred[((i2 << 1) + i - 5) * w + (j4 << 2) - 1]
                    };
                }
                for i1 in 0..2 {
                    for j1 in 0..4 {
                        let tap_row = INTRA_FILTER_TAPS[filter_intra_mode][(i1 << 2) + j1];
                        let pr: i32 = (0..7).map(|i| tap_row[i] * p[i]).sum();
                        pred[((i2 << 1) + i1) * w + (j4 << 2) + j1] =
                            clip1(round2_signed(pr, INTRA_FILTER_SCALE_BITS), bit_depth);
                    }
                }
            }
        }
        for i in 0..h {
            for j in 0..w {
                if y + i < plane_h && x + j < plane_w {
                    planes[plane][(y + i) * stride + (x + j)] = pred[i * w + j] as u16;
                }
            }
        }
        return Ok(());
    }

    let mut upsample_above = false;
    let mut upsample_left = false;

    if is_directional_mode(mode) {
        let angle_delta = if plane == 0 { angle_delta_y } else { angle_delta_uv };
        let p_angle = MODE_TO_ANGLE[mode] + angle_delta * ANGLE_STEP;
        if enable_intra_edge_filter && p_angle != 90 && p_angle != 180 {
            if p_angle > 90 && p_angle < 180 && (w + h) >= 24 {
                let s = left[idx(0)] * 5 + above[idx(-1)] * 6 + above[idx(0)] * 5;
                let corner = round2(s, 4);
                above[idx(-1)] = corner;
                left[idx(-1)] = corner;
            }
            if have_above {
                let strength = edge_filter_strength(w, h, filter_type, p_angle - 90);
                let num_px =
                    w.min(max_x + 1 - x) + if p_angle < 90 { h } else { 0 } + 1;
                edge_filter(&mut above, off, num_px, strength, false);
            }
            if have_left {
                let strength = edge_filter_strength(w, h, filter_type, p_angle - 180);
                let num_px =
                    h.min(max_y + 1 - y) + if p_angle > 180 { w } else { 0 } + 1;
                edge_filter(&mut left, off, num_px, strength, true);
            }
            upsample_above = edge_upsample_selected(w, h, filter_type, p_angle - 90);
            let num_px = w + if p_angle < 90 { h } else { 0 };
            if upsample_above {
                edge_upsample(&mut above, off, num_px, bit_depth);
            }
            upsample_left = edge_upsample_selected(w, h, filter_type, p_angle - 180);
            let num_px = h + if p_angle > 180 { w } else { 0 };
            if upsample_left {
                edge_upsample(&mut left, off, num_px, bit_depth);
            }
        }

        let dx = if p_angle < 90 {
            DR_INTRA_DERIVATIVE[p_angle as usize]
        } else if p_angle > 90 && p_angle < 180 {
            DR_INTRA_DERIVATIVE[(180 - p_angle) as usize]
        } else {
            0
        };
        let dy = if p_angle > 90 && p_angle < 180 {
            DR_INTRA_DERIVATIVE[(p_angle - 90) as usize]
        } else if p_angle > 180 {
            DR_INTRA_DERIVATIVE[(270 - p_angle) as usize]
        } else {
            0
        };
        let ups_a = upsample_above as i32;
        let ups_l = upsample_left as i32;

        for i in 0..h {
            for j in 0..w {
                let pred;
                if p_angle < 90 {
                    let idxv = (i as i32 + 1) * dx;
                    let base = (idxv >> (6 - ups_a)) + ((j as i32) << (ups_a as u32));
                    let shift = ((idxv << ups_a) >> 1) & 0x1F;
                    let max_base_x = ((w + h - 1) as i32) << ups_a;
                    if base < max_base_x {
                        pred = round2(
                            above[idx(base)] * (32 - shift)
                                + above[idx(base + 1)] * shift,
                            5,
                        );
                    } else {
                        pred = above[idx(max_base_x)];
                    }
                } else if p_angle > 90 && p_angle < 180 {
                    let idxv = (j as i32) * 64 - (i as i32 + 1) * dx;
                    let base = idxv >> (6 - ups_a);
                    if base >= -(1 << ups_a) {
                        let shift = ((idxv << ups_a) >> 1) & 0x1F;
                        pred = round2(
                            above[idx(base)] * (32 - shift)
                                + above[idx(base + 1)] * shift,
                            5,
                        );
                    } else {
                        let idxv = (i as i32) * 64 - (j as i32 + 1) * dy;
                        let base = idxv >> (6 - ups_l);
                        let shift = ((idxv << ups_l) >> 1) & 0x1F;
                        pred = round2(
                            left[idx(base)] * (32 - shift)
                                + left[idx(base + 1)] * shift,
                            5,
                        );
                    }
                } else if p_angle > 180 {
                    let idxv = (j as i32 + 1) * dy;
                    let base = (idxv >> (6 - ups_l)) + ((i as i32) << (ups_l as u32));
                    let shift = ((idxv << ups_l) >> 1) & 0x1F;
                    pred = round2(
                        left[idx(base)] * (32 - shift) + left[idx(base + 1)] * shift,
                        5,
                    );
                } else if p_angle == 90 {
                    pred = above[idx(j as i32)];
                } else {
                    pred = left[idx(i as i32)];
                }
                if y + i < plane_h && x + j < plane_w {
                        planes[plane][(y + i) * stride + (x + j)] = clip1(pred, bit_depth) as u16;
                    }
            }
        }
        return Ok(());
    }

    match mode {
        DC_PRED => {
            let avg = if have_left && have_above {
                let mut sum = 0i32;
                for k in 0..h {
                    sum += left[idx(k as i32)];
                }
                for k in 0..w {
                    sum += above[idx(k as i32)];
                }
                sum += ((w + h) >> 1) as i32;
                sum / (w + h) as i32
            } else if have_left {
                let mut sum = 0i32;
                for k in 0..h {
                    sum += left[idx(k as i32)];
                }
                clip1((sum + (h >> 1) as i32) >> log2h, bit_depth)
            } else if have_above {
                let mut sum = 0i32;
                for k in 0..w {
                    sum += above[idx(k as i32)];
                }
                clip1((sum + (w >> 1) as i32) >> log2w, bit_depth)
            } else {
                1 << (bit_depth - 1)
            };
            for i in 0..h {
                for j in 0..w {
                    if y + i < plane_h && x + j < plane_w {
                        planes[plane][(y + i) * stride + (x + j)] = avg as u16;
                    }
                }
            }
        }
        SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED => {
            let sm_x = sm_weights(log2w);
            let sm_y = sm_weights(log2h);
            for i in 0..h {
                for j in 0..w {
                    let pred = if mode == SMOOTH_PRED {
                        let sp = sm_y[i] * above[idx(j as i32)]
                            + (256 - sm_y[i]) * left[idx(h as i32 - 1)]
                            + sm_x[j] * left[idx(i as i32)]
                            + (256 - sm_x[j]) * above[idx(w as i32 - 1)];
                        round2(sp, 9)
                    } else if mode == SMOOTH_V_PRED {
                        let sp = sm_y[i] * above[idx(j as i32)]
                            + (256 - sm_y[i]) * left[idx(h as i32 - 1)];
                        round2(sp, 8)
                    } else {
                        let sp = sm_x[j] * left[idx(i as i32)]
                            + (256 - sm_x[j]) * above[idx(w as i32 - 1)];
                        round2(sp, 8)
                    };
                    if y + i < plane_h && x + j < plane_w {
                        planes[plane][(y + i) * stride + (x + j)] = clip1(pred, bit_depth) as u16;
                    }
                }
            }
        }
        _ => {
            // PAETH_PRED (basic intra prediction).
            for i in 0..h {
                for j in 0..w {
                    let base =
                        above[idx(j as i32)] + left[idx(i as i32)] - above[idx(-1)];
                    let p_left = (base - left[idx(i as i32)]).abs();
                    let p_top = (base - above[idx(j as i32)]).abs();
                    let p_top_left = (base - above[idx(-1)]).abs();
                    let pred = if p_left <= p_top && p_left <= p_top_left {
                        left[idx(i as i32)]
                    } else if p_top <= p_top_left {
                        above[idx(j as i32)]
                    } else {
                        above[idx(-1)]
                    };
                    if y + i < plane_h && x + j < plane_w {
                        planes[plane][(y + i) * stride + (x + j)] = clip1(pred, bit_depth) as u16;
                    }
                }
            }
        }
    }
    Ok(())
}

/// The `Sm_Weights_Tx_*` table selected by `log2` (2..6).
fn sm_weights(log2: usize) -> &'static [i32] {
    match log2 {
        2 => &SM_WEIGHTS_TX_4X4,
        3 => &SM_WEIGHTS_TX_8X8,
        4 => &SM_WEIGHTS_TX_16X16,
        5 => &SM_WEIGHTS_TX_32X32,
        _ => &SM_WEIGHTS_TX_64X64,
    }
}

/// `predict_chroma_from_luma` (section 7.11.4).
#[allow(clippy::too_many_arguments)]
pub fn predict_chroma_from_luma(
    planes: &mut Planes,
    plane: usize,
    start_x: usize,
    start_y: usize,
    tx_sz: usize,
    alpha_u: i32,
    alpha_v: i32,
    max_luma_w: usize,
    max_luma_h: usize,
    bit_depth: u8,
    subsampling_x: bool,
    subsampling_y: bool,
    luma_stride: usize,
    chroma_stride: usize,
) -> Result<()> {
    use crate::geom::{tx_h, tx_h_log2, tx_w, tx_w_log2};
    let w = tx_w(tx_sz);
    let h = tx_h(tx_sz);
    let subx = if subsampling_x { 1 } else { 0 };
    let suby = if subsampling_y { 1 } else { 0 };
    let alpha = if plane == 1 { alpha_u } else { alpha_v };
    let mut l = vec![0i32; w * h];
    let mut luma_avg = 0i32;
    let max_luma_w = max_luma_w.saturating_sub(1 << subx);
    let max_luma_h = max_luma_h.saturating_sub(1 << suby);
    for i in 0..h {
        let luma_y = ((start_y + i) << suby).min(max_luma_h);
        for j in 0..w {
            let luma_x = ((start_x + j) << subx).min(max_luma_w);
            let mut t = 0i32;
            for dy in 0..=suby {
                for dx in 0..=subx {
                    t += planes[0][(luma_y + dy) * luma_stride + (luma_x + dx)] as i32;
                }
            }
            let v = t << (3 - subx - suby);
            l[i * w + j] = v;
            luma_avg += v;
        }
    }
    luma_avg = round2(luma_avg, (tx_w_log2(tx_sz) + tx_h_log2(tx_sz)) as u32);
    for i in 0..h {
        for j in 0..w {
            let idx = (start_y + i) * chroma_stride + (start_x + j);
            if idx >= planes[plane].len() {
                continue;
            }
            let dc = planes[plane][idx] as i32;
            let scaled = round2_signed(alpha * (l[i * w + j] - luma_avg), 6);
            planes[plane][idx] = clip1(dc + scaled, bit_depth) as u16;
        }
    }
    Ok(())
}