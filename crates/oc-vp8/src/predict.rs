//! Intra prediction (RFC 6386 section 10.3) and inter sub-pel
//! interpolation (section 10.6).

pub const DC_PRED: u32 = 0;
pub const V_PRED: u32 = 1;
pub const H_PRED: u32 = 2;
pub const TM_PRED: u32 = 3;
pub const B_PRED: u32 = 4;

/// Above/left availability flags for a block at (x, y) in a plane.
#[derive(Clone, Copy)]
pub struct Neighbours {
    pub above: bool,
    pub left: bool,
}

fn clamp255(v: i32) -> i32 {
    v.clamp(0, 255)
}

/// 16x16 (or 8x8 for chroma, with `n` = block size) DC/V/H/TM prediction
/// for one plane block. `above` are the n pixels of the row above the
/// block (left to right), `left` the n pixels of the column to the left
/// (top to bottom), `corner` the diagonal pixel.
pub fn predict_16x16(
    mode: u32,
    n: usize,
    above: &[i32],
    left: &[i32],
    corner: i32,
    above_avail: bool,
    left_avail: bool,
) -> Vec<i32> {
    let mut out = vec![0i32; n * n];
    let dc_val = match (above_avail, left_avail) {
        (true, true) => {
            let sa: i32 = above.iter().sum();
            let sl: i32 = left.iter().sum();
            (sa + sl + (n as i32)) >> (n.trailing_zeros() + 1)
        }
        (true, false) => (above.iter().sum::<i32>() + (n as i32 / 2)) >> n.trailing_zeros(),
        (false, true) => (left.iter().sum::<i32>() + (n as i32 / 2)) >> n.trailing_zeros(),
        (false, false) => 127,
    };
    for y in 0..n {
        for x in 0..n {
            let v = match mode {
                DC_PRED => dc_val,
                V_PRED => {
                    if above_avail {
                        above[x]
                    } else {
                        dc_val
                    }
                }
                H_PRED => {
                    if left_avail {
                        left[y]
                    } else {
                        dc_val
                    }
                }
                TM_PRED => {
                    let a = if above_avail { above[x] } else { 127 };
                    let l = if left_avail { left[y] } else { 127 };
                    let c = if above_avail && left_avail {
                        corner
                    } else {
                        127
                    };
                    clamp255(a + l - c)
                }
                _ => dc_val,
            };
            out[y * n + x] = v;
        }
    }
    out
}

/// 4x4 intra (B_) prediction. `above` holds 8 pixels (x = 0..7 above the
/// block), `left` 8 pixels (y = 0..7), `corner` the (-1,-1) pixel.
/// When a side is unavailable the spec substitutes 127 and DC uses the
/// available side only.
pub fn predict_4x4(
    mode: u32,
    above: &[i32],
    left: &[i32],
    corner: i32,
    above_avail: bool,
    left_avail: bool,
) -> [[i32; 4]; 4] {
    let a: Vec<i32> = (0..8)
        .map(|i| if above_avail { above[i] } else { 127 })
        .collect();
    let l: Vec<i32> = (0..8)
        .map(|i| if left_avail { left[i] } else { 127 })
        .collect();
    let cr = if above_avail && left_avail { corner } else { 127 };
    let dc_val = match (above_avail, left_avail) {
        (true, true) => (a[0..4].iter().sum::<i32>() + l[0..4].iter().sum::<i32>() + 4) >> 3,
        (true, false) => (a[0..4].iter().sum::<i32>() + 2) >> 2,
        (false, true) => (l[0..4].iter().sum::<i32>() + 2) >> 2,
        (false, false) => 127,
    };
    let mut p = [[0i32; 4]; 4];
    match mode {
        DC_PRED => {
            for row in p.iter_mut() {
                row.fill(dc_val);
            }
        }
        V_PRED => {
            for y in 0..4 {
                for x in 0..4 {
                    p[y][x] = a[x];
                }
            }
        }
        H_PRED => {
            for y in 0..4 {
                for x in 0..4 {
                    p[y][x] = l[y];
                }
            }
        }
        TM_PRED => {
            for y in 0..4 {
                for x in 0..4 {
                    p[y][x] = clamp255(a[x] + l[y] - cr);
                }
            }
        }
        // B_LD (5): average of two above pixels on the up-right diagonal.
        5 | 9 => {
            // 5 = B_LD, 9 used as alias slot in mode table below.
            for y in 0..4 {
                for x in 0..4 {
                    let i = x + y;
                    let a_next = if i + 1 < 8 { a[i + 1] } else { a[7] };
                    p[y][x] = (a[i] + a_next + 1) >> 1;
                }
            }
        }
        // B_RD (6)
        6 => {
            for y in 0..4 {
                for x in 0..4 {
                    p[y][x] = if x > y {
                        (a[x - y - 1] + a[x - y] + 1) >> 1
                    } else if x < y {
                        (l[y - x - 1] + l[y - x] + 1) >> 1
                    } else {
                        cr
                    };
                }
            }
        }
        // B_VR (7): propagate from above-right.
        7 => {
            for y in 0..4 {
                for x in 0..4 {
                    p[y][x] = if y == 0 {
                        if x == 0 {
                            (cr + a[0] + 1) >> 1
                        } else {
                            (a[x - 1] + a[x] + 1) >> 1
                        }
                    } else if x == 3 {
                        (p[y - 1][3] + a[3 + y] + 1) >> 1
                    } else {
                        (p[y - 1][x] + p[y - 1][x + 1] + 1) >> 1
                    };
                }
            }
        }
        // B_VL (8): propagate from above-left.
        8 => {
            for y in 0..4 {
                for x in 0..4 {
                    p[y][x] = if y == 0 {
                        if x == 0 {
                            (cr + a[0] + 1) >> 1
                        } else {
                            (a[x - 1] + a[x] + 1) >> 1
                        }
                    } else if x == 0 {
                        (l[y - 1] + p[y - 1][0] + 1) >> 1
                    } else {
                        (p[y - 1][x - 1] + p[y - 1][x] + 1) >> 1
                    };
                }
            }
        }
        // B_HU (9 in spec numbering after B_LD alias above is unused):
        // handled by mode index 11 below.
        10 | 11 => {
            // 10 = B_HD, 11 = B_HU (spec order: ... B_VR, B_VL, B_HU, B_HD
            // with token values mapped in decode.rs).
            if mode == 11 {
                // B_HU: propagate from left-below.
                for y in 0..4 {
                    for x in 0..4 {
                        p[y][x] = if x == 0 {
                            let l_next = if y + 1 < 8 { l[y + 1] } else { l[7] };
                            (l[y] + l_next + 1) >> 1
                        } else if y == 3 {
                            (p[3][x - 1] + l[4 + x - 1] + 1) >> 1
                        } else {
                            (p[y][x - 1] + p[y + 1][x - 1] + 1) >> 1
                        };
                    }
                }
            } else {
                // B_HD: propagate from left-above.
                for y in 0..4 {
                    for x in 0..4 {
                        p[y][x] = if x == 0 {
                            if y == 0 {
                                (cr + l[0] + 1) >> 1
                            } else {
                                (l[y - 1] + l[y] + 1) >> 1
                            }
                        } else if y == 0 {
                            (a[x] + p[0][x - 1] + 1) >> 1
                        } else {
                            (p[y - 1][x - 1] + p[y][x - 1] + 1) >> 1
                        };
                    }
                }
            }
        }
        _ => {
            for row in p.iter_mut() {
                row.fill(dc_val);
            }
        }
    }
    p
}

/// B-mode token values (as decoded from the 4x4 mode tree) to the
/// predictor mode numbers used above:
/// 0=B_DC, 1=B_TM, 2=B_VE, 3=B_HE, 4=B_LD, 5=B_RD, 6=B_VR, 7=B_VL,
/// 8=B_HU, 9=B_HD.
pub fn b_mode_predictor(token: u32, above: &[i32], left: &[i32], corner: i32, aa: bool, la: bool) -> [[i32; 4]; 4] {
    let mode = match token {
        0 => DC_PRED,
        1 => TM_PRED,
        2 => V_PRED,
        3 => H_PRED,
        4 => 5,  // B_LD
        5 => 6,  // B_RD
        6 => 7,  // B_VR
        7 => 8,  // B_VL
        8 => 11, // B_HU
        9 => 10, // B_HD
        _ => DC_PRED,
    };
    predict_4x4(mode, above, left, corner, aa, la)
}

// ---------------------------------------------------------------------
// Inter sub-pel interpolation (RFC 6386 section 10.6.2)

/// Luma 6-tap filters by 1/8-pel fraction (index 1..8; 0 and 8 unused).
pub const LUMA_SUBPEL: [[i32; 6]; 8] = [
    [0, 0, 0, 0, 0, 0],
    [-1, 2, -1, 3, 2, -1],
    [-1, 2, -1, 3, 3, -1],
    [-4, 9, -2, 5, 2, -1],
    [-4, 9, -2, 8, 2, -1],
    [-4, 10, -3, 6, 1, -1],
    [-4, 10, -3, 8, 1, -2],
    [-5, 11, -4, 8, 0, -2],
];

fn clamp_u8(v: i32) -> i32 {
    v.clamp(0, 255)
}

/// Fetch a sample from a plane with edge replication. Coordinates are
/// in the plane's own sample units.
pub fn fetch(plane: &[i32], stride: usize, w: usize, h: usize, x: i32, y: i32) -> i32 {
    let cx = x.clamp(0, w as i32 - 1) as usize;
    let cy = y.clamp(0, h as i32 - 1) as usize;
    plane[cy * stride + cx]
}

/// Interpolate a luma block of size `bw`x`bh` at pixel offset (mx, my)
/// in 1/8-pel units from `plane` (stored dimensions `w`x`h`, row stride
/// `stride`), writing into `out` (row stride `bw`).
pub fn interpolate_luma(
    plane: &[i32],
    stride: usize,
    w: usize,
    h: usize,
    base_x: i32,
    base_y: i32,
    mvx: i32,
    mvy: i32,
    bw: usize,
    bh: usize,
    out: &mut [i32],
) {
    let ix = mvx >> 3;
    let iy = mvy >> 3;
    let fx = (mvx & 7) as usize;
    let fy = (mvy & 7) as usize;
    let sx = base_x + ix;
    let sy = base_y + iy;
    // First interpolate horizontally into a temp buffer if needed.
    if fx == 0 && fy == 0 {
        for y in 0..bh {
            for x in 0..bw {
                out[y * bw + x] = fetch(plane, stride, w, h, sx + x as i32, sy + y as i32);
            }
        }
        return;
    }
    let taps_x = if fx == 0 {
        [0, 0, 0, 0, 0, 0]
    } else {
        LUMA_SUBPEL[fx]
    };
    let taps_y = if fy == 0 {
        [0, 0, 0, 0, 0, 0]
    } else {
        LUMA_SUBPEL[fy]
    };
    // Horizontal pass (with vertical extension for the vertical filter).
    let ext_top = if fy == 0 { 0 } else { 2 };
    let ext_bot = if fy == 0 { 0 } else { 3 };
    let rows = bh + ext_top + ext_bot;
    let mut tmp = vec![0i32; rows * bw];
    for ty in 0..rows {
        let src_y = sy + ty as i32 - ext_top as i32;
        for x in 0..bw {
            let cx = sx + x as i32;
            let v = if fx == 0 {
                fetch(plane, stride, w, h, cx, src_y)
            } else {
                let mut acc = 0i32;
                for (k, &tap) in taps_x.iter().enumerate() {
                    acc += tap * fetch(plane, stride, w, h, cx + k as i32 - 2, src_y);
                }
                clamp_u8((acc + 2) >> 2)
            };
            tmp[ty * bw + x] = v;
        }
    }
    for y in 0..bh {
        for x in 0..bw {
            let v = if fy == 0 {
                tmp[(y + ext_top) * bw + x]
            } else {
                let mut acc = 0i32;
                for (k, &tap) in taps_y.iter().enumerate() {
                    acc += tap * tmp[(y + ext_top + k - 2) * bw + x];
                }
                clamp_u8((acc + 2) >> 2)
            };
            out[y * bw + x] = v;
        }
    }
}

/// Interpolate a chroma block. Chroma motion vectors are the luma MV
/// halved (1/4-pel in chroma units); VP8 uses bilinear interpolation
/// with weights derived from the fractional parts.
pub fn interpolate_chroma(
    plane: &[i32],
    stride: usize,
    w: usize,
    h: usize,
    base_x: i32,
    base_y: i32,
    mvx: i32,
    mvy: i32,
    bw: usize,
    bh: usize,
    out: &mut [i32],
) {
    // Chroma MV in 1/8 units of chroma pixels: (mv + 1) >> 1 approx
    // (spec: cmv = mv >> 1 with fraction mapping).
    let cmvx = mvx >> 1;
    let cmvy = mvy >> 1;
    let ix = cmvx >> 2;
    let iy = cmvy >> 2;
    let fx = (cmvx & 3) as i32; // 0..3 in quarter-pel units
    let fy = (cmvy & 3) as i32;
    let sx = base_x + ix;
    let sy = base_y + iy;
    for y in 0..bh {
        for x in 0..bw {
            let cx = sx + x as i32;
            let cy = sy + y as i32;
            let p00 = fetch(plane, stride, w, h, cx, cy);
            let p10 = fetch(plane, stride, w, h, cx + 1, cy);
            let p01 = fetch(plane, stride, w, h, cx, cy + 1);
            let p11 = fetch(plane, stride, w, h, cx + 1, cy + 1);
            let wx = fx;
            let wy = fy;
            let top = (p00 * (4 - wx) + p10 * wx + 2) >> 2;
            let bot = (p01 * (4 - wx) + p11 * wx + 2) >> 2;
            let v = (top * (4 - wy) + bot * wy + 2) >> 2;
            out[y * bw + x] = clamp_u8(v);
        }
    }
}
