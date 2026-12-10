//! Intra prediction (RFC 6386 section 12) and inter sub-pel
//! interpolation (section 18.3).
//!
//! Border conventions (section 12): pixels above the top row are 127,
//! pixels left of the left edge are 129, with the DC_PRED duplication
//! fixups of the reference `predict.c` (for DC_PRED on the top row the
//! above row duplicates the left column, and vice versa on the left
//! edge), which makes the plain "average of above row and left
//! column" DC formula produce the averaging rules of section 12.2.

use crate::tables::{SUBPEL_BICUBIC, SUBPEL_BILINEAR};

pub const DC_PRED: u32 = 0;
pub const V_PRED: u32 = 1;
pub const H_PRED: u32 = 2;
pub const TM_PRED: u32 = 3;
pub const B_PRED: u32 = 4;

fn clamp255(v: i32) -> i32 {
    v.clamp(0, 255)
}

/// Sample a plane with edge replication.
pub fn fetch(plane: &[i32], stride: usize, pw: usize, ph: usize, x: i32, y: i32) -> i32 {
    let cx = x.clamp(0, pw as i32 - 1) as usize;
    let cy = y.clamp(0, ph as i32 - 1) as usize;
    plane[cy * stride + cx]
}

/// Above row + left column + corner for an n×n block at (bx, by),
/// with the section 12 border fills for the given mode.
fn borders(
    plane: &[i32],
    stride: usize,
    pw: usize,
    ph: usize,
    bx: usize,
    by: usize,
    n: usize,
    dc_mode: bool,
) -> (Vec<i32>, Vec<i32>, i32) {
    let above_actual: Vec<i32> = (0..n)
        .map(|i| fetch(plane, stride, pw, ph, bx as i32 + i as i32, by as i32 - 1))
        .collect();
    let left_actual: Vec<i32> = (0..n)
        .map(|i| fetch(plane, stride, pw, ph, bx as i32 - 1, by as i32 + i as i32))
        .collect();
    let above: Vec<i32> = (0..n)
        .map(|i| {
            if by > 0 {
                above_actual[i]
            } else if dc_mode && bx > 0 {
                left_actual[i]
            } else {
                127
            }
        })
        .collect();
    let left: Vec<i32> = (0..n)
        .map(|i| {
            if bx > 0 {
                left_actual[i]
            } else if dc_mode && by > 0 {
                above_actual[i]
            } else {
                129
            }
        })
        .collect();
    let corner = if by == 0 {
        127
    } else if bx == 0 {
        129
    } else {
        fetch(plane, stride, pw, ph, bx as i32 - 1, by as i32 - 1)
    };
    (above, left, corner)
}

/// Predict an n×n block (n = 16 luma or 8 chroma) in mode
/// DC/V/H/TM_PRED (0..3). Returns n*n samples.
pub fn predict_block(
    mode: u32,
    plane: &[i32],
    stride: usize,
    pw: usize,
    ph: usize,
    bx: usize,
    by: usize,
    n: usize,
) -> Vec<i32> {
    let (above, left, corner) = borders(plane, stride, pw, ph, bx, by, n, mode == DC_PRED);
    let mut out = vec![0i32; n * n];
    match mode {
        DC_PRED => {
            let shf = (2 * n).trailing_zeros();
            let sum: i32 = above.iter().sum::<i32>() + left.iter().sum::<i32>();
            let dc = (sum + (1 << (shf - 1))) >> shf;
            out.fill(dc);
        }
        V_PRED => {
            for y in 0..n {
                out[y * n..(y + 1) * n].copy_from_slice(&above);
            }
        }
        H_PRED => {
            for y in 0..n {
                for x in 0..n {
                    out[y * n + x] = left[y];
                }
            }
        }
        _ => {
            // TM_PRED
            for y in 0..n {
                for x in 0..n {
                    out[y * n + x] = clamp255(left[y] + above[x] - corner);
                }
            }
        }
    }
    out
}

fn avg2(x: i32, y: i32) -> i32 {
    (x + y + 1) >> 1
}

fn avg3(x: i32, y: i32, z: i32) -> i32 {
    (x + y + y + z + 2) >> 2
}

/// Predict one 4x4 subblock in B_PRED mode `mode` (0=B_DC .. 9=B_HU,
/// RFC 6386 section 11.2 enumeration), following the pseudocode of
/// section 12.3. `mb_x`/`mb_y`/`mb_cols` give the macroblock position
/// for the above-right extra-pixel rules.
pub fn predict_b_block(
    mode: u32,
    plane: &[i32],
    stride: usize,
    pw: usize,
    ph: usize,
    bx: usize,
    by: usize,
    mb_x: usize,
    mb_y: usize,
    mb_cols: usize,
) -> [[i32; 4]; 4] {
    let sx = (bx / 4) % 4;
    // A[0..8]: row above the subblock (A[4..8] are above-right pixels).
    let mut a = [127i32; 8];
    if by > 0 {
        for i in 0..8 {
            if sx == 3 && i >= 4 {
                continue; // filled below from the MB-top extra pixels
            }
            a[i] = fetch(plane, stride, pw, ph, bx as i32 + i as i32, by as i32 - 1);
        }
        if sx == 3 {
            // Extra pixels at MB-relative (-1, 16..19); repeated from
            // (-1, 15) at the right frame edge (section 12.3).
            for i in 0..4 {
                a[4 + i] = if mb_x + 1 >= mb_cols {
                    fetch(
                        plane,
                        stride,
                        pw,
                        ph,
                        (mb_x * 16 + 15) as i32,
                        (mb_y * 16) as i32 - 1,
                    )
                } else {
                    fetch(
                        plane,
                        stride,
                        pw,
                        ph,
                        (mb_x * 16 + 16 + i) as i32,
                        (mb_y * 16) as i32 - 1,
                    )
                };
            }
        }
    }
    if by == 0 {
        a = [127; 8];
    }
    // L[0..8]: column left of the subblock (values 129 at the left edge).
    let mut l = [129i32; 8];
    if bx > 0 {
        for i in 0..8 {
            l[i] = fetch(plane, stride, pw, ph, bx as i32 - 1, by as i32 + i as i32);
        }
    }
    // P: corner pixel above-left.
    let p = if by == 0 {
        127
    } else if bx == 0 {
        129
    } else {
        fetch(plane, stride, pw, ph, bx as i32 - 1, by as i32 - 1)
    };
    // E array of section 12.3: E[0..4] = L[3],L[2],L[1],L[0]; E[4]=P;
    // E[5..9] = A[0..4].
    let e = [l[3], l[2], l[1], l[0], p, a[0], a[1], a[2], a[3]];
    let avg3p_a = |k: usize| -> i32 {
        // avg3p(A + k): A[-1] is P, A[8] only reached via avg3(A6,A7,A7) cases.
        let get = |idx: i32| -> i32 {
            if idx < 0 {
                p
            } else {
                a[idx as usize]
            }
        };
        avg3(get(k as i32 - 1), get(k as i32), get(k as i32 + 1))
    };
    let avg3p_l = |k: usize| -> i32 {
        let get = |idx: i32| -> i32 {
            if idx < 0 {
                p
            } else {
                l[idx as usize]
            }
        };
        avg3(get(k as i32 - 1), get(k as i32), get(k as i32 + 1))
    };
    let avg3p_e = |k: usize| avg3(e[k - 1], e[k], e[k + 1]);
    let avg2p_e = |k: usize| avg2(e[k], e[k + 1]);

    let mut b = [[0i32; 4]; 4];
    match mode {
        0 => {
            // B_DC_PRED
            let v = (a[0..4].iter().sum::<i32>() + l[0..4].iter().sum::<i32>() + 4) >> 3;
            for row in b.iter_mut() {
                row.fill(v);
            }
        }
        1 => {
            // B_TM_PRED
            for r in 0..4 {
                for c in 0..4 {
                    b[r][c] = clamp255(l[r] + a[c] - p);
                }
            }
        }
        2 => {
            // B_VE_PRED
            for c in 0..4 {
                let v = avg3p_a(c);
                for r in 0..4 {
                    b[r][c] = v;
                }
            }
        }
        3 => {
            // B_HE_PRED
            let mut v = avg3(l[2], l[3], l[3]);
            let mut r = 3i32;
            loop {
                b[r as usize] = [v; 4];
                if r == 0 {
                    break;
                }
                r -= 1;
                v = avg3p_l(r as usize);
            }
        }
        4 => {
            // B_LD_PRED
            b[0][0] = avg3p_a(1);
            b[0][1] = avg3p_a(2);
            b[1][0] = avg3p_a(2);
            b[0][2] = avg3p_a(3);
            b[1][1] = avg3p_a(3);
            b[2][0] = avg3p_a(3);
            b[0][3] = avg3p_a(4);
            b[1][2] = avg3p_a(4);
            b[2][1] = avg3p_a(4);
            b[3][0] = avg3p_a(4);
            b[1][3] = avg3p_a(5);
            b[2][2] = avg3p_a(5);
            b[3][1] = avg3p_a(5);
            b[2][3] = avg3p_a(6);
            b[3][2] = avg3p_a(6);
            b[3][3] = avg3(a[6], a[7], a[7]);
        }
        5 => {
            // B_RD_PRED
            b[3][0] = avg3p_e(1);
            b[3][1] = avg3p_e(2);
            b[2][0] = avg3p_e(2);
            b[3][2] = avg3p_e(3);
            b[2][1] = avg3p_e(3);
            b[1][0] = avg3p_e(3);
            b[3][3] = avg3p_e(4);
            b[2][2] = avg3p_e(4);
            b[1][1] = avg3p_e(4);
            b[0][0] = avg3p_e(4);
            b[2][3] = avg3p_e(5);
            b[1][2] = avg3p_e(5);
            b[0][1] = avg3p_e(5);
            b[1][3] = avg3p_e(6);
            b[0][2] = avg3p_e(6);
            b[0][3] = avg3p_e(7);
        }
        6 => {
            // B_VR_PRED
            b[3][0] = avg3p_e(2);
            b[2][0] = avg3p_e(3);
            b[3][1] = avg3p_e(4);
            b[1][0] = avg3p_e(4);
            b[2][1] = avg2p_e(4);
            b[0][0] = avg2p_e(4);
            b[3][2] = avg3p_e(5);
            b[1][1] = avg3p_e(5);
            b[2][2] = avg2p_e(5);
            b[0][1] = avg2p_e(5);
            b[3][3] = avg3p_e(6);
            b[1][2] = avg3p_e(6);
            b[2][3] = avg2p_e(6);
            b[0][2] = avg2p_e(6);
            b[1][3] = avg3p_e(7);
            b[0][3] = avg2p_e(7);
        }
        7 => {
            // B_VL_PRED
            b[0][0] = avg2(a[0], a[1]);
            b[1][0] = avg3p_a(1);
            b[2][0] = avg2(a[1], a[2]);
            b[0][1] = avg2(a[1], a[2]);
            b[1][1] = avg3p_a(2);
            b[3][0] = avg3p_a(2);
            b[2][1] = avg2(a[2], a[3]);
            b[0][2] = avg2(a[2], a[3]);
            b[3][1] = avg3p_a(3);
            b[1][2] = avg3p_a(3);
            b[2][2] = avg2(a[3], a[4]);
            b[0][3] = avg2(a[3], a[4]);
            b[3][2] = avg3p_a(4);
            b[1][3] = avg3p_a(4);
            b[2][3] = avg3p_a(5);
            b[3][3] = avg3p_a(6);
        }
        8 => {
            // B_HD_PRED
            b[3][0] = avg2(e[0], e[1]);
            b[3][1] = avg3p_e(1);
            b[2][0] = avg2p_e(1);
            b[3][2] = avg2p_e(1);
            b[2][1] = avg3p_e(2);
            b[3][3] = avg3p_e(2);
            b[2][2] = avg2p_e(2);
            b[1][0] = avg2p_e(2);
            b[2][3] = avg3p_e(3);
            b[1][1] = avg3p_e(3);
            b[1][2] = avg2p_e(3);
            b[0][0] = avg2p_e(3);
            b[1][3] = avg3p_e(4);
            b[0][1] = avg3p_e(4);
            b[0][2] = avg3p_e(5);
            b[0][3] = avg3p_e(6);
        }
        _ => {
            // B_HU_PRED (9)
            b[0][0] = avg2(l[0], l[1]);
            b[0][1] = avg3p_l(1);
            b[0][2] = avg2(l[1], l[2]);
            b[1][0] = avg2(l[1], l[2]);
            b[0][3] = avg3p_l(2);
            b[1][1] = avg3p_l(2);
            b[1][2] = avg2(l[2], l[3]);
            b[2][0] = avg2(l[2], l[3]);
            let v = avg3(l[2], l[3], l[3]);
            b[1][3] = v;
            b[2][1] = v;
            b[2][2] = l[3];
            b[2][3] = l[3];
            for c in 0..4 {
                b[3][c] = l[3];
            }
        }
    }
    b
}

// ---------------------------------------------------------------------
// Inter sub-pel interpolation (RFC 6386 section 18.3)

fn interp1d(fil: &[i32; 6], samples: [i32; 6]) -> i32 {
    let mut a: i32 = 0;
    for i in 0..6 {
        a += samples[i] * fil[i];
    }
    clamp255((a + 64) >> 7)
}

/// Interpolate one bw×bh block from a reference plane.
/// `origin_x/origin_y` is the integer pixel origin (subblock origin
/// plus the integer part of the MV); `mvx/mvy` are the full MV
/// components in 1/8-pixel units. `bicubic` selects the section 18.3
/// tap set (version 0: bicubic, otherwise bilinear). Out-of-frame
/// samples replicate the frame edge (reference border buffers).
pub fn interpolate_block(
    plane: &[i32],
    stride: usize,
    pw: usize,
    ph: usize,
    origin_x: i32,
    origin_y: i32,
    mvx: i32,
    mvy: i32,
    bw: usize,
    bh: usize,
    bicubic: bool,
    out: &mut [i32],
) {
    let fx = (mvx & 7) as usize;
    let fy = (mvy & 7) as usize;
    let fil_x = if bicubic {
        &SUBPEL_BICUBIC[fx]
    } else {
        &SUBPEL_BILINEAR[fx]
    };
    let fil_y = if bicubic {
        &SUBPEL_BICUBIC[fy]
    } else {
        &SUBPEL_BILINEAR[fy]
    };
    // Horizontal pass over bh+5 rows (2 above, 3 below), then vertical.
    let rows = bh + 5;
    let mut tmp = vec![0i32; rows * bw];
    for r in 0..rows {
        let sy = origin_y + r as i32 - 2;
        for x in 0..bw {
            let cx = origin_x + x as i32;
            let mut samples = [0i32; 6];
            for k in 0..6 {
                samples[k] = fetch(plane, stride, pw, ph, cx + k as i32 - 2, sy);
            }
            tmp[r * bw + x] = interp1d(fil_x, samples);
        }
    }
    for y in 0..bh {
        for x in 0..bw {
            let mut samples = [0i32; 6];
            for k in 0..6 {
                samples[k] = tmp[(y + k) * bw + x];
            }
            out[y * bw + x] = interp1d(fil_y, samples);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_top_left_is_128() {
        let plane = vec![0i32; 16 * 16];
        let out = predict_block(DC_PRED, &plane, 16, 16, 16, 0, 0, 16);
        assert!(out.iter().all(|&v| v == 128), "{out:?}");
    }

    #[test]
    fn interp_integer_mv_copies() {
        let plane: Vec<i32> = (0..16 * 16).map(|i| (i % 251) as i32).collect();
        let mut out = vec![0i32; 16];
        interpolate_block(&plane, 16, 16, 16, 4, 4, 0, 0, 4, 4, true, &mut out);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(out[y * 4 + x], plane[(4 + y) * 16 + 4 + x]);
            }
        }
    }
}
