//! Inter prediction sample generation (H.264 8.4.2.2): luma 6-tap
//! fractional interpolation, 4:2:0 chroma bilinear interpolation, and
//! the weighted sample prediction of 8.4.2.3.

use crate::picture::Plane;

/// Gather a (w+5)x(h+5) window (row stride `ww`) whose sample (2,2) is
/// reference sample (x0, y0), clamping coordinates into the picture
/// (8-228/8-229).
fn gather_stride(plane: &Plane, x0: i32, y0: i32, w: usize, h: usize, out: &mut [i32], ww: usize) {
    let cols = w + 5;
    let pw = plane.width as i32;
    let ph = plane.height as i32;
    let inside = x0 - 2 >= 0 && y0 - 2 >= 0 && x0 + w as i32 + 3 <= pw && y0 + h as i32 + 3 <= ph;
    for yy in 0..h + 5 {
        let sy = y0 - 2 + yy as i32;
        if inside {
            let row = &plane.data[sy as usize * plane.width + (x0 - 2) as usize..][..cols];
            for (o, &s) in out[yy * ww..yy * ww + cols].iter_mut().zip(row) {
                *o = s as i32;
            }
        } else {
            let cy = sy.clamp(0, ph - 1) as usize;
            for xx in 0..cols {
                let cx = (x0 - 2 + xx as i32).clamp(0, pw - 1) as usize;
                out[yy * ww + xx] = plane.data[cy * plane.width + cx] as i32;
            }
        }
    }
}

#[inline]
fn tap(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
    a - 5 * b + 20 * c + 20 * d - 5 * e + f
}

#[inline]
fn clip(v: i32) -> i32 {
    v.clamp(0, 255)
}

/// Luma prediction for a w x h block at integer position (x, y) with
/// quarter-sample motion vector `mv`; output in `out` (stride w).
///
/// Every sample follows 8.4.2.2.1: b and h are the rounded, clipped
/// horizontal / vertical 6-tap half samples, j the centre sample from
/// the vertical 6-tap over the unrounded horizontal sums, and the
/// quarter positions average two of {G, b, h, j, s, m}. Each fractional
/// case gets its own loop so no per-sample dispatch remains.
pub fn mc_luma(plane: &Plane, x: i32, y: i32, w: usize, h: usize, mv: [i32; 2], out: &mut [u8]) {
    const WW: usize = 21;
    let xi = x + (mv[0] >> 2);
    let yi = y + (mv[1] >> 2);
    let fx = (mv[0] & 3) as usize;
    let fy = (mv[1] & 3) as usize;
    let mut win = [0i32; WW * WW];
    gather_stride(plane, xi, yi, w, h, &mut win, WW);
    // Full sample G at block (xx, yy): win[(yy + 2) * WW + xx + 2].
    let hor = |r: usize, xx: usize| -> i32 {
        let k = r * WW + xx;
        tap(
            win[k],
            win[k + 1],
            win[k + 2],
            win[k + 3],
            win[k + 4],
            win[k + 5],
        )
    };
    let ver = |yy: usize, c: usize| -> i32 {
        let k = yy * WW + c;
        tap(
            win[k],
            win[k + WW],
            win[k + 2 * WW],
            win[k + 3 * WW],
            win[k + 4 * WW],
            win[k + 5 * WW],
        )
    };
    match (fx, fy) {
        (0, 0) => {
            for yy in 0..h {
                for xx in 0..w {
                    out[yy * w + xx] = win[(yy + 2) * WW + xx + 2] as u8;
                }
            }
        }
        (_, 0) => {
            // a / b / c: horizontal half sample, averaged with G or G+1.
            let gx = if fx == 3 { 3 } else { 2 };
            for yy in 0..h {
                for xx in 0..w {
                    let b = clip((hor(yy + 2, xx) + 16) >> 5);
                    out[yy * w + xx] = if fx == 2 {
                        b
                    } else {
                        (b + win[(yy + 2) * WW + xx + gx] + 1) >> 1
                    } as u8;
                }
            }
        }
        (0, _) => {
            // d / h / n: vertical half sample, averaged with G or G below.
            let gy = if fy == 3 { 3 } else { 2 };
            for yy in 0..h {
                for xx in 0..w {
                    let v = clip((ver(yy, xx + 2) + 16) >> 5);
                    out[yy * w + xx] = if fy == 2 {
                        v
                    } else {
                        (v + win[(yy + gy) * WW + xx + 2] + 1) >> 1
                    } as u8;
                }
            }
        }
        (1 | 3, 1 | 3) => {
            // e / g / p / r: average of b (row yy or yy+1) and h (column xx or xx+1).
            let by = if fy == 3 { 3 } else { 2 };
            let hx = if fx == 3 { 3 } else { 2 };
            for yy in 0..h {
                for xx in 0..w {
                    let b = clip((hor(yy + by, xx) + 16) >> 5);
                    let v = clip((ver(yy, xx + hx) + 16) >> 5);
                    out[yy * w + xx] = ((b + v + 1) >> 1) as u8;
                }
            }
        }
        _ => {
            // Positions involving j: (2, 1..3) and (1 | 3, 2).
            let mut b1 = [0i32; WW * 16];
            for r in 0..h + 5 {
                for xx in 0..w {
                    b1[r * 16 + xx] = hor(r, xx);
                }
            }
            for yy in 0..h {
                for xx in 0..w {
                    let k = yy * 16 + xx;
                    let jv = clip(
                        (tap(
                            b1[k],
                            b1[k + 16],
                            b1[k + 32],
                            b1[k + 48],
                            b1[k + 64],
                            b1[k + 80],
                        ) + 512)
                            >> 10,
                    );
                    let v = match (fx, fy) {
                        (2, 2) => jv,
                        (2, 1) => (jv + clip((b1[(yy + 2) * 16 + xx] + 16) >> 5) + 1) >> 1,
                        (2, _) => (jv + clip((b1[(yy + 3) * 16 + xx] + 16) >> 5) + 1) >> 1,
                        (1, _) => (jv + clip((ver(yy, xx + 2) + 16) >> 5) + 1) >> 1,
                        _ => (jv + clip((ver(yy, xx + 3) + 16) >> 5) + 1) >> 1,
                    };
                    out[yy * w + xx] = v as u8;
                }
            }
        }
    }
}

/// 4:2:0 chroma prediction for a cw x ch block at chroma position
/// (cx, cy); `mv` is the luma vector, i.e. eighth-sample chroma units.
pub fn mc_chroma(
    plane: &Plane,
    cx: i32,
    cy: i32,
    cw: usize,
    ch: usize,
    mv: [i32; 2],
    out: &mut [u8],
) {
    let xi = cx + (mv[0] >> 3);
    let yi = cy + (mv[1] >> 3);
    let fx = mv[0] & 7;
    let fy = mv[1] & 7;
    let pw = plane.width as i32;
    let ph = plane.height as i32;
    // (cw + 1) x (ch + 1) window with picture-edge clamping (8-239/8-240).
    let mut win = [0i32; 9 * 9];
    let inside = xi >= 0 && yi >= 0 && xi + cw as i32 + 1 <= pw && yi + ch as i32 + 1 <= ph;
    for yy in 0..=ch {
        let sy = if inside {
            (yi + yy as i32) as usize
        } else {
            (yi + yy as i32).clamp(0, ph - 1) as usize
        };
        for xx in 0..=cw {
            let sx = if inside {
                (xi + xx as i32) as usize
            } else {
                (xi + xx as i32).clamp(0, pw - 1) as usize
            };
            win[yy * 9 + xx] = plane.data[sy * plane.width + sx] as i32;
        }
    }
    let (wa, wb, wc, wd) = ((8 - fx) * (8 - fy), fx * (8 - fy), (8 - fx) * fy, fx * fy);
    for yy in 0..ch {
        for xx in 0..cw {
            let k = yy * 9 + xx;
            let v = (wa * win[k] + wb * win[k + 1] + wc * win[k + 9] + wd * win[k + 10] + 32) >> 6;
            out[yy * cw + xx] = v as u8;
        }
    }
}

/// One explicit/implicit weight (8.4.2.3): weight w, offset o, logWD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weight {
    pub w: i32,
    pub o: i32,
    pub log_wd: u32,
}

/// Single-list weighted prediction (8-270, 8-271).
pub fn weight_uni(dst: &mut [u8], src: &[u8], wt: Weight) {
    if wt.log_wd >= 1 {
        let round = 1 << (wt.log_wd - 1);
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = clip(((s as i32 * wt.w + round) >> wt.log_wd) + wt.o) as u8;
        }
    } else {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = clip(s as i32 * wt.w + wt.o) as u8;
        }
    }
}

/// Bi-predictive weighted prediction (8-272).
pub fn weight_bi(dst: &mut [u8], a: &[u8], b: &[u8], w0: Weight, w1: Weight) {
    let log_wd = w0.log_wd;
    let round = 1 << log_wd;
    let off = (w0.o + w1.o + 1) >> 1;
    for ((d, &p0), &p1) in dst.iter_mut().zip(a).zip(b) {
        *d = clip(((p0 as i32 * w0.w + p1 as i32 * w1.w + round) >> (log_wd + 1)) + off) as u8;
    }
}

/// Default bi-prediction average (8-269).
pub fn average(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, &p0), &p1) in dst.iter_mut().zip(a).zip(b) {
        *d = ((p0 as u16 + p1 as u16 + 1) >> 1) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(w: usize, h: usize) -> Plane {
        let mut p = Plane::new(w, h);
        for y in 0..h {
            for x in 0..w {
                p.data[y * w + x] = ((x * 7 + y * 3) % 251) as u8;
            }
        }
        p
    }

    #[test]
    fn integer_vector_copies_samples() {
        let p = ramp(32, 32);
        let mut out = [0u8; 16];
        mc_luma(&p, 8, 8, 4, 4, [8, -4], &mut out);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(out[y * 4 + x], p.data[(8 + y - 1) * 32 + 8 + x + 2]);
            }
        }
    }

    #[test]
    fn half_sample_of_flat_area_is_flat() {
        let mut p = Plane::new(32, 32);
        p.data.iter_mut().for_each(|v| *v = 77);
        let mut out = [0u8; 64];
        for fx in 0..4 {
            for fy in 0..4 {
                mc_luma(&p, 4, 4, 8, 8, [fx, fy], &mut out);
                assert!(out.iter().all(|&v| v == 77), "({fx},{fy})");
            }
        }
    }

    #[test]
    fn chroma_eighth_sample_blend() {
        let mut p = Plane::new(8, 8);
        for y in 0..8 {
            for x in 0..8 {
                p.data[y * 8 + x] = if x < 4 { 0 } else { 64 };
            }
        }
        let mut out = [0u8; 1];
        // Position 3 + 4/8: halfway between 0 and 64.
        mc_chroma(&p, 3, 0, 1, 1, [4, 0], &mut out);
        assert_eq!(out[0], 32);
    }

    #[test]
    fn default_weights_are_identity() {
        let src: Vec<u8> = (0..=255).collect();
        let mut dst = vec![0u8; 256];
        for log_wd in 0..8 {
            weight_uni(
                &mut dst,
                &src,
                Weight {
                    w: 1 << log_wd,
                    o: 0,
                    log_wd,
                },
            );
            assert_eq!(dst, src);
        }
    }
}
