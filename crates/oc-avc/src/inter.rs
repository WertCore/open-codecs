//! Inter prediction sample generation (H.264 8.4.2.2): luma 6-tap
//! fractional interpolation, 4:2:0 chroma bilinear interpolation, and
//! the weighted sample prediction of 8.4.2.3.

use crate::picture::Plane;

/// Gather a (w+5)x(h+5) window whose sample (2,2) is reference sample
/// (x0, y0), clamping coordinates into the picture (8-228/8-229).
fn gather(plane: &Plane, x0: i32, y0: i32, w: usize, h: usize, out: &mut [i32]) {
    let ww = w + 5;
    let pw = plane.width as i32;
    let ph = plane.height as i32;
    let inside = x0 - 2 >= 0 && y0 - 2 >= 0 && x0 + w as i32 + 3 <= pw && y0 + h as i32 + 3 <= ph;
    for yy in 0..h + 5 {
        let sy = y0 - 2 + yy as i32;
        if inside {
            let row = &plane.data[sy as usize * plane.width + (x0 - 2) as usize..][..ww];
            for (o, &s) in out[yy * ww..yy * ww + ww].iter_mut().zip(row) {
                *o = s as i32;
            }
        } else {
            let cy = sy.clamp(0, ph - 1) as usize;
            for xx in 0..ww {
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
pub fn mc_luma(plane: &Plane, x: i32, y: i32, w: usize, h: usize, mv: [i32; 2], out: &mut [u8]) {
    let xi = x + (mv[0] >> 2);
    let yi = y + (mv[1] >> 2);
    let fx = (mv[0] & 3) as usize;
    let fy = (mv[1] & 3) as usize;
    let ww = w + 5;
    let mut win = [0i32; 21 * 21];
    gather(plane, xi, yi, w, h, &mut win);
    let g = |xx: usize, yy: usize| win[(yy + 2) * ww + xx + 2];
    if fx == 0 && fy == 0 {
        for yy in 0..h {
            for xx in 0..w {
                out[yy * w + xx] = g(xx, yy) as u8;
            }
        }
        return;
    }
    // Horizontal half-sample b at (xx + 1/2, yy) for row offset dy, and
    // vertical half-sample h at (xx, yy + 1/2) for column offset dx.
    let b1 = |xx: usize, yy: isize| -> i32 {
        let r = ((yy + 2) as usize) * ww + xx;
        tap(win[r], win[r + 1], win[r + 2], win[r + 3], win[r + 4], win[r + 5])
    };
    let h1 = |xx: isize, yy: usize| -> i32 {
        let c = (xx + 2) as usize;
        tap(win[yy * ww + c], win[(yy + 1) * ww + c], win[(yy + 2) * ww + c], win[(yy + 3) * ww + c], win[(yy + 4) * ww + c], win[(yy + 5) * ww + c])
    };
    let bh = |xx: usize, yy: usize, dy: isize| clip((b1(xx, yy as isize + dy) + 16) >> 5);
    let hv = |xx: usize, yy: usize, dx: isize| clip((h1(xx as isize + dx, yy) + 16) >> 5);
    let j = |xx: usize, yy: usize| -> i32 {
        // j1 from the unrounded horizontal intermediates of rows -2..+3.
        let v = tap(
            b1(xx, yy as isize - 2),
            b1(xx, yy as isize - 1),
            b1(xx, yy as isize),
            b1(xx, yy as isize + 1),
            b1(xx, yy as isize + 2),
            b1(xx, yy as isize + 3),
        );
        clip((v + 512) >> 10)
    };
    for yy in 0..h {
        for xx in 0..w {
            let v = match (fx, fy) {
                (0, 1) => (g(xx, yy) + hv(xx, yy, 0) + 1) >> 1,
                (0, 2) => hv(xx, yy, 0),
                (0, 3) => (g(xx, yy + 1) + hv(xx, yy, 0) + 1) >> 1,
                (1, 0) => (g(xx, yy) + bh(xx, yy, 0) + 1) >> 1,
                (2, 0) => bh(xx, yy, 0),
                (3, 0) => (g(xx + 1, yy) + bh(xx, yy, 0) + 1) >> 1,
                (1, 1) => (bh(xx, yy, 0) + hv(xx, yy, 0) + 1) >> 1,
                (3, 1) => (bh(xx, yy, 0) + hv(xx, yy, 1) + 1) >> 1,
                (1, 3) => (hv(xx, yy, 0) + bh(xx, yy, 1) + 1) >> 1,
                (3, 3) => (hv(xx, yy, 1) + bh(xx, yy, 1) + 1) >> 1,
                (2, 2) => j(xx, yy),
                (2, 1) => (bh(xx, yy, 0) + j(xx, yy) + 1) >> 1,
                (2, 3) => (j(xx, yy) + bh(xx, yy, 1) + 1) >> 1,
                (1, 2) => (hv(xx, yy, 0) + j(xx, yy) + 1) >> 1,
                _ => (j(xx, yy) + hv(xx, yy, 1) + 1) >> 1, // (3, 2)
            };
            out[yy * w + xx] = v as u8;
        }
    }
}

/// 4:2:0 chroma prediction for a cw x ch block at chroma position
/// (cx, cy); `mv` is the luma vector, i.e. eighth-sample chroma units.
pub fn mc_chroma(plane: &Plane, cx: i32, cy: i32, cw: usize, ch: usize, mv: [i32; 2], out: &mut [u8]) {
    let xi = cx + (mv[0] >> 3);
    let yi = cy + (mv[1] >> 3);
    let fx = mv[0] & 7;
    let fy = mv[1] & 7;
    let pw = plane.width as i32;
    let ph = plane.height as i32;
    let at = |x: i32, y: i32| -> i32 { plane.data[y.clamp(0, ph - 1) as usize * plane.width + x.clamp(0, pw - 1) as usize] as i32 };
    let (wa, wb, wc, wd) = ((8 - fx) * (8 - fy), fx * (8 - fy), (8 - fx) * fy, fx * fy);
    for yy in 0..ch as i32 {
        for xx in 0..cw as i32 {
            let (x, y) = (xi + xx, yi + yy);
            let v = (wa * at(x, y) + wb * at(x + 1, y) + wc * at(x, y + 1) + wd * at(x + 1, y + 1) + 32) >> 6;
            out[(yy as usize) * cw + xx as usize] = v as u8;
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
            weight_uni(&mut dst, &src, Weight { w: 1 << log_wd, o: 0, log_wd });
            assert_eq!(dst, src);
        }
    }
}
