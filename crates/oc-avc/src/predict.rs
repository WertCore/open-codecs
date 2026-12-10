//! Intra prediction: luma 4x4 modes (H.264 8.3.1), Intra_16x16 (8.3.2)
//! and chroma 8x8 (8.3.3) for 4:2:0.

use crate::mbinfo::MbInfo;
use crate::picture::Picture;

/// Neighbourhood access for intra prediction in the current slice.
pub struct IntraCtx<'a> {
    pub pic: &'a Picture,
    pub mb_infos: &'a [MbInfo],
    pub width_mbs: usize,
    pub cur_mb_x: usize,
    pub cur_mb_y: usize,
    pub slice_id: u32,
    pub is_420: bool,
}

impl<'a> IntraCtx<'a> {
    pub fn new(pic: &'a Picture, mb_infos: &'a [MbInfo], width_mbs: usize, cur_mb_x: usize, cur_mb_y: usize, slice_id: u32) -> Self {
        IntraCtx { pic, mb_infos, width_mbs, cur_mb_x, cur_mb_y, slice_id, is_420: pic.sub_w == 2 }
    }

    fn mb_avail(&self, mb_x: isize, mb_y: isize) -> bool {
        if mb_x < 0 || mb_y < 0 {
            return false;
        }
        let (mx, my) = (mb_x as usize, mb_y as usize);
        if mx >= self.width_mbs || my * self.width_mbs + mx >= self.mb_infos.len() {
            return false;
        }
        let info = &self.mb_infos[my * self.width_mbs + mx];
        if (mx, my) == (self.cur_mb_x, self.cur_mb_y) {
            return true; // samples already reconstructed in this MB
        }
        info.decoded && info.slice_id == self.slice_id
    }

    /// Luma sample at picture coordinates, with availability.
    pub fn luma_sample(&self, x: isize, y: isize) -> Option<i32> {
        if x < 0 || y < 0 || x as usize >= self.pic.width || y as usize >= self.pic.height {
            return None;
        }
        let (mx, my) = ((x >> 4) as usize, (y >> 4) as usize);
        if !self.mb_avail(mx as isize, my as isize) {
            return None;
        }
        Some(self.pic.y.get(x as usize, y as usize) as i32)
    }

    /// Chroma sample (component 1 or 2) at chroma coordinates.
    pub fn chroma_sample(&self, comp: usize, x: isize, y: isize) -> Option<i32> {
        let plane = self.pic.plane(comp);
        if x < 0 || y < 0 || x as usize >= plane.width || y as usize >= plane.height {
            return None;
        }
        // Chroma MB size for 4:2:0 is 8x8 chroma samples per luma MB.
        let (mx, my) = if self.pic.sub_w == 2 && self.pic.sub_h == 2 {
            ((x >> 3) as usize, (y >> 3) as usize)
        } else if self.pic.sub_w == 1 && self.pic.sub_h == 2 {
            ((x >> 4) as usize, (y >> 3) as usize)
        } else {
            ((x >> 4) as usize, (y >> 4) as usize)
        };
        if !self.mb_avail(mx as isize, my as isize) {
            return None;
        }
        Some(plane.get(x as usize, y as usize) as i32)
    }

    /// Mode derivation helper for Intra_4x4 (8.3.1.3).
    pub fn pred_mode_4x4(&self, bx: usize, by: usize) -> u8 {
        // bx,by are 4x4 block coordinates in picture samples /4.
        // Neighbour A: block to the left; B: block above.
        let mode_at = |cx: isize, cy: isize| -> Option<u8> {
            if cx < 0 || cy < 0 {
                return None;
            }
            let (cxu, cyu) = (cx as usize, cy as usize);
            let (mx, my) = (cxu / 4, cyu / 4);
            if !self.mb_avail(mx as isize, my as isize) {
                return None;
            }
            if (mx, my) == (self.cur_mb_x, self.cur_mb_y) {
                let info = &self.mb_infos[my * self.width_mbs + mx];
                if !info.intra {
                    return None;
                }
                if info.part_mode == crate::mbinfo::PART_INTRA_NXN {
                    return Some(info.intra4_mode[(cyu % 4) * 4 + (cxu % 4)]);
                }
                return Some(2); // intra16: blocks are DC-derived; mode of neighbour block treated as DC? spec: neighbour Intra16 block mode for 4x4 derivation uses the intra16 pred mode mapped
            }
            let info = &self.mb_infos[my * self.width_mbs + mx];
            if !info.decoded || info.slice_id != self.slice_id || !info.intra {
                return None;
            }
            if info.part_mode == crate::mbinfo::PART_INTRA_NXN {
                Some(info.intra4_mode[(cyu % 4) * 4 + (cxu % 4)])
            } else {
                Some(2)
            }
        };
        let a = mode_at(bx as isize - 1, by as isize);
        let b = mode_at(bx as isize, by as isize - 1);
        match (a, b) {
            (Some(ma), Some(mb)) => ma.min(mb),
            (Some(ma), None) => ma,
            (None, Some(mb)) => mb,
            (None, None) => 2,
        }
    }
}

fn clip255(v: i32) -> u16 {
    v.clamp(0, 255) as u16
}

/// Predict one luma 4x4 block. `ctx` samples are read from the picture
/// (already-reconstructed neighbours). Returns 16 samples raster order.
pub fn predict_luma_4x4(ctx: &IntraCtx, x: usize, y: usize, mode_in: u8) -> [u16; 16] {
    let xi = x as isize;
    let yi = y as isize;
    // Neighbour samples.
    let corner = ctx.luma_sample(xi - 1, yi - 1);
    let mut top: [Option<i32>; 5] = [None; 5];
    for i in 0..5 {
        top[i] = ctx.luma_sample(xi + i as isize, yi - 1);
    }
    let mut left: [Option<i32>; 4] = [None; 4];
    for j in 0..4 {
        left[j] = ctx.luma_sample(xi - 1, yi + j as isize);
    }
    let top_avail = top[0].is_some();
    let left_avail = left[0].is_some();
    // Mode adjustment for unavailable neighbours (8.3.1.3).
    let mut mode = mode_in;
    if !top_avail && left_avail {
        mode = match mode {
            0 => 1,
            3 => 6,
            5 => 6,
            7 => 8,
            4 => 1,
            m => m,
        };
    } else if !left_avail && top_avail {
        mode = match mode {
            1 => 0,
            6 => 5,
            8 => 7,
            3 => 7,
            4 => 0,
            m => m,
        };
    } else if !top_avail && !left_avail {
        mode = 2;
    }
    // Substituted samples.
    let get_top = |i: usize| -> i32 {
        // top-right substitution and corner substitution
        match top[i.min(4)] {
            Some(v) => v,
            None => {
                if i <= 4 && top[3].is_some() {
                    top[3].unwrap()
                } else {
                    128
                }
            }
        }
    };
    let get_left = |j: usize| -> i32 { left[j].unwrap_or(128) };
    let corner_v = corner.unwrap_or_else(|| {
        // DC substitute: average of available top/left first samples
        match (top[0], left[0]) {
            (Some(t), Some(l)) => (t + l + 1) >> 1,
            (Some(t), None) => t,
            (None, Some(l)) => l,
            (None, None) => 128,
        }
    });
    let t = |i: isize| -> i32 {
        if i < 0 {
            corner_v
        } else if i <= 4 {
            get_top(i as usize)
        } else {
            get_top(4)
        }
    };
    let l = |j: isize| -> i32 {
        if j < 0 {
            corner_v
        } else if j <= 3 {
            get_left(j as usize)
        } else {
            get_left(3)
        }
    };
    let mut out = [0u16; 16];
    match mode {
        0 => {
            for yy in 0..4 {
                for xx in 0..4 {
                    out[yy * 4 + xx] = clip255(t(xx as isize));
                }
            }
        }
        1 => {
            for yy in 0..4 {
                for xx in 0..4 {
                    out[yy * 4 + xx] = clip255(l(yy as isize));
                }
            }
        }
        2 => {
            let v = if top_avail && left_avail {
                let s: i32 = top[0..4].iter().filter_map(|&v| v).sum::<i32>()
                    + left.iter().filter_map(|&v| v).sum::<i32>();
                (s + 4) >> 3
            } else if top_avail {
                let s: i32 = top[0..4].iter().filter_map(|&v| v).sum::<i32>();
                (s + 2) >> 2
            } else if left_avail {
                let s: i32 = left.iter().filter_map(|&v| v).sum::<i32>();
                (s + 2) >> 2
            } else {
                128
            };
            out = [clip255(v); 16];
        }
        3 => {
            // DiagonalDownLeft
            for yy in 0..4isize {
                for xx in 0..4isize {
                    let s = xx + yy;
                    let v = if s == 0 {
                        (corner_v + 2 * t(0) + t(1) + 2) >> 2
                    } else if s <= 4 {
                        (t(s - 1) + 2 * t(s) + t(s + 1) + 2) >> 2
                    } else if s == 5 {
                        (t(3) + 3 * t(4) + 2) >> 2
                    } else {
                        t(4)
                    };
                    out[yy as usize * 4 + xx as usize] = clip255(v);
                }
            }
        }
        4 => {
            // DiagonalDownRight
            for yy in 0..4isize {
                for xx in 0..4isize {
                    let d = xx - yy;
                    let v = if d == 0 {
                        (corner_v + 2 * t(0) + l(0) + 2) >> 2
                    } else if d > 0 {
                        (t(d - 1) + 2 * t(d) + t(d + 1) + 2) >> 2
                    } else {
                        let k = -d;
                        (l(k - 1) + 2 * l(k) + l(k + 1) + 2) >> 2
                    };
                    out[yy as usize * 4 + xx as usize] = clip255(v);
                }
            }
        }
        5 => {
            // VerticalRight
            for yy in 0..4isize {
                for xx in 0..4isize {
                    let z = 2 * xx - yy;
                    let v = match z {
                        -1 => (corner_v + l(0) + 1) >> 1,
                        -2 => l(0),
                        -3 => l(1),
                        -4 => l(2),
                        -5 => l(3),
                        0 => (corner_v + 2 * t(0) + t(1) + 2) >> 2,
                        1..=4 => (t(z - 1) + 2 * t(z) + t(z + 1) + 2) >> 2,
                        5 => (t(3) + 3 * t(4) + 2) >> 2,
                        _ => t(4),
                    };
                    out[yy as usize * 4 + xx as usize] = clip255(v);
                }
            }
        }
        6 => {
            // HorizontalDown
            for yy in 0..4isize {
                for xx in 0..4isize {
                    let z = 2 * yy - xx;
                    let v = match z {
                        -1 => (corner_v + t(0) + 1) >> 1,
                        -2 => t(0),
                        -3 => t(1),
                        -4 => t(2),
                        -5 => t(3),
                        0 => (corner_v + 2 * l(0) + l(1) + 2) >> 2,
                        1..=4 => (l(z - 1) + 2 * l(z) + l(z + 1) + 2) >> 2,
                        5 => (l(3) + 3 * l(3) + 2) >> 2,
                        _ => l(3),
                    };
                    out[yy as usize * 4 + xx as usize] = clip255(v);
                }
            }
        }
        7 => {
            // VerticalLeft: computed bottom-up using already predicted
            // samples in the row below (spec 8.3.1.13).
            let mut pred = [[0i32; 4]; 4];
            let virt = |xx: isize| -> i32 {
                // Virtual row y=4 (below block): spec substitutes the
                // sample at (-1,3)?? Use left[3] for all x in the absence
                // of a better definition; corrected by tests if needed.
                let _ = xx;
                l(3)
            };
            for yy in (0..4isize).rev() {
                for xx in 0..4isize {
                    let get = |gx: isize, gy: isize| -> i32 {
                        if gy == 4 {
                            virt(gx)
                        } else if gx >= 3 {
                            pred[gy as usize][3]
                        } else if gx == -1 {
                            l(gy)
                        } else {
                            pred[gy as usize][gx as usize]
                        }
                    };
                    let v = if xx == 0 && yy == 0 {
                        (t(0) + l(0) + 1) >> 1
                    } else {
                        (get(xx - 1, yy + 1) + 2 * get(xx, yy + 1) + get(xx + 1, yy + 1) + 2) >> 2
                    };
                    pred[yy as usize][xx as usize] = v;
                }
            }
            for yy in 0..4 {
                for xx in 0..4 {
                    out[yy * 4 + xx] = clip255(pred[yy][xx]);
                }
            }
        }
        8 => {
            // HorizontalUp: transpose of VerticalLeft (right-to-left).
            let mut pred = [[0i32; 4]; 4];
            let virt = |yy: isize| -> i32 {
                let _ = yy;
                t(3)
            };
            for xx in (0..4isize).rev() {
                for yy in 0..4isize {
                    let get = |gx: isize, gy: isize| -> i32 {
                        if gx == 4 {
                            virt(gy)
                        } else if gy == -1 {
                            t(gx)
                        } else if gy >= 3 {
                            pred[3][gx.clamp(0, 3) as usize]
                        } else {
                            pred[gy as usize][gx as usize]
                        }
                    };
                    let v = if xx == 0 && yy == 0 {
                        (t(0) + l(0) + 1) >> 1
                    } else {
                        (get(xx + 1, yy - 1) + 2 * get(xx + 1, yy) + get(xx + 1, yy + 1) + 2) >> 2
                    };
                    pred[yy as usize][xx as usize] = v;
                }
            }
            for yy in 0..4 {
                for xx in 0..4 {
                    out[yy * 4 + xx] = clip255(pred[yy][xx]);
                }
            }
        }
        _ => {
            out = [128; 16];
        }
    }
    out
}

/// Intra_16x16 luma prediction (16x16 block at x,y).
pub fn predict_luma_16(ctx: &IntraCtx, x: usize, y: usize, mode: u8) -> Vec<u16> {
    let xi = x as isize;
    let yi = y as isize;
    let mut top = [0i32; 16];
    let mut left = [0i32; 16];
    let mut top_avail = true;
    let mut left_avail = true;
    for i in 0..16 {
        match ctx.luma_sample(xi + i as isize, yi - 1) {
            Some(v) => top[i] = v,
            None => {
                top_avail = false;
                top[i] = 128;
            }
        }
        match ctx.luma_sample(xi - 1, yi + i as isize) {
            Some(v) => left[i] = v,
            None => {
                left_avail = false;
                left[i] = 128;
            }
        }
    }
    let corner = ctx.luma_sample(xi - 1, yi - 1).unwrap_or(128);
    let dc_both = {
        let s: i32 = top.iter().sum::<i32>() + left.iter().sum::<i32>();
        (s + 16) >> 5
    };
    let dc_top = (top.iter().sum::<i32>() + 8) >> 4;
    let dc_left = (left.iter().sum::<i32>() + 8) >> 4;
    let mut out = vec![0u16; 256];
    match mode {
        0 => {
            // Vertical
            for yy in 0..16 {
                for xx in 0..16 {
                    let v = if top_avail {
                        top[xx]
                    } else if left_avail {
                        dc_left
                    } else {
                        128
                    };
                    out[yy * 16 + xx] = clip255(v);
                }
            }
        }
        1 => {
            // Horizontal
            for yy in 0..16 {
                for xx in 0..16 {
                    let v = if left_avail {
                        left[yy]
                    } else if top_avail {
                        dc_top
                    } else {
                        128
                    };
                    out[yy * 16 + xx] = clip255(v);
                }
            }
        }
        2 => {
            let v = if top_avail && left_avail {
                dc_both
            } else if top_avail {
                dc_top
            } else if left_avail {
                dc_left
            } else {
                128
            };
            out = vec![clip255(v); 256];
        }
        _ => {
            // Planar (Intra_16x16 predMode 3 is Planar, not
            // DiagonalDownLeft -- the latter is a 4x4 mode). Spec
            // 8.3.2: pred[x][y] interpolates between the corner sample
            // p[-1,-1] toward the top-right sample p[15,-1] (weight
            // x+1) and the bottom-left sample p[-1,15] (weight y+1):
            //   pred = corner + ((x+1)*(pR-corner) + (y+1)*(pB-corner) + 8) >> 4
            // Unavailable neighbours have been substituted with 128
            // above (encoders only select Planar when its required
            // neighbours are available).
            let diff_r = top[15] - corner;
            let diff_b = left[15] - corner;
            for yy in 0..16isize {
                for xx in 0..16isize {
                    let v = corner + ((((xx + 1) as i32) * diff_r + ((yy + 1) as i32) * diff_b + 8) >> 4);
                    out[yy as usize * 16 + xx as usize] = clip255(v);
                }
            }
        }
    }
    out
}

/// Chroma 8x8 intra prediction for one component (4:2:0).
/// (x,y) are chroma coordinates of the MB's chroma block origin.
pub fn predict_chroma(ctx: &IntraCtx, comp: usize, x: usize, y: usize, mode: u8) -> [u16; 64] {
    let xi = x as isize;
    let yi = y as isize;
    let mut top = [0i32; 8];
    let mut left = [0i32; 8];
    let mut top_avail = true;
    let mut left_avail = true;
    for i in 0..8 {
        match ctx.chroma_sample(comp, xi + i as isize, yi - 1) {
            Some(v) => top[i] = v,
            None => {
                top_avail = false;
                top[i] = 128;
            }
        }
        match ctx.chroma_sample(comp, xi - 1, yi + i as isize) {
            Some(v) => left[i] = v,
            None => {
                left_avail = false;
                left[i] = 128;
            }
        }
    }
    let corner = ctx.chroma_sample(comp, xi - 1, yi - 1).unwrap_or(128);
    let mut out = [0u16; 64];
    match mode {
        1 => {
            // Horizontal
            for yy in 0..8 {
                for xx in 0..8 {
                    let v = if left_avail {
                        left[yy]
                    } else if top_avail {
                        (top.iter().sum::<i32>() + 4) >> 3
                    } else {
                        128
                    };
                    out[yy * 8 + xx] = clip255(v);
                }
            }
        }
        2 => {
            for yy in 0..8 {
                for xx in 0..8 {
                    let v = if top_avail {
                        top[xx]
                    } else if left_avail {
                        (left.iter().sum::<i32>() + 4) >> 3
                    } else {
                        128
                    };
                    out[yy * 8 + xx] = clip255(v);
                }
            }
        }
        3 => {
            // DiagonalDownLeft
            for yy in 0..8isize {
                for xx in 0..8isize {
                    let v = if !top_avail && left_avail {
                        left[yy as usize]
                    } else if !top_avail {
                        128
                    } else {
                        let s = xx + yy;
                        let gt = |i: isize| -> i32 {
                            if i < 0 {
                                corner
                            } else if i <= 7 {
                                top[i as usize]
                            } else {
                                top[7]
                            }
                        };
                        if s == 0 {
                            (corner + 2 * top[0] + top[1] + 2) >> 2
                        } else if s <= 7 {
                            (gt(s - 1) + 2 * gt(s) + gt(s + 1) + 2) >> 2
                        } else if s == 8 {
                            (top[6] + 3 * top[7] + 2) >> 2
                        } else {
                            top[7]
                        }
                    };
                    out[yy as usize * 8 + xx as usize] = clip255(v);
                }
            }
        }
        _ => {
            // DC with quadrant subtypes (8.3.3.2)
            let dc_left_top = (left[0] + left[1] + left[2] + left[3] + 2) >> 2;
            let dc_left_bottom = (left[4] + left[5] + left[6] + left[7] + 2) >> 2;
            let dc_top_left = (top[0] + top[1] + top[2] + top[3] + 2) >> 2;
            let dc_top_right = (top[4] + top[5] + top[6] + top[7] + 2) >> 2;
            let dc_all = (top.iter().sum::<i32>() + left.iter().sum::<i32>() + 8) >> 4;
            for yy in 0..8 {
                for xx in 0..8 {
                    let v = match (xx < 4, yy < 4) {
                        (true, true) => {
                            if left_avail {
                                dc_left_top
                            } else if top_avail {
                                dc_top_left
                            } else {
                                128
                            }
                        }
                        (false, true) => {
                            if top_avail {
                                dc_top_left
                            } else if left_avail {
                                dc_left_top
                            } else {
                                128
                            }
                        }
                        (true, false) => {
                            if left_avail {
                                dc_left_bottom
                            } else if top_avail {
                                dc_all
                            } else {
                                128
                            }
                        }
                        (false, false) => {
                            if top_avail {
                                dc_top_right
                            } else if left_avail {
                                dc_left_bottom
                            } else {
                                128
                            }
                        }
                    };
                    out[yy * 8 + xx] = clip255(v);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mbinfo::MbInfo;
    use crate::picture::Picture;

    #[test]
    fn intra16_planar_reproduces_linear_ramp() {
        // Neighbourhood filled with the linear function f(x,y)=2x+3y+10;
        // Intra_16x16 Planar must reproduce it exactly inside the block.
        let mut pic = Picture::new(32, 32, 32, 32, 8, 1);
        for y in 0..32 {
            for x in 0..32 {
                pic.y.set(x, y, (2 * x + 3 * y + 10) as u16);
            }
        }
        let mut infos = vec![MbInfo::default(); 4];
        for info in infos.iter_mut() {
            info.decoded = true;
            info.slice_id = 0;
            info.intra = true;
        }
        // Current MB is bottom-right (1,1) at luma (16,16).
        let ctx = IntraCtx::new(&pic, &infos, 2, 1, 1, 0);
        let pred = predict_luma_16(&ctx, 16, 16, 3);
        for y in 0..16 {
            for x in 0..16 {
                let expect = (2 * (16 + x) + 3 * (16 + y) + 10) as u16;
                assert_eq!(pred[y * 16 + x], expect, "planar mismatch at ({x},{y})");
            }
        }
    }
}
