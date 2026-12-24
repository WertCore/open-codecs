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
    /// constrained_intra_pred_flag: inter neighbour samples are unavailable.
    pub constrained: bool,
    /// Bitmask of 4x4 luma blocks of the current MB already reconstructed,
    /// indexed by luma4x4BlkIdx (6.4.3 scan order). For whole-MB prediction
    /// (Intra_16x16, chroma) all 16 bits are set.
    pub cur_decoded: u16,
}

/// 6.4.3 inverse 4x4 luma block scan: luma4x4BlkIdx -> (bx, by) block
/// coordinates inside the macroblock (each 4x4 samples).
pub fn blk4_xy(k: usize) -> (usize, usize) {
    let i8x8 = k / 4;
    let i4x4 = k % 4;
    let bx = (i8x8 % 2) * 2 + (i4x4 % 2);
    let by = (i8x8 / 2) * 2 + (i4x4 / 2);
    (bx, by)
}

/// 6.4.13.1 luma4x4BlkIdx for luma location (xP,yP) relative to the
/// macroblock origin (0..15).
pub fn blk4_idx(x: usize, y: usize) -> usize {
    let x = x & 15;
    let y = y & 15;
    8 * (y / 8) + 4 * (x / 8) + 2 * ((y % 8) / 4) + ((x % 8) / 4)
}

impl<'a> IntraCtx<'a> {
    pub fn new(pic: &'a Picture, mb_infos: &'a [MbInfo], width_mbs: usize, cur_mb_x: usize, cur_mb_y: usize, slice_id: u32) -> Self {
        IntraCtx {
            pic,
            mb_infos,
            width_mbs,
            cur_mb_x,
            cur_mb_y,
            slice_id,
            is_420: pic.sub_w == 2,
            constrained: false,
            cur_decoded: 0xFFFF,
        }
    }

    pub fn with_constrained(mut self, constrained: bool) -> Self {
        self.constrained = constrained;
        self
    }

    pub fn with_cur_decoded(mut self, mask: u16) -> Self {
        self.cur_decoded = mask;
        self
    }

    /// Availability of a neighbour macroblock (6.4.8/6.4.9): decoded,
    /// in the same slice, inside the picture.
    fn mb_info_avail(&self, mb_x: isize, mb_y: isize) -> Option<&'a MbInfo> {
        if mb_x < 0 || mb_y < 0 {
            return None;
        }
        let (mx, my) = (mb_x as usize, mb_y as usize);
        if mx >= self.width_mbs || my * self.width_mbs + mx >= self.mb_infos.len() {
            return None;
        }
        let info = &self.mb_infos[my * self.width_mbs + mx];
        if !info.decoded || info.slice_id != self.slice_id {
            return None;
        }
        Some(info)
    }

    /// Luma sample at picture coordinates, with availability per 8.3.1.2:
    /// sample must be in a decoded (or already reconstructed current-MB)
    /// block, in the same slice, and not in an inter MB when
    /// constrained_intra_pred_flag is set.
    pub fn luma_sample(&self, x: isize, y: isize) -> Option<i32> {
        if x < 0 || y < 0 || x as usize >= self.pic.width || y as usize >= self.pic.height {
            return None;
        }
        let (mx, my) = ((x >> 4) as usize, (y >> 4) as usize);
        if mx == self.cur_mb_x && my == self.cur_mb_y {
            let k = blk4_idx(x as usize, y as usize);
            if self.cur_decoded & (1u16 << k) == 0 {
                return None;
            }
            return Some(self.pic.y.get(x as usize, y as usize) as i32);
        }
        let info = self.mb_info_avail(mx as isize, my as isize)?;
        if self.constrained && !info.intra {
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
        if mx == self.cur_mb_x && my == self.cur_mb_y {
            return Some(plane.get(x as usize, y as usize) as i32);
        }
        let info = self.mb_info_avail(mx as isize, my as isize)?;
        if self.constrained && !info.intra {
            return None;
        }
        Some(plane.get(x as usize, y as usize) as i32)
    }

    /// Mode of the neighbouring 4x4 block at luma block coordinates
    /// (bx, by) inside the picture (8.3.1.1: 2 unless the neighbour MB is
    /// Intra_4x4). Used for the Intra4x4PredMode derivation.
    pub fn neighbour_mode_4x4(&self, bx: isize, by: isize) -> u8 {
        if bx < 0 || by < 0 {
            return 2;
        }
        let (cx, cy) = (bx as usize, by as usize);
        let (mx, my) = (cx / 4, cy / 4);
        let blk = blk4_idx(cx % 4 * 4, cy % 4 * 4);
        if mx == self.cur_mb_x && my == self.cur_mb_y {
            // Current MB is Intra_4x4; callers that need the partial mode
            // array handle this separately.
            return 2;
        }
        match self.mb_info_avail(mx as isize, my as isize) {
            Some(info) if info.intra && info.part_mode == crate::mbinfo::PART_INTRA_NXN => info.intra4_mode[blk],
            Some(info) if info.intra && info.part_mode == crate::mbinfo::PART_INTRA8X8 => info.intra8_mode[blk / 4],
            _ => 2,
        }
    }
}

fn clip255(v: i32) -> u16 {
    v.clamp(0, 255) as u16
}

/// Predict one luma 4x4 block per 8.3.1.2. `x, y` are picture luma
/// coordinates of the block origin. Returns 16 samples raster order.
pub fn predict_luma_4x4(ctx: &IntraCtx, x: usize, y: usize, mode_in: u8) -> [u16; 16] {
    let xi = x as isize;
    let yi = y as isize;
    let corner = ctx.luma_sample(xi - 1, yi - 1);
    let mut top: [Option<i32>; 8] = [None; 8];
    for i in 0..8 {
        top[i] = ctx.luma_sample(xi + i as isize, yi - 1);
    }
    let mut left: [Option<i32>; 4] = [None; 4];
    for j in 0..4 {
        left[j] = ctx.luma_sample(xi - 1, yi + j as isize);
    }
    // 8.3.1.2: when p[x,-1] (x=4..7) are unavailable and p[3,-1] is
    // available, p[3,-1] is substituted for them.
    if top[3].is_some() {
        for i in 4..8 {
            if top[i].is_none() {
                top[i] = top[3];
            }
        }
    }
    let top_ok = |i: usize| top[i].is_some();
    let left_ok = |j: usize| left[j].is_some();
    let all_top4 = (0..4).all(top_ok);
    let all_left4 = (0..4).all(left_ok);
    let all_top8 = (0..8).all(top_ok);
    let all_corner = corner.is_some();
    // A conformant bitstream only signals modes whose required samples are
    // available; fall back to DC otherwise.
    let valid = match mode_in {
        0 => all_top4,
        1 => all_left4,
        2 => true,
        3 | 7 => all_top8,
        4 | 5 | 6 => all_corner && all_top4 && all_left4,
        8 => all_left4,
        _ => false,
    };
    let mode = if valid { mode_in } else { 2 };
    let t = |i: isize| -> i32 {
        if i < 0 {
            corner.unwrap_or(128)
        } else {
            top[i as usize].unwrap_or(128)
        }
    };
    let l = |j: isize| -> i32 {
        if j < 0 {
            corner.unwrap_or(128)
        } else {
            left[j as usize].unwrap_or(128)
        }
    };
    let mut out = [0u16; 16];
    match mode {
        0 => {
            // Intra_4x4_Vertical (8-46)
            for yy in 0..4 {
                for xx in 0..4 {
                    out[yy * 4 + xx] = clip255(t(xx as isize));
                }
            }
        }
        1 => {
            // Intra_4x4_Horizontal (8-47)
            for yy in 0..4 {
                for xx in 0..4 {
                    out[yy * 4 + xx] = clip255(l(yy as isize));
                }
            }
        }
        2 => {
            // Intra_4x4_DC (8-48..8-51)
            let v = if all_top4 && all_left4 {
                let s: i32 = (0..4).map(|i| top[i].unwrap()).sum::<i32>()
                    + (0..4).map(|j| left[j].unwrap()).sum::<i32>();
                (s + 4) >> 3
            } else if !all_top4 && all_left4 {
                let s: i32 = (0..4).map(|j| left[j].unwrap()).sum();
                (s + 2) >> 2
            } else if !all_left4 && all_top4 {
                let s: i32 = (0..4).map(|i| top[i].unwrap()).sum();
                (s + 2) >> 2
            } else {
                128
            };
            out = [clip255(v); 16];
        }
        3 => {
            // Intra_4x4_Diagonal_Down_Left (8-52, 8-53)
            for yy in 0..4isize {
                for xx in 0..4isize {
                    let v = if xx == 3 && yy == 3 {
                        (t(6) + 3 * t(7) + 2) >> 2
                    } else {
                        let s = xx + yy;
                        (t(s) + 2 * t(s + 1) + t(s + 2) + 2) >> 2
                    };
                    out[yy as usize * 4 + xx as usize] = clip255(v);
                }
            }
        }
        4 => {
            // Intra_4x4_Diagonal_Down_Right (8-54..8-56)
            for yy in 0..4isize {
                for xx in 0..4isize {
                    let v = if xx > yy {
                        let d = xx - yy;
                        (t(d - 2) + 2 * t(d - 1) + t(d) + 2) >> 2
                    } else if xx < yy {
                        let d = yy - xx;
                        (l(d - 2) + 2 * l(d - 1) + l(d) + 2) >> 2
                    } else {
                        (t(0) + 2 * t(-1) + l(0) + 2) >> 2
                    };
                    out[yy as usize * 4 + xx as usize] = clip255(v);
                }
            }
        }
        5 => {
            // Intra_4x4_Vertical_Right (8-57..8-60)
            for yy in 0..4isize {
                for xx in 0..4isize {
                    let z = 2 * xx - yy;
                    let v = match z {
                        0 | 2 | 4 | 6 => {
                            let k = xx - (yy >> 1);
                            (t(k - 1) + t(k) + 1) >> 1
                        }
                        1 | 3 | 5 => {
                            let k = xx - (yy >> 1);
                            (t(k - 2) + 2 * t(k - 1) + t(k) + 2) >> 2
                        }
                        -1 => (l(0) + 2 * l(-1) + t(0) + 2) >> 2,
                        _ => {
                            // z in {-2, -3}
                            (l(yy - 1) + 2 * l(yy - 2) + l(yy - 3) + 2) >> 2
                        }
                    };
                    out[yy as usize * 4 + xx as usize] = clip255(v);
                }
            }
        }
        6 => {
            // Intra_4x4_Horizontal_Down (8-61..8-64)
            for yy in 0..4isize {
                for xx in 0..4isize {
                    let z = 2 * yy - xx;
                    let v = match z {
                        0 | 2 | 4 | 6 => {
                            let k = yy - (xx >> 1);
                            (l(k - 1) + l(k) + 1) >> 1
                        }
                        1 | 3 | 5 => {
                            let k = yy - (xx >> 1);
                            (l(k - 2) + 2 * l(k - 1) + l(k) + 2) >> 2
                        }
                        -1 => (l(0) + 2 * l(-1) + t(0) + 2) >> 2,
                        _ => {
                            // z in {-2, -3}
                            (t(xx - 1) + 2 * t(xx - 2) + t(xx - 3) + 2) >> 2
                        }
                    };
                    out[yy as usize * 4 + xx as usize] = clip255(v);
                }
            }
        }
        7 => {
            // Intra_4x4_Vertical_Left (8-65, 8-66)
            for yy in 0..4isize {
                for xx in 0..4isize {
                    let k = xx + (yy >> 1);
                    let v = if yy == 0 || yy == 2 {
                        (t(k) + t(k + 1) + 1) >> 1
                    } else {
                        (t(k) + 2 * t(k + 1) + t(k + 2) + 2) >> 2
                    };
                    out[yy as usize * 4 + xx as usize] = clip255(v);
                }
            }
        }
        8 => {
            // Intra_4x4_Horizontal_Up (8-67..8-70)
            for yy in 0..4isize {
                for xx in 0..4isize {
                    let z = xx + 2 * yy;
                    let v = match z {
                        0 | 2 | 4 => {
                            let k = yy + (xx >> 1);
                            (l(k) + l(k + 1) + 1) >> 1
                        }
                        1 | 3 => {
                            let k = yy + (xx >> 1);
                            (l(k) + 2 * l(k + 1) + l(k + 2) + 2) >> 2
                        }
                        5 => (l(2) + 3 * l(3) + 2) >> 2,
                        _ => l(3),
                    };
                    out[yy as usize * 4 + xx as usize] = clip255(v);
                }
            }
        }
        _ => unreachable!(),
    }
    out
}

/// Intra_8x8 luma prediction (8.3.2.2) for one 8x8 block at picture
/// luma coordinates (x, y). Modes: 0 Vertical, 1 Horizontal, 2 DC,
/// 3 Diagonal_Down_Left, 4 Diagonal_Down_Right, 5 Vertical_Right,
/// 6 Horizontal_Down, 7 Vertical_Left, 8 Horizontal_Up.
pub fn predict_luma_8x8(ctx: &IntraCtx, x: usize, y: usize, mode_in: u8) -> [u16; 64] {
    let xi = x as isize;
    let yi = y as isize;
    let mut top: [Option<i32>; 16] = [None; 16];
    for i in 0..16 {
        top[i] = ctx.luma_sample(xi + i as isize, yi - 1);
    }
    let mut left: [Option<i32>; 8] = [None; 8];
    for j in 0..8 {
        left[j] = ctx.luma_sample(xi - 1, yi + j as isize);
    }
    let corner = ctx.luma_sample(xi - 1, yi - 1);
    // 8.3.2.2: unavailable top[x,-1] x=8..15 substituted with p[7,-1].
    if top[7].is_some() {
        for i in 8..16 {
            if top[i].is_none() {
                top[i] = top[7];
            }
        }
    }
    let top_ok = |i: usize| top[i].is_some();
    let left_ok = |j: usize| left[j].is_some();
    let all_top8 = (0..8).all(top_ok);
    let all_top16 = (0..16).all(top_ok);
    let all_left8 = (0..8).all(left_ok);
    let corner_ok = corner.is_some();
    let valid = match mode_in {
        0 => all_top8,
        1 => all_left8,
        2 => true,
        3 | 7 => all_top16,
        4 | 5 | 6 => corner_ok && all_top8 && all_left8,
        8 => all_left8,
        _ => false,
    };
    let mode = if valid { mode_in } else { 2 };
    let mut tp: [i32; 16] = [0; 16];
    for i in 0..16 {
        tp[i] = top[i].unwrap_or(128);
    }
    let mut lf: [i32; 8] = [0; 8];
    for j in 0..8 {
        lf[j] = left[j].unwrap_or(128);
    }
    let mut cn = corner.unwrap_or(128);
    // 8.3.2.2.1 Reference sample filtering: all filtered samples are
    // derived from the original (unfiltered) reference samples.
    let raw_tp = tp;
    let raw_lf = lf;
    let raw_cn = cn;
    if all_top16 {
        if corner_ok {
            tp[0] = (raw_cn + 2 * raw_tp[0] + raw_tp[1] + 2) >> 2;
        } else {
            tp[0] = (3 * raw_tp[0] + raw_tp[1] + 2) >> 2;
        }
        for i in 1..15 {
            tp[i] = (raw_tp[i - 1] + 2 * raw_tp[i] + raw_tp[i + 1] + 2) >> 2;
        }
        tp[15] = (raw_tp[14] + 3 * raw_tp[15] + 2) >> 2;
    }
    if corner_ok {
        if !top_ok(0) || !left_ok(0) {
            if top_ok(0) {
                cn = (3 * raw_cn + raw_tp[0] + 2) >> 2;
            } else if left_ok(0) {
                cn = (3 * raw_cn + raw_lf[0] + 2) >> 2;
            }
        } else {
            cn = (raw_tp[0] + 2 * raw_cn + raw_lf[0] + 2) >> 2;
        }
    }
    if all_left8 {
        if corner_ok {
            lf[0] = (raw_cn + 2 * raw_lf[0] + raw_lf[1] + 2) >> 2;
        } else {
            lf[0] = (3 * raw_lf[0] + raw_lf[1] + 2) >> 2;
        }
        for j in 1..7 {
            lf[j] = (raw_lf[j - 1] + 2 * raw_lf[j] + raw_lf[j + 1] + 2) >> 2;
        }
        lf[7] = (raw_lf[6] + 3 * raw_lf[7] + 2) >> 2;
    }
    let t = |i: isize| -> i32 {
        if i < 0 {
            cn
        } else {
            tp[i as usize]
        }
    };
    let l = |j: isize| -> i32 {
        if j < 0 {
            cn
        } else {
            lf[j as usize]
        }
    };
    let mut out = [0u16; 64];
    match mode {
        0 => {
            // Intra_8x8_Vertical (8-89)
            for yy in 0..8 {
                for xx in 0..8 {
                    out[yy * 8 + xx] = clip255(t(xx as isize));
                }
            }
        }
        1 => {
            // Intra_8x8_Horizontal (8-90)
            for yy in 0..8 {
                for xx in 0..8 {
                    out[yy * 8 + xx] = clip255(l(yy as isize));
                }
            }
        }
        2 => {
            // Intra_8x8_DC (8-91..8-94)
            let v = if all_top8 && all_left8 {
                let s: i32 = (0..8).map(|i| tp[i]).sum::<i32>() + (0..8).map(|j| lf[j]).sum::<i32>();
                (s + 8) >> 4
            } else if all_left8 {
                let s: i32 = (0..8).map(|j| lf[j]).sum();
                (s + 4) >> 3
            } else if all_top8 {
                let s: i32 = (0..8).map(|i| tp[i]).sum();
                (s + 4) >> 3
            } else {
                128
            };
            out = [clip255(v); 64];
        }
        3 => {
            // Intra_8x8_Diagonal_Down_Left (8-95, 8-96)
            for yy in 0..8isize {
                for xx in 0..8isize {
                    let v = if xx == 7 && yy == 7 {
                        (t(14) + 3 * t(15) + 2) >> 2
                    } else {
                        let s = xx + yy;
                        (t(s) + 2 * t(s + 1) + t(s + 2) + 2) >> 2
                    };
                    out[yy as usize * 8 + xx as usize] = clip255(v);
                }
            }
        }
        4 => {
            // Intra_8x8_Diagonal_Down_Right (8-97..8-99)
            for yy in 0..8isize {
                for xx in 0..8isize {
                    let v = if xx > yy {
                        let d = xx - yy;
                        (t(d - 2) + 2 * t(d - 1) + t(d) + 2) >> 2
                    } else if xx < yy {
                        let d = yy - xx;
                        (l(d - 2) + 2 * l(d - 1) + l(d) + 2) >> 2
                    } else {
                        (t(0) + 2 * t(-1) + l(0) + 2) >> 2
                    };
                    out[yy as usize * 8 + xx as usize] = clip255(v);
                }
            }
        }
        5 => {
            // Intra_8x8_Vertical_Right (8-100..8-103)
            for yy in 0..8isize {
                for xx in 0..8isize {
                    let z = 2 * xx - yy;
                    let v = if z >= 0 && z % 2 == 0 {
                        let k = xx - (yy >> 1);
                        (t(k - 1) + t(k) + 1) >> 1
                    } else if z > 0 {
                        let k = xx - (yy >> 1);
                        (t(k - 2) + 2 * t(k - 1) + t(k) + 2) >> 2
                    } else if z == -1 {
                        (l(0) + 2 * l(-1) + t(0) + 2) >> 2
                    } else {
                        (l(yy - 2 * xx - 1) + 2 * l(yy - 2 * xx - 2) + l(yy - 2 * xx - 3) + 2) >> 2
                    };
                    out[yy as usize * 8 + xx as usize] = clip255(v);
                }
            }
        }
        6 => {
            // Intra_8x8_Horizontal_Down (8-104..8-107)
            for yy in 0..8isize {
                for xx in 0..8isize {
                    let z = 2 * yy - xx;
                    let v = if z >= 0 && z % 2 == 0 {
                        let k = yy - (xx >> 1);
                        (l(k - 1) + l(k) + 1) >> 1
                    } else if z > 0 {
                        let k = yy - (xx >> 1);
                        (l(k - 2) + 2 * l(k - 1) + l(k) + 2) >> 2
                    } else if z == -1 {
                        (l(0) + 2 * l(-1) + t(0) + 2) >> 2
                    } else {
                        (t(xx - 2 * yy - 1) + 2 * t(xx - 2 * yy - 2) + t(xx - 2 * yy - 3) + 2) >> 2
                    };
                    out[yy as usize * 8 + xx as usize] = clip255(v);
                }
            }
        }
        7 => {
            // Intra_8x8_Vertical_Left (8-108, 8-109)
            for yy in 0..8isize {
                for xx in 0..8isize {
                    let k = xx + (yy >> 1);
                    let v = if yy % 2 == 0 {
                        (t(k) + t(k + 1) + 1) >> 1
                    } else {
                        (t(k) + 2 * t(k + 1) + t(k + 2) + 2) >> 2
                    };
                    out[yy as usize * 8 + xx as usize] = clip255(v);
                }
            }
        }
        8 => {
            // Intra_8x8_Horizontal_Up (8-110..8-113)
            for yy in 0..8isize {
                for xx in 0..8isize {
                    let z = xx + 2 * yy;
                    let v = if z <= 12 && z % 2 == 0 {
                        let k = yy + (xx >> 1);
                        (l(k) + l(k + 1) + 1) >> 1
                    } else if z <= 11 {
                        let k = yy + (xx >> 1);
                        (l(k) + 2 * l(k + 1) + l(k + 2) + 2) >> 2
                    } else if z == 13 {
                        (l(6) + 3 * l(7) + 2) >> 2
                    } else {
                        l(7)
                    };
                    out[yy as usize * 8 + xx as usize] = clip255(v);
                }
            }
        }
        _ => unreachable!(),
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
    let _corner = ctx.luma_sample(xi - 1, yi - 1).unwrap_or(128);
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
            // Intra_16x16_Plane (8.3.3.4, 8-122..8-127).
            // p[-1,-1] (the corner) appears in H at x'=7 and in V at
            // y'=7: p[6-x',-1] / p[-1,6-y'] reach index -1.
            let corner = ctx.luma_sample(xi - 1, yi - 1).unwrap_or(128);
            let a = 16 * (left[15] + top[15]);
            let mut hsum = 0i32;
            for xp in 0..8isize {
                let lo = if 6 - xp < 0 { corner } else { top[(6 - xp) as usize] };
                hsum += (xp + 1) as i32 * (top[(8 + xp) as usize] - lo);
            }
            let mut vsum = 0i32;
            for yp in 0..8isize {
                let lo = if 6 - yp < 0 { corner } else { left[(6 - yp) as usize] };
                vsum += (yp + 1) as i32 * (left[(8 + yp) as usize] - lo);
            }
            let b = (5 * hsum + 32) >> 6;
            let c = (5 * vsum + 32) >> 6;
            for yy in 0..16isize {
                for xx in 0..16isize {
                    let v = (a + b * (xx as i32 - 7) + c * (yy as i32 - 7) + 16) >> 5;
                    out[yy as usize * 16 + xx as usize] = clip255(v);
                }
            }
        }
    }
    out
}

/// Chroma intra prediction for one component, ChromaArrayType == 1
/// (4:2:0, 8x8 chroma block per MB) per 8.3.4.1..8.3.4.4.
/// (x,y) are chroma coordinates of the MB's chroma block origin.
pub fn predict_chroma(ctx: &IntraCtx, comp: usize, x: usize, y: usize, mode: u8) -> [u16; 64] {
    let xi = x as isize;
    let yi = y as isize;
    let mut top = [0i32; 8];
    let mut left = [0i32; 8];
    let mut top_avail = [false; 8];
    let mut left_avail = [false; 8];
    for i in 0..8 {
        match ctx.chroma_sample(comp, xi + i as isize, yi - 1) {
            Some(v) => {
                top[i] = v;
                top_avail[i] = true;
            }
            None => top[i] = 128,
        }
        match ctx.chroma_sample(comp, xi - 1, yi + i as isize) {
            Some(v) => {
                left[i] = v;
                left_avail[i] = true;
            }
            None => left[i] = 128,
        }
    }
    let all_top = top_avail.iter().all(|&a| a);
    let all_left = left_avail.iter().all(|&a| a);
    let mut out = [0u16; 64];
    match mode {
        1 => {
            // Intra_Chroma_Horizontal (8.3.4.2)
            for yy in 0..8 {
                for xx in 0..8 {
                    let v = if all_left { left[yy] } else { 128 };
                    out[yy * 8 + xx] = clip255(v);
                }
            }
        }
        2 => {
            // Intra_Chroma_Vertical (8.3.4.3)
            for yy in 0..8 {
                for xx in 0..8 {
                    let v = if all_top { top[xx] } else { 128 };
                    out[yy * 8 + xx] = clip255(v);
                }
            }
        }
        3 => {
            // Intra_Chroma_Plane (8.3.4.4), ChromaArrayType == 1:
            // xCF = 0, yCF = 0. p[-1,-1] appears at x'=3 / y'=3 in H/V.
            let corner = ctx.chroma_sample(comp, xi - 1, yi - 1).unwrap_or(128);
            let a = 16 * (left[7] + top[7]);
            let mut hsum = 0i32;
            for xp in 0..4isize {
                let lo = if 2 - xp < 0 { corner } else { top[(2 - xp) as usize] };
                hsum += (xp + 1) as i32 * (top[(4 + xp) as usize] - lo);
            }
            let mut vsum = 0i32;
            for yp in 0..4isize {
                let lo = if 2 - yp < 0 { corner } else { left[(2 - yp) as usize] };
                vsum += (yp + 1) as i32 * (left[(4 + yp) as usize] - lo);
            }
            let b = (34 * hsum + 32) >> 6;
            let c = (34 * vsum + 32) >> 6;
            for yy in 0..8isize {
                for xx in 0..8isize {
                    let v = (a + b * (xx as i32 - 3) + c * (yy as i32 - 3) + 16) >> 5;
                    out[yy as usize * 8 + xx as usize] = clip255(v);
                }
            }
        }
        _ => {
            // Intra_Chroma_DC (8.3.4.1): per 4x4 chroma block in the
            // inverse 4x4 chroma block scan (6.4.7: 4 blocks in raster
            // order for 4:2:0).
            for idx in 0..4usize {
                let xo = (idx % 2) * 4;
                let yo = (idx / 2) * 4;
                let ta = &top_avail[xo..xo + 4];
                let la = &left_avail[yo..yo + 4];
                let top_ok = ta.iter().all(|&a| a);
                let left_ok = la.iter().all(|&a| a);
                let v = if idx == 0 || (xo > 0 && yo > 0) {
                    if top_ok && left_ok {
                        let s: i32 = top[xo..xo + 4].iter().sum::<i32>()
                            + left[yo..yo + 4].iter().sum::<i32>();
                        (s + 4) >> 3
                    } else if left_ok {
                        let s: i32 = left[yo..yo + 4].iter().sum::<i32>();
                        (s + 2) >> 2
                    } else if top_ok {
                        let s: i32 = top[xo..xo + 4].iter().sum::<i32>();
                        (s + 2) >> 2
                    } else {
                        128
                    }
                } else if xo > 0 {
                    // xO > 0 and yO == 0
                    if top_ok {
                        let s: i32 = top[xo..xo + 4].iter().sum::<i32>();
                        (s + 2) >> 2
                    } else if left_ok {
                        let s: i32 = left[yo..yo + 4].iter().sum::<i32>();
                        (s + 2) >> 2
                    } else {
                        128
                    }
                } else {
                    // xO == 0 and yO > 0
                    if left_ok {
                        let s: i32 = left[yo..yo + 4].iter().sum::<i32>();
                        (s + 2) >> 2
                    } else if top_ok {
                        let s: i32 = top[xo..xo + 4].iter().sum::<i32>();
                        (s + 2) >> 2
                    } else {
                        128
                    }
                };
                for yy in 0..4 {
                    for xx in 0..4 {
                        out[(yo + yy) * 8 + (xo + xx)] = clip255(v);
                    }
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
