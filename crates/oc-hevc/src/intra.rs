//! Intra prediction (H.265 clause 8.4.4).
//!
//! Reference samples are gathered into one array whose index 0 is the top
//! left corner sample, positive indices run along the top row and negative
//! indices down the left column, exactly as clause 8.4.4.2.2 describes.

use crate::picture::{Picture, PRED_INTRA};

/// Largest intra reference border: 2 * n samples on each side of a 32x32
/// block, plus the corner sample.
const MAX_BORDER: usize = 4 * 32 + 1;

pub const PLANAR: u8 = 0;
pub const DC: u8 = 1;

/// Intra prediction angles for modes 2..34 (H.265 table 8-4).
const PRED_ANGLE: [i32; 35] = [
    0, 0, 32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17,
    -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];

/// Inverse angle for modes 11..25 (H.265 table 8-5).
const INV_ANGLE: [i32; 15] = [
    -4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482, -630, -910, -1638,
    -4096,
];

/// Gathers and substitutes the reference samples for one transform block.
///
/// `n_luma` is the block size in luma samples and `log2_ctb` gives the size of
/// the coding tree block: clause 8.4.4.2.2 never reaches below the current CTB
/// row, because the samples there are not reconstructed yet.
#[allow(clippy::too_many_arguments)]
fn build_border(
    pic: &Picture,
    c: usize,
    x0: usize,
    y0: usize,
    n_luma: usize,
    strong: bool,
    mode: u8,
    log2_ctb: u32,
    log2_min_tb: u32,
) -> [i32; MAX_BORDER] {
    let shift = Picture::shift(c);
    let plane = pic.plane(c);
    let pw = plane.width;
    let ph = plane.height;
    let x = x0 >> shift;
    let y = y0 >> shift;
    let n = n_luma >> shift;
    let size = 4 * n + 1;
    let off = 2 * n;
    // Fixed size arrays: the largest transform block is 32x32, so the border
    // is at most 4 * 32 + 1 samples.  Keeping it on the stack avoids two heap
    // allocations for every transform block in the picture.
    let mut border = [0i32; MAX_BORDER];
    let mut avail = [false; MAX_BORDER];

    // H.265 8.4.4.2.2: a neighbouring sample may only be used when the block
    // holding it has already been reconstructed. The decoding order of the
    // minimum transform blocks is their z-scan order, so comparing z-scan
    // addresses decides availability inside a coding tree block, across
    // coding tree blocks and, through the picture size, at the frame edges.
    let ctb = 1usize << log2_ctb;
    let tb = 1usize << log2_min_tb;
    let tb_per_ctb = 1usize << (log2_ctb - log2_min_tb);
    let width_in_ctbs = pic.width.div_ceil(ctb);
    let z_bits = (log2_ctb - log2_min_tb) as usize;
    let z_addr = |x_tb: usize, y_tb: usize| -> usize {
        let (cx, cy) = (x_tb / tb_per_ctb, y_tb / tb_per_ctb);
        let (ix, iy) = (x_tb % tb_per_ctb, y_tb % tb_per_ctb);
        let mut z = 0usize;
        for b in 0..z_bits {
            z |= ((ix >> b) & 1) << (2 * b);
            z |= ((iy >> b) & 1) << (2 * b + 1);
        }
        (cy * width_in_ctbs + cx) * tb_per_ctb * tb_per_ctb + z
    };
    let curr_addr = z_addr(x0 >> log2_min_tb, y0 >> log2_min_tb);
    let curr_slice = pic.info.slice_id[pic.info.index(x0, y0)];
    let avail_at = |nx: usize, ny: usize| -> bool {
        if nx >= pw || ny >= ph {
            return false;
        }
        let (lx, ly) = (nx << shift, ny << shift);
        pic.info.slice_id[pic.info.index(lx, ly)] == curr_slice
            && z_addr(lx / tb, ly / tb) <= curr_addr
    };

    let avail_left = x0 > 0;
    let avail_top = y0 > 0;
    let avail_tl = avail_left && avail_top;

    // Left column, indices -(i+1).
    for i in 0..2 * n {
        let yy = y + i;
        if avail_left && avail_at(x - 1, yy) {
            border[off - i - 1] = plane.get(x - 1, yy) as i32;
            avail[off - i - 1] = true;
        }
    }
    // Top row, indices i+1.
    for i in 0..2 * n {
        let xx = x + i;
        if avail_top && avail_at(xx, y - 1) {
            border[off + i + 1] = plane.get(xx, y - 1) as i32;
            avail[off + i + 1] = true;
        }
    }
    // Corner.
    if avail_tl && avail_at(x - 1, y - 1) {
        border[off] = plane.get(x - 1, y - 1) as i32;
        avail[off] = true;
    }

    // Clause 8.4.4.2.2: unavailable samples are replaced by propagating the
    // nearest available one, walking from the bottom-left sample upwards and
    // then along the top row.
    let dc_val = 1i32 << (pic.bit_depth - 1);
    let n_avail = avail[..size].iter().filter(|a| **a).count();
    if n_avail == 0 {
        for v in border[..size].iter_mut() {
            *v = dc_val;
        }
    } else if n_avail != size {
        let first = match avail[..size].iter().position(|a| *a) {
            Some(p) => border[p],
            None => dc_val,
        };
        if !avail[0] {
            border[0] = first;
        }
        for i in 1..size {
            if !avail[i] {
                border[i] = border[i - 1];
            }
        }
    }

    // Clause 8.4.4.2.2 only filters luma (4:4:4 chroma is not accepted here).
    if c == 0 && n > 4 && mode != DC && filter_flag(n, mode) {
        let bi_int = strong
            && c == 0
            && n == 32
            // H.265 8.4.4.2.3 compares the corner with the two outermost
            // reference samples, not with the midpoints used for filtering.
            && (border[off] + border[off + 2 * n] - 2 * border[off + n]).abs() < (1 << (pic.bit_depth - 5))
            && (border[off] + border[off - 2 * n] - 2 * border[off - n]).abs() < (1 << (pic.bit_depth - 5));
        let mut filtered = border;
        if bi_int {
            for i in 1..=(2 * n - 1) {
                filtered[off - i] = border[off] + ((i as i32 * (border[off - 2 * n] - border[off]) + 32) >> 6);
                filtered[off + i] = border[off] + ((i as i32 * (border[off + 2 * n] - border[off]) + 32) >> 6);
            }
        } else {
            for i in -(2 * n as i32 - 1)..=(2 * n as i32 - 1) {
                let idx = off as i32 + i;
                filtered[idx as usize] = (border[idx as usize + 1]
                    + 2 * border[idx as usize]
                    + border[idx as usize - 1]
                    + 2)
                    >> 2;
            }
        }
        border = filtered;
    }

    border
}

/// H.265 8.4.4.2.3: reference sample filtering is applied for luma only and
/// only for the angular modes far enough from horizontal and vertical.
fn filter_flag(n: usize, mode: u8) -> bool {
    let min_dist = ((mode as i32 - 26).abs()).min((mode as i32 - 10).abs());
    match n {
        8 => min_dist > 7,
        16 => min_dist > 1,
        32 => min_dist > 0,
        _ => false,
    }
}

fn clip(pic: &Picture, v: i32) -> u16 {
    v.clamp(0, (1 << pic.bit_depth) - 1) as u16
}

/// Predicts one transform block of `n_luma` luma samples at (x0, y0).
#[allow(clippy::too_many_arguments)]
pub fn predict(
    pic: &mut Picture,
    c: usize,
    x0: usize,
    y0: usize,
    n_luma: usize,
    mode: u8,
    strong: bool,
    disable_boundary_filter: bool,
    log2_ctb: u32,
    log2_min_tb: u32,
) {
    let shift = Picture::shift(c);
    let x = x0 >> shift;
    let y = y0 >> shift;
    let n = n_luma >> shift;
    debug_assert!(n >= 2);

    let border = build_border(pic, c, x0, y0, n_luma, strong, mode, log2_ctb, log2_min_tb);
    let off = 2 * n;
    if crate::trace::enabled("OC_ITRACE") {
        let mut s = String::new();
        for i in -(2 * n as i32)..=(2 * n as i32) {
            let sep = i == -(n as i32) || i == 0 || i == 1 || i == n as i32 + 1;
            s.push(if sep { '|' } else { ' ' });
            s.push_str(&format!("{:02x}", border[(off as i32 + i) as usize]));
        }
        eprintln!("ipred c{} xy{}:{} n{} mode{} {}", c, x0, y0, n, mode, s);
    }
    let bd = pic.bit_depth;
    // Stack scratch: the largest transform block is 32x32.
    let mut out_buf = [0u16; 32 * 32];
    let out = &mut out_buf[..n * n];
    let max = (1i32 << bd) - 1;
    #[inline(always)]
    fn clip_to(v: i32, max: i32) -> u16 {
        v.clamp(0, max) as u16
    }

    match mode {
        0 => {
            let log2 = n.trailing_zeros();
            for yy in 0..n {
                for xx in 0..n {
                    let v = ((n - 1 - xx) as i32 * border[off - 1 - yy]
                        + (xx + 1) as i32 * border[off + 1 + n]
                        + (n - 1 - yy) as i32 * border[off + 1 + xx]
                        + (yy + 1) as i32 * border[off - 1 - n]
                        + n as i32)
                        >> (log2 + 1);
                    out[yy * n + xx] = clip_to(v, max);
                }
            }
        }
        1 => {
            let mut dc = 0i32;
            for i in 0..n {
                dc += border[off + i + 1];
                dc += border[off - i - 1];
            }
            dc = (dc + n as i32) >> (n.trailing_zeros() + 1);
            for v in out.iter_mut() {
                *v = clip_to(dc, max);
            }
            if c == 0 && n < 32 {
                out[0] = clip_to((border[off - 1] + 2 * dc + border[off + 1] + 2) >> 2, max);
                for xx in 1..n {
                    out[xx] = clip_to((border[off + xx + 1] + 3 * dc + 2) >> 2, max);
                }
                for yy in 1..n {
                    out[yy * n] = clip_to((border[off - yy - 1] + 3 * dc + 2) >> 2, max);
                }
            }
        }
        m => {
            let angle = PRED_ANGLE[m as usize];
            let mut reference_buf = [0i32; MAX_BORDER];
            let reference = &mut reference_buf[..4 * n + 1];
            if m >= 18 {
                for i in 0..=n {
                    reference[off + i] = border[off + i];
                }
                if angle < 0 {
                    let inv = INV_ANGLE[m as usize - 11];
                    let lowest = (n as i32 * angle) >> 5;
                    if lowest < -1 {
                        for i in lowest..=-1 {
                            reference[(off as i32 + i) as usize] =
                                border[(off as i32 - ((i * inv + 128) >> 8)) as usize];
                        }
                    }
                } else {
                    for i in n + 1..=2 * n {
                        reference[off + i] = border[off + i];
                    }
                }
                for yy in 0..n {
                    for xx in 0..n {
                        let i_idx = ((yy as i32 + 1) * angle) >> 5;
                        let i_fact = ((yy as i32 + 1) * angle) & 31;
                        let base = off as i32 + xx as i32 + i_idx;
                        let v = if i_fact != 0 {
                            ((32 - i_fact) * reference[(base + 1) as usize]
                                + i_fact * reference[(base + 2) as usize]
                                + 16)
                                >> 5
                        } else {
                            reference[(base + 1) as usize]
                        };
                        out[yy * n + xx] = clip_to(v, max);
                    }
                }
                if m == 26 && c == 0 && n < 32 && !disable_boundary_filter {
                    for yy in 0..n {
                        out[yy * n] = clip_to(border[off + 1] + ((border[off - 1 - yy] - border[off]) >> 1), max);
                    }
                }
            } else {
                for i in 0..=n {
                    reference[off + i] = border[off - i];
                }
                if angle < 0 {
                    let inv = INV_ANGLE[m as usize - 11];
                    let lowest = (n as i32 * angle) >> 5;
                    if lowest < -1 {
                        for i in lowest..=-1 {
                            reference[(off as i32 + i) as usize] =
                                border[(off as i32 + ((i * inv + 128) >> 8)) as usize];
                        }
                    }
                } else {
                    for i in n + 1..=2 * n {
                        reference[off + i] = border[off - i];
                    }
                }
                for yy in 0..n {
                    for xx in 0..n {
                        let i_idx = ((xx as i32 + 1) * angle) >> 5;
                        let i_fact = ((xx as i32 + 1) * angle) & 31;
                        let base = off as i32 + yy as i32 + i_idx;
                        let v = if i_fact != 0 {
                            ((32 - i_fact) * reference[(base + 1) as usize]
                                + i_fact * reference[(base + 2) as usize]
                                + 16)
                                >> 5
                        } else {
                            reference[(base + 1) as usize]
                        };
                        out[yy * n + xx] = clip_to(v, max);
                    }
                }
                if m == 10 && c == 0 && n < 32 && !disable_boundary_filter {
                    for xx in 0..n {
                        out[xx] = clip_to(border[off - 1] + ((border[off + 1 + xx] - border[off]) >> 1), max);
                    }
                }
            }
        }
    }

    let _ = bd;
    let (pw, ph) = {
        let p = pic.plane(c);
        (p.width, p.height)
    };
    let plane = pic.plane_mut(c);
    // Copy row by row: a whole row is one slice assignment when the block is
    // fully inside the plane, which is the common case.  The old loop did a
    // bounds checked per sample write for every predicted sample.
    for yy in 0..n {
        if y + yy >= ph {
            break;
        }
        let row = &out[yy * n..yy * n + n];
        if x + n <= pw {
            let base = (y + yy) * pw + x;
            plane.data[base..base + n].copy_from_slice(row);
        } else {
            for xx in 0..n {
                if x + xx >= pw {
                    break;
                }
                plane.set(x + xx, y + yy, row[xx]);
            }
        }
    }

    pic.info.fill_rect(x0, y0, n << shift, n << shift, |s, i| {
        s.pred_mode[i] = PRED_INTRA;
    });
}
