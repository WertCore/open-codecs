//! Intra prediction (spec section 8.5.1).
//!
//! Modes in spec order: DC, V, H, D45, D135, D117, D153, D207, D63, TM.

use crate::transform::round2;

pub const DC_PRED: u8 = 0;
pub const V_PRED: u8 = 1;
pub const H_PRED: u8 = 2;
pub const D45_PRED: u8 = 3;
pub const D135_PRED: u8 = 4;
pub const D117_PRED: u8 = 5;
pub const D153_PRED: u8 = 6;
pub const D207_PRED: u8 = 7;
pub const D63_PRED: u8 = 8;
pub const TM_PRED: u8 = 9;

#[inline]
fn clip1(x: i32, bit_depth: u8) -> i32 {
    x.clamp(0, (1 << bit_depth) - 1)
}

fn at<'a>(pred: &'a mut [i32], i: usize, j: usize, size: usize) -> &'a mut i32 {
    &mut pred[i * size + j]
}

/// Fill the `size x size` transform block at `(x, y)` in `plane`
/// (row-major, stride `plane_w`) with intra prediction.
#[allow(clippy::too_many_arguments)]
pub fn predict_intra(
    plane: &mut [i32],
    plane_w: usize,
    x: usize,
    y: usize,
    have_left: bool,
    have_above: bool,
    not_on_right: bool,
    tx_sz: usize,
    mode: u8,
    bit_depth: u8,
) {
    let size = 1usize << (tx_sz + 2);
    let max_x = plane_w - 1;
    let sample = |plane: &[i32], xx: usize, yy: usize| plane[yy * plane_w + xx];

    // aboveRow[-1..2*size], stored offset by one.
    let mut above_buf = [0i32; 65];
    let above = &mut above_buf[..2 * size + 1];
    let mid = (1i32 << (bit_depth - 1)) - 1;
    for i in 0..size {
        above[i + 1] = if have_above {
            sample(plane, (x + i).min(max_x), y - 1)
        } else {
            mid
        };
    }
    for i in size..2 * size {
        above[i + 1] = if have_above && not_on_right && tx_sz == 0 {
            sample(plane, (x + i).min(max_x), y - 1)
        } else {
            above[size]
        };
    }
    above[0] = if have_above && have_left {
        sample(plane, x.saturating_sub(1).min(max_x), y - 1)
    } else if have_above {
        (1 << (bit_depth - 1)) + 1
    } else {
        mid
    };
    let mut left_buf = [0i32; 32];
    let left = &mut left_buf[..size];
    for i in 0..size {
        left[i] = if have_left {
            sample(plane, x - 1, (y + i).min(plane.len() / plane_w - 1))
        } else {
            (1 << (bit_depth - 1)) + 1
        };
    }

    // Fast paths: V/H/DC write straight into the plane.
    let plane_h = plane.len() / plane_w;
    let writable = size.min(plane_w - x);
    if mode == V_PRED {
        for i in 0..size {
            if y + i >= plane_h {
                break;
            }
            let dst = (y + i) * plane_w + x;
            plane[dst..dst + writable].copy_from_slice(&above[1..1 + writable]);
        }
        return;
    }
    if mode == H_PRED {
        for i in 0..size {
            if y + i >= plane_h {
                break;
            }
            let dst = (y + i) * plane_w + x;
            plane[dst..dst + writable].fill(left[i]);
        }
        return;
    }
    if mode == DC_PRED {
        let value = if have_left && have_above {
            let sum: i32 = left.iter().chain(above[1..=size].iter()).sum();
            (sum + size as i32) >> (tx_sz as u32 + 3)
        } else if have_left {
            let sum: i32 = left.iter().sum();
            (sum + (1 << (tx_sz + 1))) >> (tx_sz + 2)
        } else if have_above {
            let sum: i32 = above[1..=size].iter().sum();
            (sum + (1 << (tx_sz + 1))) >> (tx_sz + 2)
        } else {
            1 << (bit_depth - 1)
        };
        for i in 0..size {
            if y + i >= plane_h {
                break;
            }
            let dst = (y + i) * plane_w + x;
            plane[dst..dst + writable].fill(value);
        }
        return;
    }

    let mut pred_buf = [0i32; 1024];
    let pred = &mut pred_buf[..size * size];
    match mode {
        V_PRED => {
            for row in pred.chunks_mut(size) {
                for (j, slot) in row.iter_mut().enumerate() {
                    *slot = above[j + 1];
                }
            }
        }
        H_PRED => {
            for i in 0..size {
                for j in 0..size {
                    *at(pred, i, j, size) = left[i];
                }
            }
        }
        D207_PRED => {
            for j in 0..size {
                *at(pred, size - 1, j, size) = left[size - 1];
            }
            for i in 0..size - 1 {
                *at(pred, i, 0, size) = round2(left[i] + left[i + 1], 1);
            }
            for i in 0..size.saturating_sub(2) {
                *at(pred, i, 1, size) = round2(left[i] + 2 * left[i + 1] + left[i + 2], 2);
            }
            *at(pred, size - 2, 1, size) =
                round2(left[size - 2] + 3 * left[size - 1], 2);
            for j in 2..size {
                for i in (0..size - 1).rev() {
                    let v = pred[(i + 1) * size + (j - 2)];
                    *at(pred, i, j, size) = v;
                }
            }
        }
        D45_PRED => {
            for i in 0..size {
                for j in 0..size {
                    *at(pred, i, j, size) = if i + j + 2 < 2 * size {
                        round2(
                            above[i + j + 1] + 2 * above[i + j + 2] + above[i + j + 3],
                            2,
                        )
                    } else {
                        above[2 * size]
                    };
                }
            }
        }
        D63_PRED => {
            for i in 0..size {
                for j in 0..size {
                    let k = i / 2 + j;
                    *at(pred, i, j, size) = if i & 1 != 0 {
                        round2(above[k + 1] + 2 * above[k + 2] + above[k + 3], 2)
                    } else {
                        round2(above[k + 1] + above[k + 2], 1)
                    };
                }
            }
        }
        D117_PRED => {
            for j in 0..size {
                *at(pred, 0, j, size) = round2(above[j] + above[j + 1], 1);
            }
            *at(pred, 1, 0, size) = round2(left[0] + 2 * above[0] + above[1], 2);
            for j in 1..size {
                *at(pred, 1, j, size) =
                    round2(above[j - 1] + 2 * above[j] + above[j + 1], 2);
            }
            *at(pred, 2, 0, size) = round2(above[0] + 2 * left[0] + left[1], 2);
            for i in 3..size {
                *at(pred, i, 0, size) =
                    round2(left[i - 3] + 2 * left[i - 2] + left[i - 1], 2);
            }
            for i in 2..size {
                for j in 1..size {
                    let v = pred[(i - 2) * size + (j - 1)];
                    *at(pred, i, j, size) = v;
                }
            }
        }
        D135_PRED => {
            *at(pred, 0, 0, size) = round2(left[0] + 2 * above[0] + above[1], 2);
            for j in 1..size {
                *at(pred, 0, j, size) =
                    round2(above[j - 1] + 2 * above[j] + above[j + 1], 2);
            }
            *at(pred, 1, 0, size) = round2(above[0] + 2 * left[0] + left[1], 2);
            for i in 2..size {
                *at(pred, i, 0, size) =
                    round2(left[i - 2] + 2 * left[i - 1] + left[i], 2);
            }
            for i in 1..size {
                for j in 1..size {
                    let v = pred[(i - 1) * size + (j - 1)];
                    *at(pred, i, j, size) = v;
                }
            }
        }
        D153_PRED => {
            *at(pred, 0, 0, size) = round2(left[0] + above[0], 1);
            for i in 1..size {
                *at(pred, i, 0, size) = round2(left[i - 1] + left[i], 1);
            }
            *at(pred, 0, 1, size) = round2(left[0] + 2 * above[0] + above[1], 2);
            *at(pred, 1, 1, size) = round2(above[0] + 2 * left[0] + left[1], 2);
            for i in 2..size {
                *at(pred, i, 1, size) =
                    round2(left[i - 2] + 2 * left[i - 1] + left[i], 2);
            }
            for j in 2..size {
                *at(pred, 0, j, size) =
                    round2(above[j - 2] + 2 * above[j - 1] + above[j], 2);
            }
            for i in 1..size {
                for j in 2..size {
                    let v = pred[(i - 1) * size + (j - 2)];
                    *at(pred, i, j, size) = v;
                }
            }
        }
        TM_PRED => {
            for i in 0..size {
                for j in 0..size {
                    *at(pred, i, j, size) =
                        clip1(above[j + 1] + left[i] - above[0], bit_depth);
                }
            }
        }
        _ => {
            // DC_PRED (and any out-of-range value the caller filtered).
            let value = if have_left && have_above {
                let sum: i32 = left.iter().chain(above[1..=size].iter()).sum();
                (sum + size as i32) >> (tx_sz as u32 + 3)
            } else if have_left {
                let sum: i32 = left.iter().sum();
                (sum + (1 << (tx_sz + 1))) >> (tx_sz + 2)
            } else if have_above {
                let sum: i32 = above[1..=size].iter().sum();
                (sum + (1 << (tx_sz + 1))) >> (tx_sz + 2)
            } else {
                1 << (bit_depth - 1)
            };
            for slot in pred.iter_mut() {
                *slot = value;
            }
        }
    }

    let plane_h = plane.len() / plane_w;
    for i in 0..size {
        if y + i >= plane_h {
            break;
        }
        let dst = (y + i) * plane_w + x;
        let writable = size.min(plane_w - x);
        plane[dst..dst + writable].copy_from_slice(&pred[i * size..i * size + writable]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_at_origin_is_midpoint() {
        let mut plane = vec![0i32; 16 * 16];
        predict_intra(&mut plane, 16, 0, 0, false, false, true, 0, DC_PRED, 8);
        assert!(
            (0..4).all(|y| (0..4).all(|x| plane[y * 16 + x] == 128)),
            "DC at origin must fill the 4x4 block with 128"
        );
    }

    #[test]
    fn v_pred_copies_above_row() {
        let mut plane = vec![0i32; 16 * 16];
        for x in 0..16 {
            plane[3 * 16 + x] = 40 + x as i32;
        }
        predict_intra(&mut plane, 16, 4, 4, true, true, true, 0, V_PRED, 8);
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(plane[(4 + i) * 16 + 4 + j], 44 + j as i32);
            }
        }
    }
}
