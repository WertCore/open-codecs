//! From coefficients to levels and back (H.265 8.6), with the choice of levels
//! by what they cost.

use oc_hevc::contexts::*;
use oc_hevc::residual::{last_sig_ctx, scan_order, SCAN_VERT};
use oc_hevc::transform::{add_to_picture, dequantize, Coefficients, Kind};

use super::syntax::{cost, remaining_bits, significance, Models, BIT};
use crate::kernels::Pixel;

const SCALES: [u32; 6] = [26214, 23302, 20560, 18396, 16384, 14564];

/// What a transform block is quantised for.
#[derive(Clone, Copy)]
pub struct Block {
    pub log2: u32,
    pub component: usize,
    pub scan: u8,
    /// With the offset for more than eight bits.
    pub qp: i32,
    pub depth: u32,
    pub intra: bool,
    /// Worth of a bit in squared differences of samples.
    pub lambda: f32,
    pub hide: bool,
}

struct Scale {
    by: u32,
    shift: u32,
}

impl Block {
    fn scale(&self) -> Scale {
        let qp = self.qp as u32;
        Scale { by: SCALES[qp as usize % 6], shift: 14 + qp / 6 + 15 - self.depth - self.log2 }
    }

    /// What a squared difference of 1 after scaling is in squared samples.
    fn error(&self, scale: &Scale) -> f32 {
        // Coefficients have 2^(15 - depth - log2) times the size of orthonormal ones.
        let gain = (1u32 << (15 - self.depth - self.log2)) as f32 * scale.by as f32;
        1.0 / (gain * gain)
    }
}

/// Rounds with a dead zone. Whether there are levels; `out` has them in any case.
pub fn round(block: &Block, coefficients: &[i16; 1024], out: &mut [i16]) -> bool {
    let scale = block.scale();
    let rounding = if block.intra { 171 } else { 85 } << (scale.shift - 9);
    let mut any = 0;
    for (out, &v) in out.iter_mut().zip(coefficients) {
        let size = ((v.unsigned_abs() as u32 * scale.by + rounding) >> scale.shift) as i16;
        let sign = v >> 15;
        *out = (size ^ sign).wrapping_sub(sign);
        any |= size;
    }
    if any != 0 && block.hide {
        hide_signs(block, coefficients, out);
    }
    any != 0 && out.iter().any(|&v| v != 0)
}

/// Costs of the absolute value of a level in the state that a group is in.
#[derive(Clone, Copy)]
struct Sizes {
    /// For one; for the first larger one: two, and above; for later ones, or
    /// without flags.
    greater1: [u32; 2],
    greater2: [u32; 2],
}

/// Chooses levels for the lowest sum of error and worth of their bits. Levels are
/// decided one after the other as they are coded, each as if it were the last;
/// then groups are left out, and the last level is moved, where that is better.
pub fn optimise(block: &Block, coefficients: &[i16; 1024], models: &Models, coded_cost: [u32; 2], out: &mut [i16]) -> bool {
    let n = 1usize << block.log2;
    let Scale { by, shift } = block.scale();
    let half = 1u32 << (shift - 1);
    let out = &mut out[..n * n];
    out.fill(0);
    let largest = coefficients[..n * n].iter().fold(0, |m, v| m | v.unsigned_abs());
    if largest as u32 * by + half < 1 << shift {
        return false;
    }
    let order = scan_order(block.log2, block.scan);
    let chroma = block.component > 0;
    let unit = block.error(&block.scale());
    let lambda = block.lambda / BIT as f32;
    let scaled_at = |at: usize| {
        let (x, y) = order[at];
        coefficients[(y as usize * n + x as usize) & 1023].unsigned_abs() as u32 * by
    };
    let Some(last) = (0..n * n).rev().find(|&at| scaled_at(at) + half >= 1 << shift) else { return false };

    // By position in the order: the error without a level, the cost of the
    // choice, and the part of that for saying that there is one.
    let mut without = [0f32; 1024];
    let mut chosen = [0f32; 1024];
    let mut significant = [0f32; 1024];
    let mut levels = [0u16; 1024];
    let mut flags = [0f32; 64];
    let mut filled = [0u16; 9];
    let square = |v: u32| v as f32 * v as f32 * unit;
    let model = |ctx: usize| models[ctx & 255];
    let last_group = last / 16;
    let mut greater1 = 1;
    let mut total = 0f32;
    for group in (0..=last_group).rev() {
        let (gx, gy) = (order[group * 16].0 as usize / 4, order[group * 16].1 as usize / 4);
        let right = filled[gy] >> (gx + 1) & 1 != 0;
        let below = filled[gy + 1] >> gx & 1 != 0;
        let (map, base, first) = significance(block.log2, chroma, block.scan, group, right, below);
        let set = (if group > 0 && !chroma { 2 } else { 0 }) + (group != last_group && greater1 == 0) as usize;
        let before = greater1;
        greater1 = 1;
        let greater2 = {
            let m = model(GT2 + 4 * chroma as usize + set);
            [cost(m, false), cost(m, true)]
        };
        let one = |greater1: usize| {
            let m = model(GT1 + 16 * chroma as usize + 4 * set + greater1);
            [cost(m, false), cost(m, true)]
        };
        let mut sizes = Sizes { greater1: one(1), greater2 };
        let (mut count, mut larger, mut rice) = (0, false, 0);
        let (mut sum, mut sum_without) = (0f32, 0f32);
        let top = if group == last_group { last % 16 } else { 15 };
        for p in (0..=top).rev() {
            let at = group * 16 + p;
            let scaled = scaled_at(at);
            let empty = square(scaled);
            without[at] = empty;
            sum_without += empty;
            let is_last = at == last;
            let m = model(if p > 0 { base + map[p] as usize } else { first });
            let [no, yes] = if is_last { [0.0; 2] } else { [cost(m, false) as f32 * lambda, cost(m, true) as f32 * lambda] };
            let most = (scaled + half) >> shift;
            let mut best = (empty + no, 0, no);
            if most > 0 {
                if is_last {
                    best.0 = f32::MAX;
                }
                let base = if count >= 8 { 1 } else if larger { 2 } else { 3 };
                let bits = |level: u32| -> u32 {
                    let mut bits = BIT;
                    if count < 8 {
                        bits += sizes.greater1[(level > 1) as usize];
                        if level > 1 && !larger {
                            bits += sizes.greater2[(level > 2) as usize];
                        }
                    }
                    if level >= base {
                        bits += remaining_bits(level - base, rice) * BIT;
                    }
                    bits
                };
                for level in [most, most.saturating_sub(1)] {
                    if level > 0 {
                        let error = square(scaled.abs_diff(level << shift));
                        let cost = error + yes + bits(level) as f32 * lambda;
                        if cost < best.0 {
                            best = (cost, level, yes);
                        }
                    }
                }
                let level = best.1;
                if level > 0 {
                    if level >= base && level > 3 << rice {
                        rice = (rice + 1).min(4);
                    }
                    if count < 8 {
                        if level > 1 {
                            greater1 = 0;
                            larger = true;
                        } else if greater1 > 0 && greater1 < 3 {
                            greater1 += 1;
                        }
                        sizes.greater1 = one(greater1);
                    }
                    count += 1;
                }
            }
            chosen[at] = best.0;
            levels[at] = best.1 as u16;
            significant[at] = best.2;
            sum += best.0;
        }
        if group > 0 && group < last_group {
            let m = model(CODED_SUB_BLOCK + (right || below) as usize + 2 * chroma as usize);
            let [no, yes] = [cost(m, false) as f32 * lambda, cost(m, true) as f32 * lambda];
            if count == 0 || sum_without + no < sum + yes {
                sum = sum_without + no;
                flags[group] = no;
                levels[group * 16..][..16].fill(0);
                // Nothing in between counts any more.
                chosen[group * 16..][..16].copy_from_slice(&without[group * 16..][..16]);
                significant[group * 16..][..16].fill(0.0);
                if count > 0 {
                    count = 0;
                }
            } else {
                sum += yes;
                flags[group] = yes;
            }
        }
        if count > 0 {
            filled[gy] |= 1 << gx;
        } else if group != last_group {
            greater1 = before;
        }
        total += sum;
    }

    // Where to end. `total` is the cost of everything without the last position.
    let axis = |offset: usize| {
        let mut costs = [0u32; 32];
        let mut ones = 0;
        let longest = 2 * block.log2 - 1;
        let mut at = 0;
        for prefix in 0..=longest {
            let ctx = last_sig_ctx(block.component, block.log2, prefix) + offset;
            let end = ones + if prefix < longest { cost(model(ctx), false) } else { 0 };
            let suffix = if prefix < 4 { 0 } else { prefix / 2 - 1 };
            for _ in 0..1 << suffix {
                costs[at & 31] = end + suffix * BIT;
                at += 1;
            }
            if prefix < longest {
                ones += cost(model(ctx), true);
            }
        }
        costs
    };
    let costs = [axis(0), axis(18)];
    let position = |at: usize| {
        let (mut x, mut y) = (order[at].0 as usize, order[at].1 as usize);
        if block.scan == SCAN_VERT {
            std::mem::swap(&mut x, &mut y);
        }
        (costs[0][x & 31] + costs[1][y & 31]) as f32 * lambda
    };
    let nothing: f32 = without[..=last].iter().sum::<f32>() + coded_cost[0] as f32 * lambda;
    let mut best = (nothing, None);
    let mut here = total + coded_cost[1] as f32 * lambda;
    'groups: for group in (0..=last_group).rev() {
        here -= flags[group];
        for p in (0..16).rev() {
            let at = group * 16 + p;
            if at > last {
                continue;
            }
            if levels[at] > 0 {
                let cost = here - significant[at] + position(at);
                if cost < best.0 {
                    best = (cost, Some(at));
                }
                if levels[at] > 1 {
                    break 'groups;
                }
            }
            here += without[at] - chosen[at];
        }
    }
    let Some(end) = best.1 else { return false };
    for at in 0..=end {
        if levels[at] > 0 {
            let place = order[at].1 as usize * n + order[at].0 as usize;
            let level = levels[at] as i16;
            out[place] = if coefficients[place & 1023] < 0 { -level } else { level };
        }
    }
    if block.hide {
        hide_signs(block, coefficients, out);
    }
    true
}

/// Makes the parity of each group that hides a sign tell it (8.6.2 and
/// 7.4.9.11), with the change of one level that costs least.
fn hide_signs(block: &Block, coefficients: &[i16; 1024], out: &mut [i16]) {
    let n = 1usize << block.log2;
    let Scale { by, shift } = block.scale();
    let unit = block.error(&block.scale());
    let order = scan_order(block.log2, block.scan);
    let place = |at: usize| order[at].1 as usize * n + order[at].0 as usize;
    let mut beyond = true;
    for group in (0..n * n / 16).rev() {
        let (gx, gy) = order[group * 16];
        if (0..4).all(|r| out[(gy as usize + r) * n + gx as usize..][..4] == [0; 4]) {
            continue;
        }
        let at = |p: usize| place(group * 16 + p);
        let high = (0..16).rev().find(|&p| out[at(p)] != 0).unwrap_or(0);
        let low = (0..16).find(|&p| out[at(p)] != 0).unwrap_or(0);
        let top = if beyond { high } else { 15 };
        beyond = false;
        if high - low <= 3 {
            continue;
        }
        let sum: u32 = (0..16).map(|p| out[at(p)].unsigned_abs() as u32).sum();
        let negative = out[at(low)] < 0;
        if (sum & 1 != 0) == negative {
            continue;
        }
        let error = |scaled: u32, level: u32| {
            let d = scaled.abs_diff(level << shift) as f32;
            d * d * unit
        };
        let mut best = (f32::MAX, 0, 0i16);
        for p in 0..=top {
            let (coefficient, level) = (coefficients[at(p) & 1023], out[at(p)].unsigned_abs() as u32);
            let scaled = coefficient.unsigned_abs() as u32 * by;
            let now = error(scaled, level);
            // A new first level takes over the hidden sign. One whose
            // coefficient is zero may have either.
            if level > 0 || p > low || (coefficient < 0) == negative {
                let bits = match level {
                    0 => 4.0,
                    1 => 1.5,
                    _ => 0.5,
                };
                let change = error(scaled, level + 1) - now + block.lambda * bits;
                if level < 32767 && change < best.0 {
                    best = (change, p, 1);
                }
            }
            if level > 1 || (level == 1 && p != low && p != high) {
                let change = error(scaled, level - 1) - now - block.lambda * if level == 1 { 4.0 } else { 0.5 };
                if change < best.0 {
                    best = (change, p, -1);
                }
            }
        }
        let (_, p, step) = best;
        let to = &mut out[at(p)];
        let down = if *to != 0 { *to < 0 } else { coefficients[at(p) & 1023] < 0 };
        *to += if down { -step } else { step };
    }
}

/// Adds what a decoder gets from levels to the prediction in `to`. `scaled` is
/// zero before and after.
#[allow(clippy::too_many_arguments)]
pub fn restore<T: Pixel>(
    levels: &[i16], n: usize, qp: i32, depth: u32, skip: bool, kind: Kind, scaled: &mut [i16; 1024], to: &mut [T], stride: usize,
) {
    let log2 = n.trailing_zeros();
    if skip {
        let shift = 20 - depth;
        for (levels, to) in levels.chunks_exact(n).zip(to.chunks_mut(stride)) {
            for (&level, to) in levels.iter().zip(to) {
                let d = dequantize(level as i32, qp, depth, log2, 16);
                let sum = to.wide() as i32 + ((d * 128 + (1 << (shift - 1))) >> shift);
                *to = T::narrow(sum.clamp(0, (1 << depth) - 1) as u16);
            }
        }
        return;
    }
    let (mut columns, mut rows) = (0, 0);
    for (y, row) in levels[..n * n].chunks_exact(n).enumerate() {
        for (x, four) in row.chunks_exact(4).enumerate() {
            if four == [0; 4] {
                continue;
            }
            rows = y + 1;
            columns = columns.max(4 * x + 1 + four.iter().rposition(|&v| v != 0).unwrap_or(0));
            for (to, &level) in scaled[y * n + 4 * x..].iter_mut().zip(four) {
                *to = dequantize(level as i32, qp, depth, log2, 16) as i16;
            }
        }
    }
    add_to_picture(Coefficients { levels: scaled, n, columns, rows }, kind, depth, to, stride);
}
