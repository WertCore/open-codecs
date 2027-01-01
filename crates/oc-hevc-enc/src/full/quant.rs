//! From coefficients to levels and back (H.265 8.6), with the choice of levels
//! by what they cost.

use oc_hevc::contexts::*;
use oc_hevc::residual::{last_sig_ctx, scan_order, SCAN_VERT};
use oc_hevc::transform::{add_to_picture, dequantize, Coefficients, Kind};

use super::syntax::{cost, remaining_bits, significance, Models, BIT};
use crate::kernels::{with_avx2, Pixel, Quantizer};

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

/// The dead zone that [`round`] has for blocks predicted from other pictures.
pub fn quantizer(qp: i32, depth: u32, log2: u32) -> Quantizer {
    let qp = qp as u32;
    let shift = 14 + qp / 6 + 15 - depth - log2;
    Quantizer { scale: SCALES[qp as usize % 6], rounding: 85 << (shift - 9), shift }
}

with_avx2! {
    /// Levels of coefficients; the OR of all of them, and how much they change the
    /// sum of squared errors after scaling.
    fn round_all / round_all_body / round_all_avx2 (
        coefficients: &[i16], by: u32, rounding: u32, shift: u32, out: &mut [i16],
    ) -> (i16, f32)
}

#[inline(always)]
fn round_all_body(coefficients: &[i16], by: u32, rounding: u32, shift: u32, out: &mut [i16]) -> (i16, f32) {
    let mut any = 0;
    let mut change = [0f32; 4];
    for (out, from) in out.chunks_exact_mut(4).zip(coefficients.chunks_exact(4)) {
        for i in 0..4 {
            let v = from[i];
            let scaled = v.unsigned_abs() as u32 * by;
            let size = (scaled + rounding) >> shift;
            let sign = v >> 15;
            out[i] = (size as i16 ^ sign).wrapping_sub(sign);
            any |= size as i16;
            // (a - b)^2 - a^2
            let level = (size << shift) as i32 as f32;
            change[i] += level * (level - 2.0 * scaled as i32 as f32);
        }
    }
    (any, change[0] + change[1] + change[2] + change[3])
}

/// Rounds with a dead zone. How much that changes the error, or none if there are
/// no levels; `out` has them in any case.
pub fn round(block: &Block, coefficients: &[i16; 1024], out: &mut [i16]) -> Option<f32> {
    let scale = block.scale();
    let rounding = if block.intra { 171 } else { 85 } << (scale.shift - 9);
    let (any, change) = round_all(&coefficients[..out.len()], scale.by, rounding, scale.shift, out);
    if any == 0 {
        return None;
    }
    let more = if block.hide { hide_signs(block, coefficients, out) } else { 0.0 };
    Some(change * block.error(&scale) + more)
}

/// Costs of the absolute value of a level in the state that a group is in.
#[derive(Clone, Copy)]
struct Sizes {
    /// For one; for the first larger one: two, and above; for later ones, or
    /// without flags.
    greater1: [u32; 2],
    greater2: [u32; 2],
}

/// Memory for [`optimise`], where only what belongs to groups with levels has a
/// meaning.
pub struct Choices {
    chosen: [f32; 1024],
    significant: [f32; 1024],
    levels: [u16; 1024],
}

impl Default for Choices {
    fn default() -> Self {
        Choices { chosen: [0.0; 1024], significant: [0.0; 1024], levels: [0; 1024] }
    }
}

/// Chooses levels for the lowest sum of error and worth of their bits. Levels are
/// decided one after the other as they are coded, each as if it were the last;
/// then groups are left out, and the last level is moved, where that is better.
///
/// Gives the cost with `flags`, the bits that say whether there are levels,
/// compared to the error without any; or none if nothing is better.
pub fn optimise(
    block: &Block, coefficients: &[i16; 1024], models: &Models, flags: [u32; 2], choices: &mut Choices, out: &mut [i16],
) -> Option<f32> {
    let n = 1usize << block.log2;
    let Scale { by, shift } = block.scale();
    let half = 1u32 << (shift - 1);
    let out = &mut out[..n * n];
    // The smallest coefficient that could get a level.
    let least = half.div_ceil(by);
    if least > 32768 {
        return None;
    }
    // Which groups have one, by column and row.
    let mut worthy = [0u8; 8];
    if !worthy_groups(&coefficients[..n * n], n, (least - 1) as u16, &mut worthy) {
        return None;
    }
    let order = scan_order(block.log2, block.scan);
    let place = |group: usize| (order[group * 16].0 as usize / 4, order[group * 16].1 as usize / 4);
    let last_group = (0..n * n / 16).rev().find(|&g| worthy[place(g).1] >> place(g).0 & 1 != 0)?;
    let chroma = block.component > 0;
    let unit = block.error(&block.scale());
    let lambda = block.lambda / BIT as f32;
    let scaled_at = |at: usize| {
        let (x, y) = order[at];
        coefficients[(y as usize * n + x as usize) & 1023].unsigned_abs() as u32 * by
    };
    let last = (last_group * 16..last_group * 16 + 16).rev().find(|&at| scaled_at(at) + half >= 1 << shift)?;

    // By position in the order, the cost of the choice compared to the error of no
    // level, and the part of that for saying whether there is one.
    let Choices { chosen, significant, levels } = choices;
    let mut told = [0f32; 64];
    let mut filled = [0u16; 9];
    // (a - b)^2 - a^2, without the loss of large numbers.
    let change = |scaled: u32, level: u32| {
        let level = (level << shift) as f32;
        level * (level - 2.0 * scaled as f32) * unit
    };
    let model = |ctx: usize| models[ctx & 255];
    let mut greater1 = 1;
    let mut total = 0f32;
    for group in (0..=last_group).rev() {
        let (gx, gy) = place(group);
        let right = filled[gy] >> (gx + 1) & 1 != 0;
        let below = filled[gy + 1] >> gx & 1 != 0;
        let between = group > 0 && group < last_group;
        let [no, yes] = if between {
            let m = model(CODED_SUB_BLOCK + (right || below) as usize + 2 * chroma as usize);
            [cost(m, false) as f32 * lambda, cost(m, true) as f32 * lambda]
        } else {
            [0.0; 2]
        };
        if between && worthy[gy] >> gx & 1 == 0 {
            told[group] = no;
            total += no;
            continue;
        }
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
        let mut sum = 0f32;
        let top = if group == last_group { last % 16 } else { 15 };
        // Costs of the few contexts that a group has.
        let few: [[f32; 2]; 3] = std::array::from_fn(|i| {
            let m = model(base + i);
            [cost(m, false) as f32 * lambda, cost(m, true) as f32 * lambda]
        });
        for p in (0..=top).rev() {
            let at = group * 16 + p;
            let scaled = scaled_at(at);
            let is_last = at == last;
            let [no, yes] = if is_last {
                [0.0; 2]
            } else if p > 0 && block.log2 > 2 {
                few[map[p] as usize % 3]
            } else {
                let m = model(if p > 0 { base + map[p] as usize } else { first });
                [cost(m, false) as f32 * lambda, cost(m, true) as f32 * lambda]
            };
            let most = (scaled + half) >> shift;
            if most == 0 {
                chosen[at] = no;
                significant[at] = no;
                levels[at] = 0;
                sum += no;
                continue;
            }
            let mut best = (if is_last { f32::MAX } else { no }, 0, no);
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
            for level in [most, most - 1] {
                if level > 0 {
                    let cost = change(scaled, level) + yes + bits(level) as f32 * lambda;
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
            chosen[at] = best.0;
            levels[at] = best.1 as u16;
            significant[at] = best.2;
            sum += best.0;
        }
        if between {
            if count == 0 || no < sum + yes {
                // Nothing in between counts any more.
                sum = no;
                told[group] = no;
                levels[group * 16..][..16].fill(0);
                chosen[group * 16..][..16].fill(0.0);
                significant[group * 16..][..16].fill(0.0);
                count = 0;
            } else {
                sum += yes;
                told[group] = yes;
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
    let mut best = (flags[0] as f32 * lambda, None);
    let mut here = total + flags[1] as f32 * lambda;
    'groups: for group in (0..=last_group).rev() {
        here -= told[group];
        let (gx, gy) = place(group);
        if filled[gy] >> gx & 1 == 0 {
            // Without levels, and only the first group has other costs then.
            continue;
        }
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
            here -= chosen[at];
        }
    }
    let end = best.1?;
    out.fill(0);
    for group in 0..=end / 16 {
        let (gx, gy) = place(group);
        if filled[gy] >> gx & 1 == 0 {
            continue;
        }
        for at in group * 16..(group * 16 + 16).min(end + 1) {
            if levels[at] > 0 {
                let place = order[at].1 as usize * n + order[at].0 as usize;
                let level = levels[at] as i16;
                out[place] = if coefficients[place & 1023] < 0 { -level } else { level };
            }
        }
    }
    Some(best.0 + if block.hide { hide_signs(block, coefficients, out) } else { 0.0 })
}

with_avx2! {
    /// Marks the groups of 4x4 with a coefficient larger than `limit`. Whether
    /// there are any.
    fn worthy_groups / worthy_groups_body / worthy_groups_avx2 (coefficients: &[i16], n: usize, limit: u16, out: &mut [u8; 8]) -> bool
}

#[inline(always)]
fn worthy_groups_body(coefficients: &[i16], n: usize, limit: u16, out: &mut [u8; 8]) -> bool {
    let mut any = false;
    for (out, rows) in out.iter_mut().zip(coefficients.chunks_exact(4 * n)) {
        let mut largest = [0u16; 32];
        for row in rows.chunks_exact(n) {
            for (to, v) in largest.iter_mut().zip(row) {
                *to = (*to).max(v.unsigned_abs());
            }
        }
        if largest.iter().fold(0, |m, &v| v.max(m)) <= limit {
            continue;
        }
        for (x, four) in largest.chunks_exact(4).enumerate() {
            *out |= (four.iter().any(|&v| v > limit) as u8) << x;
        }
        any = true;
    }
    any
}

/// Makes the parity of each group that hides a sign tell it (8.6.2 and
/// 7.4.9.11), with the change of one level that costs least. About what that costs.
fn hide_signs(block: &Block, coefficients: &[i16; 1024], out: &mut [i16]) -> f32 {
    let n = 1usize << block.log2;
    let Scale { by, shift } = block.scale();
    let unit = block.error(&block.scale());
    let order = scan_order(block.log2, block.scan);
    let place = |at: usize| order[at].1 as usize * n + order[at].0 as usize;
    let mut beyond = true;
    let mut total = 0.0;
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
            total -= block.lambda;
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
            // A new first level takes over the hidden sign.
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
        let (change, p, step) = best;
        // The sign itself is not told any more.
        total += change - block.lambda;
        let to = &mut out[at(p)];
        let down = if *to != 0 { *to < 0 } else { coefficients[at(p) & 1023] < 0 };
        *to += if down { -step } else { step };
    }
    total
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
