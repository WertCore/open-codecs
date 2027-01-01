//! The shape of the spectrum in each band (RFC 6716, section 4.3.4, with the
//! changes of RFC 8251, section 9). How the angles of a split are coded, how bits
//! go to its halves and where a band without pulses takes its sound from is not in
//! the prose, and follows `bands.c` of the appendix.

use super::allocation::Allocation;
use super::pulses::{self, log2_eighths, WIDEST};
use super::tables::{BANDS, EDGES};
use super::vector::{deinterleave, haar, interleave, normalize, rotate_back, scale};
use super::{Shape, Spectrum};
use crate::range::RangeDecoder;

const BIT: i32 = 8;

/// For each band and channel, which of the short blocks have any sound.
pub type Masks = [[u8; BANDS]; 2];

/// What all bands of a frame have in common.
pub struct Options {
    /// How much the pulses are spread, from 0 to 3.
    pub spread: usize,
    /// How much finer each band is in time (below 0) or in frequency.
    pub resolution: [i32; BANDS],
    /// For the shapes, in eighths of a bit.
    pub total: i32,
    /// Whether channels may be the negative of each other.
    pub inversion: bool,
}

struct Reader<'r, 'd> {
    range: &'r mut RangeDecoder<'d>,
    spread: usize,
    inversion: bool,
    /// What is left of the frame, in eighths of a bit.
    left: i32,
    seed: u32,
}

/// Reads the unit vectors of all bands. `seed` is for the noise.
pub fn read(
    range: &mut RangeDecoder,
    shape: &Shape,
    options: &Options,
    allocation: &Allocation,
    spectrum: &mut Spectrum,
    seed: &mut u32,
) -> Masks {
    let &Shape { start, end, lm, .. } = shape;
    let edge = |band: usize| EDGES[band] << lm;
    let blocks = shape.blocks();
    let stereo = shape.channels == 2;
    let mut masks = Masks::default();
    let mut dual = allocation.dual;
    let mut balance = allocation.balance;
    // The bands so far, with a mean square of 1. Mid, or left and right.
    let mut done = [[0f32; EDGES[BANDS] << 3]; 2];
    // The last band that can give its sound to others.
    let mut donor = 0;
    let mut dense = true;
    let mut reader = Reader {
        range,
        spread: options.spread,
        inversion: options.inversion,
        left: 0,
        seed: *seed,
    };
    for band in start..end {
        let bins = edge(band)..edge(band + 1);
        let n = bins.len();
        let used = reader.range.used_eighths();
        if band != start {
            balance -= used;
        }
        reader.left = options.total - used - 1;
        let bits = if band < allocation.coded {
            let part = balance / (allocation.coded - band).min(3) as i32;
            let bits = allocation.shape[band] + part;
            bits.min(reader.left + 1).clamp(0, 16383)
        } else {
            0
        };

        let second = band == start + 1;
        if (edge(band) >= edge(start) + n || second) && (dense || donor == 0) {
            donor = band;
        }
        if second {
            // The first band may be too narrow for this one: part of it repeats.
            let first = edge(band) - edge(start);
            for done in &mut done {
                let from = edge(start) + 2 * first - n.max(first);
                done.copy_within(from..edge(band), edge(band));
            }
        }
        let resolution = options.resolution[band];
        let mut fill = [(1u32 << blocks) - 1; 2];
        let mut from = None;
        if donor != 0 && (options.spread != 3 || blocks > 1 || resolution < 0) {
            // Not from where this band would come into it.
            let low = edge(start).max(edge(donor).saturating_sub(n));
            from = Some(low..low + n);
            let first = (0..donor).rev().find(|&b| edge(b) <= low).unwrap_or(0);
            let last = (donor..band).find(|&b| edge(b) >= low + n).unwrap_or(band);
            for (fill, masks) in fill.iter_mut().zip(&masks) {
                let bands = first..last.max(first + 1);
                *fill = masks[bands]
                    .iter()
                    .fold(0, |all, &mask| all | u32::from(mask));
            }
            if !stereo {
                fill[1] = fill[0];
            }
        }
        if dual && band == allocation.intensity {
            dual = false;
            let [left, right] = &mut done;
            let below = edge(start)..edge(band);
            for (left, right) in left[below.clone()].iter_mut().zip(&right[below]) {
                *left = 0.5 * (*left + right);
            }
        }

        let mut copies = [[0f32; WIDEST]; 2];
        if let Some(from) = from.clone() {
            for (copy, done) in copies.iter_mut().zip(&done) {
                copy[..n].copy_from_slice(&done[from.clone()]);
            }
        }
        let [copy_x, copy_y] = &mut copies;
        let has = from.is_some();
        let fold_x = has.then_some(&mut copy_x[..n]);
        let fold_y = has.then_some(&mut copy_y[..n]);
        let [x, y] = &mut spectrum.0;
        let (x, y) = (&mut x[bins.clone()], &mut y[bins.clone()]);
        let [done_x, done_y] = &mut done;
        let (out_x, out_y) = (&mut done_x[bins.clone()], &mut done_y[bins]);
        let block = Block {
            blocks,
            lm: lm as i32,
            resolution,
        };
        if dual {
            masks[0][band] = reader.single(x, bits / 2, block, fold_x, fill[0], 1.0, Some(out_x));
            masks[1][band] = reader.single(y, bits / 2, block, fold_y, fill[1], 1.0, Some(out_y));
        } else {
            let fill = fill[0] | fill[1];
            let mask = if stereo {
                let joint = band < allocation.intensity;
                reader.pair(x, y, bits, block, fold_x, fill, joint, out_x)
            } else {
                reader.single(x, bits, block, fold_x, fill, 1.0, Some(out_x))
            };
            masks[0][band] = mask;
            masks[1][band] = mask;
        }
        balance += allocation.shape[band] + used;
        // Bands with a bit per bin are good enough for others.
        dense = bits > n as i32 * BIT;
    }
    *seed = reader.seed;
    masks
}

/// How a band, or a part of it, is divided in time.
#[derive(Clone, Copy)]
struct Block {
    blocks: usize,
    /// The frame is 2.5 ms times 2 to this; it goes down to -1 with each split.
    lm: i32,
    resolution: i32,
}

/// The split of a vector into two.
struct Split {
    /// From 0, all in the first, to 16384, all in the second.
    angle: i32,
    /// The factors of both halves.
    first: f32,
    second: f32,
    /// The bits that the second half gets less than the first.
    delta: i32,
}

pub fn next_random(seed: u32) -> u32 {
    seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

impl Reader<'_, '_> {
    /// A bit for the sign of one bin.
    fn sign(&mut self, bits: &mut i32) -> f32 {
        if self.left < BIT {
            return 1.0;
        }
        self.left -= BIT;
        *bits -= BIT;
        1.0 - 2.0 * self.range.raw(1) as f32
    }

    /// The band of one channel, or of mid or side. `fold` is what it can take its
    /// sound from, `out` is for others that do. Returns which blocks have sound.
    #[allow(clippy::too_many_arguments)]
    fn single(
        &mut self,
        x: &mut [f32],
        mut bits: i32,
        block: Block,
        mut fold: Option<&mut [f32]>,
        mut fill: u32,
        gain: f32,
        out: Option<&mut [f32]>,
    ) -> u8 {
        let n = x.len();
        if n == 1 {
            x[0] = self.sign(&mut bits);
            if let Some(out) = out {
                out[0] = x[0];
            }
            return 1;
        }
        let Block {
            mut blocks,
            lm,
            resolution,
        } = block;
        let long = blocks == 1;
        // Joins blocks for a finer frequency resolution...
        let joined = resolution.max(0) as usize;
        for k in 0..joined {
            if let Some(fold) = fold.as_deref_mut() {
                haar(fold, 1 << k);
            }
            fill = join_bits(fill);
        }
        blocks >>= joined;
        // ...or divides them for a finer time resolution.
        let mut divided = 0;
        while divided < -resolution && n / blocks % 2 == 0 {
            if let Some(fold) = fold.as_deref_mut() {
                haar(fold, blocks);
            }
            fill |= fill << blocks;
            blocks *= 2;
            divided += 1;
        }
        let strides = blocks << joined;
        let mut space = [0f32; WIDEST];
        if let (Some(fold), true) = (fold.as_deref_mut(), blocks > 1) {
            deinterleave(fold, strides, long, &mut space);
        }

        let block = Block {
            blocks,
            lm,
            resolution,
        };
        let mut mask = self.part(x, bits, block, fold.as_deref(), fill, gain);

        if blocks > 1 {
            interleave(x, strides, long, &mut space);
        }
        for _ in 0..divided {
            blocks /= 2;
            mask |= mask >> blocks;
            haar(x, blocks);
        }
        for k in 0..joined {
            mask = part_bits(mask);
            haar(x, 1 << k);
        }
        blocks <<= joined;
        if let Some(out) = out {
            scale(x, (n as f32).sqrt(), out);
        }
        (mask & ((1 << blocks) - 1)) as u8
    }

    /// A vector of time blocks one after the other, in halves if it has more bits
    /// than one codebook can take.
    fn part(
        &mut self,
        x: &mut [f32],
        mut bits: i32,
        block: Block,
        fold: Option<&[f32]>,
        mut fill: u32,
        gain: f32,
    ) -> u32 {
        let n = x.len();
        let costs = pulses::costs(n);
        let most = i32::from(costs[costs.len() - 1]);
        if block.lm < 0 || n <= 2 || bits <= most + 11 {
            return self.leaf(x, bits, block.blocks, costs, fold, fill, gain);
        }
        let n = n / 2;
        let lm = block.lm - 1;
        if block.blocks == 1 {
            fill = (fill & 1) | fill << 1;
        }
        let blocks = block.blocks.div_ceil(2);
        let before = self.range.used_eighths();
        let steps = angle_steps(n, bits, false);
        let angle = match steps {
            1 => 0,
            _ if block.blocks > 1 => self.range.uniform(steps + 1),
            _ => read_triangular(self.range, steps),
        };
        let mut split = Split::new(n, (angle * 16384 / steps) as i32);
        let cost = self.range.used_eighths() - before;
        bits -= cost;
        self.left -= cost;
        fill &= split.fill(blocks);
        if block.blocks > 1 && split.angle & 0x3FFF != 0 {
            // For sound that is masked by what comes before or after it.
            split.delta = if split.angle > 8192 {
                split.delta - (split.delta >> (4 - lm))
            } else {
                (split.delta + ((n as i32 * BIT) >> (5 - lm))).min(0)
            };
        }

        let (a, b) = x.split_at_mut(n);
        let (fold_a, fold_b) = match fold {
            Some(fold) => (Some(&fold[..n]), Some(&fold[n..])),
            None => (None, None),
        };
        let inner = Block {
            blocks,
            lm,
            ..block
        };
        let (gain_a, gain_b) = (gain * split.first, gain * split.second);
        let shift = block.blocks / 2;
        let (bits_a, bits_b) = split.share(bits);
        let before = self.left;
        if bits_a >= bits_b {
            let mask = self.part(a, bits_a, inner, fold_a, fill, gain_a);
            let bits_b = bits_b + split.unused(bits_a - (before - self.left), 0);
            mask | self.part(b, bits_b, inner, fold_b, fill >> blocks, gain_b) << shift
        } else {
            let mask = self.part(b, bits_b, inner, fold_b, fill >> blocks, gain_b) << shift;
            let bits_a = bits_a + split.unused(bits_b - (before - self.left), 16384);
            mask | self.part(a, bits_a, inner, fold_a, fill, gain_a)
        }
    }

    /// A vector of one codebook, or without pulses.
    #[allow(clippy::too_many_arguments)]
    fn leaf(
        &mut self,
        x: &mut [f32],
        bits: i32,
        blocks: usize,
        costs: &[i16],
        fold: Option<&[f32]>,
        fill: u32,
        gain: f32,
    ) -> u32 {
        let mut choice = pulses::nearest(costs, bits);
        while choice > 0 && i32::from(costs[choice]) > self.left {
            choice -= 1;
        }
        self.left -= i32::from(costs[choice]);
        if choice > 0 {
            let count = pulses::pulses(choice);
            let mut vector = [0i32; WIDEST];
            let vector = &mut vector[..x.len()];
            let energy = pulses::read(self.range, vector, count);
            let gain = gain / (energy as f32).sqrt();
            for (x, &value) in x.iter_mut().zip(&*vector) {
                *x = gain * value as f32;
            }
            rotate_back(x, blocks, count, self.spread);
            if blocks == 1 {
                return 1;
            }
            let parts = vector.chunks_exact(x.len() / blocks).enumerate();
            return parts.fold(0, |mask, (block, part)| {
                mask | (part.iter().any(|&value| value != 0) as u32) << block
            });
        }
        let all = (1u32 << blocks) - 1;
        let fill = fill & all;
        if fill == 0 {
            x.fill(0.0);
            return 0;
        }
        match fold {
            Some(fold) => {
                for (x, &fold) in x.iter_mut().zip(fold) {
                    self.seed = next_random(self.seed);
                    let sign = if self.seed & 0x8000 != 0 { 1.0 } else { -1.0 };
                    *x = fold + sign / 256.0;
                }
            }
            None => {
                for x in x.iter_mut() {
                    self.seed = next_random(self.seed);
                    *x = (self.seed as i32 >> 20) as f32;
                }
            }
        }
        normalize(x, gain);
        if fold.is_some() {
            fill
        } else {
            all
        }
    }

    /// The band of two channels that are coded as mid and side.
    #[allow(clippy::too_many_arguments)]
    fn pair(
        &mut self,
        x: &mut [f32],
        y: &mut [f32],
        mut bits: i32,
        block: Block,
        fold: Option<&mut [f32]>,
        fill: u32,
        joint: bool,
        out: &mut [f32],
    ) -> u8 {
        let n = x.len();
        if n == 1 {
            x[0] = self.sign(&mut bits);
            y[0] = self.sign(&mut bits);
            out[0] = x[0];
            return 1;
        }
        let before = self.range.used_eighths();
        let steps = if joint { angle_steps(n, bits, true) } else { 1 };
        let mut inverted = false;
        let angle = match steps {
            1 => {
                if bits > 2 * BIT && self.left > 2 * BIT {
                    inverted = self.range.bit(2) && self.inversion;
                }
                0
            }
            _ if n > 2 => read_stepped(self.range, steps),
            _ => self.range.uniform(steps + 1),
        };
        let split = Split::new(n, (angle * 16384 / steps) as i32);
        let cost = self.range.used_eighths() - before;
        bits -= cost;
        self.left -= cost;

        let mask;
        if n == 2 {
            // The side is at a right angle to the mid, which leaves its sign.
            let has_side = split.angle != 0 && split.angle != 16384;
            let side_bits = if has_side { BIT } else { 0 };
            self.left -= side_bits;
            let (long, short) = if split.angle > 8192 { (y, x) } else { (x, y) };
            let sign = match has_side {
                true => 1.0 - 2.0 * self.range.raw(1) as f32,
                false => 1.0,
            };
            mask = self.single(long, bits - side_bits, block, fold, fill, 1.0, Some(out));
            (short[0], short[1]) = (-sign * long[1], sign * long[0]);
            let (x, y) = if split.angle > 8192 {
                (short, long)
            } else {
                (long, short)
            };
            for (x, y) in x.iter_mut().zip(y) {
                let (mid, side) = (split.first * *x, split.second * *y);
                (*x, *y) = (mid - side, mid + side);
                if inverted {
                    *y = -*y;
                }
            }
            return mask;
        }
        let low = fill & split.fill(block.blocks);
        let high = low >> block.blocks;
        let (bits_x, bits_y) = split.share(bits);
        let before = self.left;
        // The mid keeps its size of 1, for other bands.
        if bits_x >= bits_y {
            let first = self.single(x, bits_x, block, fold, low, 1.0, Some(out));
            let bits_y = bits_y + split.unused(bits_x - (before - self.left), 0);
            mask = first | self.single(y, bits_y, block, None, high, split.second, None);
        } else {
            let second = self.single(y, bits_y, block, None, high, split.second, None);
            let bits_x = bits_x + split.unused(bits_y - (before - self.left), 16384);
            mask = second | self.single(x, bits_x, block, fold, low, 1.0, Some(out));
        }
        super::vector::unmix(x, y, split.first);
        if inverted {
            for y in y {
                *y = -*y;
            }
        }
        mask
    }
}

impl Split {
    fn new(n: usize, angle: i32) -> Split {
        let (first, second, delta) = match angle {
            0 => (32767, 0, -16384),
            16384 => (0, 32767, 16384),
            _ => {
                let (first, second) = (cosine(angle), cosine(16384 - angle));
                let log = log2_tangent(second, first);
                (first, second, multiply((n as i32 - 1) << 7, log))
            }
        };
        Split {
            angle,
            first: first as f32 / 32768.0,
            second: second as f32 / 32768.0,
            delta,
        }
    }

    /// Which blocks of the halves can still take sound from elsewhere.
    fn fill(&self, blocks: usize) -> u32 {
        let half = (1 << blocks) - 1;
        match self.angle {
            0 => half,
            16384 => half << blocks,
            _ => u32::MAX,
        }
    }

    fn share(&self, bits: i32) -> (i32, i32) {
        let first = ((bits - self.delta) / 2).min(bits).max(0);
        (first, bits - first)
    }

    /// What the half that comes second gets of what the other one did not use,
    /// unless it is silent, with the other one at `alone`.
    fn unused(&self, bits: i32, alone: i32) -> i32 {
        if bits > 3 * BIT && self.angle != alone {
            bits - 3 * BIT
        } else {
            0
        }
    }
}

/// `a * b / 32768` of 16 bits, rounded.
fn multiply(a: i32, b: i32) -> i32 {
    (16384 + i32::from(a as i16) * i32::from(b as i16)) >> 15
}

/// An approximation of the cosine of an angle in Q14 of a right angle, in Q15.
fn cosine(angle: i32) -> i32 {
    let square = (4096 + angle * angle) >> 13;
    let inner = multiply(square, 8277 + multiply(-626, square));
    1 + 32767 - square + multiply(square, -7651 + inner)
}

/// An approximation of `log2(sine / cosine)` in Q11.
fn log2_tangent(sine: i32, cosine: i32) -> i32 {
    let length = |value: i32| 32 - value.leading_zeros() as i32;
    let part = |value: i32| {
        let normal = value << (15 - length(value));
        multiply(normal, 7932 + multiply(normal, -2597))
    };
    (length(sine) - length(cosine)) * (1 << 11) + part(sine) - part(cosine)
}

/// How many steps the angle of a split of `n` bins has, or 1 if it is not coded.
fn angle_steps(n: usize, bits: i32, stereo: bool) -> u32 {
    // 2^(14 + k / 8)
    const POWERS: [u32; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];
    let log = i32::from(log2_eighths(n as u32));
    let two = stereo && n == 2;
    let offset = (log >> 1) - if two { 16 } else { 4 };
    let freedom = 2 * n as i32 - 1 - two as i32;
    let share = (bits + freedom * offset) / freedom;
    // Enough has to be left for a pulse in the other half.
    let eighths = share.min(bits - log - 4 * BIT).min(8 * BIT);
    if eighths < BIT / 2 {
        return 1;
    }
    let steps = POWERS[(eighths & 7) as usize] >> (14 - (eighths >> 3));
    (steps + 1) >> 1 << 1
}

/// Steps up to a half have three times the chance of the others.
fn read_stepped(range: &mut RangeDecoder, steps: u32) -> u32 {
    let half = steps / 2;
    let likely = 3 * (half + 1);
    let total = likely + half;
    let number = range.peek(total);
    if number < likely {
        let step = number / 3;
        range.take(3 * step, 3 * step + 3, total);
        step
    } else {
        range.take(number, number + 1, total);
        half + 1 + number - likely
    }
}

/// The chance goes up to the middle and down again.
fn read_triangular(range: &mut RangeDecoder, steps: u32) -> u32 {
    let half = steps / 2;
    let total = (half + 1) * (half + 1);
    let number = range.peek(total);
    let below = |step: u32| step * (step + 1) / 2;
    if number < below(half) {
        let step = (square_root(8 * number + 1) - 1) / 2;
        range.take(below(step), below(step + 1), total);
        step
    } else {
        let rest = square_root(8 * (total - number - 1) + 1).div_ceil(2);
        // `rest` more steps are at least as far from the middle.
        range.take(total - below(rest), total - below(rest - 1), total);
        steps + 1 - rest
    }
}

fn square_root(value: u32) -> u32 {
    let mut root = (value as f32).sqrt() as u32;
    while root * root > value {
        root -= 1;
    }
    while (root + 1) * (root + 1) <= value {
        root += 1;
    }
    root
}

/// A bit for every two that is set if one of them is.
fn join_bits(mask: u32) -> u32 {
    (0..8).fold(0, |joined, bit| {
        joined | ((mask >> (2 * bit) & 3 != 0) as u32) << bit
    })
}

/// Two bits for every one.
fn part_bits(mask: u32) -> u32 {
    (0..8).fold(0, |parted, bit| {
        parted | ((mask >> bit & 1) * 3) << (2 * bit)
    })
}
