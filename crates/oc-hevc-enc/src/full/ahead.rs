//! A look at pictures before they are coded, in half the size: how hard they are
//! to predict, from themselves and from each other, and what that means for the
//! quantiser of each part.

use super::kernels::{sad, satd};
use super::motion::Mv;
use crate::kernels::{with_avx2, Pixel};
use crate::video::Plane;

/// Side of the blocks in the small picture; twice that in the picture itself.
const N: usize = 8;

/// What is known of a picture by itself.
pub struct Look<T> {
    /// Luma in half the size.
    half: Plane<T>,
    /// Blocks of 16x16 in a row, and rows of them.
    pub across: usize,
    pub down: usize,
    /// What each costs to predict from what is around it.
    pub intra: Vec<u32>,
    /// Logarithm of the variance of each.
    pub energy: Vec<f32>,
    /// Of each component: the mean, and the mean distance from it.
    pub mean: [f64; 3],
    pub spread: [f64; 3],
}

/// Where the blocks of a picture come from in another one.
pub struct Moves {
    /// In quarters of a sample of the full size.
    pub mv: Vec<Mv>,
    pub cost: Vec<u32>,
}

impl Moves {
    pub fn total(&self) -> u64 {
        self.cost.iter().map(|&c| c as u64).sum()
    }
}

with_avx2! {
    /// Halves two rows of samples into one.
    fn shrink / shrink_body / shrink_avx2 <T: Pixel>(above: &[T], below: &[T], to: &mut [T])
}

#[inline(always)]
fn shrink_body<T: Pixel>(above: &[T], below: &[T], to: &mut [T]) {
    for ((a, b), to) in above.chunks_exact(2).zip(below.chunks_exact(2)).zip(to) {
        *to = T::narrow((a[0].wide() + a[1].wide() + b[0].wide() + b[1].wide() + 2) >> 2);
    }
}

with_avx2! {
    /// The rounded mean of two blocks of 8x8.
    fn mean / mean_body / mean_avx2 <T: Pixel>(a: &[T], b: &[T], stride: usize, to: &mut [T; 64])
}

#[inline(always)]
fn mean_body<T: Pixel>(a: &[T], b: &[T], stride: usize, to: &mut [T; 64]) {
    for (y, to) in to.chunks_exact_mut(8).enumerate() {
        let (a, b) = (&a[y * stride..][..8], &b[y * stride..][..8]);
        for x in 0..8 {
            to[x] = T::narrow((a[x].wide() + b[x].wide() + 1) >> 1);
        }
    }
}

with_avx2! {
    /// Sum and sum of squares of 16x16 samples.
    fn moments / moments_body / moments_avx2 <T: Pixel>(from: &[T], stride: usize) -> (u32, u64)
}

#[inline(always)]
fn moments_body<T: Pixel>(from: &[T], stride: usize) -> (u32, u64) {
    let (mut sum, mut squares) = (0u32, 0u64);
    for y in 0..16 {
        let row: &[T; 16] = from[y * stride..][..16].try_into().unwrap();
        let mut more = 0u32;
        for v in row {
            sum += v.wide() as u32;
            more += v.wide() as u32 * v.wide() as u32;
        }
        squares += more as u64;
    }
    (sum, squares)
}

impl<T: Pixel> Look<T> {
    pub fn new(source: &[Plane<T>; 3], depth: u32) -> Look<T> {
        let luma = &source[0];
        let (across, down) = (luma.width.div_ceil(16), luma.height.div_ceil(16));
        let mut half = Plane::new(across * N, down * N);
        for y in 0..half.height {
            let row = |y: usize| &luma.data[luma.at(0, y.min(luma.height - 1) as isize)..][..luma.width];
            let at = half.at(0, y as isize);
            let to = &mut half.data[at..at + across * N];
            shrink(row(2 * y), row(2 * y + 1), &mut to[..luma.width / 2]);
            let last = to[luma.width / 2 - 1];
            to[luma.width / 2..].fill(last);
        }
        half.extend();
        let mut look = Look { half, across, down, intra: Vec::new(), energy: Vec::new(), mean: [0.0; 3], spread: [0.0; 3] };
        let scale = 1.0 / (1 << (2 * (depth - 8))) as f64;
        for y in 0..down {
            for x in 0..across {
                look.intra.push(look.intra_cost(x * N, y * N));
                // The last blocks go on into what is around the picture.
                let (sum, squares) = if 16 * (x + 1) <= luma.width && 16 * (y + 1) <= luma.height {
                    moments(&luma.data[luma.at(16 * x as isize, 16 * y as isize)..], luma.stride)
                } else {
                    let half = &look.half;
                    let (mut sum, mut squares) = (0, 0);
                    for v in (0..N).flat_map(|j| &half.data[half.at((x * N) as isize, (y * N + j) as isize)..][..N]) {
                        sum += 4 * v.wide() as u32;
                        squares += 4 * v.wide() as u64 * v.wide() as u64;
                    }
                    (sum, squares)
                };
                let variance = (squares as f64 - sum as f64 * sum as f64 / 256.0) * scale;
                look.energy.push((variance.max(1.0) as f32).log2());
            }
        }
        for (c, plane) in source.iter().enumerate() {
            let rows = || (0..plane.height).map(|y| &plane.data[plane.at(0, y as isize)..][..plane.width]);
            let count = (plane.width * plane.height) as f64;
            let sum: u64 = rows().map(|row| row.iter().map(|v| v.wide() as u32).sum::<u32>() as u64).sum();
            let mean = sum as f64 / count;
            let near = mean.round() as u16;
            let off: u64 = rows().map(|row| row.iter().map(|v| v.wide().abs_diff(near) as u32).sum::<u32>() as u64).sum();
            (look.mean[c], look.spread[c]) = (mean, off as f64 / count);
        }
        look
    }

    /// The least of some simple predictions.
    fn intra_cost(&self, x: usize, y: usize) -> u32 {
        let half = &self.half;
        let from = half.at(x as isize, y as isize);
        let (data, stride) = (&half.data, half.stride);
        // What is around the picture repeats its edge, which is too good to be
        // true for the first blocks; they take the samples of the other side.
        let above: [u16; N + 1] = std::array::from_fn(|i| if y > 0 { data[from - stride + i.min(N - 1)] } else { data[from + (i.min(N - 1))] }.wide());
        let left: [u16; N + 1] = std::array::from_fn(|i| if x > 0 { data[from - 1 + i.min(N - 1) * stride] } else { data[from + i.min(N - 1) * stride] }.wide());
        let mut best = u32::MAX;
        let mut block = [T::default(); N * N];
        let dc = (above[..N].iter().chain(&left[..N]).sum::<u16>() + N as u16) >> 4;
        for kind in 0..4 {
            for (j, row) in block.chunks_exact_mut(N).enumerate() {
                for (i, to) in row.iter_mut().enumerate() {
                    *to = T::narrow(match kind {
                        0 => dc,
                        1 => above[i],
                        2 => left[j],
                        _ => {
                            let (i, j) = (i as u16, j as u16);
                            let across = (7 - i) * left[j as usize] + (i + 1) * above[N];
                            let down = (7 - j) * above[i as usize] + (j + 1) * left[N];
                            (across + down + 8) >> 4
                        }
                    });
                }
            }
            best = best.min(satd(&data[from..], stride, &block, N, N, N));
        }
        best + 4
    }

    /// Looks for the blocks of this picture in `other`. `start` are vectors to
    /// another picture, and how many times as far this one is away.
    pub fn moves(&self, other: &Look<T>, start: Option<(&Moves, f32)>) -> Moves {
        let (half, other) = (&self.half, &other.half);
        let mut moves = Moves { mv: vec![[0; 2]; self.intra.len()], cost: vec![0; self.intra.len()] };
        let mut small = vec![[0i32; 2]; self.intra.len()];
        let mut block = [T::default(); N * N];
        for y in 0..self.down {
            for x in 0..self.across {
                let at = y * self.across + x;
                let (px, py) = ((x * N) as isize, (y * N) as isize);
                let source = &half.data[half.at(px, py)..];
                let inside = |mv: [i32; 2]| {
                    [
                        mv[0].clamp(-(px as i32) - 64, half.width as i32 - px as i32 + 56),
                        mv[1].clamp(-(py as i32) - 64, half.height as i32 - py as i32 + 56),
                    ]
                };
                let place = |mv: [i32; 2]| other.at(px + mv[0] as isize, py + mv[1] as isize);
                let cost = |mv: [i32; 2], limit: u32| sad(source, half.stride, &other.data[place(mv)..], other.stride, N, N, limit);
                let mut best = ([0; 2], cost([0; 2], u32::MAX));
                let mut try_one = |mv: [i32; 2], best: &mut ([i32; 2], u32)| {
                    let mv = inside(mv);
                    if mv != best.0 {
                        // A little against vectors that only follow noise.
                        let cost = cost(mv, best.1).saturating_add(4);
                        if cost < best.1 {
                            *best = (mv, cost);
                        }
                    }
                };
                if x > 0 {
                    try_one(small[at - 1], &mut best);
                }
                if y > 0 {
                    try_one(small[at - self.across], &mut best);
                    if x + 1 < self.across {
                        try_one(small[at - self.across + 1], &mut best);
                    }
                }
                if let Some((start, times)) = start {
                    try_one(start.mv[at].map(|v| (v as f32 * times / 8.0).round() as i32), &mut best);
                }
                let mut step = if best.1 > 6 * (N * N) as u32 { 8 } else if best.1 > 64 { 2 } else { 0 };
                while step > 0 {
                    for _ in 0..8 {
                        let center = best.0;
                        for [dx, dy] in [[step, 0], [-step, 0], [0, step], [0, -step]] {
                            try_one([center[0] + dx, center[1] + dy], &mut best);
                        }
                        if best.0 == center {
                            break;
                        }
                    }
                    step /= 2;
                }
                small[at] = best.0;
                // Halfway to the next sample, with the cost that counts.
                let here = place(best.0);
                let (mut offset, mut least) = ([0; 2], satd(source, half.stride, &other.data[here..], other.stride, N, N));
                if least > 32 {
                    for [dx, dy] in [[1, 0], [-1, 0], [0, 1], [0, -1]] {
                        let to = (here as isize + dx as isize + dy as isize * other.stride as isize) as usize;
                        mean(&other.data[here..], &other.data[to..], other.stride, &mut block);
                        let cost = satd(source, half.stride, &block, N, N, N);
                        if cost < least {
                            (offset, least) = ([dx, dy], cost);
                        }
                    }
                }
                moves.mv[at] = [0, 1].map(|i| (best.0[i] * 8 + offset[i] * 4).clamp(-32768, 32764) as i16);
                moves.cost[at] = least;
            }
        }
        moves
    }

    /// What blocks cost to predict from `other` with the vectors of `moves`, when
    /// its samples are changed by a weight and an offset.
    pub fn weighted(&self, other: &Look<T>, moves: &Moves, weight: f64, offset: f64, depth: u32) -> u64 {
        let (half, other) = (&self.half, &other.half);
        let most = ((1u32 << depth) - 1) as f64;
        let table: Vec<T> = (0..1usize << depth).map(|v| T::narrow((v as f64 * weight + offset).round().clamp(0.0, most) as u16)).collect();
        let mut block = [T::default(); N * N];
        let mut sum = 0;
        for y in 0..self.down {
            for x in 0..self.across {
                let (px, py) = ((x * N) as isize, (y * N) as isize);
                let mv = moves.mv[y * self.across + x].map(|v| (v as isize + 4).div_euclid(8));
                // Vectors that were found without the weight may be wrong.
                let tries = if mv == [0; 2] { 1 } else { 2 };
                let costs = [mv, [0; 2]].into_iter().take(tries).map(|mv| {
                    let from = other.at(px + mv[0], py + mv[1]);
                    for (j, row) in block.chunks_exact_mut(N).enumerate() {
                        for (to, v) in row.iter_mut().zip(&other.data[from + j * other.stride..]) {
                            *to = table[v.wide() as usize & (table.len() - 1)];
                        }
                    }
                    satd(&half.data[half.at(px, py)..], half.stride, &block, N, N, N)
                });
                sum += costs.min().unwrap_or(0) as u64;
            }
        }
        sum
    }
}

/// Passes on how much a picture is used to those that it is predicted from
/// (J. Garrett-Glaser, "A novel macroblock-tree algorithm for high-performance
/// optimization of dependent video coding in H.264/AVC"). `used` and `out` are in
/// the units of the costs; a block gives on the part that prediction saves of what
/// it costs by itself and what it is used for.
pub fn pass_on((across, down): (usize, usize), intra: &[u32], used: &[f32], from: &[&Moves], out: &mut [Vec<f32>]) {
    for y in 0..down {
        for x in 0..across {
            let at = y * across + x;
            let cost = from.iter().map(|moves| moves.cost[at]).min().unwrap_or(u32::MAX) as f32;
            let own = intra[at] as f32;
            if cost >= own {
                continue;
            }
            let amount = (own + used[at]) * (1.0 - cost / own);
            // To all pictures that are about as good.
            let good = |moves: &Moves| moves.cost[at] as f32 <= cost * 1.25 + 16.0;
            let count = from.iter().filter(|moves| good(moves)).count().max(1);
            for (moves, out) in from.iter().zip(out.iter_mut()).filter(|(moves, _)| good(moves)) {
                let share = amount / count as f32;
                // A block has 64 quarters of a sample to each side.
                let mv = moves.mv[at];
                let (fx, fy) = (x as i32 * 64 + mv[0] as i32, y as i32 * 64 + mv[1] as i32);
                let (bx, by) = (fx.div_euclid(64), fy.div_euclid(64));
                let (px, py) = (fx.rem_euclid(64) as f32 / 64.0, fy.rem_euclid(64) as f32 / 64.0);
                let parts = [(0, 0, (1.0 - px) * (1.0 - py)), (1, 0, px * (1.0 - py)), (0, 1, (1.0 - px) * py), (1, 1, px * py)];
                for (dx, dy, part) in parts {
                    let (tx, ty) = (bx + dx, by + dy);
                    if part > 0.0 && tx >= 0 && ty >= 0 && (tx as usize) < across && (ty as usize) < down {
                        out[ty as usize * across + tx as usize] += share * part;
                    }
                }
            }
        }
    }
}
