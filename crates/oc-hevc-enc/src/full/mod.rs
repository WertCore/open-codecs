//! The encoder with all tools: blocks of every size and division, transforms of
//! every size, pictures that refer to several others before and after them, and
//! control of the rate. It looks for the best way to code each block by what its
//! bits and its errors count; [`crate::VideoEncoder`] is for speed above all.

mod ahead;
mod block;
mod encoder;
mod filter;
mod headers;
mod kernels;
mod motion;
mod picture;
mod quant;
mod rate;
mod search;
mod syntax;
#[cfg(test)]
mod tests;

pub use encoder::{Encoder, EncoderConfig, Packet, Preset, RateControl};
pub use rate::{Buffer, Statistic};

use ahead::Moves;
use block::Worth;
use motion::{Lists, Mv, Stored, Temporal, MAX_REFS};
use syntax::Rules;

use crate::kernels::Pixel;
use crate::video::{chroma_qp, Plane};

/// A finished picture that others can refer to.
pub struct Reference<T> {
    pub(crate) planes: [Plane<T>; 3],
    poc: i32,
    /// For blocks of 16x16.
    motion: Vec<Stored>,
}

/// Explicit weights of a slice (7.4.7.3): a factor and an offset for each list,
/// picture and component.
#[derive(Clone, Copy, Debug)]
pub struct Weights {
    /// Logarithms of the denominators for luma and chroma.
    denominator: [u32; 2],
    /// With offsets in the depth of the samples.
    values: [[[(i32, i32); 3]; MAX_REFS]; 2],
}

impl Weights {
    /// What changes nothing.
    #[allow(non_snake_case)]
    fn NEUTRAL(denominator: u32) -> (i32, i32) {
        (1 << denominator, 0)
    }

    fn of(&self, list: usize, index: usize, c: usize) -> (i32, i32) {
        self.values[list][index][c]
    }
}

impl Default for Weights {
    fn default() -> Self {
        Weights { denominator: [0; 2], values: [[[(1, 0); 3]; MAX_REFS]; 2] }
    }
}

/// How much is tried out.
#[derive(Clone, Debug)]
struct Tools {
    /// Pictures of each list.
    refs: usize,
    /// Two prediction blocks, and of unequal size.
    halves: bool,
    asymmetric: bool,
    /// Four luma blocks with a mode each.
    quarters: bool,
    /// Divide transform blocks further.
    split_intra: bool,
    split_inter: bool,
    /// How many candidates for merging are tried in full.
    merge_tries: usize,
    /// How many modes of blocks of 4, 8, 16, 32 and 64 are tried in full.
    intra_tries: [usize; 5],
    /// Rank all directions, and try other modes for chroma than that of luma.
    all_modes: bool,
    chroma_modes: bool,
    /// Intra prediction in pictures that refer to others.
    intra_between: bool,
    /// Both lists at once, and how often to look around then.
    both: bool,
    both_rounds: usize,
    /// How far to look in whole samples, and how thoroughly between them.
    reach: i32,
    fine: usize,
    /// Decide on the division by rough costs only, and take a block whose
    /// difference is below this part (of 256) of the worth of a bit for each sample
    /// as it is.
    quick: bool,
    /// Otherwise, how many sizes above and below those of such a decision are
    /// tried, if not all.
    guided: Option<[u8; 2]>,
    still: u64,
    /// Divide blocks of 16x16 only from this multiple of `still` on.
    small: u64,
    /// How many candidates for merging are looked at.
    merges: usize,
    /// Look at the quarters of samples around the estimated place.
    around: bool,
    /// Choose levels by what they cost.
    optimise: bool,
    /// Stop where a block is skipped: before other motion, or before dividing it.
    early_skip: bool,
    stop_at_skip: bool,
}

/// All that the blocks of a picture have in common.
pub struct Frame<'a, T> {
    rules: Rules,
    tools: &'a Tools,
    /// Of whole coding blocks.
    width: usize,
    height: usize,
    depth: u32,
    strong: bool,
    /// Logarithm of the size of the areas for parallel merging.
    parallel: u32,
    lists: Lists,
    temporal: Temporal,
    source: &'a [Plane<T>; 3],
    references: [Vec<&'a Reference<T>>; 2],
    /// Luma of the same with its weight, to look for blocks in.
    searched: [Vec<&'a Plane<T>>; 2],
    collocated: Option<&'a Reference<T>>,
    /// Vectors that the look ahead found, for blocks of 16x16.
    moves: [Vec<Option<&'a Moves>>; 2],
    weights: Option<Weights>,
    /// What blocks of 16x16 cost by themselves in the look ahead.
    intra_costs: &'a [u32],
    /// Of the slice, and for blocks of 16x16.
    qp: i32,
    qps: &'a [i8],
    qp_deltas: bool,
    /// Logarithm of the size of blocks that can have their own.
    qp_block: u8,
    chroma_offsets: [i32; 2],
    worth: &'a [Worth; 52],
    /// Leave out all residuals.
    starved: bool,
    /// Take any choice instead of the best.
    stress: bool,
    seed: u32,
}

impl<'a, T: Pixel> Frame<'a, T> {
    /// The source from a sample on, and how far its rows are apart.
    #[inline(always)]
    fn source_at(&self, c: usize, x: usize, y: usize) -> (&'a [T], usize) {
        let plane = &self.source[c];
        (&plane.data[plane.at(x as isize, y as isize)..], plane.stride)
    }

    fn worth_of(&self, qp: i32) -> Worth {
        self.worth[qp.clamp(0, 51) as usize]
    }

    fn worth_at(&self, x: usize, y: usize, size: usize) -> Worth {
        if !self.qp_deltas {
            return self.worth_of(self.qp);
        }
        let across = self.width.div_ceil(16);
        let (mut sum, mut count) = (0, 0);
        for y in (y / 16)..(y + size).min(self.height).div_ceil(16) {
            for x in (x / 16)..(x + size).min(self.width).div_ceil(16) {
                sum += self.qps[y * across + x] as i32;
                count += 1;
            }
        }
        self.worth_of((2 * sum + count).div_euclid(2 * count))
    }

    /// A vector that was found before for the samples around a place.
    fn hint(&self, list: usize, index: usize, x: usize, y: usize) -> Mv {
        self.moves[list][index].map_or([0; 2], |moves| moves.mv[y / 16 * self.width.div_ceil(16) + x / 16])
    }
}

/// What bits are worth for each quantiser, as `factor` times the usual.
fn worths(depth: u32, chroma: [i32; 2], factor: f64) -> [Worth; 52] {
    std::array::from_fn(|qp| {
        let qp = qp as i32;
        let more = 6 * (depth as i32 - 8);
        let bit = factor * 2f64.powf((qp - 12) as f64 / 3.0) * 4f64.powi(depth as i32 - 8);
        let chroma = chroma.map(|offset| chroma_qp((qp + offset).clamp(-more, 57)));
        let weight = chroma.map(|c| (256.0 * 2f64.powf((qp - c) as f64 / 3.0)).round() as u64);
        Worth {
            qp,
            scaled: [qp + more, chroma[0] + more, chroma[1] + more],
            bit: bit as f32,
            squares: (bit * 256.0).round().max(1.0) as u64,
            differences: (bit.sqrt() * 256.0).round().max(1.0) as u64,
            weight: [256, weight[0], weight[1]],
        }
    })
}

/// Numbers that look random and are always the same.
pub struct Random(pub u32);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        ((self.0 as u64 * n as u64) >> 32) as usize
    }
}
