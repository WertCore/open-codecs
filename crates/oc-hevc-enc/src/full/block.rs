//! How a coding tree block is coded: all ways that the settings allow are tried,
//! and the one with the lowest sum of error and worth of its bits is taken.

use oc_hevc::contexts::*;
use oc_hevc::mc::Scratch;
use oc_hevc::transform::Kind;

use super::kernels::{copy, satd, sine_transform, sse, subtract};
use super::motion::*;
use super::quant::{self, Block};
use super::search::predict;
use super::syntax::*;
use super::{Frame, Random};
use crate::kernels::{transform, Pixel};
use crate::video::{predict_intra, smooth, uses_smooth};

/// From row to row of the samples of the current coding tree block, which have
/// those left of and above it around them.
pub const AROUND: usize = 144;
/// From row to row of blocks that are tried out.
pub const ROW: usize = 64;

#[inline(always)]
fn place(x: usize, y: usize) -> usize {
    (y + 1) * AROUND + 8 + x
}

/// The index of 4x4 samples in the order of the quadtree.
#[inline(always)]
pub fn z(x: usize, y: usize) -> usize {
    const SPREAD: [u8; 16] = [0, 1, 4, 5, 16, 17, 20, 21, 64, 65, 68, 69, 80, 81, 84, 85];
    SPREAD[(x / 4) & 15] as usize | (SPREAD[(y / 4) & 15] as usize) << 1
}

/// What is known of 4x4 samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cell {
    pub motion: Motion,
    pub flags: u8,
    /// The mode of intra prediction.
    pub mode: u8,
    /// How deep in the quadtree.
    pub depth: u8,
    pub qp: i8,
}

/// Decoded before what comes now, and in the same slice.
pub const CODED: u8 = 1;
pub const INTRA: u8 = 2;
pub const SKIPPED: u8 = 4;
/// Luma has coefficients.
pub const LEVELS: u8 = 8;
pub const LOSSLESS: u8 = 16;

impl Cell {
    pub fn pack(&self) -> [u64; 2] {
        let m = &self.motion;
        let [a, b] = m.mv.map(|mv| mv[0] as u16 as u64 | (mv[1] as u16 as u64) << 16);
        let bytes = [m.refs[0] as u8, m.refs[1] as u8, self.flags, self.mode, self.depth, self.qp as u8, 0, 0];
        [a | b << 32, u64::from_le_bytes(bytes)]
    }

    pub fn unpack([mv, rest]: [u64; 2]) -> Cell {
        let part = |i: u32| (mv >> (16 * i)) as u16 as i16;
        let b = rest.to_le_bytes();
        Cell {
            motion: Motion { mv: [[part(0), part(1)], [part(2), part(3)]], refs: [b[0] as i8, b[1] as i8] },
            flags: b[2],
            mode: b[3],
            depth: b[4],
            qp: b[5] as i8,
        }
    }
}

const ACROSS: usize = 36;

/// The cells of the current coding tree block and those around it.
pub struct Near<'a> {
    cells: [Cell; ACROSS * 18],
    /// Place of the coding tree block in the picture, and its size.
    pub x: usize,
    pub y: usize,
    pub size: usize,
    /// Motion of another picture, in blocks of 16x16, and how many in a row.
    pub stored: Option<(&'a [Stored], usize)>,
}

impl<'a> Near<'a> {
    pub fn new(size: usize) -> Near<'a> {
        Near { cells: [Cell::default(); ACROSS * 18], x: 0, y: 0, size, stored: None }
    }

    /// The cell at samples relative to the coding tree block, from -1 on.
    #[inline(always)]
    pub fn cell(&self, x: isize, y: isize) -> &Cell {
        &self.cells[(y.div_euclid(4) + 1) as usize * ACROSS + (x.div_euclid(4) + 1) as usize]
    }

    #[inline(always)]
    pub fn cell_mut(&mut self, x: isize, y: isize) -> &mut Cell {
        &mut self.cells[(y.div_euclid(4) + 1) as usize * ACROSS + (x.div_euclid(4) + 1) as usize]
    }

    pub fn fill(&mut self, x: usize, y: usize, w: usize, h: usize, cell: Cell) {
        for cy in y / 4..(y + h) / 4 {
            self.cells[(cy + 1) * ACROSS + x / 4 + 1..][..w / 4].fill(cell);
        }
    }

    /// Goes on to the next coding tree block of the row.
    pub fn advance(&mut self) {
        let last = self.size / 4;
        for y in 0..=last {
            self.cells[y * ACROSS] = self.cells[y * ACROSS + last];
            self.cells[y * ACROSS + 1..][..ACROSS - 1].fill(Cell::default());
        }
    }

    pub fn restart(&mut self) {
        self.cells.fill(Cell::default());
    }
}

impl Around for Near<'_> {
    #[inline]
    fn motion(&self, x: i32, y: i32) -> Option<Motion> {
        let (x, y) = (x as isize - self.x as isize, y as isize - self.y as isize);
        if x < -4 || y < -4 || x >= 128 || y >= self.size as isize {
            return None;
        }
        let cell = self.cell(x, y);
        (cell.flags & (CODED | INTRA) == CODED).then_some(cell.motion)
    }

    fn stored(&self, x: i32, y: i32) -> Option<Stored> {
        let (stored, across) = self.stored?;
        stored.get(y as usize / 16 * across + x as usize / 16).copied()
    }
}

/// A way to code a block.
pub struct Trial<T> {
    pub cu: Cu,
    /// In the order of the quadtree, from the start of the block.
    pub tu: [u16; 256],
    pub levels: [Vec<i16>; 3],
    /// The samples it gives, [`ROW`] apart.
    pub made: [Vec<T>; 3],
    pub cost: u64,
    /// Whether `made` is the prediction only, and `levels` are still to be added,
    /// and `models` are those before the block.
    later: bool,
    /// The models after it.
    pub models: Models,
}

impl<T: Pixel> Trial<T> {
    fn new(log2: usize) -> Trial<T> {
        let n = 1 << (2 * log2);
        let rows = |n: usize| vec![T::default(); ROW * n];
        Trial {
            cu: Cu::default(),
            tu: [0; 256],
            levels: [vec![0; n], vec![0; n / 4], vec![0; n / 4]],
            made: [rows(1 << log2), rows(1 << log2 >> 1), rows(1 << log2 >> 1)],
            cost: u64::MAX,
            later: false,
            models: [0; NUM_CONTEXTS],
        }
    }

    /// Adds the levels to the prediction, and goes on with the models.
    fn complete(&mut self, f: &Frame<T>, b: &mut Buffers<T>, worth: &Worth) {
        let size = 1usize << self.cu.log2;
        for by in (0..size).step_by(4) {
            for bx in (0..size).step_by(4) {
                let at = z(bx, by);
                let word = self.tu[at];
                for c in 0..3 {
                    if word & TU_CODED[c] == 0 {
                        continue;
                    }
                    let sub = (c > 0) as usize;
                    let n = (1usize << (word & TU_LOG2) >> sub).max(4);
                    let levels = &self.levels[c][at * (16 >> (2 * sub))..][..n * n];
                    let to = &mut self.made[c][(by >> sub) * ROW + (bx >> sub)..];
                    quant::restore(levels, n, worth.scaled[c], f.depth, word & TU_SKIP[c] != 0, Kind::Dct, &mut b.scaled, to, ROW);
                }
            }
        }
        let mut counter = Counter::new(self.models);
        write_cu(&mut counter, &f.rules, &self.cu, &self.tu, self.levels(), &mut None);
        self.models = counter.models;
        self.later = false;
    }

    fn levels(&self) -> [&[i16]; 3] {
        [&self.levels[0], &self.levels[1], &self.levels[2]]
    }
}

/// Memory for single transform blocks.
pub struct Buffers<T> {
    pub residual: [i16; 1024],
    coefficients: [i16; 1024],
    scaled: [i16; 1024],
    pub other: [i16; 1024],
    choices: quant::Choices,
    pub block: [T; 1024],
}

/// What a quantiser means for decisions.
#[derive(Clone, Copy, Debug, Default)]
pub struct Worth {
    pub qp: i32,
    /// With the offset for more than eight bits, of each component.
    pub scaled: [i32; 3],
    /// The worth of a bit in squared differences.
    pub bit: f32,
    /// The same as 256th, and that in absolute differences.
    pub squares: u64,
    pub differences: u64,
    /// What a squared difference of each component counts, as 256th.
    pub weight: [u64; 3],
}

impl Worth {
    #[inline(always)]
    pub fn of(&self, bits: u32) -> u64 {
        (bits as u64 * self.squares) >> 12
    }

    /// For sums of absolute differences.
    #[inline(always)]
    pub fn rough(&self, bits: u32) -> u32 {
        ((bits as u64 * self.differences) >> 20) as u32
    }
}

/// What came of a transform block.
#[derive(Clone, Copy, Default)]
struct Coded {
    any: bool,
    skip: bool,
    cost: u64,
}

impl Coded {
    /// As the bits of a word of the transform tree, for a component.
    fn bits(&self, c: usize) -> u16 {
        (if self.any { TU_CODED[c] } else { 0 }) | (if self.skip { TU_SKIP[c] } else { 0 })
    }
}

pub struct Worker<'a, T> {
    pub near: Near<'a>,
    /// Samples of the current coding tree block and around it.
    pub made: [Vec<T>; 3],
    /// For each size of blocks: the best one, and another.
    trials: [[Option<Box<Trial<T>>>; 2]; 4],
    /// What was decided, in the order of the quadtree: blocks of 8x8, 4x4, and
    /// samples.
    pub cus: [Cu; 64],
    pub tu: [u16; 256],
    pub levels: [Vec<i16>; 3],
    /// Before the block that is being decided.
    pub models: Models,
    pub scratch: Scratch,
    /// The prediction of a coding block, and another of a part of it.
    pub prediction: [Vec<T>; 3],
    pub other: Vec<T>,
    pub buffers: Buffers<T>,
    /// Vectors that larger blocks found, by picture, and the weights of costs.
    pub hints: [[Mv; MAX_REFS]; 2],
    /// A quick division of the coding tree block, if it was made, and whether that
    /// is being made.
    pub planned: Option<[Cu; 64]>,
    pub planning: bool,
    pub worth: Worth,
    pub random: Random,
    /// Samples and levels put aside while another split or mode is tried.
    aside: [(Vec<T>, Vec<i16>, [u16; 256]); 12],
}

impl<'a, T: Pixel> Worker<'a, T> {
    pub fn new(ctb: usize) -> Worker<'a, T> {
        let rows = |n: usize| vec![T::default(); n];
        Worker {
            near: Near::new(ctb),
            made: [(); 3].map(|_| rows(AROUND * 66)),
            trials: [3, 4, 5, 6].map(|log2| [(); 2].map(|_| (1 << log2 <= ctb).then(|| Box::new(Trial::new(log2))))),
            cus: [Cu::default(); 64],
            tu: [0; 256],
            levels: [vec![0; 4096], vec![0; 1024], vec![0; 1024]],
            models: [0; NUM_CONTEXTS],
            scratch: Scratch::default(),
            prediction: [(); 3].map(|_| rows(ROW * 64)),
            other: rows(ROW * 64),
            buffers: Buffers {
                residual: [0; 1024],
                coefficients: [0; 1024],
                scaled: [0; 1024],
                other: [0; 1024],
                choices: Default::default(),
                block: [T::default(); 1024],
            },
            hints: [[[0; 2]; MAX_REFS]; 2],
            planned: None,
            planning: false,
            worth: Worth::default(),
            random: Random(1),
            aside: std::array::from_fn(|_| (Vec::new(), Vec::new(), [0; 256])),
        }
    }

    /// Decides on the part of the quadtree for `1 << log2` samples. What is best
    /// is in `cus`, `tu`, `levels`, `made`, `near` and `models` afterwards.
    pub fn node(&mut self, f: &Frame<'a, T>, x: usize, y: usize, log2: u8) -> u64 {
        let size = 1usize << log2;
        let (px, py) = (self.near.x + x, self.near.y + y);
        let fits = px + size <= f.width && py + size <= f.height;
        let splits = log2 > f.rules.min_cb;
        let start = self.models;
        let ctx = split_ctx(&self.near, x, y, f.rules.ctb - log2);
        let flag = |split: bool| {
            let mut counter = Counter::new(start);
            if fits && splits {
                counter.bin(ctx, split);
            }
            counter
        };
        if log2 >= f.qp_block {
            self.worth = f.worth_at(px, py, size);
        }
        let worth = self.worth;
        let random = f.stress.then(|| self.random.below(4));
        let guide = self.planned.as_ref().filter(|_| fits).map(|planned| sizes(planned, x, y, log2));
        let (try_whole, try_parts) = match (guide, f.tools.guided) {
            (Some((least, most)), Some([up, down])) => (log2 <= most + up, log2 + down > least),
            _ => (true, true),
        };
        let mut whole = u64::MAX;
        let d = log2 as usize - 3;
        if fits && (try_whole || !splits) && !(splits && random.is_some_and(|r| r > 0 && log2 > 3)) {
            let counter = flag(false);
            self.models = counter.models;
            self.forget_best(log2);
            let more = self.whole(f, x, y, log2);
            let best = self.trials[d][0].as_ref().expect("the block has a size of the tree");
            whole = best.cost + worth.of(counter.bits);
            if !splits || !more || !try_parts || random.is_some() {
                self.commit(f, x, y, log2);
                return whole;
            }
        }
        // What was tried is not decoded before the parts.
        self.near.fill(x, y, size, size, Cell::default());
        let counter = flag(true);
        self.models = counter.models;
        let mut sum = worth.of(counter.bits);
        let half = size / 2;
        let hints = self.hints;
        for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
            if px + dx < f.width && py + dy < f.height {
                sum += self.node(f, x + dx, y + dy, log2 - 1);
                self.hints = hints;
                if sum >= whole {
                    break;
                }
            }
        }
        self.worth = worth;
        if sum < whole {
            return sum;
        }
        self.commit(f, x, y, log2);
        whole
    }

    /// Makes the best way for a block the one that is used.
    pub fn commit(&mut self, f: &Frame<'a, T>, x: usize, y: usize, log2: u8) {
        let size = 1usize << log2;
        let best = self.trials[log2 as usize - 3][0].as_mut().expect("there is one for the size");
        let at = z(x, y);
        let cells = 1usize << (2 * (log2 - 2));
        if best.later {
            best.complete(f, &mut self.buffers, &self.worth);
        }
        self.cus[at / 4] = best.cu;
        self.tu[at..at + cells].copy_from_slice(&best.tu[..cells]);
        for c in 0..3 {
            let sub = (c > 0) as usize;
            let (n, per) = (size >> sub, 16 >> (2 * sub));
            if best.tu[..cells].iter().any(|t| t & TU_CODED[c] != 0) {
                self.levels[c][at * per..][..cells * per].copy_from_slice(&best.levels[c][..cells * per]);
            }
            copy(&best.made[c], ROW, &mut self.made[c][place(x >> sub, y >> sub)..], AROUND, n, n);
        }
        self.models = best.models;
        fill_cells(&mut self.near, f, x, y, &best.cu, &best.tu);
    }

    /// Tries all ways to code a block that is not divided further. Whether it is
    /// worth to try dividing it.
    fn whole(&mut self, f: &Frame<'a, T>, x: usize, y: usize, log2: u8) -> bool {
        if f.stress {
            self.any_way(f, x, y, log2);
            return false;
        }
        if f.rules.intra_only {
            self.intra(f, x, y, log2, false, u32::MAX);
            if log2 == f.rules.min_cb && log2 > 2 && f.tools.quarters {
                self.intra(f, x, y, log2, true, u32::MAX);
            }
            return true;
        }
        self.inter(f, x, y, log2)
    }

    // ------------------------------------------------------- Between pictures

    /// Tries a block that is predicted from other pictures as `cu` says.
    /// `predicted` is what of `prediction` is there already: luma.
    pub fn try_inter(&mut self, f: &Frame<'a, T>, x: usize, y: usize, mut cu: Cu, predicted: bool) -> u64 {
        let log2 = cu.log2;
        let size = 1usize << log2;
        let (px, py) = (self.near.x + x, self.near.y + y);
        let (blocks, count) = cu.part.blocks(size);
        for c in predicted as usize..3 {
            let sub = (c > 0) as usize;
            for (pu, &(bx, by, w, h)) in cu.pu.iter().zip(&blocks[..count]) {
                let to = &mut self.prediction[c][(by >> sub) * ROW + (bx >> sub)..];
                predict(f, &mut self.scratch, c, (px + bx, py + by), (w, h), &pu.motion, to);
            }
        }
        cu.qp = self.worth.qp as i8;
        cu.skip_ctx = self.skip_ctx(x, y);
        let d = log2 as usize - 3;
        let mut trial = self.trials[d][1].take().expect("nobody else has it");
        let cells = 1usize << (2 * (log2 - 2));
        trial.cu = cu;
        // Without a residual.
        let mut nothing = 0;
        for c in 0..3 {
            let sub = (c > 0) as usize;
            let n = size >> sub;
            let (source, stride) = f.source_at(c, px >> sub, py >> sub);
            nothing += sse(source, stride, &self.prediction[c], ROW, n, n) * self.worth.weight[c];
        }
        let merged = cu.part == Part::Whole && cu.pu[0].merge.is_some();
        let keep = self.worth;
        let later = !f.stress && !cu.bypass;
        let mut any = false;
        let mut cost = u64::MAX;
        let mut models = self.models;
        if nothing > 0 || f.stress {
            let blocks = self.inter_tree(f, &mut trial, x, y, (0, 0), log2, 0);
            any = has_any(&trial.tu[..cells], TU_CODED[0] | TU_CODED[1] | TU_CODED[2]);
            if any {
                // All but the transform tree, whose cost is known already.
                let mut counter = Counter::new(self.models);
                write_block(&mut counter, &f.rules, &trial.cu, true);
                cost = blocks + keep.of(counter.bits);
            }
        }
        // All of it has to stay without loss.
        let exact = f.rules.bypass && !f.stress && nothing > 0;
        if !any || (!f.stress && !exact && nothing < cost) {
            let mut empty = trial.cu;
            empty.skip = merged;
            empty.bypass = false;
            let mut counter = Counter::new(self.models);
            write_block(&mut counter, &f.rules, &empty, false);
            let other = nothing + keep.of(counter.bits);
            if other < cost {
                any = false;
                cost = other;
                models = counter.models;
                trial.cu = empty;
                trial.tu[..cells].fill(log2.min(f.rules.max_tb) as u16);
                for c in 0..3 {
                    let n = size >> (c > 0) as usize;
                    copy(&self.prediction[c], ROW, &mut trial.made[c], ROW, n, n);
                }
            }
        }
        if any && !later {
            let mut counter = Counter::new(self.models);
            write_cu(&mut counter, &f.rules, &trial.cu, &trial.tu, trial.levels(), &mut None);
            models = counter.models;
        }
        trial.later = any && later;
        trial.cost = cost;
        trial.models = models;
        self.keep_better(d, trial);
        cost
    }

    /// Takes a block as it is predicted, without a residual.
    pub fn skip(&mut self, f: &Frame<'a, T>, x: usize, y: usize, mut cu: Cu) {
        let log2 = cu.log2;
        let size = 1usize << log2;
        let d = log2 as usize - 3;
        let mut trial = self.trials[d][1].take().expect("nobody else has it");
        for c in 0..3 {
            let at = (self.near.x + x, self.near.y + y);
            predict(f, &mut self.scratch, c, at, (size, size), &cu.pu[0].motion, &mut trial.made[c]);
        }
        cu.qp = self.worth.qp as i8;
        cu.skip_ctx = self.skip_ctx(x, y);
        trial.cu = cu;
        trial.tu[..1 << (2 * (log2 - 2))].fill(log2.min(f.rules.max_tb) as u16);
        let mut counter = Counter::new(self.models);
        write_block(&mut counter, &f.rules, &cu, false);
        trial.cost = 0;
        trial.models = counter.models;
        trial.later = false;
        self.keep_better(d, trial);
    }

    fn keep_better(&mut self, d: usize, trial: Box<Trial<T>>) {
        self.trials[d][1] = Some(trial);
        let cost = |t: &Option<Box<Trial<T>>>| t.as_ref().map_or(u64::MAX, |t| t.cost);
        if cost(&self.trials[d][1]) < cost(&self.trials[d][0]) {
            self.trials[d].swap(0, 1);
        }
    }

    /// Starts over with a block of this size.
    pub fn forget_best(&mut self, log2: u8) {
        if let Some(best) = &mut self.trials[log2 as usize - 3][0] {
            best.cost = u64::MAX;
        }
    }

    pub fn best(&self, log2: u8) -> (&Cu, u64) {
        let best = self.trials[log2 as usize - 3][0].as_ref().expect("there is one for the size");
        (&best.cu, best.cost)
    }

    fn skip_ctx(&self, x: usize, y: usize) -> u8 {
        let skipped = |dx, dy| {
            let flags = self.near.cell(x as isize - dx, y as isize - dy).flags;
            (flags & (CODED | SKIPPED) == CODED | SKIPPED) as u8
        };
        skipped(1, 0) + skipped(0, 1)
    }

    /// The residual of a part of a coding block at `(x, y)`, which is predicted.
    fn inter_tree(
        &mut self, f: &Frame<'a, T>, trial: &mut Trial<T>, x: usize, y: usize, (bx, by): (usize, usize), log2: u8, depth: u8,
    ) -> u64 {
        let n = 1usize << log2;
        let at = z(bx, by);
        let cells = 1usize << (2 * (log2 - 2));
        let (max, forced) = depths(&f.rules, &trial.cu);
        let whole = log2 <= f.rules.max_tb && !(depth == 0 && forced && log2 > 2);
        let mut cost = u64::MAX;
        if whole {
            let split = log2 > 2 && depth < max;
            let mut word = log2 as u16;
            cost = if split { self.worth.of(cost_of(&self.models, SPLIT_TRANSFORM + 5 - log2 as usize, false)) } else { 0 };
            for c in 0..if log2 > 2 { 3 } else { 1 } {
                let sub = (c > 0) as usize;
                let coded = self.inter_block(f, trial, c, x, y, (bx, by), n >> sub, depth);
                cost += coded.cost;
                word |= coded.bits(c);
            }
            trial.tu[at..at + cells].fill(log2 as u16);
            trial.tu[at] = word;
            let empty = word & TU_CODED[0] == 0;
            let go_on = if f.stress { self.random.below(2) == 0 } else { f.tools.split_inter && !empty };
            if !split || !go_on {
                return cost;
            }
            self.put_aside(trial, 6 + depth as usize, (bx, by), log2);
        }
        let mut sum = if whole { self.worth.of(cost_of(&self.models, SPLIT_TRANSFORM + 5 - log2 as usize, true)) } else { 0 };
        let half = n / 2;
        for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
            sum += self.inter_tree(f, trial, x, y, (bx + dx, by + dy), log2 - 1, depth + 1);
            if sum >= cost && !f.stress {
                break;
            }
        }
        if log2 == 3 {
            // Chroma of four blocks is that of the whole.
            for c in 1..3 {
                let coded = self.inter_block(f, trial, c, x, y, (bx, by), 4, depth);
                sum += coded.cost;
                let bits = TU_CODED[c] | TU_SKIP[c];
                trial.tu[at] = (trial.tu[at] & !bits) | coded.bits(c);
            }
        }
        if sum < cost || f.stress {
            return sum;
        }
        self.take_back(trial, 6 + depth as usize, (bx, by), log2);
        cost
    }

    fn put_aside(&mut self, trial: &Trial<T>, slot: usize, (x, y): (usize, usize), log2: u8) {
        let (samples, levels, tu) = &mut self.aside[slot];
        samples.clear();
        levels.clear();
        let (at, cells) = (z(x, y), 1usize << (2 * (log2 - 2)));
        for c in 0..3 {
            let sub = (c > 0) as usize;
            let n = 1usize << log2 >> sub;
            for row in trial.made[c][(y >> sub) * ROW + (x >> sub)..].chunks(ROW).take(n) {
                samples.extend_from_slice(&row[..n]);
            }
            let per = 16 >> (2 * sub);
            levels.extend_from_slice(&trial.levels[c][at * per..][..cells * per]);
        }
        tu[..cells].copy_from_slice(&trial.tu[at..at + cells]);
    }

    fn take_back(&mut self, trial: &mut Trial<T>, slot: usize, (x, y): (usize, usize), log2: u8) {
        let (samples, levels, tu) = &self.aside[slot];
        let (at, cells) = (z(x, y), 1usize << (2 * (log2 - 2)));
        let (mut from, mut level) = (0, 0);
        for c in 0..3 {
            let sub = (c > 0) as usize;
            let n = 1usize << log2 >> sub;
            copy(&samples[from..], n, &mut trial.made[c][(y >> sub) * ROW + (x >> sub)..], ROW, n, n);
            from += n * n;
            let count = cells * (16 >> (2 * sub));
            trial.levels[c][at * (16 >> (2 * sub))..][..count].copy_from_slice(&levels[level..][..count]);
            level += count;
        }
        trial.tu[at..at + cells].copy_from_slice(&tu[..cells]);
    }

    #[allow(clippy::too_many_arguments)]
    fn inter_block(
        &mut self, f: &Frame<'a, T>, trial: &mut Trial<T>, c: usize, x: usize, y: usize, (bx, by): (usize, usize), n: usize, depth: u8,
    ) -> Coded {
        let sub = (c > 0) as usize;
        let at = (by >> sub) * ROW + (bx >> sub);
        let source = f.source_at(c, (self.near.x + x + bx) >> sub, (self.near.y + y + by) >> sub);
        let to = &mut trial.made[c][at..];
        copy(&self.prediction[c][at..], ROW, to, ROW, n, n);
        let levels = &mut trial.levels[c][z(bx, by) * (16 >> (2 * sub))..][..n * n];
        let later = !f.stress && !trial.cu.bypass;
        let how = How { c, n, intra: None, bypass: trial.cu.bypass, cbf: cbf_ctx(c, depth), later };
        code_block(f, &mut self.buffers, &self.models, &self.worth, &mut self.random, how, source, (to, ROW), levels)
    }

    // ------------------------------------------------------------ In a picture

    /// The samples around a block of `n` by `n` of a component, from the lowest at
    /// the left up to the corner, and on to the right (8.4.4.2.2).
    fn around(&self, f: &Frame<'a, T>, c: usize, x: usize, y: usize, n: usize) -> [T; 129] {
        let sub = (c > 0) as usize;
        let mut line = [T::narrow(1 << (f.depth - 1)); 129];
        let made = &self.made[c];
        let corner = 2 * n;
        let unit = 4 >> sub;
        let units = corner / unit;
        let (lx, ly) = ((x << sub) as isize, (y << sub) as isize);
        let coded = |x: isize, y: isize| y < self.near.size as isize && self.near.cell(x, y).flags & CODED != 0;
        let base = place(0, 0) + y * AROUND + x;
        let mut missing = None;
        // What is missing repeats what comes before it, or what comes first.
        let mut before = None;
        let mut go = |range: std::ops::Range<usize>, there: bool, line: &mut [T; 129], get: &dyn Fn(usize) -> T| {
            if there {
                for i in range.clone() {
                    line[i] = get(i);
                }
                if before.is_none() && range.start > 0 {
                    missing = Some(range.start);
                }
                before = Some(line[range.end - 1]);
            } else if let Some(v) = before {
                line[range].fill(v);
            }
        };
        for i in 0..units {
            let y = ly + ((corner - (i + 1) * unit) << sub) as isize;
            go(i * unit..(i + 1) * unit, coded(lx - 1, y), &mut line, &|k| made[base - 1 + (corner - 1 - k) * AROUND]);
        }
        go(corner..corner + 1, coded(lx - 1, ly - 1), &mut line, &|_| made[base - 1 - AROUND]);
        for i in 0..units {
            let x = lx + ((i * unit) << sub) as isize;
            let start = corner + 1 + i * unit;
            go(start..start + unit, coded(x, ly - 1), &mut line, &|k| made[base + k - corner - 1 - AROUND]);
        }
        if let Some(first) = missing {
            let v = line[first];
            line[..first].fill(v);
        }
        line
    }

    /// The best modes for a luma block by what they cost roughly, best first.
    fn rank(&mut self, f: &Frame<'a, T>, x: usize, y: usize, n: usize, likely: &[u8; 3]) -> ([(u32, u8); 35], usize) {
        let line = self.around(f, 0, x, y, n);
        let smoothed = smooth_line(&line, n, f.depth, f.strong);
        let (source, stride) = f.source_at(0, self.near.x + x, self.near.y + y);
        let block = &mut self.buffers.block;
        let worth = self.worth;
        let known = cost_of(&self.models, PREV_INTRA_LUMA_PRED, true);
        let other = cost_of(&self.models, PREV_INTRA_LUMA_PRED, false) + 5 * BIT;
        let mut ranked = [(u32::MAX, 0); 35];
        let mut count = 0;
        let mut seen = 0u64;
        let mut add = |mode: u8, ranked: &mut [(u32, u8); 35], count: &mut usize| {
            if seen >> mode & 1 != 0 {
                return;
            }
            seen |= 1 << mode;
            predict_intra(if uses_smooth(mode, n) { &smoothed } else { &line }, n, mode, true, f.depth, block);
            let bits = match likely.iter().position(|&m| m == mode) {
                Some(0) => known + BIT,
                Some(_) => known + 2 * BIT,
                None => other,
            };
            let cost = satd(source, stride, &block[..], n, n, n) + worth.rough(bits);
            let at = ranked[..*count].partition_point(|r| r.0 <= cost);
            ranked.copy_within(at..*count, at + 1);
            ranked[at] = (cost, mode);
            *count += 1;
        };
        for mode in [0, 1].into_iter().chain(*likely) {
            add(mode, &mut ranked, &mut count);
        }
        if f.tools.all_modes {
            for mode in 2..35 {
                add(mode, &mut ranked, &mut count);
            }
        } else {
            for mode in (2..35).step_by(4) {
                add(mode, &mut ranked, &mut count);
            }
            for step in [2, 1] {
                let Some(best) = ranked[..count].iter().find(|r| r.1 > 1).map(|r| r.1) else { break };
                for mode in [best - step, best + step] {
                    if (2..35).contains(&mode) {
                        add(mode, &mut ranked, &mut count);
                    }
                }
            }
        }
        (ranked, count)
    }

    /// The most probable modes of a block (8.4.2).
    fn likely(&self, x: usize, y: usize) -> [u8; 3] {
        let known = |x: isize, y: isize| {
            let cell = self.near.cell(x, y);
            if cell.flags & (CODED | INTRA) == CODED | INTRA { cell.mode } else { 1 }
        };
        let a = known(x as isize - 1, y as isize);
        let b = if y == 0 { 1 } else { known(x as isize, y as isize - 1) };
        if a == b {
            if a < 2 { [0, 1, 26] } else { [a, 2 + (a + 29) % 32, 2 + (a - 2 + 1) % 32] }
        } else {
            let third = if a != 0 && b != 0 { 0 } else if a != 1 && b != 1 { 1 } else { 26 };
            [a, b, third]
        }
    }

    /// Tries intra prediction, for the block or its `quarters`. Gives up if it is
    /// roughly worse than `limit`.
    pub fn intra(&mut self, f: &Frame<'a, T>, x: usize, y: usize, log2: u8, quarters: bool, limit: u32) {
        let size = 1usize << log2;
        let (n, count) = if quarters { (size / 2, 4) } else { (size, 1) };
        let d = log2 as usize - 3;
        let mut trial = self.trials[d][1].take().expect("nobody else has it");
        trial.cu = Cu {
            log2,
            intra: true,
            part: if quarters { Part::Quarters } else { Part::Whole },
            qp: self.worth.qp as i8,
            skip_ctx: self.skip_ctx(x, y),
            bypass: f.rules.bypass && (!f.stress || self.random.below(4) == 0),
            ..Cu::default()
        };
        self.near.fill(x, y, size, size, Cell::default());
        let part_log2 = n.trailing_zeros() as u8;
        let depth = quarters as u8;
        for i in 0..count {
            let (bx, by) = (i % 2 * n, i / 2 * n);
            let likely = self.likely(x + bx, y + by);
            trial.cu.likely[i] = likely;
            if f.stress {
                let mode = if self.random.below(3) == 0 { likely[self.random.below(3)] } else { self.random.below(35) as u8 };
                trial.cu.modes[i] = mode;
                self.intra_tree(f, &mut trial, x, y, (bx, by), part_log2, depth, mode);
                continue;
            }
            // The whole of 64x64 by its first quarter.
            let (ranked, known) = self.rank(f, x + bx, y + by, n.min(32), &likely);
            if ranked[0].0 > limit {
                self.trials[d][1] = Some(trial);
                return;
            }
            let (mut best, mut best_mode) = (u64::MAX, ranked[0].1);
            let tries = f.tools.intra_tries[part_log2 as usize - 2].min(known);
            for (k, &(cost, mode)) in ranked[..tries].iter().enumerate() {
                if k > 0 && cost as u64 * 4 > ranked[0].0 as u64 * 5 {
                    break;
                }
                self.near.fill(x + bx, y + by, n, n, Cell::default());
                let bits = match likely.iter().position(|&m| m == mode) {
                    Some(place) => cost_of(&self.models, PREV_INTRA_LUMA_PRED, true) + (1 + (place > 0) as u32) * BIT,
                    None => cost_of(&self.models, PREV_INTRA_LUMA_PRED, false) + 5 * BIT,
                };
                let cost = self.worth.of(bits) + self.intra_tree(f, &mut trial, x, y, (bx, by), part_log2, depth, mode);
                if cost < best {
                    (best, best_mode) = (cost, mode);
                    if tries > 1 {
                        self.keep_luma(&trial, x, y, (bx, by), part_log2);
                    }
                }
            }
            if tries > 1 {
                self.restore_luma(&mut trial, x, y, (bx, by), part_log2);
            }
            trial.cu.modes[i] = best_mode;
            self.near.fill(x + bx, y + by, n, n, Cell { flags: CODED | INTRA, mode: best_mode, ..Cell::default() });
        }
        self.intra_chroma(f, &mut trial, x, y, log2);

        let mut error = 0;
        for c in 0..3 {
            let sub = (c > 0) as usize;
            let n = size >> sub;
            let (source, stride) = f.source_at(c, (self.near.x + x) >> sub, (self.near.y + y) >> sub);
            let made = &self.made[c][place(x >> sub, y >> sub)..];
            error += sse(source, stride, made, AROUND, n, n) * self.worth.weight[c];
            copy(made, AROUND, &mut trial.made[c], ROW, n, n);
        }
        let mut counter = Counter::new(self.models);
        write_cu(&mut counter, &f.rules, &trial.cu, &trial.tu, trial.levels(), &mut None);
        trial.cost = error + self.worth.of(counter.bits);
        trial.later = false;
        trial.models = counter.models;
        self.keep_better(d, trial);
    }

    /// Puts luma of a part aside.
    fn keep_luma(&mut self, trial: &Trial<T>, x: usize, y: usize, (bx, by): (usize, usize), log2: u8) {
        let n = 1usize << log2;
        let (samples, levels, tu) = &mut self.aside[5];
        samples.clear();
        for row in self.made[0][place(x + bx, y + by)..].chunks(AROUND).take(n) {
            samples.extend_from_slice(&row[..n]);
        }
        let (at, cells) = (z(bx, by), 1usize << (2 * (log2 - 2)));
        levels.clear();
        levels.extend_from_slice(&trial.levels[0][at * 16..][..cells * 16]);
        tu[..cells].copy_from_slice(&trial.tu[at..at + cells]);
    }

    fn restore_luma(&mut self, trial: &mut Trial<T>, x: usize, y: usize, (bx, by): (usize, usize), log2: u8) {
        let n = 1usize << log2;
        let (samples, levels, tu) = &self.aside[5];
        copy(samples, n, &mut self.made[0][place(x + bx, y + by)..], AROUND, n, n);
        let (at, cells) = (z(bx, by), 1usize << (2 * (log2 - 2)));
        trial.levels[0][at * 16..][..cells * 16].copy_from_slice(levels);
        trial.tu[at..at + cells].copy_from_slice(&tu[..cells]);
    }

    /// Predicts and codes luma with a mode, in transform blocks of the best size.
    #[allow(clippy::too_many_arguments)]
    fn intra_tree(
        &mut self, f: &Frame<'a, T>, trial: &mut Trial<T>, x: usize, y: usize, (bx, by): (usize, usize), log2: u8, depth: u8, mode: u8,
    ) -> u64 {
        let n = 1usize << log2;
        let (at, cells) = (z(bx, by), 1usize << (2 * (log2 - 2)));
        let (max, _) = depths(&f.rules, &trial.cu);
        let whole = log2 <= f.rules.max_tb;
        let mut cost = u64::MAX;
        let (px, py) = (x + bx, y + by);
        if whole {
            let split = log2 > 2 && depth < max;
            cost = if split { self.worth.of(cost_of(&self.models, SPLIT_TRANSFORM + 5 - log2 as usize, false)) } else { 0 };
            let line = self.around(f, 0, px, py, n);
            let coded = self.intra_block(f, trial, 0, (x, y), (bx, by), n, mode, line, depth);
            cost += coded.cost;
            trial.tu[at..at + cells].fill(log2 as u16);
            trial.tu[at] |= coded.bits(0);
            let go_on = if f.stress { self.random.below(2) == 0 } else { (f.tools.split_intra || f.rules.intra_only) && coded.any };
            if !split || !go_on {
                self.near.fill(px, py, n, n, Cell { flags: CODED | INTRA, mode, ..Cell::default() });
                return cost;
            }
            let (samples, levels, tu) = &mut self.aside[depth as usize];
            samples.clear();
            for row in self.made[0][place(px, py)..].chunks(AROUND).take(n) {
                samples.extend_from_slice(&row[..n]);
            }
            levels.clear();
            levels.extend_from_slice(&trial.levels[0][at * 16..][..cells * 16]);
            tu[0] = trial.tu[at];
        }
        let mut sum = if whole { self.worth.of(cost_of(&self.models, SPLIT_TRANSFORM + 5 - log2 as usize, true)) } else { 0 };
        let half = n / 2;
        for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
            sum += self.intra_tree(f, trial, x, y, (bx + dx, by + dy), log2 - 1, depth + 1, mode);
            if sum >= cost && !f.stress {
                break;
            }
        }
        if sum < cost || f.stress {
            return sum;
        }
        let (samples, levels, tu) = &self.aside[depth as usize];
        copy(samples, n, &mut self.made[0][place(px, py)..], AROUND, n, n);
        trial.levels[0][at * 16..][..cells * 16].copy_from_slice(levels);
        trial.tu[at..at + cells].fill(log2 as u16);
        trial.tu[at] = tu[0];
        self.near.fill(px, py, n, n, Cell { flags: CODED | INTRA, mode, ..Cell::default() });
        cost
    }

    #[allow(clippy::too_many_arguments)]
    fn intra_block(
        &mut self, f: &Frame<'a, T>, trial: &mut Trial<T>, c: usize, (x, y): (usize, usize), (bx, by): (usize, usize), n: usize, mode: u8, line: [T; 129], depth: u8,
    ) -> Coded {
        let sub = (c > 0) as usize;
        let line = if c == 0 && uses_smooth(mode, n) { smooth_line(&line, n, f.depth, f.strong) } else { line };
        predict_intra(&line, n, mode, c == 0, f.depth, &mut self.buffers.block);
        let to = &mut self.made[c][place((x + bx) >> sub, (y + by) >> sub)..];
        copy(&self.buffers.block, n, to, AROUND, n, n);
        let source = f.source_at(c, (self.near.x + x + bx) >> sub, (self.near.y + y + by) >> sub);
        let levels = &mut trial.levels[c][z(bx, by) * (16 >> (2 * sub))..][..n * n];
        let how = How { c, n, intra: Some(mode), bypass: trial.cu.bypass, cbf: cbf_ctx(c, depth), later: false };
        code_block(f, &mut self.buffers, &self.models, &self.worth, &mut self.random, how, source, (to, AROUND), levels)
    }

    /// Chooses the mode of chroma and codes it, in the blocks that luma has.
    fn intra_chroma(&mut self, f: &Frame<'a, T>, trial: &mut Trial<T>, x: usize, y: usize, log2: u8) {
        let size = 1usize << log2;
        let cells = 1usize << (2 * (log2 - 2));
        let bits = TU_CODED[1] | TU_CODED[2] | TU_SKIP[1] | TU_SKIP[2];
        let mut tries: Vec<u8> = match f.stress {
            true => vec![[4, 0, 1, 2, 3][self.random.below(5)]],
            false if f.tools.chroma_modes => vec![4, 0, 1, 2, 3],
            false => vec![4],
        };
        let count = tries.len();
        let mut best = (u64::MAX, 4);
        let mut last = 4;
        let mut at = 0;
        while at < tries.len() {
            let syntax = tries[at];
            at += 1;
            let mode = chroma_mode(syntax, trial.cu.modes[0]);
            self.near.fill(x, y, size, size, Cell::default());
            trial.tu[..cells].iter_mut().for_each(|t| *t &= !bits);
            let flag = cost_of(&self.models, INTRA_CHROMA_PRED, syntax < 4) + if syntax < 4 { 2 * BIT } else { 0 };
            let cost = self.worth.of(flag) + self.chroma_tree(f, trial, (x, y), (0, 0), log2, 0, mode);
            last = syntax;
            if cost < best.0 {
                best = (cost, syntax);
            }
            if at == count && best.1 != last {
                // Once more, to have its samples and levels.
                tries.push(best.1);
                best.0 = 0;
            }
        }
        trial.cu.chroma = last;
    }

    fn chroma_tree(
        &mut self, f: &Frame<'a, T>, trial: &mut Trial<T>, origin: (usize, usize), (bx, by): (usize, usize), log2: u8, depth: u8, mode: u8,
    ) -> u64 {
        let n = 1usize << log2;
        let at = z(bx, by);
        let (px, py) = (origin.0 + bx, origin.1 + by);
        let mut cost = 0;
        if (trial.tu[at] & TU_LOG2) < log2 as u16 && log2 > 3 {
            let half = n / 2;
            for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                cost += self.chroma_tree(f, trial, origin, (bx + dx, by + dy), log2 - 1, depth + 1, mode);
            }
            return cost;
        }
        for c in 1..3 {
            let line = self.around(f, c, px / 2, py / 2, n / 2);
            let coded = self.intra_block(f, trial, c, origin, (bx, by), n / 2, mode, line, depth);
            cost += coded.cost;
            trial.tu[at] |= coded.bits(c);
        }
        self.near.fill(px, py, n, n, Cell { flags: CODED | INTRA, ..Cell::default() });
        cost
    }

    // ----------------------------------------------------------------- Chance

    /// Any way that the syntax allows, without a thought, to check all of it.
    fn any_way(&mut self, f: &Frame<'a, T>, x: usize, y: usize, log2: u8) {
        let size = 1usize << log2;
        if f.rules.intra_only || self.random.below(4) == 0 {
            let quarters = log2 == f.rules.min_cb && self.random.below(2) == 0;
            self.intra(f, x, y, log2, quarters, u32::MAX);
            return;
        }
        let mut parts = vec![Part::Whole, Part::Rows, Part::Columns];
        if log2 > f.rules.min_cb && f.rules.asymmetric {
            parts.extend([Part::Top, Part::Bottom, Part::Left, Part::Right]);
        }
        if log2 == f.rules.min_cb && log2 > 3 {
            parts.push(Part::Quarters);
        }
        let part = parts[self.random.below(parts.len())];
        let bypass = f.rules.bypass && self.random.below(4) == 0;
        let mut cu = Cu { log2, part, bypass, ..Cu::default() };
        self.near.fill(x, y, size, size, Cell::default());
        let (blocks, count) = part.blocks(size);
        for (i, &(bx, by, w, h)) in blocks[..count].iter().enumerate() {
            let at = place_of(&self.near, x, y, size, part, i, (bx, by, w, h));
            let pu = &mut cu.pu[i];
            if self.random.below(2) == 0 {
                let list = merge_list(&self.near, &f.lists, &f.temporal, &at, f.parallel, f.rules.max_merge as usize);
                let index = self.random.below(f.rules.max_merge as usize);
                *pu = Pu { motion: list[index], merge: Some(index as u8), ..Pu::default() };
            } else {
                let lists = match self.random.below(3) {
                    _ if !f.rules.b_slice => [true, false],
                    0 if w + h > 12 => [true; 2],
                    1 => [false, true],
                    _ => [true, false],
                };
                for list in (0..2).filter(|&l| lists[l]) {
                    let index = self.random.below(f.lists.count[list]);
                    let known = predictors(&self.near, &f.lists, &f.temporal, &at, list, index);
                    let which = self.random.below(2);
                    let span = [1, 9, 90, 4000, 65536][self.random.below(5)];
                    let mvd = [0; 2].map(|_: i16| (self.random.below(span) as i32 - span as i32 / 2) as i16);
                    pu.motion.refs[list] = index as i8;
                    pu.motion.mv[list] = [known[which][0].wrapping_add(mvd[0]), known[which][1].wrapping_add(mvd[1])];
                    pu.mvd[list] = mvd;
                    pu.mvp[list] = which == 1;
                }
            }
            let cell = Cell { motion: pu.motion, flags: CODED, ..Cell::default() };
            self.near.fill(x + bx, y + by, w, h, cell);
        }
        self.try_inter(f, x, y, cu, false);
    }
}

/// The prediction block `index` of a coding block.
#[allow(clippy::too_many_arguments)]
pub fn place_of(
    near: &Near, x: usize, y: usize, size: usize, part: Part, index: usize, (bx, by, w, h): (usize, usize, usize, usize),
) -> Place {
    let (cx, cy) = ((near.x + x) as i32, (near.y + y) as i32);
    Place {
        cb: (cx, cy, size as i32),
        x: cx + bx as i32,
        y: cy + by as i32,
        w: w as i32,
        h: h as i32,
        index,
        columns: matches!(part, Part::Columns | Part::Left | Part::Right),
        rows: matches!(part, Part::Rows | Part::Top | Part::Bottom),
    }
}

/// The smallest and the largest blocks that are planned for a part of a coding tree
/// block, as logarithms.
fn sizes(planned: &[Cu; 64], x: usize, y: usize, log2: u8) -> (u8, u8) {
    let (mut least, mut most) = (6, 3);
    let (mut at, end) = (z(x, y) / 4, z(x, y) / 4 + (1 << (2 * (log2 - 3))));
    while at < end {
        let size = planned[at].log2.max(3);
        (least, most) = (least.min(size), most.max(size));
        at += 1 << (2 * (size - 3));
    }
    (least, most)
}

pub fn split_ctx(near: &Near, x: usize, y: usize, depth: u8) -> usize {
    let deeper = |dx, dy| {
        let cell = near.cell(x as isize - dx, y as isize - dy);
        (cell.flags & CODED != 0 && cell.depth > depth) as usize
    };
    SPLIT_CU + deeper(1, 0) + deeper(0, 1)
}

/// Notes what was decided for a block in its cells.
pub fn fill_cells<T: Pixel>(near: &mut Near, f: &Frame<T>, x: usize, y: usize, cu: &Cu, tu: &[u16]) {
    let size = 1usize << cu.log2;
    let flags = CODED
        | if cu.intra { INTRA } else { 0 }
        | if cu.skip { SKIPPED } else { 0 }
        | if cu.bypass { LOSSLESS } else { 0 };
    let cell = Cell { motion: Motion::NONE, flags, mode: cu.modes[0], depth: f.rules.ctb - cu.log2, qp: cu.qp };
    if cu.intra {
        let n = if cu.part == Part::Quarters { size / 2 } else { size };
        for (i, by) in (0..size).step_by(n).enumerate() {
            for (j, bx) in (0..size).step_by(n).enumerate() {
                near.fill(x + bx, y + by, n, n, Cell { mode: cu.modes[2 * i + j], ..cell });
            }
        }
    } else {
        let (blocks, count) = cu.part.blocks(size);
        for (pu, &(bx, by, w, h)) in cu.pu.iter().zip(&blocks[..count]) {
            near.fill(x + bx, y + by, w, h, Cell { motion: pu.motion, ..cell });
        }
    }
    if cu.skip {
        return;
    }
    for by in (0..size).step_by(4) {
        for bx in (0..size).step_by(4) {
            let word = tu[z(bx, by)];
            if word & TU_CODED[0] == 0 {
                continue;
            }
            let n = 1usize << (word & TU_LOG2);
            for cy in (by..by + n).step_by(4) {
                for cx in (bx..bx + n).step_by(4) {
                    near.cell_mut((x + cx) as isize, (y + cy) as isize).flags |= LEVELS;
                }
            }
        }
    }
}

#[inline(always)]
pub fn cost_of(models: &Models, ctx: usize, bin: bool) -> u32 {
    cost(models[ctx & 255], bin)
}

fn cbf_ctx(c: usize, depth: u8) -> usize {
    if c == 0 { CBF_LUMA + (depth == 0) as usize } else { CBF_CHROMA + depth as usize }
}

fn smooth_line<T: Pixel>(line: &[T; 129], n: usize, depth: u32, strong: bool) -> [T; 129] {
    let at = |i: usize| line[i].wide() as i32;
    let limit = 1 << (depth - 5);
    let straight = |end: usize, middle: usize| (at(64) + at(end) - 2 * at(middle)).abs() < limit;
    if n == 32 && strong && straight(0, 32) && straight(128, 96) {
        let mix = |i: usize, end: usize| T::narrow(((at(64) * (64 - i as i32) + at(end) * i as i32 + 32) >> 6) as u16);
        return std::array::from_fn(|k| if k <= 64 { mix(64 - k, 0) } else { mix(k - 64, 128) });
    }
    smooth(line, n)
}

/// Which transform block is coded.
#[derive(Clone, Copy)]
struct How {
    c: usize,
    n: usize,
    intra: Option<u8>,
    bypass: bool,
    /// The context of the flag for coefficients.
    cbf: usize,
    /// Only the levels are wanted for now.
    later: bool,
}

/// Codes the difference between `source` and the prediction in `to`, which then
/// has what a decoder makes of it. Costs are estimates from the coefficients.
#[allow(clippy::too_many_arguments)]
fn code_block<T: Pixel>(
    f: &Frame<T>, b: &mut Buffers<T>, models: &Models, worth: &Worth, random: &mut Random, how: How,
    (source, source_stride): (&[T], usize), (to, stride): (&mut [T], usize), levels: &mut [i16],
) -> Coded {
    let How { c, n, intra, bypass, cbf, later } = how;
    let log2 = n.trailing_zeros();
    let nothing = subtract(source, source_stride, to, stride, n, &mut b.residual) * worth.weight[c];
    let flags = [cost_of(models, cbf, false), cost_of(models, cbf, true)];
    let empty = Coded { any: false, skip: false, cost: nothing + worth.of(flags[0]) };
    if nothing == 0 || f.starved {
        return empty;
    }
    let scan = intra.map_or(0, |mode| scan_of(mode, c > 0, log2));
    let bits = |levels: &[i16], skip: Option<bool>, hide: bool| {
        let mut counter = Counter::new(*models);
        residual(&mut counter, levels, log2, c, scan, skip, hide);
        counter.bits + flags[1]
    };
    if bypass {
        levels.copy_from_slice(&b.residual[..n * n]);
        copy(source, source_stride, to, stride, n, n);
        return Coded { any: true, skip: false, cost: worth.of(bits(levels, None, false)) };
    }
    let weight = worth.weight[c] as f32;
    let block = Block {
        log2,
        component: c,
        scan,
        qp: worth.scaled[c],
        depth: f.depth,
        intra: intra.is_some(),
        lambda: worth.bit * 256.0 / weight,
        hide: f.rules.hide_signs,
    };
    let sine = c == 0 && n == 4 && intra.is_some();
    let may_skip = f.rules.transform_skip && n == 4;
    let mut best = empty;
    let chance = f.stress.then(|| random.below(4));
    for skip in [false, true] {
        if skip && !may_skip || chance.is_some_and(|r| skip != (may_skip && r % 2 == 1)) {
            continue;
        }
        if skip {
            let up = 13 - f.depth;
            for (to, &v) in b.coefficients.iter_mut().zip(&b.residual[..16]) {
                *to = v << up;
            }
        } else if sine {
            sine_transform(&b.residual, f.depth, &mut b.coefficients);
        } else {
            transform(&b.residual, n, f.depth, &mut b.coefficients);
        }
        if chance == Some(2) {
            // Levels that no picture would give.
            let (many, size) = (random.below(n * n) + 1, [3, 40, 30000][random.below(3)]);
            for v in &mut b.coefficients[..n * n] {
                *v = if random.below(n * n) < many { (random.below(size) as i32 - size as i32 / 2) as i16 } else { 0 };
            }
        }
        let out = &mut b.other[..n * n];
        // For the flag, about.
        let flag = if may_skip { worth.of(cost_of(models, TRANSFORM_SKIP + (c > 0) as usize, skip)) as i64 } else { 0 };
        let cost = if f.tools.optimise && !f.stress {
            let Some(change) = quant::optimise(&block, &b.coefficients, models, flags, &mut b.choices, out) else { continue };
            nothing as i64 + (change * weight) as i64 + flag
        } else {
            let Some(change) = quant::round(&block, &b.coefficients, out) else { continue };
            nothing as i64 + (change * weight) as i64 + worth.of(bits(out, may_skip.then_some(skip), block.hide)) as i64
        };
        let cost = cost.max(0) as u64;
        if cost < best.cost || f.stress {
            best = Coded { any: true, skip, cost };
            levels.copy_from_slice(out);
        }
    }
    if best.any && !later {
        let kind = if sine { Kind::Dst } else { Kind::Dct };
        quant::restore(levels, n, block.qp, f.depth, best.skip, kind, &mut b.scaled, to, stride);
    }
    best
}
