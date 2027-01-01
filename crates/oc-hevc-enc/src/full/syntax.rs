//! Syntax of coding blocks (H.265 7.3.8), written once for three purposes: to
//! count bits, to note down bins for later, and to code them.

use oc_hevc::cabac::ContextModel;
use oc_hevc::contexts::*;
use oc_hevc::residual::{last_sig_ctx, scan_order, CTX_IDX_MAP, SCAN_DIAG, SCAN_HORIZ, SCAN_VERT};

use super::motion::{Motion, Mv};
use crate::cabac::Cabac;
use crate::{NEXT_LPS, NEXT_MPS};

/// Takes bins.
pub trait Coder {
    fn bin(&mut self, ctx: usize, bin: bool);
    /// The lowest `count` bits of `value`, the highest first; at most 16.
    fn bypass(&mut self, value: u32, count: u32);
}

impl Coder for Cabac {
    #[inline(always)]
    fn bin(&mut self, ctx: usize, bin: bool) {
        Cabac::bin(self, ctx, bin);
    }
    #[inline(always)]
    fn bypass(&mut self, value: u32, count: u32) {
        self.bypass_bits(value, count);
    }
}

/// Parts of a bit that the cost of a bin is counted in.
pub const BIT: u32 = 1 << 12;

/// What the more and the less probable symbol cost in each state, for the
/// probabilities that the states stand for: 0.5 * (0.0375)^(state / 63).
const ENTROPY: [[u16; 2]; 64] = [
    [4096, 4096], [3803, 4404], [3538, 4712], [3297, 5020], [3077, 5328], [2876, 5636],
    [2690, 5944], [2520, 6252], [2362, 6560], [2217, 6868], [2082, 7176], [1956, 7484],
    [1840, 7792], [1731, 8100], [1630, 8408], [1535, 8716], [1447, 9024], [1364, 9332],
    [1287, 9640], [1214, 9948], [1146, 10256], [1082, 10564], [1022, 10872], [966, 11179],
    [913, 11487], [863, 11795], [816, 12103], [772, 12411], [730, 12719], [691, 13027],
    [654, 13335], [619, 13643], [586, 13951], [554, 14259], [525, 14567], [497, 14875],
    [471, 15183], [446, 15491], [423, 15799], [400, 16107], [379, 16415], [359, 16723],
    [341, 17031], [323, 17339], [306, 17647], [290, 17955], [275, 18263], [261, 18571],
    [247, 18879], [234, 19187], [222, 19495], [211, 19803], [200, 20111], [190, 20419],
    [180, 20727], [171, 21035], [162, 21343], [153, 21651], [146, 21959], [138, 22267],
    [131, 22575], [124, 22883], [118, 23191], [112, 23499],
];

/// For a model (twice the state, plus the more probable symbol) and a bin: the
/// cost, and the model afterwards.
static STEP: [[(u16, u8); 2]; 256] = {
    let mut step = [[(0, 0); 2]; 256];
    let mut i = 0;
    while i < 128 {
        let (state, mps) = (i / 2, i % 2);
        let flipped = if state == 0 { mps ^ 1 } else { mps };
        step[i][mps] = (ENTROPY[state][0], NEXT_MPS[state] * 2 + mps as u8);
        step[i][mps ^ 1] = (ENTROPY[state][1], NEXT_LPS[state] * 2 + flipped as u8);
        i += 1;
    }
    step
};

pub type Models = [u8; NUM_CONTEXTS];

pub fn start_models(init_type: usize, qp: i32) -> Models {
    init_contexts(init_type, qp).map(|m| m.state() << 1 | m.mps())
}

pub fn to_cabac(models: &Models) -> [ContextModel; NUM_CONTEXTS] {
    models.map(|m| ContextModel::new(m >> 1, m & 1))
}

/// Counts bits, in parts of [`BIT`], and adapts the models as coding does.
#[derive(Clone, Copy)]
pub struct Counter {
    pub models: Models,
    pub bits: u32,
}

impl Counter {
    pub fn new(models: Models) -> Counter {
        Counter { models, bits: 0 }
    }
}

impl Coder for Counter {
    #[inline(always)]
    fn bin(&mut self, ctx: usize, bin: bool) {
        // Any index of eight bits is a context.
        let model = &mut self.models[ctx & 255];
        let (cost, next) = STEP[*model as usize][bin as usize];
        self.bits += cost as u32;
        *model = next;
    }
    #[inline(always)]
    fn bypass(&mut self, _: u32, count: u32) {
        self.bits += count * BIT;
    }
}

/// What a bin costs for a model, in parts of [`BIT`].
#[inline(always)]
pub fn cost(model: u8, bin: bool) -> u32 {
    STEP[model as usize][bin as usize].0 as u32
}

/// Notes bins down: 32 bits with either a context and a bin, or a number of bins
/// without context.
#[derive(Default)]
pub struct Recorder {
    pub bins: Vec<u32>,
}

const PLAIN: u32 = 1 << 31;

impl Coder for Recorder {
    #[inline(always)]
    fn bin(&mut self, ctx: usize, bin: bool) {
        self.bins.push((ctx as u32) << 1 | bin as u32);
    }
    #[inline(always)]
    fn bypass(&mut self, value: u32, count: u32) {
        if count > 0 {
            self.bins.push(PLAIN | count << 16 | value);
        }
    }
}

/// Gives noted bins to another coder.
#[inline]
pub fn replay(bins: &[u32], to: &mut impl Coder) {
    for &bin in bins {
        if bin & PLAIN == 0 {
            to.bin((bin >> 1) as usize, bin & 1 != 0);
        } else {
            to.bypass(bin & 0xffff, bin >> 16 & 31);
        }
    }
}

/// How a coding block is divided into prediction blocks.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Part {
    #[default]
    Whole,
    /// Upper and lower half.
    Rows,
    /// Left and right half.
    Columns,
    Quarters,
    /// A quarter of the height, and the rest.
    Top,
    Bottom,
    Left,
    Right,
}

impl Part {
    /// Place and size of the prediction blocks for a coding block of `size`.
    pub fn blocks(self, size: usize) -> ([(usize, usize, usize, usize); 4], usize) {
        let (n, h, q) = (size, size / 2, size / 4);
        let two = |a, b| ([a, b, a, a], 2);
        match self {
            Part::Whole => ([(0, 0, n, n); 4], 1),
            Part::Rows => two((0, 0, n, h), (0, h, n, h)),
            Part::Columns => two((0, 0, h, n), (h, 0, h, n)),
            Part::Quarters => ([(0, 0, h, h), (h, 0, h, h), (0, h, h, h), (h, h, h, h)], 4),
            Part::Top => two((0, 0, n, q), (0, q, n, n - q)),
            Part::Bottom => two((0, 0, n, n - q), (0, n - q, n, q)),
            Part::Left => two((0, 0, q, n), (q, 0, n - q, n)),
            Part::Right => two((0, 0, n - q, n), (n - q, 0, q, n)),
        }
    }
}

/// A prediction block between pictures.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pu {
    pub motion: Motion,
    /// The place in the list of candidates to take the motion from.
    pub merge: Option<u8>,
    /// Otherwise, what the vectors have in addition to which predictor.
    pub mvd: [Mv; 2],
    pub mvp: [bool; 2],
}

/// A coding block, without its residual.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cu {
    pub log2: u8,
    pub skip: bool,
    pub intra: bool,
    /// Without transform and loss.
    pub bypass: bool,
    pub part: Part,
    pub qp: i8,
    /// How many of the blocks at the left and above are skipped.
    pub skip_ctx: u8,
    pub pu: [Pu; 4],
    /// Modes of the luma prediction blocks, and the most probable ones.
    pub modes: [u8; 4],
    pub likely: [[u8; 3]; 4],
    /// `intra_chroma_pred_mode`.
    pub chroma: u8,
}

impl Cu {
    /// The mode of chroma samples (8.4.3).
    pub fn chroma_mode(&self) -> u8 {
        chroma_mode(self.chroma, self.modes[0])
    }
}

pub fn chroma_mode(syntax: u8, luma: u8) -> u8 {
    match [0, 26, 10, 1].get(syntax as usize) {
        None => luma,
        Some(&mode) if mode == luma => 34,
        Some(&mode) => mode,
    }
}

// A word for each 4x4 luma samples, in the order of the quadtree: at the first
// one of a transform block, the logarithm of its side, and for each component
// whether it has coefficients and whether these are the samples themselves. The
// chroma of four 4x4 blocks belongs to the first of them.
pub const TU_LOG2: u16 = 7;
pub const TU_CODED: [u16; 3] = [1 << 3, 1 << 4, 1 << 5];
pub const TU_SKIP: [u16; 3] = [1 << 6, 1 << 7, 1 << 8];

/// What the syntax depends on besides the blocks.
#[derive(Clone, Copy, Debug)]
pub struct Rules {
    pub intra_only: bool,
    pub b_slice: bool,
    /// Logarithms of sizes.
    pub ctb: u8,
    pub min_cb: u8,
    pub max_tb: u8,
    /// How often transform blocks can be split.
    pub depth_intra: u8,
    pub depth_inter: u8,
    pub asymmetric: bool,
    pub transform_skip: bool,
    pub hide_signs: bool,
    pub bypass: bool,
    pub refs: [u8; 2],
    pub max_merge: u8,
}

/// Writes a coding block. `qp_delta` is there when the next block with
/// coefficients has to say it, and taken by it.
pub fn write_cu<C: Coder>(c: &mut C, rules: &Rules, cu: &Cu, tu: &[u16], levels: [&[i16]; 3], qp_delta: &mut Option<i32>) {
    let cells = 1usize << (2 * (cu.log2 - 2));
    let coded = cu.intra || (!cu.skip && has_any(&tu[..cells], TU_CODED[0] | TU_CODED[1] | TU_CODED[2]));
    write_block(c, rules, cu, coded);
    if coded {
        let mut tree = Tree { c, rules, cu, tu, levels, qp_delta };
        tree.node(0, cu.log2, 0, [true; 2], 0);
    }
}

/// All of a coding block before its transform tree, which it has if it is `coded`.
pub fn write_block<C: Coder>(c: &mut C, rules: &Rules, cu: &Cu, coded: bool) {
    if rules.bypass {
        c.bin(TRANSQUANT, cu.bypass);
    }
    if !rules.intra_only {
        c.bin(CU_SKIP + cu.skip_ctx as usize, cu.skip);
    }
    if cu.skip {
        merge_idx(c, cu.pu[0].merge.unwrap_or(0), rules.max_merge);
        return;
    }
    if !rules.intra_only {
        c.bin(PRED_MODE, cu.intra);
    }
    if !cu.intra || cu.log2 == rules.min_cb {
        part_mode(c, rules, cu);
    }
    if cu.intra {
        let count = if cu.part == Part::Quarters { 4 } else { 1 };
        let places: [Option<usize>; 4] = std::array::from_fn(|i| cu.likely[i].iter().position(|&m| m == cu.modes[i]));
        for place in &places[..count] {
            c.bin(PREV_INTRA_LUMA_PRED, place.is_some());
        }
        for i in 0..count {
            match places[i] {
                Some(0) => c.bypass(0, 1),
                Some(place) => c.bypass(place as u32 + 1, 2),
                None => {
                    let mut likely = cu.likely[i];
                    likely.sort_unstable();
                    let rest = likely.iter().rev().fold(cu.modes[i], |mode, &m| mode - (mode > m) as u8);
                    c.bypass(rest as u32, 5);
                }
            }
        }
        c.bin(INTRA_CHROMA_PRED, cu.chroma < 4);
        if cu.chroma < 4 {
            c.bypass(cu.chroma as u32, 2);
        }
    } else {
        let (blocks, count) = cu.part.blocks(1 << cu.log2);
        for (pu, &(_, _, w, h)) in cu.pu.iter().zip(&blocks[..count]) {
            prediction_unit(c, rules, cu, pu, w + h);
        }
        if !(cu.part == Part::Whole && cu.pu[0].merge.is_some()) {
            c.bin(RQT_ROOT_CBF, coded);
        }
    }
}

/// Whether a transform block in these cells has one of the bits.
pub fn has_any(tu: &[u16], bits: u16) -> bool {
    let mut at = 0;
    while at < tu.len() {
        if tu[at] & bits != 0 {
            return true;
        }
        at += 1 << (2 * ((tu[at] & TU_LOG2).max(2) - 2));
    }
    false
}

fn part_mode<C: Coder>(c: &mut C, rules: &Rules, cu: &Cu) {
    c.bin(PART_MODE, cu.part == Part::Whole);
    if cu.part == Part::Whole || cu.intra {
        return;
    }
    let rows = matches!(cu.part, Part::Rows | Part::Top | Part::Bottom);
    c.bin(PART_MODE + 1, rows);
    if cu.log2 == rules.min_cb {
        if !rows && cu.log2 > 3 {
            c.bin(PART_MODE + 2, cu.part == Part::Columns);
        }
    } else if rules.asymmetric {
        let even = matches!(cu.part, Part::Rows | Part::Columns);
        c.bin(PART_MODE + 3, even);
        if !even {
            c.bypass(matches!(cu.part, Part::Bottom | Part::Right) as u32, 1);
        }
    }
}

fn merge_idx<C: Coder>(c: &mut C, index: u8, max: u8) {
    if max <= 1 {
        return;
    }
    c.bin(MERGE_IDX, index > 0);
    if index > 0 {
        // As many ones as are left, and a zero unless it is the last.
        let ones = index as u32 - 1;
        let end = (index + 1 < max) as u32;
        c.bypass(((1 << ones) - 1) << end, ones + end);
    }
}

fn ref_idx<C: Coder>(c: &mut C, index: u8, count: u8) {
    for i in 0..count - 1 {
        let more = i < index;
        if i < 2 {
            c.bin(REF_IDX + i as usize, more);
        } else {
            c.bypass(more as u32, 1);
        }
        if !more {
            break;
        }
    }
}

fn prediction_unit<C: Coder>(c: &mut C, rules: &Rules, cu: &Cu, pu: &Pu, sides: usize) {
    c.bin(MERGE_FLAG, pu.merge.is_some());
    if let Some(index) = pu.merge {
        merge_idx(c, index, rules.max_merge);
        return;
    }
    let used = pu.motion.refs.map(|r| r >= 0);
    if rules.b_slice {
        if sides != 12 {
            c.bin(INTER_PRED + (rules.ctb - cu.log2) as usize, used == [true; 2]);
        }
        if used != [true; 2] {
            c.bin(INTER_PRED + 4, used[1]);
        }
    }
    for list in 0..2 {
        if used[list] {
            ref_idx(c, pu.motion.refs[list] as u8, rules.refs[list]);
            vector(c, pu.mvd[list]);
            c.bin(MVP_LX, pu.mvp[list]);
        }
    }
}

fn vector<C: Coder>(c: &mut C, delta: Mv) {
    let size = delta.map(|v| v.unsigned_abs() as u32);
    c.bin(ABS_MVD, size[0] > 0);
    c.bin(ABS_MVD, size[1] > 0);
    for size in size {
        if size > 0 {
            c.bin(ABS_MVD + 1, size > 1);
        }
    }
    for (size, delta) in size.into_iter().zip(delta) {
        if size > 1 {
            exp_golomb(c, size - 2, 1);
        }
        if size > 0 {
            c.bypass((delta < 0) as u32, 1);
        }
    }
}

/// 9.3.3.3
fn exp_golomb<C: Coder>(c: &mut C, mut value: u32, mut k: u32) {
    while value >= 1 << k {
        c.bypass(1, 1);
        value -= 1 << k;
        k += 1;
    }
    c.bypass(0, 1);
    c.bypass(value, k);
}

/// Bits of the difference of a vector, without its context models.
#[inline(always)]
pub fn vector_bits(delta: Mv) -> u32 {
    let bits = |v: i16| match v.unsigned_abs() {
        0 => 1,
        1 => 3,
        size => 2 * (15 - size.leading_zeros()) + 4,
    };
    bits(delta[0]) + bits(delta[1])
}

fn qp_delta_syntax<C: Coder>(c: &mut C, delta: i32) {
    let size = delta.unsigned_abs();
    for i in 0..size.min(5) {
        c.bin(CU_QP_DELTA + (i > 0) as usize, true);
    }
    if size < 5 {
        c.bin(CU_QP_DELTA + (size > 0) as usize, false);
    } else {
        exp_golomb(c, size - 5, 0);
    }
    if size > 0 {
        c.bypass((delta < 0) as u32, 1);
    }
}

/// The order of coefficients for an intra mode (7.4.9.11).
pub fn scan_of(mode: u8, chroma: bool, log2: u32) -> u8 {
    match mode {
        6..=14 if log2 == 2 || (log2 == 3 && !chroma) => SCAN_VERT,
        22..=30 if log2 == 2 || (log2 == 3 && !chroma) => SCAN_HORIZ,
        _ => SCAN_DIAG,
    }
}

/// Writes the transform tree of a block (7.3.8.8).
struct Tree<'a, C> {
    c: &'a mut C,
    rules: &'a Rules,
    cu: &'a Cu,
    tu: &'a [u16],
    levels: [&'a [i16]; 3],
    qp_delta: &'a mut Option<i32>,
}

impl<C: Coder> Tree<'_, C> {
    fn node(&mut self, at: usize, log2: u8, depth: u8, above: [bool; 2], part: usize) {
        let (rules, cu) = (self.rules, self.cu);
        let split = (self.tu[at] & TU_LOG2) < log2 as u16;
        let (max, forced) = depths(rules, cu);
        if log2 <= rules.max_tb && log2 > 2 && depth < max && !(depth == 0 && forced) {
            self.c.bin(SPLIT_TRANSFORM + 5 - log2 as usize, split);
        }
        let cells = &self.tu[at..at + (1 << (2 * (log2 - 2)))];
        let mut chroma = above;
        for i in 0..2 {
            if log2 > 2 && above[i] {
                chroma[i] = has_any(cells, TU_CODED[i + 1]);
                self.c.bin(CBF_CHROMA + depth as usize, chroma[i]);
            }
        }
        if split {
            let quarter = cells.len() / 4;
            for i in 0..4 {
                let part = if depth == 0 { i } else { part };
                self.node(at + i * quarter, log2 - 1, depth + 1, chroma, part);
            }
            return;
        }
        let word = self.tu[at];
        let luma = word & TU_CODED[0] != 0;
        if cu.intra || depth > 0 || chroma != [false; 2] {
            self.c.bin(CBF_LUMA + (depth == 0) as usize, luma);
        }
        if !(luma || chroma != [false; 2]) {
            return;
        }
        if let Some(delta) = self.qp_delta.take() {
            qp_delta_syntax(self.c, delta);
        }
        if luma {
            let mode = cu.modes[if cu.part == Part::Quarters { part } else { 0 }];
            self.block(0, at, log2 as u32, word, mode);
        }
        if log2 > 2 {
            self.chroma(at, log2 as u32 - 1, word);
        } else if at % 4 == 3 {
            self.chroma(at - 3, 2, self.tu[at - 3]);
        }
    }

    fn chroma(&mut self, at: usize, log2: u32, word: u16) {
        for c in 1..3 {
            if word & TU_CODED[c] != 0 {
                self.block(c, at, log2, word, self.cu.chroma_mode());
            }
        }
    }

    fn block(&mut self, c: usize, at: usize, log2: u32, word: u16, mode: u8) {
        let scan = if self.cu.intra { scan_of(mode, c > 0, log2) } else { SCAN_DIAG };
        let levels = &self.levels[c][if c == 0 { at * 16 } else { at * 4 }..][..1 << (2 * log2)];
        let skip = (self.rules.transform_skip && !self.cu.bypass && log2 == 2).then_some(word & TU_SKIP[c] != 0);
        let hide = self.rules.hide_signs && !self.cu.bypass;
        residual(self.c, levels, log2, c, scan, skip, hide);
    }
}

/// How often the transform blocks of a coding block can be split, and whether
/// the first time is not up to the stream (7.4.9.8).
pub fn depths(rules: &Rules, cu: &Cu) -> (u8, bool) {
    if cu.intra {
        let quarters = cu.part == Part::Quarters;
        return (rules.depth_intra + quarters as u8, quarters);
    }
    (rules.depth_inter, rules.depth_inter == 0 && cu.part != Part::Whole)
}

/// `residual_coding` (7.3.8.11) of a block that has at least one level. `skip`
/// is `transform_skip_flag`, if the block has one.
pub fn residual<C: Coder>(c: &mut C, levels: &[i16], log2: u32, component: usize, scan: u8, skip: Option<bool>, hide: bool) {
    let n = 1usize << log2;
    let levels = &levels[..n * n];
    let order = scan_order(log2, scan);
    let chroma = component > 0;
    if let Some(skip) = skip {
        c.bin(TRANSFORM_SKIP + chroma as usize, skip);
    }
    // Which groups of 4x4 have a level, by column and row.
    let mut filled = [0u8; 8];
    for (y, row) in levels.chunks_exact(n).enumerate() {
        for (x, four) in row.chunks_exact(4).enumerate() {
            let four: &[i16; 4] = four.try_into().expect("four levels");
            filled[y / 4] |= ((four[0] | four[1] | four[2] | four[3]) != 0) as u8 * (1 << x);
        }
    }
    let groups = n * n / 16;
    let place = |i: usize| (order[i * 16].0 as usize / 4, order[i * 16].1 as usize / 4);
    let has = |filled: &[u8; 8], (x, y): (usize, usize)| filled[y] >> x & 1 != 0;
    let Some(last_group) = (0..groups).rev().find(|&i| has(&filled, place(i))) else { return };
    let level_at = |at: usize| levels[order[at].1 as usize * n + order[at].0 as usize];
    let last = (0..16).rev().find(|&i| level_at(last_group * 16 + i) != 0).unwrap_or(0);
    let (lx, ly) = order[last_group * 16 + last];
    last_position(c, lx as u32, ly as u32, log2, component, scan);

    let mut greater1 = 1;
    for i in (0..=last_group).rev() {
        let (gx, gy) = place(i);
        let right = gx < 7 && filled[gy] >> (gx + 1) & 1 != 0;
        let below = gy < 7 && filled[gy + 1] >> gx & 1 != 0;
        let mut implied = false;
        if i > 0 && i < last_group {
            implied = has(&filled, (gx, gy));
            c.bin(CODED_SUB_BLOCK + (right || below) as usize + 2 * chroma as usize, implied);
            if !implied {
                continue;
            }
        } else if i == 0 && !has(&filled, (0, 0)) {
            // Said to be there, with zeros.
            filled[0] |= 1;
        }
        let (map, base, first) = significance(log2, chroma, scan, i, right, below);
        let positions: &[(u8, u8); 16] = order[i * 16..][..16].try_into().expect("sixteen");
        let level = |p: usize| levels[(positions[p].1 as usize * n + positions[p].0 as usize) & (levels.len() - 1)];
        // Levels that are not zero, from the last to the first.
        let mut found = [0i16; 16];
        let mut count = 0;
        let mut ends = [0; 2];
        let mut from = 16;
        if i == last_group {
            found[0] = level(last);
            count = 1;
            ends = [last; 2];
            from = last;
        }
        for p in (1..from).rev() {
            let level = level(p);
            c.bin(base + map[p] as usize, level != 0);
            if level != 0 {
                if count == 0 {
                    ends[0] = p;
                }
                ends[1] = p;
                found[count & 15] = level;
                count += 1;
            }
        }
        if from > 0 {
            let level = level(0);
            if !(implied && count == 0) {
                c.bin(first, level != 0);
            }
            if level != 0 {
                ends = [if count == 0 { 0 } else { ends[0] }, 0];
                found[count & 15] = level;
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let set = (if i > 0 && !chroma { 2 } else { 0 }) + (i != last_group && greater1 == 0) as usize;
        greater1 = 1;
        let mut larger = None;
        for (k, level) in found[..count.min(8)].iter().enumerate() {
            let large = level.unsigned_abs() > 1;
            c.bin(GT1 + 16 * chroma as usize + 4 * set + greater1, large);
            if large {
                greater1 = 0;
                larger = larger.or(Some(k));
            } else if greater1 > 0 && greater1 < 3 {
                greater1 += 1;
            }
        }
        if let Some(k) = larger {
            c.bin(GT2 + 4 * chroma as usize + set, found[k].unsigned_abs() > 2);
        }
        let hidden = hide && ends[0] - ends[1] > 3;
        let told = count - hidden as usize;
        let signs = found[..told].iter().fold(0, |signs, &level| signs << 1 | (level < 0) as u32);
        c.bypass(signs, told as u32);
        let mut rice = 0;
        for (k, level) in found[..count].iter().enumerate() {
            let size = level.unsigned_abs() as u32;
            let base = match larger {
                _ if k >= 8 => 1,
                Some(first) if k == first => 3,
                _ => 2,
            };
            if size >= base {
                remaining(c, size - base, rice);
                if size > 3 << rice {
                    rice = (rice + 1).min(4);
                }
            }
        }
    }
}

/// Contexts of `sig_coeff_flag` in a group: offsets by position from a first
/// one, and that of the first position (9.3.4.2.5).
#[inline(always)]
pub fn significance(log2: u32, chroma: bool, scan: u8, group: usize, right: bool, below: bool) -> (&'static [u8; 16], usize, usize) {
    let row = if log2 == 2 { 0 } else { 1 + right as usize + 2 * below as usize };
    let not_first = 3 * (group > 0) as usize;
    let base = SIG_COEFF
        + match (chroma, log2) {
            (false, 2) => 0,
            (false, 3) if scan == SCAN_DIAG => 9 + not_first,
            (false, 3) => 15 + not_first,
            (false, _) => 21 + not_first,
            (true, 2) => 27,
            (true, 3) => 27 + 9,
            (true, _) => 27 + 12,
        };
    static MAP: [[u8; 80]; 3] = CTX_IDX_MAP;
    let map = MAP[scan as usize][row * 16..][..16].try_into().expect("sixteen");
    let first = if group == 0 { SIG_COEFF + 27 * chroma as usize } else { base + 2 };
    (map, base, first)
}

pub fn last_position<C: Coder>(c: &mut C, mut x: u32, mut y: u32, log2: u32, component: usize, scan: u8) {
    if scan == SCAN_VERT {
        std::mem::swap(&mut x, &mut y);
    }
    let mut suffixes = [(0, 0); 2];
    for (axis, at) in [x, y].into_iter().enumerate() {
        let (prefix, suffix, bits) = if at < 4 {
            (at, 0, 0)
        } else {
            let bits = 30 - at.leading_zeros();
            (2 * bits + 2 + (at >> bits & 1), at & ((1 << bits) - 1), bits)
        };
        for i in 0..prefix {
            c.bin(last_sig_ctx(component, log2, i) + axis * 18, true);
        }
        if prefix < 2 * log2 - 1 {
            c.bin(last_sig_ctx(component, log2, prefix) + axis * 18, false);
        }
        suffixes[axis] = (suffix, bits);
    }
    for (suffix, bits) in suffixes {
        c.bypass(suffix, bits);
    }
}

/// `coeff_abs_level_remaining` (9.3.3.11).
fn remaining<C: Coder>(c: &mut C, value: u32, rice: u32) {
    if value < 4 << rice {
        let ones = value >> rice;
        c.bypass((1 << (ones + 1)) - 2, ones + 1);
        c.bypass(value & ((1 << rice) - 1), rice);
        return;
    }
    let mut bits = rice;
    let mut rest = value - (3 << rice);
    while rest >= 1 << bits {
        rest -= 1 << bits;
        bits += 1;
    }
    let ones = 3 + bits - rice;
    c.bypass((1 << ones.min(16)) - 1, ones.min(16));
    c.bypass((1 << (ones - ones.min(16))) - 1, ones - ones.min(16));
    c.bypass(0, 1);
    c.bypass(rest >> (bits / 2), bits - bits / 2);
    c.bypass(rest & ((1 << (bits / 2)) - 1), bits / 2);
}

/// Bits of `coeff_abs_level_remaining`.
#[inline(always)]
pub fn remaining_bits(value: u32, rice: u32) -> u32 {
    if value < 4 << rice {
        return (value >> rice) + 1 + rice;
    }
    let bits = 31 - ((value >> rice) - 2).leading_zeros();
    2 * bits + 4 + rice
}
