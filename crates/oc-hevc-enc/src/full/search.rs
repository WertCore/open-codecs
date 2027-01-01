//! Prediction from other pictures, and the search for where from.

use oc_hevc::mc::{combine, predict_from, Combine, Position, Scratch, Target};

use super::block::{place_of, split_ctx, z, Cell, Worker, CODED, ROW};
use super::kernels::{sad, satd};
use super::motion::*;
use super::syntax::*;
use super::{Frame, Weights};
use super::quant::quantizer;
use crate::kernels::{difference, transform_and_quantize, Pixel};
use crate::video::PAD;

/// Predicts a component of a block of luma samples into `to`, whose rows are
/// [`ROW`] apart.
pub fn predict<T: Pixel>(
    f: &Frame<T>, scratch: &mut Scratch, c: usize, (x, y): (usize, usize), (w, h): (usize, usize), motion: &Motion, to: &mut [T],
) {
    let chroma = c > 0;
    let sub = chroma as usize;
    let (x, y, w, h) = (x >> sub, y >> sub, w >> sub, h >> sub);
    let (shift, mask) = if chroma { (3, 7) } else { (2, 3) };
    let mut one = |list: usize, target: Target, to: &mut [T]| {
        let mv = motion.mv[list];
        let at = Position {
            x: (x + PAD) as isize + (mv[0] >> shift) as isize,
            y: (y + PAD) as isize + (mv[1] >> shift) as isize,
            fx: (mv[0] & mask) as usize,
            fy: (mv[1] & mask) as usize,
        };
        let plane = &f.references[list][motion.refs[list] as usize].planes[c];
        let plane = (&plane.data[..], plane.stride, plane.height + 2 * PAD);
        predict_from(plane, f.depth, at, (w, h), chroma, scratch, target, to, ROW);
    };
    let used = [motion.uses(0), motion.uses(1)];
    let weights = f.weights.as_ref().filter(|weights| {
        (0..2).any(|l| used[l] && weights.of(l, motion.refs[l] as usize, c) != Weights::NEUTRAL(weights.denominator[sub]))
    });
    let Some(weights) = weights else {
        match used {
            [true, true] => {
                one(0, Target::Keep(0), to);
                one(1, Target::Average, to);
            }
            _ => one(used[1] as usize, Target::Put, to),
        }
        return;
    };
    for list in 0..2 {
        if used[list] {
            one(list, Target::Keep(list), to);
        }
    }
    let of = |l: usize| if used[l] { weights.of(l, motion.refs[l] as usize, c) } else { (0, 0) };
    let how = Combine::Explicit { weights: [of(0), of(1)], log2_denom: weights.denominator[sub] };
    combine(scratch, used, how, f.depth, w, h, to, ROW);
}

/// A block of luma samples in the picture.
#[derive(Clone, Copy)]
struct Area {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

impl Area {
    /// Keeps the block and the samples around it that filters need inside of what
    /// pictures have around them.
    fn clamp<T>(&self, f: &Frame<T>, mv: Mv) -> Mv {
        let room = PAD as i32 - 8;
        let limit = |v: i32, at: usize, size: usize, length: usize| {
            let (at, size, length) = (at as i32, size as i32, length as i32);
            v.clamp((-at - room) * 4, (length - at - size + room) * 4).clamp(-32768, 32764) as i16
        };
        [limit(mv[0] as i32, self.x, self.w, f.width), limit(mv[1] as i32, self.y, self.h, f.height)]
    }
}

/// What a search found.
#[derive(Clone, Copy)]
struct Found {
    mv: Mv,
    /// Which predictor is closer.
    near: usize,
    bits: u32,
    /// With the bits for the vector and picture.
    cost: u32,
}

/// Bits for a vector, and the better predictor.
fn rate(mv: Mv, known: &[Mv; 2]) -> (u32, usize) {
    let bits = |i: usize| vector_bits([mv[0].wrapping_sub(known[i][0]), mv[1].wrapping_sub(known[i][1])]);
    let (a, b) = (bits(0), bits(1));
    if b < a { (b + 1, 1) } else { (a + 1, 0) }
}

impl<'a, T: Pixel> Worker<'a, T> {
    /// The rough difference to a prediction.
    fn exact(&mut self, f: &Frame<'a, T>, at: Area, motion: &Motion) -> u32 {
        let (source, stride) = f.source_at(0, at.x, at.y);
        predict(f, &mut self.scratch, 0, (at.x, at.y), (at.w, at.h), motion, &mut self.other);
        satd(source, stride, &self.other, ROW, at.w, at.h)
    }

    /// Looks for a block in one picture, from some places on.
    fn search(&mut self, f: &Frame<'a, T>, at: Area, list: usize, index: usize, known: &[Mv; 2], more: &[Mv]) -> Found {
        let worth = self.worth;
        let (source, stride) = f.source_at(0, at.x, at.y);
        let plane = f.searched[list][index];
        let base = plane.at(at.x as isize, at.y as isize) as isize;
        let extra = 2 + index.min(1) as u32 * 2;
        let price = |mv: Mv| worth.rough((rate(mv, known).0 + extra) * BIT);
        let quick = self.planning || f.tools.fine == 0;
        let whole = |mv: Mv, limit: u32| {
            let price = price(mv);
            if price >= limit {
                return u32::MAX;
            }
            let from = (base + (mv[1] >> 2) as isize * plane.stride as isize + (mv[0] >> 2) as isize) as usize;
            // Every second row of large blocks tells enough.
            let skip = if at.h >= 32 && quick { 2 } else { 1 };
            let sum = sad(source, stride * skip, &plane.data[from..], plane.stride * skip, at.w, at.h / skip, (limit - price) / skip as u32);
            (sum * skip as u32).saturating_add(price)
        };
        let round = |mv: Mv| at.clamp(f, mv.map(|v| v.saturating_add(1) & !3));
        let mut best = (round(known[0]), u32::MAX);
        best.1 = whole(best.0, u32::MAX);
        let mut tried = best.0;
        for &mv in [known[1], [0; 2]].iter().chain(more) {
            let mv = round(mv);
            if mv != best.0 && mv != tried {
                let cost = whole(mv, best.1);
                tried = mv;
                if cost < best.1 {
                    best = (mv, cost);
                }
            }
        }
        let step = |best: &mut (Mv, u32), steps: &[[i32; 2]], by: i32| {
            let center = best.0;
            for [dx, dy] in steps {
                let to = [center[0] as i32 + dx * by, center[1] as i32 + dy * by];
                let mv = at.clamp(f, to.map(|v| v.clamp(-32768, 32764) as i16));
                let cost = whole(mv, best.1);
                if cost < best.1 {
                    *best = (mv, cost);
                }
            }
            best.0 != center
        };
        const CROSS: [[i32; 2]; 4] = [[1, 0], [-1, 0], [0, 1], [0, -1]];
        const SQUARE: [[i32; 2]; 8] = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]];
        const HEXAGON: [[i32; 2]; 6] = [[2, 0], [-2, 0], [1, 2], [-1, 2], [1, -2], [-1, -2]];
        let samples = (at.w * at.h) as u32 * (1 << (f.depth - 8));
        if quick {
            // Downhill from there. Larger blocks, neighbours and the look ahead
            // give good places to start from.
            for _ in 0..8 {
                if !step(&mut best, &CROSS, 4) {
                    break;
                }
            }
        } else {
            // Far away only if what is near is not good.
            if best.1 > samples * 2 {
                let mut reach = f.tools.reach;
                while reach >= 4 {
                    step(&mut best, &SQUARE, reach * 4);
                    reach /= 2;
                }
            }
            for _ in 0..16 {
                if !step(&mut best, &HEXAGON, 4) {
                    break;
                }
            }
            step(&mut best, if f.tools.fine > 1 { &SQUARE } else { &CROSS }, 4);
        }

        // Between samples.
        let motion = |mv: Mv| Motion::one(list, index as i8, mv);
        if quick {
            return self.estimate(f, at, known, best, extra, &whole, &motion, (list, index));
        }
        let mut fine = (best.0, self.exact(f, at, &motion(best.0)) + price(best.0));
        let around: &[[i32; 2]] = if f.tools.fine > 1 { &SQUARE } else { &CROSS };
        for by in [2, 1] {
            for _ in 0..f.tools.fine.max(1) {
                let center = fine.0;
                for [dx, dy] in around {
                    let to = [center[0] as i32 + dx * by, center[1] as i32 + dy * by];
                    let mv = at.clamp(f, to.map(|v| v.clamp(-32768, 32767) as i16));
                    let price = price(mv);
                    if price < fine.1 {
                        let cost = self.exact(f, at, &motion(mv)) + price;
                        if cost < fine.1 {
                            fine = (mv, cost);
                        }
                    }
                }
                if fine.0 == center {
                    break;
                }
            }
        }
        let (bits, near) = rate(fine.0, known);
        Found { mv: fine.0, near, bits: bits + extra, cost: fine.1 }
    }

    /// Takes the place between samples where a parabola through the differences
    /// around the best whole one is lowest, and the better ones next to it.
    #[allow(clippy::too_many_arguments)]
    fn estimate(
        &mut self, f: &Frame<'a, T>, at: Area, known: &[Mv; 2], best: (Mv, u32), extra: u32, whole: &dyn Fn(Mv, u32) -> u32,
        motion: &dyn Fn(Mv) -> Motion, (list, index): (usize, usize),
    ) -> Found {
        let worth = self.worth;
        let price = |mv: Mv| worth.rough((rate(mv, known).0 + extra) * BIT);
        let [mx, my] = best.0;
        let middle = (best.1 - price(best.0)) as f32;
        let side = |dx: i16, dy: i16| {
            let mv = at.clamp(f, [mx.saturating_add(dx), my.saturating_add(dy)]);
            (whole(mv, u32::MAX) - price(mv)) as f32
        };
        let quarters = |a: f32, b: f32| {
            let bend = a + b - 2.0 * middle;
            if bend <= 0.0 { 0 } else { (2.0 * (a - b) / bend).round().clamp(-3.0, 3.0) as i16 }
        };
        let offset = [quarters(side(-4, 0), side(4, 0)), quarters(side(0, -4), side(0, 4))];
        let guess = at.clamp(f, [mx.saturating_add(offset[0]), my.saturating_add(offset[1])]);
        let mut fine = (best.0, self.exact(f, at, &motion(best.0)) + price(best.0));
        let mut tried = |worker: &mut Self, mv: Mv, fine: &mut (Mv, u32)| {
            let price = price(mv);
            if mv != best.0 && price < fine.1 {
                let cost = worker.exact(f, at, &motion(mv)) + price;
                if cost < fine.1 {
                    *fine = (mv, cost);
                }
            }
        };
        tried(self, guess, &mut fine);
        // What the block that this one is a part of has.
        let hint = self.hints[list][index];
        if (0..2).all(|i| (hint[i] as i32 - best.0[i] as i32).abs() < 4) && hint != guess {
            tried(self, at.clamp(f, hint), &mut fine);
        }
        // A step to each side.
        let center = fine.0;
        let steps = [[1, 0], [-1, 0], [0, 1], [0, -1]];
        for [dx, dy] in steps.into_iter().take(if f.tools.around { 4 } else { 0 }) {
            let mv = at.clamp(f, [center[0].saturating_add(dx), center[1].saturating_add(dy)]);
            tried(self, mv, &mut fine);
        }
        let (bits, near) = rate(fine.0, known);
        Found { mv: fine.0, near, bits: bits + extra, cost: fine.1 }
    }

    /// The best motion for a prediction block, without merging, and its cost.
    fn motion(&mut self, f: &Frame<'a, T>, at: Area, place: &Place, whole: bool) -> (Pu, u32) {
        let mut best = [(Found { mv: [0; 2], near: 0, bits: 0, cost: u32::MAX }, 0, [[0; 2]; 2]); 2];
        for list in 0..1 + f.rules.b_slice as usize {
            for index in 0..if self.planning { 1 } else { f.lists.count[list] } {
                let known = predictors(&self.near, &f.lists, &f.temporal, place, list, index);
                let more = [self.hints[list][index], f.hint(list, index, at.x + at.w / 2, at.y + at.h / 2)];
                let found = self.search(f, at, list, index, &known, &more);
                if whole {
                    self.hints[list][index] = found.mv;
                }
                if found.cost < best[list].0.cost {
                    best[list] = (found, index, known);
                }
            }
        }
        let pu = |list: usize| {
            let (found, index, known) = &best[list];
            let mut pu = Pu { motion: Motion::one(list, *index as i8, found.mv), ..Pu::default() };
            let from = known[found.near];
            pu.mvd[list] = [found.mv[0].wrapping_sub(from[0]), found.mv[1].wrapping_sub(from[1])];
            pu.mvp[list] = found.near == 1;
            pu
        };
        let one = (best[1].0.cost < best[0].0.cost) as usize;
        let mut result = (pu(one), best[one].0.cost);
        if f.rules.b_slice && at.w + at.h > 12 && f.tools.both {
            let worth = self.worth;
            let (a, b) = (best[0], best[1]);
            let mut motion = Motion { mv: [a.0.mv, b.0.mv], refs: [a.1 as i8, b.1 as i8] };
            let bits = |m: &Motion| rate(m.mv[0], &a.2).0 + rate(m.mv[1], &b.2).0 + 1 + (a.1.min(1) + b.1.min(1)) as u32 * 2;
            let price = |m: &Motion| worth.rough(bits(m) * BIT);
            let mut cost = self.exact(f, at, &motion) + price(&motion);
            if cost < result.1 + result.1 / 8 {
                for _ in 0..if self.planning { 0 } else { f.tools.both_rounds } {
                    let before = motion;
                    for list in 0..2 {
                        for [dx, dy] in [[1, 0], [-1, 0], [0, 1], [0, -1]] {
                            let mut other = before;
                            other.mv[list] = motion.mv[list];
                            other.mv[1 - list] = motion.mv[1 - list];
                            let to = [other.mv[list][0].saturating_add(dx), other.mv[list][1].saturating_add(dy)];
                            other.mv[list] = at.clamp(f, to);
                            let new = self.exact(f, at, &other) + price(&other);
                            if new < cost {
                                (cost, motion) = (new, other);
                            }
                        }
                    }
                    if motion == before {
                        break;
                    }
                }
            }
            if cost < result.1 {
                let mut pu = Pu { motion, ..Pu::default() };
                for (list, known) in [a.2, b.2].iter().enumerate() {
                    let near = rate(motion.mv[list], known).1;
                    let from = known[near];
                    pu.mvd[list] = [motion.mv[list][0].wrapping_sub(from[0]), motion.mv[list][1].wrapping_sub(from[1])];
                    pu.mvp[list] = near == 1;
                }
                result = (pu, cost);
            }
        }
        result
    }

    /// Candidates for merging by what they cost roughly, best first. Each once.
    fn ranked(&mut self, f: &Frame<'a, T>, at: Area, place: &Place) -> ([(u32, u8, Motion); 5], usize) {
        let max = f.rules.max_merge as usize;
        let list = merge_list(&self.near, &f.lists, &f.temporal, place, f.parallel, max);
        let mut ranked = [(u32::MAX, 0, Motion::NONE); 5];
        let mut count = 0;
        for (index, motion) in list[..max.min(f.tools.merges)].iter().enumerate() {
            if list[..index].contains(motion) {
                continue;
            }
            let bits = if max > 1 { (index + (index + 1 < max) as usize) as u32 } else { 0 };
            let cost = self.exact(f, at, motion) + self.worth.rough(bits * BIT);
            let to = ranked[..count].partition_point(|r| r.0 <= cost);
            ranked.copy_within(to..count, to + 1);
            ranked[to] = (cost, index as u8, *motion);
            count += 1;
        }
        (ranked, count)
    }

    /// Tries all ways to code a block of a picture that refers to others. Whether
    /// dividing it may be better.
    pub fn inter(&mut self, f: &Frame<'a, T>, x: usize, y: usize, log2: u8) -> bool {
        let size = 1usize << log2;
        let tools = f.tools;
        let at = Area { x: self.near.x + x, y: self.near.y + y, w: size, h: size };
        self.near.fill(x, y, size, size, Cell::default());
        let place = place_of(&self.near, x, y, size, Part::Whole, 0, (0, 0, size, size));
        let bypass = f.rules.bypass;
        let (ranked, count) = self.ranked(f, at, &place);
        for &(_, index, motion) in &ranked[..tools.merge_tries.min(count)] {
            let mut cu = Cu { log2, bypass, ..Cu::default() };
            cu.pu[0] = Pu { motion, merge: Some(index), ..Pu::default() };
            self.try_inter(f, x, y, cu, false);
        }
        if tools.early_skip && self.best(log2).0.skip {
            return false;
        }
        let (pu, rough) = self.motion(f, at, &place, true);
        let mut limit = rough.min(ranked[0].0);
        if rough < ranked[0].0 + ranked[0].0 / 16 {
            let mut cu = Cu { log2, bypass, ..Cu::default() };
            cu.pu[0] = pu;
            self.try_inter(f, x, y, cu, false);
        }
        let skip = self.best(log2).0.skip;
        if !(skip && tools.stop_at_skip) {
            limit = self.divided(f, x, y, log2, at, limit);
        }
        if !skip && f.tools.intra_between {
            self.intra(f, x, y, log2, false, limit + limit / 8);
            if log2 == f.rules.min_cb && f.tools.quarters && self.best(log2).0.intra {
                self.intra(f, x, y, log2, true, u32::MAX);
            }
        }
        !(tools.stop_at_skip && self.best(log2).0.skip)
    }

    /// Tries two prediction blocks. The lowest rough cost.
    fn divided(&mut self, f: &Frame<'a, T>, x: usize, y: usize, log2: u8, at: Area, limit: u32) -> u32 {
        let tools = f.tools;
        if !tools.halves {
            return limit;
        }
        let size = 1usize << log2;
        let mut lowest = limit;
        let mut best_half = (u32::MAX, Part::Rows);
        let mut all = vec![Part::Rows, Part::Columns];
        let mut i = 0;
        while i < all.len() {
            let part = all[i];
            i += 1;
            self.near.fill(x, y, size, size, Cell::default());
            let mut cu = Cu { log2, part, bypass: f.rules.bypass, ..Cu::default() };
            let (blocks, _) = part.blocks(size);
            let mut sum = self.worth.rough(2 * BIT);
            for (index, &(bx, by, w, h)) in blocks[..2].iter().enumerate() {
                let here = Area { x: at.x + bx, y: at.y + by, w, h };
                let place = place_of(&self.near, x, y, size, part, index, (bx, by, w, h));
                let (ranked, _) = self.ranked(f, here, &place);
                let (mut pu, mut cost) = self.motion(f, here, &place, false);
                if ranked[0].0 <= cost {
                    pu = Pu { motion: ranked[0].2, merge: Some(ranked[0].1), ..Pu::default() };
                    cost = ranked[0].0;
                }
                sum += cost;
                cu.pu[index] = pu;
                self.near.fill(x + bx, y + by, w, h, Cell { motion: pu.motion, flags: CODED, ..Cell::default() });
                if sum > limit + limit / 16 {
                    break;
                }
            }
            let same = cu.pu[0].motion == cu.pu[1].motion;
            if sum <= limit + limit / 16 && !same {
                self.try_inter(f, x, y, cu, false);
            }
            lowest = lowest.min(sum);
            if sum < best_half.0 && i <= 2 {
                best_half = (sum, part);
            }
            if i == 2 && tools.asymmetric && f.rules.asymmetric && log2 > f.rules.min_cb && best_half.0 < limit + limit / 16 {
                match best_half.1 {
                    Part::Rows => all.extend([Part::Top, Part::Bottom]),
                    _ => all.extend([Part::Left, Part::Right]),
                }
            }
        }
        lowest
    }

    /// Codes a coding tree block quickly: first the division and the motion by rough
    /// costs alone, then each block in one way.
    pub fn quick(&mut self, f: &Frame<'a, T>) {
        let planned = self.sketch(f);
        self.carry_out(f, &planned, 0, 0, f.rules.ctb, &mut false);
    }

    /// Divides a coding tree block by rough costs, and finds motion for its parts.
    pub fn sketch(&mut self, f: &Frame<'a, T>) -> [Cu; 64] {
        self.planning = true;
        self.plan(f, 0, 0, f.rules.ctb);
        self.planning = false;
        self.near.fill(0, 0, self.near.size, self.near.size, Cell::default());
        self.cus
    }

    /// Decides on the division of a part of the quadtree, and on the motion. The
    /// rough cost.
    fn plan(&mut self, f: &Frame<'a, T>, x: usize, y: usize, log2: u8) -> u32 {
        let size = 1usize << log2;
        let at = Area { x: self.near.x + x, y: self.near.y + y, w: size, h: size };
        let fits = at.x + size <= f.width && at.y + size <= f.height;
        if log2 >= f.qp_block {
            self.worth = f.worth_at(at.x, at.y, size);
        }
        let worth = self.worth;
        let mut whole = u32::MAX;
        let mut cu = Cu { log2, ..Cu::default() };
        if fits {
            let place = place_of(&self.near, x, y, size, Part::Whole, 0, (0, 0, size, size));
            let (ranked, _) = self.ranked(f, at, &place);
            whole = ranked[0].0;
            cu.pu[0] = Pu { motion: ranked[0].2, merge: Some(ranked[0].1), ..Pu::default() };
            // Nothing is left to code of it then.
            let step = 2f32.powf((worth.scaled[0] - 4) as f32 / 6.0);
            if whole as f32 <= (size * size) as f32 * step * 0.5 && self.vanishes(f, at, &ranked[0].2) {
                cu.skip = true;
                self.decided(f, x, y, &cu);
                return whole;
            }
            let still = (size * size) as u64 * worth.differences * f.tools.still >> 16;
            if whole as u64 > still {
                let (pu, cost) = self.motion(f, at, &place, true);
                if cost < whole {
                    whole = cost;
                    cu.pu[0] = pu;
                }
            }
            if log2 <= f.rules.min_cb || whole as u64 <= still * 2 || (log2 == 4 && (whole as u64) < still * f.tools.small) {
                self.decided(f, x, y, &cu);
                return whole;
            }
        }
        self.near.fill(x, y, size, size, Cell::default());
        let mut sum = worth.rough(4 * BIT);
        let half = size / 2;
        let hints = self.hints;
        for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
            if at.x + dx < f.width && at.y + dy < f.height {
                sum += self.plan(f, x + dx, y + dy, log2 - 1);
                self.hints = hints;
                if sum >= whole {
                    break;
                }
            }
        }
        self.worth = worth;
        if sum >= whole {
            self.decided(f, x, y, &cu);
            return whole;
        }
        sum
    }

    /// Whether quantisation leaves nothing of the difference to a prediction.
    fn vanishes(&mut self, f: &Frame<'a, T>, at: Area, motion: &Motion) -> bool {
        for c in 0..3 {
            let sub = (c > 0) as usize;
            let (size, n) = (at.w >> sub, (at.w >> sub).min(32));
            let (source, stride) = f.source_at(c, at.x >> sub, at.y >> sub);
            predict(f, &mut self.scratch, c, (at.x, at.y), (at.w, at.h), motion, &mut self.prediction[c]);
            for y in (0..size).step_by(n) {
                for x in (0..size).step_by(n) {
                    let (from, made) = (&source[y * stride + x..], &self.prediction[c][y * ROW + x..]);
                    let sum = difference(from, stride, made, ROW, n, &mut self.buffers.residual);
                    if f.rules.bypass && sum != 0 {
                        return false;
                    }
                    let by = quantizer(self.worth.scaled[c], f.depth, n.trailing_zeros());
                    if transform_and_quantize(&self.buffers.residual, n, f.depth, sum, by, &mut self.buffers.other) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn decided(&mut self, f: &Frame<'a, T>, x: usize, y: usize, cu: &Cu) {
        self.cus[z(x, y) / 4] = *cu;
        let size = 1usize << cu.log2;
        let cell = Cell { motion: cu.pu[0].motion, flags: CODED, depth: f.rules.ctb - cu.log2, ..Cell::default() };
        self.near.fill(x, y, size, size, cell);
    }

    fn carry_out(&mut self, f: &Frame<'a, T>, planned: &[Cu; 64], x: usize, y: usize, log2: u8, changed: &mut bool) {
        let size = 1usize << log2;
        let (px, py) = (self.near.x + x, self.near.y + y);
        if px >= f.width || py >= f.height {
            return;
        }
        if log2 >= f.qp_block {
            self.worth = f.worth_at(px, py, size);
        }
        let worth = self.worth;
        let fits = px + size <= f.width && py + size <= f.height;
        let cu = planned[z(x, y) / 4];
        let split = !fits || cu.log2 < log2;
        if fits && log2 > f.rules.min_cb {
            let mut counter = Counter::new(self.models);
            counter.bin(split_ctx(&self.near, x, y, f.rules.ctb - log2), split);
            self.models = counter.models;
        }
        if split {
            let half = size / 2;
            for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                self.carry_out(f, planned, x + dx, y + dy, log2 - 1, changed);
                self.worth = worth;
            }
            return;
        }
        self.forget_best(log2);
        if cu.skip && !*changed {
            self.skip(f, x, y, cu);
            self.commit(f, x, y, log2);
            return;
        }
        let mut cu = Cu { skip: false, bypass: f.rules.bypass, ..cu };
        if *changed {
            cu.pu[0] = self.tell(f, x, y, size, &cu.pu[0].motion);
        }
        self.try_inter(f, x, y, cu, false);
        let (best, _) = self.best(log2);
        if !best.skip && self.other_is_far(f, px, py, size) {
            self.intra(f, x, y, log2, false, u32::MAX);
            *changed |= self.best(log2).0.intra;
        }
        self.commit(f, x, y, log2);
    }

    /// How to tell the motion of a block with what is around it now.
    fn tell(&self, f: &Frame<'a, T>, x: usize, y: usize, size: usize, motion: &Motion) -> Pu {
        let place = place_of(&self.near, x, y, size, Part::Whole, 0, (0, 0, size, size));
        let max = f.rules.max_merge as usize;
        let list = merge_list(&self.near, &f.lists, &f.temporal, &place, f.parallel, max);
        let merge = list[..max].iter().position(|known| known == motion).map(|i| i as u8);
        let mut pu = Pu { motion: *motion, merge, ..Pu::default() };
        for list in (0..2).filter(|&l| merge.is_none() && motion.uses(l)) {
            let known = predictors(&self.near, &f.lists, &f.temporal, &place, list, motion.refs[list] as usize);
            let near = rate(motion.mv[list], &known).1;
            let from = known[near];
            pu.mvd[list] = [motion.mv[list][0].wrapping_sub(from[0]), motion.mv[list][1].wrapping_sub(from[1])];
            pu.mvp[list] = near == 1;
        }
        pu
    }

    /// Whether the prediction in `prediction` is so bad that one from around the
    /// block may be better.
    fn other_is_far(&self, f: &Frame<'a, T>, px: usize, py: usize, size: usize) -> bool {
        let (source, stride) = f.source_at(0, px, py);
        let here = satd(source, stride, &self.prediction[0], ROW, size, size) as u64;
        let across = f.width.div_ceil(16);
        let (mut intra, mut count) = (0u64, 0);
        for by in py / 16..(py + size).div_ceil(16) {
            for bx in px / 16..(px + size).div_ceil(16) {
                intra += f.intra_costs[by * across + bx] as u64;
                count += 1;
            }
        }
        // Costs of blocks of 8x8 in half the size: about half as much for a sample.
        here * 64 * count * 2 > intra * (size * size) as u64
    }
}
