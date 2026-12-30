//! Motion vector prediction (section 7.10): the list of candidate vectors of
//! a block and the contexts that go with it, and the samples for a local
//! warp.

use std::ops::Deref;

use crate::constants::*;
use crate::frame::{GM_IDENTITY, GM_TRANSLATION};
use crate::frame_data::{project_mv, FrameData, Projected};
use crate::geom::*;
use crate::parse::{Current, Info, TileParser};
use crate::syntax::{Mv, Params};
use crate::warp::{self, Sample};

#[derive(Default)]
pub struct MvStack {
    pub mvs: [[Mv; 2]; MAX_REF_MV_STACK_SIZE],
    weights: [i32; MAX_REF_MV_STACK_SIZE],
    pub found: usize,
    pub global: [Mv; 2],
    pub new_mv_ctx: usize,
    pub ref_mv_ctx: usize,
    pub zero_mv_ctx: usize,
    pub drl_ctx: [usize; MAX_REF_MV_STACK_SIZE],
}

/// `lower_mv_precision()`.
fn lower_precision(params: &Params, mv: Mv) -> Mv {
    if params.hdr.allow_high_precision_mv {
        return mv;
    }
    let lower = |v: i16| {
        let v = v as i32;
        let magnitude = if params.hdr.force_integer_mv {
            (v.abs() + 3) >> 3 << 3
        } else {
            v.abs() & !1
        };
        if v > 0 {
            magnitude
        } else {
            -magnitude
        }
    };
    Mv::new(lower(mv.y), lower(mv.x))
}

/// `setup_global_mv()`.
fn global_mv(params: &Params, block: &Current, reference: u8) -> Mv {
    let kind = params.hdr.gm_type[reference as usize];
    if reference == INTRA_FRAME || kind == GM_IDENTITY {
        return Mv::default();
    }
    let gm = params.hdr.gm_params[reference as usize].map(i64::from);
    let (y, x) = if kind == GM_TRANSLATION {
        (
            gm[0] >> (WARPEDMODEL_PREC_BITS - 3),
            gm[1] >> (WARPEDMODEL_PREC_BITS - 3),
        )
    } else {
        let one = 1 << WARPEDMODEL_PREC_BITS;
        let x = (block.col * 4 + block_w(block.size) / 2) as i64 - 1;
        let y = (block.row * 4 + block_h(block.size) / 2) as i64 - 1;
        let xc = (gm[2] - one) * x + gm[3] * y + gm[0];
        let yc = gm[4] * x + (gm[5] - one) * y + gm[1];
        if params.hdr.allow_high_precision_mv {
            let round = |v| warp::round2_signed(v, WARPEDMODEL_PREC_BITS - 3);
            (round(yc), round(xc))
        } else {
            let round = |v| warp::round2_signed(v, WARPEDMODEL_PREC_BITS - 2) * 2;
            (round(yc), round(xc))
        }
    };
    let clamp = |v: i64| v.clamp(i16::MIN as i64, i16::MAX as i64) as i32;
    lower_precision(params, Mv::new(clamp(y), clamp(x)))
}

fn is_new(mode: u8) -> bool {
    matches!(
        mode as usize,
        NEWMV | NEW_NEWMV | NEAR_NEWMV | NEW_NEARMV | NEAREST_NEWMV | NEW_NEARESTMV
    )
}

/// What a scan found, besides the vectors.
#[derive(Default)]
struct Matches {
    any: bool,
    new: bool,
}

/// The search in progress.
struct Search<'a> {
    params: &'a Params,
    refs: [u8; 2],
    compound: bool,
    stack: MvStack,
    /// Where the last vectors went, past the end if there was no room.
    last: usize,
    /// The cell of the motion field that they came from.
    from: Projected,
}

impl Search<'_> {
    #[inline]
    fn push(&mut self, mvs: [Mv; 2], weight: i32) {
        let stack = &mut self.stack;
        for i in 0..stack.found {
            if stack.mvs[i] == mvs {
                stack.weights[i] += weight;
                self.last = i;
                return;
            }
        }
        self.last = stack.found;
        if stack.found < MAX_REF_MV_STACK_SIZE {
            stack.mvs[stack.found] = mvs;
            stack.weights[stack.found] = weight;
            stack.found += 1;
        }
    }

    /// `add_ref_mv_candidate()`. Vectors of single prediction leave the
    /// second one of a pair at zero.
    #[inline]
    fn candidate(&mut self, info: &Info, weight: i32, matches: &mut Matches) {
        if !info.inter {
            return;
        }
        let warped = |r: u8| self.params.hdr.gm_type[r as usize] > GM_TRANSLATION;
        if self.compound {
            if info.refs != self.refs {
                return;
            }
            let mut mvs = info.mv;
            if info.y_mode as usize == GLOBAL_GLOBALMV {
                for list in 0..2 {
                    if warped(self.refs[list]) {
                        mvs[list] = self.stack.global[list];
                    }
                }
            }
            let mvs = mvs.map(|mv| lower_precision(self.params, mv));
            matches.any = true;
            matches.new |= is_new(info.y_mode);
            self.push(mvs, weight);
            return;
        }
        for list in 0..2 {
            if info.refs[list] != self.refs[0] {
                continue;
            }
            let global = matches!(info.y_mode as usize, GLOBALMV | GLOBAL_GLOBALMV)
                && warped(self.refs[0])
                && bw4(info.size as usize).min(bh4(info.size as usize)) >= 2;
            let mv = if global {
                self.stack.global[0]
            } else {
                info.mv[list]
            };
            matches.any = true;
            matches.new |= is_new(info.y_mode);
            self.push([lower_precision(self.params, mv), Mv::default()], weight);
        }
    }
}

fn sort(stack: &mut MvStack, start: usize, mut end: usize) {
    while end > start {
        let mut last = start;
        for i in start + 1..end {
            if stack.weights[i - 1] < stack.weights[i] {
                stack.weights.swap(i - 1, i);
                stack.mvs.swap(i - 1, i);
                last = i;
            }
        }
        end = last;
    }
}

impl<D: Deref<Target = [u8]> + Copy> TileParser<D> {
    fn scan_row(&self, search: &mut Search, block: &Current, delta: i32, matches: &mut Matches) {
        let w4 = block.w4;
        let end = w4.min(self.frame_cols - block.col).min(16);
        let far = delta < -1;
        let (mut row, mut col) = (block.row as i32 + delta, block.col);
        if far {
            row += (block.row & 1) as i32;
            col += 1 - (block.col & 1);
        }
        if row < self.row_start as i32 {
            return;
        }
        let least = if w4 >= 16 {
            4
        } else if far {
            2
        } else {
            1
        };
        let mut i = 0;
        while i < end && col + i < self.col_end {
            let info = self.info(row as usize, col + i);
            let len = w4.min(bw4(info.size as usize)).max(least);
            search.candidate(info, 2 * len as i32, matches);
            i += len;
        }
    }

    fn scan_col(&self, search: &mut Search, block: &Current, delta: i32, matches: &mut Matches) {
        let h4 = block.h4;
        let end = h4.min(self.frame_rows - block.row).min(16);
        let far = delta < -1;
        let (mut row, mut col) = (block.row, block.col as i32 + delta);
        if far {
            row += 1 - (block.row & 1);
            col += (block.col & 1) as i32;
        }
        if col < self.col_start as i32 {
            return;
        }
        let least = if h4 >= 16 {
            4
        } else if far {
            2
        } else {
            1
        };
        let mut i = 0;
        while i < end && row + i < self.row_end {
            let info = self.info(row + i, col as usize);
            let len = h4.min(bh4(info.size as usize)).max(least);
            search.candidate(info, 2 * len as i32, matches);
            i += len;
        }
    }

    fn scan_point(&self, search: &mut Search, row: i32, col: i32, matches: &mut Matches) {
        if self.is_inside(row, col) {
            search.candidate(self.info(row as usize, col as usize), 4, matches);
        }
    }

    /// Temporal scan process (section 7.10.2.5).
    fn scan_field(&self, search: &mut Search, frame: &FrameData, block: &Current) {
        let (w4, h4) = (block.w4, block.h4);
        let step = |size: usize| if size >= 16 { 4 } else { 2 };
        for row in (0..h4.min(16)).step_by(step(h4)) {
            for col in (0..w4.min(16)).step_by(step(w4)) {
                self.field_sample(search, frame, block, row as i32, col as i32);
            }
        }
        if (2..16).contains(&h4) && (2..16).contains(&w4) {
            let (w4, h4) = (w4 as i32, h4 as i32);
            for (row, col) in [(h4, -2), (h4, w4), (h4 - 2, w4)] {
                let inside = |at: usize, delta: i32| (0..16).contains(&((at & 15) as i32 + delta));
                if inside(block.row, row) && inside(block.col, col) {
                    self.field_sample(search, frame, block, row, col);
                }
            }
        }
    }

    /// Temporal sample process (section 7.10.2.6).
    fn field_sample(
        &self,
        search: &mut Search,
        frame: &FrameData,
        block: &Current,
        row: i32,
        col: i32,
    ) {
        let own = row == 0 && col == 0;
        let (row, col) = ((block.row as i32 + row) | 1, (block.col as i32 + col) | 1);
        if !self.is_inside(row, col) {
            return;
        }
        if own {
            search.stack.zero_mv_ctx = 1;
        }
        let (row, col) = (row as usize >> 1, col as usize >> 1);
        // SAFETY: the motion field is complete before any tile is parsed.
        let from = unsafe { frame.field.row(row, col..col + 1) }[0];
        if from.distance == 0 {
            return;
        }
        // Most cells of a block have the same motion as the one before.
        if from == search.from {
            if let Some(weight) = search.stack.weights.get_mut(search.last) {
                *weight += 2;
            }
            return;
        }
        search.from = from;
        let mut mvs = [Mv::default(); 2];
        let mut close = true;
        for list in 0..1 + search.compound as usize {
            let distance = frame.params.distance[search.refs[list] as usize];
            let mv = project_mv(from.mv, distance, from.distance as i32);
            mvs[list] = lower_precision(frame.params, mv);
            let global = search.stack.global[list];
            close &= (mvs[list].y as i32 - global.y as i32).abs() < 16
                && (mvs[list].x as i32 - global.x as i32).abs() < 16;
        }
        if own {
            search.stack.zero_mv_ctx = !close as usize;
        }
        search.push(mvs, 2);
    }

    /// The blocks above and then those to the left that the extra search
    /// process (section 7.10.2.12) looks at.
    fn extra_candidates(&self, block: &Current, mut visit: impl FnMut(&Info) -> bool) {
        let w4 = block.w4.min(16).min(self.frame_cols - block.col);
        let h4 = block.h4.min(16).min(self.frame_rows - block.row);
        let size = w4.min(h4);
        let mut i = 0;
        while i < size && block.has_above {
            let info = self.info(block.row - 1, block.col + i);
            if !visit(info) {
                return;
            }
            i += bw4(info.size as usize);
        }
        i = 0;
        while i < size && block.has_left {
            let info = self.info(block.row + i, block.col - 1);
            if !visit(info) {
                return;
            }
            i += bh4(info.size as usize);
        }
    }

    fn extra_search(&self, search: &mut Search, block: &Current) {
        let bias = &search.params.sign_bias;
        let refs = search.refs;
        let inter = |r: u8| r != INTRA_FRAME && r != NONE_REF_FRAME;
        let towards = |mv: Mv, from: u8, to: u8| {
            if bias[from as usize] != bias[to as usize] {
                Mv::new(-(mv.y as i32), -(mv.x as i32))
            } else {
                mv
            }
        };
        let stack = &mut search.stack;
        if !search.compound {
            self.extra_candidates(block, |info| {
                if stack.found >= 2 {
                    return false;
                }
                for list in 0..2 {
                    if inter(info.refs[list]) {
                        let mv = towards(info.mv[list], info.refs[list], refs[0]);
                        if !stack.mvs[..stack.found].iter().any(|m| m[0] == mv) {
                            stack.mvs[stack.found][0] = mv;
                            stack.weights[stack.found] = 2;
                            stack.found += 1;
                        }
                    }
                }
                true
            });
            for i in stack.found..2 {
                stack.mvs[i][0] = stack.global[0];
            }
            return;
        }
        // Up to two vectors each with the same and with another reference.
        let mut same = [[Mv::default(); 2]; 2];
        let mut other = [[Mv::default(); 2]; 2];
        let (mut same_count, mut other_count) = ([0; 2], [0; 2]);
        self.extra_candidates(block, |info| {
            for from in 0..2 {
                if !inter(info.refs[from]) {
                    continue;
                }
                for list in 0..2 {
                    if info.refs[from] == refs[list] && same_count[list] < 2 {
                        same[list][same_count[list]] = info.mv[from];
                        same_count[list] += 1;
                    } else if other_count[list] < 2 {
                        other[list][other_count[list]] =
                            towards(info.mv[from], info.refs[from], refs[list]);
                        other_count[list] += 1;
                    }
                }
            }
            true
        });
        let mut combined = [stack.global; 2];
        for list in 0..2 {
            let found = same[list][..same_count[list]]
                .iter()
                .chain(&other[list][..other_count[list]]);
            for (pair, &mv) in combined.iter_mut().zip(found) {
                pair[list] = mv;
            }
        }
        if stack.found == 1 {
            stack.mvs[1] = combined[(combined[0] == stack.mvs[0]) as usize];
        } else {
            stack.mvs[..2].copy_from_slice(&combined);
        }
        stack.weights[stack.found..2].fill(2);
        stack.found = 2;
    }

    /// `find_mv_stack()` for the references of `block`.
    pub fn mv_stack(&self, frame: &FrameData, block: &Current) -> MvStack {
        let params = &frame.params;
        let compound = block.is_compound();
        let mut search = Search {
            params,
            refs: block.refs,
            compound,
            stack: MvStack::default(),
            last: 0,
            from: Projected::default(),
        };
        for list in 0..1 + compound as usize {
            search.stack.global[list] = global_mv(params, block, block.refs[list]);
        }
        let (row, col) = (block.row as i32, block.col as i32);
        let (w4, h4) = (block.w4, block.h4);
        let (mut above, mut left) = (Matches::default(), Matches::default());
        self.scan_row(&mut search, block, -1, &mut above);
        self.scan_col(&mut search, block, -1, &mut left);
        if w4.max(h4) <= 16 {
            self.scan_point(&mut search, row - 1, col + w4 as i32, &mut above);
        }
        let close = above.any as usize + left.any as usize;
        let new = (above.new | left.new) as usize;
        let nearest = search.stack.found;
        for weight in &mut search.stack.weights[..nearest] {
            *weight += REF_CAT_LEVEL;
        }
        if params.hdr.use_ref_frame_mvs {
            self.scan_field(&mut search, frame, block);
        }
        self.scan_point(&mut search, row - 1, col - 1, &mut above);
        self.scan_row(&mut search, block, -3, &mut above);
        self.scan_col(&mut search, block, -3, &mut left);
        if h4 > 1 {
            self.scan_row(&mut search, block, -5, &mut above);
        }
        if w4 > 1 {
            self.scan_col(&mut search, block, -5, &mut left);
        }
        let total = above.any as usize + left.any as usize;
        let found = search.stack.found;
        sort(&mut search.stack, 0, nearest);
        sort(&mut search.stack, nearest, found);
        if found < 2 {
            self.extra_search(&mut search, block);
        }
        let mut stack = search.stack;
        for i in 0..stack.found.saturating_sub(1) {
            stack.drl_ctx[i] = if stack.weights[i] < REF_CAT_LEVEL {
                2
            } else {
                (stack.weights[i + 1] < REF_CAT_LEVEL) as usize
            };
        }
        // Clamp to a border around the frame.
        let range = |at: usize, size: usize, end: usize| {
            let border = MV_BORDER + size as i32 * 32;
            (
                -(at as i32 * 32) - border,
                (end as i32 - size as i32 - at as i32) * 32 + border,
            )
        };
        let rows = range(block.row, h4, self.frame_rows);
        let cols = range(block.col, w4, self.frame_cols);
        for mvs in &mut stack.mvs[..stack.found] {
            for mv in &mut mvs[..1 + compound as usize] {
                *mv = Mv::new(
                    (mv.y as i32).clamp(rows.0, rows.1),
                    (mv.x as i32).clamp(cols.0, cols.1),
                );
            }
        }
        (stack.new_mv_ctx, stack.ref_mv_ctx) = match close {
            0 => (total.min(1), total),
            1 => (3 - new, 2 + total),
            _ => (5 - new, 5),
        };
        stack
    }

    /// `find_warp_samples()` (section 7.10.4).
    pub fn warp_samples(&self, block: &Current, samples: &mut [Sample; 8]) -> usize {
        let (w4, h4) = (block.w4, block.h4);
        let (row, col) = (block.row as i32, block.col as i32);
        let threshold = (w4.max(h4) as i32 * 4).clamp(16, 112);
        let (mut found, mut scanned) = (0, 0);
        let mut add = |row: i32, col: i32| {
            if scanned >= LEAST_SQUARES_SAMPLES_MAX || !self.is_inside(row, col) {
                return;
            }
            let info = self.info(row as usize, col as usize);
            if info.refs != [block.refs[0], NONE_REF_FRAME] {
                return;
            }
            let (w, h) = (
                bw4(info.size as usize) as i32,
                bh4(info.size as usize) as i32,
            );
            let mv = info.mv[0];
            let distance = (mv.y as i32 - block.mv[0].y as i32).abs()
                + (mv.x as i32 - block.mv[0].x as i32).abs();
            scanned += 1;
            let valid = distance <= threshold;
            if !valid && scanned > 1 {
                return;
            }
            samples[found] = Sample {
                y: ((row & -h) * 4 + h * 2 - 1) * 8,
                x: ((col & -w) * 4 + w * 2 - 1) * 8,
                mv,
            };
            found += valid as usize;
        };
        let (mut top_left, mut top_right) = (true, true);
        if block.has_above {
            let w = bw4(block.above.size as usize);
            if w4 <= w {
                let offset = block.col & (w - 1);
                top_left &= offset == 0;
                top_right &= w - offset <= w4;
                add(row - 1, col);
            } else {
                let mut i = 0;
                while i < w4.min(self.frame_cols - block.col) {
                    let w = bw4(self.info(block.row - 1, block.col + i).size as usize);
                    add(row - 1, col + i as i32);
                    i += w4.min(w);
                }
            }
        }
        if block.has_left {
            let h = bh4(block.left.size as usize);
            if h4 <= h {
                top_left &= block.row & (h - 1) == 0;
                add(row, col - 1);
            } else {
                let mut i = 0;
                while i < h4.min(self.frame_rows - block.row) {
                    let h = bh4(self.info(block.row + i, block.col - 1).size as usize);
                    add(row + i as i32, col - 1);
                    i += h4.min(h);
                }
            }
        }
        if top_left {
            add(row - 1, col - 1);
        }
        if top_right && w4.max(h4) <= 16 {
            add(row - 1, col + w4 as i32);
        }
        if found == 0 && scanned > 0 {
            1
        } else {
            found
        }
    }
}
