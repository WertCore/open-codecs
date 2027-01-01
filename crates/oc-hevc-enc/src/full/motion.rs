//! Motion that a decoder derives from what is around a block: candidates for
//! merging (H.265 8.5.3.2.2 to 8.5.3.2.5), predictors of vectors (8.5.3.2.6 and
//! 8.5.3.2.7), and both from another picture (8.5.3.2.8).

pub type Mv = [i16; 2];

/// Vectors in quarters of a sample and indices of reference pictures, for both
/// lists. A list without an index is not used, and its vector zero.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Motion {
    pub mv: [Mv; 2],
    pub refs: [i8; 2],
}

impl Motion {
    pub const NONE: Motion = Motion { mv: [[0; 2]; 2], refs: [-1; 2] };

    pub fn one(list: usize, index: i8, mv: Mv) -> Motion {
        let mut motion = Motion::NONE;
        motion.mv[list] = mv;
        motion.refs[list] = index;
        motion
    }

    pub fn uses(&self, list: usize) -> bool {
        self.refs[list] >= 0
    }
}

impl Default for Motion {
    fn default() -> Self {
        Motion::NONE
    }
}

pub const MAX_REFS: usize = 4;

/// The reference pictures of a slice, by their order counts.
#[derive(Clone, Copy, Debug, Default)]
pub struct Lists {
    pub b_slice: bool,
    pub count: [usize; 2],
    pub poc: [[i32; MAX_REFS]; 2],
    /// Of the picture itself.
    pub current: i32,
}

impl Lists {
    fn of(&self, motion: &Motion, list: usize) -> i32 {
        self.poc[list][motion.refs[list] as usize & (MAX_REFS - 1)]
    }

    /// Whether no reference picture is later.
    pub fn no_backward(&self) -> bool {
        (0..2).all(|l| self.poc[l][..self.count[l]].iter().all(|&poc| poc <= self.current))
    }
}

/// Motion of a block of 16x16 in a picture that is finished, with the order
/// counts of what it refers to.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stored {
    pub motion: Motion,
    pub poc: [i32; 2],
}

/// The blocks around a prediction block, as far as they are decoded before it and
/// predicted from other pictures.
pub trait Around {
    /// Samples relative to the picture.
    fn motion(&self, x: i32, y: i32) -> Option<Motion>;
    /// The motion at this place in the picture that the slice takes it from.
    fn stored(&self, x: i32, y: i32) -> Option<Stored>;
}

/// A prediction block in its coding block. All in samples of the picture.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub cb: (i32, i32, i32),
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    /// Which one of the coding block it is, and whether it is the second of two
    /// that lie side by side or one above the other.
    pub index: usize,
    pub columns: bool,
    pub rows: bool,
}

/// What of the picture and slice matters for the other picture.
#[derive(Clone, Copy, Debug)]
pub struct Temporal {
    pub enabled: bool,
    pub from_l0: bool,
    pub poc: i32,
    pub ctb_log2: u32,
    pub width: i32,
    pub height: i32,
}

fn scale(mv: Mv, tb: i32, td: i32) -> Mv {
    if tb == td {
        return mv;
    }
    let (tb, td) = (tb.clamp(-128, 127), td.clamp(-128, 127));
    if td == 0 {
        return mv;
    }
    let tx = (16384 + td.abs() / 2) / td;
    let factor = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    mv.map(|v| {
        let product = factor * v as i32;
        (product.signum() * ((product.abs() + 127) >> 8)).clamp(-32768, 32767) as i16
    })
}

/// 8.5.3.2.8
fn temporal(around: &impl Around, lists: &Lists, t: &Temporal, at: &Place, list: usize, index: usize) -> Option<Mv> {
    if !t.enabled {
        return None;
    }
    let take = |x: i32, y: i32| -> Option<Mv> {
        let stored = around.stored(x & !15, y & !15)?;
        let from = match stored.motion.refs.map(|r| r >= 0) {
            [false, false] => return None,
            [false, true] => 1,
            [true, false] => 0,
            _ if lists.no_backward() => list,
            _ => t.from_l0 as usize,
        };
        let mv = stored.motion.mv[from];
        let (theirs, ours) = (t.poc - stored.poc[from], lists.current - lists.poc[list][index]);
        Some(scale(mv, ours, theirs))
    };
    let (x, y) = (at.x + at.w, at.y + at.h);
    let corner = at.y >> t.ctb_log2 == y >> t.ctb_log2 && y < t.height && x < t.width;
    corner.then(|| take(x, y)).flatten().or_else(|| take(at.x + at.w / 2, at.y + at.h / 2))
}

/// The candidates for merging, of which there are always `max`.
pub fn merge_list(
    around: &impl Around, lists: &Lists, t: &Temporal, at: &Place, parallel: u32, max: usize,
) -> [Motion; 5] {
    let mut at = *at;
    let sides = at.w + at.h;
    if parallel > 2 && at.cb.2 == 8 {
        // All blocks of a small one share those of the whole.
        at = Place { cb: at.cb, x: at.cb.0, y: at.cb.1, w: 8, h: 8, index: 0, columns: false, rows: false };
    }
    let mut out = [Motion::NONE; 5];
    let mut count = 0;
    let level = parallel;
    let get = |x: i32, y: i32| {
        if at.x >> level == x >> level && at.y >> level == y >> level {
            return None;
        }
        around.motion(x, y)
    };
    let second = at.index == 1;
    let a1 = if second && at.columns { None } else { get(at.x - 1, at.y + at.h - 1) };
    let b1 = if second && at.rows { None } else { get(at.x + at.w - 1, at.y - 1) };
    let b0 = get(at.x + at.w, at.y - 1);
    let a0 = get(at.x - 1, at.y + at.h);
    let b2 = get(at.x - 1, at.y - 1);
    let order = [
        a1,
        b1.filter(|_| b1 != a1),
        b0.filter(|_| b0 != b1),
        a0.filter(|_| a0 != a1),
        b2.filter(|_| b2 != a1 && b2 != b1),
    ];
    for motion in order.into_iter().flatten().take(4) {
        out[count] = motion;
        count += 1;
    }
    if count < max {
        let mut motion = Motion::NONE;
        for list in 0..1 + lists.b_slice as usize {
            if let Some(mv) = temporal(around, lists, t, &at, list, 0) {
                motion.mv[list] = mv;
                motion.refs[list] = 0;
            }
        }
        if motion != Motion::NONE {
            out[count] = motion;
            count += 1;
        }
    }
    if lists.b_slice && count > 1 && count < max {
        // 8.5.3.2.4
        const PAIRS: [(usize, usize); 12] =
            [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1), (0, 3), (3, 0), (1, 3), (3, 1), (2, 3), (3, 2)];
        let known = count;
        for &(a, b) in &PAIRS[..known * (known - 1)] {
            let (a, b) = (out[a], out[b]);
            if a.uses(0) && b.uses(1) && (lists.of(&a, 0) != lists.of(&b, 1) || a.mv[0] != b.mv[1]) {
                out[count] = Motion { mv: [a.mv[0], b.mv[1]], refs: [a.refs[0], b.refs[1]] };
                count += 1;
                if count == max {
                    break;
                }
            }
        }
    }
    let indices = if lists.b_slice { lists.count[0].min(lists.count[1]) } else { lists.count[0] };
    for zero in 0..max.saturating_sub(count) {
        let index = if zero < indices { zero as i8 } else { 0 };
        out[count + zero] = Motion { mv: [[0; 2]; 2], refs: [index, if lists.b_slice { index } else { -1 }] };
    }
    if sides == 12 {
        // The smallest blocks have one picture only.
        for motion in &mut out {
            if motion.uses(0) && motion.uses(1) {
                (motion.mv[1], motion.refs[1]) = ([0; 2], -1);
            }
        }
    }
    out
}

/// The two predictors for a vector to picture `index` of `list`.
pub fn predictors(around: &impl Around, lists: &Lists, t: &Temporal, at: &Place, list: usize, index: usize) -> [Mv; 2] {
    let target = lists.poc[list][index];
    let same = |motion: &Motion| {
        [list, 1 - list].into_iter().find(|&l| motion.uses(l) && lists.of(motion, l) == target).map(|l| motion.mv[l])
    };
    let other = |motion: &Motion| {
        [list, 1 - list].into_iter().find(|&l| motion.uses(l)).map(|l| {
            scale(motion.mv[l], lists.current - target, lists.current - lists.of(motion, l))
        })
    };
    let left = [(at.x - 1, at.y + at.h), (at.x - 1, at.y + at.h - 1)].map(|(x, y)| around.motion(x, y));
    let above = [(at.x + at.w, at.y - 1), (at.x + at.w - 1, at.y - 1), (at.x - 1, at.y - 1)]
        .map(|(x, y)| around.motion(x, y));
    let any_left = left.iter().any(Option::is_some);
    let first = |from: &[Option<Motion>], f: &dyn Fn(&Motion) -> Option<Mv>| from.iter().flatten().find_map(f);
    let mut a = first(&left, &same).or_else(|| first(&left, &other));
    let mut b = first(&above, &same);
    if !any_left {
        a = a.or(b);
        b = first(&above, &other);
    }
    let mut out = [[0; 2]; 2];
    let mut count = 0;
    for mv in [a, b.filter(|_| a != b)].into_iter().flatten() {
        out[count] = mv;
        count += 1;
    }
    if count < 2 {
        if let Some(mv) = temporal(around, lists, t, at, list, index) {
            out[count] = mv;
        }
    }
    out
}
