//! Macroblock headers (RFC 6386 section 19.3): segment, skip flag, prediction
//! modes (sections 8, 11 and 16) and motion vectors (sections 16.3 to 17).

use crate::booldec::{treed_read, BoolDecoder};
use crate::header::{HeaderState, REF_LAST};
use crate::spec_tables::KF_BMODE_PROB;
use crate::tables::*;

/// In eighths of a luma sample, always even.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mv {
    pub x: i32,
    pub y: i32,
}

impl Mv {
    const ZERO: Mv = Mv { x: 0, y: 0 };

    fn plus(self, other: Mv) -> Mv {
        Mv {
            x: self.x + other.x,
            y: self.y + other.y,
        }
    }
}

/// How a macroblock is predicted, as far as its neighbours, the loop filter
/// and the reconstruction tell the ways apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The whole block from its edges, in this mode.
    Intra(u8),
    /// B_PRED: each subblock from its edges.
    Subblocks,
    /// From another frame, without motion because the mode says so.
    Zero,
    /// With one vector.
    Vector,
    /// With one for each subblock.
    Split,
}

impl Kind {
    /// Whether the DC coefficients of luma are in a block of their own.
    pub fn has_y2(self) -> bool {
        !matches!(self, Kind::Subblocks | Kind::Split)
    }
}

/// The header of a macroblock.
#[derive(Clone, Copy, Debug)]
pub struct Header {
    pub segment: u8,
    /// Nothing is coded but this header.
    pub skip: bool,
    pub kind: Kind,
    pub uv_mode: u8,
    /// 0 for intra prediction, otherwise 1 last, 2 golden, 3 altref.
    pub ref_frame: u8,
    /// That of the last subblock if there are several.
    pub mv: Mv,
    /// Whether vectors differ only between the four quarters.
    pub quarters: bool,
}

/// What the macroblocks below and to the right want to know. The default is
/// also what they see outside the picture.
#[derive(Clone, Copy, Debug)]
struct Neighbour {
    mv: Mv,
    ref_frame: u8,
    split: bool,
}

impl Neighbour {
    const OUTSIDE: Neighbour = Neighbour {
        mv: Mv::ZERO,
        ref_frame: 0,
        split: false,
    };
}

/// A neighbour with the subblocks at the edge to it.
#[derive(Clone, Copy, Debug)]
struct Edge {
    mb: Neighbour,
    mvs: [Mv; 4],
    /// Used in key frames only.
    b_modes: [u8; 4],
}

impl Edge {
    const OUTSIDE: Edge = Edge {
        mb: Neighbour::OUTSIDE,
        mvs: [Mv::ZERO; 4],
        b_modes: [B_DC; 4],
    };
}

/// Reads the headers of a frame, one after the other.
#[derive(Default)]
pub struct Modes {
    above: Vec<Edge>,
    left: Option<Edge>,
    above_left: Option<Neighbour>,
    /// Vectors and modes of the subblocks of the last macroblock. Which of the
    /// two are up to date depends on its kind.
    pub mvs: [Mv; 16],
    pub b_modes: [u8; 16],
}

/// Which macroblock it is of how many.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub col: usize,
    pub row: usize,
    pub cols: usize,
    pub rows: usize,
}

impl Modes {
    pub fn start_frame(&mut self, cols: usize) {
        self.above.clear();
        self.above.resize(cols, Edge::OUTSIDE);
    }

    pub fn start_row(&mut self) {
        self.left = None;
        self.above_left = None;
    }

    /// Reads the header of the next macroblock. `segment` is what the map says
    /// about it, for a frame that has segments but does not update them.
    pub fn read(
        &mut self,
        dec: &mut BoolDecoder,
        hs: &HeaderState,
        key: bool,
        segment: u8,
        place: Place,
    ) -> Header {
        let entropy = &hs.entropy;
        // Segment id (section 10).
        let segment = if hs.segment.enabled && hs.segment.update_map {
            treed_read(dec, &SEGMENT_TREE, &hs.segment.tree_probs) as u8
        } else {
            segment
        };
        // Coefficient skip flag (section 11.1).
        let skip = entropy.coeff_skip_enabled && dec.read(entropy.coeff_skip_prob);
        let mut header = Header {
            segment,
            skip,
            kind: Kind::Zero,
            uv_mode: 0,
            ref_frame: 0,
            mv: Mv::ZERO,
            quarters: true,
        };
        let above = self.above[place.col];
        let left = self.left.unwrap_or(Edge::OUTSIDE);
        if key {
            let mode = treed_read(dec, &KF_YMODE_TREE, &KF_YMODE_PROB) as u8;
            if mode == B_PRED {
                header.kind = Kind::Subblocks;
                for i in 0..16 {
                    let a = if i < 4 { above.b_modes[i] } else { self.b_modes[i - 4] };
                    let l = if i % 4 == 0 { left.b_modes[i / 4] } else { self.b_modes[i - 1] };
                    let probs = &KF_BMODE_PROB[a as usize][l as usize];
                    self.b_modes[i] = treed_read(dec, &BMODE_TREE, probs) as u8;
                }
            } else {
                header.kind = Kind::Intra(mode);
                // What the subblocks of the neighbours take it for (11.3).
                self.b_modes = [match mode {
                    DC_PRED => B_DC,
                    V_PRED => B_VE,
                    H_PRED => B_HE,
                    _ => B_TM,
                }; 16];
            }
            header.uv_mode = treed_read(dec, &UV_MODE_TREE, &KF_UV_PROB) as u8;
        } else if dec.read(entropy.prob_inter) {
            self.read_inter(dec, hs, &mut header, place, &above, &left);
        } else {
            let mode = treed_read(dec, &YMODE_TREE, &entropy.y_mode_probs) as u8;
            if mode == B_PRED {
                header.kind = Kind::Subblocks;
                for mode in &mut self.b_modes {
                    *mode = treed_read(dec, &BMODE_TREE, &DEFAULT_BMODE_PROB) as u8;
                }
            } else {
                header.kind = Kind::Intra(mode);
            }
            header.uv_mode = treed_read(dec, &UV_MODE_TREE, &entropy.uv_mode_probs) as u8;
        }

        let split = header.kind == Kind::Split;
        let mb = Neighbour {
            mv: header.mv,
            ref_frame: header.ref_frame,
            split,
        };
        let edge = |at: [usize; 4]| Edge {
            mb,
            mvs: if split { at.map(|i| self.mvs[i]) } else { [header.mv; 4] },
            b_modes: if key { at.map(|i| self.b_modes[i]) } else { [B_DC; 4] },
        };
        let (bottom, right) = (edge([12, 13, 14, 15]), edge([3, 7, 11, 15]));
        self.above[place.col] = bottom;
        self.left = Some(right);
        self.above_left = Some(above.mb);
        header
    }

    fn read_inter(
        &mut self,
        dec: &mut BoolDecoder,
        hs: &HeaderState,
        header: &mut Header,
        place: Place,
        above: &Edge,
        left: &Edge,
    ) {
        header.ref_frame = if dec.read(hs.entropy.prob_last) {
            2 + dec.read(hs.entropy.prob_gf) as u8
        } else {
            REF_LAST as u8
        };
        let above_left = self.above_left.unwrap_or(Neighbour::OUTSIDE);
        let sign_bias = &hs.reference.sign_bias;
        let near = find_near_mvs([&above.mb, &left.mb, &above_left], header.ref_frame, sign_bias);
        let probs = [0, 1, 2, 3].map(|i| MV_CONTEXTS[near.counts[i]][i]);
        header.kind = Kind::Vector;
        match treed_read(dec, &MV_REF_TREE, &probs) {
            MV_ZERO => header.kind = Kind::Zero,
            MV_NEAREST => header.mv = clamp_mv(near.nearest, place),
            MV_NEAR => header.mv = clamp_mv(near.near, place),
            MV_NEW => header.mv = clamp_mv(near.best, place).plus(read_mv(dec, hs)),
            _ => {
                header.kind = Kind::Split;
                let best = clamp_mv(near.best, place);
                header.quarters = self.read_split(dec, hs, best, above, left);
                header.mv = self.mvs[15];
            }
        }
    }

    /// Vectors of the parts of a macroblock (section 16.4). Returns whether
    /// none is smaller than a quarter of it.
    fn read_split(
        &mut self,
        dec: &mut BoolDecoder,
        hs: &HeaderState,
        best: Mv,
        above: &Edge,
        left: &Edge,
    ) -> bool {
        let layout = treed_read(dec, &SPLIT_MV_TREE, &SPLIT_MV_PROBS) as usize;
        let partition = &MV_PARTITIONS[layout];
        // The parts are numbered in the order of their first subblocks.
        for part in 0..=partition[15] {
            let k = partition.iter().position(|&p| p == part).unwrap_or(0);
            let l = if k % 4 == 0 { left.mvs[k / 4] } else { self.mvs[k - 1] };
            let a = if k < 4 { above.mvs[k] } else { self.mvs[k - 4] };
            let ctx = submv_context(l, a);
            let mv = match treed_read(dec, &SUBMV_REF_TREE, &SUBMV_REF_PROBS[ctx]) {
                SUBMV_LEFT => l,
                SUBMV_ABOVE => a,
                SUBMV_ZERO => Mv::ZERO,
                _ => best.plus(read_mv(dec, hs)),
            };
            for i in k..16 {
                if partition[i] == part {
                    self.mvs[i] = mv;
                }
            }
        }
        layout != MV_16 as usize
    }
}

/// Keeps a predicted vector from pointing further than a macroblock past the
/// edges of the frame (section 16.3).
fn clamp_mv(mv: Mv, p: Place) -> Mv {
    let clamp = |v: i32, at: usize, count: usize| {
        v.clamp(-((at as i32 + 1) << 7), ((count - at) as i32) << 7)
    };
    Mv {
        x: clamp(mv.x, p.col, p.cols),
        y: clamp(mv.y, p.row, p.rows),
    }
}

/// Section 17.2.
fn read_mv_component(dec: &mut BoolDecoder, mvc: &[u8; 19]) -> i32 {
    // mvc indices: 0=is_short, 1=sign, 2..9=short tree (7 probs, indices
    // 2..9), 9..19 = long bits (BITS=9, 10 entries).
    let mut a: i32 = 0;
    if dec.read(mvc[0]) {
        // long form
        for i in 0..3 {
            a += (dec.read_bool(mvc[9 + i]) as i32) << i;
        }
        for i in (4..10).rev() {
            a += (dec.read_bool(mvc[9 + i]) as i32) << i;
        }
        if (a & 0xFFF0) == 0 || dec.read(mvc[9 + 3]) {
            a += 8;
        }
    } else {
        a = treed_read(dec, &SMALL_MV_TREE, &mvc[2..9]) as i32;
    }
    if a != 0 && dec.read(mvc[1]) {
        a = -a;
    }
    a * 2
}

fn read_mv(dec: &mut BoolDecoder, hs: &HeaderState) -> Mv {
    let y = read_mv_component(dec, &hs.entropy.mv_probs[0]);
    let x = read_mv_component(dec, &hs.entropy.mv_probs[1]);
    Mv { x, y }
}

struct NearMvs {
    nearest: Mv,
    near: Mv,
    best: Mv,
    counts: [usize; 4],
}

/// Weighted census of the vectors above, to the left, and above to the left
/// (section 16.3 `find_near_mvs`).
fn find_near_mvs(from: [&Neighbour; 3], ref_frame: u8, sign_bias: &[i32; 4]) -> NearMvs {
    let mut mvs = [Mv::ZERO; 4];
    let mut counts = [0; 4];
    // Vectors found so far, of which only the last is compared with the next.
    let mut found = 0;
    for (mb, weight) in from.into_iter().zip([2, 2, 1]) {
        if mb.ref_frame == 0 {
            continue;
        }
        if mb.mv == Mv::ZERO {
            counts[0] += weight;
            continue;
        }
        let mut mv = mb.mv;
        if sign_bias[mb.ref_frame as usize] != sign_bias[ref_frame as usize] {
            mv = Mv { x: -mv.x, y: -mv.y };
        }
        if mv != mvs[found] {
            found += 1;
            mvs[found] = mv;
        }
        counts[found] += weight;
    }
    // The third may be the first again.
    if counts[3] != 0 && mvs[3] == mvs[1] {
        counts[1] += 1;
    }
    counts[3] = from
        .into_iter()
        .zip([2, 2, 1])
        .map(|(mb, weight)| if mb.split { weight } else { 0 })
        .sum();
    if counts[2] > counts[1] {
        counts.swap(1, 2);
        mvs.swap(1, 2);
    }
    if counts[1] >= counts[0] {
        mvs[0] = mvs[1];
    }
    NearMvs {
        nearest: mvs[1],
        near: mvs[2],
        best: mvs[0],
        counts,
    }
}

/// Section 16.4: 4 for two zeros, 3 for two of the same, 2 for zero above, 1
/// for zero to the left.
fn submv_context(l: Mv, a: Mv) -> usize {
    match (l == a, a == Mv::ZERO, l == Mv::ZERO) {
        (true, true, _) => 4,
        (true, false, _) => 3,
        (false, true, _) => 2,
        (false, false, true) => 1,
        (false, false, false) => 0,
    }
}

/// The vector of the chroma of a macroblock that has only one, in eighths of a
/// chroma sample: half of it, rounded away from zero (section 18).
pub fn chroma_mv(mv: Mv, full_pixel: bool) -> Mv {
    let half = |v: i32| {
        let v = (v + if v < 0 { -1 } else { 1 }) / 2;
        if full_pixel {
            v & !7
        } else {
            v
        }
    };
    Mv {
        x: half(mv.x),
        y: half(mv.y),
    }
}

/// The vector of the 4x4 chroma samples that belong to the four luma subblocks
/// from `first` on: their average (section 18).
pub fn chroma_split_mv(mvs: &[Mv; 16], first: usize, full_pixel: bool) -> Mv {
    let average = |v: fn(&Mv) -> i32| {
        let sum: i32 = [0, 1, 4, 5].iter().map(|i| v(&mvs[first + i])).sum();
        let v = (sum + if sum < 0 { -4 } else { 4 }) / 8;
        if full_pixel {
            v & !7
        } else {
            v
        }
    };
    Mv {
        x: average(|mv| mv.x),
        y: average(|mv| mv.y),
    }
}
