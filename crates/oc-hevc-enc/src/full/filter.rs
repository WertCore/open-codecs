//! The filters that a decoder applies to a whole picture (H.265 8.7), and the
//! choice of sample adaptive offsets.

use oc_hevc::contexts::{SAO_MERGE, SAO_TYPE};
use oc_hevc::deblock::{filter_edge, Limits, BETA_TABLE, TC_TABLE};
use oc_hevc::sao::{band_row, edge_row};
use oc_hevc::simd::I16x8;

use super::syntax::Coder;
use crate::kernels::{with_avx2, Pixel};
use crate::video::{chroma_qp, split_rows, Plane, PAD};

/// What deblocking goes by, for each 4x4 luma samples.
pub struct Edges {
    /// How many in a row.
    pub across: usize,
    /// How strongly the left and the upper edge are filtered.
    pub strength: [Vec<u8>; 2],
    pub qp: Vec<i8>,
    /// Samples that no filter changes.
    pub keep: Vec<bool>,
    pub any_kept: bool,
}

/// Lines above an edge between rows of blocks that belong to the part below.
const LEAD: usize = 8;

/// Halves of the offsets that the parameter sets have.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Offsets {
    pub beta: i32,
    pub tc: i32,
}

/// Calls a function for every index below a number, on several threads.
pub type Each<'a> = dyn Fn(usize, &(dyn Fn(usize) + Sync)) + 'a;

/// Deblocks a picture (8.7.2).
pub fn deblock<T: Pixel>(
    planes: &mut [Plane<T>; 3], edges: &Edges, offsets: Offsets, chroma: [i32; 2], depth: u32, each: &Each,
) {
    let height = planes[0].height;
    const ROWS: usize = 64;
    for vertical in [true, false] {
        let strides = [0, 1, 2].map(|c| planes[c].stride);
        // Parts that no two threads share: for the horizontal edges they begin a
        // little above those.
        let [y, u, v] = &mut *planes;
        let mut parts = Vec::new();
        if vertical {
            let rest = split_rows(u, ROWS / 2).zip(split_rows(v, ROWS / 2));
            for (y, (u, v)) in split_rows(y, ROWS).zip(rest) {
                parts.push(std::sync::Mutex::new([y, u, v]));
            }
        } else {
            let mut cut = [y, u, v].map(|plane| {
                let sub = (plane.height < height) as usize;
                let (stride, lines) = (plane.stride, plane.height);
                let data = &mut plane.data[(PAD - LEAD / 2) * stride..(PAD + lines) * stride];
                data.chunks_mut((ROWS >> sub) * stride)
            });
            while let [Some(y), Some(u), Some(v)] = [cut[0].next(), cut[1].next(), cut[2].next()] {
                parts.push(std::sync::Mutex::new([y, u, v]));
            }
        }
        let count = height.div_ceil(ROWS);
        each(count, &|i| {
            let mut part = parts[i].lock().unwrap();
            let rows = i * ROWS..((i + 1) * ROWS).min(height);
            for c in 0..3 {
                let pass = Pass { edges, offsets, chroma, depth, c, vertical };
                pass.run(part[c], strides[c], rows.clone());
            }
        });
    }
}

struct Pass<'a> {
    edges: &'a Edges,
    offsets: Offsets,
    chroma: [i32; 2],
    depth: u32,
    c: usize,
    vertical: bool,
}

impl Pass<'_> {
    /// How much four lines are changed, for the edge at a cell.
    fn limits(&self, cell: usize) -> Limits {
        let edges = self.edges;
        let strength = edges.strength[!self.vertical as usize][cell] as i32;
        let least = 1 + (self.c > 0) as i32;
        if strength < least {
            return Limits::NONE;
        }
        let other = cell - if self.vertical { 1 } else { edges.across };
        let qp = (edges.qp[cell] as i32 + edges.qp[other] as i32 + 1) >> 1;
        let scale = self.depth - 8;
        let keep = if edges.any_kept { [edges.keep[other], edges.keep[cell]] } else { [false; 2] };
        if self.c == 0 {
            let beta = BETA_TABLE[(qp + 2 * self.offsets.beta).clamp(0, 51) as usize] << scale;
            let tc = TC_TABLE[(qp + 2 * (strength - 1) + 2 * self.offsets.tc).clamp(0, 53) as usize] << scale;
            return Limits { beta: beta as i16, tc: tc as i16, keep };
        }
        let qp = chroma_qp(qp + self.chroma[self.c - 1]);
        let tc = TC_TABLE[(qp + 2 + 2 * self.offsets.tc).clamp(0, 53) as usize] << scale;
        Limits { beta: 0, tc: tc as i16, keep }
    }

    /// Filters the edges in these luma rows. `data` begins with the first of
    /// them, or [`LEAD`] half lines above it.
    fn run<T: Pixel>(&self, data: &mut [T], stride: usize, rows: std::ops::Range<usize>) {
        let across = self.edges.across;
        let sub = (self.c > 0) as usize;
        let (start, end) = (rows.start, rows.end);
        // Cells from edge to edge, and along it those of a segment of four lines.
        let (step, along) = (2 << sub, 1 << sub);
        let lead = if self.vertical { 0 } else { LEAD / 2 };
        let width = across;
        let strength = &self.edges.strength[!self.vertical as usize];
        let (rows_step, columns_step) = if self.vertical { (2 * along, step) } else { (step, 2 * along) };
        for y4 in (start / 4..end / 4).step_by(rows_step) {
            if !self.vertical && y4 == 0 {
                continue;
            }
            for x4 in (if self.vertical { step } else { 0 }..width).step_by(columns_step) {
                let cell = y4 * across + x4;
                let (next, both) = if self.vertical {
                    (cell + along * across, y4 + along < end / 4)
                } else {
                    (cell + along, x4 + along < width)
                };
                if strength[cell] == 0 && !(both && strength[next] != 0) {
                    continue;
                }
                let limits = [self.limits(cell), if both { self.limits(next) } else { Limits::NONE }];
                if limits[0].tc | limits[0].beta | limits[1].tc | limits[1].beta == 0 {
                    continue;
                }
                let at = ((4 * y4 - start) >> sub) * stride + lead * stride + PAD + ((4 * x4) >> sub);
                filter_edge(data, at, stride, self.vertical, self.c > 0, both, &limits, self.depth);
            }
        }
    }
}

/// Sample adaptive offsets of a component of a coding tree block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sao {
    /// 0 for none, 1 by bands of values, 2 by edges.
    pub kind: u8,
    /// Direction of the edges, or the first band.
    pub class: u8,
    pub offsets: [i8; 4],
}

pub type SaoBlock = [Sao; 3];

/// How many samples there are of each kind, and how far they are from the source
/// in sum: four directions with four kinds of edges, and 32 bands.
#[derive(Clone)]
pub struct Statistics {
    edges: [[(i32, i32); 4]; 4],
    bands: [(i32, i32); 32],
}

/// The place of a coding tree block in a plane.
#[derive(Clone, Copy)]
pub struct Tile {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

const WAYS: [(isize, isize); 4] = [(-1, 0), (0, -1), (-1, -1), (1, -1)];

impl Statistics {
    /// Of deblocked samples, in every `step`th row.
    pub fn of<T: Pixel>(source: &Plane<T>, made: &Plane<T>, at: Tile, depth: u32, step: usize) -> Statistics {
        let mut out = Statistics { edges: [[(0, 0); 4]; 4], bands: [(0, 0); 32] };
        for y in (at.y + step / 2..at.y + at.h).step_by(step) {
            let s = &source.data[source.at(at.x as isize, y as isize)..][..at.w];
            let from = made.at(at.x as isize, y as isize);
            let m = &made.data[from..][..at.w];
            for (s, m) in s.iter().zip(m) {
                let band = &mut out.bands[(m.wide() >> (depth - 5)) as usize & 31];
                band.0 += 1;
                band.1 += s.wide() as i32 - m.wide() as i32;
            }
            for (way, (dx, dy)) in WAYS.into_iter().enumerate() {
                if dy != 0 && (y == 0 || y + 1 == made.height) {
                    continue;
                }
                let (first, last) = if dx == 0 {
                    (0, at.w)
                } else {
                    ((at.x == 0) as usize, at.w - (at.x + at.w == made.width) as usize)
                };
                if first >= last {
                    continue;
                }
                let step = dy * made.stride as isize + dx;
                let a = &made.data[(from as isize + step) as usize..][first..last];
                let b = &made.data[(from as isize - step) as usize..][first..last];
                let mut sums = [0i32; 8];
                edge_sums(&s[first..last], &m[first..last], a, b, &mut sums);
                for k in 0..4 {
                    out.edges[way][k].0 += sums[k];
                    out.edges[way][k].1 += sums[4 + k];
                }
            }
        }
        for (count, sum) in out.edges.iter_mut().flatten().chain(&mut out.bands) {
            *count *= step as i32;
            *sum *= step as i32;
        }
        out
    }

    /// How much an offset changes the sum of squared differences.
    fn gain((count, sum): (i32, i32), offset: i32) -> i64 {
        count as i64 * (offset * offset) as i64 - 2 * offset as i64 * sum as i64
    }

    /// The change that offsets make.
    fn change(&self, sao: &Sao) -> i64 {
        let part = |k: usize| match sao.kind {
            0 => (0, 0),
            1 => self.bands[(sao.class as usize + k) & 31],
            _ => self.edges[sao.class as usize & 3][k],
        };
        (0..4).map(|k| Statistics::gain(part(k), sao.offsets[k] as i32)).sum()
    }
}

with_avx2! {
    /// Counts the samples of a row by kind of edge, and sums what they lack.
    fn edge_sums / edge_sums_body / edge_sums_avx2 <T: Pixel>(s: &[T], m: &[T], a: &[T], b: &[T], out: &mut [i32; 8])
}

#[inline(always)]
fn edge_sums_body<T: Pixel>(s: &[T], m: &[T], a: &[T], b: &[T], out: &mut [i32; 8]) {
    let n = m.len();
    assert!(n <= 64);
    let (s, a, b) = (&s[..n], &a[..n], &b[..n]);
    let whole = n / 8 * 8;
    let zero = I16x8::splat(0);
    // At most 8 of 64 samples to a lane, which have ten bits: sums fit into 16.
    let (mut counts, mut sums) = ([zero; 4], [zero; 4]);
    for i in (0..whole).step_by(8) {
        let load = |from: &[T]| T::load(from[i..i + 8].try_into().unwrap());
        let (s, m, a, b) = (load(s), load(m), load(a), load(b));
        // -1 where the sample is less than the neighbour, and 1 where it is more.
        let sum = m.less(a).sub(a.less(m)).add(m.less(b)).sub(b.less(m));
        let lacks = s.sub(m);
        for (k, kind) in [-2, -1, 1, 2].into_iter().enumerate() {
            let other = sum.sub(I16x8::splat(kind));
            let not = zero.less(other.abs_diff(zero));
            let here = I16x8::splat(-1).without(not);
            counts[k] = counts[k].sub(here);
            sums[k] = sums[k].add(lacks.and(here));
        }
    }
    let total = |v: I16x8| {
        let mut lanes = [0i16; 8];
        v.store(&mut lanes);
        lanes.iter().map(|&v| v as i32).sum::<i32>()
    };
    for k in 0..4 {
        out[k] += total(counts[k]);
        out[4 + k] += total(sums[k]);
    }
    for i in whole..n {
        let (v, a, b) = (m[i].wide() as i32, a[i].wide() as i32, b[i].wide() as i32);
        let k = match (v - a).signum() + (v - b).signum() {
            -2 => 0,
            -1 => 1,
            1 => 2,
            2 => 3,
            _ => continue,
        };
        out[k] += 1;
        out[4 + k] += s[i].wide() as i32 - v;
    }
}

/// The worth of a bit for a coding tree block, and what errors of the components
/// count, as 256th.
#[derive(Clone, Copy)]
pub struct Price {
    pub squares: u64,
    pub weight: [u64; 3],
}

/// Chooses offsets for luma (`first` is 0) or both chroma components. The cost,
/// compared to none.
fn choose(stats: &[Statistics], first: usize, price: &Price, most: i32) -> ([Sao; 2], i64) {
    let worth = |bits: u32| (bits as u64 * price.squares) as i64;
    let mut best = ([Sao::default(); 2], worth(1));
    let weight = |i: usize| price.weight[first + i] as i64;
    // The offset of one kind of samples, with its bits.
    let offset = |part: (i32, i32), i: usize, least: i32, most: i32, band: bool| {
        if part.0 == 0 {
            return (0, worth(1));
        }
        let ideal = ((2 * part.1 + part.0 * part.1.signum()) / (2 * part.0)).clamp(least, most);
        let mut best = (0, worth(1));
        let mut v = ideal;
        while v != 0 {
            let bits = (v.unsigned_abs() + 1).min(most.max(-least) as u32) + band as u32;
            let cost = Statistics::gain(part, v) * weight(i) + worth(bits);
            if cost < best.1 {
                best = (v, cost);
            }
            v -= v.signum();
        }
        best
    };
    for way in 0..4 {
        let mut cost = worth(4);
        let mut sao = [Sao { kind: 2, class: way as u8, offsets: [0; 4] }; 2];
        for (i, stats) in stats.iter().enumerate() {
            for k in 0..4 {
                let (least, most) = if k < 2 { (0, most) } else { (-most, 0) };
                let (v, c) = offset(stats.edges[way][k], i, least, most, false);
                sao[i].offsets[k] = v as i8;
                cost += c;
            }
        }
        if cost < best.1 {
            best = (sao, cost);
        }
    }
    let mut cost = worth(2);
    let mut sao = [Sao { kind: 1, class: 0, offsets: [0; 4] }; 2];
    for (i, stats) in stats.iter().enumerate() {
        let each: [(i32, i64); 32] = std::array::from_fn(|k| offset(stats.bands[k], i, -most, most, true));
        let sum = |start: usize| (0..4).map(|k| each[(start + k) & 31].1).sum::<i64>();
        let start = (0..32).min_by_key(|&start| sum(start)).unwrap_or(0);
        sao[i].class = start as u8;
        sao[i].offsets = std::array::from_fn(|k| each[(start + k) & 31].0 as i8);
        cost += sum(start) + worth(5);
    }
    if cost < best.1 {
        best = (sao, cost);
    }
    best
}

/// Chooses the offsets of a coding tree block; `left` and `above` are those of its
/// neighbours, if it may take them over.
pub fn decide(stats: &[Statistics; 3], left: Option<&SaoBlock>, above: Option<&SaoBlock>, price: &Price, depth: u32) -> SaoBlock {
    let most = (1 << (depth.min(10) - 5)) - 1;
    let worth = |bits: u32| (bits as u64 * price.squares) as i64;
    let (luma, cost) = choose(&stats[..1], 0, price, most);
    let (chroma, more) = choose(&stats[1..], 1, price, most);
    let mut best = [luma[0], chroma[0], chroma[1]];
    let flags = left.is_some() as u32 + above.is_some() as u32;
    let mut cost = cost + more + worth(flags);
    for (i, other) in [left, above].into_iter().flatten().enumerate() {
        let change: i64 = (0..3).map(|c| stats[c].change(&other[c]) * price.weight[c] as i64).sum();
        let change = change + worth(1 + i as u32);
        if change < cost {
            (best, cost) = (*other, change);
        }
    }
    best
}

/// Writes `sao()` (7.3.8.3). `slice` says which of luma and chroma have it.
pub fn write_sao<C: Coder>(c: &mut C, sao: &SaoBlock, left: Option<&SaoBlock>, above: Option<&SaoBlock>, slice: [bool; 2], depth: u32) {
    for other in [left, above].into_iter().flatten() {
        c.bin(SAO_MERGE, other == sao);
        if other == sao {
            return;
        }
    }
    let most = (1 << (depth.min(10) - 5)) - 1;
    for (i, part) in sao.iter().enumerate() {
        if !slice[(i > 0) as usize] {
            continue;
        }
        if i < 2 {
            c.bin(SAO_TYPE, part.kind != 0);
            if part.kind != 0 {
                c.bypass((part.kind == 2) as u32, 1);
            }
        }
        if part.kind == 0 {
            continue;
        }
        for v in part.offsets {
            for k in 0..most {
                let more = k < v.unsigned_abs() as u32;
                c.bypass(more as u32, 1);
                if !more {
                    break;
                }
            }
        }
        if part.kind == 1 {
            for v in part.offsets {
                if v != 0 {
                    c.bypass((v < 0) as u32, 1);
                }
            }
            c.bypass(part.class as u32, 5);
        } else if i < 2 {
            c.bypass(part.class as u32, 2);
        }
    }
}

/// Applies the offsets to a coding tree block of a plane, from deblocked samples.
/// `to` are the lines from the one of the block on, without what is beside them.
pub fn apply<T: Pixel>(sao: &Sao, made: &Plane<T>, at: Tile, depth: u32, to: &mut [T], stride: usize) {
    let max = ((1u32 << depth) - 1) as i16;
    let offsets = sao.offsets.map(|v| v as i16);
    for y in 0..at.h {
        let from = made.at(at.x as isize, (at.y + y) as isize);
        let row = &made.data[from..][..at.w];
        let to = &mut to[y * stride + at.x..][..at.w];
        match sao.kind {
            0 => to.copy_from_slice(row),
            1 => band_row(to, row, &offsets, sao.class as u16, depth - 5, max),
            _ => {
                to.copy_from_slice(row);
                let (dx, dy) = WAYS[sao.class as usize & 3];
                if dy != 0 && (at.y + y == 0 || at.y + y + 1 == made.height) {
                    continue;
                }
                let first = (dx != 0 && at.x == 0) as usize;
                let last = at.w - (dx != 0 && at.x + at.w == made.width) as usize;
                if first < last {
                    let step = dy * made.stride as isize + dx;
                    let a = &made.data[(from as isize + step) as usize..][first..last];
                    let b = &made.data[(from as isize - step) as usize..][first..last];
                    edge_row(&mut to[first..last], &row[first..last], a, b, &offsets, max);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edges_are_counted_by_their_kind() {
        let mut state = 5u32;
        let mut row = |n: usize| -> Vec<u16> {
            (0..n)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    [0, 1, 511, 1022, 1023][(state >> 16) as usize % 5]
                })
                .collect()
        };
        for n in [1, 7, 8, 23, 64] {
            let [s, m, a, b] = [0; 4].map(|_| row(n));
            let mut got = [0; 8];
            edge_sums(&s, &m, &a, &b, &mut got);
            let mut want = [0; 8];
            for i in 0..n {
                let sign = |v: u16| (m[i] as i32 - v as i32).signum();
                if let Some(k) = [-2, -1, 1, 2].iter().position(|&kind| kind == sign(a[i]) + sign(b[i])) {
                    want[k] += 1;
                    want[4 + k] += s[i] as i32 - m[i] as i32;
                }
            }
            assert_eq!(got, want);
        }
    }
}
