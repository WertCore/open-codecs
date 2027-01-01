//! Codes one picture: decides on its blocks row by row, filters it, and writes
//! its data. All of that gives the same for any number of threads.

use std::sync::atomic::{AtomicU16, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

use oc_hevc::cabac::ContextModel;
use oc_hevc::contexts::NUM_CONTEXTS;

use super::block::*;
use super::filter::{self, Edges, Offsets, Price, SaoBlock, Statistics, Tile};
use super::kernels::copy;
use super::motion::{Motion, Stored};
use super::syntax::*;
use super::{Frame, Random, Reference};
use crate::cabac::Cabac;
use crate::kernels::Pixel;
use crate::progress::{Progress, Release};
use crate::video::{split_rows, Plane, PAD};

/// What is done with a picture besides its blocks.
#[derive(Clone, Copy, Debug)]
pub struct Process {
    pub threads: usize,
    /// How many slices, each of whole rows.
    pub slices: usize,
    pub deblock: Option<Offsets>,
    pub sao: bool,
    /// Initialisation of the context models (9.3.2.2).
    pub init_type: usize,
}

/// A slice of a coded picture: its first row, and the data of its rows.
pub struct SliceData {
    pub first_row: usize,
    pub rows: Vec<Vec<u8>>,
}

pub struct Done<T> {
    pub reference: Reference<T>,
    pub slices: Vec<SliceData>,
    /// Whether luma and chroma have sample adaptive offsets.
    pub sao: [bool; 2],
    /// Sums of squared differences to the source.
    pub error: [u64; 3],
    /// The sum of the quantisers of all 8x8 blocks.
    pub qp_sum: i64,
}

/// Runs `f` for every index below `count`, on up to `threads`.
pub fn each(threads: usize, count: usize, f: &(dyn Fn(usize) + Sync)) {
    let next = AtomicUsize::new(0);
    let work = || loop {
        let i = next.fetch_add(1, Relaxed);
        if i >= count {
            break;
        }
        f(i);
    };
    std::thread::scope(|scope| {
        for _ in 1..threads.min(count) {
            scope.spawn(work);
        }
        work();
    });
}

/// The lowest line of a row of coding tree blocks, for the row below.
struct Line {
    samples: [Vec<AtomicU16>; 3],
    cells: Vec<[AtomicU64; 2]>,
}

/// The part of a picture that one row of coding tree blocks gives.
struct Part<'a, T> {
    planes: [&'a mut [T]; 3],
    strength: [&'a mut [u8]; 2],
    qp: &'a mut [i8],
    keep: &'a mut [bool],
    stored: &'a mut [Stored],
}

/// The bins of a row, and where those of each coding tree block end.
#[derive(Default)]
struct Bins {
    bins: Vec<u32>,
    ends: Vec<usize>,
}

pub fn code<T: Pixel>(f: &Frame<T>, process: &Process) -> Done<T> {
    let (width, height) = (f.width, f.height);
    let ctb = 1usize << f.rules.ctb;
    let (columns, rows) = (width.div_ceil(ctb), height.div_ceil(ctb));
    let (w4, h4) = (width / 4, height / 4);
    let (w16, h16) = (width.div_ceil(16), height.div_ceil(16));
    let slices = process.slices.clamp(1, rows);
    let starts: Vec<usize> = (0..slices).map(|i| i * rows / slices).collect();

    let mut planes = [Plane::new(width, height), Plane::new(width / 2, height / 2), Plane::new(width / 2, height / 2)];
    let mut edges = Edges {
        across: w4,
        strength: [vec![0; w4 * h4], vec![0; w4 * h4]],
        qp: vec![0; w4 * h4],
        keep: vec![false; w4 * h4],
        any_kept: f.rules.bypass,
    };
    let mut stored = vec![Stored::default(); w16 * h16];
    let strides = [0, 1, 2].map(|c| planes[c].stride);
    let bins: Vec<Mutex<Bins>> = (0..rows).map(|_| Mutex::default()).collect();
    {
        let [y, u, v] = &mut planes;
        let samples = split_rows(y, ctb).zip(split_rows(u, ctb / 2)).zip(split_rows(v, ctb / 2));
        let cells = ctb / 4 * w4;
        let [left, top] = &mut edges.strength;
        let strength = left.chunks_mut(cells).zip(top.chunks_mut(cells));
        let other = edges.qp.chunks_mut(cells).zip(edges.keep.chunks_mut(cells)).zip(stored.chunks_mut(ctb / 16 * w16));
        let parts: Vec<_> = samples
            .zip(strength)
            .zip(other)
            .map(|((((y, u), v), (left, top)), ((qp, keep), stored))| {
                Mutex::new(Some(Part { planes: [y, u, v], strength: [left, top], qp, keep, stored }))
            })
            .collect();
        let lines: Vec<Line> = (1..rows)
            .map(|_| Line {
                samples: [width, width / 2, width / 2].map(|w| (0..w).map(|_| AtomicU16::new(0)).collect()),
                cells: (0..w4).map(|_| [AtomicU64::new(0), AtomicU64::new(0)]).collect(),
            })
            .collect();
        let models: Vec<Mutex<Option<Models>>> = (0..rows).map(|_| Mutex::new(None)).collect();
        let progress = Progress::new(rows);
        let next = AtomicUsize::new(0);
        let work = || {
            let _release = Release(&progress);
            let mut worker = Worker::new(ctb);
            worker.near.stored = f.collocated.map(|r| (&r.motion[..], w16));
            loop {
                let row = next.fetch_add(1, Relaxed);
                let Some(part) = parts.get(row) else { break };
                let mut part = part.lock().unwrap().take().expect("each row is taken once");
                let mut recorder = Recorder::default();
                let mut ends = Vec::with_capacity(columns);
                let first = starts.contains(&row);
                let mut state = RowState { last_qp: f.qp, strides, columns, first };
                worker.near.restart();
                worker.near.y = row * ctb;
                worker.models = start_models(process.init_type, f.qp);
                for column in 0..columns {
                    if row > 0 {
                        progress.wait_for(row - 1, (column + 2).min(columns));
                        if column == 0 && columns > 1 && !first {
                            if let Some(models) = models[row - 1].lock().unwrap().take() {
                                worker.models = models;
                            }
                        }
                    }
                    worker.near.x = column * ctb;
                    let above = if row > 0 { Some(&lines[row - 1]) } else { None };
                    state.block(f, &mut worker, above, lines.get(row), &mut part, &mut recorder);
                    ends.push(recorder.bins.len());
                    if column == 1 {
                        *models[row].lock().unwrap() = Some(worker.models);
                    }
                    progress.advance(row, column + 1);
                }
                *bins[row].lock().unwrap() = Bins { bins: recorder.bins, ends };
            }
        };
        std::thread::scope(|scope| {
            for _ in 1..process.threads.min(rows) {
                scope.spawn(work);
            }
            work();
        });
    }

    let run = |count: usize, g: &(dyn Fn(usize) + Sync)| each(process.threads, count, g);
    if let Some(offsets) = process.deblock {
        filter::deblock(&mut planes, &edges, offsets, f.chroma_offsets, f.depth, &run);
    }
    let blocks = if process.sao { choose_sao(f, process, &planes, &edges, &starts, columns, rows) } else { Vec::new() };
    let uses = |range: std::ops::Range<usize>| blocks.iter().any(|b: &SaoBlock| b[range.clone()].iter().any(|s| s.kind != 0));
    let sao = [uses(0..1), uses(1..3)];
    if sao != [false; 2] {
        let mut out = [0, 1, 2].map(|c| Plane::new(planes[c].width, planes[c].height));
        {
            let [y, u, v] = &mut out;
            let parts = split_rows(y, ctb).zip(split_rows(u, ctb / 2)).zip(split_rows(v, ctb / 2));
            let parts: Vec<_> = parts.map(|((y, u), v)| Mutex::new([y, u, v])).collect();
            run(rows, &|row| {
                let mut part = parts[row].lock().unwrap();
                for column in 0..columns {
                    let sao = &blocks[row * columns + column];
                    for c in 0..3 {
                        let at = tile(&planes[c], c, column, row, ctb);
                        let stride = strides[c];
                        filter::apply(&sao[c], &planes[c], at, f.depth, &mut part[c][PAD..], stride);
                        if edges.any_kept && sao[c].kind != 0 {
                            put_back(&edges, &planes[c], c, at, &mut part[c][PAD..], stride);
                        }
                    }
                }
            });
        }
        planes = out;
    }
    let planes: Vec<Mutex<Plane<T>>> = planes.into_iter().map(Mutex::new).collect();
    let errors = [0; 3].map(|_| AtomicU64::new(0));
    run(3, &|c| {
        let mut plane = planes[c].lock().unwrap();
        plane.extend();
        let source = &f.source[c];
        let at = source.at(0, 0);
        let sum = super::kernels::sse(&source.data[at..], source.stride, &plane.data[at..], plane.stride, plane.width, plane.height);
        errors[c].store(sum, Relaxed);
    });

    // All rows of a slice are one after the other for the models, two blocks
    // behind the one above.
    let coded: Vec<Mutex<Vec<u8>>> = (0..rows).map(|_| Mutex::default()).collect();
    let models: Vec<Mutex<Option<[ContextModel; NUM_CONTEXTS]>>> = (0..rows).map(|_| Mutex::new(None)).collect();
    let progress = Progress::new(rows);
    run(rows, &|row| {
        let _release = Release(&progress);
        let bins = bins[row].lock().unwrap();
        let first = starts.contains(&row);
        let last_of_slice = row + 1 == rows || starts.contains(&(row + 1));
        let mut cabac = Cabac::new(to_cabac(&start_models(process.init_type, f.qp)));
        if !first && columns > 1 {
            progress.wait_for(row - 1, 2);
            if let Some(models) = models[row - 1].lock().unwrap().take() {
                cabac.models = models;
            }
        }
        let mut from = 0;
        for (column, &end) in bins.ends.iter().enumerate() {
            if sao != [false; 2] {
                let at = row * columns + column;
                let left = (column > 0).then(|| &blocks[at - 1]);
                let above = (!first).then(|| &blocks[at - columns]);
                filter::write_sao(&mut cabac, &blocks[at], left, above, sao, f.depth);
            }
            replay(&bins.bins[from..end], &mut cabac);
            from = end;
            let last = column + 1 == columns;
            cabac.terminate(last && last_of_slice); // end_of_slice_segment_flag
            if column == 1 {
                *models[row].lock().unwrap() = Some(cabac.models);
            }
            if column < 2 {
                progress.advance(row, column + 1);
            }
        }
        if !last_of_slice {
            cabac.terminate(true); // end_of_subset_one_bit
        }
        *coded[row].lock().unwrap() = cabac.finish();
    });
    let mut coded = coded.into_iter().map(|data| data.into_inner().unwrap());
    let slices = (0..slices)
        .map(|i| {
            let end = starts.get(i + 1).copied().unwrap_or(rows);
            SliceData { first_row: starts[i], rows: coded.by_ref().take(end - starts[i]).collect() }
        })
        .collect();
    let qp_sum = (0..h4).step_by(2).flat_map(|y| (0..w4).step_by(2).map(move |x| y * w4 + x)).map(|at| edges.qp[at] as i64).sum();
    let mut planes = planes.into_iter().map(|plane| plane.into_inner().unwrap());
    let planes = [(); 3].map(|_| planes.next().expect("three planes"));
    Done {
        reference: Reference { planes, poc: f.lists.current, motion: stored },
        slices,
        sao,
        error: errors.map(|e| e.into_inner()),
        qp_sum,
    }
}

fn tile<T>(plane: &Plane<T>, c: usize, column: usize, row: usize, ctb: usize) -> Tile {
    let n = ctb >> (c > 0) as usize;
    let (x, y) = (column * n, row * n);
    Tile { x, y, w: n.min(plane.width - x), h: n.min(plane.height - y) }
}

/// Undoes changes of samples that no filter may change.
fn put_back<T: Pixel>(edges: &Edges, made: &Plane<T>, c: usize, at: Tile, to: &mut [T], stride: usize) {
    let sub = (c > 0) as usize;
    for y in 0..at.h {
        for x in at.x..at.x + at.w {
            if edges.keep[((at.y + y) << sub) / 4 * edges.across + (x << sub) / 4] {
                to[y * stride + x] = made.data[made.at(x as isize, (at.y + y) as isize)];
            }
        }
    }
}

fn choose_sao<T: Pixel>(
    f: &Frame<T>, process: &Process, planes: &[Plane<T>; 3], edges: &Edges, starts: &[usize], columns: usize, rows: usize,
) -> Vec<SaoBlock> {
    let ctb = 1usize << f.rules.ctb;
    let statistics: Vec<Mutex<Vec<[Statistics; 3]>>> = (0..rows).map(|_| Mutex::default()).collect();
    let step = if f.tools.quick { 2 } else { 1 };
    if !f.stress {
        each(process.threads, rows, &|row| {
            let all = (0..columns).map(|column| {
                [0, 1, 2].map(|c| Statistics::of(&f.source[c], &planes[c], tile(&planes[c], c, column, row, ctb), f.depth, step))
            });
            *statistics[row].lock().unwrap() = all.collect();
        });
    }
    let mut blocks: Vec<SaoBlock> = Vec::with_capacity(columns * rows);
    let mut random = Random(f.lists.current as u32 * 31 + 7);
    for row in 0..rows {
        let statistics = statistics[row].lock().unwrap();
        for column in 0..columns {
            let at = row * columns + column;
            let left = if column > 0 { Some(blocks[at - 1]) } else { None };
            let above = if starts.contains(&row) { None } else { Some(blocks[at - columns]) };
            if f.stress {
                blocks.push(random.sao(left, above, f.depth));
                continue;
            }
            let (x, y) = (column * ctb, row * ctb);
            let qp = edges.qp[y / 4 * edges.across + x / 4] as i32;
            let worth = f.worth_of(qp);
            let price = Price { squares: worth.squares, weight: worth.weight };
            blocks.push(filter::decide(&statistics[column], left.as_ref(), above.as_ref(), &price, f.depth));
        }
    }
    blocks
}

impl Random {
    fn sao(&mut self, left: Option<SaoBlock>, above: Option<SaoBlock>, depth: u32) -> SaoBlock {
        match (self.below(4), left, above) {
            (0, Some(other), _) | (1, _, Some(other)) => return other,
            _ => {}
        }
        let most = 1 << (depth.min(10) - 5);
        let mut out = SaoBlock::default();
        let (luma, chroma) = (self.below(3) as u8, self.below(3) as u8);
        let class = self.below(4) as u8;
        for (c, sao) in out.iter_mut().enumerate() {
            sao.kind = if c == 0 { luma } else { chroma };
            if sao.kind == 0 {
                continue;
            }
            for (k, v) in sao.offsets.iter_mut().enumerate() {
                *v = self.below(most) as i8;
                if sao.kind == 2 && k > 1 || sao.kind == 1 && self.below(2) == 0 {
                    *v = -*v;
                }
            }
            sao.class = match sao.kind {
                1 => self.below(32) as u8,
                _ if c == 0 => self.below(4) as u8,
                _ => class,
            };
        }
        out
    }
}

/// What goes on from block to block of a row.
struct RowState {
    /// The quantiser of the last coding block.
    last_qp: i32,
    strides: [usize; 3],
    columns: usize,
    /// Whether a slice begins with the row.
    first: bool,
}

/// What the quantiser of blocks is told relative to (8.6.1).
#[derive(Clone, Copy, Default)]
struct Group {
    predicted: i32,
    /// Once it is told, or else there is nothing to quantise.
    told: Option<i32>,
}

impl RowState {
    /// Codes the next coding tree block and hands out all that came of it.
    fn block<'f, T: Pixel>(
        &mut self, f: &Frame<'f, T>, worker: &mut Worker<'f, T>, above: Option<&Line>, below: Option<&Line>, part: &mut Part<T>, recorder: &mut Recorder,
    ) {
        let ctb = 1usize << f.rules.ctb;
        let (x0, y0) = (worker.near.x, worker.near.y);
        let at = |x: usize, y: usize| (y + 1) * AROUND + 8 + x;
        if x0 > 0 {
            worker.near.advance();
            for c in 0..3 {
                let n = ctb >> (c > 0) as usize;
                for y in 0..=n {
                    worker.made[c][y * AROUND + 7] = worker.made[c][y * AROUND + 7 + n];
                }
            }
        }
        if let Some(line) = above {
            let end = (x0 + 2 * ctb).min(f.width);
            for x in (x0..end).step_by(4) {
                let mut cell = Cell::unpack([0, 1].map(|i| line.cells[x / 4][i].load(Relaxed)));
                if self.first {
                    cell.flags &= !CODED;
                }
                *worker.near.cell_mut((x - x0) as isize, -1) = cell;
            }
            for c in 0..3 {
                let sub = (c > 0) as usize;
                let to = &mut worker.made[c][8..];
                for (to, from) in to.iter_mut().zip(&line.samples[c][x0 >> sub..end >> sub]) {
                    *to = T::narrow(from.load(Relaxed));
                }
            }
        }
        let start = worker.models;
        worker.hints = Default::default();
        worker.random = Random(f.seed ^ (x0 as u32 * 7919 + y0 as u32 * 104_729 + f.lists.current as u32 * 1_299_709) | 1);
        if f.tools.quick && !f.rules.intra_only && !f.stress {
            worker.quick(f);
        } else {
            let plan = f.tools.guided.is_some() && !f.rules.intra_only && !f.stress;
            worker.planned = plan.then(|| worker.sketch(f));
            worker.node(f, 0, 0, f.rules.ctb);
        }
        let from = recorder.bins.len();
        let mut group = Group { predicted: self.last_qp, told: None };
        self.write(f, worker, recorder, (0, 0), f.rules.ctb, &mut group);
        // The models as the real coder will have them, but for offsets.
        let mut counter = Counter::new(start);
        replay(&recorder.bins[from..], &mut counter);
        worker.models = counter.models;

        // Into the picture.
        let (w, h) = (ctb.min(f.width - x0), ctb.min(f.height - y0));
        for c in 0..3 {
            let sub = (c > 0) as usize;
            let to = &mut part.planes[c][PAD + (x0 >> sub)..];
            copy(&worker.made[c][at(0, 0)..], AROUND, to, self.strides[c], w >> sub, h >> sub);
        }
        self.edges(f, worker, part, (w, h));
        let across = f.width.div_ceil(16);
        for y in (0..h).step_by(16) {
            for x in (0..w).step_by(16) {
                let cell = worker.near.cell(x as isize, y as isize);
                let mut stored = Stored { motion: cell.motion, poc: [0; 2] };
                if cell.flags & INTRA != 0 {
                    stored.motion = Motion::NONE;
                }
                for l in 0..2 {
                    if stored.motion.uses(l) {
                        stored.poc[l] = f.lists.poc[l][stored.motion.refs[l] as usize];
                    }
                }
                part.stored[y / 16 * across + (x0 + x) / 16] = stored;
            }
        }
        if let Some(line) = below.filter(|_| y0 + ctb < f.height) {
            for x in (0..w).step_by(4) {
                let packed = worker.near.cell(x as isize, ctb as isize - 1).pack();
                for i in 0..2 {
                    line.cells[(x0 + x) / 4][i].store(packed[i], Relaxed);
                }
            }
            for c in 0..3 {
                let sub = (c > 0) as usize;
                let from = &worker.made[c][at(0, (ctb >> sub) - 1)..][..w >> sub];
                for (to, v) in line.samples[c][x0 >> sub..].iter().zip(from) {
                    to.store(v.wide(), Relaxed);
                }
            }
        }
        debug_assert!(x0 / ctb < self.columns);
    }

    /// Notes the bins of a part of the quadtree, and finds the quantisers that a
    /// decoder takes for its blocks.
    fn write<T: Pixel>(
        &mut self, f: &Frame<T>, worker: &mut Worker<T>, recorder: &mut Recorder, (x, y): (usize, usize), log2: u8, group: &mut Group,
    ) {
        let size = 1usize << log2;
        let (px, py) = (worker.near.x + x, worker.near.y + y);
        if px >= f.width || py >= f.height {
            return;
        }
        let at = z(x, y);
        let cu = worker.cus[at / 4];
        let fits = px + size <= f.width && py + size <= f.height;
        let split = !fits || cu.log2 < log2;
        if fits && log2 > f.rules.min_cb {
            recorder.bin(split_ctx(&worker.near, x, y, f.rules.ctb - log2), split);
        }
        if log2 >= f.qp_block && f.qp_deltas {
            let known = |there: bool, x: isize, y: isize| if there { worker.near.cell(x, y).qp as i32 } else { self.last_qp };
            let left = known(x > 0, x as isize - 1, y as isize);
            let above = known(y > 0, x as isize, y as isize - 1);
            *group = Group { predicted: (left + above + 1) >> 1, told: None };
        }
        if split {
            let half = size / 2;
            for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                self.write(f, worker, recorder, (x + dx, y + dy), log2 - 1, group);
            }
            return;
        }
        let mut delta = (f.qp_deltas && group.told.is_none()).then(|| {
            let range = 52 + 6 * (f.depth as i32 - 8);
            let delta = cu.qp as i32 - group.predicted;
            // Around the range of quantisers, if that is shorter.
            let (least, most) = (-(26 + 3 * (f.depth as i32 - 8)), 25 + 3 * (f.depth as i32 - 8));
            if delta < least { delta + range } else if delta > most { delta - range } else { delta }
        });
        let had = delta.is_some();
        let levels = [0, 1, 2].map(|c| &worker.levels[c][if c == 0 { at * 16 } else { at * 4 }..]);
        write_cu(recorder, &f.rules, &cu, &worker.tu[at..], levels, &mut delta);
        if had && delta.is_none() {
            group.told = Some(cu.qp as i32);
        }
        let qp = if f.qp_deltas { group.told.unwrap_or(group.predicted) } else { f.qp };
        self.last_qp = qp;
        for cy in (y..y + size).step_by(4) {
            for cx in (x..x + size).step_by(4) {
                worker.near.cell_mut(cx as isize, cy as isize).qp = qp as i8;
            }
        }
    }

    /// Marks the edges of blocks in a coding tree block, by how strongly they are
    /// filtered (8.7.2.4), and notes its quantisers.
    fn edges<T: Pixel>(&self, f: &Frame<T>, worker: &Worker<T>, part: &mut Part<T>, (w, h): (usize, usize)) {
        const OF_TRANSFORM: u8 = 1;
        const OF_PREDICTION: u8 = 2;
        // For the left and the upper edges of 4x4 samples.
        let mut marks = [[0u8; 256]; 2];
        let mut mark = |x: usize, y: usize, w: usize, h: usize, kind: u8| {
            if x % 8 == 0 {
                (y / 4..(y + h) / 4).for_each(|y| marks[0][y * 16 + x / 4] |= kind);
            }
            if y % 8 == 0 {
                (x / 4..(x + w) / 4).for_each(|x| marks[1][y / 4 * 16 + x] |= kind);
            }
        };
        let mut at = 0;
        let end = 1usize << (2 * (f.rules.ctb - 2));
        let spread = |at: usize, bit: usize| (0..4).map(|i| (at >> (2 * i + bit) & 1) << i).sum::<usize>() * 4;
        while at < end {
            let (x, y) = (spread(at, 0), spread(at, 1));
            if x >= w || y >= h {
                at += 4;
                continue;
            }
            let cu = &worker.cus[at / 4];
            let size = 1usize << cu.log2;
            mark(x, y, size, size, OF_TRANSFORM | OF_PREDICTION);
            if !cu.intra {
                let (blocks, count) = cu.part.blocks(size);
                for &(bx, by, w, h) in &blocks[1..count] {
                    mark(x + bx, y + by, w, h, OF_PREDICTION);
                }
            }
            let cells = size * size / 16;
            if !cu.skip {
                let mut t = at;
                while t < at + cells {
                    let n = 1usize << (worker.tu[t] & TU_LOG2);
                    mark(spread(t, 0), spread(t, 1), n, n, OF_TRANSFORM);
                    t += n * n / 16;
                }
            }
            at += cells;
        }
        let across = f.width / 4;
        let (x0, y0) = (worker.near.x / 4, worker.near.y);
        for y in 0..h / 4 {
            for x in 0..w / 4 {
                let to = y * across + x0 + x;
                let cell = worker.near.cell(4 * x as isize, 4 * y as isize);
                part.qp[to] = cell.qp;
                part.keep[to] = cell.flags & LOSSLESS != 0;
                for way in 0..2 {
                    let marks = marks[way][y * 16 + x];
                    let border = if way == 0 { x0 + x == 0 } else { y0 + y == 0 };
                    if marks == 0 || border {
                        continue;
                    }
                    let (dx, dy) = ((way == 0) as isize, (way == 1) as isize);
                    let other = worker.near.cell(4 * (x as isize - dx), 4 * (y as isize - dy));
                    part.strength[way][to] = strength(f, cell, other, marks & OF_TRANSFORM != 0);
                }
            }
        }
    }
}

fn strength<T>(f: &Frame<T>, a: &Cell, b: &Cell, transform: bool) -> u8 {
    if (a.flags | b.flags) & INTRA != 0 {
        return 2;
    }
    if transform && (a.flags | b.flags) & LEVELS != 0 {
        return 1;
    }
    let far = |a: [i16; 2], b: [i16; 2]| a[0].abs_diff(b[0]) >= 4 || a[1].abs_diff(b[1]) >= 4;
    // Pictures by order count; a list without one has a number that none has.
    let pictures = |m: &Motion| [0, 1].map(|l| if m.uses(l) { f.lists.poc[l][m.refs[l] as usize] } else { i32::MIN });
    let (m, n) = (&a.motion, &b.motion);
    let (p, q) = (pictures(m), pictures(n));
    let straight = p == q && !far(m.mv[0], n.mv[0]) && !far(m.mv[1], n.mv[1]);
    let crossed = p == [q[1], q[0]] && !far(m.mv[0], n.mv[1]) && !far(m.mv[1], n.mv[0]);
    !(straight || crossed) as u8
}
