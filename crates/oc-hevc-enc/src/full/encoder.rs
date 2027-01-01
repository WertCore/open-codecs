//! Takes pictures, decides in which order and with which references to code them,
//! and puts the stream together.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use super::filter::Offsets;
use super::headers::{level, SliceHeader, Stream, IDR};
use super::motion::{Lists, Temporal, MAX_REFS};
use super::picture::{code, each, Done, Process};
use super::syntax::Rules;
use super::{worths, Frame, Reference, Tools, Weights};
use crate::kernels::Pixel;
use crate::video::{write_slice, Plane};
use crate::{Error, Result};

/// From quick to thorough.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Preset {
    Fastest,
    Faster,
    Fast,
    Medium,
    Slow,
    Slowest,
}

impl Preset {
    pub const ALL: [Preset; 6] =
        [Preset::Fastest, Preset::Faster, Preset::Fast, Preset::Medium, Preset::Slow, Preset::Slowest];

    pub fn name(self) -> &'static str {
        ["fastest", "faster", "fast", "medium", "slow", "slowest"][self as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RateControl {
    /// The same quantiser for all, from 0 (best) to 51, but for what the place of
    /// a picture between others suggests.
    Quantizer(i32),
}

#[derive(Clone, Debug)]
pub struct EncoderConfig {
    /// Even sizes up to 8192.
    pub width: usize,
    pub height: usize,
    /// Pictures per second, as a fraction.
    pub fps: (u32, u32),
    /// 8 or 10.
    pub bit_depth: u32,
    pub preset: Preset,
    pub rate: RateControl,
    /// The most pictures from one keyframe to the next.
    pub keyframe_interval: usize,
    /// Pictures from one that only refers to earlier ones to the next: 1, 2, 4 or
    /// 8.
    pub group: usize,
    pub threads: usize,
    pub slices: usize,
    /// Without any loss.
    pub lossless: bool,
    /// Primaries, transfer and matrix as in H.273.
    pub color: Option<[u8; 3]>,
    pub full_range: bool,
    /// Keep what a decoder shows, for [`Packet::picture`].
    pub reconstruct: bool,
    #[doc(hidden)]
    pub stress: Option<u32>,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        EncoderConfig {
            width: 0,
            height: 0,
            fps: (30, 1),
            bit_depth: 8,
            preset: Preset::Medium,
            rate: RateControl::Quantizer(28),
            keyframe_interval: 250,
            group: 8,
            threads: 0,
            slices: 1,
            lossless: false,
            color: None,
            full_range: false,
            reconstruct: false,
            stress: None,
        }
    }
}

/// A coded picture, in the order of the stream.
#[derive(Clone, Debug)]
pub struct Packet {
    /// NAL units without start codes or lengths.
    pub nals: Vec<Vec<u8>>,
    /// Which one of the pictures given in it is.
    pub index: usize,
    pub keyframe: bool,
    /// The mean quantiser.
    pub qp: f64,
    /// Sums of squared differences to the source, of each component.
    pub error: [u64; 3],
    /// What a decoder shows, if asked for.
    pub picture: Option<Vec<u16>>,
}

impl Packet {
    pub fn bytes(&self) -> usize {
        self.nals.iter().map(|nal| nal.len() + 4).sum()
    }
}

/// Codes pictures with 4:2:0 chroma.
pub struct Encoder {
    config: EncoderConfig,
    samples: Samples,
}

enum Samples {
    Eight(Inner<u8>),
    Ten(Inner<u16>),
}

impl Encoder {
    pub fn new(config: EncoderConfig) -> Result<Encoder> {
        let fits = |v: usize| v % 2 == 0 && (2..=8192).contains(&v);
        if !fits(config.width) || !fits(config.height) {
            return Err(Error::InvalidSize);
        }
        let RateControl::Quantizer(qp) = config.rate;
        if !(0..=51).contains(&qp) {
            return Err(Error::InvalidQp);
        }
        let samples = match config.bit_depth {
            8 => Samples::Eight(Inner::new(&config)),
            10 => Samples::Ten(Inner::new(&config)),
            _ => return Err(Error::InvalidDepth),
        };
        Ok(Encoder { config, samples })
    }

    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }

    /// The VPS, SPS and PPS.
    pub fn parameter_sets(&self) -> [Vec<u8>; 3] {
        match &self.samples {
            Samples::Eight(inner) => inner.stream.parameter_sets(),
            Samples::Ten(inner) => inner.stream.parameter_sets(),
        }
    }

    /// Takes the next picture with 8 bits: luma, Cb and Cr one after the other,
    /// without gaps. Gives back what is coded by now, which is often nothing and
    /// at other times several pictures.
    pub fn encode(&mut self, yuv: &[u8]) -> Result<Vec<Packet>> {
        let size = self.config.width * self.config.height * 3 / 2;
        match &mut self.samples {
            Samples::Eight(_) if yuv.len() < size => Err(Error::InputTooShort),
            Samples::Eight(inner) => Ok(inner.push(yuv)),
            Samples::Ten(_) => Err(Error::InvalidDepth),
        }
    }

    /// The same for 10 bits.
    pub fn encode_words(&mut self, yuv: &[u16]) -> Result<Vec<Packet>> {
        let size = self.config.width * self.config.height * 3 / 2;
        match &mut self.samples {
            Samples::Ten(_) if yuv.len() < size => Err(Error::InputTooShort),
            Samples::Ten(inner) => Ok(inner.push(yuv)),
            Samples::Eight(_) => Err(Error::InvalidDepth),
        }
    }

    /// The pictures that are not coded yet, after the last one was given.
    pub fn finish(&mut self) -> Vec<Packet> {
        match &mut self.samples {
            Samples::Eight(inner) => inner.finish(),
            Samples::Ten(inner) => inner.finish(),
        }
    }
}

/// A picture that waits.
struct Waiting<T> {
    index: usize,
    source: Arc<[Plane<T>; 3]>,
}

/// What a picture is to be.
struct Plan<T> {
    picture: Waiting<T>,
    poc: i32,
    /// How deep between others: 0 for those that only refer to earlier ones.
    layer: usize,
    key: bool,
    /// Whether others refer to it.
    referred: bool,
    /// Order counts of the references of both lists.
    lists: [Vec<i32>; 2],
    /// What to keep for this one and those that follow.
    keep: Vec<(i32, bool)>,
}

struct Inner<T> {
    config: EncoderConfig,
    tools: Tools,
    stream: Stream,
    process: Process,
    waiting: VecDeque<Waiting<T>>,
    taken: usize,
    /// Index of the last keyframe, and the order count of the last picture that
    /// only refers to earlier ones.
    key: usize,
    last: i32,
    known: Vec<Arc<Reference<T>>>,
}

fn tools(preset: Preset) -> Tools {
    let level = preset as usize;
    let at = |least: Preset| preset >= least;
    Tools {
        refs: [1, 1, 2, 2, 3, 4][level],
        halves: at(Preset::Medium),
        asymmetric: at(Preset::Slow),
        quarters: at(Preset::Fast),
        split_intra: at(Preset::Medium),
        split_inter: at(Preset::Medium),
        merge_tries: [1, 1, 2, 2, 3, 5][level],
        intra_tries: [
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [2, 2, 2, 1, 1],
            [3, 3, 3, 2, 1],
            [5, 5, 3, 3, 1],
            [8, 8, 5, 5, 2],
        ][level],
        all_modes: at(Preset::Slow),
        chroma_modes: at(Preset::Medium),
        intra_between: true,
        both: true,
        both_rounds: [0, 0, 1, 1, 2, 4][level],
        reach: [8, 16, 16, 32, 64, 64][level],
        fine: [0, 1, 1, 1, 2, 3][level],
        optimise: at(Preset::Fast),
        early_skip: !at(Preset::Medium),
        stop_at_skip: !at(Preset::Slowest),
    }
}

impl<T: Pixel> Inner<T> {
    fn new(config: &EncoderConfig) -> Inner<T> {
        let stress = config.stress;
        let mut tools = tools(config.preset);
        let bits = stress.map_or(0, |seed| seed.wrapping_mul(0x9E37_79B9) >> 7);
        let flag = |i: u32| bits >> i & 1 != 0;
        let pick = |i: u32, n: u32| bits >> i & (n - 1);
        // Sizes that stress picks: coding tree blocks of 16 to 64, and so on.
        let (ctb, min_cb) = match stress {
            Some(_) => {
                let ctb = 4 + pick(0, 4).min(2) as u8;
                (ctb, if flag(2) && flag(3) { 4 } else { 3 })
            }
            None => (6, 3),
        };
        let align = 1usize << min_cb;
        let coded = (config.width.next_multiple_of(align), config.height.next_multiple_of(align));
        let group = config.group.clamp(1, 8).next_power_of_two().min(8);
        if stress.is_some() {
            tools.refs = 1 + pick(4, 4) as usize;
        }
        let refs = tools.refs.min(MAX_REFS);
        let rules = Rules {
            intra_only: false,
            b_slice: false,
            ctb,
            min_cb,
            max_tb: if stress.is_some() { (ctb - flag(6) as u8).clamp(3, 5) } else { 5 },
            depth_intra: if stress.is_some() { pick(7, 4) as u8 } else { 2 }.min(ctb - 2),
            depth_inter: if stress.is_some() { pick(9, 4) as u8 } else { 1 + tools.asymmetric as u8 }.min(ctb - 2),
            asymmetric: stress.map_or(tools.asymmetric, |_| flag(11)),
            transform_skip: stress.map_or(false, |_| flag(12)),
            hide_signs: stress.map_or(!config.lossless, |_| flag(13)),
            bypass: stress.map_or(config.lossless, |_| flag(14)),
            refs: [1; 2],
            max_merge: if stress.is_some() { 1 + pick(15, 8).min(4) as u8 } else { 5 },
        };
        let fps = config.fps.0.max(1) as f64 / config.fps.1.max(1) as f64;
        let pictures = 6.min(refs + [1, 2, 3, 5][group.trailing_zeros() as usize]);
        let (level, high_tier) = level(coded, fps, 0, 0, pictures);
        let RateControl::Quantizer(qp) = config.rate;
        let stream = Stream {
            shown: (config.width, config.height),
            coded,
            rules,
            depth: config.bit_depth,
            strong: stress.map_or(true, |_| flag(18)),
            temporal: stress.map_or(true, |_| flag(19)),
            weighted: stress.map_or(!config.lossless, |_| flag(20)),
            sao: stress.map_or(!config.lossless, |_| flag(21)),
            parallel: if stress.is_some() { (2 + pick(22, 8)).min(ctb as u32) } else { 2 },
            qp,
            qp_block: stress.and_then(|_| flag(17).then(|| ctb - pick(5, 4).min((ctb - min_cb) as u32) as u8)),
            chroma_offsets: if stress.is_some() && flag(16) { [pick(3, 8) as i32 - 5, 4 - pick(8, 8) as i32] } else { [0; 2] },
            deblock: match stress {
                Some(_) if flag(10) && flag(4) => None,
                Some(_) if flag(8) => Some(Offsets { beta: pick(3, 8) as i32 - 4, tc: 3 - pick(9, 8) as i32 }),
                _ if config.lossless => None,
                _ => Some(Offsets::default()),
            },
            slices: config.slices > 1,
            wavefront: true,
            pictures,
            reordered: [0, 1, 2, 4][group.trailing_zeros() as usize],
            rate: config.fps,
            color: config.color,
            full_range: config.full_range,
            aspect: (0, 0),
            level,
            high_tier,
            buffer: None,
        };
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
        let process = Process {
            threads: if config.threads == 0 { cores } else { config.threads.min(64) },
            slices: config.slices.max(1),
            deblock: stream.deblock,
            sao: stream.sao,
            init_type: 0,
        };
        let config = EncoderConfig { group, ..config.clone() };
        Inner { config, tools, stream, process, waiting: VecDeque::new(), taken: 0, key: 0, last: 0, known: Vec::new() }
    }

    fn push(&mut self, yuv: &[T]) -> Vec<Packet> {
        let (w, h) = (self.config.width, self.config.height);
        let (cw, ch) = self.stream.coded;
        let (luma, chroma) = yuv.split_at(w * h);
        let (cb, cr) = chroma.split_at(w * h / 4);
        let load = |from: &[T], w: usize, h: usize, cw: usize, ch: usize| {
            let mut plane = Plane::new(cw, ch);
            for y in 0..ch {
                let at = plane.at(0, y as isize);
                let row = &mut plane.data[at..at + cw];
                let from = &from[y.min(h - 1) * w..][..w];
                row[..w].copy_from_slice(from);
                row[w..].fill(from[w - 1]);
            }
            plane
        };
        let source = [
            load(luma, w, h, cw, ch),
            load(cb, w / 2, h / 2, cw / 2, ch / 2),
            load(cr, w / 2, h / 2, cw / 2, ch / 2),
        ];
        self.waiting.push_back(Waiting { index: self.taken, source: Arc::new(source) });
        self.taken += 1;
        self.go_on(false)
    }

    fn finish(&mut self) -> Vec<Packet> {
        self.go_on(true)
    }

    /// Codes as many groups as can be decided on.
    fn go_on(&mut self, all: bool) -> Vec<Packet> {
        let mut out = Vec::new();
        while let Some(first) = self.waiting.front() {
            let interval = self.config.keyframe_interval.max(1);
            let index = first.index;
            if index == 0 || index - self.key >= interval {
                let picture = self.waiting.pop_front().expect("there is a first one");
                self.key = index;
                self.last = 0;
                let plan = Plan { picture, poc: 0, layer: 0, key: true, referred: true, lists: Default::default(), keep: Vec::new() };
                out.extend(self.code(vec![vec![plan]]));
                continue;
            }
            // Up to the next keyframe.
            let left = self.key + interval - index;
            if self.waiting.len() < self.config.group.min(left) && !all {
                break;
            }
            let size = self.config.group.min(left).min(self.waiting.len());
            // The largest power of two; what is left makes smaller groups.
            let size = if size.is_power_of_two() { size } else { size.next_power_of_two() / 2 };
            let group: Vec<_> = self.waiting.drain(..size).collect();
            let plans = self.plan(group);
            out.extend(self.code(plans));
        }
        out
    }

    /// Orders a group: the last one first, then those in the middle of others.
    /// Those of a layer do not need each other.
    fn plan(&mut self, group: Vec<Waiting<T>>) -> Vec<Vec<Plan<T>>> {
        let n = group.len() as i32;
        let base = self.last;
        let refs = self.tools.refs;
        // Order counts of earlier pictures that are still known, the last first.
        let mut past: Vec<i32> = self.known.iter().map(|r| r.poc).collect();
        past.sort_unstable_by(|a, b| b.cmp(a));
        let mut layers: Vec<Vec<Plan<T>>> = Vec::new();
        let mut group: Vec<Option<Waiting<T>>> = group.into_iter().map(Some).collect();
        let mut known = past.clone();
        let mut step = n;
        let mut layer = 0;
        while step >= 1 {
            let mut pictures = Vec::new();
            let here: Vec<i32> = if layer == 0 { vec![n] } else { (0..n / step).filter(|i| i % 2 == 1).map(|i| i * step).collect() };
            for at in &here {
                let poc = base + at;
                let near = |later: bool| {
                    let mut list: Vec<i32> = known.iter().copied().filter(|&p| (p > poc) == later && (layer < 2 || p >= base)).collect();
                    list.sort_unstable_by_key(|p| p.abs_diff(poc));
                    list
                };
                let (before, after) = (near(false), near(true));
                let most = if step > 1 || layer == 0 { refs } else { refs.min(2) };
                let take = |a: &[i32], b: &[i32]| a.iter().chain(b).copied().take(most).collect::<Vec<_>>();
                let lists = if layer == 0 { [take(&before, &[]), Vec::new()] } else { [take(&before, &after), take(&after, &before)] };
                let picture = group[*at as usize - 1].take().expect("each has one place");
                pictures.push(Plan { picture, poc, layer, key: false, referred: step > 1 || layer == 0, lists, keep: Vec::new() });
            }
            known.extend(here.iter().map(|at| base + at));
            layers.push(pictures);
            step /= 2;
            layer += 1;
        }
        self.last = base + n;
        // What is needed from each picture on, and the last ones for later groups.
        let room = self.stream.pictures - 1;
        let mut all: Vec<&mut Plan<T>> = layers.iter_mut().flatten().collect();
        let mut needed: Vec<i32> = vec![base + n];
        let mut later: Vec<Vec<i32>> = Vec::new();
        for plan in all.iter().rev() {
            for &poc in plan.lists.iter().flatten() {
                if !needed.contains(&poc) {
                    needed.push(poc);
                }
            }
            later.push(needed.clone());
        }
        later.reverse();
        let mut coded = past;
        for (plan, mut needed) in all.iter_mut().zip(later) {
            // Older ones as long as there is room.
            for &poc in &coded {
                if needed.len() < room && !needed.contains(&poc) && poc <= base && coded.iter().filter(|&&p| p > poc && p <= base).count() < refs {
                    needed.push(poc);
                }
            }
            needed.retain(|poc| coded.contains(poc));
            plan.keep = needed.iter().map(|&poc| (poc, plan.lists.iter().flatten().any(|&p| p == poc))).collect();
            coded.retain(|poc| needed.contains(poc));
            if plan.referred {
                coded.push(plan.poc);
            }
        }
        layers
    }

    fn code(&mut self, layers: Vec<Vec<Plan<T>>>) -> Vec<Packet> {
        let mut out = Vec::new();
        for layer in layers {
            let layer: Vec<Plan<T>> = layer;
            if layer[0].key {
                self.known.clear();
            }
            // Threads are shared among pictures that do not need each other.
            let threads = self.process.threads.div_ceil(layer.len());
            let results: Vec<Mutex<Option<(Done<T>, SliceHeader)>>> = layer.iter().map(|_| Mutex::new(None)).collect();
            each(self.process.threads, layer.len(), &|i| {
                *results[i].lock().unwrap() = Some(self.one(&layer[i], threads));
            });
            for (plan, result) in layer.into_iter().zip(results) {
                let (done, header) = result.into_inner().unwrap().expect("all are coded");
                out.push(self.packet(&plan, &done, &header));
                self.known.retain(|r| plan.keep.iter().any(|k| k.0 == r.poc));
                if plan.referred {
                    self.known.push(Arc::new(done.reference));
                }
            }
        }
        out
    }

    fn packet(&self, plan: &Plan<T>, done: &Done<T>, header: &SliceHeader) -> Packet {
        let mut nals = Vec::new();
        if plan.key {
            nals.extend(self.stream.parameter_sets());
        }
        for slice in &done.slices {
            let w = self.stream.slice(header, slice.first_row, done.sao);
            nals.push(write_slice(header.kind, w, &slice.rows));
        }
        let (w, h) = self.stream.shown;
        let picture = self.config.reconstruct.then(|| {
            let mut out = Vec::with_capacity(w * h * 3 / 2);
            for (plane, sub) in done.reference.planes.iter().zip([0, 1, 1]) {
                for y in 0..h >> sub {
                    out.extend(plane.data[plane.at(0, y as isize)..][..w >> sub].iter().map(|v| v.wide()));
                }
            }
            out
        });
        let blocks = self.stream.coded.0 / 8 * (self.stream.coded.1 / 8);
        Packet {
            nals,
            index: plan.picture.index,
            keyframe: plan.key,
            qp: done.qp_sum as f64 / blocks as f64,
            error: done.error,
            picture,
        }
    }

    /// Codes one picture.
    fn one(&self, plan: &Plan<T>, threads: usize) -> (Done<T>, SliceHeader) {
        let stream = &self.stream;
        let config = &self.config;
        let find = |poc: i32| -> &Reference<T> {
            self.known.iter().find(|r| r.poc == poc).expect("references are kept")
        };
        let b_slice = !plan.lists[1].is_empty();
        let mut lists = Lists { b_slice, current: plan.poc, ..Lists::default() };
        for l in 0..2 {
            lists.count[l] = plan.lists[l].len();
            lists.poc[l][..plan.lists[l].len()].copy_from_slice(&plan.lists[l]);
        }
        let references = [0, 1].map(|l| plan.lists[l].iter().map(|&poc| find(poc)).collect::<Vec<_>>());
        let searched = [0, 1].map(|l| references[l].iter().map(|r| &r.planes[0]).collect::<Vec<_>>());
        let RateControl::Quantizer(base) = config.rate;
        let mut qp = (base + if plan.key { 0 } else { [1, 2, 3, 4][plan.layer] }).clamp(0, 51);
        let (w16, h16) = (stream.coded.0.div_ceil(16), stream.coded.1.div_ceil(16));
        let mut qps = Vec::new();
        let mut from_l0 = true;
        let mut init_flag = false;
        let mut weights = None;
        let mut temporal = stream.temporal && !plan.key;
        let seed = config.stress.map_or(0, |s| s.wrapping_mul(2_654_435_761) ^ plan.picture.index as u32);
        let mut collocated = 0;
        if config.stress.is_some() {
            let mut random = super::Random(seed | 1);
            (0..4).for_each(|_| { random.below(2); });
            from_l0 = !b_slice || random.below(2) == 0;
            init_flag = random.below(2) == 0;
            temporal &= random.below(4) != 0;
            collocated = random.below(lists.count[!from_l0 as usize].max(1));
            qp = (qp + random.below(5) as i32 - 2).clamp(0, 51);
            qps = (0..w16 * h16).map(|_| (qp + random.below(25) as i32 - 12).clamp(0, 51) as i8).collect();
            if stream.weighted && random.below(3) > 0 {
                let mut table = Weights { denominator: [random.below(8) as u32, random.below(8) as u32], ..Weights::default() };
                for value in table.values.iter_mut().flatten() {
                    for (c, v) in value.iter_mut().enumerate() {
                        let one = 1 << table.denominator[(c > 0) as usize];
                        *v = match random.below(3) {
                            0 => (one, 0),
                            _ => {
                                let offset = (random.below(256) as i32 - 128) << (config.bit_depth - 8);
                                let weight = (one + random.below(256) as i32 - 128).clamp(-128, 255).min(one + 127);
                                // Offsets of chroma are told relative to the weight.
                                let told = (offset >> (config.bit_depth - 8)) - 128 + ((128 * weight) >> table.denominator[1]);
                                if c > 0 && !(-512..512).contains(&told) { (one, 0) } else { (weight, offset) }
                            }
                        };
                    }
                }
                weights = Some(table);
            }
        }
        let qp_deltas = stream.qp_block.is_some();
        let rules = Rules { intra_only: plan.key, b_slice, refs: lists.count.map(|n| n as u8), ..stream.rules };
        // B slices start from the other kind of models with the flag.
        let init_type = if plan.key { 0 } else if b_slice != init_flag { 2 } else { 1 };
        let worth = worths(stream.depth, stream.chroma_offsets, [0.6, 0.6, 0.65, 0.7, 0.8][if plan.key { 0 } else { plan.layer + 1 }]);
        let source_list = references[!from_l0 as usize].get(collocated).copied();
        let frame = Frame {
            rules,
            tools: &self.tools,
            width: stream.coded.0,
            height: stream.coded.1,
            depth: stream.depth,
            strong: stream.strong,
            parallel: stream.parallel,
            temporal: Temporal {
                enabled: temporal,
                from_l0,
                poc: source_list.map_or(0, |r| r.poc),
                ctb_log2: rules.ctb as u32,
                width: stream.coded.0 as i32,
                height: stream.coded.1 as i32,
            },
            lists,
            source: &plan.picture.source,
            collocated: source_list.filter(|_| temporal),
            references,
            searched,
            weights,
            qp,
            qps: &qps,
            qp_deltas,
            qp_block: stream.qp_block.unwrap_or(rules.ctb),
            chroma_offsets: stream.chroma_offsets,
            worth: &worth,
            stress: config.stress.is_some(),
            seed,
        };
        let process = Process { threads, init_type, ..self.process };
        let done = code(&frame, &process);
        let header = SliceHeader {
            kind: if plan.key { IDR } else { plan.referred as u8 },
            intra: plan.key,
            lists,
            keep: plan.keep.clone(),
            temporal,
            from_l0,
            collocated,
            init_flag,
            weights,
            qp,
        };
        (done, header)
    }
}
