//! Takes pictures, decides in which order and with which references to code them,
//! and puts the stream together.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use super::ahead::{Look, Moves};
use super::filter::Offsets;
use super::headers::{level, SliceHeader, Stream, IDR};
use super::motion::{Lists, Temporal, MAX_REFS};
use super::picture::{code, each, Done, Process};
use super::plan::{Plan, Waiting};
use super::rate::{Buffer, Rate, Statistic};
use super::syntax::Rules;
use super::weights::{weigh, Weights};
use super::{worths, Frame, Reference, Tools};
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
    /// About the same quality for all, on the scale of quantisers: parts that
    /// others are predicted from get a better one, and busy parts a worse one.
    Quality(f32),
    /// Bits per second on the mean.
    Bitrate(u64),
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
    /// What the stream must fit into, for any control of the rate but
    /// [`RateControl::Quantizer`].
    pub buffer: Option<Buffer>,
    /// Say in the stream how that buffer is filled.
    pub signal_buffer: bool,
    /// From [`Encoder::statistics`] after coding the same pictures once, for a
    /// better distribution of bits.
    pub first_pass: Vec<Statistic>,
    /// The most pictures from one keyframe to the next.
    pub keyframe_interval: usize,
    /// Pictures from one that only refers to earlier ones to the next: 1, 2, 4 or
    /// 8.
    pub group: usize,
    /// Pictures to look at before the one that is coded is decided on.
    pub lookahead: usize,
    /// A keyframe where the scene changes.
    pub scene_cuts: bool,
    /// How much quantisers follow what others are predicted from, and how busy a
    /// block is; 1 is usual. Not with [`RateControl::Quantizer`].
    pub tree: f32,
    pub adaptive: f32,
    /// Explicit weights for references in fades.
    pub weighted: bool,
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
            buffer: None,
            signal_buffer: false,
            first_pass: Vec::new(),
            keyframe_interval: 250,
            group: 8,
            lookahead: 24,
            scene_cuts: true,
            tree: 1.0,
            adaptive: 1.0,
            weighted: true,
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

    fn bits(&self) -> f64 {
        self.bytes() as f64 * 8.0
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
        match config.rate {
            RateControl::Quantizer(qp) if (0..=51).contains(&qp) => {}
            RateControl::Quality(qp) if (0.0..=51.0).contains(&qp) => {}
            RateControl::Bitrate(bits) => {
                if !(1000..=8_000_000_000).contains(&bits) {
                    return Err(Error::InvalidRate);
                }
            }
            _ => return Err(Error::InvalidQp),
        }
        for (name, v) in [("tree", config.tree), ("adaptive", config.adaptive)] {
            if !(0.0..=10.0).contains(&v) {
                return Err(Error::InvalidOption(name));
            }
        }
        if config.first_pass.iter().any(|s| !(-60.0..=60.0).contains(&s.base) || s.bits > 1 << 40) {
            return Err(Error::InvalidOption("first_pass"));
        }
        let (n, d) = config.fps;
        if n == 0 || d == 0 || !(0.1..=1000.0).contains(&(n as f64 / d as f64)) {
            return Err(Error::InvalidRate);
        }
        if let Some(buffer) = config.buffer {
            let least = match config.rate {
                RateControl::Quantizer(_) => return Err(Error::InvalidRate),
                RateControl::Bitrate(bits) => bits,
                _ => 1000,
            };
            // At least what a picture has on the mean.
            let small = buffer.size < 1000 || (buffer.size as f64) < 2.0 * buffer.rate as f64 * d as f64 / n as f64;
            if buffer.rate < least || small || buffer.size.max(buffer.rate) > 1 << 36 || config.lossless {
                return Err(Error::InvalidRate);
            }
        }
        if config.signal_buffer && config.buffer.is_none() {
            return Err(Error::InvalidRate);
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

    /// The VPS, SPS and all PPS.
    pub fn parameter_sets(&self) -> Vec<Vec<u8>> {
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

    /// What each picture took, in the order that they were given.
    pub fn statistics(&self) -> Vec<Statistic> {
        let mut all = match &self.samples {
            Samples::Eight(inner) => inner.statistics.clone(),
            Samples::Ten(inner) => inner.statistics.clone(),
        };
        all.sort_unstable_by_key(|s| s.index);
        all
    }

    /// The pictures that are not coded yet, after the last one was given.
    pub fn finish(&mut self) -> Vec<Packet> {
        match &mut self.samples {
            Samples::Eight(inner) => inner.finish(),
            Samples::Ten(inner) => inner.finish(),
        }
    }
}

/// A picture that others can refer to.
pub struct Known<T> {
    pub index: usize,
    pub reference: Reference<T>,
    pub source: Arc<[Plane<T>; 3]>,
    pub look: Arc<Look<T>>,
}

/// A coded picture.
pub struct Coded<T> {
    pub packet: Packet,
    pub known: Arc<Known<T>>,
}

pub struct Inner<T> {
    pub config: EncoderConfig,
    pub tools: Tools,
    pub stream: Stream,
    pub process: Process,
    /// Pictures that were not looked at yet, by index, and those that were.
    pub fresh: Vec<(usize, Arc<[Plane<T>; 3]>)>,
    pub waiting: VecDeque<Waiting<T>>,
    /// The pictures of the last group that lie between others.
    pub open: Vec<Vec<Plan<T>>>,
    /// Order counts of the pictures that are known after that group.
    pub held: Vec<i32>,
    pub taken: usize,
    /// Index of the last keyframe, and the order count of the last picture that
    /// only refers to earlier ones.
    pub key: usize,
    pub last: i32,
    pub known: Vec<Arc<Known<T>>>,
    /// By the indices of two pictures: where the blocks of the first are from in
    /// the second.
    pub moves: HashMap<(usize, usize), Arc<Moves>>,
    /// Of all pictures that may still be needed, by their indices.
    pub looks: HashMap<usize, Arc<Look<T>>>,
    pub rate: Rate,
    pub statistics: Vec<Statistic>,
    /// What pictures cost to predict from the one before, on the mean of the last.
    pub usual: f64,
    /// Coded pictures, and the one that the buffer was described at last.
    pub coded: usize,
    pub described: usize,
}

/// What each preset tries. By measurements on a dozen clips: each step takes about
/// one and a half to three times as long as the one before.
fn tools(preset: Preset) -> Tools {
    let level = preset as usize;
    let at = |least: Preset| preset >= least;
    Tools {
        refs: [1, 1, 1, 1, 2, 3][level],
        halves: at(Preset::Medium),
        asymmetric: at(Preset::Medium),
        quarters: at(Preset::Faster),
        split_intra: at(Preset::Slow),
        split_inter: at(Preset::Faster),
        merge_tries: [1, 1, 1, 1, 2, 3][level],
        intra_tries: [[1; 5], [1; 5], [1; 5], [1; 5], [2, 2, 2, 2, 1], [4, 4, 3, 3, 1]][level],
        all_modes: at(Preset::Slowest),
        chroma_modes: at(Preset::Slowest),
        intra_between: true,
        both: true,
        both_rounds: [0, 0, 0, 1, 2, 2][level],
        reach: 32,
        fine: if at(Preset::Slowest) { 2 } else { 0 },
        quick: !at(Preset::Fast),
        guided: match preset {
            Preset::Fast | Preset::Medium => Some([0, 0]),
            Preset::Slow => Some([1, 1]),
            _ => None,
        },
        still: 64,
        small: if at(Preset::Faster) { 0 } else { 8 },
        merges: if at(Preset::Faster) { 5 } else { 2 },
        around: at(Preset::Faster),
        optimise: at(Preset::Faster),
        early_skip: false,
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
            transform_skip: stress.map_or(config.preset >= Preset::Faster && !config.lossless, |_| flag(12)),
            hide_signs: stress.map_or(!config.lossless, |_| flag(13)),
            bypass: stress.map_or(config.lossless, |_| flag(14)),
            refs: [1; 2],
            max_merge: if stress.is_some() { 1 + pick(15, 8).min(4) as u8 } else { 5 },
        };
        let fps = config.fps.0.max(1) as f64 / config.fps.1.max(1) as f64;
        let pictures = 6.min(refs + [1, 2, 3, 5][group.trailing_zeros() as usize]);
        let (bits, size) = config.buffer.map_or((0, 0), |b| (b.rate, b.size));
        let bits = if let RateControl::Bitrate(mean) = config.rate { bits.max(mean) } else { bits };
        let (level, high_tier) = level(coded, fps, bits, size, pictures);
        let own_qps = !matches!(config.rate, RateControl::Quantizer(_)) && !config.lossless;
        let qp = match config.rate {
            RateControl::Quantizer(qp) => qp,
            RateControl::Quality(qp) => qp.round() as i32,
            RateControl::Bitrate(_) => 30,
        };
        let target = if let RateControl::Bitrate(bits) = config.rate { bits as f64 / fps } else { 0.0 };
        let told = config.buffer.map(|b| {
            let (rate, size) = Stream::told_buffer((b.rate, b.size));
            Buffer { rate, size, ..b }
        });
        let rate = Rate::new(target, fps, told, config.first_pass.clone());
        let stream = Stream {
            shown: (config.width, config.height),
            coded,
            rules,
            depth: config.bit_depth,
            strong: stress.map_or(true, |_| flag(18)),
            temporal: stress.map_or(true, |_| flag(19)),
            weighted: stress.map_or(config.weighted && !config.lossless, |_| flag(20)),
            sao: stress.map_or(!config.lossless, |_| flag(21)),
            parallel: if stress.is_some() { (2 + pick(22, 8)).min(ctb as u32) } else { 2 },
            qp,
            qp_block: match stress {
                Some(_) => flag(17).then(|| ctb - pick(5, 4).min((ctb - min_cb) as u32) as u8),
                None => own_qps.then_some(4),
            },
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
            buffer: told.filter(|_| config.signal_buffer).map(|b| (b.rate, b.size, b.constant)),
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
        Inner { config, tools, stream, process, fresh: Vec::new(), waiting: VecDeque::new(), open: Vec::new(), held: Vec::new(), taken: 0, key: 0, last: 0, known: Vec::new(), moves: HashMap::new(), looks: HashMap::new(), rate, statistics: Vec::new(), usual: 0.0, coded: 0, described: 0 }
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
        self.fresh.push((self.taken, Arc::new(source)));
        self.taken += 1;
        let ahead = if self.config.stress.is_some() { 0 } else { self.config.lookahead.min(250) };
        if self.waiting.len() + self.fresh.len() < self.config.group + ahead {
            return Vec::new();
        }
        self.look_at_fresh();
        self.go_on(false)
    }

    /// Looks at the pictures that came since the last time, all at once.
    fn look_at_fresh(&mut self) {
        let fresh = std::mem::take(&mut self.fresh);
        let looks: Vec<Mutex<Option<Look<T>>>> = fresh.iter().map(|_| Mutex::new(None)).collect();
        each(self.process.threads, fresh.len(), &|i| {
            *looks[i].lock().unwrap() = Some(Look::new(&fresh[i].1, self.stream.depth));
        });
        let first = self.taken - fresh.len();
        for ((index, source), look) in fresh.into_iter().zip(looks) {
            let look = Arc::new(look.into_inner().unwrap().expect("all were looked at"));
            self.looks.insert(index, look.clone());
            self.waiting.push_back(Waiting { index, source, look, cut: false });
        }
        if self.config.stress.is_some() {
            return;
        }
        let pairs: Vec<_> = (first.max(1)..self.taken).map(|i| (i, i - 1)).collect();
        self.find_moves(&pairs);
        for &(index, _) in &pairs {
            let cut = self.is_cut(index) && self.config.scene_cuts;
            let at = self.waiting.len() - (self.taken - index);
            self.waiting[at].cut = cut;
        }
    }

    fn finish(&mut self) -> Vec<Packet> {
        self.look_at_fresh();
        self.go_on(true)
    }

    /// Codes as many groups as can be decided on.
    fn go_on(&mut self, all: bool) -> Vec<Packet> {
        let mut out = Vec::new();
        let ahead = if self.config.stress.is_some() { 0 } else { self.config.lookahead.min(250) };
        while !self.waiting.is_empty() && (all || self.waiting.len() >= self.config.group + ahead) {
            let size = self.next_size(0, self.key);
            let (group, key) = match size {
                None => (1, true),
                Some(size) => (size, false),
            };
            let group: Vec<_> = self.waiting.drain(..group).collect();
            let mut layers = if key {
                let picture = group.into_iter().next().expect("there is a first one");
                self.key = picture.index;
                self.last = 0;
                self.held = vec![0];
                vec![vec![Plan::new(picture, 0, 0, true, true, Default::default())]]
            } else {
                self.plan(group)
            };
            self.quantisers(&mut layers, all);
            out.extend(self.run(layers));
            let oldest = self.known.iter().map(|k| k.index).min().unwrap_or(0);
            self.moves.retain(|(from, to), _| *from >= oldest && *to >= oldest);
            self.looks.retain(|index, _| *index >= oldest);
        }
        if all {
            let open = std::mem::take(&mut self.open);
            let coded = self.between(&open);
            out.extend(self.account(open, coded));
        }
        out
    }

    /// Codes a group. Its first picture only needs the first one of the group before,
    /// whose other pictures are coded at the same time; so those of this one are
    /// left for the next time. With a buffer, everything goes in the order of the
    /// stream.
    fn run(&mut self, mut layers: Vec<Vec<Plan<T>>>) -> Vec<Packet> {
        if self.rate.buffer.is_some() {
            return self.fitted(layers);
        }
        let first = layers.remove(0);
        let open = std::mem::replace(&mut self.open, layers);
        let threads = self.process.threads;
        let (between, one) = if open.is_empty() || threads == 1 {
            (self.between(&open), self.one(&first[0], &self.known, threads))
        } else {
            std::thread::scope(|scope| {
                let between = scope.spawn(|| self.between(&open));
                let one = self.one(&first[0], &self.known, threads);
                (between.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)), one)
            })
        };
        let mut out = self.account(open, between);
        out.extend(self.account(vec![first], vec![one]));
        out
    }

    /// Codes the pictures of a group that lie between others.
    fn between(&self, layers: &[Vec<Plan<T>>]) -> Vec<Coded<T>> {
        let mut known = self.known.clone();
        let mut out = Vec::new();
        for layer in layers {
            // More threads than there are, as they wait for each other.
            let threads = (2 * self.process.threads).div_ceil(layer.len()).min(self.process.threads);
            let results: Vec<Mutex<Option<Coded<T>>>> = layer.iter().map(|_| Mutex::new(None)).collect();
            each(self.process.threads, layer.len(), &|i| {
                *results[i].lock().unwrap() = Some(self.one(&layer[i], &known, threads));
            });
            for result in results {
                let coded = result.into_inner().unwrap().expect("all are coded");
                known.push(coded.known.clone());
                out.push(coded);
            }
        }
        out
    }

    /// Codes a group so that each picture fits into the buffer.
    fn fitted(&mut self, layers: Vec<Vec<Plan<T>>>) -> Vec<Packet> {
        let mut out = Vec::new();
        for mut plan in layers.into_iter().flatten() {
            let mut coded = self.one(&plan, &self.known, self.process.threads);
            // Again with a higher quantiser as long as it does not fit.
            while let Some(buffer) = self.rate.buffer {
                let (bits, room) = (coded.packet.bits(), buffer.room() * 0.98);
                if bits <= room || plan.offsets.is_empty() || plan.starved {
                    break;
                }
                if plan.qps.iter().all(|&q| q == 51) {
                    plan.starved = true;
                } else {
                    plan.quantise(plan.base + (6.0 * (bits / room.max(1000.0)).log2()).clamp(1.0, 12.0));
                }
                coded = self.one(&plan, &self.known, self.process.threads);
            }
            out.extend(self.account(vec![vec![plan]], vec![coded]));
        }
        out
    }

    /// Takes note of coded pictures, in the order of the stream.
    fn account(&mut self, layers: Vec<Vec<Plan<T>>>, coded: Vec<Coded<T>>) -> Vec<Packet> {
        let mut out = Vec::new();
        for (plan, coded) in layers.into_iter().flatten().zip(coded) {
            let Coded { mut packet, known } = coded;
            let bits = packet.bits();
            self.statistics.push(Statistic { index: packet.index, bits: bits as u64, class: plan.expected.class, base: plan.base as f32 });
            self.rate.coded(&plan.expected, plan.base, bits);
            self.describe(&plan, &mut packet);
            out.push(packet);
            self.known.retain(|k| plan.keep.iter().any(|keep| !plan.key && keep.0 == k.reference.poc));
            if plan.referred {
                self.known.push(known);
            }
        }
        out
    }

    /// Takes a picture out of the buffer, and says in the stream how full it was and
    /// when that happens.
    fn describe(&mut self, plan: &Plan<T>, packet: &mut Packet) {
        let number = self.coded;
        self.coded += 1;
        let Some(buffer) = &mut self.rate.buffer else { return };
        let (size, before) = (buffer.size, buffer.bits);
        let signal = self.config.signal_buffer;
        if signal {
            let mut messages = Vec::new();
            // A clock with 90000 steps per second.
            let fps = self.config.fps.0 as f64 / self.config.fps.1 as f64;
            let steps = |bits: f64| (bits / (buffer.more * fps) * 90000.0) as u32;
            if plan.key {
                // For as long as it takes to fill it so far, and to fill the rest.
                messages.push(self.stream.buffering(steps(before).max(1), steps(size - before)));
            }
            let removal = (number - self.described).max(1) as u32;
            let output = plan.picture.index as i64 + self.stream.reordered as i64 - number as i64;
            messages.push(self.stream.timing(removal, output.max(0) as u32));
            if plan.key {
                self.described = number;
            }
            let at = packet.nals.iter().position(|nal| nal[0] >> 1 < 32).unwrap_or(0);
            packet.nals.splice(at..at, messages);
        }
        let bits = packet.bits();
        let missing = (buffer.take(bits) / 8.0) as usize;
        if missing > 7 {
            // Filler data (7.3.2.8) up to the rate, with its start code.
            let mut filler = vec![0xff; missing - 4];
            filler[0] = 38 << 1;
            filler[1] = 1;
            filler[missing - 5] = 0x80;
            packet.nals.push(filler);
        }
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

    /// Codes one picture, of those that are `known` as far as it refers to others.
    fn one(&self, plan: &Plan<T>, known: &[Arc<Known<T>>], threads: usize) -> Coded<T> {
        let stream = &self.stream;
        let config = &self.config;
        let find = |poc: i32| -> &Known<T> {
            known.iter().find(|k| k.reference.poc == poc).expect("references are kept")
        };
        let b_slice = !plan.lists[1].is_empty();
        let mut lists = Lists { b_slice, current: plan.poc, ..Lists::default() };
        for l in 0..2 {
            lists.count[l] = plan.lists[l].len();
            lists.poc[l][..plan.lists[l].len()].copy_from_slice(&plan.lists[l]);
        }
        let known = [0, 1].map(|l| plan.lists[l].iter().map(|&poc| find(poc)).collect::<Vec<_>>());
        let references = [0, 1].map(|l| known[l].iter().map(|k| &k.reference).collect::<Vec<_>>());
        let mut qp = plan.qp;
        let (w16, h16) = (stream.coded.0.div_ceil(16), stream.coded.1.div_ceil(16));
        let mut qps = plan.qps.clone();
        let mut from_l0 = true;
        let mut init_flag = false;
        let mut weights = if stream.weighted && config.stress.is_none() { self.weights(plan, &known) } else { None };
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
                weights = Some(Weights::any(&mut random, config.bit_depth));
            }
        }
        let qp_deltas = stream.qp_block.is_some();
        let rules = Rules { intra_only: plan.key, b_slice, refs: lists.count.map(|n| n as u8), ..stream.rules };
        // B slices start from the other kind of models with the flag.
        let init_type = if plan.key { 0 } else if b_slice != init_flag { 2 } else { 1 };
        let worth = worths(stream.depth, stream.chroma_offsets, [0.6, 0.6, 0.65, 0.7, 0.8][if plan.key { 0 } else { plan.layer + 1 }]);
        // Luma with its weight, to look for blocks in.
        let changed: [Vec<Option<Plane<T>>>; 2] = [0, 1].map(|l| {
            let one = |(i, r): (usize, &&Reference<T>)| {
                let table = weights.as_ref()?;
                let (weight, offset) = table.of(l, i, 0);
                let denominator = table.denominator[0];
                ((weight, offset) != Weights::NEUTRAL(denominator)).then(|| weigh(&r.planes[0], weight, denominator, offset, stream.depth))
            };
            references[l].iter().enumerate().map(one).collect()
        });
        let searched = [0, 1].map(|l| {
            let planes = references[l].iter().zip(&changed[l]);
            planes.map(|(r, changed)| changed.as_ref().unwrap_or(&r.planes[0])).collect::<Vec<_>>()
        });
        let moves = [0, 1].map(|l| {
            let all = plan.moves[l].iter().map(|m| m.as_deref());
            all.chain(std::iter::repeat(None)).take(references[l].len()).collect::<Vec<_>>()
        });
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
            moves,
            weights,
            intra_costs: &plan.picture.look.intra,
            qp,
            qps: &qps,
            qp_deltas,
            qp_block: stream.qp_block.unwrap_or(rules.ctb),
            chroma_offsets: stream.chroma_offsets,
            worth: &worth,
            starved: plan.starved,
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
        let packet = self.packet(plan, &done, &header);
        let Waiting { index, source, look, .. } = &plan.picture;
        let known = Known { index: *index, reference: done.reference, source: source.clone(), look: look.clone() };
        Coded { packet, known: Arc::new(known) }
    }

}

