//! What becomes of each picture: where groups begin and end, which pictures are
//! predicted from which, and their quantisers.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::ahead::{pass_on, Look, Moves};
use super::encoder::{Inner, RateControl};
use super::picture::each;
use super::rate::Expected;
use crate::kernels::Pixel;
use crate::video::Plane;

/// A picture that waits.
pub struct Waiting<T> {
    pub index: usize,
    pub source: Arc<[Plane<T>; 3]>,
    pub look: Arc<Look<T>>,
    /// Whether the scene changes with it.
    pub cut: bool,
}

/// What a picture is to be.
pub struct Plan<T> {
    pub picture: Waiting<T>,
    pub poc: i32,
    /// How deep between others: 0 for those that only refer to earlier ones.
    pub layer: usize,
    pub key: bool,
    /// Whether others refer to it.
    pub referred: bool,
    /// Order counts of the references of both lists.
    pub lists: [Vec<i32>; 2],
    /// What to keep for this one and those that follow.
    pub keep: Vec<(i32, bool)>,
    /// What was found in those references before.
    pub moves: [Vec<Option<Arc<Moves>>>; 2],
    /// The quantiser of the slice, and of blocks of 16x16 if they have their own.
    pub qp: i32,
    pub qps: Vec<i8>,
    /// What the blocks differ by, from what, and what is expected of it.
    pub offsets: Vec<f32>,
    pub base: f64,
    pub expected: Expected,
    /// Without any residual, as there is no room for it.
    pub starved: bool,
}

impl<T> Plan<T> {
    pub fn new(picture: Waiting<T>, poc: i32, layer: usize, key: bool, referred: bool, lists: [Vec<i32>; 2]) -> Plan<T> {
        let expected = Expected { index: picture.index, class: if key { 0 } else { layer + 1 }, work: 0.0 };
        Plan {
            picture,
            poc,
            layer,
            key,
            referred,
            lists,
            keep: Vec::new(),
            moves: Default::default(),
            qp: 0,
            qps: Vec::new(),
            offsets: Vec::new(),
            base: 0.0,
            expected,
            starved: false,
        }
    }

    /// Sets the quantisers of the blocks.
    pub fn quantise(&mut self, base: f64) {
        self.base = base;
        let base = base as f32;
        self.qps = self.offsets.iter().map(|offset| (base + offset).round().clamp(0.0, 51.0) as i8).collect();
        let sum: i32 = self.qps.iter().map(|&q| q as i32).sum();
        self.qp = (sum as f32 / self.qps.len() as f32).round() as i32;
    }
}

impl<T: Pixel> Inner<T> {
    /// How many pictures the next group has, from place `at` of those that wait
    /// on, or none if a keyframe is next.
    pub fn next_size(&self, at: usize, key: usize) -> Option<usize> {
        let interval = self.config.keyframe_interval.max(1);
        // Not too close to the last one, as with flashes.
        let least = (interval / 10).clamp(1, 24);
        let is_key = |w: &Waiting<T>| w.index == 0 || w.index - key >= interval || (w.cut && w.index >= key + least);
        if is_key(&self.waiting[at]) {
            return None;
        }
        // Up to the next keyframe.
        let most = self.config.group.min(self.waiting.len() - at);
        let size = (1..most).find(|&i| is_key(&self.waiting[at + i])).unwrap_or(most);
        // A power of two; what is left makes smaller groups.
        Some(if size.is_power_of_two() { size } else { size.next_power_of_two() / 2 })
    }

    /// Whether the last picture that waits has little to do with the one before.
    pub fn is_cut(&mut self, index: usize) -> bool {
        let moves = self.moves[&(index, index - 1)].clone();
        let (here, before) = (&self.looks[&index], &self.looks[&(index - 1)]);
        let intra: u64 = here.intra.iter().map(|&c| c as u64).sum();
        let mut cost = moves.total();
        if cost * 10 >= intra * 6 {
            // A fade is none.
            let weight = (here.spread[0] / before.spread[0].max(0.25)).clamp(0.0, 4.0);
            let offset = here.mean[0] - weight * before.mean[0];
            cost = cost.min(here.weighted(before, &moves, weight, offset, self.stream.depth));
        }
        // Neither is what differs as much from one picture to the next all the time.
        let usual = std::mem::replace(&mut self.usual, cost as f64);
        self.usual = usual.min(4.0 * cost as f64) * 0.6 + cost as f64 * 0.4;
        cost * 10 >= intra * 6 && cost as f64 > 2.0 * usual
    }

    /// Finds out where the blocks of pictures are from in others, for pairs of
    /// indices.
    pub fn find_moves(&mut self, pairs: &[(usize, usize)]) {
        let missing: Vec<_> = pairs.iter().copied().filter(|pair| !self.moves.contains_key(pair)).collect();
        let found: Vec<Mutex<Option<Moves>>> = missing.iter().map(|_| Mutex::new(None)).collect();
        each(self.process.threads, missing.len(), &|i| {
            let (index, other) = missing[i];
            // From a neighbour, going on in the same way.
            let near = if other < index { index - 1 } else { index + 1 };
            let start = self.moves.get(&(index, near)).map(|m| (&**m, index.abs_diff(other) as f32));
            *found[i].lock().unwrap() = Some(self.looks[&index].moves(&self.looks[&other], start));
        });
        for (pair, found) in missing.into_iter().zip(found) {
            self.moves.insert(pair, Arc::new(found.into_inner().unwrap().expect("all were looked for")));
        }
    }

    /// Orders a group: the last one first, then those in the middle of others.
    /// Those of a layer do not need each other.
    pub fn plan(&mut self, group: Vec<Waiting<T>>) -> Vec<Vec<Plan<T>>> {
        let n = group.len() as i32;
        let base = self.last;
        let refs = self.tools.refs;
        // Order counts of earlier pictures that are still known, the last first.
        let mut past = self.held.clone();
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
                pictures.push(Plan::new(picture, poc, layer, false, step > 1 || layer == 0, lists));
            }
            known.extend(here.iter().map(|at| base + at));
            layers.push(pictures);
            step /= 2;
            layer += 1;
        }
        self.last = base + n;
        if self.config.stress.is_none() {
            let key = self.key as i32;
            let pairs = |plan: &Plan<T>| [0, 1].map(|l| plan.lists[l].iter().map(|&poc| (plan.picture.index, (key + poc) as usize)).collect::<Vec<_>>());
            self.find_moves(&layers.iter().flatten().flat_map(pairs).flatten().collect::<Vec<_>>());
            for plan in layers.iter_mut().flatten() {
                plan.moves = pairs(plan).map(|list| list.iter().map(|pair| self.moves.get(pair).cloned()).collect());
            }
        }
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
        // Those in between may not be there yet when the next group begins.
        self.held = coded.into_iter().filter(|&poc| poc <= base || poc == base + n).collect();
        layers
    }

    /// Decides on the quantisers of a group.
    pub fn quantisers(&mut self, layers: &mut [Vec<Plan<T>>], all: bool) {
        if let RateControl::Quantizer(base) = self.config.rate {
            for plan in layers.iter_mut().flatten() {
                plan.qp = (base + if plan.key { 0 } else { plan.layer as i32 + 1 }).clamp(0, 51);
                plan.base = base as f64;
            }
            return;
        }
        let order = self.order(layers);
        let used = if self.config.tree > 0.0 { self.used(&order) } else { HashMap::new() };
        let mut later = Vec::new();
        let mut group = layers.iter_mut().flatten();
        let ahead = self.rate.target() > 0.0 || self.rate.buffer.is_some();
        for (index, class, from) in &order {
            let plan = group.next();
            if plan.is_none() && !ahead {
                break;
            }
            let (offsets, work) = self.offsets(*index, *class, from, used.get(index));
            match plan {
                Some(plan) => {
                    plan.offsets = offsets;
                    plan.expected.work = work;
                }
                None => later.push(Expected { index: *index, class: *class, work }),
            }
        }
        let group: Vec<Expected> = layers.iter().flatten().map(|plan| plan.expected).collect();
        let base = match self.config.rate {
            RateControl::Quality(base) => self.rate.fits(&group, &later, base as f64),
            _ => self.rate.base(&group, &later, all),
        };
        for plan in layers.iter_mut().flatten() {
            plan.quantise(base);
        }
    }

    /// What the quantisers of the blocks of a picture differ by from that of all,
    /// and how much work the picture is then.
    fn offsets(&self, index: usize, class: usize, from: &[usize], used: Option<&Vec<f32>>) -> (Vec<f32>, f64) {
        // By experiment: what coding pictures better is worth that others are
        // predicted from, besides what is known from `used`.
        const LAYERS: [f32; 5] = [0.0, 2.0, 3.0, 3.0, 3.0];
        let (tree, adaptive) = (self.config.tree * 1.5, self.config.adaptive * 0.3);
        let look = &self.looks[&index];
        let mean = look.energy.iter().sum::<f32>() / look.energy.len() as f32;
        let offsets: Vec<f32> = look.energy.iter().zip(&look.intra).enumerate().map(|(i, (energy, &intra))| {
            let used = used.map_or(0.0, |used| used[i]);
            let intra = intra as f32;
            LAYERS[class] + adaptive * (energy - mean) - tree * ((intra + used) / intra).log2()
        }).collect();
        let moves: Vec<_> = from.iter().filter_map(|&other| self.moves.get(&(index, other))).collect();
        let work = |(i, offset): (usize, &f32)| {
            let cost = moves.iter().map(|m| m.cost[i]).fold(look.intra[i], u32::min);
            cost as f64 * 2f64.powf(-*offset as f64 / 6.0)
        };
        let work: f64 = offsets.iter().enumerate().map(work).sum();
        (offsets, work / (1 << (self.stream.depth - 8)) as f64)
    }

    /// The pictures of a group and those that follow, as far as they are known, in
    /// the order that they are coded in: how deep between others, and which they
    /// are predicted from.
    fn order(&mut self, layers: &[Vec<Plan<T>>]) -> Vec<(usize, usize, Vec<usize>)> {
        let key = self.key;
        let mut order: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        for plan in layers.iter().flatten() {
            let mut from: Vec<usize> = plan.lists.iter().filter_map(|l| l.first()).map(|&poc| (key as i32 + poc) as usize).collect();
            from.dedup();
            order.push((plan.picture.index, plan.expected.class, from));
        }
        let (mut at, mut key) = (0, key);
        let mut last = (key as i32 + self.last) as usize;
        while at < self.waiting.len() {
            let Some(n) = self.next_size(at, key) else {
                key = self.waiting[at].index;
                last = key;
                order.push((key, 0, Vec::new()));
                at += 1;
                continue;
            };
            order.push((last + n, 1, vec![last]));
            let (mut step, mut class) = (n / 2, 2);
            while step > 0 {
                order.extend((step..n).step_by(2 * step).map(|i| (last + i, class, vec![last + i - step, last + i + step])));
                step /= 2;
                class += 1;
            }
            last += n;
            at += n;
        }
        let pairs: Vec<_> = order.iter().flat_map(|(index, _, from)| from.iter().map(|&other| (*index, other))).collect();
        self.find_moves(&pairs);
        order
    }

    /// How much the blocks of pictures are used by those that are coded later.
    fn used(&mut self, order: &[(usize, usize, Vec<usize>)]) -> HashMap<usize, Vec<f32>> {
        let mut used: HashMap<usize, Vec<f32>> = HashMap::new();
        for (index, _, from) in order.iter().rev() {
            if from.is_empty() {
                continue;
            }
            let moves: Vec<Arc<Moves>> = from.iter().map(|&other| self.moves[&(*index, other)].clone()).collect();
            let look = &self.looks[index];
            let blocks = look.intra.len();
            let own = used.get(index).cloned().unwrap_or_else(|| vec![0.0; blocks]);
            let mut out: Vec<Vec<f32>> = from.iter().map(|other| used.remove(other).unwrap_or_else(|| vec![0.0; blocks])).collect();
            let moves: Vec<&Moves> = moves.iter().map(|m| &**m).collect();
            pass_on((look.across, look.down), &look.intra, &own, &moves, &mut out);
            used.extend(from.iter().copied().zip(out));
        }
        used
    }
}
