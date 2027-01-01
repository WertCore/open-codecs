//! Keeps to a rate: from what the pictures to come are expected to take, a
//! quantiser for all of them, and what of that fits into the buffer of a receiver.

/// The buffer of a receiver (annex C): bits come in at a rate and leave it with
/// each picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffer {
    /// Bits per second that come in at most.
    pub rate: u64,
    /// Bits that it holds.
    pub size: u64,
    /// Whether they come in all the time. What is too much is filled up then.
    pub constant: bool,
}

/// What a picture took in a first pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Statistic {
    pub index: usize,
    pub bits: u64,
    /// How deep between others it was.
    pub class: usize,
    /// The quantiser that those of its blocks are relative to.
    pub base: f32,
}

/// What a picture is expected to take.
#[derive(Clone, Copy, Debug)]
pub struct Expected {
    pub index: usize,
    /// 0 for keyframes, then by how deep a picture is between others.
    pub class: usize,
    /// How hard it is to code, with what its blocks differ from the quantiser.
    pub work: f64,
}

pub const CLASSES: usize = 5;

/// Bits for a unit of work at [`MIDDLE`], before anything is known.
const START: [f64; CLASSES] = [0.55, 0.40, 0.30, 0.25, 0.20];
const MIDDLE: f64 = 26.0;
/// As many steps of the quantiser make half the bits.
const HALF: f64 = 6.0;

fn shrink(base: f64) -> f64 {
    2f64.powf((MIDDLE - base) / HALF)
}

pub struct Rate {
    /// Bits for a picture on the mean.
    target: f64,
    /// Pictures over which too many or few bits are made up for.
    patience: f64,
    scale: [f64; CLASSES],
    seen: [bool; CLASSES],
    /// Work of earlier pictures, which counts less with time, and how many.
    past: [f64; CLASSES],
    count: f64,
    spent: f64,
    planned: f64,
    first_pass: Vec<Statistic>,
    /// Actual bits for expected ones in the second pass.
    second: [f64; CLASSES],
    /// How much a step of the quantiser changed the logarithm of the bits between
    /// the passes: sums for the line through what was seen.
    slope: [f64; 2],
    pub buffer: Option<Full>,
    /// Pictures that are decided on and not coded yet, with their quantisers.
    open: Vec<(Expected, f64)>,
    /// The quantiser of the last group, and how many there were.
    last: f64,
    groups: usize,
}

/// How full the buffer is just before a picture leaves it.
#[derive(Clone, Copy, Debug)]
pub struct Full {
    pub bits: f64,
    pub size: f64,
    /// What comes in with each picture.
    pub more: f64,
    pub constant: bool,
}

impl Full {
    /// Takes the bits of a picture out. How many to fill up before, for a constant
    /// rate.
    pub fn take(&mut self, bits: f64) -> f64 {
        self.bits += self.more - bits;
        let over = (self.bits - self.size).max(0.0);
        self.bits -= over;
        if self.constant { over } else { 0.0 }
    }

    /// The most bits that the next picture may have.
    pub fn room(&self) -> f64 {
        self.bits
    }
}

impl Rate {
    pub fn new(target: f64, fps: f64, buffer: Option<Buffer>, first_pass: Vec<Statistic>) -> Rate {
        let buffer = buffer.map(|b| {
            let size = b.size as f64;
            // Filled for the most part before the first picture leaves it.
            Full { bits: size * 0.9, size, more: b.rate as f64 / fps, constant: b.constant }
        });
        Rate {
            target,
            patience: (4.0 * fps).max(20.0),
            scale: START,
            seen: [false; CLASSES],
            past: [0.0; CLASSES],
            count: 0.0,
            spent: 0.0,
            planned: 0.0,
            first_pass,
            second: [1.0; CLASSES],
            slope: [8.0 / HALF, 8.0],
            buffer,
            open: Vec::new(),
            last: 0.0,
            groups: 0,
        }
    }

    /// Bits for a picture on the mean, if they are to be kept to.
    pub fn target(&self) -> f64 {
        self.target
    }

    fn bits(&self, e: &Expected, base: f64) -> f64 {
        if let Some(s) = self.first_pass.get(e.index) {
            return self.again(s, base);
        }
        self.scale[e.class] * e.work * shrink(base)
    }

    /// Bits for a picture of the first pass.
    fn again(&self, s: &Statistic, base: f64) -> f64 {
        let slope = (self.slope[0] / self.slope[1]).clamp(0.08, 0.6);
        s.bits as f64 * 2f64.powf((s.base as f64 - base) * slope) * self.second[s.class.min(CLASSES - 1)]
    }

    /// The quantiser for a group, of which `group` are, in the order of the
    /// stream, and `later` what follows, as far as it is known; that may be all.
    pub fn base(&mut self, group: &[Expected], later: &[Expected], all: bool) -> f64 {
        let open: f64 = self.open.iter().map(|(e, base)| self.bits(e, *base)).sum();
        let owed = self.planned + self.open.len() as f64 * self.target - self.spent - open;
        let base = if self.first_pass.len() > group.iter().map(|e| e.index).max().unwrap_or(0) {
            // All that is left, for the bits that are left.
            let from = group.iter().map(|e| e.index).min().unwrap_or(0);
            let rest = &self.first_pass[from..];
            let wanted = rest.len() as f64 * self.target + owed;
            let took: f64 = rest.iter().map(|s| self.again(s, MIDDLE)).sum();
            MIDDLE + (self.slope[1] / self.slope[0]).clamp(1.0 / 0.6, 1.0 / 0.08) * (took / wanted.max(self.target * 0.1 * rest.len() as f64)).log2()
        } else {
            let known = || group.iter().chain(later);
            let count = known().count() as f64;
            let work: f64 = known().map(|e| self.scale[e.class] * e.work).sum();
            let before: f64 = (0..CLASSES).map(|c| self.scale[c] * self.past[c]).sum();
            let (took, wanted) = if all {
                // The end is in sight.
                (work, count * self.target + owed)
            } else {
                let share = (owed / (self.target * self.patience)).clamp(-0.6, 1.0);
                (work + before, (count + self.count) * self.target * (1.0 + share))
            };
            MIDDLE + HALF * (took.max(1.0) / wanted.max(self.target * count * 0.1)).log2()
        };
        // No more at once than the estimates are good for, but after the first ones.
        let step = match self.groups {
            0 => 60.0,
            1 | 2 => 6.0,
            // More the farther it is off, up to a second.
            _ => 3.0 + 4.0 * (4.0 * owed.abs() / (self.target.max(1.0) * self.patience)).min(1.0),
        };
        // Down more slowly: where noise begins to count, bits rise much faster than
        // they fall on the way up.
        let down = match all && self.first_pass.is_empty() {
            // What is left at the end is no reason to waste it.
            true if self.groups > 0 => 1.5,
            _ if self.groups > 2 => step * 0.7,
            _ => step,
        };
        let base = base.clamp(self.last - down, self.last + step);
        let base = self.fits(group, later, base).clamp(-12.0, 51.0);
        self.last = base;
        self.groups += 1;
        self.open.extend(group.iter().map(|e| (*e, base)));
        base
    }

    /// Raises a quantiser until the group and what follows it fit into the buffer.
    pub fn fits(&self, group: &[Expected], later: &[Expected], mut base: f64) -> f64 {
        let Some(buffer) = self.buffer else { return base };
        loop {
            let mut full = buffer;
            let low = group.iter().chain(later).enumerate().any(|(i, e)| {
                full.take(self.bits(e, base) * 1.1);
                // Somewhat more room for what is less certain.
                let margin = if i < group.len() { 0.05 } else { 0.0 };
                full.bits < full.size * margin
            });
            if !low || base >= 51.0 {
                return base;
            }
            base += 0.5;
        }
    }

    /// Learns from a picture that was coded.
    pub fn coded(&mut self, e: &Expected, base: f64, bits: f64) {
        self.open.retain(|(open, _)| open.index != e.index);
        self.spent += bits;
        self.planned += self.target;
        let expected = self.bits(e, base).max(1.0);
        let ratio = ((bits + 64.0) / (expected + 64.0)).clamp(0.02, 50.0);
        if let Some(first) = self.first_pass.get(e.index) {
            self.second[e.class] *= ratio.powf(0.3);
            // Pictures that take more say more.
            let (step, weight) = (first.base as f64 - base, (bits / self.target.max(1.0)).min(4.0));
            self.slope[0] += weight * step * ((bits + 64.0) / (first.bits as f64 + 64.0)).log2();
            self.slope[1] += weight * step * step;
        }
        if self.seen[e.class] {
            self.scale[e.class] *= ratio.powf(0.4);
        } else {
            // The others are off in about the same way.
            self.seen[e.class] = true;
            self.scale[e.class] *= ratio;
            for c in 0..CLASSES {
                if !self.seen[c] {
                    self.scale[c] *= ratio.sqrt();
                }
            }
        }
        let keep = 1.0 - 1.0 / self.patience;
        for past in &mut self.past {
            *past *= keep;
        }
        self.past[e.class] += e.work;
        self.count = self.count * keep + 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_buffer_neither_runs_dry_nor_over() {
        let mut full = Full { bits: 500.0, size: 1000.0, more: 100.0, constant: true };
        assert_eq!(full.take(50.0), 0.0);
        assert_eq!(full.bits, 550.0);
        assert_eq!(full.take(0.0), 0.0);
        full.bits = 980.0;
        assert_eq!(full.take(30.0), 50.0);
        assert_eq!(full.bits, 1000.0);
    }

    #[test]
    fn a_wrong_guess_is_made_up_for() {
        // Pictures that take three times what is expected at first.
        for target in [5000.0, 50_000.0] {
            let mut rate = Rate::new(target, 25.0, None, Vec::new());
            let mut total = 0.0;
            for i in 0..300 {
                let e = Expected { index: i, class: if i == 0 { 0 } else { 1 + i % 4 }, work: 40_000.0 };
                let base = rate.base(&[e], &[e; 20], false);
                let bits = START[e.class] * 3.0 * e.work * shrink(base);
                rate.coded(&e, base, bits);
                total += bits;
            }
            assert!((total / 300.0 / target - 1.0).abs() < 0.03, "{total}");
        }
    }
}
