//! The post-filter, which makes harmonics louder (RFC 6716, section 4.3.7.1).

use super::mdct::{Window, OVERLAP};
use crate::range::RangeDecoder;

#[derive(Clone, Copy, Default, PartialEq)]
pub struct PostFilter {
    /// At least 15, or no matter what if there is no gain.
    period: usize,
    /// The factors of the sample that is a period ago, of the two next to that, and
    /// of the two after these.
    taps: [f32; 3],
}

impl PostFilter {
    pub fn read(range: &mut RangeDecoder) -> PostFilter {
        if !range.bit(1) {
            return PostFilter::default();
        }
        let octave = range.uniform(6);
        let period = (16 << octave) + range.raw(4 + octave) as usize - 1;
        let gain = 0.09375 * (range.raw(3) + 1) as f32;
        let shape = match range.left() {
            2.. => range.symbol_of(&[2, 1, 1], 2),
            _ => 0,
        };
        let taps = [
            [0.306_640_63, 0.217_041_02, 0.129_638_67],
            [0.463_867_19, 0.268_066_4, 0.0],
            [0.799_804_7, 0.100_097_656, 0.0],
        ][shape];
        PostFilter {
            period,
            taps: taps.map(|tap| gain * tap),
        }
    }

    fn is_off(&self) -> bool {
        self.taps[0] == 0.0
    }
}

per_cpu! {
    /// Filters `signal` in place from `start` on. One filter fades into the other
    /// over the first samples.
    pub fn apply(signal: &mut [f32], start: usize, old: PostFilter, new: PostFilter, window: &Window) {
        if old.is_off() && new.is_off() {
            return;
        }
        let fade = match old == new {
            true => 0,
            false => OVERLAP,
        };
        for (n, &weight) in window[..fade].iter().enumerate() {
            let at = start + n;
            let rise = weight * weight;
            let (a, b) = (echo(signal, at, &old), echo(signal, at, &new));
            signal[at] += (1.0 - rise) * a + rise * b;
        }
        if new.is_off() {
            return;
        }
        // Nothing within a step needs another result of it.
        const STEP: usize = 8;
        let [center, near, far] = new.taps;
        let mut at = start + fade;
        while at + STEP <= signal.len() {
            let (past, now) = signal.split_at_mut(at);
            let past = &past[at - new.period - 2..][..STEP + 4];
            let now = &mut now[..STEP];
            for k in 0..STEP {
                now[k] += center * past[k + 2]
                    + near * (past[k + 1] + past[k + 3])
                    + far * (past[k] + past[k + 4]);
            }
            at += STEP;
        }
        for at in at..signal.len() {
            signal[at] += echo(signal, at, &new);
        }
    }
}

#[inline(always)]
fn echo(signal: &[f32], at: usize, filter: &PostFilter) -> f32 {
    if filter.is_off() {
        return 0.0;
    }
    let past = &signal[at - filter.period - 2..][..5];
    let [center, near, far] = filter.taps;
    center * past[2] + near * (past[1] + past[3]) + far * (past[0] + past[4])
}
