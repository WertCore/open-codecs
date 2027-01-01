//! Covers the noise before a transient with the sound before that (clause E.2.7).

use std::f64::consts::PI;

use crate::frame::Transient;
use crate::header::BLOCK;

/// The cross-fades, `TC1` and `TC2`.
const FADE_IN: usize = 256;
const FADE_OUT: usize = 128;

/// How far back the sound comes from at most: two blocks of noise less one sample,
/// and `TC1`.
const REACH: usize = 2 * BLOCK - 1 + FADE_IN;

/// What is done for a transient, in samples from the start of the next block. What
/// lies before that is negative.
#[derive(Clone, Copy, Default)]
struct Job {
    start: i32,
    end: i32,
    /// How far back the sound comes from.
    lag: usize,
}

/// The last samples of a channel.
type Past = [f32; REACH];

/// The state of a channel. The sound that covers a transient can be from what was
/// put over an earlier one, so there is a history before and after each job.
#[derive(Clone)]
pub struct Cover {
    /// The last two, which can be for what comes in later frames.
    jobs: [Job; 2],
    /// What went into each of them, if it is not done yet, and what came out of both.
    past: [Past; 3],
}

impl Default for Cover {
    fn default() -> Cover {
        Cover {
            jobs: [Job::default(); 2],
            past: [[0.0; REACH]; 3],
        }
    }
}

impl Cover {
    pub fn start_frame(&mut self, transient: Option<Transient>) {
        let Some(Transient { at, length }) = transient else {
            return;
        };
        // The noise starts with the block before the one with the transient.
        let noise = at % BLOCK + BLOCK;
        let start = at as i32 - (noise + length + FADE_IN) as i32;
        let job = Job {
            start,
            end: at as i32,
            lag: noise + FADE_IN - length,
        };
        self.jobs = [self.jobs[1], job];
        self.past = [self.past[1], self.past[2], self.past[2]];
    }

    pub fn apply(&mut self, pcm: &mut [f32; BLOCK]) {
        for (job, past) in self.jobs.iter_mut().zip(&mut self.past) {
            if job.end <= 0 {
                continue;
            }
            let plain = *pcm;
            let from = job.start.clamp(0, BLOCK as i32) as usize;
            let to = job.end.clamp(0, BLOCK as i32) as usize;
            for (n, sample) in pcm.iter_mut().enumerate().take(to).skip(from) {
                let source = match n.checked_sub(job.lag) {
                    Some(n) => plain[n],
                    None => past[REACH + n - job.lag],
                };
                let at = n as i32;
                let weight = fade(at - job.start, FADE_IN).min(fade(job.end - 1 - at, FADE_OUT));
                *sample += (source - *sample) * weight;
            }
            job.start -= BLOCK as i32;
            job.end -= BLOCK as i32;
            remember(past, &plain);
        }
        remember(&mut self.past[2], pcm);
    }
}

fn remember(past: &mut Past, pcm: &[f32; BLOCK]) {
    past.copy_within(BLOCK.., 0);
    past[REACH - BLOCK..].copy_from_slice(pcm);
}

/// Half a Hanning window, and 1 after it. In `f64`, as its cosine is the same after
/// rounding on all systems.
fn fade(at: i32, length: usize) -> f32 {
    match at as usize {
        at if at < length => (0.5 - 0.5 * (PI * (at as f64 + 0.5) / length as f64).cos()) as f32,
        _ => 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    /// The pseudo code of clause E.2.7.2.
    fn reference(pcm: &mut [f32], at: usize, length: usize) {
        let (tc1, tc2) = (256, 128);
        let noise = at - (at / 256 - 1) * 256;
        let total = noise + length + tc1;
        let first = at - (2 * tc1 + 2 * noise);
        let synthetic = pcm[first..first + 2 * tc1 + noise].to_vec();
        let start = at - total;
        for n in 0..total {
            let weight = if n < tc1 {
                0.5 - 0.5 * (PI * (n as f32 + 0.5) / tc1 as f32).cos()
            } else if n >= total - tc2 {
                let n = n - (total - tc2);
                0.5 + 0.5 * (PI * (n as f32 + 0.5) / tc2 as f32).cos()
            } else {
                1.0
            };
            pcm[start + n] = synthetic[n] * weight + pcm[start + n] * (1.0 - weight);
        }
    }

    #[test]
    fn blocks_give_what_the_pseudo_code_does() {
        let plain: Vec<f32> = (0..6144)
            .map(|n| (n as f32 * 0.37).sin() * (n % 97) as f32)
            .collect();
        // In the second frame, or with its end in the third.
        for (at, length) in [(1100, 0), (1400, 255), (1540, 77), (1792 - 4, 200)] {
            let mut expected = plain.clone();
            reference(&mut expected, 1536 + at, length);
            let mut cover = Cover::default();
            let mut out = Vec::new();
            for (n, block) in plain.chunks_exact(BLOCK).enumerate() {
                if n % 6 == 0 {
                    cover.start_frame((n == 6).then_some(Transient { at, length }));
                }
                let mut block: [f32; BLOCK] = block.try_into().unwrap();
                cover.apply(&mut block);
                out.extend(block);
            }
            for (n, (out, expected)) in out.iter().zip(&expected).enumerate() {
                assert!((out - expected).abs() < 1e-3, "{at} {length}: {n}");
            }
        }
    }
}
