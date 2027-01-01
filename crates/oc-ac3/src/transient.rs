//! Covers the noise before a transient with the sound before that (clause E.2.7).

use std::f32::consts::PI;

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

/// The state of a channel.
#[derive(Clone)]
pub struct Cover {
    /// What was decoded until now, as it was.
    past: [f32; REACH],
    /// The last ones, which can be for what comes in later frames.
    jobs: [Job; 2],
}

impl Default for Cover {
    fn default() -> Cover {
        Cover {
            past: [0.0; REACH],
            jobs: [Job::default(); 2],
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
    }

    pub fn apply(&mut self, pcm: &mut [f32; BLOCK]) {
        let plain = *pcm;
        for job in self.jobs.iter_mut().filter(|job| job.end > 0) {
            let from = job.start.clamp(0, BLOCK as i32) as usize;
            let to = job.end.clamp(0, BLOCK as i32) as usize;
            for (n, sample) in pcm.iter_mut().enumerate().take(to).skip(from) {
                let source = match n.checked_sub(job.lag) {
                    Some(n) => plain[n],
                    None => self.past[REACH + n - job.lag],
                };
                let at = n as i32;
                let weight = fade(at - job.start, FADE_IN).min(fade(job.end - 1 - at, FADE_OUT));
                *sample += (source - *sample) * weight;
            }
            job.start -= BLOCK as i32;
            job.end -= BLOCK as i32;
        }
        self.past.copy_within(BLOCK.., 0);
        self.past[REACH - BLOCK..].copy_from_slice(&plain);
    }
}

/// Half a Hanning window, and 1 after it.
fn fade(at: i32, length: usize) -> f32 {
    match at as usize {
        at if at < length => 0.5 - 0.5 * (PI * (at as f32 + 0.5) / length as f32).cos(),
        _ => 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
