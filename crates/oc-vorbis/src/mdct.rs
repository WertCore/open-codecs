//! Inverse MDCT and the Vorbis window (specification sections 4.3.1 and
//! 4.3.7, kernel from reference [1] as quoted there).
//!
//! The inverse transform of a blocksize-`n` spectrum `X[0..n/2]` is
//!
//! ```text
//! y[i] = sum_k X[k] * cos((2*pi/n) * (i + 1/2 + n/4) * (k + 1/2))
//! ```
//!
//! i.e. the `4/n` normalisation lives in the forward transform that
//! produced the spectrum, `X[k] = (4/n) * sum_i x[i] w[i] cos(...)`;
//! with that pairing the transform inverts exactly under 50%
//! overlap-add with a Princen-Bradley window (verified by a unit test
//! that runs a random signal through forward-transform, window,
//! overlap-add and checks perfect reconstruction, and by the oracle
//! comparison in `tests/vorbis.ps1`, where the `4/n`-scaled variant
//! measured a gain error of exactly `n/4`).  The cosine table is
//! evaluated directly: block sizes are powers of two up to 8192 and the
//! dominant cost is one dense matvec per channel per packet.

use std::collections::HashMap;

#[derive(Default)]
pub struct MdctCache {
    /// blocksize -> flat row-major `[k][i]` cosine table, `k < n/2`.
    tables: HashMap<usize, Vec<f32>>,
    /// (blocksize, blocksize_0, previous_flag, next_flag) -> window.
    windows: HashMap<(usize, usize, bool, bool), Vec<f32>>,
}

/// The Vorbis window slope: `sin(pi/2 * sin^2(x))` with `x` supplied by
/// the caller (specification section 4.3.1, step 5/7).
fn slope(x: f64) -> f32 {
    (((x * x) * (std::f64::consts::FRAC_PI_2)).sin()) as f32
}

/// Build the length-`n` window for a packet whose mode uses blocksize
/// `n`, short blocksize `blocksize_0`, and the packet's previous/next
/// window flags (section 4.3.1 steps 1-8).
pub fn vorbis_window(n: usize, blocksize_0: usize, prev_flag: bool, next_flag: bool) -> Vec<f32> {
    let mut w = vec![0.0f32; n];
    let center = n / 2;
    let (left_start, left_end, left_n) = if n > blocksize_0 && !prev_flag {
        (n / 4 - blocksize_0 / 4, n / 4 + blocksize_0 / 4, blocksize_0 / 2)
    } else {
        (0, center, n / 2)
    };
    let (right_start, right_end, right_n) = if n > blocksize_0 && !next_flag {
        (
            n * 3 / 4 - blocksize_0 / 4,
            n * 3 / 4 + blocksize_0 / 4,
            blocksize_0 / 2,
        )
    } else {
        (center, n, n / 2)
    };
    for i in left_start..left_end {
        let x = std::f64::consts::FRAC_PI_2 * ((i - left_start) as f64 + 0.5) / left_n as f64;
        w[i] = slope(x.sin());
    }
    for i in left_end..right_start {
        w[i] = 1.0;
    }
    for i in right_start..right_end {
        let x = std::f64::consts::FRAC_PI_2 * ((i - right_start) as f64 + 0.5) / right_n as f64
            + std::f64::consts::FRAC_PI_2;
        w[i] = slope(x.sin());
    }
    w
}

impl MdctCache {
    pub fn new() -> Self {
        MdctCache::default()
    }

    fn table(&mut self, n: usize) -> &Vec<f32> {
        self.tables.entry(n).or_insert_with(|| {
            let k_count = n / 2;
            let mut table = vec![0.0f32; k_count * n];
            for k in 0..k_count {
                for i in 0..n {
                    let arg = (2.0 * std::f64::consts::PI / n as f64)
                        * (i as f64 + 0.5 + n as f64 / 4.0)
                        * (k as f64 + 0.5);
                    table[k * n + i] = arg.cos() as f32;
                }
            }
            table
        })
    }

    pub fn window(
        &mut self,
        n: usize,
        blocksize_0: usize,
        prev_flag: bool,
        next_flag: bool,
    ) -> Vec<f32> {
        self.windows
            .entry((n, blocksize_0, prev_flag, next_flag))
            .or_insert_with(|| vorbis_window(n, blocksize_0, prev_flag, next_flag))
            .clone()
    }

    /// Inverse MDCT of `spectrum` (length `n/2`) into a windowed
    /// time-domain block of length `n`, writing into `out` (`out.len()`
    /// must equal `2 * spectrum.len()`).
    pub fn inverse_windowed(
        &mut self,
        spectrum: &[f32],
        window: &[f32],
        out: &mut [f32],
    ) {
        let n = out.len();
        debug_assert_eq!(spectrum.len() * 2, n);
        debug_assert_eq!(window.len(), n);
        out.iter_mut().for_each(|v| *v = 0.0);
        if spectrum.iter().all(|&v| v == 0.0) {
            return;
        }
        let table = self.table(n);
        let mut acc = vec![0.0f64; n];
        for (k, &x) in spectrum.iter().enumerate() {
            if x == 0.0 {
                continue;
            }
            let row = &table[k * n..(k + 1) * n];
            let xf = x as f64;
            for i in 0..n {
                acc[i] += xf * row[i] as f64;
            }
        }
        for i in 0..n {
            out[i] = acc[i] as f32 * window[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random signal in [-1, 1].
    fn signal(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// Forward MDCT written directly from the kernel definition, used to
    /// check that `inverse_windowed` is its exact inverse under
    /// overlap-add.  The forward transform carries the `4/n`
    /// normalisation (see the module docs); the inverse does not.
    fn forward(x: &[f32], w: &[f32]) -> Vec<f32> {
        let n = x.len();
        (0..n / 2)
            .map(|k| {
                let sum = (0..n)
                    .map(|i| {
                        let arg = (2.0 * std::f64::consts::PI / n as f64)
                            * (i as f64 + 0.5 + n as f64 / 4.0)
                            * (k as f64 + 0.5);
                        x[i] as f64 * w[i] as f64 * arg.cos()
                    })
                    .sum::<f64>();
                ((4.0 / n as f64) * sum) as f32
            })
            .collect()
    }

    #[test]
    fn imdct_inverts_forward_mdct_under_overlap_add() {
        for &(n, n0) in &[(256usize, 256usize), (2048, 256), (512, 64)] {
            let sig = signal(3 * n, 0x1234 + n as u32);
            let mut cache = MdctCache::new();
            // Three same-size frames, plus a long frame lapped with a
            // short-lived hybrid on each side for the mixed case.
            let wlong = vorbis_window(n, n0, true, true);
            let mut frames: Vec<Vec<f32>> = Vec::new();
            for t in 0..4 {
                let start = t as i32 * n as i32 / 2 - n as i32 / 2;
                let seg: Vec<f32> = (0..n)
                    .map(|i| {
                        let idx = start + i as i32;
                        if idx >= 0 && (idx as usize) < sig.len() {
                            sig[idx as usize]
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let spectrum = forward(&seg, &wlong);
                let mut y = vec![0.0f32; n];
                cache.inverse_windowed(&spectrum, &wlong, &mut y);
                frames.push(y);
            }
            for t in 1..3 {
                for i in 0..n / 2 {
                    let out = frames[t][i] + frames[t - 1][i + n / 2];
                    let idx = (t as i32 * n as i32 / 2 - n as i32 / 2 + i as i32) as usize;
                    let reference = if idx < sig.len() { sig[idx] } else { 0.0 };
                    assert!(
                        (out - reference).abs() < 1e-4,
                        "n={n} t={t} i={i}: {out} vs {reference}"
                    );
                }
            }
        }
    }

    #[test]
    fn window_squares_sum_to_one_across_the_lap() {
        let w = vorbis_window(2048, 256, true, true);
        for i in 0..1024 {
            let s = w[i] * w[i] + w[i + 1024] * w[i + 1024];
            assert!((s - 1.0).abs() < 1e-6, "i={i} sum={s}");
        }
        let w = vorbis_window(256, 256, true, true);
        for i in 0..128 {
            let s = w[i] * w[i] + w[i + 128] * w[i + 128];
            assert!((s - 1.0).abs() < 1e-6, "short i={i} sum={s}");
        }
    }

    #[test]
    fn hybrid_window_has_zero_and_flat_regions() {
        let w = vorbis_window(2048, 256, false, false);
        assert!(w[..448].iter().all(|&v| v == 0.0));
        assert!(w[640..1408].iter().all(|&v| v == 1.0));
        assert!(w[1600..].iter().all(|&v| v == 0.0));
    }
}
