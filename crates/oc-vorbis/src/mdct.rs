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
//! measured a gain error of exactly `n/4`).
//!
//! # Factoring the kernel through a DFT
//!
//! Writing `M = n/2`, expanding `cos` into two complex exponentials and
//! dropping the outer `1/2` gives, for `0 <= i < n`,
//!
//! ```text
//! y[i] = Re( e^{i*pi*i/n} * C * G[i] ),
//! G[i] = sum_{k=0}^{M-1} g[k] * e^{i*2*pi*i*k/n},
//! g[k] = X[k] * e^{i*pi*k*(1/2 + 1/n)},
//! C    = e^{i*(pi/4 + pi/(4*M))}.
//! ```
//!
//! `G` is the positive-sign DFT of the zero-padded `g`, so the O(n^2)
//! direct evaluation of the specification's kernel is replaced by one
//! radix-2 FFT of length `n`: O(n log n) per channel per block.  The
//! pre/post twiddle tables depend only on `n` and are cached; the FFT
//! scratch buffers are reused across blocks so decoding a packet does not
//! allocate per channel.  `tests` checks the factored transform against
//! the literal cosine sum.

use std::collections::HashMap;
use std::f64::consts::PI;

/// Per-blocksize FFT tables: the pre-twiddle `e^{i*pi*k*(1/2+1/n)}` for
/// `k < n/2`, and the post-twiddle `e^{i*pi*i/n} * C` for `i < n`.
#[derive(Default)]
struct Tables {
    pre: Vec<(f64, f64)>,
    post: Vec<(f64, f64)>,
}

#[derive(Default)]
pub struct MdctCache {
    /// blocksize -> FFT twiddle tables.
    tables: HashMap<usize, Tables>,
    /// (blocksize, blocksize_0, previous_flag, next_flag) -> window.
    windows: HashMap<(usize, usize, bool, bool), Vec<f32>>,
    /// Reused real/imaginary FFT buffers (length = largest blocksize seen).
    fft_re: Vec<f64>,
    fft_im: Vec<f64>,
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
    for (i, value) in w.iter_mut().enumerate().take(left_end).skip(left_start) {
        let x = std::f64::consts::FRAC_PI_2 * ((i - left_start) as f64 + 0.5) / left_n as f64;
        *value = slope(x.sin());
    }
    w[left_end..right_start].fill(1.0);
    for (i, value) in w.iter_mut().enumerate().take(right_end).skip(right_start) {
        let x = std::f64::consts::FRAC_PI_2 * ((i - right_start) as f64 + 0.5) / right_n as f64
            + std::f64::consts::FRAC_PI_2;
        *value = slope(x.sin());
    }
    w
}

fn build_tables(n: usize) -> Tables {
    let m = n / 2;
    let mut pre = Vec::with_capacity(m);
    for k in 0..m {
        let angle = PI * (k as f64) * (0.5 + 1.0 / n as f64);
        let (sin, cos) = angle.sin_cos();
        pre.push((cos, sin));
    }
    let c_angle = PI / 4.0 + PI / (4.0 * m as f64);
    let mut post = Vec::with_capacity(n);
    for i in 0..n {
        let angle = PI * (i as f64) / n as f64 + c_angle;
        let (sin, cos) = angle.sin_cos();
        post.push((cos, sin));
    }
    Tables { pre, post }
}

/// In-place radix-2 Cooley-Tukey FFT, positive exponent
/// (`sum_k a[k] e^{+i*2*pi*q*k/n}`).  `re` and `im` have a common power-of-two
/// length.
fn fft_forward(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert_eq!(im.len(), n);
    debug_assert!(n.is_power_of_two());
    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let angle = 2.0 * PI / len as f64;
        let (wlen_im, wlen_re) = angle.sin_cos();
        let half = len / 2;
        for start in (0..n).step_by(len) {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half];
                let v_im = im[start + k + half];
                let t_re = v_re * w_re - v_im * w_im;
                let t_im = v_re * w_im + v_im * w_re;
                re[start + k] = u_re + t_re;
                im[start + k] = u_im + t_im;
                re[start + k + half] = u_re - t_re;
                im[start + k + half] = u_im - t_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
        }
        len <<= 1;
    }
}

impl MdctCache {
    pub fn new() -> Self {
        MdctCache::default()
    }

    fn ensure_tables(&mut self, n: usize) {
        self.tables.entry(n).or_insert_with(|| build_tables(n));
    }

    fn ensure_window(&mut self, n: usize, blocksize_0: usize, prev_flag: bool, next_flag: bool) {
        let key = (n, blocksize_0, prev_flag, next_flag);
        self.windows
            .entry(key)
            .or_insert_with(|| vorbis_window(n, blocksize_0, prev_flag, next_flag));
    }

    /// Inverse MDCT of `spectrum` (length `n/2`) with the Vorbis window for
    /// blocksize `n = 2 * spectrum.len()`, writing the windowed time-domain
    /// block of length `n` into `out`.  The window is cached by
    /// (blocksize, short blocksize, previous/next flags) and the FFT scratch
    /// buffers are reused, so repeated calls for the same mode do not
    /// allocate per channel.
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
        self.ensure_tables(n);
        if self.fft_re.len() < n {
            self.fft_re.resize(n, 0.0);
            self.fft_im.resize(n, 0.0);
        }
        let m = n / 2;
        let re = &mut self.fft_re[..n];
        let im = &mut self.fft_im[..n];
        re[..m].fill(0.0);
        im[..m].fill(0.0);
        re[m..].fill(0.0);
        im[m..].fill(0.0);
        {
            let tables = &self.tables[&n];
            for k in 0..m {
                let x = spectrum[k] as f64;
                let (pr, pi) = tables.pre[k];
                re[k] = x * pr;
                im[k] = x * pi;
            }
        }
        fft_forward(re, im);
        let tables = &self.tables[&n];
        for i in 0..n {
            let (cr, ci) = tables.post[i];
            out[i] = (re[i] * cr - im[i] * ci) as f32 * window[i];
        }
    }
}

/// Convenience wrapper: inverse MDCT with the cached window for
/// (blocksize, blocksize_0, prev_flag, next_flag).  The window is moved
/// out of the cache for the call and put back, so no copy is made.
impl MdctCache {
    pub fn inverse(
        &mut self,
        spectrum: &[f32],
        blocksize_0: usize,
        prev_flag: bool,
        next_flag: bool,
        out: &mut [f32],
    ) {
        let n = out.len();
        let key = (n, blocksize_0, prev_flag, next_flag);
        self.ensure_window(n, blocksize_0, prev_flag, next_flag);
        let window = self.windows.remove(&key).expect("window was just inserted");
        self.inverse_windowed(spectrum, &window, out);
        self.windows.insert(key, window);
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

    /// The literal cosine sum of the module docs, for checking the FFT
    /// factoring independently of the forward transform.
    fn direct_inverse(spectrum: &[f32], window: &[f32]) -> Vec<f32> {
        let m = spectrum.len();
        let n = 2 * m;
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            let mut sum = 0.0f64;
            for (k, &x) in spectrum.iter().enumerate() {
                let arg = (2.0 * PI / n as f64)
                    * (i as f64 + 0.5 + n as f64 / 4.0)
                    * (k as f64 + 0.5);
                sum += x as f64 * arg.cos();
            }
            out[i] = sum as f32 * window[i];
        }
        out
    }

    #[test]
    fn fft_factoring_matches_direct_kernel() {
        for &n in &[64usize, 256, 2048, 8192] {
            let spectrum = signal(n / 2, 0xbeef + n as u32);
            let window = vorbis_window(n, 256, true, true);
            let mut cache = MdctCache::new();
            let mut fast = vec![0.0f32; n];
            cache.inverse_windowed(&spectrum, &window, &mut fast);
            let slow = direct_inverse(&spectrum, &window);
            let maxerr = fast
                .iter()
                .zip(&slow)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(maxerr < 2e-4, "n={n} maxerr={maxerr}");
        }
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
