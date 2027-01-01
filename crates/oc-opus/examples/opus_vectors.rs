//! Decodes the official test vectors (RFC 8251, section 11) and compares the result
//! as RFC 6716, section 6.1 wants it.
//!
//! `opus_vectors <directory>` takes `testvectorNN.bit` with `.dec` and `m.dec` from
//! there. Each must give the final ranges of the encoder and be near enough to the
//! reference output, with one channel and with two. A quality of 0 is enough to
//! pass and 100 is the same sound.
//!
//! The comparison is our own program for the criterion of `opus_compare.c` in the
//! appendix: the spectra of both, in windows of 10 ms every 2.5 ms, may differ less
//! where a band, its neighbours and what came before are quiet.

use std::path::Path;
use std::process::ExitCode;

use oc_opus::StreamDecoder;

const WINDOW: usize = 480;
const STEP: usize = 120;
const EDGES: [usize; 22] = [
    0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 68, 80, 96, 120, 156, 200,
];
const BANDS: usize = EDGES.len() - 1;
const BINS: usize = EDGES[BANDS];

/// A transform of any size that is a product of small primes.
fn fourier(x: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let n = x.len();
    let Some(radix) = (2..=n).find(|r| n % r == 0) else {
        return x.to_vec();
    };
    let parts: Vec<_> = (0..radix)
        .map(|r| fourier(&x[r..].iter().step_by(radix).copied().collect::<Vec<_>>()))
        .collect();
    let term = |k: usize, r: usize| {
        let (a, b) = parts[r][k % (n / radix)];
        let angle = -std::f64::consts::TAU * (k * r % n) as f64 / n as f64;
        let (sin, cos) = angle.sin_cos();
        (a * cos - b * sin, a * sin + b * cos)
    };
    let sum = |k| (0..radix).fold((0.0, 0.0), |s, r| (s.0 + term(k, r).0, s.1 + term(k, r).1));
    (0..n).map(sum).collect()
}

/// The power of each bin of each window of one channel.
fn spectra(samples: &[f32], channel: usize, channels: usize) -> Vec<[f32; BINS]> {
    let frames = samples.len() / channels;
    let count = (frames + STEP).saturating_sub(WINDOW) / STEP;
    let weight =
        |n: usize| 0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / (WINDOW - 1) as f64).cos();
    let weights: Vec<f64> = (0..WINDOW).map(weight).collect();
    // Two windows at once, as the real and the imaginary part.
    let sample =
        |window: usize, n: usize| match samples.get((window * STEP + n) * channels + channel) {
            Some(&sample) if window < count => f64::from(sample) * weights[n],
            _ => 0.0,
        };
    let mut all = Vec::with_capacity(count + 1);
    for window in (0..count).step_by(2) {
        let x: Vec<_> = (0..WINDOW)
            .map(|n| (sample(window, n), sample(window + 1, n)))
            .collect();
        let x = fourier(&x);
        let mut pair = [[0.0; BINS]; 2];
        for k in 0..BINS {
            let ((a, b), (c, d)) = (x[k], x[(WINDOW - k) % WINDOW]);
            let first = ((a + c) * (a + c) + (b - d) * (b - d)) / 4.0;
            let second = ((b + d) * (b + d) + (c - a) * (c - a)) / 4.0;
            pair[0][k] = (first + 100_000.0) as f32;
            pair[1][k] = (second + 100_000.0) as f32;
        }
        all.extend(pair);
    }
    all.truncate(count);
    all
}

/// How near `ours` is to `reference`, both in units of 16 bit samples.
fn quality(reference: &[f32], ours: &[f32], channels: usize) -> f64 {
    if reference.len() != ours.len() {
        return f64::NEG_INFINITY;
    }
    let mut x: Vec<_> = (0..channels)
        .map(|c| spectra(reference, c, channels))
        .collect();
    let mut y: Vec<_> = (0..channels).map(|c| spectra(ours, c, channels)).collect();
    let count = x[0].len();
    let mut last = vec![[0f32; BANDS]; channels];
    for window in 0..count {
        // What each band hides, spread to the bands and the windows next to it.
        let mut hides: Vec<[f32; BANDS]> = x
            .iter()
            .zip(&last)
            .map(|(x, last)| {
                let mut hides: [f32; BANDS] = std::array::from_fn(|band| {
                    let bins = &x[window][EDGES[band]..EDGES[band + 1]];
                    bins.iter().sum::<f32>() / bins.len() as f32
                });
                for band in 1..BANDS {
                    hides[band] += 0.1 * hides[band - 1];
                }
                for band in (0..BANDS - 1).rev() {
                    hides[band] += 0.03 * hides[band + 1];
                }
                for (hides, last) in hides.iter_mut().zip(last) {
                    *hides += 0.5 * last;
                }
                hides
            })
            .collect();
        if let [left, right] = &mut hides[..] {
            for (left, right) in left.iter_mut().zip(right) {
                (*left, *right) = (*left + 0.01 * *right, *right + 0.01 * *left);
            }
        }
        last.clone_from(&hides);
        for (c, hides) in hides.iter().enumerate() {
            for band in 0..BANDS {
                for bin in EDGES[band]..EDGES[band + 1] {
                    x[c][window][bin] += 0.1 * hides[band];
                    y[c][window][bin] += 0.1 * hides[band];
                }
            }
        }
    }
    let mut error = 0.0;
    for window in 0..count {
        let mut total = 0.0;
        for band in 0..BANDS {
            let mut sum = 0.0;
            for (x, y) in x.iter().zip(&y) {
                for bin in EDGES[band]..EDGES[band + 1] {
                    // The average with the window before.
                    let at = |all: &[[f32; BINS]]| {
                        all[window][bin] + window.checked_sub(1).map_or(0.0, |w| all[w][bin])
                    };
                    let ratio = f64::from(at(y) / at(x));
                    // Near 8 kHz, both layers meet.
                    let weight = match bin {
                        80 => 0.01,
                        79 | 81 => 0.1,
                        _ => 1.0,
                    };
                    sum += weight * (ratio - ratio.ln() - 1.0);
                }
            }
            let mean = sum / ((EDGES[band + 1] - EDGES[band]) * channels) as f64;
            total += mean * mean;
        }
        error += (total / BANDS as f64).powi(4);
    }
    let error = (error / count as f64).powf(1.0 / 16.0);
    100.0 * (1.0 - 0.5 * (1.0 + error).ln() / 1.13f64.ln())
}

/// A packet and its final range, as in the vectors: two numbers of 32 bits, the
/// most significant byte first, and the packet.
fn packets(data: &[u8]) -> Vec<(u32, &[u8])> {
    let (mut all, mut rest) = (Vec::new(), data);
    while rest.len() >= 8 {
        let word = |at: usize| u32::from_be_bytes(rest[at..at + 4].try_into().unwrap());
        let (size, range) = (word(0) as usize, word(4));
        all.push((range, &rest[8..8 + size]));
        rest = &rest[8 + size..];
    }
    all
}

fn decode(data: &[u8], channels: usize, inversion: bool) -> (Vec<f32>, usize) {
    let mut decoder = StreamDecoder::new(channels);
    decoder.set_phase_inversion(inversion);
    let (mut out, mut wrong) = (Vec::new(), 0);
    for (range, packet) in packets(data) {
        if let Err(error) = decoder.decode(packet, &mut out) {
            println!("  {error}");
        }
        wrong += (decoder.final_range() != range) as usize;
    }
    // As the reference output is rounded.
    let round = |x: f32| (x * 32768.0).round().clamp(-32768.0, 32767.0);
    (out.into_iter().map(round).collect(), wrong)
}

/// Checks a vector with both reference outputs, and with two channels and one.
fn check(directory: &Path, number: usize) -> Vec<bool> {
    let read = |name: String| std::fs::read(directory.join(name)).ok();
    let mut results = Vec::new();
    let Some(bits) = read(format!("testvector{number:02}.bit")) else {
        return results;
    };
    for (suffix, inversion) in [("", true), ("m", false)] {
        let Some(reference) = read(format!("testvector{number:02}{suffix}.dec")) else {
            continue;
        };
        let samples = reference.chunks_exact(2);
        let samples = samples.map(|s| i16::from_le_bytes([s[0], s[1]]).into());
        let stereo: Vec<f32> = samples.collect();
        let pairs = stereo.chunks_exact(2);
        let mono: Vec<f32> = pairs.map(|pair| 0.5 * (pair[0] + pair[1])).collect();
        for (channels, reference) in [(2, &stereo), (1, &mono)] {
            let (ours, wrong) = decode(&bits, channels, inversion);
            let quality = quality(reference, &ours, channels);
            let pairs = reference.iter().zip(&ours);
            let most = pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            let pass = quality >= 0.0 && wrong == 0;
            println!(
                "{number:02}{suffix:1} {channels} ch  quality {quality:5.1}  \
                 largest difference {most:7.1}  wrong ranges {wrong:3}  {}",
                if pass { "pass" } else { "FAIL" }
            );
            results.push(pass);
        }
    }
    results
}

fn main() -> ExitCode {
    let Some(directory) = std::env::args().nth(1) else {
        eprintln!("usage: opus_vectors <directory of testvectorNN.bit>");
        return ExitCode::from(2);
    };
    let results: Vec<_> = std::thread::scope(|scope| {
        let directory = Path::new(&directory);
        let start = |number| scope.spawn(move || check(directory, number));
        let threads: Vec<_> = (1..=12).map(start).collect();
        threads
            .into_iter()
            .flat_map(|t| t.join().unwrap())
            .collect()
    });
    let passed = results.iter().filter(|&&pass| pass).count();
    let failed = results.len() - passed;
    println!("{passed} passed, {failed} failed");
    ExitCode::from((failed > 0 || passed == 0) as u8)
}
