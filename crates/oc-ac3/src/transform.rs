//! From coefficients to samples: the inverse transforms of 512 and of twice 256
//! points, the window and the overlap (clause 6.9.4).
//!
//! The loops are written so that the compiler makes vectors of them. They are
//! compiled once for any processor, which on aarch64 has NEON, and once for AVX2.
//! Nothing is reordered or fused, so that the samples are the same everywhere.

use std::f64::consts::PI;
use std::sync::OnceLock;

/// A complex number for each of up to `N` points.
#[derive(Clone, Copy)]
struct Points<const N: usize> {
    re: [f32; N],
    im: [f32; N],
}

impl<const N: usize> Points<N> {
    const ZERO: Points<N> = Points {
        re: [0.0; N],
        im: [0.0; N],
    };

    /// `e^(i * angle(n))`
    fn turns(angle: impl Fn(usize) -> f64) -> Points<N> {
        let mut points = Points::ZERO;
        for n in 0..N {
            let (sin, cos) = angle(n).sin_cos();
            (points.re[n], points.im[n]) = (cos as f32, sin as f32);
        }
        points
    }
}

struct Tables {
    /// `w` (Table 6.33), with all its digits.
    window: [f32; 256],
    /// `xcos1 + i xsin1` and `xcos2 + i xsin2`
    long: Points<128>,
    short: Points<64>,
    /// For the steps of the transform of 128 points, and then of 64.
    steps_128: (Roots<32>, Roots<8>, Roots<2>),
    steps_64: (Roots<16>, Roots<4>, Roots<1>),
}

/// The first, second and third power of the first `N` roots of `4 * N`.
type Roots<const N: usize> = [Points<N>; 3];

fn roots<const N: usize>() -> Roots<N> {
    [1, 2, 3].map(|power| Points::turns(|n| 2.0 * PI * (power * n) as f64 / (4 * N) as f64))
}

/// The window of Kaiser and Bessel with a parameter of 5, from which the printed
/// one is rounded to five digits.
fn window() -> [f64; 256] {
    let bessel = |x: f64| {
        let (mut sum, mut term) = (1.0, 1.0);
        for k in 1..60 {
            term *= (x / 2.0 / f64::from(k)).powi(2);
            sum += term;
        }
        sum
    };
    let kernel = |n: usize| {
        let x = n as f64 / 128.0 - 1.0;
        bessel(5.0 * PI * (1.0 - x * x).max(0.0).sqrt())
    };
    let total: f64 = (0..=256).map(kernel).sum();
    let mut sum = 0.0;
    let mut window = [0.0; 256];
    for (n, value) in window.iter_mut().enumerate() {
        sum += kernel(n);
        *value = (sum / total).sqrt();
    }
    window
}

impl Tables {
    fn get() -> &'static Tables {
        static TABLES: OnceLock<Box<Tables>> = OnceLock::new();
        TABLES.get_or_init(|| {
            // Minus one is half a turn.
            let turn = |k: usize, n: f64| PI + 2.0 * PI * (8 * k + 1) as f64 / n;
            Box::new(Tables {
                window: window().map(|value| value as f32),
                long: Points::turns(|k| turn(k, 8.0 * 512.0)),
                short: Points::turns(|k| turn(k, 4.0 * 512.0)),
                steps_128: (roots(), roots(), roots()),
                steps_64: (roots(), roots(), roots()),
            })
        })
    }
}

/// Four points of a Fourier transform with positive exponents.
#[inline(always)]
fn butterfly(a: [f32; 2], b: [f32; 2], c: [f32; 2], d: [f32; 2]) -> [[f32; 2]; 4] {
    let add = |a: [f32; 2], b: [f32; 2]| [a[0] + b[0], a[1] + b[1]];
    let sub = |a: [f32; 2], b: [f32; 2]| [a[0] - b[0], a[1] - b[1]];
    let (even, odd) = (add(a, c), add(b, d));
    let (left, right) = (sub(a, c), sub(b, d));
    let turned = [-right[1], right[0]];
    [
        add(even, odd),
        add(left, turned),
        sub(even, odd),
        sub(left, turned),
    ]
}

#[inline(always)]
fn times(a: [f32; 2], re: f32, im: f32) -> [f32; 2] {
    [a[0] * re - a[1] * im, a[0] * im + a[1] * re]
}

/// The first step of a transform that sorts itself (Stockham): `L` times four of
/// the `N` points, a quarter of them apart, become neighbours.
#[inline(always)]
fn first_step<const L: usize, const N: usize>(from: &Points<N>, to: &mut Points<N>, r: &Roots<L>) {
    assert!(4 * L == N);
    fn part<const L: usize>(x: &[f32], n: usize) -> &[f32; L] {
        x[n * L..][..L].try_into().unwrap()
    }
    let re = [0, 1, 2, 3].map(|n| part::<L>(&from.re, n));
    let im = [0, 1, 2, 3].map(|n| part::<L>(&from.im, n));
    let mut out = [Points::<L>::ZERO; 4];
    for l in 0..L {
        let at = |n: usize| [re[n][l], im[n][l]];
        let [a, b, c, d] = butterfly(at(0), at(1), at(2), at(3));
        let b = times(b, r[0].re[l], r[0].im[l]);
        let c = times(c, r[1].re[l], r[1].im[l]);
        let d = times(d, r[2].re[l], r[2].im[l]);
        ([out[0].re[l], out[0].im[l]], [out[1].re[l], out[1].im[l]]) = (a, b);
        ([out[2].re[l], out[2].im[l]], [out[3].re[l], out[3].im[l]]) = (c, d);
    }
    for (l, to) in to.re.chunks_exact_mut(4).enumerate() {
        to.copy_from_slice(&[out[0].re[l], out[1].re[l], out[2].re[l], out[3].re[l]]);
    }
    for (l, to) in to.im.chunks_exact_mut(4).enumerate() {
        to.copy_from_slice(&[out[0].im[l], out[1].im[l], out[2].im[l], out[3].im[l]]);
    }
}

/// A later step: the same for `M` points next to each other.
#[inline(always)]
fn step<const L: usize, const M: usize, const N: usize>(
    from: &Points<N>,
    to: &mut Points<N>,
    r: &Roots<L>,
) {
    assert!(4 * L * M == N);
    fn part<const M: usize>(x: &[f32], at: usize) -> &[f32; M] {
        x[at..at + M].try_into().unwrap()
    }
    for l in 0..L {
        let re = [0, 1, 2, 3].map(|n| part::<M>(&from.re, (n * L + l) * M));
        let im = [0, 1, 2, 3].map(|n| part::<M>(&from.im, (n * L + l) * M));
        let mut out = [Points::<M>::ZERO; 4];
        for m in 0..M {
            let at = |n: usize| [re[n][m], im[n][m]];
            let [a, b, c, d] = butterfly(at(0), at(1), at(2), at(3));
            let b = times(b, r[0].re[l], r[0].im[l]);
            let c = times(c, r[1].re[l], r[1].im[l]);
            let d = times(d, r[2].re[l], r[2].im[l]);
            ([out[0].re[m], out[0].im[m]], [out[1].re[m], out[1].im[m]]) = (a, b);
            ([out[2].re[m], out[2].im[m]], [out[3].re[m], out[3].im[m]]) = (c, d);
        }
        for (n, out) in out.iter().enumerate() {
            to.re[(4 * l + n) * M..][..M].copy_from_slice(&out.re);
            to.im[(4 * l + n) * M..][..M].copy_from_slice(&out.im);
        }
    }
}

#[inline(always)]
fn fourier_128(x: &mut Points<128>, y: &mut Points<128>, tables: &Tables) {
    let steps = &tables.steps_128;
    first_step::<32, 128>(x, y, &steps.0);
    step::<8, 4, 128>(y, x, &steps.1);
    step::<2, 16, 128>(x, y, &steps.2);
    for (x, y) in [(&mut x.re, &y.re), (&mut x.im, &y.im)] {
        let (low, high) = y.split_at(64);
        let (sums, differences) = x.split_at_mut(64);
        for n in 0..64 {
            sums[n] = low[n] + high[n];
            differences[n] = low[n] - high[n];
        }
    }
}

#[inline(always)]
fn fourier_64(x: &mut Points<64>, tables: &Tables) {
    let mut y = Points::ZERO;
    let steps = &tables.steps_64;
    first_step::<16, 64>(x, &mut y, &steps.0);
    step::<4, 4, 64>(&y, x, &steps.1);
    step::<1, 16, 64>(x, &mut y, &steps.2);
    *x = y;
}

/// `a[n] + i b[n]` times `turns[n]` times `gain`.
#[inline(always)]
fn turn<const N: usize>(x: &mut Points<N>, turns: &Points<N>, gain: f32) {
    for n in 0..N {
        let (re, im) = (x.re[n] * gain, x.im[n] * gain);
        [x.re[n], x.im[n]] = times([re, im], turns.re[n], turns.im[n]);
    }
}

/// The steps 1 to 5 without the window. `high` is in reverse order, as its window is.
#[inline(always)]
fn long(x: &[f32; 256], gain: f32, tables: &Tables, work: &mut Work) {
    let Work { z, y, low, high } = work;
    for k in 0..128 {
        z.re[k] = x[255 - 2 * k];
        z.im[k] = x[2 * k];
    }
    turn(z, &tables.long, gain);
    fourier_128(z, y, tables);
    turn(z, &tables.long, 1.0);
    for n in 0..64 {
        low[2 * n] = -z.im[64 + n];
        low[2 * n + 1] = z.re[63 - n];
        low[128 + 2 * n] = -z.re[n];
        low[129 + 2 * n] = z.im[127 - n];
        high[255 - 2 * n] = -z.re[64 + n];
        high[254 - 2 * n] = z.im[63 - n];
        high[127 - 2 * n] = z.im[n];
        high[126 - 2 * n] = -z.re[127 - n];
    }
}

#[inline(always)]
fn short(x: &[f32; 256], gain: f32, tables: &Tables, work: &mut Work) {
    let Work { low, high, .. } = work;
    let [first, second] = [0, 1].map(|odd| {
        let mut z = Points::<64>::ZERO;
        for k in 0..64 {
            z.re[k] = x[2 * (127 - 2 * k) + odd];
            z.im[k] = x[4 * k + odd];
        }
        turn(&mut z, &tables.short, gain);
        fourier_64(&mut z, tables);
        turn(&mut z, &tables.short, 1.0);
        z
    });
    for n in 0..64 {
        low[2 * n] = -first.im[n];
        low[2 * n + 1] = first.re[63 - n];
        low[128 + 2 * n] = -first.re[n];
        low[129 + 2 * n] = first.im[63 - n];
        high[255 - 2 * n] = -second.re[n];
        high[254 - 2 * n] = second.im[63 - n];
        high[127 - 2 * n] = second.im[n];
        high[126 - 2 * n] = -second.re[63 - n];
    }
}

/// What the steps between leave, and both halves of the result.
struct Work {
    z: Points<128>,
    y: Points<128>,
    low: [f32; 256],
    high: [f32; 256],
}

/// One block of one channel.
#[derive(Clone, Copy)]
struct Job<'a> {
    coefs: &'a [f32; 256],
    is_short: bool,
    gain: f32,
}

#[inline(always)]
fn synthesize(
    job: Job,
    tables: &Tables,
    work: &mut Work,
    overlap: &mut [f32; 256],
    out: &mut [f32; 256],
) {
    // The sum of both halves is doubled in step 6.
    let gain = 2.0 * job.gain;
    match job.is_short {
        false => long(job.coefs, gain, tables, work),
        true => short(job.coefs, gain, tables, work),
    }
    for n in 0..256 {
        out[n] = work.low[n] * tables.window[n] + overlap[n];
    }
    for n in 0..256 {
        overlap[n] = work.high[255 - n] * tables.window[255 - n];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn synthesize_avx2(
    job: Job,
    tables: &Tables,
    work: &mut Work,
    overlap: &mut [f32; 256],
    out: &mut [f32; 256],
) {
    synthesize(job, tables, work, overlap, out)
}

pub struct Synthesis {
    tables: &'static Tables,
    work: Box<Work>,
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
}

impl Synthesis {
    pub fn new() -> Synthesis {
        Synthesis {
            tables: Tables::get(),
            work: Box::new(Work {
                z: Points::ZERO,
                y: Points::ZERO,
                low: [0.0; 256],
                high: [0.0; 256],
            }),
            #[cfg(target_arch = "x86_64")]
            avx2: is_x86_feature_detected!("avx2"),
        }
    }

    /// Turns the coefficients of a block into samples. `overlap` is what the block
    /// before left for this one.
    pub fn block(
        &mut self,
        coefs: &[f32; 256],
        is_short: bool,
        gain: f32,
        overlap: &mut [f32; 256],
        out: &mut [f32; 256],
    ) {
        let job = Job {
            coefs,
            is_short,
            gain,
        };
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            // SAFETY: the processor was asked for AVX2.
            return unsafe { synthesize_avx2(job, self.tables, &mut self.work, overlap, out) };
        }
        synthesize(job, self.tables, &mut self.work, overlap, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: u32) -> [f32; 256] {
        let mut state = seed;
        [0; 256].map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state as i32 as f32 / 2f32.powi(31)
        })
    }

    /// The definition of the transform (clause 7.2.3.2 turned around): `size` points
    /// with the phase of a long block, or of the first or second short one.
    fn direct(coefs: &[f64], size: usize, shift: f64) -> Vec<f64> {
        let phase = |k: usize, n: usize| {
            let angle = PI / (2 * size) as f64 * (2 * n + 1) as f64 * (2 * k + 1) as f64;
            (angle + PI / 4.0 * (2 * k + 1) as f64 * (1.0 + shift)).cos()
        };
        (0..size)
            .map(|n| (0..size / 2).map(|k| -coefs[k] * phase(k, n)).sum())
            .collect()
    }

    fn check(is_short: bool) {
        let coefs = noise(7);
        let window = window();
        let wide: Vec<f64> = coefs.iter().map(|&x| f64::from(x)).collect();
        let time = if is_short {
            let of = |odd: usize| {
                wide.iter()
                    .skip(odd)
                    .step_by(2)
                    .copied()
                    .collect::<Vec<_>>()
            };
            let mut time = direct(&of(0), 256, -1.0);
            time.extend(direct(&of(1), 256, 1.0));
            time
        } else {
            direct(&wide, 512, 0.0)
        };
        let mut overlap = noise(8);
        let before = overlap;
        let mut out = [0.0; 256];
        Synthesis::new().block(&coefs, is_short, 0.5, &mut overlap, &mut out);
        for n in 0..256 {
            let low = time[n] * window[n] + f64::from(before[n]);
            let high = time[256 + n] * window[255 - n];
            assert!(
                (low - f64::from(out[n])).abs() < 1e-5,
                "{n}: {low}, {}",
                out[n]
            );
            assert!((high - f64::from(overlap[n])).abs() < 1e-5, "{n}: {high}");
        }
    }

    #[test]
    fn a_long_block_is_the_cosine_sum() {
        check(false);
    }

    #[test]
    fn two_short_blocks_are_cosine_sums() {
        check(true);
    }

    #[test]
    fn the_window_is_the_printed_one_and_keeps_power() {
        let window = window();
        // Table 6.33: every 25th value
        let printed = [
            0.00014, 0.01279, 0.07261, 0.21618, 0.44030, 0.68476, 0.87160, 0.96674, 0.99558,
            0.99981, 1.0,
        ];
        for (n, printed) in (0..).step_by(25).zip(printed) {
            assert!((window[n] - printed).abs() <= 0.000_005, "{n}");
        }
        for n in 0..256 {
            let power = window[n].powi(2) + window[255 - n].powi(2);
            assert!((power - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_gives_the_same_samples() {
        let mut synthesis = Synthesis::new();
        let run = |synthesis: &mut Synthesis| {
            [false, true].map(|is_short| {
                let (mut overlap, mut out) = (noise(3), [0.0; 256]);
                synthesis.block(&noise(4), is_short, 0.7, &mut overlap, &mut out);
                (overlap.map(f32::to_bits), out.map(f32::to_bits))
            })
        };
        let wide = run(&mut synthesis);
        synthesis.avx2 = false;
        assert!(wide == run(&mut synthesis));
    }
}
