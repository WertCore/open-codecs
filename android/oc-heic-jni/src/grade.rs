//! The pictures of an edited video: colours, size and orientation, from the
//! samples of a decoder to those of an encoder or a screen.
//!
//! Colours are worked on row by row as numbers from 0 for black to 1 for white,
//! with the curve of an SDR screen. HDR goes on above that up to the brightest
//! light it can have, so that the same adjustments fit both, and an edited video
//! keeps the curve, the primaries and the depth it came with.

use std::ops::Range;
use std::sync::OnceLock;

use oc_media::hdr::{hlg_to_linear, light_to_pq, linear_to_hlg, pq_to_light, Hdr, HDR_MAX, PEAK, SDR_WHITE};
use oc_media::{Color, Frame, Plane, Samples};
use oc_player::{chroma_weights, luma_weights, matrix_of};

use crate::video_edit::RenderConfig;

/// What values can be, and what counts as their brightness.
pub struct Tone {
    /// The largest value, 1 for SDR.
    pub peak: f32,
    /// Weights of red, green and blue in luma.
    pub luma: [f32; 3],
}

impl Tone {
    pub const SDR: Tone = Tone { peak: 1.0, luma: [0.2126, 0.7152, 0.0722] };
}

/// Applies the adjustments and the filter to a row of a picture, in the order of
/// `EditEngine.colorPass` in Kotlin. `y` is the place of the row in the whole
/// picture, which is `height` rows high.
pub fn look([r, g, b]: [&mut [f32]; 3], y: usize, height: usize, cfg: &RenderConfig, tone: &Tone) {
    let n = r.len();
    let (g, b) = (&mut g[..n], &mut b[..n]);
    let a = &cfg.adjustments;
    let [exposure, brilliance, highlights, shadows, contrast, brightness, black_point] =
        [a[0], a[1], a[2], a[3], a[4], a[5], a[6]];
    let [saturation, vibrance, warmth, tint, vignette] = [a[7], a[8], a[9], a[10], a[12]];
    let Tone { peak, luma: [wr, wg, wb] } = *tone;
    let clip = |v: f32| v.max(0.0).min(peak);

    // Each step is a loop of its own over the row, for vector instructions.
    macro_rules! each {
        (|$r:ident, $g:ident, $b:ident| $new:expr) => {
            for i in 0..n {
                let ($r, $g, $b) = (r[i], g[i], b[i]);
                let new: [f32; 3] = $new;
                (r[i], g[i], b[i]) = (clip(new[0]), clip(new[1]), clip(new[2]));
            }
        };
    }
    macro_rules! luma {
        ($r:expr, $g:expr, $b:expr) => {
            wr * $r + wg * $g + wb * $b
        };
    }
    // Away from grey, or closer to it.
    macro_rules! saturate {
        ($by:expr) => {{
            let by: f32 = $by;
            each!(|r, g, b| {
                let l = luma!(r, g, b);
                [l + (r - l) * by, l + (g - l) * by, l + (b - l) * by]
            })
        }};
    }

    let scale = 2.0f32.powf(exposure);
    let lift = brightness * 0.22;
    if scale != 1.0 || lift != 0.0 {
        each!(|r, g, b| [r * scale + lift, g * scale + lift, b * scale + lift]);
    }
    if brilliance != 0.0 {
        let factor = 1.0 + brilliance * 0.14;
        each!(|r, g, b| {
            let dark = (1.0 - luma!(r, g, b)).max(0.0);
            let lift = brilliance * 0.16 * dark * dark;
            [r, g, b].map(|v| (v + lift - 0.5) * factor + 0.5)
        });
    }
    if highlights != 0.0 {
        each!(|r, g, b| {
            let l = luma!(r, g, b).min(1.0);
            let factor = 1.0 + highlights * 0.45 * l * l;
            [r * factor, g * factor, b * factor]
        });
    }
    if shadows != 0.0 {
        each!(|r, g, b| {
            let dark = (1.0 - luma!(r, g, b)).max(0.0);
            let lift = shadows * 0.28 * dark * dark;
            [r + lift, g + lift, b + lift]
        });
    }
    let black = black_point * 0.22;
    if black > 0.0 {
        let stretch = 1.0 / (1.0 - black);
        each!(|r, g, b| [(r - black) * stretch, (g - black) * stretch, (b - black) * stretch]);
    } else if black < 0.0 {
        let keep = 1.0 + black;
        each!(|r, g, b| [r * keep - black, g * keep - black, b * keep - black]);
    }
    if contrast != 0.0 {
        let factor = 1.0 + contrast * 0.7;
        each!(|r, g, b| [(r - 0.5) * factor + 0.5, (g - 0.5) * factor + 0.5, (b - 0.5) * factor + 0.5]);
    }
    if saturation != 0.0 {
        saturate!(1.0 + saturation);
    }
    if vibrance != 0.0 {
        each!(|r, g, b| {
            let grey = (1.0 - (r.max(g).max(b) - r.min(g).min(b))).max(0.0);
            let by = 1.0 + vibrance * grey * 1.1;
            let l = luma!(r, g, b);
            [l + (r - l) * by, l + (g - l) * by, l + (b - l) * by]
        });
    }
    if warmth != 0.0 {
        let (red, blue) = (1.0 + warmth * 0.22, 1.0 - warmth * 0.22);
        each!(|r, g, b| [r * red, g, b * blue]);
    }
    if tint != 0.0 {
        let (green, others) = (1.0 - tint * 0.16, 1.0 + tint * 0.05);
        each!(|r, g, b| [r * others, g * green, b * others]);
    }
    let amount = if cfg.filter == 0 { 0.0 } else { cfg.filter_intensity.clamp(0.0, 1.0) };
    if amount > 0.0 {
        // Part of the way to the colours of the filter.
        macro_rules! filter {
            (|$r:ident, $g:ident, $b:ident| $new:expr) => {
                each!(|r, g, b| {
                    let ($r, $g, $b) = (r, g, b);
                    let new: [f32; 3] = $new;
                    [r + (clip(new[0]) - r) * amount, g + (clip(new[1]) - g) * amount, b + (clip(new[2]) - b) * amount]
                })
            };
        }
        // Away from grey, then contrast; and a factor and an offset for each.
        macro_rules! dramatic {
            ($colour:expr, $contrast:expr, $by:expr, $add:expr) => {
                filter!(|r, g, b| {
                    let l = luma!(r, g, b);
                    let one = |v: f32| clip(((l + (v - l) * $colour) - 0.5) * $contrast + 0.5);
                    [one(r) * $by[0] + $add[0], one(g) * $by[1] + $add[1], one(b) * $by[2] + $add[2]]
                })
            };
        }
        macro_rules! grey {
            ($contrast:expr, $middle:expr, $by:expr) => {
                filter!(|r, g, b| {
                    let v = clip((luma!(r, g, b) - 0.5) * $contrast + $middle);
                    [v * $by[0], v * $by[1], v * $by[2]]
                })
            };
        }
        match cfg.filter {
            // Vibrant, warm and cool.
            1 => filter!(|r, g, b| {
                let l = luma!(r, g, b);
                [r, g, b].map(|v| (clip(l + (v - l) * 1.32) - 0.5) * 1.08 + 0.51)
            }),
            2 => filter!(|r, g, b| [r * 1.12 + 0.01, g * 1.02, b * 0.88]),
            3 => filter!(|r, g, b| [r * 0.90, g * 1.01, b * 1.12 + 0.01]),
            // Mono, silvertone and noir.
            4 => grey!(1.12, 0.5, [1.0, 1.0, 1.0]),
            5 => grey!(1.10, 0.52, [1.08, 1.0, 0.86]),
            6 => grey!(1.5, 0.47, [1.0, 1.0, 1.0]),
            // Dramatic, also warm and cool.
            7 => dramatic!(0.72, 1.36, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]),
            8 => dramatic!(0.8, 1.32, [1.10, 1.0, 0.90], [0.01, 0.0, 0.0]),
            9 => dramatic!(0.8, 1.32, [0.90, 1.0, 1.10], [0.0, 0.0, 0.01]),
            _ => {}
        }
    }
    if vignette != 0.0 {
        let dy = (y as f32 + 0.5) * (1.0 / height as f32) - 0.5;
        let (inverse, amount) = (1.0 / n as f32, vignette * 0.65);
        for i in 0..n {
            let dx = (i as f32 + 0.5) * inverse - 0.5;
            let by = 1.0 - amount * ((dx * dx + dy * dy) * 2.0);
            (r[i], g[i], b[i]) = (clip(r[i] * by), clip(g[i] * by), clip(b[i] * by));
        }
    }
}

/// Between the values of HDR samples and those that [`look`] takes. A value is
/// the light relative to the white of SDR, with a gamma of 2.2.
pub struct Curve {
    to: Vec<f32>,
    back: Vec<f32>,
    pub peak: f32,
}

const STEPS: usize = 4096;
const GAMMA: f64 = 2.2;

/// The value for light in cd/m2.
fn value_of(light: f64) -> f32 {
    (light / SDR_WHITE).powf(1.0 / GAMMA) as f32
}

impl Curve {
    /// `None` for SDR.
    pub fn of(color: Color) -> Option<&'static Curve> {
        static CURVES: [OnceLock<Curve>; 2] = [OnceLock::new(), OnceLock::new()];
        match color.transfer {
            16 => Some(CURVES[0].get_or_init(|| Curve::new(pq_to_light, light_to_pq))),
            // Light of each colour on a screen of 1000 cd/m2 (BT.2100, table 5).
            18 => Some(CURVES[1].get_or_init(|| {
                Curve::new(
                    |v| PEAK * hlg_to_linear(v).powf(1.2),
                    |light| linear_to_hlg((light / PEAK).powf(1.0 / 1.2)),
                )
            })),
            _ => None,
        }
    }

    fn new(to_light: impl Fn(f64) -> f64, from_light: impl Fn(f64) -> f64) -> Curve {
        let peak = (to_light(1.0) / SDR_WHITE).powf(1.0 / GAMMA);
        let table = |f: &dyn Fn(f64) -> f64| (0..=STEPS + 1).map(|i| f((i as f64 / STEPS as f64).min(1.0)) as f32).collect();
        Curve {
            to: table(&|v| value_of(to_light(v)) as f64),
            // By the square root, as these curves are steep near black.
            back: table(&|root| from_light((root * root * peak).powf(GAMMA) * SDR_WHITE).clamp(0.0, 1.0)),
            peak: peak as f32,
        }
    }

    fn through(table: &[f32], v: f32) -> f32 {
        let at = v.max(0.0).min(1.0) * STEPS as f32;
        let i = at as usize;
        let (a, b) = (table[i], table[i + 1]);
        a + (b - a) * (at - i as f32)
    }

    /// The value of a sample from 0 to 1.
    pub fn value(&self, sample: f32) -> f32 {
        Curve::through(&self.to, sample)
    }

    pub fn sample(&self, value: f32) -> f32 {
        Curve::through(&self.back, (value / self.peak).max(0.0).sqrt())
    }
}

/// A picture whose colours are read or changed.
pub struct Source<'a> {
    frame: &'a Frame,
    cfg: &'a RenderConfig,
    curve: Option<&'static Curve>,
    tone: Tone,
    levels: Levels,
}

/// How samples stand for numbers from 0 to 1, and for chroma from -0.5 to 0.5.
#[derive(Clone, Copy)]
struct Levels {
    black: f32,
    luma: f32,
    neutral: f32,
    chroma: f32,
    max: f32,
}

impl Levels {
    fn of(bit_depth: u8, full_range: bool) -> Levels {
        let step = (1u32 << (bit_depth - 8)) as f32;
        let max = 256.0 * step - 1.0;
        match full_range {
            true => Levels { black: 0.0, luma: max, neutral: 128.0 * step, chroma: max, max },
            false => Levels { black: 16.0 * step, luma: 219.0 * step, neutral: 128.0 * step, chroma: 224.0 * step, max },
        }
    }
}

/// Samples of an encoder.
pub trait Sample: Copy + Default + Send + Sync + 'static {
    fn of(v: f32) -> Self;
    fn from_bits(v: u32) -> Self;
    fn bits(self) -> u32;
    /// Samples that are of this type.
    fn slice(samples: Samples<'_>) -> Option<&[Self]>;
}

impl Sample for u8 {
    #[inline(always)]
    fn of(v: f32) -> u8 {
        v as u8
    }
    #[inline(always)]
    fn from_bits(v: u32) -> u8 {
        v as u8
    }
    #[inline(always)]
    fn bits(self) -> u32 {
        self as u32
    }
    fn slice(samples: Samples<'_>) -> Option<&[u8]> {
        match samples {
            Samples::Bytes(samples) => Some(samples),
            _ => None,
        }
    }
}

impl Sample for u16 {
    #[inline(always)]
    fn of(v: f32) -> u16 {
        v as u16
    }
    #[inline(always)]
    fn from_bits(v: u32) -> u16 {
        v as u16
    }
    #[inline(always)]
    fn bits(self) -> u32 {
        self as u32
    }
    fn slice(samples: Samples<'_>) -> Option<&[u16]> {
        match samples {
            Samples::Words(samples) => Some(samples),
            _ => None,
        }
    }
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(8)
}

/// The colours of the samples that an encoder gets for `frame`.
pub fn coded_color(frame: &Frame, look: bool) -> Color {
    let matrix = matrix_of(&frame.info);
    // Red, green and blue cannot be coded with less chroma, and the decoders of
    // phones do not all know YCgCo.
    let matrix = if matches!(matrix, 0 | 8) && look { 1 } else { matrix };
    Color { matrix, ..frame.info.color }
}

impl<'a> Source<'a> {
    pub fn new(frame: &'a Frame, cfg: &'a RenderConfig) -> Source<'a> {
        let curve = Curve::of(frame.info.color);
        // The weights of the primaries, whatever the matrix is.
        let luma = match frame.info.color.primaries {
            9 => [0.2627, 0.6780, 0.0593],
            11 | 12 => [0.2290, 0.6917, 0.0793],
            _ => Tone::SDR.luma,
        };
        Source {
            frame,
            cfg,
            curve,
            tone: Tone { peak: curve.map_or(1.0, |curve| curve.peak), luma },
            levels: Levels::of(frame.info.bit_depth, frame.info.color.full_range),
        }
    }

    /// Calls `out` with each of the rows: its number, and red, green and blue
    /// from 0 to 1 with the curve of the video.
    pub fn rows(&self, rows: Range<usize>, mut out: impl FnMut(usize, [&[f32]; 3])) {
        let (width, height) = (self.frame.info.width, self.frame.info.height);
        let mut finish = |y: usize, mut rgb: [&mut [f32]; 3]| {
            if let Some(curve) = self.curve.filter(|_| self.cfg.look_active()) {
                for row in &mut rgb {
                    row.iter_mut().for_each(|v| *v = curve.sample(*v));
                }
            }
            let [r, g, b] = rgb;
            out(y, [r, g, b]);
        };
        let row = || vec![0f32; width * 3];
        let sharpness = self.cfg.adjustments[11];
        if sharpness.abs() <= 0.01 || !self.cfg.look_active() {
            let mut chroma = Chroma::new(width);
            let mut one = row();
            for y in rows {
                let mut rgb = thirds(&mut one);
                self.colours(y, &mut chroma, &mut rgb);
                finish(y, rgb);
            }
            return;
        }
        // Each row needs those around it.
        let mut chroma = Chroma::new(width);
        let mut three = [row(), row(), row()];
        let mut have = [usize::MAX; 3];
        let mut sharp = row();
        for y in rows {
            let around = [y.saturating_sub(1), y, (y + 1).min(height - 1)];
            for near in around {
                if have[near % 3] != near {
                    have[near % 3] = near;
                    self.colours(near, &mut chroma, &mut thirds(&mut three[near % 3]));
                }
            }
            let lines = 1 + (y > 0) as usize + (y + 1 < height) as usize;
            for c in 0..3 {
                let part = c * width..(c + 1) * width;
                let near = [0, 1, 2].map(|i| &three[around[i] % 3][part.clone()]);
                let used: &[&[f32]] = match lines {
                    3 => &near,
                    // The row at the edge is there twice.
                    2 if y == 0 => &near[1..],
                    2 => &near[..2],
                    _ => &near[1..2],
                };
                sharpen(used, near[1], &mut sharp[part], sharpness * 1.1, self.tone.peak);
            }
            finish(y, thirds(&mut sharp));
        }
    }

    /// A row with the look, but not sharpened.
    fn colours(&self, y: usize, chroma: &mut Chroma, rgb: &mut [&mut [f32]; 3]) {
        chroma.load(self.frame, y);
        let Levels { black, luma, .. } = self.levels;
        let line = &mut chroma.luma[..];
        convert(self.frame.y.row(y), line);
        let scale = 1.0 / luma;
        line.iter_mut().for_each(|v| *v = (*v - black) * scale);
        let green_only = matrix_of(&self.frame.info) == 0;
        for c in 0..3 {
            let to = &mut rgb[c][..];
            for ((to, &l), &add) in to.iter_mut().zip(&*line).zip(&chroma.add[c]) {
                let l = if green_only && c != 1 { 0.0 } else { l };
                *to = (l + add).max(0.0).min(1.0);
            }
        }
        if !self.cfg.look_active() {
            return;
        }
        if let Some(curve) = self.curve {
            for row in rgb.iter_mut() {
                row.iter_mut().for_each(|v| *v = curve.value(*v));
            }
        }
        let [r, g, b] = rgb;
        look([r, g, b], y, self.frame.info.height, self.cfg, &self.tone);
    }
}

fn thirds(row: &mut [f32]) -> [&mut [f32]; 3] {
    let n = row.len() / 3;
    let (r, rest) = row.split_at_mut(n);
    let (g, b) = rest.split_at_mut(n);
    [r, g, b]
}

fn convert(from: Samples, to: &mut [f32]) {
    match from {
        Samples::Bytes(from) => to.iter_mut().zip(from).for_each(|(to, &v)| *to = v as f32),
        Samples::Words(from) => to.iter_mut().zip(from).for_each(|(to, &v)| *to = v as f32),
    }
}

/// What the chroma of a row adds to each colour.
struct Chroma {
    row: usize,
    luma: Vec<f32>,
    add: [Vec<f32>; 3],
}

impl Chroma {
    fn new(width: usize) -> Chroma {
        Chroma { row: usize::MAX, luma: vec![0.0; width], add: [0; 3].map(|_| vec![0.0; width]) }
    }

    fn load(&mut self, frame: &Frame, y: usize) {
        let (sub_w, sub_h) = frame.info.chroma.subsampling();
        let row = y / sub_h;
        if self.row == row {
            return;
        }
        self.row = row;
        let (Some(u), Some(v)) = (&frame.u, &frame.v) else { return };
        if u.height() == 0 || v.height() == 0 || u.width() == 0 || v.width() == 0 {
            return;
        }
        let levels = Levels::of(frame.info.bit_depth, frame.info.color.full_range);
        let rgb = matrix_of(&frame.info) == 0;
        let (neutral, scale) = if rgb { (levels.black, levels.luma) } else { (levels.neutral, levels.chroma) };
        let weights = chroma_weights(&frame.info);
        let n = self.luma.len().div_ceil(sub_w);
        let mut both = [vec![0f32; n], vec![0f32; n]];
        for (line, plane) in both.iter_mut().zip([u, v]) {
            let from = plane.row(row.min(plane.height() - 1));
            convert(from, line);
            let last = from.len().min(n);
            let edge = line[last - 1];
            line[last..].fill(edge);
            line.iter_mut().for_each(|v| *v = (*v - neutral) / scale);
        }
        let [u, v] = &both;
        for (add, [a, b]) in self.add.iter_mut().zip(weights) {
            let (a, b) = (a as f32, b as f32);
            if sub_w == 2 {
                let mut pairs = add.chunks_exact_mut(2);
                for ((pair, &u), &v) in pairs.by_ref().zip(u).zip(v) {
                    let v = a * u + b * v;
                    pair[0] = v;
                    pair[1] = v;
                }
                if let ([last], Some(&u), Some(&v)) = (pairs.into_remainder(), u.last(), v.last()) {
                    *last = a * u + b * v;
                }
            } else {
                for ((to, &u), &v) in add.iter_mut().zip(u).zip(v) {
                    *to = a * u + b * v;
                }
            }
        }
    }
}

/// Away from the mean of the samples around each one, or closer to it.
fn sharpen(rows: &[&[f32]], own: &[f32], out: &mut [f32], amount: f32, peak: f32) {
    let n = own.len();
    let column = |x: usize| rows.iter().map(|row| row[x]).sum::<f32>();
    let amount = amount.max(-1.0);
    let edge = |x: usize| {
        let near = x.saturating_sub(1)..(x + 2).min(n);
        let count = near.len() * rows.len();
        let mean = near.map(column).sum::<f32>() / count as f32;
        (own[x] + amount * (own[x] - mean)).max(0.0).min(peak)
    };
    let first = edge(0);
    let last = edge(n - 1);
    if n > 2 {
        let share = 1.0 / (3 * rows.len()) as f32;
        let mut sums = vec![0f32; n];
        for row in rows {
            sums.iter_mut().zip(*row).for_each(|(sum, v)| *sum += v);
        }
        for ((to, near), own) in out[1..n - 1].iter_mut().zip(sums.windows(3)).zip(&own[1..]) {
            let mean = (near[0] + near[1] + near[2]) * share;
            *to = (own + amount * (own - mean)).max(0.0).min(peak);
        }
    }
    out[0] = first;
    out[n - 1] = last;
}

/// What a window takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pixels {
    /// Red, green, blue and alpha in a byte each, for SDR.
    Rgba8,
    /// Ten bits each of red, green and blue from the lowest on, with the curve
    /// and primaries of the video, and two bits of alpha.
    Rgb10,
}

/// The kinds of HDR that a screen can show, as bits.
pub const SCREEN_PQ: u32 = 1;
pub const SCREEN_HLG: u32 = 2;

/// The `ADataSpace` for a window with [`Pixels::Rgb10`] of a video. `None` when
/// the video is not HDR, or the screen shows no such HDR.
pub fn window_space(color: Color, screen: u32) -> Option<i32> {
    // Standard, transfer and range in their fields: BT.2020 or P3, and all values.
    let standard = if matches!(color.primaries, 11 | 12) { 10 } else { 6 };
    let transfer = match color.transfer {
        16 if screen & SCREEN_PQ != 0 => 7,
        18 if screen & SCREEN_HLG != 0 => 8,
        _ => return None,
    };
    Some(standard << 16 | transfer << 22 | 1 << 27)
}

/// The frame with its look as pixels of four bytes, in coded orientation. Rows
/// are `stride` bytes apart. HDR video becomes SDR for [`Pixels::Rgba8`].
pub fn write_pixels(frame: &Frame, cfg: &RenderConfig, pixels: Pixels, out: &mut [u8], stride: usize) {
    let (width, height) = (frame.info.width, frame.info.height);
    if width == 0 || height == 0 || stride < width * 4 || out.len() < stride * height {
        return;
    }
    let source = Source::new(frame, cfg);
    let hdr = Hdr::of(frame.info.color).filter(|_| pixels == Pixels::Rgba8);
    let bands = if width * height < 1 << 18 { 1 } else { threads() };
    let rows = height.div_ceil(bands).next_multiple_of(2);
    std::thread::scope(|scope| {
        for (i, band) in out[..stride * height].chunks_mut(rows * stride).enumerate() {
            let source = &source;
            scope.spawn(move || {
                let top = i * rows;
                let count = band.len() / stride;
                source.rows(top..top + count, |y, [r, g, b]| {
                    let line = band[(y - top) * stride..][..width * 4].chunks_exact_mut(4);
                    let colours = r.iter().zip(g).zip(b);
                    match (pixels, hdr) {
                        (Pixels::Rgb10, _) => {
                            for (px, ((r, g), b)) in line.zip(colours) {
                                let [r, g, b] = [r, g, b].map(|v| (v * 1023.0 + 0.5) as u32);
                                px.copy_from_slice(&(r | g << 10 | b << 20 | 3 << 30).to_le_bytes());
                            }
                        }
                        (_, Some(hdr)) => {
                            for (px, ((r, g), b)) in line.zip(colours) {
                                let rgb = [r, g, b].map(|v| ((v * HDR_MAX as f32 + 0.5) as i32).min(HDR_MAX));
                                let [r, g, b] = hdr.map(rgb);
                                px.copy_from_slice(&[r, g, b, 255]);
                            }
                        }
                        _ => {
                            for (px, ((r, g), b)) in line.zip(colours) {
                                let [r, g, b] = [r, g, b].map(|v| (v * 255.0 + 0.5) as u8);
                                px.copy_from_slice(&[r, g, b, 255]);
                            }
                        }
                    }
                });
            });
        }
    });
}

/// Changes the colours of a frame of even size and writes it with 4:2:0 chroma
/// in `depth` bits: luma, Cb and Cr one after the other.
fn write_planes<T: Sample>(frame: &Frame, cfg: &RenderConfig, depth: u8, peak: Option<f32>, out: &mut [T]) {
    let (width, height) = (frame.info.width, frame.info.height);
    let color = coded_color(frame, true);
    let mut source = Source::new(frame, cfg);
    if let Some(peak) = peak.filter(|_| source.curve.is_some()) {
        source.tone.peak = source.tone.peak.min(peak);
    }
    let levels = Levels::of(depth, color.full_range);
    let [red, blue] = luma_weights(color.matrix).map(|v| v as f32);
    let green = 1.0 - red - blue;
    let (y_plane, chroma) = out.split_at_mut(width * height);
    let (u_plane, v_plane) = chroma.split_at_mut(width * height / 4);
    let rows = (height / 2).div_ceil(threads()) * 2;
    let parts = y_plane
        .chunks_mut(rows * width)
        .zip(u_plane.chunks_mut(rows / 2 * (width / 2)))
        .zip(v_plane.chunks_mut(rows / 2 * (width / 2)));
    std::thread::scope(|scope| {
        for (i, ((y_part, u_part), v_part)) in parts.enumerate() {
            let source = &source;
            scope.spawn(move || {
                let top = i * rows;
                let count = y_part.len() / width;
                let n = width / 2;
                // Sums of four pixels each: luma, blue and red.
                let mut sums = [vec![0f32; n], vec![0f32; n], vec![0f32; n]];
                let mut luma = vec![0f32; width];
                source.rows(top..top + count, |y, [r, g, b]| {
                    let line = &mut y_part[(y - top) * width..][..width];
                    for (l, ((r, g), b)) in luma.iter_mut().zip(r.iter().zip(g).zip(b)) {
                        *l = red * r + green * g + blue * b;
                    }
                    for (to, l) in line.iter_mut().zip(&luma) {
                        *to = T::of(l * levels.luma + levels.black + 0.5);
                    }
                    if y % 2 == 0 {
                        sums.iter_mut().for_each(|sums| sums.fill(0.0));
                    }
                    for (sums, row) in sums.iter_mut().zip([&luma[..], b, r]) {
                        for (sum, pair) in sums.iter_mut().zip(row.chunks_exact(2)) {
                            *sum += pair[0] + pair[1];
                        }
                    }
                    if y % 2 == 1 {
                        let at = (y - top) / 2 * n;
                        for (part, other, weight) in [(&mut *u_part, &sums[1], blue), (&mut *v_part, &sums[2], red)] {
                            let scale = levels.chroma / (8.0 * (1.0 - weight));
                            for ((to, l), c) in part[at..at + n].iter_mut().zip(&sums[0]).zip(other) {
                                let v = (c - l) * scale + levels.neutral + 0.5;
                                *to = T::of(v.max(0.0).min(levels.max));
                            }
                        }
                    }
                });
            });
        }
    });
}

/// The sum of the parts that each output sample covers of the input: the first
/// input sample, and weights of 2^14 in all.
fn coverage(from: usize, to: usize) -> Vec<(usize, Vec<u32>)> {
    (0..to)
        .map(|i| {
            let (start, end) = (i * from, (i + 1) * from);
            let first = start / to;
            let last = end.div_ceil(to).min(from);
            let mut weights: Vec<u32> = (first..last)
                .map(|k| {
                    let part = end.min((k + 1) * to) - start.max(k * to);
                    ((part << 14) as f64 / from as f64).round() as u32
                })
                .collect();
            let sum: u32 = weights.iter().sum();
            weights[0] = weights[0] + (1 << 14) - sum;
            (first, weights)
        })
        .collect()
}

/// A plane in another size, without gaps between its rows. Each sample is the
/// mean of the area that it covers.
fn resize<T: Sample>(plane: &Plane, from_depth: u8, to_depth: u8, width: usize, height: usize, out: &mut [T]) {
    let (columns, lines) = (coverage(plane.width(), width), coverage(plane.height(), height));
    // A last column or row that is too much is left out.
    let near = |old: usize, new: usize| old == new || old == new + 1;
    let same = near(plane.width(), width) && near(plane.height(), height);
    let shift = 28 + from_depth as u32 - to_depth as u32;
    let rows = height.div_ceil(threads());
    std::thread::scope(|scope| {
        for (i, out) in out[..width * height].chunks_mut(rows * width).enumerate() {
            let (columns, lines) = (&columns, &lines);
            scope.spawn(move || {
                if same {
                    for (y, out) in out.chunks_exact_mut(width).enumerate() {
                        copy_row(plane.row(i * rows + y), from_depth, to_depth, out);
                    }
                    return;
                }
                let mut sums = vec![0u64; width];
                let mut line = vec![0u32; width];
                let mut have = usize::MAX;
                for (y, out) in out.chunks_exact_mut(width).enumerate() {
                    let (first, weights) = &lines[i * rows + y];
                    sums.fill(0);
                    for (k, &weight) in weights.iter().enumerate() {
                        if have != first + k {
                            have = first + k;
                            match plane.row(have) {
                                Samples::Bytes(row) => squeeze(row, columns, &mut line),
                                Samples::Words(row) => squeeze(row, columns, &mut line),
                            }
                        }
                        sums.iter_mut().zip(&line).for_each(|(sum, &v)| *sum += v as u64 * weight as u64);
                    }
                    for (to, &sum) in out.iter_mut().zip(&sums) {
                        let v = (sum + (1 << (shift - 1))) >> shift;
                        *to = T::from_bits((v as u32).min((1 << to_depth) - 1));
                    }
                }
            });
        }
    });
}

fn squeeze<T: Copy + Into<u32>>(row: &[T], columns: &[(usize, Vec<u32>)], out: &mut [u32]) {
    for (to, (first, weights)) in out.iter_mut().zip(columns) {
        *to = row[*first..].iter().zip(weights).map(|(&v, &weight)| v.into() * weight).sum();
    }
}

fn copy_row<T: Sample>(from: Samples, from_depth: u8, to_depth: u8, out: &mut [T]) {
    let shift = from_depth.saturating_sub(to_depth) as u32;
    let half = if shift > 0 { 1 << (shift - 1) } else { 0 };
    let max = (1u32 << to_depth) - 1;
    match from {
        Samples::Bytes(from) => out.iter_mut().zip(from).for_each(|(to, &v)| *to = T::from_bits(v as u32)),
        Samples::Words(from) if shift == 0 => {
            out.iter_mut().zip(from).for_each(|(to, &v)| *to = T::from_bits(v as u32))
        }
        Samples::Words(from) => {
            out.iter_mut().zip(from).for_each(|(to, &v)| *to = T::from_bits(((v as u32 + half) >> shift).min(max)))
        }
    }
}

/// Where the pixels of an upright picture are in the coded one: the place of the
/// first, and the steps to the next across and down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Place {
    origin: [isize; 2],
    across: [isize; 2],
    down: [isize; 2],
    size: [usize; 2],
}

impl Place {
    fn whole(width: usize, height: usize) -> Place {
        Place { origin: [0, 0], across: [1, 0], down: [0, 1], size: [width, height] }
    }

    fn at(&self, x: isize, y: isize) -> [isize; 2] {
        [0, 1].map(|i| self.origin[i] + x * self.across[i] + y * self.down[i])
    }

    /// Clockwise by quarter turns.
    fn turned(self, turns: u16) -> Place {
        (0..turns % 4).fold(self, |place, _| {
            let [w, h] = place.size;
            Place {
                origin: place.at(0, h as isize - 1),
                across: place.down.map(|v| -v),
                down: place.across,
                size: [h, w],
            }
        })
    }

    fn flipped(self) -> Place {
        Place { origin: self.at(self.size[0] as isize - 1, 0), across: self.across.map(|v| -v), ..self }
    }

    fn cropped(self, x: usize, y: usize, width: usize, height: usize) -> Place {
        Place { origin: self.at(x as isize, y as isize), size: [width, height], ..self }
    }
}

/// Copies the pixels of a plane to where they belong.
fn arrange<T: Sample>(from: &[T], stride: usize, place: Place, out: &mut [T]) {
    let [width, height] = place.size;
    let step = |v: [isize; 2]| v[1] * stride as isize + v[0];
    let (origin, across, down) = (step(place.origin), step(place.across), step(place.down));
    let rows = height.div_ceil(threads()).max(1);
    std::thread::scope(|scope| {
        for (i, out) in out[..width * height].chunks_mut(rows * width).enumerate() {
            scope.spawn(move || {
                let start = origin + (i * rows) as isize * down;
                if across.abs() == 1 {
                    for (y, out) in out.chunks_exact_mut(width).enumerate() {
                        let at = start + y as isize * down;
                        if across == 1 {
                            out.copy_from_slice(&from[at as usize..][..width]);
                        } else {
                            let from = &from[at as usize + 1 - width..][..width];
                            out.iter_mut().zip(from.iter().rev()).for_each(|(to, &v)| *to = v);
                        }
                    }
                    return;
                }
                // In squares, as the rows of one side are the columns of the other.
                const SIDE: usize = 32;
                for (block, out) in out.chunks_mut(SIDE * width).enumerate() {
                    for x in (0..width).step_by(SIDE) {
                        for (y, out) in out.chunks_exact_mut(width).enumerate() {
                            let mut at = start + (block * SIDE + y) as isize * down + x as isize * across;
                            for to in &mut out[x..(x + SIDE).min(width)] {
                                *to = from[at as usize];
                                at += across;
                            }
                        }
                    }
                }
            });
        }
    });
}

/// How the pictures of a video become those of an export.
#[derive(Clone, Debug)]
pub struct Shape {
    /// Of the coded picture, after making it smaller.
    scaled: [usize; 2],
    /// Of the new video.
    pub width: usize,
    pub height: usize,
    place: Place,
    depth: u8,
    color: Color,
    look: bool,
    /// The brightest value of HDR, when that is known.
    peak: Option<f32>,
}

impl Shape {
    /// For pictures like `frame`, that are shown turned clockwise by `rotation`
    /// degrees.
    pub fn new(frame: &Frame, rotation: u16, cfg: &RenderConfig) -> Shape {
        let info = &frame.info;
        let whole = Place::whole(info.width, info.height).turned(rotation / 90);
        let turned = |place: Place| {
            let place = if cfg.flip_h { place.flipped() } else { place };
            place.turned(cfg.quarter_turns as u16)
        };
        let shown = turned(whole).size;
        let (w, h) = crate::video_edit::crop_dims(shown[0], shown[1], if cfg.aspect_active() { cfg.aspect_num } else { 0 }, cfg.aspect_den);
        let (width, height) = crate::export::export_size(w, h, cfg.export_edge);
        // One column or row less is not worth scaling.
        let near = |new: usize, old: usize| new <= old && old - new < 2;
        let scaled = if near(width, w) && near(height, h) {
            [info.width & !1, info.height & !1]
        } else {
            let by = (width as f64 / w as f64).max(height as f64 / h as f64);
            [info.width, info.height].map(|v| (v as f64 * by).ceil() as usize)
        };
        // All samples of chroma belong to four pixels.
        let scaled = scaled.map(|v| v.next_multiple_of(2));
        let turned = turned(Place::whole(scaled[0], scaled[1]).turned(rotation / 90));
        let [w, h] = turned.size;
        let middle = |large: usize, small: usize| large.saturating_sub(small) / 4 * 2;
        // The size of the encoder is at least 16.
        let (width, height) = (width.min(w), height.min(h));
        // Red, green and blue themselves cannot have less chroma.
        let look = cfg.look_active() || matrix_of(info) == 0;
        Shape {
            scaled,
            width,
            height,
            place: turned.cropped(middle(w, width), middle(h, height), width, height),
            depth: if info.bit_depth > 8 { 10 } else { 8 },
            color: coded_color(frame, look),
            look,
            peak: None,
        }
    }

    /// Adjustments of HDR make nothing brighter than this light in cd/m2.
    pub fn no_brighter_than(self, light: Option<f64>) -> Shape {
        Shape { peak: light.map(value_of), ..self }
    }

    /// 8 or 10.
    pub fn depth(&self) -> u8 {
        self.depth
    }

    pub fn color(&self) -> Color {
        self.color
    }

    /// Whether `frame` can be a part of the same video.
    pub fn fits(&self, frame: &Frame, rotation: u16, cfg: &RenderConfig) -> bool {
        let other = Shape::new(frame, rotation, cfg);
        (other.scaled, other.place, other.depth, other.color) == (self.scaled, self.place, self.depth, self.color)
    }

    /// The new picture, 4:2:0 with luma, Cb and Cr one after the other. `spare`
    /// is memory to use on the way.
    pub fn apply<T: Sample>(&self, frame: &Frame, cfg: &RenderConfig, spare: &mut [Vec<T>; 2], out: &mut Vec<T>) {
        let [w, h] = self.scaled;
        let size = |w: usize, h: usize| w * h * 3 / 2;
        let moved = self.place != Place::whole(w, h);
        let info = &frame.info;
        let direct = [info.width, info.height] == self.scaled;
        out.resize(size(self.width, self.height), T::default());
        let [first, second] = spare;
        if !self.look && moved && direct && info.bit_depth == self.depth && info.chroma == oc_media::Chroma::Yuv420 {
            let planes = [Some(&frame.y), frame.u.as_ref(), frame.v.as_ref()].map(|plane| {
                let (samples, stride) = plane?.samples();
                Some((T::slice(samples)?, stride))
            });
            if let [Some(y), Some(u), Some(v)] = planes {
                self.put([y, u, v], out);
                return;
            }
        }
        if self.look {
            let smaller;
            let frame = if direct {
                frame
            } else {
                // Edits are the same for any size, and fewer pixels take less time.
                let mut planes = std::mem::take(first);
                self.load(frame, info.bit_depth.min(10), &mut planes);
                smaller = wrap(planes, frame, self.scaled, info.bit_depth.min(10));
                &smaller
            };
            if !moved {
                write_planes(frame, cfg, self.depth, self.peak, out);
                return;
            }
            second.resize(size(w, h), T::default());
            write_planes(frame, cfg, self.depth, self.peak, second);
        } else if !moved {
            self.load(frame, self.depth, out);
            return;
        } else {
            self.load(frame, self.depth, second);
        }
        let (luma, chroma) = second.split_at(w * h);
        let (cb, cr) = chroma.split_at(w * h / 4);
        self.put([(luma, w), (cb, w / 2), (cr, w / 2)], out);
    }

    /// Copies planes, each with its distance from row to row, to where they belong.
    fn put<T: Sample>(&self, [luma, cb, cr]: [(&[T], usize); 3], out: &mut [T]) {
        let (new_luma, new_chroma) = out.split_at_mut(self.width * self.height);
        let (new_cb, new_cr) = new_chroma.split_at_mut(self.width * self.height / 4);
        arrange(luma.0, luma.1, self.place, new_luma);
        // The place of the first of four pixels, in the order of the coded picture.
        let half = Place {
            origin: self.place.origin.map(|v| v / 2),
            size: self.place.size.map(|v| v / 2),
            ..self.place
        };
        arrange(cb.0, cb.1, half, new_cb);
        arrange(cr.0, cr.1, half, new_cr);
    }

    /// The planes in the size to work with, with 4:2:0 chroma.
    fn load<T: Sample>(&self, frame: &Frame, depth: u8, out: &mut Vec<T>) {
        let [w, h] = self.scaled;
        out.resize(w * h * 3 / 2, T::default());
        let from = frame.info.bit_depth;
        let (luma, chroma) = out.split_at_mut(w * h);
        resize(&frame.y, from, depth.min(from), w, h, luma);
        let (cb, cr) = chroma.split_at_mut(w * h / 4);
        for (plane, out) in [(&frame.u, cb), (&frame.v, cr)] {
            match plane {
                Some(plane) if plane.width() > 0 && plane.height() > 0 => {
                    resize(plane, from, depth.min(from), w / 2, h / 2, out)
                }
                _ => out.fill(T::from_bits(1 << (depth - 1))),
            }
        }
    }
}

/// Planes of this module as a frame.
fn wrap<T: Sample>(planes: Vec<T>, like: &Frame, [w, h]: [usize; 2], depth: u8) -> Frame {
    use oc_media::{Buffer, Chroma, FrameInfo};
    use std::sync::Arc;
    // The type of a frame knows only these two.
    let words: Vec<u16> = planes.iter().map(|v| v.bits() as u16).collect();
    let buffer: Arc<dyn Buffer> = Arc::new(words);
    let all = w * h * 3 / 2;
    let plane = |start: usize, w: usize, h: usize| {
        debug_assert!(start % w == 0 && start + w * h <= all);
        Plane::of(buffer.clone(), 0, w, [0, start / w, w, h])
    };
    Frame {
        info: FrameInfo {
            width: w,
            height: h,
            bit_depth: depth,
            chroma: Chroma::Yuv420,
            color: Color { matrix: matrix_of(&like.info), ..like.info.color },
        },
        y: plane(0, w, h),
        u: Some(plane(w * h, w / 2, h / 2)),
        v: Some(plane(w * h * 5 / 4, w / 2, h / 2)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oc_media::{Chroma as Kind, FrameInfo};

    fn noise(n: usize, max: u16) -> Vec<u16> {
        let mut state = 7u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 12) as u16 % (max + 1)
        };
        (0..n).map(|_| next()).collect()
    }

    fn frame(w: usize, h: usize, depth: u8, color: Color, samples: impl Fn(usize) -> Vec<u16>) -> Frame {
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        Frame {
            info: FrameInfo { width: w, height: h, bit_depth: depth, chroma: Kind::Yuv420, color },
            y: Plane::new(samples(w * h), w, h),
            u: Some(Plane::new(samples(cw * ch), cw, ch)),
            v: Some(Plane::new(samples(cw * ch), cw, ch)),
        }
    }

    const HLG: Color = Color { primaries: 9, transfer: 18, matrix: 9, full_range: false };
    const PQ: Color = Color { transfer: 16, ..HLG };
    const BT709: Color = Color { primaries: 1, transfer: 1, matrix: 1, full_range: false };

    fn edited<T: Sample>(frame: &Frame, rotation: u16, cfg: &RenderConfig) -> (Shape, Vec<T>) {
        let shape = Shape::new(frame, rotation, cfg);
        let mut out = Vec::new();
        shape.apply(frame, cfg, &mut Default::default(), &mut out);
        assert_eq!(out.len(), shape.width * shape.height * 3 / 2);
        (shape, out)
    }

    #[test]
    fn curves_lead_back() {
        for color in [PQ, HLG] {
            let curve = Curve::of(color).unwrap();
            for v in 0..=1023 {
                let sample = v as f32 / 1023.0;
                let back = curve.sample(curve.value(sample));
                assert!((back - sample).abs() * 1023.0 < 0.3, "{v}: {}", back * 1023.0);
            }
        }
        // White of SDR.
        assert!((Curve::of(HLG).unwrap().value(0.75) - 1.0).abs() < 0.01);
        assert!((Curve::of(PQ).unwrap().value(0.5807) - 1.0).abs() < 0.01);
        assert!(Curve::of(BT709).is_none());
    }

    #[test]
    fn without_a_look_samples_stay() {
        let hdr = frame(64, 48, 10, HLG, |n| noise(n, 1023));
        let (shape, out) = edited::<u16>(&hdr, 0, &RenderConfig::default());
        assert_eq!((shape.depth(), shape.color()), (10, HLG));
        assert_eq!(out, [noise(64 * 48, 1023), noise(32 * 24, 1023), noise(32 * 24, 1023)].concat());
    }

    #[test]
    fn every_turn_puts_pixels_where_the_preview_has_them() {
        let (w, h) = (78, 46);
        let source = frame(w, h, 10, HLG, |n| (0..n as u16).collect());
        // The numbers of the pixels, as pictures for the preview.
        let numbers = |n: usize| (0..n).flat_map(|i| [i as u8, (i >> 8) as u8, 0, 255]).collect::<Vec<u8>>();
        for rotation in [0, 90, 180, 270] {
            for quarter_turns in 0..4 {
                for flip_h in [false, true] {
                    for (aspect_num, aspect_den) in [(0, 0), (1, 1), (16, 9)] {
                        let cfg = RenderConfig { quarter_turns, flip_h, aspect_num, aspect_den, ..Default::default() };
                        let (shape, out) = edited::<u16>(&source, rotation, &cfg);
                        let [cw, ch] = [shape.width / 2, shape.height / 2];
                        // Chroma shows whether both agree, as its middle is that of luma.
                        let whole = RenderConfig { aspect_num: 0, ..cfg.clone() };
                        let (pw, ph, all) =
                            crate::video_edit::apply_geometry_upright(numbers(w / 2 * h / 2), w / 2, h / 2, rotation, &whole);
                        let (x0, y0) = ((pw - cw) / 2, (ph - ch) / 2);
                        for y in 0..ch {
                            for x in 0..cw {
                                let at = ((y0 + y) * pw + x0 + x) * 4;
                                let expected = u16::from_le_bytes([all[at], all[at + 1]]);
                                assert_eq!(out[shape.width * shape.height + y * cw + x], expected);
                            }
                        }
                        let (_, _, all) =
                            crate::video_edit::apply_geometry_upright(numbers(w * h), w, h, rotation, &whole);
                        let at = (y0 * 2 * pw * 2 + x0 * 2) * 4;
                        assert_eq!(out[0], u16::from_le_bytes([all[at], all[at + 1]]));
                    }
                }
            }
        }
    }

    #[test]
    fn a_look_that_changes_nothing_keeps_hdr() {
        // Grey of every brightness, as strong colours at the edges of what
        // samples can be are cut off.
        let ramp = |n: usize| match n {
            6144 => (0..n).map(|i| 64 + (i % 877) as u16).collect(),
            _ => vec![512; n],
        };
        for color in [HLG, PQ] {
            let source = frame(96, 64, 10, color, ramp);
            let mut cfg = RenderConfig { filter: 1, filter_intensity: 0.0001, ..Default::default() };
            assert!(cfg.look_active());
            let (_, out) = edited::<u16>(&source, 0, &cfg);
            let off = out.iter().zip(ramp(6144)).map(|(a, b)| a.abs_diff(b)).max().unwrap();
            assert!(off <= 1, "{color:?}: {off}");
            // Brighter by a stop, but no more than the display has.
            cfg.adjustments[0] = 1.0;
            let shape = Shape::new(&source, 0, &cfg).no_brighter_than(Some(600.0));
            let mut brighter: Vec<u16> = Vec::new();
            shape.apply(&source, &cfg, &mut Default::default(), &mut brighter);
            let most = (*brighter[..6144].iter().max().unwrap() as f32 - 64.0) / 876.0;
            let light = Curve::of(color).unwrap().value(most);
            assert!((light - value_of(600.0)).abs() < 0.02, "{light}");
            assert!(brighter[..6144].iter().zip(&out).all(|(a, b)| a + 1 >= *b || light < 1.8));
        }
    }

    /// The export has the colours of the preview.
    #[test]
    fn looks_are_those_of_the_preview() {
        // Smooth, as the samples of an export share chroma.
        let smooth = |n: usize| (0..n).map(|i| 60 + (i % 128) as u16 + (i / 1024) as u16 * 5).collect();
        let source = frame(128, 96, 8, BT709, smooth);
        for (filter, adjustment) in (0..10).map(|f| (f, 13)).chain((0..13).map(|a| (0, a))) {
            let mut cfg = RenderConfig { filter, ..Default::default() };
            if adjustment < 13 {
                cfg.adjustments[adjustment] = 0.4;
            }
            let (_, out) = edited::<u8>(&source, 0, &cfg);
            let out: Vec<u16> = out.into_iter().map(u16::from).collect();
            let (luma, chroma) = out.split_at(128 * 96);
            let (cb, cr) = chroma.split_at(64 * 48);
            let made = Frame {
                info: source.info,
                y: Plane::new(luma.to_vec(), 128, 96),
                u: Some(Plane::new(cb.to_vec(), 64, 48)),
                v: Some(Plane::new(cr.to_vec(), 64, 48)),
            };
            let mut shown = oc_player::to_rgba(&source);
            crate::video_edit::color_pass_rgba(&mut shown, 128, 96, &cfg);
            let mut direct = vec![0; 128 * 96 * 4];
            write_pixels(&source, &cfg, Pixels::Rgba8, &mut direct, 128 * 4);
            let off = |a: &[u8], b: &[u8]| a.iter().zip(b).map(|(a, b)| a.abs_diff(*b) as u32).sum::<u32>() as f64 / a.len() as f64;
            assert!(off(&direct, &shown) < 0.7, "{filter} {adjustment}: {}", off(&direct, &shown));
            let export = oc_player::to_rgba(&made);
            assert!(off(&export, &shown) < 2.5, "{filter} {adjustment}: {}", off(&export, &shown));
        }
    }

    #[test]
    fn smaller_pictures_have_the_mean_of_what_they_cover() {
        let source = frame(300, 200, 8, BT709, |n| (0..n).map(|i| if n == 60_000 { 16 + (i % 300 / 2) as u16 } else { 90 }).collect());
        let cfg = RenderConfig { export_edge: 120, ..Default::default() };
        let (shape, out) = edited::<u8>(&source, 0, &cfg);
        assert_eq!((shape.width, shape.height), (180, 120));
        for (x, &v) in out[60 * 180..61 * 180].iter().enumerate() {
            let expected = 16.0 + (x as f64 + 0.5) * 300.0 / 180.0 / 2.0 - 0.5;
            assert!((v as f64 - expected).abs() <= 1.0, "{x}: {v} {expected}");
        }
        assert!(out[180 * 120..].iter().all(|&v| v == 90));
        // With a look the same size comes out.
        let cfg = RenderConfig { filter: 4, quarter_turns: 1, ..cfg };
        assert_eq!(edited::<u8>(&source, 0, &cfg).0.width, 120);
    }

    #[test]
    fn odd_sizes_and_other_chroma() {
        let odd = frame(101, 67, 8, BT709, |n| noise(n, 255));
        let (shape, _) = edited::<u8>(&odd, 90, &RenderConfig::default());
        assert_eq!((shape.width, shape.height), (66, 100));
        let mut full = frame(64, 64, 12, Color { matrix: 0, ..BT709 }, |_| noise(4096, 4095));
        full.info.chroma = Kind::Yuv444;
        full.u = Some(Plane::new(vec![4095u16; 4096], 64, 64));
        full.v = Some(Plane::new(vec![4095u16; 4096], 64, 64));
        full.y = Plane::new(vec![4095u16; 4096], 64, 64);
        let (shape, out) = edited::<u16>(&full, 0, &RenderConfig::default());
        assert_eq!((shape.depth(), shape.color().matrix), (10, 1));
        assert!(out[..4096].iter().all(|&v| v >= 939) && out[4096..].iter().all(|&v| v.abs_diff(512) <= 1));
        let mut grey = frame(64, 64, 8, BT709, |n| noise(n, 255));
        (grey.info.chroma, grey.u, grey.v) = (Kind::Monochrome, None, None);
        for filter in [0, 2] {
            edited::<u8>(&grey, 0, &RenderConfig { filter, ..Default::default() });
        }
    }

    #[test]
    fn data_spaces_are_those_of_android() {
        // ADATASPACE_BT2020_PQ and ADATASPACE_BT2020_HLG.
        assert_eq!(window_space(PQ, SCREEN_PQ), Some(163_971_072));
        assert_eq!(window_space(HLG, SCREEN_PQ | SCREEN_HLG), Some(168_165_376));
        assert_eq!(window_space(HLG, SCREEN_PQ), None);
        assert_eq!(window_space(BT709, SCREEN_PQ | SCREEN_HLG), None);
    }

    #[test]
    fn pixels_for_an_hdr_window() {
        let white = frame(16, 16, 10, HLG, |n| vec![if n == 256 { 940 } else { 512 }; n]);
        let mut out = vec![0; 16 * 16 * 4];
        write_pixels(&white, &RenderConfig::default(), Pixels::Rgb10, &mut out, 64);
        assert!(out.chunks(4).all(|px| px == [255; 4]));
        write_pixels(&white, &RenderConfig::default(), Pixels::Rgba8, &mut out, 64);
        assert_eq!(&out[..4], [255; 4]);
    }
}
