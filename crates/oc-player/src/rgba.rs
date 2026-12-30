//! Decoded frames as RGBA for a screen, which takes sRGB.
//!
//! Which red, green and blue a sample stands for depends on the matrix and the
//! range of the video. HDR video (ITU-R BT.2100, with the PQ or the HLG curve)
//! is brighter and has more colours than an SDR screen can show, so it is
//! mapped to one: highlights are compressed as in BT.2390, and what is outside
//! of the colours of BT.709 is cut off.

use std::sync::OnceLock;

use oc_media::{default_threads, Chroma, Color, Frame, FrameInfo, Plane, Samples};

#[path = "rgba_simd.rs"]
mod rgba_simd;

/// Convert one decoded frame to packed 8-bit RGBA.
///
/// Columns and rows that share a sample of chroma get the same one.
pub fn to_rgba(frame: &Frame) -> Vec<u8> {
    let info = &frame.info;
    let (width, height) = (info.width, info.height);
    let mut out = vec![0u8; width * height * 4];
    if width == 0 || height == 0 {
        return out;
    }
    write_rgba(frame, &mut out, width * 4);
    out
}

/// Convert one decoded frame into `out` with `stride` bytes between rows
/// (at least `width * 4`, and `out` at least `stride * height` long).
/// Lets a renderer write straight into a locked window buffer.
pub(crate) fn write_rgba(frame: &Frame, out: &mut [u8], stride: usize) {
    let info = &frame.info;
    let (width, height) = (info.width, info.height);
    if width == 0 || height == 0 || stride < width * 4 || out.len() < stride * height {
        return;
    }
    let out = &mut out[..stride * height];
    // HDR takes several times as long, which is worth a few threads for more
    // than a thumbnail. SDR at full size is worth them too: a phone screen
    // fills a frame faster than one core turns it into RGBA.
    let bands = match width * height {
        n if n >= 1 << 18 => default_threads().min(4),
        _ => 1,
    };
    // Rows that share chroma stay together.
    let rows = height.div_ceil(bands).next_multiple_of(2);
    std::thread::scope(|scope| {
        let mut bands = out.chunks_mut(rows * stride).enumerate();
        let first = bands.next();
        for (i, band) in bands {
            scope.spawn(move || convert(frame, i * rows, band, stride));
        }
        if let Some((_, band)) = first {
            convert(frame, 0, band, stride);
        }
    });
}

/// The rows from `top` on, as many as `out` has room for.
fn convert(frame: &Frame, top: usize, out: &mut [u8], stride: usize) {
    let info = &frame.info;
    let hdr = Hdr::of(info.color);
    let weights = Weights::of(info, if hdr.is_some() { HDR_MAX } else { 255 });
    let (sub_w, sub_h) = info.chroma.subsampling();
    let mut shades = vec![[0i32; 3]; info.width];
    // The SDR path works on separate colour channels so that it can be
    // vectorised without interleaving.
    let planar = hdr.is_none() && weights.max == 255;
    let (mut channel_r, mut channel_g, mut channel_b) = if planar {
        (
            vec![0i32; info.width],
            vec![0i32; info.width],
            vec![0i32; info.width],
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    let mut shaded = None;
    for (y, line) in (top..frame.y.height()).zip(out.chunks_mut(stride)) {
        // Rows with the same chroma follow each other.
        let row = y / sub_h;
        if shaded != Some(row) {
            shaded = Some(row);
            match (chroma_row(&frame.u, row), chroma_row(&frame.v, row)) {
                (Samples::Bytes(u), Samples::Bytes(v)) if planar => {
                    weights.shade_planar(u, v, sub_w, &mut channel_r, &mut channel_g, &mut channel_b)
                }
                (Samples::Words(u), Samples::Words(v)) if planar => {
                    weights.shade_planar(u, v, sub_w, &mut channel_r, &mut channel_g, &mut channel_b)
                }
                (Samples::Bytes(u), Samples::Bytes(v)) => weights.shade(u, v, sub_w, &mut shades),
                (Samples::Words(u), Samples::Words(v)) => weights.shade(u, v, sub_w, &mut shades),
                // Both planes are of one kind.
                _ => {}
            }
        }
        let line = &mut line[..info.width * 4];
        match frame.y.row(y) {
            Samples::Bytes(luma) if planar => weights.sdr_u8(
                luma,
                &channel_r,
                &channel_g,
                &channel_b,
                line,
            ),
            Samples::Words(luma) if planar => weights.sdr_u16(
                luma,
                &channel_r,
                &channel_g,
                &channel_b,
                line,
            ),
            Samples::Bytes(luma) => weights.row(luma, &shades, hdr, line),
            Samples::Words(luma) => weights.row(luma, &shades, hdr, line),
        }
    }
}

/// How many samples each side are averaged into one when reducing to fit
/// `max_dim` on the longer side; 0 when the frame is already small enough.
fn reduce_factor(info: &FrameInfo, max_dim: usize) -> usize {
    let by = info.width.max(info.height) / max_dim.max(1) / 2 * 2;
    if by == 0 || info.width / by == 0 || info.height / by == 0 {
        0
    } else {
        by
    }
}

/// Dimensions of the frame [`reduced`] would produce (or the whole frame).
pub(crate) fn reduced_dims(frame: &Frame, max_dim: usize) -> (usize, usize) {
    let info = &frame.info;
    match reduce_factor(info, max_dim) {
        0 => (info.width, info.height),
        by => (info.width / by, info.height / by),
    }
}

/// A frame of half the size, a quarter, a sixth and so on, but still with at
/// least `max_dim` samples along its longer side; `None` if that is not even
/// half. Samples are averages. Converting only what is left takes much less
/// time than making a frame smaller afterwards.
pub(crate) fn reduced(frame: &Frame, max_dim: usize) -> Option<Frame> {
    let info = &frame.info;
    let by = reduce_factor(info, max_dim);
    if by == 0 {
        return None;
    }
    let (width, height) = (info.width / by, info.height / by);
    // All chroma is as large as luma now.
    let (sub_w, sub_h) = info.chroma.subsampling();
    let chroma = |plane: &Option<Plane>| {
        let plane = plane.as_ref()?;
        Some(averages(plane, [by / sub_w, by / sub_h], [width, height]))
    };
    Some(Frame {
        info: FrameInfo {
            width,
            height,
            chroma: match info.chroma {
                Chroma::Monochrome => Chroma::Monochrome,
                _ => Chroma::Yuv444,
            },
            // This depends on the original size.
            color: Color {
                matrix: matrix_of(info),
                ..info.color
            },
            ..*info
        },
        y: averages(&frame.y, [by, by], [width, height]),
        u: chroma(&frame.u),
        v: chroma(&frame.v),
    })
}

/// Averages of `across` by `down` samples.
fn averages(plane: &Plane, [across, down]: [usize; 2], [width, height]: [usize; 2]) -> Plane {
    fn add<T: Copy + Into<u32>>(sums: &mut [u32], row: &[T], across: usize) {
        fn of<T: Copy + Into<u32>, const N: usize>(sums: &mut [u32], row: &[T]) {
            for (sum, samples) in sums.iter_mut().zip(row.chunks_exact(N)) {
                *sum += samples.iter().map(|&v| v.into()).sum::<u32>();
            }
        }
        match across {
            1 => of::<T, 1>(sums, row),
            2 => of::<T, 2>(sums, row),
            4 => of::<T, 4>(sums, row),
            _ => {
                for (sum, samples) in sums.iter_mut().zip(row.chunks_exact(across)) {
                    *sum += samples.iter().map(|&v| v.into()).sum::<u32>();
                }
            }
        }
    }
    let mut out = vec![0u16; width * height];
    let mut sums = vec![0u32; width];
    let count = (across * down) as u32;
    for (y, out) in out.chunks_exact_mut(width).enumerate() {
        sums.fill(0);
        for y in (y * down..(y + 1) * down).take_while(|&y| y < plane.height()) {
            match plane.row(y) {
                Samples::Bytes(row) => add(&mut sums, row, across),
                Samples::Words(row) => add(&mut sums, row, across),
            }
        }
        match count.is_power_of_two() {
            true => {
                let shift = count.trailing_zeros();
                let average = |sum: u32| ((sum + count / 2) >> shift) as u16;
                out.iter_mut().zip(&sums).for_each(|(v, &sum)| *v = average(sum));
            }
            false => {
                let average = |sum: u32| ((sum + count / 2) / count) as u16;
                out.iter_mut().zip(&sums).for_each(|(v, &sum)| *v = average(sum));
            }
        }
    }
    Plane::new(out, width, height)
}

/// A row of chroma, the last one again if there are too few.
fn chroma_row(plane: &Option<Plane>, y: usize) -> Samples<'_> {
    match plane {
        Some(plane) if plane.height() > 0 => plane.row(y.min(plane.height() - 1)),
        _ => Samples::Bytes(&[]),
    }
}

/// The matrix coefficients to use, by their number in ITU-T H.273. Without a
/// usable one it is that of BT.709 for high definition and else of BT.601, as
/// most video that does not say has it.
fn matrix_of(info: &FrameInfo) -> u8 {
    let Color {
        primaries, matrix, ..
    } = info.color;
    let (long, short) = (info.width.max(info.height), info.width.min(info.height));
    match matrix {
        // Red, green and blue as they are cannot be subsampled.
        0 if info.chroma == Chroma::Yuv444 => 0,
        1 | 4..=10 => matrix,
        _ if primaries == 9 => 9,
        _ if long >= 1280 || short > 576 => 1,
        _ => 6,
    }
}

/// Fractional bits of [`Weights`].
const FRACTION: u32 = 16;

/// What samples add to red, green and blue.
struct Weights {
    luma: i32,
    /// Those of Cb and Cr for each colour.
    chroma: [[i32; 2]; 3],
    /// What to add for the offset of luma, and for rounding.
    offset: i32,
    /// The sample of chroma for no colour.
    neutral: i32,
    /// Whether luma is green, and Cb and Cr are blue and red.
    rgb: bool,
    max: i32,
}

impl Weights {
    /// For results from 0 to `max`.
    fn of(info: &FrameInfo, max: i32) -> Weights {
        let steps = (1u32 << (info.bit_depth - 8)) as f64;
        let (black, luma, chroma) = if info.color.full_range {
            let all = 256.0 * steps - 1.0;
            (0.0, all, all)
        } else {
            (16.0 * steps, 219.0 * steps, 224.0 * steps)
        };
        let matrix = matrix_of(info);
        // Weights of red and blue in luma.
        let (red, blue) = match matrix {
            1 => (0.2126, 0.0722),
            4 => (0.30, 0.11),
            7 => (0.212, 0.087),
            9 | 10 => (0.2627, 0.0593),
            _ => (0.299, 0.114),
        };
        let green = 1.0 - red - blue;
        let parts = match matrix {
            0 => [[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]],
            // YCgCo.
            8 => [[-1.0, 1.0], [1.0, 0.0], [-1.0, -1.0]],
            _ => [
                [0.0, 2.0 - 2.0 * red],
                [
                    -blue * (2.0 - 2.0 * blue) / green,
                    -red * (2.0 - 2.0 * red) / green,
                ],
                [2.0 - 2.0 * blue, 0.0],
            ],
        };
        let one = max as f64 * (1u32 << FRACTION) as f64;
        let rgb = matrix == 0;
        let luma_weight = one / luma;
        Weights {
            luma: luma_weight.round() as i32,
            chroma: parts.map(|part| {
                part.map(|part| (part * one / if rgb { luma } else { chroma }).round() as i32)
            }),
            offset: (1 << (FRACTION - 1)) - (black * luma_weight).round() as i32,
            neutral: if rgb { 0 } else { 128 * steps as i32 },
            rgb,
            max,
        }
    }

    /// What chroma adds in each column, of which `sub_w` share a sample.
    /// Without any samples there is no colour.
    fn shade<T: Copy + Into<i32>>(
        &self,
        cb: &[T],
        cr: &[T],
        sub_w: usize,
        shades: &mut [[i32; 3]],
    ) {
        let sample = |row: &[T], x: usize| match row.get(x).or(row.last()) {
            Some(&v) => v.into() - self.neutral,
            None => 0,
        };
        for (x, columns) in shades.chunks_mut(sub_w).enumerate() {
            let (cb, cr) = (sample(cb, x), sample(cr, x));
            columns.fill(self.chroma.map(|[u, v]| u * cb + v * cr + self.offset));
        }
    }

    /// The same, into one array per colour channel for the vector
    /// pixel loop.  The result is bit-identical to [`Weights::shade`].
    fn shade_planar<T: Copy + Into<i32>>(
        &self,
        cb: &[T],
        cr: &[T],
        sub_w: usize,
        r: &mut [i32],
        g: &mut [i32],
        b: &mut [i32],
    ) {
        let sample = |row: &[T], x: usize| match row.get(x).or(row.last()) {
            Some(&v) => v.into() - self.neutral,
            None => 0,
        };
        let [wr, wg, wb] = self.chroma;
        let offset = self.offset;
        let sub_w = sub_w.max(1);
        for (x, trio) in r
            .chunks_mut(sub_w)
            .zip(g.chunks_mut(sub_w))
            .zip(b.chunks_mut(sub_w))
            .enumerate()
            .map(|(x, ((r, g), b))| (x, (r, g, b)))
        {
            let (cb, cr) = (sample(cb, x), sample(cr, x));
            trio.0.fill(wr[0] * cb + wr[1] * cr + offset);
            trio.1.fill(wg[0] * cb + wg[1] * cr + offset);
            trio.2.fill(wb[0] * cb + wb[1] * cr + offset);
        }
    }

    fn sdr_u8(&self, luma: &[u8], r: &[i32], g: &[i32], b: &[i32], line: &mut [u8]) {
        let n = luma.len().min(r.len()).min(line.len() / 4);
        let weight = self.luma;
        let others = if self.rgb { 0 } else { weight };
        rgba_simd::pixels_u8(luma, r, g, b, weight, others, line, n);
    }

    fn sdr_u16(&self, luma: &[u16], r: &[i32], g: &[i32], b: &[i32], line: &mut [u8]) {
        let n = luma.len().min(r.len()).min(line.len() / 4);
        let weight = self.luma;
        let others = if self.rgb { 0 } else { weight };
        rgba_simd::pixels_u16(luma, r, g, b, weight, others, line, n);
    }

    fn row<T: Copy + Into<i32>>(
        &self,
        luma: &[T],
        shades: &[[i32; 3]],
        hdr: Option<&Hdr>,
        line: &mut [u8],
    ) {
        match hdr {
            // A simple loop of its own, for vector instructions.
            None => self.pixels(luma, shades, line, |rgb| rgb.map(|v| v as u8)),
            Some(hdr) => self.pixels(luma, shades, line, |rgb| hdr.map(rgb)),
        }
    }

    #[inline(always)]
    fn pixels<T: Copy + Into<i32>>(
        &self,
        luma: &[T],
        shades: &[[i32; 3]],
        line: &mut [u8],
        map: impl Fn([i32; 3]) -> [u8; 3],
    ) {
        let (weight, max) = (self.luma, self.max);
        let others = if self.rgb { 0 } else { weight };
        for ((pixel, &luma), shade) in line.chunks_exact_mut(4).zip(luma).zip(shades) {
            let luma: i32 = luma.into();
            let clip = |v: i32| (v >> FRACTION).clamp(0, max);
            let [r, g, b] = map([
                clip(luma * others + shade[0]),
                clip(luma * weight + shade[1]),
                clip(luma * others + shade[2]),
            ]);
            pixel.copy_from_slice(&[r, g, b, 255]);
        }
    }
}

/// The largest value that [`Hdr`] takes.
const HDR_MAX: i32 = 1023;
/// Steps of linear light in the table for sRGB, enough for the darkest ones.
const LINEAR_MAX: f32 = 16383.0;

/// The way from HDR to sRGB. A pixel is dimmed as a whole, so that its hue
/// stays, by a factor that its brightest colour decides.
struct Hdr {
    /// Linear light by sample.
    linear: Vec<f32>,
    /// The factor, by the largest of the three samples.
    factor: Vec<f32>,
    /// sRGB by linear light, from 0 to [`LINEAR_MAX`].
    srgb: Vec<u8>,
    /// To the primaries of BT.709.
    primaries: [[f32; 3]; 3],
}

/// Light of the white of SDR in HDR video, in cd/mÃ‚Â² (BT.2408).
const SDR_WHITE: f64 = 203.0;
/// The brightest light that HDR video is expected to have. That above is cut.
const PEAK: f64 = 1000.0;

impl Hdr {
    fn of(color: Color) -> Option<&'static Hdr> {
        // By curve, and by whether primaries are those of BT.2020 or P3.
        static TABLES: [[OnceLock<Hdr>; 2]; 2] = [
            [OnceLock::new(), OnceLock::new()],
            [OnceLock::new(), OnceLock::new()],
        ];
        let hlg = match color.transfer {
            16 => false,
            18 => true,
            _ => return None,
        };
        let p3 = matches!(color.primaries, 11 | 12);
        Some(TABLES[hlg as usize][p3 as usize].get_or_init(|| Hdr::new(hlg, p3)))
    }

    fn new(hlg: bool, p3: bool) -> Hdr {
        // Linear light, 1 being the white of SDR for PQ, and the peak for HLG
        // before the gamma of the screen; and light in cd/mÃ‚Â².
        let light = |sample: usize| {
            let v = sample as f64 / HDR_MAX as f64;
            if hlg {
                let scene = hlg_to_linear(v);
                (scene, PEAK * scene.powf(1.2))
            } else {
                let light = pq_to_light(v);
                (light / SDR_WHITE, light)
            }
        };
        let samples = 0..=HDR_MAX as usize;
        Hdr {
            linear: samples.clone().map(|v| light(v).0 as f32).collect(),
            factor: samples
                .map(|v| match light(v) {
                    (0.0, _) => 0.0,
                    (linear, light) => (dimmed(light) / SDR_WHITE / linear) as f32,
                })
                .collect(),
            srgb: (0..=LINEAR_MAX as usize)
                .map(|v| {
                    let v = v as f64 / LINEAR_MAX as f64;
                    let v = match v <= 0.003_130_8 {
                        true => 12.92 * v,
                        false => 1.055 * v.powf(1.0 / 2.4) - 0.055,
                    };
                    (v * 255.0).round() as u8
                })
                .collect(),
            // From the chromaticities in H.273, all with the white D65.
            primaries: if p3 {
                [
                    [1.224_94, -0.224_94, 0.0],
                    [-0.042_057, 1.042_057, 0.0],
                    [-0.019_638, -0.078_636, 1.098_274],
                ]
            } else {
                [
                    [1.660_491, -0.587_641, -0.072_85],
                    [-0.124_55, 1.132_9, -0.008_349],
                    [-0.018_151, -0.100_579, 1.118_73],
                ]
            },
        }
    }

    #[inline(always)]
    fn map(&self, rgb: [i32; 3]) -> [u8; 3] {
        let brightest = rgb[0].max(rgb[1]).max(rgb[2]) as usize;
        let factor = self.factor[brightest] * LINEAR_MAX;
        let [r, g, b] = rgb.map(|v| self.linear[v as usize] * factor);
        self.primaries.map(|[x, y, z]| {
            // The conversion to an integer cuts off what is below zero.
            let v = (x * r + y * g + z * b + 0.5) as usize;
            self.srgb[v.min(LINEAR_MAX as usize)]
        })
    }
}

/// The inverse of the HLG curve (BT.2100, table 5), from 0 to 1.
fn hlg_to_linear(v: f64) -> f64 {
    const A: f64 = 0.178_832_77;
    let b = 1.0 - 4.0 * A;
    let c = 0.5 - A * (4.0 * A).ln();
    if v <= 0.5 {
        v * v / 3.0
    } else {
        (((v - c) / A).exp() + b) / 12.0
    }
}

const PQ: [f64; 5] = [
    2610.0 / 16384.0,
    2523.0 / 32.0,
    3424.0 / 4096.0,
    2413.0 / 128.0,
    2392.0 / 128.0,
];

/// The PQ curve (BT.2100, table 4): light in cd/mÃ‚Â² of a value from 0 to 1.
fn pq_to_light(v: f64) -> f64 {
    let [m1, m2, c1, c2, c3] = PQ;
    let v = v.powf(1.0 / m2);
    10_000.0 * ((v - c1).max(0.0) / (c2 - c3 * v)).powf(1.0 / m1)
}

fn light_to_pq(light: f64) -> f64 {
    let [m1, m2, c1, c2, c3] = PQ;
    let v = (light / 10_000.0).powf(m1);
    ((c1 + c2 * v) / (1.0 + c3 * v)).powf(m2)
}

/// The light on a screen that is only as bright as [`SDR_WHITE`], for light up
/// to [`PEAK`]: the same up to a knee, and less and less above it (BT.2390,
/// section 5.4.1).
fn dimmed(light: f64) -> f64 {
    let peak = light_to_pq(PEAK);
    let max = light_to_pq(SDR_WHITE) / peak;
    let knee = 1.5 * max - 0.5;
    let v = (light_to_pq(light) / peak).min(1.0);
    if v <= knee {
        return light;
    }
    let t = (v - knee) / (1.0 - knee);
    let (t2, t3) = (t * t, t * t * t);
    let v = (2.0 * t3 - 3.0 * t2 + 1.0) * knee
        + (t3 - 2.0 * t2 + t) * (1.0 - knee)
        + (3.0 * t2 - 2.0 * t3) * max;
    pq_to_light(v * peak)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(size: (usize, usize), bit_depth: u8, chroma: Chroma, color: Color, yuv: [u16; 3]) -> Frame {
        let (width, height) = size;
        let (sub_w, sub_h) = chroma.subsampling();
        let plane = |c: usize, width: usize, height: usize| match bit_depth {
            8 => Plane::new(vec![yuv[c] as u8; width * height], width, height),
            _ => Plane::new(vec![yuv[c]; width * height], width, height),
        };
        let other = |c| {
            let (width, height) = (width.div_ceil(sub_w), height.div_ceil(sub_h));
            (chroma != Chroma::Monochrome).then(|| plane(c, width, height))
        };
        Frame {
            info: FrameInfo {
                width,
                height,
                bit_depth,
                chroma,
                color,
            },
            y: plane(0, width, height),
            u: other(1),
            v: other(2),
        }
    }

    /// The only colour of a frame.
    fn pixel(frame: &Frame) -> [u8; 3] {
        let rgba = to_rgba(frame);
        assert_eq!(rgba.len(), frame.info.width * frame.info.height * 4);
        assert!(rgba.chunks(4).all(|pixel| pixel == &rgba[..4]) && rgba[3] == 255);
        rgba[..3].try_into().unwrap()
    }

    fn color(primaries: u8, transfer: u8, matrix: u8, full_range: bool) -> Color {
        Color {
            primaries,
            transfer,
            matrix,
            full_range,
        }
    }

    /// Colours to samples by the definition (H.273, 8.3), and back.
    #[test]
    fn colours_survive_the_way_through_every_matrix() {
        let weights = [
            (1, 0.2126, 0.0722),
            (4, 0.30, 0.11),
            (5, 0.299, 0.114),
            (6, 0.299, 0.114),
            (7, 0.212, 0.087),
            (9, 0.2627, 0.0593),
        ];
        for (matrix, red, blue) in weights {
            for full_range in [false, true] {
                for depth in [8, 10, 12] {
                    for rgb in [[255, 255, 255], [0, 0, 0], [200, 30, 90], [20, 220, 60], [9, 99, 199]] {
                        let [r, g, b] = rgb.map(|v| v as f64 / 255.0);
                        let luma = red * r + (1.0 - red - blue) * g + blue * b;
                        let yuv = [
                            luma,
                            (b - luma) / (2.0 - 2.0 * blue),
                            (r - luma) / (2.0 - 2.0 * red),
                        ];
                        let steps = (1 << (depth - 8)) as f64;
                        let (black, luma, chroma) = match full_range {
                            true => (0.0, 256.0 * steps - 1.0, 256.0 * steps - 1.0),
                            false => (16.0 * steps, 219.0 * steps, 224.0 * steps),
                        };
                        let yuv = [
                            black + yuv[0] * luma,
                            128.0 * steps + yuv[1] * chroma,
                            128.0 * steps + yuv[2] * chroma,
                        ];
                        let yuv = yuv.map(|v| v.round() as u16);
                        let color = color(2, 2, matrix, full_range);
                        let found = pixel(&frame((4, 2), depth, Chroma::Yuv420, color, yuv));
                        // Samples of eight bits are rounded more.
                        let off = if depth == 8 { 2 } else { 1 };
                        let close = found.iter().zip(rgb).all(|(&v, rgb)| (v as i32 - rgb).abs() <= off);
                        assert!(close, "{matrix} {full_range} {depth}: {found:?} for {rgb:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn high_definition_is_bt709_unless_it_says_otherwise() {
        let green = [173, 42, 26];
        let at = |size, color| pixel(&frame(size, 8, Chroma::Yuv420, color, green));
        let of = |matrix| at((16, 16), color(2, 2, matrix, false));
        assert_ne!(of(1), of(6));
        let unspecified = Color::default();
        assert_eq!(at((1280, 720), unspecified), of(1));
        assert_eq!(at((720, 1280), unspecified), of(1));
        assert_eq!(at((720, 576), unspecified), of(6));
        assert_eq!(at((576, 720), unspecified), of(6));
        assert_eq!(at((1280, 720), color(6, 6, 6, false)), of(6));
        assert_eq!(at((64, 64), color(9, 14, 2, false)), of(9));
    }

    #[test]
    fn a_smaller_frame_has_the_same_colours() {
        let depths = [(8, [173, 42, 26]), (10, [690, 170, 105])];
        for chroma in [Chroma::Yuv420, Chroma::Yuv422, Chroma::Yuv440, Chroma::Yuv444, Chroma::Monochrome] {
            for (depth, yuv) in depths {
                // Its size alone would mean the other matrix.
                let whole = frame((1280, 722), depth, chroma, Color::default(), yuv);
                let colour = pixel(&whole);
                for (max_dim, size) in [(640, (640, 361)), (300, (320, 180)), (200, (213, 120)), (64, (64, 36))] {
                    let small = reduced(&whole, max_dim).unwrap();
                    assert_eq!((small.info.width, small.info.height), size);
                    assert_eq!(pixel(&small), colour, "{chroma:?}");
                }
                assert!(reduced(&whole, 641).is_none());
            }
        }
    }

    #[test]
    fn a_smaller_frame_has_averages() {
        let mut whole = frame((4, 4), 8, Chroma::Yuv420, Color::default(), [0; 3]);
        whole.y = Plane::new((0..16u8).collect::<Vec<_>>(), 4, 4);
        whole.u = Some(Plane::new(vec![1u8, 2, 3, 4], 2, 2));
        let small = reduced(&whole, 2).unwrap();
        let row = |plane: &Plane, y| match plane.row(y) {
            Samples::Words(row) => row.to_vec(),
            Samples::Bytes(_) => unreachable!(),
        };
        // 0, 1, 4 and 5 make 2.5.
        assert_eq!([row(&small.y, 0), row(&small.y, 1)], [[3, 5], [11, 13]]);
        let u = small.u.unwrap();
        assert_eq!([row(&u, 0), row(&u, 1)], [[1, 2], [3, 4]]);
    }

    #[test]
    fn threads_do_not_change_hdr() {
        let color = color(9, 18, 9, false);
        let mut large = frame((1024, 1023), 10, Chroma::Yuv420, color, [500, 480, 530]);
        let samples = |w: usize, h: usize| (0..w * h).map(|i| (i * 7 % 877 + 64) as u16).collect::<Vec<_>>();
        large.y = Plane::new(samples(1024, 1023), 1024, 1023);
        large.u = Some(Plane::new(samples(512, 512), 512, 512));
        let mut alone = vec![0; 1024 * 1023 * 4];
        convert(&large, 0, &mut alone, 1024 * 4);
        assert!(to_rgba(&large) == alone);
    }

    #[test]
    fn writing_with_a_stride_keeps_rows_and_padding_apart() {
        let f = frame((33, 17), 8, Chroma::Yuv420, Color::default(), [0; 3]);
        let flat = to_rgba(&f);
        let stride = 33 * 4 + 64;
        let mut out = vec![0xAAu8; stride * 17];
        write_rgba(&f, &mut out, stride);
        for y in 0..17 {
            assert_eq!(&out[y * stride..y * stride + 33 * 4], &flat[y * 33 * 4..(y + 1) * 33 * 4]);
            assert!(out[y * stride + 33 * 4..(y + 1) * stride].iter().all(|&b| b == 0xAA));
        }
    }

    #[test]
    fn planes_of_red_green_and_blue_stay_as_they_are() {
        let color = color(1, 13, 0, true);
        let of = |chroma| pixel(&frame((4, 4), 8, chroma, color, [20, 30, 40]));
        assert_eq!(of(Chroma::Yuv444), [40, 20, 30]);
        // This cannot be, and is taken for a matrix that is not specified.
        assert_ne!(of(Chroma::Yuv420), [40, 20, 30]);
    }

    #[test]
    fn monochrome_is_grey() {
        for depth in [8, 10] {
            let luma = 126 << (depth - 8);
            let grey = frame((3, 3), depth, Chroma::Monochrome, Color::default(), [luma; 3]);
            assert_eq!(pixel(&grey), [128; 3]);
        }
    }

    #[test]
    fn the_curves_have_the_values_of_bt2100() {
        assert!((pq_to_light(1.0) - 10_000.0).abs() < 1e-6);
        assert!((light_to_pq(100.0) - 0.508).abs() < 1e-3);
        assert!((light_to_pq(1000.0) - 0.752).abs() < 1e-3);
        assert!((pq_to_light(light_to_pq(203.0)) - 203.0).abs() < 1e-6);
        assert!((hlg_to_linear(0.5) - 1.0 / 12.0).abs() < 1e-9);
        assert!((hlg_to_linear(1.0) - 1.0).abs() < 1e-6);
        // White of SDR is at 75 % of HLG on a screen of 1000 cd/mÃ‚Â² (BT.2408).
        assert!((PEAK * hlg_to_linear(0.75).powf(1.2) - 203.0).abs() < 1.0);
    }

    #[test]
    fn hdr_is_mapped_to_what_a_screen_can_show() {
        for (transfer, sdr_white, peak) in [(16, 0.581, 0.752), (18, 0.75, 1.0)] {
            let of = |v: f64, [cb, cr]: [u16; 2]| {
                let luma = (64.0 + v * 876.0).round() as u16;
                let color = color(9, transfer, 9, false);
                pixel(&frame((4, 2), 10, Chroma::Yuv420, color, [luma, cb, cr]))
            };
            let grey = |v| {
                let [r, g, b] = of(v, [512, 512]);
                assert!(r.abs_diff(g) <= 1 && b.abs_diff(g) <= 1, "{:?}", [r, g, b]);
                g
            };
            assert_eq!((grey(0.0), grey(peak), grey(1.0)), (0, 255, 255));
            // Room for highlights above white, which is not much darker.
            assert!((220..240).contains(&grey(sdr_white)), "{}", grey(sdr_white));
            let steps: Vec<u8> = (0..=100).map(|v| grey(v as f64 * peak / 100.0)).collect();
            assert!(steps.windows(2).all(|pair| pair[0] <= pair[1]));
            // Red stays red, in the narrower primaries too.
            let [r, g, b] = of(0.4, [450, 700]);
            assert!(r > 150 && g < r / 2 && b < r / 2, "{:?}", [r, g, b]);
        }
    }

    #[test]
    fn the_vector_loop_matches_the_scalar_one_pixel_for_pixel() {
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as i32
        };
        for (depth, max) in [(8u8, 255i32), (10, 1023), (12, 1023)] {
            let high = if depth == 8 { 255 } else { 1023 };
            for &full_range in &[false, true] {
                for matrix in [0, 1, 4, 5, 6, 7, 8, 9, 10] {
                    let chroma = if matrix == 0 { Chroma::Yuv444 } else { Chroma::Yuv420 };
                    let info = FrameInfo {
                        width: 64,
                        height: 2,
                        bit_depth: depth,
                        chroma,
                        color: color(1, 1, matrix, full_range),
                    };
                    let weights = Weights::of(&info, max);
                    let cb: Vec<i32> = (0..32).map(|_| next() % (high + 1)).collect();
                    let cr: Vec<i32> = (0..32).map(|_| next() % (high + 1)).collect();
                    let luma: Vec<i32> = (0..64).map(|_| next() % (high + 1)).collect();
                    let mut shades = vec![[0i32; 3]; 64];
                    weights.shade(&cb, &cr, 2, &mut shades);
                    let (mut r, mut g, mut b) = (vec![0; 64], vec![0; 64], vec![0; 64]);
                    weights.shade_planar(&cb, &cr, 2, &mut r, &mut g, &mut b);
                    for i in 0..64 {
                        assert_eq!([r[i], g[i], b[i]], shades[i], "{depth} {full_range} {matrix}");
                    }
                    let w = weights.luma;
                    let o = if weights.rgb { 0 } else { w };
                    let mut scalar = vec![0u8; 64 * 4];
                    let mut vector = vec![0u8; 64 * 4];
                    if depth == 8 {
                        let luma8: Vec<u8> = luma.iter().map(|&v| v as u8).collect();
                        rgba_simd::scalar_u8(&luma8, &r, &g, &b, w, o, &mut scalar, 64);
                        rgba_simd::pixels_u8(&luma8, &r, &g, &b, w, o, &mut vector, 64);
                    } else {
                        let luma16: Vec<u16> = luma.iter().map(|&v| v as u16).collect();
                        rgba_simd::scalar_u16(&luma16, &r, &g, &b, w, o, &mut scalar, 64);
                        rgba_simd::pixels_u16(&luma16, &r, &g, &b, w, o, &mut vector, 64);
                    }
                    assert_eq!(vector, scalar, "{depth} {full_range} {matrix}");
                }
            }
        }
    }

    #[test]
    fn dark_hdr_keeps_its_light() {
        for light in [0.0, 1.0, 20.0, 80.0] {
            assert_eq!(dimmed(light), light);
        }
        assert!((dimmed(PEAK) - SDR_WHITE).abs() < 0.1);
        assert!(dimmed(4000.0) <= SDR_WHITE + 0.1);
    }
}
