//! Film grain synthesis (section 7.18.3), 32 luma rows at a time.

use crate::frame::FilmGrainParams;
use crate::sequence::ColorConfig;
use crate::simd::{with_avx2, Pixel};
use crate::tables::GAUSSIAN_SEQUENCE;

const LUMA_WIDTH: usize = 82;
const LUMA_HEIGHT: usize = 73;
/// Rows of noise per stripe: 32 and two that the next one overlaps.
const ROWS: usize = 34;

fn round2(v: i32, n: u32) -> i32 {
    (v + ((1 << n) >> 1)) >> n
}

/// `get_random_number()`.
fn random(state: &mut u32, bits: u32) -> usize {
    let r = *state;
    let bit = (r ^ (r >> 1) ^ (r >> 3) ^ (r >> 12)) & 1;
    *state = (r >> 1) | (bit << 15);
    (*state >> (16 - bits)) as usize & ((1 << bits) - 1)
}

/// The samples of a picture that grain is added to, with their strides.
pub struct Planes<'a, P> {
    pub samples: [&'a mut [P]; 3],
    pub stride: [usize; 3],
    pub width: usize,
    pub height: usize,
}

struct Grain<'a> {
    params: &'a FilmGrainParams,
    color: &'a ColorConfig,
    /// Range of the grain.
    low: i32,
    high: i32,
    luma: Vec<i16>,
    chroma: [Vec<i16>; 2],
    chroma_width: usize,
}

impl<'a> Grain<'a> {
    /// Generate grain process (section 7.18.3.3).
    fn new(params: &'a FilmGrainParams, color: &'a ColorConfig) -> Grain<'a> {
        let depth = color.bit_depth as u32;
        let (subx, suby) = (color.subsampling_x as usize, color.subsampling_y as usize);
        let center = 128 << (depth - 8);
        let (low, high) = (-center, (256 << (depth - 8)) - 1 - center);
        let shift = 12 - depth + params.grain_scale_shift as u32;
        let ar_shift = params.ar_coeff_shift_minus_6 as u32 + 6;
        let lag = params.ar_coeff_lag as usize;
        let noise = |seed: u16, count: usize, on: bool| -> Vec<i16> {
            let mut state = seed as u32;
            let sample = |_| if on { round2(GAUSSIAN_SEQUENCE[random(&mut state, 11)], shift) as i16 } else { 0 };
            (0..count).map(sample).collect()
        };
        let mut luma = noise(params.grain_seed, LUMA_WIDTH * LUMA_HEIGHT, params.num_y_points > 0);
        // The auto-regressive filter: rows above, then samples to the left.
        let before = |grain: &[i16], at: usize, width: usize, coeffs: &[i16]| -> i32 {
            let rows = (0..=lag).flat_map(|r| {
                let start = at - (lag - r) * width - lag;
                grain[start..start + if r < lag { 2 * lag + 1 } else { lag }].iter()
            });
            rows.zip(coeffs).map(|(&g, &c)| g as i32 * c as i32).sum()
        };
        if params.num_y_points > 0 {
            for y in 3..LUMA_HEIGHT {
                for x in 3..LUMA_WIDTH - 3 {
                    let at = y * LUMA_WIDTH + x;
                    let sum = before(&luma, at, LUMA_WIDTH, &params.ar_coeffs_y_plus_128);
                    luma[at] = (luma[at] as i32 + round2(sum, ar_shift)).clamp(low, high) as i16;
                }
            }
        }
        let (width, height) = (if subx == 1 { 44 } else { 82 }, if suby == 1 { 38 } else { 73 });
        let planes = [
            (0xb524, params.num_cb_points, &params.ar_coeffs_cb_plus_128),
            (0x49d8, params.num_cr_points, &params.ar_coeffs_cr_plus_128),
        ];
        let chroma = planes.map(|(seed, points, coeffs)| {
            if color.num_planes == 1 {
                return Vec::new();
            }
            let on = points > 0 || params.chroma_scaling_from_luma;
            let mut grain = noise(params.grain_seed ^ seed, width * height, on);
            // The last coefficient applies to the luma grain.
            let from_luma = coeffs[2 * lag * (lag + 1)] as i32;
            for y in 3..height {
                for x in 3..width - 3 {
                    let at = y * width + x;
                    let mut sum = before(&grain, at, width, &coeffs[..]);
                    if params.num_y_points > 0 {
                        let (lx, ly) = (((x - 3) << subx) + 3, ((y - 3) << suby) + 3);
                        let cells = (ly..=ly + suby).flat_map(|y| (lx..=lx + subx).map(move |x| (x, y)));
                        let total: i32 = cells.map(|(x, y)| luma[y * LUMA_WIDTH + x] as i32).sum();
                        sum += round2(total, (subx + suby) as u32) * from_luma;
                    }
                    grain[at] = (grain[at] as i32 + round2(sum, ar_shift)).clamp(low, high) as i16;
                }
            }
            grain
        });
        Grain { params, color, low, high, luma, chroma, chroma_width: width }
    }

    /// Mixes the grain of two blocks or stripes where they overlap.
    fn overlap(&self, old: i16, new: i16, weights: (i32, i32)) -> i16 {
        round2(old as i32 * weights.0 + new as i32 * weights.1, 5).clamp(self.low, self.high) as i16
    }

    /// Weights of the old and the new grain at distance `i` from the start of
    /// an overlap.
    fn weights(sub: usize, i: usize) -> Option<(i32, i32)> {
        match (sub, i) {
            (0, 0) => Some((27, 17)),
            (0, 1) => Some((17, 27)),
            (1, 0) => Some((23, 22)),
            _ => None,
        }
    }

    /// Add noise synthesis process, the stripe part (section 7.18.3.5): the
    /// noise of one stripe for a plane of `width` samples.
    fn stripe(&self, plane: usize, number: usize, width: usize, out: &mut [i16]) {
        let (subx, suby) = self.sub(plane);
        let (grain, grain_width) = match plane {
            0 => (&self.luma, LUMA_WIDTH),
            _ => (&self.chroma[plane - 1], self.chroma_width),
        };
        let mut state = self.params.grain_seed as u32;
        state ^= (((number * 37 + 178) & 255) << 8) as u32;
        state ^= ((number * 173 + 105) & 255) as u32;
        let offset = |sub: usize, r: usize| if sub == 1 { 6 + r } else { 9 + r * 2 };
        for start in (0..width).step_by(32 >> subx) {
            let r = random(&mut state, 8);
            let (from_x, from_y) = (offset(subx, r >> 4), offset(suby, r & 15));
            let count = (ROWS >> subx).min(width - start);
            for (y, row) in out.chunks_exact_mut(width).take(ROWS >> suby).enumerate() {
                let from = &grain[(from_y + y) * grain_width + from_x..][..count];
                let to = &mut row[start..start + count];
                let mut mixed = 0;
                if start > 0 && self.params.overlap_flag {
                    while let Some(weights) = (mixed < count).then(|| Self::weights(subx, mixed)).flatten() {
                        to[mixed] = self.overlap(to[mixed], from[mixed], weights);
                        mixed += 1;
                    }
                }
                to[mixed..].copy_from_slice(&from[mixed..]);
            }
        }
    }

    fn sub(&self, plane: usize) -> (usize, usize) {
        if plane == 0 {
            (0, 0)
        } else {
            (self.color.subsampling_x as usize, self.color.subsampling_y as usize)
        }
    }

    /// Scaling lookup process (sections 7.18.3.4 and 7.18.3.5) for every
    /// value a sample can have.
    fn scaling(&self, plane: usize) -> Option<Vec<i16>> {
        let p = self.params;
        let (count, values, scalings) = if plane == 0 || p.chroma_scaling_from_luma {
            (p.num_y_points, &p.point_y_value, &p.point_y_scaling)
        } else if plane == 1 {
            (p.num_cb_points, &p.point_cb_value, &p.point_cb_scaling)
        } else {
            (p.num_cr_points, &p.point_cr_value, &p.point_cr_scaling)
        };
        let count = count as usize;
        let depth = self.color.bit_depth as u32;
        if count == 0 {
            // Chroma that follows luma gets noise of strength 0 then.
            return (plane > 0 && p.chroma_scaling_from_luma).then(|| vec![0; 1 << depth]);
        }
        let point = |i: usize| (values[i] as i32, scalings[i] as i32);
        let mut table = [0i32; 257];
        table[..point(0).0 as usize].fill(point(0).1);
        for i in 0..count - 1 {
            let ((x0, y0), (x1, y1)) = (point(i), point(i + 1));
            let (dx, dy) = (x1 - x0, y1 - y0);
            if dx > 0 {
                let delta = dy * ((65536 + (dx >> 1)) / dx);
                for x in 0..dx {
                    table[(x0 + x) as usize] = y0 + ((x * delta + 32768) >> 16);
                }
            }
        }
        table[point(count - 1).0 as usize..].fill(point(count - 1).1);
        let shift = depth - 8;
        let at = |value: i32| {
            let (x, rest) = ((value >> shift) as usize, value & ((1 << shift) - 1));
            if x == 255 {
                return table[255] as i16;
            }
            (table[x] + round2((table[x + 1] - table[x]) * rest, shift)) as i16
        };
        Some((0..1 << depth).map(at).collect())
    }
}

/// Adds the grain that `params` describe.
pub fn apply<P: Pixel>(mut planes: Planes<P>, color: &ColorConfig, params: &FilmGrainParams) {
    let grain = Grain::new(params, color);
    let scaling: [Option<Vec<i16>>; 3] =
        std::array::from_fn(|plane| if plane < color.num_planes { grain.scaling(plane) } else { None });
    let depth = color.bit_depth as u32;
    let up = depth - 8;
    let (low, high) = if params.clip_to_restricted_range {
        (16 << up, [235 << up, if color.matrix_coefficients == 0 { 235 } else { 240 } << up])
    } else {
        (0, [(256 << up) - 1; 2])
    };
    let sizes: [(usize, usize); 3] = std::array::from_fn(|plane| {
        let (subx, suby) = grain.sub(plane);
        ((planes.width + subx) >> subx, (planes.height + suby) >> suby)
    });
    let mut noise: [Vec<i16>; 3] = std::array::from_fn(|plane| {
        if scaling[plane].is_some() { vec![0; sizes[plane].0 * ROWS] } else { Vec::new() }
    });
    let mut before = noise.clone();
    let mut average = vec![P::default(); sizes[1].0];
    let shift = params.grain_scaling_minus_8 as u32 + 8;
    for number in 0..planes.height.div_ceil(32) {
        // Chroma first, which reads luma without noise.
        for plane in [1, 2, 0] {
            let Some(scaling) = &scaling[plane] else { continue };
            let (subx, suby) = grain.sub(plane);
            let (width, height) = sizes[plane];
            std::mem::swap(&mut noise[plane], &mut before[plane]);
            let noise = &mut noise[plane][..];
            grain.stripe(plane, number, width, noise);
            let rows = 32 >> suby;
            if number > 0 && params.overlap_flag {
                for (y, row) in noise.chunks_exact_mut(width).enumerate() {
                    let Some(weights) = Grain::weights(suby, y) else { break };
                    for (new, &old) in row.iter_mut().zip(&before[plane][(rows + y) * width..]) {
                        *new = grain.overlap(old, *new, weights);
                    }
                }
            }
            let bounds = [low, high[(plane > 0) as usize]];
            let stride = planes.stride[plane];
            for (y, noise) in (number * rows..height).zip(noise.chunks_exact(width)).take(rows) {
                if plane == 0 {
                    let row = &mut planes.samples[0][y * stride..][..width];
                    average.resize(width, P::default());
                    average.copy_from_slice(row);
                    add_noise(row, &average, scaling, noise, shift, bounds);
                    continue;
                }
                let [luma, first, second] = &mut planes.samples;
                let row = &mut if plane == 1 { first } else { second }[y * stride..][..width];
                let luma = &luma[(y << suby) * planes.stride[0]..][..planes.width];
                average.resize(width, P::default());
                if subx == 1 {
                    for (to, pair) in average.iter_mut().zip(luma.chunks(2)) {
                        *to = P::put((pair[0].get() + pair[pair.len() - 1].get() + 1) >> 1);
                    }
                } else {
                    average.copy_from_slice(luma);
                }
                if !params.chroma_scaling_from_luma {
                    let (luma_mult, mult, offset) = if plane == 1 {
                        (params.cb_luma_mult, params.cb_mult, params.cb_offset)
                    } else {
                        (params.cr_luma_mult, params.cr_mult, params.cr_offset)
                    };
                    let (luma_mult, mult) = (luma_mult as i32 - 128, mult as i32 - 128);
                    let offset = (offset as i32 - 256) << up;
                    for (to, &own) in average.iter_mut().zip(&*row) {
                        let combined = to.get() * luma_mult + own.get() * mult;
                        *to = P::put(((combined >> 6) + offset).clamp(0, (1 << depth) - 1));
                    }
                }
                add_noise(row, &average, scaling, noise, shift, bounds);
            }
        }
    }
}

with_avx2! {
    /// Adds noise to a row, scaled by the strength for the samples in `by`.
    pub fn add_noise<P: Pixel> / add_noise_body / add_noise_avx2 (
        row: &mut [P],
        by: &[P],
        scaling: &[i16],
        noise: &[i16],
        shift: u32,
        bounds: [i32; 2],
    )
}

#[inline(always)]
fn add_noise_body<P: Pixel>(
    row: &mut [P],
    by: &[P],
    scaling: &[i16],
    noise: &[i16],
    shift: u32,
    bounds: [i32; 2],
) {
    let half = 1 << (shift - 1);
    let mut strength = [0i16; 64];
    for ((row, by), noise) in row.chunks_mut(64).zip(by.chunks(64)).zip(noise.chunks(64)) {
        for (s, v) in strength.iter_mut().zip(by) {
            *s = scaling[v.get() as usize];
        }
        for ((d, &s), &n) in row.iter_mut().zip(&strength).zip(noise) {
            let noise = (s as i32 * n as i32 + half) >> shift;
            *d = P::put((d.get() + noise).max(bounds[0]).min(bounds[1]));
        }
    }
}
