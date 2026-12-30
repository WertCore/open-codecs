//! Film grain synthesis (section 7.18.3), 32 luma rows at a time.

use crate::frame::FilmGrainParams;
use crate::sequence::ColorConfig;
use crate::simd::{with_avx2, I16x8, Pixel};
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

/// The picture that grain is added to and where the result goes, with the same
/// strides.
pub struct Planes<'a, P> {
    pub from: [&'a [P]; 3],
    pub to: [&'a mut [P]; 3],
    pub stride: [usize; 3],
    pub width: usize,
    pub height: usize,
}

/// Auto-regressive filter coefficients for `lag` rows above a sample and as
/// many samples to its left.
#[derive(Clone, Copy)]
struct Filter<'a> {
    coeffs: &'a [i16],
    lag: usize,
    shift: u32,
    low: i32,
    high: i32,
}

impl Filter<'_> {
    /// Filters a grain template. `extra(x, y)` is what else goes into the sum
    /// of a sample.
    fn run(&self, grain: &mut [i16], width: usize, extra: impl Fn(usize, usize) -> i32) {
        let lag = self.lag;
        let (above, left) = self.coeffs[..2 * lag * (lag + 1)].split_at(lag * (2 * lag + 1));
        let columns = 3..width - 3;
        let mut sums = [0i32; LUMA_WIDTH];
        for y in 3..grain.len() / width {
            let (before, row) = grain.split_at_mut(y * width);
            // The rows above are final, so whole rows are added up at once.
            sums.fill(0);
            for (row, coeffs) in before[(y - lag) * width..]
                .chunks_exact(width)
                .zip(above.chunks(2 * lag + 1))
            {
                for (k, &c) in coeffs.iter().enumerate() {
                    for (sum, &g) in sums[columns.clone()].iter_mut().zip(&row[3 + k - lag..]) {
                        *sum += g as i32 * c as i32;
                    }
                }
            }
            for x in columns.clone() {
                let near: i32 = row[x - lag..x]
                    .iter()
                    .zip(left)
                    .map(|(&g, &c)| g as i32 * c as i32)
                    .sum();
                let sum = sums[x] + near + extra(x, y);
                row[x] =
                    (row[x] as i32 + round2(sum, self.shift)).clamp(self.low, self.high) as i16;
            }
        }
    }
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
            let sample = |_| {
                if on {
                    round2(GAUSSIAN_SEQUENCE[random(&mut state, 11)], shift) as i16
                } else {
                    0
                }
            };
            (0..count).map(sample).collect()
        };
        let mut luma = noise(
            params.grain_seed,
            LUMA_WIDTH * LUMA_HEIGHT,
            params.num_y_points > 0,
        );
        let filter = |coeffs| Filter {
            coeffs,
            lag,
            shift: ar_shift,
            low,
            high,
        };
        if params.num_y_points > 0 {
            filter(&params.ar_coeffs_y_plus_128).run(&mut luma, LUMA_WIDTH, |_, _| 0);
        }
        let (width, height) = (
            if subx == 1 { 44 } else { 82 },
            if suby == 1 { 38 } else { 73 },
        );
        let planes = [
            (0xb524, params.num_cb_points, &params.ar_coeffs_cb_plus_128),
            (0x49d8, params.num_cr_points, &params.ar_coeffs_cr_plus_128),
        ];
        let chroma = planes.map(|(seed, points, coeffs)| {
            let on = points > 0 || params.chroma_scaling_from_luma;
            if color.num_planes == 1 || !on {
                return Vec::new();
            }
            let mut grain = noise(params.grain_seed ^ seed, width * height, on);
            // The last coefficient applies to the luma grain.
            let from_luma = coeffs[2 * lag * (lag + 1)] as i32;
            filter(coeffs).run(&mut grain, width, |x, y| {
                if params.num_y_points == 0 {
                    return 0;
                }
                let at = (((y - 3) << suby) + 3) * LUMA_WIDTH + ((x - 3) << subx) + 3;
                let row = |at: usize| luma[at..=at + subx].iter().map(|&g| g as i32).sum::<i32>();
                let total = row(at) + if suby == 1 { row(at + LUMA_WIDTH) } else { 0 };
                round2(total, (subx + suby) as u32) * from_luma
            });
            grain
        });
        Grain {
            params,
            color,
            low,
            high,
            luma,
            chroma,
            chroma_width: width,
        }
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
                if start == 0 || !self.params.overlap_flag {
                    copy(to, from);
                    continue;
                }
                let mut mixed = 0;
                while let Some(weights) = (mixed < count)
                    .then(|| Self::weights(subx, mixed))
                    .flatten()
                {
                    to[mixed] = self.overlap(to[mixed], from[mixed], weights);
                    mixed += 1;
                }
                copy(&mut to[mixed..], &from[mixed..]);
            }
        }
    }

    fn sub(&self, plane: usize) -> (usize, usize) {
        if plane == 0 {
            (0, 0)
        } else {
            (
                self.color.subsampling_x as usize,
                self.color.subsampling_y as usize,
            )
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
pub fn apply<P: Pixel>(planes: Planes<P>, color: &ColorConfig, params: &FilmGrainParams) {
    let grain = Grain::new(params, color);
    let scaling: [Option<Vec<i16>>; 3] = std::array::from_fn(|plane| {
        if plane < color.num_planes {
            grain.scaling(plane)
        } else {
            None
        }
    });
    let depth = color.bit_depth as u32;
    let up = depth - 8;
    let (low, high) = if params.clip_to_restricted_range {
        (
            16 << up,
            [
                235 << up,
                if color.matrix_coefficients == 0 {
                    235
                } else {
                    240
                } << up,
            ],
        )
    } else {
        (0, [(256 << up) - 1; 2])
    };
    let sizes: [(usize, usize); 3] = std::array::from_fn(|plane| {
        let (subx, suby) = grain.sub(plane);
        (
            (planes.width + subx) >> subx,
            (planes.height + suby) >> suby,
        )
    });
    let mut noise: [Vec<i16>; 3] = std::array::from_fn(|plane| {
        if scaling[plane].is_some() {
            vec![0; sizes[plane].0 * ROWS]
        } else {
            Vec::new()
        }
    });
    let mut before = noise.clone();
    let mut average = vec![P::default(); sizes[1].0];
    let shift = params.grain_scaling_minus_8 as u32 + 8;
    for plane in 0..color.num_planes {
        let (width, height) = sizes[plane];
        let stride = planes.stride[plane];
        let (from, to) = (planes.from[plane], &mut *planes.to[plane]);
        let Some(scaling) = &scaling[plane] else {
            for (to, from) in to.chunks_mut(stride).zip(from.chunks(stride)).take(height) {
                to[..width].copy_from_slice(&from[..width]);
            }
            continue;
        };
        let (subx, suby) = grain.sub(plane);
        for number in 0..planes.height.div_ceil(32) {
            std::mem::swap(&mut noise[plane], &mut before[plane]);
            let noise = &mut noise[plane][..];
            grain.stripe(plane, number, width, noise);
            let rows = 32 >> suby;
            if number > 0 && params.overlap_flag {
                for (y, row) in noise.chunks_exact_mut(width).enumerate() {
                    let Some(weights) = Grain::weights(suby, y) else {
                        break;
                    };
                    for (new, &old) in row.iter_mut().zip(&before[plane][(rows + y) * width..]) {
                        *new = grain.overlap(old, *new, weights);
                    }
                }
            }
            let bounds = [low, high[(plane > 0) as usize]];
            for (y, noise) in (number * rows..height)
                .zip(noise.chunks_exact(width))
                .take(rows)
            {
                let (to, from) = (&mut to[y * stride..][..width], &from[y * stride..][..width]);
                if plane == 0 {
                    add_noise(to, from, from, scaling, noise, shift, bounds);
                    continue;
                }
                // Chroma goes by the luma around it.
                let luma = &planes.from[0][(y << suby) * planes.stride[0]..][..planes.width];
                let by = if subx == 1 {
                    for (to, pair) in average.iter_mut().zip(luma.chunks_exact(2)) {
                        *to = P::put((pair[0].get() + pair[1].get() + 1) >> 1);
                    }
                    if let ([.., to], [.., last], 1) = (&mut average[..], luma, planes.width & 1) {
                        *to = *last;
                    }
                    &average[..]
                } else {
                    luma
                };
                if params.chroma_scaling_from_luma {
                    add_noise(to, from, by, scaling, noise, shift, bounds);
                    continue;
                }
                let (luma_mult, mult, offset) = if plane == 1 {
                    (params.cb_luma_mult, params.cb_mult, params.cb_offset)
                } else {
                    (params.cr_luma_mult, params.cr_mult, params.cr_offset)
                };
                let (luma_mult, mult) = (luma_mult as i32 - 128, mult as i32 - 128);
                let offset = (offset as i32 - 256) << up;
                // `to` holds the combination until the noise is added.
                for ((to, by), own) in to.iter_mut().zip(by).zip(from) {
                    let combined = by.get() * luma_mult + own.get() * mult;
                    *to = P::put(((combined >> 6) + offset).max(0).min((1 << depth) - 1));
                }
                let by = &mut average[..];
                by.copy_from_slice(to);
                add_noise(to, from, by, scaling, noise, shift, bounds);
            }
        }
    }
}

/// Copies a short run without calling `memcpy`.
#[inline(always)]
fn copy(to: &mut [i16], from: &[i16]) {
    let (to, to_rest) = to.split_at_mut(to.len() & !7);
    let (from, from_rest) = from.split_at(to.len());
    for (to, from) in to.chunks_exact_mut(8).zip(from.chunks_exact(8)) {
        I16x8::load(from.try_into().expect("eight samples"))
            .store(to.try_into().expect("eight samples"));
    }
    for (to, from) in to_rest.iter_mut().zip(from_rest) {
        *to = *from;
    }
}

with_avx2! {
    /// Adds noise to a row, scaled by the strength for the samples in `by`.
    pub fn add_noise<P: Pixel> / add_noise_body / add_noise_avx2 (
        to: &mut [P],
        from: &[P],
        by: &[P],
        scaling: &[i16],
        noise: &[i16],
        shift: u32,
        bounds: [i32; 2],
    )
}

#[inline(always)]
fn add_noise_body<P: Pixel>(
    to: &mut [P],
    from: &[P],
    by: &[P],
    scaling: &[i16],
    noise: &[i16],
    shift: u32,
    bounds: [i32; 2],
) {
    let bytes: Option<&[i16; 256]> = scaling.try_into().ok();
    let half = 1 << (shift - 1);
    let (low, high) = (
        I16x8::splat(bounds[0] as i16),
        I16x8::splat(bounds[1] as i16),
    );
    let rows = to
        .chunks_mut(8)
        .zip(from.chunks(8))
        .zip(by.chunks(8))
        .zip(noise.chunks(8));
    for (((to, from), by), noise) in rows {
        if let (Some(scaling), Ok(to), Ok(from), Ok(by), Ok(noise)) = (
            bytes,
            <&mut [P; 8]>::try_from(&mut *to),
            <&[P; 8]>::try_from(from),
            <&[P; 8]>::try_from(by),
            noise.try_into(),
        ) {
            // Noise of 8-bit video is within a signed byte, and strengths fit
            // an unsigned one, so that products fit 16 bits.
            let strength: [i16; 8] = by.map(|v| scaling[v.get() as usize & 255]);
            let noise = I16x8::splat(0)
                .mul_lanes(I16x8::load(&strength), I16x8::load(noise))
                .round_shr(shift);
            P::store(P::load(from).add(noise).max(low).min(high), to);
            continue;
        }
        for (((d, x), v), &n) in to.iter_mut().zip(from).zip(by).zip(noise) {
            let noise = (scaling[v.get() as usize] as i32 * n as i32 + half) >> shift;
            *d = P::put((x.get() + noise).max(bounds[0]).min(bounds[1]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The noise blending of section 7.18.3.5, for bytes and for words, with
    /// the largest strengths and noise, and ends that are not whole vectors.
    #[test]
    fn noise_matches_the_definition() {
        let mut state = 0x4321;
        for case in 0..2000 {
            let depth = [8, 10, 12][case % 3];
            let width = 1 + random(&mut state, 7);
            let mut sample =
                || (random(&mut state, 11) << 1 | case & 1) as u16 & ((1 << depth) - 1);
            let from: Vec<u16> = (0..width).map(|_| sample()).collect();
            let by: Vec<u16> = (0..width).map(|_| sample()).collect();
            let scaling: Vec<i16> = (0..1usize << depth).map(|i| (i * 7 % 256) as i16).collect();
            let center = 128 << (depth - 8);
            let mut grain = || (random(&mut state, 11) as i32 * 5 % (2 * center) - center) as i16;
            let noise: Vec<i16> = (0..width).map(|_| grain()).collect();
            let shift = 8 + case as u32 / 3 % 4;
            let bounds = [
                [0, (1 << depth) - 1],
                [16 << (depth - 8), 235 << (depth - 8)],
            ][case / 12 % 2];
            let want: Vec<u16> = (0..width)
                .map(|i| {
                    let noise = round2(scaling[by[i] as usize] as i32 * noise[i] as i32, shift);
                    (from[i] as i32 + noise).clamp(bounds[0], bounds[1]) as u16
                })
                .collect();
            let mut got = vec![0u16; width];
            add_noise(&mut got, &from, &by, &scaling, &noise, shift, bounds);
            assert_eq!(got, want, "case {case}");
            if depth == 8 {
                let bytes = |v: &[u16]| -> Vec<u8> { v.iter().map(|&v| v as u8).collect() };
                let mut got = vec![0u8; width];
                add_noise(
                    &mut got,
                    &bytes(&from),
                    &bytes(&by),
                    &scaling,
                    &noise,
                    shift,
                    bounds,
                );
                assert_eq!(got, bytes(&want), "bytes, case {case}");
            }
        }
    }
}
