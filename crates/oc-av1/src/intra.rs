//! Intra prediction (sections 7.11.2, 7.11.4 and 7.11.5).
//!
//! The caller collects the samples around a block into [`Edges`]; what
//! happens here depends on nothing else. The loops are plain, and arranged so
//! that compilers turn them into vector code.

use crate::constants::*;
use crate::simd::{with_avx2, I16x8, Pixel};
use crate::syntax::{EDGE_DOWN_LEFT, EDGE_LEFT, EDGE_UP, EDGE_UP_RIGHT};
use crate::tables::*;

/// Index of the first sample of a side. The corner is the one before it, and
/// upsampling needs one more.
const START: usize = 16;
/// Two sides of 64 samples, and room to read past them.
const LENGTH: usize = START + 128 + 64 + 16;

pub struct Edges {
    above: [u16; LENGTH],
    left: [u16; LENGTH],
    flags: u8,
}

/// Where a block lies in its plane, in samples.
#[derive(Clone, Copy)]
pub struct Place {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    /// Coded size of the plane.
    pub width: usize,
    pub height: usize,
}

/// What to predict from the edges.
#[derive(Clone, Copy)]
pub struct Mode {
    pub mode: usize,
    /// `pAngle` for the directional modes.
    pub angle: i32,
    /// `filter_intra_mode`, if filter intra is used.
    pub filter: Option<usize>,
    /// `enable_intra_edge_filter`.
    pub edge_filter: bool,
    /// Whether a neighbour is predicted by a smooth mode.
    pub smooth: bool,
    pub bit_depth: u32,
}

impl Edges {
    /// Collects the edges of a block (section 7.11.2). `top` is the row above
    /// it from the start of the plane, and `samples` starts with the first
    /// one of the block's row, `stride` apart from the next.
    pub fn new<P: Pixel>(
        top: &[P],
        samples: &[P],
        stride: usize,
        at: Place,
        flags: u8,
        bit_depth: u32,
    ) -> Edges {
        let Place {
            x,
            y,
            w,
            h,
            width,
            height,
        } = at;
        let (up, side) = (flags & EDGE_UP != 0, flags & EDGE_LEFT != 0);
        let mut edges = Edges {
            above: [0; LENGTH],
            left: [0; LENGTH],
            flags,
        };
        let span = w + h;
        let value = |p: P| p.get() as u16;
        let above = &mut edges.above[START..][..span];
        if up {
            let end = (x + if flags & EDGE_UP_RIGHT != 0 { 2 * w } else { w })
                .min(width)
                .min(x + span);
            for (to, &from) in above.iter_mut().zip(&top[x..end]) {
                *to = value(from);
            }
            above[end - x..].fill(value(top[end - 1]));
        } else if side {
            above.fill(value(samples[x - 1]));
        } else {
            above.fill((1 << (bit_depth - 1)) - 1);
        }
        let left = &mut edges.left[START..][..span];
        if side {
            let rows = (if flags & EDGE_DOWN_LEFT != 0 {
                2 * h
            } else {
                h
            })
            .min(height - y)
            .min(span);
            for (i, to) in left[..rows].iter_mut().enumerate() {
                *to = value(samples[i * stride + x - 1]);
            }
            let last = left[rows - 1];
            left[rows..].fill(last);
        } else if up {
            left.fill(value(top[x]));
        } else {
            left.fill((1 << (bit_depth - 1)) + 1);
        }
        let corner = match (up, side) {
            (true, true) => value(top[x - 1]),
            (true, false) => value(top[x]),
            (false, true) => value(samples[x - 1]),
            (false, false) => 1 << (bit_depth - 1),
        };
        edges.above[START - 1] = corner;
        edges.left[START - 1] = corner;
        edges
    }
}

with_avx2! {
    /// Predicts a block; `dst` starts at its first sample.
    pub fn predict<P: Pixel> / predict_body / predict_avx2 (
        edges: &mut Edges,
        at: Place,
        mode: Mode,
        dst: &mut [P],
        stride: usize,
    )
}

#[inline(always)]
fn predict_body<P: Pixel>(edges: &mut Edges, at: Place, mode: Mode, dst: &mut [P], stride: usize) {
    let Place { w, h, .. } = at;
    if let Some(filter) = mode.filter {
        return recursive(edges, w, h, filter, mode.bit_depth, dst, stride);
    }
    if is_directional_mode(mode.mode) {
        return directional(edges, at, mode, dst, stride);
    }
    let above: &[u16] = &edges.above[START..][..w];
    let left: &[u16] = &edges.left[START..][..h];
    match mode.mode {
        DC_PRED => {
            let sum = |v: &[u16]| v.iter().map(|&v| v as u32).sum::<u32>();
            let (count, sum) = match (edges.flags & EDGE_UP != 0, edges.flags & EDGE_LEFT != 0) {
                (true, true) => (w + h, sum(above) + sum(left)),
                (true, false) => (w, sum(above)),
                (false, true) => (h, sum(left)),
                (false, false) => (1, 1 << (mode.bit_depth - 1)),
            };
            let count = count as u32;
            fill(dst, stride, w, h, (sum + count / 2) / count);
        }
        SMOOTH_PRED => {
            let (across, down) = (weights(w), weights(h));
            let (right, bottom) = (above[w - 1] as u32, left[h - 1] as u32);
            for (y, row) in dst.chunks_mut(stride).take(h).enumerate() {
                let wy = down[y] as u32;
                let first = (256 - wy) * bottom + 256 * right + 256;
                let side = left[y] as u32;
                for ((d, &a), &wx) in row[..w].iter_mut().zip(above).zip(across) {
                    // `wx * side + (256 - wx) * right` with one product, which
                    // wraps and unwraps again.
                    let change = (wx as u32).wrapping_mul(side.wrapping_sub(right));
                    let sum = (wy * a as u32 + first).wrapping_add(change);
                    *d = P::put((sum >> 9) as i32);
                }
            }
        }
        SMOOTH_V_PRED => {
            let bottom = left[h - 1] as u32;
            for (row, &wy) in dst.chunks_mut(stride).zip(weights(h)) {
                let wy = wy as u32;
                for (d, &a) in row[..w].iter_mut().zip(above) {
                    *d = P::put(((wy * a as u32 + (256 - wy) * bottom + 128) >> 8) as i32);
                }
            }
        }
        SMOOTH_H_PRED => {
            let right = above[w - 1] as u32;
            for (row, &l) in dst.chunks_mut(stride).zip(left) {
                for (d, &wx) in row[..w].iter_mut().zip(weights(w)) {
                    let wx = wx as u32;
                    *d = P::put(((wx * l as u32 + (256 - wx) * right + 128) >> 8) as i32);
                }
            }
        }
        _ => {
            // Paeth prediction.
            let corner = edges.above[START - 1] as i16;
            for (row, &l) in dst.chunks_mut(stride).zip(left) {
                let l = l as i16;
                for (d, &a) in row[..w].iter_mut().zip(above) {
                    // Distances from `above + left - corner`.
                    let a = a as i16;
                    let to_left = (a - corner).abs();
                    let to_above = (l - corner).abs();
                    let to_corner = (a + l - 2 * corner).abs();
                    let other = if to_above <= to_corner { a } else { corner };
                    let nearest = if to_left <= to_above && to_left <= to_corner {
                        l
                    } else {
                        other
                    };
                    *d = P::put(nearest as i32);
                }
            }
        }
    }
}

fn weights(size: usize) -> &'static [u16] {
    const fn short<const N: usize>(from: [i32; N]) -> [u16; N] {
        let mut out = [0; N];
        let mut i = 0;
        while i < N {
            out[i] = from[i] as u16;
            i += 1;
        }
        out
    }
    static W4: [u16; 4] = short(SM_WEIGHTS_TX_4X4);
    static W8: [u16; 8] = short(SM_WEIGHTS_TX_8X8);
    static W16: [u16; 16] = short(SM_WEIGHTS_TX_16X16);
    static W32: [u16; 32] = short(SM_WEIGHTS_TX_32X32);
    static W64: [u16; 64] = short(SM_WEIGHTS_TX_64X64);
    match size {
        4 => &W4,
        8 => &W8,
        16 => &W16,
        32 => &W32,
        _ => &W64,
    }
}

#[inline(always)]
fn fill<P: Pixel>(dst: &mut [P], stride: usize, w: usize, h: usize, value: u32) {
    for row in dst.chunks_mut(stride).take(h) {
        row[..w].fill(P::put(value as i32));
    }
}

/// Recursive intra prediction process (section 7.11.2.3).
#[inline(always)]
fn recursive<P: Pixel>(
    edges: &Edges,
    w: usize,
    h: usize,
    filter: usize,
    bit_depth: u32,
    dst: &mut [P],
    stride: usize,
) {
    let max = (1 << bit_depth) - 1;
    // The row above the current one, with the corner first.
    let mut above = [0i32; 33];
    for (to, &from) in above.iter_mut().zip(&edges.above[START - 1..][..w + 1]) {
        *to = from as i32;
    }
    for y in (0..h).step_by(2) {
        let left = [
            edges.left[START + y] as i32,
            edges.left[START + y + 1] as i32,
        ];
        let next_corner = left[1];
        let (mut l0, mut l1) = (left[0], left[1]);
        for x in (0..w).step_by(4) {
            let p = [
                above[x],
                above[x + 1],
                above[x + 2],
                above[x + 3],
                above[x + 4],
                l0,
                l1,
            ];
            let mut out = [0i32; 8];
            for (out, taps) in out.iter_mut().zip(&INTRA_FILTER_TAPS[filter]) {
                let sum: i32 = taps.iter().zip(&p).map(|(t, p)| t * p).sum();
                // Round2Signed: halves away from zero.
                *out = ((sum + 8 - (sum < 0) as i32) >> INTRA_FILTER_SCALE_BITS).clamp(0, max);
            }
            for i in 0..4 {
                dst[y * stride + x + i] = P::put(out[i]);
                dst[(y + 1) * stride + x + i] = P::put(out[4 + i]);
            }
            // The corner of the next block is still that of the row above.
            above[x] = if x == 0 { next_corner } else { l1 };
            (l0, l1) = (out[3], out[7]);
            if x == 0 {
                above[0] = next_corner;
            }
            above[x + 1..x + 4].copy_from_slice(&out[4..7]);
            // `above[x + 4]` is the corner of the next block until it is done.
            if x + 4 == w {
                above[x + 4] = out[7];
            }
        }
    }
}

/// Directional intra prediction process (section 7.11.2.4).
#[inline(always)]
fn directional<P: Pixel>(edges: &mut Edges, at: Place, mode: Mode, dst: &mut [P], stride: usize) {
    let Place {
        x,
        y,
        w,
        h,
        width,
        height,
    } = at;
    let angle = mode.angle;
    let (mut twice_above, mut twice_left) = (false, false);
    if mode.edge_filter && angle != 90 && angle != 180 {
        if angle > 90 && angle < 180 && w + h >= 24 {
            // Filter corner process (section 7.11.2.7).
            let [corner, a, l] = [
                edges.above[START - 1],
                edges.above[START],
                edges.left[START],
            ]
            .map(u32::from);
            let corner = ((l * 5 + corner * 6 + a * 5 + 8) >> 4) as u16;
            edges.above[START - 1] = corner;
            edges.left[START - 1] = corner;
        }
        if edges.flags & EDGE_UP != 0 {
            let strength = filter_strength(w + h, mode.smooth, (angle - 90).abs());
            let count = w.min(width - x) + if angle < 90 { h } else { 0 };
            filter_edge(&mut edges.above, count, strength);
        }
        if edges.flags & EDGE_LEFT != 0 {
            let strength = filter_strength(w + h, mode.smooth, (angle - 180).abs());
            let count = h.min(height - y) + if angle > 180 { w } else { 0 };
            filter_edge(&mut edges.left, count, strength);
        }
        twice_above = use_upsample(w + h, mode.smooth, (angle - 90).abs());
        if twice_above {
            upsample(
                &mut edges.above,
                w + if angle < 90 { h } else { 0 },
                mode.bit_depth,
            );
        }
        twice_left = use_upsample(w + h, mode.smooth, (angle - 180).abs());
        if twice_left {
            upsample(
                &mut edges.left,
                h + if angle > 180 { w } else { 0 },
                mode.bit_depth,
            );
        }
    }
    let step = |angle: i32| DR_INTRA_DERIVATIVE[angle as usize];
    match angle {
        90 => {
            for row in dst.chunks_mut(stride).take(h) {
                for (d, &a) in row[..w].iter_mut().zip(&edges.above[START..]) {
                    *d = P::put(a as i32);
                }
            }
        }
        180 => {
            for (row, &l) in dst.chunks_mut(stride).zip(&edges.left[START..START + h]) {
                row[..w].fill(P::put(l as i32));
            }
        }
        ..=89 => along(
            &mut edges.above,
            w,
            h,
            step(angle),
            twice_above,
            dst,
            stride,
        ),
        181.. => {
            // The same with rows and columns exchanged.
            let mut turned = [P::default(); 64 * 64];
            along(
                &mut edges.left,
                h,
                w,
                step(270 - angle),
                twice_left,
                &mut turned,
                64,
            );
            transpose(&turned, dst, stride, w, h);
        }
        _ => {
            let (dx, dy) = (step(180 - angle), step(angle - 90));
            let (ups_a, ups_l) = (twice_above as i32, twice_left as i32);
            for (i, row) in dst.chunks_mut(stride).take(h).enumerate() {
                let i = i as i32;
                // Columns from `split` on project onto the row above: those
                // with a base of at least -1, or -2 if upsampled.
                let offset = (i + 1) * dx;
                let split = (((offset - 64) + 63) >> 6).clamp(0, w as i32) as usize;
                for (j, d) in row[..split].iter_mut().enumerate() {
                    let position = i * 64 - (j as i32 + 1) * dy;
                    let base = (position >> (6 - ups_l)) + START as i32;
                    let part = ((position << ups_l) >> 1) & 31;
                    let [a, b] =
                        [edges.left[base as usize], edges.left[base as usize + 1]].map(i32::from);
                    *d = P::put((a * (32 - part) + b * part + 16) >> 5);
                }
                if split == w {
                    continue;
                }
                let position = split as i32 * 64 - offset;
                let part = (((position << ups_a) >> 1) & 31) as u32;
                let base = ((position >> (6 - ups_a)) + START as i32) as usize;
                blend(&edges.above[base..], twice_above, part, &mut row[split..w]);
            }
        }
    }
}

/// Interpolates between neighbouring samples of an edge, from its start on;
/// every other pair if it is upsampled.
#[inline(always)]
fn blend<P: Pixel>(edge: &[u16], twice: bool, part: u32, out: &mut [P]) {
    let mix =
        |a: u16, b: u16| P::put(((a as u32 * (32 - part) + b as u32 * part + 16) >> 5) as i32);
    if twice {
        for (d, pair) in out.iter_mut().zip(edge.chunks_exact(2)) {
            *d = mix(pair[0], pair[1]);
        }
    } else {
        for ((d, &a), &b) in out.iter_mut().zip(edge).zip(&edge[1..]) {
            *d = mix(a, b);
        }
    }
}

/// Prediction from the row above only, for angles below 90 degrees.
#[inline(always)]
fn along<P: Pixel>(
    edge: &mut [u16; LENGTH],
    w: usize,
    h: usize,
    step: i32,
    twice: bool,
    dst: &mut [P],
    stride: usize,
) {
    let ups = twice as usize;
    // Positions past the end repeat the last sample.
    let last = START + ((w + h - 1) << ups);
    let value = edge[last];
    edge[last..].fill(value);
    for (i, row) in dst.chunks_mut(stride).take(h).enumerate() {
        let position = (i + 1) * step as usize;
        let base = START + (position >> (6 - ups));
        if base >= last {
            row[..w].fill(P::put(value as i32));
        } else {
            let part = ((position << ups) >> 1) as u32 & 31;
            blend(&edge[base..], twice, part, &mut row[..w]);
        }
    }
}

/// Writes the `h` by `w` block in `from`, 64 samples a row, turned to `dst`.
#[inline(always)]
fn transpose<P: Pixel>(from: &[P; 64 * 64], dst: &mut [P], stride: usize, w: usize, h: usize) {
    if w < 8 || h < 8 {
        for (i, row) in dst.chunks_mut(stride).take(h).enumerate() {
            for (j, d) in row[..w].iter_mut().enumerate() {
                *d = from[j * 64 + i];
            }
        }
        return;
    }
    for (i, j) in (0..h)
        .step_by(8)
        .flat_map(|i| (0..w).step_by(8).map(move |j| (i, j)))
    {
        let mut tile: [I16x8; 8] = std::array::from_fn(|k| {
            let at = (j + k) * 64 + i;
            P::load(from[at..at + 8].try_into().expect("eight samples"))
        });
        I16x8::transpose(&mut tile);
        for (k, v) in tile.into_iter().enumerate() {
            let at = (i + k) * stride + j;
            P::store(v, (&mut dst[at..at + 8]).try_into().expect("eight samples"));
        }
    }
}

/// Intra edge filter strength selection process (section 7.11.2.9), for the
/// sum of width and height and the distance to a right angle.
fn filter_strength(size: usize, smooth: bool, d: i32) -> usize {
    let above = |limits: &[(i32, usize)]| {
        limits
            .iter()
            .rev()
            .find(|(limit, _)| d >= *limit)
            .map_or(0, |&(_, strength)| strength)
    };
    match (smooth, size) {
        (false, ..=8) => above(&[(56, 1)]),
        (false, ..=16) => above(&[(40, 1)]),
        (false, ..=24) => above(&[(8, 1), (16, 2), (32, 3)]),
        (false, ..=32) => above(&[(0, 1), (4, 2), (32, 3)]),
        (false, _) => 3,
        (true, ..=8) => above(&[(40, 1), (64, 2)]),
        (true, ..=16) => above(&[(20, 1), (48, 2)]),
        (true, ..=24) => above(&[(4, 3)]),
        (true, _) => 3,
    }
}

/// Intra edge upsample selection process (section 7.11.2.10).
fn use_upsample(size: usize, smooth: bool, d: i32) -> bool {
    d > 0 && d < 40 && size <= if smooth { 8 } else { 16 }
}

/// Intra edge filter process (section 7.11.2.12) for the corner and `count`
/// samples after it.
fn filter_edge(edge: &mut [u16; LENGTH], count: usize, strength: usize) {
    if strength == 0 {
        return;
    }
    let kernel = INTRA_EDGE_KERNEL[strength - 1].map(|v| v as u32);
    // Two samples more on each side repeat the ends.
    let mut from = [0u16; 128 + 5];
    let size = count + 1;
    from[2..size + 2].copy_from_slice(&edge[START - 1..][..size]);
    (from[0], from[1]) = (from[2], from[2]);
    (from[size + 2], from[size + 3]) = (from[size + 1], from[size + 1]);
    for (to, v) in edge[START..][..count].iter_mut().zip(from[1..].windows(5)) {
        let sum: u32 = kernel.iter().zip(v).map(|(k, &v)| k * v as u32).sum();
        *to = ((sum + 8) >> 4) as u16;
    }
}

/// Intra edge upsample process (section 7.11.2.11).
fn upsample(edge: &mut [u16; LENGTH], count: usize, bit_depth: u32) {
    let mut from = [0i32; 16 + 3];
    for (to, &v) in from[1..].iter_mut().zip(&edge[START - 1..][..count + 1]) {
        *to = v as i32;
    }
    from[0] = from[1];
    from[count + 2] = from[count + 1];
    edge[START - 2] = from[0] as u16;
    for (i, v) in from[..count + 3].windows(4).enumerate() {
        let between = (9 * (v[1] + v[2]) - v[0] - v[3] + 8) >> 4;
        edge[START + 2 * i - 1] = between.clamp(0, (1 << bit_depth) - 1) as u16;
        edge[START + 2 * i] = v[2] as u16;
    }
}

with_avx2! {
    /// Predict chroma from luma process (section 7.11.5), on top of the DC
    /// prediction in `dst`. `luma` starts at the sample that belongs to the
    /// first one of the block, and has `luma_w` by `luma_h` decoded ones.
    pub fn chroma_from_luma<P: Pixel> / cfl_body / cfl_avx2 (
        luma: &[P],
        luma_stride: usize,
        luma_size: [usize; 2],
        sub: [usize; 2],
        size: [usize; 2],
        alpha: i32,
        bit_depth: u32,
        dst: &mut [P],
        stride: usize,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn cfl_body<P: Pixel>(
    luma: &[P],
    luma_stride: usize,
    luma_size: [usize; 2],
    sub: [usize; 2],
    size: [usize; 2],
    alpha: i32,
    bit_depth: u32,
    dst: &mut [P],
    stride: usize,
) {
    let ([w, h], [subx, suby]) = (size, sub);
    // Chroma samples with luma of their own; others repeat the last one.
    let seen_w = (luma_size[0] >> subx).clamp(1, w);
    let seen_h = (luma_size[1] >> suby).clamp(1, h);
    let mut means = [0i16; 32 * 32];
    let mut sum = 0i32;
    let shift = 3 - subx - suby;
    for y in 0..seen_h {
        let row = &luma[(y << suby) * luma_stride..];
        let out = &mut means[y * 32..][..w];
        match (subx, suby) {
            (1, 1) => {
                let next = &luma[(2 * y + 1) * luma_stride..];
                for ((o, a), b) in out[..seen_w]
                    .iter_mut()
                    .zip(row.chunks_exact(2))
                    .zip(next.chunks_exact(2))
                {
                    *o = ((a[0].get() + a[1].get() + b[0].get() + b[1].get()) << shift) as i16;
                }
            }
            (1, _) => {
                for (o, a) in out[..seen_w].iter_mut().zip(row.chunks_exact(2)) {
                    *o = ((a[0].get() + a[1].get()) << shift) as i16;
                }
            }
            _ => {
                for (o, a) in out[..seen_w].iter_mut().zip(row) {
                    *o = (a.get() << shift) as i16;
                }
            }
        }
        let last = out[seen_w - 1];
        out[seen_w..].fill(last);
        sum += out.iter().map(|&v| v as i32).sum::<i32>();
    }
    for y in seen_h..h {
        means.copy_within((seen_h - 1) * 32..(seen_h - 1) * 32 + w, y * 32);
        sum += means[y * 32..][..w].iter().map(|&v| v as i32).sum::<i32>();
    }
    let count = (w * h) as i32;
    let mean = (sum + count / 2) >> count.trailing_zeros();
    let max = (1 << bit_depth) - 1;
    for (row, means) in dst.chunks_mut(stride).zip(means.chunks_exact(32)).take(h) {
        for (d, &v) in row[..w].iter_mut().zip(means) {
            let scaled = alpha * (v as i32 - mean);
            // Round2Signed.
            let scaled = (scaled + 32 - (scaled < 0) as i32) >> 6;
            *d = P::put((d.get() + scaled).max(0).min(max));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predict;

    fn random(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        *seed >> 8
    }

    /// Every mode and angle in every size, against the transcription of the
    /// specification, inside of a plane and at its edges.
    #[test]
    fn predictions_match_the_specification() {
        let mut seed = 17;
        let (width, height) = (160usize, 160usize);
        for case in 0..30_000 {
            let bit_depth = [8, 10, 12][case % 3];
            let (log2_w, log2_h) = (
                2 + random(&mut seed) as usize % 5,
                2 + random(&mut seed) as usize % 5,
            );
            if log2_w.abs_diff(log2_h) > 2 {
                continue;
            }
            let (w, h) = (1usize << log2_w, 1usize << log2_h);
            let (x, y) = (
                random(&mut seed) as usize % (160 / w) * w,
                random(&mut seed) as usize % (160 / h) * h,
            );
            let base = random(&mut seed) as i32 % (1 << bit_depth);
            let noise = [2, 30, 2 << bit_depth][case / 3 % 3];
            let max = (1 << bit_depth) - 1;
            let plane: Vec<u16> = (0..width * height)
                .map(|_| {
                    (base + random(&mut seed) as i32 % (2 * noise) - noise).clamp(0, max) as u16
                })
                .collect();
            let bit = |seed: &mut u32| random(seed) & 1 != 0;
            let flags = [
                (y > 0) as u8 * EDGE_UP,
                (x > 0) as u8 * EDGE_LEFT,
                bit(&mut seed) as u8 * EDGE_UP_RIGHT,
                (y + h < height && bit(&mut seed)) as u8 * EDGE_DOWN_LEFT,
            ]
            .iter()
            .sum::<u8>();
            let mode = random(&mut seed) as usize % INTRA_MODES;
            let delta = random(&mut seed) as i32 % 7 - 3;
            let filter = (w.max(h) <= 32 && random(&mut seed) % 8 == 0)
                .then(|| random(&mut seed) as usize % 5);
            let (edge_filter, smooth) = (random(&mut seed) % 4 != 0, bit(&mut seed));
            let mut want = [plane.clone(), vec![], vec![]];
            predict::predict_intra(
                &mut want,
                0,
                x,
                y,
                flags & EDGE_LEFT != 0,
                flags & EDGE_UP != 0,
                flags & EDGE_UP_RIGHT != 0,
                flags & EDGE_DOWN_LEFT != 0,
                mode,
                log2_w,
                log2_h,
                bit_depth as u8,
                false,
                false,
                width / 4,
                height / 4,
                width,
                delta,
                0,
                filter.is_some(),
                filter.unwrap_or(0),
                edge_filter,
                smooth as u8,
            )
            .unwrap();
            let at = Place {
                x,
                y,
                w,
                h,
                width,
                height,
            };
            let top = if y > 0 {
                &plane[(y - 1) * width..][..width]
            } else {
                &[]
            };
            let mut edges = Edges::new(top, &plane[y * width..], width, at, flags, bit_depth);
            let mut got = plane.clone();
            let mode = Mode {
                mode,
                angle: MODE_TO_ANGLE[mode] + delta * ANGLE_STEP,
                filter,
                edge_filter,
                smooth,
                bit_depth,
            };
            predict(&mut edges, at, mode, &mut got[y * width + x..], width);
            assert!(
                got == want[0],
                "case {case}: {w}x{h} mode {} angle {} filter {filter:?}",
                mode.mode,
                mode.angle
            );
        }
    }

    #[test]
    fn chroma_from_luma_matches_the_specification() {
        let mut seed = 23;
        for case in 0..3000 {
            let bit_depth = [8, 10, 12][case % 3];
            let [subx, suby] = [[1, 1], [1, 0], [0, 0]][case / 3 % 3];
            let size = random(&mut seed) as usize % TX_SIZES_ALL;
            let (w, h) = (crate::geom::tx_w(size), crate::geom::tx_h(size));
            if w.max(h) > 32 {
                continue;
            }
            let samples = |seed: &mut u32| -> Vec<u16> {
                (0..64 * 64)
                    .map(|_| (random(seed) & ((1 << bit_depth) - 1)) as u16)
                    .collect()
            };
            let mut want = [samples(&mut seed), samples(&mut seed), vec![]];
            let mut got = want[1].clone();
            let seen = |sub: usize, size: usize, seed: &mut u32| {
                ((1 + random(seed) as usize % (size / 4)) * 4) << sub
            };
            let luma_size = [seen(subx, w, &mut seed), seen(suby, h, &mut seed)];
            let alpha = random(&mut seed) as i32 % 33 - 16;
            predict::predict_chroma_from_luma(
                &mut want,
                1,
                0,
                0,
                size,
                alpha,
                0,
                luma_size[0],
                luma_size[1],
                bit_depth as u8,
                subx == 1,
                suby == 1,
                64,
                64,
            )
            .unwrap();
            chroma_from_luma(
                &want[0],
                64,
                luma_size,
                [subx, suby],
                [w, h],
                alpha,
                bit_depth,
                &mut got,
                64,
            );
            assert!(got == want[1], "case {case}: {w}x{h}");
        }
    }
}
