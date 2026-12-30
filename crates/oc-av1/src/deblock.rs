//! Deblocking filter (section 7.14), eight samples along an edge at a time.
//!
//! The two cells of four samples that make up eight can differ in filter size
//! and level. Limits are lanes for that reason, and the longer filters are
//! computed if one of the cells has them and masked for the other.

use crate::simd::{with_avx2, I16x8, Pixel, U8x16};
use crate::view::ViewMut;

/// The size of a filter: 0 for none, else 1 plus the binary logarithm of the
/// smaller of the two transforms, in units of four samples, and at most 3. It
/// is in the low two bits of an [`edge`](crate::side::edge), below the level.
type Class = u8;

/// The limits of section 7.14.6.2 by filter level.
pub struct Limits {
    /// `blimit`, `limit` and `thresh`.
    by_level: [[i16; 3]; 64],
    depth_shift: u32,
    /// How far `limit` is below the level, and the most it can be.
    limit_shift: u32,
    most: u8,
}

impl Limits {
    pub fn new(sharpness: u8, bit_depth: u32) -> Limits {
        let sharpness = sharpness as i16;
        let shift = (sharpness > 0) as u32 + (sharpness > 4) as u32;
        let most = if sharpness > 0 { 9 - sharpness } else { 63 };
        let by_level = std::array::from_fn(|level| {
            let level = level as i16;
            let limit = (level >> shift).min(most).max(1);
            [2 * (level + 2) + limit, limit, level >> 4].map(|v| v << (bit_depth - 8))
        });
        Limits {
            by_level,
            depth_shift: bit_depth - 8,
            limit_shift: shift,
            most: most as u8,
        }
    }
}

/// Limits and sizes of two cells as lanes.
#[derive(Clone, Copy)]
struct Edge {
    blimit: I16x8,
    limit: I16x8,
    thresh: I16x8,
    /// Lanes that are filtered at all, with the 6 or 8 sample filter, and
    /// with that of 14 samples.
    any: I16x8,
    long: I16x8,
    longest: I16x8,
    /// The larger class.
    class: Class,
}

impl Edge {
    #[inline(always)]
    fn new(edges: [u8; 2], limits: &Limits) -> Edge {
        let classes = edges.map(|edge| edge & 3);
        let of = edges.map(|edge| limits.by_level[edge as usize >> 2]);
        let lanes = |k: usize| I16x8::halves(of[0][k], of[1][k]);
        let from = |least: Class| {
            I16x8::halves(
                -((classes[0] >= least) as i16),
                -((classes[1] >= least) as i16),
            )
        };
        Edge {
            blimit: lanes(0),
            limit: lanes(1),
            thresh: lanes(2),
            any: from(1),
            long: from(2),
            longest: from(3),
            class: classes[0].max(classes[1]),
        }
    }
}

/// Edge loop filter process for eight lines across an edge. `s[7]` and `s[8]`
/// are the samples next to it. Returns how many samples on each side may have
/// changed.
#[inline(always)]
fn filter(s: &mut [I16x8; 16], edge: Edge, luma: bool, depth_shift: u32) -> usize {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = [s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11]];
    let difference = |a: I16x8, b: I16x8| a.sub(b).abs();
    // Filter mask process (section 7.14.6.2).
    let inner = difference(p1, p0).max(difference(q1, q0));
    let mut within = inner;
    if edge.class >= 2 {
        let mut outer = difference(p2, p1).max(difference(q2, q1));
        if luma {
            outer = outer.max(difference(p3, p2)).max(difference(q3, q2));
        }
        within = within.max(outer.and(edge.long));
    }
    let across = difference(p0, q0)
        .add(difference(p0, q0))
        .add(difference(p1, q1).shr(1));
    let mask = edge
        .any
        .and_not(within.greater(edge.limit))
        .and_not(across.greater(edge.blimit));
    if !mask.any() {
        return 0;
    }
    let one = I16x8::splat(1 << depth_shift);
    let mut flat = I16x8::splat(0);
    if edge.class >= 2 {
        let mut far = inner.max(difference(p2, p0)).max(difference(q2, q0));
        if luma {
            far = far.max(difference(p3, p0)).max(difference(q3, q0));
        }
        flat = mask.and(edge.long).and_not(far.greater(one));
    }
    let mut changed = 2;
    let narrow = mask.and_not(flat);
    if narrow.any() {
        // Narrow filter process (section 7.14.6.3).
        let half = 128i16 << depth_shift;
        let clamp = |v: I16x8| v.clamp(-half, half - 1);
        let sharp = inner.greater(edge.thresh);
        let base = clamp(p1.sub(q1)).and(sharp);
        let base = clamp(base.add(q0.sub(p0).times3()));
        let down = clamp(base.add(I16x8::splat(4))).shr(3);
        let up = clamp(base.add(I16x8::splat(3))).shr(3);
        let outer = down.round_shr(1).and_not(sharp);
        let top = (256i16 << depth_shift) - 1;
        let sample = |v: I16x8| v.clamp(0, top);
        s[6] = sample(p1.add(outer)).select(p1, narrow);
        s[7] = sample(p0.add(up)).select(p0, narrow);
        s[8] = sample(q0.sub(down)).select(q0, narrow);
        s[9] = sample(q1.sub(outer)).select(q1, narrow);
    }
    if !flat.any() {
        return changed;
    }
    // Wide filter process (section 7.14.6.4): sums, each from the one before
    // by adding two samples and taking two away.
    let start = |v: [I16x8; 8]| v.into_iter().fold(I16x8::splat(4), I16x8::add);
    let next = |sum: I16x8, more: [I16x8; 2], less: [I16x8; 2]| {
        sum.add(more[0]).add(more[1]).sub(less[0]).sub(less[1])
    };
    if !luma {
        let mut put = |i: usize, sum: I16x8| s[i] = sum.shr_unsigned::<3>().select(s[i], flat);
        let sum = start([p2, p2, p2, p1, p1, p0, p0, q0]);
        put(6, sum);
        let sum = next(sum, [q0, q1], [p2, p2]);
        put(7, sum);
        let sum = next(sum, [q1, q2], [p2, p1]);
        put(8, sum);
        let sum = next(sum, [q2, q2], [p1, p0]);
        put(9, sum);
        return changed;
    }
    let mut flattest = I16x8::splat(0);
    if edge.class >= 3 {
        let far = [s[1], s[2], s[3]].into_iter().map(|p| difference(p, p0));
        let far = far.chain([s[12], s[13], s[14]].into_iter().map(|q| difference(q, q0)));
        let far = far.reduce(I16x8::max).expect("six differences");
        flattest = flat.and(edge.longest).and_not(far.greater(one));
    }
    let original = *s;
    let shorter = flat.and_not(flattest);
    if shorter.any() {
        changed = 3;
        let mut put = |i: usize, sum: I16x8| {
            s[i] = sum.shr_unsigned::<3>().select(s[i], shorter);
        };
        let sum = start([p3, p3, p3, p2, p2, p1, p0, q0]);
        put(5, sum);
        let sum = next(sum, [p1, q1], [p3, p2]);
        put(6, sum);
        let sum = next(sum, [p0, q2], [p3, p1]);
        put(7, sum);
        let sum = next(sum, [q0, q3], [p3, p0]);
        put(8, sum);
        let sum = next(sum, [q1, q3], [p2, q0]);
        put(9, sum);
        let sum = next(sum, [q2, q3], [p1, q1]);
        put(10, sum);
    }
    if flattest.any() {
        changed = 6;
        // Thirteen taps of 1 with 2 for the middle three. Where narrower filters apply as well, `s`
        // holds their output, so the input is what it was before.
        let v = |i: usize| {
            let i = i.clamp(1, 14);
            match i {
                6 => p1,
                7 => p0,
                8 => q0,
                9 => q1,
                _ => original[i],
            }
        };
        let mut sum = I16x8::splat(8).mul_add(v(1), 7);
        for i in [2, 2, 3, 3, 4, 5, 6, 7, 8] {
            sum = sum.add(v(i));
        }
        for i in 2..=13 {
            s[i] = sum.shr_unsigned::<4>().select(s[i], flattest);
            sum = next(
                sum,
                [v(i + 7), v(i + 2)],
                [v(i.saturating_sub(6)), v(i - 1)],
            );
        }
    }
    changed
}

/// Limits and sizes of four cells of bytes.
struct EdgeBytes {
    blimit: U8x16,
    limit: U8x16,
    thresh: U8x16,
    any: U8x16,
    long: U8x16,
    longest: U8x16,
    class: Class,
}

impl EdgeBytes {
    #[inline(always)]
    fn new(edges: [u8; 4], limits: &Limits) -> EdgeBytes {
        let [a, b, c, d] = edges;
        let edges = U8x16::spread(edges);
        let class = edges.and(U8x16::splat(3));
        let level = edges.shr::<2>();
        let limit = match limits.limit_shift {
            0 => level,
            1 => level.shr::<1>(),
            _ => level.shr::<2>(),
        };
        let limit = limit.min(U8x16::splat(limits.most)).max(U8x16::splat(1));
        let two = level.add(U8x16::splat(2));
        let from = |least: Class| U8x16::splat(least).at_most(class);
        EdgeBytes {
            blimit: two.add(two).add(limit),
            limit,
            thresh: level.shr::<4>(),
            any: from(1),
            long: from(2),
            longest: from(3),
            class: (a & 3).max(b & 3).max(c & 3).max(d & 3),
        }
    }
}

/// [`filter`] for sixteen lines of bytes, with the same results.
#[inline(always)]
fn filter_bytes(s: &mut [U8x16; 16], edge: &EdgeBytes, luma: bool) -> usize {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = [s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11]];
    let inner = p1.distance(p0).max(q1.distance(q0));
    let mut within = inner;
    if edge.class >= 2 {
        let mut outer = p2.distance(p1).max(q2.distance(q1));
        if luma {
            outer = outer.max(p3.distance(p2)).max(q3.distance(q2));
        }
        within = within.max(outer.and(edge.long));
    }
    // Limits are at most 193, so saturation makes no difference.
    let step = p0.distance(q0);
    let across = step
        .saturating_add(step)
        .saturating_add(p1.distance(q1).shr::<1>());
    let mask = edge
        .any
        .and(within.at_most(edge.limit))
        .and(across.at_most(edge.blimit));
    if !mask.any() {
        return 0;
    }
    let one = U8x16::splat(1);
    let mut flat = U8x16::splat(0);
    if edge.class >= 2 {
        let mut far = inner.max(p2.distance(p0)).max(q2.distance(q0));
        if luma {
            far = far.max(p3.distance(p0)).max(q3.distance(q0));
        }
        flat = mask.and(edge.long).and(far.at_most(one));
    }
    let mut changed = 2;
    let narrow = mask.and_not(flat);
    if narrow.any() {
        // Samples less 128 are signed bytes, and the clamps of the narrow
        // filter are where those saturate.
        let sign = U8x16::splat(0x80);
        let (a1, a0) = (p1.xor(sign), p0.xor(sign));
        let (b0, b1) = (q0.xor(sign), q1.xor(sign));
        let smooth = inner.at_most(edge.thresh);
        let step = b0.sub_signed(a0);
        // Once a sum saturates it stays there, as the steps have one sign.
        let base = a1.sub_signed(b1).and_not(smooth);
        let base = base.add_signed(step).add_signed(step).add_signed(step);
        let base = base.and(narrow);
        let down = base.add_signed(U8x16::splat(4)).shr_signed::<3>();
        let up = base.add_signed(U8x16::splat(3)).shr_signed::<3>();
        let outer = down.add(one).shr_signed::<1>().and(smooth);
        // Without a base, all of these are 0.
        s[6] = a1.add_signed(outer).xor(sign);
        s[7] = a0.add_signed(up).xor(sign);
        s[8] = b0.sub_signed(down).xor(sign);
        s[9] = b1.sub_signed(outer).xor(sign);
    }
    if !flat.any() {
        return changed;
    }
    // Sums of the wide filters, each from the one before by adding two
    // samples and taking two away.
    let next = |sum: [I16x8; 2], more: [U8x16; 2], less: [U8x16; 2]| {
        let sum = more[1].add_bytes_to(more[0].add_bytes_to(sum));
        less[1].sub_bytes_from(less[0].sub_bytes_from(sum))
    };
    let start = |v: [U8x16; 8]| {
        let mut sum = [I16x8::splat(0); 2];
        for v in v {
            sum = v.add_bytes_to(sum);
        }
        sum
    };
    if !luma {
        let mut sum = start([p2, p2, p2, p1, p1, p0, p0, q0]);
        let mut put =
            |i: usize, sum: [I16x8; 2]| s[i] = U8x16::narrow_round(sum, 3).select(s[i], flat);
        put(6, sum);
        sum = next(sum, [q0, q1], [p2, p2]);
        put(7, sum);
        sum = next(sum, [q1, q2], [p2, p1]);
        put(8, sum);
        sum = next(sum, [q2, q2], [p1, p0]);
        put(9, sum);
        return changed;
    }
    let original = *s;
    let mut flattest = U8x16::splat(0);
    if edge.class >= 3 {
        let far = s[1]
            .distance(p0)
            .max(s[2].distance(p0))
            .max(s[3].distance(p0));
        let far = far.max(s[12].distance(q0)).max(s[13].distance(q0));
        let far = far.max(s[14].distance(q0));
        flattest = flat.and(edge.longest).and(far.at_most(one));
    }
    let shorter = flat.and_not(flattest);
    if shorter.any() {
        changed = 3;
        let mut sum = start([p3, p3, p3, p2, p2, p1, p0, q0]);
        let mut put =
            |i: usize, sum: [I16x8; 2]| s[i] = U8x16::narrow_round(sum, 3).select(s[i], shorter);
        put(5, sum);
        sum = next(sum, [p1, q1], [p3, p2]);
        put(6, sum);
        sum = next(sum, [p0, q2], [p3, p1]);
        put(7, sum);
        sum = next(sum, [q0, q3], [p3, p0]);
        put(8, sum);
        sum = next(sum, [q1, q3], [p2, q0]);
        put(9, sum);
        sum = next(sum, [q2, q3], [p1, q1]);
        put(10, sum);
    }
    if flattest.any() {
        changed = 6;
        // Where other filters apply as well, `s` holds their output, so the
        // input is what it was before.
        let v = |i: usize| match i.clamp(1, 14) {
            6 => p1,
            7 => p0,
            8 => q0,
            9 => q1,
            i => original[i],
        };
        // Thirteen taps of 1, and one more for each of the middle three.
        let mut sum = v(1).products(U8x16::splat(7));
        for i in [2, 2, 3, 3, 4, 5, 6, 7, 8] {
            sum = v(i).add_bytes_to(sum);
        }
        for i in 2..=13 {
            s[i] = U8x16::narrow_round(sum, 4).select(s[i], flattest);
            sum = next(
                sum,
                [v(i + 7), v(i + 2)],
                [v(i.saturating_sub(6)), v(i - 1)],
            );
        }
    }
    changed
}

with_avx2! {
    /// Filters the vertical edges of four rows of cells, whose first sample is
    /// `samples[0]`.
    pub fn columns<P: Pixel> / columns_body / columns_avx2 (
        samples: &mut [P],
        stride: usize,
        rows: [&[u8]; 4],
        luma: bool,
        limits: &Limits,
    )
}

#[inline(always)]
fn columns_body<P: Pixel>(
    samples: &mut [P],
    stride: usize,
    rows: [&[u8]; 4],
    luma: bool,
    limits: &Limits,
) {
    if let Some(samples) = P::bytes(samples) {
        return columns_of_bytes(samples, stride, rows, luma, limits);
    }
    let [a, b, c, d] = rows;
    columns_of_words(samples, stride, [a, b], luma, limits);
    if [c, d].into_iter().flatten().any(|&edge| edge != 0) {
        columns_of_words(&mut samples[8 * stride..], stride, [c, d], luma, limits);
    }
}

#[inline(always)]
fn columns_of_bytes(
    samples: &mut [u8],
    stride: usize,
    rows: [&[u8]; 4],
    luma: bool,
    limits: &Limits,
) {
    let cells = rows[0].len();
    let [a, b, c, d] = rows.map(|row| &row[..cells]);
    let mut samples = ViewMut::new(samples, stride, stride, 16);
    for cell in 1..cells {
        let edges = [a[cell], b[cell], c[cell], d[cell]];
        if edges == [0; 4] {
            continue;
        }
        let edge = EdgeBytes::new(edges, limits);
        let x = cell * 4;
        let wide = luma && edge.class == 3;
        let reach = if wide { 8 } else { 4 };
        assert!(x >= reach && x + reach <= stride);
        // SAFETY, here and below: the columns are inside of the rows by the
        // assertion, and there are sixteen rows.
        let load = |samples: &ViewMut<u8>, from: usize| {
            let mut v = [U8x16::splat(0); 8];
            for (r, v) in v.iter_mut().enumerate() {
                *v = unsafe { U8x16::halves(samples.get(r, from), samples.get(r + 8, from)) };
            }
            U8x16::transpose(&mut v);
            v
        };
        let mut s = [U8x16::splat(0); 16];
        if wide {
            s[..8].copy_from_slice(&load(&samples, x - 8));
            s[8..].copy_from_slice(&load(&samples, x));
        } else {
            s[4..12].copy_from_slice(&load(&samples, x - 4));
        }
        let changed = filter_bytes(&mut s, &edge, luma);
        let mut store = |v: &[U8x16], from: usize| {
            let mut v: [U8x16; 8] = v.try_into().expect("eight columns");
            U8x16::transpose(&mut v);
            for (r, v) in v.into_iter().enumerate() {
                unsafe {
                    v.store_low(samples.at(r, from));
                    v.store_high(samples.at(r + 8, from));
                }
            }
        };
        if changed > 3 {
            store(&s[..8], x - 8);
            store(&s[8..], x);
        } else if changed > 0 {
            store(&s[4..12], x - 4);
        }
    }
}

#[inline(always)]
fn columns_of_words<P: Pixel>(
    samples: &mut [P],
    stride: usize,
    rows: [&[u8]; 2],
    luma: bool,
    limits: &Limits,
) {
    let cells = rows[0].len();
    let (a, b) = (rows[0], &rows[1][..cells]);
    let mut samples = ViewMut::new(samples, stride, stride, 8);
    for cell in 1..cells {
        let edges = [a[cell], b[cell]];
        if edges == [0; 2] {
            continue;
        }
        let edge = Edge::new(edges, limits);
        let x = cell * 4;
        let wide = luma && edge.class == 3;
        let reach = if wide { 8 } else { 4 };
        assert!(x >= reach && x + reach <= stride);
        // SAFETY, here and below: the columns are inside of the rows by the
        // assertion, and there are eight rows.
        let load = |samples: &ViewMut<P>, from: usize| {
            let mut v = [I16x8::splat(0); 8];
            for (r, v) in v.iter_mut().enumerate() {
                *v = P::load(unsafe { samples.get(r, from) });
            }
            I16x8::transpose(&mut v);
            v
        };
        let mut s = [I16x8::splat(0); 16];
        if wide {
            s[..8].copy_from_slice(&load(&samples, x - 8));
            s[8..].copy_from_slice(&load(&samples, x));
        } else {
            s[4..12].copy_from_slice(&load(&samples, x - 4));
        }
        let changed = filter(&mut s, edge, luma, limits.depth_shift);
        let mut store = |v: &[I16x8], from: usize| {
            let mut v: [I16x8; 8] = v.try_into().expect("eight columns");
            I16x8::transpose(&mut v);
            for (r, v) in v.into_iter().enumerate() {
                P::store(v, unsafe { samples.at(r, from) });
            }
        };
        if changed > 3 {
            store(&s[..8], x - 8);
            store(&s[8..], x);
        } else if changed > 0 {
            store(&s[4..12], x - 4);
        }
    }
}

with_avx2! {
    /// Filters the horizontal edges above one row of cells. `samples` starts
    /// `before` rows above them: 8 if a luma edge has class 3, else 4.
    pub fn rows<P: Pixel> / rows_body / rows_avx2 (
        samples: &mut [P],
        stride: usize,
        before: usize,
        row: &[u8],
        luma: bool,
        limits: &Limits,
    )
}

#[inline(always)]
fn rows_body<P: Pixel>(
    samples: &mut [P],
    stride: usize,
    before: usize,
    row: &[u8],
    luma: bool,
    limits: &Limits,
) {
    if let Some(samples) = P::bytes(samples) {
        return rows_of_bytes(samples, stride, before, row, luma, limits);
    }
    // At the bottom of the plane there may be only the four rows of the cells.
    let height = (before + 8).min(samples.len() / stride);
    let mut samples = ViewMut::new(samples, stride, stride, height);
    for (pair, edges) in row.chunks(2).enumerate() {
        // Planes are wide enough for an even number of cells.
        let edges = [edges[0], edges.get(1).copied().unwrap_or(0)];
        if edges == [0; 2] {
            continue;
        }
        let edge = Edge::new(edges, limits);
        let reach = match (luma, edge.class) {
            (true, 3) => 7,
            (true, _) => 4,
            _ => 3,
        };
        let x = pair * 8;
        assert!(reach <= before && before + reach <= height && x + 8 <= stride);
        let mut s = [I16x8::splat(0); 16];
        for i in 8 - reach..8 + reach {
            // SAFETY: the rows and columns are inside by the assertion.
            s[i] = P::load(unsafe { samples.get(before + i - 8, x) });
        }
        let changed = filter(&mut s, edge, luma, limits.depth_shift);
        for i in 8 - changed..8 + changed {
            // SAFETY: no more rows change than were read.
            P::store(s[i], unsafe { samples.at(before + i - 8, x) });
        }
    }
}

#[inline(always)]
fn rows_of_bytes(
    samples: &mut [u8],
    stride: usize,
    before: usize,
    row: &[u8],
    luma: bool,
    limits: &Limits,
) {
    // At the bottom of the plane there may be only the four rows of the cells.
    let height = (before + 8).min(samples.len() / stride);
    let mut samples = ViewMut::new(samples, stride, stride, height);
    for (group, cells) in row.chunks(4).enumerate() {
        let mut edges = [0; 4];
        match cells {
            &[a, b, c, d] => edges = [a, b, c, d],
            _ => edges[..cells.len()].copy_from_slice(cells),
        }
        if edges == [0; 4] {
            continue;
        }
        let edge = EdgeBytes::new(edges, limits);
        let reach = match (luma, edge.class) {
            (true, 3) => 7,
            (true, _) => 4,
            _ => 3,
        };
        let x = group * 16;
        assert!(reach <= before && before + reach <= height && x + 16 <= stride);
        let mut s = [U8x16::splat(0); 16];
        for i in 8 - reach..8 + reach {
            // SAFETY: the rows and columns are inside by the assertion.
            s[i] = U8x16::load(unsafe { samples.get(before + i - 8, x) });
        }
        let changed = filter_bytes(&mut s, &edge, luma);
        for i in 8 - changed..8 + changed {
            // SAFETY: no more rows change than were read.
            s[i].store(unsafe { samples.at(before + i - 8, x) });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        *seed >> 8
    }

    /// Section 7.14.6 for one line of samples across an edge at `line[at]`.
    fn defined(
        line: &mut [i32],
        at: usize,
        size: i32,
        luma: bool,
        level: i32,
        sharpness: i32,
        depth: u32,
    ) {
        let shift = if sharpness > 4 {
            2
        } else {
            (sharpness > 0) as i32
        };
        let limit = if sharpness > 0 {
            (level >> shift).clamp(1, 9 - sharpness)
        } else {
            (level >> shift).max(1)
        };
        let blimit = 2 * (level + 2) + limit;
        let thresh = level >> 4;
        let up = depth - 8;
        let old = line.to_vec();
        let x = |i: i32| old[(at as i32 + i) as usize];
        let size = if luma { size } else { size.min(8) };
        let length = if size == 4 {
            4
        } else if !luma {
            6
        } else {
            size
        };
        let hev = (x(-2) - x(-1)).abs().max((x(1) - x(0)).abs()) > thresh << up;
        let mut most = (x(-2) - x(-1)).abs().max((x(1) - x(0)).abs());
        if length >= 6 {
            most = most.max((x(-3) - x(-2)).abs()).max((x(2) - x(1)).abs());
        }
        if length >= 8 {
            most = most.max((x(-4) - x(-3)).abs()).max((x(3) - x(2)).abs());
        }
        if most > limit << up || (x(-1) - x(0)).abs() * 2 + (x(-2) - x(1)).abs() / 2 > blimit << up
        {
            return;
        }
        let flat = |from: i32, to: i32| {
            (from..=to).all(|i| (x(-1 - i) - x(-1)).abs().max((x(i) - x(0)).abs()) <= 1 << up)
        };
        let mut wide = |n: i32, n2: i32, log2: u32| {
            for i in -n..n {
                let tap = |j: i32| if j.abs() <= n2 { 2 } else { 1 };
                let sum: i32 = (-n..=n)
                    .map(|j| x((i + j).clamp(-(n + 1), n)) * tap(j))
                    .sum();
                line[(at as i32 + i) as usize] = (sum + (1 << log2 >> 1)) >> log2;
            }
        };
        if size >= 16 && flat(1, 3) && flat(4, 6) {
            wide(6, 1, 4);
        } else if size >= 8 && flat(1, if luma { 3 } else { 2 }) {
            if luma {
                wide(3, 0, 3)
            } else {
                wide(2, 1, 3)
            }
        } else {
            let half = 128 << up;
            let clamp = |v: i32| v.clamp(-half, half - 1);
            let [p1, p0, q0, q1] = [x(-2), x(-1), x(0), x(1)].map(|v| v - half);
            let filter = clamp(if hev { clamp(p1 - q1) } else { 0 } + 3 * (q0 - p0));
            let (f1, f2) = (clamp(filter + 4) >> 3, clamp(filter + 3) >> 3);
            line[at] = clamp(q0 - f1) + half;
            line[at - 1] = clamp(p0 + f2) + half;
            if !hev {
                line[at + 1] = clamp(q1 - ((f1 + 1) >> 1)) + half;
                line[at - 2] = clamp(p1 + ((f1 + 1) >> 1)) + half;
            }
        }
    }

    /// A row of edges 16 samples apart, in both directions.
    #[test]
    fn edges_match_the_definition() {
        let mut seed = 9;
        let (cells, n) = (12, 48);
        let mut wide = 0;
        for case in 0..4000 {
            let depth = [8, 10, 12][case % 3];
            let luma = case % 2 == 0;
            let sharpness = [0, 0, 3, 6][case / 6 % 4];
            // Flat areas with small steps, or rougher ones.
            let noise = [1, 2, 6, 40][case / 24 % 4] << (depth - 8);
            let base = (random(&mut seed) as i32 % 200 + 20) << (depth - 8);
            let limits = Limits::new(sharpness, depth);
            let mut classes = [[0u8; 12]; 2];
            let mut levels = [[0u8; 12]; 2];
            for (class, level) in classes
                .iter_mut()
                .flatten()
                .zip(levels.iter_mut().flatten())
            {
                *class = (random(&mut seed) % 4) as u8;
                *level = 1 + (random(&mut seed) % 63) as u8;
            }
            let mut offset = 0;
            let samples: Vec<u16> = (0..n * 16)
                .map(|i| {
                    if i % 16 == 0 {
                        offset = random(&mut seed) as i32 % (4 * noise) - 2 * noise;
                    }
                    let v = base + offset + random(&mut seed) as i32 % (2 * noise) - noise;
                    v.clamp(0, (1 << depth) - 1) as u16
                })
                .collect();
            // Vertical edges in cells 2, 6 and 10, for two rows of cells.
            let across: [[u8; 12]; 2] = std::array::from_fn(|r| {
                std::array::from_fn(|c| if c % 4 == 2 { classes[r][c] } else { 0 })
            });
            let mut want = samples[..n * 8].to_vec();
            for (y, line) in want.chunks_exact_mut(n).enumerate() {
                let mut plain: Vec<i32> = line.iter().map(|&v| v as i32).collect();
                for c in (2..cells).step_by(4) {
                    let class = across[y / 4][c];
                    if class > 0 {
                        defined(
                            &mut plain,
                            c * 4,
                            2 << class,
                            luma,
                            levels[y / 4][c] as i32,
                            sharpness as i32,
                            depth,
                        );
                    }
                }
                wide += (plain
                    .iter()
                    .zip(&*line)
                    .filter(|(a, b)| **a != **b as i32)
                    .count()
                    > 6) as i32;
                line.iter_mut()
                    .zip(plain)
                    .for_each(|(to, v)| *to = v as u16);
            }
            let mut got = samples[..n * 8].to_vec();
            let edges = |classes: &[u8; 12], levels: &[u8; 12]| -> [u8; 12] {
                std::array::from_fn(|c| match classes[c] {
                    0 => 0,
                    class => levels[c] << 2 | class,
                })
            };
            let row = [edges(&across[0], &levels[0]), edges(&across[1], &levels[1])];
            let none = [0; 12];
            got.resize(n * 16, 0);
            columns(&mut got, n, [&row[0], &row[1], &none, &none], luma, &limits);
            if depth == 8 {
                // The same rows twice, in the other order below.
                let bytes = |v: &[u16]| v.iter().map(|&v| v as u8).collect::<Vec<u8>>();
                let turned = [&samples[n * 4..n * 8], &samples[..n * 4]].concat();
                let mut got8 = [bytes(&samples[..n * 8]), bytes(&turned)].concat();
                let rows = [&row[0][..], &row[1], &row[1], &row[0]];
                columns(&mut got8, n, rows, luma, &limits);
                let turned = [&want[n * 4..], &want[..n * 4]].concat();
                assert!(
                    got8 == [bytes(&want), bytes(&turned)].concat(),
                    "case {case}"
                );
            }
            got.truncate(n * 8);
            assert!(got == want, "columns, case {case}");
            // One horizontal edge in the middle of the same samples, turned.
            let turned: Vec<u16> = (0..n * 16).map(|i| samples[i % n * 16 + i / n]).collect();
            let mut want = turned.clone();
            for x in 0..n {
                let mut plain: Vec<i32> = (0..16).map(|y| turned[y * n + x] as i32).collect();
                let class = classes[0][x / 4];
                if class > 0 {
                    defined(
                        &mut plain,
                        8,
                        2 << class,
                        luma,
                        levels[0][x / 4] as i32,
                        sharpness as i32,
                        depth,
                    );
                }
                (0..16).for_each(|y| want[y * n + x] = plain[y] as u16);
            }
            if depth == 8 {
                let bytes = |v: &[u16]| v.iter().map(|&v| v as u8).collect::<Vec<u8>>();
                let mut got = bytes(&turned);
                let row = edges(&classes[0], &levels[0]);
                rows(&mut got, n, 8, &row, luma, &limits);
                assert!(got == bytes(&want), "rows of bytes, case {case}");
            }
            let mut got = turned;
            rows(
                &mut got,
                n,
                8,
                &edges(&classes[0], &levels[0]),
                luma,
                &limits,
            );
            assert!(got == want, "rows, case {case}");
        }
        assert!(wide > 100, "the longest filters are hardly tested");
    }
}
