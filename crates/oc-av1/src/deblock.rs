//! Deblocking filter (section 7.14), eight samples along an edge at a time.
//!
//! The two cells of four samples that make up eight can differ in filter size
//! and level. Limits are lanes for that reason, and the longer filters are
//! computed if one of the cells has them and masked for the other.

use crate::simd::{with_avx2, I16x8, Pixel};

/// What to filter at the left or upper side of a 4x4 cell: 0 for nothing,
/// else 1 plus the binary logarithm of the smaller of the two transforms
/// there, in units of four samples, and at most 3.
pub type Class = u8;

/// The limits of section 7.14.6.2 by filter level.
pub struct Limits {
    /// `blimit`, `limit` and `thresh`.
    by_level: [[i16; 3]; 64],
    depth_shift: u32,
}

impl Limits {
    pub fn new(sharpness: u8, bit_depth: u32) -> Limits {
        let sharpness = sharpness as i16;
        let shift = (sharpness > 0) as i16 + (sharpness > 4) as i16;
        let by_level = std::array::from_fn(|level| {
            let level = level as i16;
            let most = if sharpness > 0 { 9 - sharpness } else { 63 };
            let limit = (level >> shift).min(most).max(1);
            [2 * (level + 2) + limit, limit, level >> 4].map(|v| v << (bit_depth - 8))
        });
        Limits {
            by_level,
            depth_shift: bit_depth - 8,
        }
    }
}

/// One row of cells: the class of the edge of each, and its level.
#[derive(Clone, Copy)]
pub struct Row<'a> {
    pub classes: &'a [Class],
    pub levels: &'a [u8],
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
    fn new(classes: [Class; 2], levels: [u8; 2], limits: &Limits) -> Edge {
        let of = levels.map(|level| limits.by_level[level as usize & 63]);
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
    // Wide filter process (section 7.14.6.4).
    let sum = |v: [I16x8; 8]| {
        let sum = v.into_iter().fold(I16x8::splat(4), I16x8::add);
        sum.shr_unsigned::<3>()
    };
    if !luma {
        s[6] = sum([p2, p2, p2, p1, p1, p0, p0, q0]).select(s[6], flat);
        s[7] = sum([p2, p1, p1, p0, p0, q0, q0, q1]).select(s[7], flat);
        s[8] = sum([p1, p0, p0, q0, q0, q1, q1, q2]).select(s[8], flat);
        s[9] = sum([p0, q0, q0, q1, q1, q2, q2, q2]).select(s[9], flat);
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
        s[5] = sum([p3, p3, p3, p2, p2, p1, p0, q0]).select(p2, shorter);
        s[6] = sum([p3, p3, p2, p1, p1, p0, q0, q1]).select(s[6], shorter);
        s[7] = sum([p3, p2, p1, p0, p0, q0, q1, q2]).select(s[7], shorter);
        s[8] = sum([p2, p1, p0, q0, q0, q1, q2, q3]).select(s[8], shorter);
        s[9] = sum([p1, p0, q0, q1, q1, q2, q3, q3]).select(s[9], shorter);
        s[10] = sum([p0, q0, q1, q2, q2, q3, q3, q3]).select(q2, shorter);
    }
    if flattest.any() {
        changed = 6;
        // Thirteen taps of 1 with 2 for the middle three. The first ones move
        // along with the output. Where narrower filters apply as well, `s`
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
        let mut run = I16x8::splat(8).add(v(1).times3()).add(v(1).times3());
        run = (2..=8).fold(run, |run, i| run.add(v(i)));
        for i in 2..=13 {
            // `run` covers `i - 6..=i + 6`.
            let middle = v(i - 1).add(v(i)).add(v(i + 1));
            s[i] = run.add(middle).shr_unsigned::<4>().select(s[i], flattest);
            run = run.sub(v(i.saturating_sub(6))).add(v(i + 7));
        }
    }
    changed
}

/// Whether eight cells from `at` on have no edges.
#[inline(always)]
pub fn is_empty(classes: &[Class], at: usize) -> bool {
    classes.get(at..at + 8).is_some_and(|cells| cells == [0; 8])
}

with_avx2! {
    /// Filters the vertical edges of two rows of cells, whose first sample is
    /// `samples[0]`.
    pub fn columns<P: Pixel> / columns_body / columns_avx2 (
        samples: &mut [P],
        stride: usize,
        rows: [Row; 2],
        luma: bool,
        limits: &Limits,
    )
}

#[inline(always)]
fn columns_body<P: Pixel>(
    samples: &mut [P],
    stride: usize,
    rows: [Row; 2],
    luma: bool,
    limits: &Limits,
) {
    let cells = rows[0].classes.len();
    let [a, b] = rows.map(|row| (&row.classes[..cells], &row.levels[..cells]));
    let mut next = 1;
    while next < cells {
        let cell = next;
        next += 1;
        if cell % 8 == 0 && [a.0, b.0].iter().all(|classes| is_empty(classes, cell)) {
            next += 7;
            continue;
        }
        let classes = [a.0[cell], b.0[cell]];
        if classes == [0; 2] {
            continue;
        }
        let edge = Edge::new(classes, [a.1[cell], b.1[cell]], limits);
        let x = cell * 4;
        let mut s = [I16x8::splat(0); 16];
        let wide = luma && edge.class == 3;
        let tiles: &[usize] = if wide { &[0, 8] } else { &[4] };
        for &tile in tiles {
            let mut v: [I16x8; 8] = std::array::from_fn(|r| {
                let at = r * stride + x + tile - 8;
                P::load(samples[at..at + 8].try_into().expect("eight samples"))
            });
            I16x8::transpose(&mut v);
            s[tile..tile + 8].copy_from_slice(&v);
        }
        let changed = filter(&mut s, edge, luma, limits.depth_shift);
        if changed == 0 {
            continue;
        }
        let tiles: &[usize] = if changed > 3 { &[0, 8] } else { &[4] };
        for &tile in tiles {
            let mut v: [I16x8; 8] = s[tile..tile + 8].try_into().expect("eight columns");
            I16x8::transpose(&mut v);
            for (r, v) in v.into_iter().enumerate() {
                let at = r * stride + x + tile - 8;
                P::store(
                    v,
                    (&mut samples[at..at + 8])
                        .try_into()
                        .expect("eight samples"),
                );
            }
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
        row: Row,
        luma: bool,
        limits: &Limits,
    )
}

#[inline(always)]
fn rows_body<P: Pixel>(
    samples: &mut [P],
    stride: usize,
    before: usize,
    row: Row,
    luma: bool,
    limits: &Limits,
) {
    let pairs = row.classes.chunks(2).zip(row.levels.chunks(2));
    for (pair, (classes, levels)) in pairs.enumerate() {
        if classes == [0; 2] {
            continue;
        }
        // Planes are wide enough for an even number of cells.
        let classes = [classes[0], classes.get(1).copied().unwrap_or(0)];
        if classes == [0; 2] {
            continue;
        }
        let edge = Edge::new(
            classes,
            [levels[0], levels.get(1).copied().unwrap_or(0)],
            limits,
        );
        let reach = if luma && edge.class == 3 { 7 } else { 4 };
        let mut s = [I16x8::splat(0); 16];
        let at = |i: usize| (before + i - 8) * stride + pair * 8;
        for (i, v) in s.iter_mut().enumerate().take(8 + reach).skip(8 - reach) {
            *v = P::load(samples[at(i)..at(i) + 8].try_into().expect("eight samples"));
        }
        let changed = filter(&mut s, edge, luma, limits.depth_shift);
        for (i, &v) in s.iter().enumerate().take(8 + changed).skip(8 - changed) {
            P::store(
                v,
                (&mut samples[at(i)..at(i) + 8])
                    .try_into()
                    .expect("eight samples"),
            );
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
            let row = |r: usize| Row {
                classes: &across[r],
                levels: &levels[r],
            };
            columns(&mut got, n, [row(0), row(1)], luma, &limits);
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
            let mut got = turned;
            rows(
                &mut got,
                n,
                8,
                Row {
                    classes: &classes[0],
                    levels: &levels[0],
                },
                luma,
                &limits,
            );
            assert!(got == want, "rows, case {case}");
        }
        assert!(wide > 100, "the longest filters are hardly tested");
    }
}
