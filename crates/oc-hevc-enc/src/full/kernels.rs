//! Inner loops of the encoder that the fast one does not need.

use oc_hevc::simd::I16x8;

use crate::kernels::{with_avx2, Pixel};

with_avx2! {
    /// The sum of absolute differences of `w` by `h` samples, both multiples of
    /// four, or something larger than `limit` when that is.
    pub fn sad / sad_body / sad_avx2 <T: Pixel>(
        a: &[T], a_stride: usize, b: &[T], b_stride: usize, w: usize, h: usize, limit: u32,
    ) -> u32
}

#[inline(always)]
fn sad_body<T: Pixel>(a: &[T], a_stride: usize, b: &[T], b_stride: usize, w: usize, h: usize, limit: u32) -> u32 {
    let mut sum = 0;
    let (a, b) = (a.chunks(a_stride), b.chunks(b_stride));
    for (y, (a, b)) in a.zip(b).take(h).enumerate() {
        let (a, b) = (&a[..w], &b[..w]);
        macro_rules! parts {
            ($a:expr, $b:expr, $n:literal) => {
                for (a, b) in $a.chunks_exact($n).zip($b.chunks_exact($n)) {
                    sum += T::row_sad::<$n>(a.try_into().unwrap(), b.try_into().unwrap());
                }
            };
        }
        let whole = w / 16 * 16;
        parts!(a[..whole], b[..whole], 16);
        if whole < w {
            let eight = whole + (w - whole) / 8 * 8;
            parts!(a[whole..eight], b[whole..eight], 8);
            parts!(a[eight..], b[eight..], 4);
        }
        if y % 8 == 7 && sum > limit {
            break;
        }
    }
    sum
}

with_avx2! {
    /// The sum of squared differences.
    pub fn sse / sse_body / sse_avx2 <T: Pixel>(
        a: &[T], a_stride: usize, b: &[T], b_stride: usize, w: usize, h: usize,
    ) -> u64
}

#[inline(always)]
fn sse_body<T: Pixel>(a: &[T], a_stride: usize, b: &[T], b_stride: usize, w: usize, h: usize) -> u64 {
    let mut sum = 0u64;
    for (a, b) in a.chunks(a_stride).zip(b.chunks(b_stride)).take(h) {
        // 64 squares of ten bits fit.
        let mut row = 0u32;
        for (a, b) in a[..w].chunks_exact(4).zip(b[..w].chunks_exact(4)) {
            for i in 0..4 {
                let d = a[i].wide().abs_diff(b[i].wide()) as u32;
                row += d * d;
            }
        }
        sum += row as u64;
    }
    sum
}

with_avx2! {
    /// The sum of the absolute values of the Hadamard transform of the
    /// difference, in blocks of 8x8 where they fit, and 4x4. Scaled to be near to
    /// the sum of absolute differences.
    pub fn satd / satd_body / satd_avx2 <T: Pixel>(
        a: &[T], a_stride: usize, b: &[T], b_stride: usize, w: usize, h: usize,
    ) -> u32
}

#[inline(always)]
fn satd_body<T: Pixel>(a: &[T], a_stride: usize, b: &[T], b_stride: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0;
    let (w8, h8) = (w / 8 * 8, h / 8 * 8);
    for y in (0..h8).step_by(8) {
        for x in (0..w8).step_by(8) {
            sum += eight(&a[y * a_stride + x..], a_stride, &b[y * b_stride + x..], b_stride);
        }
    }
    if (w8, h8) != (w, h) {
        for y in (0..h).step_by(4) {
            for x in (0..w).step_by(4) {
                if x >= w8 || y >= h8 {
                    sum += four(&a[y * a_stride + x..], a_stride, &b[y * b_stride + x..], b_stride);
                }
            }
        }
    }
    sum
}

#[inline(always)]
fn butterfly(v: &mut [I16x8; 8], step: usize) {
    for i in 0..8 {
        if i & step == 0 {
            let (a, b) = (v[i], v[i + step]);
            v[i] = a.add(b);
            v[i + step] = a.sub(b);
        }
    }
}

#[inline(always)]
fn eight<T: Pixel>(a: &[T], a_stride: usize, b: &[T], b_stride: usize) -> u32 {
    let (a, b) = (&a[..7 * a_stride + 8], &b[..7 * b_stride + 8]);
    let mut v: [I16x8; 8] = std::array::from_fn(|y| {
        let a = T::load(a[y * a_stride..][..8].try_into().unwrap());
        a.sub(T::load(b[y * b_stride..][..8].try_into().unwrap()))
    });
    for step in [4, 2, 1] {
        butterfly(&mut v, step);
    }
    let mut v = I16x8::transpose8(v);
    butterfly(&mut v, 4);
    butterfly(&mut v, 2);
    // For the last step: |a + b| + |a - b| is twice the larger one.
    let zero = I16x8::splat(0);
    let largest = |i: usize| v[i].abs_diff(zero).max(v[i + 1].abs_diff(zero));
    let wide = |v: I16x8| {
        let mut lanes = [0i16; 8];
        v.store(&mut lanes);
        lanes.iter().map(|&v| v as u16 as u32).sum::<u32>()
    };
    let sum = if std::mem::size_of::<T>() == 1 {
        wide(largest(0).add(largest(2)).add(largest(4).add(largest(6))))
    } else {
        (0..4).map(|i| wide(largest(2 * i))).sum()
    };
    (2 * sum + 2) >> 2
}

#[inline(always)]
fn four<T: Pixel>(a: &[T], a_stride: usize, b: &[T], b_stride: usize) -> u32 {
    let mut m: [[i32; 4]; 4] = std::array::from_fn(|y| {
        std::array::from_fn(|x| a[y * a_stride + x].wide() as i32 - b[y * b_stride + x].wide() as i32)
    });
    for _ in 0..2 {
        let mut turned = [[0; 4]; 4];
        for (i, [a, b, c, d]) in m.into_iter().enumerate() {
            let (s, t, u, v) = (a + c, b + d, a - c, b - d);
            (turned[0][i], turned[1][i], turned[2][i], turned[3][i]) = (s + t, s - t, u + v, u - v);
        }
        m = turned;
    }
    (m.iter().flatten().map(|v| v.unsigned_abs()).sum::<u32>() + 1) >> 1
}

with_avx2! {
    /// `a - b`, without gaps in `out`, and the sum of the squares.
    pub fn subtract / subtract_body / subtract_avx2 <T: Pixel>(
        a: &[T], a_stride: usize, b: &[T], b_stride: usize, n: usize, out: &mut [i16; 1024],
    ) -> u64
}

#[inline(always)]
fn subtract_body<T: Pixel>(
    a: &[T], a_stride: usize, b: &[T], b_stride: usize, n: usize, out: &mut [i16; 1024],
) -> u64 {
    let mut sum = 0u64;
    for ((a, b), out) in a.chunks(a_stride).zip(b.chunks(b_stride)).zip(out.chunks_exact_mut(n)).take(n) {
        let mut row = 0;
        for ((a, b), out) in a[..n].chunks_exact(4).zip(b[..n].chunks_exact(4)).zip(out.chunks_exact_mut(4)) {
            for i in 0..4 {
                let d = a[i].wide() as i16 - b[i].wide() as i16;
                out[i] = d;
                row += (d as i32 * d as i32) as u32;
            }
        }
        sum += row as u64;
    }
    sum
}

/// Copies `w` by `h` samples.
#[inline]
pub fn copy<T: Copy>(from: &[T], from_stride: usize, to: &mut [T], to_stride: usize, w: usize, h: usize) {
    for (from, to) in from.chunks(from_stride).zip(to.chunks_mut(to_stride)).take(h) {
        to[..w].copy_from_slice(&from[..w]);
    }
}

/// The forward DST of 4x4 samples, scaled as the DCT is.
pub fn sine_transform(residual: &[i16; 1024], depth: u32, out: &mut [i16; 1024]) {
    const M: [[i32; 4]; 4] = [[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]];
    let (first, second) = (depth - 7, 8);
    let mut between = [[0i32; 4]; 4];
    for k in 0..4 {
        for x in 0..4 {
            let sum: i32 = (0..4).map(|y| M[k][y] * residual[y * 4 + x] as i32).sum();
            between[k][x] = (sum + (1 << first >> 1)) >> first;
        }
    }
    for k in 0..4 {
        for j in 0..4 {
            let sum: i32 = (0..4).map(|x| M[j][x] * between[k][x]).sum();
            out[k * 4 + j] = ((sum + (1 << (second - 1))) >> second) as i16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_match_their_definitions() {
        let mut state = 11u32;
        let mut next = move |max: u32| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) % (max + 1)
        };
        for (w, h) in [(4, 4), (8, 4), (4, 8), (12, 16), (16, 12), (64, 64), (24, 32), (48, 64), (64, 16)] {
            for flat in [false, true] {
                let a: Vec<u16> = (0..70 * 64).map(|_| if flat { 1023 } else { next(1023) } as u16).collect();
                let b: Vec<u16> = (0..65 * 64).map(|_| if flat { 0 } else { next(1023) } as u16).collect();
                let at = |x: usize, y: usize| a[y * 70 + x] as i64 - b[y * 65 + x] as i64;
                let each = || (0..h).flat_map(|y| (0..w).map(move |x| (x, y)));
                let want: i64 = each().map(|(x, y)| at(x, y).abs()).sum();
                assert_eq!(sad(&a, 70, &b, 65, w, h, u32::MAX) as i64, want);
                let want: i64 = each().map(|(x, y)| at(x, y).pow(2)).sum();
                assert_eq!(sse(&a, 70, &b, 65, w, h) as i64, want);
                // By the matrix, whose signs are the parity of common bits.
                let block = |x0: usize, y0: usize, n: usize| -> i64 {
                    let sign = |i: usize, j: usize| 1 - 2 * ((i & j).count_ones() as i64 % 2);
                    let mut sum = 0;
                    for v in 0..n {
                        for u in 0..n {
                            let mut c = 0;
                            for y in 0..n {
                                for x in 0..n {
                                    c += at(x0 + x, y0 + y) * sign(u, x) * sign(v, y);
                                }
                            }
                            sum += c.abs();
                        }
                    }
                    if n == 8 { (sum + 2) >> 2 } else { (sum + 1) >> 1 }
                };
                let mut want = 0;
                for y in (0..h).step_by(4) {
                    for x in (0..w).step_by(4) {
                        if x < w / 8 * 8 && y < h / 8 * 8 {
                            want += if x % 8 == 0 && y % 8 == 0 { block(x, y, 8) } else { 0 };
                        } else {
                            want += block(x, y, 4);
                        }
                    }
                }
                assert_eq!(satd(&a, 70, &b, 65, w, h) as i64, want, "{w}x{h}");
            }
        }
    }
}
