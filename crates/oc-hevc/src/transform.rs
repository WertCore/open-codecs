//! Inverse quantization and inverse transforms (H.265 clause 8.6).
//!
//! The integer DCT basis in dct_table is the 32 point matrix from the
//! standard; an N point transform samples every 32/N th row and the first N
//! columns, which is exactly the construction used by the reference decoder.
//!
//! Coefficients have 16 bits, and so does the result of the first pass. The
//! second one adds its results to the prediction. Most blocks have
//! coefficients only in their low frequency corner, and both passes leave out
//! what is known to be zero.

use crate::dct_table::DCT32;
use crate::simd::{with_avx2, I16x8, I32x8, Sample};

/// levelScale table (H.265 table 8-15).
pub(crate) const LEVEL_SCALE: [i32; 6] = [40, 45, 51, 57, 64, 72];

/// 4x4 DST-VII basis used for intra luma 4x4 blocks (H.265 8.6.4.2).
const DST4: [[i16; 4]; 4] = [
    [29, 55, 74, 84],
    [74, 74, 0, -74],
    [84, -29, -74, 55],
    [55, -84, 74, -29],
];

/// Inverse quantization of one transform block (H.265 8.6.3).
///
/// level is the parsed quantized coefficient, qp already includes the bit
/// depth offset, and log2_size the transform size. `m` is the scaling factor
/// for this position, 16 where no scaling list applies.
pub fn dequantize(level: i32, qp: i32, bit_depth: u32, log2_size: u32, m: i32) -> i32 {
    // H.265 8.6.3.
    let shift = bit_depth as i32 + log2_size as i32 - 5;
    debug_assert!(shift >= 1);
    let add = 1i64 << (shift - 1);
    let q = qp.div_euclid(6);
    let r = qp.rem_euclid(6) as usize;
    let scale = LEVEL_SCALE[r] as i64 * m as i64;
    let scale = if q >= 0 { scale << q } else { scale >> (-q) };
    let v = (level as i64 * scale + add) >> shift;
    v.clamp(-32768, 32767) as i32
}

/// 4x4 inverse DCT matrix: rows 0, 8, 16 and 24 of the 32 point basis.
const DCT4: [[i16; 4]; 4] = [
    [64, 64, 64, 64],
    [83, 36, -36, -83],
    [64, -64, -64, 64],
    [36, -83, 83, -36],
];

/// `DCT32` in 16 bits, as the vector kernels take it.
static BASIS: [[i16; 32]; 32] = {
    let mut basis = [[0; 32]; 32];
    let mut i = 0;
    while i < 32 * 32 {
        basis[i / 32][i % 32] = DCT32[i / 32][i % 32] as i16;
        i += 1;
    }
    basis
};

/// Which transform a block uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Dct,
    /// The DST-VII of 4x4 intra luma blocks.
    Dst,
}

/// The coefficients of a block of `n` by `n`, in raster order. All of them
/// outside the first `columns` columns and `rows` rows are zero, and in the
/// buffer all past those of the block.
pub struct Coefficients<'a> {
    pub levels: &'a mut [i16; 1024],
    pub n: usize,
    pub columns: usize,
    pub rows: usize,
}

impl Coefficients<'_> {
    /// Makes the buffer ready for the next block.
    pub fn clear(&mut self) {
        self.levels[..self.rows * self.n].fill(0);
    }

    fn only_dc(&self) -> bool {
        self.rows == 1 && self.columns == 1
    }
}

/// Takes the residual of a block, eight samples of a row at a time.
trait Residual {
    fn add(&mut self, x: usize, y: usize, v: I16x8);
    /// The same for the first four samples of row `y` and of the next one.
    fn add_two_fours(&mut self, y: usize, v: I16x8);
}

/// The prediction in the picture, which the residual is added to.
struct Picture<'a, T> {
    dst: &'a mut [T],
    stride: usize,
    bit_depth: u32,
}

impl<T: Sample> Residual for Picture<'_, T> {
    #[inline(always)]
    fn add(&mut self, x: usize, y: usize, v: I16x8) {
        let to = &mut self.dst[y * self.stride + x..][..8];
        T::add(to.try_into().expect("the length is constant"), v, self.bit_depth);
    }

    #[inline(always)]
    fn add_two_fours(&mut self, y: usize, v: I16x8) {
        let mut both = [T::default(); 8];
        let (a, b) = (y * self.stride, (y + 1) * self.stride);
        both[..4].copy_from_slice(&self.dst[a..a + 4]);
        both[4..].copy_from_slice(&self.dst[b..b + 4]);
        T::add(&mut both, v, self.bit_depth);
        self.dst[a..a + 4].copy_from_slice(&both[..4]);
        self.dst[b..b + 4].copy_from_slice(&both[4..]);
    }
}

/// A block of residual samples by themselves.
struct Alone<'a> {
    res: &'a mut [i32],
    n: usize,
}

impl Residual for Alone<'_> {
    fn add(&mut self, x: usize, y: usize, v: I16x8) {
        let mut lanes = [0; 8];
        v.store(&mut lanes);
        for (to, v) in self.res[y * self.n + x..][..8].iter_mut().zip(lanes) {
            *to += v as i32;
        }
    }

    fn add_two_fours(&mut self, y: usize, v: I16x8) {
        self.add(0, y, v);
    }
}

/// Transforms a block and adds the residual to the prediction in `dst`, whose
/// rows are `stride` apart. Clears the coefficients.
pub fn add_to_picture<T: Sample>(
    mut block: Coefficients,
    kind: Kind,
    bit_depth: u32,
    dst: &mut [T],
    stride: usize,
) {
    // Bytes always have 8 bits, which settles the shifts.
    let bit_depth = if std::mem::size_of::<T>() == 1 { 8 } else { bit_depth };
    inverse(&block, kind, bit_depth, Picture { dst, stride, bit_depth });
    block.clear();
}

/// Transforms a block and adds the residual to `res`, `n` by `n` samples.
/// Clears the coefficients.
pub fn add_to_residual(mut block: Coefficients, kind: Kind, bit_depth: u32, res: &mut [i32]) {
    let n = block.n;
    inverse(&block, kind, bit_depth, Alone { res, n });
    block.clear();
}

/// Inverse DCT of an n x n block. coeffs holds dequantized coefficients, of 16
/// bits, in raster order and the result is added to the prediction in dst.
pub fn idct_add(coeffs: &[i32], n: usize, bit_depth: u32, dst: &mut [i32]) {
    debug_assert!(n == 4 || n == 8 || n == 16 || n == 32);
    let mut levels = [0; 1024];
    let (mut columns, mut rows) = (0, 0);
    for (y, row) in coeffs.chunks_exact(n).take(n).enumerate() {
        for (x, &c) in row.iter().enumerate() {
            levels[y * n + x] = c as i16;
            if c != 0 {
                (columns, rows) = (columns.max(x + 1), y + 1);
            }
        }
    }
    if rows != 0 {
        let block = Coefficients { levels: &mut levels, n, columns, rows };
        add_to_residual(block, Kind::Dct, bit_depth, dst);
    }
}

with_avx2! {
    fn inverse / inverse_body / inverse_avx2 <R: Residual> (
        block: &Coefficients,
        kind: Kind,
        bit_depth: u32,
        out: R,
    )
}

#[inline(always)]
fn inverse_body<R: Residual>(block: &Coefficients, kind: Kind, bit_depth: u32, mut out: R) {
    let shift = 20 - bit_depth;
    match block.n {
        4 => four(block, if kind == Kind::Dst { &DST4 } else { &DCT4 }, shift, &mut out),
        n if block.only_dc() => flat(block.levels[0], n, shift, &mut out),
        8 => butterflies::<R, 8>(block, shift, &mut out),
        16 => butterflies::<R, 16>(block, shift, &mut out),
        _ => butterflies::<R, 32>(block, shift, &mut out),
    }
}

/// The inverse DCT of a block with a DC coefficient alone: it has the same
/// value everywhere.
#[inline(always)]
fn flat<R: Residual>(dc: i16, n: usize, shift: u32, out: &mut R) {
    let first = (64 * dc as i32 + 64) >> 7;
    let v = I16x8::splat(((64 * first + (1 << (shift - 1))) >> shift) as i16);
    for y in 0..n {
        for x in (0..n).step_by(8) {
            out.add(x, y, v);
        }
    }
}

/// Both passes of a 4x4 transform. `m` is the transform matrix, with the
/// output index across columns and the input index down rows.
#[inline(always)]
fn four<R: Residual>(block: &Coefficients, m: &[[i16; 4]; 4], shift: u32, out: &mut R) {
    let levels: &[i16; 16] = block.levels[..16].try_into().expect("the length is constant");
    // Two rows to a vector.
    let load = |at: usize| I16x8::load(levels[at..at + 8].try_into().expect("two rows"));
    // Outputs `i` and `i + 1` of all four columns, for the matrix entries of
    // input `j`.
    let taps = |j: usize, i: usize| I16x8::halves(m[j][i], m[j][i + 1]);
    let pass = |rows: [I16x8; 2], shift: u32| {
        let input = [rows[0].low_twice(), rows[0].high_twice(), rows[1].low_twice(), rows[1].high_twice()];
        [0, 2].map(|i| {
            I32x8::zero()
                .add_products(input[0], taps(0, i), input[1], taps(1, i))
                .add_products(input[2], taps(2, i), input[3], taps(3, i))
                .round_shr_saturate(shift)
        })
    };
    // The second pass works on columns, so it takes and gives them transposed.
    let columns = I16x8::transpose4(pass([load(0), load(8)], 7));
    let [a, b] = I16x8::transpose4(pass(columns, shift));
    out.add_two_fours(0, a);
    out.add_two_fours(2, b);
}

/// One pass of an `N` point inverse DCT for eight columns: the sums for output
/// `i` in `sums[i]`. Only the first `used` inputs are not zero.
///
/// The outputs of half the size, which the even inputs give, are the sum and
/// the difference of two of the full size each; what the odd inputs add is the
/// same for both but for its sign. This goes down to four points.
#[inline(always)]
fn pass<const N: usize>(input: &[I16x8; N], used: usize, sums: &mut [I32x8; N]) {
    let tap = |row: usize, i: usize| I16x8::splat(BASIS[row][i]);
    let (step, zero) = (N / 4, I32x8::zero());
    let mut low = [zero; 4];
    {
        let even = |sign: i16| {
            if used > 2 * step {
                zero.add_products(input[0], I16x8::splat(64), input[2 * step], I16x8::splat(64 * sign))
            } else {
                zero.add_product(input[0], I16x8::splat(64))
            }
        };
        let odd = |i: usize| match used {
            _ if used > 3 * step => {
                zero.add_products(input[step], tap(8, i), input[3 * step], tap(24, i))
            }
            _ if used > step => zero.add_product(input[step], tap(8, i)),
            _ => zero,
        };
        let (e, o) = ([even(1), even(-1)], [odd(0), odd(1)]);
        for i in 0..2 {
            low[i] = e[i].add(o[i]);
            low[3 - i] = e[i].sub(o[i]);
        }
    }
    sums[..4].copy_from_slice(&low);
    let mut size = 8;
    while size <= N {
        let (half, step) = (size / 2, N / size);
        // The outputs of half the size, before their places are written.
        let mut even = [zero; 16];
        even[..half].copy_from_slice(&sums[..half]);
        for i in 0..half {
            let mut odd = zero;
            let mut j = step;
            while j < used {
                let row = j * 32 / N;
                if j + 2 * step < used {
                    let next = row + 64 / size;
                    odd = odd.add_products(input[j], tap(row, i), input[j + 2 * step], tap(next, i));
                } else {
                    odd = odd.add_product(input[j], tap(row, i));
                }
                j += 4 * step;
            }
            sums[i] = even[i].add(odd);
            sums[size - 1 - i] = even[i].sub(odd);
        }
        size *= 2;
    }
}

/// Both passes of an `N` point inverse DCT.
#[inline(always)]
fn butterflies<R: Residual, const N: usize>(block: &Coefficients, shift: u32, out: &mut R) {
    let &Coefficients { ref levels, columns, rows, .. } = block;
    // The result of the first pass, transposed.
    let mut between = [[0i16; N]; N];
    let zero = I16x8::splat(0);
    let load = |from: &[i16], at: usize| {
        I16x8::load(from[at..at + 8].try_into().expect("the length is constant"))
    };
    let mut sums = [I32x8::zero(); N];
    for x in (0..columns).step_by(8) {
        let input = std::array::from_fn(|j| if j < rows { load(&levels[..], j * N + x) } else { zero });
        pass::<N>(&input, rows, &mut sums);
        for i in (0..N).step_by(8) {
            let done = I16x8::transpose8(std::array::from_fn(|k| sums[i + k].round_shr_saturate(7)));
            for (k, v) in done.into_iter().enumerate() {
                let to = &mut between[x + k][i..][..8];
                v.store(to.try_into().expect("the length is constant"));
            }
        }
    }
    for y in (0..N).step_by(8) {
        let input = std::array::from_fn(|j| if j < columns { load(&between[j], y) } else { zero });
        pass::<N>(&input, columns, &mut sums);
        for x in (0..N).step_by(8) {
            let done = I16x8::transpose8(std::array::from_fn(|k| sums[x + k].round_shr_saturate(shift)));
            for (k, v) in done.into_iter().enumerate() {
                out.add(x, y + k, v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_random(seed: &mut u64) -> i32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as i32 % 2001) - 1000
    }

    /// The two passes of 8.6.4.2 written out as matrix products.
    fn idct_by_definition(
        coeffs: &[i32],
        n: usize,
        fact: usize,
        bit_depth: u32,
        dst: &mut [i32],
    ) {
        let mut g = vec![0i32; n * n];
        for c in 0..n {
            for i in 0..n {
                let mut sum = 0i32;
                for j in 0..n {
                    let v = coeffs[c + j * n];
                    if v != 0 {
                        sum += DCT32[fact * j][i] as i32 * v;
                    }
                }
                g[c + i * n] = ((sum + 64) >> 7).clamp(-32768, 32767);
            }
        }

        let post_shift = 20 - bit_depth as i32;
        let rnd = 1i32 << (post_shift - 1);

        // Horizontal pass, 20 - bit depth right shift.
        for y in 0..n {
            for i in 0..n {
                let mut sum = 0i32;
                for j in 0..n {
                    let v = g[y * n + j];
                    if v != 0 {
                        sum += DCT32[fact * j][i] as i32 * v;
                    }
                }
                dst[y * n + i] += (sum + rnd) >> post_shift;
            }
        }
    }

    #[test]
    fn portable_idct_matches_the_definition() {
        let mut seed = 0x0123_4567_89ab_cdefu64;
        for n in [4usize, 8, 16, 32] {
            // Every extent of the nonzero corner, and extreme coefficients.
            for corner in 0..=n {
                for scale in [1, 40] {
                    let mut coeffs = vec![0i32; n * n];
                    for y in 0..corner {
                        for x in 0..corner.div_ceil(1 + corner % 3) {
                            coeffs[y * n + x] =
                                (pseudo_random(&mut seed) * scale).clamp(-32768, 32767);
                        }
                    }
                    let fact = 32 / n;
                    for bit_depth in [8, 10] {
                        let (mut want, mut got) = (vec![7i32; n * n], vec![7i32; n * n]);
                        idct_by_definition(&coeffs, n, fact, bit_depth, &mut want);
                        idct_add(&coeffs, n, bit_depth, &mut got);
                        // Residuals have 16 bits here. What is beyond them is
                        // beyond any sample.
                        let same = |(&got, &want): (&i32, &i32)| got - 7 == (want - 7).clamp(-32768, 32767);
                        let all = got.iter().zip(&want).all(same);
                        assert!(all, "n {n} corner {corner} scale {scale} depth {bit_depth}");
                    }
                }
            }
        }
    }

    #[test]
    fn residuals_are_added_to_the_picture() {
        let mut seed = 0x0123_4567_89ab_cdefu64;
        for (n, kind) in [(4, Kind::Dst), (4, Kind::Dct), (8, Kind::Dct), (32, Kind::Dct)] {
            for round in 0..200 {
                let (columns, rows) = (1 + round % n, 1 + round / 3 % n);
                let mut levels = [0; 1024];
                for i in 0..rows * n {
                    if i % n < columns {
                        levels[i] = (pseudo_random(&mut seed) * 9) as i16;
                    }
                }
                let mut res = vec![0; n * n];
                let mut copy = levels;
                let block = Coefficients { levels: &mut copy, n, columns, rows };
                add_to_residual(block, kind, 8, &mut res);
                let stride = n + 5;
                let before: Vec<u8> = (0..stride * n).map(|i| (i * 37) as u8).collect();
                let mut after = before.clone();
                let block = Coefficients { levels: &mut levels, n, columns, rows };
                add_to_picture(block, kind, 8, &mut after, stride);
                assert!(levels.iter().all(|&v| v == 0), "left for the next block");
                for (i, (&new, &old)) in after.iter().zip(&before).enumerate() {
                    let (x, y) = (i % stride, i / stride);
                    let r = if x < n { res[y * n + x] } else { 0 };
                    assert_eq!(new as i32, (old as i32 + r).clamp(0, 255), "{n} {kind:?}");
                }
            }
        }
    }

    #[test]
    fn dst_matches_the_definition() {
        let mut seed = 99;
        for _ in 0..200 {
            let mut levels = [0i16; 1024];
            levels[..16].iter_mut().for_each(|v| *v = (pseudo_random(&mut seed) * 30) as i16);
            let product = |c: &[i32], shift: i32| -> Vec<i32> {
                // Transposed, so that doing it twice restores the order.
                let sum = |x: usize, i: usize| -> i32 {
                    (0..4).map(|j| DST4[j][i] as i32 * c[j * 4 + x]).sum()
                };
                (0..16)
                    .map(|k| (sum(k / 4, k % 4) + (1 << (shift - 1))) >> shift)
                    .map(|v| v.clamp(-32768, 32767))
                    .collect()
            };
            let c: Vec<i32> = levels[..16].iter().map(|&v| v as i32).collect();
            let want = product(&product(&c, 7), 12);
            let mut got = vec![0; 16];
            let block = Coefficients { levels: &mut levels, n: 4, columns: 4, rows: 4 };
            add_to_residual(block, Kind::Dst, 8, &mut got);
            assert_eq!(got, want);
        }
    }

    /// The scaling factor enters the inverse quantisation exactly as the
    /// levelScale lookup and rounding shift of clause 8.6.3 prescribe.
    #[test]
    fn dequantize_applies_the_scaling_factor() {
        for &(qp, bd, log2_size, m) in &[
            (0i32, 8u32, 2u32, 32i32),
            (17, 10, 3, 40),
            (-9, 8, 5, 8),
            (51, 10, 4, 16),
        ] {
            let level = 1237i32;
            let shift = (bd + log2_size - 5) as i32;
            let add = 1i64 << (shift - 1);
            let q = qp.div_euclid(6);
            let r = qp.rem_euclid(6) as usize;
            let mut scale = LEVEL_SCALE[r] as i64 * m as i64;
            scale = if q >= 0 { scale << q } else { scale >> (-q) };
            let expected =
                ((level as i64 * scale + add) >> shift).clamp(-32768, 32767) as i32;
            assert_eq!(
                dequantize(level, qp, bd, log2_size, m),
                expected,
                "qp {} bd {} n {} m {}",
                qp,
                bd,
                1 << log2_size,
                m
            );
        }
        // Doubling the factor doubles the result before the shift rounds.
        assert_eq!(
            dequantize(100, 0, 8, 2, 32),
            2 * dequantize(100, 0, 8, 2, 16)
        );
    }
}
