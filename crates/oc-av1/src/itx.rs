//! Inverse transforms (section 7.13) in vectors of eight.
//!
//! The specification computes in 32 bits. A transform is linear, and no value
//! inside of it is more than a small multiple of the sum of the coefficients'
//! magnitudes. If that sum is small, as it is for most blocks of any bit
//! depth, 16-bit lanes cannot overflow or reach a clamp, and give the same
//! result; other blocks use 32-bit lanes. Rows and columns that hold no
//! coefficients are skipped, and transforms whose upper half of inputs is
//! zero leave out the multiplications with those.

use crate::constants::*;
use crate::geom::{tx_h_log2, tx_w_log2};
use crate::simd::{part, with_avx2, I16x8, Pixel, U8x16};
use crate::tables::COS128_LOOKUP;
use crate::view::ViewMut;

/// Side of the largest block of coefficients.
const SIDE: usize = 32;

/// The dequantised coefficients of one block: that of row `i` and column `j`
/// at `j * SIDE + i`. All zero between blocks.
pub type Coefs = [i32; SIDE * SIDE];

pub struct Scratch {
    pub coefs: Box<Coefs>,
    /// Between the row and the column transforms: groups of eight columns.
    narrow: Box<Middle<I16x8>>,
    wide: Box<Middle<Wide>>,
}

/// What a transform works on.
pub struct Middle<V> {
    rows: [[V; 8]; 64],
    /// The values that are transformed. They are here since clearing them for
    /// each block takes longer than some transforms.
    t: [V; 64],
}

impl<V: Lanes> Default for Middle<V> {
    fn default() -> Self {
        Middle {
            rows: [[V::zero(); 8]; 64],
            t: [V::zero(); 64],
        }
    }
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch {
            coefs: Box::new([0; SIDE * SIDE]),
            narrow: Default::default(),
            wide: Default::default(),
        }
    }
}

/// What is known of a block of coefficients.
#[derive(Clone, Copy)]
pub struct Block {
    pub size: usize,
    /// The transform type.
    pub kind: usize,
    /// Rows and columns that hold every coefficient that is not zero.
    pub rows: usize,
    pub cols: usize,
    /// Sum of the magnitudes, saturated.
    pub sum: u32,
}

/// Eight lanes with the operations of section 7.13.2. `max` is the largest
/// value of the clamping range `r`.
pub trait Lanes: Copy {
    fn zero() -> Self;
    fn load(from: &[i32; 8]) -> Self;
    fn add(self, o: Self, max: i32) -> Self;
    fn sub(self, o: Self, max: i32) -> Self;
    fn negate(self) -> Self;
    /// `Round2(self * a + o * b, 12)`.
    fn rotate(self, o: Self, a: i32, b: i32) -> Self;
    /// `Round2(self * a, 12)`.
    fn scale(self, a: i32) -> Self;
    /// `Round2` of four products, by 12 bits.
    fn products(v: [Self; 4], by: [i32; 4]) -> Self;
    fn round_shr(self, n: u32) -> Self;
    fn clamp(self, max: i32) -> Self;
    fn transpose(v: &mut [Self; 8]);
    /// `Round2(self, 4)` as 16 bits, saturated.
    fn residual(self) -> I16x8;
}

impl Lanes for I16x8 {
    #[inline(always)]
    fn zero() -> Self {
        I16x8::splat(0)
    }

    #[inline(always)]
    fn load(from: &[i32; 8]) -> Self {
        I16x8::from_i32(from)
    }

    #[inline(always)]
    fn add(self, o: Self, _: i32) -> Self {
        I16x8::add(self, o)
    }

    #[inline(always)]
    fn sub(self, o: Self, _: i32) -> Self {
        I16x8::sub(self, o)
    }

    #[inline(always)]
    fn negate(self) -> Self {
        I16x8::splat(0).sub(self)
    }

    #[inline(always)]
    fn rotate(self, o: Self, a: i32, b: i32) -> Self {
        I16x8::rotate(self, o, a as i16, b as i16)
    }

    #[inline(always)]
    fn scale(self, a: i32) -> Self {
        I16x8::scale(self, a as i16)
    }

    #[inline(always)]
    fn products(v: [Self; 4], by: [i32; 4]) -> Self {
        use crate::simd::I32x8;
        let sum = I32x8::splat(1 << 11).add_products(v[0], by[0] as i16, v[1], by[1] as i16);
        sum.add_products(v[2], by[2] as i16, v[3], by[3] as i16)
            .shr_narrow(12)
    }

    #[inline(always)]
    fn round_shr(self, n: u32) -> Self {
        I16x8::round_shr(self, n)
    }

    #[inline(always)]
    fn clamp(self, _: i32) -> Self {
        self
    }

    #[inline(always)]
    fn transpose(v: &mut [Self; 8]) {
        I16x8::transpose(v)
    }

    #[inline(always)]
    fn residual(self) -> I16x8 {
        self.round_shr(4)
    }
}

/// 32-bit lanes, left to the compiler to vectorise.
#[derive(Clone, Copy)]
pub struct Wide([i32; 8]);

impl Lanes for Wide {
    #[inline(always)]
    fn zero() -> Self {
        Wide([0; 8])
    }

    #[inline(always)]
    fn load(from: &[i32; 8]) -> Self {
        Wide(*from)
    }

    #[inline(always)]
    fn add(self, o: Self, max: i32) -> Self {
        Wide(std::array::from_fn(|i| {
            (self.0[i] + o.0[i]).max(-max - 1).min(max)
        }))
    }

    #[inline(always)]
    fn sub(self, o: Self, max: i32) -> Self {
        Wide(std::array::from_fn(|i| {
            (self.0[i] - o.0[i]).max(-max - 1).min(max)
        }))
    }

    #[inline(always)]
    fn negate(self) -> Self {
        Wide(self.0.map(|v| -v))
    }

    // Streams that break the rules can leave the 32 bits; they wrap.
    #[inline(always)]
    fn rotate(self, o: Self, a: i32, b: i32) -> Self {
        let sum = |i: usize| {
            self.0[i]
                .wrapping_mul(a)
                .wrapping_add(o.0[i].wrapping_mul(b))
        };
        Wide(std::array::from_fn(|i| sum(i).wrapping_add(1 << 11) >> 12))
    }

    #[inline(always)]
    fn scale(self, a: i32) -> Self {
        Wide(
            self.0
                .map(|v| v.wrapping_mul(a).wrapping_add(1 << 11) >> 12),
        )
    }

    #[inline(always)]
    fn products(v: [Self; 4], by: [i32; 4]) -> Self {
        Wide(std::array::from_fn(|i| {
            let sum = (0..4).fold(1i32 << 11, |sum, k| {
                sum.wrapping_add(v[k].0[i].wrapping_mul(by[k]))
            });
            sum >> 12
        }))
    }

    #[inline(always)]
    fn round_shr(self, n: u32) -> Self {
        Wide(self.0.map(|v| (v + ((1 << n) >> 1)) >> n))
    }

    #[inline(always)]
    fn clamp(self, max: i32) -> Self {
        Wide(self.0.map(|v| v.max(-max - 1).min(max)))
    }

    #[inline(always)]
    fn transpose(v: &mut [Self; 8]) {
        let from = *v;
        *v = std::array::from_fn(|i| Wide(std::array::from_fn(|j| from[j].0[i])));
    }

    #[inline(always)]
    fn residual(self) -> I16x8 {
        // Within 32 bits, larger values are no different to the final clip.
        I16x8::from_i32(&self.round_shr(4).0)
    }
}

const fn cos128(angle: i32) -> i32 {
    let a = (angle & 255) as usize;
    match a {
        0..=64 => COS128_LOOKUP[a],
        65..=128 => -COS128_LOOKUP[128 - a],
        129..=192 => -COS128_LOOKUP[a - 128],
        _ => COS128_LOOKUP[256 - a],
    }
}

/// Values for an angle that are known when compiling.
struct Angle<const ANGLE: i32>;

impl<const ANGLE: i32> Angle<ANGLE> {
    /// `cos128` and `sin128`.
    const COS_SIN: (i32, i32) = (cos128(ANGLE), cos128(ANGLE - 64));
}

/// `brev(bits, x)`.
const fn reverse(bits: u32, x: usize) -> usize {
    x.reverse_bits() >> (usize::BITS - bits)
}

/// The butterfly rotation `B(a, b, ANGLE, 0)`.
#[inline(always)]
fn turn<V: Lanes, const ANGLE: i32>(t: &mut [V; 64], a: usize, b: usize) {
    let (cos, sin) = Angle::<ANGLE>::COS_SIN;
    let (x, y) = (t[a], t[b]);
    t[a] = x.rotate(y, cos, -sin);
    t[b] = x.rotate(y, sin, cos);
}

/// `B(a, b, ANGLE, 1)`, which exchanges the results.
#[inline(always)]
fn turn_flip<V: Lanes, const ANGLE: i32>(t: &mut [V; 64], a: usize, b: usize) {
    let (cos, sin) = Angle::<ANGLE>::COS_SIN;
    let (x, y) = (t[a], t[b]);
    t[b] = x.rotate(y, cos, -sin);
    t[a] = x.rotate(y, sin, cos);
}

/// The first rotation of inputs `k` and `n - k`. If only the lower half of
/// the inputs can be nonzero (`LOW`), one of the two is zero: the second one
/// if `first`.
#[inline(always)]
fn turn_input<V: Lanes, const LOW: bool, const ANGLE: i32>(
    t: &mut [V; 64],
    a: usize,
    b: usize,
    first: bool,
) {
    if !LOW {
        return turn::<V, ANGLE>(t, a, b);
    }
    let (cos, sin) = Angle::<ANGLE>::COS_SIN;
    if first {
        (t[a], t[b]) = (t[a].scale(cos), t[a].scale(sin));
    } else {
        (t[a], t[b]) = (t[b].scale(-sin), t[b].scale(cos));
    }
}

/// The Hadamard rotation `H(a, b, 0)`: sum to `a`, difference to `b`.
#[inline(always)]
fn sums<V: Lanes>(t: &mut [V; 64], a: usize, b: usize, max: i32) {
    (t[a], t[b]) = (t[a].add(t[b], max), t[a].sub(t[b], max));
}

/// `H` on the pairs of a run of `n` from the outside in.
#[inline(always)]
fn fold<V: Lanes>(t: &mut [V; 64], from: usize, n: usize, max: i32) {
    for i in 0..n / 2 {
        sums(t, from + i, from + n - 1 - i, max);
    }
}

/// The same with sum and difference exchanged (`H(a, b, 1)`).
#[inline(always)]
fn fold_flip<V: Lanes>(t: &mut [V; 64], from: usize, n: usize, max: i32) {
    for i in 0..n / 2 {
        sums(t, from + n - 1 - i, from + i, max);
    }
}

/// Inverse DCT process (section 7.13.2.3). In the bit-reversed order of the
/// specification, a transform is one of half the size on the lower half of
/// the array, something on the upper half, and a fold of both.
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
fn dct<V: Lanes, const LOW: bool>(t: &mut [V; 64], log2: u32, max: i32) {
    let n = 1usize << log2;
    for i in 0..n {
        let j = reverse(log2, i) & 63;
        if i < j {
            t.swap(i, j);
        }
    }
    // The upper input of the smallest rotation, that of input 0 and n / 2.
    let (x, y) = (t[0], t[1]);
    let (cos, _) = Angle::<32>::COS_SIN;
    (t[0], t[1]) = if LOW {
        (x.scale(cos), x.scale(cos))
    } else {
        (x.rotate(y, cos, cos), x.rotate(y, cos, -cos))
    };
    turn_input::<V, LOW, 48>(t, 2, 3, true);
    fold(t, 0, 4, max);
    if n >= 8 {
        turn_input::<V, LOW, 56>(t, 4, 7, true);
        turn_input::<V, LOW, 24>(t, 5, 6, false);
        fold(t, 4, 2, max);
        fold_flip(t, 6, 2, max);
        turn_flip::<V, 32>(t, 6, 5);
        fold(t, 0, 8, max);
    }
    if n >= 16 {
        dct_upper_16::<V, LOW>(t, max);
        fold(t, 0, 16, max);
    }
    if n >= 32 {
        dct_upper_32::<V, LOW>(t, max);
        fold(t, 0, 32, max);
    }
    if n == 64 {
        dct_upper_64::<V, LOW>(t, max);
        fold(t, 0, 64, max);
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
fn dct_upper_16<V: Lanes, const LOW: bool>(t: &mut [V; 64], max: i32) {
    turn_input::<V, LOW, 60>(t, 8, 15, true);
    turn_input::<V, LOW, 28>(t, 9, 14, false);
    turn_input::<V, LOW, 44>(t, 10, 13, true);
    turn_input::<V, LOW, 12>(t, 11, 12, false);
    fold(t, 8, 2, max);
    fold_flip(t, 10, 2, max);
    fold(t, 12, 2, max);
    fold_flip(t, 14, 2, max);
    turn_flip::<V, 48>(t, 14, 9);
    turn_flip::<V, 112>(t, 13, 10);
    fold(t, 8, 4, max);
    fold_flip(t, 12, 4, max);
    turn_flip::<V, 32>(t, 13, 10);
    turn_flip::<V, 32>(t, 12, 11);
}

#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
fn dct_upper_32<V: Lanes, const LOW: bool>(t: &mut [V; 64], max: i32) {
    turn_input::<V, LOW, 62>(t, 16, 31, true);
    turn_input::<V, LOW, 30>(t, 17, 30, false);
    turn_input::<V, LOW, 46>(t, 18, 29, true);
    turn_input::<V, LOW, 14>(t, 19, 28, false);
    turn_input::<V, LOW, 54>(t, 20, 27, true);
    turn_input::<V, LOW, 22>(t, 21, 26, false);
    turn_input::<V, LOW, 38>(t, 22, 25, true);
    turn_input::<V, LOW, 6>(t, 23, 24, false);
    for i in 0..4 {
        fold(t, 16 + 4 * i, 2, max);
        fold_flip(t, 18 + 4 * i, 2, max);
    }
    turn_flip::<V, 56>(t, 30, 17);
    turn_flip::<V, 120>(t, 29, 18);
    turn_flip::<V, 24>(t, 26, 21);
    turn_flip::<V, 88>(t, 25, 22);
    fold(t, 16, 4, max);
    fold_flip(t, 20, 4, max);
    fold(t, 24, 4, max);
    fold_flip(t, 28, 4, max);
    turn_flip::<V, 48>(t, 29, 18);
    turn_flip::<V, 48>(t, 28, 19);
    turn_flip::<V, 112>(t, 27, 20);
    turn_flip::<V, 112>(t, 26, 21);
    fold(t, 16, 8, max);
    fold_flip(t, 24, 8, max);
    turn_flip::<V, 32>(t, 27, 20);
    turn_flip::<V, 32>(t, 26, 21);
    turn_flip::<V, 32>(t, 25, 22);
    turn_flip::<V, 32>(t, 24, 23);
}

#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
fn dct_upper_64<V: Lanes, const LOW: bool>(t: &mut [V; 64], max: i32) {
    turn_input::<V, LOW, 63>(t, 32, 63, true);
    turn_input::<V, LOW, 31>(t, 33, 62, false);
    turn_input::<V, LOW, 47>(t, 34, 61, true);
    turn_input::<V, LOW, 15>(t, 35, 60, false);
    turn_input::<V, LOW, 55>(t, 36, 59, true);
    turn_input::<V, LOW, 23>(t, 37, 58, false);
    turn_input::<V, LOW, 39>(t, 38, 57, true);
    turn_input::<V, LOW, 7>(t, 39, 56, false);
    turn_input::<V, LOW, 59>(t, 40, 55, true);
    turn_input::<V, LOW, 27>(t, 41, 54, false);
    turn_input::<V, LOW, 43>(t, 42, 53, true);
    turn_input::<V, LOW, 11>(t, 43, 52, false);
    turn_input::<V, LOW, 51>(t, 44, 51, true);
    turn_input::<V, LOW, 19>(t, 45, 50, false);
    turn_input::<V, LOW, 35>(t, 46, 49, true);
    turn_input::<V, LOW, 3>(t, 47, 48, false);
    for i in 0..8 {
        fold(t, 32 + 4 * i, 2, max);
        fold_flip(t, 34 + 4 * i, 2, max);
    }
    turn_flip::<V, 60>(t, 62, 33);
    turn_flip::<V, 124>(t, 61, 34);
    turn_flip::<V, 28>(t, 58, 37);
    turn_flip::<V, 92>(t, 57, 38);
    turn_flip::<V, 44>(t, 54, 41);
    turn_flip::<V, 108>(t, 53, 42);
    turn_flip::<V, 12>(t, 50, 45);
    turn_flip::<V, 76>(t, 49, 46);
    for i in 0..4 {
        fold(t, 32 + 8 * i, 4, max);
        fold_flip(t, 36 + 8 * i, 4, max);
    }
    turn_flip::<V, 56>(t, 61, 34);
    turn_flip::<V, 56>(t, 60, 35);
    turn_flip::<V, 120>(t, 59, 36);
    turn_flip::<V, 120>(t, 58, 37);
    turn_flip::<V, 24>(t, 53, 42);
    turn_flip::<V, 24>(t, 52, 43);
    turn_flip::<V, 88>(t, 51, 44);
    turn_flip::<V, 88>(t, 50, 45);
    fold(t, 32, 8, max);
    fold_flip(t, 40, 8, max);
    fold(t, 48, 8, max);
    fold_flip(t, 56, 8, max);
    for i in 0..4 {
        turn_flip::<V, 48>(t, 59 - i, 36 + i);
    }
    for i in 4..8 {
        turn_flip::<V, 112>(t, 59 - i, 36 + i);
    }
    fold(t, 32, 16, max);
    fold_flip(t, 48, 16, max);
    for i in 0..8 {
        turn_flip::<V, 32>(t, 55 - i, 40 + i);
    }
}

const SINPI: [i32; 4] = [1321, 2482, 3344, 3803];

/// Inverse ADST4 process (section 7.13.2.6), with its sums written out.
#[inline(always)]
fn adst4<V: Lanes>(t: &mut [V; 64]) {
    let [s1, s2, s3, s4] = SINPI;
    let v = [t[0], t[1], t[2], t[3]];
    t[0] = V::products(v, [s1, s3, s4, s2]);
    t[1] = V::products(v, [s2, s3, -s1, -s4]);
    t[2] = V::products(v, [s3, 0, -s3, s3]);
    t[3] = V::products(v, [s4, -s3, s2, -s1]);
}

/// Inverse ADST8 process (section 7.13.2.7).
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
fn adst8<V: Lanes>(t: &mut [V; 64], max: i32) {
    let v: [V; 8] = *part(t, 0);
    for i in 0..4 {
        (t[2 * i], t[2 * i + 1]) = (v[7 - 2 * i], v[2 * i]);
    }
    turn_flip::<V, 60>(t, 0, 1);
    turn_flip::<V, 44>(t, 2, 3);
    turn_flip::<V, 28>(t, 4, 5);
    turn_flip::<V, 12>(t, 6, 7);
    for i in 0..4 {
        sums(t, i, 4 + i, max);
    }
    turn_flip::<V, 48>(t, 4, 5);
    turn_flip::<V, 16>(t, 7, 6);
    for i in [0, 1, 4, 5] {
        sums(t, i, 2 + i, max);
    }
    turn_flip::<V, 32>(t, 2, 3);
    turn_flip::<V, 32>(t, 6, 7);
    let v: [V; 8] = *part(t, 0);
    t[0] = v[0];
    t[1] = v[4].negate();
    t[2] = v[6];
    t[3] = v[2].negate();
    t[4] = v[3];
    t[5] = v[7].negate();
    t[6] = v[5];
    t[7] = v[1].negate();
}

/// Inverse ADST16 process (section 7.13.2.8).
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
fn adst16<V: Lanes>(t: &mut [V; 64], max: i32) {
    let v: [V; 16] = *part(t, 0);
    for i in 0..8 {
        (t[2 * i], t[2 * i + 1]) = (v[15 - 2 * i], v[2 * i]);
    }
    turn_flip::<V, 62>(t, 0, 1);
    turn_flip::<V, 54>(t, 2, 3);
    turn_flip::<V, 46>(t, 4, 5);
    turn_flip::<V, 38>(t, 6, 7);
    turn_flip::<V, 30>(t, 8, 9);
    turn_flip::<V, 22>(t, 10, 11);
    turn_flip::<V, 14>(t, 12, 13);
    turn_flip::<V, 6>(t, 14, 15);
    for i in 0..8 {
        sums(t, i, 8 + i, max);
    }
    turn_flip::<V, 56>(t, 8, 9);
    turn_flip::<V, 8>(t, 13, 12);
    turn_flip::<V, 24>(t, 10, 11);
    turn_flip::<V, 40>(t, 15, 14);
    for i in [0, 1, 2, 3, 8, 9, 10, 11] {
        sums(t, i, 4 + i, max);
    }
    for i in [4, 12] {
        turn_flip::<V, 48>(t, i, i + 1);
        turn_flip::<V, 16>(t, i + 3, i + 2);
    }
    for i in [0, 1, 4, 5, 8, 9, 12, 13] {
        sums(t, i, 2 + i, max);
    }
    for i in [2, 6, 10, 14] {
        turn_flip::<V, 32>(t, i, i + 1);
    }
    let v: [V; 16] = *part(t, 0);
    const ORDER: [usize; 16] = [0, 8, 12, 4, 6, 14, 10, 2, 3, 11, 15, 7, 5, 13, 9, 1];
    for i in 0..8 {
        t[2 * i] = v[ORDER[2 * i]];
        t[2 * i + 1] = v[ORDER[2 * i + 1]].negate();
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Dct,
    Adst,
    Identity,
}

/// The row and the column transform of a type, and whether each is flipped.
fn kinds(kind: usize) -> [(Kind, bool); 2] {
    use Kind::*;
    let row = match kind {
        DCT_DCT | ADST_DCT | FLIPADST_DCT | H_DCT => (Dct, false),
        DCT_ADST | ADST_ADST | FLIPADST_ADST | H_ADST => (Adst, false),
        DCT_FLIPADST | FLIPADST_FLIPADST | ADST_FLIPADST | H_FLIPADST => (Adst, true),
        _ => (Identity, false),
    };
    let col = match kind {
        DCT_DCT | DCT_ADST | DCT_FLIPADST | V_DCT => (Dct, false),
        ADST_DCT | ADST_ADST | ADST_FLIPADST | V_ADST => (Adst, false),
        FLIPADST_DCT | FLIPADST_FLIPADST | FLIPADST_ADST | V_FLIPADST => (Adst, true),
        _ => (Identity, false),
    };
    [row, col]
}

/// Runs `f` on a copy of the first `N` values. As nothing but `f` uses the
/// copy, and only with constant indices, it stays in registers if it is small.
#[inline(always)]
fn within<V: Lanes, const N: usize>(t: &mut [V; 64], f: impl FnOnce(&mut [V; 64])) {
    let mut copy = [V::zero(); 64];
    copy[..N].copy_from_slice(&t[..N]);
    f(&mut copy);
    t[..N].copy_from_slice(&copy[..N]);
}

/// One transform of `1 << log2` values, of which those from `used` on are 0.
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline(never))]
fn run<V: Lanes>(t: &mut [V; 64], kind: Kind, log2: u32, used: usize, max: i32) {
    let low = used <= 1 << (log2 - 1);
    match (kind, log2) {
        (Kind::Dct, 2) => within::<V, 4>(t, |t| dct::<V, false>(t, 2, max)),
        (Kind::Dct, 3) if low => within::<V, 8>(t, |t| dct::<V, true>(t, 3, max)),
        (Kind::Dct, 3) => within::<V, 8>(t, |t| dct::<V, false>(t, 3, max)),
        (Kind::Dct, 4) if low => dct::<V, true>(t, 4, max),
        (Kind::Dct, 4) => dct::<V, false>(t, 4, max),
        (Kind::Dct, 5) if low => dct::<V, true>(t, 5, max),
        (Kind::Dct, 5) => dct::<V, false>(t, 5, max),
        // Coefficients past the 32nd are never coded.
        (Kind::Dct, _) => dct::<V, true>(t, 6, max),
        (Kind::Adst, 2) => within::<V, 4>(t, |t| adst4(t)),
        (Kind::Adst, 3) => within::<V, 8>(t, |t| adst8(t, max)),
        (Kind::Adst, _) => adst16(t, max),
        (Kind::Identity, 2) => t[..4].iter_mut().for_each(|v| *v = v.scale(5793)),
        (Kind::Identity, 3) => t[..8].iter_mut().for_each(|v| *v = v.scale(8192)),
        (Kind::Identity, 4) => t[..16].iter_mut().for_each(|v| *v = v.scale(11586)),
        (Kind::Identity, _) => t[..32].iter_mut().for_each(|v| *v = v.scale(16384)),
    }
}

/// `Transform_Row_Shift`.
const ROW_SHIFT: [u32; TX_SIZES_ALL] = [0, 1, 2, 2, 2, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2];

/// Adds the inverse transform of `scratch.coefs` to the samples and clears
/// the coefficients.
pub fn add<P: Pixel>(
    scratch: &mut Scratch,
    block: Block,
    lossless: bool,
    bit_depth: u32,
    dst: &mut [P],
    stride: usize,
) {
    let Scratch {
        coefs,
        narrow,
        wide,
    } = scratch;
    let [(row, _), (col, _)] = kinds(block.kind);
    let limit =
        narrow_limit(row, tx_w_log2(block.size)).min(narrow_limit(col, tx_h_log2(block.size)));
    if lossless {
        add_wht(coefs, bit_depth, dst, stride);
    } else if block.sum < limit {
        if block.kind == DCT_DCT && block.rows == 1 && block.cols == 1 {
            add_dc(coefs[0], block.size, bit_depth, dst, stride);
        } else {
            add_narrow(coefs, narrow, block, bit_depth, dst, stride);
        }
    } else {
        add_wide(coefs, wide, block, bit_depth, dst, stride);
    }
    for col in coefs.chunks_exact_mut(SIDE).take(block.cols) {
        // Eight at a time, which takes less than a call for the right number.
        for eight in col.chunks_exact_mut(8).take(block.rows.div_ceil(8)) {
            eight.copy_from_slice(&[0; 8]);
        }
    }
}

/// Sums of magnitudes below this leave 16 bits enough room in a transform.
/// Outputs of a DCT or ADST are no larger than the sum, and what is inside no
/// larger than the sum times the square root of two. Identity transforms
/// scale by 1.4, 2, 2.8 and 4. A little is left for rounding.
fn narrow_limit(kind: Kind, log2: usize) -> u32 {
    match (kind, log2) {
        // The one that scales by 1.4 does so twice in a 4x4 block.
        (Kind::Identity, 2 | 3) => 16_000,
        (Kind::Identity, 4) => 11_400,
        (Kind::Identity, 5) => 8_000,
        _ => 22_900,
    }
}

with_avx2! {
    pub fn add_narrow<P: Pixel> / narrow_body / narrow_avx2 (
        coefs: &Coefs,
        middle: &mut Middle<I16x8>,
        block: Block,
        bit_depth: u32,
        dst: &mut [P],
        stride: usize,
    )
}

#[inline(always)]
fn narrow_body<P: Pixel>(
    coefs: &Coefs,
    middle: &mut Middle<I16x8>,
    block: Block,
    bit_depth: u32,
    dst: &mut [P],
    stride: usize,
) {
    transform(coefs, middle, block, bit_depth, dst, stride)
}

with_avx2! {
    pub fn add_wide<P: Pixel> / wide_body / wide_avx2 (
        coefs: &Coefs,
        middle: &mut Middle<Wide>,
        block: Block,
        bit_depth: u32,
        dst: &mut [P],
        stride: usize,
    )
}

#[inline(always)]
fn wide_body<P: Pixel>(
    coefs: &Coefs,
    middle: &mut Middle<Wide>,
    block: Block,
    bit_depth: u32,
    dst: &mut [P],
    stride: usize,
) {
    transform(coefs, middle, block, bit_depth, dst, stride)
}

/// 2D inverse transform process (section 7.13.3) and the addition to the
/// prediction.
#[inline(always)]
fn transform<P: Pixel, V: Lanes>(
    coefs: &Coefs,
    middle: &mut Middle<V>,
    block: Block,
    bit_depth: u32,
    dst: &mut [P],
    stride: usize,
) {
    let (log2_w, log2_h) = (tx_w_log2(block.size) as u32, tx_h_log2(block.size) as u32);
    let (w, h) = (1usize << log2_w, 1usize << log2_h);
    let [(row_kind, flip_x), (col_kind, flip_y)] = kinds(block.kind);
    let row_max = (1 << (bit_depth + 7)) - 1;
    let col_max = (1 << ((bit_depth + 6).max(16) - 1)) - 1;
    let row_shift = ROW_SHIFT[block.size];
    let rectangular = log2_w.abs_diff(log2_h) == 1;
    let Middle { rows: middle, t } = middle;
    for first in (0..block.rows).step_by(8) {
        for (j, v) in t[..w].iter_mut().enumerate() {
            *v = V::zero();
            if j < block.cols {
                let at = j * SIDE + first;
                *v = V::load(coefs[at..at + 8].try_into().expect("eight rows"));
                if rectangular {
                    *v = v.scale(2896);
                }
            }
        }
        run(t, row_kind, log2_w, block.cols, row_max);
        for g in 0..w.div_ceil(8) {
            let mut tile: [V; 8] = std::array::from_fn(|k| {
                let j = g * 8 + k;
                if j >= w {
                    return V::zero();
                }
                let v = t[if flip_x { w - 1 - j } else { j }];
                (if row_shift > 0 {
                    v.round_shr(row_shift)
                } else {
                    v
                })
                .clamp(col_max)
            });
            V::transpose(&mut tile);
            for (row, v) in middle[first..first + 8].iter_mut().zip(tile) {
                row[g] = v;
            }
        }
    }
    let max = ((1 << bit_depth) - 1) as i16;
    let mut dst = ViewMut::new(dst, stride, w, h);
    for g in 0..w.div_ceil(8) {
        for (i, v) in t[..h].iter_mut().enumerate() {
            *v = if i < block.rows {
                middle[i][g]
            } else {
                V::zero()
            };
        }
        run(t, col_kind, log2_h, block.rows, col_max);
        for i in 0..h {
            let v = t[if flip_y { h - 1 - i } else { i }].residual();
            // SAFETY: the view is as large as the block, which is four or a
            // multiple of eight samples wide.
            unsafe {
                if w == 4 {
                    add_four(dst.at(i, 0), v, max);
                } else {
                    let row = dst.at(i, g * 8);
                    P::store(P::load(row).saturating_add(v).clamp(0, max), row);
                }
            }
        }
    }
}

#[inline(always)]
fn add_four<P: Pixel>(row: &mut [P; 4], v: I16x8, max: i16) {
    let [a, b, c, d] = *row;
    let mut eight = [a, b, c, d, a, b, c, d];
    P::store(P::load(&eight).saturating_add(v).clamp(0, max), &mut eight);
    *row = *part(&eight, 0);
}

/// The transform of a block with nothing but the first coefficient, which
/// gives every sample the same value.
fn add_dc<P: Pixel>(coef: i32, size: usize, bit_depth: u32, dst: &mut [P], stride: usize) {
    let scale = |v: i32| (v * 2896 + 2048) >> 12;
    let round = |v: i32, n: u32| (v + ((1 << n) >> 1)) >> n;
    let rectangular = tx_w_log2(size).abs_diff(tx_h_log2(size)) == 1;
    let v = if rectangular { scale(coef) } else { coef };
    let v = round(scale(round(scale(v), ROW_SHIFT[size])), 4) as i16;
    let max = ((1 << bit_depth) - 1) as i16;
    let (w, h) = (1 << tx_w_log2(size), 1 << tx_h_log2(size));
    if w >= 16 {
        if let Some(dst) = P::bytes(dst) {
            return add_to_bytes(ViewMut::new(dst, stride, w, h), v);
        }
    }
    let v = I16x8::splat(v);
    let mut dst = ViewMut::new(dst, stride, w, h);
    for y in 0..h {
        // SAFETY: as in `transform`.
        unsafe {
            if w == 4 {
                add_four(dst.at(y, 0), v, max);
                continue;
            }
            for x in (0..w).step_by(8) {
                let row = dst.at(y, x);
                P::store(P::load(row).saturating_add(v).clamp(0, max), row);
            }
        }
    }
}

/// Adds the same to all bytes of a block, whose width is a multiple of 16.
fn add_to_bytes(mut dst: ViewMut<u8>, v: i16) {
    // More than 255 makes no difference.
    let by = U8x16::splat(v.unsigned_abs().min(255) as u8);
    assert!(dst.w % 16 == 0);
    for y in 0..dst.h {
        for x in (0..dst.w).step_by(16) {
            // SAFETY: inside of the view by the assertion.
            let to = unsafe { dst.at(y, x) };
            let samples = U8x16::load(to);
            let samples = if v < 0 {
                samples.saturating_sub(by)
            } else {
                samples.saturating_add(by)
            };
            samples.store(to);
        }
    }
}

/// The lossless transform (section 7.13.2.10), always 4x4.
fn add_wht<P: Pixel>(coefs: &Coefs, bit_depth: u32, dst: &mut [P], stride: usize) {
    let wht = |v: [i32; 4]| {
        let [mut a, mut c, mut d, mut b] = v;
        a += c;
        d -= b;
        let e = (a - d) >> 1;
        b = e - b;
        c = e - c;
        [a - b, b, c, d + c]
    };
    let rows: [[i32; 4]; 4] =
        std::array::from_fn(|i| wht(std::array::from_fn(|j| coefs[j * SIDE + i] >> 2)));
    for j in 0..4 {
        // The clamp between the passes.
        let max = (1 << ((bit_depth + 6).max(16) - 1)) - 1;
        let col = wht(std::array::from_fn(|i| rows[i][j].clamp(-max - 1, max)));
        for (i, v) in col.into_iter().enumerate() {
            let sample = &mut dst[i * stride + j];
            *sample = P::put((sample.get() + v).clamp(0, (1 << bit_depth) - 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::inv_2d;

    fn random(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        *seed >> 8
    }

    /// Compares with the transcription of the specification.
    fn check(coefs: &[(usize, i32)], size: usize, kind: usize, lossless: bool, bit_depth: u32) {
        let (w, h) = (1 << tx_w_log2(size), 1 << tx_h_log2(size));
        let mut scratch = Scratch::default();
        let mut plain = [[0; 64]; 64];
        let mut block = Block {
            size,
            kind,
            rows: 1,
            cols: 1,
            sum: 0,
        };
        for &(at, v) in coefs {
            let (i, j) = (at / 32, at % 32);
            block.sum += v.unsigned_abs();
            (block.rows, block.cols) = (block.rows.max(i + 1), block.cols.max(j + 1));
            scratch.coefs[j * SIDE + i] = v;
            plain[i][j] = v;
        }
        let mut residual = [[0; 64]; 64];
        inv_2d(size, kind, lossless, bit_depth as u8, &plain, &mut residual);
        let flip_y = matches!(
            kind,
            FLIPADST_DCT | FLIPADST_ADST | V_FLIPADST | FLIPADST_FLIPADST
        );
        let flip_x = matches!(
            kind,
            DCT_FLIPADST | ADST_FLIPADST | H_FLIPADST | FLIPADST_FLIPADST
        );
        let start = 1u16 << (bit_depth - 1);
        let mut out = vec![start; 70 * h];
        add(&mut scratch, block, lossless, bit_depth, &mut out, 70);
        for (at, &got) in out.iter().enumerate() {
            let (y, x) = (at / 70, at % 70);
            let mut want = start as i32;
            if x < w {
                let (y, x) = (
                    if flip_y { h - 1 - y } else { y },
                    if flip_x { w - 1 - x } else { x },
                );
                want = (want + residual[y][x]).clamp(0, (1 << bit_depth) - 1);
            }
            assert_eq!(
                got as i32, want,
                "size {size} kind {kind} depth {bit_depth} at {x},{y}"
            );
        }
        assert!(scratch.coefs.iter().all(|&v| v == 0));
    }

    /// The transform types that a size can have.
    fn allowed(size: usize) -> std::ops::Range<usize> {
        match tx_w_log2(size).max(tx_h_log2(size)) {
            2 | 3 | 4 => 0..16,
            _ => 0..1,
        }
    }

    #[test]
    fn transforms_match_the_specification() {
        let mut seed = 11;
        for size in 0..TX_SIZES_ALL {
            let (w, h) = (
                (1usize << tx_w_log2(size)).min(32),
                (1usize << tx_h_log2(size)).min(32),
            );
            let kinds = allowed(size).chain((w.max(h) == 32).then_some(IDTX));
            for kind in kinds {
                if kind == IDTX && tx_w_log2(size).max(tx_h_log2(size)) == 6 {
                    continue;
                }
                for case in 0..60 {
                    let bit_depth = [8, 10, 12][case % 3];
                    // Few and many coefficients, close to the origin or not,
                    // with sums on both sides of the limit of 16 bits.
                    let count = [1, 3, 40, 200][case / 3 % 4];
                    let (w, h) = if case % 2 == 0 {
                        (w, h)
                    } else {
                        (w.div_ceil(3), h.div_ceil(3))
                    };
                    let size_limit = [60, 900, 7000][case / 12 % 3];
                    let mut coefs = std::collections::BTreeMap::new();
                    for _ in 0..count {
                        let at =
                            (random(&mut seed) as usize % h) * 32 + random(&mut seed) as usize % w;
                        let v = (random(&mut seed) % (2 * size_limit)) as i32 - size_limit as i32;
                        coefs.insert(at, v / count);
                    }
                    let coefs: Vec<(usize, i32)> = coefs.into_iter().collect();
                    check(&coefs, size, kind, false, bit_depth);
                }
            }
        }
    }

    /// The largest coefficient that 16-bit lanes are used for, in every
    /// place. By linearity no sum of smaller ones can go further.
    #[test]
    fn narrow_lanes_have_room_for_their_limit() {
        for size in 0..TX_SIZES_ALL {
            let (w, h) = (
                (1usize << tx_w_log2(size)).min(32),
                (1usize << tx_h_log2(size)).min(32),
            );
            for kind in
                allowed(size).chain((tx_w_log2(size).max(tx_h_log2(size)) == 5).then_some(IDTX))
            {
                let [(row, _), (col, _)] = kinds(kind);
                let limit =
                    narrow_limit(row, tx_w_log2(size)).min(narrow_limit(col, tx_h_log2(size)));
                let v = limit as i32 - 1;
                for at in 0..w * h {
                    for v in [v, -v] {
                        check(&[(at / w * 32 + at % w, v)], size, kind, false, 12);
                    }
                }
            }
        }
    }

    #[test]
    fn lossless_blocks_match_the_specification() {
        let mut seed = 3;
        for _ in 0..200 {
            let coefs: Vec<(usize, i32)> = (0..16)
                .map(|i| (i / 4 * 32 + i % 4, (random(&mut seed) % 2000) as i32 - 1000))
                .collect();
            check(&coefs, TX_4X4, DCT_DCT, true, 8);
        }
    }
}
