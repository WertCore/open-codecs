//! Coefficient scans, scaling (inverse quantisation) and the inverse
//! transforms of H.264 clause 8.5: 4x4 and 8x8 residual blocks
//! (8.5.12, 8.5.13), the Intra_16x16 luma DC transform (8.5.10) and
//! the 4:2:0 chroma DC transform (8.5.11).
//!
//! Coefficient arrays are raster order (row * N + column); the spec's
//! c_ij maps to raster index i * N + j.

/// Inverse zig-zag scan for 4x4 blocks in frame macroblocks (Table 8-13).
pub const ZIGZAG_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Inverse zig-zag scan for 8x8 blocks in frame macroblocks (Table 8-14).
pub const ZIGZAG_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The transforms start with the rows of the coefficient matrix. Stored
/// transposed, a row's coefficients are in four (or eight) registers at the
/// same position, and the first pass runs over all rows at once. These are
/// the scans to transposed positions.
pub const ZIGZAG_4X4_T: [u8; 16] = {
    let mut t = [0; 16];
    let mut k = 0;
    while k < 16 {
        t[k] = (ZIGZAG_4X4[k] % 4 * 4 + ZIGZAG_4X4[k] / 4) as u8;
        k += 1;
    }
    t
};
pub const ZIGZAG_8X8_T: [u8; 64] = {
    let mut t = [0; 64];
    let mut k = 0;
    while k < 64 {
        t[k] = (ZIGZAG_8X8[k] % 8 * 8 + ZIGZAG_8X8[k] / 8) as u8;
        k += 1;
    }
    t
};

/// Default_4x4_Intra / Default_4x4_Inter in scan order (Table 7-3).
pub const DEFAULT_4X4_INTRA: [u8; 16] = [
    6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42,
];
pub const DEFAULT_4X4_INTER: [u8; 16] = [
    10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34,
];

/// Default_8x8_Intra / Default_8x8_Inter in scan order (Table 7-4).
pub const DEFAULT_8X8_INTRA: [u8; 64] = [
    6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23, 23, 23, 23, 23, 23, 25, 25, 25,
    25, 25, 25, 25, 27, 27, 27, 27, 27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31, 31, 31,
    31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
];
pub const DEFAULT_8X8_INTER: [u8; 64] = [
    9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21, 21, 21, 21, 21, 21, 22, 22, 22,
    22, 22, 22, 22, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27, 27,
    27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
];

/// normAdjust4x4 matrix v (8-315): rows m = qP % 6, columns
/// v0 (both even), v1 (both odd), v2 (otherwise).
const V4: [[i32; 3]; 6] = [
    [10, 16, 13],
    [11, 18, 14],
    [13, 20, 16],
    [14, 23, 18],
    [16, 25, 20],
    [18, 29, 23],
];

/// normAdjust8x8 matrix v (8-318).
const V8: [[i32; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

fn norm_adjust4(m: usize, i: usize, j: usize) -> i32 {
    match (i % 2, j % 2) {
        (0, 0) => V4[m][0],
        (1, 1) => V4[m][1],
        _ => V4[m][2],
    }
}

fn norm_adjust8(m: usize, i: usize, j: usize) -> i32 {
    let v = &V8[m];
    if i % 4 == 0 && j % 4 == 0 {
        v[0]
    } else if i % 2 == 1 && j % 2 == 1 {
        v[1]
    } else if i % 4 == 2 && j % 4 == 2 {
        v[2]
    } else if (i % 4 == 0 && j % 2 == 1) || (i % 2 == 1 && j % 4 == 0) {
        v[3]
    } else if (i % 4 == 0 && j % 4 == 2) || (i % 4 == 2 && j % 4 == 0) {
        v[4]
    } else {
        v[5]
    }
}

/// Scaling matrices of the active parameter sets, already expanded to
/// LevelScale4x4 / LevelScale8x8 (8-313, 8-316), transposed like the
/// coefficients.
#[derive(Clone, Debug)]
pub struct LevelScale {
    /// [list 0..6][qP % 6][16]: Intra Y, Cb, Cr, Inter Y, Cb, Cr.
    pub ls4: [[[i32; 16]; 6]; 6],
    /// [list 0..6][qP % 6][64]: Intra Y, Inter Y, Intra Cb, Inter Cb, Intra Cr, Inter Cr.
    pub ls8: [[[i32; 64]; 6]; 6],
}

impl LevelScale {
    /// `lists4` / `lists8` are scaling lists in scan (zig-zag) order.
    pub fn new(lists4: &[[u8; 16]; 6], lists8: &[[u8; 64]; 6]) -> LevelScale {
        let mut ls4 = [[[0i32; 16]; 6]; 6];
        let mut ls8 = [[[0i32; 64]; 6]; 6];
        for l in 0..6 {
            let mut w = [0i32; 16];
            for (k, &pos) in ZIGZAG_4X4_T.iter().enumerate() {
                w[pos as usize] = lists4[l][k] as i32;
            }
            for (m, ls) in ls4[l].iter_mut().enumerate() {
                for (pos, v) in ls.iter_mut().enumerate() {
                    *v = w[pos] * norm_adjust4(m, pos / 4, pos % 4);
                }
            }
            let mut w8 = [0i32; 64];
            for (k, &pos) in ZIGZAG_8X8_T.iter().enumerate() {
                w8[pos as usize] = lists8[l][k] as i32;
            }
            for (m, ls) in ls8[l].iter_mut().enumerate() {
                for (pos, v) in ls.iter_mut().enumerate() {
                    *v = w8[pos] * norm_adjust8(m, pos / 8, pos % 8);
                }
            }
        }
        LevelScale { ls4, ls8 }
    }

    pub fn flat() -> LevelScale {
        LevelScale::new(&[[16; 16]; 6], &[[16; 64]; 6])
    }
}

/// Scaled coefficients of 8-bit video fit 16 bits: 8.5.10 to 8.5.13
/// forbid values outside -2^(7 + bitDepth) to 2^(7 + bitDepth) - 1.
/// Crafted levels can exceed that, so the products wrap and keep their
/// low 16 bits. The result is meaningless then, but the same everywhere.
#[inline]
fn fit(v: i32) -> i32 {
    v as i16 as i32
}

/// Scale one coefficient (8.5.12.1 with `SHIFT` 4, 8.5.13.1 with 6), `per`
/// being qP / 6. The standard shifts left by qP / 6 - SHIFT, or right with
/// rounding if that is negative; shifting left first gives the same.
#[inline(always)]
pub fn scale<const SHIFT: u32>(level: i32, ls: i32, per: u32) -> i16 {
    (level.wrapping_mul(ls << per).wrapping_add(1 << (SHIFT - 1)) >> SHIFT) as i16
}

/// Intra_16x16 luma DC: inverse Hadamard then scaling (8.5.10).
/// `c` holds the DC levels in raster order; on return it holds dcY.
pub fn luma_dc_16x16(c: &mut [i32; 16], ls00: i32, qp: i32) {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let (a, b, cc, d) = (c[i * 4], c[i * 4 + 1], c[i * 4 + 2], c[i * 4 + 3]);
        t[i * 4] = a + b + cc + d;
        t[i * 4 + 1] = a + b - cc - d;
        t[i * 4 + 2] = a - b - cc + d;
        t[i * 4 + 3] = a - b + cc - d;
    }
    for j in 0..4 {
        let (a, b, cc, d) = (t[j], t[4 + j], t[8 + j], t[12 + j]);
        c[j] = a + b + cc + d;
        c[4 + j] = a + b - cc - d;
        c[8 + j] = a - b - cc + d;
        c[12 + j] = a - b + cc - d;
    }
    if qp >= 36 {
        let sh = (qp / 6 - 6) as u32;
        for v in c.iter_mut() {
            *v = fit(v.wrapping_mul(ls00) << sh);
        }
    } else {
        let sh = (6 - qp / 6) as u32;
        let add = 1 << (sh - 1);
        for v in c.iter_mut() {
            *v = fit(v.wrapping_mul(ls00).wrapping_add(add) >> sh);
        }
    }
}

/// 4:2:0 chroma DC: 2x2 transform then scaling (8.5.11, 8-324/8-326).
pub fn chroma_dc_420(c: &mut [i32; 4], ls00: i32, qp: i32) {
    let (a, b, cc, d) = (c[0], c[1], c[2], c[3]);
    let f = [
        a + b + cc + d,
        a - b + cc - d,
        a + b - cc - d,
        a - b - cc + d,
    ];
    let sh = (qp / 6) as u32;
    for k in 0..4 {
        c[k] = fit((f[k].wrapping_mul(ls00) << sh) >> 5);
    }
}

/// Add the residual of a block whose only coefficient is the DC one, `dc`,
/// to `n` x `n` samples at `dst[at]`. Both transforms leave it unchanged.
pub fn dc_add(dc: i16, dst: &mut [u8], at: usize, stride: usize, n: usize) {
    let v = (dc.wrapping_add(32) >> 6) as i32;
    if n == 4 {
        dc_add_n::<4>(v, dst, at, stride)
    } else {
        dc_add_n::<8>(v, dst, at, stride)
    }
}

#[inline(always)]
fn dc_add_n<const N: usize>(v: i32, dst: &mut [u8], at: usize, stride: usize) {
    // One of the two is zero, and saturating bytes vectorise well.
    let (up, down) = (v.clamp(0, 255) as u8, (-v).clamp(0, 255) as u8);
    for y in 0..N {
        let row: &mut [u8; N] = (&mut dst[at + y * stride..][..N])
            .try_into()
            .expect("N samples");
        for p in row {
            *p = p.saturating_add(up).saturating_sub(down);
        }
    }
}

/// Inverse 4x4 transform (8.5.12.2) of the scaled, transposed coefficients
/// `d`, added with the final (x + 32) >> 6 to the samples at `dst[at]`.
/// Clears `d`.
pub fn idct4_add(d: &mut [i16; 16], dst: &mut [u8], at: usize, stride: usize) {
    assert!(at + 3 * stride + 4 <= dst.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the 4x4 samples were bounds-checked above; NEON is a baseline
    // aarch64 feature.
    unsafe {
        neon::idct4(d, dst.as_mut_ptr().add(at), stride);
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as above; SSE2 is a baseline x86_64 feature.
    unsafe {
        sse2::idct4(d, dst.as_mut_ptr().add(at), stride);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    idct4_scalar(d, &mut dst[at..], stride);
    *d = [0; 16];
}

/// Inverse 8x8 transform (8.5.13.2); otherwise like [`idct4_add`].
pub fn idct8_add(d: &mut [i16; 64], dst: &mut [u8], at: usize, stride: usize) {
    assert!(at + 7 * stride + 8 <= dst.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the 8x8 samples were bounds-checked above; NEON is a baseline
    // aarch64 feature.
    unsafe {
        neon::idct8(d, dst.as_mut_ptr().add(at), stride);
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as above; SSE2 is a baseline x86_64 feature.
    unsafe {
        sse2::idct8(d, dst.as_mut_ptr().add(at), stride);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    idct8_scalar(d, &mut dst[at..], stride);
    *d = [0; 64];
}

/// One 4 point transform (8-338 to 8-345). Sums wrap at 16 bits, which
/// conforming streams never reach.
fn pass4(x: [i16; 4]) -> [i16; 4] {
    let e0 = x[0].wrapping_add(x[2]);
    let e1 = x[0].wrapping_sub(x[2]);
    let e2 = (x[1] >> 1).wrapping_sub(x[3]);
    let e3 = x[1].wrapping_add(x[3] >> 1);
    [
        e0.wrapping_add(e3),
        e1.wrapping_add(e2),
        e1.wrapping_sub(e2),
        e0.wrapping_sub(e3),
    ]
}

/// One 8 point transform (8-349 to 8-372), wrapping like [`pass4`].
fn pass8(x: [i16; 8]) -> [i16; 8] {
    let add = i16::wrapping_add;
    let sub = i16::wrapping_sub;
    let e0 = add(x[0], x[4]);
    let e1 = sub(sub(sub(x[5], x[3]), x[7]), x[7] >> 1);
    let e2 = sub(x[0], x[4]);
    let e3 = sub(sub(add(x[1], x[7]), x[3]), x[3] >> 1);
    let e4 = sub(x[2] >> 1, x[6]);
    let e5 = add(add(sub(x[7], x[1]), x[5]), x[5] >> 1);
    let e6 = add(x[2], x[6] >> 1);
    let e7 = add(add(add(x[3], x[5]), x[1]), x[1] >> 1);
    let f0 = add(e0, e6);
    let f1 = add(e1, e7 >> 2);
    let f2 = add(e2, e4);
    let f3 = add(e3, e5 >> 2);
    let f4 = sub(e2, e4);
    let f5 = sub(e3 >> 2, e5);
    let f6 = sub(e0, e6);
    let f7 = sub(e7, e1 >> 2);
    [
        add(f0, f7),
        add(f2, f5),
        add(f4, f3),
        add(f6, f1),
        sub(f6, f1),
        sub(f4, f3),
        sub(f2, f5),
        sub(f0, f7),
    ]
}

/// Both passes for an N x N block, written from the equations: the scalar
/// reference of the kernels, and the code for targets without one.
fn idct_scalar<const N: usize>(
    d: &[i16],
    pass: impl Fn([i16; N]) -> [i16; N],
    dst: &mut [u8],
    stride: usize,
) {
    // t[i][j]: row i of the matrix after the horizontal pass.
    let mut t = [[0i16; N]; N];
    for (i, row) in t.iter_mut().enumerate() {
        *row = pass(std::array::from_fn(|j| d[j * N + i]));
    }
    for x in 0..N {
        let column = pass(std::array::from_fn(|i| t[i][x]));
        for (y, v) in column.into_iter().enumerate() {
            let p = &mut dst[y * stride + x];
            *p = (*p as i32 + (v.wrapping_add(32) >> 6) as i32).clamp(0, 255) as u8;
        }
    }
}

pub fn idct4_scalar(d: &[i16; 16], dst: &mut [u8], stride: usize) {
    idct_scalar::<4>(d, pass4, dst, stride);
}

pub fn idct8_scalar(d: &[i16; 64], dst: &mut [u8], stride: usize) {
    idct_scalar::<8>(d, pass8, dst, stride);
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    /// [`super::pass4`] on four lanes.
    #[inline(always)]
    unsafe fn pass4(x: [int16x4_t; 4]) -> [int16x4_t; 4] {
        unsafe {
            let e0 = vadd_s16(x[0], x[2]);
            let e1 = vsub_s16(x[0], x[2]);
            let e2 = vsub_s16(vshr_n_s16::<1>(x[1]), x[3]);
            let e3 = vsra_n_s16::<1>(x[1], x[3]);
            [
                vadd_s16(e0, e3),
                vadd_s16(e1, e2),
                vsub_s16(e1, e2),
                vsub_s16(e0, e3),
            ]
        }
    }

    /// # Safety
    /// `dst` has 4 readable and writable bytes in each of 4 rows.
    pub unsafe fn idct4(d: &[i16; 16], dst: *mut u8, s: usize) {
        unsafe {
            let x = [0, 4, 8, 12].map(|k| vld1_s16(d.as_ptr().add(k)));
            let t = pass4(x);
            // Rows of the matrix are lanes; make them registers.
            let (a, b) = (vtrn_s16(t[0], t[1]), vtrn_s16(t[2], t[3]));
            let zip = |p: int16x4_t, q: int16x4_t| {
                let r = vtrn_s32(vreinterpret_s32_s16(p), vreinterpret_s32_s16(q));
                (vreinterpret_s16_s32(r.0), vreinterpret_s16_s32(r.1))
            };
            let ((r0, r2), (r1, r3)) = (zip(a.0, b.0), zip(a.1, b.1));
            let r = pass4([r0, r1, r2, r3]);
            let row = |y: usize| dst.add(y * s) as *mut u32;
            let load = |y0: usize, y1: usize| {
                let v = vdup_n_u32(row(y0).read_unaligned());
                vreinterpret_u8_u32(vset_lane_u32::<1>(row(y1).read_unaligned(), v))
            };
            let add = |p: uint8x8_t, lo: int16x4_t, hi: int16x4_t| {
                let v = vrshrq_n_s16_wrapping(vcombine_s16(lo, hi));
                vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(vreinterpretq_u16_s16(v), p)))
            };
            let p01 = vreinterpret_u32_u8(add(load(0, 1), r[0], r[1]));
            let p23 = vreinterpret_u32_u8(add(load(2, 3), r[2], r[3]));
            row(0).write_unaligned(vget_lane_u32::<0>(p01));
            row(1).write_unaligned(vget_lane_u32::<1>(p01));
            row(2).write_unaligned(vget_lane_u32::<0>(p23));
            row(3).write_unaligned(vget_lane_u32::<1>(p23));
        }
    }

    /// (v + 32) >> 6. The sum wraps at 16 bits like the other sums, where
    /// the rounding shift instruction would not.
    #[inline(always)]
    unsafe fn vrshrq_n_s16_wrapping(v: int16x8_t) -> int16x8_t {
        unsafe { vshrq_n_s16::<6>(vaddq_s16(v, vdupq_n_s16(32))) }
    }

    /// [`super::pass8`] on eight lanes.
    #[inline(always)]
    unsafe fn pass8(x: [int16x8_t; 8]) -> [int16x8_t; 8] {
        unsafe {
            let e0 = vaddq_s16(x[0], x[4]);
            let e2 = vsubq_s16(x[0], x[4]);
            let e4 = vsubq_s16(vshrq_n_s16::<1>(x[2]), x[6]);
            let e6 = vsraq_n_s16::<1>(x[2], x[6]);
            let e1 = vsubq_s16(vsubq_s16(x[5], x[3]), vsraq_n_s16::<1>(x[7], x[7]));
            let e3 = vsubq_s16(vaddq_s16(x[1], x[7]), vsraq_n_s16::<1>(x[3], x[3]));
            let e5 = vaddq_s16(vsubq_s16(x[7], x[1]), vsraq_n_s16::<1>(x[5], x[5]));
            let e7 = vaddq_s16(vaddq_s16(x[3], x[5]), vsraq_n_s16::<1>(x[1], x[1]));
            let f0 = vaddq_s16(e0, e6);
            let f6 = vsubq_s16(e0, e6);
            let f2 = vaddq_s16(e2, e4);
            let f4 = vsubq_s16(e2, e4);
            let f1 = vsraq_n_s16::<2>(e1, e7);
            let f7 = vsubq_s16(e7, vshrq_n_s16::<2>(e1));
            let f3 = vsraq_n_s16::<2>(e3, e5);
            let f5 = vsubq_s16(vshrq_n_s16::<2>(e3), e5);
            [
                vaddq_s16(f0, f7),
                vaddq_s16(f2, f5),
                vaddq_s16(f4, f3),
                vaddq_s16(f6, f1),
                vsubq_s16(f6, f1),
                vsubq_s16(f4, f3),
                vsubq_s16(f2, f5),
                vsubq_s16(f0, f7),
            ]
        }
    }

    #[inline(always)]
    unsafe fn transpose8(a: [int16x8_t; 8]) -> [int16x8_t; 8] {
        unsafe {
            let t = |i: usize| vtrnq_s16(a[i], a[i + 1]);
            let (b0, b1, b2, b3) = (t(0), t(2), t(4), t(6));
            let t = |x: int16x8_t, y: int16x8_t| {
                vtrnq_s32(vreinterpretq_s32_s16(x), vreinterpretq_s32_s16(y))
            };
            let (c0, c1) = (t(b0.0, b1.0), t(b0.1, b1.1));
            let (c2, c3) = (t(b2.0, b3.0), t(b2.1, b3.1));
            let lo = |x: int32x4_t, y: int32x4_t| {
                let (x, y) = (vreinterpretq_s64_s32(x), vreinterpretq_s64_s32(y));
                vreinterpretq_s16_s64(vtrn1q_s64(x, y))
            };
            let hi = |x: int32x4_t, y: int32x4_t| {
                let (x, y) = (vreinterpretq_s64_s32(x), vreinterpretq_s64_s32(y));
                vreinterpretq_s16_s64(vtrn2q_s64(x, y))
            };
            [
                lo(c0.0, c2.0),
                lo(c1.0, c3.0),
                lo(c0.1, c2.1),
                lo(c1.1, c3.1),
                hi(c0.0, c2.0),
                hi(c1.0, c3.0),
                hi(c0.1, c2.1),
                hi(c1.1, c3.1),
            ]
        }
    }

    /// # Safety
    /// `dst` has 8 readable and writable bytes in each of 8 rows.
    pub unsafe fn idct8(d: &[i16; 64], dst: *mut u8, s: usize) {
        unsafe {
            let x = [0, 1, 2, 3, 4, 5, 6, 7].map(|k| vld1q_s16(d.as_ptr().add(8 * k)));
            let r = pass8(transpose8(pass8(x)));
            for (y, v) in r.into_iter().enumerate() {
                let p = dst.add(y * s);
                let v = vreinterpretq_u16_s16(vrshrq_n_s16_wrapping(v));
                let v = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(v, vld1_u8(p))));
                vst1_u8(p, v);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use std::arch::x86_64::*;

    /// x + (y >> N).
    macro_rules! sra {
        ($x:expr, $y:expr, $n:literal) => {
            _mm_add_epi16($x, _mm_srai_epi16::<$n>($y))
        };
    }

    #[inline(always)]
    unsafe fn pass4(x: [__m128i; 4]) -> [__m128i; 4] {
        unsafe {
            let e0 = _mm_add_epi16(x[0], x[2]);
            let e1 = _mm_sub_epi16(x[0], x[2]);
            let e2 = _mm_sub_epi16(_mm_srai_epi16::<1>(x[1]), x[3]);
            let e3 = sra!(x[1], x[3], 1);
            [
                _mm_add_epi16(e0, e3),
                _mm_add_epi16(e1, e2),
                _mm_sub_epi16(e1, e2),
                _mm_sub_epi16(e0, e3),
            ]
        }
    }

    /// Add ((v + 32) >> 6) to the samples in the low bytes of `p`.
    #[inline(always)]
    unsafe fn add(p: __m128i, v: __m128i) -> __m128i {
        unsafe {
            let v = _mm_srai_epi16::<6>(_mm_add_epi16(v, _mm_set1_epi16(32)));
            let v = _mm_add_epi16(_mm_unpacklo_epi8(p, _mm_setzero_si128()), v);
            _mm_packus_epi16(v, v)
        }
    }

    /// # Safety
    /// `dst` has 4 readable and writable bytes in each of 4 rows.
    pub unsafe fn idct4(d: &[i16; 16], dst: *mut u8, s: usize) {
        unsafe {
            let x = [0, 4, 8, 12].map(|k| _mm_loadl_epi64(d.as_ptr().add(k) as *const __m128i));
            let t = pass4(x);
            let a = _mm_unpacklo_epi16(t[0], t[1]);
            let b = _mm_unpacklo_epi16(t[2], t[3]);
            let r01 = _mm_unpacklo_epi32(a, b);
            let r23 = _mm_unpackhi_epi32(a, b);
            let high = |v: __m128i| _mm_unpackhi_epi64(v, v);
            let r = pass4([r01, high(r01), r23, high(r23)]);
            for (y, v) in r.into_iter().enumerate() {
                let p = dst.add(y * s) as *mut i32;
                let v = add(_mm_cvtsi32_si128(p.read_unaligned()), v);
                p.write_unaligned(_mm_cvtsi128_si32(v));
            }
        }
    }

    #[inline(always)]
    unsafe fn pass8(x: [__m128i; 8]) -> [__m128i; 8] {
        unsafe {
            let e0 = _mm_add_epi16(x[0], x[4]);
            let e2 = _mm_sub_epi16(x[0], x[4]);
            let e4 = _mm_sub_epi16(_mm_srai_epi16::<1>(x[2]), x[6]);
            let e6 = sra!(x[2], x[6], 1);
            let e1 = _mm_sub_epi16(_mm_sub_epi16(x[5], x[3]), sra!(x[7], x[7], 1));
            let e3 = _mm_sub_epi16(_mm_add_epi16(x[1], x[7]), sra!(x[3], x[3], 1));
            let e5 = _mm_add_epi16(_mm_sub_epi16(x[7], x[1]), sra!(x[5], x[5], 1));
            let e7 = _mm_add_epi16(_mm_add_epi16(x[3], x[5]), sra!(x[1], x[1], 1));
            let f0 = _mm_add_epi16(e0, e6);
            let f6 = _mm_sub_epi16(e0, e6);
            let f2 = _mm_add_epi16(e2, e4);
            let f4 = _mm_sub_epi16(e2, e4);
            let f1 = sra!(e1, e7, 2);
            let f7 = _mm_sub_epi16(e7, _mm_srai_epi16::<2>(e1));
            let f3 = sra!(e3, e5, 2);
            let f5 = _mm_sub_epi16(_mm_srai_epi16::<2>(e3), e5);
            [
                _mm_add_epi16(f0, f7),
                _mm_add_epi16(f2, f5),
                _mm_add_epi16(f4, f3),
                _mm_add_epi16(f6, f1),
                _mm_sub_epi16(f6, f1),
                _mm_sub_epi16(f4, f3),
                _mm_sub_epi16(f2, f5),
                _mm_sub_epi16(f0, f7),
            ]
        }
    }

    #[inline(always)]
    unsafe fn transpose8(a: [__m128i; 8]) -> [__m128i; 8] {
        unsafe {
            let lo16 = |i: usize| _mm_unpacklo_epi16(a[i], a[i + 1]);
            let hi16 = |i: usize| _mm_unpackhi_epi16(a[i], a[i + 1]);
            let (l0, l1, l2, l3) = (lo16(0), lo16(2), lo16(4), lo16(6));
            let (h0, h1, h2, h3) = (hi16(0), hi16(2), hi16(4), hi16(6));
            let quad = |p: __m128i, q: __m128i, r: __m128i, s: __m128i| {
                let (a, b) = (_mm_unpacklo_epi32(p, q), _mm_unpackhi_epi32(p, q));
                let (c, d) = (_mm_unpacklo_epi32(r, s), _mm_unpackhi_epi32(r, s));
                [
                    _mm_unpacklo_epi64(a, c),
                    _mm_unpackhi_epi64(a, c),
                    _mm_unpacklo_epi64(b, d),
                    _mm_unpackhi_epi64(b, d),
                ]
            };
            let [r0, r1, r2, r3] = quad(l0, l1, l2, l3);
            let [r4, r5, r6, r7] = quad(h0, h1, h2, h3);
            [r0, r1, r2, r3, r4, r5, r6, r7]
        }
    }

    /// # Safety
    /// `dst` has 8 readable and writable bytes in each of 8 rows.
    pub unsafe fn idct8(d: &[i16; 64], dst: *mut u8, s: usize) {
        unsafe {
            let load = |k: usize| _mm_loadu_si128(d.as_ptr().add(8 * k) as *const __m128i);
            let x = [0, 1, 2, 3, 4, 5, 6, 7].map(load);
            let r = pass8(transpose8(pass8(x)));
            for (y, v) in r.into_iter().enumerate() {
                let p = dst.add(y * s) as *mut __m128i;
                _mm_storel_epi64(p, add(_mm_loadl_epi64(p), v));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        *seed >> 8
    }

    /// Coefficients from sparse and small to dense and out of range.
    fn block<const N: usize>(seed: &mut u32) -> [i16; N] {
        let dense = 1 + noise(seed) % 16;
        let range = [2, 60, 2000, 65_536][noise(seed) as usize % 4];
        std::array::from_fn(|_| {
            if noise(seed) % 16 < dense {
                (noise(seed) % range) as i32 as i16
            } else {
                0
            }
        })
    }

    #[test]
    fn kernels_match_the_equations() {
        let mut seed = 1;
        for _ in 0..4000 {
            let px: Vec<u8> = (0..8 * 24).map(|_| noise(&mut seed) as u8).collect();
            let (mut a, mut b) = (px.clone(), px.clone());
            let mut d: [i16; 16] = block(&mut seed);
            idct4_scalar(&d, &mut a[3..], 24);
            idct4_add(&mut d, &mut b, 3, 24);
            assert_eq!(a, b);
            assert_eq!(d, [0; 16]);
            let mut d: [i16; 64] = block(&mut seed);
            idct8_scalar(&d, &mut a[5..], 24);
            idct8_add(&mut d, &mut b, 5, 24);
            assert_eq!(a, b);
            assert_eq!(d, [0; 64]);
        }
    }

    #[test]
    fn dc_only_blocks_take_the_short_way() {
        let mut seed = 2;
        for dc in -9000..9000i16 {
            let px: Vec<u8> = (0..64).map(|_| noise(&mut seed) as u8).collect();
            let (mut a, mut b) = (px.clone(), px.clone());
            let mut d = [0; 16];
            d[0] = dc;
            idct4_scalar(&d, &mut a, 8);
            dc_add(dc, &mut b, 0, 8, 4);
            assert_eq!(a, b, "4x4 dc {dc}");
            let mut d = [0; 64];
            d[0] = dc;
            idct8_scalar(&d, &mut a, 8);
            dc_add(dc, &mut b, 0, 8, 8);
            assert_eq!(a, b, "8x8 dc {dc}");
        }
    }

    #[test]
    fn scaling_matches_both_forms_of_the_standard() {
        for level in [-32768i64, -700, -3, 0, 1, 2, 90, 32767] {
            for ls in [16i64 * 10, 16 * 29, 7 * 13, 255 * 58] {
                for per in 0..=8u32 {
                    let shifted = |shift: u32| {
                        if per >= shift {
                            (level * ls) << (per - shift)
                        } else {
                            (level * ls + (1 << (shift - per - 1))) >> (shift - per)
                        }
                    };
                    assert_eq!(scale::<4>(level as i32, ls as i32, per), shifted(4) as i16);
                    assert_eq!(scale::<6>(level as i32, ls as i32, per), shifted(6) as i16);
                }
            }
        }
    }

    #[test]
    fn flat_level_scale_matches_norm_adjust() {
        let ls = LevelScale::flat();
        // weight 16 * v: qP%6 = 0, position (0,0) -> 16 * 10.
        assert_eq!(ls.ls4[0][0][0], 160);
        assert_eq!(ls.ls4[3][5][5], 16 * 29);
        assert_eq!(ls.ls4[0][2][1], 16 * 16);
        assert_eq!(ls.ls8[0][0][0], 16 * 20);
        assert_eq!(ls.ls8[1][1][9], 16 * 19);
        assert_eq!(ls.ls8[0][3][2], 16 * 35);
        assert_eq!(ls.ls8[0][3][18], 16 * 45);
    }

    #[test]
    fn extreme_levels_do_not_overflow() {
        // The largest level either parser lets through, the largest
        // scaling-list entries, every qP, all signs aligned.
        use crate::slice::MAX_LEVEL;
        let ls = LevelScale::new(&[[255; 16]; 6], &[[255; 64]; 6]);
        for qp in 0..=51 {
            let m = (qp % 6) as usize;
            for v in [MAX_LEVEL, -MAX_LEVEL - 1] {
                scale::<4>(v, ls.ls4[0][m][5], qp as u32 / 6);
                scale::<6>(v, ls.ls8[0][m][9], qp as u32 / 6);
                luma_dc_16x16(&mut [v; 16], ls.ls4[0][m][0], qp);
                chroma_dc_420(&mut [v; 4], ls.ls4[1][m][0], qp);
            }
        }
    }
}
