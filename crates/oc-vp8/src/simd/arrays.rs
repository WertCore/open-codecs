//! Vectors as arrays, for processors without a version of their own.

use super::Simd;

#[derive(Clone, Copy)]
pub struct Arrays;

type B = [u8; 16];
type W = [i16; 8];

#[inline(always)]
fn each(a: B, b: B, f: impl Fn(u8, u8) -> u8) -> B {
    let mut out = [0; 16];
    for i in 0..16 {
        out[i] = f(a[i], b[i]);
    }
    out
}

#[inline(always)]
fn each_i8(a: B, f: impl Fn(i8) -> i8) -> B {
    a.map(|v| f(v as i8) as u8)
}

#[inline(always)]
fn each_word(a: W, b: W, f: impl Fn(i16, i16) -> i16) -> W {
    let mut out = [0; 8];
    for i in 0..8 {
        out[i] = f(a[i], b[i]);
    }
    out
}

/// Units of `N` bytes in turn, from byte `from` of both.
#[inline(always)]
fn zip<const N: usize>(a: B, b: B, from: usize) -> B {
    let mut out = [0; 16];
    for i in 0..16 {
        let v = if i / N % 2 == 0 { &a } else { &b };
        out[i] = v[from + i / (2 * N) * N + i % N];
    }
    out
}

#[inline(always)]
fn taps<const N: usize>(rows: [B; N], taps: [i32; N]) -> B {
    let mut out = [0; 16];
    for i in 0..16 {
        let mut sum = 64;
        for k in 0..N {
            sum += rows[k][i] as i32 * taps[k];
        }
        out[i] = (sum >> 7).clamp(0, 255) as u8;
    }
    out
}

impl Simd for Arrays {
    type B = B;
    type W = W;

    #[inline(always)]
    unsafe fn load16(p: *const u8) -> B {
        p.cast::<B>().read_unaligned()
    }
    #[inline(always)]
    unsafe fn load8(p: *const u8) -> B {
        let mut v = [0; 16];
        v[..8].copy_from_slice(&p.cast::<[u8; 8]>().read_unaligned());
        v
    }
    #[inline(always)]
    unsafe fn load4(p: *const u8) -> B {
        let mut v = [0; 16];
        v[..4].copy_from_slice(&p.cast::<[u8; 4]>().read_unaligned());
        v
    }
    #[inline(always)]
    unsafe fn store16(p: *mut u8, v: B) {
        p.cast::<B>().write_unaligned(v)
    }
    #[inline(always)]
    unsafe fn store8(p: *mut u8, v: B) {
        std::ptr::copy_nonoverlapping(v.as_ptr(), p, 8)
    }
    #[inline(always)]
    unsafe fn store4(p: *mut u8, v: B) {
        std::ptr::copy_nonoverlapping(v.as_ptr(), p, 4)
    }
    #[inline(always)]
    unsafe fn store4x4(p: [*mut u8; 4], v: B) {
        for i in 0..4 {
            std::ptr::copy_nonoverlapping(v.as_ptr().add(4 * i), p[i], 4)
        }
    }
    #[inline(always)]
    unsafe fn load_words(p: *const i16) -> W {
        p.cast::<W>().read_unaligned()
    }

    #[inline(always)]
    fn splat(v: u8) -> B {
        [v; 16]
    }
    #[inline(always)]
    fn and(a: B, b: B) -> B {
        each(a, b, |a, b| a & b)
    }
    #[inline(always)]
    fn xor(a: B, b: B) -> B {
        each(a, b, |a, b| a ^ b)
    }
    #[inline(always)]
    fn and_not(a: B, b: B) -> B {
        each(a, b, |a, b| a & !b)
    }
    #[inline(always)]
    fn max(a: B, b: B) -> B {
        each(a, b, |a, b| a.max(b))
    }
    #[inline(always)]
    fn at_most(a: B, b: B) -> B {
        each(a, b, |a, b| if a <= b { 255 } else { 0 })
    }
    #[inline(always)]
    fn distance(a: B, b: B) -> B {
        each(a, b, u8::abs_diff)
    }
    #[inline(always)]
    fn twice_and_half(a: B, b: B) -> B {
        each(a, b, |a, b| a.saturating_mul(2).saturating_add(b / 2))
    }
    #[inline(always)]
    fn add_i8(a: B, b: B) -> B {
        each(a, b, |a, b| (a as i8).saturating_add(b as i8) as u8)
    }
    #[inline(always)]
    fn sub_i8(a: B, b: B) -> B {
        each(a, b, |a, b| (a as i8).saturating_sub(b as i8) as u8)
    }
    #[inline(always)]
    fn eighth_i8(v: B) -> B {
        each_i8(v, |v| v >> 3)
    }
    #[inline(always)]
    fn half_up_i8(v: B) -> B {
        each_i8(v, |v| ((v as i16 + 1) >> 1) as i8)
    }
    #[inline(always)]
    fn ninths(v: B) -> [B; 3] {
        [27, 18, 9].map(|n| each_i8(v, |v| ((v as i16 * n + 63) >> 7) as i8))
    }

    #[inline(always)]
    fn zip_lo(a: B, b: B) -> B {
        zip::<1>(a, b, 0)
    }
    #[inline(always)]
    fn zip_hi(a: B, b: B) -> B {
        zip::<1>(a, b, 8)
    }
    #[inline(always)]
    fn zip_lo16(a: B, b: B) -> B {
        zip::<2>(a, b, 0)
    }
    #[inline(always)]
    fn zip_hi16(a: B, b: B) -> B {
        zip::<2>(a, b, 8)
    }
    #[inline(always)]
    fn zip_lo32(a: B, b: B) -> B {
        zip::<4>(a, b, 0)
    }
    #[inline(always)]
    fn zip_hi32(a: B, b: B) -> B {
        zip::<4>(a, b, 8)
    }
    #[inline(always)]
    fn zip_lo64(a: B, b: B) -> B {
        zip::<8>(a, b, 0)
    }
    #[inline(always)]
    fn zip_hi64(a: B, b: B) -> B {
        zip::<8>(a, b, 8)
    }

    #[inline(always)]
    fn words(v: B) -> W {
        let mut out = [0; 8];
        for i in 0..8 {
            out[i] = i16::from_ne_bytes([v[2 * i], v[2 * i + 1]]);
        }
        out
    }
    #[inline(always)]
    fn bytes(v: W) -> B {
        let mut out = [0; 16];
        for i in 0..8 {
            out[2 * i..2 * i + 2].copy_from_slice(&v[i].to_ne_bytes());
        }
        out
    }
    #[inline(always)]
    fn splat_word(v: i16) -> W {
        [v; 8]
    }
    #[inline(always)]
    fn add(a: W, b: W) -> W {
        each_word(a, b, i16::wrapping_add)
    }
    #[inline(always)]
    fn sub(a: W, b: W) -> W {
        each_word(a, b, i16::wrapping_sub)
    }
    #[inline(always)]
    fn mul(a: W, b: W) -> W {
        each_word(a, b, i16::wrapping_mul)
    }
    #[inline(always)]
    fn mul_35468(v: W) -> W {
        v.map(|v| ((v as i32 * 35468) >> 16) as i16)
    }
    #[inline(always)]
    fn mul_20091(v: W) -> W {
        v.map(|v| ((v as i32 * 20091) >> 16) as i16)
    }
    #[inline(always)]
    fn eighth(v: W) -> W {
        v.map(|v| ((v as i32 + 4) >> 3) as i16)
    }
    #[inline(always)]
    fn add_words(a: B, b: W) -> B {
        let mut out = [0; 16];
        for i in 0..8 {
            out[i] = (a[i] as i32 + b[i] as i32).clamp(0, 255) as u8;
        }
        out
    }

    #[inline(always)]
    fn six_taps(rows: [B; 6], t: &[u8; 6]) -> B {
        let t = t.map(i32::from);
        taps(rows, [t[0], -t[1], t[2], t[3], -t[4], t[5]])
    }
    #[inline(always)]
    fn six_taps_lo(rows: [B; 6], t: &[u8; 6]) -> B {
        Self::six_taps(rows, t)
    }
    #[inline(always)]
    fn four_taps(rows: [B; 4], t: &[u8; 4]) -> B {
        let t = t.map(i32::from);
        taps(rows, [-t[0], t[1], t[2], -t[3]])
    }
    #[inline(always)]
    fn four_taps_lo(rows: [B; 4], t: &[u8; 4]) -> B {
        Self::four_taps(rows, t)
    }
    #[inline(always)]
    fn blend(rows: [B; 2], t: u8) -> B {
        taps(rows, [128 - t as i32, t as i32])
    }
}
