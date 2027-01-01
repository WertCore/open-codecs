//! The few vector operations that the kernels are written in.
//!
//! Prediction, transforms and the loop filter exist once, generic over
//! [`Simd`]. That is NEON on aarch64, SSE2 on x86 and x86_64, which both
//! promise, SSE2 with AVX2 behind it where the CPU has that, and arrays
//! elsewhere. All give the same samples, so the arrays also serve to test the
//! others.

// Newer versions of Rust take intrinsics as safe here, but not the oldest one
// these crates support.
#![allow(unused_unsafe)]

mod arrays;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
mod neon;
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"))]
mod x86;

pub use arrays::Arrays;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
pub use neon::Neon as Native;
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"))]
pub use x86::{avx2_available, Avx2, Sse2 as Native};
#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"),
    all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2")
)))]
pub use arrays::Arrays as Native;

/// Vectors of 128 bits: `B` has 16 bytes, `W` 8 words of 16 bits with a sign.
///
/// # Safety
/// The loads and stores access as many bytes as their name says at a pointer
/// that needs no alignment. The kernels check their slices before they begin.
pub trait Simd: Copy + Send + Sync + 'static {
    type B: Copy;
    type W: Copy;

    unsafe fn load16(p: *const u8) -> Self::B;
    /// The upper half is zero.
    unsafe fn load8(p: *const u8) -> Self::B;
    /// The rest is zero.
    unsafe fn load4(p: *const u8) -> Self::B;
    unsafe fn store16(p: *mut u8, v: Self::B);
    unsafe fn store8(p: *mut u8, v: Self::B);
    unsafe fn store4(p: *mut u8, v: Self::B);
    /// Four bytes to each of the four places, the first ones to the first.
    unsafe fn store4x4(p: [*mut u8; 4], v: Self::B);
    unsafe fn load_words(p: *const i16) -> Self::W;

    fn splat(v: u8) -> Self::B;
    fn and(a: Self::B, b: Self::B) -> Self::B;
    fn xor(a: Self::B, b: Self::B) -> Self::B;
    /// `a` without the bits of `b`.
    fn and_not(a: Self::B, b: Self::B) -> Self::B;
    fn max(a: Self::B, b: Self::B) -> Self::B;
    /// All ones where `a <= b`.
    fn at_most(a: Self::B, b: Self::B) -> Self::B;
    /// |a - b| of unsigned bytes.
    fn distance(a: Self::B, b: Self::B) -> Self::B;
    /// `2 a + b / 2` of unsigned bytes, at most 255.
    fn twice_and_half(a: Self::B, b: Self::B) -> Self::B;
    /// Bytes with a sign, saturating.
    fn add_i8(a: Self::B, b: Self::B) -> Self::B;
    fn sub_i8(a: Self::B, b: Self::B) -> Self::B;
    /// `v >> 3` and `(v + 1) >> 1` of bytes with a sign.
    fn eighth_i8(v: Self::B) -> Self::B;
    fn half_up_i8(v: Self::B) -> Self::B;
    /// `(27 v + 63) >> 7`, `(18 v + 63) >> 7` and `(9 v + 63) >> 7` of bytes
    /// with a sign.
    fn ninths(v: Self::B) -> [Self::B; 3];

    /// The lower (upper) halves, bytes in turn.
    fn zip_lo(a: Self::B, b: Self::B) -> Self::B;
    fn zip_hi(a: Self::B, b: Self::B) -> Self::B;
    /// The same with units of 16, 32 and 64 bits.
    fn zip_lo16(a: Self::B, b: Self::B) -> Self::B;
    fn zip_hi16(a: Self::B, b: Self::B) -> Self::B;
    fn zip_lo32(a: Self::B, b: Self::B) -> Self::B;
    fn zip_hi32(a: Self::B, b: Self::B) -> Self::B;
    fn zip_lo64(a: Self::B, b: Self::B) -> Self::B;
    fn zip_hi64(a: Self::B, b: Self::B) -> Self::B;

    fn words(v: Self::B) -> Self::W;
    fn bytes(v: Self::W) -> Self::B;
    fn splat_word(v: i16) -> Self::W;
    fn add(a: Self::W, b: Self::W) -> Self::W;
    fn sub(a: Self::W, b: Self::W) -> Self::W;
    fn mul(a: Self::W, b: Self::W) -> Self::W;
    /// `(v * 35468) >> 16` and `(v * 20091) >> 16`.
    fn mul_35468(v: Self::W) -> Self::W;
    fn mul_20091(v: Self::W) -> Self::W;
    /// `(v + 4) >> 3`.
    fn eighth(v: Self::W) -> Self::W;
    /// The bytes in the lower half of `a` plus the words, cut to 0..=255.
    fn add_words(a: Self::B, b: Self::W) -> Self::B;

    /// `(Σ taps[i] * |rows[i]| + 64) >> 7`, cut to 0..=255, where the first
    /// and the last tap are not negative, the two next to them not positive
    /// and the two in the middle positive. `taps` are their absolute values.
    /// The sum of taps 2 and 0 and that of taps 3 and 5 are below 128.
    fn six_taps(rows: [Self::B; 6], taps: &[u8; 6]) -> Self::B;
    /// The same for the lower half; the upper one can be anything.
    fn six_taps_lo(rows: [Self::B; 6], taps: &[u8; 6]) -> Self::B;
    /// Without the outer taps.
    fn four_taps(rows: [Self::B; 4], taps: &[u8; 4]) -> Self::B;
    fn four_taps_lo(rows: [Self::B; 4], taps: &[u8; 4]) -> Self::B;
    /// `(rows[0] (128 - t) + rows[1] t + 64) >> 7`, for `t` up to 112.
    fn blend(rows: [Self::B; 2], t: u8) -> Self::B;
}
