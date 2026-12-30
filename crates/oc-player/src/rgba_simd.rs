//! Vector paths for the SDR pixel loop of [`crate::rgba`].
//!
//! The arithmetic is the same integer formula as the scalar path:
//! `(luma * weight + shade) >> 16`, clamped to `0..=255`.  Every output
//! byte is identical to the scalar result for the same input.  The
//! kernels are written with runtime-dispatched AVX2 on x86_64 and NEON
//! on aarch64; other targets and small tails use the scalar code.

/// Convert 8-bit luma and planar colour terms to RGBA; `out` receives
/// `n * 4` bytes.
pub(crate) fn pixels_u8(
    luma: &[u8],
    shade_r: &[i32],
    shade_g: &[i32],
    shade_b: &[i32],
    weight: i32,
    others: i32,
    out: &mut [u8],
    n: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the kernel reads at most `n` pixels of each input and
            // writes at most `n * 4` bytes of `out`.
            unsafe {
                x86::pixels_u8(luma, shade_r, shade_g, shade_b, weight, others, out, n);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: as above; NEON is part of the aarch64 baseline.
        unsafe {
            neon::pixels_u8(luma, shade_r, shade_g, shade_b, weight, others, out, n);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar_u8(luma, shade_r, shade_g, shade_b, weight, others, out, n);
}

/// Convert 16-bit luma (left-aligned 10/12-bit samples) and planar
/// colour terms to RGBA; `out` receives `n * 4` bytes.
pub(crate) fn pixels_u16(
    luma: &[u16],
    shade_r: &[i32],
    shade_g: &[i32],
    shade_b: &[i32],
    weight: i32,
    others: i32,
    out: &mut [u8],
    n: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the kernel reads at most `n` pixels of each input and
            // writes at most `n * 4` bytes of `out`.
            unsafe {
                x86::pixels_u16(luma, shade_r, shade_g, shade_b, weight, others, out, n);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: as above; NEON is part of the aarch64 baseline.
        unsafe {
            neon::pixels_u16(luma, shade_r, shade_g, shade_b, weight, others, out, n);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    scalar_u16(luma, shade_r, shade_g, shade_b, weight, others, out, n);
}

/// Unvectorised reference for small tails and hosts without AVX2/NEON.
pub(crate) fn scalar_u8(
    luma: &[u8],
    shade_r: &[i32],
    shade_g: &[i32],
    shade_b: &[i32],
    weight: i32,
    others: i32,
    out: &mut [u8],
    n: usize,
) {
    let clip = |v: i32| (v >> 16).clamp(0, 255) as u8;
    for i in 0..n {
        let y = luma[i] as i32;
        out[i * 4] = clip(y * others + shade_r[i]);
        out[i * 4 + 1] = clip(y * weight + shade_g[i]);
        out[i * 4 + 2] = clip(y * others + shade_b[i]);
        out[i * 4 + 3] = 255;
    }
}

/// Unvectorised reference for 16-bit luma.
pub(crate) fn scalar_u16(
    luma: &[u16],
    shade_r: &[i32],
    shade_g: &[i32],
    shade_b: &[i32],
    weight: i32,
    others: i32,
    out: &mut [u8],
    n: usize,
) {
    let clip = |v: i32| (v >> 16).clamp(0, 255) as u8;
    for i in 0..n {
        let y = luma[i] as i32;
        out[i * 4] = clip(y * others + shade_r[i]);
        out[i * 4 + 1] = clip(y * weight + shade_g[i]);
        out[i * 4 + 2] = clip(y * others + shade_b[i]);
        out[i * 4 + 3] = 255;
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{scalar_u16, scalar_u8};
    use std::arch::x86_64::*;

    /// Clamp `(value >> 16)` to `0..=255`.
    #[inline(always)]
    unsafe fn clamp_shift(value: __m256i, zero: __m256i, max: __m256i) -> __m256i {
        let shifted = _mm256_srai_epi32::<16>(value);
        _mm256_min_epi32(_mm256_max_epi32(shifted, zero), max)
    }

    /// Pack eight RGB triples plus opaque alpha into 32 interleaved bytes.
    #[inline(always)]
    unsafe fn pack_rgba(r: __m256i, g: __m256i, b: __m256i, alpha: __m256i, shuffle: __m256i) -> __m256i {
        let rg = _mm256_packs_epi32(r, g);
        let ba = _mm256_packs_epi32(b, alpha);
        let bytes = _mm256_packus_epi16(rg, ba);
        _mm256_shuffle_epi8(bytes, shuffle)
    }

    /// AVX2 kernel for 8-bit luma.
    ///
    /// # Safety
    /// Requires AVX2; slices must be valid for at least `n` pixels.
    #[target_feature(enable = "avx2")]
    pub unsafe fn pixels_u8(
        luma: &[u8],
        shade_r: &[i32],
        shade_g: &[i32],
        shade_b: &[i32],
        weight: i32,
        others: i32,
        out: &mut [u8],
        n: usize,
    ) {
        let w = _mm256_set1_epi32(weight);
        let o = _mm256_set1_epi32(others);
        let zero = _mm256_setzero_si256();
        let max = _mm256_set1_epi32(255);
        let alpha = max;
        // Within each 128-bit lane the packed order is R0..3 G0..3 B0..3 A0..3.
        let shuffle = _mm256_setr_epi8(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        );
        let mut i = 0;
        while i + 8 <= n {
            let y8 = _mm_loadl_epi64(luma.as_ptr().add(i) as *const __m128i);
            let y = _mm256_cvtepu8_epi32(y8);
            let r = _mm256_add_epi32(
                _mm256_mullo_epi32(y, o),
                _mm256_loadu_si256(shade_r.as_ptr().add(i) as *const __m256i),
            );
            let g = _mm256_add_epi32(
                _mm256_mullo_epi32(y, w),
                _mm256_loadu_si256(shade_g.as_ptr().add(i) as *const __m256i),
            );
            let b = _mm256_add_epi32(
                _mm256_mullo_epi32(y, o),
                _mm256_loadu_si256(shade_b.as_ptr().add(i) as *const __m256i),
            );
            let r = clamp_shift(r, zero, max);
            let g = clamp_shift(g, zero, max);
            let b = clamp_shift(b, zero, max);
            let rgba = pack_rgba(r, g, b, alpha, shuffle);
            _mm256_storeu_si256(out.as_mut_ptr().add(i * 4) as *mut __m256i, rgba);
            i += 8;
        }
        if i < n {
            scalar_u8(
                &luma[i..],
                &shade_r[i..],
                &shade_g[i..],
                &shade_b[i..],
                weight,
                others,
                &mut out[i * 4..],
                n - i,
            );
        }
    }

    /// AVX2 kernel for 16-bit luma.
    ///
    /// # Safety
    /// Requires AVX2; slices must be valid for at least `n` pixels.
    #[target_feature(enable = "avx2")]
    pub unsafe fn pixels_u16(
        luma: &[u16],
        shade_r: &[i32],
        shade_g: &[i32],
        shade_b: &[i32],
        weight: i32,
        others: i32,
        out: &mut [u8],
        n: usize,
    ) {
        let w = _mm256_set1_epi32(weight);
        let o = _mm256_set1_epi32(others);
        let zero = _mm256_setzero_si256();
        let max = _mm256_set1_epi32(255);
        let alpha = max;
        let shuffle = _mm256_setr_epi8(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        );
        let mut i = 0;
        while i + 8 <= n {
            let y16 = _mm_loadu_si128(luma.as_ptr().add(i) as *const __m128i);
            let y = _mm256_cvtepu16_epi32(y16);
            let r = _mm256_add_epi32(
                _mm256_mullo_epi32(y, o),
                _mm256_loadu_si256(shade_r.as_ptr().add(i) as *const __m256i),
            );
            let g = _mm256_add_epi32(
                _mm256_mullo_epi32(y, w),
                _mm256_loadu_si256(shade_g.as_ptr().add(i) as *const __m256i),
            );
            let b = _mm256_add_epi32(
                _mm256_mullo_epi32(y, o),
                _mm256_loadu_si256(shade_b.as_ptr().add(i) as *const __m256i),
            );
            let r = clamp_shift(r, zero, max);
            let g = clamp_shift(g, zero, max);
            let b = clamp_shift(b, zero, max);
            let rgba = pack_rgba(r, g, b, alpha, shuffle);
            _mm256_storeu_si256(out.as_mut_ptr().add(i * 4) as *mut __m256i, rgba);
            i += 8;
        }
        if i < n {
            scalar_u16(
                &luma[i..],
                &shade_r[i..],
                &shade_g[i..],
                &shade_b[i..],
                weight,
                others,
                &mut out[i * 4..],
                n - i,
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{scalar_u16, scalar_u8};
    use std::arch::aarch64::*;

    /// `(value >> 16)` saturated to an unsigned byte.
    #[inline(always)]
    unsafe fn shift_sat(value: int32x4_t) -> uint16x4_t {
        vqmovun_s32(vshrq_n_s32::<16>(value))
    }

    /// Compute four pixels for one channel: `luma * weight + shade`.
    #[inline(always)]
    unsafe fn channel(luma: int32x4_t, weight: int32x4_t, shade: int32x4_t) -> uint16x4_t {
        shift_sat(vmlaq_s32(shade, luma, weight))
    }

    /// NEON kernel for 8-bit luma.
    ///
    /// # Safety
    /// Requires aarch64 NEON; slices must be valid for at least `n` pixels.
    pub unsafe fn pixels_u8(
        luma: &[u8],
        shade_r: &[i32],
        shade_g: &[i32],
        shade_b: &[i32],
        weight: i32,
        others: i32,
        out: &mut [u8],
        n: usize,
    ) {
        let w = vdupq_n_s32(weight);
        let o = vdupq_n_s32(others);
        let alpha = vdup_n_u8(255);
        let mut i = 0;
        while i + 8 <= n {
            let bytes = vld1_u8(luma.as_ptr().add(i));
            let y0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(bytes))));
            let y1 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(vmovl_u8(bytes))));
            let r0 = channel(y0, o, vld1q_s32(shade_r.as_ptr().add(i)));
            let r1 = channel(y1, o, vld1q_s32(shade_r.as_ptr().add(i + 4)));
            let g0 = channel(y0, w, vld1q_s32(shade_g.as_ptr().add(i)));
            let g1 = channel(y1, w, vld1q_s32(shade_g.as_ptr().add(i + 4)));
            let b0 = channel(y0, o, vld1q_s32(shade_b.as_ptr().add(i)));
            let b1 = channel(y1, o, vld1q_s32(shade_b.as_ptr().add(i + 4)));
            let r = vqmovn_u16(vcombine_u16(r0, r1));
            let g = vqmovn_u16(vcombine_u16(g0, g1));
            let b = vqmovn_u16(vcombine_u16(b0, b1));
            vst4_u8(out.as_mut_ptr().add(i * 4), uint8x8x4_t(r, g, b, alpha));
            i += 8;
        }
        if i < n {
            scalar_u8(
                &luma[i..],
                &shade_r[i..],
                &shade_g[i..],
                &shade_b[i..],
                weight,
                others,
                &mut out[i * 4..],
                n - i,
            );
        }
    }

    /// NEON kernel for 16-bit luma.
    ///
    /// # Safety
    /// Requires aarch64 NEON; slices must be valid for at least `n` pixels.
    pub unsafe fn pixels_u16(
        luma: &[u16],
        shade_r: &[i32],
        shade_g: &[i32],
        shade_b: &[i32],
        weight: i32,
        others: i32,
        out: &mut [u8],
        n: usize,
    ) {
        let w = vdupq_n_s32(weight);
        let o = vdupq_n_s32(others);
        let alpha = vdup_n_u8(255);
        let mut i = 0;
        while i + 8 <= n {
            let y = vld1q_u16(luma.as_ptr().add(i));
            let y0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(y)));
            let y1 = vreinterpretq_s32_u32(vmovl_high_u16(y));
            let r0 = channel(y0, o, vld1q_s32(shade_r.as_ptr().add(i)));
            let r1 = channel(y1, o, vld1q_s32(shade_r.as_ptr().add(i + 4)));
            let g0 = channel(y0, w, vld1q_s32(shade_g.as_ptr().add(i)));
            let g1 = channel(y1, w, vld1q_s32(shade_g.as_ptr().add(i + 4)));
            let b0 = channel(y0, o, vld1q_s32(shade_b.as_ptr().add(i)));
            let b1 = channel(y1, o, vld1q_s32(shade_b.as_ptr().add(i + 4)));
            let r = vqmovn_u16(vcombine_u16(r0, r1));
            let g = vqmovn_u16(vcombine_u16(g0, g1));
            let b = vqmovn_u16(vcombine_u16(b0, b1));
            vst4_u8(out.as_mut_ptr().add(i * 4), uint8x8x4_t(r, g, b, alpha));
            i += 8;
        }
        if i < n {
            scalar_u16(
                &luma[i..],
                &shade_r[i..],
                &shade_g[i..],
                &shade_b[i..],
                weight,
                others,
                &mut out[i * 4..],
                n - i,
            );
        }
    }
}
