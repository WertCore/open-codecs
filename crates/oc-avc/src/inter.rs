//! Inter prediction sample generation (H.264 8.4.2.2): luma 6-tap
//! fractional interpolation, 4:2:0 chroma bilinear interpolation, and
//! the weighted sample prediction of 8.4.2.3.
//!
//! Each interpolation has a scalar reference written straight from the
//! equations and a SIMD kernel (NEON on aarch64, SSE2 on x86_64, both
//! baseline features of those targets). Unit tests below require the
//! SIMD kernels to match the reference sample for sample.
//!
//! Kernels read the reference plane in place. Only a block whose
//! filter window (plus the SIMD over-read margin) crosses the plane
//! boundary is first copied into a small window with clamped
//! coordinates (8-228/8-229, 8-239/8-240).

#[cfg(test)]
use crate::picture::Plane;
use crate::picture::PlaneRef;

/// Bytes a luma kernel may read past column `x + w + 2` of the last
/// filter row: 16-byte loads that start two columns left of each
/// 8-column chunk.
const LUMA_OVERREAD: usize = 24;
/// Row stride of the clamped luma window: (16 + 5) columns plus the
/// over-read margin.
const LUMA_WS: usize = 32;
/// Bytes a chroma kernel reads per row starting at column `x`: two
/// 8-byte loads at x and x + 1.
const CHROMA_OVERREAD: usize = 9;
const CHROMA_WS: usize = 16;

#[inline]
fn tap(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
    a - 5 * b + 20 * c + 20 * d - 5 * e + f
}

#[inline]
fn clip(v: i32) -> i32 {
    v.clamp(0, 255)
}

/// Scalar luma interpolation. `src[base]` is full sample G of the
/// block's top-left output; rows are `stride` apart and the window
/// (-2..w+3, -2..h+3) around the block must be readable. Positions
/// follow Figure 8-4 and equations 8-243 to 8-261.
#[allow(clippy::too_many_arguments)]
pub fn luma_scalar(
    src: &[u8],
    base: usize,
    stride: usize,
    w: usize,
    h: usize,
    fx: usize,
    fy: usize,
    out: &mut [u8],
    ostride: usize,
) {
    let px = |x: isize, y: isize| -> i32 {
        src[(base as isize + y * stride as isize + x) as usize] as i32
    };
    let hor = |x: isize, y: isize| {
        tap(
            px(x - 2, y),
            px(x - 1, y),
            px(x, y),
            px(x + 1, y),
            px(x + 2, y),
            px(x + 3, y),
        )
    };
    let ver = |x: isize, y: isize| {
        tap(
            px(x, y - 2),
            px(x, y - 1),
            px(x, y),
            px(x, y + 1),
            px(x, y + 2),
            px(x, y + 3),
        )
    };
    let b = |x, y| clip((hor(x, y) + 16) >> 5);
    let hh = |x, y| clip((ver(x, y) + 16) >> 5);
    let j = |x, y| {
        let t = |r| hor(x, r);
        clip((tap(t(y - 2), t(y - 1), t(y), t(y + 1), t(y + 2), t(y + 3)) + 512) >> 10)
    };
    let avg = |p: i32, q: i32| (p + q + 1) >> 1;
    for yy in 0..h {
        for xx in 0..w {
            let (x, y) = (xx as isize, yy as isize);
            let v = match (fx, fy) {
                (0, 0) => px(x, y),
                (1, 0) => avg(b(x, y), px(x, y)),
                (2, 0) => b(x, y),
                (3, 0) => avg(b(x, y), px(x + 1, y)),
                (0, 1) => avg(hh(x, y), px(x, y)),
                (0, 2) => hh(x, y),
                (0, 3) => avg(hh(x, y), px(x, y + 1)),
                (1, 1) => avg(b(x, y), hh(x, y)),
                (3, 1) => avg(b(x, y), hh(x + 1, y)),
                (1, 3) => avg(b(x, y + 1), hh(x, y)),
                (3, 3) => avg(b(x, y + 1), hh(x + 1, y)),
                (2, 1) => avg(j(x, y), b(x, y)),
                (2, 3) => avg(j(x, y), b(x, y + 1)),
                (1, 2) => avg(j(x, y), hh(x, y)),
                (3, 2) => avg(j(x, y), hh(x + 1, y)),
                _ => j(x, y),
            };
            out[yy * ostride + xx] = v as u8;
        }
    }
}

/// Scalar 4:2:0 chroma interpolation (8-266): `src[base]` is sample A
/// of the top-left output; (w+1)x(h+1) samples must be readable.
#[allow(clippy::too_many_arguments)]
pub fn chroma_scalar(
    src: &[u8],
    base: usize,
    stride: usize,
    w: usize,
    h: usize,
    fx: i32,
    fy: i32,
    out: &mut [u8],
    ostride: usize,
) {
    let (wa, wb, wc, wd) = ((8 - fx) * (8 - fy), fx * (8 - fy), (8 - fx) * fy, fx * fy);
    for yy in 0..h {
        for xx in 0..w {
            let k = base + yy * stride + xx;
            let v = (wa * src[k] as i32
                + wb * src[k + 1] as i32
                + wc * src[k + stride] as i32
                + wd * src[k + stride + 1] as i32
                + 32)
                >> 6;
            out[yy * ostride + xx] = v as u8;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn luma_kernel(
    src: &[u8],
    base: usize,
    stride: usize,
    w: usize,
    h: usize,
    fx: usize,
    fy: usize,
    out: &mut [u8],
    ostride: usize,
) {
    // The SIMD kernels read through raw pointers: check the whole window
    // once here so they can never touch memory outside `src` / `out`.
    assert!(
        matches!(w, 4 | 8 | 16)
            && h <= 16
            && base >= 2 * stride + 2
            && base + (h + 2) * stride + w + LUMA_OVERREAD <= src.len()
            && h >= 1
            && ostride >= w
            && out.len() >= (h - 1) * ostride + w
    );
    #[cfg(target_arch = "aarch64")]
    // SAFETY: bounds asserted above; NEON is a baseline aarch64 feature.
    unsafe {
        neon::luma(
            src.as_ptr().add(base),
            stride,
            w,
            h,
            fx,
            fy,
            out.as_mut_ptr(),
            ostride,
        );
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: bounds asserted above; SSE2 is a baseline x86_64 feature.
    unsafe {
        sse2::luma(
            src.as_ptr().add(base),
            stride,
            w,
            h,
            fx,
            fy,
            out.as_mut_ptr(),
            ostride,
        );
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    luma_scalar(src, base, stride, w, h, fx, fy, out, ostride);
}

#[allow(clippy::too_many_arguments)]
fn chroma_kernel(
    src: &[u8],
    base: usize,
    stride: usize,
    w: usize,
    h: usize,
    fx: i32,
    fy: i32,
    out: &mut [u8],
    ostride: usize,
) {
    assert!(
        matches!(w, 2 | 4 | 8)
            && h <= 8
            && base + h * stride + CHROMA_OVERREAD <= src.len()
            && h >= 1
            && ostride >= w
            && out.len() >= (h - 1) * ostride + w
    );
    #[cfg(target_arch = "aarch64")]
    // SAFETY: bounds asserted above; NEON is a baseline aarch64 feature.
    unsafe {
        neon::chroma(
            src.as_ptr().add(base),
            stride,
            w,
            h,
            fx,
            fy,
            out.as_mut_ptr(),
            ostride,
        );
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: bounds asserted above; SSE2 is a baseline x86_64 feature.
    unsafe {
        sse2::chroma(
            src.as_ptr().add(base),
            stride,
            w,
            h,
            fx,
            fy,
            out.as_mut_ptr(),
            ostride,
        );
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    chroma_scalar(src, base, stride, w, h, fx, fy, out, ostride);
}

/// Luma prediction for a w x h block at integer position (x, y) with
/// quarter-sample motion vector `mv`; output in `out` (stride w).
#[allow(clippy::too_many_arguments)]
pub fn mc_luma(
    plane: PlaneRef,
    x: i32,
    y: i32,
    w: usize,
    h: usize,
    mv: [i32; 2],
    out: &mut [u8],
    ostride: usize,
) {
    let xi = x + (mv[0] >> 2);
    let yi = y + (mv[1] >> 2);
    let fx = (mv[0] & 3) as usize;
    let fy = (mv[1] & 3) as usize;
    let pw = plane.width as i32;
    let ph = plane.height as i32;
    let inside = xi >= 2
        && yi >= 2
        && xi + w as i32 + 3 <= pw
        && yi + h as i32 + 3 <= ph
        && (yi as usize + h + 2) * plane.width + xi as usize + w + LUMA_OVERREAD
            <= plane.data.len();
    if inside {
        let base = yi as usize * plane.width + xi as usize;
        luma_kernel(&plane.data, base, plane.width, w, h, fx, fy, out, ostride);
        return;
    }
    // Window rows/columns -2..w+3 with clamped coordinates.
    let mut win = [0u8; LUMA_WS * 21 + LUMA_OVERREAD];
    for r in 0..h + 5 {
        let sy = (yi - 2 + r as i32).clamp(0, ph - 1) as usize;
        let row = &plane.data[sy * plane.width..][..plane.width];
        for c in 0..w + 5 {
            let sx = (xi - 2 + c as i32).clamp(0, pw - 1) as usize;
            win[r * LUMA_WS + c] = row[sx];
        }
    }
    luma_kernel(&win, 2 * LUMA_WS + 2, LUMA_WS, w, h, fx, fy, out, ostride);
}

/// 4:2:0 chroma prediction for a cw x ch block at chroma position
/// (cx, cy); `mv` is the luma vector, i.e. eighth-sample chroma units.
#[allow(clippy::too_many_arguments)]
pub fn mc_chroma(
    plane: PlaneRef,
    cx: i32,
    cy: i32,
    cw: usize,
    ch: usize,
    mv: [i32; 2],
    out: &mut [u8],
    ostride: usize,
) {
    let xi = cx + (mv[0] >> 3);
    let yi = cy + (mv[1] >> 3);
    let fx = mv[0] & 7;
    let fy = mv[1] & 7;
    let pw = plane.width as i32;
    let ph = plane.height as i32;
    let inside = xi >= 0
        && yi >= 0
        && xi + cw as i32 + 1 <= pw
        && yi + ch as i32 + 1 <= ph
        && (yi as usize + ch) * plane.width + xi as usize + CHROMA_OVERREAD <= plane.data.len();
    if inside {
        let base = yi as usize * plane.width + xi as usize;
        chroma_kernel(&plane.data, base, plane.width, cw, ch, fx, fy, out, ostride);
        return;
    }
    let mut win = [0u8; CHROMA_WS * 9 + CHROMA_OVERREAD];
    for r in 0..=ch {
        let sy = (yi + r as i32).clamp(0, ph - 1) as usize;
        let row = &plane.data[sy * plane.width..][..plane.width];
        for c in 0..=cw {
            let sx = (xi + c as i32).clamp(0, pw - 1) as usize;
            win[r * CHROMA_WS + c] = row[sx];
        }
    }
    chroma_kernel(&win, 0, CHROMA_WS, cw, ch, fx, fy, out, ostride);
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    /// Unrounded horizontal 6-tap sums for the 8 samples starting at `p`
    /// (reads p-2 .. p+13). Range -2550..=10710 fits i16.
    #[inline(always)]
    unsafe fn h6(p: *const u8) -> int16x8_t {
        unsafe {
            let s = vld1q_u8(p.sub(2));
            let a = vget_low_u8(s);
            let b = vget_low_u8(vextq_u8::<1>(s, s));
            let c = vget_low_u8(vextq_u8::<2>(s, s));
            let d = vget_low_u8(vextq_u8::<3>(s, s));
            let e = vget_low_u8(vextq_u8::<4>(s, s));
            let f = vget_low_u8(vextq_u8::<5>(s, s));
            combine(a, b, c, d, e, f)
        }
    }

    /// Unrounded vertical 6-tap sums for the 8 samples starting at `p`.
    #[inline(always)]
    unsafe fn v6(p: *const u8, s: usize) -> int16x8_t {
        unsafe {
            let a = vld1_u8(p.sub(2 * s));
            let b = vld1_u8(p.sub(s));
            let c = vld1_u8(p);
            let d = vld1_u8(p.add(s));
            let e = vld1_u8(p.add(2 * s));
            let f = vld1_u8(p.add(3 * s));
            combine(a, b, c, d, e, f)
        }
    }

    #[inline(always)]
    unsafe fn combine(
        a: uint8x8_t,
        b: uint8x8_t,
        c: uint8x8_t,
        d: uint8x8_t,
        e: uint8x8_t,
        f: uint8x8_t,
    ) -> int16x8_t {
        unsafe {
            let af = vreinterpretq_s16_u16(vaddl_u8(a, f));
            let be = vreinterpretq_s16_u16(vaddl_u8(b, e));
            let cd = vreinterpretq_s16_u16(vaddl_u8(c, d));
            vmlaq_n_s16(vmlsq_n_s16(af, be, 5), cd, 20)
        }
    }

    /// Centre sample j from six consecutive unrounded horizontal sums
    /// (8-249, 8-250): widened to i32, rounded by 512 and clipped.
    #[inline(always)]
    unsafe fn jv(t: &[int16x8_t]) -> uint8x8_t {
        unsafe {
            let lo = {
                let af = vaddl_s16(vget_low_s16(t[0]), vget_low_s16(t[5]));
                let be = vaddl_s16(vget_low_s16(t[1]), vget_low_s16(t[4]));
                let cd = vaddl_s16(vget_low_s16(t[2]), vget_low_s16(t[3]));
                vmlaq_n_s32(vmlsq_n_s32(af, be, 5), cd, 20)
            };
            let hi = {
                let af = vaddl_high_s16(t[0], t[5]);
                let be = vaddl_high_s16(t[1], t[4]);
                let cd = vaddl_high_s16(t[2], t[3]);
                vmlaq_n_s32(vmlsq_n_s32(af, be, 5), cd, 20)
            };
            vqmovn_u16(vcombine_u16(
                vqrshrun_n_s32::<10>(lo),
                vqrshrun_n_s32::<10>(hi),
            ))
        }
    }

    #[inline(always)]
    unsafe fn half(raw: int16x8_t) -> uint8x8_t {
        unsafe { vqrshrun_n_s16::<5>(raw) }
    }

    #[inline(always)]
    unsafe fn store(out: *mut u8, v: uint8x8_t, n: usize) {
        unsafe {
            if n >= 8 {
                vst1_u8(out, v);
            } else {
                let x = vget_lane_u32::<0>(vreinterpret_u32_u8(v));
                (out as *mut u32).write_unaligned(x);
            }
        }
    }

    /// # Safety
    /// `p` points at G of the block's top-left sample, with rows -2..h+3
    /// and columns -2..w+21 readable; `out` holds w*h bytes; w is 4, 8
    /// or 16.
    pub unsafe fn luma(
        p: *const u8,
        s: usize,
        w: usize,
        h: usize,
        fx: usize,
        fy: usize,
        out: *mut u8,
        os: usize,
    ) {
        unsafe {
            let n = w.min(8);
            for c in (0..w).step_by(8) {
                let p = p.add(c);
                let o = out.add(c);
                let mut t = [vdupq_n_s16(0); 21];
                let needs_j = matches!((fx, fy), (2, 1..=3) | (1 | 3, 2));
                if needs_j {
                    for (r, tr) in t.iter_mut().enumerate().take(h + 5) {
                        *tr = h6(p.add(r * s).sub(2 * s));
                    }
                }
                for yy in 0..h {
                    let r = p.add(yy * s);
                    let v = match (fx, fy) {
                        (0, 0) => vld1_u8(r),
                        (1, 0) => vrhadd_u8(half(h6(r)), vld1_u8(r)),
                        (2, 0) => half(h6(r)),
                        (3, 0) => vrhadd_u8(half(h6(r)), vld1_u8(r.add(1))),
                        (0, 1) => vrhadd_u8(half(v6(r, s)), vld1_u8(r)),
                        (0, 2) => half(v6(r, s)),
                        (0, 3) => vrhadd_u8(half(v6(r, s)), vld1_u8(r.add(s))),
                        (1, 1) => vrhadd_u8(half(h6(r)), half(v6(r, s))),
                        (3, 1) => vrhadd_u8(half(h6(r)), half(v6(r.add(1), s))),
                        (1, 3) => vrhadd_u8(half(h6(r.add(s))), half(v6(r, s))),
                        (3, 3) => vrhadd_u8(half(h6(r.add(s))), half(v6(r.add(1), s))),
                        (2, 1) => vrhadd_u8(jv(&t[yy..]), half(t[yy + 2])),
                        (2, 3) => vrhadd_u8(jv(&t[yy..]), half(t[yy + 3])),
                        (1, 2) => vrhadd_u8(jv(&t[yy..]), half(v6(r, s))),
                        (3, 2) => vrhadd_u8(jv(&t[yy..]), half(v6(r.add(1), s))),
                        _ => jv(&t[yy..]),
                    };
                    store(o.add(yy * os), v, n);
                }
            }
        }
    }

    /// # Safety
    /// `p` points at A of the top-left output, rows 0..=h with 9 bytes
    /// readable from each; `out` holds w*h bytes; w is 2, 4 or 8.
    pub unsafe fn chroma(
        p: *const u8,
        s: usize,
        w: usize,
        h: usize,
        fx: i32,
        fy: i32,
        out: *mut u8,
        os: usize,
    ) {
        unsafe {
            let wa = vdup_n_u8(((8 - fx) * (8 - fy)) as u8);
            let wb = vdup_n_u8((fx * (8 - fy)) as u8);
            let wc = vdup_n_u8(((8 - fx) * fy) as u8);
            let wd = vdup_n_u8((fx * fy) as u8);
            let mut top_a = vld1_u8(p);
            let mut top_b = vld1_u8(p.add(1));
            for yy in 0..h {
                let r = p.add((yy + 1) * s);
                let bot_a = vld1_u8(r);
                let bot_b = vld1_u8(r.add(1));
                let mut acc = vmull_u8(top_a, wa);
                acc = vmlal_u8(acc, top_b, wb);
                acc = vmlal_u8(acc, bot_a, wc);
                acc = vmlal_u8(acc, bot_b, wd);
                let v = vrshrn_n_u16::<6>(acc);
                let o = out.add(yy * os);
                match w {
                    8 => vst1_u8(o, v),
                    4 => {
                        (o as *mut u32).write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(v)))
                    }
                    _ => {
                        (o as *mut u16).write_unaligned(vget_lane_u16::<0>(vreinterpret_u16_u8(v)))
                    }
                }
                top_a = bot_a;
                top_b = bot_b;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn widen(x: __m128i) -> __m128i {
        unsafe { _mm_unpacklo_epi8(x, _mm_setzero_si128()) }
    }

    #[inline(always)]
    unsafe fn load8(p: *const u8) -> __m128i {
        unsafe { _mm_loadl_epi64(p as *const __m128i) }
    }

    #[inline(always)]
    unsafe fn combine(
        a: __m128i,
        b: __m128i,
        c: __m128i,
        d: __m128i,
        e: __m128i,
        f: __m128i,
    ) -> __m128i {
        unsafe {
            let af = _mm_add_epi16(a, f);
            let be = _mm_add_epi16(b, e);
            let cd = _mm_add_epi16(c, d);
            let t = _mm_sub_epi16(af, _mm_mullo_epi16(be, _mm_set1_epi16(5)));
            _mm_add_epi16(t, _mm_mullo_epi16(cd, _mm_set1_epi16(20)))
        }
    }

    /// Unrounded horizontal 6-tap sums (i16 x 8) for the 8 samples at `p`.
    #[inline(always)]
    unsafe fn h6(p: *const u8) -> __m128i {
        unsafe {
            let s = _mm_loadu_si128(p.sub(2) as *const __m128i);
            combine(
                widen(s),
                widen(_mm_srli_si128::<1>(s)),
                widen(_mm_srli_si128::<2>(s)),
                widen(_mm_srli_si128::<3>(s)),
                widen(_mm_srli_si128::<4>(s)),
                widen(_mm_srli_si128::<5>(s)),
            )
        }
    }

    #[inline(always)]
    unsafe fn v6(p: *const u8, s: usize) -> __m128i {
        unsafe {
            combine(
                widen(load8(p.sub(2 * s))),
                widen(load8(p.sub(s))),
                widen(load8(p)),
                widen(load8(p.add(s))),
                widen(load8(p.add(2 * s))),
                widen(load8(p.add(3 * s))),
            )
        }
    }

    /// Rounded, clipped half sample in the low 8 bytes.
    #[inline(always)]
    unsafe fn half(raw: __m128i) -> __m128i {
        unsafe {
            let v = _mm_srai_epi16::<5>(_mm_add_epi16(raw, _mm_set1_epi16(16)));
            _mm_packus_epi16(v, v)
        }
    }

    #[inline(always)]
    unsafe fn tap32(
        a: __m128i,
        b: __m128i,
        c: __m128i,
        d: __m128i,
        e: __m128i,
        f: __m128i,
    ) -> __m128i {
        unsafe {
            let af = _mm_add_epi32(a, f);
            let be = _mm_add_epi32(b, e);
            let cd = _mm_add_epi32(c, d);
            let be5 = _mm_add_epi32(_mm_slli_epi32::<2>(be), be);
            let cd20 = _mm_add_epi32(_mm_slli_epi32::<4>(cd), _mm_slli_epi32::<2>(cd));
            _mm_add_epi32(_mm_sub_epi32(af, be5), cd20)
        }
    }

    #[inline(always)]
    unsafe fn lo32(x: __m128i) -> __m128i {
        unsafe { _mm_srai_epi32::<16>(_mm_unpacklo_epi16(x, x)) }
    }

    #[inline(always)]
    unsafe fn hi32(x: __m128i) -> __m128i {
        unsafe { _mm_srai_epi32::<16>(_mm_unpackhi_epi16(x, x)) }
    }

    /// Centre sample j from six unrounded horizontal sums.
    #[inline(always)]
    unsafe fn jv(t: &[__m128i]) -> __m128i {
        unsafe {
            let lo = tap32(
                lo32(t[0]),
                lo32(t[1]),
                lo32(t[2]),
                lo32(t[3]),
                lo32(t[4]),
                lo32(t[5]),
            );
            let hi = tap32(
                hi32(t[0]),
                hi32(t[1]),
                hi32(t[2]),
                hi32(t[3]),
                hi32(t[4]),
                hi32(t[5]),
            );
            let r = _mm_set1_epi32(512);
            let lo = _mm_srai_epi32::<10>(_mm_add_epi32(lo, r));
            let hi = _mm_srai_epi32::<10>(_mm_add_epi32(hi, r));
            let v = _mm_packs_epi32(lo, hi);
            _mm_packus_epi16(v, v)
        }
    }

    #[inline(always)]
    unsafe fn store(out: *mut u8, v: __m128i, n: usize) {
        unsafe {
            if n >= 8 {
                _mm_storel_epi64(out as *mut __m128i, v);
            } else {
                (out as *mut i32).write_unaligned(_mm_cvtsi128_si32(v));
            }
        }
    }

    /// # Safety
    /// Same contract as the NEON kernel.
    pub unsafe fn luma(
        p: *const u8,
        s: usize,
        w: usize,
        h: usize,
        fx: usize,
        fy: usize,
        out: *mut u8,
        os: usize,
    ) {
        unsafe {
            let n = w.min(8);
            for c in (0..w).step_by(8) {
                let p = p.add(c);
                let o = out.add(c);
                let mut t = [_mm_setzero_si128(); 21];
                if matches!((fx, fy), (2, 1..=3) | (1 | 3, 2)) {
                    for (r, tr) in t.iter_mut().enumerate().take(h + 5) {
                        *tr = h6(p.add(r * s).sub(2 * s));
                    }
                }
                for yy in 0..h {
                    let r = p.add(yy * s);
                    let v = match (fx, fy) {
                        (0, 0) => load8(r),
                        (1, 0) => _mm_avg_epu8(half(h6(r)), load8(r)),
                        (2, 0) => half(h6(r)),
                        (3, 0) => _mm_avg_epu8(half(h6(r)), load8(r.add(1))),
                        (0, 1) => _mm_avg_epu8(half(v6(r, s)), load8(r)),
                        (0, 2) => half(v6(r, s)),
                        (0, 3) => _mm_avg_epu8(half(v6(r, s)), load8(r.add(s))),
                        (1, 1) => _mm_avg_epu8(half(h6(r)), half(v6(r, s))),
                        (3, 1) => _mm_avg_epu8(half(h6(r)), half(v6(r.add(1), s))),
                        (1, 3) => _mm_avg_epu8(half(h6(r.add(s))), half(v6(r, s))),
                        (3, 3) => _mm_avg_epu8(half(h6(r.add(s))), half(v6(r.add(1), s))),
                        (2, 1) => _mm_avg_epu8(jv(&t[yy..]), half(t[yy + 2])),
                        (2, 3) => _mm_avg_epu8(jv(&t[yy..]), half(t[yy + 3])),
                        (1, 2) => _mm_avg_epu8(jv(&t[yy..]), half(v6(r, s))),
                        (3, 2) => _mm_avg_epu8(jv(&t[yy..]), half(v6(r.add(1), s))),
                        _ => jv(&t[yy..]),
                    };
                    store(o.add(yy * os), v, n);
                }
            }
        }
    }

    /// # Safety
    /// Same contract as the NEON kernel.
    pub unsafe fn chroma(
        p: *const u8,
        s: usize,
        w: usize,
        h: usize,
        fx: i32,
        fy: i32,
        out: *mut u8,
        os: usize,
    ) {
        unsafe {
            let wa = _mm_set1_epi16(((8 - fx) * (8 - fy)) as i16);
            let wb = _mm_set1_epi16((fx * (8 - fy)) as i16);
            let wc = _mm_set1_epi16(((8 - fx) * fy) as i16);
            let wd = _mm_set1_epi16((fx * fy) as i16);
            let mut top_a = widen(load8(p));
            let mut top_b = widen(load8(p.add(1)));
            for yy in 0..h {
                let r = p.add((yy + 1) * s);
                let bot_a = widen(load8(r));
                let bot_b = widen(load8(r.add(1)));
                let mut acc = _mm_mullo_epi16(top_a, wa);
                acc = _mm_add_epi16(acc, _mm_mullo_epi16(top_b, wb));
                acc = _mm_add_epi16(acc, _mm_mullo_epi16(bot_a, wc));
                acc = _mm_add_epi16(acc, _mm_mullo_epi16(bot_b, wd));
                let v = _mm_srli_epi16::<6>(_mm_add_epi16(acc, _mm_set1_epi16(32)));
                let v = _mm_packus_epi16(v, v);
                let o = out.add(yy * os);
                match w {
                    8 => _mm_storel_epi64(o as *mut __m128i, v),
                    4 => (o as *mut i32).write_unaligned(_mm_cvtsi128_si32(v)),
                    _ => (o as *mut u16).write_unaligned(_mm_cvtsi128_si32(v) as u16),
                }
                top_a = bot_a;
                top_b = bot_b;
            }
        }
    }
}

/// One explicit/implicit weight (8.4.2.3): weight w, offset o, logWD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weight {
    pub w: i32,
    pub o: i32,
    pub log_wd: u32,
}

/// Single-list weighted prediction (8-270, 8-271).
pub fn weight_uni(dst: &mut [u8], src: &[u8], wt: Weight) {
    if wt.log_wd >= 1 {
        let round = 1 << (wt.log_wd - 1);
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = clip(((s as i32 * wt.w + round) >> wt.log_wd) + wt.o) as u8;
        }
    } else {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = clip(s as i32 * wt.w + wt.o) as u8;
        }
    }
}

/// Bi-predictive weighted prediction (8-272).
pub fn weight_bi(dst: &mut [u8], a: &[u8], b: &[u8], w0: Weight, w1: Weight) {
    let log_wd = w0.log_wd;
    let round = 1 << log_wd;
    let off = (w0.o + w1.o + 1) >> 1;
    for ((d, &p0), &p1) in dst.iter_mut().zip(a).zip(b) {
        *d = clip(((p0 as i32 * w0.w + p1 as i32 * w1.w + round) >> (log_wd + 1)) + off) as u8;
    }
}

/// Default bi-prediction average (8-269).
pub fn average(dst: &mut [u8], a: &[u8], b: &[u8]) {
    for ((d, &p0), &p1) in dst.iter_mut().zip(a).zip(b) {
        *d = ((p0 as u16 + p1 as u16 + 1) >> 1) as u8;
    }
}

/// Which combination of the two prediction blocks to write.
#[derive(Clone, Copy, Debug)]
pub enum Combine {
    /// Default bi-prediction average (8-269).
    Average,
    /// Explicit or implicit bi-predictive weights (8-272).
    Bi(Weight, Weight),
    /// Single-list explicit weight (8-270, 8-271) applied to block `a`.
    Uni(Weight),
}

/// Combine w x h prediction blocks `a` and `b` (rows `w` apart, each
/// readable for at least 8 bytes per row) into `dst` (rows `ds` apart).
pub fn combine_block(
    dst: &mut [u8],
    ds: usize,
    a: &[u8],
    b: &[u8],
    w: usize,
    h: usize,
    op: Combine,
) {
    let need = (h - 1) * w + w.max(8);
    assert!(
        matches!(w, 2 | 4 | 8 | 16)
            && h >= 1
            && a.len() >= need
            && b.len() >= need
            && ds >= w
            && dst.len() >= (h - 1) * ds + w
    );
    #[cfg(target_arch = "aarch64")]
    // SAFETY: bounds asserted above; NEON is a baseline aarch64 feature.
    unsafe {
        neon_w::combine(dst.as_mut_ptr(), ds, a.as_ptr(), b.as_ptr(), w, h, op)
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: bounds asserted above; SSE2 is a baseline x86_64 feature.
    unsafe {
        sse2_w::combine(dst.as_mut_ptr(), ds, a.as_ptr(), b.as_ptr(), w, h, op)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    combine_block_scalar(dst, ds, a, b, w, h, op)
}

/// Scalar reference for [`combine_block`].
pub fn combine_block_scalar(
    dst: &mut [u8],
    ds: usize,
    a: &[u8],
    b: &[u8],
    w: usize,
    h: usize,
    op: Combine,
) {
    for yy in 0..h {
        let d = &mut dst[yy * ds..yy * ds + w];
        let (ra, rb) = (&a[yy * w..yy * w + w], &b[yy * w..yy * w + w]);
        match op {
            Combine::Average => average(d, ra, rb),
            Combine::Bi(w0, w1) => weight_bi(d, ra, rb, w0, w1),
            Combine::Uni(wt) => weight_uni(d, ra, wt),
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_w {
    use super::{Combine, Weight};
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn store(o: *mut u8, v: uint8x8_t, n: usize) {
        unsafe {
            match n {
                8 => vst1_u8(o, v),
                4 => (o as *mut u32).write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(v))),
                _ => (o as *mut u16).write_unaligned(vget_lane_u16::<0>(vreinterpret_u16_u8(v))),
            }
        }
    }

    /// ((a*wa + b*wb + round) >> shift) + off, clipped, for 8 samples.
    #[inline(always)]
    unsafe fn weigh(
        a: uint8x8_t,
        b: uint8x8_t,
        wa: i16,
        wb: i16,
        round: int32x4_t,
        shift: int32x4_t,
        off: int32x4_t,
    ) -> uint8x8_t {
        unsafe {
            let a = vreinterpretq_s16_u16(vmovl_u8(a));
            let b = vreinterpretq_s16_u16(vmovl_u8(b));
            let lo = vmlal_n_s16(vmull_n_s16(vget_low_s16(a), wa), vget_low_s16(b), wb);
            let hi = vmlal_n_s16(vmull_n_s16(vget_high_s16(a), wa), vget_high_s16(b), wb);
            let lo = vaddq_s32(vshlq_s32(vaddq_s32(lo, round), shift), off);
            let hi = vaddq_s32(vshlq_s32(vaddq_s32(hi, round), shift), off);
            vqmovun_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)))
        }
    }

    pub unsafe fn combine(
        d: *mut u8,
        ds: usize,
        a: *const u8,
        b: *const u8,
        w: usize,
        h: usize,
        op: Combine,
    ) {
        unsafe {
            // Weighted forms as (a*wa + b*wb + round) >> shift, + off.
            let (wa, wb, round, shift, off) = match op {
                Combine::Average => (0, 0, 0, 0, 0),
                Combine::Bi(w0, w1) => (
                    w0.w,
                    w1.w,
                    1 << w0.log_wd,
                    w0.log_wd as i32 + 1,
                    (w0.o + w1.o + 1) >> 1,
                ),
                Combine::Uni(Weight { w, o, log_wd }) => (
                    w,
                    0,
                    if log_wd >= 1 { 1 << (log_wd - 1) } else { 0 },
                    log_wd as i32,
                    o,
                ),
            };
            let (round, shift, off) = (vdupq_n_s32(round), vdupq_n_s32(-shift), vdupq_n_s32(off));
            let n = w.min(8);
            for yy in 0..h {
                for c in (0..w).step_by(8) {
                    let pa = vld1_u8(a.add(yy * w + c));
                    let pb = vld1_u8(b.add(yy * w + c));
                    let v = match op {
                        Combine::Average => vrhadd_u8(pa, pb),
                        _ => weigh(pa, pb, wa as i16, wb as i16, round, shift, off),
                    };
                    store(d.add(yy * ds + c), v, n);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2_w {
    use super::{Combine, Weight};
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn store(o: *mut u8, v: __m128i, n: usize) {
        unsafe {
            match n {
                8 => _mm_storel_epi64(o as *mut __m128i, v),
                4 => (o as *mut i32).write_unaligned(_mm_cvtsi128_si32(v)),
                _ => (o as *mut u16).write_unaligned(_mm_cvtsi128_si32(v) as u16),
            }
        }
    }

    /// 32-bit products of 8 i16 lanes by a constant: (low 4, high 4).
    #[inline(always)]
    unsafe fn mul32(x: __m128i, k: __m128i) -> (__m128i, __m128i) {
        unsafe {
            let lo = _mm_mullo_epi16(x, k);
            let hi = _mm_mulhi_epi16(x, k);
            (_mm_unpacklo_epi16(lo, hi), _mm_unpackhi_epi16(lo, hi))
        }
    }

    pub unsafe fn combine(
        d: *mut u8,
        ds: usize,
        a: *const u8,
        b: *const u8,
        w: usize,
        h: usize,
        op: Combine,
    ) {
        unsafe {
            let (wa, wb, round, shift, off) = match op {
                Combine::Average => (0, 0, 0, 0, 0),
                Combine::Bi(w0, w1) => (
                    w0.w,
                    w1.w,
                    1 << w0.log_wd,
                    w0.log_wd as i64 + 1,
                    (w0.o + w1.o + 1) >> 1,
                ),
                Combine::Uni(Weight { w, o, log_wd }) => (
                    w,
                    0,
                    if log_wd >= 1 { 1 << (log_wd - 1) } else { 0 },
                    log_wd as i64,
                    o,
                ),
            };
            let z = _mm_setzero_si128();
            let (ka, kb) = (_mm_set1_epi16(wa as i16), _mm_set1_epi16(wb as i16));
            let (round, off) = (_mm_set1_epi32(round), _mm_set1_epi32(off));
            let count = _mm_cvtsi64_si128(shift);
            let n = w.min(8);
            for yy in 0..h {
                for c in (0..w).step_by(8) {
                    let pa = _mm_loadl_epi64(a.add(yy * w + c) as *const __m128i);
                    let pb = _mm_loadl_epi64(b.add(yy * w + c) as *const __m128i);
                    let v = match op {
                        Combine::Average => _mm_avg_epu8(pa, pb),
                        _ => {
                            let (al, ah) = mul32(_mm_unpacklo_epi8(pa, z), ka);
                            let (bl, bh) = mul32(_mm_unpacklo_epi8(pb, z), kb);
                            let f = |p: __m128i, q: __m128i| {
                                _mm_add_epi32(
                                    _mm_sra_epi32(_mm_add_epi32(_mm_add_epi32(p, q), round), count),
                                    off,
                                )
                            };
                            let v = _mm_packs_epi32(f(al, bl), f(ah, bh));
                            _mm_packus_epi16(v, v)
                        }
                    };
                    store(d.add(yy * ds + c), v, n);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(w: usize, h: usize) -> Plane {
        let mut p = Plane::new(w, h);
        for y in 0..h {
            for x in 0..w {
                p.data[y * w + x] = ((x * 7 + y * 3) % 251) as u8;
            }
        }
        p
    }

    fn noise(w: usize, h: usize, seed: u32) -> Plane {
        let mut p = Plane::new(w, h);
        let mut s = seed;
        for v in p.data.iter_mut() {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            *v = (s >> 16) as u8;
        }
        p
    }

    /// Reference: clamp every coordinate, then apply the scalar formula.
    fn luma_reference(plane: &Plane, x: i32, y: i32, w: usize, h: usize, mv: [i32; 2]) -> Vec<u8> {
        let (xi, yi) = (x + (mv[0] >> 2), y + (mv[1] >> 2));
        let ws = w + 5;
        let mut win = vec![0u8; ws * (h + 5)];
        for r in 0..h + 5 {
            for c in 0..ws {
                let sx = (xi - 2 + c as i32).clamp(0, plane.width as i32 - 1) as usize;
                let sy = (yi - 2 + r as i32).clamp(0, plane.height as i32 - 1) as usize;
                win[r * ws + c] = plane.data[sy * plane.width + sx];
            }
        }
        let mut out = vec![0u8; w * h];
        luma_scalar(
            &win,
            2 * ws + 2,
            ws,
            w,
            h,
            (mv[0] & 3) as usize,
            (mv[1] & 3) as usize,
            &mut out,
            w,
        );
        out
    }

    fn chroma_reference(
        plane: &Plane,
        x: i32,
        y: i32,
        w: usize,
        h: usize,
        mv: [i32; 2],
    ) -> Vec<u8> {
        let (xi, yi) = (x + (mv[0] >> 3), y + (mv[1] >> 3));
        let ws = w + 1;
        let mut win = vec![0u8; ws * (h + 1)];
        for r in 0..=h {
            for c in 0..ws {
                let sx = (xi + c as i32).clamp(0, plane.width as i32 - 1) as usize;
                let sy = (yi + r as i32).clamp(0, plane.height as i32 - 1) as usize;
                win[r * ws + c] = plane.data[sy * plane.width + sx];
            }
        }
        let mut out = vec![0u8; w * h];
        chroma_scalar(&win, 0, ws, w, h, mv[0] & 7, mv[1] & 7, &mut out, w);
        out
    }

    const SHAPES: [(usize, usize); 7] =
        [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)];

    #[test]
    fn simd_luma_matches_scalar_for_every_position_and_shape() {
        // Saturating noise exercises the clipping paths; positions near and
        // past every edge exercise the clamped window.
        let plane = noise(48, 40, 7);
        for &(w, h) in &SHAPES {
            for fx in 0..4 {
                for fy in 0..4 {
                    for &(x, y) in &[(16, 16), (0, 0), (32, 24), (40, 32), (-20, 30), (44, -9)] {
                        for &(ix, iy) in &[(0, 0), (3, -2), (-3, 5)] {
                            let mv = [ix * 4 + fx, iy * 4 + fy];
                            let mut out = vec![0u8; w * h];
                            mc_luma(plane.view(), x, y, w, h, mv, &mut out, w);
                            assert_eq!(
                                out,
                                luma_reference(&plane, x, y, w, h, mv),
                                "{w}x{h} at ({x},{y}) mv {mv:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn simd_chroma_matches_scalar_for_every_position_and_shape() {
        let plane = noise(24, 20, 11);
        for &(w, h) in &[(8, 8), (8, 4), (4, 8), (4, 4), (4, 2), (2, 4), (2, 2)] {
            for fx in 0..8 {
                for fy in 0..8 {
                    for &(x, y) in &[(8, 8), (0, 0), (16, 12), (20, 16), (-9, 3), (22, -5)] {
                        let mv = [16 + fx, -8 + fy];
                        let mut out = vec![0u8; w * h];
                        mc_chroma(plane.view(), x, y, w, h, mv, &mut out, w);
                        assert_eq!(
                            out,
                            chroma_reference(&plane, x, y, w, h, mv),
                            "{w}x{h} at ({x},{y}) mv {mv:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn strided_output_leaves_other_samples_alone() {
        let plane = noise(48, 40, 3);
        for &(w, h) in &SHAPES {
            for (fx, fy) in [(0, 0), (1, 2), (2, 2), (3, 1)] {
                let mv = [8 + fx, 4 + fy];
                let mut big = vec![0xA5u8; 40 * 20];
                mc_luma(plane.view(), 9, 7, w, h, mv, &mut big[40 + 3..], 40);
                let want = luma_reference(&plane, 9, 7, w, h, mv);
                for (i, &v) in big.iter().enumerate() {
                    let (r, c) = (i / 40, i % 40);
                    if (1..1 + h).contains(&r) && (3..3 + w).contains(&c) {
                        assert_eq!(v, want[(r - 1) * w + c - 3]);
                    } else {
                        assert_eq!(v, 0xA5, "{w}x{h} wrote outside the block at {r},{c}");
                    }
                }
            }
        }
    }

    #[test]
    fn integer_vector_copies_samples() {
        let p = ramp(32, 32);
        let mut out = [0u8; 16];
        mc_luma(p.view(), 8, 8, 4, 4, [8, -4], &mut out, 4);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(out[y * 4 + x], p.data[(8 + y - 1) * 32 + 8 + x + 2]);
            }
        }
    }

    #[test]
    fn half_sample_of_flat_area_is_flat() {
        let mut p = Plane::new(32, 32);
        p.data.iter_mut().for_each(|v| *v = 77);
        let mut out = [0u8; 64];
        for fx in 0..4 {
            for fy in 0..4 {
                mc_luma(p.view(), 4, 4, 8, 8, [fx, fy], &mut out, 8);
                assert!(out.iter().all(|&v| v == 77), "({fx},{fy})");
            }
        }
    }

    #[test]
    fn chroma_eighth_sample_blend() {
        let mut p = Plane::new(8, 8);
        for y in 0..8 {
            for x in 0..8 {
                p.data[y * 8 + x] = if x < 4 { 0 } else { 64 };
            }
        }
        let mut out = [0u8; 2];
        // Position 3 + 4/8: halfway between 0 and 64.
        mc_chroma(p.view(), 3, 0, 2, 1, [4, 0], &mut out, 2);
        assert_eq!(out[0], 32);
    }

    #[test]
    fn simd_combine_matches_scalar() {
        let mut seed = 99u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 8) as i32
        };
        for _ in 0..3000 {
            let (w, h) = [
                (16, 16),
                (16, 8),
                (8, 16),
                (8, 8),
                (8, 4),
                (4, 8),
                (4, 4),
                (4, 2),
                (2, 4),
                (2, 2),
            ][rnd() as usize % 10];
            let a: Vec<u8> = (0..264).map(|_| rnd() as u8).collect();
            let b: Vec<u8> = (0..264).map(|_| rnd() as u8).collect();
            let log_wd = (rnd() % 8) as u32;
            let wt = |r: i32| Weight {
                w: r % 256 - 128,
                o: (r >> 8) % 256 - 128,
                log_wd,
            };
            let op = match rnd() % 3 {
                0 => Combine::Average,
                1 => Combine::Bi(wt(rnd()), wt(rnd())),
                _ => Combine::Uni(wt(rnd())),
            };
            let mut d1 = vec![7u8; 24 * 16];
            let mut d2 = d1.clone();
            combine_block(&mut d1, 24, &a, &b, w, h, op);
            combine_block_scalar(&mut d2, 24, &a, &b, w, h, op);
            assert_eq!(d1, d2, "{w}x{h} {op:?}");
        }
    }

    #[test]
    fn default_weights_are_identity() {
        let src: Vec<u8> = (0..=255).collect();
        let mut dst = vec![0u8; 256];
        for log_wd in 0..8 {
            weight_uni(
                &mut dst,
                &src,
                Weight {
                    w: 1 << log_wd,
                    o: 0,
                    log_wd,
                },
            );
            assert_eq!(dst, src);
        }
    }
}
