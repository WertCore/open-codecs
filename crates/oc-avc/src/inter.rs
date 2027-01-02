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

#[cfg(target_arch = "x86_64")]
use crate::avx2;
use crate::error::Result;
use crate::mbinfo::Mv;
#[cfg(test)]
use crate::picture::Plane;
use crate::picture::PlaneRef;
use crate::shared::SharedPicture;

/// Bytes a luma kernel may read past the last column of the block, by loads
/// of 16 bytes.
const LUMA_OVERREAD: usize = 24;
/// Row stride of the clamped luma window, whose rows are 16 + 5 samples and
/// room for copies of 32 samples at a time.
const LUMA_WS: usize = 64;
/// Bytes a chroma kernel reads per row starting at column `x`: two
/// 8-byte loads at x and x + 1, or one of 16 bytes with AVX2.
const CHROMA_OVERREAD: usize = if cfg!(target_arch = "x86_64") { 16 } else { 9 };
/// The same for 8 + 1 chroma samples.
const CHROMA_WS: usize = 32;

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
/// of the top-left output. A column more than `w` must be readable if `fx` is
/// not 0, and a row more than `h` if `fy` is not.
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
    // The samples to the right and below may not be there if they have no
    // weight.
    let (right, below) = ((fx != 0) as usize, if fy != 0 { stride } else { 0 });
    for yy in 0..h {
        for xx in 0..w {
            let k = base + yy * stride + xx;
            let v = (wa * src[k] as i32
                + wb * src[k + right] as i32
                + wc * src[k + below] as i32
                + wd * src[k + below + right] as i32
                + 32)
                >> 6;
            out[yy * ostride + xx] = v as u8;
        }
    }
}

/// Check the memory a kernel may touch and call the target's one. `$dst` is
/// written, or averaged with if `$avg`.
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
    avg: bool,
) {
    // The kernels read through raw pointers: check the whole window once
    // here so they can never touch memory outside `src` / `out`. Rows above
    // and below are only read to interpolate vertically.
    let (above, below) = if fy == 0 { (0, 0) } else { (2, 3) };
    assert!(
        matches!(w, 4 | 8 | 16)
            && (1..=16).contains(&h)
            && base >= above * stride + 2
            && base + (h - 1 + below) * stride + w + LUMA_OVERREAD <= src.len()
            && ostride >= w
            && out.len() >= (h - 1) * ostride + w
    );
    #[cfg(target_arch = "aarch64")]
    // SAFETY: bounds asserted above; NEON is a baseline aarch64 feature.
    unsafe {
        let (src, out) = (src.as_ptr().add(base), out.as_mut_ptr());
        neon::luma(src, stride, w, h, fx, fy, out, ostride, avg);
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: bounds asserted above; SSE2 is a baseline x86_64 feature, and
    // AVX2 is there if `available` says so.
    unsafe {
        let (src, out) = (src.as_ptr().add(base), out.as_mut_ptr());
        if avx2::available() && h % 2 == 0 {
            avx2::inter::luma(src, stride, w, h, fx, fy, out, ostride, avg);
        } else {
            sse2::luma(src, stride, w, h, fx, fy, out, ostride, avg);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let mut block = [0; 256];
        luma_scalar(src, base, stride, w, h, fx, fy, &mut block, w);
        put(out, ostride, &block, w, h, avg);
    }
}

/// The same for a block at the same place in both chroma planes.
#[allow(clippy::too_many_arguments)]
fn chroma_kernel(
    src: [&[u8]; 2],
    base: usize,
    stride: usize,
    w: usize,
    h: usize,
    fx: i32,
    fy: i32,
    out: [&mut [u8]; 2],
    ostride: usize,
    avg: bool,
) {
    let below = (fy != 0) as usize;
    assert!(
        matches!(w, 2 | 4 | 8)
            && (1..=8).contains(&h)
            && base + (h - 1 + below) * stride + CHROMA_OVERREAD <= src[0].len().min(src[1].len())
            && ostride >= w
            && out[0].len().min(out[1].len()) >= (h - 1) * ostride + w
    );
    #[cfg(target_arch = "aarch64")]
    // SAFETY: bounds asserted above; NEON is a baseline aarch64 feature.
    unsafe {
        let (src, out) = (
            src.map(|s| s.as_ptr().add(base)),
            out.map(|o| o.as_mut_ptr()),
        );
        neon::chroma(src, stride, w, h, fx, fy, out, ostride, avg);
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as for luma.
    unsafe {
        let (src, out) = (
            src.map(|s| s.as_ptr().add(base)),
            out.map(|o| o.as_mut_ptr()),
        );
        if avx2::available() && h % 2 == 0 {
            avx2::inter::chroma(src, stride, w, h, fx, fy, out, ostride, avg);
        } else {
            sse2::chroma(src, stride, w, h, fx, fy, out, ostride, avg);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for (src, out) in src.into_iter().zip(out) {
        let mut block = [0; 64];
        chroma_scalar(src, base, stride, w, h, fx, fy, &mut block, w);
        put(out, ostride, &block, w, h, avg);
    }
}

/// Write a w x h block, or average it with what is there.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn put(out: &mut [u8], ostride: usize, block: &[u8], w: usize, h: usize, avg: bool) {
    for y in 0..h {
        for (o, &v) in out[y * ostride..][..w].iter_mut().zip(&block[y * w..]) {
            *o = if avg {
                (*o as u16 + v as u16 + 1 >> 1) as u8
            } else {
                v
            };
        }
    }
}

/// Rows of `2 * C` samples whose first `w` (up to `C`) are those from (x, y)
/// on, with coordinates clamped into the plane (8-228, 8-229, 8-239, 8-240).
/// Of the rows only `rows` are filled in. Copies are of `C` samples each, so
/// that they need no loop.
#[inline(always)]
fn clamped_window<const C: usize>(
    plane: &PlaneRef,
    (x, y): (i32, i32),
    w: usize,
    rows: std::ops::Range<usize>,
    win: &mut [u8],
) {
    let width = plane.width as i32;
    // Columns to the left of the plane, and all those before its right end.
    let left = (-x).clamp(0, w as i32) as usize;
    let inside = (width - x).clamp(0, w as i32) as usize;
    let first = x.clamp(0, width - 1) as usize;
    for r in rows {
        let y = (y + r as i32).clamp(0, plane.height as i32 - 1) as usize;
        let row = &plane.data[y * plane.width..];
        let out = &mut win[r * 2 * C..][..2 * C];
        if left > 0 {
            out[..C].copy_from_slice(&[row[0]; C]);
        }
        match row.get(first..first + C) {
            Some(copy) => out[left..left + C].copy_from_slice(copy),
            None => {
                let rest = &row[first..plane.width];
                let n = rest.len().min(C);
                out[left..left + n].copy_from_slice(&rest[..n]);
            }
        }
        if inside < w {
            out[inside..inside + C].copy_from_slice(&[row[plane.width - 1]; C]);
        }
    }
}

/// A block to predict: its luma position and size.
#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub x: i32,
    pub y: i32,
    pub w: usize,
    pub h: usize,
}

impl Block {
    /// Predict the block from `pic` with the quarter-sample vector `mv`
    /// (8.4.2.2) into `luma` and, for 4:2:0, `chroma`, each a buffer with
    /// its row stride. With `avg` the result is averaged with what the
    /// buffers hold (8-269).
    ///
    /// The picture may still be decoding on another thread, so this waits
    /// until every row the interpolation reads is final.
    #[inline]
    pub fn predict(
        &self,
        pic: &SharedPicture,
        mv: Mv,
        luma: (&mut [u8], usize),
        chroma: Option<([&mut [u8]; 2], usize)>,
        avg: bool,
    ) -> Result<()> {
        let my = mv[1] as i32;
        // Clamping makes every block read at least the first line.
        let luma_end = self.y + (my >> 2) + self.h as i32 + if my & 3 == 0 { 0 } else { 3 };
        let chroma_end = self.y / 2 + (my >> 3) + (self.h / 2) as i32 + (my & 7 != 0) as i32;
        let lines = |end: i32| end.max(1) as usize;
        let chroma_lines = if chroma.is_some() {
            lines(chroma_end)
        } else {
            0
        };
        let [y, cb, cr] = pic.wait_for_lines(lines(luma_end), chroma_lines)?;
        let (out, stride) = luma;
        mc_luma(y, self, mv, out, stride, avg);
        if let Some((out, stride)) = chroma {
            mc_chroma([cb, cr], self, mv, out, stride, avg);
        }
        Ok(())
    }
}

/// Luma prediction of `block`.
#[inline]
pub fn mc_luma(plane: PlaneRef, block: &Block, mv: Mv, out: &mut [u8], ostride: usize, avg: bool) {
    let (w, h) = (block.w, block.h);
    let xi = block.x + (mv[0] >> 2) as i32;
    let yi = block.y + (mv[1] >> 2) as i32;
    let (fx, fy) = ((mv[0] & 3) as usize, (mv[1] & 3) as usize);
    let (above, below) = if fy == 0 { (0, 0) } else { (2, 3) };
    let inside = xi >= 2
        && yi >= above
        && xi as usize + w + 3 <= plane.width
        && yi + h as i32 + below <= plane.height as i32
        && (yi as usize + h - 1 + below as usize) * plane.width + xi as usize + w + LUMA_OVERREAD
            <= plane.data.len();
    if inside {
        let base = yi as usize * plane.width + xi as usize;
        luma_kernel(
            plane.data,
            base,
            plane.width,
            w,
            h,
            fx,
            fy,
            out,
            ostride,
            avg,
        );
    } else {
        luma_clamped(plane, (xi, yi), (w, h), (fx, fy), out, ostride, avg);
    }
}

/// [`mc_luma`] by way of a window with clamped coordinates.
#[cold]
#[inline(never)]
fn luma_clamped(
    plane: PlaneRef,
    (xi, yi): (i32, i32),
    (w, h): (usize, usize),
    (fx, fy): (usize, usize),
    out: &mut [u8],
    ostride: usize,
    avg: bool,
) {
    let mut win = [0u8; LUMA_WS * 21];
    // Rows -2 to h + 3, but only those the interpolation uses: others may
    // not be decoded yet.
    let rows = if fy == 0 { 2..h + 2 } else { 0..h + 5 };
    clamped_window::<{ LUMA_WS / 2 }>(&plane, (xi - 2, yi - 2), w + 5, rows, &mut win);
    luma_kernel(
        &win,
        2 * LUMA_WS + 2,
        LUMA_WS,
        w,
        h,
        fx,
        fy,
        out,
        ostride,
        avg,
    );
}

/// 4:2:0 chroma prediction of `block` from both chroma planes; `mv` is the
/// luma vector, i.e. eighth-sample chroma units.
#[inline]
pub fn mc_chroma(
    planes: [PlaneRef; 2],
    block: &Block,
    mv: Mv,
    out: [&mut [u8]; 2],
    ostride: usize,
    avg: bool,
) {
    let (w, h) = (block.w / 2, block.h / 2);
    let xi = block.x / 2 + (mv[0] >> 3) as i32;
    let yi = block.y / 2 + (mv[1] >> 3) as i32;
    let frac = ((mv[0] & 7) as i32, (mv[1] & 7) as i32);
    let below = (frac.1 != 0) as i32;
    let PlaneRef { width, height, .. } = planes[0];
    let len = planes[0].data.len().min(planes[1].data.len());
    let inside = xi >= 0
        && yi >= 0
        && xi as usize + w < width
        && yi + h as i32 + below <= height as i32
        && (yi as usize + h - 1 + below as usize) * width + xi as usize + CHROMA_OVERREAD <= len;
    if inside {
        let base = yi as usize * width + xi as usize;
        let src = planes.map(|p| p.data);
        chroma_kernel(src, base, width, w, h, frac.0, frac.1, out, ostride, avg);
    } else {
        chroma_clamped(planes, (xi, yi), (w, h), frac, out, ostride, avg);
    }
}

/// [`mc_chroma`] by way of windows with clamped coordinates.
#[cold]
#[inline(never)]
fn chroma_clamped(
    planes: [PlaneRef; 2],
    at: (i32, i32),
    (w, h): (usize, usize),
    (fx, fy): (i32, i32),
    out: [&mut [u8]; 2],
    ostride: usize,
    avg: bool,
) {
    let mut win = [[0u8; CHROMA_WS * 9]; 2];
    for (win, plane) in win.iter_mut().zip(&planes) {
        let rows = 0..h + (fy != 0) as usize;
        clamped_window::<{ CHROMA_WS / 2 }>(plane, at, w + 1, rows, win);
    }
    let src = [&win[0][..], &win[1][..]];
    chroma_kernel(src, 0, CHROMA_WS, w, h, fx, fy, out, ostride, avg);
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    /// a - 5b + 20c + 20d - 5e + f, given a + f, b + e and c + d. The range
    /// -2550..=10710 fits i16.
    #[inline(always)]
    unsafe fn tap(af: uint16x8_t, be: uint16x8_t, cd: uint16x8_t) -> int16x8_t {
        unsafe { vreinterpretq_s16_u16(vmlaq_n_u16(vmlsq_n_u16(af, be, 5), cd, 20)) }
    }

    /// Unrounded 6-tap sums of the 8 samples at the low half of c and d.
    #[inline(always)]
    unsafe fn tap8(s: [uint8x8_t; 6]) -> int16x8_t {
        unsafe {
            tap(
                vaddl_u8(s[0], s[5]),
                vaddl_u8(s[1], s[4]),
                vaddl_u8(s[2], s[3]),
            )
        }
    }

    #[inline(always)]
    unsafe fn tap16(s: [uint8x16_t; 6]) -> (int16x8_t, int16x8_t) {
        unsafe {
            (
                tap8(s.map(|v| vget_low_u8(v))),
                tap(
                    vaddl_high_u8(s[0], s[5]),
                    vaddl_high_u8(s[1], s[4]),
                    vaddl_high_u8(s[2], s[3]),
                ),
            )
        }
    }

    /// Unrounded horizontal sums for the samples from `p` on; these read
    /// p - 2 to p + 13 and p + 29.
    #[inline(always)]
    unsafe fn h8(p: *const u8) -> int16x8_t {
        unsafe {
            let s = vld1q_u8(p.sub(2));
            tap8([
                vget_low_u8(s),
                vget_low_u8(vextq_u8::<1>(s, s)),
                vget_low_u8(vextq_u8::<2>(s, s)),
                vget_low_u8(vextq_u8::<3>(s, s)),
                vget_low_u8(vextq_u8::<4>(s, s)),
                vget_low_u8(vextq_u8::<5>(s, s)),
            ])
        }
    }

    #[inline(always)]
    unsafe fn h16(p: *const u8) -> (int16x8_t, int16x8_t) {
        unsafe {
            let (a, b) = (vld1q_u8(p.sub(2)), vld1q_u8(p.add(14)));
            tap16([
                a,
                vextq_u8::<1>(a, b),
                vextq_u8::<2>(a, b),
                vextq_u8::<3>(a, b),
                vextq_u8::<4>(a, b),
                vextq_u8::<5>(a, b),
            ])
        }
    }

    /// Unrounded vertical sums for the samples from `p` on.
    #[inline(always)]
    unsafe fn v8(p: *const u8, s: usize) -> int16x8_t {
        unsafe {
            let p = p.sub(2 * s);
            tap8([0, 1, 2, 3, 4, 5].map(|r| vld1_u8(p.add(r * s))))
        }
    }

    #[inline(always)]
    unsafe fn v16(p: *const u8, s: usize) -> (int16x8_t, int16x8_t) {
        unsafe {
            let p = p.sub(2 * s);
            tap16([0, 1, 2, 3, 4, 5].map(|r| vld1q_u8(p.add(r * s))))
        }
    }

    /// Rounded and clipped half sample.
    #[inline(always)]
    unsafe fn half8(v: int16x8_t) -> uint8x8_t {
        unsafe { vqrshrun_n_s16::<5>(v) }
    }

    #[inline(always)]
    unsafe fn half16(v: (int16x8_t, int16x8_t)) -> uint8x16_t {
        unsafe { vqrshrun_high_n_s16::<5>(half8(v.0), v.1) }
    }

    /// Centre samples j from six consecutive rows of unrounded horizontal
    /// sums (8-249, 8-250).
    ///
    /// With A = a + f, B = b + e and C = c + d, the standard wants
    /// (A - 5B + 20C + 512) >> 10. This is
    /// ((((A - B) / 4 - B + C) / 4 + C) + 32) >> 6, and rounding the divisions
    /// down does not change it, since only whole numbers are added after
    /// them. The one sum that can exceed 16 bits saturates, where the result
    /// is clipped to 0 or 255 either way.
    #[inline(always)]
    unsafe fn centre(t: [int16x8_t; 6]) -> uint8x8_t {
        unsafe {
            let a = vaddq_s16(t[0], t[5]);
            let b = vaddq_s16(t[1], t[4]);
            let c = vaddq_s16(t[2], t[3]);
            let v = vshrq_n_s16::<2>(vsubq_s16(a, b));
            let v = vshrq_n_s16::<2>(vqaddq_s16(vqsubq_s16(v, b), c));
            vqrshrun_n_s16::<6>(vaddq_s16(v, c))
        }
    }

    /// Where the rows of a block go.
    #[derive(Clone, Copy)]
    struct Out {
        p: *mut u8,
        stride: usize,
        h: usize,
        avg: bool,
        /// Store only 4 samples per row; for [`Out::rows8`].
        four: bool,
    }

    impl Out {
        /// Store the 16 samples `row(y)` gives for each row.
        #[inline(always)]
        unsafe fn rows16(self, row: impl Fn(usize) -> uint8x16_t) {
            unsafe {
                for y in 0..self.h {
                    let o = self.p.add(y * self.stride);
                    let mut v = row(y);
                    if self.avg {
                        v = vrhaddq_u8(vld1q_u8(o), v);
                    }
                    vst1q_u8(o, v);
                }
            }
        }

        #[inline(always)]
        unsafe fn rows8(self, row: impl Fn(usize) -> uint8x8_t) {
            unsafe {
                for y in 0..self.h {
                    let o = self.p.add(y * self.stride);
                    let mut v = row(y);
                    if self.four {
                        let o = o as *mut u32;
                        if self.avg {
                            v = vrhadd_u8(vreinterpret_u8_u32(vdup_n_u32(o.read_unaligned())), v);
                        }
                        o.write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(v)));
                    } else {
                        if self.avg {
                            v = vrhadd_u8(vld1_u8(o), v);
                        }
                        vst1_u8(o, v);
                    }
                }
            }
        }
    }

    /// # Safety
    /// `p` points at G of the block's top-left sample. Of each of the rows
    /// 0..h, or -2..h+3 if `fy` is not 0, the bytes from 2 before the block
    /// to 24 after it are readable. `out` has h rows of w bytes; w is 4, 8 or
    /// 16.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn luma(
        p: *const u8,
        s: usize,
        w: usize,
        h: usize,
        fx: usize,
        fy: usize,
        out: *mut u8,
        os: usize,
        avg: bool,
    ) {
        unsafe {
            let o = Out {
                p: out,
                stride: os,
                h,
                avg,
                four: w == 4,
            };
            if w == 16 {
                // One loop per kind of loop body, decided outside of it.
                if avg {
                    luma16(p, s, fx, fy, Out { avg: true, ..o });
                } else {
                    luma16(p, s, fx, fy, Out { avg: false, ..o });
                }
            } else {
                luma8(p, s, fx, fy, o);
            }
        }
    }

    #[inline(always)]
    unsafe fn luma16(p: *const u8, s: usize, fx: usize, fy: usize, o: Out) {
        unsafe {
            let at = |y: usize| p.add(y * s);
            // Quarter samples average the two nearest: right of b and below
            // h they are the next column's or row's.
            let (right, down) = (fx / 2, fy / 2);
            match (fx, fy) {
                (0, 0) => o.rows16(|y| vld1q_u8(at(y))),
                (2, 0) => o.rows16(|y| half16(h16(at(y)))),
                (_, 0) => o.rows16(|y| vrhaddq_u8(half16(h16(at(y))), vld1q_u8(at(y).add(right)))),
                (0, 2) => o.rows16(|y| half16(v16(at(y), s))),
                (0, _) => o.rows16(|y| vrhaddq_u8(half16(v16(at(y), s)), vld1q_u8(at(y + down)))),
                (1 | 3, 1 | 3) => o.rows16(|y| {
                    vrhaddq_u8(half16(h16(at(y + down))), half16(v16(at(y).add(right), s)))
                }),
                _ => {
                    let mut t = [(vdupq_n_s16(0), vdupq_n_s16(0)); 21];
                    let first = p.sub(2 * s);
                    for (r, t) in t[..o.h + 5].iter_mut().enumerate() {
                        *t = h16(first.add(r * s));
                    }
                    let j = |y: usize| {
                        let t = |i: usize| *t.get_unchecked(y + i);
                        vcombine_u8(
                            centre([0, 1, 2, 3, 4, 5].map(|i| t(i).0)),
                            centre([0, 1, 2, 3, 4, 5].map(|i| t(i).1)),
                        )
                    };
                    match (fx, fy) {
                        (2, 2) => o.rows16(j),
                        (2, _) => {
                            o.rows16(|y| vrhaddq_u8(j(y), half16(*t.get_unchecked(y + 2 + down))))
                        }
                        _ => o.rows16(|y| vrhaddq_u8(j(y), half16(v16(at(y).add(right), s)))),
                    }
                }
            }
        }
    }

    unsafe fn luma8(p: *const u8, s: usize, fx: usize, fy: usize, o: Out) {
        unsafe {
            let at = |y: usize| p.add(y * s);
            let (right, down) = (fx / 2, fy / 2);
            match (fx, fy) {
                (0, 0) => o.rows8(|y| vld1_u8(at(y))),
                (2, 0) => o.rows8(|y| half8(h8(at(y)))),
                (_, 0) => o.rows8(|y| vrhadd_u8(half8(h8(at(y))), vld1_u8(at(y).add(right)))),
                (0, 2) => o.rows8(|y| half8(v8(at(y), s))),
                (0, _) => o.rows8(|y| vrhadd_u8(half8(v8(at(y), s)), vld1_u8(at(y + down)))),
                (1 | 3, 1 | 3) => {
                    o.rows8(|y| vrhadd_u8(half8(h8(at(y + down))), half8(v8(at(y).add(right), s))))
                }
                _ => {
                    let mut t = [vdupq_n_s16(0); 21];
                    let first = p.sub(2 * s);
                    for (r, t) in t[..o.h + 5].iter_mut().enumerate() {
                        *t = h8(first.add(r * s));
                    }
                    let j = |y: usize| centre([0, 1, 2, 3, 4, 5].map(|i| *t.get_unchecked(y + i)));
                    match (fx, fy) {
                        (2, 2) => o.rows8(j),
                        (2, _) => {
                            o.rows8(|y| vrhadd_u8(j(y), half8(*t.get_unchecked(y + 2 + down))))
                        }
                        _ => o.rows8(|y| vrhadd_u8(j(y), half8(v8(at(y).add(right), s)))),
                    }
                }
            }
        }
    }

    /// # Safety
    /// `p` points at A of the top-left output; rows 0..h, and row h if `fy`
    /// is not 0, have 9 readable bytes each. `out` has h rows of w bytes; w
    /// is 2, 4 or 8.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn chroma(
        p: [*const u8; 2],
        s: usize,
        w: usize,
        h: usize,
        fx: i32,
        fy: i32,
        out: [*mut u8; 2],
        os: usize,
        avg: bool,
    ) {
        unsafe {
            let k = |v: i32| vdup_n_u8(v as u8);
            // Weights of one direction are multiples of 8 of 64ths.
            let two = |r: *const u8, next: usize, f: i32| {
                let v = vmull_u8(vld1_u8(r), k(8 - f));
                vrshrn_n_u16::<3>(vmlal_u8(v, vld1_u8(r.add(next)), k(f)))
            };
            let four = |r: *const u8| {
                let below = r.add(s);
                let v = vmull_u8(vld1_u8(r), k((8 - fx) * (8 - fy)));
                let v = vmlal_u8(v, vld1_u8(r.add(1)), k(fx * (8 - fy)));
                let v = vmlal_u8(v, vld1_u8(below), k((8 - fx) * fy));
                vrshrn_n_u16::<6>(vmlal_u8(v, vld1_u8(below.add(1)), k(fx * fy)))
            };
            for (p, out) in p.into_iter().zip(out) {
                let o = Out {
                    p: out,
                    stride: os,
                    h,
                    avg,
                    four: w == 4,
                };
                let at = |y: usize| p.add(y * s);
                if w == 2 {
                    // Only for 4 sample wide luma partitions.
                    for y in 0..h {
                        let v = if fy == 0 {
                            two(at(y), 1, fx)
                        } else {
                            four(at(y))
                        };
                        let o = out.add(y * os) as *mut u16;
                        let old = vreinterpret_u8_u16(vdup_n_u16(o.read_unaligned()));
                        let v = if avg { vrhadd_u8(old, v) } else { v };
                        o.write_unaligned(vget_lane_u16::<0>(vreinterpret_u16_u8(v)));
                    }
                    continue;
                }
                match (fx, fy) {
                    (0, 0) => o.rows8(|y| vld1_u8(at(y))),
                    (_, 0) => o.rows8(|y| two(at(y), 1, fx)),
                    (0, _) => o.rows8(|y| two(at(y), s, fy)),
                    _ => o.rows8(|y| four(at(y))),
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod sse2 {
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

    /// Centre sample j from six unrounded horizontal sums (8-249, 8-250), as
    /// in the NEON kernel.
    #[inline(always)]
    unsafe fn jv(t: &[__m128i]) -> __m128i {
        unsafe {
            let a = _mm_add_epi16(t[0], t[5]);
            let b = _mm_add_epi16(t[1], t[4]);
            let c = _mm_add_epi16(t[2], t[3]);
            let v = _mm_srai_epi16::<2>(_mm_sub_epi16(a, b));
            let v = _mm_srai_epi16::<2>(_mm_adds_epi16(_mm_subs_epi16(v, b), c));
            let v = _mm_add_epi16(_mm_add_epi16(v, c), _mm_set1_epi16(32));
            let v = _mm_srai_epi16::<6>(v);
            _mm_packus_epi16(v, v)
        }
    }

    /// Where the rows of a block go, `w` (2, 4 or 8) samples each.
    #[derive(Clone, Copy)]
    struct Out {
        p: *mut u8,
        stride: usize,
        w: usize,
        h: usize,
        avg: bool,
    }

    impl Out {
        /// Store the samples `row(y)` gives in its low bytes for each row.
        #[inline(always)]
        unsafe fn rows(self, row: impl Fn(usize) -> __m128i) {
            unsafe {
                for y in 0..self.h {
                    let o = self.p.add(y * self.stride);
                    let v = row(y);
                    let mix = |old: __m128i| if self.avg { _mm_avg_epu8(old, v) } else { v };
                    match self.w {
                        8 => {
                            let o = o as *mut __m128i;
                            _mm_storel_epi64(o, mix(_mm_loadl_epi64(o)));
                        }
                        4 => {
                            let o = o as *mut i32;
                            let v = mix(_mm_cvtsi32_si128(o.read_unaligned()));
                            o.write_unaligned(_mm_cvtsi128_si32(v));
                        }
                        _ => {
                            let o = o as *mut u16;
                            let v = mix(_mm_cvtsi32_si128(o.read_unaligned() as i32));
                            o.write_unaligned(_mm_cvtsi128_si32(v) as u16);
                        }
                    }
                }
            }
        }
    }

    /// # Safety
    /// Same contract as the NEON kernel.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn luma(
        p: *const u8,
        s: usize,
        w: usize,
        h: usize,
        fx: usize,
        fy: usize,
        out: *mut u8,
        os: usize,
        avg: bool,
    ) {
        unsafe {
            if (w, fx, fy) == (16, 0, 0) {
                for y in 0..h {
                    let o = out.add(y * os) as *mut __m128i;
                    let v = _mm_loadu_si128(p.add(y * s).cast());
                    let v = if avg {
                        _mm_avg_epu8(_mm_loadu_si128(o), v)
                    } else {
                        v
                    };
                    _mm_storeu_si128(o, v);
                }
                return;
            }
            for c in (0..w).step_by(8) {
                let o = Out {
                    p: out.add(c),
                    stride: os,
                    w: w.min(8),
                    h,
                    avg,
                };
                luma8(p.add(c), s, fx, fy, o);
            }
        }
    }

    unsafe fn luma8(p: *const u8, s: usize, fx: usize, fy: usize, o: Out) {
        unsafe {
            let at = |y: usize| p.add(y * s);
            let avg = |a: __m128i, b: __m128i| _mm_avg_epu8(a, b);
            let (right, down) = (fx / 2, fy / 2);
            match (fx, fy) {
                (0, 0) => o.rows(|y| load8(at(y))),
                (2, 0) => o.rows(|y| half(h6(at(y)))),
                (_, 0) => o.rows(|y| avg(half(h6(at(y))), load8(at(y).add(right)))),
                (0, 2) => o.rows(|y| half(v6(at(y), s))),
                (0, _) => o.rows(|y| avg(half(v6(at(y), s)), load8(at(y + down)))),
                (1 | 3, 1 | 3) => {
                    o.rows(|y| avg(half(h6(at(y + down))), half(v6(at(y).add(right), s))))
                }
                _ => {
                    let mut t = [_mm_setzero_si128(); 21];
                    let first = p.sub(2 * s);
                    for (r, t) in t[..o.h + 5].iter_mut().enumerate() {
                        *t = h6(first.add(r * s));
                    }
                    match (fx, fy) {
                        (2, 2) => o.rows(|y| jv(&t[y..])),
                        (2, _) => o.rows(|y| avg(jv(&t[y..]), half(t[y + 2 + down]))),
                        _ => o.rows(|y| avg(jv(&t[y..]), half(v6(at(y).add(right), s)))),
                    }
                }
            }
        }
    }

    /// # Safety
    /// Same contract as the NEON kernel.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn chroma(
        p: [*const u8; 2],
        s: usize,
        w: usize,
        h: usize,
        fx: i32,
        fy: i32,
        out: [*mut u8; 2],
        os: usize,
        avg: bool,
    ) {
        unsafe {
            let times =
                |p: *const u8, k: i32| _mm_mullo_epi16(widen(load8(p)), _mm_set1_epi16(k as i16));
            let round = |v: __m128i| {
                let v = _mm_srli_epi16::<6>(_mm_add_epi16(v, _mm_set1_epi16(32)));
                _mm_packus_epi16(v, v)
            };
            // The samples to the right and below only count, and may only be
            // readable, if their weight is not 0.
            let row = |r: *const u8, k: i32| {
                _mm_add_epi16(times(r, (8 - fx) * k), times(r.add(1), fx * k))
            };
            for (p, out) in p.into_iter().zip(out) {
                let o = Out {
                    p: out,
                    stride: os,
                    w,
                    h,
                    avg,
                };
                let at = |y: usize| p.add(y * s);
                match (fx, fy) {
                    (0, 0) => o.rows(|y| load8(at(y))),
                    (_, 0) => o.rows(|y| round(row(at(y), 8))),
                    _ => o.rows(|y| round(_mm_add_epi16(row(at(y), 8 - fy), row(at(y + 1), fy)))),
                }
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
    // SAFETY: bounds asserted above, and here for whole registers. SSE2 is a
    // baseline x86_64 feature, and AVX2 is there if `available` says so.
    unsafe {
        let len = avx2::inter::combine_len(w, h);
        let (d, pa, pb) = (dst.as_mut_ptr(), a.as_ptr(), b.as_ptr());
        if avx2::available() && len <= a.len().min(b.len()).min(256) {
            avx2::inter::combine(d, ds, pa, pb, w, h, op)
        } else {
            sse2_w::combine(d, ds, pa, pb, w, h, op)
        }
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
pub(crate) mod sse2_w {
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

    /// [`mc_luma`] and [`mc_chroma`] on a block of the plane they predict.
    fn luma(p: &Plane, at: (i32, i32), (w, h): (usize, usize), mv: [i32; 2], out: &mut [u8]) {
        let (x, y) = at;
        mc_luma(
            p.view(),
            &Block { x, y, w, h },
            mv.map(|c| c as i16),
            out,
            w,
            false,
        );
    }

    fn chroma(p: &Plane, at: (i32, i32), (w, h): (usize, usize), mv: [i32; 2], out: &mut [u8]) {
        let block = Block {
            x: 2 * at.0,
            y: 2 * at.1,
            w: 2 * w,
            h: 2 * h,
        };
        let other = noise(p.width, p.height, 23);
        let mut second = vec![0; w * h];
        let planes = [p.view(), other.view()];
        let mv16 = mv.map(|c| c as i16);
        mc_chroma(planes, &block, mv16, [out, &mut second], w, false);
        assert_eq!(second, chroma_reference(&other, at.0, at.1, w, h, mv));
    }

    const SHAPES: [(usize, usize); 7] =
        [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)];

    #[test]
    fn simd_luma_matches_scalar_for_every_position_and_shape() {
        // Saturating noise exercises the clipping paths; positions near and
        // past every edge exercise the clamped window.
        let mut steep = noise(48, 40, 9);
        // Rows with the largest and the smallest horizontal sums there are,
        // for the vertical filter to add up.
        for row in steep.data.chunks_exact_mut(48) {
            let (phase, flip) = (row[0] as usize % 3, row[1] % 2 == 0);
            for (x, v) in row.iter_mut().enumerate() {
                *v = 255 * (((x + phase) % 3 == 0) == flip) as u8;
            }
        }
        for plane in [noise(48, 40, 7), steep] {
            luma_matches_scalar(&plane);
        }
    }

    fn luma_matches_scalar(plane: &Plane) {
        for &(w, h) in &SHAPES {
            for fx in 0..4 {
                for fy in 0..4 {
                    for &(x, y) in &[(16, 16), (0, 0), (32, 24), (40, 32), (-20, 30), (44, -9)] {
                        for &(ix, iy) in &[(0, 0), (3, -2), (-3, 5)] {
                            let mv = [ix * 4 + fx, iy * 4 + fy];
                            let mut out = vec![0u8; w * h];
                            luma(plane, (x, y), (w, h), mv, &mut out);
                            assert_eq!(
                                out,
                                luma_reference(plane, x, y, w, h, mv),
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
                        chroma(&plane, (x, y), (w, h), mv, &mut out);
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
    fn strided_output_is_averaged_and_leaves_other_samples_alone() {
        let plane = noise(48, 40, 3);
        let before = noise(40, 20, 5).data;
        let check = |out: &[u8], want: &[u8], (w, h): (usize, usize), avg: bool| {
            for (i, (&v, &old)) in out.iter().zip(before.iter()).enumerate() {
                let (r, c) = (i / 40, i % 40);
                let inside = (1..1 + h).contains(&r) && (3..3 + w).contains(&c);
                let new = if inside {
                    want[(r - 1) * w + c - 3]
                } else {
                    old
                };
                let new = if avg {
                    ((old as u16 + new as u16 + 1) >> 1) as u8
                } else {
                    new
                };
                assert_eq!(v, new, "{w}x{h} at {r},{c}, average {avg}");
            }
        };
        for &(w, h) in &SHAPES {
            for mv in (0..64).map(|k| [8 + k % 8, 4 + k / 8]) {
                for avg in [false, true] {
                    let (x, y) = (10, 8);
                    let block = Block { x, y, w, h };
                    let mv16 = mv.map(|c| c as i16);
                    let mut out = before.clone();
                    mc_luma(plane.view(), &block, mv16, &mut out[43..], 40, avg);
                    let want = luma_reference(&plane, x, y, w, h, mv);
                    check(&out, &want, (w, h), avg);
                    let mut out = before.clone();
                    let mut other = before.clone();
                    let planes = [plane.view(); 2];
                    let both = [&mut out[43..], &mut other[43..]];
                    mc_chroma(planes, &block, mv16, both, 40, avg);
                    assert_eq!(out[..], other[..]);
                    let (w, h) = (w / 2, h / 2);
                    let want = chroma_reference(&plane, x / 2, y / 2, w, h, mv);
                    check(&out, &want, (w, h), avg);
                }
            }
        }
    }

    #[test]
    fn integer_vector_copies_samples() {
        let p = ramp(32, 32);
        let mut out = [0u8; 16];
        luma(&p, (8, 8), (4, 4), [8, -4], &mut out);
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
                luma(&p, (4, 4), (8, 8), [fx, fy], &mut out);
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
        chroma(&p, (3, 0), (2, 1), [4, 0], &mut out);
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
