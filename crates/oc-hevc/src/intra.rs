//! Intra prediction (H.265 clause 8.4.4).
//!
//! Reference samples are gathered into one array whose index 0 is the top
//! left corner sample, positive indices run along the top row and negative
//! indices down the left column, exactly as clause 8.4.4.2.2 describes.

use crate::picture::{Picture, PRED_INTER, PRED_SKIP};

pub const PLANAR: u8 = 0;
pub const DC: u8 = 1;

/// Intra prediction angles for modes 2..34 (H.265 table 8-4).
const PRED_ANGLE: [i32; 35] = [
    0, 0, 32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17,
    -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];

/// Inverse angle for modes 11..25 (H.265 table 8-5).
const INV_ANGLE: [i32; 15] = [
    -4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482, -630, -910, -1638,
    -4096,
];

/// Gathers and substitutes the reference samples for one transform block.
///
/// `n_luma` is the block size in luma samples and `log2_ctb` gives the size of
/// the coding tree block: clause 8.4.4.2.2 never reaches below the current CTB
/// row, because the samples there are not reconstructed yet.
#[allow(clippy::too_many_arguments)]
fn build_border<const N: usize>(
    pic: &Picture,
    c: usize,
    x: usize,
    y: usize,
    strong: bool,
    mode: u8,
    log2_ctb: u32,
    log2_min_tb: u32,
    border: &mut [i32],
) {
    let (sx, sy) = (pic.shift_x(c), pic.shift_y(c));
    let plane = pic.plane(c);
    let pw = plane.width;
    let ph = plane.height;
    let size = 4 * N + 1;
    let off = 2 * N;

    // H.265 8.4.4.2.2: a neighbouring sample may only be used when the block
    // holding it has already been reconstructed. The decoding order of the
    // minimum transform blocks is their z-scan order, so comparing z-scan
    // addresses decides availability inside a coding tree block, across
    // coding tree blocks and, through the picture size, at the frame edges.
    //
    // Availability is a property of the 4x4 luma cell (slice, tile and z
    // order), so the border is walked one cell run at a time and the z
    // address is one table lookup for the interleaved cell coordinates.
    let width_in_ctbs = pic.width.div_ceil(1usize << log2_ctb);
    let tb_per_ctb = 1usize << (log2_ctb - log2_min_tb);
    let tb_mask = tb_per_ctb - 1;
    let ctb_tb_area = tb_per_ctb * tb_per_ctb;
    let z_of = |lx: usize, ly: usize| -> usize {
        let cx = lx >> log2_ctb;
        let cy = ly >> log2_ctb;
        let ix = (lx >> log2_min_tb) & tb_mask & 15;
        let iy = (ly >> log2_min_tb) & tb_mask & 15;
        (cy * width_in_ctbs + cx) * ctb_tb_area + MORTON4[(iy << 4) | ix] as usize
    };
    let lx0 = x << sx;
    let ly0 = y << sy;
    let curr_addr = z_of(lx0, ly0);
    let curr_idx = (ly0 >> 2) * pic.info.width4 + (lx0 >> 2);
    let curr_slice = pic.info.slice_id[curr_idx];
    let curr_tile = pic.info.tile_id[curr_idx];
    let cell_ok = |idx: usize, lx: usize, ly: usize| -> bool {
        pic.info.slice_id[idx] == curr_slice
            && pic.info.tile_id[idx] == curr_tile
            && !(pic.constrained_intra
                && matches!(pic.info.pred_mode[idx], PRED_INTER | PRED_SKIP))
            && z_of(lx, ly) <= curr_addr
    };
    let width4 = pic.info.width4;
    let data = plane.data.as_slice();
    let top = pic.first_row_of(c);

    let mut n_avail = 0usize;
    // Left column, indices -(i+1).
    if x > 0 {
        let lx = (x - 1) << sx;
        let chunk = (4usize >> sy).max(1);
        let mut i = 0usize;
        while i < 2 * N && y + i < ph {
            let ly = (y + i) << sy;
            let idx = (ly >> 2) * width4 + (lx >> 2);
            if cell_ok(idx, lx, ly) {
                let count = chunk.min(2 * N - i).min(ph - (y + i));
                let col = x - 1;
                let mut k = 0;
                while k < count {
                    let yy = y + i + k;
                    border[off - (i + k) - 1] = data[(yy - top) * pw + col] as i32;
                    n_avail += 1;
                    k += 1;
                }
            }
            i += chunk;
        }
    }
    // Top row, indices i+1.
    if y > 0 {
        let ly = (y - 1) << sy;
        let chunk = (4usize >> sx).max(1);
        let mut i = 0usize;
        while i < 2 * N && x + i < pw {
            let lx = (x + i) << sx;
            let idx = (ly >> 2) * width4 + (lx >> 2);
            if cell_ok(idx, lx, ly) {
                let count = chunk.min(2 * N - i).min(pw - (x + i));
                let row = (y - 1 - top) * pw;
                let mut k = 0;
                while k < count {
                    border[off + i + k + 1] = data[row + x + i + k] as i32;
                    n_avail += 1;
                    k += 1;
                }
            }
            i += chunk;
        }
    }
    // Corner.
    if x > 0 && y > 0 {
        let lx = (x - 1) << sx;
        let ly = (y - 1) << sy;
        let idx = (ly >> 2) * width4 + (lx >> 2);
        if cell_ok(idx, lx, ly) {
            border[off] = data[(y - 1 - top) * pw + (x - 1)] as i32;
            n_avail += 1;
        }
    }

    // Clause 8.4.4.2.2: unavailable samples are replaced by propagating the
    // nearest available one, walking from the bottom-left sample upwards and
    // then along the top row.
    let dc_val = 1i32 << (pic.depth(c) - 1);
    if n_avail == 0 {
        border[..size].fill(dc_val);
    } else if n_avail != size {
        let first = border[..size].iter().copied().find(|&v| v >= 0).unwrap_or(dc_val);
        if border[0] < 0 {
            border[0] = first;
        }
        let mut i = 1;
        while i < size {
            if border[i] < 0 {
                border[i] = border[i - 1];
            }
            i += 1;
        }
    }

    // Clause 8.4.4.2.2 filters luma and, with 4:4:4 sampling, chroma too.
    // The filter runs in place: each output reads only the corner and the
    // outer endpoints, which are left untouched.
    let filtered_component = c == 0 || pic.chroma_format_idc == 3;
    if filtered_component && !pic.intra_smoothing_disabled && N > 4 && mode != DC && filter_flag(N, mode) {
        // Strong smoothing is for luma only, even with 4:4:4 sampling.
        let bi_int = strong
            && c == 0
            && N == 32
            // H.265 8.4.4.2.3 compares the corner with the two outermost
            // reference samples, not with the midpoints used for filtering.
            && (border[off] + border[off + 2 * N] - 2 * border[off + N]).abs() < (1 << (pic.depth(c) - 5))
            && (border[off] + border[off - 2 * N] - 2 * border[off - N]).abs() < (1 << (pic.depth(c) - 5));
        if bi_int {
            let corner = border[off];
            let left = border[off - 2 * N];
            let right = border[off + 2 * N];
            for i in 1..=2 * N - 1 {
                let il = i as i32;
                border[off - i] = corner + ((il * (left - corner) + 32) >> 6);
                border[off + i] = corner + ((il * (right - corner) + 32) >> 6);
            }
        } else {
            let mut prev = border[0];
            let mut i = 1;
            while i < size - 1 {
                let cur = border[i];
                border[i] = (prev + 2 * cur + border[i + 1] + 2) >> 2;
                prev = cur;
                i += 1;
            }
        }
    }

}

/// Bit-interleaved z-order coordinate of a 4 bit (x, y) pair, indexed by
/// `(y << 4) | x`.  HEVC transform blocks are at most 16 per coding tree
/// block side (64 / 4), so four bits per axis cover every z address inside
/// a coding tree block.
const MORTON4: [u8; 256] = build_morton4();

const fn build_morton4() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut y = 0usize;
    while y < 16 {
        let mut x = 0usize;
        while x < 16 {
            let mut z = 0u8;
            let mut b = 0;
            while b < 4 {
                z |= (((x >> b) & 1) as u8) << (2 * b);
                z |= (((y >> b) & 1) as u8) << (2 * b + 1);
                b += 1;
            }
            table[(y << 4) | x] = z;
            x += 1;
        }
        y += 1;
    }
    table
}

/// H.265 8.4.4.2.3: reference sample filtering is applied for luma only and
/// only for the angular modes far enough from horizontal and vertical.
fn filter_flag(n: usize, mode: u8) -> bool {
    let min_dist = ((mode as i32 - 26).abs()).min((mode as i32 - 10).abs());
    match n {
        8 => min_dist > 7,
        16 => min_dist > 1,
        32 => min_dist > 0,
        _ => false,
    }
}

/// Store 8 clamped i32 lanes as u16 (AVX2 shuffle pack, identical to
/// per-sample `clamp(0, max) as u16` for in-range results).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn store8_u16_avx2(
    v: std::arch::x86_64::__m256i,
    maxv: std::arch::x86_64::__m256i,
    dst: *mut u16,
) {
    use std::arch::x86_64::*;
    let v = _mm256_max_epi32(_mm256_setzero_si256(), _mm256_min_epi32(v, maxv));
    let shuf = _mm256_setr_epi8(
        0, 1, 4, 5, 8, 9, 12, 13, -128, -128, -128, -128, -128, -128, -128, -128,
        0, 1, 4, 5, 8, 9, 12, 13, -128, -128, -128, -128, -128, -128, -128, -128,
    );
    let packed = _mm256_shuffle_epi8(v, shuf);
    let compact = _mm256_permute4x64_epi64(packed, 0b00_00_10_00);
    _mm_storeu_si128(dst as *mut __m128i, _mm256_castsi256_si128(compact));
}

/// Fill a slice with one u16 value (AVX2 stores, scalar tail).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_u16_avx2(out: &mut [u16], val: u16) {
    use std::arch::x86_64::*;
    let v = _mm256_set1_epi16(val as i16);
    let mut c = 0usize;
    while c + 16 <= out.len() {
        _mm256_storeu_si256(out.as_mut_ptr().add(c) as *mut __m256i, v);
        c += 16;
    }
    while c < out.len() {
        out[c] = val;
        c += 1;
    }
}

/// Predicts one square transform block of `n` component samples at (x, y).
#[allow(clippy::too_many_arguments)]
pub fn predict(
    pic: &mut Picture,
    c: usize,
    x: usize,
    y: usize,
    n: usize,
    mode: u8,
    strong: bool,
    disable_boundary_filter: bool,
    log2_ctb: u32,
    log2_min_tb: u32,
) {
    match n {
        4 => predict_block_4(pic, c, x, y, mode, strong, disable_boundary_filter, log2_ctb, log2_min_tb),
        8 => predict_block_8(pic, c, x, y, mode, strong, disable_boundary_filter, log2_ctb, log2_min_tb),
        16 => predict_block_16(pic, c, x, y, mode, strong, disable_boundary_filter, log2_ctb, log2_min_tb),
        32 => predict_block_32(pic, c, x, y, mode, strong, disable_boundary_filter, log2_ctb, log2_min_tb),
        _ => {}
    }
}

/// Generates the prediction writer of one block size.  `N` is a concrete
/// constant inside each expansion, so the row loops unroll, shift amounts
/// fold to constants and the scratch buffers are sized to the block instead
/// of the largest possible block.
macro_rules! define_predict_into {
    ($name:ident, $n:expr) => {
        #[allow(clippy::too_many_arguments)]
        fn $name(
            out: &mut [u16],
            stride: usize,
            border: &[i32; 4 * $n + 1],
            mode: u8,
            c: usize,
            max: i32,
            disable_boundary_filter: bool,
            use_avx2: bool,
        ) {
            const N: usize = $n;

    let _ = use_avx2;
    let off = 2 * N;
    #[inline(always)]
    fn clip_to(v: i32, max: i32) -> u16 {
        v.clamp(0, max) as u16
    }

    match mode {
        0 => {
            let log2 = N.trailing_zeros();
            for yy in 0..N {
                let mut xx = 0usize;
                while xx < N {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 && N >= 8 && xx + 8 <= N {
                        use std::arch::x86_64::*;
                        // SAFETY: chunk indices stay inside the border
                        // array (xx+7 < N <= 2N from off), out row in range.
                        unsafe {
                            let lft = _mm256_set1_epi32(border[off - 1 - yy]);
                            let rgt = _mm256_set1_epi32(border[off + 1 + N]);
                            let a1 = _mm256_set_epi32(
                                (N - 8 - xx) as i32,
                                (N - 7 - xx) as i32,
                                (N - 6 - xx) as i32,
                                (N - 5 - xx) as i32,
                                (N - 4 - xx) as i32,
                                (N - 3 - xx) as i32,
                                (N - 2 - xx) as i32,
                                (N - 1 - xx) as i32,
                            );
                            let a2 = _mm256_set_epi32(
                                (xx + 8) as i32,
                                (xx + 7) as i32,
                                (xx + 6) as i32,
                                (xx + 5) as i32,
                                (xx + 4) as i32,
                                (xx + 3) as i32,
                                (xx + 2) as i32,
                                (xx + 1) as i32,
                            );
                            let top = _mm256_loadu_si256(
                                border.as_ptr().add(off + 1 + xx) as *const __m256i,
                            );
                            let bot = _mm256_set1_epi32(border[off - 1 - N]);
                            let v = _mm256_add_epi32(
                                _mm256_add_epi32(
                                    _mm256_mullo_epi32(a1, lft),
                                    _mm256_mullo_epi32(a2, rgt),
                                ),
                                _mm256_add_epi32(
                                    _mm256_add_epi32(
                                        _mm256_mullo_epi32(
                                            _mm256_set1_epi32((N - 1 - yy) as i32),
                                            top,
                                        ),
                                        _mm256_mullo_epi32(
                                            _mm256_set1_epi32((yy + 1) as i32),
                                            bot,
                                        ),
                                    ),
                                    _mm256_set1_epi32(N as i32),
                                ),
                            );
                            let v = _mm256_srav_epi32(
                                v,
                                _mm256_set1_epi32((log2 + 1) as i32),
                            );
                            store8_u16_avx2(
                                v,
                                _mm256_set1_epi32(max),
                                out.as_mut_ptr().add(yy * stride + xx),
                            );
                        }
                        xx += 8;
                        continue;
                    }
                    let v = ((N - 1 - xx) as i32 * border[off - 1 - yy]
                        + (xx + 1) as i32 * border[off + 1 + N]
                        + (N - 1 - yy) as i32 * border[off + 1 + xx]
                        + (yy + 1) as i32 * border[off - 1 - N]
                        + N as i32)
                        >> (log2 + 1);
                    out[yy * stride + xx] = clip_to(v, max);
                    xx += 1;
                }
            }
        }
        1 => {
            let mut dc = 0i32;
            for i in 0..N {
                dc += border[off + i + 1];
                dc += border[off - i - 1];
            }
            dc = (dc + N as i32) >> (N.trailing_zeros() + 1);
            let dc16 = clip_to(dc, max);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && N >= 16 {
                // SAFETY: AVX2 checked; whole-row helpers.
                for yy in 0..N {
                    unsafe { fill_u16_avx2(&mut out[yy * stride..yy * stride + N], dc16) }
                }
            } else {
                for yy in 0..N {
                    out[yy * stride..yy * stride + N].fill(dc16);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for yy in 0..N {
                out[yy * stride..yy * stride + N].fill(dc16);
            }
            if c == 0 && N < 32 {
                out[0] = clip_to((border[off - 1] + 2 * dc + border[off + 1] + 2) >> 2, max);
                for xx in 1..N {
                    out[xx] = clip_to((border[off + xx + 1] + 3 * dc + 2) >> 2, max);
                }
                for yy in 1..N {
                    out[yy * stride] = clip_to((border[off - yy - 1] + 3 * dc + 2) >> 2, max);
                }
            }
        }
        m => {
            let angle = PRED_ANGLE[m as usize];
            let mut reference_buf = [0i32; 4 * N + 1];
            let reference = &mut reference_buf[..];
            if m >= 18 {
                for i in 0..=N {
                    reference[off + i] = border[off + i];
                }
                if angle < 0 {
                    let inv = INV_ANGLE[m as usize - 11];
                    let lowest = (N as i32 * angle) >> 5;
                    if lowest < -1 {
                        for i in lowest..=-1 {
                            reference[(off as i32 + i) as usize] =
                                border[(off as i32 - ((i * inv + 128) >> 8)) as usize];
                        }
                    }
                } else {
                    for i in N + 1..=2 * N {
                        reference[off + i] = border[off + i];
                    }
                }
                for yy in 0..N {
                    let i_idx = ((yy as i32 + 1) * angle) >> 5;
                    let i_fact = ((yy as i32 + 1) * angle) & 31;
                    let mut xx = 0usize;
                    while xx < N {
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2
                            && N >= 8
                            && xx + 8 <= N
                            && off as i32 + xx as i32 + i_idx >= 0
                            && (off as i32 + xx as i32 + i_idx + 9) < reference.len() as i32
                        {
                            use std::arch::x86_64::*;
                            let base = off as i32 + xx as i32 + i_idx;
                            // SAFETY: chunk indices checked above against
                            // the reference slice bounds.
                            unsafe {
                                let r1 = _mm256_loadu_si256(
                                    reference.as_ptr().add(base as usize + 1) as *const __m256i,
                                );
                                let v = if i_fact != 0 {
                                    let r2 = _mm256_loadu_si256(
                                        reference.as_ptr().add(base as usize + 2)
                                            as *const __m256i,
                                    );
                                    let a = _mm256_mullo_epi32(
                                        _mm256_set1_epi32(32 - i_fact),
                                        r1,
                                    );
                                    let b = _mm256_mullo_epi32(
                                        _mm256_set1_epi32(i_fact),
                                        r2,
                                    );
                                    _mm256_srai_epi32(
                                        _mm256_add_epi32(
                                            _mm256_add_epi32(a, b),
                                            _mm256_set1_epi32(16),
                                        ),
                                        5,
                                    )
                                } else {
                                    r1
                                };
                                store8_u16_avx2(
                                    v,
                                    _mm256_set1_epi32(max),
                                    out.as_mut_ptr().add(yy * stride + xx),
                                );
                            }
                            xx += 8;
                            continue;
                        }
                        let base = off as i32 + xx as i32 + i_idx;
                        let v = if i_fact != 0 {
                            ((32 - i_fact) * reference[(base + 1) as usize]
                                + i_fact * reference[(base + 2) as usize]
                                + 16)
                                >> 5
                        } else {
                            reference[(base + 1) as usize]
                        };
                        out[yy * stride + xx] = clip_to(v, max);
                        xx += 1;
                    }
                }
                if m == 26 && c == 0 && N < 32 && !disable_boundary_filter {
                    for yy in 0..N {
                        out[yy * stride] = clip_to(border[off + 1] + ((border[off - 1 - yy] - border[off]) >> 1), max);
                    }
                }
            } else {
                for i in 0..=N {
                    reference[off + i] = border[off - i];
                }
                if angle < 0 {
                    let inv = INV_ANGLE[m as usize - 11];
                    let lowest = (N as i32 * angle) >> 5;
                    if lowest < -1 {
                        for i in lowest..=-1 {
                            reference[(off as i32 + i) as usize] =
                                border[(off as i32 + ((i * inv + 128) >> 8)) as usize];
                        }
                    }
                } else {
                    for i in N + 1..=2 * N {
                        reference[off + i] = border[off - i];
                    }
                }
                for xx in 0..N {
                    let i_idx = ((xx as i32 + 1) * angle) >> 5;
                    let i_fact = ((xx as i32 + 1) * angle) & 31;
                    let mut yy = 0usize;
                    while yy < N {
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2
                            && N >= 8
                            && yy + 8 <= N
                            && (off as i32 + i_idx + 1) >= 0
                            && (off as i32 + i_idx + 9) < reference.len() as i32
                        {
                            use std::arch::x86_64::*;
                            let base0 = off as i32 + i_idx + yy as i32;
                            // SAFETY: chunk indices checked above against
                            // the reference slice bounds.
                            unsafe {
                                let r1 = _mm256_loadu_si256(
                                    reference.as_ptr().add(base0 as usize + 1) as *const __m256i,
                                );
                                let v = if i_fact != 0 {
                                    let r2 = _mm256_loadu_si256(
                                        reference.as_ptr().add(base0 as usize + 2)
                                            as *const __m256i,
                                    );
                                    let a = _mm256_mullo_epi32(
                                        _mm256_set1_epi32(32 - i_fact),
                                        r1,
                                    );
                                    let b = _mm256_mullo_epi32(
                                        _mm256_set1_epi32(i_fact),
                                        r2,
                                    );
                                    _mm256_srai_epi32(
                                        _mm256_add_epi32(
                                            _mm256_add_epi32(a, b),
                                            _mm256_set1_epi32(16),
                                        ),
                                        5,
                                    )
                                } else {
                                    r1
                                };
                                let mut tmp = [0u16; 8];
                                store8_u16_avx2(
                                    v,
                                    _mm256_set1_epi32(max),
                                    tmp.as_mut_ptr(),
                                );
                                for lane in 0..8 {
                                    out[(yy + lane) * stride + xx] = tmp[lane];
                                }
                            }
                            yy += 8;
                            continue;
                        }
                        let base = off as i32 + yy as i32 + i_idx;
                        let v = if i_fact != 0 {
                            ((32 - i_fact) * reference[(base + 1) as usize]
                                + i_fact * reference[(base + 2) as usize]
                                + 16)
                                >> 5
                        } else {
                            reference[(base + 1) as usize]
                        };
                        out[yy * stride + xx] = clip_to(v, max);
                        yy += 1;
                    }
                }
                if m == 10 && c == 0 && N < 32 && !disable_boundary_filter {
                    for xx in 0..N {
                        out[xx] = clip_to(border[off - 1] + ((border[off + 1 + xx] - border[off]) >> 1), max);
                    }
                }
            }
        }
    }
        }
    };
}

/// Generates the prediction of one block size: border, then prediction into
/// the plane (common case) or a stack buffer sized to the block when the
/// block is clipped by the picture edge.
macro_rules! define_predict_block {
    ($name:ident, $into:ident, $n:expr) => {
        #[allow(clippy::too_many_arguments)]
        fn $name(
            pic: &mut Picture,
            c: usize,
            x: usize,
            y: usize,
            mode: u8,
            strong: bool,
            disable_boundary_filter: bool,
            log2_ctb: u32,
            log2_min_tb: u32,
        ) {
            const N: usize = $n;

    let mut border = [-1i32; 4 * N + 1];
    build_border::<N>(pic, c, x, y, strong, mode, log2_ctb, log2_min_tb, &mut border);
    let off = 2 * N;
    if crate::trace::enabled("OC_ITRACE") {
        let mut s = String::new();
        for i in -(2 * N as i32)..=(2 * N as i32) {
            let sep = i == -(N as i32) || i == 0 || i == 1 || i == N as i32 + 1;
            s.push(if sep { '|' } else { ' ' });
            s.push_str(&format!("{:02x}", border[(off as i32 + i) as usize]));
        }
        eprintln!("ipred c{} xy{}:{} n{} mode{} {}", c, x, y, N, mode, s);
    }
    let bd = pic.depth(c);
    let max = (1i32 << bd) - 1;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
    let _ = use_avx2;
    // The prediction is written straight into the picture plane when the
    // block lies inside it (the common case); a block clipped by the picture
    // edge uses a stack buffer of exactly the block size.
    let (pw, ph) = {
        let p = pic.plane(c);
        (p.width, p.height)
    };
    if x + N <= pw && y + N <= ph {
        let base = (y - pic.first_row_of(c)) * pw + x;
        let plane = pic.plane_mut(c);
        let out = &mut plane.data[base..];
        $into(
            out,
            pw,
            &border,
            mode,
            c,
            max,
            disable_boundary_filter,
            use_avx2,
        );
    } else {
        let mut edge = [0u16; N * N];
        $into(
            &mut edge,
            N,
            &border,
            mode,
            c,
            max,
            disable_boundary_filter,
            use_avx2,
        );
        let top = pic.first_row_of(c);
        let plane = pic.plane_mut(c);
        if x < pw {
            let w = N.min(pw - x);
            for yy in 0..N {
                if y + yy >= ph {
                    break;
                }
                let base = (y + yy - top) * pw + x;
                plane.data[base..base + w].copy_from_slice(&edge[yy * N..yy * N + w]);
            }
        }
    }
        }
    };
}

define_predict_into!(predict_into_4, 4);
define_predict_into!(predict_into_8, 8);
define_predict_into!(predict_into_16, 16);
define_predict_into!(predict_into_32, 32);
define_predict_block!(predict_block_4, predict_into_4, 4);
define_predict_block!(predict_block_8, predict_into_8, 8);
define_predict_block!(predict_block_16, predict_into_16, 16);
define_predict_block!(predict_block_32, predict_into_32, 32);
