//! Residual coding (H.265 7.3.8.11) and inverse quantization.

use crate::cabac::{CabacDecoder, ContextModel};
use crate::contexts::*;
use crate::error::{Error, Result};
use crate::param::{Pps, Sps};
use crate::transform::LEVEL_SCALE;

/// Context coded bin inside a residual block, with an optional trace.
#[inline(always)]
fn rc(cabac: &mut CabacDecoder, models: &mut [ContextModel], ctx: usize) -> u32 {
    if crate::trace::enabled("OC_RTRACE") {
        eprint!("ctx {}", ctx);
    }
    let v = cabac.decode_bin(&mut models[ctx]);
    if crate::trace::enabled("OC_RTRACE") {
        eprintln!(" -> {}", v);
    }
    v
}

pub const SCAN_DIAG: u8 = 0;
pub const SCAN_HORIZ: u8 = 1;
pub const SCAN_VERT: u8 = 2;

/// Context indices of significant_coeff_flag, indexed by the scan position
/// inside the coefficient group (table 9-43 composed with the scan order).
///
/// The five rows are: 4x4 transform block, the three neighbour configurations
/// (no neighbour, right neighbour, lower neighbour) and the transform skip /
/// transquant bypass variant.
pub const CTX_IDX_MAP: [[u8; 80]; 3] = [
    [
        // diagonal scan
        0, 2, 1, 6, 3, 4, 7, 6, 4, 5, 7, 8, 5, 8, 8, 8, //
        1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
        2, 1, 2, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 0, 0, 0, //
        2, 2, 1, 2, 1, 0, 2, 1, 0, 0, 1, 0, 0, 0, 0, 0, //
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, //
    ],
    [
        // horizontal scan
        0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8, //
        1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, //
        2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, //
        2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, //
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, //
    ],
    [
        // vertical scan
        0, 2, 6, 7, 1, 3, 6, 7, 4, 4, 8, 8, 5, 5, 8, 8, //
        1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, //
        2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, //
        2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, //
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, //
    ],
];

/// Number of scan positions of a block of the given size.
const fn scan_len(log2_size: u32) -> usize {
    1usize << (log2_size * 2)
}

/// Byte offset of one scan order inside [`SCAN_TABLE`].
const fn scan_slot(log2_size: u32, scan: u8) -> usize {
    // Sizes are laid out smallest first: 4x4 (16), 8x8 (64), 16x16 (256),
    // 32x32 (1024), each with three scan types.
    let base = match log2_size {
        2 => 0,
        3 => 16 * 3,
        4 => 16 * 3 + 64 * 3,
        5 => 16 * 3 + 64 * 3 + 256 * 3,
        _ => return 0,
    };
    base + scan_len(log2_size) * scan as usize
}

const SCAN_TABLE_PAIRS: usize = (16 + 64 + 256 + 1024) * 3;

/// Every scan order the decoder can need, built once at compile time.
///
/// Building these per transform block used to cost a `Vec` allocation and up
/// to 1024 writes even for blocks that turned out to be empty, which is the
/// common case in low bitrate streams.
static SCAN_TABLE: [(u8, u8); SCAN_TABLE_PAIRS] = build_scan_table();

const fn build_scan_table() -> [(u8, u8); SCAN_TABLE_PAIRS] {
    let mut table = [(0u8, 0u8); SCAN_TABLE_PAIRS];
    let mut log2 = 2u32;
    while log2 <= 5 {
        let cg = (1usize << log2) / 4;
        let mut scan = 0u8;
        while scan < 3 {
            let slot = scan_slot(log2, scan);
            let mut inside = [(0u8, 0u8); 16];
            inner_const(scan, &mut inside);
            // Coefficient groups in the order the scan type prescribes, and
            // the positions inside each group in coding order.
            let mut i = 0usize;
            let mut g = 0usize;
            while g < cg * cg {
                let (gx, gy) = group_at(scan, cg, g);
                let mut k = 0usize;
                while k < 16 {
                    let (ix, iy) = inside[k];
                    table[slot + i] =
                        ((gx * 4 + ix as usize) as u8, (gy * 4 + iy as usize) as u8);
                    i += 1;
                    k += 1;
                }
                g += 1;
            }
            scan += 1;
        }
        log2 += 1;
    }
    table
}

/// Position of coefficient group `g` in the traversal order of a scan type.
const fn group_at(scan: u8, cg: usize, g: usize) -> (usize, usize) {
    match scan {
        0 => {
            // Diagonal: walk anti-diagonals, each from low x to high x.
            let mut d = 0usize;
            let mut seen = 0usize;
            while d < 2 * cg - 1 {
                let lo = if d >= cg - 1 { d - (cg - 1) } else { 0 };
                let hi = if d < cg - 1 { d } else { cg - 1 };
                let count = hi - lo + 1;
                if g < seen + count {
                    let x = lo + (g - seen);
                    return (x, d - x);
                }
                seen += count;
                d += 1;
            }
            (0, 0)
        }
        1 => (g % cg, g / cg),
        _ => (g / cg, g % cg),
    }
}

const fn inner_const(scan: u8, out: &mut [(u8, u8); 16]) {
    match scan {
        0 => {
            // diagonal
            let mut i = 0;
            let mut d = 0;
            while d < 7 {
                let lo = if d >= 3 { d - 3 } else { 0 };
                let hi = if d < 3 { d } else { 3 };
                let mut x = lo;
                while x <= hi {
                    out[i] = (x as u8, (d - x) as u8);
                    i += 1;
                    x += 1;
                }
                d += 1;
            }
        }
        1 => {
            let mut i = 0;
            while i < 16 {
                out[i] = ((i % 4) as u8, (i / 4) as u8);
                i += 1;
            }
        }
        _ => {
            let mut i = 0;
            while i < 16 {
                out[i] = ((i / 4) as u8, (i % 4) as u8);
                i += 1;
            }
        }
    }
}

/// Scan order of a transform block as (x, y) pairs.
#[inline]
pub fn scan_order(log2_size: u32, scan: u8) -> &'static [(u8, u8)] {
    let slot = scan_slot(log2_size, scan);
    let len = scan_len(log2_size);
    &SCAN_TABLE[slot..slot + len]
}

/// Reverse of [`scan_order`]: the scan index of every raster position.
///
/// Used to locate the last significant coefficient without walking the scan
/// order, which used to cost up to 1024 comparisons per transform block.
const SCAN_POS_TABLE_PAIRS: usize = 16 + 64 + 256 + 1024;

static SCAN_POS: [u16; SCAN_POS_TABLE_PAIRS * 3] = build_scan_pos_table();

const fn base_offset(log2_size: u32) -> usize {
    match log2_size {
        2 => 0,
        3 => 16,
        4 => 16 + 64,
        5 => 16 + 64 + 256,
        _ => 0,
    }
}

const fn build_scan_pos_table() -> [u16; SCAN_POS_TABLE_PAIRS * 3] {
    let mut table = [0u16; SCAN_POS_TABLE_PAIRS * 3];
    let mut log2 = 2u32;
    while log2 <= 5 {
        let n = 1usize << log2;
        let mut scan = 0u8;
        while scan < 3 {
            let order_slot = scan_slot(log2, scan);
            let pos_slot = base_offset(log2) * 3 + n * n * scan as usize;
            let mut i = 0usize;
            while i < n * n {
                let (x, y) = SCAN_TABLE[order_slot + i];
                table[pos_slot + y as usize * n + x as usize] = i as u16;
                i += 1;
            }
            scan += 1;
        }
        log2 += 1;
    }
    table
}

/// Scan index of the coefficient at (x, y) for the given block size and scan.
#[inline]
pub fn scan_pos(log2_size: u32, scan: u8, x: usize, y: usize) -> usize {
    let n = 1usize << log2_size;
    let slot = base_offset(log2_size) * 3 + n * n * scan as usize;
    SCAN_POS[slot + y * n + x] as usize
}

pub fn last_sig_ctx(cidx: usize, log2_size: u32, bin: u32) -> usize {
    if cidx == 0 {
        let offset = 3 * (log2_size - 2) + ((log2_size - 1) >> 2);
        let shift = (log2_size + 1) >> 2;
        LAST_SIG_X + (offset + (bin >> shift)) as usize
    } else {
        LAST_SIG_X + 15 + (bin >> (log2_size - 2)) as usize
    }
}

/// Decodes coeff_abs_level_remaining (H.265 9.3.3.2).
#[inline(always)]
fn abs_level_remaining(cabac: &mut CabacDecoder, rice: u32) -> Result<i32> {
    let mut prefix = 0u32;
    while cabac.decode_bypass() == 1 {
        prefix += 1;
        if prefix > 32 {
            return Err(Error::Cabac("coefficient level prefix overflow"));
        }
    }
    let value = if prefix < 3 {
        let suffix = if rice > 0 { cabac.read_bypass_bits(rice) } else { 0 };
        (prefix << rice) + suffix
    } else {
        let pm3 = prefix - 3;
        let k = pm3 + rice;
        if k > 28 {
            return Err(Error::Cabac("coefficient level out of range"));
        }
        let suffix = if k > 0 { cabac.read_bypass_bits(k) } else { 0 };
        (((1u32 << pm3) + 2) << rice) + suffix
    };
    Ok(value as i32)
}

/// Everything the residual decoder learned about one transform block.
///
/// The dequantized coefficients are written into the caller's scratch buffer
/// (raster order, n*n entries) instead of being returned in a fresh
/// allocation: a transform block is decoded millions of times per second and
/// the per-block heap traffic dominated the residual stage.
pub struct Residual {
    pub transform_skip: bool,
    /// True when no coefficient was coded, so no transform has to run.
    pub empty: bool,
    /// Residual DPCM and its direction, if used (8.6.8).
    pub rdpcm: Option<Rdpcm>,
}

/// Direction in which residual DPCM accumulates.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rdpcm {
    Horizontal,
    Vertical,
}

/// Decodes one transform block. qp is the already derived quantisation
/// parameter of this component, including the bit depth offset, and
/// `intra_mode` the prediction mode of an intra block, None for inter, and
/// `scaling` the scaling factors of this block in raster order when the
/// stream uses scaling lists.
#[allow(clippy::too_many_arguments)]
pub fn decode(
    cabac: &mut CabacDecoder,
    models: &mut [ContextModel],
    sps: &Sps,
    pps: &Pps,
    log2_size: u32,
    cidx: usize,
    scan: u8,
    qp: i32,
    transquant_bypass: bool,
    intra_mode: Option<u8>,
    scaling: Option<&[u8]>,
    coeffs: &mut [i32; 1024],
) -> Result<Residual> {
    let bit_depth = if cidx == 0 { sps.bit_depth_luma } else { sps.bit_depth_chroma };
    let n = 1usize << log2_size;
    let cg_n = n / 4;
    let coeffs: &mut [i32] = &mut coeffs[..n * n];

    let mut transform_skip = false;
    let max_skip_log2 = pps.log2_max_transform_skip_block_size_minus2 + 2;
    // H.265 7.3.8.11: no transform_skip_flag is coded when the block is
    // already flagged cu_transquant_bypass_flag.
    if pps.transform_skip_enabled && !transquant_bypass && log2_size <= max_skip_log2 {
        let ctx = TRANSFORM_SKIP + if cidx == 0 { 0 } else { 1 };
        transform_skip = rc(cabac, models, ctx) != 0;
    }

    // Scaling lists apply to skipped transforms of 4x4 only (8.6.4.2).
    let scaling = scaling.filter(|_| !transform_skip || log2_size == 2);

    // Residual DPCM: signalled for inter blocks, implied by a purely
    // horizontal or vertical prediction for intra ones (7.3.8.11).
    let untransformed = transform_skip || transquant_bypass;
    let rdpcm = match intra_mode {
        None if untransformed && sps.explicit_rdpcm => {
            let c = (cidx != 0) as usize;
            if rc(cabac, models, RDPCM + c) == 0 {
                None
            } else if rc(cabac, models, RDPCM_DIR + c) != 0 {
                Some(Rdpcm::Vertical)
            } else {
                Some(Rdpcm::Horizontal)
            }
        }
        Some(10) if untransformed && sps.implicit_rdpcm => Some(Rdpcm::Horizontal),
        Some(26) if untransformed && sps.implicit_rdpcm => Some(Rdpcm::Vertical),
        _ => None,
    };
    // One context for every sig_coeff_flag of the block (9.3.4.2.5).
    let single_sig_ctx = (sps.transform_skip_context && untransformed)
        .then_some(SIG_COEFF + if cidx == 0 { 42 } else { 43 });
    let rice_stat = RICE_STAT + if cidx == 0 { 2 } else { 0 } + untransformed as usize;

    // Last significant coefficient position, split into a prefix and a
    // bypass coded suffix.
    let max = (log2_size << 1) - 1;
    let mut lx = 0u32;
    while lx < max {
        let ctx = last_sig_ctx(cidx, log2_size, lx);
        if rc(cabac, models, ctx) == 0 {
            break;
        }
        lx += 1;
    }
    let mut ly = 0u32;
    while ly < max {
        let ctx = last_sig_ctx(cidx, log2_size, ly) + 18;
        if rc(cabac, models, ctx) == 0 {
            break;
        }
        ly += 1;
    }

    let mut last_x = lx as usize;
    if lx > 3 {
        let bits = (lx >> 1) - 1;
        let suffix = cabac.read_bypass_bits(bits) as usize;
        last_x = (((1usize << ((lx >> 1) - 1)) * (2 + (lx & 1) as usize)) + suffix) as usize;
    }
    let mut last_y = ly as usize;
    if ly > 3 {
        let bits = (ly >> 1) - 1;
        let suffix = cabac.read_bypass_bits(bits) as usize;
        last_y = (((1usize << ((ly >> 1) - 1)) * (2 + (ly & 1) as usize)) + suffix) as usize;
    }

    if scan == SCAN_VERT {
        std::mem::swap(&mut last_x, &mut last_y);
    }

    let order = scan_order(log2_size, scan);
    let num_coeff = scan_pos(log2_size, scan, last_x, last_y);
    let num_last_subset = num_coeff >> 4;
    let last_pos_in_cg = num_coeff & 15;
    let (lx_cg, ly_cg) = (last_x / 4, last_y / 4);

    // Fixed size scratch: a 32x32 block is the largest, so 8x8 coefficient
    // groups and 1024 coefficients always fit.  These used to be heap
    // allocated per transform block.
    let mut sig_group = [false; 64];
    // Only the block's own samples are cleared; the rest of the scratch is
    // never read.
    coeffs.fill(0);
    let mut greater1_ctx = 1usize;
    let mut any = false;
    let mut positions = [0usize; 16];

    // H.265 8.6.3 dequantisation factors are constant for the whole block
    // (qp, bit depth and transform size are fixed), so the division by six
    // and the shift are hoisted out of the coefficient loop.  Without a
    // scaling list every position uses m = 16 and the whole factor is one
    // value; with one, only the per-position multiplier varies.
    let dq_shift = (bit_depth as i32 + log2_size as i32 - 5).max(1);
    let dq_add = 1i64 << (dq_shift - 1);
    let dq_q = qp.div_euclid(6);
    let dq_r = qp.rem_euclid(6) as usize;
    let dq_base = LEVEL_SCALE[dq_r] as i64;
    let dq_left = dq_q.max(0);
    let dq_right = (-dq_q).max(0);
    let dq_flat = if scaling.is_none() {
        let s = dq_base * 16;
        Some(if dq_left > 0 { s << dq_left } else { s >> dq_right })
    } else {
        None
    };
    let dq_scale = |m: i64| -> i64 {
        let s = dq_base * m;
        if dq_left > 0 {
            s << dq_left
        } else {
            s >> dq_right
        }
    };
    let dq = |level: i32, factor: i64| -> i32 {
        (((level as i64 * factor + dq_add) >> dq_shift).clamp(-32768, 32767)) as i32
    };

    for i in (0..=num_last_subset).rev() {
        let (cx, cy) = (order[i * 16].0 as usize / 4, order[i * 16].1 as usize / 4);
        let last_subset = i == num_last_subset;

        let mut implicit_non_zero = false;
        let coded = if !last_subset && i > 0 {
            let mut ctx_cg = 0;
            if cx + 1 < cg_n && sig_group[cy * cg_n + cx + 1] {
                ctx_cg += 1;
            }
            if cy + 1 < cg_n && sig_group[(cy + 1) * cg_n + cx] {
                ctx_cg += 1;
            }
            let ctx = CODED_SUB_BLOCK + ctx_cg.min(1) + if cidx > 0 { 2 } else { 0 };
            let flag = rc(cabac, models, ctx) != 0;
            implicit_non_zero = flag;
            flag
        } else {
            (cx == lx_cg && cy == ly_cg) || (cx == 0 && cy == 0)
        };
        sig_group[cy * cg_n + cx] = coded;
        if !coded {
            continue;
        }

        let mut prev_sig = 0usize;
        if cx + 1 < cg_n && sig_group[cy * cg_n + cx + 1] {
            prev_sig += 1;
        }
        if cy + 1 < cg_n && sig_group[(cy + 1) * cg_n + cx] {
            prev_sig += 2;
        }

        let row = if log2_size == 2 {
            0
        } else {
            prev_sig + 1
        };
        let cg_offset = if cidx != 0 { 27 } else { 0 };
        let cg_offset = if log2_size != 2 {
            if cidx == 0 {
                let extra = if cx > 0 || cy > 0 { 3 } else { 0 };
                let size_extra = if log2_size == 3 {
                    if scan == SCAN_DIAG {
                        9
                    } else {
                        15
                    }
                } else {
                    21
                };
                cg_offset + extra + size_extra
            } else if log2_size == 3 {
                cg_offset + 9
            } else {
                cg_offset + 12
            }
        } else {
            cg_offset
        };

        let mut nb = 0usize;
        let n_end: i32 = if last_subset {
            positions[0] = last_pos_in_cg;
            nb = 1;
            last_pos_in_cg as i32 - 1
        } else {
            15
        };

        if n_end >= 0 {
            let map = &CTX_IDX_MAP[scan as usize];
            let base = row * 16;
            let mut pos = n_end as usize;
            while pos > 0 {
                let ctx = single_sig_ctx
                    .unwrap_or(SIG_COEFF + map[base + pos] as usize + cg_offset);
                if rc(cabac, models, ctx) != 0 {
                    positions[nb] = pos;
                    nb += 1;
                }
                pos -= 1;
            }
            if implicit_non_zero && nb == 0 {
                positions[0] = 0;
                nb = 1;
            } else {
                let dc_offset = if i == 0 {
                    if cidx == 0 {
                        0
                    } else {
                        27
                    }
                } else {
                    2 + cg_offset
                };
                let ctx = single_sig_ctx.unwrap_or(SIG_COEFF + dc_offset);
                if rc(cabac, models, ctx) != 0 {
                    positions[nb] = 0;
                    nb += 1;
                }
            }
        }

        if nb == 0 {
            continue;
        }
        any = true;

        let mut ctx_set = if i > 0 && cidx == 0 { 2 } else { 0 };
        if i != num_last_subset && greater1_ctx == 0 {
            ctx_set += 1;
        }
        greater1_ctx = 1;

        let mut gt1 = [0u32; 8];
        for m in 0..nb.min(8) {
            let ctx = GT1 + if cidx > 0 { 16 } else { 0 } + (ctx_set << 2) + greater1_ctx;
            let flag = rc(cabac, models, ctx) as u32;
            gt1[m] = flag;
            // H.265 9.3.4.2.4: the context only advances while it is non zero, so
            // after a coefficient with an absolute level above one every following
            // flag in the sub block reuses context 0.
            if flag == 1 {
                greater1_ctx = 0;
            } else if greater1_ctx > 0 && greater1_ctx < 3 {
                greater1_ctx += 1;
            }
        }
        let first_gt1 = gt1[..nb.min(8)].iter().position(|&f| f == 1);
        if let Some(f) = first_gt1 {
            let ctx = GT2 + if cidx > 0 { 4 } else { 0 } + ctx_set;
            gt1[f] += rc(cabac, models, ctx) as u32;
        }

        let last_nz = positions[0];
        let first_nz = positions[nb - 1];
        // H.265 7.3.8.11: no sign is hidden in lossless blocks or in ones
        // with residual DPCM.
        let sign_hidden = pps.sign_data_hiding
            && !transquant_bypass
            && rdpcm.is_none()
            && last_nz as i32 - first_nz as i32 >= 4;
        let sign_count = if sign_hidden { nb - 1 } else { nb };
        if sps.cabac_bypass_alignment {
            // Only when a coeff_abs_level_remaining follows (escapeDataPresent).
            let mut levels = gt1[..nb.min(8)].iter().enumerate();
            if nb > 8 || levels.any(|(m, &f)| f == if Some(m) == first_gt1 { 2 } else { 1 }) {
                cabac.align_bypass();
            }
        }
        let signs = cabac.read_bypass_bits(sign_count as u32);

        // The rice parameter starts from zero and stays below five, or starts
        // from statistics of earlier blocks and is not limited (9.3.3.11).
        let (mut rice, rice_max) = if sps.persistent_rice {
            (models[rice_stat].state as u32 / 4, u32::MAX)
        } else {
            (0, 4)
        };
        let mut update_stat = sps.persistent_rice;
        let mut remaining =
            |cabac: &mut CabacDecoder, models: &mut [ContextModel], rice: u32| -> Result<i32> {
                let value = abs_level_remaining(cabac, rice)?;
                if update_stat {
                    // The first one of each sub-block adapts the statistics.
                    update_stat = false;
                    let stat = &mut models[rice_stat].state;
                    if value >= 3 << (*stat / 4) {
                        *stat += 1;
                    } else if 2 * value < 1 << (*stat / 4) && *stat > 0 {
                        *stat -= 1;
                    }
                }
                Ok(value)
            };
        let mut sum_abs = 0i32;
        let order_cg = &order[i * 16..i * 16 + 16];
        // Common case: an ordinary transform block without a scaling list.
        // Hoisting the branch keeps the per-coefficient path free of the
        // bypass/scaling checks.
        if !transquant_bypass {
            if let Some(factor) = dq_flat {
                for m in 0..nb {
                    let pos = positions[m & 15];
                    let mut level: i32;
                    if m < 8 {
                        level = 1 + gt1[m & 7] as i32;
                        let escape = if Some(m) == first_gt1 { 3 } else { 2 };
                        if level == escape {
                            level += remaining(cabac, models, rice)?;
                            if level > (3 << rice) {
                                rice = (rice + 1).min(rice_max);
                            }
                        }
                    } else {
                        level = 1 + remaining(cabac, models, rice)?;
                        if level > (3 << rice) {
                            rice = (rice + 1).min(rice_max);
                        }
                    }
                    if sign_hidden {
                        sum_abs += level;
                    }
                    let negative = if sign_hidden && pos == first_nz {
                        (sum_abs & 1) != 0
                    } else {
                        ((signs >> (sign_count.saturating_sub(m + 1))) & 1) != 0
                    };
                    if negative {
                        level = -level;
                    }
                    let (x, y) = order_cg[pos & 15];
                    let dst = (y as usize & (n - 1)) * n + (x as usize & (n - 1));
                    coeffs[dst] = dq(level, factor);
                }
                continue;
            }
        }
        for m in 0..nb {
            let pos = positions[m & 15];
            let mut level: i32;
            if m < 8 {
                level = 1 + gt1[m & 7] as i32;
                let escape = if Some(m) == first_gt1 { 3 } else { 2 };
                if level == escape {
                    level += remaining(cabac, models, rice)?;
                    if level > (3 << rice) {
                        rice = (rice + 1).min(rice_max);
                    }
                }
            } else {
                level = 1 + remaining(cabac, models, rice)?;
                if level > (3 << rice) {
                    rice = (rice + 1).min(rice_max);
                }
            }
            if sign_hidden {
                sum_abs += level;
            }
            let negative = if sign_hidden && pos == first_nz {
                (sum_abs & 1) != 0
            } else {
                ((signs >> (sign_count.saturating_sub(m + 1))) & 1) != 0
            };
            if negative {
                level = -level;
            }
            let (x, y) = order_cg[pos & 15];
            let dst = (y as usize & (n - 1)) * n + (x as usize & (n - 1));
            coeffs[dst] = if transquant_bypass {
                // H.265 8.6.2: with the bypass the coded levels are the
                // residual coefficients, no scaling is applied.
                level
            } else {
                dq(level, dq_scale(scaling.unwrap()[dst] as i64))
            };
        }
    }
    if any {
    }

    Ok(Residual {
        transform_skip,
        empty: !any,
        rdpcm,
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Reference implementation: the straightforward scan order construction.
    fn reference_scan(log2_size: u32, scan: u8) -> Vec<(usize, usize)> {
        let n = 1usize << log2_size;
        let cg = n / 4;
        let inside: Vec<(usize, usize)> = match scan {
            0 => {
                let mut v = Vec::new();
                for d in 0..7usize {
                    let lo = d.saturating_sub(3);
                    let hi = d.min(3);
                    for x in lo..=hi {
                        v.push((x, d - x));
                    }
                }
                v
            }
            1 => (0..16).map(|i| (i % 4, i / 4)).collect(),
            _ => (0..16).map(|i| (i / 4, i % 4)).collect(),
        };
        let groups: Vec<(usize, usize)> = match scan {
            0 => {
                let mut v = Vec::new();
                for d in 0..(2 * cg - 1) {
                    let lo = d.saturating_sub(cg - 1);
                    let hi = d.min(cg - 1);
                    for x in lo..=hi {
                        v.push((x, d - x));
                    }
                }
                v
            }
            1 => (0..cg * cg).map(|i| (i % cg, i / cg)).collect(),
            _ => (0..cg * cg).map(|i| (i / cg, i % cg)).collect(),
        };
        let mut out = Vec::new();
        for (cx, cy) in groups {
            for &(x, y) in inside.iter() {
                out.push((cx * 4 + x, cy * 4 + y));
            }
        }
        out
    }

    #[test]
    fn scan_order_matches_reference() {
        for log2 in 2..=5u32 {
            for scan in 0..3u8 {
                let want = reference_scan(log2, scan);
                let got = scan_order(log2, scan);
                assert_eq!(want.len(), got.len(), "len log2 {} scan {}", log2, scan);
                for (i, w) in want.iter().enumerate() {
                    assert_eq!(*w, (got[i].0 as usize, got[i].1 as usize),
                        "log2 {} scan {} at {}", log2, scan, i);
                }
            }
        }
    }

    #[test]
    fn scan_pos_inverts_scan_order() {
        for log2 in 2..=5u32 {
            for scan in 0..3u8 {
                let order = scan_order(log2, scan);
                for (i, &(x, y)) in order.iter().enumerate() {
                    assert_eq!(scan_pos(log2, scan, x as usize, y as usize), i,
                        "log2 {} scan {} pos {} ({},{})", log2, scan, i, x, y);
                }
            }
        }
    }
}
