//! Residual coding (H.265 7.3.8.11) and inverse quantization.

use crate::cabac::{CabacDecoder, ContextModel};
use crate::contexts::*;
use crate::error::{Error, Result};
use crate::param::{Pps, Sps};
use crate::transform::dequantize;

/// Context coded bin inside a residual block, with an optional trace.
fn rc(cabac: &mut CabacDecoder, models: &mut [ContextModel], ctx: usize) -> u32 {
    if std::env::var_os("OC_RTRACE").is_some() {
        eprint!("ctx {}", ctx);
    }
    let v = cabac.decode_bin(&mut models[ctx]);
    if std::env::var_os("OC_RTRACE").is_some() {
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
const CTX_IDX_MAP: [[u8; 80]; 3] = [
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

/// Positions of a k x k block in diagonal scan order.
fn diagonal(k: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(k * k);
    for d in 0..(2 * k - 1) {
        let lo = d.saturating_sub(k - 1);
        let hi = d.min(k - 1);
        for x in lo..=hi {
            out.push((x, d - x));
        }
    }
    out
}

/// Positions inside one 4x4 coefficient group, in coding order.
fn inner(scan: u8) -> Vec<(usize, usize)> {
    match scan {
        SCAN_DIAG => diagonal(4),
        SCAN_HORIZ => (0..16).map(|i| (i % 4, i / 4)).collect(),
        _ => (0..16).map(|i| (i / 4, i % 4)).collect(),
    }
}

/// Full scan order of a transform block: coefficient group order first, then
/// the order inside each group.
pub fn scan_order(log2_size: u32, scan: u8) -> Vec<(usize, usize)> {
    let n = 1usize << log2_size;
    let cg = n / 4;
    let groups: Vec<(usize, usize)> = match scan {
        SCAN_DIAG => diagonal(cg),
        SCAN_HORIZ => (0..cg * cg).map(|i| (i % cg, i / cg)).collect(),
        _ => (0..cg * cg).map(|i| (i / cg, i % cg)).collect(),
    };
    let inside = inner(scan);
    let mut out = Vec::with_capacity(n * n);
    for (cx, cy) in groups {
        for &(x, y) in inside.iter() {
            out.push((cx * 4 + x, cy * 4 + y));
        }
    }
    out
}

fn last_sig_ctx(cidx: usize, log2_size: u32, bin: u32) -> usize {
    if cidx == 0 {
        let offset = 3 * (log2_size - 2) + ((log2_size - 1) >> 2);
        let shift = (log2_size + 1) >> 2;
        LAST_SIG_X + (offset + (bin >> shift)) as usize
    } else {
        LAST_SIG_X + 15 + (bin >> (log2_size - 2)) as usize
    }
}

/// Decodes coeff_abs_level_remaining (H.265 9.3.3.2).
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
        let suffix = if k > 0 { cabac.read_bypass_bits(k) } else { 0 };
        (((1u32 << pm3) + 2) << rice) + suffix
    };
    Ok(value as i32)
}

/// Everything the residual decoder learned about one transform block.
pub struct Residual {
    /// Dequantized coefficients in raster order.
    pub coeffs: Vec<i32>,
    pub transform_skip: bool,
    /// True when no coefficient was coded, so no transform has to run.
    pub empty: bool,
}

/// Decodes one transform block. qp is the already derived quantisation
/// parameter of this component, including the bit depth offset.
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
) -> Result<Residual> {
    let bit_depth = if cidx == 0 { sps.bit_depth_luma } else { sps.bit_depth_chroma };
    let n = 1usize << log2_size;
    let cg_n = n / 4;

    let mut transform_skip = false;
    let max_skip_log2 = pps.log2_max_transform_skip_block_size_minus2 + 2;
    // H.265 7.3.8.11: no transform_skip_flag is coded when the block is
    // already flagged cu_transquant_bypass_flag.
    if pps.transform_skip_enabled && !transquant_bypass && log2_size <= max_skip_log2 {
        let ctx = TRANSFORM_SKIP + if cidx == 0 { 0 } else { 1 };
        transform_skip = rc(cabac, models, ctx) != 0;
    }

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
    let mut num_coeff = 0usize;
    for (i, &(x, y)) in order.iter().enumerate() {
        if x == last_x && y == last_y {
            num_coeff = i;
            break;
        }
    }
    let num_last_subset = num_coeff >> 4;
    let last_pos_in_cg = num_coeff & 15;
    let (lx_cg, ly_cg) = (last_x / 4, last_y / 4);

    let mut sig_group = vec![false; cg_n * cg_n];
    let mut coeffs = vec![0i32; n * n];
    let mut greater1_ctx = 1usize;
    let mut any = false;

    for i in (0..=num_last_subset).rev() {
        let (cx, cy) = (order[i * 16].0 / 4, order[i * 16].1 / 4);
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

        let mut positions: Vec<usize> = Vec::new();
        let n_end: i32 = if last_subset {
            positions.push(last_pos_in_cg);
            last_pos_in_cg as i32 - 1
        } else {
            15
        };

        if n_end >= 0 {
            let map = &CTX_IDX_MAP[scan as usize];
            let base = row * 16;
            let mut pos = n_end as usize;
            while pos > 0 {
                let ctx = SIG_COEFF + map[base + pos] as usize + cg_offset;
                if rc(cabac, models, ctx) != 0 {
                    positions.push(pos);
                }
                pos -= 1;
            }
            if implicit_non_zero && positions.is_empty() {
                positions.push(0);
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
                let ctx = SIG_COEFF + dc_offset;
                if rc(cabac, models, ctx) != 0 {
                    positions.push(0);
                }
            }
        }

        let nb = positions.len();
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
        // H.265 7.3.8.11: with cu_transquant_bypass_flag no sign is hidden.
        let sign_hidden = pps.sign_data_hiding
            && !transquant_bypass
            && last_nz as i32 - first_nz as i32 >= 4;
        let sign_count = if sign_hidden { nb - 1 } else { nb };
        let mut signs = 0u32;
        for _ in 0..sign_count {
            signs = (signs << 1) | cabac.decode_bypass();
        }

        let mut rice = 0u32;
        let mut sum_abs = 0i32;
        for m in 0..nb {
            let pos = positions[m];
            let mut level: i32;
            if m < 8 {
                level = 1 + gt1[m] as i32;
                let escape = if Some(m) == first_gt1 { 3 } else { 2 };
                if level == escape {
                    level += abs_level_remaining(cabac, rice)?;
                    if level > (3 << rice) {
                        rice = (rice + 1).min(4);
                    }
                }
            } else {
                level = 1 + abs_level_remaining(cabac, rice)?;
                if level > (3 << rice) {
                    rice = (rice + 1).min(4);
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
            let (x, y) = order[i * 16 + pos];
            coeffs[y * n + x] = if transquant_bypass {
                // H.265 8.6.2: with the bypass the coded levels are the
                // residual coefficients, no scaling is applied.
                level
            } else {
                dequantize(level, qp, bit_depth, log2_size)
            };
        }
    }

    Ok(Residual {
        coeffs,
        transform_skip,
        empty: !any,
    })
}