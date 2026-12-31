//! Residual coding (H.265 7.3.8.11) and inverse quantization.

use crate::cabac::{BypassBins, CabacDecoder, ContextModel};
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
static SCAN_TABLE: [(u8, u8); SCAN_TABLE_PAIRS] = SCANS;

/// [`SCAN_TABLE`] for other constants, which cannot refer to a static before
/// Rust 1.83.
const SCANS: [(u8, u8); SCAN_TABLE_PAIRS] = build_scan_table();

const fn build_scan_table() -> [(u8, u8); SCAN_TABLE_PAIRS] {
    let mut table = [(0u8, 0u8); SCAN_TABLE_PAIRS];
    let mut log2 = 2u32;
    while log2 <= 5 {
        let cg = (1usize << log2) / 4;
        let mut scan = 0u8;
        while scan < 3 {
            let slot = scan_slot(log2, scan);
            let inside = inner_const(scan);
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

const fn inner_const(scan: u8) -> [(u8, u8); 16] {
    let mut out = [(0u8, 0u8); 16];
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
    out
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
                let (x, y) = SCANS[order_slot + i];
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
fn abs_level_remaining(cabac: &mut CabacDecoder, bins: &mut BypassBins, rice: u32) -> Result<i32> {
    let prefix = bins.read_unary(cabac, 32);
    if prefix > 32 {
        return Err(Error::Cabac("coefficient level prefix overflow"));
    }
    if prefix <= 3 {
        return Ok(((prefix << rice) + bins.read(cabac, rice)) as i32);
    }
    let bits = prefix - 3 + rice;
    if bits > 28 {
        return Err(Error::Cabac("coefficient level out of range"));
    }
    Ok(((((1 << (prefix - 3)) + 2) << rice) + bins.read(cabac, bits)) as i32)
}

/// Everything the residual decoder learned about one transform block.
///
/// The dequantized coefficients are written into the caller's buffer, in raster
/// order. It has to be zero before, and what uses the coefficients clears it.
pub struct Residual {
    pub transform_skip: bool,
    /// Columns and rows from the first on that hold all coefficients, zero
    /// when there are none.
    pub columns: usize,
    pub rows: usize,
    /// Residual DPCM and its direction, if used (8.6.8).
    pub rdpcm: Option<Rdpcm>,
}

/// Direction in which residual DPCM accumulates.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rdpcm {
    Horizontal,
    Vertical,
}

/// The scaling process of 8.6.4.2 for one block.
struct Dequant<'a> {
    /// `levelScale << (qP / 6)`, times 16 when no scaling list applies.
    factor: i64,
    round: i64,
    shift: u32,
    list: Option<&'a [u8]>,
}

impl<'a> Dequant<'a> {
    fn new(qp: i32, bit_depth: u32, log2_size: u32, bypass: bool, list: Option<&'a [u8]>) -> Self {
        if bypass {
            // The levels are the residual (8.6.2).
            return Dequant { factor: 1, round: 0, shift: 0, list: None };
        }
        let shift = bit_depth + log2_size - 5;
        let scale = LEVEL_SCALE[qp.rem_euclid(6) as usize] as i64;
        let factor = scale << qp.div_euclid(6).max(0);
        Dequant { factor: if list.is_some() { factor } else { factor * 16 }, round: 1 << (shift - 1), shift, list }
    }

    #[inline(always)]
    fn apply(&self, level: i32, at: usize) -> i16 {
        let factor = match self.list {
            Some(list) => self.factor * list[at] as i64,
            None => self.factor,
        };
        ((level as i64 * factor + self.round) >> self.shift).clamp(-32768, 32767) as i16
    }
}

/// Decodes one transform block. qp is the already derived quantisation
/// parameter of this component, including the bit depth offset, and
/// `intra_mode` the prediction mode of an intra block, None for inter, and
/// `scaling` the scaling factors of this block in raster order when the
/// stream uses scaling lists.
#[allow(clippy::too_many_arguments)]
pub fn decode(
    cabac: &mut CabacDecoder,
    models: &mut [ContextModel; NUM_CONTEXTS],
    sps: &Sps,
    pps: &Pps,
    log2_size: u32,
    cidx: usize,
    scan: u8,
    qp: i32,
    transquant_bypass: bool,
    intra_mode: Option<u8>,
    scaling: Option<&[u8]>,
    coeffs: &mut [i16; 1024],
) -> Result<Residual> {
    let bit_depth = if cidx == 0 { sps.bit_depth_luma } else { sps.bit_depth_chroma };
    let n = 1usize << log2_size;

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
    let last_group = num_coeff >> 4;

    let dequant = Dequant::new(qp, bit_depth, log2_size, transquant_bypass, scaling);
    let hide_signs = pps.sign_data_hiding && !transquant_bypass && rdpcm.is_none();
    let chroma = cidx != 0;

    // One bit per coefficient group: coded_sub_block_flag, with a column and a
    // row of zeros at the right and at the bottom.
    let mut coded_groups = [0u16; 9];
    let mut previous_greater1 = false;
    // The last column and row of groups with a coefficient, counted from one.
    let mut extent = (0, 0);
    // The engine and what it reads stay in registers for the whole block.
    let mut engine = *cabac;

    for group in (0..=last_group).rev() {
        let positions: &[(u8, u8); 16] =
            order[group * 16..group * 16 + 16].try_into().expect("a group has 16 positions");
        let (gx, gy) = (positions[0].0 as usize / 4, positions[0].1 as usize / 4);
        let right = coded_groups[gy] >> (gx + 1) & 1;
        let below = coded_groups[gy + 1] >> gx & 1;
        let is_last = group == last_group;
        // Inferred for the group of the last coefficient and for the first.
        let signalled = !is_last && group > 0;
        if signalled {
            let ctx = CODED_SUB_BLOCK + (right | below) as usize + if chroma { 2 } else { 0 };
            if engine.decode_bin(&mut models[ctx]) == 0 {
                continue;
            }
        }
        coded_groups[gy] |= 1 << gx;

        // Scan positions of the significant coefficients, highest first.
        let mut found = [0u8; 16];
        let mut count = 0usize;
        let first_unknown = if is_last {
            found[0] = (num_coeff & 15) as u8;
            count = 1;
            num_coeff & 15
        } else {
            16
        };
        // Contexts of sig_coeff_flag by scan position (9.3.4.2.5). The DC of
        // the block has one of its own.
        let row = if log2_size == 2 { 0 } else { 1 + right as usize + 2 * below as usize };
        let offsets: &[u8; 16] =
            CTX_IDX_MAP[scan as usize][row * 16..][..16].try_into().expect("a row has 16 entries");
        let not_first = if group > 0 { 3 } else { 0 };
        let base = SIG_COEFF
            + match (chroma, log2_size) {
                (false, 2) => 0,
                (false, 3) if scan == SCAN_DIAG => 9 + not_first,
                (false, 3) => 15 + not_first,
                (false, _) => 21 + not_first,
                (true, 2) => 27,
                (true, 3) => 27 + 9,
                (true, _) => 27 + 12,
            };
        let (base, offsets) = match single_sig_ctx {
            Some(ctx) => (ctx, &[0; 16]),
            None => (base, offsets),
        };
        // Neighbouring positions often share a context, and then its state is
        // here sooner than from where it was just stored.
        let mut at = base & 255;
        let mut model = models[at];
        for position in (1..first_unknown).rev() {
            let ctx = (base + offsets[position & 15] as usize) & 255;
            if ctx != at {
                models[at] = model;
                (at, model) = (ctx, models[ctx]);
            }
            // Written always and counted only when significant, since whether
            // it is cannot be predicted.
            found[count & 15] = position as u8;
            count += engine.decode_bin(&mut model) as usize;
        }
        models[at] = model;
        if first_unknown > 0 {
            // A coded group without any other coefficient has this one.
            let inferred = signalled && count == 0;
            let dc = SIG_COEFF + if chroma { 27 } else { 0 };
            // sigCtx is 2 for the first position of any other group.
            let ctx = if group == 0 { dc } else { base + 2 };
            if inferred || engine.decode_bin(&mut models[single_sig_ctx.unwrap_or(ctx)]) != 0 {
                found[count & 15] = 0;
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        extent = (extent.0.max(gx + 1), extent.1.max(gy + 1));
        let found = &found[..count];

        // coeff_abs_level_greater1_flag for up to eight coefficients, and
        // greater2 for the first that is (9.3.4.2.6, 9.3.4.2.7).
        let mut ctx_set = if group > 0 && !chroma { 2 } else { 0 };
        if !is_last && previous_greater1 {
            ctx_set += 1;
        }
        let greater1 = GT1 + if chroma { 16 } else { 0 } + ctx_set * 4;
        let mut levels = [1i32; 16];
        let mut first_greater1 = 16;
        let mut ctx = 1;
        let flags = count.min(8);
        let mut held = 1;
        let mut model = models[(greater1 + 1) & 255];
        for (i, level) in levels[..flags].iter_mut().enumerate() {
            // As above.
            if ctx != held {
                models[(greater1 + held) & 255] = model;
                (held, model) = (ctx, models[(greater1 + ctx) & 255]);
            }
            if engine.decode_bin(&mut model) != 0 {
                *level = 2;
                first_greater1 = first_greater1.min(i);
                ctx = 0;
            } else if ctx > 0 && ctx < 3 {
                ctx += 1;
            }
        }
        models[(greater1 + held) & 255] = model;
        previous_greater1 = ctx == 0;
        if first_greater1 < 16 {
            let ctx = GT2 + if chroma { 4 } else { 0 } + ctx_set;
            levels[first_greater1] += engine.decode_bin(&mut models[ctx]) as i32;
        }
        // A level goes on in coeff_abs_level_remaining when its flags say all
        // that they can: 3, 2 or 1, for the first one greater than 1, the
        // others with a flag, and those without.
        let open = |i: usize, level: i32| match i {
            _ if i == first_greater1 => level == 3,
            0..=7 => level == 2,
            _ => true,
        };

        let hidden = hide_signs && found[0] as i32 - found[count - 1] as i32 > 3;
        if sps.cabac_bypass_alignment && (0..count).any(|i| open(i, levels[i])) {
            engine.align_bypass();
        }
        let sign_count = count - hidden as usize;
        // The sign of the first coefficient goes to the top bit.
        let mut bins = BypassBins::begin(&engine);
        let mut signs = (bins.read(&mut engine, sign_count as u32) as u64) << (64 - sign_count);

        // The rice parameter starts from zero and stays below five, or starts
        // from statistics of earlier blocks and is not limited (9.3.3.11).
        let (mut rice, rice_max) = if sps.persistent_rice {
            (*models[rice_stat].raw() as u32 / 4, u32::MAX)
        } else {
            (0, 4)
        };
        let mut update_stat = sps.persistent_rice;
        let mut sum = 0;
        for i in 0..count {
            let mut level = levels[i];
            if open(i, level) {
                let remaining = abs_level_remaining(&mut engine, &mut bins, rice)?;
                level += remaining;
                if level > 3 << rice {
                    rice = (rice + 1).min(rice_max);
                }
                if update_stat {
                    // The first one of each group adapts the statistics.
                    update_stat = false;
                    let stat = models[rice_stat].raw();
                    if remaining >= 3 << (*stat / 4) {
                        *stat += 1;
                    } else if 2 * remaining < 1 << (*stat / 4) && *stat > 0 {
                        *stat -= 1;
                    }
                }
            }
            sum += level;
            // The hidden sign, of the last coefficient, is the parity.
            let negative = if hidden && i == count - 1 { sum & 1 != 0 } else { signs >> 63 != 0 };
            signs <<= 1;
            let (x, y) = positions[found[i] as usize & 15];
            let at = (y as usize & (n - 1)) * n + (x as usize & (n - 1));
            coeffs[at & 1023] = dequant.apply(if negative { -level } else { level }, at);
        }
        bins.end(&mut engine);
    }
    *cabac = engine;

    Ok(Residual {
        transform_skip,
        // Often there is only the DC coefficient.
        columns: if num_coeff == 0 { extent.0.min(1) } else { 4 * extent.0 },
        rows: if num_coeff == 0 { extent.1.min(1) } else { 4 * extent.1 },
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
