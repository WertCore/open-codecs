//! CABAC entropy decoding engine (H.264 9.3): arithmetic decoder,
//! context initialization, binarization decoders and the residual block
//! parser. Macroblock-level syntax decoding (which needs neighbour
//! context derivation) lives in `mb_cabac.rs`.

use crate::cabac_tables::{INIT_MN, RANGE_TAB_LPS, TRANS_IDX_LPS, TRANS_IDX_MPS};
use crate::error::{Error, Result};

/// Arithmetic decoding engine state (9.3.3.2).
pub struct CabacDecoder<'a> {
    data: &'a [u8],
    /// Absolute bit position of the next bit to read from `data`.
    bit_pos: usize,
    range: u32,
    offset: u32,
    /// Context variables: (pStateIdx, valMPS) per ctxIdx 0..1023.
    ctx: [(u8, u8); 1024],
}

const CTX_TERMINATE: u16 = 276;

#[inline]
fn clip3(lo: i32, hi: i32, v: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

impl<'a> CabacDecoder<'a> {
    /// Initialize the engine and the context variables for a slice
    /// (9.3.1.1, 9.3.1.2). `first_byte` is the byte index in `data` where
    /// slice data starts (the first byte after the alignment bits).
    pub fn new(
        data: &'a [u8],
        first_byte: usize,
        slice_qp_y: i32,
        slice_type: u32,
        cabac_init_idc: u32,
    ) -> Result<CabacDecoder<'a>> {
        if first_byte > data.len() {
            return Err(Error::Invalid("CABAC start past end of RBSP"));
        }
        let mut dec = CabacDecoder {
            data,
            bit_pos: first_byte * 8,
            range: 510,
            offset: 0,
            ctx: [(0, 0); 1024],
        };
        // 9.3.1.2: codIOffset = read_bits(9), MSB first.
        let mut off = 0u32;
        for _ in 0..9 {
            off = (off << 1) | dec.read_bit() as u32;
        }
        dec.offset = off;
        // 9.3.1.1: context initialization. Column 0 = I/SI; columns
        // 1..3 = cabac_init_idc 0..2 for P/B.
        let col = if slice_type == 2 || slice_type == 4 {
            0usize
        } else {
            1 + (cabac_init_idc.min(2) as usize)
        };
        let qp = clip3(0, 51, slice_qp_y);
        for c in 0..1024usize {
            let base = c * 8 + col * 2;
            let m = INIT_MN[base] as i32;
            let n = INIT_MN[base + 1] as i32;
            let pre = clip3(1, 126, ((m * qp) >> 4) + n);
            dec.ctx[c] = if pre <= 63 {
                ((63 - pre) as u8, 0u8)
            } else {
                ((pre - 64) as u8, 1u8)
            };
        }
        Ok(dec)
    }

    #[inline]
    fn read_bit(&mut self) -> u8 {
        let byte = self.bit_pos >> 3;
        let bit = if byte < self.data.len() {
            (self.data[byte] >> (7 - (self.bit_pos & 7))) & 1
        } else {
            0
        };
        self.bit_pos += 1;
        bit
    }

    /// Renormalization (9.3.3.2.2).
    #[inline]
    pub fn renorm(&mut self) {
        while self.range < 256 {
            self.range <<= 1;
            self.offset = (self.offset << 1) | self.read_bit() as u32;
        }
    }

    /// DecodeDecision (9.3.3.2.1). ctxIdx 276 invokes DecodeTerminate
    /// (9.3.3.2.4), which is how the I_PCM bin of mb_type is coded.
    #[inline]
    pub fn decode_decision(&mut self, ctx_idx: u16) -> u8 {
        if ctx_idx == CTX_TERMINATE {
            return self.decode_terminate();
        }
        let c = &mut self.ctx[ctx_idx as usize];
        let p_state = c.0;
        let val_mps = c.1;
        let q = ((self.range >> 6) & 3) as usize;
        let lps = RANGE_TAB_LPS[p_state as usize][q] as u32;
        self.range -= lps;
        let bin;
        if self.offset >= self.range {
            bin = 1 - val_mps;
            self.offset -= self.range;
            self.range = lps;
            if p_state == 0 {
                c.1 = 1 - val_mps;
            }
            c.0 = TRANS_IDX_LPS[p_state as usize];
        } else {
            bin = val_mps;
            c.0 = TRANS_IDX_MPS[p_state as usize];
        }
        if self.range < 256 {
            self.renorm();
        }
        bin
    }

    /// DecodeBypass (9.3.3.2.3).
    #[inline]
    pub fn decode_bypass(&mut self) -> u8 {
        self.offset = (self.offset << 1) | self.read_bit() as u32;
        if self.offset >= self.range {
            self.offset -= self.range;
            1
        } else {
            0
        }
    }

    /// DecodeTerminate (9.3.3.2.4).
    #[inline]
    pub fn decode_terminate(&mut self) -> u8 {
        self.range -= 2;
        if self.offset >= self.range {
            1
        } else {
            self.renorm();
            0
        }
    }

    // ---------- binarization decoders (9.3.2 / 9.3.3) ----------

    /// Fixed-length, cMax bins, binIdx 0 = LSB (9.3.2.4).
    /// `ctx_of_bin(bin_idx)` returns the ctxIdx for that bin.
    pub fn decode_fl(&mut self, c_max: u32, mut ctx_of_bin: impl FnMut(usize) -> u16) -> u32 {
        let mut bits = 0u32;
        let mut v = c_max;
        while v > 0 {
            bits += 1;
            v >>= 1;
        }
        let mut value = 0u32;
        for bin_idx in 0..bits as usize {
            let ctx = ctx_of_bin(bin_idx);
            let b = self.decode_decision(ctx) as u32;
            value |= b << bin_idx;
        }
        value
    }

    /// Unary (9.3.2.1): n ones then a zero (value = n).
    pub fn decode_u(&mut self, mut ctx_of_bin: impl FnMut(usize) -> u16) -> u32 {
        let mut n = 0u32;
        loop {
            if self.decode_decision(ctx_of_bin(n as usize)) == 0 {
                return n;
            }
            n += 1;
            if n > 128 {
                return n;
            }
        }
    }

    /// Truncated unary with cMax (9.3.2.2).
    pub fn decode_tu(&mut self, c_max: u32, mut ctx_of_bin: impl FnMut(usize) -> u16) -> u32 {
        for bin_idx in 0..c_max {
            if self.decode_decision(ctx_of_bin(bin_idx as usize)) == 0 {
                return bin_idx;
            }
        }
        c_max
    }

    /// Magnitude part of a UEGk bin string (9.3.2.3): context prefix of
    /// TU cMax=uCoff followed (when the prefix is all ones) by a bypass
    /// suffix EGk. Returns the unsigned magnitude.
    fn decode_uegk_mag(&mut self, u_coff: u32, k: u32, mut prefix_ctx: impl FnMut(usize) -> u16) -> u32 {
        let mut prefix = 0u32;
        while prefix < u_coff {
            if self.decode_decision(prefix_ctx(prefix as usize)) == 0 {
                return prefix;
            }
            prefix += 1;
        }
        let mut suf_s = 0u32;
        let mut kk = k;
        loop {
            if self.decode_bypass() == 1 {
                suf_s = suf_s.saturating_add(1 << kk);
                kk += 1;
                if kk > 28 {
                    break;
                }
            } else {
                let mut bits = 0u32;
                for _ in 0..kk {
                    bits = (bits << 1) | self.decode_bypass() as u32;
                }
                suf_s = suf_s.saturating_add(bits);
                break;
            }
        }
        u_coff.saturating_add(suf_s)
    }

    /// UEGk, signedValFlag=1 (mvd_l0/mvd_l1: uCoff=9, k=3).
    pub fn decode_ueg_signed(
        &mut self,
        u_coff: u32,
        k: u32,
        mut prefix_ctx: impl FnMut(usize) -> u16,
    ) -> i32 {
        let mag = self.decode_uegk_mag(u_coff, k, &mut prefix_ctx);
        if mag == 0 {
            return 0;
        }
        if self.decode_bypass() == 0 {
            mag as i32
        } else {
            -(mag as i32)
        }
    }

    /// coeff_abs_level_minus1 (UEG0, signedValFlag=0, uCoff=14).
    /// `abs_ctx_base` is the ctxIdxOffset plus ctxIdxBlockCatOffset.
    /// Bin 0 uses ctxIdxInc 0..4 from the accumulator; bins 1..4 use
    /// 5 + min(4, numGt1); bins >= 5 reuse bin 4's context.
    /// `cat` for CAT_CHROMA_DC (3): cap = 3; all others: cap = 4.
    pub fn decode_coeff_abs_minus1(
        &mut self,
        abs_ctx_base: u16,
        num_eq1: u32,
        num_gt1: u32,
        cat: usize,
    ) -> u32 {
        let inc0 = if num_gt1 != 0 {
            0
        } else {
            (1 + num_eq1).min(4)
        };
        let ctx0 = abs_ctx_base + inc0 as u16;
        let cap = if cat == CAT_CHROMA_DC { 3 } else { 4 };
        let ctx_rest = abs_ctx_base + 5 + num_gt1.min(cap as u32) as u16;
        // Prefix: TU cMax = 14, bins 0..13.
        let mut prefix = 0u32;
        while prefix < 14 {
            let ctx = if prefix == 0 { ctx0 } else { ctx_rest };
            if self.decode_decision(ctx) == 0 {
                return prefix;
            }
            prefix += 1;
        }
        // Bypass suffix EG0 (k = 0).
        let mut suf_s = 0u32;
        let mut kk = 0u32;
        loop {
            if self.decode_bypass() == 1 {
                if kk >= 28 {
                    break;
                }
                suf_s = suf_s.saturating_add(1 << kk);
                kk += 1;
            } else {
                let mut bits = 0u32;
                for _ in 0..kk {
                    bits = (bits << 1) | self.decode_bypass() as u32;
                }
                suf_s = suf_s.saturating_add(bits);
                break;
            }
        }
        14u32.saturating_add(suf_s)
    }
}

// ---------- context-block tables (Tables 9-40, 9-42, 9-43) ----------

pub const CAT_DC_LUMA: usize = 0;
pub const CAT_AC_LUMA16: usize = 1;
pub const CAT_LUMA4X4: usize = 2;
pub const CAT_CHROMA_DC: usize = 3;
pub const CAT_CHROMA_AC: usize = 4;
pub const CAT_LUMA8X8: usize = 5;

/// Table 9-40: ctxIdxBlockCatOffset for ctxBlockCat 0..5.
pub const CBF_CAT_OFFSET: [u16; 6] = [0, 4, 8, 12, 16, 0];
pub const SIG_CAT_OFFSET: [u16; 6] = [0, 15, 29, 44, 47, 0];
pub const ABS_CAT_OFFSET: [u16; 6] = [0, 10, 20, 30, 39, 0];

/// Table 9-43: ctxIdxInc for 8x8 blocks (cat 5), frame coded.
pub const SIG_8X8_FRAME: [u8; 63] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, 4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9,
    8, 7, 7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, 12, 13, 11, 6, 9, 14, 10, 9, 11,
    12, 13, 11, 14, 10, 12,
];
pub const LAST_8X8_FRAME: [u8; 63] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8,
    8, 8,
];

/// Full ctxIdx for coded_block_flag (cat 0..5, ChromaArrayType 1).
pub fn cbf_ctx(cat: usize, ctx_idx_inc: u16) -> u16 {
    if cat == CAT_LUMA8X8 {
        1012 + ctx_idx_inc
    } else {
        85 + CBF_CAT_OFFSET[cat] + ctx_idx_inc
    }
}

/// Full ctxIdx for significant_coeff_flag at levelListIdx `i` (frame,
/// ChromaArrayType 1, NumC8x8 = 1).
pub fn sig_ctx(cat: usize, i: usize) -> u16 {
    match cat {
        CAT_CHROMA_DC => 105 + SIG_CAT_OFFSET[3] + (i.min(2) as u16),
        CAT_LUMA8X8 => 402 + SIG_8X8_FRAME[i.min(62)] as u16,
        _ => 105 + SIG_CAT_OFFSET[cat] + i as u16,
    }
}

/// Full ctxIdx for last_significant_coeff_flag at levelListIdx `i`.
pub fn last_ctx(cat: usize, i: usize) -> u16 {
    match cat {
        CAT_CHROMA_DC => 166 + SIG_CAT_OFFSET[3] + (i.min(2) as u16),
        CAT_LUMA8X8 => 417 + LAST_8X8_FRAME[i.min(62)] as u16,
        _ => 166 + SIG_CAT_OFFSET[cat] + i as u16,
    }
}

/// ctxIdxOffset + ctxIdxBlockCatOffset for coeff_abs_level_minus1.
pub fn abs_ctx_base(cat: usize) -> u16 {
    match cat {
        CAT_LUMA8X8 => 426,
        _ => 227 + ABS_CAT_OFFSET[cat],
    }
}

/// Decode one CABAC residual block (7.3.5.3.3, 9.3.3.1.3).
///
/// `raster[list_idx]` maps a level-list (scanning) position to the
/// output raster index. Writes coefficients into `out` at those raster
/// indices. `cbf_inc` is ctxIdxInc for coded_block_flag (used for
/// ctxBlockCat < 5).
///
/// Returns the number of non-zero coefficients in the block.
pub fn residual_block_cabac(
    dec: &mut CabacDecoder,
    cat: usize,
    start_idx: usize,
    end_idx: usize,
    raster: &[usize],
    out: &mut [i32],
    cbf_inc: u16,
) -> u8 {
    // Clause 7.3.5.3.3 only codes coded_block_flag for ctxBlockCat < 5.
    // For ctxBlockCat == 5 (luma 8x8) the block is already known to be
    // coded from its CodedBlockPatternLuma bit, and coded_block_flag is
    // inferred to be 1, so no bin is present in the bitstream.
    let coded = if cat == CAT_LUMA8X8 {
        true
    } else {
        dec.decode_decision(cbf_ctx(cat, cbf_inc)) != 0
    };
    if !coded {
        return 0;
    }
    let mut num_coeff = end_idx + 1;
    let mut sig = [false; 64];
    // Positions from start_idx to end_idx-1 carry significant/last
    // flags; the final position end_idx is implicitly significant when
    // no earlier `last` flag was decoded.
    let mut i = start_idx;
    while i + 1 < num_coeff {
        let sc = sig_ctx(cat, i);
        let lc = last_ctx(cat, i);
        let s = dec.decode_decision(sc) != 0;
        sig[i] = s;
        if s {
            let l = dec.decode_decision(lc) != 0;
            if l {
                num_coeff = i + 1;
            }
        }
        i += 1;
    }
    let mut levels = [0i32; 64];
    let abs_base = abs_ctx_base(cat);
    let mut num_eq1 = 0u32;
    let mut num_gt1 = 0u32;
    let mut j = num_coeff - 1;
    let mut first = true;
    loop {
        if first || sig[j] {
            let abs_minus1 = dec.decode_coeff_abs_minus1(abs_base, num_eq1, num_gt1, cat);
            let sign = dec.decode_bypass();
            let mag = (abs_minus1 as i64 + 1).min(i32::MAX as i64) as i32;
            levels[j] = if sign == 0 { mag } else { -mag };
            if abs_minus1 == 0 {
                num_eq1 += 1;
            } else {
                num_gt1 += 1;
            }
            first = false;
        }
        if j == start_idx {
            break;
        }
        j -= 1;
    }
    let mut total = 0u8;
    for k in start_idx..num_coeff {
        if levels[k] != 0 {
            total = total.saturating_add(1);
        }
        let r = raster[k];
        if r < out.len() {
            out[r] = levels[k];
        }
    }
    total
}
