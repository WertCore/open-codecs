//! CABAC arithmetic decoding engine and context initialization
//! (H.266 clause 9.3.2 / 9.3.4.3).
//!
//! The engine is the two-estimator probability model of the spec:
//! each context carries `pStateIdx0` (fast estimator, 10 bit) and
//! `pStateIdx1` (slow estimator, 14 bit). Binarizations used by the
//! slice-data syntax (truncated unary/Rice, truncated binary, fixed
//! length, Exp-Golomb k-th order and limited Exp-Golomb) are provided
//! as helpers taking a context-increment callback.

use crate::error::{Error, Result};
use crate::spec_tables::{CABAC_TABLES, CABAC_TYPE0_COUNTS};

/// Clip helper (spec Clip3).
pub fn clip3(lo: i32, hi: i32, v: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// Initial (pStateIdx0, pStateIdx1) for one context of `table` at
/// `ctx_idx` (index within the table's entry list) for a slice with
/// the given SliceQpY, per clause 9.3.2.2 equations (1515)-(1518).
pub fn initial_state(table: u8, ctx_idx: usize, slice_qp_y: i32) -> [u32; 2] {
    let (init_values, _) = CABAC_TABLES[(table - 52) as usize];
    let init_value = init_values[ctx_idx] as i32;
    let slope_idx = init_value >> 3;
    let offset_idx = init_value & 7;
    let m = slope_idx - 4;
    let n = offset_idx * 18 + 1;
    let qp = clip3(0, 63, slice_qp_y);
    let pre = clip3(1, 127, ((m * (qp - 16)) >> 1) + n);
    [(pre << 3) as u32, (pre << 7) as u32]
}

/// shift0/shift1 for a context (equation 1585).
fn shifts(table: u8, ctx_idx: usize) -> (u32, u32) {
    let (_, shift_values) = CABAC_TABLES[(table - 52) as usize];
    let shift_idx = shift_values[ctx_idx] as u32;
    let shift0 = (shift_idx >> 2) + 2;
    let shift1 = (shift_idx & 3) + 3 + shift0;
    (shift0, shift1)
}

/// Context-increment callback for a binarization: given the bin index
/// within the bin string, returns the context (table, ctxIdx), or
/// `None` for a bypass bin.
pub type CtxFn<'a> = &'a mut dyn FnMut(u32) -> Option<(u8, u16)>;

/// Arithmetic decoding engine over one slice's CABAC byte stream
/// (RBSP bytes after the slice header byte alignment).
pub struct Cabac<'a> {
    data: &'a [u8],
    bit_pos: usize,
    range: u32,
    offset: u32,
    /// Context states indexed by (ctxTable - 52); each entry is a list
    /// of [pStateIdx0, pStateIdx1] per ctxIdx initialized so far.
    contexts: Vec<Vec<[u32; 2]>>,
}

impl<'a> Cabac<'a> {
    /// Clause 9.3.2.5: range = 510, offset = first 9 bits.
    pub fn new(data: &'a [u8]) -> Result<Self> {
        let mut c = Cabac {
            data,
            bit_pos: 0,
            range: 510,
            offset: 0,
            contexts: vec![Vec::new(); 75],
        };
        c.offset = c.read_bits(9)?;
        if c.offset >= 510 {
            return Err(Error::Decode("CABAC ivlOffset >= 510 at init"));
        }
        Ok(c)
    }

    pub fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    pub fn range(&self) -> u32 {
        self.range
    }

    pub fn offset(&self) -> u32 {
        self.offset
    }

    /// Initialize all context tables for initType 0 (I slices) with
    /// the slice QP (clause 9.3.2.2). Inter slices are rejected by
    /// the caller before CABAC initialization, so no other initType
    /// is needed in the supported scope.
    pub fn init_contexts(&mut self, slice_qp_y: i32) {
        for (i, &count) in CABAC_TYPE0_COUNTS.iter().enumerate() {
            let table = (i + 52) as u8;
            self.contexts[i] = (0..count)
                .map(|idx| initial_state(table, idx, slice_qp_y))
                .collect();
        }
    }

    fn read_bit(&mut self) -> Result<u32> {
        if self.bit_pos >= self.data.len() * 8 {
            return Err(Error::UnexpectedEof);
        }
        let byte = self.data[self.bit_pos >> 3];
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(((byte >> shift) & 1) as u32)
    }

    pub fn read_bits(&mut self, n: u32) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }

    fn renormalize(&mut self) -> Result<()> {
        while self.range < 256 {
            self.range <<= 1;
            let bit = self.read_bit()?;
            self.offset = (self.offset << 1) | bit;
        }
        Ok(())
    }

    /// DecodeDecision (9.3.4.3.2) for a context-coded bin.
    pub fn dec_bin(&mut self, table: u8, ctx_idx: u16) -> Result<u32> {
        let slot = &mut self.contexts[(table - 52) as usize];
        let entry = slot
            .get_mut(ctx_idx as usize)
            .ok_or(Error::Decode("CABAC context not initialized"))?;
        let (mut p0, mut p1) = (entry[0], entry[1]);
        let (shift0, shift1) = shifts(table, ctx_idx as usize);
        let q_range_idx = self.range >> 5;
        let p_state = p1 + 16 * p0;
        let val_mps = p_state >> 14;
        let lps_range =
            ((q_range_idx * (((if val_mps != 0 { 32767 - p_state } else { p_state }) >> 9))) >> 1)
                + 4;
        self.range -= lps_range;
        let bin = if self.offset >= self.range {
            let b = 1 - val_mps;
            self.offset -= self.range;
            self.range = lps_range;
            b
        } else {
            val_mps
        };
        p0 = p0 - (p0 >> shift0) + ((1023 * bin) >> shift0);
        p1 = p1 - (p1 >> shift1) + ((16383 * bin) >> shift1);
        let slot = &mut self.contexts[(table - 52) as usize];
        slot[ctx_idx as usize] = [p0, p1];
        self.renormalize()?;
        Ok(bin)
    }

    /// DecodeBypass (9.3.4.3.4).
    pub fn dec_bypass(&mut self) -> Result<u32> {
        let bit = self.read_bit()?;
        self.offset = (self.offset << 1) | bit;
        if self.offset >= self.range {
            self.offset -= self.range;
            Ok(1)
        } else {
            Ok(0)
        }
    }

    /// DecodeTerminate (9.3.4.3.5): end_of_slice/tile/subset bits.
    pub fn dec_terminate(&mut self) -> Result<u32> {
        self.range = self.range.wrapping_sub(2);
        if self.offset >= self.range {
            Ok(1)
        } else {
            self.renormalize()?;
            Ok(0)
        }
    }

    fn bin_with(&mut self, ctx_fn: &mut dyn FnMut(u32) -> Option<(u8, u16)>, bin_idx: u32) -> Result<u32> {
        match ctx_fn(bin_idx) {
            Some((table, idx)) => self.dec_bin(table, idx),
            None => self.dec_bypass(),
        }
    }

    /// Truncated unary (TR with cRiceParam = 0), cMax inclusive.
    pub fn dec_tr(&mut self, cmax: u32, ctx_fn: CtxFn<'_>) -> Result<u32> {
        let mut value = 0u32;
        let mut bin_idx = 0u32;
        loop {
            let b = self.bin_with(ctx_fn, bin_idx)?;
            bin_idx += 1;
            if b == 0 {
                break;
            }
            value += 1;
            if value >= cmax {
                break;
            }
        }
        Ok(value)
    }

    /// Fixed-length binarization with `nbits` bins (FL), MSB first.
    pub fn dec_fl(&mut self, nbits: u32, ctx_fn: CtxFn<'_>) -> Result<u32> {
        let mut v = 0u32;
        for i in 0..nbits {
            v = (v << 1) | self.bin_with(ctx_fn, i)?;
        }
        Ok(v)
    }

    /// Truncated binary binarization (TB, clause 9.3.3.4), all bypass.
    pub fn dec_tb(&mut self, cmax: u32) -> Result<u32> {
        let n = cmax + 1;
        let k = 31 - n.leading_zeros();
        let u = (1u32 << (k + 1)) - n;
        let mut v = 0u32;
        for _ in 0..k {
            v = (v << 1) | self.dec_bypass()?;
        }
        if v < u {
            return Ok(v);
        }
        let b = self.dec_bypass()?;
        Ok(((v << 1) | b) - u)
    }

    /// k-th order Exp-Golomb binarization (EGk, clause 9.3.3.5), bypass.
    pub fn dec_egk(&mut self, k_in: u32) -> Result<u32> {
        let mut value = 0u32;
        let mut k = k_in;
        loop {
            let b = self.dec_bypass()?;
            if b == 1 {
                if k >= 31 {
                    return Err(Error::Decode("EGk order overflow"));
                }
                value += 1 << k;
                k += 1;
                continue;
            }
            let mut suffix = 0u32;
            for _ in 0..k {
                suffix = (suffix << 1) | self.dec_bypass()?;
            }
            return Ok(value + suffix);
        }
    }

    /// Limited k-th order Exp-Golomb (clause 9.3.3.6), bypass bins.
    pub fn dec_limited_egk(&mut self, k: u32, max_pre_len: u32, trunc_len: u32) -> Result<u32> {
        let mut pre = 0u32;
        while pre < max_pre_len {
            let b = self.dec_bypass()?;
            if b == 0 {
                break;
            }
            pre += 1;
        }
        let escape_len = if pre == max_pre_len {
            trunc_len
        } else {
            pre + k
        };
        let mut suffix = 0u32;
        for _ in 0..escape_len {
            suffix = (suffix << 1) | self.dec_bypass()?;
        }
        Ok((((1u32 << pre) - 1) << k) + suffix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_state_matches_hand_computed_values() {
        // Table 59 (split_cu_flag) ctxIdx 0: initValue 19 -> slopeIdx 2,
        // offsetIdx 3, m=-2, n=55. At SliceQpY clipped to 0:
        // pre = ((-2 * -16) >> 1) + 55 = 71 -> [71<<3, 71<<7].
        assert_eq!(initial_state(59, 0, -12), [568, 9088]);
        // Table 118 (transform_skip_flag) ctxIdx 0: initValue 25 ->
        // slopeIdx 3, offsetIdx 1, m=-1, n=19; pre = 8 + 19 = 27.
        assert_eq!(initial_state(118, 0, 0), [216, 3456]);
        // QP slope term: at qp 32, table 59 ctx 0: ((-2*16)>>1)+55 = 39.
        assert_eq!(initial_state(59, 0, 32), [312, 4992]);
    }

    #[test]
    fn first_bins_of_dmvr_idr_slice() {
        // Regression anchor on real bits: the CABAC stream of the
        // DMVR_B_4 IDR slice (after its slice header) starts with
        // bytes 65 54 a0 ...; with SliceQpY = -12 (clipped to 0) the
        // first bins decoded with the contexts used by the syntax
        // are split_cu=1, split_cu=1, split_qt=1, split_cu=0,
        // intra_luma_mpm_flag=1, intra_luma_not_planar_flag=0,
        // tu_y_coded_flag=1, transform_skip_flag=1.
        let data = [0x65u8, 0x54, 0xa0, 0xec, 0x80, 0x00, 0x78, 0xf7];
        let mut cab = Cabac::new(&data).unwrap();
        assert_eq!(cab.range(), 510);
        assert_eq!(cab.offset(), 202);
        cab.init_contexts(-12);
        let bins: Vec<u32> = [
            (59u8, 0u16),
            (59, 6),
            (60, 3),
            (59, 6),
            (75, 0),
            (76, 1),
            (112, 0),
            (118, 0),
        ]
        .iter()
        .map(|&(t, i)| cab.dec_bin(t, i).unwrap())
        .collect();
        assert_eq!(bins, vec![1, 1, 1, 0, 1, 0, 1, 1]);
    }

    #[test]
    fn bypass_and_terminate_behaviour() {
        // offset init from 0xff.. would be 511 (>= 510, rejected).
        assert!(Cabac::new(&[0xff, 0xff]).is_err());
        // All-zero stream: offset 0; bypass bins are all 0 until the
        // offset grows... with zero bits offset stays 0 -> bin 0.
        let mut cab = Cabac::new(&[0x00, 0x40]).unwrap();
        assert_eq!(cab.dec_bypass().unwrap(), 0);
        // Terminate on a stream whose offset is large: init offset
        // from bits 011111111 (=255) with range 510: range-2=508,
        // offset 255 < 508 -> terminate bin 0 (renormalizes).
        let mut cab = Cabac::new(&[0x7f, 0xc0]).unwrap();
        assert_eq!(cab.dec_terminate().unwrap(), 0);
    }
}
