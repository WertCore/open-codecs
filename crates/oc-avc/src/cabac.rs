//! CABAC arithmetic decoding engine (H.264 9.3.1.2, 9.3.3.2) and
//! context variable initialisation (9.3.1.1).
//!
//! The engine follows the normative 9-bit register model bit for bit,
//! so the bitstream position after a terminating bin is exact (I_PCM
//! samples start right after it).

use crate::error::{Error, Result};
use crate::spec_tables::{CABAC_INIT, RANGE_TAB_LPS, TRANS_IDX_LPS, TRANS_IDX_MPS};

pub const NUM_CTX: usize = 460;

pub struct Cabac<'a> {
    data: &'a [u8],
    /// Next bit to read.
    pos: usize,
    range: u32,
    offset: u32,
    /// (pStateIdx << 1) | valMPS per context.
    ctx: [u8; NUM_CTX],
}

impl<'a> Cabac<'a> {
    /// Initialise contexts for `slice_qp` and the given init column
    /// (0 = I slices, 1..=3 = cabac_init_idc + 1) and start the engine
    /// at bit `pos` (already byte aligned).
    pub fn new(data: &'a [u8], pos: usize, slice_qp: i32, init_col: usize) -> Result<Cabac<'a>> {
        let mut c = Cabac {
            data,
            pos,
            range: 510,
            offset: 0,
            ctx: [0; NUM_CTX],
        };
        let qp = slice_qp.clamp(0, 51);
        for (i, row) in CABAC_INIT.iter().enumerate() {
            let (m, n) = row[init_col];
            let pre = (((m as i32 * qp) >> 4) + n as i32).clamp(1, 126);
            c.ctx[i] = if pre <= 63 {
                ((63 - pre) << 1) as u8
            } else {
                (((pre - 64) << 1) | 1) as u8
            };
        }
        c.start()?;
        Ok(c)
    }

    /// (Re)initialise the arithmetic decoding engine at the current position.
    pub fn start(&mut self) -> Result<()> {
        self.range = 510;
        self.offset = self.bits(9)?;
        if self.offset >= 510 {
            return Err(Error::Invalid("CABAC codIOffset out of range"));
        }
        Ok(())
    }

    #[inline]
    fn bit(&mut self) -> u32 {
        // Reading past the end yields zeros; a conforming stream never
        // needs them, and damaged streams then fail on syntax checks.
        let p = self.pos;
        self.pos += 1;
        match self.data.get(p >> 3) {
            Some(&b) => ((b >> (7 - (p & 7))) & 1) as u32,
            None => 0,
        }
    }

    fn bits(&mut self, n: u32) -> Result<u32> {
        if self.pos + n as usize > self.data.len() * 8 {
            return Err(Error::UnexpectedEof);
        }
        let mut v = 0;
        for _ in 0..n {
            v = (v << 1) | self.bit();
        }
        Ok(v)
    }

    pub fn exhausted(&self) -> bool {
        self.pos > self.data.len() * 8 + 64
    }

    /// DecodeDecision (9.3.3.2.1).
    #[inline]
    pub fn decision(&mut self, ctx_idx: usize) -> u32 {
        let s = self.ctx[ctx_idx];
        let state = (s >> 1) as usize;
        let mps = (s & 1) as u32;
        let q = ((self.range >> 6) & 3) as usize;
        let lps = RANGE_TAB_LPS[state][q] as u32;
        self.range -= lps;
        let bin;
        if self.offset >= self.range {
            bin = 1 - mps;
            self.offset -= self.range;
            self.range = lps;
            let mut new_mps = mps;
            if state == 0 {
                new_mps = 1 - mps;
            }
            self.ctx[ctx_idx] = (TRANS_IDX_LPS[state] << 1) | new_mps as u8;
        } else {
            bin = mps;
            self.ctx[ctx_idx] = (TRANS_IDX_MPS[state] << 1) | mps as u8;
        }
        while self.range < 256 {
            self.range <<= 1;
            self.offset = (self.offset << 1) | self.bit();
        }
        bin
    }

    /// DecodeBypass (9.3.3.2.3).
    #[inline]
    pub fn bypass(&mut self) -> u32 {
        self.offset = (self.offset << 1) | self.bit();
        if self.offset >= self.range {
            self.offset -= self.range;
            1
        } else {
            0
        }
    }

    /// DecodeTerminate (9.3.3.2.4).
    pub fn terminate(&mut self) -> u32 {
        self.range -= 2;
        if self.offset >= self.range {
            1
        } else {
            while self.range < 256 {
                self.range <<= 1;
                self.offset = (self.offset << 1) | self.bit();
            }
            0
        }
    }

    /// Bit position right after the last bit consumed by the engine.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Reposition the reader (used after I_PCM samples).
    pub fn set_position(&mut self, pos: usize) {
        self.pos = pos;
    }

    pub fn data(&self) -> &'a [u8] {
        self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_init_follows_9_3_1_1() {
        // ctxIdx 0 (mb_type SI prefix) m=20, n=-15 at QP 26:
        // pre = ((20*26)>>4) - 15 = 17 -> pStateIdx 46, valMPS 0.
        let data = [0u8; 8];
        let c = Cabac::new(&data, 0, 26, 0).unwrap();
        assert_eq!(c.ctx[0], 46 << 1);
        // ctxIdx 6: m=-28, n=127: pre = ((-28*26)>>4)+127 = -46+127 = 81
        // -> pStateIdx 17, valMPS 1.
        assert_eq!(c.ctx[6], (17 << 1) | 1);
    }

    #[test]
    fn terminate_on_final_bits() {
        // offset = 0b111111110 (510 would be invalid); 0xFF 0x00: first 9
        // bits are 1111 1111 0 = 510 -> rejected as out of range.
        let data = [0xffu8, 0x00, 0, 0];
        assert!(Cabac::new(&data, 0, 26, 0).is_err());
        let data = [0xffu8, 0x7f, 0, 0];
        // offset = 1111 1111 0 = 510? no: bits 0xff then 0 -> still 510.
        assert!(Cabac::new(&data, 0, 26, 0).is_err());
        let data = [0x7fu8, 0x80, 0, 0];
        // offset = 0111 1111 1 = 255: terminate: range 508, 255 < 508 -> 0.
        let mut c = Cabac::new(&data, 0, 26, 0).unwrap();
        assert_eq!(c.terminate(), 0);
    }
}
