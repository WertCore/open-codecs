//! CABAC arithmetic decoding engine (H.264 9.3.1.2, 9.3.3.2) and
//! context variable initialisation (9.3.1.1).
//!
//! The engine follows the normative 9-bit register model bit for bit,
//! so the bitstream position after a terminating bin is exact (I_PCM
//! samples start right after it).

use crate::error::{Error, Result};
use crate::spec_tables::{CABAC_INIT, RANGE_TAB_LPS, TRANS_IDX_LPS, TRANS_IDX_MPS};

pub const NUM_CTX: usize = 460;

/// Context state after an MPS / LPS bin, indexed by (pStateIdx << 1) |
/// valMPS (Table 9-45, with valMPS flipping on an LPS at pStateIdx 0).
const fn transitions() -> ([u8; 128], [u8; 128]) {
    let mut mps = [0u8; 128];
    let mut lps = [0u8; 128];
    let mut s = 0;
    while s < 128 {
        let state = s >> 1;
        let val = (s & 1) as u8;
        mps[s] = (TRANS_IDX_MPS[state] << 1) | val;
        let flip = if state == 0 { 1 - val } else { val };
        lps[s] = (TRANS_IDX_LPS[state] << 1) | flip;
        s += 1;
    }
    (mps, lps)
}
const NEXT: ([u8; 128], [u8; 128]) = transitions();

/// Bits below the binary point kept ready before every operation; one
/// decision or terminate renormalises by at most 7, a bypass by 1.
const MIN_BITS: u32 = 8;

pub struct Cabac<'a> {
    data: &'a [u8],
    /// Next byte to load into `value`.
    byte: usize,
    /// codIRange, exactly as in the 9-bit model.
    range: u32,
    /// codIOffset * 2^bits plus the next `bits` bits of the stream, so
    /// that `codIOffset >= x` exactly when `value >= x << bits`, and
    /// renormalising by n bits is `bits -= n`.
    value: u64,
    bits: u32,
    /// Bit position for the next `start`.
    restart: usize,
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
            byte: 0,
            range: 510,
            value: 0,
            bits: 0,
            restart: pos,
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

    /// Load whole bytes until more than 47 bits sit below the binary
    /// point. Past the end of the data zeros are read; a conforming stream
    /// never needs them and damaged streams fail on syntax checks.
    #[inline]
    fn refill(&mut self) {
        while self.bits <= 47 {
            let b = self.data.get(self.byte).copied().unwrap_or(0);
            self.byte += 1;
            self.value = (self.value << 8) | b as u64;
            self.bits += 8;
        }
    }

    /// (Re)initialise the arithmetic decoding engine (9.3.1.2): codIRange
    /// = 510 and codIOffset = the next 9 bits.
    pub fn start(&mut self) -> Result<()> {
        let pos = self.restart;
        if pos + 9 > self.data.len() * 8 {
            return Err(Error::UnexpectedEof);
        }
        self.byte = pos / 8;
        self.value = 0;
        self.bits = 0;
        self.refill();
        // Drop the bits before `pos` in its first byte.
        let skip = (pos % 8) as u32;
        self.bits -= skip;
        self.value &= (1u64 << self.bits) - 1;
        // The top 9 of the remaining bits are codIOffset.
        self.bits -= 9;
        self.range = 510;
        if self.value >> self.bits >= 510 {
            return Err(Error::Invalid("CABAC codIOffset out of range"));
        }
        Ok(())
    }

    pub fn exhausted(&self) -> bool {
        self.position() > self.data.len() * 8 + 64
    }

    #[inline]
    fn renorm(&mut self) {
        // Shift codIRange back into 256..=510 (RenormD, 9.3.3.2.2).
        let n = self.range.leading_zeros() - 23;
        self.range <<= n;
        self.bits -= n;
        if self.bits < MIN_BITS {
            self.refill();
        }
    }

    /// DecodeDecision (9.3.3.2.1).
    #[inline]
    pub fn decision(&mut self, ctx_idx: usize) -> u32 {
        let s = self.ctx[ctx_idx] as usize;
        let lps = RANGE_TAB_LPS[s >> 1][((self.range >> 6) & 3) as usize] as u32;
        let mps_range = self.range - lps;
        let scaled = (mps_range as u64) << self.bits;
        let bin;
        if self.value >= scaled {
            self.value -= scaled;
            self.range = lps;
            bin = (s as u32 & 1) ^ 1;
            self.ctx[ctx_idx] = NEXT.1[s];
        } else {
            self.range = mps_range;
            bin = s as u32 & 1;
            self.ctx[ctx_idx] = NEXT.0[s];
        }
        self.renorm();
        bin
    }

    /// DecodeBypass (9.3.3.2.3).
    #[inline]
    pub fn bypass(&mut self) -> u32 {
        self.bits -= 1;
        let scaled = (self.range as u64) << self.bits;
        let bin = if self.value >= scaled {
            self.value -= scaled;
            1
        } else {
            0
        };
        if self.bits < MIN_BITS {
            self.refill();
        }
        bin
    }

    /// DecodeTerminate (9.3.3.2.4).
    pub fn terminate(&mut self) -> u32 {
        self.range -= 2;
        if self.value >= (self.range as u64) << self.bits {
            1
        } else {
            self.renorm();
            0
        }
    }

    /// Bit position of the 9-bit model: right after the last bit it has
    /// consumed.
    pub fn position(&self) -> usize {
        self.byte * 8 - self.bits as usize
    }

    /// Restart position for the next [`Cabac::start`] (after I_PCM).
    pub fn set_position(&mut self, pos: usize) {
        self.restart = pos;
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

    /// The normative 9-bit register model, one bit per renormalisation.
    struct Model<'a> {
        data: &'a [u8],
        pos: usize,
        range: u32,
        offset: u32,
        ctx: [u8; NUM_CTX],
    }

    impl Model<'_> {
        fn bit(&mut self) -> u32 {
            let p = self.pos;
            self.pos += 1;
            self.data
                .get(p >> 3)
                .map_or(0, |&b| ((b >> (7 - (p & 7))) & 1) as u32)
        }
        fn decision(&mut self, i: usize) -> u32 {
            let state = (self.ctx[i] >> 1) as usize;
            let mps = (self.ctx[i] & 1) as u32;
            let lps = RANGE_TAB_LPS[state][((self.range >> 6) & 3) as usize] as u32;
            self.range -= lps;
            let bin = if self.offset >= self.range {
                self.offset -= self.range;
                self.range = lps;
                let m = if state == 0 { 1 - mps } else { mps };
                self.ctx[i] = (TRANS_IDX_LPS[state] << 1) | m as u8;
                1 - mps
            } else {
                self.ctx[i] = (TRANS_IDX_MPS[state] << 1) | mps as u8;
                mps
            };
            while self.range < 256 {
                self.range <<= 1;
                self.offset = (self.offset << 1) | self.bit();
            }
            bin
        }
        fn bypass(&mut self) -> u32 {
            self.offset = (self.offset << 1) | self.bit();
            if self.offset >= self.range {
                self.offset -= self.range;
                1
            } else {
                0
            }
        }
        fn terminate(&mut self) -> u32 {
            self.range -= 2;
            if self.offset >= self.range {
                return 1;
            }
            while self.range < 256 {
                self.range <<= 1;
                self.offset = (self.offset << 1) | self.bit();
            }
            0
        }
    }

    #[test]
    fn scaled_engine_matches_nine_bit_model() {
        let mut seed = 0x1234_5678u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            seed >> 8
        };
        for round in 0..300 {
            let data: Vec<u8> = (0..400).map(|_| rnd() as u8).collect();
            let start = (rnd() % 16) as usize * 8 + if round % 3 == 0 { 3 } else { 0 };
            let Ok(mut fast) = Cabac::new(&data, start, (rnd() % 52) as i32, (rnd() % 4) as usize)
            else {
                continue;
            };
            let mut slow = Model {
                data: &data,
                pos: start + 9,
                range: 510,
                offset: 0,
                ctx: fast.ctx,
            };
            for k in 0..9 {
                let b = (data[(start + k) / 8] >> (7 - (start + k) % 8)) & 1;
                slow.offset = (slow.offset << 1) | b as u32;
            }
            for _ in 0..2000 {
                let op = rnd() % 16;
                let (a, b) = match op {
                    0..=10 => {
                        let i = (rnd() as usize) % NUM_CTX;
                        (fast.decision(i), slow.decision(i))
                    }
                    11..=14 => (fast.bypass(), slow.bypass()),
                    _ => (fast.terminate(), slow.terminate()),
                };
                assert_eq!(a, b);
                if a == 1 && op == 15 {
                    break;
                }
                assert_eq!(fast.position(), slow.pos);
                assert_eq!(fast.range, slow.range);
            }
            assert_eq!(fast.ctx, slow.ctx);
        }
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
