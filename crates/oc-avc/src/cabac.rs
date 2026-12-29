//! CABAC arithmetic decoding engine (H.264 9.3.1.2, 9.3.3.2) and
//! context variable initialisation (9.3.1.1).
//!
//! The engine follows the normative 9-bit register model bit for bit,
//! so the bitstream position after a terminating bin is exact (I_PCM
//! samples start right after it).

use crate::error::{Error, Result};
use crate::spec_tables::{CABAC_INIT, RANGE_TAB_LPS, TRANS_IDX_LPS, TRANS_IDX_MPS};

pub const NUM_CTX: usize = 460;

/// rangeTabLPS (Table 9-44) and the state transitions (Table 9-45), indexed
/// by the context state byte (pStateIdx << 1) | valMPS. valMPS flips on an
/// LPS at pStateIdx 0.
const fn tables() -> ([u8; 512], [u8; 256]) {
    let mut lps = [0u8; 512];
    let mut next = [0u8; 256];
    let mut s = 0;
    while s < 128 {
        let state = s >> 1;
        let val = (s & 1) as u8;
        let mut q = 0;
        while q < 4 {
            lps[s * 4 + q] = RANGE_TAB_LPS[state][q];
            q += 1;
        }
        next[s] = (TRANS_IDX_MPS[state] << 1) | val;
        let flip = if state == 0 { 1 - val } else { val };
        next[128 + s] = (TRANS_IDX_LPS[state] << 1) | flip;
        s += 1;
    }
    (lps, next)
}
static TABLES: ([u8; 512], [u8; 256]) = tables();

/// Position of codIOffset's lowest bit in [`Engine::value`]. The offset has
/// nine bits, ten for a moment while a bypass bin is decoded.
const POINT: u32 = 54;

/// The arithmetic decoding engine (9.3.1.2, 9.3.3.2). A copy is cheap, so
/// loops over many bins keep one in registers.
#[derive(Clone, Copy)]
pub struct Engine<'a> {
    data: &'a [u8],
    /// First byte of `data` that is not counted in `avail`.
    byte: usize,
    /// codIRange, exactly as in the 9-bit model.
    range: u32,
    /// Valid stream bits in `value` below [`POINT`]. Negative for a moment,
    /// while low bits of the offset are missing.
    avail: i32,
    /// codIOffset << POINT, followed by the next bits of the stream. The
    /// comparison with codIRange needs no variable shift this way, and
    /// renormalising is one shift.
    value: u64,
}

impl<'a> Engine<'a> {
    /// Fill `value` below the valid bits. The bits that do not make a whole
    /// byte are not counted; the next refill puts the same ones there.
    #[inline(always)]
    fn refill(&mut self) {
        let word = match self.data.get(self.byte..self.byte + 8) {
            Some(b) => u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            None => self.last_word(),
        };
        let shift = (64 - POINT as i32 + self.avail) as u32;
        self.value |= word >> shift;
        let bytes = (64 - shift) / 8;
        self.byte += bytes as usize;
        self.avail += 8 * bytes as i32;
    }

    /// Past the end of the data zeros are read; a conforming stream never
    /// needs them and damaged streams fail on syntax checks.
    #[cold]
    fn last_word(&self) -> u64 {
        let mut b = [0u8; 8];
        let rest = self.data.get(self.byte..).unwrap_or(&[]);
        let n = rest.len().min(8);
        b[..n].copy_from_slice(&rest[..n]);
        u64::from_be_bytes(b)
    }

    /// DecodeDecision (9.3.3.2.1) with the context state `ctx`.
    #[inline(always)]
    pub fn decision(&mut self, ctx: &mut u8) -> u32 {
        let s = (*ctx & 127) as usize;
        let lps = TABLES.0[s * 4 + ((self.range >> 6) & 3) as usize] as u32;
        let mps_range = self.range - lps;
        let scaled = (mps_range as u64) << POINT;
        let is_lps = self.value >= scaled;
        self.range = if is_lps { lps } else { mps_range };
        self.value -= if is_lps { scaled } else { 0 };
        *ctx = TABLES.1[s + ((is_lps as usize) << 7)];
        self.renorm();
        (s as u32 & 1) ^ is_lps as u32
    }

    /// Shift codIRange back into 256..=510 (RenormD, 9.3.3.2.2).
    #[inline(always)]
    fn renorm(&mut self) {
        let n = self.range.leading_zeros() - 23;
        self.range <<= n;
        self.value <<= n;
        self.avail -= n as i32;
        if self.avail < 0 {
            self.refill();
        }
    }

    /// DecodeBypass (9.3.3.2.3).
    #[inline(always)]
    pub fn bypass(&mut self) -> u32 {
        self.value <<= 1;
        self.avail -= 1;
        if self.avail < 0 {
            self.refill();
        }
        let scaled = (self.range as u64) << POINT;
        let bin = self.value >= scaled;
        self.value -= if bin { scaled } else { 0 };
        bin as u32
    }

    /// `v` with the sign a bypass bin gives: 1 is negative.
    #[inline(always)]
    pub fn bypass_sign(&mut self, v: i32) -> i32 {
        let negative = -(self.bypass() as i32);
        (v ^ negative) - negative
    }

    /// Exp-Golomb suffix of order `k` (UEGk, 9.3.2.3), if it is not longer
    /// than any valid value needs.
    #[inline(never)]
    pub fn exp_golomb(&mut self, mut k: u32) -> Option<i32> {
        let mut v = 0;
        while self.bypass() == 1 {
            v += 1 << k;
            k += 1;
            if k > 24 {
                return None;
            }
        }
        while k > 0 {
            k -= 1;
            v += (self.bypass() as i32) << k;
        }
        Some(v)
    }
}

pub struct Cabac<'a> {
    pub engine: Engine<'a>,
    /// (pStateIdx << 1) | valMPS per context. The size lets a masked index
    /// go without a bounds check.
    pub ctx: [u8; 512],
    /// Bit position for the next `start`.
    restart: usize,
}

impl<'a> Cabac<'a> {
    /// Initialise contexts for `slice_qp` and the given init column
    /// (0 = I slices, 1..=3 = cabac_init_idc + 1) and start the engine
    /// at bit `pos` (already byte aligned).
    pub fn new(data: &'a [u8], pos: usize, slice_qp: i32, init_col: usize) -> Result<Cabac<'a>> {
        let mut c = Cabac {
            engine: Engine {
                data,
                byte: 0,
                range: 510,
                avail: 0,
                value: 0,
            },
            ctx: [0; 512],
            restart: pos,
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

    /// (Re)initialise the arithmetic decoding engine (9.3.1.2): codIRange
    /// = 510 and codIOffset = the next 9 bits.
    pub fn start(&mut self) -> Result<()> {
        let pos = self.restart;
        let e = &mut self.engine;
        if pos + 9 > e.data.len() * 8 {
            return Err(Error::UnexpectedEof);
        }
        e.byte = pos / 8;
        e.value = 0;
        // Nothing is valid yet, not even the nine bits of the offset.
        e.avail = -9;
        e.refill();
        // Drop the bits before `pos` in its first byte.
        let skip = (pos % 8) as u32;
        e.value = (e.value << skip) & ((1 << (POINT + 9)) - 1);
        e.avail -= skip as i32;
        if e.avail < 0 {
            e.refill();
        }
        e.range = 510;
        if e.value >= 510 << POINT {
            return Err(Error::Invalid("CABAC codIOffset out of range"));
        }
        Ok(())
    }

    pub fn exhausted(&self) -> bool {
        self.position() > self.engine.data.len() * 8 + 64
    }

    /// DecodeDecision (9.3.3.2.1).
    #[inline]
    pub fn decision(&mut self, ctx_idx: usize) -> u32 {
        self.engine.decision(&mut self.ctx[ctx_idx & 511])
    }

    /// DecodeBypass (9.3.3.2.3).
    #[inline]
    pub fn bypass(&mut self) -> u32 {
        self.engine.bypass()
    }

    /// DecodeTerminate (9.3.3.2.4).
    #[inline]
    pub fn terminate(&mut self) -> u32 {
        let e = &mut self.engine;
        e.range -= 2;
        if e.value >= (e.range as u64) << POINT {
            1
        } else {
            e.renorm();
            0
        }
    }

    /// Bit position of the 9-bit model: right after the last bit it has
    /// consumed.
    pub fn position(&self) -> usize {
        self.engine.byte * 8 - self.engine.avail as usize
    }

    /// Restart position for the next [`Cabac::start`] (after I_PCM).
    pub fn set_position(&mut self, pos: usize) {
        self.restart = pos;
    }

    pub fn data(&self) -> &'a [u8] {
        self.engine.data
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
        ctx: [u8; 512],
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
                assert_eq!(fast.engine.range, slow.range);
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
