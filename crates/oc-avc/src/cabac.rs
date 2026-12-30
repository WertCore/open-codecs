//! CABAC arithmetic decoding engine (H.264 9.3.1.2, 9.3.3.2) and
//! context variable initialisation (9.3.1.1).
//!
//! The engine follows the normative 9-bit register model bit for bit,
//! so the bitstream position after a terminating bin is exact (I_PCM
//! samples start right after it).

use crate::error::{Error, Result};
use crate::spec_tables::{CABAC_INIT, RANGE_TAB_LPS, TRANS_IDX_LPS, TRANS_IDX_MPS};

pub const NUM_CTX: usize = 460;

/// What depends on a context's state byte, (pStateIdx << 1) | valMPS.
struct Tables {
    /// The four rangeTabLPS values of the state (Table 9-44), 16 bits each
    /// from qCodIRangeIdx 0 up. All of them are loaded at once, before
    /// codIRange is known: picking one is then a shift, not another load in
    /// the chain from one bin to the next. From bit [`LPS_SHIFT`] on is how
    /// far RenormD shifts that value.
    lps: [u64; 128],
    /// The next state byte (Table 9-45): after an MPS at the state byte, and
    /// after an LPS at its complement. valMPS flips on an LPS at pStateIdx 0.
    next: [u8; 256],
}

const LPS_SHIFT: u32 = 9;

static TABLES: Tables = {
    let mut lps = [0; 128];
    let mut next = [0; 256];
    let mut s = 0;
    while s < 128 {
        let state = s >> 1;
        let val = (s & 1) as u8;
        let mut q = 0;
        while q < 4 {
            let range = RANGE_TAB_LPS[state][q] as u64;
            let shift = range.leading_zeros() as u64 - (63 - 8);
            lps[s] |= (range | shift << LPS_SHIFT) << (16 * q);
            // What [`Engine::choose`] counts on.
            assert!((256 + 64 * q) as u64 - range >= 128 && shift < 8);
            q += 1;
        }
        next[s] = (TRANS_IDX_MPS[state] << 1) | val;
        let flip = if state == 0 { 1 - val } else { val };
        next[255 - s] = (TRANS_IDX_LPS[state] << 1) | flip;
        s += 1;
    }
    Tables { lps, next }
};

/// Position of codIOffset's and codIRange's lowest bit in [`Engine`]'s
/// registers: their nine bits are the most significant ones.
const POINT: u32 = 55;

/// The arithmetic decoding engine (9.3.1.2, 9.3.3.2). A copy is cheap, so
/// loops over many bins keep one in registers.
#[derive(Clone, Copy)]
pub struct Engine<'a> {
    data: &'a [u8],
    /// First byte of `data` that is not counted in `avail`.
    byte: usize,
    /// codIRange << POINT.
    range: u64,
    /// Valid stream bits in `value` below [`POINT`]. Always at least the one
    /// that a bypass bin takes, except for a moment before a refill, when
    /// even low bits of the offset may be missing.
    avail: i32,
    /// codIOffset << POINT, followed by the next bits of the stream.
    value: u64,
}

/// Past the end of the data zeros are read; a conforming stream never needs
/// them and damaged streams fail on syntax checks.
#[cold]
#[inline(never)]
fn last_word(data: &[u8], byte: usize) -> u64 {
    let mut b = [0u8; 8];
    for (b, &v) in b.iter_mut().zip(data.iter().skip(byte)) {
        *b = v;
    }
    u64::from_be_bytes(b)
}

impl<'a> Engine<'a> {
    /// Fill `value` below the valid bits. The bits that do not make a whole
    /// byte are not counted; the next refill puts the same ones there.
    #[inline(always)]
    fn refill(&mut self) {
        let word = match self.data.get(self.byte..self.byte + 8) {
            Some(b) => u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            None => last_word(self.data, self.byte),
        };
        let shift = (64 - POINT as i32 + self.avail) as u32;
        self.value |= word >> shift;
        let bytes = (64 - shift) / 8;
        self.byte += bytes as usize;
        self.avail += 8 * bytes as i32;
    }

    /// Have at least `bits` (up to 48) valid bits.
    #[inline(always)]
    pub fn ensure(&mut self, bits: i32) {
        if self.avail < bits {
            self.refill();
        }
    }

    /// DecodeDecision (9.3.3.2.1) with the context state `ctx`.
    #[inline(always)]
    pub fn decision(&mut self, ctx: &mut u8) -> u32 {
        let bin = self.decision_ready(ctx);
        self.ensure(1);
        bin
    }

    /// The same if enough bits are there already: a bin takes up to 7, and
    /// one more has to remain.
    #[inline(always)]
    pub fn decision_ready(&mut self, ctx: &mut u8) -> u32 {
        // qCodIRangeIdx is bits 6 and 7 of codIRange, here times 16.
        let index = self.range >> (POINT + 6 - 4) & 0x30;
        let word = TABLES.lps[*ctx as usize & 127] >> index;
        let lps = word << POINT;
        let mps_range = self.range - lps;
        // In both forms the complement stands for the LPS. It has the other
        // lowest bit, too.
        #[cfg(target_arch = "x86_64")]
        {
            let s = !(*ctx ^ self.choose(mps_range, lps, word >> LPS_SHIFT & 7));
            *ctx = TABLES.next[s as usize];
            s as u32 & 1
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let is_lps = self.value >= mps_range;
            self.range = if is_lps { lps } else { mps_range };
            self.value -= if is_lps { mps_range } else { 0 };
            let s = if is_lps { !*ctx } else { *ctx };
            *ctx = TABLES.next[s as usize];
            self.renorm();
            s as u32 & 1
        }
    }

    /// Take the subrange the offset is in and renormalise. Returns 255 for
    /// that of the MPS and 0 for that of the LPS.
    ///
    /// Counting zeros takes three cycles on x86_64 and could only start when
    /// the bin is known, with the next bin waiting for it. So both outcomes
    /// are shifted before that: an MPS by one bit or none, as at least 128 of
    /// the range is left for it, and an LPS by what the table says.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn choose(&mut self, mps_range: u64, lps: u64, lps_shift: u64) -> u8 {
        let mps_shift = mps_range >> 63 ^ 1;
        let (mut range, mut shift) = (mps_range << mps_shift, mps_shift);
        let mut value = self.value;
        let is_mps: u64;
        // SAFETY: only registers are used. This is written out because the
        // compiler makes a branch of it otherwise, which is as hard to
        // predict as the stream is well compressed.
        unsafe {
            std::arch::asm!(
                "mov {rest}, {value}",
                "sub {rest}, {mps_range}",
                "cmovae {value}, {rest}",
                "cmovae {range}, {lps}",
                "cmovae {shift}, {lps_shift}",
                "sbb {mps_range}, {mps_range}",
                rest = out(reg) _,
                value = inout(reg) value,
                range = inout(reg) range,
                shift = inout(reg) shift,
                mps_range = inout(reg) mps_range => is_mps,
                lps = in(reg) lps << lps_shift,
                lps_shift = in(reg) lps_shift,
                options(pure, nomem, nostack),
            );
        }
        self.range = range;
        self.value = value << shift;
        self.avail -= shift as i32;
        is_mps as u8
    }

    /// Shift codIRange back into 256..=510 (RenormD, 9.3.3.2.2).
    #[inline(always)]
    fn renorm(&mut self) {
        let n = self.range.leading_zeros();
        self.range <<= n;
        self.value <<= n;
        self.avail -= n as i32;
    }

    /// DecodeBypass (9.3.3.2.3).
    #[inline(always)]
    pub fn bypass(&mut self) -> u32 {
        // Half the range against the offset, instead of the range against
        // twice the offset, which would need a tenth bit.
        let half = self.range >> 1;
        let bin = self.value >= half;
        self.value -= if bin { half } else { 0 };
        self.value <<= 1;
        self.avail -= 1;
        self.ensure(1);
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
                range: 510 << POINT,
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
        e.value <<= skip;
        e.avail -= skip as i32;
        e.ensure(1);
        e.range = 510 << POINT;
        if e.value >= 510 << POINT {
            return Err(Error::Invalid("CABAC codIOffset out of range"));
        }
        Ok(())
    }

    pub fn exhausted(&self) -> bool {
        self.position() > self.engine.data.len() * 8 + 64
    }

    /// DecodeDecision (9.3.3.2.1).
    #[cfg_attr(not(target_arch = "x86_64"), inline)]
    #[cfg_attr(target_arch = "x86_64", inline(always))]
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
        e.range -= 2 << POINT;
        if e.value >= e.range {
            1
        } else {
            e.renorm();
            e.ensure(1);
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
                assert_eq!(fast.engine.range, (slow.range as u64) << POINT);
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
