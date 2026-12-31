//! Arithmetic coding for the video encoder (H.265 9.3.4).

use oc_hevc::cabac::ContextModel;

use crate::{LPS_TABLE, NEXT_LPS, NEXT_MPS};

/// Writes bins. The low end of the interval is kept as a number of up to 64 bits,
/// of which whole bytes are taken from the top; a carry goes into the bytes that
/// were written before.
pub struct Cabac {
    pub models: [ContextModel; oc_hevc::contexts::NUM_CONTEXTS],
    low: u64,
    range: u32,
    /// Bits in `low` above its 10-bit register. The first bit of all is always
    /// zero and not part of the stream, which is why this starts at -1.
    pending: i32,
    out: Vec<u8>,
}

impl Cabac {
    pub fn new(models: [ContextModel; oc_hevc::contexts::NUM_CONTEXTS]) -> Self {
        Cabac { models, low: 0, range: 510, pending: -1, out: Vec::new() }
    }

    /// Keeps the number small enough for the next 16 bits.
    #[inline(always)]
    fn make_room(&mut self) {
        if self.pending >= 32 {
            self.take_bytes();
        }
    }

    fn take_bytes(&mut self) {
        let top = 10 + self.pending as u32;
        if self.low >> top != 0 {
            for byte in self.out.iter_mut().rev() {
                *byte = byte.wrapping_add(1);
                if *byte != 0 {
                    break;
                }
            }
            self.low &= (1 << top) - 1;
        }
        while self.pending >= 8 {
            self.pending -= 8;
            let at = 10 + self.pending as u32;
            self.out.push((self.low >> at) as u8);
            self.low &= (1 << at) - 1;
        }
    }

    #[inline]
    pub fn bin(&mut self, ctx: usize, bin: bool) {
        let model = self.models[ctx];
        let (state, mps) = (model.state() as usize, model.mps());
        let lps = LPS_TABLE[state][(self.range >> 6 & 3) as usize] as u32;
        self.range -= lps;
        let shift;
        if bin as u8 == mps {
            shift = (self.range < 256) as u32;
            self.models[ctx] = ContextModel::new(NEXT_MPS[state], mps);
        } else {
            self.low += self.range as u64;
            self.range = lps;
            // To at least 256.
            shift = lps.leading_zeros() - 23;
            let mps = if state == 0 { mps ^ 1 } else { mps };
            self.models[ctx] = ContextModel::new(NEXT_LPS[state], mps);
        }
        self.range <<= shift;
        self.low <<= shift;
        self.pending += shift as i32;
        self.make_room();
    }

    #[inline]
    pub fn bypass(&mut self, bin: bool) {
        self.bypass_bits(bin as u32, 1);
    }

    /// The lowest `count` bits of `value`, the highest first; at most 16.
    #[inline]
    pub fn bypass_bits(&mut self, value: u32, count: u32) {
        self.low = (self.low << count) + self.range as u64 * value as u64;
        self.pending += count as i32;
        self.make_room();
    }

    pub fn terminate(&mut self, bin: bool) {
        self.range -= 2;
        if bin {
            self.low += self.range as u64;
            self.range = 2;
            return;
        }
        if self.range < 256 {
            self.range <<= 1;
            self.low <<= 1;
            self.pending += 1;
            self.make_room();
        }
    }

    /// After a terminating bin of one: the rest of the interval, the bit that ends
    /// the data, and zeros up to a whole byte.
    pub fn finish(mut self) -> Vec<u8> {
        // The register moves by 7, and three bits of it are written, of which
        // the last is a one.
        let bits = (self.pending + 7 + 3) as u32;
        let value = self.low | 1;
        let padding = (8 - bits % 8) % 8;
        self.low = value << padding << 10;
        self.pending = (bits + padding) as i32;
        // The register itself is empty now.
        self.take_bytes();
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oc_hevc::cabac::CabacDecoder;
    use oc_hevc::contexts::init_contexts;

    #[test]
    fn the_decoder_reads_what_was_written() {
        let mut state = 7u32;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for round in 0..40 {
            // Rare bins make long runs without a renormalisation, and carries.
            let bins: Vec<(u32, usize, u32)> = (0..random() % 5000)
                .map(|_| match random() % 4 {
                    0 => (1, 1 + random() as usize % 16, random()),
                    1 if random() % 50 == 0 => (2, 0, 0),
                    _ => (0, random() as usize % 6, (random() % (2 + round) == 0) as u32),
                })
                .collect();
            let mut cabac = Cabac::new(init_contexts(0, 30));
            for &(kind, a, b) in &bins {
                match kind {
                    0 => cabac.bin(a, b != 0),
                    1 => cabac.bypass_bits(b & ((1 << a) - 1), a as u32),
                    _ => cabac.terminate(false),
                }
            }
            cabac.terminate(true);
            let data = cabac.finish();
            let mut models = init_contexts(0, 30);
            let mut decoder = CabacDecoder::new(&data).unwrap();
            for &(kind, a, b) in &bins {
                match kind {
                    0 => assert_eq!(decoder.decode_bin(&mut models[a]), b),
                    1 => assert_eq!(decoder.read_bypass_bits(a as u32), b & ((1 << a) - 1)),
                    _ => assert_eq!(decoder.decode_terminate(), 0),
                }
            }
            assert_eq!(decoder.decode_terminate(), 1);
        }
    }
}
