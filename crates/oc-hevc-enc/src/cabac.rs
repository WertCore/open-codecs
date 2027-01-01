//! Arithmetic coding for the video encoder (H.265 9.3.4).

use oc_hevc::cabac::ContextModel;

/// rangeTabLPS (H.265 table 9-44).
const LPS_TABLE: [[u8; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [95, 116, 137, 158], [90, 110, 130, 150], [85, 104, 123, 142], [81, 99, 117, 135],
    [77, 94, 111, 128], [73, 89, 105, 122], [69, 85, 100, 116], [66, 80, 95, 110],
    [62, 76, 90, 104], [59, 72, 86, 99], [56, 69, 81, 94], [53, 65, 77, 89],
    [51, 62, 73, 85], [48, 59, 69, 80], [46, 56, 66, 76], [43, 53, 63, 72],
    [41, 50, 59, 69], [39, 48, 56, 65], [37, 45, 54, 62], [35, 43, 51, 59],
    [33, 41, 48, 56], [32, 39, 46, 53], [30, 37, 43, 50], [29, 35, 41, 48],
    [27, 33, 39, 45], [26, 31, 37, 43], [24, 30, 35, 41], [23, 28, 33, 39],
    [22, 27, 32, 37], [21, 26, 30, 35], [20, 24, 29, 33], [19, 23, 27, 31],
    [18, 22, 26, 30], [17, 21, 25, 28], [16, 20, 23, 27], [15, 19, 22, 25],
    [14, 18, 21, 24], [14, 17, 20, 23], [13, 16, 19, 22], [12, 15, 18, 21],
    [12, 14, 17, 20], [11, 14, 16, 19], [11, 13, 15, 18], [10, 12, 15, 17],
    [10, 12, 14, 16], [9, 11, 13, 15], [9, 11, 12, 14], [8, 10, 12, 14],
    [8, 9, 11, 13], [7, 9, 11, 12], [7, 9, 10, 12], [7, 8, 10, 11],
    [6, 8, 9, 11], [6, 7, 9, 10], [6, 7, 8, 9], [2, 2, 2, 2],
];

/// transIdxMPS (H.265 table 9-45).
pub const NEXT_MPS: [u8; 64] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
    49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
];

/// transIdxLPS (H.265 table 9-46).
pub const NEXT_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12,
    13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33,
    33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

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
