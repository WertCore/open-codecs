//! HEVC/H.265 CABAC entropy decoder (ITU-T H.265 clause 9.3).
//!
//! The arithmetic coder is the binary arithmetic coder shared with H.264: a
//! 9 bit range register, a 9 bit offset register and a 64 state probability
//! machine per context.

use crate::error::{Error, Result};

/// rangeTabLPS: next range for the least probable symbol (H.265 table 9-44).
const LPS_TABLE: [[u8; 4]; 64] = [
    [128, 176, 208, 240],
    [128, 167, 197, 227],
    [128, 158, 187, 216],
    [123, 150, 178, 205],
    [116, 142, 169, 195],
    [111, 135, 160, 185],
    [105, 128, 152, 175],
    [100, 122, 144, 166],
    [95, 116, 137, 158],
    [90, 110, 130, 150],
    [85, 104, 123, 142],
    [81, 99, 117, 135],
    [77, 94, 111, 128],
    [73, 89, 105, 122],
    [69, 85, 100, 116],
    [66, 80, 95, 110],
    [62, 76, 90, 104],
    [59, 72, 86, 99],
    [56, 69, 81, 94],
    [53, 65, 77, 89],
    [51, 62, 73, 85],
    [48, 59, 69, 80],
    [46, 56, 66, 76],
    [43, 53, 63, 72],
    [41, 50, 59, 69],
    [39, 48, 56, 65],
    [37, 45, 54, 62],
    [35, 43, 51, 59],
    [33, 41, 48, 56],
    [32, 39, 46, 53],
    [30, 37, 43, 50],
    [29, 35, 41, 48],
    [27, 33, 39, 45],
    [26, 31, 37, 43],
    [24, 30, 35, 41],
    [23, 28, 33, 39],
    [22, 27, 32, 37],
    [21, 26, 30, 35],
    [20, 24, 29, 33],
    [19, 23, 27, 31],
    [18, 22, 26, 30],
    [17, 21, 25, 28],
    [16, 20, 23, 27],
    [15, 19, 22, 25],
    [14, 18, 21, 24],
    [14, 17, 20, 23],
    [13, 16, 19, 22],
    [12, 15, 18, 21],
    [12, 14, 17, 20],
    [11, 14, 16, 19],
    [11, 13, 15, 18],
    [10, 12, 15, 17],
    [10, 12, 14, 16],
    [9, 11, 13, 15],
    [9, 11, 12, 14],
    [8, 10, 12, 14],
    [8, 9, 11, 13],
    [7, 9, 11, 12],
    [7, 9, 10, 12],
    [7, 8, 10, 11],
    [6, 8, 9, 11],
    [6, 7, 9, 10],
    [6, 7, 8, 9],
    [2, 2, 2, 2],
];

/// transIdxMPS (H.265 table 9-45).
const NEXT_MPS: [u8; 64] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
];

/// transIdxLPS (H.265 table 9-46).
const NEXT_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21,
    21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34,
    34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// What a bin needs to know about the state of its context, indexed by the
/// packed state.
struct Tables {
    /// `LPS_TABLE` for the four values of qRangeIdx, 16 bits each from the
    /// lowest up. All are loaded at once, before the range is known: picking
    /// one is then a shift, not another load in the chain from bin to bin.
    lps: [u64; 128],
    /// The state after the bin: at the packed state when the bin was the most
    /// probable one, and at its complement when it was not.
    next: [u8; 256],
}

static TABLES: Tables = {
    let (mut lps, mut next) = ([0; 128], [0; 256]);
    let mut packed = 0;
    while packed < 128 {
        let state = packed >> 1;
        let mps = (packed & 1) as u8;
        let mut q = 0;
        while q < 4 {
            lps[packed] |= (LPS_TABLE[state][q] as u64) << (16 * q);
            q += 1;
        }
        next[packed] = NEXT_MPS[state] << 1 | mps;
        // The other symbol becomes the probable one below state zero.
        let flipped = if state == 0 { 1 - mps } else { mps };
        next[255 - packed] = NEXT_LPS[state] << 1 | flipped;
        packed += 1;
    }
    Tables { lps, next }
};

/// One adaptive binary probability model: a state from 0 to 63 and the most
/// probable symbol, packed into a byte that indexes the transition table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ContextModel(u8);

impl ContextModel {
    pub fn new(state: u8, mps: u8) -> ContextModel {
        ContextModel(state << 1 | mps & 1)
    }

    pub fn state(self) -> u8 {
        self.0 >> 1
    }

    /// The most probable symbol.
    pub fn mps(self) -> u8 {
        self.0 & 1
    }

    /// The whole byte, for the entries that hold a counter instead.
    pub(crate) fn raw(&mut self) -> &mut u8 {
        &mut self.0
    }

    /// Initialises the model from the 8 bit initValue of the standard
    /// (clause 9.3.2.2), with slope and intersection derived from SliceQpY.
    pub fn init(&mut self, init_value: u32, qp: i32) {
        let slope = (init_value >> 4) as i32;
        let intercept = (init_value & 0xf) as i32;
        let m = slope * 5 - 45;
        let n = (intercept << 3) - 16;
        let qp = qp.clamp(0, 51);
        let pre = (((m * qp) >> 4) + n).clamp(1, 126);
        *self = if pre <= 63 {
            ContextModel::new((63 - pre) as u8, 0)
        } else {
            ContextModel::new((pre - 64) as u8, 1)
        };
    }
}

/// Position of the least significant bit of ivlOffset and ivlCurrRange in the
/// registers of the decoder, whose top nine bits they are.
const SCALE: u32 = 55;

/// The arithmetic decoder of 9.3.4.3.
///
/// The standard keeps nine bits of offset and reads the stream bit by bit.
/// Here the offset sits at the top of a 64-bit register with the bits that
/// follow it in the stream below, so that comparing with the range, which is
/// at the same place, gives the same result, and renormalising is one shift.
#[derive(Clone, Copy)]
pub struct CabacDecoder<'a> {
    data: &'a [u8],
    /// ivlOffset at bit [`SCALE`], and `ahead` more bits of the stream below.
    value: u64,
    /// ivlCurrRange at bit [`SCALE`], 256 to 510 between operations.
    range: u64,
    /// Bits read beyond ivlOffset. Always at least 16 between operations.
    ahead: i32,
    /// Next byte of `data` to load.
    next_byte: usize,
}

#[cold]
#[inline(never)]
fn last_word(data: &[u8], at: usize) -> u64 {
    let mut word = [0; 8];
    for (byte, &v) in word.iter_mut().zip(data.iter().skip(at)) {
        *byte = v;
    }
    u64::from_be_bytes(word)
}

impl<'a> CabacDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Result<Self> {
        let mut decoder = CabacDecoder {
            data,
            value: 0,
            range: 510 << SCALE,
            ahead: 0,
            next_byte: 0,
        };
        decoder.start(0)?;
        Ok(decoder)
    }

    /// Initialises the engine at a byte position (9.3.2.5).
    fn start(&mut self, byte: usize) -> Result<()> {
        self.next_byte = byte;
        self.value = 0;
        self.range = 510 << SCALE;
        // The first nine bits are the offset itself.
        self.ahead = -9;
        self.refill();
        // The offset stays below the range from here on, which is what bounds
        // the result of every read. A stream must not start otherwise.
        if self.value >= self.range {
            return Err(Error::Cabac("initial offset out of range"));
        }
        Ok(())
    }

    /// Bits of the stream used so far, those in the offset included.
    pub fn bit_position(&self) -> usize {
        (self.next_byte * 8).saturating_sub(self.ahead as usize)
    }

    pub fn byte_position(&self) -> usize {
        self.bit_position() >> 3
    }

    /// Loads as many bytes as there is room for when fewer than 16 bits are
    /// ready. Zeros follow the end of the data.
    #[inline(always)]
    fn refill(&mut self) {
        if self.ahead < 16 {
            let word = match self.data.get(self.next_byte..self.next_byte + 8) {
                Some(&[a, b, c, d, e, f, g, h]) => u64::from_be_bytes([a, b, c, d, e, f, g, h]),
                _ => last_word(self.data, self.next_byte),
            };
            // The bits of a byte that does not fit are loaded here as well as
            // the next time, to the same place.
            self.value |= word >> (64 - SCALE as i32 + self.ahead);
            let bytes = (SCALE as i32 - self.ahead) / 8;
            self.ahead += 8 * bytes;
            self.next_byte += bytes as usize;
        }
    }

    /// Decodes one bin using an adaptive context (9.3.4.3.2).
    ///
    /// Which way a bin goes is hard to predict, so nothing branches on it.
    #[inline(always)]
    pub fn decode_bin(&mut self, ctx: &mut ContextModel) -> u32 {
        // qRangeIdx is bits 6 and 7 of the range, here times 16.
        let index = self.range >> (SCALE + 6 - 4) & 0x30;
        let lps = TABLES.lps[ctx.0 as usize & 127] >> index << SCALE;
        let mps_range = self.range - lps;
        let is_lps = self.value >= mps_range;
        self.value -= if is_lps { mps_range } else { 0 };
        // The complement has the other lowest bit, too.
        let packed = if is_lps { !ctx.0 } else { ctx.0 };
        ctx.0 = TABLES.next[packed as usize];
        self.renormalise(if is_lps { lps } else { mps_range });
        packed as u32 & 1
    }

    /// Makes `range` the current one, back at nine bits.
    #[inline(always)]
    fn renormalise(&mut self, range: u64) {
        // At most seven bits are missing.
        let shift = range.leading_zeros();
        self.range = range << shift;
        self.value <<= shift;
        self.ahead -= shift as i32;
        self.refill();
    }

    /// Decodes a bin with a fixed probability of one half (9.3.4.3.4).
    #[inline(always)]
    pub fn decode_bypass(&mut self) -> u32 {
        // Half the range against the offset, instead of the range against
        // twice the offset, which would need a tenth bit.
        let half = self.range >> 1;
        let bin = self.value >= half;
        self.value -= if bin { half } else { 0 };
        self.value <<= 1;
        self.ahead -= 1;
        self.refill();
        bin as u32
    }

    /// ivlCurrRange itself.
    #[inline(always)]
    fn small_range(&self) -> u32 {
        (self.range >> SCALE) as u32
    }

    /// Reads `count` bypass bins, up to 32, most significant first.
    ///
    /// Each bin asks whether the range fits once more into twice the offset,
    /// which is long division: the bins are the quotient of the offset, with
    /// `count` more bits of the stream, by the range.
    #[inline(always)]
    pub fn read_bypass_bits(&mut self, count: u32) -> u32 {
        if count > 16 {
            let high = self.read_bypass_bits(count - 16);
            return high << 16 | self.read_bypass_bits(16);
        }
        let shift = SCALE - count;
        let quotient = (self.value >> shift) as u32 / self.small_range();
        self.value -= ((quotient * self.small_range()) as u64) << shift;
        self.value <<= count;
        self.ahead -= count as i32;
        self.refill();
        quotient
    }

    /// Counts bypass bins of one up to the first zero, which it reads too, or
    /// up to `max` ones.
    #[inline(always)]
    pub fn decode_unary_bypass(&mut self, max: u32) -> u32 {
        let mut ones = 0;
        while ones < max && self.decode_bypass() == 1 {
            ones += 1;
        }
        ones
    }

    /// Exp-Golomb order k with bypass bins (clause 9.3.3.3).
    pub fn decode_bypass_egk(&mut self, k: u32) -> Result<u32> {
        let ones = self.decode_unary_bypass(32);
        let bits = k + ones;
        if bits > 30 {
            return Err(Error::Cabac("exp-golomb order overflow"));
        }
        Ok(((1 << ones) - 1 << k) + self.read_bypass_bits(bits))
    }

    /// Alignment before bypass bins (cabac_bypass_alignment_enabled_flag,
    /// 9.3.4.3.6): with a range of 256 each bin is one bit of the offset.
    pub fn align_bypass(&mut self) {
        self.range = 256 << SCALE;
    }

    /// Decodes a bin that ends something: a slice segment, a substream, or
    /// the entropy coded data before PCM samples (9.3.4.3.5).
    #[inline(always)]
    pub fn decode_terminate(&mut self) -> u32 {
        self.range -= 2 << SCALE;
        if self.value >= self.range {
            return 1;
        }
        self.renormalise(self.range);
        0
    }

    /// Byte position of the raw PCM samples after a pcm_flag of one (9.3.2.5).
    ///
    /// The encoder flushes its register after that bin (9.3.4.3.5), and the
    /// last bit it writes is the last of the nine this decoder has already
    /// read. The samples start at the next byte boundary.
    pub fn pcm_position(&self) -> usize {
        self.bit_position().div_ceil(8)
    }

    /// The data the decoder reads.
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Restarts the arithmetic decoder at a byte position, as after raw PCM
    /// samples. Context models are the caller's and keep their state.
    pub fn restart(&mut self, byte: usize) -> Result<()> {
        self.start(byte)
    }
}

/// A run of bypass bins, taken from the decoder many at a time.
///
/// One division gives as many bins as fit 32 bits next to the range (see
/// [`CabacDecoder::read_bypass_bits`]). They are handed out from here, and the
/// decoder moves on by those that were used. [`BypassBins::end`] has to follow
/// before the next bin with a context.
pub struct BypassBins {
    /// The bins of the last division and how many they are.
    quotient: u32,
    count: u32,
    /// The bins not used yet, from the top bit on, with zeros below.
    window: u32,
    left: u32,
}

impl BypassBins {
    /// Bins of one division: with the nine bits of the range they fit 32.
    const MOST: i32 = 23;

    #[inline(always)]
    pub fn begin(cabac: &CabacDecoder) -> Self {
        let count = cabac.ahead.min(Self::MOST) as u32;
        let quotient = (cabac.value >> (SCALE - count)) as u32 / cabac.small_range();
        BypassBins {
            quotient,
            count,
            window: quotient << (32 - count),
            left: count,
        }
    }

    /// Moves the decoder behind the bins used so far.
    #[inline(always)]
    pub fn end(&self, cabac: &mut CabacDecoder) {
        let used = self.count - self.left;
        let bins = self.quotient >> self.left;
        cabac.value -= (bins as u64 * cabac.small_range() as u64) << (SCALE - used);
        cabac.value <<= used;
        cabac.ahead -= used as i32;
        cabac.refill();
    }

    #[inline(always)]
    fn more(&mut self, cabac: &mut CabacDecoder) {
        self.end(cabac);
        *self = Self::begin(cabac);
    }

    /// Reads `count` bins, up to 32, most significant first.
    #[inline(always)]
    pub fn read(&mut self, cabac: &mut CabacDecoder, count: u32) -> u32 {
        if count > 16 {
            let high = self.read(cabac, count - 16);
            return high << 16 | self.read(cabac, 16);
        }
        if count > self.left {
            // At least 16 are there again.
            self.more(cabac);
        }
        let bins = (self.window as u64) << count;
        self.window = bins as u32;
        self.left -= count;
        (bins >> 32) as u32
    }

    /// Counts bins of one up to the first zero, which it reads too. Gives up
    /// at some count above `max`.
    #[inline(always)]
    pub fn read_unary(&mut self, cabac: &mut CabacDecoder, max: u32) -> u32 {
        let mut ones = 0;
        loop {
            let run = self.window.leading_ones();
            ones += run;
            if run < self.left {
                self.window <<= run + 1;
                self.left -= run + 1;
                return ones;
            }
            self.left = 0;
            if ones > max {
                return ones;
            }
            self.more(cabac);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_machine_is_monotonic() {
        for i in 0..63 {
            // H.265 table 9-45 saturates at state 62 before the final 63.
            assert_eq!(NEXT_MPS[i], (i + 1).min(62) as u8);
        }
        assert_eq!(NEXT_LPS[63], 63);
    }

    #[test]
    fn init_values_map_to_valid_state() {
        let mut model = ContextModel::default();
        for value in 0..256u32 {
            model.init(value, 26);
            assert!(model.state() <= 63);
        }
    }

    #[test]
    fn bypass_reads_are_msb_first() {
        let mut decoder = CabacDecoder::new(&[0b1010_0000, 0xff]).unwrap();
        assert_eq!(decoder.decode_bypass(), 1);
        assert_eq!(decoder.decode_bypass(), 0);
        assert_eq!(decoder.decode_bypass(), 1);
    }

    #[test]
    fn pcm_samples_start_at_the_byte_after_the_bits_already_read() {
        // Nine bits are read at the start; with up to seven more the next
        // whole byte is the third one.
        for extra in 0..=8 {
            let mut cabac = CabacDecoder::new(&[0; 8]).unwrap();
            cabac.read_bypass_bits(extra);
            assert_eq!(
                cabac.pcm_position(),
                2 + (extra > 7) as usize,
                "{extra} bits"
            );
        }
    }

    #[test]
    fn forbidden_initial_offsets_are_refused() {
        // Nine bits of 510 and 511, and the largest valid value.
        assert!(CabacDecoder::new(&[0xff, 0x00]).is_err());
        assert!(CabacDecoder::new(&[0xff, 0xff]).is_err());
        let mut cabac = CabacDecoder::new(&[0xfe, 0xff, 0xff, 0xff]).unwrap();
        assert!(cabac.read_bypass_bits(5) < 32);
    }

    /// The engine as the standard words it: nine bits of offset, and one bit
    /// of the stream at a time.
    struct Model<'a> {
        data: &'a [u8],
        position: usize,
        range: u32,
        offset: u32,
    }

    impl Model<'_> {
        fn new(data: &[u8]) -> Model<'_> {
            let mut model = Model {
                data,
                position: 0,
                range: 510,
                offset: 0,
            };
            (0..9).for_each(|_| model.shift());
            model
        }

        fn shift(&mut self) {
            let byte = self.data.get(self.position / 8).copied().unwrap_or(0);
            self.offset = self.offset << 1 | (byte >> (7 - self.position % 8) & 1) as u32;
            self.position += 1;
        }

        fn renormalise(&mut self) {
            while self.range < 256 {
                self.range <<= 1;
                self.shift();
            }
        }

        fn bin(&mut self, state: &mut u8, mps: &mut u8) -> u32 {
            let lps = LPS_TABLE[*state as usize][(self.range >> 6 & 3) as usize] as u32;
            self.range -= lps;
            let mut bin = *mps;
            if self.offset >= self.range {
                bin ^= 1;
                self.offset -= self.range;
                self.range = lps;
                *mps ^= (*state == 0) as u8;
                *state = NEXT_LPS[*state as usize];
            } else {
                *state = NEXT_MPS[*state as usize];
            }
            self.renormalise();
            bin as u32
        }

        fn bypass(&mut self) -> u32 {
            self.shift();
            let bin = (self.offset >= self.range) as u32;
            self.offset -= self.range * bin;
            bin
        }

        fn terminate(&mut self) -> u32 {
            self.range -= 2;
            if self.offset >= self.range {
                return 1;
            }
            self.renormalise();
            0
        }
    }

    #[test]
    fn matches_the_engine_of_the_standard() {
        let mut seed = 12_345u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            seed >> 16
        };
        for run in 0..200 {
            let mut data: Vec<u8> = (0..60).map(|_| next() as u8).collect();
            data[0] &= 0x7f; // an offset below the initial range
            let mut fast = CabacDecoder::new(&data).unwrap();
            let mut slow = Model::new(&data);
            let mut contexts = [(ContextModel::default(), 0u8, 0u8); 4];
            // On past the end of the data, where zeros follow.
            for step in 0..600 {
                let what = format!("run {run} step {step}");
                match next() % 8 {
                    0 => {
                        let count = next() % 33;
                        let want = (0..count).fold(0u32, |v, _| v << 1 | slow.bypass());
                        assert_eq!(fast.read_bypass_bits(count), want, "{what}: {count} bins");
                    }
                    1 => assert_eq!(fast.decode_bypass(), slow.bypass(), "{what}"),
                    2 => {
                        let bin = slow.terminate();
                        assert_eq!(fast.decode_terminate(), bin, "{what}");
                        if bin == 1 {
                            break;
                        }
                    }
                    _ => {
                        let (model, state, mps) = &mut contexts[next() as usize % 4];
                        assert_eq!(fast.decode_bin(model), slow.bin(state, mps), "{what}");
                        assert_eq!((model.state(), model.mps()), (*state, *mps), "{what}");
                    }
                }
                assert_eq!(fast.bit_position(), slow.position, "{what}");
            }
        }
    }

    #[test]
    fn a_run_of_bypass_bins_equals_single_ones() {
        // Any bytes will do, with ones in a row for long prefixes.
        let mut seed = 1u32;
        let data: Vec<u8> = (0..4000)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if i % 97 < 6 && i > 9 {
                    0xff
                } else {
                    (seed >> 24) as u8 & 0x7f
                }
            })
            .collect();
        for align in [false, true] {
            let mut one = CabacDecoder::new(&data).unwrap();
            let mut many = CabacDecoder::new(&data).unwrap();
            let mut models = [ContextModel::new(20, 1); 2];
            for round in 0..900u32 {
                assert_eq!(
                    one.decode_bin(&mut models[0]),
                    many.decode_bin(&mut models[1])
                );
                // An encoder aligns too, so the offset is below the new range.
                if align && one.value < 256 << SCALE {
                    one.align_bypass();
                    many.align_bypass();
                }
                let mut bins = BypassBins::begin(&many);
                for i in 0..round % 5 {
                    let count = (round * 7 + i * 5) % 33;
                    let expected = (0..count).fold(0, |v, _| v << 1 | one.decode_bypass());
                    assert_eq!(bins.read(&mut many, count), expected);
                    let ones = one.decode_unary_bypass(u32::MAX);
                    assert_eq!(bins.read_unary(&mut many, 1000), ones);
                }
                bins.end(&mut many);
                assert_eq!(one.bit_position(), many.bit_position());
            }
        }
    }
}
