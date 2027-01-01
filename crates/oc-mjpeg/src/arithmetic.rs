//! The binary arithmetic decoder of T.81 D.2, and the decision trees that the
//! processes with arithmetic coding share: magnitudes (F.1.4.3) and the
//! difference of a DC coefficient or a sample (F.1.4.4.1).

use crate::error::{Error, Result};

/// Table D.3: `Qe`, the next index after a less and a more probable symbol, and
/// whether the sense of the more probable one turns over.
#[rustfmt::skip]
const ESTIMATES: [(u16, u8, u8, u8); 113] = [
    (0x5A1D, 1, 1, 1), (0x2586, 14, 2, 0), (0x1114, 16, 3, 0), (0x080B, 18, 4, 0), (0x03D8, 20, 5, 0),
    (0x01DA, 23, 6, 0), (0x00E5, 25, 7, 0), (0x006F, 28, 8, 0), (0x0036, 30, 9, 0), (0x001A, 33, 10, 0),
    (0x000D, 35, 11, 0), (0x0006, 9, 12, 0), (0x0003, 10, 13, 0), (0x0001, 12, 13, 0), (0x5A7F, 15, 15, 1),
    (0x3F25, 36, 16, 0), (0x2CF2, 38, 17, 0), (0x207C, 39, 18, 0), (0x17B9, 40, 19, 0), (0x1182, 42, 20, 0),
    (0x0CEF, 43, 21, 0), (0x09A1, 45, 22, 0), (0x072F, 46, 23, 0), (0x055C, 48, 24, 0), (0x0406, 49, 25, 0),
    (0x0303, 51, 26, 0), (0x0240, 52, 27, 0), (0x01B1, 54, 28, 0), (0x0144, 56, 29, 0), (0x00F5, 57, 30, 0),
    (0x00B7, 59, 31, 0), (0x008A, 60, 32, 0), (0x0068, 62, 33, 0), (0x004E, 63, 34, 0), (0x003B, 32, 35, 0),
    (0x002C, 33, 9, 0), (0x5AE1, 37, 37, 1), (0x484C, 64, 38, 0), (0x3A0D, 65, 39, 0), (0x2EF1, 67, 40, 0),
    (0x261F, 68, 41, 0), (0x1F33, 69, 42, 0), (0x19A8, 70, 43, 0), (0x1518, 72, 44, 0), (0x1177, 73, 45, 0),
    (0x0E74, 74, 46, 0), (0x0BFB, 75, 47, 0), (0x09F8, 77, 48, 0), (0x0861, 78, 49, 0), (0x0706, 79, 50, 0),
    (0x05CD, 48, 51, 0), (0x04DE, 50, 52, 0), (0x040F, 50, 53, 0), (0x0363, 51, 54, 0), (0x02D4, 52, 55, 0),
    (0x025C, 53, 56, 0), (0x01F8, 54, 57, 0), (0x01A4, 55, 58, 0), (0x0160, 56, 59, 0), (0x0125, 57, 60, 0),
    (0x00F6, 58, 61, 0), (0x00CB, 59, 62, 0), (0x00AB, 61, 63, 0), (0x008F, 61, 32, 0), (0x5B12, 65, 65, 1),
    (0x4D04, 80, 66, 0), (0x412C, 81, 67, 0), (0x37D8, 82, 68, 0), (0x2FE8, 83, 69, 0), (0x293C, 84, 70, 0),
    (0x2379, 86, 71, 0), (0x1EDF, 87, 72, 0), (0x1AA9, 87, 73, 0), (0x174E, 72, 74, 0), (0x1424, 72, 75, 0),
    (0x119C, 74, 76, 0), (0x0F6B, 74, 77, 0), (0x0D51, 75, 78, 0), (0x0BB6, 77, 79, 0), (0x0A40, 77, 48, 0),
    (0x5832, 80, 81, 1), (0x4D1C, 88, 82, 0), (0x438E, 89, 83, 0), (0x3BDD, 90, 84, 0), (0x34EE, 91, 85, 0),
    (0x2EAE, 92, 86, 0), (0x299A, 93, 87, 0), (0x2516, 86, 71, 0), (0x5570, 88, 89, 1), (0x4CA9, 95, 90, 0),
    (0x44D9, 96, 91, 0), (0x3E22, 97, 92, 0), (0x3824, 99, 93, 0), (0x32B4, 99, 94, 0), (0x2E17, 93, 86, 0),
    (0x56A8, 95, 96, 1), (0x4F46, 101, 97, 0), (0x47E5, 102, 98, 0), (0x41CF, 103, 99, 0), (0x3C3D, 104, 100, 0),
    (0x375E, 99, 93, 0), (0x5231, 105, 102, 0), (0x4C0F, 106, 103, 0), (0x4639, 107, 104, 0), (0x415E, 103, 99, 0),
    (0x5627, 105, 106, 1), (0x50E7, 108, 107, 0), (0x4B85, 109, 103, 0), (0x5597, 110, 109, 0), (0x504F, 111, 107, 0),
    (0x5A10, 110, 111, 1), (0x5522, 112, 109, 0), (0x59EB, 112, 111, 1),
];

/// The state of one context: an index into Table D.3, and the more probable
/// symbol in the top bit.
#[derive(Clone, Copy, Default)]
pub(crate) struct Bin(u8);

/// Decodes decisions from an entropy-coded segment without its stuffing.
pub(crate) struct Decoder<'a> {
    data: &'a [u8],
    /// Interval `A`, and the code register `C` with its bits that are still to
    /// be used below the 16 of `Cx`.
    interval: u32,
    code: u64,
    /// Bits of `code` below `Cx`.
    spare: u32,
    /// Zero bytes that `data` did not have.
    made_up: usize,
}

impl<'a> Decoder<'a> {
    /// D.2.7. What `data` does not have reads as zero (D.1.8).
    pub fn new(data: &'a [u8]) -> Decoder<'a> {
        let mut decoder = Decoder { data, interval: 0x10000, code: 0, spare: 0, made_up: 0 };
        decoder.fill(4);
        decoder.spare = 16;
        decoder
    }

    fn fill(&mut self, bytes: usize) {
        for _ in 0..bytes {
            let byte = match self.data.split_first() {
                Some((&byte, rest)) => {
                    self.data = rest;
                    byte
                }
                None => {
                    self.made_up += 1;
                    0
                }
            };
            self.code = self.code << 8 | u64::from(byte);
            self.spare += 8;
        }
    }

    /// Whether `decisions` with the fixed estimate, and any number of others,
    /// can have needed the zero bytes that were made up. Each of the former
    /// takes a bit. In a row of zeros, the contexts of the latter soon have the
    /// smallest estimate, and 2^15 decisions in a bit.
    pub fn is_plausible(&self, decisions: usize) -> bool {
        self.made_up <= 16384 + decisions / 8
    }

    /// Decode(S) of D.2.4.
    #[inline]
    pub fn decide(&mut self, bin: &mut Bin) -> bool {
        let (qe, lps, mps, switch) = ESTIMATES[usize::from(bin.0 & 0x7F)];
        let (qe, sense) = (u32::from(qe), bin.0 & 0x80);
        self.interval -= qe;
        let low = u64::from(self.interval) << self.spare;
        // The lower part of the interval is that of the more probable symbol,
        // unless it has become the smaller one.
        let exchange = self.interval < qe;
        let likely = if self.code < low {
            if self.interval >= 0x8000 {
                return sense != 0;
            }
            !exchange
        } else {
            self.code -= low;
            self.interval = qe;
            exchange
        };
        let symbol = if likely {
            bin.0 = mps | sense;
            sense
        } else {
            bin.0 = lps | (sense ^ switch << 7);
            sense ^ 0x80
        };
        let shift = self.interval.leading_zeros() - 16;
        self.interval <<= shift;
        if self.spare < shift {
            self.fill(4);
        }
        self.spare -= shift;
        symbol != 0
    }

    /// A decision with the fixed estimate of about one half, as for the signs
    /// of AC coefficients (F.1.4.4.2).
    #[inline]
    pub fn decide_evenly(&mut self) -> bool {
        self.decide(&mut Bin::default())
    }

    /// Decode_log2_Sz and Decode_Sz_bits of F.2.4.1, for a magnitude that is
    /// not one: `first` is the bin of `Sz < 2`, `second` that of `Sz < 4` and
    /// the first of 14 in a row, with those of the bits 14 further. Returns
    /// the magnitude less one.
    fn magnitude(&mut self, bins: &mut [Bin], first: usize, second: usize) -> Result<u32> {
        let mut bound = 1u32;
        let mut at = first;
        while self.decide(&mut bins[at]) {
            bound <<= 1;
            // 2^15 is the largest bound there is a bin for.
            if bound == 1 << 15 {
                return Err(Error::Malformed("arithmetic-coded magnitude above 15 bits"));
            }
            at = if bound == 2 { second } else { at + 1 };
        }
        let mut size = bound;
        // None of the bits of 1 is coded, and only one bin has the others.
        let bits = at + 14;
        let mut mask = bound >> 1;
        while mask != 0 {
            if self.decide(&mut bins[bits]) {
                size |= mask;
            }
            mask >>= 1;
        }
        Ok(size)
    }
}

/// How a difference is classified for the contexts of the next ones: zero,
/// small positive, small negative, large positive or large negative, by the
/// bounds `L` and `U` (F.1.4.4.1.2).
pub(crate) fn classify(difference: i32, (lower, upper): (u8, u8)) -> usize {
    let size = difference.unsigned_abs();
    if size <= (1u32 << lower) >> 1 {
        0
    } else {
        1 + usize::from(difference < 0) + 2 * usize::from(size > 1 << upper)
    }
}

/// Decodes a difference (Figure F.19 and after): `context` is the first of four
/// bins for its first decisions, `magnitude` the first of 29 for its size.
pub(crate) fn difference(
    decoder: &mut Decoder,
    bins: &mut [Bin],
    context: usize,
    magnitude: usize,
) -> Result<i32> {
    if !decoder.decide(&mut bins[context]) {
        return Ok(0);
    }
    let negative = decoder.decide(&mut bins[context + 1]);
    let size = match decoder.decide(&mut bins[context + 2 + usize::from(negative)]) {
        false => 0,
        true => decoder.magnitude(bins, magnitude, magnitude + 1)?,
    };
    let value = size as i32 + 1;
    Ok(if negative { -value } else { value })
}

/// The statistics areas of the DCT processes, by table number: Table F.4 and
/// Table F.5 or G.2.
pub(crate) struct Statistics {
    dc: [[Bin; 49]; 4],
    pub ac: [[Bin; AC_BINS]; 4],
}

impl Default for Statistics {
    fn default() -> Statistics {
        Statistics {
            dc: [[Bin::default(); 49]; 4],
            ac: [[Bin::default(); AC_BINS]; 4],
        }
    }
}

impl Statistics {
    /// The next DC value of a component with this table and these bounds.
    /// `last` has the one before, modulo 2^16, and its difference.
    pub fn dc(
        &mut self,
        decoder: &mut Decoder,
        table: usize,
        bounds: (u8, u8),
        last: &mut (i32, i32),
    ) -> Result<i32> {
        let context = 4 * classify(last.1, bounds);
        let difference = difference(decoder, &mut self.dc[table], context, 20)?;
        *last = (i32::from((last.0 + difference) as i16), difference);
        Ok(last.0)
    }
}

/// Bins of Table F.5: three for each `K` from 1, and two sets of 28 for sizes.
pub(crate) const AC_BINS: usize = 245;

/// Decodes the coefficients `first..=last` of a block (Figure F.20) in zig-zag
/// order, and hands over each that is not zero. `kx` separates the two sets of
/// bins for the sizes.
pub(crate) fn coefficients(
    decoder: &mut Decoder,
    bins: &mut [Bin; AC_BINS],
    (first, last): (usize, usize),
    kx: u8,
    mut put: impl FnMut(usize, i32),
) -> Result<()> {
    let mut k = first;
    while k <= last {
        if decoder.decide(&mut bins[3 * (k - 1)]) {
            return Ok(());
        }
        while !decoder.decide(&mut bins[3 * (k - 1) + 1]) {
            k += 1;
            if k > last {
                return Err(Error::Malformed("AC coefficient index beyond the band"));
            }
        }
        let negative = decoder.decide_evenly();
        // One bin serves both `Sz < 1` and `Sz < 2`.
        let at = 3 * (k - 1) + 2;
        let size = match decoder.decide(&mut bins[at]) {
            false => 0,
            true => {
                let second = if k <= usize::from(kx) { 189 } else { 217 };
                decoder.magnitude(bins, at, second)?
            }
        };
        let value = size as i32 + 1;
        put(k, if negative { -value } else { value });
        k += 1;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The encoder of D.1, with a code register of any length.
    pub struct Encoder {
        interval: u32,
        code: u64,
        /// Bits of `code` above the 16 that the interval is added to.
        ready: u32,
        bytes: Vec<u8>,
    }

    impl Encoder {
        pub fn new() -> Encoder {
            Encoder { interval: 0x10000, code: 0, ready: 0, bytes: Vec::new() }
        }

        /// `bin` is an index into Table D.3 and the more probable symbol.
        pub fn encode(&mut self, bin: &mut (usize, bool), symbol: bool) {
            let (qe, lps, mps, switch) = ESTIMATES[bin.0];
            let qe = u32::from(qe);
            self.interval -= qe;
            let likely = symbol == bin.1;
            if likely && self.interval >= 0x8000 {
                return;
            }
            // Figures D.3 and D.4: the larger part is that of the more probable
            // symbol, and the lower one unless it is the smaller.
            if likely == (self.interval < qe) {
                self.code += u64::from(self.interval);
                self.interval = qe;
            }
            if likely {
                bin.0 = mps.into();
            } else {
                *bin = (lps.into(), bin.1 ^ (switch == 1));
            }
            while self.interval < 0x8000 {
                self.interval <<= 1;
                self.shift();
            }
        }

        fn shift(&mut self) {
            self.code <<= 1;
            self.ready += 1;
            if self.ready == 8 {
                self.ready = 0;
                if self.code >> 24 != 0 {
                    let last = self.bytes.iter().rposition(|&byte| byte != 0xFF).unwrap();
                    self.bytes[last] += 1;
                    self.bytes[last + 1..].fill(0);
                }
                self.bytes.push((self.code >> 16) as u8);
                self.code &= 0xFFFF;
            }
        }

        /// The bytes of the segment, stuffed (D.1.6) and without the zeros at
        /// the end (D.1.8).
        pub fn finish(mut self) -> Vec<u8> {
            // The number in the interval that has the most zeros at its end.
            let top = self.code + u64::from(self.interval) - 1;
            self.code = match top & !0xFFFF {
                value if value >= self.code => value,
                _ => top & !0x7FFF,
            };
            for _ in 0..24 {
                self.shift();
            }
            while self.bytes.last() == Some(&0) {
                self.bytes.pop();
            }
            self.bytes.iter().flat_map(|&byte| [byte, 0].into_iter().take(1 + usize::from(byte == 0xFF))).collect()
        }
    }

    /// F.1.4.4.1.2, by the words of the specification: 0, +S, -S, +L, -L.
    pub fn classify(difference: i32, (lower, upper): (u8, u8)) -> usize {
        let small = if lower == 0 { 0 } else { 1 << (lower - 1) };
        match difference {
            value if -small <= value && value <= small => 0,
            value if 0 < value && value <= 1 << upper => 1,
            value if 0 > value && value >= -(1 << upper) => 2,
            value if value > 0 => 3,
            _ => 4,
        }
    }

    /// Figures F.4 to F.9. `s0` is the context, `x1` the bin of that name.
    pub fn encode_difference(
        encoder: &mut Encoder,
        bins: &mut [(usize, bool)],
        s0: usize,
        x1: usize,
        value: i32,
    ) {
        encoder.encode(&mut bins[s0], value != 0);
        if value == 0 {
            return;
        }
        encoder.encode(&mut bins[s0 + 1], value < 0);
        let size = value.unsigned_abs() - 1;
        let sign = s0 + 2 + usize::from(value < 0);
        encoder.encode(&mut bins[sign], size >= 1);
        if size == 0 {
            return;
        }
        encode_size(encoder, bins, x1, x1 + 1, size);
    }

    /// The category of `size`, which is not zero, and its bits after the first.
    /// `x2` is the bin of that name, and those after it follow.
    fn encode_size(encoder: &mut Encoder, bins: &mut [(usize, bool)], x1: usize, x2: usize, size: u32) {
        // 2^(n - 1) <= size < 2^n.
        let category = (32 - size.leading_zeros()) as usize;
        let bin = |n: usize| if n == 1 { x1 } else { x2 + n - 2 };
        for n in 1..=category {
            encoder.encode(&mut bins[bin(n)], n < category);
        }
        for bit in (0..category - 1).rev() {
            encoder.encode(&mut bins[bin(category) + 14], size >> bit & 1 == 1);
        }
    }

    /// Figures F.10 to F.12: the coefficients 1 to 63 in zig-zag order.
    pub fn encode_coefficients(encoder: &mut Encoder, bins: &mut [(usize, bool); 245], kx: usize, block: &[i32; 64]) {
        let last = (1..64).rev().find(|&k| block[k] != 0).unwrap_or(0);
        let mut k = 1;
        while k < 64 {
            let se = 3 * (k - 1);
            encoder.encode(&mut bins[se], k > last);
            if k > last {
                return;
            }
            while block[k] == 0 {
                encoder.encode(&mut bins[3 * (k - 1) + 1], false);
                k += 1;
            }
            let s0 = 3 * (k - 1) + 1;
            encoder.encode(&mut bins[s0], true);
            encoder.encode(&mut (0, false), block[k] < 0);
            let size = block[k].unsigned_abs() - 1;
            encoder.encode(&mut bins[s0 + 1], size >= 1);
            if size >= 1 {
                encode_size(encoder, bins, s0 + 1, if k <= kx { 189 } else { 217 }, size);
            }
            k += 1;
        }
    }

    /// K.4.1: 256 decisions in one context, and their code.
    #[test]
    fn the_test_sequence_of_annex_k() {
        let decisions: [u32; 8] = [
            0x0002_0051, 0x0000_00C0, 0x0352_872A, 0xAAAA_AAAA, 0x82C0_2000, 0xFCD7_9EF6, 0x74EA_ABF7, 0x697E_E74C,
        ];
        let decisions = || decisions.iter().flat_map(|word| (0..32).rev().map(move |bit| word >> bit & 1 == 1));
        let code: [u8; 30] = [
            0x65, 0x5B, 0x51, 0x44, 0xF7, 0x96, 0x9D, 0x51, 0x78, 0x55, 0xBF, 0xFF, 0x00, 0xFC, 0x51, 0x84, 0xC7,
            0xCE, 0xF9, 0x39, 0x00, 0x28, 0x7D, 0x46, 0x70, 0x8E, 0xCB, 0xC0, 0xF6, 0xFF,
        ];
        let mut encoder = Encoder::new();
        let mut bin = (0, false);
        decisions().for_each(|decision| encoder.encode(&mut bin, decision));
        // The last byte is followed by a marker there, so that its FF is that.
        assert_eq!(encoder.finish(), code[..29]);

        let plain: Vec<u8> = (0..29).filter(|&n| n == 0 || (code[n - 1], code[n]) != (0xFF, 0)).map(|n| code[n]).collect();
        let mut decoder = Decoder::new(&plain);
        let mut bin = Bin::default();
        for (n, decision) in decisions().enumerate() {
            assert_eq!(decoder.decide(&mut bin), decision, "decision {n}");
        }
        assert!(decoder.is_plausible(0));
    }
}
