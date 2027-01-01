//! The range decoder (RFC 6716, section 4.1).

/// Reads symbols from the start of a frame, and raw bits from its end.
pub struct RangeDecoder<'a> {
    data: &'a [u8],
    /// The next byte for symbols.
    front: usize,
    /// The last byte read, whose lowest bit belongs to the next one.
    carry: u32,
    value: u32,
    range: u32,
    /// Raw bits that were read and not used.
    window: u64,
    in_window: u32,
    /// Bytes read from the end.
    back: usize,
    /// `nbits_total` of section 4.1.6.
    bits_read: u32,
    corrupt: bool,
}

/// Ranges are larger than this after each symbol.
const SMALLEST: u32 = 1 << 23;

fn bit_length(value: u32) -> u32 {
    32 - value.leading_zeros()
}

impl<'a> RangeDecoder<'a> {
    pub fn new(data: &'a [u8]) -> RangeDecoder<'a> {
        let first = data.first().copied().unwrap_or(0) as u32;
        let mut decoder = RangeDecoder {
            data,
            front: 1,
            carry: first,
            value: 127 - (first >> 1),
            range: 128,
            window: 0,
            in_window: 0,
            back: 0,
            bits_read: 9,
            corrupt: false,
        };
        decoder.normalize();
        decoder
    }

    /// Without the last bytes of the frame, which are for something else.
    pub fn shorten(&mut self, bytes: usize) {
        self.data = &self.data[..self.data.len() - bytes];
    }

    pub fn range(&self) -> u32 {
        self.range
    }

    /// Whether there was a number that cannot be.
    pub fn is_corrupt(&self) -> bool {
        self.corrupt
    }

    /// The size of the frame in bits.
    pub fn size(&self) -> i32 {
        self.data.len() as i32 * 8
    }

    /// The bits used so far, rounded up (section 4.1.6.1).
    pub fn used(&self) -> i32 {
        self.bits_read as i32 - bit_length(self.range) as i32
    }

    /// The bits that are left.
    pub fn left(&self) -> i32 {
        self.size() - self.used()
    }

    /// The bits used so far in eighths, rounded up (section 4.1.6.2).
    pub fn used_eighths(&self) -> i32 {
        let mut log = bit_length(self.range);
        let mut r = self.range >> (log - 16);
        for _ in 0..3 {
            r = (r * r) >> 15;
            let bit = r >> 16;
            log = 2 * log + bit;
            r >>= bit;
        }
        (self.bits_read * 8) as i32 - log as i32
    }

    /// Takes all the bits that are left as used.
    pub fn use_all(&mut self) {
        self.bits_read = (self.bits_read as i32 + self.left()) as u32;
    }

    #[inline]
    fn normalize(&mut self) {
        while self.range <= SMALLEST {
            let byte = self.data.get(self.front).copied().unwrap_or(0) as u32;
            self.front += 1;
            let symbol = ((self.carry << 8 | byte) >> 1) & 0xFF;
            self.carry = byte;
            self.range <<= 8;
            self.value = ((self.value << 8) + (255 - symbol)) & 0x7FFF_FFFF;
            self.bits_read += 8;
        }
    }

    /// Section 4.1.2: which of `total` numbers comes next, before [`Self::take`].
    #[inline]
    pub fn peek(&self, total: u32) -> u32 {
        total - (self.value / (self.range / total) + 1).min(total)
    }

    /// Takes the symbol that has the numbers `low..high` of `total`.
    #[inline]
    pub fn take(&mut self, low: u32, high: u32, total: u32) {
        let step = self.range / total;
        let above = step * (total - high);
        self.value -= above;
        self.range = if low > 0 {
            step * (high - low)
        } else {
            self.range - above
        };
        self.normalize();
    }

    /// A symbol with a distribution in units of `1 / (1 << bits)`.
    #[inline]
    pub fn symbol_of(&mut self, distribution: &[u8], bits: u32) -> usize {
        let step = self.range >> bits;
        let mut above = 1u32 << bits;
        let mut top = self.range;
        for (index, &frequency) in distribution.iter().enumerate() {
            if frequency == 0 {
                // What a division leaves over belongs to the first that is possible.
                continue;
            }
            above -= u32::from(frequency);
            let bottom = step * above;
            if self.value >= bottom {
                self.value -= bottom;
                self.range = top - bottom;
                self.normalize();
                return index;
            }
            top = bottom;
        }
        unreachable!("a distribution has the sum 1")
    }

    /// A symbol with a distribution in 256ths.
    #[inline]
    pub fn symbol(&mut self, distribution: &[u8]) -> usize {
        self.symbol_of(distribution, 8)
    }

    /// A bit that is set once in `1 << log` times.
    #[inline]
    pub fn bit(&mut self, log: u32) -> bool {
        let part = self.range >> log;
        let set = self.value < part;
        if set {
            self.range = part;
        } else {
            self.value -= part;
            self.range -= part;
        }
        self.normalize();
        set
    }

    /// Up to 25 raw bits (section 4.1.4).
    #[inline]
    pub fn raw(&mut self, count: u32) -> u32 {
        while self.in_window < count {
            self.back += 1;
            let at = self.data.len().checked_sub(self.back);
            let byte = at.map_or(0, |at| self.data[at]);
            self.window |= u64::from(byte) << self.in_window;
            self.in_window += 8;
        }
        let value = self.window as u32 & ((1 << count) - 1);
        self.window >>= count;
        self.in_window -= count;
        self.bits_read += count;
        value
    }

    /// One of `total` numbers that are all as likely (section 4.1.5).
    pub fn uniform(&mut self, total: u32) -> u32 {
        let bits = bit_length(total - 1);
        if bits <= 8 {
            let value = self.peek(total);
            self.take(value, value + 1, total);
            return value;
        }
        let low_bits = bits - 8;
        let highs = ((total - 1) >> low_bits) + 1;
        let high = self.peek(highs);
        self.take(high, high + 1, highs);
        let value = high << low_bits | self.raw(low_bits);
        self.corrupt |= value >= total;
        value.min(total - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_decoder_has_used_one_bit() {
        for data in [&[][..], &[0], &[0xFF; 20]] {
            let decoder = RangeDecoder::new(data);
            assert_eq!(decoder.used(), 1);
            assert_eq!(decoder.used_eighths(), 8);
            assert!(decoder.range() > SMALLEST);
        }
    }

    #[test]
    fn raw_bits_come_from_the_end() {
        let mut decoder = RangeDecoder::new(&[0, 0, 0xA5, 0x3C]);
        assert_eq!(decoder.raw(4), 0xC);
        assert_eq!(decoder.raw(8), 0x53);
        assert_eq!(decoder.raw(4), 0xA);
        assert_eq!(decoder.used(), 17);
        decoder.raw(25);
        assert_eq!(decoder.raw(5), 0);
    }

    #[test]
    fn the_shortcuts_are_the_same_as_the_general_case() {
        let data: Vec<u8> = (0..200u32).map(|i| (i * i * 37 >> 3) as u8).collect();
        let (mut a, mut b) = (RangeDecoder::new(&data), RangeDecoder::new(&data));
        let distribution = [0, 3u8, 0, 60, 1, 128, 64];
        for round in 0..150 {
            let log = 1 + round % 15;
            let total = 1 << log;
            let set = b.peek(total) == total - 1;
            b.take(
                if set { total - 1 } else { 0 },
                total - !set as u32,
                total,
            );
            assert_eq!(a.bit(log), set);

            let number = b.peek(256);
            let mut low = 0;
            let found = distribution.iter().position(|&frequency| {
                low += u32::from(frequency);
                number < low
            });
            let found = found.unwrap();
            b.take(low - u32::from(distribution[found]), low, 256);
            assert_eq!(a.symbol(&distribution), found);
            assert_eq!((a.value, a.range), (b.value, b.range));
            assert_eq!(a.used(), (a.used_eighths() + 7) / 8);
        }
    }
}
