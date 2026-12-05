//! A big-endian bit reader over a byte slice, with an explicit bit position.
//!
//! Layer III reads side information from the frame header area and main data
//! from the bit reservoir, so the same buffer is often read at a bit offset
//! that is not a byte boundary.

#[derive(Clone, Debug)]
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Next bit to read, counted from the start of `data`.
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0 }
    }

    /// A reader that starts `bits` into `data`.
    pub fn at(data: &'a [u8], bits: usize) -> Self {
        BitReader { data, pos: bits }
    }

    pub fn bit_pos(&self) -> usize {
        self.pos
    }

    pub fn set_bit_pos(&mut self, bits: usize) {
        self.pos = bits;
    }

    pub fn bits_left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.pos)
    }

    /// Read `n` bits, most significant first. `None` when the buffer ends
    /// first; callers treat that as a truncated frame.
    pub fn read(&mut self, n: u32) -> Option<u32> {
        debug_assert!(n <= 32);
        if n == 0 {
            return Some(0);
        }
        if self.pos + n as usize > self.data.len() * 8 {
            return None;
        }
        let mut value = 0u32;
        let mut left = n;
        while left > 0 {
            let byte = self.data[self.pos >> 3];
            let offset = (self.pos & 7) as u32;
            let available = 8 - offset;
            let take = available.min(left);
            let shift = available - take;
            let mask = (1u32 << take) - 1;
            value = (value << take) | ((byte as u32 >> shift) & mask);
            self.pos += take as usize;
            left -= take;
        }
        Some(value)
    }

    pub fn read_bool(&mut self) -> Option<bool> {
        self.read(1).map(|bit| bit != 0)
    }

    pub fn skip(&mut self, n: usize) -> Option<()> {
        if self.pos + n > self.data.len() * 8 {
            return None;
        }
        self.pos += n;
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_across_byte_boundaries() {
        let data = [0b1011_0011, 0b1100_1010];
        let mut reader = BitReader::new(&data);
        assert_eq!(reader.read(4), Some(0b1011));
        assert_eq!(reader.read(6), Some(0b001111));
        assert_eq!(reader.read(6), Some(0b001010));
        assert_eq!(reader.read(1), None);
    }

    #[test]
    fn reads_from_a_bit_offset() {
        let data = [0b0000_0001, 0b1000_0000];
        let mut reader = BitReader::at(&data, 7);
        assert_eq!(reader.read(2), Some(0b11));
        assert_eq!(reader.bits_left(), 7);
    }

    #[test]
    fn reads_wide_fields() {
        let data = [0x12, 0x34, 0x56, 0x78];
        let mut reader = BitReader::new(&data);
        assert_eq!(reader.read(16), Some(0x1234));
        assert_eq!(reader.read(16), Some(0x5678));
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;

    #[test]
    fn reads_the_real_frame_prefix() {
        let data = [0x00u8, 0x00, 0x61, 0x7d, 0x65, 0x4c, 0x20, 0x93, 0x0e, 0x50];
        let mut reader = BitReader::at(&data, 42);
        assert_eq!(reader.read(4), Some(3));
        assert_eq!(reader.read(6), Some(2));
        assert_eq!(reader.read(1), Some(0));
        assert_eq!(reader.read(6), Some(4));
        assert_eq!(reader.read(1), Some(1));
    }
}
