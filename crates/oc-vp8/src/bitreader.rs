//! Least-significant-bit-first reader for the uncompressed frame header
//! (frame tag is handled separately; this reads the keyframe magic
//! successor fields: dimensions, scale, colour space, clamp type).

pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize, // byte position
    bits: u32,  // bits remaining in `acc`
    acc: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            pos: 0,
            bits: 0,
            acc: 0,
        }
    }

    pub fn read_bits(&mut self, n: u32) -> u32 {
        while self.bits < n {
            let b = if self.pos < self.data.len() {
                self.data[self.pos] as u32
            } else {
                0
            };
            self.pos += 1;
            self.acc |= b << self.bits;
            self.bits += 8;
        }
        let mask = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        let v = self.acc & mask;
        self.acc >>= n;
        self.bits -= n;
        v
    }

    /// Byte position of the next unread bit (rounded up): where the
    /// bool-coded first partition begins after the uncompressed header.
    pub fn byte_pos(&self) -> usize {
        if self.bits == 0 {
            self.pos
        } else {
            self.pos - 1 + 1 // current partial byte still counts as consumed header byte
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_lsb_first() {
        // 64x64 keyframe dimensions: 14-bit dim + 2-bit scale, twice.
        let mut r = BitReader::new(&[0x40, 0x00, 0x40, 0x00, 0x00]);
        assert_eq!(r.read_bits(14), 64);
        assert_eq!(r.read_bits(2), 0);
        assert_eq!(r.read_bits(14), 64);
        assert_eq!(r.read_bits(2), 0);
        assert_eq!(r.read_bits(1), 0); // colour space
        assert_eq!(r.read_bits(1), 0); // clamp type
    }
}
