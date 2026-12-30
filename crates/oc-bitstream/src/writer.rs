//! MSB-first bit writer with Exp-Golomb codes: the inverse of the reader.

/// Collects syntax elements into bytes, most significant bit first.
#[derive(Debug, Clone, Default)]
pub struct BitWriter {
    bytes: Vec<u8>,
    /// Bits used in the last byte, 1 to 8; 0 only while `bytes` is empty.
    used: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bits written so far.
    pub fn bit_len(&self) -> usize {
        match self.bytes.len() {
            0 => 0,
            n => (n - 1) * 8 + self.used as usize,
        }
    }

    pub fn is_byte_aligned(&self) -> bool {
        self.bit_len() % 8 == 0
    }

    pub fn flag(&mut self, value: bool) {
        if self.is_byte_aligned() {
            self.bytes.push(0);
            self.used = 0;
        }
        if value {
            *self.bytes.last_mut().expect("a byte was just ensured") |= 0x80 >> self.used;
        }
        self.used += 1;
    }

    /// `u(n)`: the low `n` bits of `value`, n up to 32.
    pub fn u(&mut self, value: u32, n: u32) {
        for k in (0..n).rev() {
            self.flag(value >> k & 1 != 0);
        }
    }

    /// `ue(v)`: unsigned Exp-Golomb code, for values below `u32::MAX`.
    pub fn ue(&mut self, value: u32) {
        let code = value + 1;
        let zeros = 31 - code.leading_zeros();
        self.u(0, zeros);
        self.u(code, zeros + 1);
    }

    /// `se(v)`: signed Exp-Golomb code, for values above `i32::MIN`.
    pub fn se(&mut self, value: i32) {
        let magnitude = value.unsigned_abs();
        self.ue(if value > 0 {
            2 * magnitude - 1
        } else {
            2 * magnitude
        });
    }

    /// `rbsp_trailing_bits()`, and equally `byte_alignment()`: a set bit,
    /// then zeros to the byte boundary.
    pub fn trailing(&mut self) {
        self.flag(true);
        while !self.is_byte_aligned() {
            self.flag(false);
        }
    }

    /// The finished RBSP: the bits written, then `rbsp_trailing_bits()`.
    pub fn finish_rbsp(mut self) -> Vec<u8> {
        self.trailing();
        self.into_bytes()
    }

    /// The bytes written, the last one padded with zeros.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_bits_msb_first_and_pads_with_zeros() {
        let mut w = BitWriter::new();
        assert_eq!(w.bit_len(), 0);
        w.u(0b101, 3);
        w.u(0x1ff, 9);
        assert_eq!(w.bit_len(), 12);
        assert_eq!(w.clone().into_bytes(), vec![0b1011_1111, 0b1111_0000]);
        w.trailing();
        assert_eq!(w.bit_len(), 16);
        assert_eq!(w.finish_rbsp(), vec![0b1011_1111, 0b1111_1000, 0x80]);
    }

    #[test]
    fn exp_golomb_codes_match_table_9_2() {
        let mut w = BitWriter::new();
        // 1, 010, 011, 00100: codeNum 0 to 3.
        (0..4).for_each(|v| w.ue(v));
        assert_eq!(w.into_bytes(), vec![0b1010_0110, 0b0100_0000]);
        let (mut a, mut b) = (BitWriter::new(), BitWriter::new());
        [0, 1, -1, 2, -2].iter().for_each(|&v| a.se(v));
        (0..5).for_each(|v| b.ue(v));
        assert_eq!(a.into_bytes(), b.into_bytes());
    }
}
