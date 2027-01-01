//! Vorbis bitpacking (specification section 2): fields are packed
//! least-significant-bit first into successive bytes, with no alignment
//! between fields.  Reading past the end of a packet is the
//! "end-of-packet" condition of section 2.1.8: it is a normal state for
//! truncated packets, not an error, and every subsequent read fails too.

/// The specification's `ilog(x)` (section 9.2.1): the 1-based position of
/// the highest set bit, or zero for `x <= 0`.
pub fn ilog(x: i64) -> u32 {
    if x <= 0 {
        0
    } else {
        32 - (x as u32).leading_zeros()
    }
}

/// The specification's `float32_unpack(x)` (section 9.2.2): a 21-bit
/// mantissa, a sign bit and a 10-bit exponent biased by 788.
pub fn float32_unpack(x: u32) -> f64 {
    let mut mantissa = (x & 0x1fff_ff) as i64;
    if x & 0x8000_0000 != 0 {
        mantissa = -mantissa;
    }
    let exponent = ((x >> 21) & 0x3ff) as i32;
    mantissa as f64 * (2.0f64).powi(exponent - 788)
}

pub struct BitReader<'a> {
    data: &'a [u8],
    /// Bit position in the logical bitstream.
    pos: usize,
    /// Set once a read has run past the end; further reads keep failing
    /// (section 2.1.8), including zero-bit reads (section 2.1.9).
    eop: bool,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            pos: 0,
            eop: false,
        }
    }

    pub fn is_eop(&self) -> bool {
        self.eop
    }

    pub fn bits_remaining(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.pos)
    }

    /// Read `n` bits as an unsigned integer, least significant bit first.
    /// Returns `None` on end-of-packet.
    pub fn read(&mut self, n: u32) -> Option<u32> {
        if self.eop {
            return None;
        }
        if n == 0 {
            return Some(0);
        }
        if self.pos + n as usize > self.data.len() * 8 {
            self.eop = true;
            return None;
        }
        let mut value: u32 = 0;
        for i in 0..n {
            let p = self.pos + i as usize;
            let bit = (self.data[p >> 3] >> (p & 7)) & 1;
            value |= (bit as u32) << i;
        }
        self.pos += n as usize;
        Some(value)
    }

    pub fn read1(&mut self) -> Option<u32> {
        self.read(1)
    }

    /// Read `n` bits and interpret them as a signed two's-complement value.
    pub fn read_signed(&mut self, n: u32) -> Option<i64> {
        let v = self.read(n)? as i64;
        if n == 0 || n >= 64 {
            return Some(v);
        }
        let shift = 64 - n;
        Some((v << shift) >> shift)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ilog_matches_spec_examples() {
        assert_eq!(ilog(0), 0);
        assert_eq!(ilog(1), 1);
        assert_eq!(ilog(2), 2);
        assert_eq!(ilog(3), 2);
        assert_eq!(ilog(4), 3);
        assert_eq!(ilog(7), 3);
        assert_eq!(ilog(8), 4);
        assert_eq!(ilog(-5), 0);
        assert_eq!(ilog(255), 8);
        assert_eq!(ilog(256), 9);
    }

    #[test]
    fn float32_unpack_values() {
        // Zero mantissa is zero at any exponent.
        assert_eq!(float32_unpack(0), 0.0);
        // mantissa 1, exponent field 788 -> 1 * 2^0.
        let x = 788u32 << 21 | 1;
        assert_eq!(float32_unpack(x), 1.0);
        // Sign bit negates.
        let x = 0x8000_0000 | (788u32 << 21) | 1;
        assert_eq!(float32_unpack(x), -1.0);
        // mantissa 2^20, exponent 788 -> 2^20.
        let x = 788u32 << 21 | 0x10_0000;
        assert_eq!(float32_unpack(x), 1_048_576.0);
        // Exponent one higher doubles.
        let x = 789u32 << 21 | 1;
        assert_eq!(float32_unpack(x), 2.0);
    }

    #[test]
    fn reads_are_lsb_first_across_bytes() {
        // Fields 12 (4 bits), 7 (3 bits), 85 (7 bits) packed LSB-first:
        // value = 12 | 7<<4 | 85<<7 = 0x2AFC -> bytes 0xFC, 0x2A.
        let data = [0xFCu8, 0x2A];
        let mut r = BitReader::new(&data);
        assert_eq!(r.read(4), Some(12));
        assert_eq!(r.read(3), Some(7));
        assert_eq!(r.read(7), Some(85));
        assert_eq!(r.read(1), Some(0));
        assert_eq!(r.read(1), Some(0), "the sixteenth bit is still in range");
        assert_eq!(r.read(1), None, "past-the-end read is end-of-packet");
        assert_eq!(r.read(0), None, "zero-bit read after EOP also fails");
    }

    #[test]
    fn zero_bit_read_at_exact_end_succeeds() {
        let data = [0xFFu8];
        let mut r = BitReader::new(&data);
        assert_eq!(r.read(8), Some(0xFF));
        assert_eq!(r.read(0), Some(0));
        assert_eq!(r.read(1), None);
    }

    #[test]
    fn signed_read_sign_extends() {
        let data = [0b111u8];
        let mut r = BitReader::new(&data);
        assert_eq!(r.read_signed(3), Some(-1));
    }
}
