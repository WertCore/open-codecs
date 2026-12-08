//! Bit-level readers: the plain MSB-first `f(n)` reader of section 9.1 and
//! the boolean arithmetic decoder of section 9.2.
//!
//! The uncompressed header and the partition sizes are read with `f(n)`;
//! everything else in a VP9 frame goes through the boolean decoder. Both
//! readers are corrupt-stream safe: they return errors (or, for boolean
//! renormalisation past the partition end, zero bits as the spec's process
//! prescribes) instead of panicking.

use crate::error::{Error, Result};

/// MSB-first plain bit reader (`f(n)` syntax elements).
#[derive(Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Bits consumed so far.
    pub pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0 }
    }

    /// Current bit position.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Read one bit, most significant bit of each byte first.
    pub fn bit(&mut self) -> Result<u32> {
        let byte = self.pos / 8;
        if byte >= self.data.len() {
            return Err(Error::UnexpectedEof);
        }
        let bit = (self.data[byte] >> (7 - (self.pos % 8))) & 1;
        self.pos += 1;
        Ok(bit as u32)
    }

    /// `f(n)`: read `n` bits as an unsigned number, high bit first.
    pub fn bits(&mut self, n: u32) -> Result<u32> {
        let mut value = 0u32;
        for _ in 0..n {
            value = (value << 1) | self.bit()?;
        }
        Ok(value)
    }

    /// `s(n)`: read `n` bits, then a sign bit (`sign ? -value : value`).
    pub fn signed(&mut self, n: u32) -> Result<i32> {
        let value = self.bits(n)? as i32;
        let sign = self.bit()?;
        Ok(if sign != 0 { -value } else { value })
    }

    /// Skip the zero padding bits that byte-align the stream (the
    /// `trailing_bits` syntax), requiring them to be zero.
    pub fn byte_align(&mut self) -> Result<()> {
        while self.pos % 8 != 0 {
            if self.bit()? != 0 {
                return Err(Error::Invalid("trailing bits are not zero"));
            }
        }
        Ok(())
    }

    /// Byte position of the next unread byte (after `byte_align`).
    pub fn byte_position(&self) -> usize {
        self.pos / 8
    }
}

/// Boolean arithmetic decoder over one data partition (section 9.2).
#[derive(Clone)]
pub struct BoolDecoder<'a> {
    data: &'a [u8],
    /// Bits consumed so far, counting the initial byte.
    pos: usize,
    value: u32,
    range: u32,
    max_bits: u32,
    /// Count of renormalisation bits read past the partition end
    /// (should stay zero on conforming streams); diagnostic only.
    pub exhausted_reads: u32,
    /// Next byte to load into `cur` (the initial byte is the seed value).
    idx: usize,
    /// Byte currently being consumed, MSB first.
    cur: u32,
    /// Bits remaining in `cur`.
    left: u32,
}

impl<'a> BoolDecoder<'a> {
    /// `init_bool(sz)`: seed from the first byte, range 255, then read the
    /// marker bit (probability 128), which must be 0.
    pub fn new(data: &'a [u8]) -> Result<Self> {
        if data.is_empty() {
            return Err(Error::Invalid("bool decoder initialized with zero bytes"));
        }
        let mut dec = BoolDecoder {
            data,
            pos: 8,
            value: data[0] as u32,
            range: 255,
            max_bits: 8 * (data.len() as u32) - 8,
            exhausted_reads: 0,
            idx: 1,
            cur: 0,
            left: 0,
        };
        if dec.read_bool(128)? != 0 {
            return Err(Error::Invalid("bool decoder marker bit is not zero"));
        }
        Ok(dec)
    }

    #[inline]
    fn read_bit(&mut self) -> u32 {
        if self.max_bits == 0 {
            self.exhausted_reads += 1;
            return 0;
        }
        self.max_bits -= 1;
        self.pos += 1;
        if self.left == 0 {
            self.cur = self.data[self.idx] as u32;
            self.idx += 1;
            self.left = 8;
        }
        self.left -= 1;
        (self.cur >> self.left) & 1
    }

    /// `read_bool(p)`: decode one bool with probability `p`/256 of being 0.
    #[inline]
    pub fn read_bool(&mut self, p: u32) -> Result<u32> {
        let split = 1 + (((self.range - 1) * p) >> 8);
        let bool_bit = if self.value < split {
            self.range = split;
            0
        } else {
            self.range -= split;
            self.value -= split;
            1
        };
        while self.range < 128 {
            let new_bit = self.read_bit();
            self.range <<= 1;
            self.value = (self.value << 1) + new_bit;
        }
        Ok(bool_bit)
    }

    /// `read_literal(n)`: `n` literal bits, each at probability 128.
    pub fn read_literal(&mut self, n: u32) -> Result<u32> {
        let mut value = 0u32;
        for _ in 0..n {
            value = (value << 1) | self.read_bool(128)?;
        }
        Ok(value)
    }

    /// `exit_bool()`: consume the padding bits (must all be zero) so the
    /// position lands on the partition's final byte boundary.
    pub fn exit(&mut self) -> Result<()> {
        let mut remaining = self.max_bits;
        while remaining > 0 {
            if self.read_bit() != 0 {
                return Err(Error::Invalid("bool decoder padding is not zero"));
            }
            remaining -= 1;
        }
        Ok(())
    }

    /// Bits consumed so far, including the initial byte.
    pub fn position(&self) -> usize {
        self.pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f_reads_msb_first() {
        let mut r = BitReader::new(&[0b1011_0010, 0b0000_1100]);
        assert_eq!(r.bits(4).unwrap(), 0b1011);
        assert_eq!(r.bits(4).unwrap(), 0b0010);
        assert_eq!(r.position(), 8);
        assert_eq!(r.bit().unwrap(), 0);
        // Next four bits are 0001, sign bit 1: s(4) = -1.
        assert_eq!(r.signed(4).unwrap(), -1);
        assert_eq!(r.byte_align().unwrap(), ());
    }

    #[test]
    fn f_reader_reports_eof() {
        let mut r = BitReader::new(&[0xff]);
        assert!(r.bits(9).is_err());
    }

    #[test]
    fn bool_decoder_marker_and_renormalisation() {
        // value = 0x00; marker (p=128): split = 1 + (254*128>>8) = 128,
        // value < split so the bit is 0 and range becomes 128 (no renorm).
        let mut dec = BoolDecoder::new(&[0x00, 0x80, 0x00]).unwrap();
        assert_eq!(dec.range, 128);
        assert_eq!(dec.value, 0);
        // read_bool(255): split = 1 + (127*255>>8) = 127, value 0 -> 0,
        // range 127 < 128 so renormalise: next bit is 1 (0x80 MSB),
        // range = 254, value = 1.
        assert_eq!(dec.read_bool(255).unwrap(), 0);
        assert_eq!(dec.range, 254);
        assert_eq!(dec.value, 1);
    }

    #[test]
    fn bool_decoder_rejects_nonzero_marker() {
        // value = 0xff >= split 128 with range 255 -> marker reads 1.
        assert!(BoolDecoder::new(&[0xff, 0xff]).is_err());
    }

    #[test]
    fn bool_decoder_literal_round_trip_shape() {
        // With an all-zero partition every literal bit decodes as 0 and
        // the range stays in [128, 255]; exit() finds zero padding.
        let mut dec = BoolDecoder::new(&[0x00, 0x00, 0x00, 0x00]).unwrap();
        assert_eq!(dec.read_literal(8).unwrap(), 0);
        assert!(dec.range >= 128 && dec.range <= 255);
        assert_eq!(dec.exit(), Ok(()));
    }
}
