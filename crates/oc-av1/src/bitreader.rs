//! MSB-first bit reader for the AV1 syntax elements described with `f(n)`,
//! `uvlc()`, `le(n)`, `leb128()`, `su(n)` and `ns(n)`.

use crate::constants::floor_log2;
use crate::error::{Error, Result};

#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Bitstream position indicator (`get_position()`), in bits.
    pub fn position(&self) -> usize {
        self.bit_pos
    }

    pub fn set_position(&mut self, bit_pos: usize) {
        self.bit_pos = bit_pos;
    }

    pub fn len_bits(&self) -> usize {
        self.data.len() * 8
    }

    pub fn bits_left(&self) -> usize {
        self.len_bits().saturating_sub(self.bit_pos)
    }

    pub fn is_byte_aligned(&self) -> bool {
        self.bit_pos & 7 == 0
    }

    /// `read_bit()`: one bit, most significant bit of the byte first.
    pub fn bit(&mut self) -> Result<u32> {
        if self.bit_pos >= self.len_bits() {
            return Err(Error::UnexpectedEof);
        }
        let byte = self.data[self.bit_pos >> 3];
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(((byte >> shift) & 1) as u32)
    }

    pub fn flag(&mut self) -> Result<bool> {
        Ok(self.bit()? != 0)
    }

    /// `f(n)`.
    pub fn u(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 || self.bits_left() < n as usize {
            return Err(Error::UnexpectedEof);
        }
        let mut value = 0u32;
        for _ in 0..n {
            value = (value << 1) | self.bit()?;
        }
        Ok(value)
    }

    /// `f(n)` for n up to 64 bits.
    pub fn u64(&mut self, n: u32) -> Result<u64> {
        if n <= 32 {
            return Ok(self.u(n)? as u64);
        }
        let hi = self.u(n - 32)? as u64;
        let lo = self.u(32)? as u64;
        Ok((hi << 32) | lo)
    }

    pub fn skip(&mut self, n: usize) -> Result<()> {
        if self.bits_left() < n {
            return Err(Error::UnexpectedEof);
        }
        self.bit_pos += n;
        Ok(())
    }

    /// `uvlc()`.
    pub fn uvlc(&mut self) -> Result<u32> {
        let mut leading_zeros = 0u32;
        loop {
            let done = self.bit()?;
            if done == 1 {
                break;
            }
            leading_zeros += 1;
            if leading_zeros >= 32 {
                return Ok(u32::MAX);
            }
        }
        if leading_zeros == 0 {
            return Ok(0);
        }
        let value = self.u(leading_zeros)?;
        Ok(value.wrapping_add((1u32 << leading_zeros) - 1))
    }

    /// `le(n)`: little-endian n-byte number.
    pub fn le(&mut self, n: usize) -> Result<u64> {
        let mut value = 0u64;
        for i in 0..n {
            let byte = self.u(8)? as u64;
            value += byte << (i * 8);
        }
        Ok(value)
    }

    /// `su(n)`: n-bit unsigned reinterpreted as a two's complement integer.
    pub fn su(&mut self, n: u32) -> Result<i32> {
        let value = self.u(n)?;
        let sign_mask = 1u32 << (n - 1);
        if value & sign_mask != 0 {
            Ok(value as i32 - (2 * sign_mask) as i32)
        } else {
            Ok(value as i32)
        }
    }

    /// `ns(n)`: unsigned value in 0..n-1 using the non-symmetric encoding.
    pub fn ns(&mut self, n: u32) -> Result<u32> {
        if n <= 1 {
            return Ok(0);
        }
        let w = floor_log2(n) + 1;
        let m = (1u32 << w) - n;
        let v = self.u(w - 1)?;
        if v < m {
            return Ok(v);
        }
        let extra = self.bit()?;
        Ok((v << 1) - m + extra)
    }

    /// `decode_subexp(numSyms)` (section 5.11.45, raw-bit variant).
    pub fn subexp(&mut self, num_syms: u32) -> Result<u32> {
        let (mut i, mut mk) = (0u32, 0u32);
        let k = 3u32;
        loop {
            let b2 = if i != 0 { k + i - 1 } else { k };
            let a = 1u32 << b2;
            if num_syms <= mk + 3 * a {
                return Ok(self.ns(num_syms - mk)? + mk);
            }
            if self.bit()? != 0 {
                i += 1;
                mk += a;
            } else {
                return Ok(self.u(b2)? + mk);
            }
        }
    }

    /// `byte_alignment()`: consume zero bits until the next byte boundary.
    pub fn byte_align(&mut self) -> Result<()> {
        while self.bit_pos & 7 != 0 {
            let _ = self.bit()?;
        }
        Ok(())
    }
}

/// `leb128()` over a byte slice, returning `(value, bytes_consumed)`.
pub fn leb128(data: &[u8], pos: usize) -> Result<(u32, usize)> {
    let mut value = 0u64;
    for i in 0..8 {
        let byte = *data.get(pos + i).ok_or(Error::UnexpectedEof)?;
        value |= ((byte & 0x7f) as u64) << (i * 7);
        if byte & 0x80 == 0 {
            let value =
                u32::try_from(value).map_err(|_| Error::Invalid("leb128 value exceeds 32 bits"))?;
            return Ok((value, i + 1));
        }
        if i == 7 {
            return Err(Error::Invalid("leb128 uses more than 8 bytes"));
        }
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f_n_is_msb_first() {
        let mut r = BitReader::new(&[0b1011_0010, 0b0100_0000]);
        assert_eq!(r.u(3).unwrap(), 0b101);
        assert_eq!(r.u(5).unwrap(), 0b1_0010);
        assert_eq!(r.u(8).unwrap(), 0b0100_0000);
    }

    #[test]
    fn leb128_is_limited_to_32_bits() {
        assert_eq!(leb128(&[0xe5, 0x8e, 0x26], 0), Ok((624_485, 3)));
        assert_eq!(leb128(&[0xff, 0xff, 0xff, 0xff, 0x0f], 0), Ok((u32::MAX, 5)));
        assert!(leb128(&[0xff, 0xff, 0xff, 0xff, 0x1f], 0).is_err());
        assert!(leb128(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01], 0).is_err());
        assert!(leb128(&[0x80; 9], 0).is_err());
    }

    #[test]
    fn uvlc_values() {
        // 0 -> "1"; 1 -> "010"; 2 -> "011"; 3 -> "00100"
        let mut r = BitReader::new(&[0b1010_0110, 0b0100_0000]);
        assert_eq!(r.uvlc().unwrap(), 0);
        assert_eq!(r.uvlc().unwrap(), 1);
        assert_eq!(r.uvlc().unwrap(), 2);
        assert_eq!(r.uvlc().unwrap(), 3);
    }

    #[test]
    fn ns_matches_table() {
        // ns(5): 0->00, 1->01, 2->10, 3->110, 4->111
        let mut r = BitReader::new(&[0b0001_1011, 0b0111_0000]);
        assert_eq!(r.ns(5).unwrap(), 0);
        assert_eq!(r.ns(5).unwrap(), 1);
        assert_eq!(r.ns(5).unwrap(), 2);
        assert_eq!(r.ns(5).unwrap(), 3);
        assert_eq!(r.ns(5).unwrap(), 4);
    }

    #[test]
    fn leb128_round_trip() {
        assert_eq!(leb128(&[0x00], 0).unwrap(), (0, 1));
        assert_eq!(leb128(&[0x7f], 0).unwrap(), (127, 1));
        assert_eq!(leb128(&[0x80, 0x01], 0).unwrap(), (128, 2));
        assert_eq!(leb128(&[0xe9, 0x02], 0).unwrap(), (361, 2));
    }
}
