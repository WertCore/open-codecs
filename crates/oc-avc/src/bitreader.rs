//! RBSP bit reader (emulation-prevention removal, Exp-Golomb).

use crate::error::{Error, Result};

/// Removes emulation prevention bytes (0x000003) from an EBSP payload.
pub fn ebsp_to_rbsp(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut zeros = 0usize;
    for &byte in data {
        if zeros >= 2 && byte == 0x03 {
            zeros = 0;
            continue;
        }
        if byte == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
        out.push(byte);
    }
    out
}

#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    pub fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    pub fn set_bit_pos(&mut self, pos: usize) {
        self.bit_pos = pos;
    }

    pub fn len_bits(&self) -> usize {
        self.data.len() * 8
    }

    pub fn bits_left(&self) -> usize {
        self.len_bits().saturating_sub(self.bit_pos)
    }

    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    pub fn skip(&mut self, n: u32) -> Result<()> {
        if self.bits_left() < n as usize {
            return Err(Error::UnexpectedEof);
        }
        self.bit_pos += n as usize;
        Ok(())
    }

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

    pub fn ue(&mut self) -> Result<u32> {
        let mut zeros = 0u32;
        loop {
            if self.bit()? == 1 {
                break;
            }
            zeros += 1;
            if zeros > 31 {
                return Err(Error::InvalidUe);
            }
        }
        if zeros == 0 {
            return Ok(0);
        }
        let suffix = self.u(zeros)?;
        Ok(((1u32 << zeros) - 1) + suffix)
    }

    pub fn se(&mut self) -> Result<i32> {
        let value = self.ue()?;
        let magnitude = ((value as i64 + 1) / 2) as i32;
        if value & 1 == 1 {
            Ok(magnitude)
        } else {
            Ok(-magnitude)
        }
    }

    /// True if more RBSP data (beyond trailing stop bit and alignment
    /// zeros) is available.
    pub fn more_rbsp_data(&self) -> bool {
        if self.bit_pos >= self.len_bits() {
            return false;
        }
        let mut probe = self.clone();
        while let Ok(bit) = probe.bit() {
            if bit == 1 {
                let mut all_zero = true;
                while let Ok(b) = probe.bit() {
                    if b != 0 {
                        all_zero = false;
                        break;
                    }
                }
                return !(all_zero && probe.bits_left() < 8);
            }
        }
        false
    }

    /// Peek the next `n` (<= 25) bits without consuming (zeros past end).
    pub fn peek_bits(&self, n: u32) -> u32 {
        let byte = self.bit_pos >> 3;
        let mut word = 0u32;
        for k in 0..4 {
            word = (word << 8) | *self.data.get(byte + k).unwrap_or(&0) as u32;
        }
        if n == 0 {
            return 0;
        }
        (word << (self.bit_pos & 7)) >> (32 - n)
    }

    pub fn byte_aligned(&self) -> bool {
        self.bit_pos % 8 == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_golomb() {
        let data = [0b0100_0000u8, 0x00];
        let mut r = BitReader::new(&data);
        assert_eq!(r.ue().unwrap(), 1);
    }

    #[test]
    fn emulation_prevention_removed() {
        let ebsp = [0x00u8, 0x00, 0x03, 0x01, 0x00, 0x00, 0x03, 0x00];
        let rbsp = ebsp_to_rbsp(&ebsp);
        assert_eq!(rbsp, vec![0x00, 0x00, 0x01, 0x00, 0x00, 0x00]);
    }
}
