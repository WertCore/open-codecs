//! RBSP bit reader (emulation-prevention removal, Exp-Golomb).

use crate::error::{Error, Result};

/// Removes emulation prevention bytes (0x000003) from an EBSP payload.
pub fn ebsp_to_rbsp(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut start = 0;
    let mut i = 2;
    while let Some(&byte) = data.get(i) {
        if byte == 0 {
            i += 1;
            continue;
        }
        if byte == 3 && data[i - 1] == 0 && data[i - 2] == 0 {
            out.extend_from_slice(&data[start..i]);
            start = i + 1;
        }
        // This byte is not zero, so neither of the next two can end the
        // pattern.
        i += 3;
    }
    out.extend_from_slice(&data[start..]);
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

    #[inline]
    pub fn skip(&mut self, n: u32) -> Result<()> {
        if self.bits_left() < n as usize {
            return Err(Error::UnexpectedEof);
        }
        self.bit_pos += n as usize;
        Ok(())
    }

    /// The bits ahead from the most significant down, at least 57 of them;
    /// zeros past the end.
    #[inline]
    pub fn peek(&self) -> u64 {
        let byte = self.bit_pos >> 3;
        let word = match self.data.get(byte..byte + 8) {
            Some(b) => u64::from_be_bytes(b.try_into().expect("8 bytes")),
            None => self.peek_end(byte),
        };
        word << (self.bit_pos & 7)
    }

    #[cold]
    fn peek_end(&self, byte: usize) -> u64 {
        let mut b = [0; 8];
        for (b, &v) in b.iter_mut().zip(self.data.iter().skip(byte)) {
            *b = v;
        }
        u64::from_be_bytes(b)
    }

    #[inline]
    pub fn bit(&mut self) -> Result<u32> {
        let byte = self.data.get(self.bit_pos >> 3);
        let byte = *byte.ok_or(Error::UnexpectedEof)?;
        let bit = byte >> (7 - (self.bit_pos & 7)) & 1;
        self.bit_pos += 1;
        Ok(bit as u32)
    }

    #[inline]
    pub fn flag(&mut self) -> Result<bool> {
        Ok(self.bit()? != 0)
    }

    #[inline]
    pub fn u(&mut self, n: u32) -> Result<u32> {
        if n > 32 {
            return Err(Error::UnexpectedEof);
        }
        let bits = self.peek();
        self.skip(n)?;
        Ok(if n == 0 { 0 } else { (bits >> (64 - n)) as u32 })
    }

    #[inline]
    pub fn ue(&mut self) -> Result<u32> {
        let bits = self.peek();
        let zeros = bits.leading_zeros();
        if zeros <= 28 {
            self.skip(2 * zeros + 1)?;
            return Ok((bits >> (63 - 2 * zeros)) as u32 - 1);
        }
        self.long_ue(zeros)
    }

    #[cold]
    fn long_ue(&mut self, zeros: u32) -> Result<u32> {
        if zeros > 31 {
            // Only a sign of the end if that is within reach.
            return Err(if self.bits_left() < 32 {
                Error::UnexpectedEof
            } else {
                Error::InvalidUe
            });
        }
        self.skip(zeros + 1)?;
        Ok(((1u32 << zeros) - 1) + self.u(zeros)?)
    }

    #[inline]
    pub fn se(&mut self) -> Result<i32> {
        let value = self.ue()?;
        let magnitude = ((value as i64 + 1) / 2) as i32;
        Ok(if value & 1 == 1 {
            magnitude
        } else {
            -magnitude
        })
    }

    /// Position of the rbsp_stop_one_bit, the last bit that is set
    /// (7.3.2.11): 0 if there is none.
    pub fn rbsp_end(&self) -> usize {
        match self.data.iter().rposition(|&b| b != 0) {
            Some(i) => i * 8 + 7 - self.data[i].trailing_zeros() as usize,
            None => 0,
        }
    }

    /// True if more RBSP data (beyond trailing stop bit and alignment
    /// zeros) is available.
    pub fn more_rbsp_data(&self) -> bool {
        self.bit_pos < self.rbsp_end()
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

    /// Bit by bit, as 9.1 has it.
    fn slow_ue(data: &[u8], pos: usize) -> Option<(u32, usize)> {
        let bit = |i: usize| Some(data.get(i / 8)? >> (7 - i % 8) & 1);
        let mut zeros = 0;
        while bit(pos + zeros)? == 0 {
            zeros += 1;
        }
        if zeros > 31 {
            return None;
        }
        let mut suffix = 0u64;
        for k in 0..zeros {
            suffix = suffix << 1 | bit(pos + zeros + 1 + k)? as u64;
        }
        let value = (1u64 << zeros) - 1 + suffix;
        Some((value.try_into().ok()?, pos + 2 * zeros + 1))
    }

    #[test]
    fn word_reads_match_bitwise_ones() {
        let mut s = 0x1234_5678u32;
        for round in 0..2000usize {
            let data: Vec<u8> = (0..round % 14)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    // Often zero, for long prefixes and escapes.
                    [0, 0, 3, (s >> 8) as u8, (s >> 16) as u8 & 7][s as usize % 5]
                })
                .collect();
            let mut unescaped = Vec::new();
            let mut zeros = 0;
            for &b in &data {
                if zeros >= 2 && b == 3 {
                    zeros = 0;
                    continue;
                }
                zeros = if b == 0 { zeros + 1 } else { 0 };
                unescaped.push(b);
            }
            assert_eq!(ebsp_to_rbsp(&data), unescaped);
            for pos in 0..data.len() * 8 {
                let mut r = BitReader::new(&data);
                r.set_bit_pos(pos);
                match slow_ue(&data, pos) {
                    Some((v, end)) => {
                        assert_eq!(r.ue().unwrap(), v);
                        assert_eq!(r.bit_pos(), end);
                    }
                    None => assert!(r.ue().is_err()),
                }
                r.set_bit_pos(pos);
                let n = s >> 7 & 31;
                match r.u(n) {
                    Ok(v) => {
                        let bits = (pos..pos + n as usize)
                            .fold(0, |v, i| v << 1 | (data[i / 8] >> (7 - i % 8) & 1) as u32);
                        assert_eq!(v, bits);
                    }
                    Err(_) => assert!(pos + n as usize > data.len() * 8),
                }
            }
        }
    }

    #[test]
    fn data_ends_at_the_last_set_bit() {
        let mut r = BitReader::new(&[0b1010_1000, 0, 0]);
        assert_eq!(r.rbsp_end(), 4);
        assert!(r.more_rbsp_data());
        r.set_bit_pos(4);
        assert!(!r.more_rbsp_data());
        assert_eq!(BitReader::new(&[0, 0]).rbsp_end(), 0);
    }
}
