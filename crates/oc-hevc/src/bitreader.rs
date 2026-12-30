//! RBSP bit reader used for parameter sets and slice headers.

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

/// The RBSP of a NAL unit, and where it differs from the unit itself.
///
/// Entry points count the bytes of the NAL unit (7.4.7.1), so they have to be
/// translated. `removed` holds the positions of the emulation prevention
/// bytes in the NAL unit.
pub struct Rbsp {
    pub data: Vec<u8>,
    removed: Vec<usize>,
}

impl Rbsp {
    pub fn new(nal: &[u8]) -> Rbsp {
        let mut data = Vec::with_capacity(nal.len());
        let mut removed = Vec::new();
        let mut copied = 0;
        let mut i = 2;
        while i < nal.len() {
            // Only a byte of 0 or 3 can still be part of 00 00 03, so any
            // other one moves the search by three.
            match nal[i] {
                0 => i += 1,
                3 if nal[i - 1] == 0 && nal[i - 2] == 0 => {
                    data.extend_from_slice(&nal[copied..i]);
                    removed.push(i);
                    copied = i + 1;
                    i += 3;
                }
                _ => i += 3,
            }
        }
        data.extend_from_slice(&nal[copied..]);
        Rbsp { data, removed }
    }

    /// Position in the NAL unit of the RBSP byte `at`, or of the emulation
    /// prevention byte before it.
    pub fn to_nal(&self, at: usize) -> usize {
        let mut before = 0;
        while before < self.removed.len() && self.removed[before] - before < at {
            before += 1;
        }
        at + before
    }

    /// Position in the RBSP of the byte `at` of the NAL unit.
    pub fn from_nal(&self, at: usize) -> usize {
        at - self.removed.partition_point(|&position| position < at)
    }
}

/// Re-inserts emulation prevention bytes. Used by the encoder side and tests.
pub fn rbsp_to_ebsp(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 8);
    let mut zeros = 0usize;
    for &byte in data {
        if zeros >= 2 && byte <= 0x03 {
            out.push(0x03);
            zeros = 0;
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

    /// Reads n bits as an unsigned integer (n <= 32).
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

    /// Reads n bits as an unsigned 64 bit integer (n <= 64).
    pub fn u64(&mut self, n: u32) -> Result<u64> {
        if n <= 32 {
            return Ok(self.u(n)? as u64);
        }
        let hi = self.u(n - 32)? as u64;
        let lo = self.u(32)? as u64;
        Ok((hi << 32) | lo)
    }

    /// Unsigned Exp-Golomb code, 32 bit variant.
    pub fn ue(&mut self) -> Result<u32> {
        let mut zeros = 0u32;
        while self.bit()? == 0 {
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

    /// Signed Exp-Golomb code.
    pub fn se(&mut self) -> Result<i32> {
        let value = self.ue()?;
        let magnitude = ((value as i64 + 1) / 2) as i32;
        if value & 1 == 1 {
            Ok(magnitude)
        } else {
            Ok(-magnitude)
        }
    }

    /// Advances to the next byte boundary. Returns the skipped padding bits.
    pub fn byte_align(&mut self) -> Result<u32> {
        let remaining = (8 - (self.bit_pos & 7)) & 7;
        if remaining == 0 {
            return Ok(0);
        }
        Ok(self.u(remaining as u32)?)
    }

    /// True if more RBSP data (beyond the trailing stop bit) is available.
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_translate_across_removed_bytes() {
        let nal = [0x00u8, 0x00, 0x03, 0x01, 0x00, 0x00, 0x03, 0x00];
        let rbsp = Rbsp::new(&nal);
        assert_eq!(rbsp.data, ebsp_to_rbsp(&nal));
        // Each byte of the NAL unit, one past the end included.
        let positions: Vec<usize> = (0..=nal.len()).map(|at| rbsp.from_nal(at)).collect();
        assert_eq!(positions, [0, 1, 2, 2, 3, 4, 5, 5, 6]);
        assert_eq!((0..=6).map(|at| rbsp.to_nal(at)).collect::<Vec<_>>(), [0, 1, 2, 4, 5, 6, 8]);
    }

    #[test]
    fn unescaping_matches_the_definition_on_every_short_string() {
        const BYTES: [u8; 4] = [0, 1, 3, 0x80];
        for len in 0..=8u32 {
            for code in 0..4u32.pow(len) {
                let nal: Vec<u8> =
                    (0..len).map(|k| BYTES[(code >> (2 * k) & 3) as usize]).collect();
                assert_eq!(Rbsp::new(&nal).data, ebsp_to_rbsp(&nal), "{nal:?}");
            }
        }
    }

    #[test]
    fn exp_golomb_zero() {
        let data = [0x80u8, 0x00, 0x00, 0x00];
        let mut r = BitReader::new(&data);
        assert_eq!(r.ue().unwrap(), 0);
    }

    #[test]
    fn emulation_prevention_removed() {
        let ebsp = [0x00u8, 0x00, 0x03, 0x01, 0x00, 0x00, 0x03, 0x00];
        let rbsp = ebsp_to_rbsp(&ebsp);
        assert_eq!(rbsp, vec![0x00, 0x00, 0x01, 0x00, 0x00, 0x00]);
    }
}
