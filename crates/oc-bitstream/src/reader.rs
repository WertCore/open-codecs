//! MSB-first bit reader with the Exp-Golomb codes of clause 9.1 (H.264) and
//! 9.2 (H.265, H.266).

use std::fmt;

/// Why a read failed. Codec crates convert this into their own error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The data ended before the syntax element did.
    UnexpectedEof,
    /// An Exp-Golomb prefix longer than any 32-bit value has.
    InvalidUe,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnexpectedEof => write!(f, "unexpected end of bitstream"),
            Error::InvalidUe => write!(f, "invalid exp-golomb code"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Reads syntax elements from a byte slice, most significant bit first. A
/// failed read consumes nothing, except that a failed Exp-Golomb read may
/// have consumed part of its prefix.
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

    pub fn skip(&mut self, n: u32) -> Result<()> {
        if self.bits_left() < n as usize {
            return Err(Error::UnexpectedEof);
        }
        self.bit_pos += n as usize;
        Ok(())
    }

    #[inline]
    pub fn bit(&mut self) -> Result<u32> {
        let byte = *self
            .data
            .get(self.bit_pos >> 3)
            .ok_or(Error::UnexpectedEof)?;
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(((byte >> shift) & 1) as u32)
    }

    #[inline]
    pub fn flag(&mut self) -> Result<bool> {
        Ok(self.bit()? != 0)
    }

    /// `u(n)` for n up to 32.
    #[inline]
    pub fn u(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 || self.bits_left() < n as usize {
            return Err(Error::UnexpectedEof);
        }
        // Up to 7 bits of offset plus 32 wanted always fit in eight bytes;
        // near the end of the data the missing low bytes read as zero.
        let tail = &self.data[self.bit_pos >> 3..];
        let mut bytes = [0u8; 8];
        match tail.get(..8) {
            Some(full) => bytes.copy_from_slice(full),
            None => bytes[..tail.len()].copy_from_slice(tail),
        }
        let word = u64::from_be_bytes(bytes);
        let value = (word << (self.bit_pos & 7)) >> (64 - n);
        self.bit_pos += n as usize;
        Ok(value as u32)
    }

    /// The next 32 bits without consuming them, padded with zeros past the
    /// end of the data. For table-driven code readers, which `skip` the
    /// length they find.
    #[inline]
    pub fn peek32(&self) -> u32 {
        let tail = self.data.get(self.bit_pos >> 3..).unwrap_or(&[]);
        let mut bytes = [0u8; 8];
        match tail.get(..8) {
            Some(full) => bytes.copy_from_slice(full),
            None => bytes[..tail.len()].copy_from_slice(tail),
        }
        ((u64::from_be_bytes(bytes) << (self.bit_pos & 7)) >> 32) as u32
    }

    /// `u(n)` for n up to 64.
    pub fn u64(&mut self, n: u32) -> Result<u64> {
        if n > 64 || self.bits_left() < n as usize {
            return Err(Error::UnexpectedEof);
        }
        if n <= 32 {
            return Ok(self.u(n)? as u64);
        }
        let hi = self.u(n - 32)? as u64;
        Ok((hi << 32) | self.u(32)? as u64)
    }

    /// `ue(v)`: unsigned Exp-Golomb code of up to 31 prefix zeros.
    pub fn ue(&mut self) -> Result<u32> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return Err(Error::InvalidUe);
            }
        }
        Ok((1u32 << zeros) - 1 + self.u(zeros)?)
    }

    /// `se(v)`: signed Exp-Golomb code.
    pub fn se(&mut self) -> Result<i32> {
        let code = self.ue()?;
        let magnitude = ((code as i64 + 1) >> 1) as i32;
        Ok(if code & 1 == 1 { magnitude } else { -magnitude })
    }

    /// Advances to the next byte boundary and returns the bits skipped.
    pub fn byte_align(&mut self) -> Result<u32> {
        self.u((self.bit_pos as u32).wrapping_neg() & 7)
    }

    /// `more_rbsp_data()` (7.2): false once only the stop bit and its
    /// alignment zeros remain, that is, when no set bit but the last is left.
    pub fn more_rbsp_data(&self) -> bool {
        let Some(last) = self.data.iter().rposition(|&b| b != 0) else {
            return false;
        };
        let stop = last * 8 + 7 - self.data[last].trailing_zeros() as usize;
        self.bit_pos < stop
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BitWriter;

    #[test]
    fn fixed_width_reads_match_single_bits_at_every_offset() {
        let data: Vec<u8> = (0..13u32).map(|k| (k * 151 + 37) as u8).collect();
        for pos in 0..=data.len() * 8 {
            for n in 0..=33 {
                let mut fast = BitReader::new(&data);
                fast.set_bit_pos(pos);
                let mut slow = fast.clone();
                let got = fast.u(n);
                if n > 32 || pos + n as usize > data.len() * 8 {
                    assert_eq!(got, Err(Error::UnexpectedEof));
                    assert_eq!(fast.bit_pos(), pos);
                    continue;
                }
                let want = (0..n).fold(0u32, |v, _| (v << 1) | slow.bit().unwrap());
                assert_eq!(got, Ok(want), "pos {pos} n {n}");
                assert_eq!(fast.bit_pos(), slow.bit_pos());
            }
        }
    }

    #[test]
    fn peeking_pads_with_zeros_and_consumes_nothing() {
        let data: Vec<u8> = (0..9u32).map(|k| (k * 151 + 37) as u8).collect();
        for pos in 0..=data.len() * 8 {
            let mut r = BitReader::new(&data);
            r.set_bit_pos(pos);
            let left = r.bits_left().min(32) as u32;
            let want = r.clone().u(left).unwrap() as u64;
            assert_eq!(r.peek32() as u64, want << (32 - left), "pos {pos}");
            assert_eq!(r.bit_pos(), pos);
        }
        let mut r = BitReader::new(&data);
        r.set_bit_pos(1000);
        assert_eq!(r.peek32(), 0);
    }

    #[test]
    fn wide_reads() {
        let data = 0x0123_4567_89ab_cdefu64.to_be_bytes();
        assert_eq!(BitReader::new(&data).u64(64), Ok(0x0123_4567_89ab_cdef));
        let mut r = BitReader::new(&data);
        r.skip(4).unwrap();
        assert_eq!(r.u64(40), Ok(0x12_3456_789a));
        assert_eq!(r.u64(65), Err(Error::UnexpectedEof));
    }

    #[test]
    fn exp_golomb_round_trips_to_the_largest_code() {
        let unsigned = [0, 1, 2, 7, 8, 254, 255, 65_534, u32::MAX - 1];
        let signed = [0, 1, -1, 2, -2, 300, -300, i32::MAX, -i32::MAX];
        let mut w = BitWriter::new();
        unsigned.iter().for_each(|&v| w.ue(v));
        signed.iter().for_each(|&v| w.se(v));
        let data = w.into_bytes();
        let mut r = BitReader::new(&data);
        for v in unsigned {
            assert_eq!(r.ue(), Ok(v));
        }
        for v in signed {
            assert_eq!(r.se(), Ok(v));
        }
        assert_eq!(BitReader::new(&[0; 5]).ue(), Err(Error::InvalidUe));
        assert_eq!(BitReader::new(&[0; 2]).ue(), Err(Error::UnexpectedEof));
    }

    #[test]
    fn more_rbsp_data_ends_at_the_stop_bit() {
        // Four payload bits, the stop bit, padding, then cabac_zero_words.
        for data in [&[0b0110_1000u8][..], &[0b0110_1000, 0, 0]] {
            let mut r = BitReader::new(data);
            for _ in 0..4 {
                assert!(r.more_rbsp_data());
                r.bit().unwrap();
            }
            assert!(!r.more_rbsp_data());
            r.bit().unwrap();
            assert!(!r.more_rbsp_data());
        }
        assert!(!BitReader::new(&[]).more_rbsp_data());
        assert!(!BitReader::new(&[0, 0]).more_rbsp_data());
    }

    #[test]
    fn byte_align_returns_the_padding() {
        let mut r = BitReader::new(&[0b1010_0101, 0xff]);
        assert_eq!(r.byte_align(), Ok(0));
        r.skip(3).unwrap();
        assert_eq!(r.byte_align(), Ok(0b00101));
        assert_eq!(r.bit_pos(), 8);
    }
}
