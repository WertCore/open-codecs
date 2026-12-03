//! MSB-first bit reader used by the AAC raw data block parser.

use crate::Error;

pub struct BitReader<'a> {
    data: &'a [u8],
    /// Bit position from the start of `data`.
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0 }
    }

    pub fn bits_left(&self) -> usize {
        self.data.len() * 8 - self.pos
    }

    pub fn read_bit(&mut self) -> Result<u32, Error> {
        if self.pos >= self.data.len() * 8 {
            return Err(Error::UnexpectedEnd);
        }
        let byte = self.data[self.pos >> 3];
        let bit = (byte >> (7 - (self.pos & 7))) & 1;
        self.pos += 1;
        Ok(bit as u32)
    }

    pub fn read_bool(&mut self) -> Result<bool, Error> {
        Ok(self.read_bit()? != 0)
    }

    /// Read up to 32 bits, MSB first.
    pub fn read(&mut self, n: u32) -> Result<u32, Error> {
        if n > 32 {
            return Err(Error::InvalidData("bit count exceeds 32"));
        }
        if self.bits_left() < n as usize {
            return Err(Error::UnexpectedEnd);
        }
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }

    pub fn skip(&mut self, n: usize) -> Result<(), Error> {
        if self.bits_left() < n {
            return Err(Error::UnexpectedEnd);
        }
        self.pos += n;
        Ok(())
    }

    pub fn align(&mut self) {
        let rem = self.pos & 7;
        if rem != 0 {
            self.pos += 8 - rem;
        }
    }
}
