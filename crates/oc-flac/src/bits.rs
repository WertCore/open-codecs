//! Reads bits, most significant first.

use crate::{Error, Result};

/// Keeps the next bits of `data` at the top of a word. Behind the end `data`
/// reads as zeros, so the caller has to ask [`Bits::check`] before it trusts
/// what it got.
#[derive(Clone)]
pub struct Bits<'a> {
    data: &'a [u8],
    /// The next byte to load.
    next: usize,
    /// The next bits, from the top; below `valid` they are already right too,
    /// or zero.
    word: u64,
    valid: u32,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8], start: usize) -> Self {
        Bits {
            data,
            next: start,
            word: 0,
            valid: 0,
        }
    }

    /// Makes at least 56 bits valid.
    #[inline(always)]
    fn refill(&mut self) {
        let loaded = match self.data.get(self.next..) {
            Some([a, b, c, d, e, f, g, h, ..]) => {
                u64::from_be_bytes([*a, *b, *c, *d, *e, *f, *g, *h])
            }
            _ => load_end(self.data, self.next),
        };
        self.word |= loaded >> self.valid;
        self.next += ((63 - self.valid) >> 3) as usize;
        self.valid |= 56;
    }

    fn bit_pos(&self) -> u64 {
        self.next as u64 * 8 - u64::from(self.valid)
    }

    /// An error if more was read than there is.
    #[inline]
    pub fn check(&self) -> Result<()> {
        if self.bit_pos() > self.data.len() as u64 * 8 {
            return Err(Error::EndsEarly);
        }
        Ok(())
    }

    /// The byte after the last one that was read from.
    pub fn end(&self) -> usize {
        self.bit_pos().div_ceil(8) as usize
    }

    /// Up to 32 bits.
    #[inline(always)]
    pub fn u(&mut self, n: u32) -> u32 {
        self.refill();
        // In two steps, as a word cannot be shifted by all of its bits.
        let value = (self.word >> 1) >> (63 - n);
        self.word <<= n;
        self.valid -= n;
        value as u32
    }

    /// 1 to 33 bits in two's complement.
    #[inline(always)]
    pub fn i(&mut self, n: u32) -> i64 {
        self.refill();
        let value = self.word as i64 >> (64 - n);
        self.word <<= n;
        self.valid -= n;
        value
    }

    /// The number of zeros before the next one.
    pub fn unary(&mut self) -> Result<u32> {
        let mut count = 0u32;
        loop {
            self.refill();
            let zeros = self.word.leading_zeros();
            if zeros < self.valid {
                self.word = self.word << zeros << 1;
                self.valid -= zeros + 1;
                return Ok(count.saturating_add(zeros));
            }
            count = count.saturating_add(self.valid);
            (self.word, self.valid) = (0, 0);
            self.check()?;
        }
    }

    /// Residuals of `n` bits as they are (RFC 9639, 9.2.7.1).
    pub fn escaped(&mut self, n: u32, out: &mut [i32]) {
        if n == 0 {
            out.fill(0);
            return;
        }
        for x in out {
            *x = self.i(n) as i32;
        }
    }

    /// Residuals in a Rice code with parameter `k`, up to 30 (RFC 9639, 9.2.7.2).
    #[inline(always)]
    pub fn rice(&mut self, k: u32, out: &mut [i32]) -> Result<()> {
        // So many codes of usual length, `k + 3`, fit between two refills.
        match k {
            0..=8 => self.rice_steps::<4>(k, out),
            9..=14 => self.rice_steps::<3>(k, out),
            15..=23 => self.rice_steps::<2>(k, out),
            _ => self.rice_steps::<1>(k, out),
        }
    }

    #[inline(always)]
    fn rice_steps<const STEP: usize>(&mut self, k: u32, out: &mut [i32]) -> Result<()> {
        let mut bits = self.clone();
        let mut steps = out.chunks_exact_mut(STEP);
        for step in &mut steps {
            bits.refill();
            for x in step {
                *x = bits.rice_code(k)?;
            }
        }
        for x in steps.into_remainder() {
            bits.refill();
            *x = bits.rice_code(k)?;
        }
        *self = bits;
        Ok(())
    }

    #[inline(always)]
    fn rice_code(&mut self, k: u32) -> Result<i32> {
        let zeros = self.word.leading_zeros();
        // Only a large `k` lets a prefix this short make more than 32 bits.
        let fits = k < 24 || zeros <= u32::MAX >> k;
        let folded = if fits && zeros + k < self.valid {
            let code = self.word << zeros;
            self.word = code.wrapping_shl(k + 1);
            self.valid -= zeros + 1 + k;
            // The one that ends the prefix is still on top of the low bits.
            let low = (code >> (63 - k)) as u32;
            (zeros << k).wrapping_add(low).wrapping_sub(1 << k)
        } else {
            // By value, so that the reader can stay in registers.
            let (bits, folded) = self.clone().long_code(k)?;
            *self = bits;
            folded
        };
        Ok((folded >> 1) as i32 ^ -((folded & 1) as i32))
    }

    #[cold]
    #[inline(never)]
    fn long_code(mut self, k: u32) -> Result<(Self, u32)> {
        let high = self.unary()?;
        // Residuals have 32 bits (RFC 9639, 9.2.7.3).
        if high > u32::MAX >> k {
            self.check()?;
            return Err(Error::Malformed("a residual of more than 32 bits"));
        }
        let low = self.u(k);
        Ok((self, high << k | low))
    }
}

#[cold]
#[inline(never)]
fn load_end(data: &[u8], next: usize) -> u64 {
    let mut bytes = [0u8; 8];
    for (to, from) in bytes.iter_mut().zip(data.iter().skip(next)) {
        *to = *from;
    }
    u64::from_be_bytes(bytes)
}
