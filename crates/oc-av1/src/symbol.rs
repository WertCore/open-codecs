//! The AV1 symbol decoder (section 8.2): a range decoder with adaptive
//! multi-symbol cumulative distribution functions.

use crate::bitreader::BitReader;
use crate::constants::floor_log2;
use crate::error::{Error, Result};

const EC_PROB_SHIFT: u32 = 6;
const EC_MIN_PROB: u32 = 4;
const CDF_PROB_TOP: u32 = 1 << 15;

/// A CDF array: `N` cumulative entries followed by an adaptation counter.
pub type Cdf = [u16];

pub struct SymbolDecoder<'a> {
    data: &'a [u8],
    bit_pos: usize,
    value: u32,
    range: u32,
    max_bits: i32,
    /// Frame-level `disable_cdf_update`.
    pub disable_cdf_update: bool,
}

impl<'a> SymbolDecoder<'a> {
    /// `init_symbol(sz)`: the tile bytes are the whole input.
    pub fn new(data: &'a [u8]) -> Result<Self> {
        let sz = data.len();
        let mut br = BitReader::new(data);
        let num_bits = ((sz * 8) as u32).min(15);
        let buf = br.u(num_bits)?;
        let padded = buf << (15 - num_bits);
        let value = (CDF_PROB_TOP - 1) ^ padded;
        Ok(Self {
            data,
            bit_pos: br.position(),
            value,
            range: CDF_PROB_TOP,
            max_bits: (sz as i32) * 8 - 15,
            disable_cdf_update: false,
        })
    }

    pub fn position(&self) -> usize {
        self.bit_pos
    }




    /// Rewind/seek the underlying bit position (test helper).
    pub fn set_position(&mut self, bit_pos: usize) {
        self.bit_pos = bit_pos;
    }

    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        let byte_pos = self.bit_pos >> 3;
        let bit_off = (self.bit_pos & 7) as u32;
        // Bytes past the end of the tile read as zero.
        let mut bytes = [0u8; 8];
        match self.data.get(byte_pos..byte_pos + 8) {
            Some(window) => bytes.copy_from_slice(window),
            None => {
                let tail = self.data.get(byte_pos..).unwrap_or(&[]);
                bytes[..tail.len()].copy_from_slice(tail);
            }
        }
        let buf = u64::from_be_bytes(bytes);
        self.bit_pos += n as usize;
        Ok(((buf >> (64 - n - bit_off)) & ((1u64 << n) - 1)) as u32)
    }

    /// Range renormalisation tail shared by `read_symbol`/`read_bool`.
    #[inline]
    fn renorm(&mut self, prev: u32, cur: u32) {
        self.range = prev.saturating_sub(cur);
        self.value = self.value.saturating_sub(cur);
        if self.range == 0 {
            // Corrupt-stream guard: a zero-frequency symbol was selected.
            // Reset to a sane state instead of propagating a zero range.
            self.range = CDF_PROB_TOP;
            self.value = 0;
            self.max_bits = self.max_bits.saturating_sub(15);
            return;
        }
        let bits = 15 - floor_log2(self.range);
        self.range <<= bits;
        let num_bits = bits.min(self.max_bits.max(0) as u32);
        let new_data = self.read_bits(num_bits).unwrap_or(0);
        let padded = new_data << (bits - num_bits);
        self.value = padded ^ (((self.value + 1) << bits) - 1);
        self.max_bits = self.max_bits.saturating_sub(bits as i32);
    }

    /// `read_symbol(cdf)`: decode one symbol and adapt the CDF in place.
    #[inline]
    pub fn read_symbol(&mut self, cdf: &mut Cdf) -> u8 {
        let n = cdf.len() - 1;
        if n == 2 {
            // Binary fast path (the overwhelmingly common case).
            let f0 = CDF_PROB_TOP - cdf[0] as u32;
            let cur0 = (((self.range >> 8) * (f0 >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                + EC_MIN_PROB;
            let (symbol, prev, cur) = if self.value >= cur0 {
                (0usize, self.range, cur0)
            } else {
                let f1 = CDF_PROB_TOP - cdf[1] as u32;
                let cur1 = ((self.range >> 8) * (f1 >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
                (1usize, cur0, cur1)
            };
            self.renorm(prev, cur);
            if !self.disable_cdf_update {
                update_cdf(cdf, symbol);
            }
            return symbol as u8;
        }
        if n == 3 {
            // Unrolled generic loop for the common 3-symbol CDFs
            // (coefficient base levels).
            let f0 = CDF_PROB_TOP - cdf[0] as u32;
            let cur0 =
                (((self.range >> 8) * (f0 >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB * 2;
            if self.value >= cur0 {
                self.renorm(self.range, cur0);
                if !self.disable_cdf_update {
                    update_cdf(cdf, 0);
                }
                return 0;
            }
            let f1 = CDF_PROB_TOP - cdf[1] as u32;
            let cur1 =
                (((self.range >> 8) * (f1 >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
            if self.value >= cur1 {
                self.renorm(cur0, cur1);
                if !self.disable_cdf_update {
                    update_cdf(cdf, 1);
                }
                return 1;
            }
            self.renorm(cur1, 0);
            if !self.disable_cdf_update {
                update_cdf(cdf, 2);
            }
            return 2;
        }
        let mut cur = self.range;
        let mut symbol: usize = 0;
        let mut prev;
        loop {
            prev = cur;
            let f = CDF_PROB_TOP - cdf[symbol] as u32;
            cur = ((self.range >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
            cur += EC_MIN_PROB * (n as u32 - symbol as u32 - 1);
            if self.value >= cur {
                break;
            }
            symbol += 1;
            if symbol >= n {
                // The final CDF entry always terminates the loop.
                prev = 0;
                cur = 0;
                break;
            }
        }

        self.renorm(prev, cur);
        if !self.disable_cdf_update {
            update_cdf(cdf, symbol);
        }
        symbol as u8
    }

    /// `read_bool()`: a pseudo-raw bit with equal probability. Equivalent to
    /// `read_symbol` with the fixed CDF [1<<14, 1<<15, 0] (whose adaptation
    /// is discarded), inlined without the CDF update.
    #[inline]
    pub fn read_bool(&mut self) -> u8 {
        let cur0 = (((self.range >> 8) * ((1 << 14) >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
            + EC_MIN_PROB;
        if self.value >= cur0 {
            self.renorm(self.range, cur0);
            0
        } else {
            self.renorm(cur0, 0);
            1
        }
    }

    /// `read_literal(n)`: n arithmetic-coded bits, high bit first.
    pub fn read_literal(&mut self, n: u32) -> u32 {
        let mut x = 0u32;
        for _ in 0..n {
            x = x.wrapping_shl(1) | self.read_bool() as u32;
        }
        x
    }

    /// `read_signed_literal(n)`: a literal plus a sign bit.
    pub fn read_signed_literal(&mut self, n: u32) -> i32 {
        let value = self.read_literal(n) as i32;
        if self.read_bool() != 0 {
            -value
        } else {
            value
        }
    }

    /// `NS(n)`: arithmetic-coded non-symmetric unsigned integer in `0..n`.
    pub fn read_ns(&mut self, n: u32) -> u32 {
        if n <= 1 {
            return 0;
        }
        let w = floor_log2(n) + 1;
        if w >= 32 {
            // Only reachable on corrupt streams (valid callers use small n).
            return self.read_literal(31);
        }
        let m = (1u32 << w) - n;
        let v = self.read_literal(w - 1);
        if v < m {
            return v;
        }
        let extra = self.read_literal(1);
        (v << 1) - m + extra
    }

    /// `decode_subexp_bool(numSyms, k)` from section 5.11.39.
    pub fn decode_subexp_bool(&mut self, num_syms: u32, k: u32) -> u32 {
        let (mut i, mut mk) = (0u32, 0u32);
        loop {
            let b2 = if i != 0 { k + i - 1 } else { k };
            let a = 1u32.checked_shl(b2).unwrap_or(u32::MAX);
            if num_syms <= mk.saturating_add(a.saturating_mul(3)) {
                return self.read_ns(num_syms - mk) + mk;
            }
            if self.read_literal(1) != 0 {
                i += 1;
                mk += a;
            } else {
                return self.read_literal(b2) + mk;
            }
        }
    }

    /// `decode_unsigned_subexp_with_ref_bool(mx, k, r)`.
    pub fn decode_unsigned_subexp_with_ref_bool(&mut self, mx: u32, k: u32, r: i32) -> u32 {
        let v = self.decode_subexp_bool(mx, k) as i32;
        if (r << 1) <= mx as i32 {
            inverse_recenter(r, v) as u32
        } else {
            (mx as i32 - 1 - inverse_recenter(mx as i32 - 1 - r, v)) as u32
        }
    }

    /// `decode_signed_subexp_with_ref_bool(low, high, k, r)`.
    pub fn decode_signed_subexp_with_ref_bool(
        &mut self,
        low: i32,
        high: i32,
        k: u32,
        r: i32,
    ) -> i32 {
        self.decode_unsigned_subexp_with_ref_bool((high - low) as u32, k, r - low) as i32 + low
    }

    /// `exit_symbol()`: consume the trailing padding and verify it.
    pub fn exit_symbol(&mut self) -> Result<()> {
        if self.max_bits < -14 {
            return Err(Error::Invalid("symbol decoder overran the tile"));
        }
        let trailing = self.bit_pos as isize - 15.min(self.max_bits + 15) as isize;
        let advance = self.max_bits.max(0) as usize;
        self.bit_pos += advance;
        let end = self.bit_pos;
        if trailing >= 0 && (trailing as usize) < self.data.len() * 8 {
            let byte = self.data[trailing as usize >> 3];
            let bit = (byte >> (7 - (trailing as usize & 7))) & 1;
            if bit != 1 {
                return Err(Error::Invalid("tile trailing bit is zero"));
            }
            let mut pos = trailing as usize + 1;
            while pos < end {
                let b = (self.data[pos >> 3] >> (7 - (pos & 7))) & 1;
                if b != 0 {
                    return Err(Error::Invalid("non-zero tile padding bit"));
                }
                pos += 1;
            }
        }
        Ok(())
    }
}

/// `inverse_recenter(r, v)` from section 5.11.39.
pub(crate) fn inverse_recenter(r: i32, v: i32) -> i32 {
    if v > 2 * r {
        v
    } else if v & 1 != 0 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

/// `update_cdf()`: move the decoded symbol's cumulative probability toward the
/// extremes at a rate that slows as the counter saturates.
#[inline]
pub fn update_cdf(cdf: &mut Cdf, symbol: usize) {
    let n = cdf.len() - 1;
    let count = cdf[n];
    let rate = 3
        + (count > 15) as u32
        + (count > 31) as u32
        + floor_log2(n as u32).min(2);
    let mut tmp = 0u32;
    for i in 0..n.saturating_sub(1) {
        if i == symbol {
            tmp = CDF_PROB_TOP;
        }
        let value = cdf[i] as u32;
        if tmp < value {
            cdf[i] = (value - ((value - tmp) >> rate)) as u16;
        } else {
            cdf[i] = (value + ((tmp - value) >> rate)) as u16;
        }
    }
    cdf[n] += (cdf[n] < 32) as u16;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_and_bool_bits() {
        // 0x80 0x00 -> init value 0x3fff; two read_bool() calls yield 1, 0.
        let data = [0x80u8, 0x00];
        let mut sd = SymbolDecoder::new(&data).unwrap();
        assert_eq!(sd.read_bool(), 1);
        assert_eq!(sd.read_bool(), 0);
    }

    #[test]
    fn literal_is_high_bit_first() {
        let data = [0x80u8, 0x00];
        let mut sd = SymbolDecoder::new(&data).unwrap();
        assert_eq!(sd.read_literal(2), 0b10);
    }

    #[test]
    fn cdf_update_pushes_toward_symbol() {
        let mut cdf: [u16; 3] = [1 << 14, 1 << 15, 0];
        let before = cdf[0];
        update_cdf(&mut cdf, 0);
        assert!(cdf[0] > before);
        assert_eq!(cdf[2], 1);
    }
}
