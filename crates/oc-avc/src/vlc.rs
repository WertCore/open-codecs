//! CAVLC code readers (H.264 9.1, 9.2) over the tables of
//! [`crate::spec_tables`].

use crate::bitreader::BitReader;
use crate::error::{Error, Result};
use crate::slice::MAX_LEVEL;
use crate::spec_tables::*;

/// Decode one codeword of `table` (entries: length, code, value).
pub fn read_vlc(r: &mut BitReader, table: &[Vlc]) -> Result<u16> {
    let peek = r.peek_bits(16);
    for &(len, code, value) in table {
        if (peek >> (16 - len as u32)) == code {
            r.skip(len as u32)?;
            return Ok(value);
        }
    }
    Err(Error::Invalid("invalid CAVLC codeword"))
}

/// coeff_token for the given nC (-1 = 4:2:0 chroma DC). Returns
/// (TotalCoeff, TrailingOnes).
pub fn coeff_token(r: &mut BitReader, nc: i32) -> Result<(usize, usize)> {
    let table = match nc {
        -1 => COEFF_TOKEN_CHROMA_DC420,
        -2 => COEFF_TOKEN_CHROMA_DC422,
        0 | 1 => COEFF_TOKEN_NC0,
        2 | 3 => COEFF_TOKEN_NC2,
        4..=7 => COEFF_TOKEN_NC4,
        _ => COEFF_TOKEN_NC8,
    };
    let v = read_vlc(r, table)?;
    Ok(((v >> 2) as usize, (v & 3) as usize))
}

/// residual_block_cavlc (7.3.5.3.2 / 9.2): fills `levels[0..max]`
/// (coefficient list order) and returns TotalCoeff.
pub fn residual_block(r: &mut BitReader, nc: i32, max: usize, levels: &mut [i32]) -> Result<u8> {
    for v in levels[..max].iter_mut() {
        *v = 0;
    }
    let (total, t1) = coeff_token(r, nc)?;
    if total == 0 {
        return Ok(0);
    }
    if total > max {
        return Err(Error::Invalid("TotalCoeff exceeds maxNumCoeff"));
    }
    let mut level = [0i32; 16];
    for item in level.iter_mut().take(t1) {
        *item = if r.bit()? == 1 { -1 } else { 1 };
    }
    let mut suffix_len: u32 = if total > 10 && t1 < 3 { 1 } else { 0 };
    for i in t1..total {
        // level_prefix (9.2.2.1): leading zero bits.
        let mut prefix = 0u32;
        while r.bit()? == 0 {
            prefix += 1;
            if prefix > 31 {
                return Err(Error::Invalid("level_prefix too long"));
            }
        }
        let suffix_size = if prefix == 14 && suffix_len == 0 {
            4
        } else if prefix >= 15 {
            prefix - 3
        } else {
            suffix_len
        };
        let suffix = if suffix_size > 0 {
            if suffix_size > 30 {
                return Err(Error::Invalid("level_suffix too long"));
            }
            r.u(suffix_size)? as i64
        } else {
            0
        };
        let mut code: i64 = ((prefix.min(15) as i64) << suffix_len) + suffix;
        if prefix >= 15 && suffix_len == 0 {
            code += 15;
        }
        if prefix >= 16 {
            code += (1i64 << (prefix - 3)) - 4096;
        }
        if i == t1 && t1 < 3 {
            code += 2;
        }
        let val = if code % 2 == 0 {
            (code + 2) >> 1
        } else {
            (-code - 1) >> 1
        };
        if !(-(MAX_LEVEL as i64) - 1..=MAX_LEVEL as i64).contains(&val) {
            return Err(Error::Invalid("coefficient level out of range"));
        }
        level[i] = val as i32;
        if suffix_len == 0 {
            suffix_len = 1;
        }
        if val.abs() > (3i64 << (suffix_len - 1)) && suffix_len < 6 {
            suffix_len += 1;
        }
    }
    let mut zeros_left = if total < max {
        let tz = if max == 4 {
            read_vlc(r, TOTAL_ZEROS_DC420[total - 1])?
        } else if max == 8 {
            return Err(Error::Unsupported("4:2:2 chroma DC (CAVLC)"));
        } else {
            read_vlc(r, TOTAL_ZEROS[total - 1])?
        } as usize;
        if tz > max - total {
            return Err(Error::Invalid("total_zeros out of range"));
        }
        tz
    } else {
        0
    };
    let mut run = [0usize; 16];
    for item in run.iter_mut().take(total - 1) {
        if zeros_left > 0 {
            let rb = read_vlc(r, RUN_BEFORE[zeros_left.min(7) - 1])? as usize;
            if rb > zeros_left {
                return Err(Error::Invalid("run_before exceeds zerosLeft"));
            }
            *item = rb;
            zeros_left -= rb;
        }
    }
    run[total - 1] = zeros_left;
    let mut coeff_num: isize = -1;
    for i in (0..total).rev() {
        coeff_num += run[i] as isize + 1;
        if coeff_num as usize >= max {
            return Err(Error::Invalid("coefficient index out of range"));
        }
        levels[coeff_num as usize] = level[i];
    }
    Ok(total as u8)
}

/// te(v) for a syntax element with range `max` (7.2 / 9.1.2).
pub fn te(r: &mut BitReader, max: u32) -> Result<u32> {
    if max == 1 {
        Ok(1 - r.bit()?)
    } else {
        r.ue()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct W {
        bits: Vec<u8>,
    }
    impl W {
        fn push(&mut self, s: &str) {
            self.bits.extend(s.bytes().map(|b| b - b'0'));
        }
        fn bytes(&self) -> Vec<u8> {
            let mut out = vec![0u8; self.bits.len().div_ceil(8) + 4];
            for (i, &b) in self.bits.iter().enumerate() {
                out[i / 8] |= b << (7 - i % 8);
            }
            out
        }
    }

    #[test]
    fn hand_built_block() {
        // Scan-order coefficients 0,3,-1,0,0,-1,1,1 (nC = 0):
        // coeff_token (TotalCoeff 5, TrailingOnes 3) = 0000100;
        // trailing-one signs (highest frequency first) +,+,- = 001;
        // level -1 (suffixLength 0): prefix 1 -> 01;
        // level 3 (suffixLength 1): levelCode 4 -> prefix 2, suffix 0 -> 0010;
        // total_zeros 3 (tzVlcIndex 5) = 111;
        // run_before: 0 (zl 3) 11, 0 (zl 3) 11, 2 (zl 3) 01, 0 (zl 1) 1.
        let mut w = W { bits: Vec::new() };
        for part in ["0000100", "001", "01", "0010", "111", "11", "11", "01", "1"] {
            w.push(part);
        }
        let data = w.bytes();
        let mut r = BitReader::new(&data);
        let mut levels = [0i32; 16];
        let total = residual_block(&mut r, 0, 16, &mut levels).unwrap();
        assert_eq!(total, 5);
        assert_eq!(&levels[..8], &[0, 3, -1, 0, 0, -1, 1, 1]);
    }
}
