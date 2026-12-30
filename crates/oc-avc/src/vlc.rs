//! CAVLC code readers (H.264 9.1, 9.2) over the tables of
//! [`crate::spec_tables`].

use crate::bitreader::BitReader;
use crate::error::{Error, Result};
use crate::slice::MAX_LEVEL;
use crate::spec_tables::*;

/// Lookup by the number of leading zeros of a codeword and the `BITS` bits
/// after its first one: all codes of CAVLC have at most a few bits there, so
/// small tables settle any codeword in one step. Entries are the length in
/// the high byte and the value in the low one, or 0 for no codeword.
struct Lookup<const N: usize, const BITS: u32>([u16; N]);

impl<const N: usize, const BITS: u32> Lookup<N, BITS> {
    const fn new(table: &[Vlc]) -> Self {
        let mut out = [0; N];
        let mut index = 0;
        while index < N {
            // The longest bit string that has this index, which may be
            // followed by zeros.
            let zeros = (index >> BITS) as u32;
            let bits = (1 << BITS | index as u32 & ((1 << BITS) - 1)) as u64;
            // The last row stands for all longer runs of zeros as well.
            let word = if (index + (1 << BITS)) < N {
                bits << (63 - BITS - zeros)
            } else {
                0
            };
            let mut i = 0;
            while i < table.len() {
                let (len, code, value) = table[i];
                if word >> (64 - len as u32) == code as u64 {
                    assert!(out[index] == 0 && len as u32 <= zeros + 1 + BITS);
                    out[index] = (len as u16) << 8 | value;
                }
                i += 1;
            }
            index += 1;
        }
        Lookup(out)
    }

    /// Length and value of the codeword at the top of `bits`.
    #[inline(always)]
    fn get(&self, bits: u64) -> (u32, usize) {
        let rows = N >> BITS;
        let zeros = (bits.leading_zeros() as usize).min(rows - 1);
        let rest = (bits << zeros << 1) >> (64 - BITS);
        let entry = self.0[((zeros << BITS) | rest as usize) % N];
        (entry as u32 >> 8, entry as usize & 255)
    }
}

/// Entries: TotalCoeff * 4 + TrailingOnes.
static COEFF_TOKEN: [Lookup<128, 3>; 4] = [
    Lookup::new(COEFF_TOKEN_NC0),
    Lookup::new(COEFF_TOKEN_NC2),
    Lookup::new(COEFF_TOKEN_NC4),
    Lookup::new(COEFF_TOKEN_CHROMA_DC420),
];

static ZEROS: [Lookup<40, 2>; 15] = {
    let t = &TOTAL_ZEROS;
    [
        Lookup::new(t[0]),
        Lookup::new(t[1]),
        Lookup::new(t[2]),
        Lookup::new(t[3]),
        Lookup::new(t[4]),
        Lookup::new(t[5]),
        Lookup::new(t[6]),
        Lookup::new(t[7]),
        Lookup::new(t[8]),
        Lookup::new(t[9]),
        Lookup::new(t[10]),
        Lookup::new(t[11]),
        Lookup::new(t[12]),
        Lookup::new(t[13]),
        Lookup::new(t[14]),
    ]
};

static ZEROS_DC: [Lookup<16, 2>; 3] = [
    Lookup::new(TOTAL_ZEROS_DC420[0]),
    Lookup::new(TOTAL_ZEROS_DC420[1]),
    Lookup::new(TOTAL_ZEROS_DC420[2]),
];

/// run_before by zerosLeft (7 stands for more) and the next three bits: the
/// length in the high four bits and the value in the low ones. Only codes
/// that start with 000 are longer; their entry is 0.
static RUN: [[u8; 8]; 8] = {
    let mut out = [[0; 8]; 8];
    let mut zeros = 1;
    while zeros < 8 {
        let table = RUN_BEFORE[zeros - 1];
        let mut i = 0;
        while i < table.len() {
            let (len, code, value) = table[i];
            if len <= 3 {
                let first = (code << (3 - len)) as usize;
                let mut k = 0;
                while k < 1 << (3 - len) {
                    out[zeros][first + k] = len << 4 | value as u8;
                    k += 1;
                }
            }
            i += 1;
        }
        zeros += 1;
    }
    out
};

/// run_before (9.2.3) for `zeros` > 0 at the top of `bits`: length and value.
#[inline(always)]
fn run_before(bits: u64, zeros: usize) -> (u32, usize) {
    let entry = RUN[zeros.min(7)][(bits >> 61) as usize];
    if entry != 0 {
        return (entry as u32 >> 4, entry as usize & 15);
    }
    // 0001 is 7, and each further zero adds one.
    let prefix = bits.leading_zeros();
    (prefix + 1, prefix as usize + 4)
}

/// What selects the coeff_token table (9.2.1).
#[derive(Clone, Copy, Debug)]
pub enum CoeffToken {
    Nc(usize),
    /// Chroma DC of 4:2:0, nC = -1.
    ChromaDc,
}

/// TotalCoeff and TrailingOnes at the top of `bits`, after their length.
#[inline(always)]
fn coeff_token(bits: u64, table: CoeffToken) -> Result<(u32, usize, usize)> {
    const BY_NC: [u8; 8] = [0, 0, 1, 1, 2, 2, 2, 2];
    let (len, value) = match table {
        CoeffToken::ChromaDc => COEFF_TOKEN[3].get(bits),
        CoeffToken::Nc(nc) if nc < 8 => COEFF_TOKEN[BY_NC[nc] as usize].get(bits),
        // Six bits: TotalCoeff - 1 and TrailingOnes, but 3 for no
        // coefficient at all.
        CoeffToken::Nc(_) => match (bits >> 58) as usize {
            3 => (6, 0),
            v => (6, v + 4),
        },
    };
    let (total, ones) = (value >> 2, value & 3);
    if len == 0 || ones > total {
        return Err(Error::Invalid("invalid CAVLC codeword"));
    }
    Ok((len, total, ones))
}

/// A register of bits from a reader, which is put back in step at the end.
/// That no codeword went past the end of the data is only checked then.
struct Window {
    /// The next bits from the most significant down.
    bits: u64,
    /// How many of them are valid.
    valid: u32,
    /// Position in the data after the last valid one.
    end: usize,
}

impl Window {
    #[inline(always)]
    fn new(r: &BitReader) -> Window {
        let pos = r.bit_pos();
        let valid = 64 - (pos as u32 & 7);
        Window {
            bits: r.peek(),
            valid,
            end: pos + valid as usize,
        }
    }

    /// Have at least `n` valid bits, 57 at most.
    #[inline(always)]
    fn ensure(&mut self, r: &mut BitReader, n: u32) {
        if self.valid < n {
            r.set_bit_pos(self.end - self.valid as usize);
            *self = Window::new(r);
        }
    }

    #[inline(always)]
    fn take(&mut self, n: u32) {
        self.bits <<= n;
        self.valid -= n;
    }

    /// Put `r` where this has got to.
    #[inline(always)]
    fn close(self, r: &mut BitReader) -> Result<()> {
        r.set_bit_pos(self.end - self.valid as usize);
        if r.bit_pos() > r.len_bits() {
            return Err(Error::UnexpectedEof);
        }
        Ok(())
    }
}

/// The non-zero coefficients of a block, highest frequency first.
struct Coeffs {
    level: [i32; 16],
    index: [u8; 16],
}

/// residual_block_cavlc (7.3.5.3.2, 9.2) for up to `max` coefficients: calls
/// `emit` with the index in the coefficient list and the value of each one
/// that is not zero, and returns how many there are (TotalCoeff). `AVX2` may
/// only be set if the CPU has it and what came with it.
#[inline(always)]
pub(crate) fn residual_block<const AVX2: bool>(
    r: &mut BitReader,
    table: CoeffToken,
    max: usize,
    mut emit: impl FnMut(usize, i32),
) -> Result<u8> {
    let mut w = Window::new(r);
    let (len, total, ones) = coeff_token(w.bits, table)?;
    w.take(len);
    if total == 0 {
        w.close(r)?;
        return Ok(0);
    }
    let mut c = Coeffs {
        level: [0; 16],
        index: [0; 16],
    };
    coeffs::<AVX2>(r, w, (total, ones), max, &mut c)?;
    for (&level, &index) in c.level.iter().zip(&c.index).take(total) {
        emit(index as usize, level);
    }
    Ok(total as u8)
}

#[inline(always)]
fn coeffs<const AVX2: bool>(
    r: &mut BitReader,
    w: Window,
    counts: (usize, usize),
    max: usize,
    out: &mut Coeffs,
) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if AVX2 {
        /// # Safety
        /// The CPU has the features. The shifts of BMI2 are what matters.
        #[inline(never)]
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
        unsafe fn with_avx2(
            r: &mut BitReader,
            w: Window,
            counts: (usize, usize),
            max: usize,
            out: &mut Coeffs,
        ) -> Result<()> {
            read_coeffs(r, w, counts, max, out)
        }
        // SAFETY: the caller vouches for them.
        return unsafe { with_avx2(r, w, counts, max, out) };
    }
    #[inline(never)]
    fn any(
        r: &mut BitReader,
        w: Window,
        counts: (usize, usize),
        max: usize,
        out: &mut Coeffs,
    ) -> Result<()> {
        read_coeffs(r, w, counts, max, out)
    }
    any(r, w, counts, max, out)
}

#[inline(always)]
fn read_coeffs(
    r: &mut BitReader,
    mut w: Window,
    (total, ones): (usize, usize),
    max: usize,
    out: &mut Coeffs,
) -> Result<()> {
    if total > max || total > 16 {
        return Err(Error::Invalid("TotalCoeff exceeds maxNumCoeff"));
    }
    // The signs of up to three trailing ones.
    for (k, level) in out.level[..3].iter_mut().enumerate() {
        *level = 1 - 2 * (w.bits >> (63 - k) & 1) as i32;
    }
    w.take(ones as u32);
    let mut suffix_len = (total > 10 && ones < 3) as u32;
    // The first level after fewer than three ones cannot be a one.
    let mut skipped = if ones < 3 { 2 } else { 0 };
    for level in &mut out.level[ones..total] {
        w.ensure(r, 32);
        let prefix = w.bits.leading_zeros();
        let code = if prefix < 14 {
            w.take(prefix + 1);
            let suffix = (w.bits >> 32 >> (32 - suffix_len)) as i32;
            w.take(suffix_len);
            (prefix << suffix_len) as i32 + suffix
        } else {
            r.set_bit_pos(w.end - w.valid as usize);
            let code = long_level_code(r, prefix, suffix_len)?;
            w = Window::new(r);
            code
        };
        let code = code + skipped;
        skipped = 0;
        let magnitude = (code >> 1) + 1;
        *level = if code & 1 == 0 { magnitude } else { -magnitude };
        if *level > MAX_LEVEL || *level < -MAX_LEVEL - 1 {
            return Err(Error::Invalid("coefficient level out of range"));
        }
        suffix_len = suffix_len.max(1);
        suffix_len += (magnitude > 3 << (suffix_len - 1) && suffix_len < 6) as u32;
    }
    let mut zeros = 0;
    if total < max {
        w.ensure(r, 9);
        let (len, value) = if max == 4 {
            ZEROS_DC[total - 1].get(w.bits)
        } else {
            ZEROS[total - 1].get(w.bits)
        };
        if len == 0 {
            return Err(Error::Invalid("invalid CAVLC codeword"));
        }
        if value > max - total {
            return Err(Error::Invalid("total_zeros out of range"));
        }
        w.take(len);
        zeros = value;
    }
    if zeros > 0 {
        // Enough for all runs: there are at most 14, of up to 3 bits. Longer
        // codes only occur among 7 zeros or more, which leave no more than
        // 8 runs, and take a bit more per zero.
        w.ensure(r, 57);
    }
    let mut at = total - 1 + zeros;
    for index in out.index[..total].iter_mut() {
        *index = at as u8;
        if zeros > 0 && at > zeros {
            let (len, run) = run_before(w.bits, zeros);
            if run > zeros {
                return Err(Error::Invalid("run_before exceeds zerosLeft"));
            }
            w.take(len);
            zeros -= run;
            at -= run;
        }
        at = at.wrapping_sub(1);
    }
    w.close(r)
}

/// levelCode (9.2.2.1) where level_prefix is 14 or more.
#[cold]
fn long_level_code(r: &mut BitReader, prefix: u32, suffix_len: u32) -> Result<i32> {
    if prefix > 31 {
        return Err(if r.bits_left() < 32 {
            Error::UnexpectedEof
        } else {
            Error::Invalid("level_prefix too long")
        });
    }
    let suffix_size = match prefix {
        14 if suffix_len == 0 => 4,
        14 => suffix_len,
        _ => prefix - 3,
    };
    r.skip(prefix + 1)?;
    let suffix = r.u(suffix_size)? as i64;
    let mut code = ((prefix.min(15) as i64) << suffix_len) + suffix;
    if prefix >= 15 && suffix_len == 0 {
        code += 15;
    }
    if prefix >= 16 {
        code += (1i64 << (prefix - 3)) - 4096;
    }
    // Far above what is accepted, and safe to calculate with.
    Ok(code.min(1 << 24) as i32)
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

    /// [`residual_block`], checked to be the same with AVX2 if there is any.
    fn read(
        r: &mut BitReader,
        table: CoeffToken,
        max: usize,
        mut emit: impl FnMut(usize, i32),
    ) -> Result<u8> {
        #[cfg(target_arch = "x86_64")]
        if crate::avx2::tested("CAVLC residuals") {
            let (mut r, mut again) = (r.clone(), r.clone());
            let (mut a, mut b) = (Vec::new(), Vec::new());
            let total = residual_block::<false>(&mut r, table, max, |i, l| a.push((i, l)));
            let same = residual_block::<true>(&mut again, table, max, |i, l| b.push((i, l)));
            assert_eq!((total, a, r.bit_pos()), (same, b, again.bit_pos()));
        }
        residual_block::<false>(r, table, max, &mut emit)
    }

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
        let table = CoeffToken::Nc(0);
        let total = read(&mut r, table, 16, |i, level| levels[i] = level).unwrap();
        assert_eq!(total, 5);
        assert_eq!(&levels[..8], &[0, 3, -1, 0, 0, -1, 1, 1]);
    }

    fn check<const N: usize, const BITS: u32>(lookup: &Lookup<N, BITS>, table: &[Vlc]) {
        // Every 16-bit string: the same codeword as a search of the list.
        for bits in 0..=u16::MAX {
            let found = table
                .iter()
                .find(|(len, code, _)| (bits >> (16 - len)) as u32 == *code);
            let (len, value) = lookup.get((bits as u64) << 48);
            match found {
                Some(&(l, _, v)) => assert_eq!((len, value), (l as u32, v as usize)),
                None => assert_eq!(len, 0),
            }
        }
    }

    #[test]
    fn lookups_match_the_code_tables() {
        check(&COEFF_TOKEN[0], COEFF_TOKEN_NC0);
        check(&COEFF_TOKEN[1], COEFF_TOKEN_NC2);
        check(&COEFF_TOKEN[2], COEFF_TOKEN_NC4);
        check(&COEFF_TOKEN[3], COEFF_TOKEN_CHROMA_DC420);
        ZEROS.iter().zip(TOTAL_ZEROS).for_each(|(l, t)| check(l, t));
        let dc = TOTAL_ZEROS_DC420;
        ZEROS_DC.iter().zip(dc).for_each(|(l, t)| check(l, t));
        for zeros in 1..=14 {
            for &(len, code, value) in RUN_BEFORE[zeros.min(7) - 1] {
                let bits = (code as u64) << (64 - len as u32);
                assert_eq!(run_before(bits, zeros), (len as u32, value as usize));
            }
        }
        for bits in 0..64u8 {
            let found = COEFF_TOKEN_NC8
                .iter()
                .find(|(_, code, _)| *code == bits as u32);
            let got = coeff_token((bits as u64) << 58, CoeffToken::Nc(8)).ok();
            let of = |v: u16| (6, v as usize >> 2, v as usize & 3);
            assert_eq!(got, found.map(|&(_, _, v)| of(v)));
        }
    }

    #[test]
    fn long_levels() {
        // One coefficient (TotalCoeff 1, TrailingOnes 0), then its level.
        for (level, code) in [
            (-8, "00000000000001"),
            // Prefix 14 with a suffix of 4 bits: levelCode 14 + 2 + 5.
            (-11, "0000000000000010101"),
            // Prefix 15 with 12 bits: levelCode 15 + 15 + 2 + 100.
            (67, "0000000000000001000001100100"),
            // Prefix 16 with 13 bits: 15 + 15 + 2 + 4096 + 7.
            (-2068, "00000000000000001 0000000000111"),
        ] {
            let mut w = W { bits: Vec::new() };
            // total_zeros 0 is 1.
            for part in ["000101", &code.replace(' ', "")[..], "1"] {
                w.push(part);
            }
            let data = w.bytes();
            let mut got = Vec::new();
            let mut r = BitReader::new(&data);
            let table = CoeffToken::Nc(0);
            read(&mut r, table, 16, |i, l| got.push((i, l))).unwrap();
            assert_eq!(got, [(0, level)], "{code}");
        }
    }
}
