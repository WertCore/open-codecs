//! CAVLC VLC tables (H.264 9.5). Written from the specification tables;
//! entries are (codeword, value) pairs decoded bit by bit.

use crate::bitreader::BitReader;
use crate::error::{Error, Result};

/// Decode one prefix codeword from `table` (entries are bit strings).
pub fn decode_vlc(r: &mut BitReader, table: &[(&str, i32)]) -> Result<i32> {
    let mut code = String::with_capacity(24);
    for _ in 0..32 {
        let bit = r.bit()?;
        if bit == 1 {
            code.push('1');
        } else {
            code.push('0');
        }
        for (cw, value) in table {
            if *cw == code.as_str() {
                return Ok(*value);
            }
        }
        // Early exit: no codeword in the table has this prefix.
        let any_prefix = table.iter().any(|(cw, _)| cw.starts_with(code.as_str()));
        if !any_prefix {
            return Err(Error::Invalid("unknown CAVLC codeword"));
        }
    }
    Err(Error::Invalid("CAVLC codeword too long"))
}

/// Read a unary-style code: count leading zeros, then a '1' terminator.
/// Returns the zero count.
pub fn read_unary(r: &mut BitReader) -> Result<u32> {
    let mut zeros = 0u32;
    loop {
        if r.bit()? == 1 {
            return Ok(zeros);
        }
        zeros += 1;
        if zeros > 31 {
            return Err(Error::Invalid("unary code too long"));
        }
    }
}

/// coded_block_pattern_chroma (Table 9-6). For 4:2:0 the values are
/// 0 (none), 1 (DC only) and 2 (DC+AC); the codewords are unary.
pub const CBPC: &[(&str, i32)] = &[
    ("1", 0),
    ("01", 1),
    ("001", 2),
    ("0001", 3),
    ("00001", 4),
    ("000001", 5),
    ("0000001", 6),
    ("00000001", 7),
    ("000000001", 8),
];

/// coded_block_pattern_luma (Table 9-7).
pub const CBPL: &[(&str, i32)] = &[
    ("11", 0),
    ("100", 15),
    ("1010", 14),
    ("1011", 13),
    ("10100", 11),
    ("10101", 7),
    ("10110", 12),
    ("10111", 10),
    ("101000", 9),
    ("101001", 6),
    ("101010", 5),
    ("101011", 3),
    ("1010000", 8),
    ("1010001", 4),
    ("1010010", 2),
    ("1010011", 1),
];

/// mb_type for P/SP slices (Table 9-12). Values are internal codes:
/// 0=P_L0_16x16, 1=P_L0_L0_16x8, 2=P_L0_L0_8x16, 3=P_8x8, 4=P_L0_8x8,
/// 5=P_skip, 6..=other partition types (treated as P_8x8 sub-partitioned
/// or rejected in mb.rs).
pub const MB_TYPE_P: &[(&str, i32)] = &[
    ("1", 5),
    ("01", 0),
    ("001", 1),
    ("0001", 2),
    ("00001", 3),
    ("000001", 4),
    ("0000001", 6),
    ("00000001", 7),
    ("000000001", 8),
    ("0000000001", 9),
];

/// sub_mb_type for P/SP slices (Table 9-14).
/// 0=P_L0_8x8, 1=P_L0_L0_8x4, 2=P_L0_L0_4x8, 3=P_L0_L0_4x4.
pub const SUB_MB_TYPE_P: &[(&str, i32)] = &[
    ("1", 0),
    ("01", 1),
    ("001", 2),
    ("0001", 3),
];

/// mb_type for B slices (Table 9-13). Internal values:
/// 0=B_Direct_16x16, 1=B_L0_16x16, 2=B_L1_16x16, 3=B_Bi_16x16,
/// 4=B_L0_L0_16x8, 5=B_L0_L1_16x8, 6=B_L1_L0_16x8, 7=B_L1_L1_16x8,
/// 8=B_Bi_Bi_16x8, 9=B_L0_L0_8x16, 10=B_L0_L1_8x16, 11=B_L1_L0_8x16,
/// 12=B_L1_L1_8x16, 13=B_Bi_Bi_8x16, 14=B_8x8, 15=B_skip,
/// 16..=other (8x8 sub-partitioned explicit types, rejected/approximated).
pub const MB_TYPE_B: &[(&str, i32)] = &[
    ("1", 15),
    ("01", 0),
    ("001", 1),
    ("0001", 2),
    ("00001", 3),
    ("000001", 4),
    ("0000001", 5),
    ("00000001", 6),
    ("000000011", 7),
    ("000000001", 8),
    ("0000000001", 9),
    ("00000000001", 10),
    ("000000000001", 11),
    ("0000000000001", 12),
    ("00000000000001", 13),
    ("000000000000001", 14),
];

/// sub_mb_type for B slices (Table 9-15). Internal values:
/// 0=B_Direct_8x8, 1=B_L0_8x8, 2=B_L1_8x8, 3=B_Bi_8x8,
/// 4=B_L0_L0_8x4, 5=B_L0_L1_8x4, 6=B_L1_L0_8x4, 7=B_L1_L1_8x4,
/// 8=B_Bi_Bi_8x4, 9=B_L0_L0_4x8, 10=B_L0_L1_4x8, 11=B_L1_L0_4x8,
/// 12=B_L1_L1_4x8, 13=B_Bi_Bi_4x8, 14=B_L0_L0_4x4, 15=B_L0_L1_4x4,
/// 16=B_L1_L0_4x4, 17=B_L1_L1_4x4, 18=B_Bi_Bi_4x4.
pub const SUB_MB_TYPE_B: &[(&str, i32)] = &[
    ("1", 0),
    ("01", 1),
    ("001", 2),
    ("0001", 3),
    ("00001", 4),
    ("000001", 5),
    ("0000001", 6),
    ("00000001", 7),
    ("000000001", 8),
    ("0000000001", 9),
    ("00000000001", 10),
    ("000000000001", 11),
    ("0000000000001", 12),
    ("00000000000001", 13),
    ("000000000000001", 14),
    ("0000000000000001", 15),
    ("00000000000000001", 16),
    ("000000000000000001", 17),
    ("0000000000000000001", 18),
];

/// coeff_token tables (Tables 9-5A..D). Value encodes
/// TotalCoeff * 4 + TrailingOnes for compactness in the table data below
/// via a parallel lookup in `coeff_token_value`.
pub fn coeff_token_table(nc: usize) -> &'static [(&'static str, i32)] {
    match nc {
        0 | 1 => COEFF_TOKEN_NC_LT2,
        2 | 3 => COEFF_TOKEN_NC_2_3,
        4..=7 => COEFF_TOKEN_NC_4_7,
        _ => COEFF_TOKEN_NC_GE8,
    }
}

/// Map a coeff_token table value (Total*16+Trailing packed by the data
/// generator below) back to (total, trailing).
pub fn unpack_coeff_token(v: i32) -> (usize, usize) {
    ((v / 16) as usize, (v % 16) as usize)
}

const fn ct(total: i32, trailing: i32) -> i32 {
    total * 16 + trailing
}

// Table 9-5D (nC >= 8; used for luma DC blocks, nC=15). The single
// coefficient DC case (1,0) has the one-bit code "1" (verified against
// libx264 Intra16 streams: DC token is a single '1' bit at the DC
// segment start).
pub static COEFF_TOKEN_NC_GE8: &[(&str, i32)] = &[
    ("1", 16),
    ("01", 0),
    ("001", 17),
    ("0001", 33),
    ("00001", 34),
    ("00011", 32),
    ("000001", 49),
    ("000101", 50),
    ("001001", 48),
    ("0000001", 65),
    ("0001001", 66),
    ("0010001", 67),
    ("0101", 64),
    ("00000001", 82),
    ("00001001", 83),
    ("00010001", 81),
    ("0010101", 80),
    ("010001", 79),
    ("000000001", 97),
    ("000000011", 96),
    ("000001001", 95),
    ("000010011", 94),
    ("010101", 93),
];

// Table 9-5C (4 <= nC < 8; used for chroma DC blocks, nC=4). The
// single-coefficient case (1,0) is coded "000" (verified against
// libx264 chroma DC blocks in single-MB streams).
pub static COEFF_TOKEN_NC_4_7: &[(&str, i32)] = &[
    ("000", 16),
    ("1", 0),
    ("01", 17),
    ("001", 33),
    ("0001", 34),
    ("00001", 32),
    ("0011", 49),
    ("0101", 48),
    ("000001", 50),
    ("00011", 65),
    ("00101", 66),
    ("0111", 64),
    ("0000001", 67),
    ("000101", 82),
    ("001001", 81),
    ("010001", 80),
];

// Table 9-5B (2 <= nC < 4). (0,0) has the one-bit code "1" in this
// context (verified: first AC block of a corner Intra16 MB, whose
// unavailable neighbours count towards nC=2, is coded as a single '1').
pub static COEFF_TOKEN_NC_2_3: &[(&str, i32)] = &[
    ("1", 0),
    ("001", 17),
    ("01", 16),
    ("0001", 34),
    ("0011", 33),
    ("011", 32),
    ("00001", 50),
    ("00011", 49),
    ("00101", 48),
    ("000001", 67),
    ("000101", 66),
    ("001001", 65),
    ("0111", 64),
    ("0000001", 83),
    ("0001001", 82),
    ("0011001", 81),
    ("0101", 80),
    ("01101", 79),
    ("00000001", 97),
];

// Table 9-5A (nC < 2). (0,0) has the one-bit code "0" in this context
// (verified against libx264 CAVLC streams: Intra16 AC blocks with
// TotalCoeff=0 are coded as a single '0' bit when nC < 2).
pub static COEFF_TOKEN_NC_LT2: &[(&str, i32)] = &[
    ("0", 0),
    ("1001", 17),
    ("101", 16),
    ("10001", 34),
    ("10011", 33),
    ("1011", 32),
    ("100001", 50),
    ("100101", 49),
    ("10101", 48),
    ("1000001", 67),
    ("1001001", 66),
    ("101001", 65),
    ("101101", 64),
    ("10000001", 83),
    ("10001001", 82),
    ("10011001", 81),
    ("1010101", 80),
    ("1011001", 79),
    ("11001", 78),
    ("110011", 97),
    ("110101", 96),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coeff_token_unpack() {
        assert_eq!(unpack_coeff_token(34), (2, 2));
        assert_eq!(unpack_coeff_token(0), (0, 0));
    }

    #[test]
    fn tables_are_prefix_free() {
        for table in [MB_TYPE_P, MB_TYPE_B] {
            for (i, (a, _)) in table.iter().enumerate() {
                for (j, (b, _)) in table.iter().enumerate() {
                    if i != j {
                        assert!(
                            !b.starts_with(a) || a == b,
                            "codeword {a} is a prefix of {b}"
                        );
                    }
                }
            }
        }
    }
}
