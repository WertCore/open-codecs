//! The two vector code books of annex D.10.
//!
//! The standard gives their shape, scale and use, and prints the first value
//! of the first, but omits the rest ("due to its extensive size, this table
//! is not included here"). `codebooks.bin` holds values measured from the
//! output of two independent decoders; `docs/dts-code-books.md` describes how.

static BOOKS: &[u8; 65536] = include_bytes!("codebooks.bin");
const HIGH_FREQUENCY_START: usize = 4096 * 8;

/// D.10.1: predictor coefficients scaled by 2^13, the first applying to the
/// most recent sample. `index` has 12 bits.
pub fn adpcm(index: usize) -> [i32; 4] {
    let v = &BOOKS[index * 8..index * 8 + 8];
    std::array::from_fn(|i| i16::from_le_bytes([v[2 * i], v[2 * i + 1]]) as i32)
}

/// D.10.2: 32 subband samples scaled by 2^4. `index` has 10 bits.
pub fn high_frequency(index: usize) -> [i32; 32] {
    let start = HIGH_FREQUENCY_START + index * 32;
    let v = &BOOKS[start..start + 32];
    std::array::from_fn(|i| v[i] as i8 as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_printed_value_is_there_and_the_books_are_intact() {
        assert_eq!(adpcm(0)[0], 9928);
        assert_eq!(crate::crc::crc16(BOOKS), CHECK);
        assert_eq!(high_frequency(0), [0; 32]);
    }

    /// Guards the binary file against accidental edits.
    const CHECK: u16 = 0x63b0;
}
