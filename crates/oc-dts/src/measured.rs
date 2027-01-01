//! Constants that TS 102 114 requires but does not print.
//!
//! The standard gives the shape, scale and use of the two vector code books of
//! annex D.10, and prints the first value of the first, but omits the rest
//! ("due to its extensive size, this table is not included here"). It also
//! does not say that the core of a lossless stream interpolates its LFE
//! channel with another filter than the one in D.8. `measured.bin` holds
//! values measured from the output of other decoders; `docs/dts.md` describes
//! how, and what shows that they are right.

static DATA: &[u8; 66560] = include_bytes!("measured.bin");
const HIGH_FREQUENCY: usize = 4096 * 8;
const LFE: usize = HIGH_FREQUENCY + 1024 * 32;

/// D.10.1: predictor coefficients scaled by 2^13, the first applying to the
/// most recent sample. `index` has 12 bits.
pub fn adpcm(index: usize) -> [i32; 4] {
    let v = &DATA[index * 8..index * 8 + 8];
    std::array::from_fn(|i| i16::from_le_bytes([v[2 * i], v[2 * i + 1]]) as i32)
}

/// D.10.2: 32 subband samples scaled by 2^4. `index` has 10 bits.
pub fn high_frequency(index: usize) -> [i32; 32] {
    let start = HIGH_FREQUENCY + index * 32;
    let v = &DATA[start..start + 32];
    std::array::from_fn(|i| v[i] as i8 as i32)
}

/// The LFE interpolation filter by 64 behind lossless residuals, scaled by
/// 2^23. The file has the first half of its 512 symmetric taps.
pub fn lossless_lfe_filter() -> [i32; 512] {
    std::array::from_fn(|i| {
        let at = LFE + 4 * i.min(511 - i);
        i32::from_le_bytes([DATA[at], DATA[at + 1], DATA[at + 2], DATA[at + 3]])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_printed_value_is_there_and_the_file_is_intact() {
        assert_eq!(adpcm(0)[0], 9928);
        assert_eq!(high_frequency(0), [0; 32]);
        // Guards the binary file against accidental edits.
        assert_eq!(crate::crc::crc16(DATA), 0xd242);
    }

    #[test]
    fn the_lfe_filter_passes_a_constant() {
        let filter = lossless_lfe_filter();
        for phase in 0..64 {
            let sum: i32 = filter.iter().skip(phase).step_by(64).sum();
            assert!((sum - (1 << 23)).abs() < 4000);
        }
    }
}
