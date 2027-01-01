//! CRC-16 of annex B: x^16 + x^12 + x^5 + 1, preset to all ones.

const fn table() -> [u16; 256] {
    let mut out = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let mut v = (i as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            v = if v & 0x8000 != 0 {
                (v << 1) ^ 0x1021
            } else {
                v << 1
            };
            bit += 1;
        }
        out[i] = v;
        i += 1;
    }
    out
}

static TABLE: [u16; 256] = table();

/// The checksum of `data`; zero when `data` ends with its own checksum.
pub fn crc16(data: &[u8]) -> u16 {
    data.iter().fold(0xffff, |crc, &byte| {
        (crc << 8) ^ TABLE[((crc >> 8) as u8 ^ byte) as usize]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_published_check_value_and_cancels_itself() {
        // CRC-16 with this polynomial and preset over "123456789".
        assert_eq!(crc16(b"123456789"), 0x29b1);
        assert_eq!(crc16(b"123456789\x29\xb1"), 0);
    }
}
