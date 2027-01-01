//! The checksums of frame headers (RFC 9639, 9.1.8) and frames (9.3).

const fn table8() -> [u8; 256] {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u8;
        let mut bit = 0;
        while bit < 8 {
            crc = (crc << 1) ^ (if crc & 0x80 != 0 { 0x07 } else { 0 });
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

/// Entry `i` of table `n` is the checksum of the byte `i` and `n` zeros.
const fn tables16() -> [[u16; 256]; 16] {
    let mut tables = [[0u16; 256]; 16];
    let mut i = 0;
    while i < 256 {
        let mut crc = (i as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            crc = (crc << 1) ^ (if crc & 0x8000 != 0 { 0x8005 } else { 0 });
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut n = 1;
    while n < 16 {
        let mut i = 0;
        while i < 256 {
            let before = tables[n - 1][i];
            tables[n][i] = (before << 8) ^ tables[0][(before >> 8) as usize];
            i += 1;
        }
        n += 1;
    }
    tables
}

static CRC8: [u8; 256] = table8();
static CRC16: [[u16; 256]; 16] = tables16();

pub fn crc8(data: &[u8]) -> u8 {
    data.iter()
        .fold(0, |crc, &byte| CRC8[(crc ^ byte) as usize])
}

pub fn crc16(data: &[u8]) -> u16 {
    let t = &CRC16;
    let mut crc = 0u16;
    let mut chunks = data.chunks_exact(16);
    for c in &mut chunks {
        let [a, b] = crc.to_be_bytes();
        crc = t[15][(c[0] ^ a) as usize]
            ^ t[14][(c[1] ^ b) as usize]
            ^ t[13][c[2] as usize]
            ^ t[12][c[3] as usize]
            ^ t[11][c[4] as usize]
            ^ t[10][c[5] as usize]
            ^ t[9][c[6] as usize]
            ^ t[8][c[7] as usize]
            ^ t[7][c[8] as usize]
            ^ t[6][c[9] as usize]
            ^ t[5][c[10] as usize]
            ^ t[4][c[11] as usize]
            ^ t[3][c[12] as usize]
            ^ t[2][c[13] as usize]
            ^ t[1][c[14] as usize]
            ^ t[0][c[15] as usize];
    }
    for &byte in chunks.remainder() {
        crc = (crc << 8) ^ t[0][((crc >> 8) as u8 ^ byte) as usize];
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_values() {
        // Of the catalogue entries CRC-8/SMBUS and CRC-16/UMTS.
        assert_eq!(crc8(b"123456789"), 0xf4);
        assert_eq!(crc16(b"123456789"), 0xfee8);
    }

    #[test]
    fn steps_of_sixteen_bytes_are_steps_of_one() {
        let data: Vec<u8> = (0..1000u32).map(|i| ((i * i) >> 3) as u8).collect();
        for len in [0, 1, 15, 16, 17, 31, 32, 33, 999] {
            let slow = data[..len].iter().fold(0u16, |crc, &byte| {
                (0..8).fold(crc ^ (byte as u16) << 8, |crc, _| {
                    (crc << 1) ^ if crc & 0x8000 != 0 { 0x8005 } else { 0 }
                })
            });
            assert_eq!(crc16(&data[..len]), slow);
        }
    }
}
