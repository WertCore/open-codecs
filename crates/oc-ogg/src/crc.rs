//! CRC-32 with the polynomial 0x04C11DB7, most significant bit first, from 0
//! and without a final inversion (RFC 3533, section 6).

const fn tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut byte = 0;
    while byte < 256 {
        let mut crc = (byte as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            crc = (crc << 1) ^ if crc >> 31 != 0 { 0x04C1_1DB7 } else { 0 };
            bit += 1;
        }
        tables[0][byte] = crc;
        byte += 1;
    }
    // tables[n] is for a byte with n more bytes after it.
    let mut n = 1;
    while n < 8 {
        let mut byte = 0;
        while byte < 256 {
            let before = tables[n - 1][byte];
            tables[n][byte] = (before << 8) ^ tables[0][(before >> 24) as usize];
            byte += 1;
        }
        n += 1;
    }
    tables
}

static TABLES: [[u32; 256]; 8] = tables();

pub fn update(mut crc: u32, bytes: &[u8]) -> u32 {
    let mut eights = bytes.chunks_exact(8);
    for eight in &mut eights {
        let first = crc.to_be_bytes();
        crc = (0..4).fold(0, |sum, i| {
            sum ^ TABLES[7 - i][(eight[i] ^ first[i]) as usize]
                ^ TABLES[3 - i][eight[i + 4] as usize]
        });
    }
    for &byte in eights.remainder() {
        crc = (crc << 8) ^ TABLES[0][((crc >> 24) as u8 ^ byte) as usize];
    }
    crc
}
