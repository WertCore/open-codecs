//! DEFLATE (RFC 1951) and zlib (RFC 1950) decompression, for the containers that
//! have compressed parts: generically compressed HEIF items and the movie
//! headers of old QuickTime files.
//!
//! A few bytes can expand to a thousand times as many, so the caller has to say
//! how much the data can be at most.

pub type Result<T> = std::result::Result<T, Failed>;

/// Why a stream could not be decompressed, and how much had come out until then,
/// for who limits the work of many streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Failed {
    pub reason: &'static str,
    pub made: usize,
}

/// No caller gets more than this, whatever limit it gives.
pub const MOST: usize = 1 << 30;

const TOO_LONG: &str = "compressed data is longer than it can be";

type Step<T> = std::result::Result<T, &'static str>;

fn err<T>(reason: &'static str) -> Step<T> {
    Err(reason)
}

/// Decompresses a zlib stream (RFC 1950) of at most `limit` bytes. Returns them
/// and how much of `data` the stream took. The checksum is not compared.
pub fn zlib(data: &[u8], limit: usize) -> Result<(Vec<u8>, usize)> {
    let Some(body) = data.get(2..) else {
        let reason = "truncated zlib stream";
        return Err(Failed { reason, made: 0 });
    };
    let (out, used) = inflate(body, limit)?;
    // 2-byte zlib header + 4-byte Adler-32 trailer.
    Ok((out, used + 2 + 4))
}

/// Decompresses a DEFLATE stream (RFC 1951) of at most `limit` bytes. Returns
/// them and how much of `data` the stream took.
pub fn inflate(data: &[u8], limit: usize) -> Result<(Vec<u8>, usize)> {
    let mut out = Vec::new();
    match inflate_to(data, limit.min(MOST), &mut out) {
        Ok(used) => Ok((out, used)),
        Err(reason) => Err(Failed {
            reason,
            made: out.len(),
        }),
    }
}

fn inflate_to(data: &[u8], limit: usize, out: &mut Vec<u8>) -> Step<usize> {
    struct Bits<'a> {
        data: &'a [u8],
        pos: usize,
    }
    impl Bits<'_> {
        fn bit(&mut self) -> Step<u32> {
            if self.pos >= self.data.len() * 8 {
                return err("deflate stream ends unexpectedly");
            }
            let b = (self.data[self.pos >> 3] >> (self.pos & 7)) & 1;
            self.pos += 1;
            Ok(b as u32)
        }
        fn bits(&mut self, n: u32) -> Step<u32> {
            let mut v = 0u32;
            for i in 0..n {
                v |= self.bit()? << i;
            }
            Ok(v)
        }
        fn align_byte(&mut self) {
            self.pos = (self.pos + 7) / 8 * 8;
        }
    }

    struct Huffman {
        // canonical decoding tables via (code, len) sorted lookup by
        // walking bits MSB-first (codes are stored reversed on the wire).
        counts: [u16; 16],
        symbols: Vec<u16>,
    }

    impl Huffman {
        fn new(lengths: &[u8]) -> Huffman {
            let mut counts = [0u16; 16];
            for &l in lengths {
                counts[l as usize] += 1;
            }
            counts[0] = 0;
            let mut offsets = [0u16; 16];
            for i in 1..16 {
                offsets[i] = offsets[i - 1] + counts[i - 1];
            }
            let mut symbols = vec![0u16; lengths.iter().filter(|&&l| l > 0).count()];
            for (sym, &l) in lengths.iter().enumerate() {
                if l > 0 {
                    symbols[offsets[l as usize] as usize] = sym as u16;
                    offsets[l as usize] += 1;
                }
            }
            Huffman { counts, symbols }
        }

        fn decode(&self, br: &mut Bits<'_>) -> Step<u16> {
            let mut code: i32 = 0;
            let mut first: i32 = 0;
            let mut index: i32 = 0;
            for len in 1..16 {
                code |= br.bit()? as i32;
                let count = self.counts[len] as i32;
                if code - first < count {
                    return Ok(self.symbols[(index + (code - first)) as usize]);
                }
                index += count;
                first = (first + count) << 1;
                code <<= 1;
            }
            err("invalid deflate Huffman code")
        }
    }

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    let mut br = Bits { data, pos: 0 };
    loop {
        let bfinal = br.bits(1)?;
        let btype = br.bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let byte_pos = br.pos / 8;
                if byte_pos + 4 > data.len() {
                    return err("truncated deflate stored block");
                }
                let len = u16::from_le_bytes([data[byte_pos], data[byte_pos + 1]]) as usize;
                if byte_pos + 4 + len > data.len() {
                    return err("truncated deflate stored block");
                }
                if len > limit - out.len() {
                    return err(TOO_LONG);
                }
                out.extend_from_slice(&data[byte_pos + 4..byte_pos + 4 + len]);
                br.pos = (byte_pos + 4 + len) * 8;
            }
            1 | 2 => {
                let (lit, dist) = if btype == 1 {
                    let mut lit_lengths = [0u8; 288];
                    for (i, l) in lit_lengths.iter_mut().enumerate() {
                        *l = match i {
                            0..=143 => 8,
                            144..=255 => 9,
                            256..=279 => 7,
                            _ => 8,
                        };
                    }
                    let dist_lengths = [5u8; 32];
                    (Huffman::new(&lit_lengths), Huffman::new(&dist_lengths))
                } else {
                    let hlit = br.bits(5)? as usize + 257;
                    let hdist = br.bits(5)? as usize + 1;
                    let hclen = br.bits(4)? as usize + 4;
                    const ORDER: [usize; 19] = [
                        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                    ];
                    let mut code_lengths = [0u8; 19];
                    for i in 0..hclen {
                        code_lengths[ORDER[i]] = br.bits(3)? as u8;
                    }
                    let code_huff = Huffman::new(&code_lengths);
                    let total = hlit + hdist;
                    let mut lengths = vec![0u8; total];
                    let mut i = 0usize;
                    while i < total {
                        let sym = code_huff.decode(&mut br)?;
                        match sym {
                            0..=15 => {
                                lengths[i] = sym as u8;
                                i += 1;
                            }
                            16 => {
                                if i == 0 {
                                    return err("deflate repeat with no previous length");
                                }
                                let prev = lengths[i - 1];
                                let repeat = 3 + br.bits(2)? as usize;
                                if i + repeat > total {
                                    return err("deflate length repeat overruns");
                                }
                                for _ in 0..repeat {
                                    lengths[i] = prev;
                                    i += 1;
                                }
                            }
                            17 => {
                                let repeat = 3 + br.bits(3)? as usize;
                                i += repeat;
                            }
                            _ => {
                                let repeat = 11 + br.bits(7)? as usize;
                                i += repeat;
                            }
                        }
                    }
                    if i > total {
                        return err("deflate length repeat overruns");
                    }
                    (
                        Huffman::new(&lengths[..hlit]),
                        Huffman::new(&lengths[hlit..]),
                    )
                };
                loop {
                    let sym = lit.decode(&mut br)?;
                    if out.len() > limit {
                        return err(TOO_LONG);
                    }
                    match sym {
                        0..=255 => out.push(sym as u8),
                        256 => break,
                        257..=285 => {
                            let li = (sym - 257) as usize;
                            let length = LEN_BASE[li] as usize + br.bits(LEN_EXTRA[li])? as usize;
                            let dsym = dist.decode(&mut br)? as usize;
                            if dsym >= 30 {
                                return err("deflate distance symbol out of range");
                            }
                            let distance =
                                DIST_BASE[dsym] as usize + br.bits(DIST_EXTRA[dsym])? as usize;
                            if distance > out.len() {
                                return err("deflate distance too far back");
                            }
                            let start = out.len() - distance;
                            for k in 0..length {
                                let b = out[start + k];
                                out.push(b);
                            }
                        }
                        _ => return err("deflate literal/length symbol out of range"),
                    }
                }
            }
            _ => return err("deflate reserved block type"),
        }
        if bfinal == 1 {
            break;
        }
    }
    if out.len() > limit {
        return err(TOO_LONG);
    }
    Ok(br.pos.div_ceil(8))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// "abc" nine times, as zlib writes it.
    const TEXT: [u8; 13] = [
        0x78, 0xda, 0x4b, 0x4c, 0x4a, 0x4e, 0xc4, 0x81, 0x00, 0x90, 0xbd, 0x0a, 0x57,
    ];

    #[test]
    fn stays_within_the_limit() {
        let stored = [1, 5, 0, 0xFA, 0xFF, 1, 2, 3, 4, 5];
        assert_eq!(inflate(&stored, 5), Ok((vec![1, 2, 3, 4, 5], 10)));
        assert!(inflate(&stored, 4).is_err());
        // A literal and copies of it, over and over.
        let copies = [
            0xed, 0xc1, 0x31, 0x01, 0x00, 0x00, 0x00, 0xc2, 0xa0, 0xac, 0xeb, 0x5f, 0xc2, 0x18,
            0x3e, 0x40, 0x01, 0x00, 0x00, 0x00, 0x6f, 0x03,
        ];
        assert_eq!(inflate(&copies, 4000), Ok((vec![b'a'; 4000], copies.len())));
        let failed = inflate(&copies, 3999).unwrap_err();
        assert!((3999..4300).contains(&failed.made), "{failed:?}");
        assert_eq!(zlib(&TEXT, 27), Ok((b"abc".repeat(9), TEXT.len())));
    }

    #[test]
    fn damaged_streams_are_errors() {
        for cut in 0..TEXT.len() - 4 {
            assert!(zlib(&TEXT[..cut], 1000).is_err(), "cut at {cut}");
        }
        assert!(inflate(&[7], 10).is_err(), "a reserved type of block");
        let mut state = 1u32;
        for _ in 0..200_000 {
            let noise: Vec<u8> = (0..12)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 24) as u8
                })
                .collect();
            if let Ok((out, used)) = inflate(&noise, 300) {
                assert!(out.len() <= 300 && used <= noise.len());
            }
        }
    }
}
