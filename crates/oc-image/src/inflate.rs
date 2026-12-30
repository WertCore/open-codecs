//! RFC 1950/1951 zlib + DEFLATE decoder, written from the spec.
//! Also carries the CRC-32 and Adler-32 checksums used by PNG/zlib.

pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

pub fn adler32(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    bit: u32,
    nbits: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Bits { data, pos, bit: 0, nbits: 0 }
    }

    fn need(&mut self, n: u32) -> Result<(), String> {
        while self.nbits < n {
            let b = *self.data.get(self.pos).ok_or("deflate: unexpected end of data")?;
            self.pos += 1;
            self.bit |= (b as u32) << self.nbits;
            self.nbits += 8;
        }
        Ok(())
    }

    fn read(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.need(n)?;
        let value = self.bit & ((1u32 << n) - 1);
        self.bit >>= n;
        self.nbits -= n;
        Ok(value)
    }

    fn bit(&mut self) -> Result<u32, String> {
        self.read(1)
    }

    fn align(&mut self) {
        let drop = self.nbits % 8;
        self.bit >>= drop;
        self.nbits -= drop;
    }

    fn read_byte_aligned(&mut self) -> Result<u8, String> {
        if self.nbits >= 8 {
            let b = (self.bit & 0xff) as u8;
            self.bit >>= 8;
            self.nbits -= 8;
            return Ok(b);
        }
        let b = *self.data.get(self.pos).ok_or("deflate: unexpected end of data")?;
        self.pos += 1;
        Ok(b)
    }
}

/// Canonical Huffman table in the "puff" representation.
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                return Err("deflate: Huffman code too long".into());
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for len in 1..16 {
            offsets[len] = total;
            total += counts[len];
        }
        let mut symbols = vec![0u16; total as usize];
        for (symbol, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                symbols[idx] = symbol as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Huffman { counts, symbols })
    }

    fn decode(&self, bits: &mut Bits) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..16 {
            code |= bits.bit()? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("deflate: invalid Huffman code".into())
    }
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];

/// Inflate raw DEFLATE data starting at `pos` in `data`.  Returns the
/// output and the byte offset just past the compressed stream.
pub fn inflate_at(data: &[u8], start: usize) -> Result<(Vec<u8>, usize), String> {
    let mut bits = Bits::new(data, start);
    let mut out: Vec<u8> = Vec::new();
    loop {
        let final_block = bits.bit()? != 0;
        let btype = bits.read(2)?;
        match btype {
            0 => {
                bits.align();
                let len = bits.read_byte_aligned()? as usize
                    | (bits.read_byte_aligned()? as usize) << 8;
                let nlen = bits.read_byte_aligned()? as usize
                    | (bits.read_byte_aligned()? as usize) << 8;
                if len != (!nlen & 0xffff) {
                    return Err("deflate: stored block length mismatch".into());
                }
                for _ in 0..len {
                    let b = bits.read_byte_aligned()?;
                    out.push(b);
                }
            }
            1 | 2 => {
                let (lit, dist) = if btype == 1 {
                    let mut lit_lengths = [0u8; 288];
                    for (i, v) in lit_lengths.iter_mut().enumerate() {
                        *v = match i {
                            0..=143 => 8,
                            144..=255 => 9,
                            256..=279 => 7,
                            _ => 8,
                        };
                    }
                    let dist_lengths = [5u8; 32];
                    (Huffman::new(&lit_lengths)?, Huffman::new(&dist_lengths)?)
                } else {
                    let hlit = bits.read(5)? as usize + 257;
                    let hdist = bits.read(5)? as usize + 1;
                    let hclen = bits.read(4)? as usize + 4;
                    const ORDER: [usize; 19] = [
                        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                    ];
                    let mut cl_lengths = [0u8; 19];
                    for &idx in ORDER.iter().take(hclen) {
                        cl_lengths[idx] = bits.read(3)? as u8;
                    }
                    let cl = Huffman::new(&cl_lengths)?;
                    let mut lengths = vec![0u8; hlit + hdist];
                    let mut i = 0usize;
                    while i < lengths.len() {
                        let sym = cl.decode(&mut bits)?;
                        match sym {
                            0..=15 => {
                                lengths[i] = sym as u8;
                                i += 1;
                            }
                            16 => {
                                if i == 0 {
                                    return Err("deflate: repeat with no previous length".into());
                                }
                                let prev = lengths[i - 1];
                                let repeat = bits.read(2)? as usize + 3;
                                for _ in 0..repeat {
                                    if i >= lengths.len() {
                                        return Err("deflate: code length overflow".into());
                                    }
                                    lengths[i] = prev;
                                    i += 1;
                                }
                            }
                            17 => {
                                let repeat = bits.read(3)? as usize + 3;
                                for _ in 0..repeat {
                                    if i >= lengths.len() {
                                        return Err("deflate: code length overflow".into());
                                    }
                                    lengths[i] = 0;
                                    i += 1;
                                }
                            }
                            18 => {
                                let repeat = bits.read(7)? as usize + 11;
                                for _ in 0..repeat {
                                    if i >= lengths.len() {
                                        return Err("deflate: code length overflow".into());
                                    }
                                    lengths[i] = 0;
                                    i += 1;
                                }
                            }
                            _ => return Err("deflate: bad code length symbol".into()),
                        }
                    }
                    if lengths[256] == 0 {
                        return Err("deflate: missing end-of-block code".into());
                    }
                    (Huffman::new(&lengths[..hlit])?, Huffman::new(&lengths[hlit..])?)
                };
                loop {
                    let sym = lit.decode(&mut bits)? as usize;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let idx = sym - 257;
                        if idx >= LENGTH_BASE.len() {
                            return Err("deflate: invalid length symbol".into());
                        }
                        let len = LENGTH_BASE[idx] as usize
                            + bits.read(LENGTH_EXTRA[idx] as u32)? as usize;
                        let didx = dist.decode(&mut bits)? as usize;
                        if didx >= DIST_BASE.len() {
                            return Err("deflate: invalid distance symbol".into());
                        }
                        let distance = DIST_BASE[didx] as usize
                            + bits.read(DIST_EXTRA[didx] as u32)? as usize;
                        if distance == 0 || distance > out.len() {
                            return Err("deflate: distance beyond output".into());
                        }
                        for _ in 0..len {
                            let b = out[out.len() - distance];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err("deflate: invalid block type".into()),
        }
        if final_block {
            break;
        }
    }
    // Rewind to the byte boundary; any whole bytes still buffered in
    // `bit` were already advanced past in `pos`, so give them back.
    bits.align();
    let unread_bytes = (bits.nbits / 8) as usize;
    Ok((out, bits.pos - unread_bytes))
}

/// Inflate a zlib (RFC 1950) stream, verifying the header and Adler-32.
pub fn zlib_decode(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("zlib: stream too short".into());
    }
    let cmf = data[0];
    let flg = data[1];
    if cmf & 0x0f != 8 || (cmf >> 4) > 7 {
        return Err("zlib: unsupported compression method".into());
    }
    if (((cmf as u16) << 8) | flg as u16) % 31 != 0 {
        return Err("zlib: header check failed".into());
    }
    let start = if flg & 0x20 != 0 { 6 } else { 2 };
    if data.len() < start {
        return Err("zlib: truncated dictionary header".into());
    }
    let (out, end) = inflate_at(data, start)?;
    if end + 4 > data.len() {
        return Err("zlib: missing checksum".into());
    }
    let expected = u32::from_be_bytes([data[end], data[end + 1], data[end + 2], data[end + 3]]);
    if adler32(&out) != expected {
        return Err("zlib: Adler-32 mismatch".into());
    }
    Ok(out)
}
