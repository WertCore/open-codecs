//! VP8 boolean (arithmetic) decoder (RFC 6386 section 7.3) and tree
//! coding (section 8.1).
//!
//! The decoder state follows the reference formulation in RFC 6386
//! section 7.3 exactly: `value` is initialised from the first two
//! bytes of the partition, `range` starts at 255, and renormalisation
//! shifts `value` left, reloading a whole byte into the low bits
//! every eight shifts (`bit_count`). Probability 128 reads therefore
//! reproduce the underlying bytes MSB-first.
//!
//! Tree-coded values use the section 8.1 layout: `i` starts at the
//! root (0); at each node the bit is decoded with probability
//! `probs[i >> 1]` and `i = tree[i + bit]`; a non-positive entry is a
//! leaf whose value is `-entry`. Probabilities are constant during
//! tree reads (section 8.1) — VP8 has no per-symbol adaptation.

pub struct BoolDecoder<'a> {
    data: &'a [u8],
    /// Next byte index in `data` to reload into `value`.
    pos: usize,
    value: u32,
    range: u32,
    /// Bits shifted out of `value` since the last byte reload (0..8).
    bit_count: u32,
    /// Symbols decoded (diagnostics).
    pub symbols: usize,
}

impl<'a> BoolDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut value: u32 = 0;
        let n = data.len().min(2);
        for i in 0..n {
            value = (value << 8) | data[i] as u32;
        }
        if n < 2 {
            value <<= (2 - n) * 8;
        }
        BoolDecoder {
            data,
            pos: n,
            value,
            range: 255,
            bit_count: 0,
            symbols: 0,
        }
    }

    /// Decode one boolean symbol with the given probability
    /// (probability of a 0 bit, P(0), scaled by 256; RFC 6386 s7.3).
    pub fn read_bool(&mut self, prob: u8) -> u32 {
        self.symbols += 1;
        let split = 1 + (((self.range - 1) * prob as u32) >> 8);
        let bigsplit = split << 8;
        let bit = if self.value >= bigsplit {
            self.value -= bigsplit;
            self.range -= split;
            1
        } else {
            self.range = split;
            0
        };
        while self.range < 128 {
            self.value <<= 1;
            self.range <<= 1;
            self.bit_count += 1;
            if self.bit_count == 8 {
                self.bit_count = 0;
                let b = if self.pos < self.data.len() {
                    let byte = self.data[self.pos];
                    self.pos += 1;
                    byte
                } else {
                    0
                };
                self.value |= b as u32;
            }
        }
        bit
    }

    /// Read one bit at probability 128 (RFC `bool_get_bit`).
    pub fn read_bit(&mut self) -> u32 {
        self.read_bool(128)
    }

    /// Read an unsigned literal of `n` bits, most significant bit
    /// first, each bit at probability 128 (RFC `bool_get_uint`).
    pub fn read_literal(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit();
        }
        v
    }

    /// Read `n` magnitude bits followed by a sign bit (1 = negative),
    /// returning the signed value (RFC `bool_get_int`).
    pub fn read_int(&mut self, n: u32) -> i32 {
        let mag = self.read_literal(n) as i32;
        if self.read_bit() == 1 {
            -mag
        } else {
            mag
        }
    }

    /// Flag bit followed optionally by a signed magnitude
    /// (RFC `bool_maybe_get_int`): returns 0 when the flag is clear.
    pub fn read_maybe_int(&mut self, n: u32) -> i32 {
        if self.read_bit() == 1 {
            self.read_int(n)
        } else {
            0
        }
    }

    /// Bytes consumed so far from the underlying slice (the decoder
    /// may have read ahead while reloading `value`).
    pub fn bytes_read(&self) -> usize {
        self.pos
    }
}

/// Read a tree-coded value (RFC 6386 section 8.1 `treed_read`).
/// `probs` are the interior-node probabilities, indexed by node >> 1;
/// they are not modified.
pub fn treed_read(dec: &mut BoolDecoder, tree: &[i32], probs: &[u8]) -> u32 {
    let mut i: i32 = 0;
    loop {
        let bit = dec.read_bool(probs[(i >> 1) as usize]) as i32;
        i = tree[(i + bit) as usize];
        if i <= 0 {
            return (-i) as u32;
        }
    }
}

/// Read a tree-coded value starting at interior node `start`
/// (used for the coefficient tree with the EOB branch skipped after
/// a DCT_0 token, RFC 6386 section 13.3).
pub fn treed_read_from(dec: &mut BoolDecoder, tree: &[i32], probs: &[u8], start: i32) -> u32 {
    let mut i: i32 = start;
    loop {
        let bit = dec.read_bool(probs[(i >> 1) as usize]) as i32;
        i = tree[(i + bit) as usize];
        if i <= 0 {
            return (-i) as u32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prob128_reads_bytes_msb_first() {
        // Bytes from a libvpx-encoded keyframe partition (black-box
        // oracle stream): probability-128 reads reproduce the bytes.
        let data: [u8; 12] = [
            0x47, 0x08, 0x85, 0x85, 0x88, 0x85, 0x88, 0x48, 0x80, 0x20, 0x20, 0x00,
        ];
        let mut dec = BoolDecoder::new(&data);
        let mut got = Vec::new();
        for _ in 0..data.len() {
            let mut byte = 0u32;
            for _ in 0..8 {
                byte = (byte << 1) | dec.read_bool(128);
            }
            got.push(byte as u8);
        }
        assert_eq!(got, data.to_vec());
    }

    #[test]
    fn literal_reads_msb_first() {
        let mut dec = BoolDecoder::new(&[0b1011_0000, 0, 0, 0, 0]);
        assert_eq!(dec.read_literal(4), 0b1011);
        assert_eq!(dec.read_literal(1), 0);
    }

    #[test]
    fn treed_read_walks_tree() {
        // uv_mode_tree shape with probs all 128: bits 0 -> DC (0).
        let tree: [i32; 6] = [0, 2, -1, 4, -2, -3];
        let mut dec = BoolDecoder::new(&[0x00, 0x00, 0x00, 0x00]);
        assert_eq!(treed_read(&mut dec, &tree, &[128, 128, 128]), 0);
        // bits 1,0 -> V (1): stream bits 1000...
        let mut dec = BoolDecoder::new(&[0x80, 0x00, 0x00, 0x00]);
        assert_eq!(treed_read(&mut dec, &tree, &[128, 128, 128]), 1);
    }
}
