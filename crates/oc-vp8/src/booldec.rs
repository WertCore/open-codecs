//! VP8 boolean (arithmetic) decoder (RFC 6386 section 7.3) and tree
//! coding (section 8.1).
//!
//! The arithmetic is that of section 7.3, but the bits wait in a 64-bit
//! window instead of being shifted in one at a time: the byte that is
//! compared with the split sits at the top, and what follows it in the
//! partition below. Past its end a partition reads as zeros.
//!
//! Tree-coded values use the section 8.1 layout: `i` starts at the
//! root (0); at each node the bit is decoded with probability
//! `probs[i >> 1]` and `i = tree[i + bit]`; a non-positive entry is a
//! leaf whose value is `-entry`. Probabilities are constant during
//! tree reads (section 8.1) — VP8 has no per-symbol adaptation.

#[derive(Clone)]
pub struct BoolDecoder<'a> {
    /// Bytes that are not in the window yet.
    data: &'a [u8],
    window: u64,
    /// Bits of the window that count, from the top.
    valid: u32,
    /// 128..=255 between two symbols.
    range: u32,
}

/// How far a decoder has come, without the data.
#[derive(Clone, Copy, Debug)]
pub struct Position {
    /// Bytes of the data that are not in the window yet.
    left: usize,
    window: u64,
    valid: u32,
    range: u32,
}

impl<'a> BoolDecoder<'a> {
    pub fn position(&self) -> Position {
        Position {
            left: self.data.len(),
            window: self.window,
            valid: self.valid,
            range: self.range,
        }
    }

    /// Goes on in the same data as the decoder that `position` is from.
    pub fn resume(data: &'a [u8], position: Position) -> Self {
        BoolDecoder {
            data: &data[data.len() - position.left..],
            window: position.window,
            valid: position.valid,
            range: position.range,
        }
    }

    pub fn new(data: &'a [u8]) -> Self {
        BoolDecoder {
            data,
            window: 0,
            valid: 0,
            range: 255,
        }
    }

    /// Fills the window. Nothing here takes a pointer to the decoder, so that a
    /// local one can stay in registers.
    #[inline(always)]
    fn fill(&mut self) {
        let next = match self.data.get(..8) {
            Some(next) => u64::from_be_bytes(next.try_into().unwrap()),
            None => last_bytes(self.data),
        };
        // The bits of a byte that only fits in part are put in again by the
        // next call, to the same place.
        self.window |= next >> self.valid;
        let taken = (64 - self.valid) / 8;
        self.data = self.data.get(taken as usize..).unwrap_or(&[]);
        self.valid += taken * 8;
    }

    /// Decode one boolean symbol with the given probability
    /// (probability of a 0 bit, P(0), scaled by 256; RFC 6386 s7.3).
    #[inline(always)]
    pub fn read(&mut self, prob: u8) -> bool {
        if self.valid < 8 {
            self.fill();
        }
        let split = 1 + (((self.range - 1) * prob as u32) >> 8);
        let at = (split as u64) << 56;
        let bit = self.window >= at;
        if bit {
            self.window -= at;
            self.range -= split;
        } else {
            self.range = split;
        }
        let shift = self.range.leading_zeros() - 24;
        self.range <<= shift;
        self.window <<= shift;
        self.valid -= shift;
        bit
    }

    #[inline]
    pub fn read_bool(&mut self, prob: u8) -> u32 {
        self.read(prob) as u32
    }

    /// Read one bit at probability 128 (RFC `bool_get_bit`).
    #[inline]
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
}

/// Less than 8 bytes, and zeros after them.
#[cold]
#[inline(never)]
fn last_bytes(data: &[u8]) -> u64 {
    let mut next = [0; 8];
    next[..data.len()].copy_from_slice(data);
    u64::from_be_bytes(next)
}

/// Read a tree-coded value (RFC 6386 section 8.1 `treed_read`).
/// `probs` are the interior-node probabilities, indexed by node >> 1;
/// they are not modified.
#[inline]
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Section 7.3 with one bit shifted in at a time.
    pub(crate) struct BitByBit<'a> {
        data: &'a [u8],
        pos: usize,
        value: u32,
        range: u32,
        shifted: u32,
    }

    impl<'a> BitByBit<'a> {
        pub(crate) fn new(data: &'a [u8]) -> Self {
            let byte = |i: usize| data.get(i).copied().unwrap_or(0) as u32;
            BitByBit {
                data,
                pos: 2,
                value: byte(0) << 8 | byte(1),
                range: 255,
                shifted: 0,
            }
        }

        pub(crate) fn read(&mut self, prob: u8) -> bool {
            let split = 1 + (((self.range - 1) * prob as u32) >> 8);
            let bit = self.value >= split << 8;
            if bit {
                self.value -= split << 8;
                self.range -= split;
            } else {
                self.range = split;
            }
            while self.range < 128 {
                self.value <<= 1;
                self.range <<= 1;
                self.shifted += 1;
                if self.shifted == 8 {
                    self.shifted = 0;
                    self.value |= self.data.get(self.pos).copied().unwrap_or(0) as u32;
                    self.pos += 1;
                }
            }
            bit
        }
    }

    #[test]
    fn the_window_reads_what_single_bits_read() {
        let mut x = 1u32;
        let mut random = || {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 24) as u8
        };
        for len in (0..40).chain([200, 1000]) {
            let data: Vec<u8> = (0..len).map(|_| random()).collect();
            let mut window = BoolDecoder::new(&data);
            let mut bits = BitByBit::new(&data);
            // Well past the end of the data, too.
            for i in 0..len * 12 + 100 {
                let prob = [random(), 128, 0, 255, 1][i % 5];
                assert_eq!(window.read(prob), bits.read(prob), "symbol {i} of {len} bytes");
            }
        }
    }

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
