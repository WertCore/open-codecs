//! VP8 boolean (arithmetic) decoder (RFC 6386 section 9.2).
//!
//! The decoder state is a 32-bit `value`, an 8-bit `range` (255 initially)
//! and a byte position plus a one-byte bit queue used to refill `value`
//! one bit at a time during renormalisation. This refill formulation is
//! bit-equivalent to the count-based byte loading in the spec pseudocode:
//! stream bits enter `value` MSB-first, one per renormalisation shift.
//! Reading with probability 128 therefore yields the underlying bytes
//! MSB-first, which the unit tests check against a real encoder stream.

pub struct BoolDecoder<'a> {
    data: &'a [u8],
    /// Next byte of `data` to feed into the bit queue.
    pos: usize,
    value: u32,
    range: u32,
    /// Bits of the byte in `bitbuf` not yet consumed (MSB first).
    bitbuf: u32,
    bitcnt: u32,
    /// Symbols decoded (for diagnostics / bounds).
    pub symbols: usize,
}

impl<'a> BoolDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut value: u32 = 0;
        let n = data.len().min(4);
        for i in 0..n {
            value = (value << 8) | data[i] as u32;
        }
        if n < 4 {
            value <<= (4 - n) * 8;
        }
        BoolDecoder {
            data,
            pos: n,
            value,
            range: 255,
            bitbuf: 0,
            bitcnt: 0,
            symbols: 0,
        }
    }

    fn next_bit(&mut self) -> u32 {
        if self.bitcnt == 0 {
            self.bitbuf = if self.pos < self.data.len() {
                let b = self.data[self.pos] as u32;
                self.pos += 1;
                b
            } else {
                0
            };
            self.bitcnt = 8;
        }
        self.bitcnt -= 1;
        (self.bitbuf >> self.bitcnt) & 1
    }

    /// Decode one boolean symbol with the given probability (1..=254 by
    /// convention; 128 is an even split).
    pub fn read_bool(&mut self, prob: u8) -> u32 {
        self.symbols += 1;
        let split = 1 + (((self.range - 1) * prob as u32) >> 8);
        let bigsplit = split << 24;
        let bit = if self.value >= bigsplit {
            self.value -= bigsplit;
            self.range -= split;
            1
        } else {
            self.range = split;
            0
        };
        while self.range < 128 {
            self.range <<= 1;
            let b = self.next_bit();
            self.value = (self.value << 1) | b;
        }
        bit
    }

    /// Read an unsigned literal of `n` bits, most significant bit first,
    /// each bit decoded at probability 128 (RFC 6386 `read_literal`).
    pub fn read_literal(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bool(128);
        }
        v
    }

    /// Read a signed literal: one sign bit followed by `n - 1`
    /// magnitude bits (RFC 6386 `read_signed_literal` with n == 8).
    pub fn read_signed_literal(&mut self) -> i32 {
        let sign = self.read_literal(1);
        let mag = self.read_literal(7) as i32;
        if sign == 1 {
            -mag
        } else {
            mag
        }
    }

    /// Probability update used in the compressed header: when the update
    /// flag (decoded at probability 128) is set, the new probability is
    /// an 8-bit literal; otherwise `prob` is kept.
    pub fn read_prob_update(&mut self, prob: u8) -> u8 {
        if self.read_bool(128) == 1 {
            self.read_literal(8) as u8
        } else {
            prob
        }
    }

    /// Bytes consumed so far from the underlying slice (upper bound; the
    /// bit queue may have read ahead into `pos`).
    pub fn bytes_read(&self) -> usize {
        self.pos
    }
}

/// Adapt a probability after decoding `bit` with it (RFC 6386 section
/// 9.2, probability adaptation): move the probability 1/16 of the way
/// toward the decoded symbol, clamped to [1, 255].
pub fn update_prob(prob: u8, bit: u32) -> u8 {
    let p = prob as i32;
    let q = if bit == 1 {
        p + ((255 - p) >> 4)
    } else {
        p - (p >> 4)
    };
    q.clamp(1, 255) as u8
}

/// Read a token through a binary probability tree, adapting the
/// probability at every visited node toward the decoded bit.
///
/// `tree` uses the RFC 6386 layout: walking starts at node 0; a
/// non-negative entry at node `i` is the base from which the child index
/// is computed (`tree[i] + 1 + bit`), and a negative entry `-(token + 1)`
/// is a leaf (see tables.rs for the tree shapes used by this crate).
pub fn read_token(dec: &mut BoolDecoder, tree: &[i32], probs: &mut [u8]) -> u32 {
    let mut i: usize = 0;
    loop {
        if i >= tree.len() {
            return 0;
        }
        let node = tree[i];
        if node < 0 {
            return (-node - 1) as u32;
        }
        let bit = dec.read_bool(probs[i]);
        probs[i] = update_prob(probs[i], bit);
        i = (node + 1 + bit as i32) as usize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prob128_reads_bytes_msb_first() {
        // Bytes of the first partition of a libvpx-encoded keyframe
        // (black-box oracle stream): reading at probability 128 must
        // reproduce the bytes MSB-first.
        let data: [u8; 12] = [
            0x47, 0x08, 0x85, 0x85, 0x88, 0x85, 0x88, 0x48, 0x80, 0x20, 0x20, 0x00,
        ];
        let mut dec = BoolDecoder::new(&data);
        let mut got = Vec::new();
        for i in 0..data.len() {
            let mut byte = 0u32;
            for _ in 0..8 {
                byte = (byte << 1) | dec.read_bool(128);
            }
            let _ = i;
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
    fn update_prob_moves_toward_symbol() {
        assert_eq!(update_prob(128, 1), 128 + ((255 - 128) >> 4));
        assert_eq!(update_prob(128, 0), 128 - (128 >> 4));
        assert_eq!(update_prob(255, 1), 255);
        assert_eq!(update_prob(1, 0), 1);
    }
}
