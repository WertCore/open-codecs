//! Streams of random but valid frames. A frame header says what it says at
//! random, and what follows it are random bytes: whatever they are, they are
//! macroblocks. That reaches what encoders do not use, such as vectors far
//! outside the frame, coefficients too large for any picture, and segments
//! that stay from earlier frames.

use oc_vp8::spec_tables::COEFF_UPDATE_PROBS;
use oc_vp8::tables::MV_UPDATE_PROBS;

pub struct Random(pub u64);

impl Random {
    pub fn below(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as u32) % n
    }
    fn one_in(&mut self, n: u32) -> bool {
        self.below(n) == 0
    }
}

/// The encoder that belongs to the decoder of RFC 6386 section 7.3. It keeps
/// all bits in one number per byte and carries when it is done.
struct BoolEncoder {
    digits: Vec<u16>,
    low: u32,
    range: u32,
    bits: u32,
}

impl BoolEncoder {
    fn new() -> BoolEncoder {
        BoolEncoder {
            digits: Vec::new(),
            low: 0,
            range: 255,
            bits: 0,
        }
    }

    fn write(&mut self, bit: bool, prob: u8) {
        let split = 1 + (((self.range - 1) * prob as u32) >> 8);
        if bit {
            self.low += split;
            self.range -= split;
        } else {
            self.range = split;
        }
        while self.range < 128 {
            self.range <<= 1;
            self.shift();
        }
    }

    /// `low` has the 8 bits that the range counts in at the bottom, the bits
    /// before them, and maybe a carry.
    fn shift(&mut self) {
        self.low <<= 1;
        self.bits += 1;
        if self.bits == 8 {
            self.digits.push((self.low >> 8) as u16);
            self.low &= 0xff;
            self.bits = 0;
        }
    }

    fn literal(&mut self, value: u32, bits: u32) {
        for i in (0..bits).rev() {
            self.write(value >> i & 1 != 0, 128);
        }
    }

    fn flag(&mut self, value: bool) {
        self.write(value, 128);
    }

    /// A value with a sign, or only a flag if it is zero.
    fn optional(&mut self, value: i32, bits: u32) {
        self.flag(value != 0);
        if value != 0 {
            self.literal(value.unsigned_abs(), bits);
            self.flag(value < 0);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..16 {
            self.shift();
        }
        let mut carry = 0;
        for digit in self.digits.iter_mut().rev() {
            *digit += carry;
            carry = *digit >> 8;
        }
        self.digits.into_iter().map(|digit| digit as u8).collect()
    }
}

/// Up to six packets, of which the first is a key frame. Partitions are often
/// too short for the macroblocks, except in a `complete` stream.
pub fn stream(r: &mut Random, complete: bool) -> Vec<Vec<u8>> {
    let sizes = [1, 7, 16, 17, 40, 64, 100, 170];
    let mut pick = || sizes[r.below(8) as usize] + r.below(2);
    let size = (pick(), pick());
    let version = r.below(4);
    // Few skipped macroblocks and small coefficients, or the reverse.
    let calm = r.one_in(2);
    (0..1 + r.below(6))
        .map(|i| {
            let key = i == 0 || r.one_in(12);
            packet(r, key, version, size, calm, complete)
        })
        .collect()
}

fn packet(
    r: &mut Random,
    key: bool,
    version: u32,
    size: (u32, u32),
    calm: bool,
    complete: bool,
) -> Vec<u8> {
    let mut e = BoolEncoder::new();
    let signed = |r: &mut Random, n: u32| r.below(2 * n - 1) as i32 - (n as i32 - 1);
    if key {
        e.literal(0, 2);
    }
    // Section 9.3.
    let segments = r.one_in(2);
    e.flag(segments);
    if segments {
        let (map, data) = (r.one_in(2), r.one_in(2));
        e.flag(map);
        e.flag(data);
        if data {
            let absolute = r.one_in(2);
            e.flag(absolute);
            for _ in 0..4 {
                // Decoders do not agree on indices that leave their range.
                let index = match (complete, absolute) {
                    (false, _) => signed(r, 128),
                    (true, true) => r.below(128) as i32,
                    (true, false) => signed(r, 21),
                };
                e.optional(index, 7);
            }
            for _ in 0..4 {
                e.optional(signed(r, 64), 6);
            }
        }
        if map {
            for _ in 0..3 {
                e.flag(true);
                e.literal(r.below(256), 8);
            }
        }
    }
    // Section 9.6.
    e.flag(r.one_in(3));
    e.literal(if r.one_in(5) { 0 } else { r.below(64) }, 6);
    e.literal(if r.one_in(2) { 0 } else { r.below(8) }, 3);
    let deltas = r.one_in(2);
    e.flag(deltas);
    if deltas {
        let update = r.one_in(2);
        e.flag(update);
        if update {
            for _ in 0..8 {
                e.optional(signed(r, 64), 6);
            }
        }
    }
    let partitions = r.below(4);
    e.literal(partitions, 2);
    // Section 9.6: large factors are rare, as they make noise of everything.
    let index = if r.one_in(3) { r.below(128) } else { r.below(20) };
    e.literal(if complete { 20 + index / 2 } else { index }, 7);
    for _ in 0..5 {
        e.optional(if r.one_in(2) { 0 } else { signed(r, 16) }, 4);
    }
    // Section 9.7.
    if key {
        e.flag(r.one_in(2));
    } else {
        let (golden, altref) = (r.one_in(4), r.one_in(4));
        e.flag(golden);
        e.flag(altref);
        if !golden {
            e.literal(r.below(3), 2);
        }
        if !altref {
            e.literal(r.below(3), 2);
        }
        e.flag(r.one_in(2));
        e.flag(r.one_in(2));
        e.flag(r.one_in(2));
        e.flag(!r.one_in(3));
    }
    // Section 13.4.
    let updates = if r.one_in(2) { 8 } else { 1000 };
    for prob in COEFF_UPDATE_PROBS.iter().flatten().flatten().flatten() {
        let update = r.one_in(updates);
        e.write(update, *prob);
        if update {
            e.literal(r.below(256), 8);
        }
    }
    let skip = r.one_in(2);
    e.flag(skip);
    if skip {
        e.literal(if calm { r.below(60) } else { r.below(256) }, 8);
    }
    if !key {
        e.literal(r.below(100), 8);
        e.literal(r.below(256), 8);
        e.literal(r.below(256), 8);
        for n in [4, 3] {
            let update = r.one_in(3);
            e.flag(update);
            for _ in 0..if update { n } else { 0 } {
                e.literal(r.below(256), 8);
            }
        }
        let updates = if r.one_in(2) { 4 } else { 1000 };
        for prob in MV_UPDATE_PROBS.iter().flatten() {
            let update = r.one_in(updates);
            e.write(update, *prob);
            if update {
                e.literal(r.below(128), 7);
            }
        }
    }
    let mut first = e.finish();
    let macroblocks = size.0.div_ceil(16) * size.1.div_ceil(16);
    let noise = |r: &mut Random, len: u32| (0..len).map(|_| r.below(256) as u8).collect::<Vec<_>>();
    let len = macroblocks * if complete { 80 } else { r.below(12) } + r.below(20);
    first.extend(noise(r, len));

    let show = !r.one_in(8);
    let tag = !key as u32 | version << 1 | (show as u32) << 4 | (first.len() as u32) << 5;
    let mut out = tag.to_le_bytes()[..3].to_vec();
    if key {
        // The upper two bits ask for scaling, which is up to the player.
        let (width, height) = (size.0 | r.below(4) << 14, size.1 | r.below(4) << 14);
        out.extend([0x9d, 0x01, 0x2a]);
        out.extend((width as u16).to_le_bytes());
        out.extend((height as u16).to_le_bytes());
    }
    out.extend(first);
    let count = 1 << partitions;
    let parts: Vec<Vec<u8>> = (0..count)
        .map(|_| {
            let len = if complete {
                size.0.div_ceil(16) * size.1.div_ceil(16).div_ceil(count) * 900
            } else {
                macroblocks * r.below(100) / count + r.below(9)
            };
            let mut part = noise(r, len);
            // No encoder begins with this byte: the first range is too small.
            if part.first() == Some(&0xff) {
                part[0] = 0;
            }
            part
        })
        .collect();
    for part in &parts[..parts.len() - 1] {
        out.extend(&(part.len() as u32).to_le_bytes()[..3]);
    }
    out.extend(parts.concat());
    out
}
