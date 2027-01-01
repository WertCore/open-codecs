//! Writes frames, and streams of random but valid ones. A frame header says what it says at
//! random, and what follows it are random bytes: whatever they are, they are
//! macroblocks. That reaches what encoders do not use, such as vectors far
//! outside the frame, coefficients too large for any picture, and segments
//! that stay from earlier frames.

// Each test uses a part of this.
#![allow(dead_code)]

use oc_vp8::spec_tables::COEFF_UPDATE_PROBS;
use oc_vp8::tables::MV_UPDATE_PROBS;
use oc_vp8::{DecoderState, Picture};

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

/// Segment data of a frame header (section 9.3).
#[derive(Clone, Default)]
pub struct Segments {
    /// Probabilities of the tree, for a frame that updates the map.
    pub map: Option<[u8; 3]>,
    pub data: Option<SegmentData>,
}

#[derive(Clone, Default)]
pub struct SegmentData {
    pub absolute: bool,
    pub quantizer: [i32; 4],
    pub filter: [i32; 4],
}

/// What a frame says in its header, and how many random bytes follow.
#[derive(Clone)]
pub struct Frame {
    pub key: bool,
    pub version: u32,
    pub show: bool,
    pub size: (u32, u32),
    /// Scaling, which is up to the player.
    pub scale: (u32, u32),
    /// Two bits: the colour space, and whether clamping is not needed.
    pub color: u32,
    pub segments: Option<Segments>,
    pub simple_filter: bool,
    pub level: u32,
    pub sharpness: u32,
    /// Filter deltas in use, and new ones for them. Those that are zero are not
    /// updated.
    pub deltas: Option<Option<[i32; 8]>>,
    /// Logarithm of the count of token partitions.
    pub partitions: u32,
    pub index: u32,
    pub index_deltas: [i32; 5],
    /// 0 to 2 to copy to golden and altref, or `REFRESH`.
    pub golden: u32,
    pub altref: u32,
    pub sign_bias: [bool; 2],
    pub refresh_entropy: bool,
    pub refresh_last: bool,
    /// One in how many coefficient and vector probabilities is new.
    pub new_probs: [u32; 2],
    pub skip_prob: Option<u32>,
    /// For intra prediction, the last frame, and golden.
    pub ref_probs: [u32; 3],
    pub new_mode_probs: [bool; 2],
    /// Bytes for each macroblock in the first and in the token partitions.
    pub bytes: [u32; 2],
}

pub const REFRESH: u32 = 3;

impl Frame {
    /// Nothing out of the ordinary, and enough bytes for all macroblocks.
    pub fn new(key: bool, size: (u32, u32)) -> Frame {
        Frame {
            key,
            version: 0,
            show: true,
            size,
            scale: (0, 0),
            color: 0,
            segments: None,
            simple_filter: false,
            level: 0,
            sharpness: 0,
            deltas: None,
            partitions: 0,
            index: 10,
            index_deltas: [0; 5],
            golden: 0,
            altref: 0,
            sign_bias: [false; 2],
            refresh_entropy: true,
            refresh_last: true,
            new_probs: [u32::MAX; 2],
            skip_prob: None,
            ref_probs: [20, 128, 128],
            new_mode_probs: [false; 2],
            bytes: COMPLETE,
        }
    }

    fn random(r: &mut Random, key: bool, version: u32, size: (u32, u32), calm: bool) -> Frame {
        fn signed<const N: usize>(r: &mut Random, n: u32) -> [i32; N] {
            [0; N].map(|_| r.below(2 * n - 1) as i32 - (n as i32 - 1))
        }
        let copy = |r: &mut Random| if r.one_in(4) { REFRESH } else { r.below(3) };
        let rare = |r: &mut Random, n: u32| if r.one_in(2) { n } else { 1000 };
        Frame {
            key,
            version,
            show: !r.one_in(8),
            size,
            scale: (r.below(4), r.below(4)),
            color: r.below(2),
            segments: r.one_in(2).then(|| Segments {
                map: r.one_in(2).then(|| [0; 3].map(|_| r.below(256) as u8)),
                data: r.one_in(2).then(|| SegmentData {
                    absolute: r.one_in(2),
                    quantizer: signed(r, 128),
                    filter: signed(r, 64),
                }),
            }),
            simple_filter: r.one_in(3),
            level: if r.one_in(5) { 0 } else { r.below(64) },
            sharpness: if r.one_in(2) { 0 } else { r.below(8) },
            deltas: r.one_in(2).then(|| r.one_in(2).then(|| signed(r, 64))),
            partitions: r.below(4),
            // Large factors are rare, as they make noise of everything.
            index: if r.one_in(3) { r.below(128) } else { r.below(20) },
            index_deltas: signed(r, 16).map(|delta| if r.one_in(2) { 0 } else { delta }),
            golden: copy(r),
            altref: copy(r),
            sign_bias: [r.one_in(2), r.one_in(2)],
            refresh_entropy: r.one_in(2),
            refresh_last: !r.one_in(3),
            new_probs: [rare(r, 8), rare(r, 4)],
            skip_prob: r.one_in(2).then(|| r.below(if calm { 60 } else { 256 })),
            ref_probs: [r.below(100), r.below(256), r.below(256)],
            new_mode_probs: [r.one_in(3), r.one_in(3)],
            bytes: [r.below(12), r.below(100)],
        }
    }

    pub fn write(&self, r: &mut Random) -> Vec<u8> {
        let mut e = BoolEncoder::new();
        if self.key {
            e.literal(self.color, 2);
        }
        // Section 9.3.
        e.flag(self.segments.is_some());
        if let Some(Segments { map, data }) = &self.segments {
            e.flag(map.is_some());
            e.flag(data.is_some());
            if let Some(data) = data {
                e.flag(data.absolute);
                data.quantizer.iter().for_each(|&v| e.optional(v, 7));
                data.filter.iter().for_each(|&v| e.optional(v, 6));
            }
            for prob in map.iter().flatten() {
                e.flag(true);
                e.literal(*prob as u32, 8);
            }
        }
        // Sections 9.4 to 9.6.
        e.flag(self.simple_filter);
        e.literal(self.level, 6);
        e.literal(self.sharpness, 3);
        e.flag(self.deltas.is_some());
        if let Some(new) = self.deltas {
            e.flag(new.is_some());
            new.iter().flatten().for_each(|&v| e.optional(v, 6));
        }
        e.literal(self.partitions, 2);
        e.literal(self.index, 7);
        self.index_deltas.iter().for_each(|&v| e.optional(v, 4));
        // Section 9.7.
        if !self.key {
            e.flag(self.golden == REFRESH);
            e.flag(self.altref == REFRESH);
            for copy in [self.golden, self.altref] {
                if copy != REFRESH {
                    e.literal(copy, 2);
                }
            }
            self.sign_bias.iter().for_each(|&v| e.flag(v));
        }
        e.flag(self.refresh_entropy);
        if !self.key {
            e.flag(self.refresh_last);
        }
        // Section 9.9 to 9.11.
        for prob in COEFF_UPDATE_PROBS.iter().flatten().flatten().flatten() {
            let update = r.one_in(self.new_probs[0]);
            e.write(update, *prob);
            if update {
                e.literal(r.below(256), 8);
            }
        }
        e.flag(self.skip_prob.is_some());
        if let Some(prob) = self.skip_prob {
            e.literal(prob, 8);
        }
        if !self.key {
            self.ref_probs.iter().for_each(|&v| e.literal(v, 8));
            for (update, count) in self.new_mode_probs.into_iter().zip([4, 3]) {
                e.flag(update);
                for _ in 0..if update { count } else { 0 } {
                    e.literal(r.below(256), 8);
                }
            }
            for prob in MV_UPDATE_PROBS.iter().flatten() {
                let update = r.one_in(self.new_probs[1]);
                e.write(update, *prob);
                if update {
                    e.literal(r.below(128), 7);
                }
            }
        }
        let (cols, rows) = (self.size.0.div_ceil(16), self.size.1.div_ceil(16));
        let noise = |r: &mut Random, len: u32| -> Vec<u8> {
            (0..len).map(|_| r.below(256) as u8).collect()
        };
        let mut first = e.finish();
        first.extend(noise(r, cols * rows * self.bytes[0] + 9));

        let tag = !self.key as u32
            | self.version << 1
            | (self.show as u32) << 4
            | (first.len() as u32) << 5;
        let mut out = tag.to_le_bytes()[..3].to_vec();
        if self.key {
            out.extend([0x9d, 0x01, 0x2a]);
            out.extend(((self.size.0 | self.scale.0 << 14) as u16).to_le_bytes());
            out.extend(((self.size.1 | self.scale.1 << 14) as u16).to_le_bytes());
        }
        out.extend(first);
        let count = 1 << self.partitions;
        let parts: Vec<Vec<u8>> = (0..count)
            .map(|_| {
                let mut part = noise(r, cols * rows.div_ceil(count) * self.bytes[1] + 3);
                // No encoder begins with this byte: the first range is too small.
                if part[0] == 0xff {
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
}

type Outcome = Vec<Result<(u32, u32, u64), String>>;

pub fn mix(hash: u64, value: u64) -> u64 {
    (hash ^ value).wrapping_mul(0x100_0000_01b3)
}

/// The size and a hash of the samples of every picture, and the errors.
pub fn decode(packets: &[Vec<u8>], threads: usize, scalar: bool) -> Outcome {
    let summary = |picture: Picture| {
        let mut hash = 1;
        for plane in 0..3 {
            let (width, height) = picture.plane_size(plane);
            for row in picture.samples(plane).chunks(picture.stride(plane)).take(height) {
                hash = row[..width].iter().fold(hash, |hash, &v| mix(hash, v.into()));
            }
        }
        (picture.width, picture.height, hash)
    };
    let mut state = DecoderState::with_threads(threads);
    if scalar {
        state.set_scalar();
    }
    let mut out = Vec::new();
    for packet in packets {
        out.extend(state.decode_packet(packet).transpose());
    }
    out.extend(state.flush());
    out.into_iter()
        .map(|result| result.map(summary).map_err(|error| error.to_string()))
        .collect()
}

/// Bytes for each macroblock that are enough whatever they say.
const COMPLETE: [u32; 2] = [80, 900];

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
            let mut frame = Frame::random(r, key, version, size, calm);
            if complete {
                frame.bytes = COMPLETE;
            }
            frame.write(r)
        })
        .collect()
}
