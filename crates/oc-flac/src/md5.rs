//! MD5 (RFC 1321) of decoded samples, as STREAMINFO has it (RFC 9639, 8.2).

const SHIFTS: [[u32; 4]; 4] = [
    [7, 12, 17, 22],
    [5, 9, 14, 20],
    [4, 11, 16, 23],
    [6, 10, 15, 21],
];

/// `floor(2^32 * abs(sin(i + 1)))`.
const K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

/// The checksum of interleaved samples in little-endian bytes, as few as a
/// sample needs, with its sign in the unused bits.
#[derive(Clone, Debug)]
pub struct Md5 {
    state: [u32; 4],
    /// Bytes that do not fill a block yet.
    waiting: Vec<u8>,
    length: u64,
}

impl Default for Md5 {
    fn default() -> Self {
        Md5 {
            state: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476],
            waiting: Vec::new(),
            length: 0,
        }
    }
}

impl Md5 {
    pub fn new() -> Md5 {
        Md5::default()
    }

    /// Adds samples of `bits` bits.
    pub fn samples(&mut self, samples: &[i32], bits: u32) {
        match bits.div_ceil(8) {
            0 | 1 => self.pack::<1>(samples),
            2 => self.pack::<2>(samples),
            3 => self.pack::<3>(samples),
            _ => self.pack::<4>(samples),
        }
    }

    fn pack<const BYTES: usize>(&mut self, samples: &[i32]) {
        for samples in samples.chunks(4096) {
            let start = self.waiting.len();
            self.waiting.resize(start + samples.len() * BYTES, 0);
            let mut fours = samples.chunks_exact(4);
            let mut to = self.waiting[start..].chunks_exact_mut(4 * BYTES);
            for (to, four) in (&mut to).zip(&mut fours) {
                let mut word = 0u128;
                for (i, &sample) in four.iter().enumerate() {
                    word |= u128::from(sample as u32 & (u32::MAX >> (32 - 8 * BYTES)))
                        << (8 * BYTES * i);
                }
                to.copy_from_slice(&word.to_le_bytes()[..4 * BYTES]);
            }
            let to = to.into_remainder().chunks_exact_mut(BYTES);
            for (to, sample) in to.zip(fours.remainder()) {
                to.copy_from_slice(&sample.to_le_bytes()[..BYTES]);
            }
            self.length += (samples.len() * BYTES) as u64;
            self.blocks();
        }
    }

    pub fn bytes(&mut self, bytes: &[u8]) {
        for bytes in bytes.chunks(1 << 14) {
            self.waiting.extend_from_slice(bytes);
            self.length += bytes.len() as u64;
            self.blocks();
        }
    }

    fn blocks(&mut self) {
        let whole = self.waiting.len() & !63;
        for block in self.waiting[..whole].chunks_exact(64) {
            let mut words = [0; 16];
            for (word, bytes) in words.iter_mut().zip(block.chunks_exact(4)) {
                *word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            }
            compress(&mut self.state, &words);
        }
        self.waiting.copy_within(whole.., 0);
        self.waiting.truncate(self.waiting.len() - whole);
    }

    pub fn finish(mut self) -> [u8; 16] {
        let bits = self.length.wrapping_mul(8);
        self.waiting.push(0x80);
        while self.waiting.len() % 64 != 56 {
            self.waiting.push(0);
        }
        self.waiting.extend_from_slice(&bits.to_le_bytes());
        self.blocks();
        let mut out = [0; 16];
        for (to, word) in out.chunks_exact_mut(4).zip(self.state) {
            to.copy_from_slice(&word.to_le_bytes());
        }
        out
    }
}

fn compress(state: &mut [u32; 4], words: &[u32; 16]) {
    let [mut a, mut b, mut c, mut d] = *state;
    macro_rules! step {
        ($i:expr, $word:expr, $($mixed:expr),+) => {{
            let sum = a.wrapping_add(K[$i]).wrapping_add(words[$word % 16]);
            // The parts one by one: the last one added is the one that waits
            // for the step before.
            $(let sum = sum.wrapping_add($mixed);)+
            let turned = sum.rotate_left(SHIFTS[$i / 16][$i % 4]);
            (a, d, c, b) = (d, c, b, b.wrapping_add(turned));
        }};
    }
    macro_rules! round {
        ($step:ident: $($i:literal)*) => { $($step!($i);)* };
    }
    macro_rules! f {
        ($i:expr) => {
            step!($i, $i, d ^ (b & (c ^ d)))
        };
    }
    // The two halves of (b & d) | (c & !d) have no bit in common.
    macro_rules! g {
        ($i:expr) => {
            step!($i, 5 * $i + 1, c & !d, b & d)
        };
    }
    macro_rules! h {
        ($i:expr) => {
            step!($i, 3 * $i + 5, b ^ (c ^ d))
        };
    }
    macro_rules! i {
        ($i:expr) => {
            step!($i, 7 * $i, c ^ (b | !d))
        };
    }
    round!(f: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
    round!(g: 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);
    round!(h: 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47);
    round!(i: 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63);
    for (state, value) in state.iter_mut().zip([a, b, c, d]) {
        *state = state.wrapping_add(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// The test suite of RFC 1321, A.5.
    #[test]
    fn test_suite() {
        let digits = "1234567890".repeat(8);
        for (text, sum) in [
            ("", "d41d8cd98f00b204e9800998ecf8427e"),
            ("a", "0cc175b9c0f1b6a831c399e269772661"),
            ("abc", "900150983cd24fb0d6963f7d28e17f72"),
            ("message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
            (
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
                "d174ab98d277d9f5a5611c2c9f419d9f",
            ),
            (&digits, "57edf4a22be3c955ac49da2e2107b67a"),
        ] {
            let mut md5 = Md5::new();
            md5.bytes(text.as_bytes());
            assert_eq!(hex(&md5.finish()), sum, "{text}");
        }
    }

    /// The examples of RFC 9639, 8.2: signs fill the unused bits.
    #[test]
    fn samples_are_whole_bytes() {
        for (bits, samples, bytes) in [
            (6, &[-32, 31][..], &[0xe0, 0x1f][..]),
            (12, &[-2048, 5], &[0x00, 0xf8, 5, 0]),
            (20, &[-2], &[0xfe, 0xff, 0xff]),
            (32, &[i32::MIN], &[0, 0, 0, 0x80]),
        ] {
            let (mut one, mut other) = (Md5::new(), Md5::new());
            one.samples(samples, bits);
            other.bytes(bytes);
            assert_eq!(one.finish(), other.finish(), "{bits} bits");
        }
    }
}
