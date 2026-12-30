//! Checks HEVC pictures against the MD5s that a stream may carry in decoded
//! picture hash SEI messages (D.3.19), without the help of another decoder.

use std::collections::HashMap;

use oc_hevc::bitreader::ebsp_to_rbsp;
use oc_hevc::nal::NalHeader;
use oc_hevc::{DecodedFrame, Stored};

type Digest = [u8; 16];

/// The MD5 of a message (RFC 1321).
pub fn md5(message: &[u8]) -> Digest {
    const SHIFTS: [[u32; 4]; 4] = [[7, 12, 17, 22], [5, 9, 14, 20], [4, 11, 16, 23], [6, 10, 15, 21]];
    let table: [u32; 64] =
        std::array::from_fn(|i| ((i as f64 + 1.0).sin().abs() * 4_294_967_296.0) as u32);
    let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    let mut block = |block: &[u8]| {
        let word = |i: usize| u32::from_le_bytes(std::array::from_fn(|k| block[4 * i + k]));
        let words: [u32; 16] = std::array::from_fn(word);
        let [mut a, mut b, mut c, mut d] = state;
        for i in 0..64 {
            let (mix, at) = match i / 16 {
                0 => (b & c | !b & d, i),
                1 => (d & b | !d & c, 5 * i + 1),
                2 => (b ^ c ^ d, 3 * i + 5),
                _ => (c ^ (b | !d), 7 * i),
            };
            let sum = a.wrapping_add(mix).wrapping_add(table[i]).wrapping_add(words[at % 16]);
            let next = b.wrapping_add(sum.rotate_left(SHIFTS[i / 16][i % 4]));
            (a, d, c, b) = (d, c, b, next);
        }
        for (state, add) in state.iter_mut().zip([a, b, c, d]) {
            *state = state.wrapping_add(add);
        }
    };
    let blocks = message.chunks_exact(64);
    let mut rest = blocks.remainder().to_vec();
    blocks.for_each(&mut block);
    rest.push(0x80);
    rest.resize((rest.len() + 8).next_multiple_of(64) - 8, 0);
    rest.extend((message.len() as u64 * 8).to_le_bytes());
    rest.chunks_exact(64).for_each(&mut block);
    let mut out = [0; 16];
    for (out, word) in out.chunks_exact_mut(4).zip(state) {
        out.copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// The MD5s of the components of a picture, if the NAL unit has them.
fn digests(nal: &[u8]) -> Option<Vec<Digest>> {
    const SUFFIX_SEI: u8 = 40;
    const DECODED_PICTURE_HASH: usize = 132;
    let header = NalHeader::parse(nal)?;
    if header.nal_unit_type != SUFFIX_SEI || header.nuh_layer_id != 0 {
        return None;
    }
    let rbsp = ebsp_to_rbsp(&nal[2..]);
    let mut rest = &rbsp[..];
    // Types and sizes are sums of bytes, of which all but the last are 255.
    let number = |rest: &mut &[u8]| {
        let mut sum = 0;
        loop {
            let (&byte, after) = rest.split_first()?;
            (sum, *rest) = (sum + byte as usize, after);
            if byte != 255 {
                return Some(sum);
            }
        }
    };
    // The last byte has the stop bit.
    while rest.len() > 1 {
        let (kind, size) = (number(&mut rest)?, number(&mut rest)?);
        let payload = rest.get(..size)?;
        rest = &rest[size..];
        // A hash type of 0 stands for MD5, 1 and 2 for a CRC and a checksum.
        if kind == DECODED_PICTURE_HASH && payload.first() == Some(&0) {
            let digests = payload[1..].chunks_exact(16);
            return Some(digests.map(|digest| digest.try_into().expect("16 bytes")).collect());
        }
    }
    None
}

/// The same MD5s, of a picture that was decoded. They cover all of the coded
/// picture (D.3.19), also what is outside of the conformance window.
fn digests_of(frame: &DecodedFrame) -> Vec<Digest> {
    let components = if frame.chroma_format_idc() == 0 { 1 } else { 3 };
    let depths = frame.bit_depths();
    let digest = |c: usize| match frame.samples(c) {
        Stored::Bytes(samples) => md5(samples),
        // A component takes one byte per sample by its own depth.
        Stored::Words(samples) if depths[c.min(1)] <= 8 => {
            md5(&samples.iter().map(|&v| v as u8).collect::<Vec<_>>())
        }
        Stored::Words(samples) => {
            md5(&samples.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        }
    };
    (0..components).map(digest).collect()
}

/// Collects the MD5s of a stream and those of its pictures. The messages are
/// in decoding order and the pictures in output order, and some may not be
/// output at all, so they are only compared at the end. That does not tell
/// whether the pictures are in the right order.
#[derive(Default)]
pub struct Verifier {
    expected: HashMap<Vec<Digest>, usize>,
    decoded: Vec<Vec<Digest>>,
}

impl Verifier {
    /// Looks for a hash in a NAL unit of the stream.
    pub fn unit(&mut self, nal: &[u8]) {
        if let Some(digests) = digests(nal) {
            *self.expected.entry(digests).or_default() += 1;
        }
    }

    pub fn frame(&mut self, frame: &DecodedFrame) {
        self.decoded.push(digests_of(frame));
    }

    /// How many pictures there were, and how many of them match an MD5 of
    /// their own.
    pub fn finish(mut self) -> (usize, usize) {
        let matches = |digests: &&Vec<Digest>| match self.expected.get_mut(*digests) {
            Some(left @ 1..) => {
                *left -= 1;
                true
            }
            _ => false,
        };
        (self.decoded.len(), self.decoded.iter().filter(matches).count())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(digest: Digest) -> String {
        digest.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// The test suite of RFC 1321, A.5, and lengths around that of a block.
    #[test]
    fn md5_of_known_messages() {
        let digits = "1234567890".repeat(8);
        for (message, digest) in [
            ("", "d41d8cd98f00b204e9800998ecf8427e"),
            ("a", "0cc175b9c0f1b6a831c399e269772661"),
            ("abc", "900150983cd24fb0d6963f7d28e17f72"),
            ("message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
            ("abcdefghijklmnopqrstuvwxyz", "c3fcd3d76192e4007dfb496cca67e13b"),
            (&digits, "57edf4a22be3c955ac49da2e2107b67a"),
            (&digits[..55], "c9ccf168914a1bcfc3229f1948e67da0"),
            (&digits[..56], "49f193adce178490e34d1b3a4ec0064c"),
            (&digits[..64], "eb6c4179c0a7c82cc2828c1e6338e165"),
        ] {
            assert_eq!(hex(md5(message.as_bytes())), digest, "{message}");
        }
    }

    #[test]
    fn finds_the_hash_among_other_messages() {
        let digests: Vec<Digest> = vec![[1; 16], [2; 16], [0; 16]];
        let mut rbsp = vec![255, 4, 1, 9, 132, 49, 0];
        rbsp.extend(digests.concat());
        rbsp.push(0x80);
        let mut nal = vec![40 << 1, 1];
        nal.extend(oc_hevc::bitreader::rbsp_to_ebsp(&rbsp));
        assert_eq!(super::digests(&nal), Some(digests));
        // Not in a prefix SEI, and not if the message is cut short.
        assert_eq!(super::digests(&nal[..30]), None);
        nal[0] = 39 << 1;
        assert_eq!(super::digests(&nal), None);
    }
}
