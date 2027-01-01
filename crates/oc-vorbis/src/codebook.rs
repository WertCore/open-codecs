//! Codebooks (specification section 3): a Huffman decision tree packed by
//! codeword lengths, plus an optional vector-quantisation lookup table
//! (lookup types 1 and 2).  The tree is built by assigning each used entry,
//! in order, the lowest-valued unused codeword of its length (leftmost
//! free leaf at that depth), exactly as section 3.2.1 describes.

use crate::bitreader::{float32_unpack, ilog, BitReader};
use crate::Error;

/// Hard bounds on setup-header fields.  Real Vorbis codebooks carry at most
/// a few thousand entries; these caps keep a hostile setup header from
/// forcing a multi-gigabyte allocation before any validation can happen.
const MAX_ENTRIES: usize = 1_000_000;
/// The entries of all codebooks of a stream. The ordered form declares any
/// number of them in a few bytes, and a header has up to 256 codebooks.
pub const MAX_TOTAL_ENTRIES: usize = 1 << 21;
const MAX_DIMENSIONS: usize = 4096;
const MAX_MULTIPLICANDS: usize = 16_000_000;

/// Why a codeword read failed, distinguished because end-of-packet during
/// floor/residue decode is a nominal condition (the packet simply ends),
/// while a bit pattern with no leaf is a corrupt stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadFail {
    EndOfPacket,
    InvalidCode,
}

#[derive(Clone, Debug, Default)]
struct Node {
    child: [i32; 2],
    entry: i32,
}

impl Node {
    fn new() -> Self {
        Node {
            child: [-1, -1],
            entry: -1,
        }
    }
}

/// The free parts of a codeword tree, each the whole subtree below a prefix.
/// Taking always the leftmost place keeps them few: at most one of each depth.
struct FreeCodes {
    /// By depth, the lowest codeword of the subtree, in the upper bits.
    at_depth: [Option<u32>; 33],
}

impl FreeCodes {
    fn new() -> Self {
        let mut at_depth = [None; 33];
        at_depth[0] = Some(0);
        FreeCodes { at_depth }
    }

    /// The lowest free codeword of a length from 1 to 32, left-aligned.
    fn take(&mut self, length: usize) -> Option<u32> {
        let parts = self.at_depth[..=length].iter().enumerate();
        let (depth, code) = parts.filter_map(|(d, code)| Some((d, (*code)?))).min_by_key(|v| v.1)?;
        self.at_depth[depth] = None;
        for depth in depth + 1..=length {
            debug_assert!(self.at_depth[depth].is_none());
            self.at_depth[depth] = Some(code | 1 << (32 - depth));
        }
        Some(code)
    }
}

/// `lookup1_values(entries, dimensions)` (section 9.2.3): the greatest
/// integer `v` with `v^dimensions <= entries`.
pub fn lookup1_values(entries: usize, dimensions: usize) -> usize {
    if dimensions == 0 {
        return 0;
    }
    let mut lo: usize = 0;
    let mut hi: usize = entries + 1;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        let mut pow: u128 = 1;
        for _ in 0..dimensions {
            pow = pow.saturating_mul(mid as u128);
            if pow > entries as u128 {
                break;
            }
        }
        if pow <= entries as u128 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

#[derive(Clone, Debug)]
pub struct Codebook {
    pub entries: usize,
    pub dimensions: usize,
    /// Codeword length per entry; zero marks an unused (sparse) entry.
    pub codeword_lengths: Vec<u8>,
    pub lookup_type: u8,
    pub minimum_value: f64,
    pub delta_value: f64,
    pub value_bits: u32,
    pub sequence_p: bool,
    pub multiplicands: Vec<u32>,
    pub lookup_values: usize,
    tree: Vec<Node>,
    /// The single used entry, for the single-entry codebook of the
    /// section 3.2.1 errata: reading it sinks exactly one bit and always
    /// returns that entry.
    single_entry: Option<u32>,
}

impl Codebook {
    fn build_tree(&mut self) -> Result<(), Error> {
        let used: Vec<(usize, u8)> = self
            .codeword_lengths
            .iter()
            .enumerate()
            .filter(|(_, &l)| l != 0)
            .map(|(i, &l)| (i, l))
            .collect();
        if used.is_empty() {
            // Old encoders have codebooks for what never occurs. No code of it is
            // valid.
            self.tree = vec![Node::new()];
            return Ok(());
        }
        if used.len() == 1 {
            let (entry, len) = used[0];
            if len != 1 {
                return Err(Error::Malformed(
                    "single-entry codebook whose codeword length is not 1",
                ));
            }
            self.single_entry = Some(entry as u32);
            self.tree = vec![Node::new()];
            self.tree[0].entry = entry as i32;
            return Ok(());
        }
        // Kraft sum over 32-bit lengths: a fully populated tree sums to
        // exactly 1 (section 3.2.1 makes under/over-population an error).
        let kraft: u64 = used
            .iter()
            .map(|&(_, l)| 1u64 << (32 - l as u32))
            .sum();
        if kraft != (1u64 << 32) {
            return Err(Error::Malformed(
                "codebook Huffman tree is not fully populated",
            ));
        }
        let mut tree = vec![Node::new()];
        let mut free = FreeCodes::new();
        for &(entry, len) in &used {
            let len = len as usize;
            let code = free
                .take(len)
                .ok_or(Error::Malformed("overspecified codebook Huffman tree"))?;
            let mut node = 0usize;
            for b in (0..len).map(|bit| (code >> (31 - bit) & 1) as usize) {
                if tree[node].child[b] < 0 {
                    let idx = tree.len();
                    tree.push(Node::new());
                    tree[node].child[b] = idx as i32;
                }
                node = tree[node].child[b] as usize;
            }
            tree[node].entry = entry as i32;
        }
        self.tree = tree;
        Ok(())
    }

    /// Decode one codeword in scalar context: the entry number itself.
    pub fn decode_scalar(&self, reader: &mut BitReader) -> Result<u32, ReadFail> {
        if let Some(entry) = self.single_entry {
            reader.read1().ok_or(ReadFail::EndOfPacket)?;
            return Ok(entry);
        }
        let mut node = 0usize;
        loop {
            let bit = reader.read1().ok_or(ReadFail::EndOfPacket)? as usize;
            let next = self.tree[node].child[bit];
            if next < 0 {
                return Err(ReadFail::InvalidCode);
            }
            node = next as usize;
            if self.tree[node].entry >= 0 {
                return Ok(self.tree[node].entry as u32);
            }
        }
    }

    /// The VQ vector for `entry`, unpacked per the lookup-type pseudocode
    /// of section 3.2.1.  `out` must have at least `dimensions` elements.
    pub fn vector(&self, entry: u32, out: &mut [f32]) -> Result<(), ReadFail> {
        if self.lookup_type == 0 {
            return Err(ReadFail::InvalidCode);
        }
        let offset = entry as usize;
        let mut last = 0.0f64;
        if self.lookup_type == 1 {
            let mut divisor: u128 = 1;
            for i in 0..self.dimensions {
                let idx = ((offset as u128 / divisor) % self.lookup_values as u128) as usize;
                let value = self.multiplicands[idx] as f64 * self.delta_value
                    + self.minimum_value
                    + last;
                out[i] = value as f32;
                if self.sequence_p {
                    last = value;
                }
                divisor = divisor.saturating_mul(self.lookup_values as u128);
            }
        } else {
            let base = offset.checked_mul(self.dimensions).ok_or(ReadFail::InvalidCode)?;
            for i in 0..self.dimensions {
                let idx = base + i;
                if idx >= self.multiplicands.len() {
                    return Err(ReadFail::InvalidCode);
                }
                let value = self.multiplicands[idx] as f64 * self.delta_value
                    + self.minimum_value
                    + last;
                out[i] = value as f32;
                if self.sequence_p {
                    last = value;
                }
            }
        }
        Ok(())
    }

    /// Decode one codeword in VQ context into `out` (section 3.3).
    pub fn decode_vector(
        &self,
        reader: &mut BitReader,
        out: &mut [f32],
    ) -> Result<(), ReadFail> {
        let entry = self.decode_scalar(reader)?;
        self.vector(entry, out)
    }
}

fn need(reader: &mut BitReader, n: u32) -> Result<u32, Error> {
    reader
        .read(n)
        .ok_or(Error::Malformed("unexpected end of setup header"))
}

/// Decode one codebook from the setup header (section 3.2.1).
pub fn parse(reader: &mut BitReader) -> Result<Codebook, Error> {
    if need(reader, 24)? != 0x564342 {
        return Err(Error::Malformed("codebook sync pattern mismatch"));
    }
    let dimensions = need(reader, 16)? as usize;
    let entries = need(reader, 24)? as usize;
    if dimensions == 0 || dimensions > MAX_DIMENSIONS {
        return Err(Error::Malformed("codebook dimensions out of range"));
    }
    if entries == 0 || entries > MAX_ENTRIES {
        return Err(Error::Malformed("codebook entry count out of range"));
    }
    let mut lengths = vec![0u8; entries];
    if need(reader, 1)? == 1 {
        // Ordered: counts per ascending length.
        let mut current_entry = 0usize;
        let mut current_length = need(reader, 5)? + 1;
        while current_entry < entries {
            let remaining = (entries - current_entry) as i64;
            let number = need(reader, ilog(remaining))? as usize;
            if current_entry + number > entries {
                return Err(Error::Malformed(
                    "ordered codebook lengths overrun the entry count",
                ));
            }
            if current_length > 32 {
                return Err(Error::Malformed("codebook codeword length exceeds 32"));
            }
            for slot in lengths.iter_mut().skip(current_entry).take(number) {
                *slot = current_length as u8;
            }
            current_entry += number;
            current_length += 1;
        }
    } else {
        let sparse = need(reader, 1)? == 1;
        for slot in lengths.iter_mut() {
            if sparse && need(reader, 1)? == 0 {
                continue; // unused entry
            }
            *slot = (need(reader, 5)? + 1) as u8;
        }
    }
    let lookup_type = need(reader, 4)?;
    if lookup_type > 2 {
        return Err(Error::Unsupported(
            "codebook lookup type greater than 2 (reserved)",
        ));
    }
    let mut book = Codebook {
        entries,
        dimensions,
        codeword_lengths: lengths,
        lookup_type: lookup_type as u8,
        minimum_value: 0.0,
        delta_value: 0.0,
        value_bits: 0,
        sequence_p: false,
        multiplicands: Vec::new(),
        lookup_values: 0,
        tree: Vec::new(),
        single_entry: None,
    };
    if lookup_type > 0 {
        book.minimum_value = float32_unpack(need(reader, 32)?);
        book.delta_value = float32_unpack(need(reader, 32)?);
        book.value_bits = need(reader, 4)? + 1;
        book.sequence_p = need(reader, 1)? == 1;
        book.lookup_values = if lookup_type == 1 {
            lookup1_values(entries, dimensions)
        } else {
            entries
                .checked_mul(dimensions)
                .ok_or(Error::Malformed("codebook lookup table too large"))?
        };
        if book.lookup_values > MAX_MULTIPLICANDS {
            return Err(Error::Malformed("codebook lookup table too large"));
        }
        let mut multiplicands = Vec::with_capacity(book.lookup_values);
        for _ in 0..book.lookup_values {
            multiplicands.push(need(reader, book.value_bits)?);
        }
        book.multiplicands = multiplicands;
    }
    book.build_tree()?;
    Ok(book)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal LSB-first bit writer for building test bitstreams.
    struct Writer {
        bytes: Vec<u8>,
        pos: usize,
    }
    impl Writer {
        fn new() -> Self {
            Writer {
                bytes: Vec::new(),
                pos: 0,
            }
        }
        fn w(&mut self, value: u32, n: u32) {
            for i in 0..n {
                let p = self.pos + i as usize;
                while self.bytes.len() <= (p >> 3) {
                    self.bytes.push(0);
                }
                if (value >> i) & 1 == 1 {
                    self.bytes[p >> 3] |= 1 << (p & 7);
                }
            }
            self.pos += n as usize;
        }
        /// Write a Huffman codeword bit by bit, leftmost (MSb) first.
        fn code(&mut self, code: u32, len: u32) {
            for i in (0..len).rev() {
                let bit = (code >> i) & 1;
                self.w(bit, 1);
            }
        }
    }

    fn book_from_lengths(lengths: &[u8], lookup_type: u32) -> Codebook {
        let entries = lengths.len();
        let mut w = Writer::new();
        w.w(0x564342, 24);
        w.w(2, 16); // dimensions
        w.w(entries as u32, 24);
        w.w(0, 1); // unordered
        w.w(0, 1); // not sparse
        for &l in lengths {
            w.w((l - 1) as u32, 5);
        }
        w.w(lookup_type, 4);
        if lookup_type > 0 {
            w.w(0, 32); // minimum 0.0 packed (mantissa 0)
            // delta = 1.0 packed: mantissa 1, exponent field 788.
            w.w((788u32 << 21) | 1, 32);
            w.w(3, 4); // value_bits = 4
            w.w(0, 1); // sequence_p unset
            let nvals = if lookup_type == 1 {
                lookup1_values(entries, 2)
            } else {
                entries * 2
            };
            for i in 0..nvals {
                w.w(i as u32 % 16, 4);
            }
        }
        let mut r = BitReader::new(&w.bytes);
        parse(&mut r).unwrap()
    }

    #[test]
    fn lookup1_values_matches_definition() {
        assert_eq!(lookup1_values(100, 2), 10);
        assert_eq!(lookup1_values(99, 2), 9);
        assert_eq!(lookup1_values(8, 3), 2);
        assert_eq!(lookup1_values(1, 4), 1);
    }

    #[test]
    fn scalar_decode_assigns_leftmost_codes_in_entry_order() {
        // Lengths [2,4,4,4,4,2,3,3] are the worked example of section
        // 3.2.1: codes 00, 0100, 0101, 0110, 0111, 10, 110, 111.
        let book = book_from_lengths(&[2, 4, 4, 4, 4, 2, 3, 3], 0);
        let cases: &[(u32, u32, u32)] = &[
            (0b00, 2, 0),
            (0b0100, 4, 1),
            (0b0101, 4, 2),
            (0b0110, 4, 3),
            (0b0111, 4, 4),
            (0b10, 2, 5),
            (0b110, 3, 6),
            (0b111, 3, 7),
        ];
        for &(code, len, entry) in cases {
            let mut w = Writer::new();
            w.code(code, len);
            let mut r = BitReader::new(&w.bytes);
            assert_eq!(book.decode_scalar(&mut r), Ok(entry), "code {code:b}");
        }
    }

    #[test]
    fn vq_lookup_type1_unpacks_lattice_vector() {
        // entries=4, dimensions=2 -> lookup1_values = 2 multiplicands
        // [0, 1]; entry 3 (binary 11) -> multipliers (1, 1) -> (1.0, 1.0)
        // with min 0, delta 1, no sequence_p.
        let book = book_from_lengths(&[2, 2, 2, 2], 1);
        let mut out = [0.0f32; 2];
        assert_eq!(book.vector(3, &mut out), Ok(()));
        assert_eq!(out, [1.0, 1.0]);
        assert_eq!(book.vector(2, &mut out), Ok(()));
        assert_eq!(out, [0.0, 1.0]);
        assert_eq!(book.vector(1, &mut out), Ok(()));
        assert_eq!(out, [1.0, 0.0]);
    }

    #[test]
    fn single_entry_codebook_sinks_one_bit() {
        let book = book_from_lengths(&[1], 0);
        let mut w = Writer::new();
        w.w(1, 1);
        w.w(0, 1);
        let mut r = BitReader::new(&w.bytes);
        assert_eq!(book.decode_scalar(&mut r), Ok(0));
        assert_eq!(book.decode_scalar(&mut r), Ok(0));
        // (A third read would need a second byte to hit end-of-packet;
        // the bit reader's own tests cover that state.)
    }

    #[test]
    fn a_codebook_that_is_never_used_is_no_error() {
        // Sparse, and none of the three entries has a length.
        let mut w = Writer::new();
        w.w(0x564342, 24);
        w.w(1, 16);
        w.w(3, 24);
        w.w(0b10, 2);
        w.w(0, 3);
        w.w(0, 4);
        let book = parse(&mut BitReader::new(&w.bytes)).unwrap();
        for bits in [[0], [0xFF]] {
            let read = book.decode_scalar(&mut BitReader::new(&bits));
            assert_eq!(read, Err(ReadFail::InvalidCode));
        }
    }

    #[test]
    fn underpopulated_tree_rejected_in_parse() {
        // Two length-2 codes cover only half the tree.
        let mut w = Writer::new();
        w.w(0x564342, 24);
        w.w(2, 16);
        w.w(2, 24);
        w.w(0, 1);
        w.w(0, 1);
        w.w(1, 5);
        w.w(1, 5);
        w.w(0, 4);
        let mut r = BitReader::new(&w.bytes);
        assert!(matches!(parse(&mut r), Err(Error::Malformed(_))));
    }

    #[test]
    fn codes_take_the_lowest_free_place() {
        // The example of section 3.2.1.
        let mut free = FreeCodes::new();
        let codes = [2, 4, 4, 4, 4, 2, 3, 3].map(|length| free.take(length).unwrap() >> (32 - length));
        assert_eq!(codes, [0b00, 0b0100, 0b0101, 0b0110, 0b0111, 0b10, 0b110, 0b111]);
        assert_eq!(free.take(32), None);
    }

    #[test]
    fn a_large_ordered_codebook_is_built_at_once() {
        // 2^19 entries of 19 bits: the time must not grow with their square.
        let mut w = Writer::new();
        w.w(0x564342, 24);
        w.w(1, 16);
        w.w(1 << 19, 24);
        w.w(1, 1);
        w.w(18, 5);
        w.w(1 << 19, 20);
        w.w(0, 4);
        let book = parse(&mut BitReader::new(&w.bytes)).unwrap();
        let mut w = Writer::new();
        w.code((1 << 19) - 1, 19);
        w.code(5, 19);
        let mut r = BitReader::new(&w.bytes);
        assert_eq!(book.decode_scalar(&mut r), Ok((1 << 19) - 1));
        assert_eq!(book.decode_scalar(&mut r), Ok(5));
    }
}
