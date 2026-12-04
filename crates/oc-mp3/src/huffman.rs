//! Huffman decoding of the quantised spectrum.
//!
//! The 576 coefficients of a granule are split into three regions (two when
//! the block switches windows), each with its own codebook.  The first
//! `big_values` pairs come from the codebooks; the remaining quadruples come
//! from the count1 table, which packs four values that are all -1, 0 or 1.
//!
//! Codebooks 16..=23 and 24..=31 escape values of 15 to a raw `linbits` field,
//! which is how the tables reach large coefficients.

use std::sync::OnceLock;

use crate::bands::{long_offsets, row};
use crate::bitreader::BitReader;
use crate::header::FrameHeader;
use crate::huffman_tables::TABLES;
use crate::side_info::{BlockType, GranuleInfo};

/// Raw bits appended to an escaped 15, per codebook.
static LINBITS: [u8; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 6, 8, 10, 13, 4, 5, 6, 7, 8, 9,
    11, 13,
];

/// Count1 codebooks: the four-bit codes and their widths.  Symbol `n` stands
/// for the quadruple whose bits are `n`, most significant value first.
static QUAD_CODES: [[u8; 16]; 2] = [
    [1, 5, 4, 5, 6, 5, 4, 4, 7, 3, 6, 0, 7, 2, 3, 1],
    [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
];
static QUAD_BITS: [[u8; 16]; 2] = [
    [1, 4, 4, 5, 4, 6, 5, 6, 4, 5, 5, 6, 5, 6, 6, 6],
    [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
];

#[derive(Clone, Copy)]
struct Node {
    /// Child index for a zero or one bit, or -1 when there is no child.
    child: [i16; 2],
    /// Decoded pair for a leaf.
    symbol: (u8, u8),
    leaf: bool,
}

impl Default for Node {
    fn default() -> Self {
        Node {
            child: [-1, -1],
            symbol: (0, 0),
            leaf: false,
        }
    }
}

struct Trees {
    nodes: Vec<Node>,
    roots: [u16; 32],
}

fn trees() -> &'static Trees {
    static TREES: OnceLock<Trees> = OnceLock::new();
    TREES.get_or_init(|| {
        let mut nodes = Vec::new();
        let mut roots = [0u16; 32];
        for (table, entries) in TABLES.iter().enumerate() {
            let root = nodes.len();
            roots[table] = root as u16;
            nodes.push(Node::default());
            for &(code, length, x, y) in entries.iter() {
                if length == 0 {
                    // The all-zero book decodes to a zero pair without reading.
                    nodes[root].leaf = true;
                    nodes[root].symbol = (0, 0);
                    continue;
                }
                let mut node = root;
                for bit in (0..length).rev() {
                    let bit = ((code as u32 >> bit) & 1) as usize;
                    let next = nodes[node].child[bit];
                    if next < 0 {
                        let index = nodes.len();
                        nodes.push(Node::default());
                        nodes[node].child[bit] = index as i16;
                        node = index;
                    } else {
                        node = next as usize;
                    }
                }
                nodes[node].leaf = true;
                nodes[node].symbol = (x, y);
            }
        }
        Trees { nodes, roots }
    })
}

/// Decode one pair from `table`.  Returns `None` only when the input ends.
fn decode_pair(reader: &mut BitReader, table: u8) -> Option<(u32, u32)> {
    let trees = trees();
    let table = (table & 0x1f) as usize;
    let mut node = trees.roots[table] as usize;
    loop {
        let current = trees.nodes[node];
        if current.leaf {
            return Some((current.symbol.0 as u32, current.symbol.1 as u32));
        }
        let bit = reader.read(1)? as usize;
        let next = current.child[bit];
        if next < 0 {
            return None;
        }
        node = next as usize;
    }
}

/// Decode one count1 quadruple, including the sign bits.
fn decode_quad(reader: &mut BitReader, select: u8) -> Option<[i32; 4]> {
    let select = (select & 1) as usize;
    let mut code = 0u32;
    let mut length = 0u32;
    let symbol = loop {
        if length > 6 {
            return None;
        }
        code = (code << 1) | reader.read(1)?;
        length += 1;
        if let Some(index) = QUAD_BITS[select]
            .iter()
            .zip(QUAD_CODES[select].iter())
            .position(|(&width, &pattern)| width as u32 == length && pattern as u32 == code)
        {
            break index;
        }
    };
    let mut values = [0i32; 4];
    for (slot, value) in values.iter_mut().enumerate() {
        let bit = (symbol >> (3 - slot)) & 1;
        if bit != 0 {
            *value = if reader.read(1)? != 0 { -1 } else { 1 };
        }
    }
    Some(values)
}

/// Number of Huffman pairs in the first two regions.
fn region_pairs(header: &FrameHeader, info: &GranuleInfo) -> (u32, u32) {
    if info.window_switching {
        let first = if info.block_type == BlockType::Short {
            if header.sample_rate == 8000 {
                36
            } else {
                18
            }
        } else {
            long_offsets(row(header))[8] as u32 / 2
        };
        (first, 288)
    } else {
        let offsets = long_offsets(row(header));
        let r0 = (info.region0_count as usize + 1).min(22);
        let r1 = (info.region0_count as usize + info.region1_count as usize + 2).min(22);
        (offsets[r0] as u32 / 2, offsets[r1] as u32 / 2)
    }
}

/// Decode the quantised spectrum of one granule into 576 signed integers.
///
/// `limit` is the bit position where `part2_3_length` ends; decoding never
/// reads past it, and a granule whose data is short simply stops early.  The
/// reader is left on `limit` afterwards: the bits a granule does not spend are
/// padding its encoder added, and the next granule starts after them.
pub fn decode_spectrum(
    reader: &mut BitReader,
    header: &FrameHeader,
    info: &GranuleInfo,
    limit: usize,
) -> Option<[i32; 576]> {
    let mut spectrum = [0i32; 576];
    let (region0, region1) = region_pairs(header, info);
    let big_values = info.big_values as u32;
    let mut index = 0usize;
    let mut pair = 0u32;
    while pair < big_values && reader.bit_pos() < limit {
        let table = if pair < region0 {
            info.table_select[0]
        } else if pair < region1 {
            info.table_select[1]
        } else {
            info.table_select[2]
        };
        let (mut x, mut y) = decode_pair(reader, table)?;
        let linbits = LINBITS[(table & 0x1f) as usize] as u32;
        // Each value is complete before the next one starts: its escape bits
        // (when the codebook has them) and then its sign bit.
        if linbits > 0 && x == 15 {
            x += reader.read(linbits)?;
        }
        let x_negative = x != 0 && reader.read(1)? != 0;
        if linbits > 0 && y == 15 {
            y += reader.read(linbits)?;
        }
        let y_negative = y != 0 && reader.read(1)? != 0;
        spectrum[index] = if x_negative { -(x as i32) } else { x as i32 };
        spectrum[index + 1] = if y_negative { -(y as i32) } else { y as i32 };
        index += 2;
        pair += 1;
    }

    while reader.bit_pos() < limit {
        let start = reader.bit_pos();
        let values = match decode_quad(reader, info.count1table_select) {
            Some(values) => values,
            None => break,
        };
        if reader.bit_pos() > limit {
            // The last quadruple ran past the granule: drop it and rewind.
            reader.set_bit_pos(start);
            break;
        }
        if index + 4 > 576 {
            break;
        }
        spectrum[index..index + 4].copy_from_slice(&values);
        index += 4;
    }

    // Skip whatever padding is left, but never walk off the end of the buffer
    // when a damaged frame claims more data than it carries.
    let end = limit.min(reader.bit_pos() + reader.bits_left());
    if reader.bit_pos() < end {
        reader.set_bit_pos(end);
    }
    Some(spectrum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::side_info::GranuleInfo;

    fn reader_over(bits: &str) -> BitReader<'static> {
        // Build a byte buffer from a string of '0'/'1' characters; spaces are
        // there for readability and are ignored.
        let bits: Vec<u8> = bits.bytes().filter(|byte| *byte != b' ').collect();
        let mut data = vec![0u8; (bits.len() + 7) / 8];
        for (index, byte) in bits.iter().enumerate() {
            if *byte == b'1' {
                data[index / 8] |= 0x80 >> (index % 8);
            }
        }
        BitReader::new(Box::leak(data.into_boxed_slice()))
    }

    #[test]
    fn decodes_table_one_pairs() {
        // Table 1: 1 -> (0,0), 01 -> (1,0), 000 -> (1,1), 001 -> (0,1).
        let mut reader = reader_over("1 01 000 001");
        assert_eq!(decode_pair(&mut reader, 1), Some((0, 0)));
        assert_eq!(decode_pair(&mut reader, 1), Some((1, 0)));
        assert_eq!(decode_pair(&mut reader, 1), Some((1, 1)));
        assert_eq!(decode_pair(&mut reader, 1), Some((0, 1)));
        assert_eq!(reader.bit_pos(), 9);
    }

    #[test]
    fn the_zero_book_reads_nothing() {
        let mut reader = reader_over("1010");
        assert_eq!(decode_pair(&mut reader, 0), Some((0, 0)));
        assert_eq!(reader.bit_pos(), 0);
    }

    #[test]
    fn count1_signs_follow_the_code() {
        // Table A, code 1 -> all four zero, no sign bits.
        let mut reader = reader_over("1");
        assert_eq!(decode_quad(&mut reader, 0), Some([0, 0, 0, 0]));
        assert_eq!(reader.bit_pos(), 1);
        // Table A, code 0101 -> (0,0,0,1) then one sign bit.
        let mut reader = reader_over("0101 1");
        assert_eq!(decode_quad(&mut reader, 0), Some([0, 0, 0, -1]));
        // Table B is the complement: 0000 -> all ones, four sign bits.
        let mut reader = reader_over("0000 0 1 0 1");
        assert_eq!(decode_quad(&mut reader, 1), Some([1, -1, 1, -1]));
        assert_eq!(reader.bit_pos(), 8);
    }

    #[test]
    fn regions_follow_the_band_table() {
        let header = FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x64]).unwrap();
        let info = GranuleInfo {
            region0_count: 7,
            region1_count: 7,
            ..Default::default()
        };
        // 44.1 kHz: band 8 starts at 36, band 16 at 162.
        assert_eq!(region_pairs(&header, &info), (18, 81));
        let switched = GranuleInfo {
            window_switching: true,
            block_type: BlockType::Short,
            ..Default::default()
        };
        assert_eq!(region_pairs(&header, &switched), (18, 288));
    }
}
