//! Canonical Huffman decoding for the AAC spectral and scalefactor codebooks.
//!
//! The tables in [`crate::tables`] store `(code, length)` pairs with the code
//! written MSB first.  A small binary trie is built once at start-up and reused
//! for every symbol, which keeps decoding independent of the code length.

use crate::bitreader::BitReader;
use crate::Error;

pub struct Huffman {
    /// Two children per node; `-1` means "no such branch".
    child: Vec<[i32; 2]>,
    /// Symbol stored at a leaf, or `-1` for internal nodes.
    sym: Vec<i32>,
}

impl Huffman {
    pub fn new(codes: &[u32], bits: &[u8]) -> Self {
        assert_eq!(codes.len(), bits.len());
        let mut h = Huffman {
            child: vec![[-1, -1]],
            sym: vec![-1],
        };
        for (symbol, (&code, &len)) in codes.iter().zip(bits).enumerate() {
            let mut node = 0usize;
            for shift in (0..len).rev() {
                let bit = ((code >> shift) & 1) as usize;
                let next = h.child[node][bit];
                if next < 0 {
                    let idx = h.child.len();
                    h.child.push([-1, -1]);
                    h.sym.push(-1);
                    h.child[node][bit] = idx as i32;
                    node = idx;
                } else {
                    node = next as usize;
                }
            }
            h.sym[node] = symbol as i32;
        }
        h
    }

    pub fn decode(&self, br: &mut BitReader) -> Result<usize, Error> {
        let mut node = 0usize;
        loop {
            let bit = br.read_bit()? as usize;
            let next = self.child[node][bit];
            if next < 0 {
                return Err(Error::InvalidHuffman);
            }
            node = next as usize;
            let s = self.sym[node];
            if s >= 0 {
                return Ok(s as usize);
            }
        }
    }
}
