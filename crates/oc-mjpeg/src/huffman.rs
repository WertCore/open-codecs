//! Huffman tables: ITU-T T.81 Annex C (how a table is specified) and
//! F.2.2.3 (how a code is decoded).
//!
//! A table arrives as the number of codes of each length and the symbols in
//! that order. The codes themselves follow from the counts by the procedure
//! of Figure C.1, and the decoder of F.2.2.3 walks that same structure: a
//! code is the first length whose last code is not smaller than it, and the
//! symbol is the first of that length plus the distance from its first code.
//!
//! That walk is the slow path, for codes longer than [`FAST_BITS`]. Shorter
//! codes are found by one lookup: every peek of [`FAST_BITS`] bits that starts
//! with the code leads to the same entry.

use crate::bitstream::BitReader;
use crate::error::{Error, Result};

const FAST_BITS: u32 = 9;

/// Codes of one Huffman table, ready to decode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Table {
    symbols: Vec<u8>,
    /// For each length: the first and the last code of that length, or -1
    /// when the length has none.
    first: [i32; 17],
    last: [i32; 17],
    /// For each length: where the symbols of that length start in `symbols`.
    start: [usize; 17],
    /// `(length << 8) | symbol` for every peek that begins with a short code,
    /// and 0 for the rest.
    fast: Vec<u16>,
}

impl Table {
    /// The table with `counts` codes of lengths 1 to 16 and the `symbols`
    /// in that order. A table whose codes do not all fit their lengths, or
    /// which has symbols without codes or codes without symbols, is
    /// malformed (T.81 Annex C.2, B.2.4.2).
    pub fn new(counts: &[u8; 16], symbols: &[u8]) -> Result<Table> {
        let mut table = Table {
            symbols: Vec::new(),
            first: [-1; 17],
            last: [-1; 17],
            start: [0; 17],
            fast: vec![0; 1 << FAST_BITS],
        };
        let mut code = 0i32;
        let mut k = 0usize;
        for length in 1..=16 {
            table.start[length] = k;
            for _ in 0..counts[length - 1] {
                if k == symbols.len() {
                    return Err(Error::Malformed("Huffman table: more codes than symbols"));
                }
                if code >= 1 << length {
                    return Err(Error::Malformed("Huffman table: a code is longer than its length"));
                }
                if table.first[length] < 0 {
                    table.first[length] = code;
                }
                table.last[length] = code;
                table.add_fast(code, length as u32, symbols[k]);
                table.symbols.push(symbols[k]);
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        if k != symbols.len() {
            return Err(Error::Malformed("Huffman table: symbols without codes"));
        }
        if k == 0 {
            return Err(Error::Malformed("Huffman table with no codes"));
        }
        Ok(table)
    }

    fn add_fast(&mut self, code: i32, length: u32, symbol: u8) {
        if length <= FAST_BITS {
            let entries = 1 << (FAST_BITS - length);
            let entry = ((length as u16) << 8) | symbol as u16;
            let first = (code as usize) << (FAST_BITS - length);
            self.fast[first..first + entries].fill(entry);
        }
    }

    /// The symbol the next code names, and the length of that code.
    #[inline]
    pub fn decode(&self, reader: &mut BitReader) -> Result<(u8, u32)> {
        let entry = self.fast[reader.peek(FAST_BITS) as usize];
        if entry != 0 {
            let length = (entry >> 8) as u32;
            reader.skip(length);
            return Ok((entry as u8, length));
        }
        self.decode_long(reader)
    }

    /// T.81 F.2.2.3, Figure F.15, for a code longer than [`FAST_BITS`].
    fn decode_long(&self, reader: &mut BitReader) -> Result<(u8, u32)> {
        let mut code = reader.receive(1) as i32;
        let mut length = 1usize;
        while code > self.last[length] {
            if length == 16 {
                return Err(Error::Malformed("invalid Huffman code"));
            }
            code = (code << 1) | reader.receive(1) as i32;
            length += 1;
        }
        Ok((
            self.symbols[self.start[length] + (code - self.first[length]) as usize],
            length as u32,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tables of Annex K: luminance DC, chrominance DC, luminance AC,
    /// chrominance AC.
    pub const DC_LUMA: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    pub const DC_CHROMA: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
    pub const AC_LUMA: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
    pub const AC_CHROMA: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];

    /// The codes Figure C.1 derives from the counts, with their lengths.
    fn derive_codes(counts: &[u8; 16]) -> (Vec<u16>, Vec<u8>) {
        let (mut codes, mut lengths) = (Vec::new(), Vec::new());
        let mut code = 0u16;
        for length in 1..=16 {
            for _ in 0..counts[length - 1] {
                codes.push(code);
                lengths.push(length as u8);
                code += 1;
            }
            code <<= 1;
        }
        (codes, lengths)
    }

    /// Writes `(bits, width)` pairs most significant first into bytes.
    fn pack(parts: &[(u32, u32)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut acc = 0u64;
        let mut n = 0u32;
        for &(bits, width) in parts {
            acc = (acc << width) | bits as u64;
            n += width;
            while n >= 8 {
                n -= 8;
                out.push((acc >> n) as u8);
            }
        }
        if n > 0 {
            out.push((acc << (8 - n)) as u8);
        }
        out
    }

    #[test]
    fn a_table_decodes_every_code_of_every_length_it_has() {
        // Every code of the luminance AC table, each followed by a filler
        // of ones, decodes to its own symbol; filler ones never start a
        // code, so a wrong length would give a wrong symbol.
        let symbols: Vec<u8> = (0..162).collect();
        for counts in [AC_LUMA, AC_CHROMA] {
            let table = Table::new(&counts, &symbols).unwrap();
            let (codes, lengths) = derive_codes(&counts);
            let mut parts = Vec::new();
            for (k, &code) in codes.iter().enumerate() {
                parts.push((code as u32, lengths[k] as u32));
                parts.push((0b11111111, 8));
            }
            let packed = pack(&parts);
            let mut reader = BitReader::new(&packed);
            for k in 0..codes.len() {
                let (symbol, length) = table.decode(&mut reader).unwrap();
                assert_eq!((symbol as usize, length as usize), (k, lengths[k] as usize), "code {k}");
                reader.skip(8);
            }
        }
    }

    #[test]
    fn annex_k_dc_codes_are_the_published_ones() {
        // Table K.3: 0 is 00; the five codes of length three, 010 to 110,
        // are 1 to 5; then 6 is 1110 and every further symbol adds a one.
        let (codes, lengths) = derive_codes(&DC_LUMA);
        assert_eq!(&codes[..7], &[0b00, 0b010, 0b011, 0b100, 0b101, 0b110, 0b1110]);
        assert_eq!(&lengths[..7], &[2, 3, 3, 3, 3, 3, 4]);
        assert_eq!(codes[11], 0b111111110);
        // Table K.4: 0 to 2 are 00, 01 and 10; 3 is 110; 11 is eleven ones
        // and a zero.
        let (codes, _) = derive_codes(&DC_CHROMA);
        assert_eq!(&codes[..5], &[0b00, 0b01, 0b10, 0b110, 0b1110]);
        assert_eq!(codes[11], 0b11111111110);
    }

    #[test]
    fn long_codes_take_the_slow_path() {
        // Two codes: 0 (length 1) and 10...0 of 16 bits.
        let mut counts = [0u8; 16];
        counts[0] = 1;
        counts[15] = 1;
        let table = Table::new(&counts, &[7, 9]).unwrap();
        let data = pack(&[(0b0, 1), (0b1, 1), (0, 15), (0b1, 1)]);
        let mut reader = BitReader::new(&data);
        assert_eq!(table.decode(&mut reader).unwrap(), (7, 1));
        assert_eq!(table.decode(&mut reader).unwrap(), (9, 16));
        assert_eq!(reader.position(), 17);
    }

    #[test]
    fn an_unknown_code_is_malformed() {
        // With the code 0 taken, 1 alone is the prefix of nothing.
        let mut counts = [0u8; 16];
        counts[0] = 1;
        let table = Table::new(&counts, &[5]).unwrap();
        let mut reader = BitReader::new(&[0xFF; 4]);
        assert_eq!(
            table.decode(&mut reader),
            Err(Error::Malformed("invalid Huffman code"))
        );
        // 16 ones is not a code in the luminance AC table either.
        let table = Table::new(&AC_LUMA, &(0..162).collect::<Vec<_>>()).unwrap();
        let mut reader = BitReader::new(&[0xFF; 4]);
        assert!(table.decode(&mut reader).is_err());
    }

    #[test]
    fn tables_that_break_annex_c_are_rejected() {
        // Two codes of length one leave no code for a third anywhere.
        let mut counts = [0u8; 16];
        counts[0] = 2;
        counts[1] = 1;
        assert!(Table::new(&counts, &[1, 2, 3]).is_err());
        // The overflow shows two lengths later too.
        let mut late = [0u8; 16];
        late[0] = 1;
        late[1] = 2;
        late[2] = 1;
        assert!(Table::new(&late, &[1, 2, 3, 4]).is_err());
        // Codes without symbols, symbols without codes, nothing at all.
        assert!(Table::new(&DC_LUMA, &[0, 1]).is_err());
        assert!(Table::new(&DC_LUMA, &(0..12).chain([99]).collect::<Vec<_>>()).is_err());
        assert!(Table::new(&[0; 16], &[]).is_err());
        // One code of every length is a complete tree: 0, 10, 110, ...
        let ladder = [1u8; 16];
        assert!(Table::new(&ladder, &(0..16).collect::<Vec<_>>()).is_ok());
        // Two codes of length one is the other complete tree.
        let mut complete = [0u8; 16];
        complete[1] = 2;
        assert_eq!(Table::new(&complete, &[3, 4]).unwrap().decode(&mut BitReader::new(&[0x00])).unwrap().0, 3);
    }

    #[test]
    fn fast_entries_agree_with_the_slow_path() {
        // For a few random peeks, decoding with the fast table and with a
        // reader that is forced down the slow path end at the same place.
        let table = Table::new(&AC_LUMA, &(0..162).collect::<Vec<_>>()).unwrap();
        let slow = Table {
            fast: vec![0; 1 << FAST_BITS],
            ..table.clone()
        };
        let data: Vec<u8> = (0..64).map(|i| (i * 37 + 11) as u8).collect();
        for start in [0usize, 1, 7, 13, 100, 400] {
            let (mut a, mut b) = (BitReader::new(&data), BitReader::new(&data));
            a.set_position(start);
            b.set_position(start);
            assert_eq!(table.decode(&mut a), slow.decode(&mut b), "from bit {start}");
            assert_eq!(a.position(), b.position());
        }
    }
}
