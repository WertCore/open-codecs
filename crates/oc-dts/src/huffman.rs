//! Decoding tables for the prefix codes of annex D.5.

use std::sync::OnceLock;

use oc_bitstream::BitReader;

use crate::tables::{self, Book};
use crate::Error;

const PRIMARY_BITS: u32 = 9;

/// Two-level lookup table. An entry with the top bit of `len` set points to a
/// second level indexed by the bits after the first `PRIMARY_BITS`.
pub struct Decoder {
    entries: Vec<Entry>,
}

#[derive(Clone, Copy, Default)]
struct Entry {
    /// The level, or the start of the second-level table.
    value: i16,
    /// Bits to consume, or 0x80 plus the index width of the second level.
    len: u8,
}

impl Decoder {
    fn new(book: &Book) -> Self {
        let mut entries = vec![Entry::default(); 1 << PRIMARY_BITS];
        for prefix in 0..1usize << PRIMARY_BITS {
            let long = book.codes.iter().filter_map(|&(len, code)| {
                let extra = (len as u32).checked_sub(PRIMARY_BITS)?;
                (extra > 0 && (code >> extra) as usize == prefix).then_some(extra)
            });
            if let Some(width) = long.max() {
                entries[prefix] = Entry {
                    value: entries.len() as i16,
                    len: 0x80 | width as u8,
                };
                entries.resize(entries.len() + (1 << width), Entry::default());
            }
        }
        for (index, &(len, code)) in book.codes.iter().enumerate() {
            let (len, code) = (len as u32, code as usize);
            let entry = Entry {
                value: book.first + index as i16,
                len: len as u8,
            };
            let (start, shift, code) = if len <= PRIMARY_BITS {
                (0, PRIMARY_BITS - len, code)
            } else {
                let extra = len - PRIMARY_BITS;
                let link = entries[code >> extra];
                let width = (link.len & 0x7f) as u32;
                (
                    link.value as usize,
                    width - extra,
                    code & ((1 << extra) - 1),
                )
            };
            entries[start + (code << shift)..start + ((code + 1) << shift)].fill(entry);
        }
        Decoder { entries }
    }

    #[inline]
    pub fn read(&self, r: &mut BitReader) -> Result<i32, Error> {
        let bits = r.peek32();
        let mut entry = self.entries[(bits >> (32 - PRIMARY_BITS)) as usize];
        if entry.len & 0x80 != 0 {
            let index = (bits << PRIMARY_BITS) >> (32 - (entry.len & 0x7f) as u32);
            entry = self.entries[entry.value as usize + index as usize];
        }
        r.skip(entry.len as u32)?;
        Ok(entry.value as i32)
    }
}

pub struct Books {
    pub tmode: Vec<Decoder>,
    pub abits: Vec<Decoder>,
    pub scales: Vec<Decoder>,
    /// Quantisation indices by quantiser (`ABITS` 1 to 10) and `SEL`.
    pub levels: Vec<Vec<Decoder>>,
}

pub fn books() -> &'static Books {
    static BOOKS: OnceLock<Books> = OnceLock::new();
    let build = |books: &[Book]| books.iter().map(Decoder::new).collect::<Vec<_>>();
    BOOKS.get_or_init(|| Books {
        tmode: build(&tables::TMODE_BOOKS),
        abits: build(&tables::ABITS_BOOKS),
        scales: build(&tables::SCALE_BOOKS),
        levels: LEVELS.iter().map(|books| build(books)).collect(),
    })
}

static LEVELS: [&[Book]; 10] = [
    &tables::LEVELS_3,
    &tables::LEVELS_5,
    &tables::LEVELS_7,
    &tables::LEVELS_9,
    &tables::LEVELS_13,
    &tables::LEVELS_17,
    &tables::LEVELS_25,
    &tables::LEVELS_33,
    &tables::LEVELS_65,
    &tables::LEVELS_129,
];

#[cfg(test)]
mod tests {
    use super::*;
    use oc_bitstream::BitWriter;

    fn all_books() -> impl Iterator<Item = &'static Book> {
        tables::TMODE_BOOKS
            .iter()
            .chain(&tables::ABITS_BOOKS)
            .chain(&tables::SCALE_BOOKS)
            .chain(LEVELS.iter().copied().flatten())
    }

    #[test]
    fn every_book_is_a_complete_prefix_code() {
        for book in all_books() {
            let mut used = vec![false; 1 << 16];
            for &(len, code) in book.codes {
                assert!((code as u32) < 1 << len);
                let start = (code as usize) << (16 - len);
                for slot in &mut used[start..start + (1 << (16 - len))] {
                    assert!(!std::mem::replace(slot, true));
                }
            }
            assert!(used.into_iter().all(|slot| slot));
        }
    }

    #[test]
    fn every_code_decodes_to_its_level() {
        for book in all_books() {
            let mut w = BitWriter::new();
            for &(len, code) in book.codes {
                w.u(code as u32, len as u32);
            }
            let data = w.into_bytes();
            let mut r = BitReader::new(&data);
            let decoder = Decoder::new(book);
            for index in 0..book.codes.len() {
                let level = book.first as i32 + index as i32;
                assert_eq!(decoder.read(&mut r), Ok(level));
            }
        }
    }

    #[test]
    fn a_code_cut_short_is_an_error() {
        let decoder = &books().scales[0];
        assert!(decoder.read(&mut BitReader::new(&[])).is_err());
    }
}
