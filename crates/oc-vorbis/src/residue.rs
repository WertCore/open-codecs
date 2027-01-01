//! Residues (specification section 8): setup decode (8.6.1, identical for
//! all three types) and packet decode (8.6.2) with the format-0
//! interleaving (8.6.3), format-1 sequential order (8.6.4) and format-2
//! channel interleaving reduced to format 1 (8.6.5).

use crate::bitreader::BitReader;
use crate::codebook::{Codebook, ReadFail};
use crate::Error;

fn need(reader: &mut BitReader, n: u32) -> Result<u32, Error> {
    reader
        .read(n)
        .ok_or(Error::Malformed("unexpected end of setup header"))
}

#[derive(Clone, Debug)]
pub struct Residue {
    pub ty: u16,
    pub begin: usize,
    pub end: usize,
    pub partition_size: usize,
    pub classifications: usize,
    pub classbook: usize,
    /// `[class][pass]`; `None` is the stream's "unused" cascade slot.
    pub books: Vec<[Option<usize>; 8]>,
}

pub fn parse(reader: &mut BitReader, ty: u16, codebooks: &[Codebook]) -> Result<Residue, Error> {
    let begin = need(reader, 24)? as usize;
    let end = need(reader, 24)? as usize;
    let partition_size = need(reader, 24)? as usize + 1;
    let classifications = need(reader, 6)? as usize + 1;
    let classbook = need(reader, 8)? as usize;
    if classbook >= codebooks.len() {
        return Err(Error::Malformed("residue classbook out of range"));
    }
    // Section 8.6.1: classifications^dimensions must not exceed the
    // classbook's entry count.
    let dims = codebooks[classbook].dimensions;
    let mut pow: u128 = 1;
    for _ in 0..dims {
        pow = pow.saturating_mul(classifications as u128);
        if pow > codebooks[classbook].entries as u128 {
            return Err(Error::Malformed(
                "residue classifications exceed the classbook entry count",
            ));
        }
    }
    let mut cascade = vec![0u32; classifications];
    for slot in cascade.iter_mut() {
        let low_bits = need(reader, 3)?;
        let high_bits = if need(reader, 1)? == 1 {
            need(reader, 5)?
        } else {
            0
        };
        *slot = high_bits * 8 + low_bits;
    }
    let mut books = vec![[None; 8]; classifications];
    for (i, row) in books.iter_mut().enumerate() {
        for (j, slot) in row.iter_mut().enumerate() {
            if (cascade[i] >> j) & 1 == 1 {
                let book = need(reader, 8)? as usize;
                if book >= codebooks.len() {
                    return Err(Error::Malformed("residue book number out of range"));
                }
                if codebooks[book].lookup_type == 0 {
                    return Err(Error::Malformed(
                        "residue book without a value mapping (lookup type 0)",
                    ));
                }
                *slot = Some(book);
            }
        }
    }
    Ok(Residue {
        ty,
        begin,
        end,
        partition_size,
        classifications,
        classbook,
        books,
    })
}

/// Decode one partition (formats 0 and 1) into `vector` at `offset`.
/// Returns `false` when the packet ended mid-partition.
fn decode_partition(
    reader: &mut BitReader,
    ty: u16,
    book: &Codebook,
    vector: &mut [f32],
    offset: usize,
    partition_size: usize,
) -> Result<bool, Error> {
    let dim = book.dimensions;
    let mut temp = vec![0.0f32; dim];
    if ty == 0 {
        if dim == 0 || partition_size % dim != 0 {
            return Err(Error::Malformed(
                "residue 0 partition size is not a multiple of the codebook dimension",
            ));
        }
        let step = partition_size / dim;
        for i in 0..step {
            match book.decode_vector(reader, &mut temp) {
                Ok(()) => {}
                Err(ReadFail::EndOfPacket) => return Ok(false),
                Err(ReadFail::InvalidCode) => {
                    return Err(Error::Malformed("invalid residue codeword"))
                }
            }
            for j in 0..dim {
                let idx = offset + i + j * step;
                if idx < vector.len() {
                    vector[idx] += temp[j];
                }
            }
        }
    } else {
        let mut i = 0usize;
        while i < partition_size {
            match book.decode_vector(reader, &mut temp) {
                Ok(()) => {}
                Err(ReadFail::EndOfPacket) => return Ok(false),
                Err(ReadFail::InvalidCode) => {
                    return Err(Error::Malformed("invalid residue codeword"))
                }
            }
            for &value in &temp {
                if i >= partition_size {
                    break;
                }
                let idx = offset + i;
                if idx < vector.len() {
                    vector[idx] += value;
                }
                i += 1;
            }
        }
    }
    Ok(true)
}

/// The shared packet-decode loop of section 8.6.2 over a working set of
/// vectors.  End-of-packet stops the decode and returns what was decoded
/// so far, per the specification's nominal-truncation rule.
fn decode_work(
    reader: &mut BitReader,
    residue: &Residue,
    codebooks: &[Codebook],
    ty_for_partition: u16,
    do_not_decode: &[bool],
    work: &mut [Vec<f32>],
) -> Result<(), Error> {
    let ch = work.len();
    let actual_size = work.first().map_or(0, |v| v.len());
    let limit_begin = residue.begin.min(actual_size);
    let limit_end = residue.end.min(actual_size);
    let n_to_read = limit_end.saturating_sub(limit_begin);
    if n_to_read == 0 {
        return Ok(());
    }
    let partitions_to_read = n_to_read / residue.partition_size;
    if partitions_to_read == 0 {
        return Ok(());
    }
    let classwords = codebooks[residue.classbook].dimensions;
    let mut classifications = vec![vec![0usize; partitions_to_read]; ch];
    for pass in 0..8usize {
        let mut partition_count = 0usize;
        while partition_count < partitions_to_read {
            if pass == 0 {
                for j in 0..ch {
                    if do_not_decode[j] {
                        continue;
                    }
                    let mut temp = match codebooks[residue.classbook].decode_scalar(reader) {
                        Ok(v) => v as usize,
                        Err(ReadFail::EndOfPacket) => return Ok(()),
                        Err(ReadFail::InvalidCode) => {
                            return Err(Error::Malformed(
                                "invalid residue classification codeword",
                            ))
                        }
                    };
                    for i in (0..classwords).rev() {
                        let idx = i + partition_count;
                        if idx < partitions_to_read {
                            classifications[j][idx] = temp % residue.classifications;
                        }
                        temp /= residue.classifications;
                    }
                }
            }
            for _ in 0..classwords {
                if partition_count >= partitions_to_read {
                    break;
                }
                for j in 0..ch {
                    if do_not_decode[j] {
                        continue;
                    }
                    let vqclass = classifications[j][partition_count];
                    if let Some(book) = residue.books[vqclass][pass] {
                        let offset =
                            limit_begin + partition_count * residue.partition_size;
                        let done = decode_partition(
                            reader,
                            ty_for_partition,
                            &codebooks[book],
                            &mut work[j],
                            offset,
                            residue.partition_size,
                        )?;
                        if !done {
                            return Ok(());
                        }
                    }
                }
                partition_count += 1;
            }
        }
    }
    Ok(())
}

/// Decode `ch` residue vectors of length `n` (section 8.6).  Vectors
/// flagged in `do_not_decode` stay zero on return (format 2 decodes them
/// anyway when any sibling is decoded, per section 8.6.5).
pub fn decode(
    reader: &mut BitReader,
    residue: &Residue,
    codebooks: &[Codebook],
    do_not_decode: &[bool],
    n: usize,
) -> Result<Vec<Vec<f32>>, Error> {
    let ch = do_not_decode.len();
    if residue.ty == 2 {
        let mut out = vec![vec![0.0f32; n]; ch];
        if do_not_decode.iter().all(|&d| d) {
            return Ok(out);
        }
        let mut work = vec![vec![0.0f32; ch * n]];
        let dnd = [false];
        decode_work(reader, residue, codebooks, 1, &dnd, &mut work)?;
        for i in 0..n {
            for j in 0..ch {
                out[j][i] = work[0][i * ch + j];
            }
        }
        Ok(out)
    } else {
        let mut work = vec![vec![0.0f32; n]; ch];
        decode_work(reader, residue, codebooks, residue.ty, do_not_decode, &mut work)?;
        Ok(work)
    }
}

#[cfg(test)]
mod tests {
    use super::super::codebook::Codebook;
    use super::*;
    use crate::bitreader::BitReader;

    // A hand-built residue: partition size 4, 2 classifications sharing
    // one pass-0 book of dimension 2.  The book is constructed directly
    // (fields are crate-internal) rather than through a setup stream.
    fn fake_book() -> Codebook {
        // One entry codeword space: entries 0..4 all length 2, lookup
        // type 2, multiplicands chosen so entry e -> [e, 10+e].
        let mut w = Vec::new();
        let mut pos = 0usize;
        let put = |v: u32, n: u32, w: &mut Vec<u8>, pos: &mut usize| {
            for i in 0..n {
                let p = *pos + i as usize;
                while w.len() <= (p >> 3) {
                    w.push(0);
                }
                if (v >> i) & 1 == 1 {
                    w[p >> 3] |= 1u8 << (p & 7);
                }
            }
            *pos += n as usize;
        };
        put(0x564342, 24, &mut w, &mut pos);
        put(2, 16, &mut w, &mut pos); // dimensions
        put(4, 24, &mut w, &mut pos); // entries
        put(0, 1, &mut w, &mut pos); // unordered
        put(0, 1, &mut w, &mut pos); // not sparse
        for _ in 0..4 {
            put(1, 5, &mut w, &mut pos); // length 2
        }
        put(2, 4, &mut w, &mut pos); // lookup type 2
        put(0, 32, &mut w, &mut pos); // minimum 0
        put((788 << 21) | 1, 32, &mut w, &mut pos); // delta 1.0
        put(3, 4, &mut w, &mut pos); // value_bits 4
        put(0, 1, &mut w, &mut pos); // sequence_p
        for e in 0..4u32 {
            put(e, 4, &mut w, &mut pos);
            put(10 + e, 4, &mut w, &mut pos);
        }
        let mut r = BitReader::new(&w);
        crate::codebook::parse(&mut r).unwrap()
    }

    #[test]
    fn format1_decode_accumulates_partition() {
        let book = fake_book();
        // Classbook: same book; classifications=2; its dimension 2 means
        // one codeword covers two partitions.  Encode temp=1 (binary
        // codeword 01) -> classifications [1, 0] (descending fill:
        // partition+1 gets 1%2=1, partition+0 gets 1/2=0).
        let residue = Residue {
            ty: 1,
            begin: 0,
            end: 8,
            partition_size: 4,
            classifications: 2,
            classbook: 0,
            books: vec![[Some(0), None, None, None, None, None, None, None],
                         [Some(0), None, None, None, None, None, None, None]],
        };
        let mut bytes = vec![0u8; 16];
        let mut pos = 0usize;
        let put = |v: u32, n: u32, bytes: &mut Vec<u8>, pos: &mut usize| {
            // Codes are written bit-by-bit MSB first for Huffman codes:
            // callers below use codeword values with explicit length.
            for i in (0..n).rev() {
                let p = *pos;
                if (v >> i) & 1 == 1 {
                    bytes[p >> 3] |= 1 << (p & 7);
                }
                *pos += 1;
            }
        };
        // classification codeword entry 1 -> bits 01
        put(0b01, 2, &mut bytes, &mut pos);
        // partition 0 (class 0): entry 2 (10) -> [2,12], entry 3 (11) -> [3,13]
        put(0b10, 2, &mut bytes, &mut pos);
        put(0b11, 2, &mut bytes, &mut pos);
        // partition 1 (class 1): entry 0 (00) -> [0,10], entry 1 (01) -> [1,11]
        put(0b00, 2, &mut bytes, &mut pos);
        put(0b01, 2, &mut bytes, &mut pos);
        let books = vec![book];
        let mut r = BitReader::new(&bytes);
        let out = decode(&mut r, &residue, &books, &[false], 8).unwrap();
        assert_eq!(out[0], vec![2.0, 12.0, 3.0, 13.0, 0.0, 10.0, 1.0, 11.0]);
    }
}
