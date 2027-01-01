//! From-scratch Brotli decoder (RFC 7932).
//!
//! Implements the full format: stream header, meta-blocks (compressed,
//! uncompressed and metadata), simple and complex canonical prefix codes,
//! block types/counts, literal and distance context maps, distance ring
//! buffer, the static dictionary with all 121 word transformations, and the
//! RFC's LSB-first bit packing.  No external library is used; the static
//! tables live in `brotli/tables.rs` and were derived from the RFC and checked
//! against its CRC-32 values.

mod tables;

use crate::{Error, Result};

fn berr<T>(message: impl Into<String>) -> Result<T> {
    Err(Error(format!("brotli: {}", message.into())))
}

const INSERT_LEN_OFFSET: [u32; 24] = [
    0, 1, 2, 3, 4, 5, 6, 8, 10, 14, 18, 26, 34, 50, 66, 98, 130, 194, 322, 578, 1090, 2114, 6210,
    22594,
];
const INSERT_LEN_EXTRA: [u32; 24] = [
    0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 24,
];
const COPY_LEN_OFFSET: [u32; 24] = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 18, 22, 30, 38, 54, 70, 102, 134, 198, 326, 582, 1094,
    2118,
];
const COPY_LEN_EXTRA: [u32; 24] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 24,
];
const BLOCK_LEN_OFFSET: [u32; 26] = [
    1, 5, 9, 13, 17, 25, 33, 41, 49, 65, 81, 97, 113, 145, 177, 209, 241, 305, 369, 497, 753,
    1265, 2289, 4337, 8433, 16625,
];
const BLOCK_LEN_EXTRA: [u32; 26] = [
    2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 24,
];

struct BitReader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader { data, bit: 0 }
    }

    fn read_bit(&mut self) -> Result<u32> {
        if self.bit >= self.data.len() * 8 {
            return berr("unexpected end of stream");
        }
        let b = (self.data[self.bit >> 3] >> (self.bit & 7)) & 1;
        self.bit += 1;
        Ok(b as u32)
    }

    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n > 32 {
            return berr("bit field too wide");
        }
        let mut v = 0u32;
        for i in 0..n {
            v |= self.read_bit()? << i;
        }
        Ok(v)
    }

    /// Byte-align, rejecting non-zero fill bits as RFC 7932 requires.
    fn align_zero(&mut self) -> Result<()> {
        let rem = self.bit & 7;
        if rem != 0 {
            let fill = self.read_bits((8 - rem) as u32)?;
            if fill != 0 {
                return berr("non-zero fill bits");
            }
        }
        Ok(())
    }

    fn byte_pos(&self) -> usize {
        self.bit.div_ceil(8)
    }

    fn skip_bytes(&mut self, n: usize) -> Result<()> {
        if self.bit & 7 != 0 {
            return berr("internal: unaligned skip");
        }
        let start = self.bit / 8;
        let end = start.checked_add(n).ok_or_else(|| Error("brotli: skip overflows".into()))?;
        if end > self.data.len() {
            return berr("unexpected end of stream");
        }
        self.bit = end * 8;
        Ok(())
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.bit & 7 != 0 {
            return berr("internal: unaligned read");
        }
        let start = self.bit / 8;
        let end = start.checked_add(n).ok_or_else(|| Error("brotli: read overflows".into()))?;
        if end > self.data.len() {
            return berr("unexpected end of stream");
        }
        self.bit = end * 8;
        Ok(&self.data[start..end])
    }
}

struct Huffman {
    single: Option<u16>,
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    fn single(symbol: u16) -> Self {
        Huffman {
            single: Some(symbol),
            counts: [0; 16],
            symbols: Vec::new(),
        }
    }

    /// Build a canonical prefix code from per-symbol bit lengths.
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let nonzero = lengths.iter().filter(|&&l| l > 0).count();
        if nonzero == 0 {
            return berr("empty prefix code");
        }
        if nonzero == 1 {
            let symbol = lengths
                .iter()
                .position(|&l| l > 0)
                .ok_or_else(|| Error("brotli: empty prefix code".into()))?;
            return Ok(Huffman::single(symbol as u16));
        }
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize > 15 {
                return berr("prefix code length exceeds 15 bits");
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        // Kraft equality for a complete code.
        let mut kraft = 0u32;
        for len in 1..=15usize {
            kraft += counts[len] as u32 * (1u32 << (15 - len));
        }
        if kraft != 1 << 15 {
            return berr("incomplete or oversubscribed prefix code");
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for len in 1..=15usize {
            offsets[len] = total;
            total += counts[len] as usize;
        }
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                symbols[offsets[len as usize]] = sym as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Huffman {
            single: None,
            counts,
            symbols,
        })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        if let Some(symbol) = self.single {
            return Ok(symbol);
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=15usize {
            code = (code << 1) | br.read_bit()? as i32;
            let count = self.counts[len] as i32;
            if code - first < count {
                let at = index + (code - first);
                return Ok(self.symbols[at as usize]);
            }
            index += count;
            first = (first + count) << 1;
        }
        berr("invalid prefix code word")
    }
}

fn alphabet_bits(alphabet_size: usize) -> u32 {
    if alphabet_size <= 1 {
        0
    } else {
        32 - ((alphabet_size - 1) as u32).leading_zeros()
    }
}

fn read_prefix_code(br: &mut BitReader<'_>, alphabet_size: usize) -> Result<Huffman> {
    let first = br.read_bits(2)?;
    if first == 1 {
        // Simple prefix code (Section 3.4).
        let nsym = br.read_bits(2)? as usize + 1;
        let bits = alphabet_bits(alphabet_size);
        let mut symbols = Vec::with_capacity(nsym);
        for _ in 0..nsym {
            let sym = br.read_bits(bits)? as usize;
            if sym >= alphabet_size {
                return berr("simple prefix code symbol out of range");
            }
            if symbols.contains(&sym) {
                return berr("duplicate symbol in simple prefix code");
            }
            symbols.push(sym);
        }
        if nsym == 1 {
            return Ok(Huffman::single(symbols[0] as u16));
        }
        let mut lengths = vec![0u8; alphabet_size];
        match nsym {
            2 => {
                lengths[symbols[0]] = 1;
                lengths[symbols[1]] = 1;
            }
            3 => {
                lengths[symbols[0]] = 1;
                lengths[symbols[1]] = 2;
                lengths[symbols[2]] = 2;
            }
            4 => {
                let tree_select = br.read_bit()?;
                let ls = if tree_select == 0 {
                    [2u8, 2, 2, 2]
                } else {
                    [1, 2, 3, 3]
                };
                for (i, &sym) in symbols.iter().enumerate() {
                    lengths[sym] = ls[i];
                }
            }
            _ => unreachable!(),
        }
        return Huffman::from_lengths(&lengths);
    }
    // Complex prefix code (Section 3.5).  HSKIP is the 2-bit value read
    // above; 1 is the simple marker and is handled by the branch.
    let hskip = first as usize;
    if hskip == 1 {
        return berr("invalid HSKIP value");
    }
    const ORDER: [usize; 18] = [
        1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ];
    let mut cl_lengths = [0u8; 18];
    let mut space = 32u32;
    let mut nonzero = 0usize;
    let mut i = hskip;
    while i < ORDER.len() && space > 0 {
        let len = read_code_length_code_len(br)?;
        cl_lengths[ORDER[i]] = len;
        if len > 0 {
            nonzero += 1;
            let contribution = 32u32 >> len;
            if contribution > space {
                return berr("oversubscribed code-length prefix code");
            }
            space -= contribution;
        }
        i += 1;
    }
    let cl_huffman = if nonzero == 1 {
        let sym = cl_lengths
            .iter()
            .position(|&l| l > 0)
            .ok_or_else(|| Error("brotli: empty code-length code".into()))?;
        Huffman::single(sym as u16)
    } else {
        if space != 0 {
            return berr("incomplete code-length prefix code");
        }
        Huffman::from_lengths(&cl_lengths)?
    };

    let mut lengths = vec![0u8; alphabet_size];
    let mut pos = 0usize;
    let mut code_space = 32768u32;
    let mut last_nonzero = 8u8;
    let mut pending_symbol = 0u8;
    let mut pending_count = 0usize;
    let mut last_encoded: Option<u8> = None;

    fn flush_repeat(
        lengths: &mut [u8],
        pos: &mut usize,
        code_space: &mut u32,
        pending_symbol: &mut u8,
        pending_count: &mut usize,
        last_nonzero: u8,
    ) -> Result<()> {
        let symbol = *pending_symbol;
        if symbol == 0 {
            return Ok(());
        }
        let count = *pending_count;
        if count > lengths.len().saturating_sub(*pos) {
            return berr("code length repeat overruns alphabet");
        }
        let len = if symbol == 16 { last_nonzero } else { 0 };
        if len > 0 {
            let per = 32768u32 >> len;
            let total = per
                .checked_mul(count as u32)
                .ok_or_else(|| Error("brotli: repeat overflow".into()))?;
            if total > *code_space {
                return berr("oversubscribed code lengths");
            }
            *code_space -= total;
        }
        for slot in &mut lengths[*pos..*pos + count] {
            *slot = len;
        }
        *pos += count;
        *pending_symbol = 0;
        *pending_count = 0;
        Ok(())
    }

    while pos < alphabet_size && code_space > 0 {
        let sym = cl_huffman.decode(br)? as u8;
        last_encoded = Some(sym);
        match sym {
            0..=15 => {
                flush_repeat(
                    &mut lengths,
                    &mut pos,
                    &mut code_space,
                    &mut pending_symbol,
                    &mut pending_count,
                    last_nonzero,
                )?;
                if pos >= alphabet_size {
                    return berr("code length overruns alphabet");
                }
                lengths[pos] = sym;
                pos += 1;
                if sym > 0 {
                    last_nonzero = sym;
                    let per = 32768u32 >> sym;
                    if per > code_space {
                        return berr("oversubscribed code lengths");
                    }
                    code_space -= per;
                }
            }
            16 => {
                let add = 3 + br.read_bits(2)? as usize;
                if pending_symbol == 16 {
                    let next = 4usize
                        .checked_mul(pending_count.saturating_sub(2))
                        .and_then(|v| v.checked_add(add))
                        .ok_or_else(|| Error("brotli: repeat overflow".into()))?;
                    if next > alphabet_size {
                        return berr("code length repeat overruns alphabet");
                    }
                    pending_count = next;
                } else {
                    flush_repeat(
                        &mut lengths,
                        &mut pos,
                        &mut code_space,
                        &mut pending_symbol,
                        &mut pending_count,
                        last_nonzero,
                    )?;
                    pending_symbol = 16;
                    pending_count = add;
                }
                // The repeat may complete the code or fill the alphabet; in
                // that case it is the last encoded symbol and must be flushed
                // before the loop can stop.
                let total = (32768u32 >> last_nonzero)
                    .checked_mul(pending_count as u32)
                    .ok_or_else(|| Error("brotli: repeat overflow".into()))?;
                if total > code_space {
                    return berr("oversubscribed code lengths");
                }
                if total == code_space || pos + pending_count >= alphabet_size {
                    flush_repeat(
                        &mut lengths,
                        &mut pos,
                        &mut code_space,
                        &mut pending_symbol,
                        &mut pending_count,
                        last_nonzero,
                    )?;
                    break;
                }
            }
            17 => {
                let add = 3 + br.read_bits(3)? as usize;
                if pending_symbol == 17 {
                    let next = 8usize
                        .checked_mul(pending_count.saturating_sub(2))
                        .and_then(|v| v.checked_add(add))
                        .ok_or_else(|| Error("brotli: repeat overflow".into()))?;
                    if next > alphabet_size {
                        return berr("code length repeat overruns alphabet");
                    }
                    pending_count = next;
                } else {
                    flush_repeat(
                        &mut lengths,
                        &mut pos,
                        &mut code_space,
                        &mut pending_symbol,
                        &mut pending_count,
                        last_nonzero,
                    )?;
                    pending_symbol = 17;
                    pending_count = add;
                }
                if pos + pending_count >= alphabet_size {
                    flush_repeat(
                        &mut lengths,
                        &mut pos,
                        &mut code_space,
                        &mut pending_symbol,
                        &mut pending_count,
                        last_nonzero,
                    )?;
                    break;
                }
            }
            _ => return berr("invalid code length symbol"),
        }
    }
    // A pending repeat at the end is valid (and is the last encoded symbol);
    // flush it now.
    flush_repeat(
        &mut lengths,
        &mut pos,
        &mut code_space,
        &mut pending_symbol,
        &mut pending_count,
        last_nonzero,
    )?;
    if last_encoded == Some(0) || last_encoded == Some(17) {
        return berr("trailing zero code length");
    }
    if code_space != 0 {
        return berr("incomplete prefix code");
    }
    Huffman::from_lengths(&lengths)
}

/// The 2-bit code length code lengths in Section 3.5 (read from the stream
/// right to left, i.e. LSB-first).
fn read_code_length_code_len(br: &mut BitReader<'_>) -> Result<u8> {
    let b0 = br.read_bit()?;
    if b0 == 0 {
        let b1 = br.read_bit()?;
        Ok(if b1 == 0 { 0 } else { 3 })
    } else {
        let b1 = br.read_bit()?;
        if b1 == 0 {
            Ok(4)
        } else {
            let b2 = br.read_bit()?;
            if b2 == 0 {
                Ok(2)
            } else {
                let b3 = br.read_bit()?;
                Ok(if b3 == 0 { 1 } else { 5 })
            }
        }
    }
}

fn read_var_len_256(br: &mut BitReader<'_>) -> Result<usize> {
    if br.read_bit()? == 0 {
        return Ok(1);
    }
    let n = br.read_bits(3)? as usize;
    if n == 0 {
        return Ok(2);
    }
    let extra = br.read_bits(n as u32)? as usize;
    Ok((1usize << n) + 1 + extra)
}

fn read_window_bits(br: &mut BitReader<'_>) -> Result<u32> {
    if br.read_bit()? == 0 {
        return Ok(16);
    }
    // The next three bits are bits 1..3 of the variable-length pattern.
    let n = br.read_bits(3)?;
    if n == 0 {
        // 7-bit patterns 0000001 (17) and x010001 (10..15); x=001 is
        // reserved.
        let h = br.read_bits(3)?;
        match h {
            0 => Ok(17),
            2..=7 => Ok(8 + h),
            _ => berr("invalid window size code"),
        }
    } else {
        Ok(17 + n)
    }
}

fn read_block_count(br: &mut BitReader<'_>, tree: &Huffman) -> Result<u32> {
    let sym = tree.decode(br)? as usize;
    if sym >= BLOCK_LEN_OFFSET.len() {
        return berr("block count symbol out of range");
    }
    Ok(BLOCK_LEN_OFFSET[sym] + br.read_bits(BLOCK_LEN_EXTRA[sym])?)
}

struct BlockCat {
    nbltypes: usize,
    btype: usize,
    prev_btype: usize,
    blen: u32,
    tree_btype: Option<Huffman>,
    tree_blen: Option<Huffman>,
}

impl BlockCat {
    fn read(br: &mut BitReader<'_>) -> Result<Self> {
        let nbltypes = read_var_len_256(br)?;
        if nbltypes >= 2 {
            let tree_btype = read_prefix_code(br, nbltypes + 2)?;
            let tree_blen = read_prefix_code(br, 26)?;
            let blen = read_block_count(br, &tree_blen)?;
            Ok(BlockCat {
                nbltypes,
                btype: 0,
                prev_btype: 1,
                blen,
                tree_btype: Some(tree_btype),
                tree_blen: Some(tree_blen),
            })
        } else {
            Ok(BlockCat {
                nbltypes: 1,
                btype: 0,
                prev_btype: 0,
                blen: 16_777_216,
                tree_btype: None,
                tree_blen: None,
            })
        }
    }

    /// Consume one element of this category, switching blocks when needed.
    fn next(&mut self, br: &mut BitReader<'_>) -> Result<usize> {
        if self.nbltypes >= 2 {
            if self.blen == 0 {
                let tree = self
                    .tree_btype
                    .as_ref()
                    .ok_or_else(|| Error("brotli: missing block type tree".into()))?;
                let sym = tree.decode(br)? as usize;
                let new_type = match sym {
                    0 => self.prev_btype,
                    1 => (self.btype + 1) % self.nbltypes,
                    other => {
                        let t = other - 2;
                        if t >= self.nbltypes {
                            return berr("block type out of range");
                        }
                        t
                    }
                };
                self.prev_btype = self.btype;
                self.btype = new_type;
                let count_tree = self
                    .tree_blen
                    .as_ref()
                    .ok_or_else(|| Error("brotli: missing block count tree".into()))?;
                self.blen = read_block_count(br, count_tree)?;
            }
            self.blen -= 1;
        }
        Ok(self.btype)
    }
}

fn read_context_map(
    br: &mut BitReader<'_>,
    size: usize,
    num_trees: usize,
) -> Result<Vec<u8>> {
    let rlemax = if br.read_bit()? == 0 {
        0usize
    } else {
        br.read_bits(4)? as usize + 1
    };
    let tree = read_prefix_code(br, num_trees + rlemax)?;
    let mut map = vec![0u8; size];
    let mut pos = 0usize;
    while pos < size {
        let sym = tree.decode(br)? as usize;
        if sym == 0 {
            map[pos] = 0;
            pos += 1;
        } else if sym <= rlemax {
            let count = (1usize << sym) + br.read_bits(sym as u32)? as usize;
            if count > size - pos {
                return berr("context map zero run overruns");
            }
            // map is already zero-initialized
            pos += count;
        } else {
            let value = sym - rlemax;
            if value >= num_trees {
                return berr("context map value out of range");
            }
            map[pos] = value as u8;
            pos += 1;
        }
    }
    if br.read_bit()? != 0 {
        let mut mtf = [0u8; 256];
        for (i, slot) in mtf.iter_mut().enumerate() {
            *slot = i as u8;
        }
        for value in map.iter_mut() {
            let index = *value as usize;
            let v = mtf[index];
            *value = v;
            for j in (1..=index).rev() {
                mtf[j] = mtf[j - 1];
            }
            mtf[0] = v;
        }
    }
    let mut seen = [false; 256];
    for &v in &map {
        if v as usize >= num_trees {
            return berr("context map value out of range");
        }
        seen[v as usize] = true;
    }
    for &present in seen.iter().take(num_trees) {
        if !present {
            return berr("context map does not use every prefix tree");
        }
    }
    Ok(map)
}

fn command_codes(code: usize) -> Result<(usize, usize, bool)> {
    if code >= 704 {
        return berr("insert-and-copy symbol out of range");
    }
    let region = code >> 6;
    let (insert_base, copy_base, implicit) = match region {
        0 => (0, 0, true),
        1 => (0, 8, true),
        2 => (0, 0, false),
        3 => (0, 8, false),
        4 => (8, 0, false),
        5 => (8, 8, false),
        6 => (0, 16, false),
        7 => (16, 0, false),
        8 => (8, 16, false),
        9 => (16, 8, false),
        10 => (16, 16, false),
        _ => return berr("insert-and-copy symbol out of range"),
    };
    let insert_code = insert_base + ((code >> 3) & 7);
    let copy_code = copy_base + (code & 7);
    if insert_code >= 24 || copy_code >= 24 {
        return berr("insert-and-copy code out of range");
    }
    Ok((insert_code, copy_code, implicit))
}

fn resolve_distance(
    dcode: usize,
    ndirect: usize,
    npostfix: u32,
    dist_rb: &[u32; 4],
    br: &mut BitReader<'_>,
) -> Result<(u32, bool)> {
    if dcode < 16 {
        let (base, delta) = if dcode < 4 {
            (dist_rb[dcode] as i64, 0i64)
        } else {
            let which = if dcode < 10 { 0 } else { 1 };
            let k = (dcode - 4) % 6;
            let mag = (k / 2 + 1) as i64;
            let delta = if k % 2 == 0 { -mag } else { mag };
            (dist_rb[which] as i64, delta)
        };
        let distance = base + delta;
        if distance <= 0 {
            return berr("distance short code resolves to a non-positive value");
        }
        Ok((distance as u32, dcode != 0))
    } else if dcode < 16 + ndirect {
        Ok(((dcode - 15) as u32, true))
    } else {
        let x = dcode - ndirect - 16;
        let ndistbits = 1 + (x >> (npostfix + 1));
        if ndistbits > 24 {
            return berr("distance code extra bits exceed 24");
        }
        let hcode = x >> npostfix;
        let lcode = x & ((1usize << npostfix) - 1);
        let offset = ((2 + (hcode & 1)) << ndistbits) - 4;
        let dextra = br.read_bits(ndistbits as u32)? as u64;
        let distance = (((offset as u64 + dextra) << npostfix) as u64
            + lcode as u64
            + ndirect as u64
            + 1) as u32;
        Ok((distance, true))
    }
}

fn dict_offset(length: usize) -> usize {
    let mut offset = 0usize;
    for l in 0..length {
        if l >= 4 {
            offset += l * (1usize << tables::NDBITS[l]);
        }
    }
    offset
}

fn ferment(word: &mut [u8], pos: usize) -> usize {
    let b = word[pos];
    if b < 192 {
        if (97..=122).contains(&b) {
            word[pos] = b ^ 32;
        }
        1
    } else if b < 224 {
        if pos + 1 < word.len() {
            word[pos + 1] ^= 32;
        }
        2
    } else {
        if pos + 2 < word.len() {
            word[pos + 2] ^= 5;
        }
        3
    }
}

fn apply_transform(transform_id: usize, word: &[u8]) -> Vec<u8> {
    let transform = &tables::TRANSFORMS[transform_id];
    let mut body = word.to_vec();
    match transform.kind {
        0 => {}
        1 => {
            if !body.is_empty() {
                ferment(&mut body, 0);
            }
        }
        2 => {
            let mut i = 0usize;
            while i < body.len() {
                i += ferment(&mut body, i);
            }
        }
        3..=11 => {
            let n = (transform.kind - 3 + 1) as usize;
            if body.len() <= n {
                body.clear();
            } else {
                body.drain(..n);
            }
        }
        12..=20 => {
            let n = (transform.kind - 12 + 1) as usize;
            if body.len() <= n {
                body.clear();
            } else {
                body.truncate(body.len() - n);
            }
        }
        _ => unreachable!(),
    }
    let mut out =
        Vec::with_capacity(transform.prefix.len() + body.len() + transform.suffix.len());
    out.extend_from_slice(transform.prefix);
    out.extend_from_slice(&body);
    out.extend_from_slice(transform.suffix);
    out
}

/// Decompress one Brotli stream, returning the output and the number of
/// input bytes consumed (the stream ends at a byte boundary, with zero fill
/// bits in the final byte).
#[cfg(test)]
pub fn decompress(data: &[u8]) -> Result<(Vec<u8>, usize)> {
    decompress_at_most(data, usize::MAX)
}

/// Decompresses one stream, of which more than `limit` bytes are an error.
/// Returns the bytes that it takes in `data` as well.
pub fn decompress_at_most(data: &[u8], limit: usize) -> Result<(Vec<u8>, usize)> {
    let mut br = BitReader::new(data);
    let window_bits = read_window_bits(&mut br)?;
    let window_size = (1usize << window_bits) - 16;
    let mut out: Vec<u8> = Vec::new();
    // Ring buffer of the last four distances: index 0 is the most recent.
    let mut dist_rb = [4u32, 11, 15, 16];

    loop {
        let islast = br.read_bit()? != 0;
        if islast {
            let islastempty = br.read_bit()? != 0;
            if islastempty {
                br.align_zero()?;
                return Ok((out, br.byte_pos()));
            }
        }
        let mnib_value = br.read_bits(2)?;
        let mnibbles = match mnib_value {
            3 => 0,
            0 => 4,
            1 => 5,
            2 => 6,
            _ => unreachable!(),
        };
        if mnibbles == 0 {
            if br.read_bit()? != 0 {
                return berr("reserved metadata bit is set");
            }
            let skip_bytes_count = br.read_bits(2)? as usize;
            let mskiplen = if skip_bytes_count > 0 {
                let raw = br.read_bits((skip_bytes_count * 8) as u32)?;
                if skip_bytes_count > 1 {
                    let top_shift = (skip_bytes_count - 1) * 8;
                    if (raw >> top_shift) & 0xff == 0 {
                        return berr("non-minimal metadata length");
                    }
                }
                raw as usize + 1
            } else {
                0
            };
            br.align_zero()?;
            br.skip_bytes(mskiplen)?;
            if islast {
                return Ok((out, br.byte_pos()));
            }
            continue;
        }
        let mlen_raw = br.read_bits(mnibbles * 4)?;
        if mnibbles > 4 {
            let top_shift = (mnibbles - 1) * 4;
            if (mlen_raw >> top_shift) & 0xf == 0 {
                return berr("non-minimal meta-block length");
            }
        }
        let mlen = mlen_raw as usize + 1;
        // A meta-block never makes more than it says.
        if mlen > limit - out.len() {
            return berr("data is too long for its picture");
        }
        if !islast {
            let isuncompressed = br.read_bit()? != 0;
            if isuncompressed {
                br.align_zero()?;
                let bytes = br.read_bytes(mlen)?;
                out.extend_from_slice(bytes);
                continue;
            }
        }

        // Compressed meta-block header.
        let mut lcat = BlockCat::read(&mut br)?;
        let mut icat = BlockCat::read(&mut br)?;
        let mut dcat = BlockCat::read(&mut br)?;

        let npostfix = br.read_bits(2)?;
        let ndirect = (br.read_bits(4)? as usize) << npostfix;
        let postfix_mask = (1usize << npostfix) - 1;

        let mut cmode = Vec::with_capacity(lcat.nbltypes);
        for _ in 0..lcat.nbltypes {
            cmode.push(br.read_bits(2)? as u8);
        }

        let ntreesl = read_var_len_256(&mut br)?;
        let cmap_l = if ntreesl >= 2 {
            read_context_map(&mut br, 64 * lcat.nbltypes, ntreesl)?
        } else {
            vec![0u8; 64 * lcat.nbltypes]
        };
        let ntreesd = read_var_len_256(&mut br)?;
        let cmap_d = if ntreesd >= 2 {
            read_context_map(&mut br, 4 * dcat.nbltypes, ntreesd)?
        } else {
            vec![0u8; 4 * dcat.nbltypes]
        };

        let mut htree_l = Vec::with_capacity(ntreesl);
        for _ in 0..ntreesl {
            htree_l.push(read_prefix_code(&mut br, 256)?);
        }
        let mut htree_i = Vec::with_capacity(icat.nbltypes);
        for _ in 0..icat.nbltypes {
            htree_i.push(read_prefix_code(&mut br, 704)?);
        }
        let distance_alphabet = 16 + ndirect + (48 << npostfix);
        let mut htree_d = Vec::with_capacity(ntreesd);
        for _ in 0..ntreesd {
            htree_d.push(read_prefix_code(&mut br, distance_alphabet)?);
        }

        let mut produced = 0usize;
        while produced < mlen {
            let ibtype = icat.next(&mut br)?;
            let cmd = htree_i[ibtype].decode(&mut br)? as usize;
            let (insert_code, copy_code, implicit_distance) = command_codes(cmd)?;
            let ilen = INSERT_LEN_OFFSET[insert_code] as usize
                + br.read_bits(INSERT_LEN_EXTRA[insert_code])? as usize;
            let clen = COPY_LEN_OFFSET[copy_code] as usize
                + br.read_bits(COPY_LEN_EXTRA[copy_code])? as usize;
            if produced + ilen > mlen {
                return berr("literal insertion exceeds meta-block length");
            }
            for _ in 0..ilen {
                let lbtype = lcat.next(&mut br)?;
                let p1 = out.last().copied().unwrap_or(0);
                let p2 = if out.len() >= 2 {
                    out[out.len() - 2]
                } else {
                    0
                };
                let cid = match cmode[lbtype] {
                    0 => (p1 & 0x3f) as usize,
                    1 => (p1 >> 2) as usize,
                    2 => (tables::LUT0[p1 as usize] | tables::LUT1[p2 as usize]) as usize,
                    3 => ((tables::LUT2[p1 as usize] as usize) << 3)
                        | tables::LUT2[p2 as usize] as usize,
                    _ => return berr("invalid literal context mode"),
                };
                let tree_index = cmap_l[64 * lbtype + cid] as usize;
                let tree = htree_l
                    .get(tree_index)
                    .ok_or_else(|| Error("brotli: literal tree index out of range".into()))?;
                let byte = tree.decode(&mut br)? as u8;
                out.push(byte);
                produced += 1;
            }
            if produced == mlen {
                break;
            }

            let (distance, should_push) = if implicit_distance {
                (dist_rb[0], false)
            } else {
                let dbtype = dcat.next(&mut br)?;
                let cidd = match clen {
                    2 => 0,
                    3 => 1,
                    4 => 2,
                    _ => 3,
                };
                let tree_index = cmap_d[4 * dbtype + cidd] as usize;
                let tree = htree_d
                    .get(tree_index)
                    .ok_or_else(|| Error("brotli: distance tree index out of range".into()))?;
                let dcode = tree.decode(&mut br)? as usize;
                if dcode >= distance_alphabet {
                    return berr("distance symbol out of range");
                }
                let _ = postfix_mask;
                resolve_distance(dcode, ndirect, npostfix, &dist_rb, &mut br)?
            };

            let max_allowed = window_size.min(out.len());
            if distance as usize > max_allowed {
                // Static dictionary reference.
                let word_id = distance as usize - (max_allowed + 1);
                if !(4..=24).contains(&clen) {
                    return berr("static dictionary copy length out of range");
                }
                let nd = tables::NDBITS[clen] as usize;
                let nwords = 1usize << nd;
                let index = word_id % nwords;
                let transform_id = word_id >> nd;
                if transform_id >= tables::TRANSFORMS.len() {
                    return berr("static dictionary transform out of range");
                }
                let offset = dict_offset(clen) + index * clen;
                if offset + clen > tables::DICTIONARY.len() {
                    return berr("static dictionary word out of range");
                }
                let word = &tables::DICTIONARY[offset..offset + clen];
                let transformed = apply_transform(transform_id, word);
                if produced + transformed.len() > mlen {
                    return berr("dictionary copy exceeds meta-block length");
                }
                out.extend_from_slice(&transformed);
                produced += transformed.len();
            } else {
                if distance == 0 {
                    return berr("zero backward distance");
                }
                if produced + clen > mlen {
                    return berr("copy exceeds meta-block length");
                }
                let dist = distance as usize;
                for _ in 0..clen {
                    let b = out[out.len() - dist];
                    out.push(b);
                }
                produced += clen;
                if should_push {
                    dist_rb[3] = dist_rb[2];
                    dist_rb[2] = dist_rb[1];
                    dist_rb[1] = dist_rb[0];
                    dist_rb[0] = distance;
                }
            }
        }
        if islast {
            br.align_zero()?;
            return Ok((out, br.byte_pos()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    #[test]
    fn dictionary_offsets_cover_the_normative_dictionary() {
        let total = dict_offset(24) + 24 * (1usize << tables::NDBITS[24]);
        assert_eq!(total, 122_784);
        assert_eq!(tables::DICTIONARY.len(), 122_784);
        assert_eq!(crc32(tables::DICTIONARY), 0x5136_cb04);
    }

    #[test]
    fn transform_table_matches_rfc_crc() {
        let mut seq = Vec::new();
        for t in &tables::TRANSFORMS {
            seq.extend_from_slice(t.prefix);
            seq.push(0);
            seq.push(t.kind);
            seq.extend_from_slice(t.suffix);
            seq.push(0);
        }
        assert_eq!(seq.len(), 648);
        assert_eq!(crc32(&seq), 0x3d96_5f81);
    }

    #[test]
    fn decompresses_reference_streams() {
        let cases: &[(&[u8], Vec<u8>)] = &[
            (&[0x83, 0x05, 0x80, 0x68, 0x65, 0x6c, 0x6c, 0x6f, 0x20, 0x77, 0x6f, 0x72, 0x6c, 0x64, 0x0a, 0x03], b"hello world\n".to_vec()),
            (&[0x1b, 0xe3, 0x57, 0x00, 0x44, 0xdb, 0x46, 0xa9, 0x2e, 0x24, 0x5b, 0x32, 0x14, 0xc5, 0x53, 0x91, 0x67, 0x72, 0xf2, 0xa7, 0x29, 0x50, 0x1d, 0x98, 0x17, 0xba, 0xb2, 0x59, 0x90, 0x83, 0x6f, 0xe1, 0x95, 0xa7, 0x23, 0xf2, 0xa2, 0xac, 0x36, 0x26, 0xb8, 0x45, 0x1f, 0x18, 0x27, 0xee, 0x09, 0xa0, 0xba, 0xff, 0x10, 0x98, 0x0c, 0x00], "The quick brown fox jumps over the lazy dog. ".repeat(500).into_bytes()),
            (&[0x1b, 0x5f, 0x54, 0xc0, 0x8c, 0x94, 0x6e, 0xde, 0xaa, 0x06, 0x69, 0xa3, 0xbb, 0x93, 0x73, 0x6f, 0x68, 0x14, 0xb8, 0x03, 0xf6, 0xfb, 0x5a, 0x5b, 0x09, 0x86, 0x92, 0xa8, 0x05, 0xea, 0xe6, 0x73, 0x79, 0xb7, 0xdd, 0x10, 0x72, 0xc8, 0x14, 0x7d, 0xff, 0x91, 0x03, 0x82, 0x6f, 0x8d, 0xbd, 0x62, 0xe1, 0x70, 0xdb, 0xaa, 0x77, 0x48, 0xd5, 0x73, 0xe4, 0x48, 0x0a, 0xbc, 0xc8, 0x0c, 0x4f, 0xc8, 0x41, 0x36, 0xe5, 0xc3, 0x3e, 0xa2, 0x86, 0x37, 0x8c, 0xc0, 0x1c, 0x76, 0xa2, 0x9a, 0xeb, 0x82, 0x97, 0xb5, 0x05, 0x8e, 0x51, 0x45, 0x95, 0x6d, 0x6a, 0xd6, 0x96, 0xc8, 0x73, 0x20, 0xdc, 0x7e, 0x7d, 0xa1, 0x25, 0x80, 0x54], " the time of the year and the people with this thing that have from their been more will when make like into then some than other only also back after most about where these first which their there could should would".repeat(100).into_bytes()),
            (&[0x1b, 0x1f, 0x35, 0xe0, 0xad, 0x12, 0x78, 0x13, 0x9b, 0x57, 0x09, 0x26, 0x6c, 0xe5, 0xbd, 0x51, 0x42, 0xd7, 0xca, 0x36, 0xc8, 0x9c, 0x5d, 0xb4, 0x4c, 0x15, 0x7c, 0xed, 0xb1, 0x32, 0x37, 0x39, 0x39, 0xdc, 0x66, 0x56, 0x61, 0x75, 0xb0, 0x01, 0x87, 0x1a, 0x08, 0xa4, 0x9b, 0x0d, 0xe0, 0x03, 0xe3, 0xb0, 0x03, 0xf6, 0x5e, 0x3b, 0x0c, 0xfa, 0xb0, 0xe4, 0x5b, 0xcf, 0x89, 0xe0, 0xe5, 0x21, 0xee, 0x46, 0xcb, 0x74, 0x1a, 0x5b, 0xd0, 0x2d, 0x59, 0x00, 0x40], "Привет мир café résumé naïve 日本語 中文 español ".repeat(200).into_bytes()),
        ];
        for (compressed, expected) in cases {
            let (out, used) = decompress(compressed).expect("decompress");
            assert_eq!(out, *expected);
            assert_eq!(used, compressed.len());
        }
    }

    #[test]
    fn static_dictionary_reference_and_consumed_bytes() {
        let (out, used) = decompress(&[0x62, 0x00, 0x00, 0x00, 0x04, 0x40, 0x08, 0x10, 0x00]).unwrap();
        assert_eq!(out, b"left");
        assert_eq!(used, 9);
        let (out, used) = decompress(&[0x02, 0x01, 0x00, 0x00, 0x04, 0x40, 0x1c, 0x10, 0x00]).unwrap();
        assert_eq!(out, b"equipment");
        assert_eq!(used, 9);
        // Two streams concatenated: the first reports its exact byte length.
        let mut both = vec![0x62, 0x00, 0x00, 0x00, 0x04, 0x40, 0x08, 0x10, 0x00];
        both.extend_from_slice(&[0x02, 0x01, 0x00, 0x00, 0x04, 0x40, 0x1c, 0x10, 0x00]);
        let (first, n) = decompress(&both).unwrap();
        assert_eq!(first, b"left");
        let (second, m) = decompress(&both[n..]).unwrap();
        assert_eq!(second, b"equipment");
        assert_eq!(n + m, both.len());
    }

    #[test]
    fn metadata_and_uncompressed_meta_blocks() {
        let (out, used) = decompress(&[0x2c, 0x01, 0x00, 0x00, 0x00, 0x03]).unwrap();
        assert!(out.is_empty());
        assert_eq!(used, 6);
        let (out, used) = decompress(&[0x80, 0x01, 0x10, 0x68, 0x65, 0x6c, 0x6c, 0x6f, 0x20, 0x75, 0x6e, 0x63, 0x6f, 0x6d, 0x70, 0x72, 0x65, 0x73, 0x73, 0x65, 0x64, 0x20, 0x77, 0x6f, 0x72, 0x6c, 0x64, 0x21, 0x03]).unwrap();
        assert_eq!(out, b"hello uncompressed world!");
        assert_eq!(used, 29);
    }

    #[test]
    fn word_transformations() {
        assert_eq!(apply_transform(0, b"hello"), b"hello");
        assert_eq!(apply_transform(1, b"hello"), b"hello ");
        assert_eq!(apply_transform(3, b"hello"), b"ello");
        assert_eq!(apply_transform(4, b"world"), b"World ");
        assert_eq!(apply_transform(5, b"world"), b"world the ");
        assert_eq!(apply_transform(12, b"world"), b"worl");
        assert_eq!(apply_transform(44, b"world"), b"WORLD");
        assert_eq!(apply_transform(102, b"x"), b"\xc2\xa0x");
        // Ferment on a two-byte UTF-8 sequence flips the continuation byte.
        assert_eq!(apply_transform(4, &[0xc3, 0xa9]), &[0xc3, 0x89, b' ']);
        // Omit longer than the word yields an empty body.
        assert_eq!(apply_transform(54, b"abc"), b"");
    }

    #[test]
    fn rejects_truncated_and_invalid_streams() {
        assert!(decompress(&[]).is_err());
        assert!(decompress(&[0x0b]).is_err());
        // Non-zero fill bits at the end of a last-empty stream.
        assert!(decompress(&[0x3e]).is_err());
    }
}
