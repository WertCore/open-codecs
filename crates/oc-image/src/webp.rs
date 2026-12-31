//! WebP container decoder: lossy VP8 (`VP8 `, via `oc-vp8`), lossless
//! VP8L (RFC 9649), and the `VP8X` extended container with an `ALPH`
//! chunk or the first `ANMF` animation frame.

use crate::{Image, Result};

pub fn is_webp(data: &[u8]) -> bool {
    data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP"
}

struct Chunks<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Chunks<'a> {
    fn next(&mut self) -> Option<([u8; 4], &'a [u8])> {
        if self.pos + 8 > self.data.len() {
            return None;
        }
        let kind: [u8; 4] = self.data[self.pos..self.pos + 4].try_into().unwrap();
        let size =
            u32::from_le_bytes(self.data[self.pos + 4..self.pos + 8].try_into().unwrap()) as usize;
        self.pos += 8;
        if self.pos + size > self.data.len() {
            return None;
        }
        let body = &self.data[self.pos..self.pos + size];
        self.pos += size + (size & 1);
        Some((kind, body))
    }
}

pub fn decode(data: &[u8]) -> Result<Image> {
    if !is_webp(data) {
        return Err("webp: bad signature".into());
    }
    let mut chunks = Chunks { data, pos: 12 };
    let mut vp8: Option<&[u8]> = None;
    let mut vp8l: Option<&[u8]> = None;
    let mut alph: Option<&[u8]> = None;
    let mut anmf: Option<&[u8]> = None;
    let mut anim = false;
    while let Some((kind, body)) = chunks.next() {
        match &kind {
            b"VP8 " => vp8 = Some(body),
            b"VP8L" => vp8l = Some(body),
            b"ALPH" => alph = Some(body),
            b"VP8X" => {
                if body.len() >= 4 && body[0] & 0x02 != 0 {
                    anim = true;
                }
            }
            b"ANMF" => {
                if anmf.is_none() {
                    anmf = Some(body);
                }
            }
            b"ANIM" => anim = true,
            _ => {}
        }
    }
    if let Some(frame) = anmf {
        // Frame header: x(3) y(3) w-1(3) h-1(3) duration(3) flags(1)
        if frame.len() < 16 {
            return Err("webp: truncated ANMF".into());
        }
        let mut sub = Chunks { data: frame, pos: 16 };
        let mut frame_vp8 = None;
        let mut frame_vp8l = None;
        let mut frame_alph = None;
        while let Some((kind, body)) = sub.next() {
            match &kind {
                b"VP8 " => frame_vp8 = Some(body),
                b"VP8L" => frame_vp8l = Some(body),
                b"ALPH" => frame_alph = Some(body),
                _ => {}
            }
        }
        // The frame header repeats the size that the picture itself has.
        return if let Some(l) = frame_vp8l {
            decode_vp8l(l)
        } else if let Some(v) = frame_vp8 {
            decode_vp8(v, frame_alph)
        } else {
            Err("webp: ANMF without frame data".into())
        };
    }
    if let Some(l) = vp8l {
        return decode_vp8l(l);
    }
    if let Some(v) = vp8 {
        return decode_vp8(v, alph);
    }
    if anim {
        return Err("webp: animation without frames".into());
    }
    Err("webp: no image data".into())
}

fn decode_vp8(data: &[u8], alph: Option<&[u8]>) -> Result<Image> {
    let mut dec = oc_vp8::DecoderState::new();
    let frames = dec.decode_packet(data).map_err(|e| format!("webp: VP8: {e}"))?;
    let frame = frames.last().ok_or("webp: VP8 produced no frame")?;
    let w = frame.width as usize;
    let h = frame.height as usize;
    let [y, u, v] = &frame.planes;
    let cw = (w + 1) / 2;
    let ch = (h + 1) / 2;
    let alpha = alph.map(|a| decode_alpha(a, w, h)).transpose()?;
    let mut rgba = vec![0u8; w * h * 4];
    let mut has_alpha = false;
    for row in 0..h {
        for x in 0..w {
            let yv = y[row * w + x].min(255) as i32;
            let cx = (x / 2).min(cw - 1);
            let cy = (row / 2).min(ch - 1);
            let cb = u[cy * cw + cx].min(255) as i32 - 128;
            let cr = v[cy * cw + cx].min(255) as i32 - 128;
            let l = (yv - 16) * 298;
            let r = ((l + 409 * cr + 128) >> 8).clamp(0, 255) as u8;
            let g = ((l - 100 * cb - 208 * cr + 128) >> 8).clamp(0, 255) as u8;
            let b = ((l + 516 * cb + 128) >> 8).clamp(0, 255) as u8;
            let at = (row * w + x) * 4;
            rgba[at] = r;
            rgba[at + 1] = g;
            rgba[at + 2] = b;
            let a = match &alpha {
                Some(a) => a[row * w + x],
                None => 255,
            };
            rgba[at + 3] = a;
            if a != 255 {
                has_alpha = true;
            }
        }
    }
    Ok(Image { width: w, height: h, rgba, has_alpha })
}

fn decode_alpha(data: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
    if data.is_empty() {
        return Err("webp: empty ALPH".into());
    }
    let header = data[0];
    let compression = header & 0x03;
    let filter = (header >> 2) & 0x03;
    let mut raw = match compression {
        0 => data[1..].to_vec(),
        1 => decode_vp8l_stream(&data[1..], w, h)?
            .into_iter()
            .map(|p| ((p >> 8) & 0xff) as u8)
            .collect(),
        _ => return Err("webp: unsupported ALPH compression".into()),
    };
    if raw.len() < w * h {
        return Err("webp: ALPH too short".into());
    }
    raw.truncate(w * h);
    match filter {
        0 => {}
        1 => {
            for y in 0..h {
                for x in 1..w {
                    raw[y * w + x] = raw[y * w + x].wrapping_add(raw[y * w + x - 1]);
                }
            }
        }
        2 => {
            for y in 1..h {
                for x in 0..w {
                    raw[y * w + x] = raw[y * w + x].wrapping_add(raw[(y - 1) * w + x]);
                }
            }
        }
        3 => {
            for y in 0..h {
                for x in 0..w {
                    let a = if x > 0 { raw[y * w + x - 1] as i32 } else { 0 };
                    let b = if y > 0 { raw[(y - 1) * w + x] as i32 } else { 0 };
                    let c = if x > 0 && y > 0 { raw[(y - 1) * w + x - 1] as i32 } else { 0 };
                    raw[y * w + x] = raw[y * w + x].wrapping_add((a + b - c) as u8);
                }
            }
        }
        _ => {}
    }
    Ok(raw)
}

// ---------------------------------------------------------------------------
// VP8L lossless decoder (RFC 9649 Section 3)

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0, buf: 0, bits: 0 }
    }
    fn fill(&mut self, n: u32) {
        while self.bits < n {
            let b = *self.data.get(self.pos).unwrap_or(&0);
            self.pos += 1;
            self.buf |= (b as u64) << self.bits;
            self.bits += 8;
        }
    }
    fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        if self.bits < n {
            self.fill(n);
        }
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        v
    }
}

const FAST_BITS: u32 = 8;

struct Huff {
    /// Number of codes of each bit length (index 1..=15).
    counts: [u16; 16],
    /// Symbols ordered by (length, symbol).
    symbols: Vec<u16>,
    /// Fast lookup: (length << 16) | symbol, 0 = not a short code.
    fast: Vec<u32>,
    max_len: u32,
}

impl Huff {
    /// A tree that consumes no bits (single symbol, simple code).
    fn single(symbol: u16) -> Self {
        Huff { counts: [0; 16], symbols: vec![symbol], fast: Vec::new(), max_len: 0 }
    }

    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize > 15 {
                return Err("vp8l: code length > 15".into());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for l in 1..16 {
            offsets[l] = total;
            total += counts[l];
        }
        if total == 0 {
            return Ok(Huff::single(0));
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        // A file can have thousands of trees; small ones have small tables.
        let longest = (1..16).rev().find(|&l| counts[l] > 0).unwrap_or(1) as u32;
        let fast_bits = longest.min(FAST_BITS);
        let mut h = Huff { counts, symbols, fast: vec![0; 1 << fast_bits], max_len: 15 };
        // Canonical codes are assigned in order of length then symbol,
        // MSB-first; the bitstream is read LSB-first, so the code is
        // reversed for the fast table (indexed by the low bits of the
        // lookahead buffer).
        let mut code = 0u32;
        let mut k = 0usize;
        for len in 1..=15u32 {
            let n = h.counts[len as usize] as u32;
            for _ in 0..n {
                let rev = reverse_bits(code, len) as usize;
                if len <= fast_bits {
                    // LSB-first stream: the next `len` bits form `rev` in
                    // the low bits of the lookahead, so fill every slot
                    // whose low `len` bits equal `rev`.
                    let entry = (len << 16) | h.symbols[k] as u32;
                    let stride = 1usize << len;
                    let mut idx = rev;
                    while idx < h.fast.len() {
                        h.fast[idx] = entry;
                        idx += stride;
                    }
                }
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        Ok(h)
    }

    fn decode(&self, br: &mut BitReader) -> Result<u16> {
        if self.max_len == 0 {
            return Ok(self.symbols[0]);
        }
        if br.bits < FAST_BITS {
            br.fill(FAST_BITS);
        }
        let peek = br.buf as usize & (self.fast.len() - 1);
        let entry = self.fast[peek];
        if entry != 0 {
            let len = entry >> 16;
            br.buf >>= len;
            br.bits -= len;
            return Ok((entry & 0xffff) as u16);
        }
        // Slow path: decode LSB-first bits into a reversed code, then
        // reverse it to compare with the canonical (MSB-first) codes.
        let mut rev = 0u32;
        for len in 1..=15u32 {
            rev |= br.read(1) << (len - 1);
            let count = self.counts[len as usize] as u32;
            if count == 0 {
                continue;
            }
            let code = reverse_bits(rev, len);
            // First canonical code of this length.
            let mut first = 0u32;
            for l in 1..len {
                first = (first + self.counts[l as usize] as u32) << 1;
            }
            let last = first + count - 1;
            if code >= first && code <= last {
                let mut index = 0usize;
                for l in 1..len {
                    index += self.counts[l as usize] as usize;
                }
                return Ok(self.symbols[index + (code - first) as usize]);
            }
        }
        Err("vp8l: invalid Huffman code".into())
    }
}

fn reverse_bits(mut code: u32, len: u32) -> u32 {
    let mut out = 0u32;
    for _ in 0..len {
        out = (out << 1) | (code & 1);
        code >>= 1;
    }
    out
}

fn read_huffman(br: &mut BitReader, alphabet_size: usize) -> Result<Huff> {
    let simple = br.read(1) != 0;
    if simple {
        let num_symbols = br.read(1) + 1;
        let is_first_8bits = br.read(1) != 0;
        let first = if is_first_8bits { br.read(8) } else { br.read(1) } as usize;
        if first >= alphabet_size {
            return Err("vp8l: simple Huffman symbol out of range".into());
        }
        if num_symbols == 1 {
            return Ok(Huff::single(first as u16));
        }
        let second = br.read(8) as usize;
        if second >= alphabet_size {
            return Err("vp8l: simple Huffman symbol out of range".into());
        }
        let mut lengths = vec![0u8; alphabet_size];
        lengths[first] = 1;
        lengths[second] = 1;
        return Huff::from_lengths(&lengths);
    }
    const ORDER: [usize; 19] = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let num_codes = br.read(4) as usize + 4;
    let mut cl_lengths = [0u8; 19];
    for &idx in ORDER.iter().take(num_codes) {
        cl_lengths[idx] = br.read(3) as u8;
    }
    let cl = Huff::from_lengths(&cl_lengths)?;
    let use_max_symbol = br.read(1) != 0;
    let max_symbol = if use_max_symbol {
        let length_nbits = 2 + 2 * br.read(3);
        2 + br.read(length_nbits) as usize
    } else {
        alphabet_size
    };
    let mut lengths = vec![0u8; alphabet_size];
    // RFC 9649 3.7.2.1.2: code 16 repeats the previous nonzero value
    // (or 8 before any nonzero length has been emitted); codes 17 and 18
    // emit zero runs and do not change that previous value.
    let mut prev = 8u8;
    let mut i = 0usize;
    while i < max_symbol {
        let sym = cl.decode(br)?;
        match sym {
            0..=15 => {
                if i < alphabet_size {
                    lengths[i] = sym as u8;
                }
                if sym != 0 {
                    prev = sym as u8;
                }
                i += 1;
            }
            16 => {
                let repeat = (br.read(2) + 3) as usize;
                for _ in 0..repeat {
                    if i >= max_symbol {
                        break;
                    }
                    if i < alphabet_size {
                        lengths[i] = prev;
                    }
                    i += 1;
                }
            }
            17 => {
                let repeat = (br.read(3) + 3) as usize;
                for _ in 0..repeat {
                    if i >= max_symbol {
                        break;
                    }
                    if i < alphabet_size {
                        lengths[i] = 0;
                    }
                    i += 1;
                }
            }
            _ => {
                let repeat = (br.read(7) + 11) as usize;
                for _ in 0..repeat {
                    if i >= max_symbol {
                        break;
                    }
                    if i < alphabet_size {
                        lengths[i] = 0;
                    }
                    i += 1;
                }
            }
        }
    }
    Huff::from_lengths(&lengths)
}

fn read_length(br: &mut BitReader, code: usize) -> usize {
    if code < 4 {
        return code + 1;
    }
    let prefix = code as u32;
    let extra = (prefix - 2) >> 1;
    let offset = (2 + (prefix & 1)) << extra;
    (offset + br.read(extra) + 1) as usize
}

fn read_distance_code(br: &mut BitReader, code: usize) -> usize {
    if code < 4 {
        return code + 1;
    }
    let prefix = code as u32;
    let extra = (prefix - 2) >> 1;
    let offset = (2 + (prefix & 1)) << extra;
    (offset + br.read(extra) + 1) as usize
}

/// Distance map for the 120 special distance codes (RFC 9649 3.6.2.2.1).
const DIST_MAP: [(i32, i32); 120] = [
    (0, 1), (1, 0), (1, 1), (-1, 1), (0, 2), (2, 0), (1, 2), (-1, 2), (2, 1), (-2, 1),
    (2, 2), (-2, 2), (0, 3), (3, 0), (1, 3), (-1, 3), (3, 1), (-3, 1), (2, 3), (-2, 3),
    (3, 2), (-3, 2), (0, 4), (4, 0), (1, 4), (-1, 4), (4, 1), (-4, 1), (3, 3), (-3, 3),
    (2, 4), (-2, 4), (4, 2), (-4, 2), (0, 5), (3, 4), (-3, 4), (4, 3), (-4, 3), (5, 0),
    (1, 5), (-1, 5), (5, 1), (-5, 1), (2, 5), (-2, 5), (5, 2), (-5, 2), (4, 4), (-4, 4),
    (3, 5), (-3, 5), (5, 3), (-5, 3), (0, 6), (6, 0), (1, 6), (-1, 6), (6, 1), (-6, 1),
    (2, 6), (-2, 6), (6, 2), (-6, 2), (4, 5), (-4, 5), (5, 4), (-5, 4), (3, 6), (-3, 6),
    (6, 3), (-6, 3), (0, 7), (7, 0), (1, 7), (-1, 7), (5, 5), (-5, 5), (7, 1), (-7, 1),
    (4, 6), (-4, 6), (6, 4), (-6, 4), (2, 7), (-2, 7), (7, 2), (-7, 2), (3, 7), (-3, 7),
    (7, 3), (-7, 3), (5, 6), (-5, 6), (6, 5), (-6, 5), (8, 0), (4, 7), (-4, 7), (7, 4),
    (-7, 4), (8, 1), (8, 2), (6, 6), (-6, 6), (8, 3), (5, 7), (-5, 7), (7, 5), (-7, 5),
    (8, 4), (6, 7), (-6, 7), (7, 6), (-7, 6), (8, 5), (7, 7), (-7, 7), (8, 6), (8, 7),
];

/// Convert a distance code (already expanded from prefix + extra bits) to
/// a scan-line distance in pixels.
fn plane_code_to_distance(width: usize, code: usize) -> usize {
    if code > 120 {
        return code - 120;
    }
    let (xi, yi) = DIST_MAP[code - 1];
    let dist = xi + yi * width as i32;
    dist.max(1) as usize
}

/// Decode a VP8L image (starting with the 5-byte header) to RGBA.
fn decode_vp8l(data: &[u8]) -> Result<Image> {
    if data.len() < 5 || data[0] != 0x2f {
        return Err("webp: bad VP8L signature".into());
    }
    let bits = u32::from_le_bytes(data[1..5].try_into().unwrap());
    let w = ((bits & 0x3fff) + 1) as usize;
    let h = (((bits >> 14) & 0x3fff) + 1) as usize;
    let alpha_used = (bits >> 28) & 1 != 0;
    if (bits >> 29) & 7 != 0 {
        return Err("webp: unsupported VP8L version".into());
    }
    let pixels = decode_vp8l_stream(&data[5..], w, h)?;
    let mut rgba = vec![0u8; w * h * 4];
    let mut has_alpha = false;
    // Internally VP8L pixels are packed A<<24 | R<<16 | G<<8 | B (ARGB).
    for (i, p) in pixels.iter().enumerate() {
        let a = ((p >> 24) & 0xff) as u8;
        let r = ((p >> 16) & 0xff) as u8;
        let g = ((p >> 8) & 0xff) as u8;
        let b = (p & 0xff) as u8;
        rgba[i * 4] = r;
        rgba[i * 4 + 1] = g;
        rgba[i * 4 + 2] = b;
        rgba[i * 4 + 3] = a;
        if a != 255 {
            has_alpha = true;
        }
    }
    Ok(Image { width: w, height: h, rgba, has_alpha: has_alpha || alpha_used })
}

fn div_round_up(num: usize, den: usize) -> usize {
    (num + den - 1) / den
}

struct Group {
    green: Huff,
    red: Huff,
    blue: Huff,
    alpha: Huff,
    dist: Huff,
}

fn read_group(br: &mut BitReader, green_size: usize) -> Result<Group> {
    let green = read_huffman(br, green_size)?;
    let red = read_huffman(br, 256)?;
    let blue = read_huffman(br, 256)?;
    let alpha = read_huffman(br, 256)?;
    let dist = read_huffman(br, 40)?;
    Ok(Group { green, red, blue, alpha, dist })
}

/// Decode an entropy-coded image that has no transforms and no meta
/// prefix codes (predictor/colour/palette/entropy sub-images).
fn decode_sub_image(br: &mut BitReader, w: usize, h: usize) -> Result<Vec<u32>> {
    let use_cache = br.read(1) != 0;
    let cache_bits = if use_cache { br.read(4) } else { 0 };
    let cache_size = if use_cache { 1usize << cache_bits } else { 0 };
    let group = read_group(br, 256 + 24 + cache_size)?;
    let mut cache = vec![0u32; cache_size];
    decode_pixels(br, w, h, &group, cache_bits, &mut cache, use_cache, None)
}

fn copy_backref(out: &mut Vec<u32>, len: usize, dist: usize, total: usize) -> Result<()> {
    if dist == 0 || dist > out.len() {
        return Err("vp8l: backward distance beyond output".into());
    }
    let mut src = out.len() - dist;
    for _ in 0..len {
        if out.len() >= total {
            break;
        }
        let px = out[src];
        out.push(px);
        src += 1;
    }
    Ok(())
}

fn cache_insert(cache: &mut [u32], cache_bits: u32, px: u32) {
    if cache.is_empty() {
        return;
    }
    let key = (px.wrapping_mul(0x1e35_a7bd) >> (32 - cache_bits)) as usize;
    if key < cache.len() {
        cache[key] = px;
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_pixels(
    br: &mut BitReader,
    w: usize,
    h: usize,
    group: &Group,
    cache_bits: u32,
    cache: &mut [u32],
    use_cache: bool,
    meta: Option<(u32, usize, usize, &[u32], &[Group])>,
) -> Result<Vec<u32>> {
    let total = w * h;
    let mut out: Vec<u32> = Vec::with_capacity(total);
    while out.len() < total {
        let idx = out.len();
        let g = match meta {
            Some((bits, meta_w, _meta_h, map, groups)) => {
                let x = idx % w;
                let y = idx / w;
                let mx = x >> bits;
                let my = y >> bits;
                let mi = map.get(my * meta_w + mx).copied().unwrap_or(0) as usize;
                &groups[mi.min(groups.len() - 1)]
            }
            None => group,
        };
        let sym = g.green.decode(br)? as usize;
        if sym < 256 {
            let red = g.red.decode(br)? as u32;
            let blue = g.blue.decode(br)? as u32;
            let alpha = g.alpha.decode(br)? as u32;
            // Internal packing: A<<24 | R<<16 | G<<8 | B (ARGB).
            let px = (alpha << 24) | (red << 16) | ((sym as u32) << 8) | blue;
            if use_cache {
                cache_insert(cache, cache_bits, px);
            }
            out.push(px);
        } else if sym < 256 + 24 {
            let len = read_length(br, sym - 256);
            let dcode = g.dist.decode(br)? as usize;
            let raw = read_distance_code(br, dcode);
            let dist = plane_code_to_distance(w, raw);
            let before = out.len();
            copy_backref(&mut out, len, dist, total)?;
            // Every copied pixel enters the cache, in scan order.
            if use_cache {
                for i in before..out.len() {
                    let px = out[i];
                    cache_insert(cache, cache_bits, px);
                }
            }
        } else {
            if !use_cache {
                return Err("vp8l: colour cache symbol without cache".into());
            }
            let cidx = sym - (256 + 24);
            let px = *cache.get(cidx).unwrap_or(&0);
            out.push(px);
            cache_insert(cache, cache_bits, px);
        }
    }
    Ok(out)
}

enum Transform {
    Predictor { bits: u32, bw: usize, modes: Vec<u8> },
    Color { bits: u32, bw: usize, blocks: Vec<[u8; 3]> },
    SubtractGreen,
    ColorIndex { bits: u32, packed_w: usize, full_w: usize, palette: Vec<u32> },
}

fn decode_vp8l_stream(data: &[u8], w: usize, h: usize) -> Result<Vec<u32>> {
    let mut br = BitReader::new(data);
    let mut transforms: Vec<Transform> = Vec::new();
    let mut cur_w = w;
    let cur_h = h;
    let mut seen = [false; 4];
    while br.read(1) != 0 {
        let kind = br.read(2);
        if std::mem::replace(&mut seen[kind as usize], true) {
            return Err("vp8l: a transform is there twice".into());
        }
        match kind {
            0 => {
                let bits = br.read(3) + 2;
                let sub_w = div_round_up(cur_w, 1 << bits);
                let sub_h = div_round_up(cur_h, 1 << bits);
                let modes = decode_sub_image(&mut br, sub_w, sub_h)?;
                transforms.push(Transform::Predictor {
                    bits,
                    bw: sub_w,
                    modes: modes.into_iter().map(|p| ((p >> 8) & 0xff) as u8).collect(),
                });
            }
            1 => {
                let bits = br.read(3) + 2;
                let sub_w = div_round_up(cur_w, 1 << bits);
                let sub_h = div_round_up(cur_h, 1 << bits);
                let pixels = decode_sub_image(&mut br, sub_w, sub_h)?;
                // Sub-image pixel (ARGB): red=red_to_blue, green=green_to_blue,
                // blue=green_to_red.
                let blocks: Vec<[u8; 3]> = pixels
                    .into_iter()
                    .map(|p| {
                        [
                            (p & 0xff) as u8,         // green_to_red
                            ((p >> 8) & 0xff) as u8,  // green_to_blue
                            ((p >> 16) & 0xff) as u8, // red_to_blue
                        ]
                    })
                    .collect();
                transforms.push(Transform::Color { bits, bw: sub_w, blocks });
            }
            2 => transforms.push(Transform::SubtractGreen),
            3 => {
                let table_size = br.read(8) as usize + 1;
                let mut palette = decode_sub_image(&mut br, table_size, 1)?;
                // Colour table is delta-coded.
                for i in 1..palette.len() {
                    palette[i] = add_px(palette[i], palette[i - 1]);
                }
                let bits = if table_size <= 2 {
                    3
                } else if table_size <= 4 {
                    2
                } else if table_size <= 16 {
                    1
                } else {
                    0
                };
                let packed_w = div_round_up(cur_w, 1 << bits);
                transforms.push(Transform::ColorIndex { bits, packed_w, full_w: cur_w, palette });
                cur_w = packed_w;
            }
            _ => unreachable!(),
        }
    }
    // Main ARGB image: colour cache, optional meta prefix codes, groups,
    // then entropy-coded pixels.
    let use_cache = br.read(1) != 0;
    let cache_bits = if use_cache { br.read(4) } else { 0 };
    if use_cache && !(1..=11).contains(&cache_bits) {
        return Err("vp8l: invalid colour cache size".into());
    }
    let cache_size = if use_cache { 1usize << cache_bits } else { 0 };
    let mut cache = vec![0u32; cache_size];
    let use_meta = br.read(1) != 0;
    let mut pixels;
    if use_meta {
        let meta_bits = br.read(3) + 2;
        let meta_w = div_round_up(cur_w, 1 << meta_bits);
        let meta_h = div_round_up(cur_h, 1 << meta_bits);
        let meta_pixels = decode_sub_image(&mut br, meta_w, meta_h)?;
        let meta_map: Vec<u32> = meta_pixels.iter().map(|p| (p >> 8) & 0xffff).collect();
        let num_groups = meta_map.iter().copied().max().unwrap_or(0) as usize + 1;
        let mut groups = Vec::with_capacity(num_groups);
        for _ in 0..num_groups {
            groups.push(read_group(&mut br, 256 + 24 + cache_size)?);
        }
        pixels = decode_pixels(
            &mut br,
            cur_w,
            cur_h,
            &groups[0],
            cache_bits,
            &mut cache,
            use_cache,
            Some((meta_bits, meta_w, meta_h, &meta_map, &groups)),
        )?;
    } else {
        let group = read_group(&mut br, 256 + 24 + cache_size)?;
        pixels = decode_pixels(&mut br, cur_w, cur_h, &group, cache_bits, &mut cache, use_cache, None)?;
    }
    // Inverse transforms in reverse order.
    let mut out_w = cur_w;
    let out_h = cur_h;
    for t in transforms.iter().rev() {
        match t {
            Transform::Predictor { bits, bw, modes } => {
                apply_predictor(&mut pixels, out_w, out_h, *bits, *bw, modes);
            }
            Transform::Color { bits, bw, blocks } => {
                apply_color(&mut pixels, out_w, out_h, *bits, *bw, blocks);
            }
            Transform::SubtractGreen => {
                for p in &mut pixels {
                    let g = (*p >> 8) & 0xff;
                    let r = (((*p >> 16) & 0xff) + g) & 0xff;
                    let b = ((*p & 0xff) + g) & 0xff;
                    *p = (*p & 0xff00_ff00) | (r << 16) | b;
                }
            }
            Transform::ColorIndex { bits, packed_w, full_w, palette } => {
                // The last pixel of a packed row may hold more than there are.
                let new_w = *full_w;
                let unpacked = unpack_color_index(&pixels, *packed_w, out_h, *bits, palette, new_w);
                pixels = unpacked;
                out_w = new_w;
            }
        }
    }
    if out_w != w || out_h != h {
        return Err(format!("vp8l: output size {out_w}x{out_h} != {w}x{h}").into());
    }
    Ok(pixels)
}

fn unpack_color_index(
    packed: &[u32],
    packed_w: usize,
    h: usize,
    bits: u32,
    palette: &[u32],
    out_w: usize,
) -> Vec<u32> {
    let per_pixel = 1usize << bits;
    let mut out = vec![0u32; out_w * h];
    for y in 0..h {
        for px in 0..packed_w {
            let p = packed[y * packed_w + px];
            // The index lives in the green channel (bits 15..8).
            let v = (p >> 8) & 0xff;
            if bits == 0 {
                let idx = v as usize;
                if px < out_w {
                    out[y * out_w + px] = palette.get(idx).copied().unwrap_or(0);
                }
            } else {
                // width_bits 1/2/3 pack 2/4/8 indices of 4/2/1 bits each.
                let index_bits = 8 >> bits;
                let mask = (1u32 << index_bits) - 1;
                for i in 0..per_pixel {
                    let x = px * per_pixel + i;
                    if x >= out_w {
                        break;
                    }
                    let idx = ((v >> (i as u32 * index_bits)) & mask) as usize;
                    out[y * out_w + x] = palette.get(idx).copied().unwrap_or(0);
                }
            }
        }
    }
    out
}

fn apply_color(pixels: &mut [u32], w: usize, h: usize, bits: u32, bw: usize, blocks: &[[u8; 3]]) {
    for y in 0..h {
        for x in 0..w {
            let block = (y >> bits) * bw + (x >> bits);
            let Some(&[g2r, g2b, r2b]) = blocks.get(block) else { continue };
            let p = pixels[y * w + x];
            let a = (p >> 24) & 0xff;
            let r = ((p >> 16) & 0xff) as i32;
            let g = ((p >> 8) & 0xff) as i32;
            let b = (p & 0xff) as i32;
            let t = |v: i32, c: i32| -> i32 { ((v as i8 as i32) * (c as i8 as i32)) >> 5 };
            let nr = (r + t(g2r as i32, g)) & 0xff;
            let nb = (b + t(g2b as i32, g) + t(r2b as i32, nr)) & 0xff;
            pixels[y * w + x] =
                (a << 24) | ((nr as u32) << 16) | ((g as u32) << 8) | (nb as u32);
        }
    }
}

fn apply_predictor(pixels: &mut [u32], w: usize, h: usize, bits: u32, bw: usize, modes: &[u8]) {
    for y in 0..h {
        for x in 0..w {
            let block = (y >> bits) * bw + (x >> bits);
            let mode = modes.get(block).copied().unwrap_or(0);
            let pred = predict(pixels, w, x, y, mode);
            let p = pixels[y * w + x];
            let r = (((p >> 16) & 0xff) + ((pred >> 16) & 0xff)) & 0xff;
            let g = (((p >> 8) & 0xff) + ((pred >> 8) & 0xff)) & 0xff;
            let b = ((p & 0xff) + (pred & 0xff)) & 0xff;
            let a = (((p >> 24) & 0xff) + ((pred >> 24) & 0xff)) & 0xff;
            pixels[y * w + x] = (a << 24) | (r << 16) | (g << 8) | b;
        }
    }
}

fn add_px(a: u32, b: u32) -> u32 {
    let bl = ((a & 0xff) + (b & 0xff)) & 0xff;
    let g = (((a >> 8) & 0xff) + ((b >> 8) & 0xff)) & 0xff;
    let r = (((a >> 16) & 0xff) + ((b >> 16) & 0xff)) & 0xff;
    let al = (((a >> 24) & 0xff) + ((b >> 24) & 0xff)) & 0xff;
    (al << 24) | (r << 16) | (g << 8) | bl
}

fn avg2(a: u32, b: u32) -> u32 {
    let ch = |s: u32| (((a >> s) & 0xff) + ((b >> s) & 0xff)) / 2;
    ch(0) | (ch(8) << 8) | (ch(16) << 16) | (ch(24) << 24)
}

fn clamp_add_sub_full(a: u32, b: u32, c: u32) -> u32 {
    let ch = |s: u32| {
        let v = ((a >> s) & 0xff) as i32 + ((b >> s) & 0xff) as i32 - ((c >> s) & 0xff) as i32;
        v.clamp(0, 255) as u32
    };
    ch(0) | (ch(8) << 8) | (ch(16) << 16) | (ch(24) << 24)
}

fn clamp_add_sub_half(a: u32, b: u32) -> u32 {
    let ch = |s: u32| {
        let av = ((a >> s) & 0xff) as i32;
        let bv = ((b >> s) & 0xff) as i32;
        (av + (av - bv) / 2).clamp(0, 255) as u32
    };
    ch(0) | (ch(8) << 8) | (ch(16) << 16) | (ch(24) << 24)
}

fn select_pred(l: u32, t: u32, tl: u32) -> u32 {
    let mut pl = 0i32;
    let mut pt = 0i32;
    for s in [0u32, 8, 16, 24] {
        let lv = ((l >> s) & 0xff) as i32;
        let tv = ((t >> s) & 0xff) as i32;
        let tlv = ((tl >> s) & 0xff) as i32;
        let p = lv + tv - tlv;
        pl += (p - lv).abs();
        pt += (p - tv).abs();
    }
    if pl < pt {
        l
    } else {
        t
    }
}

fn predict(pixels: &[u32], w: usize, x: usize, y: usize, mode: u8) -> u32 {
    // Border rules (RFC 9649 3.5.1).
    if x == 0 && y == 0 {
        return 0xff00_0000;
    }
    if y == 0 {
        return pixels[x - 1];
    }
    if x == 0 {
        return pixels[(y - 1) * w];
    }
    let l = pixels[y * w + x - 1];
    let t = pixels[(y - 1) * w + x];
    let tl = pixels[(y - 1) * w + x - 1];
    let tr = if x + 1 < w { pixels[(y - 1) * w + x + 1] } else { pixels[y * w] };
    match mode {
        0 => 0xff00_0000,
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => avg2(avg2(l, tr), t),
        6 => avg2(l, tl),
        7 => avg2(l, t),
        8 => avg2(tl, t),
        9 => avg2(t, tr),
        10 => avg2(avg2(l, tl), avg2(t, tr)),
        11 => select_pred(l, t, tl),
        12 => clamp_add_sub_full(l, t, tl),
        13 => clamp_add_sub_half(avg2(l, t), tl),
        _ => 0xff00_0000,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Bits(Vec<bool>);

    impl Bits {
        fn put(&mut self, value: u32, bits: u32) -> &mut Self {
            self.0.extend((0..bits).map(|bit| value >> bit & 1 == 1));
            self
        }

        /// Prefix codes with one symbol each: green, red, blue, alpha, distance.
        fn one_colour(&mut self, [green, red, blue, alpha]: [u32; 4]) -> &mut Self {
            for symbol in [green, red, blue, alpha, 0] {
                self.put(1, 1).put(0, 1).put(1, 1).put(symbol, 8);
            }
            self
        }

        fn bytes(&self) -> Vec<u8> {
            self.0.chunks(8).map(|b| b.iter().rev().fold(0, |v, &bit| v << 1 | bit as u8)).collect()
        }
    }

    fn file(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = b"RIFF\0\0\0\0WEBP".to_vec();
        out.extend(kind);
        out.extend((body.len() as u32).to_le_bytes());
        out.extend(body);
        out
    }

    /// Stripes of two colours, with eight pixels in each coded one.
    fn stripes(width: u32, height: u32) -> Vec<u8> {
        let mut bits = Bits::default();
        bits.put(0x2f, 8).put(width - 1, 14).put(height - 1, 14).put(0, 4);
        // A palette of two; the second entry is the difference to the first.
        bits.put(1, 1).put(3, 2).put(1, 8).put(0, 1).one_colour([20, 10, 30, 255]);
        bits.put(0, 1).put(0, 1).put(0, 1).one_colour([0b1010_1010, 0, 0, 0]);
        bits.bytes()
    }

    #[test]
    fn palettes_work_for_all_widths() {
        for width in [1, 8, 13, 16, 17] {
            let image = decode(&file(b"VP8L", &stripes(width, 3))).unwrap();
            assert_eq!((image.width, image.height), (width as usize, 3));
            for x in 0..width as usize {
                let want = if x % 2 == 0 { [10, 20, 30, 255] } else { [20, 40, 60, 254] };
                assert_eq!(image.pixel(x, 2), want);
            }
        }
    }

    #[test]
    fn a_frame_has_the_size_of_its_picture() {
        let picture = file(b"VP8L", &stripes(13, 3))[12..].to_vec();
        // The header says 16 million x 16 million.
        let mut frame = vec![0; 6];
        frame.extend([0xFF; 6]);
        frame.extend([0; 4]);
        frame.extend(&picture);
        let image = decode(&file(b"ANMF", &frame)).unwrap();
        assert_eq!((image.width, image.height), (13, 3));
    }
}
