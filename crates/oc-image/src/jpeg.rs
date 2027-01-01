//! Baseline, extended sequential and progressive JPEG decoder (ITU-T T.81).
//!
//! Supports 8-bit Huffman-coded streams (SOF0, SOF1, SOF2) with 1, 3 or 4
//! components, any sampling factors and restart markers. Output is RGBA: JFIF
//! YCbCr in full range, grayscale, or RGB, CMYK and YCCK as the Adobe APP14
//! segment says.
//!
//! [`decode_near`] builds the picture at 1/2, 1/4 or 1/8 of its size directly
//! from the low frequencies, for thumbnails and for pictures larger than what
//! is shown. A sequential stream is decoded one row of MCUs at a time, so the
//! coefficients of the whole picture are only kept when it has several scans.
//!
//! A stream that breaks off or is damaged keeps what was decoded before.

use std::sync::mpsc;

use crate::{Image, Result};

pub(crate) const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const FAST_BITS: u32 = 10;

/// Pictures with fewer output pixels than this are decoded on one thread.
const THREADED_PIXELS: usize = 1 << 20;

struct Huff {
    symbols: Vec<u8>,
    mincode: [i32; 17],
    maxcode: [i32; 17],
    valptr: [i32; 17],
    /// Length in the upper byte and symbol in the lower one; 0 for long codes.
    fast: Vec<u16>,
}

impl Huff {
    fn new(counts: &[u8], symbols: &[u8]) -> Result<Self> {
        let mut h = Huff {
            symbols: symbols.to_vec(),
            mincode: [0; 17],
            maxcode: [-1; 17],
            valptr: [0; 17],
            fast: vec![0; 1 << FAST_BITS],
        };
        let mut code = 0usize;
        let mut k = 0usize;
        for len in 1..=16usize {
            let n = counts[len - 1] as usize;
            if code + n > 1 << len {
                return Err("jpeg: Huffman table has too many codes".into());
            }
            h.valptr[len] = k as i32;
            h.mincode[len] = code as i32;
            if len <= FAST_BITS as usize {
                let shift = FAST_BITS as usize - len;
                for i in 0..n {
                    let base = (code + i) << shift;
                    let entry = (len as u16) << 8 | symbols[k + i] as u16;
                    h.fast[base..base + (1 << shift)].fill(entry);
                }
            }
            if n > 0 {
                h.maxcode[len] = (code + n - 1) as i32;
            }
            code = (code + n) << 1;
            k += n;
        }
        Ok(h)
    }
}

/// Reads the entropy-coded data of one scan. At a marker, and at the end of the
/// data, it goes on with zero bits.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
    /// Bits in `buf` that were made up.
    padding: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0, buf: 0, bits: 0, padding: 0 }
    }

    /// Has at least 32 bits in the buffer afterwards.
    #[inline]
    fn refill(&mut self) {
        if self.bits >= 32 {
            return;
        }
        if let Some(four) = self.data.get(self.pos..self.pos + 4) {
            let v = u32::from_be_bytes([four[0], four[1], four[2], four[3]]);
            if !has_ff(v) {
                self.buf = self.buf << 32 | v as u64;
                self.bits += 32;
                self.pos += 4;
                return;
            }
        }
        self.refill_bytes();
    }

    #[cold]
    fn refill_bytes(&mut self) {
        while self.bits <= 48 {
            let byte = match (self.data.get(self.pos), self.data.get(self.pos + 1)) {
                (Some(0xff), Some(0x00)) => {
                    self.pos += 2;
                    0xff
                }
                // A marker, or half of one.
                (Some(0xff), _) | (None, _) => {
                    self.padding += 8;
                    0
                }
                (Some(&b), _) => {
                    self.pos += 1;
                    b
                }
            };
            self.buf = self.buf << 8 | byte as u64;
            self.bits += 8;
        }
    }

    /// More bits were read than there are.
    fn exhausted(&self) -> bool {
        self.padding > self.bits
    }

    #[inline]
    fn get_bits(&mut self, n: u32) -> u32 {
        self.refill();
        self.bits -= n;
        (self.buf >> self.bits) as u32 & ((1u32 << n) - 1)
    }

    #[inline]
    fn get_bit(&mut self) -> bool {
        self.get_bits(1) != 0
    }

    #[inline]
    fn symbol(&mut self, h: &Huff) -> Result<u8> {
        self.refill();
        let peek = (self.buf >> (self.bits - FAST_BITS)) as usize & ((1 << FAST_BITS) - 1);
        let entry = h.fast[peek];
        if entry != 0 {
            self.bits -= (entry >> 8) as u32;
            return Ok(entry as u8);
        }
        for len in FAST_BITS as usize + 1..=16 {
            let code = (self.buf >> (self.bits - len as u32)) as i32 & ((1 << len) - 1);
            if code <= h.maxcode[len] {
                self.bits -= len as u32;
                let at = h.valptr[len] + code - h.mincode[len];
                return h
                    .symbols
                    .get(at as usize)
                    .copied()
                    .ok_or_else(|| "jpeg: Huffman index out of range".into());
            }
        }
        Err("jpeg: invalid Huffman code".into())
    }

    /// Reads a coefficient of `size` bits.
    #[inline]
    fn value(&mut self, size: u32) -> i32 {
        if size == 0 {
            return 0;
        }
        let v = self.get_bits(size) as i32;
        if v < 1 << (size - 1) {
            v - (1 << size) + 1
        } else {
            v
        }
    }

    /// Goes on after the next restart marker. Returns false when there is none.
    fn restart(&mut self) -> bool {
        self.buf = 0;
        self.bits = 0;
        self.padding = 0;
        while let Some(at) = self.data[self.pos..].iter().position(|&b| b == 0xff) {
            self.pos += at;
            match self.data.get(self.pos + 1) {
                Some(0xd0..=0xd7) => {
                    self.pos += 2;
                    return true;
                }
                Some(_) => self.pos += 1,
                None => break,
            }
        }
        self.pos = self.data.len();
        false
    }
}

/// Whether one of the bytes is 0xff.
#[inline]
fn has_ff(v: u32) -> bool {
    let inverted = !v;
    inverted.wrapping_sub(0x0101_0101) & !inverted & 0x8080_8080 != 0
}

struct Component {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    /// Size in blocks, up to whole MCUs.
    bw: usize,
    bh: usize,
    /// Samples that a block becomes, in each direction: 8, 4, 2 or 1.
    size: usize,
    /// Coefficients in zigzag order before the quantisation is undone, for the
    /// whole picture. Empty when it is decoded one row at a time.
    coeffs: Vec<i16>,
}

struct Frame {
    width: usize,
    height: usize,
    progressive: bool,
    comps: Vec<Component>,
    hmax: usize,
    vmax: usize,
    mcu_cols: usize,
    mcu_rows: usize,
    /// Samples that a block of the most detailed component becomes.
    size: usize,
}

impl Frame {
    fn out_width(&self) -> usize {
        (self.width * self.size).div_ceil(8)
    }

    fn out_height(&self) -> usize {
        (self.height * self.size).div_ceil(8)
    }

    /// Rows of the output that a row of MCUs has.
    fn row_height(&self) -> usize {
        self.vmax * self.size
    }
}

struct ScanComp {
    comp: usize,
    td: usize,
    ta: usize,
}

struct Scan {
    comps: Vec<ScanComp>,
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
}

struct Tables {
    /// In zigzag order.
    quant: [[u16; 64]; 4],
    dc: [Option<Huff>; 4],
    ac: [Option<Huff>; 4],
    restart_interval: usize,
}

pub fn is_jpeg(data: &[u8]) -> bool {
    data.len() >= 3 && data[0] == 0xff && data[1] == 0xd8
}

/// The next marker from `pos` on and the contents of its segment, if it has one.
/// `pos` moves behind both.
pub(crate) fn next_marker<'a>(data: &'a [u8], pos: &mut usize) -> Option<(u8, Option<&'a [u8]>)> {
    while *pos + 2 <= data.len() {
        let (first, marker) = (data[*pos], data[*pos + 1]);
        if first != 0xff || marker == 0xff || marker == 0 {
            *pos += 1;
            continue;
        }
        *pos += 2;
        // These stand alone.
        if matches!(marker, 0xd0..=0xd9 | 0x01) {
            return Some((marker, None));
        }
        let segment = segment(data, *pos);
        *pos += segment.map_or(0, |segment| 2 + segment.len());
        return Some((marker, segment));
    }
    None
}

/// The size of the picture that [`decode`] makes of the same file.
pub fn image_size(data: &[u8]) -> Result<(usize, usize)> {
    let mut pos = 2usize;
    while let Some((marker, segment)) = next_marker(data, &mut pos) {
        match marker {
            0xc0..=0xc2 => return frame_size(segment.ok_or("jpeg: truncated segment")?),
            0xd9 | 0xda => break,
            _ if segment.is_none() && !matches!(marker, 0xd0..=0xd8 | 0x01) => break,
            _ => {}
        }
    }
    Err("jpeg: no SOF marker".into())
}

/// Width and height from the contents of an SOF segment.
fn frame_size(segment: &[u8]) -> Result<(usize, usize)> {
    let &[_, h1, h0, w1, w0, _, ..] = segment else { return Err("jpeg: bad SOF".into()) };
    let (width, height) = (u16::from_be_bytes([w1, w0]) as usize, u16::from_be_bytes([h1, h0]) as usize);
    if width == 0 || height == 0 {
        return Err("jpeg: zero dimensions".into());
    }
    Ok((width, height))
}

pub fn decode(data: &[u8]) -> Result<Image> {
    decode_near(data, 0)
}

/// [`decode`] that gives up on a picture of more than `max_pixels`, before it
/// takes memory for it.
pub fn decode_at_most(data: &[u8], max_pixels: usize) -> Result<Image> {
    decode_limited(data, 0, max_pixels)
}

/// Decodes at the smallest of 1/8, 1/4, 1/2 and the full size whose longest edge
/// is at least about `max_dim` (up to an eighth less), or at the full size for
/// 0. [`image_size`] has the original size.
pub fn decode_near(data: &[u8], max_dim: usize) -> Result<Image> {
    decode_limited(data, max_dim, oc_media::MAX_PICTURE_PIXELS)
}

fn decode_limited(data: &[u8], max_dim: usize, max_pixels: usize) -> Result<Image> {
    if !is_jpeg(data) {
        return Err("jpeg: bad signature".into());
    }
    let mut tables = Tables {
        quant: [[1; 64]; 4],
        dc: [None, None, None, None],
        ac: [None, None, None, None],
        restart_interval: 0,
    };
    let mut frame: Option<Frame> = None;
    let mut adobe_transform: Option<u8> = None;
    let mut picture: Option<Vec<u8>> = None;
    let mut scans = 0usize;
    let mut pos = 2usize;
    while let Some((marker, segment)) = next_marker(data, &mut pos) {
        let segment = match segment {
            Some(segment) => segment,
            None if marker == 0xd9 => break,
            None if matches!(marker, 0xd0..=0xd8 | 0x01) => continue,
            None if scans > 0 => break,
            None => return Err("jpeg: truncated segment".into()),
        };
        match marker {
            0xdb => read_quant_tables(segment, &mut tables)?,
            0xc4 => read_huffman_tables(segment, &mut tables)?,
            0xdd => {
                if let [hi, lo, ..] = *segment {
                    tables.restart_interval = u16::from_be_bytes([hi, lo]) as usize;
                }
            }
            0xee => {
                if segment.len() >= 12 && &segment[..5] == b"Adobe" {
                    adobe_transform = Some(segment[11]);
                }
            }
            0xc0..=0xc2 => {
                if frame.is_some() {
                    return Err("jpeg: more than one frame".into());
                }
                frame = Some(read_frame(segment, marker == 0xc2, max_dim, max_pixels)?);
            }
            0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf => {
                return Err("jpeg: lossless, hierarchical and arithmetic coding are not supported".into());
            }
            0xda => {
                let frame = frame.as_mut().ok_or("jpeg: scan before the frame")?;
                let scan = read_scan(segment, frame)?;
                let end = scan_end(data, pos);
                let coded = &data[pos..end];
                pos = end;
                let color = ColorKind::of(frame, adobe_transform);
                if scans == 0 && !frame.progressive && scan.comps.len() == frame.comps.len() {
                    // The only scan there can be.
                    picture = Some(decode_rows(frame, &scan, &tables, coded, color)?);
                    scans = 1;
                    break;
                }
                if frame.comps[0].coeffs.is_empty() {
                    check_coefficients(frame)?;
                }
                for c in &mut frame.comps {
                    if c.coeffs.is_empty() {
                        c.coeffs = vec![0i16; c.bw * c.bh * 64];
                    }
                }
                let result = decode_scan(frame, &scan, &tables, coded);
                if scans == 0 {
                    result?;
                } else if result.is_err() {
                    // The scans so far are a complete picture.
                    break;
                }
                scans += 1;
            }
            _ => {}
        }
    }
    let frame = frame.ok_or("jpeg: no frame")?;
    if scans == 0 {
        return Err("jpeg: no scan data".into());
    }
    let rgba = match picture {
        Some(rgba) => rgba,
        None => render(&frame, &tables, ColorKind::of(&frame, adobe_transform)),
    };
    Ok(Image { width: frame.out_width(), height: frame.out_height(), rgba, has_alpha: false })
}

/// A picture in several scans needs all of its coefficients at once: two bytes
/// each, for up to four components.
fn check_coefficients(frame: &Frame) -> Result<()> {
    let bytes = frame.comps.iter().try_fold(0usize, |sum, c| {
        sum.checked_add(c.bw.checked_mul(c.bh)?.checked_mul(64 * 2)?)
    });
    match bytes {
        Some(bytes) if bytes <= oc_media::MAX_PICTURE_BYTES => Ok(()),
        _ => Err("jpeg: picture is too large for several scans".into()),
    }
}

/// The contents of the segment whose length is at `pos`.
fn segment(data: &[u8], pos: usize) -> Option<&[u8]> {
    let len = u16::from_be_bytes([*data.get(pos)?, *data.get(pos + 1)?]) as usize;
    data.get(pos + 2..pos + len.max(2))
}

/// Entropy-coded data goes up to the next marker that is not a restart.
fn scan_end(data: &[u8], start: usize) -> usize {
    let mut p = start;
    while let Some(at) = data[p..].iter().position(|&b| b == 0xff) {
        p += at;
        match data.get(p + 1) {
            Some(0x00) | Some(0xd0..=0xd7) => p += 2,
            Some(0xff) => p += 1,
            Some(_) => return p,
            None => break,
        }
    }
    data.len()
}

fn read_quant_tables(mut segment: &[u8], tables: &mut Tables) -> Result<()> {
    while let [head, rest @ ..] = segment {
        let table = tables
            .quant
            .get_mut((head & 15) as usize)
            .ok_or("jpeg: bad quantisation table id")?;
        let bytes = if head >> 4 == 0 { 1 } else { 2 };
        let values = rest.get(..64 * bytes).ok_or("jpeg: truncated DQT")?;
        for (q, v) in table.iter_mut().zip(values.chunks_exact(bytes)) {
            *q = v.iter().fold(0, |q, &b| q << 8 | b as u16);
        }
        segment = &rest[64 * bytes..];
    }
    Ok(())
}

fn read_huffman_tables(mut segment: &[u8], tables: &mut Tables) -> Result<()> {
    while let [head, rest @ ..] = segment {
        let id = (head & 15) as usize;
        if id > 3 {
            return Err("jpeg: bad Huffman table id".into());
        }
        let counts = rest.get(..16).ok_or("jpeg: truncated DHT")?;
        let total: usize = counts.iter().map(|&n| n as usize).sum();
        let symbols = rest.get(16..16 + total).ok_or("jpeg: truncated DHT symbols")?;
        let table = Some(Huff::new(counts, symbols)?);
        if head >> 4 == 0 {
            tables.dc[id] = table;
        } else {
            tables.ac[id] = table;
        }
        segment = &rest[16 + total..];
    }
    Ok(())
}

fn read_frame(segment: &[u8], progressive: bool, max_dim: usize, max_pixels: usize) -> Result<Frame> {
    if segment.len() < 6 {
        return Err("jpeg: bad SOF".into());
    }
    let precision = segment[0];
    if precision != 8 {
        return Err(format!("jpeg: unsupported precision {precision}").into());
    }
    let (width, height) = frame_size(segment)?;
    if width * height > max_pixels.min(oc_media::MAX_PICTURE_PIXELS) {
        return Err("jpeg: picture is too large".into());
    }
    let count = segment[5] as usize;
    if !matches!(count, 1 | 3 | 4) || segment.len() < 6 + count * 3 {
        return Err("jpeg: bad SOF".into());
    }
    let mut size = 8;
    if max_dim > 0 {
        let longest = width.max(height);
        while size > 1 && longest * (size / 2) / 8 >= max_dim - max_dim / 8 {
            size /= 2;
        }
    }
    let mut comps = Vec::with_capacity(count);
    for c in segment[6..6 + count * 3].chunks_exact(3) {
        let (h, v, tq) = ((c[1] >> 4) as usize, (c[1] & 15) as usize, c[2] as usize);
        if h == 0 || v == 0 || h > 4 || v > 4 || tq > 3 {
            return Err("jpeg: bad component sampling".into());
        }
        comps.push(Component { id: c[0], h, v, tq, bw: 0, bh: 0, size, coeffs: Vec::new() });
    }
    // The sampling factors of a single component do not matter.
    if count == 1 {
        comps[0].h = 1;
        comps[0].v = 1;
    }
    let hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
    let vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
    let mcu_cols = width.div_ceil(8 * hmax);
    let mcu_rows = height.div_ceil(8 * vmax);
    for c in &mut comps {
        c.bw = mcu_cols * c.h;
        c.bh = mcu_rows * c.v;
        // In a reduced picture, subsampled components have the detail left to
        // be decoded at the size of the others.
        if hmax == 2 * c.h && vmax == 2 * c.v && size < 8 {
            c.size = 2 * size;
        }
    }
    Ok(Frame { width, height, progressive, comps, hmax, vmax, mcu_cols, mcu_rows, size })
}

fn read_scan(segment: &[u8], frame: &Frame) -> Result<Scan> {
    let count = *segment.first().ok_or("jpeg: bad SOS")? as usize;
    if count == 0 || count > 4 || segment.len() < 4 + count * 2 {
        return Err("jpeg: bad SOS".into());
    }
    let mut comps: Vec<ScanComp> = Vec::with_capacity(count);
    for c in segment[1..1 + count * 2].chunks_exact(2) {
        let comp = frame
            .comps
            .iter()
            .position(|known| known.id == c[0])
            .ok_or("jpeg: scan references unknown component")?;
        let (td, ta) = ((c[1] >> 4) as usize, (c[1] & 15) as usize);
        if td > 3 || ta > 3 || comps.iter().any(|c| c.comp == comp) {
            return Err("jpeg: bad SOS".into());
        }
        comps.push(ScanComp { comp, td, ta });
    }
    let last = &segment[1 + count * 2..];
    let (ss, se, ah, al) = if frame.progressive {
        (last[0] as usize, last[1] as usize, (last[2] >> 4) as u32, (last[2] & 15) as u32)
    } else {
        (0, 63, 0, 0)
    };
    if ss > se || se > 63 || al > 13 || (ss == 0 && se != 0 && frame.progressive) || (ss > 0 && count > 1) {
        return Err("jpeg: bad spectral selection".into());
    }
    Ok(Scan { comps, ss, se, ah, al })
}

/// What goes on from one block to the next.
struct Entropy<'a> {
    reader: BitReader<'a>,
    dc: [i32; 4],
    eobrun: u32,
    /// MCUs until the next restart marker.
    until_restart: usize,
}

impl<'a> Entropy<'a> {
    fn new(data: &'a [u8], tables: &Tables) -> Self {
        Entropy {
            reader: BitReader::new(data),
            dc: [0; 4],
            eobrun: 0,
            until_restart: tables.restart_interval,
        }
    }

    /// To be called before each MCU. Returns false at the end of the data.
    #[inline]
    fn next_mcu(&mut self, tables: &Tables) -> bool {
        if tables.restart_interval > 0 {
            if self.until_restart == 0 {
                if !self.reader.restart() {
                    return false;
                }
                self.dc = [0; 4];
                self.eobrun = 0;
                self.until_restart = tables.restart_interval;
            }
            self.until_restart -= 1;
        }
        true
    }

    /// After an error, makes the next MCU start at a restart marker. Returns how
    /// many MCUs that skips.
    fn resync(&mut self) -> usize {
        std::mem::take(&mut self.until_restart)
    }

    /// A block with all its coefficients, which must be zero before.
    #[inline]
    fn sequential(&mut self, block: &mut [i16], index: usize, dc: &Huff, ac: &Huff) -> Result<()> {
        let size = self.reader.symbol(dc)? as u32;
        if size > 11 {
            return Err("jpeg: invalid DC size".into());
        }
        self.dc[index] = self.dc[index].wrapping_add(self.reader.value(size));
        block[0] = self.dc[index] as i16;
        let mut k = 1usize;
        while k < 64 {
            let rs = self.reader.symbol(ac)?;
            let size = (rs & 15) as u32;
            if size == 0 {
                if rs != 0xf0 {
                    break;
                }
                k += 16;
                continue;
            }
            k += (rs >> 4) as usize;
            let value = self.reader.value(size);
            *block.get_mut(k).ok_or("jpeg: AC coefficient overflow")? = value as i16;
            k += 1;
        }
        Ok(())
    }

    fn progressive(&mut self, block: &mut [i16], index: usize, scan: &Scan, tables: &Tables) -> Result<()> {
        let bit = 1i16 << scan.al;
        if scan.ss == 0 {
            if scan.ah == 0 {
                let table = tables.dc[scan.comps[index].td].as_ref().ok_or("jpeg: missing DC table")?;
                let size = self.reader.symbol(table)? as u32;
                if size > 11 {
                    return Err("jpeg: invalid DC size".into());
                }
                self.dc[index] = self.dc[index].wrapping_add(self.reader.value(size));
                block[0] = (self.dc[index] << scan.al) as i16;
            } else if self.reader.get_bit() {
                block[0] |= bit;
            }
            return Ok(());
        }
        let table = tables.ac[scan.comps[index].ta].as_ref().ok_or("jpeg: missing AC table")?;
        let mut k = scan.ss;
        if scan.ah == 0 {
            if self.eobrun > 0 {
                self.eobrun -= 1;
                return Ok(());
            }
            while k <= scan.se {
                let rs = self.reader.symbol(table)?;
                let run = (rs >> 4) as u32;
                let size = (rs & 15) as u32;
                if size == 0 {
                    if run != 15 {
                        self.eobrun = (1 << run) - 1 + self.reader.get_bits(run);
                        break;
                    }
                    k += 16;
                    continue;
                }
                k += run as usize;
                if k > scan.se {
                    return Err("jpeg: AC coefficient overflow".into());
                }
                block[k] = (self.reader.value(size) << scan.al) as i16;
                k += 1;
            }
            return Ok(());
        }
        // One more bit for the coefficients that are not zero, and new ones.
        if self.eobrun == 0 {
            while k <= scan.se {
                let rs = self.reader.symbol(table)?;
                let mut run = (rs >> 4) as u32;
                let mut value = 0i16;
                match rs & 15 {
                    0 if run != 15 => {
                        self.eobrun = (1 << run) + self.reader.get_bits(run);
                        break;
                    }
                    0 => {}
                    1 => value = if self.reader.get_bit() { bit } else { -bit },
                    _ => return Err("jpeg: invalid refinement magnitude".into()),
                }
                while k <= scan.se {
                    if block[k] != 0 {
                        self.refine(&mut block[k], bit);
                    } else if run == 0 {
                        block[k] = value;
                        k += 1;
                        break;
                    } else {
                        run -= 1;
                    }
                    k += 1;
                }
            }
        }
        if self.eobrun > 0 {
            for value in block[k.min(scan.se + 1)..=scan.se].iter_mut().filter(|v| **v != 0) {
                self.refine(value, bit);
            }
            self.eobrun -= 1;
        }
        Ok(())
    }

    #[inline]
    fn refine(&mut self, value: &mut i16, bit: i16) {
        if self.reader.get_bit() && *value & bit == 0 {
            *value = value.wrapping_add(if *value > 0 { bit } else { -bit });
        }
    }
}

/// Decodes one scan into the coefficients of the whole picture. An error means
/// that nothing was decoded.
fn decode_scan(frame: &mut Frame, scan: &Scan, tables: &Tables, data: &[u8]) -> Result<()> {
    let progressive = frame.progressive;
    // A scan of one component has as many blocks as cover the picture, and not
    // those that only fill the MCUs.
    let single = scan.comps.len() == 1;
    let (cols, rows) = if single {
        let c = &frame.comps[scan.comps[0].comp];
        (
            (frame.width * c.h).div_ceil(8 * frame.hmax),
            (frame.height * c.v).div_ceil(8 * frame.vmax),
        )
    } else {
        (frame.mcu_cols, frame.mcu_rows)
    };
    let mut entropy = Entropy::new(data, tables);
    let mut mcu = 0;
    while mcu < cols * rows {
        if !entropy.next_mcu(tables) {
            break;
        }
        let (mx, my) = (mcu % cols, mcu / cols);
        let mut result = Ok(());
        'mcu: for (index, sc) in scan.comps.iter().enumerate() {
            let c = &mut frame.comps[sc.comp];
            let (h, v) = if single { (1, 1) } else { (c.h, c.v) };
            for by in 0..v {
                for bx in 0..h {
                    let at = ((my * v + by) * c.bw + mx * h + bx) * 64;
                    let block = &mut c.coeffs[at..at + 64];
                    result = if progressive {
                        entropy.progressive(block, index, scan, tables)
                    } else {
                        sequential_tables(sc, tables)
                            .and_then(|(dc, ac)| entropy.sequential(block, index, dc, ac))
                    };
                    if result.is_err() {
                        break 'mcu;
                    }
                }
            }
        }
        if result.is_err() || entropy.reader.exhausted() {
            if mcu == 0 {
                result?;
            }
            if tables.restart_interval == 0 {
                break;
            }
            mcu += entropy.resync();
        }
        mcu += 1;
    }
    Ok(())
}

fn sequential_tables<'a>(sc: &ScanComp, tables: &'a Tables) -> Result<(&'a Huff, &'a Huff)> {
    Ok((
        tables.dc[sc.td].as_ref().ok_or("jpeg: missing DC Huffman table")?,
        tables.ac[sc.ta].as_ref().ok_or("jpeg: missing AC Huffman table")?,
    ))
}

/// Decodes a picture with a single scan, one row of MCUs after the other.
fn decode_rows(frame: &Frame, scan: &Scan, tables: &Tables, data: &[u8], color: ColorKind) -> Result<Vec<u8>> {
    let huffman = scan
        .comps
        .iter()
        .map(|sc| sequential_tables(sc, tables))
        .collect::<Result<Vec<_>>>()?;
    let mut entropy = Entropy::new(data, tables);
    let mut mcu = 0;
    // The MCU from which on the data is good again.
    let mut resume = 0;
    let mut ended = false;
    let mut failure = None;
    let rgba = for_each_row(frame, tables, color, |row, coeffs| {
        for plane in coeffs.iter_mut() {
            plane.fill(0);
        }
        for mx in 0..frame.mcu_cols {
            if ended || mcu < resume {
                mcu += 1;
                continue;
            }
            if !entropy.next_mcu(tables) {
                ended = true;
                continue;
            }
            let mut result = Ok(());
            'mcu: for (index, sc) in scan.comps.iter().enumerate() {
                let c = &frame.comps[sc.comp];
                let (dc, ac) = huffman[index];
                for by in 0..c.v {
                    for bx in 0..c.h {
                        let at = (by * c.bw + mx * c.h + bx) * 64;
                        let block = &mut coeffs[sc.comp][at..at + 64];
                        result = entropy.sequential(block, index, dc, ac);
                        if result.is_err() {
                            break 'mcu;
                        }
                    }
                }
            }
            if result.is_err() || entropy.reader.exhausted() {
                if let (Err(error), 0, 0) = (result, row, mx) {
                    failure = Some(error);
                }
                ended = tables.restart_interval == 0;
                resume = mcu + 1 + entropy.resync();
            }
            mcu += 1;
        }
    });
    match failure {
        Some(error) => Err(error),
        None => Ok(rgba),
    }
}

/// Makes the picture from the coefficients of all scans.
fn render(frame: &Frame, tables: &Tables, color: ColorKind) -> Vec<u8> {
    for_each_row(frame, tables, color, |row, coeffs| {
        for (c, out) in frame.comps.iter().zip(coeffs) {
            let len = out.len();
            out.copy_from_slice(&c.coeffs[row * len..(row + 1) * len]);
        }
    })
}

type Coefficients = Vec<Vec<i16>>;

/// Calls `fill` for the coefficients of each row of MCUs in turn, and makes the
/// picture from them, on several threads when it is large.
fn for_each_row(
    frame: &Frame,
    tables: &Tables,
    color: ColorKind,
    mut fill: impl FnMut(usize, &mut Coefficients),
) -> Vec<u8> {
    let (width, height) = (frame.out_width(), frame.out_height());
    let mut rgba = vec![0u8; width * height * 4];
    let rows = rgba.chunks_mut(width * 4 * frame.row_height()).enumerate();
    let new_coefficients =
        || -> Coefficients { frame.comps.iter().map(|c| vec![0i16; c.bw * c.v * 64]).collect() };
    let threads = if width * height < THREADED_PIXELS {
        1
    } else {
        std::thread::available_parallelism().map_or(1, |n| n.get()).min(4)
    };
    if threads == 1 {
        let mut coeffs = new_coefficients();
        let mut renderer = Renderer::new(frame, tables, color);
        for (row, out) in rows {
            fill(row, &mut coeffs);
            renderer.row(&coeffs, out);
        }
        return rgba;
    }
    std::thread::scope(|scope| {
        let (done, free) = mpsc::channel::<Coefficients>();
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                let (jobs, queue) = mpsc::sync_channel::<(Coefficients, &mut [u8])>(1);
                let done = done.clone();
                scope.spawn(move || {
                    let mut renderer = Renderer::new(frame, tables, color);
                    for (coeffs, out) in queue {
                        renderer.row(&coeffs, out);
                        let _ = done.send(coeffs);
                    }
                });
                jobs
            })
            .collect();
        let mut made = 0;
        for (row, out) in rows {
            let mut coeffs = match free.try_recv() {
                Ok(coeffs) => coeffs,
                Err(_) if made < threads * 2 + 1 => {
                    made += 1;
                    new_coefficients()
                }
                Err(_) => match free.recv() {
                    Ok(coeffs) => coeffs,
                    Err(_) => break,
                },
            };
            fill(row, &mut coeffs);
            if workers[row % threads].send((coeffs, out)).is_err() {
                break;
            }
        }
    });
    rgba
}

#[derive(Clone, Copy, PartialEq)]
enum ColorKind {
    Gray,
    YCbCr,
    Rgb,
    /// Four inks, stored inverted when Adobe wrote the file.
    Cmyk { ycc: bool, inverted: bool },
}

impl ColorKind {
    fn of(frame: &Frame, adobe_transform: Option<u8>) -> ColorKind {
        match (frame.comps.len(), adobe_transform) {
            (1, _) => ColorKind::Gray,
            (3, Some(0)) => ColorKind::Rgb,
            (3, None) if frame.comps.iter().map(|c| c.id).eq(*b"RGB") => ColorKind::Rgb,
            (3, _) => ColorKind::YCbCr,
            (_, transform) => ColorKind::Cmyk { ycc: transform == Some(2), inverted: transform.is_some() },
        }
    }
}

/// Undoes the transform and converts to RGBA, one row of MCUs at a time.
struct Renderer<'a> {
    frame: &'a Frame,
    color: ColorKind,
    /// Of each component, in zigzag order.
    quant: Vec<[f32; 64]>,
    /// Samples of each component.
    planes: Vec<Vec<u8>>,
    /// A line of each component with a sample for every pixel.
    lines: Vec<Vec<u8>>,
}

impl<'a> Renderer<'a> {
    fn new(frame: &'a Frame, tables: &Tables, color: ColorKind) -> Self {
        Renderer {
            frame,
            color,
            quant: frame.comps.iter().map(|c| tables.quant[c.tq].map(f32::from)).collect(),
            planes: frame.comps.iter().map(|c| vec![0; c.bw * c.v * c.size * c.size]).collect(),
            lines: frame.comps.iter().map(|_| vec![0; frame.out_width()]).collect(),
        }
    }

    fn row(&mut self, coeffs: &Coefficients, out: &mut [u8]) {
        let frame = self.frame;
        for (((c, coeffs), quant), plane) in
            frame.comps.iter().zip(coeffs).zip(&self.quant).zip(&mut self.planes)
        {
            let stride = c.bw * c.size;
            for (index, block) in coeffs.chunks_exact(64).enumerate() {
                let at = index / c.bw * c.size * stride + index % c.bw * c.size;
                inverse_transform(block, quant, c.size, &mut plane[at..], stride);
            }
        }
        let width = frame.out_width();
        for (y, out) in out.chunks_exact_mut(width * 4).enumerate() {
            for ((c, plane), line) in frame.comps.iter().zip(&self.planes).zip(&mut self.lines) {
                let stride = c.bw * c.size;
                let (across, down) = (c.h * c.size, c.v * c.size);
                let (full_x, full_y) = (frame.hmax * frame.size, frame.vmax * frame.size);
                let samples = &plane[y * down / full_y * stride..][..stride];
                if across == full_x {
                    line.copy_from_slice(&samples[..width]);
                } else if across * 2 == full_x {
                    for (pair, &s) in line.chunks_mut(2).zip(samples) {
                        pair.fill(s);
                    }
                } else {
                    for (x, s) in line.iter_mut().enumerate() {
                        *s = samples[x * across / full_x];
                    }
                }
            }
            convert_line(&self.lines, self.color, out);
        }
    }
}

fn convert_line(lines: &[Vec<u8>], color: ColorKind, out: &mut [u8]) {
    let pixels = out.chunks_exact_mut(4);
    match (color, lines) {
        (ColorKind::Gray, [gray, ..]) => {
            for (px, &g) in pixels.zip(gray) {
                px.copy_from_slice(&[g, g, g, 255]);
            }
        }
        (ColorKind::Rgb, [r, g, b, ..]) => {
            for (((px, &r), &g), &b) in pixels.zip(r).zip(g).zip(b) {
                px.copy_from_slice(&[r, g, b, 255]);
            }
        }
        (ColorKind::YCbCr, [y, cb, cr, ..]) => {
            for (((px, &y), &cb), &cr) in pixels.zip(y).zip(cb).zip(cr) {
                let [r, g, b] = rgb_of(y, cb, cr);
                px.copy_from_slice(&[r, g, b, 255]);
            }
        }
        (ColorKind::Cmyk { ycc, inverted }, [c, m, y, k]) => {
            for ((((px, &c), &m), &y), &k) in pixels.zip(c).zip(m).zip(y).zip(k) {
                let inks = if ycc { rgb_of(c, m, y) } else { [c, m, y] };
                // How much light each ink lets through.
                let light = |v: u8| if inverted { v as u32 } else { 255 - v as u32 };
                for (out, ink) in px.iter_mut().zip(inks) {
                    *out = ((light(ink) * light(k) + 127) / 255) as u8;
                }
                px[3] = 255;
            }
        }
        _ => {}
    }
}

/// JFIF YCbCr with 16 fractional bits, rounded to the nearest.
#[inline(always)]
fn rgb_of(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let y = ((y as i32) << 16) + (1 << 15);
    let cb = cb as i32 - 128;
    let cr = cr as i32 - 128;
    let r = (y + 91881 * cr) >> 16;
    let g = (y - 22554 * cb - 46802 * cr) >> 16;
    let b = (y + 116130 * cb) >> 16;
    [r.clamp(0, 255) as u8, g.clamp(0, 255) as u8, b.clamp(0, 255) as u8]
}

#[inline(always)]
fn sample(v: f32) -> u8 {
    // The conversion saturates.
    (v + 128.5) as u8
}

/// Transforms a block to `size` by `size` samples.
#[inline]
fn inverse_transform(block: &[i16], quant: &[f32; 64], size: usize, out: &mut [u8], stride: usize) {
    let dc = block[0] as f32 * quant[0];
    if size == 1 || block[1..].iter().all(|&c| c == 0) {
        let value = sample(dc / 8.0);
        for row in out.chunks_mut(stride).take(size) {
            row[..size].fill(value);
        }
        return;
    }
    let mut f = [[0f32; 8]; 8];
    for ((&at, &c), &q) in ZIGZAG.iter().zip(block).zip(quant) {
        f[at >> 3][at & 7] = c as f32 * q;
    }
    match size {
        8 => {
            let columns = transpose(&idct8(&f));
            let samples = transpose(&idct8(&columns));
            for (row, samples) in out.chunks_mut(stride).zip(&samples) {
                for (out, &v) in row[..8].iter_mut().zip(samples) {
                    *out = sample(v);
                }
            }
        }
        4 => reduced::<4>(&f, &IDCT4, out, stride),
        _ => reduced::<2>(&f, &IDCT2, out, stride),
    }
}

/// `0.5 * cos(k * pi / 16)`.
const C1: f32 = 0.490_392_64;
const C2: f32 = 0.461_939_77;
const C3: f32 = 0.415_734_8;
const C4: f32 = 0.353_553_4;
const C5: f32 = 0.277_785_12;
const C6: f32 = 0.191_341_72;
const C7: f32 = 0.097_545_16;

/// Transforms eight columns.
#[inline(always)]
fn idct8(f: &[[f32; 8]; 8]) -> [[f32; 8]; 8] {
    let mut out = [[0f32; 8]; 8];
    for i in 0..8 {
        let (sum, difference) = (C4 * (f[0][i] + f[4][i]), C4 * (f[0][i] - f[4][i]));
        let (a, b) = (C2 * f[2][i] + C6 * f[6][i], C6 * f[2][i] - C2 * f[6][i]);
        let even = [sum + a, difference + b, difference - b, sum - a];
        let (f1, f3, f5, f7) = (f[1][i], f[3][i], f[5][i], f[7][i]);
        let odd = [
            C1 * f1 + C3 * f3 + C5 * f5 + C7 * f7,
            C3 * f1 - C7 * f3 - C1 * f5 - C5 * f7,
            C5 * f1 - C1 * f3 + C7 * f5 + C3 * f7,
            C7 * f1 - C5 * f3 + C3 * f5 - C1 * f7,
        ];
        for k in 0..4 {
            out[k][i] = even[k] + odd[k];
            out[7 - k][i] = even[k] - odd[k];
        }
    }
    out
}

#[inline(always)]
fn transpose(m: &[[f32; 8]; 8]) -> [[f32; 8]; 8] {
    let mut out = [[0f32; 8]; 8];
    for (y, row) in m.iter().enumerate() {
        for (x, &v) in row.iter().enumerate() {
            out[x][y] = v;
        }
    }
    out
}

/// Rows are samples and columns frequencies, for a transform of N points of
/// what an 8-point one has in its N lowest frequencies.
const IDCT4: [[f32; 4]; 4] = [
    [0.353_553_4, 0.461_939_77, 0.353_553_4, 0.191_341_72],
    [0.353_553_4, 0.191_341_72, -0.353_553_4, -0.461_939_77],
    [0.353_553_4, -0.191_341_72, -0.353_553_4, 0.461_939_77],
    [0.353_553_4, -0.461_939_77, 0.353_553_4, -0.191_341_72],
];
const IDCT2: [[f32; 2]; 2] = [[0.353_553_4, 0.353_553_4], [0.353_553_4, -0.353_553_4]];

#[inline(always)]
fn reduced<const N: usize>(f: &[[f32; 8]; 8], m: &[[f32; N]; N], out: &mut [u8], stride: usize) {
    let mut half = [[0f32; N]; N];
    for (half, m) in half.iter_mut().zip(m) {
        for x in 0..N {
            half[x] = (0..N).map(|v| m[v] * f[v][x]).sum();
        }
    }
    for (row, half) in out.chunks_mut(stride).zip(&half) {
        for (out, m) in row[..N].iter_mut().zip(m) {
            *out = sample((0..N).map(|u| m[u] * half[u]).sum());
        }
    }
}
