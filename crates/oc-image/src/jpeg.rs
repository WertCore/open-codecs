//! Baseline + progressive JPEG decoder (ITU-T T.81 / ISO/IEC 10918-1).
//!
//! Supports 8-bit Huffman-coded baseline (SOF0), extended sequential
//! (SOF1) and progressive (SOF2) streams, 1..4 components, arbitrary
//! sampling factors, restart markers, and outputs RGBA (JFIF YCbCr
//! full-range conversion, grayscale, or direct RGB when the Adobe APP14
//! transform says so).

use crate::{Image, Result};

pub(crate) const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone)]
struct Huff {
    counts: [u8; 17],
    symbols: Vec<u8>,
    mincode: [i32; 17],
    maxcode: [i32; 17],
    valptr: [i32; 17],
    fast: Vec<i32>,
}

const FAST_BITS: u32 = 10;

impl Huff {
    fn new(counts: &[u8; 16], symbols: &[u8]) -> Result<Self> {
        let mut h = Huff {
            counts: [0; 17],
            symbols: symbols.to_vec(),
            mincode: [0; 17],
            maxcode: [-1; 17],
            valptr: [0; 17],
            fast: vec![0; 1 << FAST_BITS],
        };
        let mut total = 0usize;
        for i in 0..16 {
            h.counts[i + 1] = counts[i];
            total += counts[i] as usize;
        }
        if total != symbols.len() {
            return Err("jpeg: Huffman table symbol count mismatch".into());
        }
        let mut code = 0i32;
        let mut k = 0usize;
        for len in 1..=16usize {
            h.valptr[len] = k as i32;
            h.mincode[len] = code;
            let n = h.counts[len] as i32;
            if n > 0 {
                for _ in 0..n {
                    if len <= FAST_BITS as usize {
                        let shift = FAST_BITS as usize - len;
                        let base = (code as usize) << shift;
                        let entry = ((len as i32) << 8) | symbols[k] as i32;
                        for slot in &mut h.fast[base..base + (1 << shift)] {
                            *slot = entry;
                        }
                    }
                    code += 1;
                    k += 1;
                }
                h.maxcode[len] = code - 1;
            } else {
                h.maxcode[len] = -1;
            }
            code <<= 1;
        }
        Ok(h)
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    bits: u32,
    /// Set when a marker other than RST was hit while filling.
    hit_marker: Option<u8>,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        BitReader { data, pos, buf: 0, bits: 0, hit_marker: None }
    }

    fn next_byte(&mut self) -> Option<u8> {
        loop {
            let b = *self.data.get(self.pos)?;
            self.pos += 1;
            if b != 0xff {
                return Some(b);
            }
            // Skip fill FF bytes, then look at the marker byte.
            let mut m = *self.data.get(self.pos)?;
            while m == 0xff {
                self.pos += 1;
                m = *self.data.get(self.pos)?;
            }
            self.pos += 1;
            if m == 0x00 {
                return Some(0xff);
            }
            self.hit_marker = Some(m);
            self.pos -= 2; // leave the marker for the caller
            return None;
        }
    }

    fn fill(&mut self, n: u32) {
        while self.bits < n {
            match self.next_byte() {
                Some(b) => {
                    self.buf = (self.buf << 8) | b as u32;
                    self.bits += 8;
                }
                None => {
                    // Pad with 1-bits at end of segment.
                    self.buf = (self.buf << 8) | 0xff;
                    self.bits += 8;
                }
            }
        }
    }

    fn get_bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        if self.bits < n {
            self.fill(n);
        }
        self.bits -= n;
        (self.buf >> self.bits) & ((1u32 << n) - 1)
    }

    fn get_bit(&mut self) -> u32 {
        self.get_bits(1)
    }

    fn decode_huff(&mut self, h: &Huff) -> Result<u8> {
        if self.bits < FAST_BITS {
            self.fill(FAST_BITS);
        }
        let peek = ((self.buf >> (self.bits - FAST_BITS)) & ((1 << FAST_BITS) - 1)) as usize;
        let entry = h.fast[peek];
        if entry != 0 {
            let len = (entry >> 8) as u32;
            self.bits -= len;
            return Ok((entry & 0xff) as u8);
        }
        // Slow path: read bit by bit.
        let mut code = 0i32;
        for len in 1..=16usize {
            code = (code << 1) | self.get_bit() as i32;
            if h.maxcode[len] >= 0 && code <= h.maxcode[len] {
                let idx = (h.valptr[len] + (code - h.mincode[len])) as usize;
                return h.symbols.get(idx).copied().ok_or_else(|| "jpeg: Huffman index out of range".into());
            }
        }
        Err("jpeg: invalid Huffman code".into())
    }

    /// Byte-align and consume a restart marker RSTn, resetting the
    /// bit buffer.  Returns false when the next marker is not a RST.
    fn restart(&mut self) -> bool {
        // Drop buffered bits; `pos` already advanced past any bytes
        // pulled into `buf`, so rewind the whole unused bytes.
        let unused = self.bits / 8;
        self.pos = self.pos.saturating_sub(unused as usize);
        self.buf = 0;
        self.bits = 0;
        self.hit_marker = None;
        // Skip fill bytes.
        while self.pos < self.data.len() && self.data[self.pos] == 0xff
            && self.pos + 1 < self.data.len() && self.data[self.pos + 1] == 0xff
        {
            self.pos += 1;
        }
        if self.pos + 1 < self.data.len() && self.data[self.pos] == 0xff {
            let m = self.data[self.pos + 1];
            if (0xd0..=0xd7).contains(&m) {
                self.pos += 2;
                return true;
            }
        }
        false
    }
}

fn extend(v: u32, s: u32) -> i32 {
    if s == 0 {
        return 0;
    }
    let vt = 1i32 << (s - 1);
    let v = v as i32;
    if v < vt {
        v - ((1 << s) - 1)
    } else {
        v
    }
}

#[derive(Clone)]
struct Component {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    /// Block grid for this component.
    bw: usize,
    bh: usize,
    /// Quantised coefficients in zigzag order, 64 per block.
    coeffs: Vec<i16>,
    /// Decoded samples, 8 * bw by 8 * bh.
    samples: Vec<u8>,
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

pub fn is_jpeg(data: &[u8]) -> bool {
    data.len() >= 3 && data[0] == 0xff && data[1] == 0xd8
}

pub fn image_size(data: &[u8]) -> Result<(usize, usize)> {
    let mut pos = 2usize;
    while pos + 4 <= data.len() {
        if data[pos] != 0xff {
            pos += 1;
            continue;
        }
        let m = data[pos + 1];
        if m == 0xd8 || m == 0x01 || (0xd0..=0xd7).contains(&m) {
            pos += 2;
            continue;
        }
        if m == 0xd9 || m == 0xda {
            break;
        }
        let len = u16::from_be_bytes([data[pos + 2], data[pos + 3]]) as usize;
        if (0xc0..=0xc3).contains(&m) && pos + 9 <= data.len() {
            let h = u16::from_be_bytes([data[pos + 5], data[pos + 6]]) as usize;
            let w = u16::from_be_bytes([data[pos + 7], data[pos + 8]]) as usize;
            if w == 0 || h == 0 {
                return Err("jpeg: zero dimensions".into());
            }
            return Ok((w, h));
        }
        if len < 2 {
            break;
        }
        pos += 2 + len;
    }
    Err("jpeg: no SOF marker".into())
}

pub fn decode(data: &[u8]) -> Result<Image> {
    if !is_jpeg(data) {
        return Err("jpeg: bad signature".into());
    }
    let mut qt: [[u16; 64]; 4] = [[0; 64]; 4];
    let mut dc_tables: [Option<Huff>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<Huff>; 4] = [None, None, None, None];
    let mut frame: Option<Frame> = None;
    let mut restart_interval = 0usize;
    let mut adobe_transform: Option<u8> = None;
    let mut pos = 2usize;
    let mut scans_done = 0usize;
    while pos + 2 <= data.len() {
        if data[pos] != 0xff {
            pos += 1;
            continue;
        }
        let mut m = data[pos + 1];
        while m == 0xff && pos + 2 < data.len() {
            pos += 1;
            m = data[pos + 1];
        }
        pos += 2;
        match m {
            0xd8 => {}
            0xd9 => break,
            0x01 | 0xd0..=0xd7 => {}
            0xdb => {
                let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
                let end = pos + len;
                let mut p = pos + 2;
                while p < end {
                    let pq = data[p] >> 4;
                    let tq = (data[p] & 15) as usize;
                    p += 1;
                    if tq > 3 {
                        return Err("jpeg: bad quantisation table id".into());
                    }
                    for i in 0..64 {
                        if pq == 0 {
                            qt[tq][i] = data.get(p).copied().ok_or("jpeg: truncated DQT")? as u16;
                            p += 1;
                        } else {
                            let hi = *data.get(p).ok_or("jpeg: truncated DQT")?;
                            let lo = *data.get(p + 1).ok_or("jpeg: truncated DQT")?;
                            qt[tq][i] = u16::from_be_bytes([hi, lo]);
                            p += 2;
                        }
                    }
                }
                pos = end;
            }
            0xc4 => {
                let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
                let end = pos + len;
                let mut p = pos + 2;
                while p < end {
                    let tc = data[p] >> 4;
                    let th = (data[p] & 15) as usize;
                    p += 1;
                    if th > 3 {
                        return Err("jpeg: bad Huffman table id".into());
                    }
                    if p + 16 > end {
                        return Err("jpeg: truncated DHT".into());
                    }
                    let mut counts = [0u8; 16];
                    let mut total = 0usize;
                    for i in 0..16 {
                        counts[i] = data[p + i];
                        total += counts[i] as usize;
                    }
                    p += 16;
                    if p + total > end {
                        return Err("jpeg: truncated DHT symbols".into());
                    }
                    let symbols = data[p..p + total].to_vec();
                    p += total;
                    let h = Huff::new(&counts, &symbols)?;
                    if tc == 0 {
                        dc_tables[th] = Some(h);
                    } else {
                        ac_tables[th] = Some(h);
                    }
                }
                pos = end;
            }
            0xdd => {
                let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
                if len >= 4 {
                    restart_interval = u16::from_be_bytes([data[pos + 2], data[pos + 3]]) as usize;
                }
                pos += len;
            }
            0xee => {
                let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
                if len >= 14 && &data[pos + 2..pos + 7] == b"Adobe" {
                    adobe_transform = Some(data[pos + 11]);
                }
                pos += len;
            }
            0xc0 | 0xc1 | 0xc2 => {
                let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
                let end = pos + len;
                let precision = data[pos + 2];
                if precision != 8 {
                    return Err(format!("jpeg: unsupported precision {precision}").into());
                }
                let height = u16::from_be_bytes([data[pos + 3], data[pos + 4]]) as usize;
                let width = u16::from_be_bytes([data[pos + 5], data[pos + 6]]) as usize;
                if width == 0 || height == 0 {
                    return Err("jpeg: zero dimensions".into());
                }
                let ncomp = data[pos + 7] as usize;
                if ncomp == 0 || ncomp > 4 || pos + 8 + ncomp * 3 > end {
                    return Err("jpeg: bad SOF".into());
                }
                let mut comps = Vec::with_capacity(ncomp);
                let mut hmax = 1usize;
                let mut vmax = 1usize;
                for i in 0..ncomp {
                    let at = pos + 8 + i * 3;
                    let id = data[at];
                    let h = (data[at + 1] >> 4) as usize;
                    let v = (data[at + 1] & 15) as usize;
                    let tq = data[at + 2] as usize;
                    if h == 0 || v == 0 || h > 4 || v > 4 || tq > 3 {
                        return Err("jpeg: bad component sampling".into());
                    }
                    hmax = hmax.max(h);
                    vmax = vmax.max(v);
                    comps.push(Component { id, h, v, tq, bw: 0, bh: 0, coeffs: Vec::new(), samples: Vec::new() });
                }
                let mcu_cols = (width + 8 * hmax - 1) / (8 * hmax);
                let mcu_rows = (height + 8 * vmax - 1) / (8 * vmax);
                for c in &mut comps {
                    c.bw = mcu_cols * c.h;
                    c.bh = mcu_rows * c.v;
                    c.coeffs = vec![0i16; c.bw * c.bh * 64];
                }
                frame = Some(Frame { width, height, progressive: m == 0xc2, comps, hmax, vmax, mcu_cols, mcu_rows });
                pos = end;
            }
            0xda => {
                let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
                let ns = data[pos + 2] as usize;
                let mut comps = Vec::with_capacity(ns);
                for i in 0..ns {
                    let at = pos + 3 + i * 2;
                    let id = data[at];
                    let td = (data[at + 1] >> 4) as usize;
                    let ta = (data[at + 1] & 15) as usize;
                    let Some(cidx) = frame.as_ref().and_then(|f| f.comps.iter().position(|c| c.id == id)) else {
                        return Err("jpeg: scan references unknown component".into());
                    };
                    comps.push(ScanComp { comp: cidx, td, ta });
                }
                let at = pos + 3 + ns * 2;
                let ss = data[at] as usize;
                let se = data[at + 1] as usize;
                let ah = (data[at + 2] >> 4) as u32;
                let al = (data[at + 2] & 15) as u32;
                let scan = Scan { comps, ss, se, ah, al };
                pos += len;
                // Entropy-coded data runs until the next marker (not FF00).
                let start = pos;
                let mut p = pos;
                while p + 1 < data.len() {
                    if data[p] == 0xff {
                        let n = data[p + 1];
                        if n == 0x00 || n == 0xff || (0xd0..=0xd7).contains(&n) {
                            p += 2;
                            continue;
                        }
                        break;
                    }
                    p += 1;
                }
                let end = p;
                pos = end;
                let f = frame.as_mut().ok_or("jpeg: scan before SOF")?;
                decode_scan(
                    f,
                    &data[start..end],
                    &scan,
                    &qt,
                    &dc_tables,
                    &ac_tables,
                    restart_interval,
                )?;
                scans_done += 1;
            }
            _ => {
                if pos + 2 <= data.len() {
                    let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
                    if len >= 2 {
                        pos += len;
                    } else {
                        pos += 2;
                    }
                }
            }
        }
    }
    let mut frame = frame.ok_or("jpeg: no frame")?;
    if scans_done == 0 {
        return Err("jpeg: no scan data".into());
    }
    for c in &mut frame.comps {
        idct_component(c)?;
    }
    compose(&frame, adobe_transform)
}

#[allow(clippy::too_many_arguments)]
fn decode_scan(
    frame: &mut Frame,
    data: &[u8],
    scan: &Scan,
    qt: &[[u16; 64]; 4],
    dc_tables: &[Option<Huff>; 4],
    ac_tables: &[Option<Huff>; 4],
    restart_interval: usize,
) -> Result<()> {
    let progressive = frame.progressive;
    let ns = scan.comps.len();
    if ns == 0 {
        return Err("jpeg: empty scan".into());
    }
    let mut reader = BitReader::new(data, 0);
    let mut dc_pred = vec![0i32; ns];
    let mut eobrun = 0u32;
    // Iteration over MCUs: interleaved when more than one component in
    // the scan (or when the scan covers a single component but has
    // multiple blocks per MCU), non-interleaved otherwise.
    let single = ns == 1;
    let comp = &frame.comps[scan.comps[0].comp];
    let (mcu_cols, mcu_rows) = if single {
        let cw = (frame.width * comp.h + frame.hmax * 8 - 1) / (frame.hmax * 8);
        let ch = (frame.height * comp.v + frame.vmax * 8 - 1) / (frame.vmax * 8);
        (cw.min(comp.bw), ch.min(comp.bh))
    } else {
        (frame.mcu_cols, frame.mcu_rows)
    };
    let total_mcus = mcu_cols * mcu_rows;
    if total_mcus == 0 {
        return Ok(());
    }
    let mut mcu = 0usize;
    let mut rst_expected = 0u8;
    loop {
        if restart_interval > 0 && mcu > 0 && mcu % restart_interval == 0 {
            if !reader.restart() {
                // Missing restart marker: reset anyway.
            }
            let _ = rst_expected;
            rst_expected = (rst_expected + 1) & 7;
            dc_pred.iter_mut().for_each(|p| *p = 0);
            eobrun = 0;
        }
        if mcu >= total_mcus {
            break;
        }
        let mx = mcu % mcu_cols;
        let my = mcu / mcu_cols;
        if single {
            let sc = &scan.comps[0];
            let (bh, bv) = (frame.comps[sc.comp].h, frame.comps[sc.comp].v);
            let _ = (bh, bv);
            let block_idx = my * frame.comps[sc.comp].bw + mx;
            decode_block(
                frame,
                sc.comp,
                block_idx,
                scan,
                qt,
                dc_tables,
                ac_tables,
                &mut reader,
                &mut dc_pred[0],
                &mut eobrun,
                progressive,
                true,
            )?;
        } else {
            for (ci, sc) in scan.comps.iter().enumerate() {
                let (h, v) = {
                    let c = &frame.comps[sc.comp];
                    (c.h, c.v)
                };
                for by in 0..v {
                    for bx in 0..h {
                        let bw = frame.comps[sc.comp].bw;
                        let block_idx = (my * v + by) * bw + (mx * h + bx);
                        decode_block(
                            frame,
                            sc.comp,
                            block_idx,
                            scan,
                            qt,
                            dc_tables,
                            ac_tables,
                            &mut reader,
                            &mut dc_pred[ci],
                            &mut eobrun,
                            progressive,
                            false,
                        )?;
                    }
                }
            }
        }
        mcu += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_block(
    frame: &mut Frame,
    comp_idx: usize,
    block_idx: usize,
    scan: &Scan,
    qt: &[[u16; 64]; 4],
    dc_tables: &[Option<Huff>; 4],
    ac_tables: &[Option<Huff>; 4],
    reader: &mut BitReader,
    dc_pred: &mut i32,
    eobrun: &mut u32,
    progressive: bool,
    _non_interleaved: bool,
) -> Result<()> {
    let sc = scan.comps.iter().find(|c| c.comp == comp_idx).unwrap();
    let base = block_idx * 64;
    let comp = &mut frame.comps[comp_idx];
    let block = &mut comp.coeffs[base..base + 64];
    if !progressive {
        // Baseline / extended sequential: DC then AC.
        let dc = dc_tables[sc.td].as_ref().ok_or("jpeg: missing DC Huffman table")?;
        let s = reader.decode_huff(dc)? as u32;
        let diff = extend(reader.get_bits(s), s);
        *dc_pred += diff;
        block[0] = (*dc_pred * qt[comp.tq][0] as i32) as i16;
        let ac = ac_tables[sc.ta].as_ref().ok_or("jpeg: missing AC Huffman table")?;
        let mut k = 1usize;
        while k < 64 {
            let rs = reader.decode_huff(ac)?;
            let r = (rs >> 4) as usize;
            let s = (rs & 15) as u32;
            if s == 0 {
                if r == 15 {
                    k += 16;
                } else {
                    break;
                }
            } else {
                k += r;
                if k >= 64 {
                    return Err("jpeg: AC coefficient overflow".into());
                }
                let v = extend(reader.get_bits(s), s);
                block[k] = (v * qt[comp.tq][k] as i32) as i16;
                k += 1;
            }
        }
        return Ok(());
    }
    // Progressive scans.
    if scan.ss == 0 {
        if scan.ah == 0 {
            let dc = dc_tables[sc.td].as_ref().ok_or("jpeg: missing DC Huffman table")?;
            let s = reader.decode_huff(dc)? as u32;
            let diff = extend(reader.get_bits(s), s);
            *dc_pred += diff;
            block[0] = ((*dc_pred) << scan.al) as i16;
        } else {
            if reader.get_bit() != 0 {
                block[0] |= (1i16 << scan.al) as i16;
            }
        }
        return Ok(());
    }
    // AC scans.
    if scan.ah == 0 {
        if *eobrun > 0 {
            *eobrun -= 1;
            return Ok(());
        }
        let ac = ac_tables[sc.ta].as_ref().ok_or("jpeg: missing AC Huffman table")?;
        let mut k = scan.ss;
        while k <= scan.se {
            let rs = reader.decode_huff(ac)?;
            let r = (rs >> 4) as usize;
            let s = (rs & 15) as u32;
            if s == 0 {
                if r == 15 {
                    k += 16;
                } else {
                    *eobrun = (1u32 << r) - 1;
                    if r > 0 {
                        *eobrun += reader.get_bits(r as u32);
                    }
                    break;
                }
            } else {
                k += r;
                if k > scan.se {
                    return Err("jpeg: AC coefficient overflow".into());
                }
                let v = extend(reader.get_bits(s), s);
                block[k] = (v << scan.al) as i16;
                k += 1;
            }
        }
        return Ok(());
    }
    // AC successive approximation (Ah > 0).
    let mut k = scan.ss;
    if *eobrun == 0 {
        let ac = ac_tables[sc.ta].as_ref().ok_or("jpeg: missing AC Huffman table")?;
        while k <= scan.se {
            let rs = reader.decode_huff(ac)?;
            let mut r = (rs >> 4) as usize;
            let s = (rs & 15) as u32;
            let mut new_val: i16 = 0;
            if s != 0 {
                if s != 1 {
                    return Err("jpeg: invalid refinement magnitude".into());
                }
                new_val = if reader.get_bit() != 0 { 1i16 << scan.al } else { -(1i16 << scan.al) };
            } else if r != 15 {
                *eobrun = 1u32 << r;
                if r > 0 {
                    *eobrun += reader.get_bits(r as u32);
                }
                break;
            }
            // Skip r zero coefficients, refining existing nonzeros.
            while k <= scan.se {
                if block[k] != 0 {
                    if reader.get_bit() != 0 && (block[k] & (1i16 << scan.al)) == 0 {
                        if block[k] > 0 {
                            block[k] += 1i16 << scan.al;
                        } else {
                            block[k] -= 1i16 << scan.al;
                        }
                    }
                } else {
                    if r == 0 {
                        break;
                    }
                    r -= 1;
                }
                k += 1;
            }
            if s != 0 && k <= scan.se {
                block[k] = new_val;
            }
            k += 1;
        }
    }
    if *eobrun > 0 {
        while k <= scan.se {
            if block[k] != 0 {
                if reader.get_bit() != 0 && (block[k] & (1i16 << scan.al)) == 0 {
                    if block[k] > 0 {
                        block[k] += 1i16 << scan.al;
                    } else {
                        block[k] -= 1i16 << scan.al;
                    }
                }
            }
            k += 1;
        }
        *eobrun -= 1;
    }
    Ok(())
}

fn idct_component(c: &mut Component) -> Result<()> {
    let w = c.bw * 8;
    let h = c.bh * 8;
    c.samples = vec![0u8; w * h];
    let mut block = [0f32; 64];
    let mut tmp = [0f32; 64];
    // Precompute cosine table: cos((2x+1)*u*pi/16) * 0.5 * C(u)
    let mut cos_t = [[0f32; 8]; 8];
    for x in 0..8 {
        for u in 0..8 {
            let cu = if u == 0 { 1.0 / 2.0f32.sqrt() } else { 1.0 };
            cos_t[x][u] = ((2 * x + 1) as f32 * u as f32 * std::f32::consts::PI / 16.0).cos() * cu * 0.5;
        }
    }
    for by in 0..c.bh {
        for bx in 0..c.bw {
            let base = (by * c.bw + bx) * 64;
            let coeffs = &c.coeffs[base..base + 64];
            let mut all_zero = true;
            for i in 0..64 {
                let v = coeffs[i] as f32;
                block[ZIGZAG[i]] = v;
                if v != 0.0 {
                    all_zero = false;
                }
            }
            let out_base = (by * 8) * w + bx * 8;
            if all_zero {
                for y in 0..8 {
                    let row = &mut c.samples[out_base + y * w..out_base + y * w + 8];
                    row.fill(128);
                }
                continue;
            }
            // 1D IDCT on rows (u -> x), then columns (v -> y).
            for y in 0..8 {
                for x in 0..8 {
                    let mut s = 0f32;
                    for u in 0..8 {
                        s += block[y * 8 + u] * cos_t[x][u];
                    }
                    tmp[y * 8 + x] = s;
                }
            }
            for x in 0..8 {
                for y in 0..8 {
                    let mut s = 0f32;
                    for v in 0..8 {
                        s += tmp[v * 8 + x] * cos_t[y][v];
                    }
                    let val = (s + 128.0).round().clamp(0.0, 255.0) as u8;
                    c.samples[out_base + y * w + x] = val;
                }
            }
        }
    }
    Ok(())
}

fn sample_at(c: &Component, x: usize, y: usize) -> u8 {
    let w = c.bw * 8;
    let h = c.bh * 8;
    c.samples[y.min(h - 1) * w + x.min(w - 1)]
}

fn compose(frame: &Frame, adobe_transform: Option<u8>) -> Result<Image> {
    let width = frame.width;
    let height = frame.height;
    let mut rgba = vec![0u8; width * height * 4];
    let ncomp = frame.comps.len();
    let rgb_direct = ncomp >= 3 && adobe_transform == Some(0);
    for y in 0..height {
        for x in 0..width {
            let get = |ci: usize| -> u8 {
                let c = &frame.comps[ci];
                let sx = x * c.h / frame.hmax;
                let sy = y * c.v / frame.vmax;
                sample_at(c, sx, sy)
            };
            let at = (y * width + x) * 4;
            if ncomp == 1 {
                let g = get(0);
                rgba[at] = g;
                rgba[at + 1] = g;
                rgba[at + 2] = g;
                rgba[at + 3] = 255;
            } else if rgb_direct {
                rgba[at] = get(0);
                rgba[at + 1] = get(1);
                rgba[at + 2] = get(2);
                rgba[at + 3] = 255;
            } else {
                let yy = get(0) as f32;
                let cb = get(1) as f32 - 128.0;
                let cr = get(2) as f32 - 128.0;
                let r = yy + 1.402 * cr;
                let g = yy - 0.344136 * cb - 0.714136 * cr;
                let b = yy + 1.772 * cb;
                rgba[at] = r.round().clamp(0.0, 255.0) as u8;
                rgba[at + 1] = g.round().clamp(0.0, 255.0) as u8;
                rgba[at + 2] = b.round().clamp(0.0, 255.0) as u8;
                rgba[at + 3] = 255;
            }
        }
    }
    Ok(Image { width, height, rgba, has_alpha: false })
}
