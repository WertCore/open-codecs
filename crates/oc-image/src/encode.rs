//! In-house PNG and baseline JPEG encoders (RGBA input).

use crate::inflate::{adler32, crc32};
use crate::jpeg::ZIGZAG;

// ---------------------------------------------------------------------------
// PNG (RFC 1950 stored deflate blocks)

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

fn zlib_store(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 16);
    out.extend_from_slice(&[0x78, 0x01]);
    if data.is_empty() {
        out.extend_from_slice(&[1, 0, 0, 0xff, 0xff]);
    } else {
        let mut pos = 0usize;
        while pos < data.len() {
            let len = (data.len() - pos).min(65535);
            let final_block = pos + len == data.len();
            out.push(if final_block { 1 } else { 0 });
            out.extend_from_slice(&(len as u16).to_le_bytes());
            out.extend_from_slice(&(!(len as u16)).to_le_bytes());
            out.extend_from_slice(&data[pos..pos + len]);
            pos += len;
        }
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// Encode RGBA as an 8-bit RGBA PNG (stored deflate blocks).
pub fn encode_png_rgba(width: usize, height: usize, rgba: &[u8]) -> Vec<u8> {
    assert_eq!(rgba.len(), width * height * 4);
    let mut scanlines = Vec::with_capacity(height * (width * 4 + 1));
    for row in rgba.chunks_exact(width * 4) {
        scanlines.push(0u8);
        scanlines.extend_from_slice(row);
    }
    let idat = zlib_store(&scanlines);
    let mut out = Vec::with_capacity(64 + idat.len());
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    png_chunk(&mut out, b"IHDR", &ihdr);
    png_chunk(&mut out, b"IDAT", &idat);
    png_chunk(&mut out, b"IEND", &[]);
    out
}

/// Encode RGB as an 8-bit RGB PNG.
pub fn encode_png_rgb(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    assert_eq!(rgb.len(), width * height * 3);
    let mut scanlines = Vec::with_capacity(height * (width * 3 + 1));
    for row in rgb.chunks_exact(width * 3) {
        scanlines.push(0u8);
        scanlines.extend_from_slice(row);
    }
    let idat = zlib_store(&scanlines);
    let mut out = Vec::with_capacity(64 + idat.len());
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    png_chunk(&mut out, b"IHDR", &ihdr);
    png_chunk(&mut out, b"IDAT", &idat);
    png_chunk(&mut out, b"IEND", &[]);
    out
}

// ---------------------------------------------------------------------------
// Baseline JPEG encoder (4:4:4, standard Annex K tables, quality 1..=100)

const STD_LUMA_Q: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69,
    56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104,
    113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
const STD_CHROMA_Q: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// Standard Annex K Huffman tables: (code lengths counts[16], symbols).
const DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_LUMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const DC_CHROMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
const AC_LUMA_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];
const AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const AC_CHROMA_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

struct EncHuff {
    code: [u16; 256],
    size: [u8; 256],
}

impl EncHuff {
    fn new(bits: &[u8; 16], vals: &[u8]) -> Self {
        let mut code = [0u16; 256];
        let mut size = [0u8; 256];
        let mut c = 0u16;
        let mut k = 0usize;
        for len in 1..=16u8 {
            for _ in 0..bits[(len - 1) as usize] {
                let sym = vals[k] as usize;
                code[sym] = c;
                size[sym] = len;
                c += 1;
                k += 1;
            }
            c <<= 1;
        }
        EncHuff { code, size }
    }
}

struct BitWriter {
    out: Vec<u8>,
    buf: u32,
    bits: u32,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter { out: Vec::new(), buf: 0, bits: 0 }
    }
    fn put(&mut self, code: u16, len: u8) {
        self.buf = (self.buf << len) | code as u32;
        self.bits += len as u32;
        while self.bits >= 8 {
            self.bits -= 8;
            let byte = ((self.buf >> self.bits) & 0xff) as u8;
            self.out.push(byte);
            if byte == 0xff {
                self.out.push(0x00);
            }
        }
    }
    fn put_value(&mut self, value: i32, bits: u8) {
        // JPEG amplitude encoding.
        if bits == 0 {
            return;
        }
        let v = if value < 0 { value + (1 << bits) - 1 } else { value };
        self.put(v as u16, bits);
    }
    fn flush(&mut self) {
        if self.bits > 0 {
            let pad = 8 - self.bits;
            self.put((1 << pad) - 1, pad as u8);
        }
    }
}

fn scale_q(base: &[u8; 64], quality: u8) -> [u8; 64] {
    let q = quality.clamp(1, 100) as i32;
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let mut out = [0u8; 64];
    for i in 0..64 {
        let v = (base[i] as i32 * scale + 50) / 100;
        out[i] = v.clamp(1, 255) as u8;
    }
    out
}

/// Separable 8x8 DCT-II.
fn fdct(block: &mut [f32; 64]) {
    let mut half = [0f32; 64];
    fdct_columns(block, &mut half);
    transpose(&half, block);
    fdct_columns(block, &mut half);
    transpose(&half, block);
}

/// Transforms eight columns. The factors are `0.5 * cos(k * pi / 16)`.
fn fdct_columns(s: &[f32; 64], out: &mut [f32; 64]) {
    const C1: f32 = 0.490_392_64;
    const C2: f32 = 0.461_939_77;
    const C3: f32 = 0.415_734_8;
    const C4: f32 = 0.353_553_4;
    const C5: f32 = 0.277_785_12;
    const C6: f32 = 0.191_341_72;
    const C7: f32 = 0.097_545_16;
    for i in 0..8 {
        let sum = |k: usize| s[k * 8 + i] + s[(7 - k) * 8 + i];
        let difference = |k: usize| s[k * 8 + i] - s[(7 - k) * 8 + i];
        let (a0, a1, a2, a3) = (sum(0), sum(1), sum(2), sum(3));
        let (d0, d1, d2, d3) = (difference(0), difference(1), difference(2), difference(3));
        out[i] = C4 * (a0 + a1 + a2 + a3);
        out[16 + i] = C2 * (a0 - a3) + C6 * (a1 - a2);
        out[32 + i] = C4 * (a0 - a1 - a2 + a3);
        out[48 + i] = C6 * (a0 - a3) - C2 * (a1 - a2);
        out[8 + i] = C1 * d0 + C3 * d1 + C5 * d2 + C7 * d3;
        out[24 + i] = C3 * d0 - C7 * d1 - C1 * d2 - C5 * d3;
        out[40 + i] = C5 * d0 - C1 * d1 + C7 * d2 + C3 * d3;
        out[56 + i] = C7 * d0 - C5 * d1 + C3 * d2 - C1 * d3;
    }
}

fn transpose(from: &[f32; 64], to: &mut [f32; 64]) {
    for y in 0..8 {
        for x in 0..8 {
            to[x * 8 + y] = from[y * 8 + x];
        }
    }
}

fn category(v: i32) -> u8 {
    (32 - v.unsigned_abs().leading_zeros()) as u8
}

#[allow(clippy::too_many_arguments)]
fn encode_block(
    bw: &mut BitWriter,
    samples: &[[f32; 64]],
    q: &[u8; 64],
    dc: &EncHuff,
    ac: &EncHuff,
    prev_dc: &mut i32,
) {
    // samples are already DCT'd here.
    let mut coeffs = [0i32; 64];
    for i in 0..64 {
        let zz = ZIGZAG[i];
        coeffs[i] = (samples[0][zz] / q[zz] as f32).round() as i32;
    }
    let diff = coeffs[0] - *prev_dc;
    *prev_dc = coeffs[0];
    let s = category(diff);
    bw.put(dc.code[s as usize], dc.size[s as usize]);
    bw.put_value(diff, s);
    let mut run = 0usize;
    for k in 1..64 {
        let v = coeffs[k];
        if v == 0 {
            run += 1;
        } else {
            while run >= 16 {
                bw.put(ac.code[0xf0], ac.size[0xf0]);
                run -= 16;
            }
            let sz = category(v);
            let sym = ((run as u8) << 4) | sz;
            bw.put(ac.code[sym as usize], ac.size[sym as usize]);
            bw.put_value(v, sz);
            run = 0;
        }
    }
    if run > 0 {
        bw.put(ac.code[0x00], ac.size[0x00]);
    }
}

/// Encode RGBA (alpha ignored) as a baseline 4:4:4 JPEG at [quality] 1..=100.
pub fn encode_jpeg_rgba(width: usize, height: usize, rgba: &[u8], quality: u8) -> Vec<u8> {
    assert_eq!(rgba.len(), width * height * 4);
    let lq = scale_q(&STD_LUMA_Q, quality);
    let cq = scale_q(&STD_CHROMA_Q, quality);
    let dc_luma = EncHuff::new(&DC_LUMA_BITS, &DC_LUMA_VALS);
    let dc_chroma = EncHuff::new(&DC_CHROMA_BITS, &DC_CHROMA_VALS);
    let ac_luma = EncHuff::new(&AC_LUMA_BITS, &AC_LUMA_VALS);
    let ac_chroma = EncHuff::new(&AC_CHROMA_BITS, &AC_CHROMA_VALS);
    let mut out = Vec::new();
    out.extend_from_slice(&[0xff, 0xd8]); // SOI
    // APP0 JFIF
    out.extend_from_slice(&[0xff, 0xe0, 0x00, 0x10]);
    out.extend_from_slice(b"JFIF\0");
    out.extend_from_slice(&[1, 1, 0, 0, 1, 0, 1, 0, 0]);
    // DQT
    for (id, table) in [(0u8, &lq), (1u8, &cq)] {
        out.extend_from_slice(&[0xff, 0xdb, 0x00, 0x43, id]);
        for i in 0..64 {
            out.push(table[ZIGZAG[i]]);
        }
    }
    // SOF0
    let w = width.max(1) as u16;
    let h = height.max(1) as u16;
    out.extend_from_slice(&[0xff, 0xc0, 0x00, 0x11, 8]);
    out.extend_from_slice(&h.to_be_bytes());
    out.extend_from_slice(&w.to_be_bytes());
    out.extend_from_slice(&[3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
    // DHT
    for (class, id, bits, vals) in [
        (0u8, 0u8, &DC_LUMA_BITS, &DC_LUMA_VALS[..]),
        (1u8, 0u8, &AC_LUMA_BITS, &AC_LUMA_VALS[..]),
        (0u8, 1u8, &DC_CHROMA_BITS, &DC_CHROMA_VALS[..]),
        (1u8, 1u8, &AC_CHROMA_BITS, &AC_CHROMA_VALS[..]),
    ] {
        let len = 2 + 1 + 16 + vals.len();
        out.extend_from_slice(&[0xff, 0xc4]);
        out.extend_from_slice(&(len as u16).to_be_bytes());
        out.push((class << 4) | id);
        out.extend_from_slice(bits);
        out.extend_from_slice(vals);
    }
    // SOS
    out.extend_from_slice(&[0xff, 0xda, 0x00, 0x0c, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0]);
    let mut bw = BitWriter::new();
    let mut prev_dc = [0i32; 3];
    let bx_count = (width + 7) / 8;
    let by_count = (height + 7) / 8;
    for by in 0..by_count {
        for bx in 0..bx_count {
            let mut yb = [0f32; 64];
            let mut cb = [0f32; 64];
            let mut cr = [0f32; 64];
            for yy in 0..8 {
                for xx in 0..8 {
                    let px = (bx * 8 + xx).min(width - 1);
                    let py = (by * 8 + yy).min(height - 1);
                    let at = (py * width + px) * 4;
                    let r = rgba[at] as f32;
                    let g = rgba[at + 1] as f32;
                    let b = rgba[at + 2] as f32;
                    let luma = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
                    let cbv = -0.168736 * r - 0.331264 * g + 0.5 * b;
                    let crv = 0.5 * r - 0.418688 * g - 0.081312 * b;
                    yb[yy * 8 + xx] = luma;
                    cb[yy * 8 + xx] = cbv;
                    cr[yy * 8 + xx] = crv;
                }
            }
            fdct(&mut yb);
            fdct(&mut cb);
            fdct(&mut cr);
            encode_block(&mut bw, &[yb], &lq, &dc_luma, &ac_luma, &mut prev_dc[0]);
            encode_block(&mut bw, &[cb], &cq, &dc_chroma, &ac_chroma, &mut prev_dc[1]);
            encode_block(&mut bw, &[cr], &cq, &dc_chroma, &ac_chroma, &mut prev_dc[2]);
        }
    }
    bw.flush();
    out.extend_from_slice(&bw.out);
    out.extend_from_slice(&[0xff, 0xd9]); // EOI
    out
}
