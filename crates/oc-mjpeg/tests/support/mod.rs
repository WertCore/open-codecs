//! A small JPEG encoder for the tests, written from ITU-T T.81 Annex F
//! (the encoder side of what the crate decodes). It takes the quantized
//! coefficients of every block and writes exactly those, so a test knows
//! what the decoder must produce; nothing here samples or transforms a
//! picture. The crate itself never uses it.

// Included by the unit tests, the integration tests and the fixture
// generator; none of them uses every item.
#![allow(dead_code)]

pub mod jpegls;

/// A Huffman table as a DHT segment states it (T.81 B.2.4.2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableSpec {
    /// Codes of length 1 to 16.
    pub counts: [u8; 16],
    /// The symbols, in the order of their codes.
    pub symbols: Vec<u8>,
}

/// Annex K, Table K.3.
pub fn dc_luma() -> TableSpec {
    TableSpec {
        counts: [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        symbols: (0..12).collect(),
    }
}

/// Annex K, Table K.4.
pub fn dc_chroma() -> TableSpec {
    TableSpec {
        counts: [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        symbols: (0..12).collect(),
    }
}

/// Annex K, Table K.5.
pub fn ac_luma() -> TableSpec {
    TableSpec {
        counts: [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d],
        symbols: vec![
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
        ],
    }
}

/// Annex K, Table K.6.
pub fn ac_chroma() -> TableSpec {
    TableSpec {
        counts: [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77],
        symbols: vec![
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
        ],
    }
}

/// The zig-zag order of T.81 Table K.6.
pub const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7,
    14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39,
    46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The codes Figure C.1 derives from a table: per symbol, its code and length.
#[derive(Clone, Debug)]
pub struct Codes {
    codes: Vec<(u16, u8)>,
}

impl Codes {
    pub fn of(table: &TableSpec) -> Codes {
        let mut codes = vec![(0u16, 0u8); 256];
        let (mut code, mut k) = (0u16, 0usize);
        for length in 1..=16 {
            for _ in 0..table.counts[length - 1] {
                codes[table.symbols[k] as usize] = (code, length as u8);
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        assert_eq!(k, table.symbols.len());
        Codes { codes }
    }

    pub fn of_symbol(&self, symbol: u8) -> (u16, u8) {
        let code = self.codes[symbol as usize];
        assert!(code.1 != 0, "symbol {symbol:#x} has no code");
        code
    }
}

/// Writes bits most significant first, stuffing a zero after every `FF`
/// (T.81 B.1.1.5) and filling a partial last byte with ones (F.1.2.3).
pub struct BitWriter {
    pub bytes: Vec<u8>,
    acc: u32,
    bits: u32,
}

impl Default for BitWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl BitWriter {
    pub fn new() -> BitWriter {
        BitWriter { bytes: Vec::new(), acc: 0, bits: 0 }
    }

    pub fn write(&mut self, value: u32, width: u32) {
        assert!(width <= 16 && (width == 0 || value < 1 << width));
        self.acc = (self.acc << width) | value;
        self.bits += width;
        while self.bits >= 8 {
            self.bits -= 8;
            let byte = (self.acc >> self.bits) as u8;
            self.bytes.push(byte);
            if byte == 0xFF {
                self.bytes.push(0x00);
            }
        }
    }

    /// Ends the entropy-coded data: pads with ones, drops what was not
    /// written into the accumulator.
    pub fn finish(&mut self) {
        if self.bits > 0 {
            let pad = 8 - self.bits;
            self.write((1 << pad) - 1, pad);
        }
        self.acc = 0;
        self.bits = 0;
    }

    /// Starts a new byte, as before a marker.
    pub fn align(&mut self) {
        self.finish();
    }
}

/// A frame whose blocks carry a gradient with a little detail: the DC
/// climbs across the frame and a few low AC coefficients vary from block
/// to block. The same seed gives the same frame, so the fixture generator
/// and the tests can each build it.
pub fn pattern(width: u16, height: u16, sampling: &[(u8, u8)], seed: u64) -> FrameSpec {
    let mut spec = FrameSpec::new(width, height, sampling, 50);
    let mut random = Random(seed);
    for (index, &(h, v)) in sampling.iter().enumerate() {
        let (cols, rows) = grid(width, height, sampling, index);
        for y in 0..rows {
            for x in 0..cols {
                let level = 40 + 150 * (x + 1) * (rows - y) / ((cols + 1) * (rows + 1));
                let mut block = [0i16; 64];
                // The DC in units of the quantizer: a level of 8 per unit
                // at the quality of the example tables (16 at the corner).
                block[0] = (level / 2) as i16 + random.below(3) as i16 - 1;
                for _ in 0..(h * v) {
                    let k = 1 + random.below(9) as usize;
                    block[ZIGZAG[k] as usize] += random.signed(2) as i16;
                }
                spec.coefficients[index][y * cols + x] = block;
            }
        }
    }
    spec
}

/// The blocks of a frame in the order its scans code them: every data
/// unit dequantized, with the `(component, x, y)` of the block grid it
/// belongs to.
pub fn coded_blocks(spec: &FrameSpec) -> Vec<(usize, usize, usize, [i32; 64])> {
    let hmax = spec.sampling.iter().map(|s| s.0).max().unwrap() as usize;
    let vmax = spec.sampling.iter().map(|s| s.1).max().unwrap() as usize;
    let mcus_x = (spec.width as usize).div_ceil(8 * hmax);
    let mcus_y = (spec.height as usize).div_ceil(8 * vmax);
    let mut out = Vec::new();
    for scan in &spec.scans {
        let interleaved = scan.len() > 1;
        let (units_x, units_y) = if interleaved {
            (mcus_x, mcus_y)
        } else {
            own_grid(spec.width, spec.height, &spec.sampling, scan[0])
        };
        for unit in 0..units_x * units_y {
            let (ux, uy) = (unit % units_x, unit / units_x);
            for &index in scan {
                let (h, v) = (spec.sampling[index].0 as usize, spec.sampling[index].1 as usize);
                let (across, down) = if interleaved { (h, v) } else { (1, 1) };
                let (cols, _) = grid(spec.width, spec.height, &spec.sampling, index);
                for by in 0..down {
                    for bx in 0..across {
                        let (x, y) = if interleaved { (ux * across + bx, uy * down + by) } else { (ux, uy) };
                        let block = &spec.coefficients[index][y * cols + x];
                        let dequantized = dequantize(block, &spec.quant_tables[spec.quant_of[index]]);
                        out.push((index, x, y, dequantized));
                    }
                }
            }
        }
    }
    out
}

/// The sum of T.81 A.3.3 at `x`, `y` of one data unit, as written: no
/// factorisation, and every cosine from its own call. The inverse DCT of
/// the crate is held to this.
pub fn written(coef: &[i32; 64], x: usize, y: usize) -> f64 {
    let c = |frequency: usize| {
        if frequency == 0 {
            std::f64::consts::FRAC_1_SQRT_2
        } else {
            1.0
        }
    };
    let cosine = |frequency: usize, sample: usize| {
        (((2 * sample + 1) * frequency) as f64 * std::f64::consts::PI / 16.0).cos()
    };
    let mut sum = 0.0;
    for vertical in 0..8 {
        for horizontal in 0..8 {
            sum += c(horizontal)
                * c(vertical)
                * f64::from(coef[vertical * 8 + horizontal])
                * cosine(horizontal, x)
                * cosine(vertical, y);
        }
    }
    0.25 * sum
}

/// How the samples of the frame compare with the written sum:
/// `(checked, undecided, mismatched)`. A sample whose written sum in
/// double precision lies within 1e-6 of a half cannot be decided by that
/// sum; the crate decides it exactly, and the tests of its `idct` cover
/// those. Every other sample must be the written sum rounded to nearest,
/// ties up, and clamped.
pub fn against_written_sum(frame: &[u8]) -> oc_mjpeg::Result<(usize, usize, usize)> {
    let mut units = Vec::new();
    oc_mjpeg::Decoder::new().decode_with(frame, |coef, out| {
        units.push(*coef);
        oc_mjpeg::reconstruct(coef, out);
    })?;
    let mut counts = (0usize, 0usize, 0usize);
    for coef in &units {
        let mut fast = [0u8; 64];
        oc_mjpeg::reconstruct(coef, &mut fast);
        for y in 0..8 {
            for x in 0..8 {
                let shifted = written(coef, x, y) + 128.5;
                let fraction = shifted - shifted.floor();
                if fraction < 1e-6 || fraction > 1.0 - 1e-6 {
                    counts.1 += 1;
                    continue;
                }
                counts.0 += 1;
                if fast[y * 8 + x] != shifted.clamp(0.0, 255.0) as u8 {
                    counts.2 += 1;
                }
            }
        }
    }
    Ok(counts)
}

/// The quantized coefficients of one component, by natural index, in the
/// block grid of an interleaved scan: `grid.0` by `grid.1` blocks.
pub type Blocks = Vec<[i16; 64]>;

/// Everything a frame states, with the coefficients to put in it.
#[derive(Clone, Debug)]
pub struct FrameSpec {
    pub width: u16,
    pub height: u16,
    /// SOF0 or SOF1, or SOF5 or SOF6 for the differences of a hierarchical
    /// frame. That of SOF6 has one scan for the DC coefficients, and one for
    /// the others of each component.
    pub process: u8,
    /// Sample precision `P`.
    pub precision: u8,
    /// `(Hi, Vi)` per component.
    pub sampling: Vec<(u8, u8)>,
    /// The quantization tables, by number, in natural order.
    pub quant_tables: Vec<[u16; 64]>,
    /// `Tqi` per component.
    pub quant_of: Vec<usize>,
    /// DC tables by number.
    pub dc_tables: Vec<TableSpec>,
    /// AC tables by number.
    pub ac_tables: Vec<TableSpec>,
    /// `(Tdj, Taj)` per component.
    pub huffman_of: Vec<(usize, usize)>,
    /// The blocks per component, see [`Blocks`]. Must match what
    /// [`grid`] gives for the component.
    pub coefficients: Vec<Blocks>,
    /// The components of each scan, by index, in order.
    pub scans: Vec<Vec<usize>>,
    pub restart_interval: u16,
    pub jfif: Option<(u8, u8)>,
    /// `(polarity, field sizes)`: an AVI1 segment.
    pub avi1: Option<(u8, Option<(u32, u32)>)>,
    pub adobe: Option<u8>,
    pub comment: Option<Vec<u8>>,
    /// Leave the end of image marker out.
    pub omit_eoi: bool,
    /// Zero bytes before the start of image marker.
    pub pad_before: usize,
}

impl FrameSpec {
    /// A baseline frame with the Annex K tables, the quality-`quality`
    /// tables of the examples (T.81 Annex K, K.7's flat 16 would be 50),
    /// one interleaved scan and no restart interval.
    pub fn new(width: u16, height: u16, sampling: &[(u8, u8)], quality: u8) -> FrameSpec {
        let scale = |base: u16| ((base as u32 * quality as u32 + 25) / 50).clamp(1, 255) as u16;
        let luma: Vec<u16> = LUMA_QUANT.iter().map(|&v| scale(v)).collect();
        let chroma: Vec<u16> = CHROMA_QUANT.iter().map(|&v| scale(v)).collect();
        let mut quant_tables = Vec::new();
        let mut quant_of = Vec::new();
        let mut huffman_of = Vec::new();
        let mut coefficients = Vec::new();
        for index in 0..sampling.len() {
            let table = if index == 0 { 0 } else { 1 };
            if quant_tables.len() <= table {
                let values: Vec<u16> = if table == 0 { luma.clone() } else { chroma.clone() };
                let mut natural = [0u16; 64];
                for (k, &value) in values.iter().enumerate() {
                    natural[ZIGZAG[k] as usize] = value;
                }
                quant_tables.push(natural);
            }
            quant_of.push(table);
            huffman_of.push(if index == 0 { (0, 0) } else { (1, 1) });
            let (cols, rows) = grid(width, height, sampling, index);
            coefficients.push(vec![[0i16; 64]; cols * rows]);
        }
        FrameSpec {
            width,
            height,
            process: 0xC0,
            precision: 8,
            sampling: sampling.to_vec(),
            quant_tables,
            quant_of,
            dc_tables: vec![dc_luma(), dc_chroma()],
            ac_tables: vec![ac_luma(), ac_chroma()],
            huffman_of,
            coefficients,
            scans: vec![(0..sampling.len()).collect()],
            restart_interval: 0,
            jfif: Some((1, 1)),
            avi1: None,
            adobe: None,
            comment: None,
            omit_eoi: false,
            pad_before: 0,
        }
    }
}

/// Annex K, Table K.1, the luminance quantization table of the examples.
pub const LUMA_QUANT: [u16; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17,
    22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78,
    87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

/// Annex K, Table K.2.
pub const CHROMA_QUANT: [u16; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// The block grid `(columns, rows)` an interleaved scan fills for
/// component `index` (T.81 A.1.1 and A.2.3).
pub fn grid(width: u16, height: u16, sampling: &[(u8, u8)], index: usize) -> (usize, usize) {
    let hmax = sampling.iter().map(|s| s.0).max().unwrap() as usize;
    let vmax = sampling.iter().map(|s| s.1).max().unwrap() as usize;
    let (h, v) = (sampling[index].0 as usize, sampling[index].1 as usize);
    let mcus_x = (width as usize).div_ceil(8 * hmax);
    let mcus_y = (height as usize).div_ceil(8 * vmax);
    (mcus_x * h, mcus_y * v)
}

/// `(columns, rows)` of the component's own block grid, as a
/// non-interleaved scan covers it (T.81 A.2.2).
pub fn own_grid(width: u16, height: u16, sampling: &[(u8, u8)], index: usize) -> (usize, usize) {
    let hmax = sampling.iter().map(|s| s.0).max().unwrap() as usize;
    let vmax = sampling.iter().map(|s| s.1).max().unwrap() as usize;
    let (h, v) = (sampling[index].0 as usize, sampling[index].1 as usize);
    let cw = ((width as usize) * h).div_ceil(hmax);
    let ch = if height == 1 {
        1
    } else {
        ((height as usize) * v).div_ceil(vmax)
    };
    (cw.div_ceil(8), ch.div_ceil(8))
}

/// The magnitude category of a coefficient (T.81 F.1.2.1): the number of
/// bits its magnitude takes, 0 for zero.
pub fn category(value: i32) -> u32 {
    32 - value.unsigned_abs().leading_zeros()
}

/// The `size` bits that follow a Huffman code for `value` (F.1.2.1): the
/// magnitude, or one less for a negative value.
pub fn magnitude_bits(value: i32) -> u32 {
    let size = category(value);
    if value < 0 {
        (value - 1) as u32 & ((1 << size) - 1)
    } else {
        value as u32 & ((1 << size) - 1)
    }
}

/// `round(coefficient / quantizer)`, coefficient by coefficient.
pub fn quantize(coefficient: &[i32; 64], quantizer: &[u16; 64]) -> [i16; 64] {
    std::array::from_fn(|k| {
        let q = quantizer[k] as i32;
        ((coefficient[k] as f64 / q as f64).round() as i32).clamp(-1024, 1023) as i16
    })
}

/// The forward DCT the other way round: dequantize `block` with `quantizer`.
pub fn dequantize(block: &[i16; 64], quantizer: &[u16; 64]) -> [i32; 64] {
    std::array::from_fn(|k| block[k] as i32 * quantizer[k] as i32)
}

/// Writes the frame: markers, segments and entropy-coded data.
pub fn encode(spec: &FrameSpec) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend(std::iter::repeat(0).take(spec.pad_before));
    out.extend([0xFF, 0xD8]);
    if let Some((major, minor)) = spec.jfif {
        let payload = [
            &[b'J', b'F', b'I', b'F', 0][..],
            &[major, minor, 0][..],
            &[0, 1, 0, 1][..],
            &[0, 0][..],
        ]
        .concat();
        segment(&mut out, 0xE0, &payload);
    }
    if let Some((polarity, sizes)) = spec.avi1 {
        let mut payload = b"AVI1".to_vec();
        payload.push(polarity);
        if let Some((size, less_padding)) = sizes {
            payload.push(0);
            payload.extend(size.to_be_bytes());
            payload.extend(less_padding.to_be_bytes());
        }
        segment(&mut out, 0xE0, &payload);
    }
    if let Some(transform) = spec.adobe {
        let mut payload = b"Adobe".to_vec();
        payload.extend([0x00, 0x64, 0, 0, 0, 0, transform]);
        segment(&mut out, 0xEE, &payload);
    }
    if let Some(comment) = &spec.comment {
        segment(&mut out, 0xFE, comment);
    }
    // DQT: one table per number, only those a component names.
    let used: Vec<usize> = (0..spec.quant_tables.len())
        .filter(|n| spec.quant_of.contains(n))
        .collect();
    for &n in &used {
        let mut payload = vec![n as u8];
        for k in 0..64 {
            payload.push(spec.quant_tables[n][ZIGZAG[k] as usize] as u8);
        }
        segment(&mut out, 0xDB, &payload);
    }
    // SOF
    let mut payload = vec![spec.precision];
    payload.extend(spec.height.to_be_bytes());
    payload.extend(spec.width.to_be_bytes());
    payload.push(spec.sampling.len() as u8);
    for (index, &(h, v)) in spec.sampling.iter().enumerate() {
        payload.extend([index as u8 + 1, h << 4 | v, spec.quant_of[index] as u8]);
    }
    segment(&mut out, spec.process, &payload);
    // DHT
    for (class, tables) in [(0u8, &spec.dc_tables), (1u8, &spec.ac_tables)] {
        for (n, table) in tables.iter().enumerate() {
            let mut payload = vec![class << 4 | n as u8];
            payload.extend(table.counts);
            payload.extend(&table.symbols);
            segment(&mut out, 0xC4, &payload);
        }
    }
    if spec.restart_interval != 0 {
        segment(&mut out, 0xDD, &spec.restart_interval.to_be_bytes());
    }
    let dc_codes: Vec<Codes> = spec.dc_tables.iter().map(Codes::of).collect();
    let ac_codes: Vec<Codes> = spec.ac_tables.iter().map(Codes::of).collect();
    let hmax = spec.sampling.iter().map(|s| s.0).max().unwrap() as usize;
    let vmax = spec.sampling.iter().map(|s| s.1).max().unwrap() as usize;
    let mcus_x = (spec.width as usize).div_ceil(8 * hmax);
    let mcus_y = (spec.height as usize).div_ceil(8 * vmax);
    let mut scans: Vec<(Vec<usize>, (u8, u8))> = spec.scans.iter().map(|scan| (scan.clone(), (0, 63))).collect();
    if spec.process == 0xC6 {
        scans = vec![((0..spec.sampling.len()).collect(), (0, 0))];
        scans.extend((0..spec.sampling.len()).map(|index| (vec![index], (1, 63))));
    }
    for (scan, band) in &scans {
        // SOS
        let mut payload = vec![scan.len() as u8];
        for &index in scan {
            let (dc, ac) = spec.huffman_of[index];
            payload.extend([index as u8 + 1, (dc as u8) << 4 | ac as u8]);
        }
        payload.extend([band.0, band.1, 0]);
        segment(&mut out, 0xDA, &payload);
        let interleaved = scan.len() > 1;
        let (units_x, units_y) = if interleaved {
            (mcus_x, mcus_y)
        } else {
            own_grid(spec.width, spec.height, &spec.sampling, scan[0])
        };
        let mut writer = BitWriter::new();
        let mut predictors = vec![0i32; spec.sampling.len()];
        let mut restart_count = 0u8;
        for unit in 0..units_x * units_y {
            let (ux, uy) = (unit % units_x, unit / units_x);
            for &index in scan {
                let (h, v) = (spec.sampling[index].0 as usize, spec.sampling[index].1 as usize);
                let (across, down) = if interleaved { (h, v) } else { (1, 1) };
                let (cols, _) = grid(spec.width, spec.height, &spec.sampling, index);
                for by in 0..down {
                    for bx in 0..across {
                        let (x, y) = if interleaved { (ux * across + bx, uy * down + by) } else { (ux, uy) };
                        let block = &spec.coefficients[index][y * cols + x];
                        encode_block(
                            &mut writer,
                            block,
                            *band,
                            &mut predictors[index],
                            &dc_codes[spec.huffman_of[index].0],
                            &ac_codes[spec.huffman_of[index].1],
                        );
                        if spec.process >= 0xC5 {
                            // J.1.3.1.
                            predictors[index] = 0;
                        }
                    }
                }
            }
            if spec.restart_interval != 0
                && unit + 1 < units_x * units_y
                && (unit + 1) as u32 % spec.restart_interval as u32 == 0
            {
                writer.align();
                out.extend(&writer.bytes);
                writer.bytes.clear();
                out.extend([0xFF, 0xD0 | restart_count]);
                restart_count = (restart_count + 1) & 7;
                predictors.iter_mut().for_each(|p| *p = 0);
            }
        }
        writer.finish();
        out.extend(&writer.bytes);
    }
    if !spec.omit_eoi {
        out.extend([0xFF, 0xD9]);
    }
    out
}

/// A marker with its segment: `FF marker`, the length, the payload.
pub fn segment(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
    out.extend([0xFF, marker]);
    out.extend(((payload.len() + 2) as u16).to_be_bytes());
    out.extend(payload);
}

/// F.1.2.1 and F.1.2.2 for one block in zig-zag order.
fn encode_block(
    writer: &mut BitWriter,
    block: &[i16; 64],
    (first, last): (u8, u8),
    predictor: &mut i32,
    dc: &Codes,
    ac: &Codes,
) {
    if first == 0 {
        let difference = block[0] as i32 - *predictor;
        *predictor = block[0] as i32;
        let size = category(difference);
        let (code, length) = dc.of_symbol(size as u8);
        writer.write(code as u32, length as u32);
        if size != 0 {
            writer.write(magnitude_bits(difference), size);
        }
    }
    if last == 0 {
        return;
    }
    let mut run = 0u32;
    for k in 1..64 {
        let value = block[ZIGZAG[k] as usize] as i32;
        if value == 0 {
            run += 1;
            continue;
        }
        while run >= 16 {
            let (code, length) = ac.of_symbol(0xF0);
            writer.write(code as u32, length as u32);
            run -= 16;
        }
        let size = category(value);
        let (code, length) = ac.of_symbol(((run << 4) | size) as u8);
        writer.write(code as u32, length as u32);
        writer.write(magnitude_bits(value), size);
        run = 0;
    }
    if run > 0 {
        let (code, length) = ac.of_symbol(0x00);
        writer.write(code as u32, length as u32);
    }
}

/// A deterministic generator for reproducible random content.
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// In `-magnitude..=magnitude`.
    pub fn signed(&mut self, magnitude: u64) -> i32 {
        self.below(2 * magnitude + 1) as i32 - magnitude as i32
    }
}
