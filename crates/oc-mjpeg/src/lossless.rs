//! The lossless mode: T.81 Annex H. A data unit is one sample here, coded as
//! its difference from a prediction by the samples around it.

use crate::arithmetic::{self, Bin};
use crate::bitstream::{BitReader, Segment};
use crate::error::{Error, Result};
use crate::huffman::Table;
use crate::marker::ScanHeader;
use crate::scan::{extend, Coder, Layout, ScanPart, Tables};

/// The samples of a component while they are decoded, without the point
/// transform (A.4).
pub(crate) struct Samples {
    pub stride: usize,
    pub data: Vec<u16>,
}

/// Where the differences come from.
enum Entropy<'a> {
    Huffman { reader: BitReader<'a>, codes: Vec<&'a Table>, limit: usize },
    Arithmetic(Box<Arithmetic<'a>>),
}

struct Arithmetic<'a> {
    segment: &'a Segment,
    decoder: arithmetic::Decoder<'a>,
    /// Table H.3, by table number.
    bins: [[Bin; 158]; 4],
    /// Of each component of the scan.
    contexts: Vec<Context>,
}

/// What a component's differences are conditioned on (H.1.2.3.1).
struct Context {
    table: usize,
    bounds: (u8, u8),
    /// The last differences of the MCUs above, and a line for each of these.
    lines: Vec<Vec<i32>>,
}

impl Arithmetic<'_> {
    /// The difference of component `n` in column `x` of line `y` of the MCUs.
    fn next(&mut self, n: usize, x: usize, y: usize) -> Result<i32> {
        let context = &mut self.contexts[n];
        let left = if x == 0 { 0 } else { context.lines[y + 1][x - 1] };
        let above = context.lines[y][x];
        let [left, above] = [left, above].map(|value| arithmetic::classify(value, context.bounds));
        let magnitude = if above > 2 { 129 } else { 100 };
        let bins = &mut self.bins[context.table];
        let value = arithmetic::difference(&mut self.decoder, bins, 4 * (5 * left + above), magnitude)?;
        context.lines[y + 1][x] = value;
        Ok(value)
    }
}

/// One lossless scan.
pub(crate) struct Lossless<'a> {
    parts: Vec<ScanPart>,
    planes: &'a mut [Samples],
    entropy: Entropy<'a>,
    /// The selection value of Table H.1, 0 for a frame of differences (J.2.3.2).
    predictor: u8,
    /// The prediction of the first sample.
    middle: u16,
    /// The row of MCUs the interval began with.
    first_row: Option<usize>,
}

impl<'a> Lossless<'a> {
    pub fn new(
        scan: &ScanHeader,
        precision: u8,
        arithmetic: bool,
        layout: &Layout,
        tables: &'a Tables,
        segment: &'a Segment,
        planes: &'a mut [Samples],
    ) -> Result<Lossless<'a>> {
        let predictor = scan.band.0 as u8;
        let transform = scan.approximation.1;
        if layout.differential {
            if predictor != 0 {
                return Err(Error::Malformed("lossless differences with a predictor"));
            }
        } else if !(1..=7).contains(&predictor) {
            return Err(Error::Malformed("lossless predictor is not 1 to 7"));
        }
        if transform >= precision {
            return Err(Error::Malformed("point transform leaves no bits"));
        }
        let entropy = if arithmetic {
            let contexts = scan.components.iter().map(|component| {
                let table = component.dc_table as usize;
                let part = ScanPart::of(component, layout, scan);
                let line = vec![0; layout.components[part.index].stride];
                Context { table, bounds: tables.dc_bounds[table], lines: vec![line; part.down + 1] }
            });
            Entropy::Arithmetic(Box::new(Arithmetic {
                segment,
                decoder: arithmetic::Decoder::new(&[]),
                bins: [[Bin::default(); 158]; 4],
                contexts: contexts.collect(),
            }))
        } else {
            let codes = scan.components.iter().map(|component| {
                tables.dc[component.dc_table as usize]
                    .as_deref()
                    .ok_or(Error::Malformed("scan uses a DC Huffman table that is not defined"))
            });
            let codes = codes.collect::<Result<_>>()?;
            Entropy::Huffman { reader: BitReader::new(&segment.bytes), codes, limit: 0 }
        };
        Ok(Lossless {
            parts: scan.components.iter().map(|component| ScanPart::of(component, layout, scan)).collect(),
            planes,
            entropy,
            predictor,
            middle: if layout.differential { 0 } else { 1 << (precision - transform - 1) },
            first_row: None,
        })
    }
}

impl Coder for Lossless<'_> {
    fn start(&mut self, from: usize, to: usize) {
        self.first_row = None;
        match &mut self.entropy {
            Entropy::Huffman { reader, limit, .. } => {
                *limit = to;
                reader.set_position(from);
            }
            Entropy::Arithmetic(state) => {
                state.decoder = arithmetic::Decoder::new(&state.segment.bytes[from / 8..to / 8]);
                state.bins = [[Bin::default(); 158]; 4];
                for line in state.contexts.iter_mut().flat_map(|context| &mut context.lines) {
                    line.fill(0);
                }
            }
        }
    }

    fn decode(&mut self, mcu_x: usize, mcu_y: usize) -> Result<()> {
        let first_row = *self.first_row.get_or_insert(mcu_y);
        if let (0, Entropy::Arithmetic(state)) = (mcu_x, &mut self.entropy) {
            for context in &mut state.contexts {
                let last = context.lines.len() - 1;
                context.lines.swap(0, last);
            }
        }
        for (n, part) in self.parts.iter().enumerate() {
            let plane = &mut self.planes[part.index];
            for (x, y) in part.blocks(mcu_x, mcu_y) {
                let difference = match &mut self.entropy {
                    Entropy::Huffman { reader, codes, .. } => match u32::from(codes[n].decode(reader)?.0) {
                        0 => 0,
                        size @ 1..=15 => extend(reader.receive(size), size),
                        16 => 32768,
                        _ => return Err(Error::Malformed("difference category above 16")),
                    },
                    Entropy::Arithmetic(state) => state.next(n, x, y - mcu_y * part.down)?,
                };
                let at = y * plane.stride + x;
                let first_line = y == first_row * part.down;
                let sample = |back: usize| i32::from(plane.data[at - back]);
                let prediction = match (x, first_line) {
                    _ if self.predictor == 0 => 0,
                    (0, true) => i32::from(self.middle),
                    (_, true) => sample(1),
                    (0, false) => sample(plane.stride),
                    _ => {
                        let (a, b, c) = (sample(1), sample(plane.stride), sample(plane.stride + 1));
                        match self.predictor {
                            1 => a,
                            2 => b,
                            3 => c,
                            4 => a + b - c,
                            5 => a + ((b - c) >> 1),
                            6 => b + ((a - c) >> 1),
                            _ => (a + b) >> 1,
                        }
                    }
                };
                plane.data[at] = (prediction + difference) as u16;
            }
        }
        let ended = match &self.entropy {
            Entropy::Huffman { reader, limit, .. } => reader.position() > *limit,
            Entropy::Arithmetic(state) => !state.decoder.is_plausible(0),
        };
        match ended {
            true => Err(Error::Truncated("entropy-coded segment")),
            false => Ok(()),
        }
    }

    fn lose(&mut self, mcu_x: usize, mcu_y: usize) {
        for part in &self.parts {
            let plane = &mut self.planes[part.index];
            for (x, y) in part.blocks(mcu_x, mcu_y) {
                plane.data[y * plane.stride + x] = self.middle;
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::arithmetic::tests::{classify, encode_difference, Encoder};
    use crate::{decode, Error, Process};

    /// The samples of a component, `(Hi, Vi)`, and the table it uses.
    pub struct Source {
        pub sampling: (usize, usize),
        pub table: u8,
        pub width: usize,
        pub lines: Vec<Vec<u16>>,
    }

    pub struct Frame {
        pub size: (usize, usize),
        pub precision: u8,
        pub predictor: u8,
        pub transform: u8,
        /// `L` and `U` of tables 0 and 1.
        pub bounds: Option<[(u8, u8); 2]>,
        /// Lines of MCUs in a restart interval.
        pub interval: usize,
        pub sources: Vec<Source>,
    }

    pub fn segment(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
        out.extend([0xFF, marker]);
        out.extend((payload.len() as u16 + 2).to_be_bytes());
        out.extend(payload);
    }

    pub fn samples(size: (usize, usize), precision: u8, seed: usize, samplings: &[(usize, usize)]) -> Vec<Source> {
        let most = samplings.iter().fold((1, 1), |most, s| (most.0.max(s.0), most.1.max(s.1)));
        let mask = (1u32 << precision) - 1;
        let source = |(n, &sampling): (usize, &(usize, usize))| {
            let width = (size.0 * sampling.0).div_ceil(most.0);
            let height = (size.1 * sampling.1).div_ceil(most.1);
            let mut noise = seed as u32 * 77 + n as u32;
            let mut sample = |x: usize, y: usize| {
                noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // Flat, smooth and wild parts, for every category.
                let value = match (x / 7 + y / 5) % 4 {
                    0 => mask / 3,
                    1 => (x * 3 + y * 2) as u32,
                    2 => mask / 2 + (noise >> 30),
                    _ => noise >> 12,
                };
                (value & mask) as u16
            };
            // H.1.1: the lines and columns that complete an MCU repeat the last.
            let wide = size.0.div_ceil(most.0) * sampling.0;
            let high = size.1.div_ceil(most.1) * sampling.1;
            let mut lines: Vec<Vec<u16>> =
                (0..height).map(|y| (0..width).map(|x| sample(x, y)).collect()).collect();
            lines.iter_mut().for_each(|line| line.resize(wide, line[width - 1]));
            lines.resize(high, lines[height - 1].clone());
            Source { sampling, table: n as u8 % 2, width, lines }
        };
        samplings.iter().enumerate().map(source).collect()
    }

    /// Figure H.2, by the difference to the left and the one above.
    const CONTEXTS: [[usize; 5]; 5] =
        [[0, 4, 8, 12, 16], [20, 24, 28, 32, 36], [40, 44, 48, 52, 56], [60, 64, 68, 72, 76], [80, 84, 88, 92, 96]];

    /// A predictor of 0 makes a frame of differences.
    pub fn encode(frame: &Frame) -> Vec<u8> {
        let one = frame.sources.len() == 1;
        let most = frame.sources.iter().fold((1, 1), |m, s| (m.0.max(s.sampling.0), m.1.max(s.sampling.1)));
        let (mcus_x, mcus_y) = (frame.size.0.div_ceil(most.0), frame.size.1.div_ceil(most.1));
        let mut out = vec![0xFF, 0xD8];
        let mut header = vec![frame.precision];
        header.extend((frame.size.1 as u16).to_be_bytes());
        header.extend((frame.size.0 as u16).to_be_bytes());
        header.push(frame.sources.len() as u8);
        let mut scan = vec![frame.sources.len() as u8];
        for (n, source) in frame.sources.iter().enumerate() {
            header.extend([n as u8 + 1, (source.sampling.0 << 4 | source.sampling.1) as u8, 0]);
            scan.extend([n as u8 + 1, source.table << 4]);
        }
        scan.extend([frame.predictor, 0, frame.transform]);
        segment(&mut out, if frame.predictor == 0 { 0xCF } else { 0xCB }, &header);
        if let Some(bounds) = frame.bounds {
            segment(&mut out, 0xCC, &[0, bounds[0].1 << 4 | bounds[0].0, 1, bounds[1].1 << 4 | bounds[1].0]);
        }
        if frame.interval != 0 {
            segment(&mut out, 0xDD, &((frame.interval * mcus_x) as u16).to_be_bytes());
        }
        segment(&mut out, 0xDA, &scan);

        let bounds = frame.bounds.unwrap_or([(0, 1); 2]);
        let mut differences: Vec<Vec<Vec<i32>>> = Vec::new();
        for source in &frame.sources {
            differences.push(vec![vec![0; source.lines[0].len()]; source.lines.len()]);
        }
        let interval = if frame.interval == 0 { mcus_y } else { frame.interval };
        for (number, first) in (0..mcus_y).step_by(interval).enumerate() {
            if number > 0 {
                out.extend([0xFF, 0xD0 + (number as u8 - 1) % 8]);
            }
            let mut encoder = Encoder::new();
            let mut bins = [[(0usize, false); 158]; 2];
            for mcu in first * mcus_x..(first + interval).min(mcus_y) * mcus_x {
                for (source, differences) in frame.sources.iter().zip(&mut differences) {
                    let (h, v) = if one { (1, 1) } else { source.sampling };
                    for unit in 0..h * v {
                        let (x, y) = (mcu % mcus_x * h + unit % h, mcu / mcus_x * v + unit / h);
                        let top = y == first * v;
                        let at = |x: usize, y: usize| match frame.predictor {
                            0 => i32::from(source.lines[y][x] as i16 >> frame.transform),
                            _ => i32::from(source.lines[y][x] >> frame.transform),
                        };
                        let prediction = match (x, top, frame.predictor) {
                            (_, _, 0) => 0,
                            (0, true, _) => 1 << (frame.precision - frame.transform - 1),
                            (0, false, _) => at(x, y - 1),
                            (_, true, _) | (_, _, 1) => at(x - 1, y),
                            (_, _, 2) => at(x, y - 1),
                            (_, _, 3) => at(x - 1, y - 1),
                            (_, _, 4) => at(x - 1, y) + at(x, y - 1) - at(x - 1, y - 1),
                            (_, _, 5) => at(x - 1, y) + ((at(x, y - 1) - at(x - 1, y - 1)) >> 1),
                            (_, _, 6) => at(x, y - 1) + ((at(x - 1, y) - at(x - 1, y - 1)) >> 1),
                            _ => (at(x - 1, y) + at(x, y - 1)) >> 1,
                        };
                        // H.1.2.1: modulo 2^16.
                        let difference = i32::from((at(x, y) - prediction) as i16);
                        let left = if x == 0 { 0 } else { differences[y][x - 1] };
                        let above = if top { 0 } else { differences[y - 1][x] };
                        let table = usize::from(source.table);
                        let above = classify(above, bounds[table]);
                        let context = CONTEXTS[classify(left, bounds[table])][above];
                        let sizes = if above >= 3 { 129 } else { 100 };
                        encode_difference(&mut encoder, &mut bins[table], context, sizes, difference);
                        differences[y][x] = difference;
                    }
                }
            }
            out.extend(encoder.finish());
        }
        out.extend([0xFF, 0xD9]);
        out
    }

    fn check(frame: &Frame) {
        let picture = decode(&encode(frame)).unwrap();
        assert_eq!((picture.process, picture.arithmetic), (Process::Lossless, true));
        for (plane, source) in picture.planes.iter().zip(&frame.sources) {
            assert_eq!(plane.width(), source.width);
            for y in 0..plane.height() {
                for x in 0..plane.width() {
                    let sample = match frame.precision {
                        0..=8 => plane.row(y)[x].into(),
                        _ => plane.wide_row(y)[x],
                    };
                    let expected = source.lines[y][x] >> frame.transform << frame.transform;
                    assert!(sample == expected, "{x}, {y}: {sample} for {expected}");
                }
            }
        }
    }

    #[test]
    fn arithmetic_coding_gives_back_the_samples() {
        let samplings: [&[(usize, usize)]; 4] =
            [&[(1, 1)], &[(1, 1); 3], &[(2, 2), (1, 1), (1, 1)], &[(1, 3), (4, 1), (1, 2), (1, 1)]];
        let bounds = [None, Some([(0, 0), (2, 5)]), Some([(15, 15), (1, 1)])];
        let mut case = 0;
        for predictor in 1..=7 {
            for precision in [2, 5, 8, 12, 16] {
                for sampling in samplings {
                    case += 1;
                    let size = (29 + case % 9, 23 + case % 7);
                    check(&Frame {
                        size,
                        precision,
                        predictor,
                        transform: if case % 5 == 0 { precision / 3 } else { 0 },
                        bounds: bounds[case % 3],
                        interval: [0, 0, 1, 3][case / 3 % 4],
                        sources: samples(size, precision, case, sampling),
                    });
                }
            }
        }
    }

    /// `tests/processes/lossless_arithmetic_*.jpg` are of this encoder, with the
    /// picture that `tests/processes.rs` describes.
    #[test]
    fn the_fixtures_are_of_this_encoder() {
        for precision in [8, 16] {
            let largest = (1usize << precision) - 1;
            let sample = |x: usize, y: usize, c: usize| {
                let value = ((x * (5 + c) + y * 3) ^ ((x * y * (c + 1)) >> 3)) & 0xFFFF;
                (value * (largest / 255) & largest) as u16
            };
            let source = |c: usize| Source {
                sampling: (1, 1),
                table: c as u8 % 2,
                width: 37,
                lines: (0..26).map(|y| (0..37).map(|x| sample(x, y, c)).collect()).collect(),
            };
            let data = encode(&Frame {
                size: (37, 26),
                precision,
                predictor: 7,
                transform: 0,
                bounds: None,
                interval: 9,
                sources: (0..3).map(source).collect(),
            });
            let path = format!("{}/tests/processes/lossless_arithmetic_{precision}.jpg", env!("CARGO_MANIFEST_DIR"));
            assert!(std::fs::read(&path).unwrap() == data, "{path}");
        }
    }

    /// The difference of 2^15 is the largest there is a bin for.
    #[test]
    fn the_largest_difference_has_a_code() {
        let lines = vec![vec![0, 0x8000, 0, 0xFFFF, 0x7FFF, 0x8000, 1], vec![0xFFFF, 0, 0x8000, 0, 0x8000, 0, 0]];
        let source = Source { sampling: (1, 1), table: 0, width: 7, lines };
        let frame =
            Frame { size: (7, 2), precision: 16, predictor: 1, transform: 0, bounds: None, interval: 0, sources: vec![source] };
        check(&frame);
    }

    #[test]
    fn a_missing_end_is_noticed() {
        let size = (40, 30);
        let sources = samples(size, 8, 3, &[(1, 1)]);
        let frame =
            Frame { size, precision: 8, predictor: 4, transform: 0, bounds: None, interval: 0, sources };
        let data = encode(&frame);
        for cut in 2..300 {
            let error = decode(&data[..data.len() - cut]).unwrap_err();
            assert_eq!(error, Error::Truncated("entropy-coded segment"), "{cut}");
        }
    }

    #[test]
    fn no_mutation_does_harm() {
        let size = (40, 30);
        let sources = samples(size, 9, 4, &[(2, 2), (1, 1), (1, 3)]);
        let data =
            encode(&Frame { size, precision: 9, predictor: 7, transform: 1, bounds: None, interval: 2, sources });
        let mut random = 1u64;
        let mut below = |limit: usize| {
            random = random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (random >> 33) as usize % limit
        };
        for _ in 0..3000 {
            let mut damaged = data.clone();
            for _ in 0..=below(3) {
                let at = below(data.len());
                damaged[at] = below(256) as u8;
            }
            let mut decoder = crate::Decoder::new();
            decoder.tolerate_damage(true);
            match (decode(&damaged), decoder.decode(&damaged)) {
                (Ok(strict), tolerant) => assert_eq!(Ok(strict), tolerant),
                (Err(strict), Ok(tolerant)) => assert_eq!(Some(strict), tolerant.damage),
                (Err(_), Err(_)) => {}
            }
        }
    }
}
