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
    Huffman(BitReader<'a>, Vec<&'a Table>),
    Arithmetic(Box<Statistics<'a>>),
}

struct Statistics<'a> {
    decoder: arithmetic::Decoder<'a>,
    /// By table number, those of Table H.3.
    bins: [[Bin; 158]; 4],
    /// For each component of the scan, the number of its table and the
    /// differences of the line above, with those of this line up to here.
    components: Vec<(usize, Vec<i32>)>,
}

/// One lossless scan.
pub(crate) struct Lossless<'a> {
    parts: Vec<ScanPart>,
    planes: &'a mut [Samples],
    entropy: Entropy<'a>,
    tables: &'a Tables,
    segment: &'a Segment,
    limit: usize,
    /// The selection value of Table H.1.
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
        if !(1..=7).contains(&predictor) {
            return Err(Error::Malformed("lossless predictor is not 1 to 7"));
        }
        if transform >= precision {
            return Err(Error::Malformed("point transform leaves no bits"));
        }
        let entropy = if arithmetic {
            let components = scan.components.iter().map(|component| {
                let width = layout.components[component.index].stride;
                (component.dc_table as usize, vec![0; width])
            });
            Entropy::Arithmetic(Box::new(Statistics {
                decoder: arithmetic::Decoder::new(&[]),
                bins: [[Bin::default(); 158]; 4],
                components: components.collect(),
            }))
        } else {
            let codes = scan.components.iter().map(|component| {
                tables.dc[component.dc_table as usize]
                    .as_deref()
                    .ok_or(Error::Malformed("scan uses a DC Huffman table that is not defined"))
            });
            Entropy::Huffman(BitReader::new(&segment.bytes), codes.collect::<Result<_>>()?)
        };
        Ok(Lossless {
            parts: scan.components.iter().map(|component| ScanPart::of(component, layout, scan)).collect(),
            planes,
            entropy,
            tables,
            segment,
            limit: 0,
            predictor,
            middle: 1 << (precision - transform - 1),
            first_row: None,
        })
    }
}

impl Coder for Lossless<'_> {
    fn start(&mut self, from: usize, to: usize) {
        self.limit = to;
        self.first_row = None;
        match &mut self.entropy {
            Entropy::Huffman(reader, _) => reader.set_position(from),
            Entropy::Arithmetic(statistics) => {
                statistics.decoder = arithmetic::Decoder::new(&self.segment.bytes[from / 8..to / 8]);
                statistics.bins = [[Bin::default(); 158]; 4];
                for (_, differences) in &mut statistics.components {
                    differences.fill(0);
                }
            }
        }
    }

    fn decode(&mut self, mcu_x: usize, mcu_y: usize) -> Result<()> {
        let first_row = *self.first_row.get_or_insert(mcu_y);
        for (n, part) in self.parts.iter().enumerate() {
            let plane = &mut self.planes[part.index];
            for (x, y) in part.blocks(mcu_x, mcu_y) {
                let difference = match &mut self.entropy {
                    Entropy::Huffman(reader, codes) => match u32::from(codes[n].decode(reader)?.0) {
                        0 => 0,
                        size @ 1..=15 => extend(reader.receive(size), size),
                        16 => 32768,
                        _ => return Err(Error::Malformed("difference category above 16")),
                    },
                    Entropy::Arithmetic(statistics) => {
                        let (table, differences) = &mut statistics.components[n];
                        let bounds = self.tables.dc_bounds[*table];
                        let left = if x == 0 { 0 } else { differences[x - 1] };
                        let [left, above] = [left, differences[x]].map(|d| arithmetic::classify(d, bounds));
                        let decoder = &mut statistics.decoder;
                        let magnitude = if above > 2 { 129 } else { 100 };
                        let bins = &mut statistics.bins[*table];
                        let difference = arithmetic::difference(decoder, bins, 4 * (5 * left + above), magnitude)?;
                        differences[x] = difference;
                        difference
                    }
                };
                let at = y * plane.stride + x;
                let first_line = y == first_row * part.down;
                let sample = |back: usize| i32::from(plane.data[at - back]);
                let prediction = match (x, first_line) {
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
        match &self.entropy {
            Entropy::Huffman(reader, _) if reader.position() > self.limit => {
                Err(Error::Truncated("entropy-coded segment"))
            }
            _ => Ok(()),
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
