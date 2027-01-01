//! The lossless mode: T.81 Annex H. A data unit is one sample here, coded as
//! its difference from a prediction by the samples around it.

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

/// One lossless scan.
pub(crate) struct Lossless<'a> {
    parts: Vec<ScanPart>,
    planes: &'a mut [Samples],
    reader: BitReader<'a>,
    codes: Vec<&'a Table>,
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
        let codes = scan.components.iter().map(|component| {
            tables.dc[component.dc_table as usize]
                .as_deref()
                .ok_or(Error::Malformed("scan uses a DC Huffman table that is not defined"))
        });
        Ok(Lossless {
            parts: scan.components.iter().map(|component| ScanPart::of(component, layout, scan)).collect(),
            planes,
            reader: BitReader::new(&segment.bytes),
            codes: codes.collect::<Result<_>>()?,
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
        self.reader.set_position(from);
    }

    fn decode(&mut self, mcu_x: usize, mcu_y: usize) -> Result<()> {
        let first_row = *self.first_row.get_or_insert(mcu_y);
        for (n, part) in self.parts.iter().enumerate() {
            let plane = &mut self.planes[part.index];
            for (x, y) in part.blocks(mcu_x, mcu_y) {
                let difference = match u32::from(self.codes[n].decode(&mut self.reader)?.0) {
                    0 => 0,
                    size @ 1..=15 => extend(self.reader.receive(size), size),
                    16 => 32768,
                    _ => return Err(Error::Malformed("difference category above 16")),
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
        if self.reader.position() > self.limit {
            return Err(Error::Truncated("entropy-coded segment"));
        }
        Ok(())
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
