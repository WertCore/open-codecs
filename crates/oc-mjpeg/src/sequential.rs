//! The sequential DCT processes: T.81 Annex F, with Huffman and with
//! arithmetic coding, for samples of 8 and of 12 bits. Every data unit is
//! whole when it is decoded, and becomes samples at once.

use crate::arithmetic;
use crate::bitstream::{BitReader, Segment};
use crate::error::{Error, Result};
use crate::huffman::Table;
use crate::idct::Transform;
use crate::marker::{FrameHeader, ScanHeader};
use crate::scan::{extend, Coder, Layout, Plane, ScanPart, Tables};
use crate::zigzag::ZIGZAG;

/// Largest magnitude categories of DC differences and AC coefficients
/// (Tables F.1 and F.2, and F.6 and F.7 for 12 bits).
const CATEGORIES_8: (u32, u32) = (11, 10);
const CATEGORIES_12: (u32, u32) = (15, 14);
/// AC coefficients of differences have one bit more (Table J.2).
const DIFFERENCES_8: (u32, u32) = (11, 11);
const DIFFERENCES_12: (u32, u32) = (15, 15);

/// Decodes one data unit after the other into dequantized coefficients by
/// natural index.
trait Blocks {
    fn start(&mut self, from: usize, to: usize);
    /// The next one, of component `n` of the scan. `coef` comes as zeros. True
    /// if only the first of them was set.
    fn next(&mut self, n: usize, quant: &[u16; 64], coef: &mut [i32; 64]) -> Result<bool>;
}

/// F.2.2.
struct Huffman<'a> {
    reader: BitReader<'a>,
    limit: usize,
    /// Bits in the whole scan.
    end: usize,
    tables: Vec<(&'a Table, &'a Table)>,
    /// The DC value before, by component, modulo 2^16.
    predictors: [i32; 4],
    /// DC values are coded as they are (J.2.3.1).
    differential: bool,
    categories: (u32, u32),
}

impl Blocks for Huffman<'_> {
    fn start(&mut self, from: usize, to: usize) {
        self.reader.set_position(from);
        self.limit = to;
        self.predictors = [0; 4];
    }

    #[inline]
    fn next(&mut self, n: usize, quant: &[u16; 64], coef: &mut [i32; 64]) -> Result<bool> {
        let (dc, ac) = self.tables[n];
        // In variables of its own, as it is used at every step.
        let mut reader = self.reader;
        let category = dc.decode(&mut reader)?.0 as u32;
        if category > self.categories.0 {
            return Err(Error::Malformed(if self.categories.0 == CATEGORIES_8.0 {
                "DC magnitude category above 11"
            } else {
                "DC magnitude category above 15"
            }));
        }
        if self.differential {
            self.predictors[n] = 0;
        }
        if category != 0 {
            let difference = extend(reader.receive(category), category);
            self.predictors[n] = i32::from((self.predictors[n] + difference) as i16);
        }
        coef[0] = self.predictors[n] * quant[0] as i32;

        let mut flat = true;
        let mut k = 1usize;
        while k < 64 {
            let (run_size, bits) = ac.decode_with_bits(&mut reader)?;
            let run = (run_size >> 4) as usize;
            let size = (run_size & 15) as u32;
            if size == 0 {
                // ZRL skips sixteen zeros; anything else ends the block.
                if run != 15 {
                    break;
                }
                k += 16;
                continue;
            }
            if size > self.categories.1 {
                return Err(Error::Malformed("AC magnitude category above the largest"));
            }
            k += run;
            if k > 63 {
                return Err(Error::Malformed("AC coefficient index beyond 63"));
            }
            let index = ZIGZAG[k] as usize;
            coef[index] = extend(bits, size) * quant[index] as i32;
            flat = false;
            k += 1;
        }
        self.reader = reader;
        if reader.position() > self.limit {
            return Err(Error::Truncated(if self.limit == self.end {
                "entropy-coded segment"
            } else {
                "entropy-coded segment before a restart marker"
            }));
        }
        Ok(flat)
    }
}

/// F.2.4.
struct Arithmetic<'a> {
    segment: &'a Segment,
    decoder: arithmetic::Decoder<'a>,
    statistics: arithmetic::Statistics,
    tables: &'a Tables,
    /// `Td` and `Ta` of each component.
    numbers: Vec<(usize, usize)>,
    last: [(i32, i32); 4],
    differential: bool,
    /// Blocks since the last restart.
    done: usize,
}

impl Blocks for Arithmetic<'_> {
    fn start(&mut self, from: usize, to: usize) {
        self.decoder = arithmetic::Decoder::new(&self.segment.bytes[from / 8..to / 8]);
        self.statistics = arithmetic::Statistics::default();
        self.last = [(0, 0); 4];
        self.done = 0;
    }

    fn next(&mut self, n: usize, quant: &[u16; 64], coef: &mut [i32; 64]) -> Result<bool> {
        let (dc, ac) = self.numbers[n];
        if self.differential {
            self.last[n].0 = 0;
        }
        let value = self.statistics.dc(&mut self.decoder, dc, self.tables.dc_bounds[dc], &mut self.last[n])?;
        coef[0] = value * i32::from(quant[0]);
        let (bins, kx) = (&mut self.statistics.ac[ac], self.tables.ac_bounds[ac]);
        let mut flat = true;
        arithmetic::coefficients(&mut self.decoder, bins, (1, 63), kx, |k, value| {
            flat = false;
            let index = ZIGZAG[k] as usize;
            coef[index] = value * i32::from(quant[index]);
        })?;
        self.done += 1;
        if !self.decoder.is_plausible(63 * self.done) {
            return Err(Error::Truncated("entropy-coded segment"));
        }
        Ok(flat)
    }
}

/// One scan. Every data unit of 8-bit samples comes out of `transform`.
struct Sequential<'a, B, T> {
    parts: Vec<(ScanPart, &'a [u16; 64])>,
    planes: &'a mut [Plane],
    blocks: B,
    /// Zeros, but for the first one, before each data unit.
    coef: [i32; 64],
    transform: &'a mut T,
}

impl<B: Blocks, T: Transform> Coder for Sequential<'_, B, T> {
    fn start(&mut self, from: usize, to: usize) {
        self.blocks.start(from, to);
        // An error can have left some.
        self.coef.fill(0);
    }

    fn decode(&mut self, mcu_x: usize, mcu_y: usize) -> Result<()> {
        for (n, (part, quant)) in self.parts.iter().enumerate() {
            for (x, y) in part.blocks(mcu_x, mcu_y) {
                let flat = self.blocks.next(n, quant, &mut self.coef)?;
                self.planes[part.index].reconstruct((x, y), &self.coef, flat, self.transform);
                if !flat {
                    self.coef.fill(0);
                }
            }
        }
        Ok(())
    }

    fn lose(&mut self, mcu_x: usize, mcu_y: usize) {
        for (part, _) in &self.parts {
            for (x, y) in part.blocks(mcu_x, mcu_y) {
                self.planes[part.index].blank(x, y);
            }
        }
    }
}

/// Hands the coder of a sequential scan to `run`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn with_coder<'a, T: Transform>(
    scan: &ScanHeader,
    frame: &FrameHeader,
    layout: &Layout,
    tables: &'a Tables,
    segment: &'a Segment,
    planes: &'a mut [Plane],
    transform: &'a mut T,
    run: &mut dyn FnMut(&mut dyn Coder) -> Result<()>,
) -> Result<()> {
    let mut parts = Vec::with_capacity(scan.components.len());
    for component in &scan.components {
        let quant = tables.quant[frame.components[component.index].quant_table as usize]
            .as_ref()
            .ok_or(Error::Malformed("component uses a quantization table that is not defined"))?;
        parts.push((ScanPart::of(component, layout, scan), quant));
    }
    let coef = [0; 64];
    if frame.arithmetic {
        let numbers = scan.components.iter().map(|c| (c.dc_table as usize, c.ac_table as usize));
        let blocks = Arithmetic {
            segment,
            decoder: arithmetic::Decoder::new(&[]),
            statistics: arithmetic::Statistics::default(),
            tables,
            numbers: numbers.collect(),
            last: [(0, 0); 4],
            differential: frame.differential,
            done: 0,
        };
        return run(&mut Sequential { parts, planes, blocks, coef, transform });
    }
    let mut codes = Vec::with_capacity(scan.components.len());
    for component in &scan.components {
        let dc = tables.dc[component.dc_table as usize]
            .as_deref()
            .ok_or(Error::Malformed("scan uses a DC Huffman table that is not defined"))?;
        let ac = tables.ac[component.ac_table as usize]
            .as_deref()
            .ok_or(Error::Malformed("scan uses an AC Huffman table that is not defined"))?;
        codes.push((dc, ac));
    }
    let blocks = Huffman {
        reader: BitReader::new(&segment.bytes),
        limit: 0,
        end: segment.bytes.len() * 8,
        tables: codes,
        predictors: [0; 4],
        differential: frame.differential,
        categories: match (frame.precision, frame.differential) {
            (8, false) => CATEGORIES_8,
            (8, true) => DIFFERENCES_8,
            (_, false) => CATEGORIES_12,
            (_, true) => DIFFERENCES_12,
        },
    };
    run(&mut Sequential { parts, planes, blocks, coef, transform })
}
