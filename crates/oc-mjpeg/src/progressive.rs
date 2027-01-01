//! The progressive mode: T.81 Annex G. Every scan adds to the coefficients of
//! some components, a band of them (spectral selection) or one more bit of
//! them (successive approximation), and only the end of the frame gives
//! samples.

use crate::arithmetic::{self, Bin, AC_BINS};
use crate::bitstream::{BitReader, Segment};
use crate::error::{Error, Result};
use crate::huffman::Table;
use crate::marker::{FrameHeader, ScanHeader};
use crate::scan::{extend, Coder, Layout, ScanPart, Tables};
use crate::zigzag::ZIGZAG;

/// The quantized coefficients of a frame, by component.
pub(crate) struct Coefficients {
    components: Vec<Component>,
    /// DC values are coded as they are (J.2.3.1).
    differential: bool,
    /// How many blocks the scans can still go over.
    work: usize,
}

/// A frame can have a scan for each bit of each coefficient, and some go over
/// a million blocks for a few bytes. So the blocks they go over are limited
/// together, to this many times those of the largest component, or to
/// [`FREE_WORK`] if that is more, which is enough for every scan of a frame of
/// a million samples. Encoders make about ten scans, and cjpeg takes up to 100.
const MOST_SCANS: usize = 128;
const FREE_WORK: usize = 1 << 26;

struct Component {
    /// Blocks from one row to the next.
    stride: usize,
    rows: usize,
    /// By natural index. None before the first scan, which has data for each.
    blocks: Vec<[i16; 64]>,
    /// How many low bits of each coefficient are still to come, in zig-zag
    /// order, or nothing before its first scan.
    missing_bits: [Option<u8>; 64],
}

impl Coefficients {
    pub fn new(layout: &Layout) -> Coefficients {
        let components = layout.components.iter().map(|component| Component {
            stride: component.stride / 8,
            rows: component.rows / 8,
            blocks: Vec::new(),
            missing_bits: [None; 64],
        });
        let components: Vec<_> = components.collect();
        let sizes = components.iter().map(|component| component.stride * component.rows);
        let largest: usize = sizes.max().unwrap_or(0);
        Coefficients {
            components,
            differential: layout.differential,
            work: FREE_WORK.max(largest.saturating_mul(MOST_SCANS)),
        }
    }

    /// Makes room for the components of the scan if it is the first of them.
    pub fn allocate(&mut self, scan: &ScanHeader) {
        for component in &scan.components {
            let component = &mut self.components[component.index];
            component.blocks.resize(component.stride * component.rows, [0; 64]);
        }
    }

    /// Takes the blocks of a component out, row by row, with how many are in one.
    pub fn take(&mut self, index: usize) -> (usize, Vec<[i16; 64]>) {
        let component = &mut self.components[index];
        (component.stride, std::mem::take(&mut component.blocks))
    }

    /// Checks that the scan, which has so many blocks, follows from those before
    /// it (G.1.1.1).
    pub fn admit(&mut self, scan: &ScanHeader, blocks: usize) -> Result<()> {
        let (first, last) = scan.band;
        let (high, low) = scan.approximation;
        if first > last || last > 63 || low > 13 {
            return Err(Error::Malformed("progressive scan with an impossible band or bit"));
        }
        if first == 0 && last != 0 {
            return Err(Error::Malformed("progressive scan of DC and AC coefficients together"));
        }
        if first > 0 && scan.components.len() > 1 {
            return Err(Error::Malformed("progressive AC scan of several components"));
        }
        self.work = self
            .work
            .checked_sub(blocks)
            .ok_or(Error::Unsupported("more than 128 progressive scans in a large frame"))?;
        for component in &scan.components {
            if first > 0 && self.components[component.index].missing_bits[0].is_none() {
                return Err(Error::Malformed("progressive scan of AC coefficients before the DC ones"));
            }
            for bits in &mut self.components[component.index].missing_bits[first..=last] {
                let follows = match *bits {
                    None => high == 0,
                    Some(missing) => high == missing && high == low + 1,
                };
                if !follows {
                    return Err(Error::Malformed("progressive scan out of order"));
                }
                *bits = Some(low);
            }
        }
        Ok(())
    }
}

/// One scan with Huffman coding.
pub(crate) struct Huffman<'a> {
    parts: Vec<(ScanPart, Option<&'a Table>)>,
    coefficients: &'a mut Coefficients,
    band: (usize, usize),
    refine: bool,
    low: u8,
    reader: BitReader<'a>,
    limit: usize,
    predictors: [i32; 4],
    /// Blocks that are still to come without a new coefficient, with the one
    /// that is decoded next (EOBRUN).
    run: u32,
}

impl<'a> Huffman<'a> {
    pub fn new(
        scan: &ScanHeader,
        layout: &Layout,
        tables: &'a Tables,
        segment: &'a Segment,
        coefficients: &'a mut Coefficients,
    ) -> Result<Huffman<'a>> {
        let refine = scan.approximation.0 != 0;
        let parts = scan.components.iter().map(|component| {
            let (set, number, missing) = match scan.band.0 {
                0 => (&tables.dc, component.dc_table, "scan uses a DC Huffman table that is not defined"),
                _ => (&tables.ac, component.ac_table, "scan uses an AC Huffman table that is not defined"),
            };
            let table = set[number as usize].as_deref();
            // One more bit of a DC coefficient is not coded in any way.
            if table.is_none() && !(refine && scan.band.0 == 0) {
                return Err(Error::Malformed(missing));
            }
            Ok((ScanPart::of(component, layout, scan), table))
        });
        Ok(Huffman {
            parts: parts.collect::<Result<_>>()?,
            coefficients,
            band: scan.band,
            refine,
            low: scan.approximation.1,
            reader: BitReader::new(&segment.bytes),
            limit: 0,
            predictors: [0; 4],
            run: 0,
        })
    }
}

impl Coder for Huffman<'_> {
    fn start(&mut self, from: usize, to: usize) {
        self.reader.set_position(from);
        self.limit = to;
        self.predictors = [0; 4];
        self.run = 0;
    }

    fn decode(&mut self, mcu_x: usize, mcu_y: usize) -> Result<()> {
        for (n, (part, table)) in self.parts.iter().enumerate() {
            let component = &mut self.coefficients.components[part.index];
            for (x, y) in part.blocks(mcu_x, mcu_y) {
                let block = &mut component.blocks[y * component.stride + x];
                let (reader, run) = (&mut self.reader, &mut self.run);
                match (self.band.0, table, self.refine) {
                    (0, _, true) => block[0] |= (reader.receive(1) << self.low) as i16,
                    (0, Some(table), false) => {
                        let category = table.decode(reader)?.0 as u32;
                        if category > 15 {
                            return Err(Error::Malformed("DC magnitude category above 15"));
                        }
                        if self.coefficients.differential {
                            self.predictors[n] = 0;
                        }
                        if category != 0 {
                            let difference = extend(reader.receive(category), category);
                            self.predictors[n] = i32::from((self.predictors[n] + difference) as i16);
                        }
                        block[0] = (self.predictors[n] << self.low) as i16;
                    }
                    (_, Some(table), false) => first_bits(reader, table, block, self.band, self.low, run)?,
                    (_, Some(table), true) => next_bit(reader, table, block, self.band, self.low, run)?,
                    (_, None, _) => {}
                }
            }
        }
        if self.reader.position() > self.limit {
            return Err(Error::Truncated("entropy-coded segment"));
        }
        Ok(())
    }

    /// The coefficients stay as they are, as far as they are known.
    fn lose(&mut self, _: usize, _: usize) {}
}

/// The first scan of a band (Figures G.3 to G.6).
fn first_bits(
    reader: &mut BitReader,
    table: &Table,
    block: &mut [i16; 64],
    (first, last): (usize, usize),
    low: u8,
    run: &mut u32,
) -> Result<()> {
    if *run > 0 {
        *run -= 1;
        return Ok(());
    }
    let mut k = first;
    while k <= last {
        let run_size = table.decode(reader)?.0;
        let (zeros, size) = (u32::from(run_size >> 4), u32::from(run_size & 15));
        if size == 0 {
            if zeros < 15 {
                *run = end_of_bands(reader, zeros) - 1;
                break;
            }
            k += 16;
            continue;
        }
        k += zeros as usize;
        if k > last {
            return Err(Error::Malformed("AC coefficient index beyond the band"));
        }
        block[ZIGZAG[k] as usize] = (extend(reader.receive(size), size) << low) as i16;
        k += 1;
    }
    Ok(())
}

/// The length of a run of blocks that end here (Table G.1), with this one.
fn end_of_bands(reader: &mut BitReader, bits: u32) -> u32 {
    (1 << bits) + if bits == 0 { 0 } else { reader.receive(bits) }
}

/// A later scan of a band (Figure G.7): a bit for every coefficient that is not
/// zero, and the ones that stop being zero.
fn next_bit(
    reader: &mut BitReader,
    table: &Table,
    block: &mut [i16; 64],
    (first, last): (usize, usize),
    low: u8,
    run: &mut u32,
) -> Result<()> {
    let bit = 1i16 << low;
    let mut k = first;
    while *run == 0 && k <= last {
        let run_size = table.decode(reader)?.0;
        let mut zeros = u32::from(run_size >> 4);
        let value = match run_size & 15 {
            0 if zeros < 15 => {
                *run = end_of_bands(reader, zeros);
                break;
            }
            0 => 0,
            1 if reader.receive(1) == 1 => bit,
            1 => -bit,
            _ => return Err(Error::Malformed("refined AC coefficient of more than one bit")),
        };
        // To the place after so many coefficients that stay zero.
        loop {
            if k > last {
                if value != 0 {
                    return Err(Error::Malformed("AC coefficient index beyond the band"));
                }
                break;
            }
            let coefficient = &mut block[ZIGZAG[k] as usize];
            k += 1;
            if *coefficient != 0 {
                refine(reader, coefficient, bit);
            } else if zeros == 0 {
                *coefficient = value;
                break;
            } else {
                zeros -= 1;
            }
        }
    }
    if *run > 0 {
        for &index in &ZIGZAG[k..=last] {
            let coefficient = &mut block[index as usize];
            if *coefficient != 0 {
                refine(reader, coefficient, bit);
            }
        }
        *run -= 1;
    }
    Ok(())
}

#[inline]
fn refine(reader: &mut BitReader, coefficient: &mut i16, bit: i16) {
    if reader.receive(1) == 1 {
        *coefficient = coefficient.wrapping_add(bit * coefficient.signum());
    }
}

/// One scan with arithmetic coding.
pub(crate) struct Arithmetic<'a> {
    parts: Vec<(ScanPart, usize, usize)>,
    coefficients: &'a mut Coefficients,
    band: (usize, usize),
    refine: bool,
    low: u8,
    tables: &'a Tables,
    segment: &'a Segment,
    decoder: arithmetic::Decoder<'a>,
    statistics: arithmetic::Statistics,
    /// The last DC value of each component of the scan, and its difference.
    last: [(i32, i32); 4],
    /// Blocks since the last restart.
    done: usize,
}

impl<'a> Arithmetic<'a> {
    pub fn new(
        scan: &ScanHeader,
        layout: &Layout,
        tables: &'a Tables,
        segment: &'a Segment,
        coefficients: &'a mut Coefficients,
    ) -> Arithmetic<'a> {
        let parts = scan.components.iter().map(|component| {
            let part = ScanPart::of(component, layout, scan);
            (part, component.dc_table as usize, component.ac_table as usize)
        });
        Arithmetic {
            parts: parts.collect(),
            coefficients,
            band: scan.band,
            refine: scan.approximation.0 != 0,
            low: scan.approximation.1,
            tables,
            segment,
            decoder: arithmetic::Decoder::new(&[]),
            statistics: arithmetic::Statistics::default(),
            last: [(0, 0); 4],
            done: 0,
        }
    }
}

impl Coder for Arithmetic<'_> {
    fn start(&mut self, from: usize, to: usize) {
        self.decoder = arithmetic::Decoder::new(&self.segment.bytes[from / 8..to / 8]);
        self.statistics = arithmetic::Statistics::default();
        self.last = [(0, 0); 4];
        self.done = 0;
    }

    fn decode(&mut self, mcu_x: usize, mcu_y: usize) -> Result<()> {
        for (n, (part, dc, ac)) in self.parts.iter().enumerate() {
            let component = &mut self.coefficients.components[part.index];
            let decoder = &mut self.decoder;
            for (x, y) in part.blocks(mcu_x, mcu_y) {
                let block = &mut component.blocks[y * component.stride + x];
                if self.band.0 == 0 && self.refine {
                    block[0] |= i16::from(decoder.decide_evenly()) << self.low;
                } else if self.band.0 == 0 {
                    let bounds = self.tables.dc_bounds[*dc];
                    if self.coefficients.differential {
                        self.last[n].0 = 0;
                    }
                    let value = self.statistics.dc(decoder, *dc, bounds, &mut self.last[n])?;
                    block[0] = (value << self.low) as i16;
                } else if self.refine {
                    next_bit_arithmetic(decoder, &mut self.statistics.ac[*ac], block, self.band, self.low)?;
                } else {
                    let (bins, kx) = (&mut self.statistics.ac[*ac], self.tables.ac_bounds[*ac]);
                    arithmetic::coefficients(decoder, bins, self.band, kx, |k, value| {
                        block[ZIGZAG[k] as usize] = (value << self.low) as i16;
                    })?;
                }
                self.done += 1;
            }
        }
        if !self.decoder.is_plausible((self.band.1 - self.band.0 + 1) * self.done) {
            return Err(Error::Truncated("entropy-coded segment"));
        }
        Ok(())
    }

    fn lose(&mut self, _: usize, _: usize) {}
}

/// Figures G.10 and G.11.
fn next_bit_arithmetic(
    decoder: &mut arithmetic::Decoder,
    bins: &mut [Bin; AC_BINS],
    block: &mut [i16; 64],
    (first, last): (usize, usize),
    low: u8,
) -> Result<()> {
    let bit = 1i16 << low;
    // Where the band of this block ended before.
    let end = (first..=last).rev().find(|&k| block[ZIGZAG[k] as usize] != 0).map_or(first, |k| k + 1);
    let mut k = first;
    while k <= last {
        if k >= end && decoder.decide(&mut bins[3 * (k - 1)]) {
            break;
        }
        loop {
            let coefficient = &mut block[ZIGZAG[k] as usize];
            let bins = &mut bins[3 * (k - 1) + 1..3 * k];
            k += 1;
            if *coefficient != 0 {
                if decoder.decide(&mut bins[1]) {
                    *coefficient = coefficient.wrapping_add(bit * coefficient.signum());
                }
                break;
            }
            if decoder.decide(&mut bins[0]) {
                *coefficient = if decoder.decide_evenly() { -bit } else { bit };
                break;
            }
            if k > last {
                return Err(Error::Malformed("AC coefficient index beyond the band"));
            }
        }
    }
    Ok(())
}

/// Quantized coefficients times their steps.
pub(crate) fn dequantize(block: &[i16; 64], quant: &[u16; 64]) -> [i32; 64] {
    std::array::from_fn(|k| i32::from(block[k]) * i32::from(quant[k]))
}

/// The quantization tables of the components as they are at the first scan of
/// each, which is when they have to be there (B.2.4.1).
pub(crate) fn latch(
    latched: &mut [Option<[u16; 64]>; 4],
    scan: &ScanHeader,
    frame: &FrameHeader,
    tables: &Tables,
) -> Result<()> {
    for component in &scan.components {
        let slot = &mut latched[component.index];
        if slot.is_none() {
            *slot = tables.quant[frame.components[component.index].quant_table as usize];
            if slot.is_none() {
                return Err(Error::Malformed("component uses a quantization table that is not defined"));
            }
        }
    }
    Ok(())
}
