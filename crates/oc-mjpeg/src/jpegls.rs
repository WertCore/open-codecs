//! JPEG-LS: ITU-T T.87 (ISO/IEC 14495-1), which shares the markers of T.81
//! and codes one line after the other. Names as `Ra` and `A` are those of
//! T.87; the code segments mentioned are in its Annex A.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::bitstream::Segment;
use crate::error::{Error, Result};
use crate::marker::ScanHeader;
use crate::scan::{Coder, Layout, Plane, ScanPart};

/// The parameters of LSE segments that hold for one image (C.2.4.1), 0 where
/// the default is in force.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Presets {
    /// `MAXVAL`.
    largest: u16,
    /// `T1` to `T3`.
    thresholds: [u16; 3],
    reset: u16,
    /// `Xe` and `Ye`, for frames that do not fit the frame header.
    pub size: (u32, u32),
}

/// What samples stand for (C.2.4.1.2): entries of `width` bytes.
#[derive(Clone, Debug, Default)]
pub(crate) struct Mapping {
    pub width: usize,
    pub entries: Vec<u8>,
}

/// By number.
pub(crate) type Mappings = BTreeMap<u8, Arc<Mapping>>;

/// C.2.4.1: an LSE segment.
pub(crate) fn read_presets(segment: &[u8], presets: &mut Presets, mappings: &mut Mappings) -> Result<()> {
    match segment {
        [1, values @ ..] if values.len() == 10 => {
            let value = |n: usize| u16::from_be_bytes([values[2 * n], values[2 * n + 1]]);
            presets.largest = value(0);
            presets.thresholds = [value(1), value(2), value(3)];
            presets.reset = value(4);
        }
        [2, number @ 1..=255, width @ 1..=255, entries @ ..] => {
            let mapping = Mapping { width: usize::from(*width), entries: entries.to_vec() };
            mappings.insert(*number, Arc::new(mapping));
        }
        [3, number, width, entries @ ..] => {
            let mapping = mappings
                .get_mut(number)
                .filter(|mapping| mapping.width == usize::from(*width))
                .ok_or(Error::Malformed("JPEG-LS mapping table goes on without a start"))?;
            Arc::make_mut(mapping).entries.extend_from_slice(entries);
        }
        [4, bytes @ 2..=4, size @ ..] if size.len() == 2 * usize::from(*bytes) => {
            let number = |bytes: &[u8]| bytes.iter().fold(0, |value, &byte| value << 8 | u32::from(byte));
            let (height, width) = size.split_at(usize::from(*bytes));
            presets.size = (number(width), number(height));
        }
        _ => return Err(Error::Malformed("JPEG-LS parameters of no such kind or length")),
    }
    Ok(())
}

/// Reads bits, most significant first. After an `FF`, the first bit of the next
/// byte is a zero that is left out (A.1). Zeros follow the end of the data.
struct Bits<'a> {
    data: &'a [u8],
    next: usize,
    after_ff: bool,
    /// The next bits, from the top bit down.
    held: u64,
    count: u32,
    /// How many of them are not in the data.
    made_up: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Bits<'a> {
        Bits { data, next: 0, after_ff: false, held: 0, count: 0, made_up: 0 }
    }

    /// Makes `held` have 57 bits at least.
    #[inline]
    fn fill(&mut self) {
        while self.count <= 56 {
            let bits = 8 - u32::from(self.after_ff);
            let byte = match self.data.get(self.next) {
                Some(&byte) => byte,
                None => {
                    self.made_up += bits;
                    0
                }
            };
            self.next += 1;
            self.held |= u64::from(byte) << (64 - bits) >> self.count;
            self.count += bits;
            self.after_ff = byte == 0xFF;
        }
    }

    /// Takes `n` bits, 0 to 32.
    #[inline]
    fn take(&mut self, n: u32) -> u32 {
        self.fill();
        // Two shifts, as there can be none.
        let value = (self.held >> 1 >> (63 - n)) as u32;
        self.skip(n);
        value
    }

    #[inline]
    fn skip(&mut self, n: u32) {
        self.held <<= n;
        self.count -= n;
    }

    /// Whether bits were taken that the data do not have.
    fn is_past_end(&self) -> bool {
        self.made_up > self.count
    }

    fn known(&self) -> u32 {
        self.count.saturating_sub(self.made_up)
    }

    /// The inverse of the code `LG(k, limit)` (A.5.3).
    #[inline]
    fn golomb(&mut self, k: u32, limit: u32, qbpp: u32) -> Result<i32> {
        self.fill();
        let zeros = self.held.leading_zeros();
        let most = limit - qbpp - 1;
        if zeros > most {
            if self.known() < zeros {
                return Err(Error::Truncated("entropy-coded segment"));
            }
            return Err(Error::Malformed("JPEG-LS code with too many zeros"));
        }
        self.skip(zeros + 1);
        Ok(match zeros == most {
            true => self.take(qbpp) as i32 + 1,
            false => (zeros << k | self.take(k)) as i32,
        })
    }
}

/// A.2.1: what follows from the headers.
#[derive(Clone, Copy, Debug)]
struct Parameters {
    largest: i32,
    near: i32,
    thresholds: [i32; 3],
    reset: i32,
    range: i32,
    qbpp: u32,
    limit: u32,
}

impl Parameters {
    fn new(presets: &Presets, precision: u8, near: usize) -> Result<Parameters> {
        let most = (1i32 << precision) - 1;
        let largest = match i32::from(presets.largest) {
            0 => most,
            stated if stated <= most => stated,
            _ => return Err(Error::Malformed("JPEG-LS samples larger than the precision allows")),
        };
        let near = near as i32;
        if near > 255.min(largest / 2) {
            return Err(Error::Malformed("JPEG-LS error bound too large"));
        }
        let mut thresholds = default_thresholds(largest, near);
        let mut least = near + 1;
        for (threshold, stated) in thresholds.iter_mut().zip(presets.thresholds) {
            if stated != 0 {
                *threshold = stated.into();
            }
            if !(least..=largest).contains(threshold) && stated != 0 {
                return Err(Error::Malformed("JPEG-LS thresholds out of order"));
            }
            least = *threshold;
        }
        let reset = match i32::from(presets.reset) {
            0 => 64,
            reset if (3..=largest.max(255)).contains(&reset) => reset,
            _ => return Err(Error::Malformed("JPEG-LS reset value out of range")),
        };
        let range = (largest + 2 * near) / (2 * near + 1) + 1;
        let bits = |values: i32| 32 - (values - 1).leading_zeros();
        let bpp = bits(largest + 1).max(2);
        Ok(Parameters {
            largest,
            near,
            thresholds,
            reset,
            range,
            qbpp: bits(range),
            limit: 2 * (bpp + bpp.max(8)),
        })
    }

    /// Code segment A.4.
    #[inline]
    fn region(&self, gradient: i32) -> i32 {
        let size = gradient.abs();
        let [t1, t2, t3] = self.thresholds;
        let region = if size <= self.near {
            0
        } else {
            1 + i32::from(size >= t1) + i32::from(size >= t2) + i32::from(size >= t3)
        };
        if gradient < 0 {
            -region
        } else {
            region
        }
    }

    /// F.1, step 14: the sample from its prediction and the error.
    #[inline]
    fn reconstruct(&self, prediction: i32, error: i32) -> u16 {
        let step = 2 * self.near + 1;
        let mut value = prediction + error * step;
        if value < -self.near {
            value += self.range * step;
        } else if value > self.largest + self.near {
            value -= self.range * step;
        }
        value.clamp(0, self.largest) as u16
    }

    /// An encoder leaves no larger errors (A.4.5).
    #[inline]
    fn check(&self, error: i32) -> Result<i32> {
        match error.abs() <= self.range {
            true => Ok(error),
            false => Err(Error::Malformed("JPEG-LS prediction error out of range")),
        }
    }
}

/// C.2.4.1.1.1.
fn default_thresholds(largest: i32, near: i32) -> [i32; 3] {
    let clamp = |value: i32, least: i32| if value > largest || value < least { least } else { value };
    let basic = [(3, 2, 3), (7, 3, 5), (21, 4, 7)];
    let mut least = near + 1;
    basic.map(|(basic, offset, slope)| {
        let value = if largest >= 128 {
            let factor = (largest.min(4095) + 128) / 256;
            factor * (basic - offset) + offset + slope * near
        } else {
            let factor = 256 / (largest + 1);
            offset.max(basic / factor + slope * near)
        };
        least = clamp(value, least);
        least
    })
}

/// The variables of a context: `A`, `B`, `C` and `N`.
#[derive(Clone, Copy)]
struct Context {
    a: i64,
    b: i32,
    c: i32,
    n: i32,
}

impl Context {
    /// Code segment A.10. `a` is less than `n` times the range.
    #[inline]
    fn golomb_parameter(a: i64, n: i32) -> u32 {
        (0..32).find(|&k| i64::from(n) << k >= a).unwrap_or(32)
    }

    /// Code segments A.12 and A.13.
    #[inline]
    fn update(&mut self, error: i32, parameters: &Parameters) {
        self.b += error * (2 * parameters.near + 1);
        self.a += i64::from(error.abs());
        if self.n == parameters.reset {
            self.a >>= 1;
            self.b = if self.b >= 0 { self.b >> 1 } else { -((1 - self.b) >> 1) };
            self.n >>= 1;
        }
        self.n += 1;
        if self.b <= -self.n {
            self.b = (self.b + self.n).max(1 - self.n);
            self.c = (self.c - 1).max(-128);
        } else if self.b > 0 {
            self.b = (self.b - self.n).min(0);
            self.c = (self.c + 1).min(127);
        }
    }
}

/// `J` of A.2.1.
const RUN_BITS: [u32; 32] =
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// What decodes the samples of a scan, whatever component they are of.
struct Samples<'a> {
    bits: Bits<'a>,
    parameters: Parameters,
    contexts: [Context; 365],
    /// Those of samples that end a run, with `Nn` in the place of `B`.
    interruptions: [Context; 2],
}

/// A component of the scan.
struct Lines {
    /// The component, and its lines in an MCU.
    index: usize,
    down: usize,
    width: usize,
    /// The line before and this one, with `Rc` or `Ra` of the first sample
    /// before them and `Rd` of the last one behind.
    above: Vec<u16>,
    line: Vec<u16>,
    run_index: usize,
}

impl Samples<'_> {
    /// F.1, steps 4 to 16. `regions` are those of the gradients.
    #[inline]
    fn regular(&mut self, [q1, q2, q3]: [i32; 3], [a, b, c]: [i32; 3]) -> Result<u16> {
        let parameters = self.parameters;
        let number = 81 * q1 + 9 * q2 + q3;
        let negative = number < 0;
        let context = &mut self.contexts[number.unsigned_abs() as usize];
        // Code segment A.5.
        let prediction = if c >= a.max(b) {
            a.min(b)
        } else if c <= a.min(b) {
            a.max(b)
        } else {
            a + b - c
        };
        let correction = if negative { -context.c } else { context.c };
        let prediction = (prediction + correction).clamp(0, parameters.largest);
        let k = Context::golomb_parameter(context.a, context.n);
        let mapped = self.bits.golomb(k, parameters.limit, parameters.qbpp)?;
        // Code segment A.11.
        let error = if mapped & 1 == 0 { mapped >> 1 } else { -(mapped >> 1) - 1 };
        let turned = parameters.near == 0 && k == 0 && 2 * context.b <= -context.n;
        let error = parameters.check(if turned { -error - 1 } else { error })?;
        context.update(error, &parameters);
        Ok(parameters.reconstruct(prediction, if negative { -error } else { error }))
    }

    /// A.7.2: the sample that ends a run. `joint` if the run was one of several
    /// components.
    fn interruption(&mut self, a: i32, b: i32, joint: bool, run_bits: u32) -> Result<u16> {
        let parameters = self.parameters;
        let kind = !joint && (a - b).abs() <= parameters.near;
        let kind_value = i32::from(kind);
        let Context { a: sizes, b: negatives, n, .. } = &mut self.interruptions[usize::from(kind)];
        let estimate = *sizes + if kind { i64::from(*n >> 1) } else { 0 };
        let k = Context::golomb_parameter(estimate, *n);
        let mapped = self.bits.golomb(k, parameters.limit - run_bits - 1, parameters.qbpp)?;
        let map = (mapped + kind_value) & 1 == 1;
        let size = (mapped + kind_value + 1) >> 1;
        let is_negative = map != (k == 0 && 2 * *negatives < *n);
        let error = parameters.check(if is_negative { -size } else { size })?;
        // Code segment A.23.
        *negatives += i32::from(error < 0);
        *sizes += i64::from((mapped + 1 - kind_value) >> 1);
        if *n == parameters.reset {
            *sizes >>= 1;
            *n >>= 1;
            *negatives >>= 1;
        }
        *n += 1;
        let (prediction, turned) = if kind { (a, false) } else { (b, a > b) };
        Ok(parameters.reconstruct(prediction, if turned { -error } else { error }))
    }

    /// The next line of a component, or of several sample by sample (B.3).
    fn line(&mut self, components: &mut [Lines]) -> Result<()> {
        let width = components[0].width;
        let joint = components.len() > 1;
        for Lines { above, line, .. } in components.iter_mut() {
            std::mem::swap(above, line);
            above[width + 1] = above[width];
            line[0] = above[1];
        }
        let mut run_index = components[0].run_index;
        let mut x = 1;
        while x <= width {
            let mut regions = [[0; 3]; 4];
            let mut flat = true;
            for (regions, component) in regions.iter_mut().zip(components.iter()) {
                let a = i32::from(component.line[x - 1]);
                let [c, b, d] = [0, 1, 2].map(|at| i32::from(component.above[x - 1 + at]));
                *regions = [d - b, b - c, c - a].map(|gradient| self.parameters.region(gradient));
                flat &= *regions == [0; 3];
            }
            if !flat {
                for (&regions, Lines { above, line, .. }) in regions.iter().zip(components.iter_mut()) {
                    let around = [line[x - 1], above[x], above[x - 1]].map(i32::from);
                    line[x] = self.regular(regions, around)?;
                }
                x += 1;
                continue;
            }
            // F.1, step 18.
            loop {
                let run_bits = RUN_BITS[run_index];
                let whole = self.bits.take(1) == 1;
                let stated = if whole { 1 << run_bits } else { self.bits.take(run_bits) as usize };
                let left = width + 1 - x;
                let length = stated.min(left);
                for Lines { line, .. } in components.iter_mut() {
                    let value = line[x - 1];
                    line[x..x + length].fill(value);
                }
                x += length;
                if whole {
                    run_index += usize::from(stated <= left && run_index < 31);
                    if x > width {
                        break;
                    }
                    continue;
                }
                if x > width {
                    return Err(Error::Malformed("JPEG-LS run beyond the line"));
                }
                for Lines { above, line, .. } in components.iter_mut() {
                    line[x] = self.interruption(line[x - 1].into(), above[x].into(), joint, run_bits)?;
                }
                run_index = run_index.saturating_sub(1);
                x += 1;
                break;
            }
        }
        components[0].run_index = run_index;
        match self.bits.is_past_end() {
            true => Err(Error::Truncated("entropy-coded segment")),
            false => Ok(()),
        }
    }
}

/// One scan. Its MCUs are lines, or a set of them (B.4).
pub(crate) struct JpegLs<'a> {
    components: Vec<Lines>,
    planes: &'a mut [Plane],
    segment: &'a Segment,
    samples: Samples<'a>,
    by_sample: bool,
    /// The point transform.
    shift: u8,
}

impl<'a> JpegLs<'a> {
    pub fn new(
        scan: &ScanHeader,
        precision: u8,
        layout: &Layout,
        presets: &Presets,
        segment: &'a Segment,
        planes: &'a mut [Plane],
    ) -> Result<JpegLs<'a>> {
        let (near, interleaving) = scan.band;
        let shift = scan.approximation.1;
        if shift >= precision {
            return Err(Error::Malformed("point transform leaves no bits"));
        }
        let components: Vec<Lines> = scan
            .components
            .iter()
            .map(|component| {
                let width = layout.components[component.index].width;
                let line = vec![0; width + 2];
                let ScanPart { index, down, .. } = ScanPart::of(component, layout, scan);
                let down = if interleaving == 2 { 1 } else { down };
                Lines { index, down, width, above: line.clone(), line, run_index: 0 }
            })
            .collect();
        if interleaving > 2 || (interleaving == 0) != (components.len() == 1) {
            return Err(Error::Malformed("JPEG-LS interleaving of no such kind"));
        }
        let size = |index: usize| (layout.components[index].width, layout.components[index].height);
        if interleaving == 2 && components.iter().any(|one| size(one.index) != size(components[0].index)) {
            return Err(Error::Malformed("JPEG-LS samples of different sizes interleaved"));
        }
        let context = Context { a: 0, b: 0, c: 0, n: 1 };
        Ok(JpegLs {
            components,
            planes,
            segment,
            samples: Samples {
                bits: Bits::new(&[]),
                parameters: Parameters::new(presets, precision, near)?,
                contexts: [context; 365],
                interruptions: [context; 2],
            },
            by_sample: interleaving == 2,
            shift,
        })
    }

    /// MCUs across and down.
    pub fn grid(scan: &ScanHeader, layout: &Layout) -> (usize, usize) {
        match scan.band.1 {
            2 => (1, layout.components[scan.components[0].index].height),
            _ => (1, layout.scan_grid(&scan.components).1),
        }
    }
}

impl Coder for JpegLs<'_> {
    fn start(&mut self, from: usize, to: usize) {
        let samples = &mut self.samples;
        samples.bits = Bits::new(&self.segment.bytes[from / 8..to / 8]);
        let first = Context { a: ((samples.parameters.range + 32) / 64).max(2).into(), b: 0, c: 0, n: 1 };
        samples.contexts = [first; 365];
        samples.interruptions = [first; 2];
        for component in &mut self.components {
            component.above.fill(0);
            component.line.fill(0);
            component.run_index = 0;
        }
    }

    fn decode(&mut self, _: usize, mcu_y: usize) -> Result<()> {
        if self.by_sample {
            self.samples.line(&mut self.components)?;
            for Lines { index, width, line, .. } in &self.components {
                self.planes[*index].put_line(mcu_y, &line[1..=*width], self.shift);
            }
            return Ok(());
        }
        for component in &mut self.components {
            for y in 0..component.down {
                self.samples.line(std::slice::from_mut(component))?;
                let line = &component.line[1..=component.width];
                self.planes[component.index].put_line(mcu_y * component.down + y, line, self.shift);
            }
        }
        Ok(())
    }

    fn lose(&mut self, _: usize, mcu_y: usize) {
        for Lines { index, down, .. } in &self.components {
            for y in 0..*down {
                self.planes[*index].clear_line(mcu_y * down + y);
            }
        }
    }
}
