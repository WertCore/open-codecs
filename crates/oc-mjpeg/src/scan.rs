//! What the scans of every process share: T.81 A.1.1 (the size of each
//! component), A.2.2 and A.2.3 (the data units an MCU holds) and D.2 (the
//! restart markers).
//!
//! A scan with one component is non-interleaved: its MCU is one data unit
//! and the scan covers `ceil(width / 8) * ceil(height / 8)` of them. A scan
//! with more is interleaved: its MCU holds `Hi * Vi` data units of each
//! component, the frame is `ceil(X / (8 Hmax)) * ceil(Y / (8 Vmax))` MCUs,
//! and the blocks of each component therefore cover a little more than the
//! component when its size is not a multiple of eight. Every component is
//! decoded into a block-aligned store; [`Plane`](crate::Plane) shows the
//! part of it that is the picture. In the lossless process and in JPEG-LS a
//! data unit is one sample, and the eights are ones.

use crate::bitstream::Segment;
use crate::error::{Error, Result};
use crate::huffman::{self, Numbered};
use crate::idct::{self, Transform};
use crate::jpegls::Mappings;
use crate::marker::{FrameHeader, Process, ScanComponent, ScanHeader};

/// The samples of one component: the part that is the picture, in a store
/// with whole 8x8 blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plane {
    width: usize,
    height: usize,
    /// Samples from one row to the next in the store.
    stride: usize,
    /// Bits of a sample.
    bits: u8,
    /// The samples are differences modulo 2^16 (Annex J).
    differential: bool,
    /// The samples if they have up to eight bits, and else nothing.
    data: Vec<u8>,
    /// The samples if they have more.
    wide: Vec<u16>,
}

impl Plane {
    /// Rows of the component.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Samples in a row of the component.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Samples from one row to the next in the store.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Bits of a sample.
    pub fn bits(&self) -> u8 {
        self.bits
    }

    /// The whole block-aligned store, `stride` bytes per row. Empty for
    /// samples of more than eight bits.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// The whole store for samples of more than eight bits, and else empty.
    pub fn wide_data(&self) -> &[u16] {
        &self.wide
    }

    /// Row `y` of the component.
    ///
    /// # Panics
    /// If there is no such row, or samples have more than eight bits.
    pub fn row(&self, y: usize) -> &[u8] {
        assert!(y < self.height, "row {y} of a plane of {}", self.height);
        let start = y * self.stride;
        &self.data[start..start + self.width]
    }

    /// [`Plane::row`] for samples of more than eight bits.
    ///
    /// # Panics
    /// If there is no such row, or samples have up to eight bits.
    pub fn wide_row(&self, y: usize) -> &[u16] {
        assert!(y < self.height, "row {y} of a plane of {}", self.height);
        let start = y * self.stride;
        &self.wide[start..start + self.width]
    }

    /// The rows of the component, without the padding, one after the
    /// other. Samples of more than eight bits take two bytes, the low one
    /// first.
    pub fn to_packed(&self) -> Vec<u8> {
        let mut packed = Vec::with_capacity(self.width * self.height * self.bits.div_ceil(8) as usize);
        for y in 0..self.height {
            match self.bits {
                0..=8 => packed.extend_from_slice(self.row(y)),
                _ => packed.extend(self.wide_row(y).iter().flat_map(|sample| sample.to_le_bytes())),
            }
        }
        packed
    }

    /// The store and its stride, for a caller that makes its own plane of
    /// them.
    pub fn into_parts(self) -> (Vec<u8>, usize) {
        (self.data, self.stride)
    }

    /// [`Plane::into_parts`] for samples of more than eight bits.
    pub fn into_wide_parts(self) -> (Vec<u16>, usize) {
        (self.wide, self.stride)
    }

    /// Two fields as one picture, `top` with the lines 0, 2 and so on. An error
    /// if they differ in width or depth, or do not have so many lines.
    pub(crate) fn weave(top: &Plane, bottom: &Plane, height: usize) -> Result<Plane> {
        fn lines<'a, T: Copy + 'a>(height: usize, line: impl Fn(usize) -> &'a [T]) -> Vec<T> {
            (0..height).flat_map(line).copied().collect()
        }
        let (width, bits) = (top.width, top.bits);
        if (bottom.width, bottom.bits) != (width, bits)
            || top.height < height.div_ceil(2)
            || bottom.height < height / 2
        {
            return Err(Error::Malformed("fields of different sizes"));
        }
        let field = |y: usize| if y % 2 == 0 { top } else { bottom };
        let (data, wide) = match bits {
            0..=8 => (lines(height, |y| field(y).row(y / 2)), Vec::new()),
            _ => (Vec::new(), lines(height, |y| field(y).wide_row(y / 2))),
        };
        Ok(Plane { width, height, stride: width, bits, differential: false, data, wide })
    }

    /// Makes all of it grey.
    pub(crate) fn clear(&mut self) {
        let grey = self.grey();
        self.data.fill(grey as u8);
        self.wide.fill(grey);
    }

    /// What stands for samples that are not known.
    fn grey(&self) -> u16 {
        if self.differential {
            0
        } else {
            1 << (self.bits - 1)
        }
    }

    /// A plane of samples modulo 2^16, which can be outside of the range where
    /// that is smaller.
    pub(crate) fn of_samples(width: usize, height: usize, bits: u8, mut samples: Vec<u16>) -> Plane {
        let clamp = |sample: u16| (sample as i16).clamp(0, ((1u32 << bits) - 1).min(0x7FFF) as i16) as u16;
        let (data, wide) = match bits {
            0..=8 => (samples.iter().map(|&sample| clamp(sample) as u8).collect(), Vec::new()),
            _ => {
                if bits < 16 {
                    samples.iter_mut().for_each(|sample| *sample = clamp(*sample));
                }
                (Vec::new(), samples)
            }
        };
        Plane { width, height, stride: width, bits, differential: false, data, wide }
    }

    /// The samples of the component, without the padding.
    pub(crate) fn into_samples(self) -> Vec<u16> {
        if self.bits > 8 && self.stride == self.width {
            let mut samples = self.wide;
            samples.truncate(self.width * self.height);
            return samples;
        }
        let mut samples = Vec::with_capacity(self.width * self.height);
        for y in 0..self.height {
            match self.bits {
                0..=8 => samples.extend(self.row(y).iter().map(|&sample| u16::from(sample))),
                _ => samples.extend_from_slice(self.wide_row(y)),
            }
        }
        samples
    }

    /// Puts the samples of a data unit to its column and row. It has nothing but
    /// a DC coefficient if it is `flat`.
    pub(crate) fn reconstruct(
        &mut self,
        at: (usize, usize),
        coef: &[i32; 64],
        flat: bool,
        transform: &mut impl Transform,
    ) {
        if self.bits == 8 {
            let samples = match transform.flat(coef[0]) {
                Some(sample) if flat => [sample; 64],
                _ => transform.unit(coef),
            };
            blit(&mut self.data, self.stride, at, &samples);
        } else if self.differential {
            blit(&mut self.wide, self.stride, at, &idct::inverse_difference(coef));
        } else {
            blit(&mut self.wide, self.stride, at, &idct::inverse_12(coef));
        }
    }

    /// Makes a data unit grey.
    pub(crate) fn blank(&mut self, x: usize, y: usize) {
        if self.bits == 8 {
            blit(&mut self.data, self.stride, (x, y), &[128; 64]);
        } else {
            let grey = self.grey();
            blit(&mut self.wide, self.stride, (x, y), &[grey; 64]);
        }
    }

    /// A line of the store, `shift` bits further up. Samples of nearly lossless
    /// coding can be a little too large for that.
    pub(crate) fn put_line(&mut self, y: usize, line: &[u16], shift: u8) {
        let start = y * self.stride;
        let largest = (1u32 << self.bits) - 1;
        let samples = line.iter().map(|&sample| (u32::from(sample) << shift).min(largest));
        if self.bits > 8 {
            self.wide[start..].iter_mut().zip(samples).for_each(|(to, sample)| *to = sample as u16);
        } else {
            self.data[start..].iter_mut().zip(samples).for_each(|(to, sample)| *to = sample as u8);
        }
    }

    /// Makes a line of the store grey.
    pub(crate) fn clear_line(&mut self, y: usize) {
        let line = y * self.stride..(y + 1) * self.stride;
        if self.bits > 8 {
            self.wide[line].fill(1 << (self.bits - 1));
        } else {
            self.data[line].fill(1 << (self.bits - 1));
        }
    }

    /// The samples as entries of a table with `width` bytes each, and a plane
    /// for each of these, or one for up to two.
    pub(crate) fn mapped(&self, table: &[u8], width: usize) -> Result<Vec<Plane>> {
        let index = |at: usize| match self.bits {
            0..=8 => usize::from(self.data[at]),
            _ => usize::from(self.wide[at]),
        };
        let samples = self.stride * self.height;
        if (0..samples).map(index).max().is_some_and(|largest| table.len() < (largest + 1) * width) {
            return Err(Error::Malformed("JPEG-LS sample beyond its mapping table"));
        }
        let byte = |at: usize, n: usize| table[index(at) * width + n];
        let plane = |bits, data, wide| Plane { width: self.width, height: self.height, stride: self.stride, bits, differential: false, data, wide };
        Ok(match width {
            2 => {
                let wide = (0..samples).map(|at| u16::from_be_bytes([byte(at, 0), byte(at, 1)])).collect();
                vec![plane(16, Vec::new(), wide)]
            }
            _ => (0..width).map(|n| plane(8, (0..samples).map(|at| byte(at, n)).collect(), Vec::new())).collect(),
        })
    }

    /// The samples of a lossless scan, `shift` bits further up.
    pub(crate) fn take(&mut self, mut samples: Vec<u16>, shift: u8) {
        if self.bits > 8 {
            samples.iter_mut().for_each(|sample| *sample <<= shift);
            self.wide = samples;
        } else {
            for (to, &from) in self.data.iter_mut().zip(&samples) {
                *to = (from << shift) as u8;
            }
        }
    }
}

#[inline(always)]
fn blit<T: Copy>(data: &mut [T], stride: usize, (x, y): (usize, usize), samples: &[T; 64]) {
    for (row, samples) in samples.chunks_exact(8).enumerate() {
        let at = (y * 8 + row) * stride + x * 8;
        data[at..at + 8].copy_from_slice(samples);
    }
}

/// The size of each component and of the MCU grid (T.81 A.1.1, A.2.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    /// MCUs across and down the frame.
    pub mcus_x: usize,
    pub mcus_y: usize,
    pub components: Vec<ComponentLayout>,
    bits: u8,
    /// The samples are differences modulo 2^16 (Annex J).
    pub differential: bool,
}

/// Where a component's data units go.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ComponentLayout {
    pub horizontal: u8,
    pub vertical: u8,
    /// Samples across and rows down, as displayed.
    pub width: usize,
    pub height: usize,
    /// Samples across and rows down in the store, whole data units.
    pub stride: usize,
    pub rows: usize,
    /// Data units across and down the component, as a non-interleaved
    /// scan covers them.
    pub blocks_x: usize,
    pub blocks_y: usize,
}

impl Layout {
    pub fn of(frame: &FrameHeader) -> Layout {
        let horizontal_max = frame.components.iter().map(|c| c.horizontal).max().unwrap_or(1) as usize;
        let vertical_max = frame.components.iter().map(|c| c.vertical).max().unwrap_or(1) as usize;
        let (width, height) = (frame.width as usize, frame.height as usize);
        // Samples across and down a data unit.
        let unit = if matches!(frame.process, Process::Lossless | Process::JpegLs) { 1 } else { 8 };
        let mcus_x = width.div_ceil(unit * horizontal_max);
        let mcus_y = height.div_ceil(unit * vertical_max);
        let components = frame
            .components
            .iter()
            .map(|component| {
                let (horizontal, vertical) = (component.horizontal as usize, component.vertical as usize);
                // A.1.1: Xj is ceil(X * Hj / Hmax).
                let component_width = (width * horizontal).div_ceil(horizontal_max);
                let component_height = (height * vertical).div_ceil(vertical_max);
                let (blocks_x, blocks_y) = (component_width.div_ceil(unit), component_height.div_ceil(unit));
                ComponentLayout {
                    horizontal: component.horizontal,
                    vertical: component.vertical,
                    width: component_width,
                    height: component_height,
                    stride: unit * (mcus_x * horizontal).max(blocks_x),
                    rows: unit * (mcus_y * vertical).max(blocks_y),
                    blocks_x,
                    blocks_y,
                }
            })
            .collect();
        Layout {
            mcus_x,
            mcus_y,
            components,
            // Differences have one more.
            bits: if frame.differential { 16 } else { frame.precision },
            differential: frame.differential,
        }
    }

    /// MCUs across and down a scan (A.2.2, A.2.3).
    pub fn scan_grid(&self, scan: &[ScanComponent]) -> (usize, usize) {
        match scan {
            [only] => {
                let component = &self.components[only.index];
                (component.blocks_x, component.blocks_y)
            }
            _ => (self.mcus_x, self.mcus_y),
        }
    }

    /// Data units in a scan.
    pub fn scan_blocks(&self, scan: &[ScanComponent]) -> usize {
        let (mcus_x, mcus_y) = self.scan_grid(scan);
        let units = |component: &ScanComponent| {
            let component = &self.components[component.index];
            component.horizontal as usize * component.vertical as usize
        };
        let units = if scan.len() == 1 { 1 } else { scan.iter().map(units).sum() };
        mcus_x * mcus_y * units
    }

    /// A zeroed store for every component.
    pub fn planes(&self) -> Vec<Plane> {
        (0..self.components.len()).map(|index| self.plane(index)).collect()
    }

    /// A zeroed store for one component.
    pub fn plane(&self, index: usize) -> Plane {
        let component = &self.components[index];
        let size = component.stride * component.rows;
        let (narrow, wide) = if self.bits > 8 { (0, size) } else { (size, 0) };
        Plane {
            width: component.width,
            height: component.height,
            stride: component.stride,
            bits: self.bits,
            differential: self.differential,
            data: vec![0; narrow],
            wide: vec![0; wide],
        }
    }
}

/// The tables in force, by number.
#[derive(Clone, Debug)]
pub(crate) struct Tables {
    pub quant: [Option<[u16; 64]>; 4],
    pub dc: Numbered,
    pub ac: Numbered,
    /// The conditioning of arithmetic coding: `L` and `U` for DC differences
    /// (F.1.4.4.1.4), and `Kx` for AC coefficients (F.1.4.4.2.1).
    pub dc_bounds: [(u8, u8); 4],
    pub ac_bounds: [u8; 4],
    /// Those of JPEG-LS.
    pub mappings: Mappings,
}

impl Default for Tables {
    fn default() -> Tables {
        let (dc, ac) = huffman::typical();
        Tables {
            quant: [None; 4],
            dc,
            ac,
            dc_bounds: [(0, 1); 4],
            ac_bounds: [5; 4],
            mappings: Mappings::new(),
        }
    }
}

/// EXTEND (T.81 F.2.2.1, Figure F.12): the magnitude `V` of `s` bits is
/// negative when its first bit is 0, and then by one more than it looks.
#[inline]
pub(crate) fn extend(value: u32, s: u32) -> i32 {
    if value < 1 << (s - 1) {
        value as i32 - ((1 << s) - 1)
    } else {
        value as i32
    }
}

/// Decodes the MCUs of one scan.
pub(crate) trait Coder {
    /// Begins a restart interval, or the scan. Its data are the bits from
    /// `from` to `to` of the segment, whole bytes.
    fn start(&mut self, from: usize, to: usize);
    /// The next MCU, which is this one.
    fn decode(&mut self, mcu_x: usize, mcu_y: usize) -> Result<()>;
    /// An MCU that cannot be decoded.
    fn lose(&mut self, mcu_x: usize, mcu_y: usize);
}

/// Decodes a scan of `mcus_x` by `mcus_y` MCUs. The segment is the one that
/// follows the scan header; `restart_interval` the one in force, in MCUs.
///
/// Where damage is tolerated, decoding goes on at the next restart marker
/// (T.81 D.2): the markers are numbered modulo eight, so the number of the
/// one that is there says how many are missing.
pub(crate) fn decode_scan(
    (mcus_x, mcus_y): (usize, usize),
    restart_interval: usize,
    segment: &Segment,
    damage: &mut Damage,
    coder: &mut dyn Coder,
) -> Result<()> {
    let mcus = mcus_x * mcus_y;
    let interval = match restart_interval {
        0 => mcus,
        // The interval is stated but the markers are not there.
        _ if segment.restarts.is_empty() && restart_interval < mcus => {
            damage.note(Error::Truncated("restart marker"))?;
            mcus
        }
        interval => interval,
    };
    let mut markers = &segment.restarts[..];
    let mut first = 0usize;
    let mut from = 0;
    // D.2: the first restart marker is RST0, and they count on from there.
    let mut expected = 0u8;
    loop {
        let end = mcus.min(first.saturating_add(interval));
        let to = match markers.first() {
            Some(&(marker_at, _)) if restart_interval != 0 => marker_at,
            _ => segment.bytes.len() * 8,
        };
        coder.start(from, to);
        let mut lost = end..end;
        for mcu in first..end {
            if let Err(error) = coder.decode(mcu % mcus_x, mcu / mcus_x) {
                damage.note(error)?;
                lost.start = mcu;
                break;
            }
        }

        // The marker that ends the interval. One of the two numbers before the
        // expected one is left from before; a later one tells how many
        // intervals have gone with their markers.
        let missing = loop {
            if end == mcus {
                break 0;
            }
            let Some(&(_, number)) = markers.first() else {
                damage.note(Error::Truncated("restart marker"))?;
                break usize::MAX;
            };
            match number.wrapping_sub(expected) & 7 {
                0 => break 0,
                ahead => {
                    damage.note(Error::Malformed("restart marker out of sequence"))?;
                    // Only its number is wrong if the one after it is right.
                    if markers.get(1).is_some_and(|&(_, after)| after == (expected + 1) & 7) {
                        break 0;
                    }
                    if ahead < 6 {
                        break ahead as usize;
                    }
                }
            }
            markers = &markers[1..];
        };
        first = mcus.min(end.saturating_add(missing.saturating_mul(interval)));
        lost.end = first;
        for mcu in lost {
            coder.lose(mcu % mcus_x, mcu / mcus_x);
        }
        if first == mcus {
            return Ok(());
        }
        expected = (expected + missing as u8 + 1) & 7;
        if let Some((&(marker_at, _), after)) = markers.split_first() {
            from = marker_at;
            markers = after;
        }
    }
}

/// What to do about damaged data: give up, or remember the first problem and
/// go on.
#[derive(Debug, Default)]
pub(crate) struct Damage {
    pub tolerated: bool,
    pub first: Option<Error>,
}

impl Damage {
    pub fn note(&mut self, error: Error) -> Result<()> {
        if !self.tolerated {
            return Err(error);
        }
        self.first.get_or_insert(error);
        Ok(())
    }
}

/// The data units of one component in the MCUs of a scan (A.2.2, A.2.3).
pub(crate) struct ScanPart {
    pub index: usize,
    pub across: usize,
    pub down: usize,
}

impl ScanPart {
    pub fn of(component: &ScanComponent, layout: &Layout, scan: &ScanHeader) -> ScanPart {
        let index = component.index;
        let component = &layout.components[index];
        let (across, down) = match scan.components.len() {
            1 => (1, 1),
            _ => (component.horizontal as usize, component.vertical as usize),
        };
        ScanPart { index, across, down }
    }

    /// Column and row of each, in the order they are coded in.
    #[inline]
    pub fn blocks(&self, mcu_x: usize, mcu_y: usize) -> impl Iterator<Item = (usize, usize)> {
        let (across, down) = (self.across, self.down);
        (0..down).flat_map(move |y| (0..across).map(move |x| (mcu_x * across + x, mcu_y * down + y)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::idct::Substitute;

    #[test]
    fn extend_makes_small_values_negative_by_one_more() {
        // Figure F.12: with three bits, 000..011 are -7..-4 and 100..111 are 4..7.
        assert_eq!(
            (0..8).map(|v| extend(v, 3)).collect::<Vec<_>>(),
            [-7, -6, -5, -4, 4, 5, 6, 7]
        );
        assert_eq!(extend(0, 1), -1);
        assert_eq!(extend(1, 1), 1);
        assert_eq!(extend(0, 11), -2047);
        assert_eq!(extend(2047, 11), 2047);
    }

    fn layout_of(width: u32, height: u32, sampling: &[(u8, u8)]) -> Layout {
        let frame = FrameHeader {
            width,
            height,
            components: sampling
                .iter()
                .enumerate()
                .map(|(n, &(h, v))| crate::Component {
                    id: n as u8 + 1,
                    horizontal: h,
                    vertical: v,
                    quant_table: 0,
                })
                .collect(),
            process: crate::Process::Baseline,
            arithmetic: false,
            precision: 8,
            jfif: None,
            avi1: None,
            adobe_transform: None,
            multi_picture: false,
            private_transform: None,
            differential: false,
            hierarchical: false,
        };
        Layout::of(&frame)
    }

    #[test]
    fn four_two_zero_has_the_sizes_of_annex_a() {
        let layout = layout_of(1920, 1080, &[(2, 2), (1, 1), (1, 1)]);
        assert_eq!((layout.mcus_x, layout.mcus_y), (120, 68));
        let luma = &layout.components[0];
        // The store is padded to whole MCUs: 68 rows of them.
        assert_eq!((luma.width, luma.height, luma.stride, luma.rows), (1920, 1080, 1920, 1088));
        let chroma = &layout.components[1];
        // 540 lines in a store of 68 whole block rows.
        assert_eq!((chroma.width, chroma.height, chroma.stride, chroma.rows), (960, 540, 960, 544));
        assert_eq!((chroma.blocks_x, chroma.blocks_y), (120, 68));
    }

    #[test]
    fn odd_sizes_round_each_component_up_and_pads_to_whole_blocks() {
        let layout = layout_of(17, 9, &[(2, 2), (1, 1), (1, 1)]);
        assert_eq!((layout.mcus_x, layout.mcus_y), (2, 1));
        let luma = &layout.components[0];
        assert_eq!((luma.width, luma.height, luma.stride, luma.rows), (17, 9, 32, 16));
        let chroma = &layout.components[1];
        // ceil(17/2) by ceil(9/2), in a store two blocks wide.
        assert_eq!((chroma.width, chroma.height, chroma.stride, chroma.rows), (9, 5, 16, 8));
        assert_eq!((chroma.blocks_x, chroma.blocks_y), (2, 1));
    }

    #[test]
    fn a_one_line_frame_gives_every_component_one_line() {
        let layout = layout_of(40, 1, &[(2, 2), (1, 1), (1, 1)]);
        assert_eq!(layout.components.iter().map(|c| c.height).collect::<Vec<_>>(), [1, 1, 1]);
        assert_eq!((layout.mcus_x, layout.mcus_y), (3, 1));
        // The vertical factor still shapes the store, two blocks high.
        assert_eq!(layout.components[0].rows, 16);
    }

    #[test]
    fn exotic_factors_follow_the_same_rule() {
        // 4:1:1 and 4:4:0.
        let layout = layout_of(64, 16, &[(4, 1), (1, 1), (1, 1)]);
        assert_eq!(layout.components[1].width, 16);
        assert_eq!(layout.components[1].stride, 16);
        let layout = layout_of(64, 16, &[(1, 2), (1, 1), (1, 1)]);
        assert_eq!(layout.components[1].height, 8);
        assert_eq!((layout.components[1].width, layout.components[1].stride), (64, 64));
        // One component alone: the MCU grid is the block grid.
        let layout = layout_of(9, 9, &[(1, 1)]);
        assert_eq!((layout.mcus_x, layout.mcus_y), (2, 2));
        assert_eq!(layout.components[0].stride, 16);
    }

    #[test]
    fn planes_are_zeroed_stores_with_padded_rows() {
        let layout = layout_of(17, 9, &[(2, 2), (1, 1), (1, 1)]);
        let planes = layout.planes();
        assert_eq!(planes.len(), 3);
        assert_eq!(planes[0].data().len(), 32 * 16);
        assert!(planes.iter().all(|plane| plane.data().iter().all(|&b| b == 0)));
        assert_eq!((planes[0].width(), planes[0].height(), planes[0].stride()), (17, 9, 32));
        assert_eq!(planes[0].to_packed().len(), 17 * 9);
    }

    #[test]
    fn a_data_unit_keeps_the_stride() {
        let layout = layout_of(10, 8, &[(1, 1)]);
        let mut plane = layout.planes().remove(0);
        let samples: [u8; 64] = std::array::from_fn(|i| (i % 8 + 10 * (i / 8)) as u8);
        plane.reconstruct((1, 0), &[0; 64], false, &mut Substitute(|_: &[i32; 64], out: &mut [u8; 64]| *out = samples));
        assert_eq!(&plane.row(0)[..10], &[0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        assert_eq!(plane.row(1)[9], 11);
        assert_eq!(plane.row(7)[9], 71);
        let (data, stride) = plane.into_parts();
        assert_eq!((stride, data.len()), (16, 128));
    }
}
