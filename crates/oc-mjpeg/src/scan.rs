//! The entropy-coded segment and the data units it is made of: T.81 A.1.1
//! (the size of each component), A.2.2 and A.2.3 (the data units an MCU
//! holds), F.2.2 (the decoding of a block) and D.2 (the restart markers).
//!
//! A scan with one component is non-interleaved: its MCU is one data unit
//! and the scan covers `ceil(width / 8) * ceil(height / 8)` of them. A scan
//! with more is interleaved: its MCU holds `Hi * Vi` data units of each
//! component, the frame is `ceil(X / (8 Hmax)) * ceil(Y / (8 Vmax))` MCUs,
//! and the blocks of each component therefore cover a little more than the
//! component when its size is not a multiple of eight. Every component is
//! decoded into a block-aligned store; [`Plane`](crate::Plane) shows the
//! part of it that is the picture.

use crate::bitstream::{BitReader, Segment};
use crate::error::{Error, Result};
use crate::huffman::{self, Numbered, Table};
use crate::marker::{FrameHeader, ScanComponent};
use crate::zigzag::ZIGZAG;

/// The samples of one component: the part that is the picture, in a store
/// with whole 8x8 blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plane {
    width: usize,
    height: usize,
    /// Samples from one row to the next in [`Plane::data`].
    stride: usize,
    data: Vec<u8>,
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

    /// The whole block-aligned store, `stride` bytes per row.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Row `y` of the component.
    ///
    /// # Panics
    /// If there is no such row.
    pub fn row(&self, y: usize) -> &[u8] {
        assert!(y < self.height, "row {y} of a plane of {}", self.height);
        let start = y * self.stride;
        &self.data[start..start + self.width]
    }

    /// The rows of the component, without the padding, one after the
    /// other.
    pub fn to_packed(&self) -> Vec<u8> {
        let mut packed = Vec::with_capacity(self.width * self.height);
        for y in 0..self.height {
            packed.extend_from_slice(self.row(y));
        }
        packed
    }

    /// The store and its stride, for a caller that makes its own plane of
    /// them.
    pub fn into_parts(self) -> (Vec<u8>, usize) {
        (self.data, self.stride)
    }

    /// Two fields as one picture, `top` with the lines 0, 2 and so on. An error
    /// if they differ in width, or do not have so many lines.
    pub(crate) fn weave(top: &Plane, bottom: &Plane, height: usize) -> Result<Plane> {
        let width = top.width;
        if bottom.width != width || top.height < height.div_ceil(2) || bottom.height < height / 2 {
            return Err(Error::Malformed("fields of different sizes"));
        }
        let mut data = Vec::with_capacity(width * height);
        for y in 0..height {
            let field = if y % 2 == 0 { top } else { bottom };
            data.extend_from_slice(field.row(y / 2));
        }
        Ok(Plane { width, height, stride: width, data })
    }

    /// Makes all of it grey.
    pub(crate) fn clear(&mut self) {
        self.data.fill(GREY);
    }

    fn blit(&mut self, x: usize, y: usize, samples: &[u8; 64]) {
        for row in 0..8 {
            let at = (y + row) * self.stride + x;
            self.data[at..at + 8].copy_from_slice(&samples[row * 8..row * 8 + 8]);
        }
    }
}

/// The size of each component and of the MCU grid (T.81 A.1.1, A.2.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    /// MCUs across and down the frame.
    pub mcus_x: usize,
    pub mcus_y: usize,
    pub components: Vec<ComponentLayout>,
}

/// Where a component's data units go.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ComponentLayout {
    pub horizontal: u8,
    pub vertical: u8,
    /// Samples across and rows down, as displayed.
    pub width: usize,
    pub height: usize,
    /// Samples across and rows down in the store, whole blocks.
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
        let mcus_x = width.div_ceil(8 * horizontal_max);
        let mcus_y = height.div_ceil(8 * vertical_max);
        let components = frame
            .components
            .iter()
            .map(|component| {
                let (horizontal, vertical) = (component.horizontal as usize, component.vertical as usize);
                // A.1.1: Xj is ceil(X * Hj / Hmax), and Yj is 1 for every
                // component when the frame has one line.
                let component_width = (width * horizontal).div_ceil(horizontal_max);
                let component_height = if height == 1 {
                    1
                } else {
                    (height * vertical).div_ceil(vertical_max)
                };
                let (blocks_x, blocks_y) = (component_width.div_ceil(8), component_height.div_ceil(8));
                ComponentLayout {
                    horizontal: component.horizontal,
                    vertical: component.vertical,
                    width: component_width,
                    height: component_height,
                    stride: 8 * (mcus_x * horizontal).max(blocks_x),
                    rows: 8 * (mcus_y * vertical).max(blocks_y),
                    blocks_x,
                    blocks_y,
                }
            })
            .collect();
        Layout {
            mcus_x,
            mcus_y,
            components,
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
        self.components
            .iter()
            .map(|component| Plane {
                width: component.width,
                height: component.height,
                stride: component.stride,
                data: vec![0; component.stride * component.rows],
            })
            .collect()
    }
}

/// The tables in force, by number.
#[derive(Clone, Debug)]
pub(crate) struct Tables {
    pub quant: [Option<[u16; 64]>; 4],
    pub dc: Numbered,
    pub ac: Numbered,
}

impl Default for Tables {
    fn default() -> Tables {
        let (dc, ac) = huffman::typical();
        Tables {
            quant: [None; 4],
            dc,
            ac,
        }
    }
}

/// EXTEND (T.81 F.2.2.1, Figure F.12): the magnitude `V` of `s` bits is
/// negative when its first bit is 0, and then by one more than it looks.
#[inline]
fn extend(value: u32, s: u32) -> i32 {
    if value < 1 << (s - 1) {
        value as i32 - ((1 << s) - 1)
    } else {
        value as i32
    }
}

/// Decodes one data unit (F.2.2.1 and F.2.2.2) into dequantized
/// coefficients by natural index. `predictor` is the DC of the data unit
/// coded before this one in the scan, modulo 2^16.
fn decode_block(
    reader: &mut BitReader,
    dc: &Table,
    ac: &Table,
    predictor: &mut i32,
    quant: &[u16; 64],
    coef: &mut [i32; 64],
) -> Result<()> {
    coef.fill(0);
    let category = dc.decode(reader)?.0 as u32;
    // Table F.1: an 8-bit DC difference has at most 11 bits.
    if category > 11 {
        return Err(Error::Malformed("DC magnitude category above 11"));
    }
    let difference = if category == 0 {
        0
    } else {
        extend(reader.receive(category), category)
    };
    *predictor = i16::wrapping_add(*predictor as i16, difference as i16) as i32;
    coef[0] = *predictor * quant[0] as i32;

    let mut k = 1usize;
    while k < 64 {
        let run_size = ac.decode(reader)?.0;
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
        // Table F.2: an 8-bit AC coefficient has at most 10 bits.
        if size > 10 {
            return Err(Error::Malformed("AC magnitude category above 10"));
        }
        k += run;
        if k > 63 {
            return Err(Error::Malformed("AC coefficient index beyond 63"));
        }
        let index = ZIGZAG[k] as usize;
        coef[index] = extend(reader.receive(size), size) * quant[index] as i32;
        k += 1;
    }
    Ok(())
}

/// Decodes one scan into the planes. The segment is the one that follows
/// the scan header; `restart_interval` the one in force, in MCUs. Every
/// data unit comes out of `transform`, which takes its dequantized
/// coefficients by natural index and fills its samples in raster order.
///
/// Where damage is tolerated, decoding goes on at the next restart marker
/// (T.81 D.2): the markers are numbered modulo eight, so the number of the
/// one that is there says how many are missing. What was lost is grey.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_scan(
    scan: &[ScanComponent],
    frame: &FrameHeader,
    layout: &Layout,
    restart_interval: usize,
    tables: &Tables,
    segment: &Segment,
    planes: &mut [Plane],
    transform: &mut impl FnMut(&[i32; 64], &mut [u8; 64]),
    damage: &mut Damage,
) -> Result<()> {
    let mut parts = Vec::with_capacity(scan.len());
    for component in scan {
        let quant = tables.quant[frame.components[component.index].quant_table as usize]
            .as_ref()
            .ok_or(Error::Malformed("component uses a quantization table that is not defined"))?;
        let dc = tables.dc[component.dc_table as usize]
            .as_deref()
            .ok_or(Error::Malformed("scan uses a DC Huffman table that is not defined"))?;
        let ac = tables.ac[component.ac_table as usize]
            .as_deref()
            .ok_or(Error::Malformed("scan uses an AC Huffman table that is not defined"))?;
        let part = ScanPart::new(component.index, &layout.components[component.index], scan.len() > 1);
        parts.push((part, quant, dc, ac));
    }
    let (mcus_x, mcus_y) = layout.scan_grid(scan);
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

    let mut reader = BitReader::new(&segment.bytes);
    let mut coef = [0i32; 64];
    let mut samples = [0u8; 64];
    let mut markers = &segment.restarts[..];
    let mut first = 0usize;
    // D.2: the first restart marker is RST0, and they count on from there.
    let mut expected = 0u8;
    loop {
        let end = mcus.min(first.saturating_add(interval));
        let limit = match markers.first() {
            Some(&(marker_at, _)) if restart_interval != 0 => marker_at,
            _ => segment.bytes.len() * 8,
        };
        let mut predictors = [0i32; 4];
        let mut decode_mcu = |mcu: usize| -> Result<()> {
            let (mcu_x, mcu_y) = (mcu % mcus_x, mcu / mcus_x);
            for (n, (part, quant, dc, ac)) in parts.iter().enumerate() {
                for (x, y) in part.blocks(mcu_x, mcu_y) {
                    decode_block(&mut reader, dc, ac, &mut predictors[n], quant, &mut coef)?;
                    if reader.position() > limit {
                        return Err(Error::Truncated(if limit == segment.bytes.len() * 8 {
                            "entropy-coded segment"
                        } else {
                            "entropy-coded segment before a restart marker"
                        }));
                    }
                    transform(&coef, &mut samples);
                    planes[part.index].blit(x * 8, y * 8, &samples);
                }
            }
            Ok(())
        };
        let failed = (first..end).find_map(|mcu| decode_mcu(mcu).err().map(|error| (mcu, error)));
        let mut lost = end..end;
        if let Some((mcu, error)) = failed {
            damage.note(error)?;
            lost.start = mcu;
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
        for (part, ..) in &parts {
            for mcu in lost.clone() {
                for (x, y) in part.blocks(mcu % mcus_x, mcu / mcus_x) {
                    planes[part.index].blit(x * 8, y * 8, &[GREY; 64]);
                }
            }
        }
        if first == mcus {
            return Ok(());
        }
        expected = (expected + missing as u8 + 1) & 7;
        if let Some((&(marker_at, _), after)) = markers.split_first() {
            reader.set_position(marker_at);
            markers = after;
        }
    }
}

/// The sample of a data unit without coefficients (the level shift of T.81
/// A.3.1).
pub(crate) const GREY: u8 = 128;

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
struct ScanPart {
    index: usize,
    across: usize,
    down: usize,
}

impl ScanPart {
    fn new(index: usize, component: &ComponentLayout, interleaved: bool) -> ScanPart {
        let (across, down) = match interleaved {
            true => (component.horizontal as usize, component.vertical as usize),
            false => (1, 1),
        };
        ScanPart { index, across, down }
    }

    /// Column and row of each, in the order they are coded in.
    #[inline]
    fn blocks(&self, mcu_x: usize, mcu_y: usize) -> impl Iterator<Item = (usize, usize)> {
        let (across, down) = (self.across, self.down);
        (0..down).flat_map(move |y| (0..across).map(move |x| (mcu_x * across + x, mcu_y * down + y)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            precision: 8,
            jfif: None,
            avi1: None,
            adobe_transform: None,
            multi_picture: false,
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
    fn plane_blit_keeps_the_stride() {
        let mut plane = Plane { width: 10, height: 8, stride: 16, data: vec![0; 16 * 8] };
        let samples: [u8; 64] = std::array::from_fn(|i| (i % 8 + 10 * (i / 8)) as u8);
        plane.blit(8, 0, &samples);
        assert_eq!(&plane.row(0)[..10], &[0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        assert_eq!(plane.row(1)[9], 11);
        assert_eq!(plane.row(7)[9], 71);
        let (data, stride) = plane.into_parts();
        assert_eq!((stride, data.len()), (16, 128));
    }
}
