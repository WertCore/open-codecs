//! Markers and their segments: ITU-T T.81 B.2 (the frame and scan headers,
//! the tables) and Annex B (the marker codes).
//!
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::huffman::{Numbered, Table};
use crate::zigzag::ZIGZAG;

/// Marker codes (T.81 Annex B, Table B.1).
pub(crate) mod code {
    pub const SOI: u8 = 0xD8;
    pub const EOI: u8 = 0xD9;
    pub const SOS: u8 = 0xDA;
    pub const DQT: u8 = 0xDB;
    pub const DHT: u8 = 0xC4;
    pub const DRI: u8 = 0xDD;
    pub const DNL: u8 = 0xDC;
    pub const DAC: u8 = 0xCC;
    pub const DHP: u8 = 0xDE;
    pub const EXP: u8 = 0xDF;
    pub const COM: u8 = 0xFE;
    pub const APP0: u8 = 0xE0;
    pub const APP14: u8 = 0xEE;
    pub const SOF0: u8 = 0xC0;
    pub const SOF1: u8 = 0xC1;
    pub const SOF2: u8 = 0xC2;
    pub const SOF3: u8 = 0xC3;
    /// The ones with arithmetic coding are so much further.
    pub const ARITHMETIC: u8 = 8;
    /// And those of differential frames.
    pub const DIFFERENTIAL: u8 = 4;
    pub const SOF55: u8 = 0xF7;
    pub const LSE: u8 = 0xF8;
}

/// The coding process of a frame (T.81 Table B.2: the SOF markers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Process {
    /// Baseline sequential DCT (SOF0).
    Baseline,
    /// Extended sequential DCT (SOF1, and SOF9 with arithmetic coding).
    ExtendedSequential,
    /// Progressive DCT (SOF2 and SOF10).
    Progressive,
    /// Lossless (SOF3, and SOF11 with arithmetic coding).
    Lossless,
    /// JPEG-LS (ITU-T T.87, SOF55), lossless or nearly so.
    JpegLs,
}

impl Process {
    /// The name of the SOF marker, which also depends on the entropy coding.
    pub fn marker(self, arithmetic: bool) -> &'static str {
        match (self, arithmetic) {
            (Process::Baseline, _) => "SOF0",
            (Process::ExtendedSequential, false) => "SOF1",
            (Process::Progressive, false) => "SOF2",
            (Process::Lossless, false) => "SOF3",
            (Process::Lossless, true) => "SOF11",
            (Process::ExtendedSequential, true) => "SOF9",
            (Process::Progressive, true) => "SOF10",
            (Process::JpegLs, _) => "SOF55",
        }
    }
}

/// One component of a frame (T.81 B.2.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Component {
    /// `Ci`, the identifier the scan headers name it by.
    pub id: u8,
    /// `Hi`, the horizontal sampling factor, 1 to 4.
    pub horizontal: u8,
    /// `Vi`, the vertical sampling factor, 1 to 4.
    pub vertical: u8,
    /// `Tqi`, the quantization table the component uses.
    pub quant_table: u8,
}

/// The JFIF APP0 segment (ISO/IEC 10918-5): the version and the aspect
/// ratio or pixel density of the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Jfif {
    /// Major and minor version, usually (1, 1).
    pub version: (u8, u8),
    /// 0: no unit (square pixels), 1: dots per inch, 2: dots per cm.
    pub units: u8,
    /// Horizontal pixel density, in those units (1 for square pixels).
    pub x_density: u16,
    /// Vertical pixel density, in those units.
    pub y_density: u16,
}

/// Which field of an interlaced pair the image holds, from the polarity in
/// the AVI1 APP0 segment that AVI streams carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    /// A whole frame.
    Frame,
    /// The first field, half the height: the odd lines, counted from 1.
    Odd,
    /// The second field, half the height: the even lines.
    Even,
}

/// The AVI1 APP0 segment (OpenDML AVI File Format Extensions 1.02, chapter
/// 7), which says whether the image is a field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Avi1 {
    /// The whole frame, or which field of one.
    pub field: Field,
    /// Bytes of the field from its start of image marker, with and without
    /// the padding after its end of image marker. `None` where the segment
    /// states none, as before OpenDML.
    pub field_size: Option<(u32, u32)>,
}

/// The frame header (T.81 B.2.2) and what the application segments before
/// it said.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    /// The process the frame is coded with.
    pub process: Process,
    /// Arithmetic instead of Huffman coding.
    pub arithmetic: bool,
    /// `P`, bits per sample.
    pub precision: u8,
    /// `Y`, in lines. Zero if a DNL segment after the first scan has it.
    pub height: u32,
    /// `X`, in samples per line.
    pub width: u32,
    /// The components, in the order of the frame header.
    pub components: Vec<Component>,
    /// The JFIF segment before the header, when there was one.
    pub jfif: Option<Jfif>,
    /// The AVI1 segment before the header, when there was one.
    pub avi1: Option<Avi1>,
    /// The transform of the Adobe APP14 segment, when there is one: 0 for
    /// CMYK or RGB, 1 for YCbCr, 2 for YCCK.
    pub adobe_transform: Option<u8>,
    /// There is an index of several images in the file (CIPA DC-007).
    pub multi_picture: bool,
    /// The colour transform that Pegasus (LJIF segment) or HP (`mrfx`) put
    /// before lossless coding, when they say so: 1 for none.
    pub private_transform: Option<u32>,
    /// The samples are differences from those of the frame before (SOF5 to SOF7
    /// and SOF13 to SOF15, Annex J).
    pub differential: bool,
    /// The image is a sequence of frames (Annex J), and this describes the whole.
    pub hierarchical: bool,
}

/// A component of a scan (T.81 B.2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScanComponent {
    /// Where the component is in [`FrameHeader::components`].
    pub index: usize,
    /// `Tdj`, the DC Huffman table, or `Tmi`, the mapping table of JPEG-LS.
    pub dc_table: u8,
    /// `Taj`, the AC Huffman table.
    pub ac_table: u8,
}

/// A scan header (T.81 B.2.3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ScanHeader {
    pub components: Vec<ScanComponent>,
    /// `Ss` and `Se`: the coefficients that the scan has. The first is the
    /// predictor in a lossless scan. In JPEG-LS these are `NEAR` and `ILV`.
    pub band: (usize, usize),
    /// `Ah` and `Al`: the bit positions of successive approximation. The second
    /// is the point transform in a lossless scan.
    pub approximation: (u8, u8),
}

/// Reads a frame's markers in order.
pub(crate) struct Reader<'a> {
    pub data: &'a [u8],
    /// Offset of the next byte.
    pub pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8], pos: usize) -> Reader<'a> {
        Reader { data, pos }
    }

    /// Whether anything is left to read.
    pub fn ended(&self) -> bool {
        self.pos >= self.data.len()
    }

    /// The code of the next marker. Fill bytes before it are skipped (T.81
    /// B.1.1.2), and so is anything that is none: some devices leave bytes
    /// between segments. The position moves past the code.
    pub fn next_marker(&mut self) -> Result<u8> {
        let mut at = self.pos;
        while let Some(run) = self.data[at..].iter().position(|&byte| byte == 0xFF) {
            at += run + 1;
            match self.data.get(at) {
                // The next round looks at it again, as the start of a marker.
                Some(0xFF) => {}
                Some(0x00) => at += 1,
                Some(&marker) => {
                    self.pos = at + 1;
                    return Ok(marker);
                }
                None => break,
            }
        }
        self.pos = self.data.len();
        Err(Error::Truncated("marker"))
    }

    /// The payload of the segment that follows its marker: everything
    /// after the two-byte length up to where that length ends (T.81
    /// B.1.1.4). The position moves past the segment.
    pub fn segment(&mut self) -> Result<&'a [u8]> {
        let length = self
            .data
            .get(self.pos..self.pos + 2)
            .ok_or(Error::Truncated("segment length"))?;
        let length = u16::from_be_bytes([length[0], length[1]]) as usize;
        if length < 2 {
            return Err(Error::Malformed("segment length below 2"));
        }
        let end = self.pos + length;
        let payload = self
            .data
            .get(self.pos + 2..end)
            .ok_or(Error::Truncated("segment"))?;
        self.pos = end;
        Ok(payload)
    }
}

/// T.81 B.2.4.1: the quantization tables of a DQT segment, each in zig-zag
/// order, stored by natural index.
pub(crate) fn read_quant_tables(
    segment: &[u8],
    tables: &mut [Option<[u16; 64]>; 4],
) -> Result<()> {
    let mut at = 0;
    while at < segment.len() {
        let precision = segment[at] >> 4;
        let destination = (segment[at] & 15) as usize;
        if precision > 1 {
            return Err(Error::Malformed("quantization table precision above 1"));
        }
        if destination > 3 {
            return Err(Error::Malformed("quantization table number above 3"));
        }
        let size = if precision == 1 { 2 } else { 1 };
        let values = segment
            .get(at + 1..at + 1 + 64 * size)
            .ok_or(Error::Truncated("quantization table"))?;
        let mut table = [0u16; 64];
        for (value, &index) in values.chunks_exact(size).zip(&ZIGZAG) {
            table[index as usize] = value.iter().fold(0, |value, &byte| value << 8 | u16::from(byte));
        }
        tables[destination] = Some(table);
        at += 1 + 64 * size;
    }
    Ok(())
}

/// T.81 B.2.4.2: the Huffman tables of a DHT segment.
pub(crate) fn read_huffman_tables(
    segment: &[u8],
    dc: &mut Numbered,
    ac: &mut Numbered,
) -> Result<()> {
    let mut at = 0;
    while at < segment.len() {
        let class = segment[at] >> 4;
        let destination = (segment[at] & 15) as usize;
        if class > 1 {
            return Err(Error::Malformed("Huffman table class above 1"));
        }
        if destination > 3 {
            return Err(Error::Malformed("Huffman table number above 3"));
        }
        let mut counts = [0u8; 16];
        counts
            .copy_from_slice(segment.get(at + 1..at + 17).ok_or(Error::Truncated("Huffman table"))?);
        let count: usize = counts.iter().map(|&c| c as usize).sum();
        let symbols = segment
            .get(at + 17..at + 17 + count)
            .ok_or(Error::Truncated("Huffman table symbols"))?;
        let slot = if class == 0 {
            &mut dc[destination]
        } else {
            &mut ac[destination]
        };
        *slot = Some(Arc::new(Table::new(&counts, symbols)?));
        at += 17 + count;
    }
    Ok(())
}

/// T.81 B.2.4.3: the conditioning of arithmetic coding in a DAC segment.
pub(crate) fn read_conditioning(segment: &[u8], dc: &mut [(u8, u8); 4], ac: &mut [u8; 4]) -> Result<()> {
    for pair in segment.chunks(2) {
        let &[number, value] = pair else {
            return Err(Error::Truncated("arithmetic conditioning"));
        };
        let (class, destination) = (number >> 4, (number & 15) as usize);
        if class > 1 || destination > 3 {
            return Err(Error::Malformed("arithmetic conditioning table of no such class or number"));
        }
        if class == 0 {
            let (lower, upper) = (value & 15, value >> 4);
            if lower > upper {
                return Err(Error::Malformed("arithmetic conditioning bounds the wrong way round"));
            }
            dc[destination] = (lower, upper);
        } else {
            if !(1..=63).contains(&value) {
                return Err(Error::Malformed("arithmetic conditioning index is not 1 to 63"));
            }
            ac[destination] = value;
        }
    }
    Ok(())
}

/// T.81 B.2.5: the number of lines in a DNL segment.
pub(crate) fn read_number_of_lines(segment: &[u8]) -> Result<u32> {
    match read_number(segment) {
        Some(0) => Err(Error::Malformed("number of lines is zero")),
        Some(lines) => Ok(lines),
        None => Err(Error::Malformed("number of lines is not two to four bytes")),
    }
}

/// A segment that is a number. T.87 C.2.5 and C.2.6 allow more than two bytes.
fn read_number(segment: &[u8]) -> Option<u32> {
    let bytes = (2..=4).contains(&segment.len()).then_some(segment)?;
    Some(bytes.iter().fold(0, |value, &byte| value << 8 | u32::from(byte)))
}

/// T.81 B.2.2: the frame header. The process is the SOF marker's. The DHP
/// segment (B.3.2) has the same form, and says nothing of it.
pub(crate) fn read_frame_header(marker: u8, segment: &[u8]) -> Result<FrameHeader> {
    let arithmetic = marker > code::ARITHMETIC + code::SOF0 && marker != code::SOF55;
    let differential = matches!(marker, 0xC5..=0xC7 | 0xCD..=0xCF);
    let hierarchical = marker == code::DHP;
    let marker = if differential { marker - code::DIFFERENTIAL } else { marker };
    let arithmetic = arithmetic && !hierarchical;
    let process = match marker - if arithmetic { code::ARITHMETIC } else { 0 } {
        code::SOF0 => Process::Baseline,
        code::SOF1 => Process::ExtendedSequential,
        code::SOF2 => Process::Progressive,
        code::SOF3 => Process::Lossless,
        code::SOF55 => Process::JpegLs,
        code::DHP => Process::Lossless,
        _ => return Err(Error::Malformed("frame header without a SOF marker")),
    };
    let head = segment.get(..6).ok_or(Error::Truncated("frame header"))?;
    let precision = head[0];
    let height = u16::from_be_bytes([head[1], head[2]]) as u32;
    let width = u16::from_be_bytes([head[3], head[4]]) as u32;
    let count = head[5];
    match (process, precision) {
        (Process::Lossless | Process::JpegLs, 2..=16) | (_, 8) => {}
        (Process::Lossless | Process::JpegLs, _) => return Err(Error::Malformed("sample precision is not 2 to 16")),
        (Process::ExtendedSequential | Process::Progressive, 12) => {}
        (Process::Baseline, 12) => return Err(Error::Malformed("baseline frame of 12-bit samples")),
        _ => return Err(Error::Malformed("sample precision is neither 8 nor 12")),
    }
    // An LSE segment can have it.
    if width == 0 && process != Process::JpegLs {
        return Err(Error::Malformed("frame width is zero"));
    }
    if count == 0 {
        return Err(Error::Malformed("frame has 0 components"));
    }
    // Table B.2.
    if count > 4 && process == Process::Progressive {
        return Err(Error::Malformed("progressive frame has more than 4 components"));
    }
    let mut components = Vec::with_capacity(count as usize);
    for n in 0..count as usize {
        let fields = segment
            .get(6 + n * 3..9 + n * 3)
            .ok_or(Error::Truncated("frame component"))?;
        let (horizontal, vertical) = (fields[1] >> 4, fields[1] & 15);
        if horizontal == 0 || horizontal > 4 || vertical == 0 || vertical > 4 {
            return Err(Error::Malformed("component sampling factor is not 1 to 4"));
        }
        if fields[2] > 3 {
            return Err(Error::Malformed("component names quantization table above 3"));
        }
        let component = Component {
            id: fields[0],
            horizontal,
            vertical,
            quant_table: fields[2],
        };
        if components.iter().any(|other: &Component| other.id == component.id) {
            return Err(Error::Malformed("frame names a component twice"));
        }
        components.push(component);
    }
    Ok(FrameHeader {
        process,
        arithmetic,
        precision,
        height,
        width,
        components,
        jfif: None,
        avi1: None,
        adobe_transform: None,
        multi_picture: false,
        private_transform: None,
        differential,
        hierarchical,
    })
}

/// T.81 B.2.3: the scan header. The frame is the one the scan belongs to.
pub(crate) fn read_scan_header(segment: &[u8], frame: &FrameHeader) -> Result<ScanHeader> {
    let count = *segment.first().ok_or(Error::Truncated("scan header"))? as usize;
    if count == 0 || count > frame.components.len().min(4) {
        return Err(Error::Malformed("scan has 0 components, or more than 4 or than the frame"));
    }
    let mut components = Vec::with_capacity(count);
    for n in 0..count {
        let fields = segment
            .get(1 + n * 2..3 + n * 2)
            .ok_or(Error::Truncated("scan component"))?;
        let index = frame
            .components
            .iter()
            .position(|component| component.id == fields[0])
            .ok_or(Error::Malformed("scan names a component the frame does not have"))?;
        if components.iter().any(|other: &ScanComponent| other.index == index) {
            return Err(Error::Malformed("scan names a component twice"));
        }
        let (dc_table, ac_table) = match frame.process {
            Process::JpegLs => (fields[1], 0),
            _ => (fields[1] >> 4, fields[1] & 15),
        };
        if frame.process != Process::JpegLs && (dc_table > 3 || ac_table > 3) {
            return Err(Error::Malformed("scan names Huffman table above 3"));
        }
        components.push(ScanComponent {
            index,
            dc_table,
            ac_table,
        });
    }
    // Ss, Se, Ah and Al follow. Sequential DCT has one value for each (B.2.3)
    // and no use for them, and not every camera writes those.
    let &[first, last, approximation] = segment
        .get(1 + count * 2..4 + count * 2)
        .ok_or(Error::Truncated("scan header"))?
    else {
        unreachable!("three bytes");
    };
    Ok(ScanHeader {
        components,
        band: (first.into(), last.into()),
        approximation: (approximation >> 4, approximation & 15),
    })
}

/// T.81 B.2.4.4: the restart interval, in MCUs.
pub(crate) fn read_restart_interval(segment: &[u8]) -> Result<u32> {
    read_number(segment).ok_or(Error::Malformed("restart interval segment is not two to four bytes"))
}

/// Records an application segment, `marker` being its APPn code: JFIF and
/// AVI1 in APP0, Adobe in APP14. Any other application segment is skipped.
pub(crate) fn read_application_segment(
    marker: u8,
    segment: &[u8],
    frame: &mut FrameHeader,
) {
    match (marker, segment) {
        (code::APP0, segment) if segment.starts_with(b"JFIF\0") && segment.len() >= 14 => {
            // Identifier, version, units, two densities, thumbnail size.
            frame.jfif = Some(Jfif {
                version: (segment[5], segment[6]),
                units: segment[7],
                x_density: u16::from_be_bytes([segment[8], segment[9]]),
                y_density: u16::from_be_bytes([segment[10], segment[11]]),
            });
        }
        (code::APP0, [b'A', b'V', b'I', b'1', polarity, rest @ ..]) => {
            let field = match polarity {
                1 => Field::Odd,
                2 => Field::Even,
                _ => Field::Frame,
            };
            // A reserved byte comes before the sizes. Older writers have
            // seven bytes of zero here.
            let field_size = match rest {
                [_, a, b, c, d, e, f, g, h, ..] => Some((
                    u32::from_be_bytes([*a, *b, *c, *d]),
                    u32::from_be_bytes([*e, *f, *g, *h]),
                )),
                _ => None,
            };
            frame.avi1 = Some(Avi1 {
                field,
                field_size: field_size.filter(|&sizes| sizes != (0, 0)),
            });
        }
        // The CIPA multi-picture format: a still, and the images after it are
        // other views or sizes of it.
        (0xE2, segment) if segment.starts_with(b"MPF\0") => frame.multi_picture = true,
        (code::APP0, [b'L', b'J', b'I', b'F', 0, _, _, _, _, a, b, c, d, ..]) => {
            frame.private_transform = Some(u32::from_be_bytes([*a, *b, *c, *d]));
        }
        (0xE8, [b'm', b'r', b'f', b'x', transform, ..]) => {
            frame.private_transform = Some(1 + u32::from(*transform));
        }
        (code::APP14, segment) if segment.starts_with(b"Adobe") && segment.len() >= 12 => {
            // Identifier, version, two flag words, then the transform.
            frame.adobe_transform = Some(segment[11]);
        }
        _ => {}
    }
}

/// The name of a feature a marker announces that this decoder does not
/// implement, or `None` for a marker that carries nothing to decode.
pub(crate) fn marker_feature(marker: u8) -> Option<&'static str> {
    match marker {
        0x01 | code::COM => None,                         // TEM, comment
        0xC8 => Some("JPEG extension marker JPG"),
        0xF0..=0xFD => Some("JPEG extension marker JPGn"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn be16(value: u16) -> [u8; 2] {
        value.to_be_bytes()
    }

    fn frame_segment(precision: u8, width: u16, height: u16, components: &[[u8; 3]]) -> Vec<u8> {
        let mut segment = vec![precision];
        segment.extend(be16(height));
        segment.extend(be16(width));
        segment.push(components.len() as u8);
        for component in components {
            segment.extend_from_slice(component);
        }
        segment
    }

    fn at_start(data: &[u8]) -> Reader<'_> {
        Reader::new(data, 0)
    }

    #[test]
    fn markers_are_found_after_fill_bytes_and_segueded() {
        // FF FF FF C0 00 03 xx | FF D9
        let data = [0xFF, 0xFF, 0xFF, 0xC0, 0x00, 0x03, 0x7F, 0xFF, 0xD9];
        let mut reader = at_start(&data);
        assert_eq!(reader.next_marker().unwrap(), 0xC0);
        assert_eq!(reader.segment().unwrap(), &[0x7F]);
        assert_eq!(reader.next_marker().unwrap(), code::EOI);
        assert_eq!(reader.ended(), true);
        assert_eq!(reader.next_marker(), Err(Error::Truncated("marker")));
    }

    #[test]
    fn anything_but_a_marker_where_one_belongs_is_skipped() {
        let mut reader = at_start(&[0x00, 0x00]);
        assert_eq!(reader.next_marker(), Err(Error::Truncated("marker")));
        let mut reader = at_start(&[0xFF, 0x00]);
        assert_eq!(reader.next_marker(), Err(Error::Truncated("marker")));
        let mut reader = at_start(&[0x12, 0xFF, 0x00, 0xFF, 0xFF, 0xD9, 0x34]);
        assert_eq!((reader.next_marker(), reader.pos), (Ok(code::EOI), 6));
        let mut reader = at_start(&[0xFF]);
        assert_eq!(reader.next_marker(), Err(Error::Truncated("marker")));
        // A segment whose length runs past the data, or below two.
        let mut reader = at_start(&[0x00, 0x10, 0x00]);
        assert_eq!(reader.segment(), Err(Error::Truncated("segment")));
        let mut reader = at_start(&[0x00, 0x01]);
        assert_eq!(reader.segment(), Err(Error::Malformed("segment length below 2")));
    }

    #[test]
    fn quantization_tables_are_stored_by_natural_index() {
        let mut segment = Vec::new();
        segment.push(0x01); // 8-bit, table 1
        segment.extend((0..64).map(|k| ZIGZAG[k] + 1));
        segment.push(0x10); // 16-bit, table 0
        segment.extend((0..64).flat_map(|k| (u16::from(ZIGZAG[k]) * 1000).to_be_bytes()));
        let mut tables = [None; 4];
        read_quant_tables(&segment[..65], &mut tables).unwrap();
        let table = tables[1].unwrap();
        for k in 0..64 {
            assert_eq!(table[k], k as u16 + 1);
        }
        read_quant_tables(&segment, &mut tables).unwrap();
        assert_eq!(tables[0].unwrap(), std::array::from_fn(|k| k as u16 * 1000));
        assert_eq!(read_quant_tables(&segment[65..190], &mut tables), Err(Error::Truncated("quantization table")));
        assert_eq!(read_quant_tables(&[0x00, 1], &mut tables), Err(Error::Truncated("quantization table")));
        // 8-bit precision above one, and a table number above three.
        let invalid = |head: u8| {
            let mut segment = vec![head];
            segment.extend([0u8; 64]);
            segment
        };
        assert_eq!(
            read_quant_tables(&invalid(0x24), &mut tables),
            Err(Error::Malformed("quantization table precision above 1"))
        );
        assert_eq!(
            read_quant_tables(&invalid(0x04), &mut tables),
            Err(Error::Malformed("quantization table number above 3"))
        );
    }

    #[test]
    fn huffman_tables_are_placed_by_class_and_number() {
        let mut segment = Vec::new();
        segment.push(0x02); // DC, table 2
        segment.extend([0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]);
        segment.extend(0..12u8);
        segment.push(0x11); // AC, table 1
        segment.extend([0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d]);
        segment.extend((0..162u16).map(|i| i as u8));
        let (mut dc, mut ac): (Numbered, Numbered) = Default::default();
        read_huffman_tables(&segment, &mut dc, &mut ac).unwrap();
        assert!(dc[2].is_some() && dc[0..2].iter().all(Option::is_none));
        assert!(ac[1].is_some() && ac[0].is_none() && ac[2..].iter().all(Option::is_none));
        assert_eq!(read_huffman_tables(&segment[..19], &mut dc, &mut ac), Err(Error::Truncated("Huffman table symbols")));
        assert_eq!(read_huffman_tables(&[0x20, 0, 0], &mut dc, &mut ac), Err(Error::Malformed("Huffman table class above 1")));
        assert_eq!(read_huffman_tables(&[0x04, 0, 1, 1], &mut dc, &mut ac), Err(Error::Malformed("Huffman table number above 3")));
    }

    #[test]
    fn frame_headers_name_the_process() {
        let components = [[1, 0x22, 0], [2, 0x11, 1], [3, 0x11, 1]];
        let segment = frame_segment(8, 640, 480, &components);
        let header = read_frame_header(code::SOF0, &segment).unwrap();
        assert_eq!(
            (header.process, header.width, header.height, header.components.len()),
            (Process::Baseline, 640, 480, 3)
        );
        assert_eq!(header.components[0].horizontal, 2);
        assert_eq!(header.components[0].vertical, 2);
        assert_eq!(header.components[2].quant_table, 1);
        assert_eq!(read_frame_header(0xC1, &segment).unwrap().process, Process::ExtendedSequential);

        for (marker, process, arithmetic, name) in [
            (0xC2, Process::Progressive, false, "SOF2"),
            (0xC3, Process::Lossless, false, "SOF3"),
            (0xC9, Process::ExtendedSequential, true, "SOF9"),
            (0xCA, Process::Progressive, true, "SOF10"),
            (0xCB, Process::Lossless, true, "SOF11"),
            (0xF7, Process::JpegLs, false, "SOF55"),
        ] {
            let header = read_frame_header(marker, &segment).unwrap();
            assert_eq!((header.process, header.arithmetic), (process, arithmetic));
            assert_eq!(process.marker(arithmetic), name);
        }
        for (marker, process, arithmetic) in [
            (0xC5, Process::ExtendedSequential, false),
            (0xC6, Process::Progressive, false),
            (0xC7, Process::Lossless, false),
            (0xCD, Process::ExtendedSequential, true),
            (0xCE, Process::Progressive, true),
            (0xCF, Process::Lossless, true),
        ] {
            let header = read_frame_header(marker, &segment).unwrap();
            assert_eq!((header.process, header.arithmetic, header.differential), (process, arithmetic, true));
        }
        // Precisions, by process.
        let ok = |marker, precision| read_frame_header(marker, &frame_segment(precision, 16, 16, &components)).is_ok();
        assert_eq!([0xC0, 0xC1, 0xC2, 0xC9, 0xCA, 0xC3].map(|marker| ok(marker, 12)), [false, true, true, true, true, true]);
        assert!(ok(0xC3, 2) && ok(0xC3, 16) && !ok(0xC3, 1) && !ok(0xC3, 17) && !ok(0xC1, 10));
        // The height can come later, and there can be four components.
        assert_eq!(read_frame_header(0xC0, &frame_segment(8, 16, 0, &components)).unwrap().height, 0);
        let four = [[1, 0x11, 0], [2, 0x11, 0], [3, 0x11, 0], [4, 0x11, 0]];
        assert_eq!(read_frame_header(0xC0, &frame_segment(8, 16, 16, &four)).unwrap().components.len(), 4);
    }

    #[test]
    fn arithmetic_conditioning_has_bounds() {
        let (mut dc, mut ac) = ([(0, 1); 4], [5; 4]);
        read_conditioning(&[0x01, 0x42, 0x13, 63], &mut dc, &mut ac).unwrap();
        assert_eq!((dc, ac), ([(0, 1), (2, 4), (0, 1), (0, 1)], [5, 5, 5, 63]));
        for wrong in [&[0x00, 0x12][..], &[0x10, 0], &[0x10, 64], &[0x04, 0x10], &[0x20, 0x10], &[0x00]] {
            assert!(read_conditioning(wrong, &mut dc, &mut ac).is_err(), "{wrong:x?}");
        }
        assert_eq!(read_number_of_lines(&[1, 2]), Ok(258));
        assert!(read_number_of_lines(&[0, 0]).is_err() && read_number_of_lines(&[1]).is_err());
    }

    #[test]
    fn frame_headers_that_break_the_spec_are_malformed() {
        let malformed: [(Vec<u8>, &str); 8] = [
            (frame_segment(8, 0, 16, &[[1, 0x11, 0]]), "frame width is zero"),
            (frame_segment(8, 16, 16, &[]), "frame has 0 components"),
            (frame_segment(8, 16, 16, &[[1, 0x01, 0]]), "component sampling factor is not 1 to 4"),
            (frame_segment(8, 16, 16, &[[1, 0x10, 0]]), "component sampling factor is not 1 to 4"),
            (frame_segment(8, 16, 16, &[[1, 0x50, 0]]), "component sampling factor is not 1 to 4"),
            (frame_segment(8, 16, 16, &[[1, 0x11, 4]]), "component names quantization table above 3"),
            (frame_segment(8, 16, 16, &[[1, 0x11, 0], [1, 0x11, 1]]), "frame names a component twice"),
            (frame_segment(8, 16, 16, &[[1, 0x11, 0], [2, 0x11, 0], [1, 0x11, 1]]), "frame names a component twice"),
        ];
        for (segment, why) in malformed {
            assert_eq!(read_frame_header(code::SOF0, &segment), Err(Error::Malformed(why)));
        }
        let five: Vec<_> = (0..5).map(|id| [id, 0x11, 0]).collect();
        let five = frame_segment(8, 16, 16, &five);
        assert_eq!(read_frame_header(code::SOF0, &five).unwrap().components.len(), 5);
        let error = Error::Malformed("progressive frame has more than 4 components");
        assert_eq!(read_frame_header(code::SOF2, &five), Err(error));
        let segment = frame_segment(8, 16, 16, &[[1, 0x11, 0]]);
        // A segment that ends before the header or a component is complete.
        assert_eq!(read_frame_header(code::SOF0, &segment[..5]), Err(Error::Truncated("frame header")));
        assert_eq!(read_frame_header(code::SOF0, &segment[..8]), Err(Error::Truncated("frame component")));
        // A header longer than what its component count accounts for says no
        // more than one of the right length.
        let mut long = segment.clone();
        long.push(0);
        assert_eq!(read_frame_header(code::SOF0, &long), read_frame_header(code::SOF0, &segment));
        assert_eq!(read_frame_header(0xC8, &segment), Err(Error::Malformed("frame header without a SOF marker")));
        assert_eq!(
            read_frame_header(code::SOF0, &frame_segment(12, 16, 16, &[[1, 0x11, 0]])),
            Err(Error::Malformed("baseline frame of 12-bit samples"))
        );
        assert_eq!(
            read_frame_header(code::SOF0, &frame_segment(10, 16, 16, &[[1, 0x11, 0]])),
            Err(Error::Malformed("sample precision is neither 8 nor 12"))
        );
        assert_eq!(
            read_frame_header(code::SOF1, &frame_segment(16, 16, 16, &[[1, 0x11, 0]])),
            Err(Error::Malformed("sample precision is neither 8 nor 12"))
        );
    }

    #[test]
    fn scan_headers_name_frame_components_once() {
        let components = [[1, 0x22, 0], [2, 0x11, 1], [3, 0x11, 1]];
        let frame = read_frame_header(code::SOF0, &frame_segment(8, 16, 16, &components)).unwrap();
        let segment = [3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0];
        let scan = read_scan_header(&segment, &frame).unwrap();
        assert_eq!((scan.band, scan.approximation), ((0, 63), (0, 0)));
        assert_eq!(
            scan.components,
            vec![
                ScanComponent { index: 0, dc_table: 0, ac_table: 0 },
                ScanComponent { index: 1, dc_table: 1, ac_table: 1 },
                ScanComponent { index: 2, dc_table: 1, ac_table: 1 },
            ]
        );
        let one = [1, 3, 0x01, 0, 63, 0];
        assert_eq!(read_scan_header(&one, &frame).unwrap().components, vec![ScanComponent { index: 2, dc_table: 0, ac_table: 1 }]);

        let malformed: [(&[u8], &str); 5] = [
            (&[0, 0, 63, 0], "scan has 0 components, or more than 4 or than the frame"),
            (&[4, 1, 0, 2, 0, 3, 0, 1, 0, 0, 63, 0], "scan has 0 components, or more than 4 or than the frame"),
            (&[1, 9, 0, 0, 63, 0], "scan names a component the frame does not have"),
            (&[2, 1, 0, 1, 0, 0, 63, 0], "scan names a component twice"),
            (&[1, 1, 0x44, 0, 63, 0], "scan names Huffman table above 3"),
        ];
        for (segment, why) in malformed {
            assert_eq!(read_scan_header(segment, &frame), Err(Error::Malformed(why)));
        }
        let scan = read_scan_header(&[1, 1, 0, 1, 5, 0x21], &frame).unwrap();
        assert_eq!((scan.band, scan.approximation), ((1, 5), (2, 1)));
        assert_eq!(read_scan_header(&[], &frame), Err(Error::Truncated("scan header")));
        assert_eq!(read_scan_header(&[1, 1, 0, 0, 63], &frame), Err(Error::Truncated("scan header")));
        assert_eq!(read_scan_header(&[1, 1], &frame), Err(Error::Truncated("scan component")));
    }

    #[test]
    fn restart_interval_is_sixteen_bits() {
        assert_eq!(read_restart_interval(&[0x01, 0x00]).unwrap(), 256);
        assert_eq!(read_restart_interval(&[0x01]), Err(Error::Malformed("restart interval segment is not two to four bytes")));
    }

    #[test]
    fn application_segments_are_understood_or_skipped() {
        let mut frame = read_frame_header(code::SOF0, &frame_segment(8, 16, 16, &[[1, 0x11, 0]])).unwrap();
        let jfif = b"JFIF\0\x01\x02\x01\x00\x01\x00\x01\x00\x00";
        read_application_segment(code::APP0, jfif, &mut frame);
        assert_eq!(
            frame.jfif,
            Some(Jfif { version: (1, 2), units: 1, x_density: 1, y_density: 1 })
        );
        // AVI1: a whole frame; a field with its sizes, as a Matrox board
        // wrote it; the shorter segment from before OpenDML.
        read_application_segment(code::APP0, b"AVI1\0", &mut frame);
        assert_eq!(frame.avi1, Some(Avi1 { field: Field::Frame, field_size: None }));
        let field = b"AVI1\x01\x00\x00\x01\x90\x0C\x00\x01\x90\x07";
        read_application_segment(code::APP0, field, &mut frame);
        assert_eq!(frame.avi1, Some(Avi1 { field: Field::Odd, field_size: Some((102412, 102407)) }));
        read_application_segment(code::APP0, b"AVI1\x02\0\0\0\0\0\0\0", &mut frame);
        assert_eq!(frame.avi1, Some(Avi1 { field: Field::Even, field_size: None }));
        read_application_segment(code::APP0, b"AVI1\x03", &mut frame);
        assert_eq!(frame.avi1.unwrap().field, Field::Frame);
        assert!(!frame.multi_picture);
        read_application_segment(0xE2, b"MPF\0II*\0", &mut frame);
        assert!(frame.multi_picture);
        // Adobe APP14: version, two flag words, then the transform.
        read_application_segment(code::APP14, b"Adobe\0\x64\0\0\0\0\x01", &mut frame);
        assert_eq!(frame.adobe_transform, Some(1));
        // Other application segments, and a JFIF too short to hold its
        // densities, change nothing.
        let before = frame.clone();
        read_application_segment(0xE1, b"Exif\0\0", &mut frame);
        read_application_segment(code::APP0, b"JFIF\0\x01\x01", &mut frame);
        read_application_segment(code::APP0, b"JFXX\0\x01", &mut frame);
        assert_eq!(frame.adobe_transform, before.adobe_transform);
        assert_eq!(frame.jfif, before.jfif);
    }

    #[test]
    fn only_markers_that_announce_a_feature_name_one() {
        assert_eq!(marker_feature(0xF5), Some("JPEG extension marker JPGn"));
        assert_eq!(marker_feature(code::COM), None);
        assert_eq!(marker_feature(0x01), None);
        assert_eq!(marker_feature(0xE1), None);
    }
}
