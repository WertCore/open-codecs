//! oc-mjpeg: a dependency-free Motion JPEG decoder.
//!
//! This is an independent implementation written from ITU-T T.81
//! (ISO/IEC 10918-1), Digital compression and coding of continuous-tone
//! still images. FFmpeg and libjpeg-turbo are used only as black-box
//! oracles for bit-exactness testing, never as a source to copy from. See
//! the "Hard rules" section in the repository README.
//!
//! Scope: baseline, extended sequential and progressive DCT (SOF0, SOF1 and
//! SOF2, and with arithmetic coding SOF9 and SOF10) for samples of 8 and 12
//! bits, and lossless frames (SOF3, and SOF11 with arithmetic coding) for 2 to
//! 16 bits. One to four components with every sampling factor from 1 to 4;
//! restart intervals (Annex D); several scans per frame; tables that a stream states once and its frames then share, and
//! the typical Huffman tables of K.3 for streams that state none; the JFIF,
//! AVI1 and Adobe application segments; frames in two fields, woven by
//! [`Decoder::decode_sample`]. Each frame comes out as planar samples, one
//! [`Plane`] per component, the way the container sampled them, with no
//! upsampling. A damaged frame is an error, or a picture with what could be
//! decoded ([`Decoder::tolerate_damage`]).
//!
//! Everything else is rejected by name, through [`Error::Unsupported`]: the
//! hierarchical mode and JPEG-LS.
//!
//! The inverse DCT is the one place where the specification leaves a
//! choice, and the module [`idct`] says which one this crate makes.

#![deny(unsafe_code)]
#![deny(missing_docs)]

mod arithmetic;
mod bitstream;
mod error;
mod huffman;
mod idct;
mod lossless;
mod marker;
mod motion_b;
mod progressive;
mod sample;
mod scan;
mod sequential;
mod split;
mod zigzag;

use lossless::{Lossless, Samples};
use marker::{code, Reader, ScanHeader};
use idct::{Exact, Substitute, Transform};
use progressive::Coefficients;

pub use error::{Error, Result};
pub use marker::{Avi1, Component, Field, FrameHeader, Jfif, Process};
pub use motion_b::{from_motion_jpeg_b, is_motion_jpeg_b};
pub use sample::{probe_sample, Container};
pub use scan::Plane;
pub use split::{frame_start, is_jpeg, split_frames, split_samples, starts_like_jpeg};

use scan::{Coder, Damage, Layout, Tables};

/// The largest frame decoded, in samples of the largest component: an
/// 8192 by 8192 luma plane.
pub const MAX_SAMPLES: u64 = 1 << 26;

/// One decoded frame: the header it was coded with and its samples.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    /// `X`, samples per line of the first component.
    pub width: usize,
    /// `Y`, lines of the first component.
    pub height: usize,
    /// The process the frame was coded with.
    pub process: Process,
    /// Arithmetic instead of Huffman coding.
    pub arithmetic: bool,
    /// What the components are.
    pub colour: Colour,
    /// Bits per sample.
    pub precision: u8,
    /// Sampling factor `(Hi, Vi)` of each component, in frame order.
    pub sampling: Vec<(u8, u8)>,
    /// One per component, in the order of the frame header.
    pub planes: Vec<Plane>,
    /// The JFIF segment, when the frame had one.
    pub jfif: Option<Jfif>,
    /// The AVI1 segment, when the frame had one.
    pub avi1: Option<Avi1>,
    /// The transform of the Adobe segment, when the frame had one.
    pub adobe_transform: Option<u8>,
    /// The picture is two fields, which were coded one after the other.
    pub interlaced: bool,
    /// What was wrong with the frame first, if anything. The part that it
    /// cost is grey. Only with [`Decoder::tolerate_damage`].
    pub damage: Option<Error>,
}

impl Picture {
    /// The plane of component `n`, luma being 0.
    pub fn plane(&self, n: usize) -> Option<&Plane> {
        self.planes.get(n)
    }

    /// True for a frame with one component.
    pub fn is_monochrome(&self) -> bool {
        self.planes.len() == 1
    }
}

/// What the headers of a frame say, for a tool that lists a stream. The
/// sample data is not touched.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Info {
    /// The process the frame is coded with.
    pub process: Process,
    /// Arithmetic instead of Huffman coding.
    pub arithmetic: bool,
    /// What the components are.
    pub colour: Colour,
    /// `P`, bits per sample.
    pub precision: u8,
    /// `X`, samples per line of the first component.
    pub width: u32,
    /// `Y`, lines of the first component.
    pub height: u32,
    /// Sampling factor `(Hi, Vi)` of each component, in frame order.
    pub sampling: Vec<(u8, u8)>,
    /// MCUs per restart interval, 0 when there are none.
    pub restart_interval: u16,
    /// The JFIF segment, when the frame has one.
    pub jfif: Option<Jfif>,
    /// The AVI1 segment, when the frame has one.
    pub avi1: Option<Avi1>,
    /// The transform of the Adobe segment, when the frame has one.
    pub adobe_transform: Option<u8>,
    /// The file has an index of several images, as some cameras write
    /// (CIPA DC-007): this is the main one of a still.
    pub multi_picture: bool,
}

/// The state a stream carries from one frame to the next: its tables
/// (T.81 B.2.4) and its restart interval (D.2.1), both in force until
/// redefined. A Motion JPEG stream usually repeats them in every frame; a
/// player that starts in the middle of one that does not should start a
/// decoder from a frame that does.
#[derive(Clone, Debug, Default)]
pub struct Decoder {
    tables: Tables,
    restart_interval: usize,
    /// The scan being decoded, prepared for reading.
    segment: bitstream::Segment,
    tolerant: bool,
}

/// A frame while it is read.
struct Frame {
    header: FrameHeader,
    /// Known with the first scan, as the height can come after it.
    layout: Option<Layout>,
    planes: Vec<Plane>,
    /// Of a progressive frame, with the tables that go with them.
    coefficients: Option<(Coefficients, [Option<[u16; 64]>; 4])>,
    /// The components that had a scan.
    covered: [bool; 4],
    damage: Damage,
}

impl Frame {
    fn is_covered(&self) -> bool {
        self.covered[..self.header.components.len()].iter().all(|&covered| covered)
    }

    fn cover(&mut self, scan: &ScanHeader) {
        for component in &scan.components {
            self.covered[component.index] = true;
        }
    }
}

impl Decoder {
    /// A decoder with the typical Huffman tables in force (T.81 K.3), which
    /// is what an AVI file means that states none, and no others.
    pub fn new() -> Decoder {
        Decoder::default()
    }

    /// Whether a damaged frame is a picture with the part that could be
    /// decoded, the rest being grey, instead of an error. Decoding goes on
    /// after the damage where there are restart markers.
    pub fn tolerate_damage(&mut self, tolerate: bool) {
        self.tolerant = tolerate;
    }

    /// Decodes the frame that begins at the first start of image marker in
    /// `data`. What follows its end of image marker belongs to the next
    /// frame and is left alone; a frame whose data ends without the marker
    /// is fine when everything in it was decoded. Bytes before the start of
    /// image marker are skipped, as streams captured from devices have
    /// padding there.
    pub fn decode(&mut self, data: &[u8]) -> Result<Picture> {
        self.decode_by(data, &mut Exact)
    }

    /// Decodes the frame that [`Decoder::decode`] does, reconstructing every
    /// data unit with `transform` instead of the inverse DCT of this crate.
    /// `transform` takes the dequantized coefficients of the data unit by
    /// natural index and fills its samples in raster order, as
    /// [`reconstruct`] does. This is how the crate's tests hold its transform
    /// to the sum of the specification on real frames, and how an
    /// application that must match another decoder's rounding substitutes
    /// that decoder's realisation of A.3.3.
    pub fn decode_with(
        &mut self,
        data: &[u8],
        transform: impl FnMut(&[i32; 64], &mut [u8; 64]),
    ) -> Result<Picture> {
        self.decode_by(data, &mut Substitute(transform))
    }

    fn decode_by(&mut self, data: &[u8], transform: &mut impl Transform) -> Result<Picture> {
        self.image(data, transform)?
            .map(|image| image.picture)
            .ok_or(Error::Malformed("data ends before a frame header"))
    }

    /// The picture with its shape. `None` when the data holds only tables.
    fn image(
        &mut self,
        data: &[u8],
        transform: &mut impl Transform,
    ) -> Result<Option<sample::Image>> {
        let Some(frame) = self.run(data, true, transform)? else {
            return Ok(None);
        };
        let Frame { header, planes, damage, .. } = frame;
        let shape = sample::Shape::of(&Info::of(&header, self.restart_interval));
        let picture = Picture {
            width: planes[0].width(),
            height: planes[0].height(),
            process: header.process,
            arithmetic: header.arithmetic,
            colour: Colour::of(&header),
            precision: header.precision,
            sampling: header
                .components
                .iter()
                .map(|component| (component.horizontal, component.vertical))
                .collect(),
            planes,
            jfif: header.jfif,
            avi1: header.avi1,
            adobe_transform: header.adobe_transform,
            interlaced: false,
            damage: damage.first,
        };
        Ok(Some(sample::Image { picture, shape }))
    }

    /// Reads the frame's markers up to its last scan, keeping the tables and
    /// the restart interval they define, and hands back the decoder as it was
    /// before: a copy that decodes this frame on another thread. Reading the
    /// headers in stream order first is what keeps frames that share tables
    /// correct when the scans run in parallel.
    ///
    /// `None` when the data holds no frame at all: a stream that states
    /// its tables and ends (T.81 B.2.5), which then only changed this
    /// decoder's state.
    pub fn prepare(&mut self, data: &[u8]) -> Result<Option<Decoder>> {
        let before = self.without_scan();
        if self.run(data, false, &mut Exact)?.is_none() {
            return Ok(None);
        }
        Ok(Some(before))
    }

    /// A copy with the same tables, which has yet to read a scan.
    fn without_scan(&self) -> Decoder {
        Decoder {
            tables: self.tables.clone(),
            restart_interval: self.restart_interval,
            segment: bitstream::Segment::default(),
            tolerant: self.tolerant,
        }
    }

    /// Reads the frame, and decodes its scans if `decode`. `None` when the
    /// data ends without a frame header.
    fn run(
        &mut self,
        data: &[u8],
        decode: bool,
        transform: &mut impl Transform,
    ) -> Result<Option<Frame>> {
        let mut reader = Reader::new(data, split::find_soi(data)? + 2);
        let mut frame: Option<Frame> = None;
        // Application segments come before the frame header they describe.
        let mut applications: Vec<(u8, &[u8])> = Vec::new();
        loop {
            let result = self.step(&mut reader, decode, transform, &mut frame, &mut applications);
            match (result, &mut frame) {
                (Ok(true), _) => {}
                (Ok(false), _) => break,
                // Nothing was missing any more. Of a progressive frame nobody
                // knows.
                (Err(_), Some(frame)) if frame.is_covered() && frame.coefficients.is_none() => break,
                (Err(error), Some(frame)) if frame.covered.contains(&true) => {
                    frame.damage.note(error)?;
                    break;
                }
                (Err(error), _) => return Err(error),
            }
        }
        // No frame header: tables, and whatever else, were read and kept.
        let Some(mut frame) = frame else {
            return Ok(None);
        };
        if frame.header.height == 0 {
            return Err(Error::Malformed(NO_HEIGHT));
        }
        if !decode {
            return Ok(Some(frame));
        }
        if !frame.is_covered() {
            let error = Error::Truncated("frame ended before every component was decoded");
            if !frame.covered.contains(&true) {
                return Err(error);
            }
            frame.damage.note(error)?;
            for (plane, _) in frame.planes.iter_mut().zip(frame.covered).filter(|(_, covered)| !covered) {
                plane.clear();
            }
        }
        if let (Some((mut coefficients, quant)), Some(layout)) = (frame.coefficients.take(), &frame.layout) {
            // One component after the other, so that the samples take the place
            // of coefficients in memory.
            for (index, quant) in quant.iter().enumerate().take(layout.components.len()) {
                let mut plane = layout.plane(index);
                match quant {
                    Some(quant) => {
                        let (stride, blocks) = coefficients.take(index);
                        for (n, block) in blocks.iter().enumerate() {
                            let coef = progressive::dequantize(block, quant);
                            let flat = block[1..].iter().all(|&value| value == 0);
                            plane.reconstruct((n % stride, n / stride), &coef, flat, transform);
                        }
                    }
                    None => plane.clear(),
                }
                frame.planes.push(plane);
            }
        }
        Ok(Some(frame))
    }

    /// Reads one marker and what belongs to it. False at the end of the frame.
    fn step<'a>(
        &mut self,
        reader: &mut Reader<'a>,
        decode: bool,
        transform: &mut impl Transform,
        frame: &mut Option<Frame>,
        applications: &mut Vec<(u8, &'a [u8])>,
    ) -> Result<bool> {
        if reader.ended() {
            return Ok(false);
        }
        match reader.next_marker()? {
            code::SOI if frame.is_none() => {}
            // A frame that is under way ends here: what comes is the next one,
            // with or without an end of image marker.
            code::SOI | code::EOI => return Ok(false),
            code::DQT => marker::read_quant_tables(reader.segment()?, &mut self.tables.quant)?,
            code::DHT => marker::read_huffman_tables(
                reader.segment()?,
                &mut self.tables.dc,
                &mut self.tables.ac,
            )?,
            code::DAC => marker::read_conditioning(
                reader.segment()?,
                &mut self.tables.dc_bounds,
                &mut self.tables.ac_bounds,
            )?,
            code::DRI => {
                self.restart_interval = marker::read_restart_interval(reader.segment()?)? as usize
            }
            // The first scan has looked at the number of lines.
            code::COM | code::DNL => {
                reader.segment()?;
            }
            // TEM, and a restart marker that no interval of the scan had.
            0x01 | 0xD0..=0xD7 => {}
            marker @ 0xE0..=0xEF => {
                let segment = reader.segment()?;
                match frame {
                    Some(frame) => marker::read_application_segment(marker, segment, &mut frame.header),
                    None => applications.push((marker, segment)),
                }
            }
            marker @ 0xC0..=0xCF if marker != 0xC8 => {
                if frame.is_some() {
                    return Ok(false);
                }
                let mut header = marker::read_frame_header(marker, reader.segment()?)?;
                for (number, segment) in applications.iter() {
                    marker::read_application_segment(*number, segment, &mut header);
                }
                if header.components.len() == 3 && header.adobe_transform == Some(2) {
                    return Err(Error::Malformed("Adobe YCCK transform on three components"));
                }
                check_size(&header)?;
                *frame = Some(Frame {
                    header,
                    layout: None,
                    planes: Vec::new(),
                    coefficients: None,
                    covered: [false; 4],
                    damage: Damage { tolerated: self.tolerant, first: None },
                });
            }
            code::SOS => {
                let Some(frame) = frame else {
                    return Err(Error::Malformed("scan before a frame header"));
                };
                let scan = marker::read_scan_header(reader.segment()?, &frame.header)?;
                // It would take the place of what is there, whole or not.
                if frame.header.process != Process::Progressive
                    && scan.components.iter().any(|component| frame.covered[component.index])
                {
                    return Err(Error::Malformed("component is coded twice"));
                }
                if decode {
                    self.decode_scan(reader, frame, &scan, transform)?;
                } else {
                    frame.cover(&scan);
                    let last = frame.is_covered() && frame.header.process != Process::Progressive;
                    if !last || frame.header.height == 0 {
                        // Later scans may come with tables that later frames
                        // use.
                        reader.pos = split::end_of_scan(reader.data, reader.pos);
                        find_height(reader, frame)?;
                    }
                    return Ok(!last);
                }
            }
            other => {
                return Err(match marker::marker_feature(other) {
                    Some(feature) => Error::Unsupported(feature),
                    None => Error::Malformed("reserved marker"),
                })
            }
        }
        Ok(true)
    }

    /// The scan whose entropy-coded data begin where the reader is.
    fn decode_scan(
        &mut self,
        reader: &mut Reader,
        frame: &mut Frame,
        scan: &ScanHeader,
        transform: &mut impl Transform,
    ) -> Result<()> {
        // Places in a scan are counted in bits.
        if reader.data.len() - reader.pos > usize::MAX / 8 {
            return Err(Error::Unsupported("scans of 2^29 bytes in a 32-bit program"));
        }
        self.segment.read(reader.data, reader.pos);
        reader.pos = self.segment.end;
        if frame.layout.is_none() {
            find_height(reader, frame)?;
        }
        let (header, damage) = (&frame.header, &mut frame.damage);
        let layout = frame.layout.get_or_insert_with(|| Layout::of(header));
        let bytes = self.segment.bytes.len();
        if header.arithmetic {
            // Any number of zero bytes at the end can be left out (D.1.8), so
            // the only sign of an end that is missing is the marker.
            if reader.data[reader.pos..].iter().all(|&byte| byte == 0xFF) {
                damage.note(Error::Truncated("entropy-coded segment"))?;
            }
        } else {
            // A data unit has two codes, so two bits at least, and in some
            // processes one. This keeps a few bytes from asking for a picture
            // of 2^26 samples. Of a damaged one, a part is enough. The AC scans
            // of a progressive frame have codes for many units.
            let bits = match header.process {
                Process::Progressive if scan.band.0 > 0 => 0,
                Process::Progressive | Process::Lossless => 1,
                _ => 2,
            };
            let units = layout.scan_blocks(&scan.components) * bits;
            if bytes * 8 < units {
                damage.note(Error::Truncated("entropy-coded segment"))?;
                if bytes * 64 < units {
                    return Err(Error::Truncated("entropy-coded segment"));
                }
            }
        }
        // Those of a progressive frame come at its end.
        if frame.planes.is_empty() && header.process != Process::Progressive {
            frame.planes = layout.planes();
        }
        let (tables, segment, planes) = (&self.tables, &self.segment, &mut frame.planes);
        let (grid, interval) = (layout.scan_grid(&scan.components), self.restart_interval);
        match header.process {
            Process::Baseline | Process::ExtendedSequential => {
                let mut run = |coder: &mut dyn Coder| scan::decode_scan(grid, interval, segment, damage, coder);
                sequential::with_coder(scan, header, layout, tables, segment, planes, transform, &mut run)?;
            }
            Process::Progressive => {
                let (coefficients, quant) = frame
                    .coefficients
                    .get_or_insert_with(|| (Coefficients::new(layout), [None; 4]));
                progressive::latch(quant, scan, header, tables)?;
                coefficients.admit(scan, layout.scan_blocks(&scan.components))?;
                coefficients.allocate(scan);
                if header.arithmetic {
                    let mut coder = progressive::Arithmetic::new(scan, layout, tables, segment, coefficients);
                    scan::decode_scan(grid, interval, segment, damage, &mut coder)?;
                } else {
                    let mut coder = progressive::Huffman::new(scan, layout, tables, segment, coefficients)?;
                    scan::decode_scan(grid, interval, segment, damage, &mut coder)?;
                }
            }
            Process::Lossless => {
                // H.1.1. The prediction of an interval starts with a line.
                if interval % grid.0 != 0 {
                    return Err(Error::Malformed("restart interval of a lossless scan is not whole lines"));
                }
                let mut samples: Vec<Samples> = layout
                    .components
                    .iter()
                    .enumerate()
                    .map(|(index, component)| {
                        let coded = scan.components.iter().any(|coded| coded.index == index);
                        let size = if coded { component.stride * component.rows } else { 0 };
                        Samples { stride: component.stride, data: vec![0; size] }
                    })
                    .collect();
                let mut coder = Lossless::new(
                    scan,
                    header.precision,
                    header.arithmetic,
                    layout,
                    tables,
                    segment,
                    &mut samples,
                )?;
                scan::decode_scan(grid, interval, segment, damage, &mut coder)?;
                for component in &scan.components {
                    let samples = std::mem::take(&mut samples[component.index].data);
                    planes[component.index].take(samples, scan.approximation.1);
                }
            }
        }
        frame.cover(scan);
        Ok(())
    }
}

const NO_HEIGHT: &str = "frame height is zero, and no DNL segment has it";

/// The number of lines from a DNL segment after the first scan (T.81 B.2.5),
/// if the reader is at one. It stays there.
fn find_height(reader: &Reader, frame: &mut Frame) -> Result<()> {
    let mut ahead = Reader::new(reader.data, reader.pos);
    if !ahead.ended() && ahead.next_marker() == Ok(code::DNL) {
        frame.header.height = marker::read_number_of_lines(ahead.segment()?)?;
        check_size(&frame.header)?;
    }
    if frame.header.height == 0 {
        return Err(Error::Malformed(NO_HEIGHT));
    }
    Ok(())
}

fn check_size(header: &FrameHeader) -> Result<()> {
    if u64::from(header.width) * u64::from(header.height) > MAX_SAMPLES {
        return Err(Error::Unsupported("frames over 2^26 samples"));
    }
    Ok(())
}

/// What the components of a frame are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colour {
    /// One component.
    Grey,
    /// Luma, Cb and Cr with the full range (ITU-T T.871).
    YCbCr,
    /// Red, green and blue.
    Rgb,
    /// Cyan, magenta, yellow and black. The largest sample is no ink, as
    /// Adobe's programs store it.
    Cmyk,
    /// Cyan, magenta and yellow ink as if they were red, green and blue, and
    /// these as [`Colour::YCbCr`]; and black as in [`Colour::Cmyk`].
    Ycck,
    /// Nothing says what they are.
    Unknown,
}

impl Colour {
    /// The specification leaves this to applications. They go by the JFIF
    /// segment, the transform in that of Adobe, and identifiers that are
    /// letters, in this order.
    fn of(header: &FrameHeader) -> Colour {
        let ids: Vec<u8> = header.components.iter().map(|component| component.id).collect();
        match (ids.len(), header.adobe_transform) {
            (1, _) => Colour::Grey,
            (3, _) if header.jfif.is_some() => Colour::YCbCr,
            (3, Some(0)) => Colour::Rgb,
            (3, None) if ids == *b"RGB" => Colour::Rgb,
            // Lossless frames are not converted, or that would not be so.
            (3, None) if header.process == Process::Lossless => match header.ljif_transform {
                None | Some(1) => Colour::Rgb,
                _ => Colour::Unknown,
            },
            (3, _) => Colour::YCbCr,
            (4, Some(2)) => Colour::Ycck,
            (4, _) => Colour::Cmyk,
            _ => Colour::Unknown,
        }
    }
}

/// Decodes one frame with a decoder of its own: the convenient way for a
/// file that holds a single frame.
pub fn decode(data: &[u8]) -> Result<Picture> {
    Decoder::new().decode(data)
}

/// Reconstructs one data unit: the inverse DCT of this crate, the sum of
/// T.81 A.3.3 rounded to nearest with ties up, then the level shift and
/// the clamp. `coef` holds the dequantized coefficients by natural index
/// (`vertical * 8 + horizontal`), `out` takes the samples in raster order.
pub fn reconstruct(coef: &[i32; 64], out: &mut [u8; 64]) {
    *out = idct::inverse(coef);
}

/// [`Info`] for the frame that begins at the first start of image marker in
/// `data`. The sample data is not decoded, so a damaged scan does not
/// change what this reports.
pub fn probe(data: &[u8]) -> Result<Info> {
    let mut decoder = Decoder::new();
    let header = decoder
        .run(data, false, &mut Exact)?
        .ok_or(Error::Malformed("data ends before a frame header"))?
        .header;
    Ok(Info::of(&header, decoder.restart_interval))
}

impl Info {
    fn of(header: &FrameHeader, restart_interval: usize) -> Info {
        Info {
            process: header.process,
            arithmetic: header.arithmetic,
            colour: Colour::of(header),
            precision: header.precision,
            width: header.width,
            height: header.height,
            sampling: header
                .components
                .iter()
                .map(|component| (component.horizontal, component.vertical))
                .collect(),
            restart_interval: restart_interval as u16,
            jfif: header.jfif,
            avi1: header.avi1,
            adobe_transform: header.adobe_transform,
            multi_picture: header.multi_picture,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_needs_its_start_of_image() {
        assert!(!is_jpeg(&[]));
        assert!(!is_jpeg(&[0xD8, 0xFF]));
        assert!(is_jpeg(&[0xFF, 0xD8]));
        assert_eq!(decode(&[0, 1, 2]), Err(Error::NotJpeg));
        assert_eq!(decode(&[]), Err(Error::NotJpeg));
        assert_eq!(decode(&[0xFF, 0xD8]), Err(Error::Malformed("data ends before a frame header")));
        assert_eq!(decode(&[0xFF, 0xD8, 0xFF, 0xD9]), Err(Error::Malformed("data ends before a frame header")));
    }

    #[test]
    fn a_scan_before_a_frame_header_is_malformed_and_reserved_markers_are_named() {
        // SOS with an empty scan header after SOI.
        let data = [0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x02];
        assert_eq!(decode(&data), Err(Error::Malformed("scan before a frame header")));
        // DHP announces the hierarchical mode.
        let data = [0xFF, 0xD8, 0xFF, 0xDE];
        assert_eq!(decode(&data), Err(Error::Unsupported("hierarchical JPEG (DHP)")));
        let data = [0xFF, 0xD8, 0xFF, 0x02];
        assert_eq!(decode(&data), Err(Error::Malformed("reserved marker")));
        // A marker cut off by the end of the data.
        let data = [0xFF, 0xD8, 0xFF];
        assert_eq!(decode(&data), Err(Error::Truncated("marker")));
    }
}
