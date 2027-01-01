//! oc-mjpeg: a dependency-free Motion JPEG decoder.
//!
//! This is an independent implementation written from ITU-T T.81
//! (ISO/IEC 10918-1), Digital compression and coding of continuous-tone
//! still images, and from ITU-T T.87 (ISO/IEC 14495-1), JPEG-LS. FFmpeg and
//! libjpeg-turbo are used only as black-box
//! oracles for bit-exactness testing, never as a source to copy from. See
//! the "Hard rules" section in the repository README.
//!
//! Scope: baseline, extended sequential and progressive DCT (SOF0, SOF1 and
//! SOF2, and with arithmetic coding SOF9 and SOF10) for samples of 8 and 12
//! bits, and lossless frames (SOF3, and SOF11 with arithmetic coding) for 2 to
//! 16 bits, and JPEG-LS (SOF55) for the same. Up to 255 components, four in a
//! progressive frame, with every sampling factor from 1 to 4;
//! restart intervals (Annex D); several scans per frame; tables that a stream states once and its frames then share, and
//! the typical Huffman tables of K.3 for streams that state none; the JFIF,
//! AVI1 and Adobe application segments; frames in two fields, woven by
//! [`Decoder::decode_sample`]. Each frame comes out as planar samples, one
//! [`Plane`] per component, the way the container sampled them, with no
//! upsampling. A damaged frame is an error, or a picture with what could be
//! decoded ([`Decoder::tolerate_damage`]).
//!
//! The hierarchical mode is decoded for all of these but JPEG-LS: frames that
//! refine the ones before, to the whole image (Annex J).
//!
//! The inverse DCT is the one place where the specification leaves a
//! choice, and the module [`idct`] says which one this crate makes.

#![deny(unsafe_code)]
#![deny(missing_docs)]

mod arithmetic;
mod bitstream;
mod error;
mod hierarchy;
mod huffman;
mod idct;
mod jpegls;
mod lossless;
mod marker;
mod motion_b;
mod progressive;
mod sample;
mod scan;
mod sequential;
mod split;
mod zigzag;

use std::sync::Arc;

use jpegls::{JpegLs, Mapping, Presets};
use lossless::{Lossless, Samples};
use marker::{code, Reader, ScanHeader};
use hierarchy::Hierarchy;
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
    /// The picture was coded as a sequence of frames (T.81 Annex J), the first
    /// with `process`.
    pub hierarchical: bool,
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
    pub restart_interval: u32,
    /// The JFIF segment, when the frame has one.
    pub jfif: Option<Jfif>,
    /// The AVI1 segment, when the frame has one.
    pub avi1: Option<Avi1>,
    /// The transform of the Adobe segment, when the frame has one.
    pub adobe_transform: Option<u8>,
    /// The image is a sequence of frames (T.81 Annex J), the first with
    /// `process`.
    pub hierarchical: bool,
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
    /// What the LSE segments of this image say.
    presets: Presets,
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
    /// What the samples of each component stand for, if a table says it.
    mappings: Vec<Option<Arc<Mapping>>>,
    /// The components that had a scan.
    covered: Vec<bool>,
    damage: Damage,
}

impl Frame {
    fn new(header: FrameHeader, tolerant: bool) -> Frame {
        let count = header.components.len();
        Frame {
            header,
            layout: None,
            planes: Vec::new(),
            coefficients: None,
            mappings: vec![None; count],
            covered: vec![false; count],
            damage: Damage { tolerated: tolerant, first: None },
        }
    }

    fn is_covered(&self) -> bool {
        self.covered.iter().all(|&covered| covered)
    }

    /// Makes the samples that the scans left: those of a progressive frame, and
    /// the grey of components without a scan.
    fn complete(&mut self, transform: &mut impl Transform) -> Result<()> {
        if self.header.height == 0 {
            return Err(Error::Malformed(NO_HEIGHT));
        }
        if !self.is_covered() {
            let error = Error::Truncated("frame ended before every component was decoded");
            if !self.covered.contains(&true) {
                return Err(error);
            }
            self.damage.note(error)?;
            for (plane, _) in self.planes.iter_mut().zip(&self.covered).filter(|(_, covered)| !**covered) {
                plane.clear();
            }
        }
        if let (Some((mut coefficients, quant)), Some(layout)) = (self.coefficients.take(), &self.layout) {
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
                self.planes.push(plane);
            }
        }
        Ok(())
    }

    fn cover(&mut self, scan: &ScanHeader) {
        for component in &scan.components {
            self.covered[component.index] = true;
        }
    }
}

/// An image while it is read.
struct Progress<'a> {
    /// The frame under way, or the last one of several.
    frame: Option<Frame>,
    hierarchy: Option<Hierarchy>,
    /// Application segments come before the frame header they describe.
    applications: Vec<(u8, &'a [u8])>,
    /// What was wrong with the frames before.
    damage: Option<Error>,
}

impl Progress<'_> {
    /// The frame is read, and its samples are made if they are wanted.
    fn end_frame(&mut self, decode: bool, transform: &mut impl Transform) -> Result<()> {
        let Some(frame) = &mut self.frame else {
            return Ok(());
        };
        if decode {
            frame.complete(transform)?;
        }
        if let Some(hierarchy) = &mut self.hierarchy {
            if let Some(error) = frame.damage.first.take() {
                self.damage.get_or_insert(error);
            }
            if decode {
                hierarchy.add(&frame.header, std::mem::take(&mut frame.planes))?;
            } else if hierarchy.header.height == 0 {
                hierarchy.header.height = frame.header.height;
            }
        }
        Ok(())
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
        let Frame { header, mut planes, mappings, damage, .. } = frame;
        let shape = sample::Shape::of(&Info::of(&header, self.restart_interval));
        let mut colour = Colour::of(&header);
        let mut sampling: Vec<_> =
            header.components.iter().map(|component| (component.horizontal, component.vertical)).collect();
        if mappings.iter().any(Option::is_some) {
            planes = mapped(planes, &mappings)?;
            if planes.len() > mappings.len() {
                colour = Colour::Rgb;
                sampling = vec![(1, 1); 3];
            }
        }
        let picture = Picture {
            width: planes[0].width(),
            height: planes[0].height(),
            process: header.process,
            arithmetic: header.arithmetic,
            colour,
            precision: planes[0].bits(),
            sampling,
            planes,
            jfif: header.jfif,
            avi1: header.avi1,
            adobe_transform: header.adobe_transform,
            hierarchical: header.hierarchical,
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
            presets: Presets::default(),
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
        self.presets = Presets::default();
        let mut image = Progress { frame: None, hierarchy: None, applications: Vec::new(), damage: None };
        loop {
            let result = self.step(&mut reader, decode, transform, &mut image);
            match (result, &mut image.frame) {
                (Ok(true), _) => {}
                (Ok(false), _) => break,
                // Nothing was missing any more. Of a progressive frame nobody
                // knows.
                (Err(_), Some(frame))
                    if image.hierarchy.is_none() && frame.is_covered() && frame.coefficients.is_none() =>
                {
                    break
                }
                (Err(error), Some(frame)) if frame.covered.contains(&true) => {
                    frame.damage.note(error)?;
                    break;
                }
                // The frames before can have made the whole image.
                (Err(error), frame) if image.hierarchy.is_some() && decode && self.tolerant => {
                    *frame = None;
                    image.damage.get_or_insert(error);
                    break;
                }
                (Err(error), _) => return Err(error),
            }
        }
        image.end_frame(decode, transform)?;
        let Some(hierarchy) = image.hierarchy else {
            // No frame header: tables, and whatever else, were read and kept.
            return match image.frame {
                Some(frame) if frame.header.height == 0 => Err(Error::Malformed(NO_HEIGHT)),
                frame => Ok(frame),
            };
        };
        let (header, planes) = match decode {
            true => hierarchy.finish()?,
            false if image.frame.is_none() => return Err(Error::Truncated("hierarchical image without a frame")),
            false => (hierarchy.header, Vec::new()),
        };
        let mut frame = Frame::new(header, self.tolerant);
        frame.planes = planes;
        frame.damage.first = image.damage;
        Ok(Some(frame))
    }

    /// Reads one marker and what belongs to it. False at the end of the frame.
    fn step<'a>(
        &mut self,
        reader: &mut Reader<'a>,
        decode: bool,
        transform: &mut impl Transform,
        image: &mut Progress<'a>,
    ) -> Result<bool> {
        let hierarchical = image.hierarchy.is_some();
        let Progress { frame, applications, .. } = image;
        if reader.ended() {
            return Ok(false);
        }
        match reader.next_marker()? {
            code::SOI if frame.is_none() && !hierarchical => {}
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
            code::LSE => jpegls::read_presets(reader.segment()?, &mut self.presets, &mut self.tables.mappings)?,
            // The first scan has looked at the number of lines.
            code::COM | code::DNL => {
                reader.segment()?;
            }
            // TEM, and a restart marker that no interval of the scan had.
            0x01 | 0xD0..=0xD7 => {}
            marker @ 0xE0..=0xEF => {
                let segment = reader.segment()?;
                let header = match (&mut image.hierarchy, frame) {
                    (Some(hierarchy), _) => &mut hierarchy.header,
                    (None, Some(frame)) => &mut frame.header,
                    (None, None) => {
                        applications.push((marker, segment));
                        return Ok(true);
                    }
                };
                marker::read_application_segment(marker, segment, header);
            }
            code::DHP => {
                if frame.is_some() || hierarchical {
                    return Ok(false);
                }
                let header = self.frame_header(code::DHP, reader.segment()?, applications)?;
                image.hierarchy = Some(Hierarchy::new(header));
            }
            code::EXP => match &mut image.hierarchy {
                Some(hierarchy) => hierarchy.read_expansion(reader.segment()?)?,
                None => return Err(Error::Malformed("hierarchical expansion outside of the hierarchical mode")),
            },
            marker @ (0xC0..=0xCF | code::SOF55) if marker != 0xC8 => {
                if frame.is_some() && !hierarchical {
                    return Ok(false);
                }
                image.end_frame(decode, transform)?;
                let header = self.frame_header(marker, reader.segment()?, &image.applications)?;
                match &mut image.hierarchy {
                    Some(hierarchy) => {
                        if header.process == Process::JpegLs {
                            return Err(Error::Malformed("JPEG-LS in the hierarchical mode"));
                        }
                        if image.frame.is_none() {
                            (hierarchy.header.process, hierarchy.header.arithmetic) =
                                (header.process, header.arithmetic);
                        }
                        hierarchy.admit(&header)?;
                    }
                    None if header.differential => {
                        return Err(Error::Malformed("frame of differences outside of the hierarchical mode"));
                    }
                    None => {}
                }
                image.frame = Some(Frame::new(header, self.tolerant));
            }
            code::SOS => {
                let Some(frame) = frame else {
                    return Err(Error::Malformed("scan before a frame header"));
                };
                let scan = marker::read_scan_header(reader.segment()?, &frame.header)?;
                if frame.layout.is_none() {
                    self.settle_size(reader, &mut frame.header, &mut image.hierarchy)?;
                    frame.layout = Some(Layout::of(&frame.header));
                }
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
                    let bit_stuffing = frame.header.process == Process::JpegLs;
                    let last =
                        frame.is_covered() && frame.header.process != Process::Progressive && !hierarchical;
                    if !last {
                        // Later scans may come with tables that later frames
                        // use.
                        reader.pos = split::end_of_scan(reader.data, reader.pos, bit_stuffing);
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
        self.segment.read(reader.data, reader.pos, frame.header.process == Process::JpegLs);
        reader.pos = self.segment.end;
        let (header, damage) = (&frame.header, &mut frame.damage);
        let layout = frame.layout.as_ref().expect("the size is settled before a scan");
        let bytes = self.segment.bytes.len();
        if header.arithmetic || header.process == Process::JpegLs {
            // Any number of zero bytes at the end can be left out (D.1.8), so
            // the only sign of an end that is missing is the marker. And a bit
            // of JPEG-LS can be 2^15 samples.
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
                Process::Progressive | Process::Lossless | Process::JpegLs => 1,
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
            Process::JpegLs => {
                for component in &scan.components {
                    frame.mappings[component.index] = match component.dc_table {
                        0 => None,
                        number => Some(tables.mappings.get(&number).cloned().ok_or(Error::Malformed(
                            "scan uses a JPEG-LS mapping table that is not defined",
                        ))?),
                    };
                }
                let grid = JpegLs::grid(scan, layout);
                let mut coder = JpegLs::new(scan, header.precision, layout, &self.presets, segment, planes)?;
                scan::decode_scan(grid, interval, segment, damage, &mut coder)?;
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

    fn frame_header(&self, marker: u8, segment: &[u8], applications: &[(u8, &[u8])]) -> Result<FrameHeader> {
        let mut header = marker::read_frame_header(marker, segment)?;
        for (number, segment) in applications {
            marker::read_application_segment(*number, segment, &mut header);
        }
        if header.components.len() == 3 && header.adobe_transform == Some(2) {
            return Err(Error::Malformed("Adobe YCCK transform on three components"));
        }
        Ok(header)
    }

    /// The size of a frame, once and for all, when the reader is at the data of
    /// its first scan. Nothing is laid out or allocated before.
    fn settle_size(
        &self,
        reader: &Reader,
        header: &mut FrameHeader,
        hierarchy: &mut Option<Hierarchy>,
    ) -> Result<()> {
        // T.87 C.2.2.
        if header.width == 0 {
            header.width = self.presets.size.0;
        }
        if header.height == 0 && header.process == Process::JpegLs {
            header.height = self.presets.size.1;
        }
        if header.height == 0 {
            header.height = self.lines_after_scan(reader, header.process)?;
        }
        if header.width == 0 {
            return Err(Error::Malformed("frame width is zero"));
        }
        let samples = u64::from(header.width) * u64::from(header.height);
        if samples > MAX_SAMPLES {
            return Err(Error::Unsupported("frames over 2^26 samples"));
        }
        if samples * header.components.len() as u64 > 4 * MAX_SAMPLES {
            return Err(Error::Unsupported("frames over 2^28 samples in all components"));
        }
        match hierarchy {
            Some(hierarchy) => hierarchy.charge(header),
            None => Ok(()),
        }
    }

    /// The number of lines from the DNL segment after the first scan (T.81
    /// B.2.5), or from an LSE segment in JPEG-LS. Neither is asked where the
    /// frame header has a number, as in other decoders.
    fn lines_after_scan(&self, reader: &Reader, process: Process) -> Result<u32> {
        let end = split::end_of_scan(reader.data, reader.pos, process == Process::JpegLs);
        let mut ahead = Reader::new(reader.data, end);
        let lines = match ahead.next_marker() {
            Ok(code::DNL) => marker::read_number_of_lines(ahead.segment()?)?,
            Ok(code::LSE) => {
                let mut presets = self.presets;
                jpegls::read_presets(ahead.segment()?, &mut presets, &mut Default::default())?;
                presets.size.1
            }
            _ => 0,
        };
        match lines {
            0 => Err(Error::Malformed(NO_HEIGHT)),
            lines => Ok(lines),
        }
    }
}

/// The planes with what their samples stand for (T.87 C.2.4.1.2). The standard
/// does not say what an entry is. One of up to two bytes is taken for a sample,
/// and one of three for red, green and blue.
fn mapped(planes: Vec<Plane>, mappings: &[Option<Arc<Mapping>>]) -> Result<Vec<Plane>> {
    let single = planes.len() == 1;
    let mut all = Vec::new();
    for (plane, mapping) in planes.into_iter().zip(mappings) {
        match mapping {
            None => all.push(plane),
            Some(mapping) if mapping.width <= 2 || (mapping.width == 3 && single) => {
                all.extend(plane.mapped(&mapping.entries, mapping.width)?);
            }
            Some(_) => return Err(Error::Unsupported("JPEG-LS mapping tables of other than samples or RGB")),
        }
    }
    if all.iter().any(|plane| plane.bits() != all[0].bits()) {
        return Err(Error::Unsupported("JPEG-LS mapping tables for a part of the components"));
    }
    Ok(all)
}

const NO_HEIGHT: &str = "frame height is zero, and no DNL segment has it";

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
            (3, None) if matches!(header.process, Process::Lossless | Process::JpegLs) => match header.private_transform {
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
            restart_interval: restart_interval as u32,
            jfif: header.jfif,
            avi1: header.avi1,
            adobe_transform: header.adobe_transform,
            hierarchical: header.hierarchical,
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
        let data = [0xFF, 0xD8, 0xFF, 0xF0];
        assert_eq!(decode(&data), Err(Error::Unsupported("JPEG extension marker JPGn")));
        let data = [0xFF, 0xD8, 0xFF, 0x02];
        assert_eq!(decode(&data), Err(Error::Malformed("reserved marker")));
        // A marker cut off by the end of the data.
        let data = [0xFF, 0xD8, 0xFF];
        assert_eq!(decode(&data), Err(Error::Truncated("marker")));
    }
}
