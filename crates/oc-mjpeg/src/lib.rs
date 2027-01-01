//! oc-mjpeg: a dependency-free Motion JPEG decoder.
//!
//! This is an independent implementation written from ITU-T T.81
//! (ISO/IEC 10918-1), Digital compression and coding of continuous-tone
//! still images. FFmpeg and libjpeg-turbo are used only as black-box
//! oracles for bit-exactness testing, never as a source to copy from. See
//! the "Hard rules" section in the repository README.
//!
//! Scope: baseline (SOF0) and extended sequential (SOF1) DCT with Huffman
//! coding at 8 bits. Every sampling factor from 1 to 4, for one (greyscale),
//! two or three components; restart intervals (Annex D); several scans per
//! frame; tables that a stream states once and its frames then share; the
//! JFIF, AVI1 and Adobe application segments. Each frame comes out as
//! planar samples, one [`Plane`] per component, the way the container
//! sampled them, with no upsampling.
//!
//! Everything else is rejected by name, through [`Error::Unsupported`]:
//! progressive JPEG (SOF2), arithmetic coding, lossless and differential
//! processes, 12-bit samples, four-component (CMYK and YCCK) frames, RGB
//! frames (Adobe transform 0), a height that only a DNL marker gives, and
//! JPEG-LS.
//!
//! The inverse DCT is the one place where the specification leaves a
//! choice, and the module [`idct`] says which one this crate makes.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod bitstream;
mod error;
mod huffman;
mod idct;
mod marker;
mod scan;
mod zigzag;

use marker::{Reader, code};

pub use error::{Error, Result};
pub use marker::{Avi1, Component, Field, FrameHeader, Jfif, Process};
pub use scan::Plane;

use scan::{Layout, Tables};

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
}

impl Decoder {
    /// A decoder with no tables in force.
    pub fn new() -> Decoder {
        Decoder::default()
    }

    /// Decodes the frame that begins at the first start of image marker in
    /// `data`. What follows its end of image marker belongs to the next
    /// frame and is left alone; a frame whose data ends without the marker
    /// is fine when everything in it was decoded. Bytes before the start of
    /// image marker are skipped, as streams captured from devices have
    /// padding there.
    pub fn decode(&mut self, data: &[u8]) -> Result<Picture> {
        self.decode_with(data, reconstruct)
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
        mut transform: impl FnMut(&[i32; 64], &mut [u8; 64]),
    ) -> Result<Picture> {
        let (header, layout, planes, _, _) = self
            .run(data, true, &mut transform)?
            .ok_or(Error::Malformed("data ends before a frame header"))?;
        Ok(Picture {
            width: layout.components[0].width,
            height: layout.components[0].height,
            process: header.process,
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
        })
    }

    /// Reads the frame's markers up to its first scan header, keeping the
    /// tables and the restart interval they define, and hands back the
    /// decoder as it stands: a copy that decodes this frame on another
    /// thread. Reading the headers in stream order first is what keeps
    /// frames that share tables correct when the scans run in parallel.
    ///
    /// `None` when the data holds no frame at all: a stream that states
    /// its tables and ends (T.81 B.2.5), which then only changed this
    /// decoder's state.
    pub fn prepare(&mut self, data: &[u8]) -> Result<Option<Decoder>> {
        if self.run(data, false, &mut reconstruct)?.is_none() {
            return Ok(None);
        }
        Ok(Some(self.clone()))
    }

    /// Reads the markers up to the first scan header and stops there.
    /// `None` when the data ends without a frame header.
    fn run(
        &mut self,
        data: &[u8],
        decode: bool,
        transform: &mut impl FnMut(&[i32; 64], &mut [u8; 64]),
    ) -> Result<Option<(FrameHeader, Layout, Vec<Plane>, Vec<bool>, usize)>> {
        let mut reader = Reader::new(data, find_soi(data)? + 2);
        let mut frame: Option<(FrameHeader, Layout, Vec<Plane>, Vec<bool>)> = None;
        // Application segments come before the frame header they describe.
        let mut applications: Vec<(u8, &[u8])> = Vec::new();
        while !reader.ended() {
            let marker = reader.next_marker()?;
            match marker {
                code::SOI if frame.is_none() => {}
                // A frame that is under way ends here: what comes is the
                // next one, with or without an end of image marker.
                code::SOI | code::EOI => break,
                code::DQT => marker::read_quant_tables(reader.segment()?, &mut self.tables.quant)?,
                code::DHT => marker::read_huffman_tables(
                    reader.segment()?,
                    &mut self.tables.dc,
                    &mut self.tables.ac,
                )?,
                code::DRI => {
                    self.restart_interval = marker::read_restart_interval(reader.segment()?)? as usize
                }
                code::COM | 0x01 => {
                    if marker == code::COM {
                        reader.segment()?;
                    }
                }
                0xE0..=0xEF => {
                    let segment = reader.segment()?;
                    match &mut frame {
                        Some((header, ..)) => {
                            marker::read_application_segment(marker, segment, header)?
                        }
                        None => applications.push((marker, segment)),
                    }
                }
                0xC0..=0xCF if marker != code::DHT && marker != 0xC8 && marker != code::DAC => {
                    if frame.is_some() {
                        break;
                    }
                    let segment = reader.segment()?;
                    let mut header = marker::read_frame_header(marker, segment)?;
                    for (number, segment) in &applications {
                        marker::read_application_segment(*number, segment, &mut header)?;
                    }
                    check_colour(&header)?;
                    if u64::from(header.width) * u64::from(header.height) > MAX_SAMPLES {
                        return Err(Error::Unsupported("frames over 2^26 samples"));
                    }
                    let layout = Layout::of(&header);
                    let planes = layout.planes();
                    let covered = vec![false; header.components.len()];
                    frame = Some((header, layout, planes, covered));
                }
                code::SOS => {
                    let (header, layout, planes, covered) = match &mut frame {
                        Some(frame) => frame,
                        None => return Err(Error::Malformed("scan before a frame header")),
                    };
                    let scan = marker::read_scan_header(reader.segment()?, header)?;
                    if !decode {
                        break;
                    }
                    self.segment.read(data, reader.pos);
                    reader.pos = self.segment.end;
                    scan::decode_scan(
                        &scan,
                        header,
                        layout,
                        self.restart_interval,
                        &self.tables,
                        &self.segment,
                        planes,
                        transform,
                    )?;
                    for component in &scan {
                        covered[component.index] = true;
                    }
                }
                other => {
                    if let Some(feature) = marker::marker_feature(other) {
                        return Err(Error::Unsupported(feature));
                    }
                    return Err(Error::Malformed("reserved marker"));
                }
            }
        }
        // No frame header: tables, and whatever else, were read and kept.
        let Some((header, layout, planes, covered)) = frame else {
            return Ok(None);
        };
        if decode && covered.iter().any(|&covered| !covered) {
            return Err(Error::Truncated("frame ended before every component was decoded"));
        }
        Ok(Some((header, layout, planes, covered, reader.pos)))
    }
}

/// Three components are YCbCr (T.81 A.3.3 and the Adobe APP14 transform).
fn check_colour(header: &FrameHeader) -> Result<()> {
    if header.components.len() == 3 {
        match header.adobe_transform {
            Some(0) => return Err(Error::Unsupported("RGB JPEG (Adobe transform 0)")),
            Some(2) => return Err(Error::Malformed("Adobe YCCK transform on three components")),
            _ => {}
        }
    }
    Ok(())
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
    idct::inverse(coef, out)
}

/// [`Info`] for the frame that begins at the first start of image marker in
/// `data`. The sample data is not decoded, so a damaged scan does not
/// change what this reports.
pub fn probe(data: &[u8]) -> Result<Info> {
    let mut decoder = Decoder::new();
    let (header, _, _, _, _) = decoder
        .run(data, false, &mut reconstruct)?
        .ok_or(Error::Malformed("data ends before a frame header"))?;
    Ok(Info {
        process: header.process,
        precision: header.precision,
        width: header.width,
        height: header.height,
        sampling: header
            .components
            .iter()
            .map(|component| (component.horizontal, component.vertical))
            .collect(),
        restart_interval: decoder.restart_interval as u16,
        jfif: header.jfif,
        avi1: header.avi1,
        adobe_transform: header.adobe_transform,
    })
}

/// True when `data` begins with a start of image marker.
pub fn is_jpeg(data: &[u8]) -> bool {
    data.starts_with(&[0xFF, 0xD8])
}

/// The offset of the first start of image marker in `data`, which a
/// container sample may have padding before. Nothing in entropy-coded data
/// can look like the marker (see [`split_frames`]), so this is also what
/// tells a frame from data that is none.
pub fn frame_start(data: &[u8]) -> Option<usize> {
    find_soi(data).ok()
}

/// The offset of the first start of image marker in `data`.
fn find_soi(data: &[u8]) -> Result<usize> {
    let mut at = 0;
    while at + 1 < data.len() {
        match data[at..].iter().position(|&byte| byte == 0xFF) {
            None => break,
            Some(run) => at += run,
        }
        if at + 1 >= data.len() {
            break;
        }
        if data[at + 1] == 0xD8 {
            return Ok(at);
        }
        at += 1;
    }
    Err(Error::NotJpeg)
}

/// Splits a stream of concatenated frames (a `.mjpeg` file, what a camera
/// sends) into its frames, each from its start of image marker to just
/// before the next. What precedes the first marker is left out; what
/// follows an end of image marker stays with its frame. No start of image
/// sequence can occur inside entropy-coded data, because every `FF` there
/// is followed by a zero or a restart marker (T.81 B.1.1.5), so the split
/// needs nothing decoded.
pub fn split_frames(data: &[u8]) -> Vec<&[u8]> {
    let mut frames = Vec::new();
    let mut start = None;
    let mut at = 0;
    while at + 1 < data.len() {
        if data[at] == 0xFF {
            if data[at + 1] == 0xD8 {
                if let Some(start) = start {
                    frames.push(&data[start..at]);
                }
                start = Some(at);
            }
            at += 1;
        } else {
            match data[at..].iter().position(|&byte| byte == 0xFF) {
                None => break,
                Some(run) => at += run,
            }
        }
    }
    if let Some(start) = start {
        frames.push(&data[start..]);
    }
    frames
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
    fn a_stream_splits_at_every_start_of_image() {
        let data = [0xEE, 0xFF, 0xD8, 0x11, 0xFF, 0xD9, 0x00, 0xFF, 0xD8, 0x22, 0xFF, 0xD9, 0xFF];
        let frames = split_frames(&data);
        assert_eq!(frames, [&data[1..7], &data[7..13]]);
        assert!(split_frames(&[0xFF, 0x00, 0xD8]).is_empty());
        assert!(split_frames(&[]).is_empty());
        // One frame, no end of image marker.
        assert_eq!(split_frames(&[0xFF, 0xD8, 0x01]), [&[0xFF, 0xD8, 0x01][..]]);
    }

    #[test]
    fn the_start_of_image_is_found_after_padding() {
        assert_eq!(find_soi(&[0x00, 0x00, 0xFF, 0xD8]), Ok(2));
        assert_eq!(find_soi(&[0xFF, 0x00, 0xFF, 0xFF, 0xD8]), Ok(3));
        assert_eq!(find_soi(&[0xFF, 0xE0, 0x00]), Err(Error::NotJpeg));
        assert_eq!(find_soi(&[0xFF]), Err(Error::NotJpeg));
    }

    #[test]
    fn a_scan_before_a_frame_header_is_malformed_and_reserved_markers_are_named() {
        // SOS with an empty scan header after SOI.
        let data = [0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x02];
        assert_eq!(decode(&data), Err(Error::Malformed("scan before a frame header")));
        // DAC announces arithmetic coding.
        let data = [0xFF, 0xD8, 0xFF, 0xCC];
        assert_eq!(decode(&data), Err(Error::Unsupported("arithmetic coding (DAC)")));
        let data = [0xFF, 0xD8, 0xFF, 0x02];
        assert_eq!(decode(&data), Err(Error::Malformed("reserved marker")));
        // A marker cut off by the end of the data.
        let data = [0xFF, 0xD8, 0xFF];
        assert_eq!(decode(&data), Err(Error::Truncated("marker")));
    }
}
