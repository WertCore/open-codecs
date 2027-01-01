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
//! frame; tables that a stream states once and its frames then share, and
//! the typical Huffman tables of K.3 for streams that state none; the JFIF,
//! AVI1 and Adobe application segments; frames in two fields, woven by
//! [`Decoder::decode_sample`]. Each frame comes out as planar samples, one
//! [`Plane`] per component, the way the container sampled them, with no
//! upsampling. A damaged frame is an error, or a picture with what could be
//! decoded ([`Decoder::tolerate_damage`]).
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
mod sample;
mod scan;
mod split;
mod zigzag;

use marker::{Reader, code};

pub use error::{Error, Result};
pub use marker::{Avi1, Component, Field, FrameHeader, Jfif, Process};
pub use sample::{probe_sample, Container};
pub use scan::Plane;
pub use split::{frame_start, is_jpeg, split_frames, split_samples, starts_like_jpeg};

use scan::{Damage, Layout, Tables};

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

/// What [`Decoder::run`] read.
struct Read {
    header: FrameHeader,
    layout: Layout,
    planes: Vec<Plane>,
    damage: Option<Error>,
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
        self.image(data, &mut transform)?
            .map(|image| image.picture)
            .ok_or(Error::Malformed("data ends before a frame header"))
    }

    /// The picture with its shape. `None` when the data holds only tables.
    fn image(
        &mut self,
        data: &[u8],
        transform: &mut impl FnMut(&[i32; 64], &mut [u8; 64]),
    ) -> Result<Option<sample::Image>> {
        let Some(Read { header, layout, planes, damage }) = self.run(data, true, transform)? else {
            return Ok(None);
        };
        let shape = sample::Shape::of(&Info::of(&header, self.restart_interval));
        let picture = Picture {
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
            interlaced: false,
            damage,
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
        if self.run(data, false, &mut reconstruct)?.is_none() {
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
        transform: &mut impl FnMut(&[i32; 64], &mut [u8; 64]),
    ) -> Result<Option<Read>> {
        let mut reader = Reader::new(data, split::find_soi(data)? + 2);
        let mut frame: Option<(FrameHeader, Layout)> = None;
        let mut planes: Vec<Plane> = Vec::new();
        let mut covered = [false; 4];
        let mut damage = Damage { tolerated: self.tolerant, first: None };
        // Application segments come before the frame header they describe.
        let mut applications: Vec<(u8, &[u8])> = Vec::new();
        loop {
            let result = self.step(
                &mut reader,
                decode,
                transform,
                &mut frame,
                &mut planes,
                &mut covered,
                &mut damage,
                &mut applications,
            );
            let complete = frame
                .as_ref()
                .is_some_and(|(header, _)| covered[..header.components.len()].iter().all(|&covered| covered));
            match result {
                Ok(true) => {}
                Ok(false) => break,
                // Nothing was missing any more.
                Err(_) if complete => break,
                Err(error) if !covered.contains(&true) => return Err(error),
                Err(error) => {
                    damage.note(error)?;
                    break;
                }
            }
        }
        // No frame header: tables, and whatever else, were read and kept.
        let Some((header, layout)) = frame else {
            return Ok(None);
        };
        if decode && covered[..header.components.len()].contains(&false) {
            damage.note(Error::Truncated("frame ended before every component was decoded"))?;
            if planes.is_empty() {
                return Err(Error::Truncated("frame ended before every component was decoded"));
            }
            for (plane, _) in planes.iter_mut().zip(covered).filter(|(_, covered)| !covered) {
                plane.clear();
            }
        }
        Ok(Some(Read { header, layout, planes, damage: damage.first }))
    }

    /// Reads one marker and what belongs to it. False at the end of the frame.
    #[allow(clippy::too_many_arguments)]
    fn step<'a>(
        &mut self,
        reader: &mut Reader<'a>,
        decode: bool,
        transform: &mut impl FnMut(&[i32; 64], &mut [u8; 64]),
        frame: &mut Option<(FrameHeader, Layout)>,
        planes: &mut Vec<Plane>,
        covered: &mut [bool; 4],
        damage: &mut Damage,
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
            code::DRI => {
                self.restart_interval = marker::read_restart_interval(reader.segment()?)? as usize
            }
            code::COM => {
                reader.segment()?;
            }
            // TEM, and a restart marker that no interval of the scan had.
            0x01 | 0xD0..=0xD7 => {}
            marker @ 0xE0..=0xEF => {
                let segment = reader.segment()?;
                match frame {
                    Some((header, _)) => marker::read_application_segment(marker, segment, header),
                    None => applications.push((marker, segment)),
                }
            }
            marker @ 0xC0..=0xCF if marker != 0xC8 && marker != code::DAC => {
                if frame.is_some() {
                    return Ok(false);
                }
                let mut header = marker::read_frame_header(marker, reader.segment()?)?;
                for (number, segment) in applications.iter() {
                    marker::read_application_segment(*number, segment, &mut header);
                }
                check_colour(&header)?;
                if u64::from(header.width) * u64::from(header.height) > MAX_SAMPLES {
                    return Err(Error::Unsupported("frames over 2^26 samples"));
                }
                let layout = Layout::of(&header);
                *frame = Some((header, layout));
            }
            code::SOS => {
                let Some((header, layout)) = frame else {
                    return Err(Error::Malformed("scan before a frame header"));
                };
                let scan = marker::read_scan_header(reader.segment()?, header)?;
                // It would take the place of what is there, whole or not.
                if scan.iter().any(|component| covered[component.index]) {
                    return Err(Error::Malformed("component is coded twice"));
                }
                if !decode {
                    for component in &scan {
                        covered[component.index] = true;
                    }
                    // Later scans may come with tables that later frames use.
                    if covered[..header.components.len()].contains(&false) {
                        reader.pos = split::end_of_scan(reader.data, reader.pos);
                        return Ok(true);
                    }
                    return Ok(false);
                }
                // Places in a scan are counted in bits.
                if reader.data.len() - reader.pos > usize::MAX / 8 {
                    return Err(Error::Unsupported("scans of 2^29 bytes in a 32-bit program"));
                }
                self.segment.read(reader.data, reader.pos);
                reader.pos = self.segment.end;
                // A data unit has two codes, so two bits at least. This keeps
                // a few bytes from asking for a picture of 2^26 samples. Of a
                // damaged one, a part is enough.
                let (bytes, units) = (self.segment.bytes.len(), layout.scan_blocks(&scan));
                if bytes * 4 < units {
                    damage.note(Error::Truncated("entropy-coded segment"))?;
                    if bytes * 32 < units {
                        return Err(Error::Truncated("entropy-coded segment"));
                    }
                }
                if planes.is_empty() {
                    *planes = layout.planes();
                }
                scan::decode_scan(
                    &scan,
                    header,
                    layout,
                    self.restart_interval,
                    &self.tables,
                    &self.segment,
                    planes,
                    transform,
                    damage,
                )?;
                for component in &scan {
                    covered[component.index] = true;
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
    let header = decoder
        .run(data, false, &mut reconstruct)?
        .ok_or(Error::Malformed("data ends before a frame header"))?
        .header;
    Ok(Info::of(&header, decoder.restart_interval))
}

impl Info {
    fn of(header: &FrameHeader, restart_interval: usize) -> Info {
        Info {
            process: header.process,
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
