//! Platform neutral video codec interface.
//!
//! Codec crates stay pure: `oc-hevc` (and future `oc-av1`, `oc-vp9`, ...) know
//! nothing about Windows, DirectShow or Media Foundation. One thin adapter per
//! codec implements [`Codec`] and [`Decoder`] on top of the codec crate, and
//! every platform integration drives only this interface. Adding a codec means
//! adding one adapter to the `oc-codecs` registry: no integration code and no
//! installer change.

pub mod convert;
pub mod hdr;

use std::sync::Arc;

/// The largest picture that the image formats decode, in pixels. The largest
/// photos of phones have 200 million.
pub const MAX_PICTURE_PIXELS: usize = 1 << 28;

/// The most memory for one form of a picture, such as its samples or its
/// coefficients: four bytes for each pixel of the largest one.
pub const MAX_PICTURE_BYTES: usize = 4 * MAX_PICTURE_PIXELS;

/// The pixels of a picture whose size a file claims, or `None` if there are more
/// than [`MAX_PICTURE_PIXELS`]. To be asked before memory is taken for it.
pub fn picture_area(width: usize, height: usize) -> Option<usize> {
    width.checked_mul(height).filter(|&area| area <= MAX_PICTURE_PIXELS)
}

/// Chroma sampling of decoded frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chroma {
    Monochrome,
    Yuv420,
    Yuv422,
    Yuv440,
    Yuv444,
}

impl Chroma {
    /// Map the `chroma_format_idc` value from a sequence parameter set.
    pub fn from_idc(idc: u32) -> Chroma {
        match idc {
            0 => Chroma::Monochrome,
            2 => Chroma::Yuv422,
            3 => Chroma::Yuv444,
            _ => Chroma::Yuv420,
        }
    }

    /// Horizontal and vertical subsampling factors of the chroma planes.
    pub fn subsampling(self) -> (usize, usize) {
        match self {
            Chroma::Monochrome => (1, 1),
            Chroma::Yuv420 => (2, 2),
            Chroma::Yuv422 => (2, 1),
            Chroma::Yuv440 => (1, 2),
            Chroma::Yuv444 => (1, 1),
        }
    }
}

/// Samples as a decoder stores them. Which it is does not say how many bits
/// they have: some decoders keep eight bits in words, too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Samples<'a> {
    Bytes(&'a [u8]),
    Words(&'a [u16]),
}

impl<'a> Samples<'a> {
    pub fn len(self) -> usize {
        match self {
            Samples::Bytes(samples) => samples.len(),
            Samples::Words(samples) => samples.len(),
        }
    }

    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Sample `i`.
    ///
    /// # Panics
    /// If there are not that many.
    pub fn get(self, i: usize) -> u16 {
        match self {
            Samples::Bytes(samples) => samples[i].into(),
            Samples::Words(samples) => samples[i],
        }
    }

    fn range(self, range: std::ops::Range<usize>) -> Samples<'a> {
        match self {
            Samples::Bytes(samples) => Samples::Bytes(&samples[range]),
            Samples::Words(samples) => Samples::Words(&samples[range]),
        }
    }
}

/// Where the samples of a picture are.
///
/// Decoders implement this for their own pictures, so that a frame can refer
/// to them instead of taking a copy. What it returns must not change.
pub trait Buffer: Send + Sync {
    /// All samples of a component: 0 is luma, 1 Cb and 2 Cr.
    fn samples(&self, component: usize) -> Samples<'_>;
}

/// A buffer for one component, whichever is asked for.
impl Buffer for Vec<u8> {
    fn samples(&self, _: usize) -> Samples<'_> {
        Samples::Bytes(self)
    }
}

impl Buffer for Vec<u16> {
    fn samples(&self, _: usize) -> Samples<'_> {
        Samples::Words(self)
    }
}

/// One plane of a decoded frame: the rows to display, in a buffer that may
/// have more around them. Clones share the buffer.
#[derive(Clone)]
pub struct Plane {
    buffer: Arc<dyn Buffer>,
    component: usize,
    /// Position of the first sample.
    start: usize,
    /// Samples from one row to the next.
    stride: usize,
    width: usize,
    height: usize,
}

impl Plane {
    /// A plane with a buffer of its own that holds nothing but its rows.
    pub fn new(samples: impl Buffer + 'static, width: usize, height: usize) -> Plane {
        Plane::of(Arc::new(samples), 0, width, [0, 0, width, height])
    }

    /// The part of a component that starts at column `x` and row `y` and has
    /// the given width and height, `[x, y, width, height]`. Rows are `stride`
    /// samples apart in the buffer. What is not in the buffer is cut off.
    pub fn of(
        buffer: Arc<dyn Buffer>,
        component: usize,
        stride: usize,
        [x, y, width, height]: [usize; 4],
    ) -> Plane {
        let rows = match stride {
            0 => 0,
            stride => buffer.samples(component).len() / stride,
        };
        let (x, y) = (x.min(stride), y.min(rows));
        Plane {
            buffer,
            component,
            start: y * stride + x,
            stride,
            width: width.min(stride - x),
            height: height.min(rows - y),
        }
    }

    /// Samples in a row.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Rows.
    pub fn height(&self) -> usize {
        self.height
    }

    /// The samples of row `y`.
    ///
    /// # Panics
    /// If there is no such row.
    pub fn row(&self, y: usize) -> Samples<'_> {
        assert!(y < self.height, "row {y} of a plane of {}", self.height);
        let start = self.start + y * self.stride;
        self.buffer
            .samples(self.component)
            .range(start..start + self.width)
    }

    /// All samples from the first one on, and how far it is from row to row, to
    /// read them in another order.
    pub fn samples(&self) -> (Samples<'_>, usize) {
        let samples = self.buffer.samples(self.component);
        (samples.range(self.start.min(samples.len())..samples.len()), self.stride)
    }
}

impl std::fmt::Debug for Plane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Plane({}x{})", self.width, self.height)
    }
}

/// How samples stand for colours, in the numbers of ITU-T H.273, where 2 is
/// for unspecified. The default is a stream that says nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Color {
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    /// Whether samples use all values of their depth, or 16 to 235 (240 for
    /// chroma) of 256.
    pub full_range: bool,
}

impl Color {
    pub const UNSPECIFIED: u8 = 2;

    /// Fills in what is not specified, for a stream in a container that says
    /// more.
    pub fn or(self, other: Color) -> Color {
        let or = |value, other| match value {
            Color::UNSPECIFIED => other,
            _ => value,
        };
        Color {
            primaries: or(self.primaries, other.primaries),
            transfer: or(self.transfer, other.transfer),
            matrix: or(self.matrix, other.matrix),
            full_range: self.full_range || other.full_range && self == Color::default(),
        }
    }
}

impl Default for Color {
    fn default() -> Color {
        Color {
            primaries: Color::UNSPECIFIED,
            transfer: Color::UNSPECIFIED,
            matrix: Color::UNSPECIFIED,
            full_range: false,
        }
    }
}

/// What a decoded frame says about the stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameInfo {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub chroma: Chroma,
    pub color: Color,
}

/// A decoded picture as planar samples. It may share them with the decoder,
/// which gets their memory back when the frame and its clones are gone.
#[derive(Clone, Debug)]
pub struct Frame {
    pub info: FrameInfo,
    pub y: Plane,
    pub u: Option<Plane>,
    pub v: Option<Plane>,
}

impl Frame {
    /// Plane 0 is luma, 1 Cb, 2 Cr.
    pub fn plane(&self, component: usize) -> Option<&Plane> {
        match component {
            0 => Some(&self.y),
            1 => self.u.as_ref(),
            2 => self.v.as_ref(),
            _ => None,
        }
    }

    /// Appends the planes, one after the other and without gaps, as a raw
    /// video file has them: a byte for each sample of up to eight bits, and
    /// two bytes, the low one first, for any other.
    pub fn write_planar(&self, out: &mut Vec<u8>) {
        let narrow = self.info.bit_depth <= 8;
        for plane in (0..3).filter_map(|component| self.plane(component)) {
            for y in 0..plane.height() {
                match plane.row(y) {
                    Samples::Bytes(row) if narrow => out.extend_from_slice(row),
                    Samples::Bytes(row) => out.extend(row.iter().flat_map(|&v| [v, 0])),
                    Samples::Words(row) if narrow => out.extend(row.iter().map(|&v| v as u8)),
                    Samples::Words(row) => out.extend(row.iter().flat_map(|v| v.to_le_bytes())),
                }
            }
        }
    }
}

/// Out-of-band data a container carries for a stream: the parameter sets and
/// the width of the length prefixes in each sample.
#[derive(Clone, Debug, Default)]
pub struct Config {
    pub length_size: usize,
    /// Parameter set NAL units without start codes, in transmission order.
    pub parameter_sets: Vec<Vec<u8>>,
    /// Luma bit depth parsed out of the parameter sets, when available.
    pub bit_depth: Option<u8>,
    /// Visible (cropped) picture size parsed out of the parameter sets.  A
    /// decoder that reports this up front lets a player negotiate the display
    /// size before the first frame instead of renegotiating on a stream change.
    pub display_size: Option<(u32, u32)>,
}

/// One decoder instance for one stream.
///
/// Units go in in the order of the stream, pictures come out in the order of
/// display. The two are not in step: a decoder holds pictures back to reorder
/// them, and one with several threads also returns while it still works on the
/// last few. So a unit may return a picture or an error that belongs to an
/// earlier one.
pub trait Decoder: Send {
    /// Feed one unit, as [`Codec::split`] returns them, and get the next
    /// picture that is ready, if any.
    ///
    /// An error costs the picture it belongs to and those predicted from it,
    /// but not the decoder: go on with the next unit.
    fn decode(&mut self, unit: &[u8]) -> Result<Option<Frame>, String>;

    /// Every picture that is left at the end of the stream, in display order,
    /// with the errors in place of those that could not be decoded. A caller
    /// must not take the end of the stream as proof that everything decoded.
    fn flush(&mut self) -> Vec<Result<Frame, String>>;
}

/// Threads that [`Codec::create`] uses: one per core, but no more than eight.
/// Each costs the memory of a picture and delays the output by one, and a
/// picture has only so many rows that the next one need not wait for.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |cores| cores.get().min(8))
}

/// Static description of a codec, used by every integration point: the
/// DirectShow registry, installers, players, and the `occodecs` tool.
pub struct CodecInfo {
    /// Stable lower case identifier such as `"hevc"`.
    pub id: &'static str,
    /// Human readable name used for filter classes and dialogs.
    pub name: &'static str,
    /// Stable 128-bit identifier in GUID wire order (`data1..data3` big endian,
    /// `data4` raw). Platform back ends derive their class ids from it, so it
    /// must never change once a codec has shipped.
    pub uid: [u8; 16],
    /// Compressed media subtypes by FOURCC, as DirectShow carries them.
    pub fourccs: &'static [u32],
    /// Lower case file extensions a player should associate with the codec.
    pub extensions: &'static [&'static str],
    /// Whether the decoder is complete enough to be advertised as the
    /// preferred system decoder for its subtypes (Media Foundation's
    /// `Preferred` list, default-handler selection). Incomplete decoders
    /// stay registered for explicit use but must not displace a working
    /// system or Store decoder.
    pub preferred: bool,
}

/// A codec the build ships.
pub trait Codec: Send + Sync {
    fn info(&self) -> &'static CodecInfo;

    /// A decoder for playback, with [`default_threads`].
    fn create(&self) -> Box<dyn Decoder> {
        self.create_with_threads(default_threads())
    }

    /// A decoder that works on up to `threads` pictures at the same time. With
    /// one, everything happens in [`Decoder::decode`], and no picture is late
    /// for any reason but reordering. Codecs that cannot use more threads
    /// ignore the number, and 0 counts as 1.
    fn create_with_threads(&self, threads: usize) -> Box<dyn Decoder>;

    /// Parse configuration record or Annex B extradata into parameter sets.
    fn parse_config(&self, extradata: &[u8]) -> Result<Config, String>;

    /// Split one container sample into NAL units. `None` means the framing is
    /// not understood, which is a decode failure rather than an empty sample.
    fn split<'a>(&self, sample: &'a [u8], length_size: usize) -> Option<Vec<&'a [u8]>>;
}

/// A FOURCC as DirectShow stores it in a media subtype's `data1`.
pub const fn fourcc(text: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*text)
}

/// The four printable characters of a FOURCC, for logs and listings.
pub fn fourcc_text(value: u32) -> String {
    value
        .to_le_bytes()
        .iter()
        .map(|&byte| {
            if byte.is_ascii_graphic() {
                byte as char
            } else {
                '?'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plane_shows_its_part_of_the_buffer() {
        // Six samples in a row, numbered through, and four rows.
        let buffer: Arc<dyn Buffer> = Arc::new((0..24u16).collect::<Vec<_>>());
        let part = |rect| Plane::of(Arc::clone(&buffer), 0, 6, rect);
        let plane = part([1, 2, 3, 2]);
        assert_eq!((plane.width(), plane.height()), (3, 2));
        assert_eq!(plane.row(0), Samples::Words(&[13, 14, 15]));
        assert_eq!(plane.row(1), Samples::Words(&[19, 20, 21]));
        // Outside of the buffer there is nothing.
        let plane = part([4, 3, 9, 9]);
        assert_eq!((plane.width(), plane.height()), (2, 1));
        assert_eq!(plane.row(0), Samples::Words(&[22, 23]));
        let plane = part([7, 5, 1, 1]);
        assert_eq!((plane.width(), plane.height()), (0, 0));
        let empty = Plane::of(buffer, 0, 0, [0, 0, 4, 4]);
        assert_eq!((empty.width(), empty.height()), (0, 0));
    }

    #[test]
    fn a_container_fills_in_colours() {
        let color = |primaries, transfer, matrix, full_range| Color {
            primaries,
            transfer,
            matrix,
            full_range,
        };
        let container = color(9, 18, 9, true);
        assert_eq!(Color::default().or(container), container);
        assert_eq!(color(1, 2, 1, false).or(container), color(1, 18, 1, false));
        assert_eq!(container.or(color(1, 1, 1, false)), container);
    }

    #[test]
    fn planar_output_takes_as_many_bytes_as_the_depth_needs() {
        let frame = |bit_depth, y: Plane| Frame {
            info: FrameInfo {
                width: 2,
                height: 1,
                bit_depth,
                chroma: Chroma::Yuv420,
                color: Color::default(),
            },
            y,
            u: Some(Plane::new(vec![3u8], 1, 1)),
            v: Some(Plane::new(vec![4u16], 1, 1)),
        };
        let mut out = Vec::new();
        frame(8, Plane::new(vec![1u16, 2], 2, 1)).write_planar(&mut out);
        assert_eq!(out, [1, 2, 3, 4]);
        out.clear();
        frame(10, Plane::new(vec![0x201u16, 2], 2, 1)).write_planar(&mut out);
        assert_eq!(out, [1, 2, 2, 0, 3, 0, 4, 0]);
    }
}
