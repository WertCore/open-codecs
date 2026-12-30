//! Platform neutral video codec interface.
//!
//! Codec crates stay pure: `oc-hevc` (and future `oc-av1`, `oc-vp9`, ...) know
//! nothing about Windows, DirectShow or Media Foundation. One thin adapter per
//! codec implements [`Codec`] and [`Decoder`] on top of the codec crate, and
//! every platform integration drives only this interface. Adding a codec means
//! adding one adapter to the `oc-codecs` registry: no integration code and no
//! installer change.

pub mod convert;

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

/// One plane of a decoded frame. Samples are always 16-bit wide, whatever the
/// stream's bit depth, so a codec never has to narrow on the way out.
#[derive(Clone, Debug)]
pub struct Plane {
    /// Samples per row in `data`.
    pub stride: usize,
    /// Stored rows.
    pub height: usize,
    /// Stored samples, at least `stride * height`.
    pub data: Vec<u16>,
}

impl Plane {
    pub fn row(&self, y: usize) -> &[u16] {
        let start = y * self.stride;
        &self.data[start..start + self.stride]
    }
}

/// What a decoded frame says about the stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameInfo {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub chroma: Chroma,
}

/// A decoded picture as planar 16-bit samples.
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
pub trait Decoder: Send {
    /// Feed one NAL unit. Returns the picture it completes, if any, which keeps
    /// the caller in charge of presentation order (a decoder buffers for
    /// reordering and a player pulls in display order).
    fn decode(&mut self, nal: &[u8]) -> Result<Option<Frame>, String>;

    /// Every picture still buffered for reordering, in display order. A
    /// decoder that reports errors at output time returns them here in
    /// place of the pictures they cost, so a caller must not take the end
    /// of the stream as proof that everything decoded.
    fn flush(&mut self) -> Vec<Result<Frame, String>>;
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

    fn create(&self) -> Box<dyn Decoder>;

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
