//! Matroska / WebM demuxer (EBML).
//!
//! Parses the EBML header, Segment, Info and Tracks up front, then
//! walks Clusters collecting per-track samples with presentation
//! timestamps.  The demuxer works on an in-memory buffer: samples
//! borrow their bytes from it, so callers keep the file contents
//! alive for the lifetime of the returned `Movie`.
//!
//! Element IDs and sizes follow the EBML variable-length integer
//! coding: the position of the first set bit gives the field width,
//! element IDs keep their marker bits, sizes strip them (all-ones
//! data bits mean "unknown size", i.e. extends to the parent).

mod encoding;
mod index;
pub mod mux;

use std::borrow::Cow;
use std::fmt;

use index::{belongs_to_cluster, belongs_to_segment, known_in_segment, starts_again, ID_VOID};
use encoding::Budget;
pub use encoding::{Encodings, FrameDecoder};
pub use index::{IndexedMovie, Place, Source};

/// Errors the demuxer can return.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Input does not start with an EBML header element.
    NotMkv,
    /// A field ran past the end of the buffer (or a size was invalid).
    Truncated(&'static str),
    /// DocType other than "matroska"/"webm".
    UnsupportedDocType(String),
    /// Reading the input file failed (open_file only).
    Io(String),
    /// A CRC-32 element did not match the bytes it covers.
    CrcMismatch,
    /// Something that is not read here.
    Unsupported(&'static str),
    /// A frame that was compressed cannot be unpacked.
    Encoding(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotMkv => write!(f, "input is not a Matroska/WebM file"),
            Error::Truncated(what) => write!(f, "truncated {what}"),
            Error::UnsupportedDocType(dt) => write!(f, "unsupported DocType {dt:?}"),
            Error::Io(e) => write!(f, "io error: {e}"),
            Error::CrcMismatch => write!(f, "CRC-32 mismatch"),
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
            Error::Encoding(what) => write!(f, "cannot unpack a frame: {what}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// True when `data` starts with the EBML header element ID.
pub fn is_mkv(data: &[u8]) -> bool {
    data.len() >= 4 && data[..4] == [0x1A, 0x45, 0xDF, 0xA3]
}

/// Kind of a Matroska track (TrackType element).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackKind {
    Video,
    Audio,
    Subtitle,
    Other(u64),
}

/// One track from the Tracks element.
#[derive(Clone, Debug)]
pub struct Track<'a> {
    /// TrackNumber (block header reference).
    pub number: u64,
    pub uid: u64,
    pub kind: TrackKind,
    /// CodecID string, e.g. "V_MPEGH/ISO/HEVC", "V_AV1", "V_VP9",
    /// "A_AAC", "A_MPEG/L3", "A_OPUS".
    pub codec_id: String,
    /// CodecPrivate payload (e.g. hvcc / av1C / AudioSpecificConfig).
    pub codec_private: Cow<'a, [u8]>,
    /// What was done to the frames; [`Movie::frame_decoder`] undoes it.
    pub encodings: Encodings,
    /// Coded pixel width/height for video tracks (0 when absent).
    pub width: u32,
    pub height: u32,
    /// Primaries, transfer characteristics and matrix coefficients of the
    /// `Colour` element as numbers of ITU-T H.273, 2 when absent.
    pub color: [u8; 3],
    /// Whether its `Range` says that samples use all values.
    pub full_range: bool,
    /// The display that the video was made on, when known: x and y of red, green,
    /// blue and white, and its highest and lowest light in cd/m2.
    pub mastering: Option<[f64; 10]>,
    /// The brightest pixel and the brightest picture on average, in cd/m2.
    pub content_light: Option<[u16; 2]>,
    /// Audio sampling frequency in Hz (0.0 when absent).
    pub sample_rate: f64,
    pub channels: u32,
    pub bit_depth: u32,
    /// DefaultDuration in nanoseconds (0 when absent).
    pub default_duration_ns: u64,
    /// CodecDelay in nanoseconds: presentation delay of the first
    /// sample (e.g. AAC encoder priming), 0 when absent.
    pub codec_delay_ns: u64,
    pub enabled: bool,
    pub is_default: bool,
}

/// One demuxed sample (one Block payload, after de-lacing).
#[derive(Clone, Copy, Debug)]
pub struct Sample<'a> {
    /// Index into `Movie::tracks`.
    pub track: usize,
    /// TrackNumber value the block referenced.
    pub track_number: u64,
    /// The bytes in the file. They are the frame if the track has no encodings,
    /// else [`Movie::frame_decoder`] makes one of them.
    pub stored: &'a [u8],
    /// Presentation timestamp in nanoseconds.
    pub pts_ns: i64,
    /// BlockDuration in nanoseconds when a BlockGroup carried one.
    pub duration_ns: Option<u64>,
    pub keyframe: bool,
    /// The block's Discardable flag was set: the frame is not needed
    /// to decode any other frame and may be dropped by consumers.
    pub discardable: bool,
    /// BlockGroup DiscardPadding in nanoseconds: positive values are
    /// silent samples added at the end of the block (gapless trimming),
    /// negative values are samples to drop at its start.
    pub discard_padding_ns: i64,
}

/// One Cues entry: a keyframe-ish position for seeking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CuePoint {
    /// CueTime converted to nanoseconds with the segment TimestampScale.
    pub time_ns: i64,
    pub track_number: u64,
    /// Absolute file offset of the Cluster element.
    pub cluster_offset: u64,
    /// Offset of the Block/SimpleBlock inside its cluster when present.
    pub relative_offset: Option<u64>,
    /// 1-based block number inside the cluster when present.
    pub block_number: Option<u64>,
}

/// A parsed Matroska/WebM file.  Samples are collected while walking
/// the clusters, in file (decode) order across all tracks.
#[derive(Debug)]
pub struct Movie<'a> {
    pub doc_type: String,
    /// TimestampScale from Info (nanoseconds per timestamp unit).
    pub timestamp_scale_ns: u64,
    pub duration_ns: Option<f64>,
    pub tracks: Vec<Track<'a>>,
    pub samples: Vec<Sample<'a>>,
    /// Cues index entries in file order (empty when the file has none).
    pub cues: Vec<CuePoint>,
    /// Bytes of the file.
    length: usize,
    /// For the `CodecPrivate` of all tracks.
    private_budget: Budget,
}

const UNKNOWN_SIZE: u64 = u64::MAX;

// Element IDs (with EBML marker bits, as stored).
const ID_EBML: u32 = 0x1A45_DFA3;
const ID_SEGMENT: u32 = 0x1853_8067;
#[allow(dead_code)]
const ID_SEEK_HEAD: u32 = 0x114D_9B74;
const ID_INFO: u32 = 0x1549_A966;
const ID_TIMESTAMP_SCALE: u32 = 0x2AD7_B1;
const ID_DURATION: u32 = 0x4489;
const ID_TRACKS: u32 = 0x1654_AE6B;
const ID_TRACK_ENTRY: u32 = 0xAE;
const ID_TRACK_NUMBER: u32 = 0xD7;
const ID_TRACK_UID: u32 = 0x73C5;
const ID_TRACK_TYPE: u32 = 0x83;
const ID_CODEC_ID: u32 = 0x86;
const ID_CODEC_PRIVATE: u32 = 0x63A2;
const ID_CONTENT_ENCODINGS: u32 = 0x6D80;
const ID_DEFAULT_DURATION: u32 = 0x23E383;
const ID_CODEC_DELAY: u32 = 0x56AA;
const ID_FLAG_ENABLED: u32 = 0xB9;
const ID_FLAG_DEFAULT: u32 = 0x88;
const ID_VIDEO: u32 = 0xE0;
const ID_PIXEL_WIDTH: u32 = 0xB0;
const ID_PIXEL_HEIGHT: u32 = 0xBA;
const ID_COLOUR: u32 = 0x55B0;
const ID_MATRIX: u32 = 0x55B1;
const ID_RANGE: u32 = 0x55B9;
const ID_TRANSFER: u32 = 0x55BA;
const ID_PRIMARIES: u32 = 0x55BB;
const ID_MAX_CLL: u32 = 0x55BC;
const ID_MAX_FALL: u32 = 0x55BD;
const ID_MASTERING: u32 = 0x55D0;
/// The first of ten in a row, up to `LuminanceMin`.
const ID_PRIMARY_R_X: u32 = 0x55D1;
const ID_AUDIO: u32 = 0xE1;
const ID_SAMPLING_FREQUENCY: u32 = 0xB5;
const ID_CHANNELS: u32 = 0x9F;
const ID_BIT_DEPTH: u32 = 0x6264;
const ID_CLUSTER: u32 = 0x1F43_B675;
const ID_CLUSTER_TIMESTAMP: u32 = 0xE7;
const ID_SIMPLE_BLOCK: u32 = 0xA3;
const ID_BLOCK_GROUP: u32 = 0xA0;
const ID_BLOCK: u32 = 0xA1;
const ID_BLOCK_DURATION: u32 = 0x9B;
const ID_DISCARD_PADDING: u32 = 0x75A2;
const ID_CUES: u32 = 0x1C53_BB6B;
const ID_CUE_POINT: u32 = 0xBB;
const ID_CUE_TIME: u32 = 0xB3;
const ID_CUE_TRACK_POSITIONS: u32 = 0xB7;
const ID_CUE_TRACK: u32 = 0xF7;
const ID_CUE_CLUSTER_POSITION: u32 = 0xF1;
const ID_CUE_RELATIVE_POSITION: u32 = 0xF0;
const ID_CUE_BLOCK_NUMBER: u32 = 0x5378;

#[derive(Clone, Copy)]
struct Elem {
    /// Offset of the element ID in the file.
    pos: usize,
    id: u32,
    /// Payload size, or UNKNOWN_SIZE.
    size: u64,
    /// Offset of the payload.
    start: usize,
    /// Offset just past the payload (clamped to the parent end).
    end: usize,
}

impl Elem {
    /// Whether all of it is in its parent, and in the file.
    fn is_whole(&self) -> bool {
        self.size == UNKNOWN_SIZE || (self.end - self.start) as u64 == self.size
    }
}

/// Reads one EBML element header at `pos` within `data[..limit]`, where `limit`
/// is the end of the parent.
///
/// An element that says it goes on after its parent ends with it. Its bytes are
/// part of the parent (RFC 8794, 2 and 6.2), and elements in a row that all
/// reached the same place would have it read once for each. Damaged files have
/// such elements, and so does one that ends early, as a recording that was
/// interrupted. What is there of them can still be played, so this is not an
/// error; [`Elem::is_whole`] tells.
fn read_element(data: &[u8], pos: usize, limit: usize) -> Result<Option<Elem>> {
    if pos >= limit {
        return Ok(None);
    }
    let first = data[pos];
    if first == 0 {
        return Err(Error::Truncated("element ID"));
    }
    let id_len = (first.leading_zeros() + 1) as usize;
    if id_len > 4 || pos + id_len > limit {
        return Err(Error::Truncated("element ID"));
    }
    let mut id: u32 = 0;
    for &b in &data[pos..pos + id_len] {
        id = (id << 8) | b as u32;
    }
    let spos = pos + id_len;
    if spos >= data.len() {
        return Err(Error::Truncated("element size"));
    }
    let sfirst = data[spos];
    if sfirst == 0 {
        return Err(Error::Truncated("element size"));
    }
    let size_len = (sfirst.leading_zeros() + 1) as usize;
    if spos + size_len > data.len() {
        return Err(Error::Truncated("element size"));
    }
    // Value bits: everything after the marker bit.
    let mut value: u64 = (sfirst as u64) & (0xFFu64 >> size_len);
    for &b in &data[spos + 1..spos + size_len] {
        value = (value << 8) | b as u64;
    }
    let all_ones = value == (1u64 << (7 * size_len)) - 1;
    let size = if all_ones { UNKNOWN_SIZE } else { value };
    let start = spos + size_len;
    // The header belongs to the parent as well. Else a payload up to the end
    // of the parent, as one of unknown size has, would end before it starts.
    if start > limit {
        return Err(Error::Truncated("element size"));
    }
    let end = match size {
        UNKNOWN_SIZE => limit,
        // No larger than the data, so it is a `usize`.
        size => start + size.min((limit - start) as u64) as usize,
    };
    #[cfg(test)]
    tests::count_work(1);
    Ok(Some(Elem {
        pos,
        id,
        size,
        start,
        end,
    }))
}

fn elem_uint(data: &[u8], e: &Elem) -> u64 {
    #[cfg(test)]
    tests::count_work(8);
    // A number has up to eight octets (RFC 8794, 7.2).
    let mut v = 0u64;
    for &b in &data[e.start..e.end.min(e.start + 8)] {
        v = (v << 8) | b as u64;
    }
    v
}

/// Reads a big-endian signed integer element (two's complement).
fn elem_int(data: &[u8], e: &Elem) -> i64 {
    let bytes = &data[e.start..e.end.min(data.len())];
    if bytes.is_empty() {
        return 0;
    }
    let mut value = 0u64;
    for &b in bytes {
        value = (value << 8) | b as u64;
    }
    let bits = bytes.len().min(8) * 8;
    if bits < 64 && (value >> (bits - 1)) & 1 != 0 {
        (value | (!0u64 << bits)) as i64
    } else {
        value as i64
    }
}

fn elem_float(data: &[u8], e: &Elem) -> f64 {
    match e.end - e.start {
        4 => f32::from_be_bytes(data[e.start..e.start + 4].try_into().unwrap()) as f64,
        8 => f64::from_be_bytes(data[e.start..e.start + 8].try_into().unwrap()),
        _ => 0.0,
    }
}

/// A string, or the first `MAX_STRING` bytes of it. Those looked at here are
/// names of document types and codecs.
fn elem_string(data: &[u8], e: &Elem) -> String {
    let bytes = &data[e.start..e.end.min(data.len())];
    let bytes = &bytes[..bytes.len().min(MAX_STRING)];
    #[cfg(test)]
    tests::count_work(bytes.len());
    let end = bytes.iter().rposition(|&b| b != 0).map(|i| i + 1).unwrap_or(0);
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Reads a signed EBML variable-length integer (block timecodes and
/// EBML lacing offsets): width from the leading-zero count, value
/// biased by 2^(7*width-1) - 1.  Returns (value, bytes consumed).
fn read_vint_signed(data: &[u8], pos: usize) -> Result<(i64, usize)> {
    if pos >= data.len() {
        return Err(Error::Truncated("signed vint"));
    }
    let first = data[pos];
    if first == 0 {
        return Err(Error::Truncated("signed vint"));
    }
    let len = (first.leading_zeros() + 1) as usize;
    if len > 8 || pos + len > data.len() {
        return Err(Error::Truncated("signed vint"));
    }
    let mut value: u64 = (first as u64) & (0xFFu64 >> len);
    for &b in &data[pos + 1..pos + len] {
        value = (value << 8) | b as u64;
    }
    let bias = (1i64 << (7 * len - 1)) - 1;
    Ok(((value as i64) - bias, len))
}

/// Reads an unsigned EBML vint with the marker bit stripped (block
/// track numbers): same width coding without the signed bias.
fn read_vint_unsigned(data: &[u8], pos: usize) -> Result<(u64, usize)> {
    if pos >= data.len() {
        return Err(Error::Truncated("unsigned vint"));
    }
    let first = data[pos];
    if first == 0 {
        return Err(Error::Truncated("unsigned vint"));
    }
    let len = (first.leading_zeros() + 1) as usize;
    if len > 8 || pos + len > data.len() {
        return Err(Error::Truncated("unsigned vint"));
    }
    let mut value: u64 = (first as u64) & (0xFFu64 >> len);
    for &b in &data[pos + 1..pos + len] {
        value = (value << 8) | b as u64;
    }
    Ok((value, len))
}

/// The most tracks and cue points of a file, in all its segments.
const MAX_TRACKS: usize = 1000;
const MAX_CUES: usize = 1_000_000;
const TOO_MANY_CUES: &str = "cues, which have over 1000000";
/// The longest text that is kept.
const MAX_STRING: usize = 1024;

/// The most samples of a file of `length` bytes. An empty frame in a lace takes
/// a single byte, but a [`Sample`] for it nearly a hundred.
fn max_samples(length: usize) -> usize {
    1_000_000 + length / 8
}

impl<'a> Movie<'a> {
    /// Parses a Matroska/WebM buffer (header, tracks and all clusters).
    pub fn open(data: &'a [u8]) -> Result<Movie<'a>> {
        if !is_mkv(data) {
            return Err(Error::NotMkv);
        }
        let mut movie = Movie {
            doc_type: String::new(),
            timestamp_scale_ns: 1_000_000,
            duration_ns: None,
            tracks: Vec::new(),
            samples: Vec::new(),
            cues: Vec::new(),
            length: data.len(),
            private_budget: encoding::MAX_PRIVATES,
        };
        // EBML header element.
        let ebml = read_element(data, 0, data.len())?.ok_or(Error::NotMkv)?;
        if ebml.id != ID_EBML {
            return Err(Error::NotMkv);
        }
        let mut pos = ebml.start;
        while let Ok(Some(child)) = read_element(data, pos, ebml.end) {
            const ID_DOC_TYPE: u32 = 0x4282;
            if child.id == ID_DOC_TYPE {
                movie.doc_type = elem_string(data, &child);
            }
            pos = child.end;
            if child.size == UNKNOWN_SIZE {
                break;
            }
        }
        if !movie.doc_type.is_empty()
            && movie.doc_type != "matroska"
            && movie.doc_type != "webm"
        {
            return Err(Error::UnsupportedDocType(movie.doc_type.clone()));
        }
        // One or more Segment elements follow the header.  Each is
        // walked twice: Info/Tracks first (wherever they sit among
        // the children), then its clusters, so a Tracks element
        // after a Cluster still describes that cluster's samples.
        let mut pos = ebml.end;
        let mut saw_segment = false;
        while pos < data.len() {
            let seg = match read_element(data, pos, data.len()) {
                Ok(Some(e)) if e.id == ID_SEGMENT => e,
                // An EBML stream is documents in a row (RFC 8794, 3).
                Ok(Some(e)) if matches!(e.id, ID_VOID | ID_EBML) => {
                    pos = e.end;
                    continue;
                }
                _ => break,
            };
            saw_segment = true;
            pos = parse_segment(data, &seg, &mut movie)?;
        }
        if !saw_segment {
            return Err(Error::NotMkv);
        }
        Ok(movie)
    }

    /// First enabled video track, if any.
    pub fn video_track(&self) -> Option<&Track<'a>> {
        self.tracks
            .iter()
            .find(|t| t.kind == TrackKind::Video && t.enabled)
            .or_else(|| self.tracks.iter().find(|t| t.kind == TrackKind::Video))
    }

    /// First enabled audio track, if any.
    pub fn audio_track(&self) -> Option<&Track<'a>> {
        self.tracks
            .iter()
            .find(|t| t.kind == TrackKind::Audio && t.enabled)
            .or_else(|| self.tracks.iter().find(|t| t.kind == TrackKind::Audio))
    }

    /// Track index (into `tracks`) by TrackNumber.  With duplicate
    /// numbers across segments this returns the first match; the
    /// demuxer itself resolves samples segment-locally.
    pub fn track_index(&self, number: u64) -> Option<usize> {
        self.tracks.iter().position(|t| t.number == number)
    }

    /// What gives the frames of a track (an index into `tracks`) out of its
    /// samples. An error if they were encrypted, or compressed in a way that is
    /// not read here.
    pub fn frame_decoder(&self, track: usize) -> Result<FrameDecoder> {
        let track = self.tracks.get(track).ok_or(Error::Truncated("track list"))?;
        FrameDecoder::new(&track.encodings, self.length as u64)
    }
}

/// A `Movie` that owns its input buffer (path-based counterpart of
/// `Movie::open`, mirroring `oc_mp4::open`'s call shape).
#[allow(dead_code)] // `data` is read only through the borrowed Movie.
pub struct OwnedMovie {
    // Field order matters: `movie` (which borrows `data`) is dropped
    // before `data` itself.
    movie: Movie<'static>,
    data: Box<[u8]>,
}

impl OwnedMovie {
    /// Reads `path` and parses it as Matroska/WebM.
    pub fn open_file(path: &str) -> Result<OwnedMovie> {
        let data = std::fs::read(path).map_err(|e| Error::Io(e.to_string()))?;
        Self::open(data)
    }

    /// Parses an owned buffer.
    pub fn open(data: Vec<u8>) -> Result<OwnedMovie> {
        let boxed = data.into_boxed_slice();
        // SAFETY: `boxed` outlives the returned Movie (it is stored in
        // this struct and dropped after it), and its allocation never
        // moves, so the borrowed slices inside Movie stay valid.
        let movie: Movie<'static> = unsafe {
            let m = Movie::open(&boxed)?;
            std::mem::transmute::<Movie<'_>, Movie<'static>>(m)
        };
        Ok(OwnedMovie {
            movie,
            data: boxed,
        })
    }
}

// NOTE: there is deliberately no Deref to Movie<'static>: Sample is
// Copy and Track is Clone, so 'static slices could escape this
// struct and dangle after drop.  Every accessor instead returns
// views whose lifetime is bound to &self, which keeps the internal
// 'static storage sound: no reference to the buffer can outlive
// the owner through safe code.
impl OwnedMovie {
    pub fn tracks(&self) -> &[Track<'_>] {
        &self.movie.tracks
    }
    pub fn samples(&self) -> &[Sample<'_>] {
        &self.movie.samples
    }
    pub fn cues(&self) -> &[CuePoint] {
        &self.movie.cues
    }
    pub fn doc_type(&self) -> &str {
        &self.movie.doc_type
    }
    pub fn timestamp_scale_ns(&self) -> u64 {
        self.movie.timestamp_scale_ns
    }
    pub fn duration_ns(&self) -> Option<f64> {
        self.movie.duration_ns
    }
    pub fn video_track(&self) -> Option<&Track<'_>> {
        self.movie.video_track()
    }
    pub fn audio_track(&self) -> Option<&Track<'_>> {
        self.movie.audio_track()
    }
    pub fn track_index(&self, number: u64) -> Option<usize> {
        self.movie.track_index(number)
    }
    pub fn frame_decoder(&self, track: usize) -> Result<FrameDecoder> {
        self.movie.frame_decoder(track)
    }
    pub fn sample_at_or_after(&self, track: usize, pts_ns: i64) -> Option<usize> {
        self.movie.sample_at_or_after(track, pts_ns)
    }
}

impl<'a> Movie<'a> {
    /// Index (into `samples`) of the first sample of track `track`
    /// whose presentation time is at or after `pts_ns` (smallest such
    /// pts; earliest in file order on ties), for seek-by-time callers.
    pub fn sample_at_or_after(&self, track: usize, pts_ns: i64) -> Option<usize> {
        self.samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.track == track && s.pts_ns >= pts_ns)
            .min_by_key(|(_, s)| s.pts_ns)
            .map(|(i, _)| i)
    }
}

/// IEEE CRC-32 (reflected, polynomial 0xEDB88320) over `data`.
fn crc32(data: &[u8]) -> u32 {
    #[cfg(test)]
    tests::count_work(data.len());
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// If the master element at `start..end` begins with a CRC-32 element
/// (id 0xBF, 4-byte value), verifies it against the remaining bytes
/// and returns the offset just past it; otherwise returns `start`.
fn skip_crc(data: &[u8], start: usize, end: usize) -> Result<usize> {
    if let Some(first) = read_element(data, start, end)? {
        if first.id == 0xBF && first.size == 4 {
            // Cut off by the end of the parent.
            if first.end - first.start < 4 {
                return Err(Error::Truncated("CRC-32 element overruns parent"));
            }
            // The CRC-32 element value is stored little-endian.
            let stored =
                u32::from_le_bytes(data[first.start..first.start + 4].try_into().unwrap());
            let computed = crc32(&data[first.end..end.min(data.len())]);
            if computed != stored {
                return Err(Error::CrcMismatch);
            }
            return Ok(first.end);
        }
    }
    Ok(start)
}

/// Parses one Segment: scans Info/Tracks (appending tracks), records
/// cluster ranges, then demuxes the clusters with this segment's
/// tracks (`track_base` is where they start in `movie.tracks`). Returns where the
/// segment ends.
fn parse_segment<'a>(data: &'a [u8], seg: &Elem, movie: &mut Movie<'a>) -> Result<usize> {
    let track_base = movie.tracks.len();
    let mut clusters: Vec<Elem> = Vec::new();
    let mut duration_units: Option<f64> = None;
    let mut raw_cues: Vec<(u64, u64, u64, Option<u64>, Option<u64>)> = Vec::new();
    // Info and tracks have checksums of their own. That of the segment is for
    // the clusters as well, which are played with errors, too.
    let mut pos = after_crc(data, seg.start, seg.end);
    while pos < seg.end {
        let child = match read_element(data, pos, seg.end) {
            Ok(Some(child)) if known_in_segment(child.id) || child.is_whole() => child,
            // Damage. Everything else that is of use is in the clusters
            // (RFC 9559, 5.1.3: each one can be decoded without the others).
            _ => match next_start(data, pos + 1, seg.end) {
                Some(next) => {
                    pos = next;
                    continue;
                }
                None => {
                    pos = seg.end;
                    break;
                }
            },
        };
        // One of unknown size ends where the next one starts (RFC 8794, 6.2).
        if seg.size == UNKNOWN_SIZE && matches!(child.id, ID_EBML | ID_SEGMENT) {
            break;
        }
        match child.id {
            ID_INFO => {
                let mut p = skip_crc(data, child.start, child.end)?;
                while let Some(f) = read_element(data, p, child.end)? {
                    match f.id {
                        ID_TIMESTAMP_SCALE => {
                            let v = elem_uint(data, &f);
                            if v > 0 {
                                movie.timestamp_scale_ns = v;
                            }
                        }
                        ID_DURATION => {
                            duration_units = Some(elem_float(data, &f));
                        }
                        _ => {}
                    }
                    p = f.end;
                    if f.size == UNKNOWN_SIZE {
                        break;
                    }
                }
            }
            ID_TRACKS => {
                let tracks = parse_tracks(data, &child, &mut movie.private_budget)?;
                movie.tracks.extend(tracks);
                if movie.tracks.len() > MAX_TRACKS {
                    return Err(Error::Truncated("track list, which has over 1000"));
                }
            }
            ID_CLUSTER => {
                let (end, next) = cluster_end(data, &child, seg.end);
                // What is read of it and what is next are never the same.
                debug_assert!(child.start <= end && end <= next && child.pos < next);
                clusters.push(Elem { end, ..child });
                pos = next;
                continue;
            }
            ID_CUES => {
                let (room, before) = (MAX_CUES - movie.cues.len(), raw_cues.len());
                match parse_cues(data, &child, seg.pos, room, &mut raw_cues) {
                    Err(Error::Truncated(TOO_MANY_CUES)) => {
                        return Err(Error::Truncated(TOO_MANY_CUES));
                    }
                    // Nothing that is needed to play the file.
                    Err(_) => raw_cues.truncate(before),
                    Ok(()) => {}
                }
            }
            _ => {}
        }
        pos = child.end;
        if child.size == UNKNOWN_SIZE {
            break;
        }
    }
    for cluster in &clusters {
        parse_cluster(data, cluster, track_base, movie)?;
    }
    // Convert with the segment's final TimestampScale, wherever the
    // Duration element sat relative to TimestampScale in the Info.
    if let Some(units) = duration_units {
        movie.duration_ns = Some(units * movie.timestamp_scale_ns as f64);
    }
    for (units, track_number, cluster_offset, relative, block) in raw_cues {
        movie.cues.push(CuePoint {
            time_ns: (units as i64).saturating_mul(movie.timestamp_scale_ns as i64),
            track_number,
            cluster_offset,
            relative_offset: relative,
            block_number: block,
        });
    }
    Ok(if seg.size == UNKNOWN_SIZE { pos } else { seg.end })
}

/// [`skip_crc`] without a look at the checksum.
fn after_crc(data: &[u8], start: usize, end: usize) -> usize {
    match read_element(data, start, end) {
        Ok(Some(first)) if first.id == 0xBF => first.end,
        _ => start,
    }
}

/// Where there is something to play again at or after `pos`.
fn next_start(data: &[u8], pos: usize, limit: usize) -> Option<usize> {
    let rest = data.get(pos..limit)?;
    let found = (0..rest.len()).find(|&at| starts_again(&rest[at..]));
    #[cfg(test)]
    tests::count_work(found.unwrap_or(rest.len()));
    found.map(|at| pos + at)
}

/// Where a cluster ends, and where to read on. Its size says so unless it is
/// unknown or something else is in that place than there can be.
fn cluster_end(data: &[u8], cluster: &Elem, limit: usize) -> (usize, usize) {
    let follows = |pos: usize| {
        pos == limit
            || matches!(read_element(data, pos, limit), Ok(Some(e)) if known_in_segment(e.id))
    };
    if cluster.size != UNKNOWN_SIZE && cluster.is_whole() && follows(cluster.end) {
        return (cluster.end, cluster.end);
    }
    let mut pos = cluster.start;
    let mut last = pos;
    while let Ok(Some(child)) = read_element(data, pos, cluster.end) {
        if belongs_to_segment(child.id) {
            return (pos, pos);
        }
        // Nothing in a cluster can be of unknown size, and something unknown has
        // to be followed by something known (RFC 8794, 6.2).
        if !child.is_whole() || child.size == UNKNOWN_SIZE {
            break;
        }
        if !belongs_to_cluster(child.id) {
            let next = read_element(data, child.end, cluster.end).ok().flatten();
            let known = next.is_some_and(|e| belongs_to_cluster(e.id) || belongs_to_segment(e.id));
            if !known && child.end < cluster.end {
                break;
            }
        }
        last = pos;
        pos = child.end;
    }
    if follows(pos) {
        return (pos, pos);
    }
    // The size of the last one can be what is wrong, and cover what comes next.
    // Then that is not a part of this cluster.
    let next = next_start(data, last + 1, limit).unwrap_or(limit);
    (pos.min(next), next)
}

/// Parses a Cues element into (time units, track, absolute cluster
/// offset, relative offset, block number) rows, of which `out` can have `room`.
fn parse_cues(
    data: &[u8],
    cues: &Elem,
    segment_pos: usize,
    room: usize,
    out: &mut Vec<(u64, u64, u64, Option<u64>, Option<u64>)>,
) -> Result<()> {
    let mut pos = skip_crc(data, cues.start, cues.end)?;
    while let Some(cp) = read_element(data, pos, cues.end)? {
        if cp.id == ID_CUE_POINT {
            let mut time_units = 0u64;
            let mut rows: Vec<(u64, u64, Option<u64>, Option<u64>)> = Vec::new();
            let mut p = skip_crc(data, cp.start, cp.end)?;
            while let Some(f) = read_element(data, p, cp.end)? {
                if f.id == ID_CUE_TIME {
                    time_units = elem_uint(data, &f);
                } else if f.id == ID_CUE_TRACK_POSITIONS {
                    let mut track_number = 0u64;
                    let mut cluster_rel = 0u64;
                    let mut relative = None;
                    let mut block = None;
                    let mut q = skip_crc(data, f.start, f.end)?;
                    while let Some(g) = read_element(data, q, f.end)? {
                        match g.id {
                            ID_CUE_TRACK => track_number = elem_uint(data, &g),
                            ID_CUE_CLUSTER_POSITION => cluster_rel = elem_uint(data, &g),
                            ID_CUE_RELATIVE_POSITION => relative = Some(elem_uint(data, &g)),
                            ID_CUE_BLOCK_NUMBER => block = Some(elem_uint(data, &g)),
                            _ => {}
                        }
                        q = g.end;
                        if g.size == UNKNOWN_SIZE {
                            break;
                        }
                    }
                    if out.len() + rows.len() >= room {
                        return Err(Error::Truncated(TOO_MANY_CUES));
                    }
                    rows.push((
                        track_number,
                        (segment_pos as u64).saturating_add(cluster_rel),
                        relative,
                        block,
                    ));
                }
                p = f.end;
                if f.size == UNKNOWN_SIZE {
                    break;
                }
            }
            for (track_number, cluster_offset, relative, block) in rows {
                out.push((time_units, track_number, cluster_offset, relative, block));
            }
        }
        pos = cp.end;
        if cp.size == UNKNOWN_SIZE {
            break;
        }
    }
    Ok(())
}

/// Walks one Cluster element, appending its samples to the movie.
/// `cluster_ts` is in TimestampScale units.
fn parse_cluster<'a>(
    data: &'a [u8],
    cluster: &Elem,
    track_base: usize,
    movie: &mut Movie<'a>,
) -> Result<()> {
    let mut cluster_units: i64 = 0;
    let mut pos = after_crc(data, cluster.start, cluster.end);
    // What cannot be read ends the cluster, and a block that is not all there
    // is left out.
    while let Ok(Some(child)) = read_element(data, pos, cluster.end) {
        match child.id {
            ID_CLUSTER_TIMESTAMP => {
                cluster_units = elem_uint(data, &child) as i64;
            }
            ID_SIMPLE_BLOCK if child.is_whole() => {
                let payload = &data[child.start..child.end.min(data.len())];
                parse_block(payload, cluster_units, None, 0, track_base, movie);
            }
            ID_BLOCK_GROUP => {
                let mut block: Option<&'a [u8]> = None;
                let mut duration_ns: Option<u64> = None;
                let mut discard_padding_ns: i64 = 0;
                let mut p = after_crc(data, child.start, child.end);
                while let Ok(Some(f)) = read_element(data, p, child.end) {
                    match f.id {
                        ID_BLOCK if f.is_whole() => {
                            block = Some(&data[f.start..f.end.min(data.len())]);
                        }
                        ID_BLOCK_DURATION => {
                            duration_ns =
                                Some(
                                    elem_uint(data, &f)
                                        .saturating_mul(movie.timestamp_scale_ns),
                                );
                        }
                        ID_DISCARD_PADDING => {
                            discard_padding_ns = elem_int(data, &f);
                        }
                        _ => {}
                    }
                    p = f.end;
                    if f.size == UNKNOWN_SIZE {
                        break;
                    }
                }
                if let Some(payload) = block {
                    parse_block(
                        payload,
                        cluster_units,
                        duration_ns,
                        discard_padding_ns,
                        track_base,
                        movie,
                    );
                }
            }
            _ => {}
        }
        if movie.samples.len() > max_samples(data.len()) {
            return Err(Error::Truncated("sample list, which is too long for the file"));
        }
        pos = child.end;
        if child.size == UNKNOWN_SIZE {
            break;
        }
    }
    Ok(())
}

/// Parses one Block/SimpleBlock payload into samples.
fn parse_block<'a>(
    payload: &'a [u8],
    cluster_units: i64,
    duration_ns: Option<u64>,
    discard_padding_ns: i64,
    track_base: usize,
    movie: &mut Movie<'a>,
) {
    let tracks = &movie.tracks[track_base..];
    let scale = movie.timestamp_scale_ns;
    let length = payload.len();
    let padding = discard_padding_ns;
    let frames = parse_frames(payload, length, cluster_units, duration_ns, padding, tracks, scale);
    if let Frames::Found(frames) = frames {
        movie.samples.extend(frames.into_iter().map(|frame| Sample {
            track: track_base + frame.track,
            track_number: frame.track_number,
            stored: &payload[frame.start..frame.start + frame.size],
            pts_ns: frame.pts_ns,
            duration_ns: frame.duration_ns,
            keyframe: frame.keyframe,
            discardable: frame.discardable,
            discard_padding_ns: frame.discard_padding_ns,
        }));
    }
}

/// One frame of a block.
struct BlockFrame {
    /// Index into the tracks of the segment.
    track: usize,
    track_number: u64,
    /// Place in the payload of the block.
    start: usize,
    size: usize,
    pts_ns: i64,
    duration_ns: Option<u64>,
    keyframe: bool,
    discardable: bool,
    discard_padding_ns: i64,
}

enum Frames {
    /// Every one is inside the payload.
    Found(Vec<BlockFrame>),
    /// The header goes on after the bytes that were given.
    Short,
    /// The block is malformed, or belongs to no track.
    Bad,
}

/// Finds the frames in a payload of `length` bytes, of which `payload` has at
/// least the header: track vint, int16 timecode, flags and lacing header.
fn parse_frames(
    payload: &[u8],
    length: usize,
    cluster_units: i64,
    duration_ns: Option<u64>,
    discard_padding_ns: i64,
    tracks: &[Track],
    timestamp_scale_ns: u64,
) -> Frames {
    let Ok((track_number, thlen)) = read_vint_unsigned(payload, 0) else {
        return Frames::Short;
    };
    if thlen + 3 > payload.len() {
        return Frames::Short;
    }
    let Some(track) = tracks.iter().position(|t| t.number == track_number) else {
        return Frames::Bad;
    };
    let timecode = i16::from_be_bytes([payload[thlen], payload[thlen + 1]]) as i64;
    let flags = payload[thlen + 2];
    let keyframe = flags & 0x80 != 0;
    // Block flag bit 0 (Discardable): per the Matroska spec this
    // block is not referenced by any other block and may be dropped
    // by consumers that do not need it for presentation.
    let discardable = flags & 0x01 != 0;
    let lacing = (flags >> 1) & 0x03;
    let mut cursor = thlen + 3;
    let pts_ns =
        (cluster_units.saturating_add(timecode)).saturating_mul(timestamp_scale_ns as i64);

    let mut frame_sizes: Vec<usize> = Vec::new();
    if lacing == 0 {
        frame_sizes.push(length - cursor);
    } else {
        if cursor >= payload.len() {
            return Frames::Short;
        }
        let count = payload[cursor] as usize + 1;
        cursor += 1;
        match lacing {
            1 => {
                // Xiph lacing: each size is stored as a run of 255s
                // terminated by a byte < 255.
                for _ in 0..count - 1 {
                    let mut size = 0usize;
                    loop {
                        if cursor >= payload.len() {
                            return Frames::Short;
                        }
                        let b = payload[cursor] as usize;
                        cursor += 1;
                        size += b;
                        if b < 255 {
                            break;
                        }
                    }
                    frame_sizes.push(size);
                }
            }
            2 => {
                // Fixed-size lacing: all frames share the remainder.
                let each = (length - cursor) / count;
                // A handful of bytes would become 256 empty samples.
                if each == 0 {
                    return Frames::Bad;
                }
                for _ in 0..count {
                    frame_sizes.push(each);
                }
            }
            _ => {
                // EBML lacing: first size unsigned vint, then signed
                // deltas from the previous size.
                let Ok((first, used)) = read_vint_unsigned(payload, cursor) else {
                    return Frames::Short;
                };
                cursor += used;
                let mut prev = first as i64;
                frame_sizes.push(first as usize);
                for _ in 1..count - 1 {
                    let Ok((delta, used)) = read_vint_signed(payload, cursor) else {
                        return Frames::Short;
                    };
                    cursor += used;
                    prev = prev.saturating_add(delta);
                    if prev < 0 {
                        return Frames::Bad;
                    }
                    frame_sizes.push(prev as usize);
                }
            }
        }
        // Fixed-size lacing already accounted for every frame; the
        // others leave the last frame as the remainder.
        if frame_sizes.len() < count {
            let Some(used) = frame_sizes
                .iter()
                .try_fold(0usize, |a, &sz| a.checked_add(sz))
            else {
                return Frames::Bad;
            };
            let rest = cursor
                .checked_add(used)
                .map(|u| length.saturating_sub(u))
                .unwrap_or(0);
            frame_sizes.push(rest);
        }
    }

    // Validate the whole block before emitting anything, so a
    // malformed lace header cannot leave partial samples behind.
    // (Checked arithmetic: hostile lace sizes can overflow usize.)
    let Some(total) = frame_sizes
        .iter()
        .try_fold(0usize, |a, &sz| a.checked_add(sz))
    else {
        return Frames::Bad;
    };
    if cursor.checked_add(total).map_or(true, |end| end > length) {
        return Frames::Bad;
    }

    // Per-lace timestamp step: the track DefaultDuration when present,
    // else an even split of the BlockGroup duration.
    let lace_step_ns: i64 = {
        let t = &tracks[track];
        if t.default_duration_ns > 0 {
            t.default_duration_ns as i64
        } else if let Some(d) = duration_ns {
            (d / frame_sizes.len().max(1) as u64) as i64
        } else {
            0
        }
    };
    let mut frames = Vec::with_capacity(frame_sizes.len());
    for (i, size) in frame_sizes.iter().enumerate() {
        // Positive DiscardPadding trims the end of the block (the last
        // lace frame), negative padding trims the start (the first frame).
        let padding = if frame_sizes.len() == 1 {
            discard_padding_ns
        } else if i + 1 == frame_sizes.len() && discard_padding_ns > 0 {
            discard_padding_ns
        } else if i == 0 && discard_padding_ns < 0 {
            discard_padding_ns
        } else {
            0
        };
        frames.push(BlockFrame {
            track,
            track_number,
            start: cursor,
            size: *size,
            pts_ns: pts_ns.saturating_add((i as i64).saturating_mul(lace_step_ns)),
            duration_ns: if i == 0 { duration_ns } else { None },
            keyframe,
            discardable,
            discard_padding_ns: padding,
        });
        cursor += size;
    }
    Frames::Found(frames)
}

fn parse_tracks<'a>(data: &'a [u8], tracks: &Elem, budget: &mut Budget) -> Result<Vec<Track<'a>>> {
    let mut out = Vec::new();
    let mut pos = skip_crc(data, tracks.start, tracks.end)?;
    while let Some(entry) = read_element(data, pos, tracks.end)? {
        if entry.id == ID_TRACK_ENTRY {
            if out.len() == MAX_TRACKS {
                return Err(Error::Truncated("track list, which has over 1000"));
            }
            out.push(parse_track_entry(data, &entry, budget)?);
        }
        pos = entry.end;
        if entry.size == UNKNOWN_SIZE {
            break;
        }
    }
    Ok(out)
}

fn parse_colour(data: &[u8], colour: &Elem, track: &mut Track) -> Result<()> {
    let mut pos = skip_crc(data, colour.start, colour.end)?;
    while let Some(e) = read_element(data, pos, colour.end)? {
        let value = elem_uint(data, &e).min(255) as u8;
        match e.id {
            ID_PRIMARIES => track.color[0] = value,
            ID_TRANSFER => track.color[1] = value,
            ID_MATRIX => track.color[2] = value,
            ID_RANGE => track.full_range = value == 2,
            ID_MAX_CLL | ID_MAX_FALL => {
                let light = track.content_light.get_or_insert([0; 2]);
                light[(e.id - ID_MAX_CLL) as usize] = elem_uint(data, &e).min(65535) as u16;
            }
            ID_MASTERING => track.mastering = parse_mastering(data, &e)?,
            _ => {}
        }
        pos = e.end;
        if e.size == UNKNOWN_SIZE {
            break;
        }
    }
    Ok(())
}

/// `None` unless all of it is there.
fn parse_mastering(data: &[u8], master: &Elem) -> Result<Option<[f64; 10]>> {
    let mut values = [f64::NAN; 10];
    let mut pos = skip_crc(data, master.start, master.end)?;
    while let Some(e) = read_element(data, pos, master.end)? {
        if let Some(value) = e.id.checked_sub(ID_PRIMARY_R_X).and_then(|i| values.get_mut(i as usize)) {
            *value = elem_float(data, &e);
        }
        pos = e.end;
        if e.size == UNKNOWN_SIZE {
            break;
        }
    }
    Ok(Some(values).filter(|values| values.iter().all(|v| v.is_finite())))
}

fn parse_track_entry<'a>(data: &'a [u8], entry: &Elem, budget: &mut Budget) -> Result<Track<'a>> {
    let mut encodings = None;
    let mut track = Track {
        number: 0,
        uid: 0,
        kind: TrackKind::Other(0),
        codec_id: String::new(),
        codec_private: Cow::Borrowed(&[]),
        encodings: Encodings::default(),
        width: 0,
        height: 0,
        color: [2; 3],
        full_range: false,
        mastering: None,
        content_light: None,
        sample_rate: 0.0,
        channels: 1,
        bit_depth: 0,
        default_duration_ns: 0,
        codec_delay_ns: 0,
        enabled: true,
        // FlagDefault defaults to 1 in the Matroska spec.
        is_default: true,
    };
    let mut pos = skip_crc(data, entry.start, entry.end)?;
    while let Some(f) = read_element(data, pos, entry.end)? {
        match f.id {
            ID_TRACK_NUMBER => track.number = elem_uint(data, &f),
            ID_TRACK_UID => track.uid = elem_uint(data, &f),
            ID_TRACK_TYPE => {
                track.kind = match elem_uint(data, &f) {
                    1 => TrackKind::Video,
                    2 => TrackKind::Audio,
                    17 => TrackKind::Subtitle,
                    other => TrackKind::Other(other),
                }
            }
            ID_CODEC_ID => track.codec_id = elem_string(data, &f),
            ID_CODEC_PRIVATE => {
                track.codec_private = Cow::Borrowed(&data[f.start..f.end.min(data.len())]);
            }
            ID_CONTENT_ENCODINGS => encodings = Some(f),
            ID_DEFAULT_DURATION => track.default_duration_ns = elem_uint(data, &f),
            ID_CODEC_DELAY => track.codec_delay_ns = elem_uint(data, &f),
            ID_FLAG_ENABLED => track.enabled = elem_uint(data, &f) != 0,
            ID_FLAG_DEFAULT => track.is_default = elem_uint(data, &f) != 0,
            ID_VIDEO => {
                let mut p = skip_crc(data, f.start, f.end)?;
                while let Some(v) = read_element(data, p, f.end)? {
                    match v.id {
                        ID_PIXEL_WIDTH => track.width = elem_uint(data, &v) as u32,
                        ID_PIXEL_HEIGHT => track.height = elem_uint(data, &v) as u32,
                        ID_COLOUR => parse_colour(data, &v, &mut track)?,
                        _ => {}
                    }
                    p = v.end;
                    if v.size == UNKNOWN_SIZE {
                        break;
                    }
                }
            }
            ID_AUDIO => {
                let mut p = skip_crc(data, f.start, f.end)?;
                while let Some(v) = read_element(data, p, f.end)? {
                    match v.id {
                        ID_SAMPLING_FREQUENCY => track.sample_rate = elem_float(data, &v),
                        ID_CHANNELS => track.channels = elem_uint(data, &v) as u32,
                        ID_BIT_DEPTH => track.bit_depth = elem_uint(data, &v) as u32,
                        _ => {}
                    }
                    p = v.end;
                    if v.size == UNKNOWN_SIZE {
                        break;
                    }
                }
            }
            _ => {}
        }
        pos = f.end;
        if f.size == UNKNOWN_SIZE {
            break;
        }
    }
    if track.channels == 0 {
        track.channels = 1;
    }
    // The `CodecPrivate` can be one of the things that were changed.
    if let Some(element) = encodings {
        track.encodings = Encodings::parse(data, &element, &mut track.codec_private, budget)?;
    }
    Ok(track)
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local!(static WORK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

    /// Counts elements read, and bytes that something reads or copies.
    pub fn count_work(n: usize) {
        WORK.with(|work| work.set(work.get() + n));
    }

    fn vint_id(id: &[u8]) -> Vec<u8> {
        id.to_vec()
    }
    fn vint_size(size: u64) -> Vec<u8> {
        // Shortest-width size encoding (marker bit + value).
        for len in 1..=8usize {
            let max = (1u64 << (7 * len)) - 2;
            if size <= max {
                let marker = 1u64 << (8 * len - len);
                let v = marker | size;
                return v.to_be_bytes()[(8 - len)..].to_vec();
            }
        }
        unreachable!()
    }
    fn elem(id: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut v = vint_id(id);
        v.extend_from_slice(&vint_size(payload.len() as u64));
        v.extend_from_slice(payload);
        v
    }
    fn uint_elem(id: &[u8], v: u64) -> Vec<u8> {
        let bytes = if v == 0 {
            vec![0u8]
        } else {
            let n = (8 - (v.leading_zeros() / 8)) as usize;
            v.to_be_bytes()[(8 - n)..].to_vec()
        };
        elem(id, &bytes)
    }

    /// The size of the last child lies behind the end of its parent, and says
    /// that it is unknown.
    #[test]
    fn an_element_header_across_the_end_of_its_parent_is_an_error() {
        let colour = [0x55, 0xB0, 0x82, 0x55, 0xB1]; // MatrixCoefficients
        let width = [0x81, 0xB0]; // PixelWidth
        let video = [&[0xE0, 0x85][..], &colour].concat();
        for (track, after) in [
            (video, vec![0xFF, 0, 0, 0]),
            ([&[0xE0][..], &width].concat(), vec![0xFF, 0, 0, 0]),
            ([&[0xE0][..], &width].concat(), vec![0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0]),
        ] {
            let entry = [&[0xAE, 0x80 | track.len() as u8][..], &track].concat();
            let data = [&entry[..], &after].concat();
            let tracks = Elem {
                pos: 0,
                id: ID_TRACKS,
                size: entry.len() as u64,
                start: 0,
                end: entry.len(),
            };
            assert!(matches!(parse_tracks(&data, &tracks, &mut encoding::MAX_PRIVATES.clone()), Err(Error::Truncated(_))));
        }
    }

    fn sample_file() -> Vec<u8> {
        let mut ebml_payload = elem(&[0x42, 0x82], b"matroska"); // DocType
        ebml_payload.extend_from_slice(&elem(&[0x42, 0x87], &[1])); // DocTypeVersion
        let mut out = elem(&[0x1A, 0x45, 0xDF, 0xA3], &ebml_payload);
        // Segment with unknown size.
        out.extend_from_slice(&[0x18, 0x53, 0x80, 0x67, 0xFF]);
        // Info: TimestampScale 1000000 (default ms).
        let mut info = uint_elem(&[0x2A, 0xD7, 0xB1], 1_000_000);
        info.extend_from_slice(&elem(&[0x44, 0x89], &2.5f64.to_be_bytes()));
        out.extend_from_slice(&elem(&[0x15, 0x49, 0xA9, 0x66], &info));
        // Tracks: HEVC video + AAC audio.
        let mut video = uint_elem(&[0xD7], 1);
        video.extend_from_slice(&uint_elem(&[0x83], 1));
        video.extend_from_slice(&elem(&[0x86], b"V_MPEGH/ISO/HEVC"));
        video.extend_from_slice(&elem(&[0x63, 0xA2], &[0xAA; 4]));
        let mut video_elem = elem(&[0xE0], &{
            let mut v = uint_elem(&[0xB0], 1280);
            v.extend_from_slice(&uint_elem(&[0xBA], 720));
            v
        });
        video.append(&mut video_elem);
        let mut audio = uint_elem(&[0xD7], 2);
        audio.extend_from_slice(&uint_elem(&[0x83], 2));
        audio.extend_from_slice(&uint_elem(&[0x23, 0xE3, 0x83], 5_000_000));
        audio.extend_from_slice(&elem(&[0x86], b"A_AAC"));
        let mut audio_elem = elem(&[0xE1], &{
            let mut a = elem(&[0xB5], &48000.0f32.to_be_bytes());
            a.extend_from_slice(&uint_elem(&[0x9F], 2));
            a
        });
        audio.append(&mut audio_elem);
        let mut tracks_payload = elem(&[0xAE], &video);
        tracks_payload.extend_from_slice(&elem(&[0xAE], &audio));
        out.extend_from_slice(&elem(&[0x16, 0x54, 0xAE, 0x6B], &tracks_payload));
        out
    }

    #[test]
    fn parses_header_info_and_tracks() {
        let data = sample_file();
        assert!(is_mkv(&data));
        let m = Movie::open(&data).unwrap();
        assert_eq!(m.doc_type, "matroska");
        assert_eq!(m.timestamp_scale_ns, 1_000_000);
        assert_eq!(m.duration_ns, Some(2_500_000.0));
        assert_eq!(m.tracks.len(), 2);
        let v = m.video_track().unwrap();
        assert_eq!(v.number, 1);
        assert_eq!(v.kind, TrackKind::Video);
        assert_eq!(v.codec_id, "V_MPEGH/ISO/HEVC");
        assert_eq!((v.width, v.height), (1280, 720));
        assert_eq!(v.codec_private[..], [0xAA; 4]);
        let a = m.audio_track().unwrap();
        assert_eq!(a.number, 2);
        assert_eq!(a.kind, TrackKind::Audio);
        assert_eq!(a.codec_id, "A_AAC");
        assert_eq!(a.sample_rate, 48000.0);
        assert_eq!(a.channels, 2);
        assert_eq!(m.track_index(2), Some(1));
    }

    #[test]
    fn parses_clusters_blocks_and_lacing() {
        let mut data = sample_file();
        // Cluster at 40 (ms units): video keyframe, video frame, and a
        // BlockGroup with an Xiph-laced audio block.
        let mut cluster = uint_elem(&[0xE7], 40);
        let mut sb = vec![0x81u8, 0, 0, 0x80];
        sb.extend_from_slice(b"FRAME1");
        cluster.extend_from_slice(&elem(&[0xA3], &sb));
        let mut sb2 = vec![0x81u8, 0, 33, 0x00];
        sb2.extend_from_slice(b"FRAME2");
        cluster.extend_from_slice(&elem(&[0xA3], &sb2));
        let mut block = vec![0x82u8, 0, 0, 0x82, 1, 2]; // track 2, Xiph lacing, 2 frames, first size 2
        block.extend_from_slice(b"AABBB");
        let mut group = elem(&[0xA1], &block);
        group.extend_from_slice(&uint_elem(&[0x9B], 20));
        cluster.extend_from_slice(&elem(&[0xA0], &group));
        let mut sb3 = vec![0x81u8, 0, 40, 0x01]; // discardable, tc=40
        sb3.extend_from_slice(b"DROPME");
        cluster.extend_from_slice(&elem(&[0xA3], &sb3));
        data.extend_from_slice(&elem(&[0x1F, 0x43, 0xB6, 0x75], &cluster));

        let m = Movie::open(&data).unwrap();
        assert_eq!(m.samples.len(), 5);
        assert_eq!(m.samples[0].track, 0);
        assert_eq!(m.samples[0].stored, b"FRAME1");
        assert_eq!(m.samples[0].pts_ns, 40_000_000);
        assert!(m.samples[0].keyframe);
        assert_eq!(m.samples[1].stored, b"FRAME2");
        assert_eq!(m.samples[1].pts_ns, 73_000_000);
        assert!(!m.samples[1].keyframe);
        assert_eq!(m.samples[2].track, 1);
        assert_eq!(m.samples[2].stored, b"AA");
        assert_eq!(m.samples[2].duration_ns, Some(20_000_000));
        assert_eq!(m.samples[3].stored, b"BBB");
        assert_eq!(m.samples[3].duration_ns, None);
        // Second lace advances by the track DefaultDuration (5 ms).
        assert_eq!(m.samples[3].pts_ns, 45_000_000);
        assert!(!m.samples[2].discardable);
        assert_eq!(m.samples[4].stored, b"DROPME");
        assert!(m.samples[4].discardable);
        assert_eq!(m.samples[4].pts_ns, 80_000_000);
        assert_eq!(m.samples[0].discard_padding_ns, 0);
    }

    #[test]
    fn block_group_discard_padding_is_signed() {
        let mut data = sample_file();
        let mut cluster = uint_elem(&[0xE7], 0);
        // Positive DiscardPadding on the tail block, negative on a front
        // block: both are read as signed big-endian nanoseconds.
        let mut block = vec![0x81u8, 0, 0, 0x80];
        block.extend_from_slice(b"TAILPAD");
        let mut group = elem(&[0xA1], &block);
        group.extend_from_slice(&elem(&[0x75, 0xA2], &100_000_000i64.to_be_bytes()));
        cluster.extend_from_slice(&elem(&[0xA0], &group));
        let mut block2 = vec![0x81u8, 0, 20, 0x80];
        block2.extend_from_slice(b"HEADPAD");
        let mut group2 = elem(&[0xA1], &block2);
        group2.extend_from_slice(&elem(&[0x75, 0xA2], &(-2_902_494i64).to_be_bytes()));
        cluster.extend_from_slice(&elem(&[0xA0], &group2));
        data.extend_from_slice(&elem(&[0x1F, 0x43, 0xB6, 0x75], &cluster));
        let m = Movie::open(&data).unwrap();
        assert_eq!(m.samples.len(), 2);
        assert_eq!(m.samples[0].discard_padding_ns, 100_000_000);
        assert_eq!(m.samples[1].discard_padding_ns, -2_902_494);
    }

    fn track_entry_elem(number: u64) -> Vec<u8> {
        let mut t = uint_elem(&[0xD7], number);
        t.extend_from_slice(&uint_elem(&[0x83], 1));
        t.extend_from_slice(&elem(&[0x86], b"V_VP9"));
        elem(&[0xAE], &t)
    }
    fn tracks_elem(number: u64) -> Vec<u8> {
        elem(&[0x16, 0x54, 0xAE, 0x6B], &track_entry_elem(number))
    }
    fn segment_elem(children: &[Vec<u8>]) -> Vec<u8> {
        let mut p = Vec::new();
        for c in children {
            p.extend_from_slice(c);
        }
        elem(&[0x18, 0x53, 0x80, 0x67], &p)
    }
    fn simple_block(track_vint: u8, tc: i16, flags: u8, data: &[u8]) -> Vec<u8> {
        let mut b = vec![track_vint];
        b.extend_from_slice(&tc.to_be_bytes());
        b.push(flags);
        b.extend_from_slice(data);
        elem(&[0xA3], &b)
    }
    fn cluster_elem(children: &[Vec<u8>]) -> Vec<u8> {
        let mut p = uint_elem(&[0xE7], 0);
        for c in children {
            p.extend_from_slice(c);
        }
        elem(&[0x1F, 0x43, 0xB6, 0x75], &p)
    }
    fn ebml_header_elem() -> Vec<u8> {
        elem(&[0x1A, 0x45, 0xDF, 0xA3], &elem(&[0x42, 0x82], b"matroska"))
    }

    #[test]
    fn multiple_segments_and_tracks_after_cluster() {
        let mut data = ebml_header_elem();
        data.extend_from_slice(&segment_elem(&[
            tracks_elem(1),
            cluster_elem(&[simple_block(0x81, 0, 0x80, b"SEG1")]),
        ]));
        // Another document, whose cluster precedes its Tracks element.
        data.extend_from_slice(&ebml_header_elem());
        data.extend_from_slice(&segment_elem(&[
            cluster_elem(&[simple_block(0x87, 0, 0x80, b"SEG2")]),
            tracks_elem(7),
        ]));
        let m = Movie::open(&data).unwrap();
        assert_eq!(m.tracks.len(), 2);
        assert_eq!(m.tracks[0].number, 1);
        assert_eq!(m.tracks[1].number, 7);
        assert_eq!(m.samples.len(), 2);
        assert_eq!(m.samples[0].stored, b"SEG1");
        assert_eq!(m.samples[0].track, 0);
        assert_eq!(m.samples[1].stored, b"SEG2");
        assert_eq!(m.samples[1].track, 1);
        let indexed = IndexedMovie::open_bytes(data).unwrap();
        assert_eq!(indexed.tracks().len(), 2);
        let tracks: Vec<usize> = indexed.places().iter().map(|place| place.track).collect();
        assert_eq!(tracks, [0, 1]);
        // Live streams have segments of unknown size.
        let mut live = Vec::new();
        for name in [b"ONE", b"TWO"] {
            live.extend_from_slice(&ebml_header_elem());
            live.extend_from_slice(&[0x18, 0x53, 0x80, 0x67, 0xFF]);
            live.extend_from_slice(&tracks_elem(1));
            live.extend_from_slice(&cluster_elem(&[simple_block(0x81, 0, 0x80, name)]));
        }
        let m = Movie::open(&live).unwrap();
        let samples: Vec<_> = m.samples.iter().map(|s| (s.track, s.stored)).collect();
        assert_eq!(samples, [(0, &b"ONE"[..]), (1, b"TWO")]);
        let indexed = IndexedMovie::open_bytes(live).unwrap();
        let tracks: Vec<usize> = indexed.places().iter().map(|place| place.track).collect();
        assert_eq!(tracks, [0, 1]);
    }

    #[test]
    fn crc32_element_is_verified() {
        // Known-answer check for the shared implementation.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        let with_crc = |id: &[u8], payload: &[u8]| {
            elem(id, &[&elem(&[0xBF], &crc32(payload).to_le_bytes()), payload].concat())
        };
        let info = with_crc(&[0x15, 0x49, 0xA9, 0x66], &uint_elem(&[0x2A, 0xD7, 0xB1], 500_000));
        let children = [info, tracks_elem(1)].concat();
        let mut data = ebml_header_elem();
        data.extend_from_slice(&with_crc(&[0x18, 0x53, 0x80, 0x67], &children));
        let m = Movie::open(&data).unwrap();
        assert_eq!(m.timestamp_scale_ns, 500_000);
        // Corrupting a covered byte must be reported.
        let mut bad = data.clone();
        let at = bad.windows(3).position(|w| w == [0x07, 0xA1, 0x20]).unwrap();
        bad[at + 2] ^= 0xFF;
        assert!(matches!(Movie::open(&bad), Err(Error::CrcMismatch)));
        // But for the whole segment, which is no reason not to play the rest.
        let mut bad = data.clone();
        *bad.last_mut().unwrap() ^= 1;
        assert!(Movie::open(&bad).is_ok());
    }

    #[test]
    fn crc_element_overrunning_parent_is_an_error_not_a_panic() {
        // Info payload begins with a CRC-32 element header claiming
        // 4 payload bytes, but the Info element ends after 1 of them
        // (more segment data follows, so the buffer itself is long
        // enough): verification must error, not slice out of range.
        let info = elem(&[0x15, 0x49, 0xA9, 0x66], &[0xBF, 0x84, 0xAA]);
        let mut data = ebml_header_elem();
        data.extend_from_slice(&segment_elem(&[info, tracks_elem(1)]));
        assert!(matches!(
            Movie::open(&data),
            Err(Error::Truncated("CRC-32 element overruns parent"))
        ));
    }

    #[test]
    fn parses_fixed_size_lacing_without_extra_frame() {
        let mut data = ebml_header_elem();
        // Track 1 (video) + one fixed-laced block: 3 frames of 3 bytes.
        let mut block = vec![0x81u8, 0, 0, 0x84, 2]; // track 1, tc 0, keyframe+fixed lacing, count-1 = 2
        block.extend_from_slice(b"AAABBBCCC");
        let cluster = cluster_elem(&[elem(&[0xA3], &block)]);
        data.extend_from_slice(&segment_elem(&[tracks_elem(1), cluster]));
        let m = Movie::open(&data).unwrap();
        assert_eq!(m.samples.len(), 3);
        assert_eq!(m.samples[0].stored, b"AAA");
        assert_eq!(m.samples[1].stored, b"BBB");
        assert_eq!(m.samples[2].stored, b"CCC");
        assert!(m.samples.iter().all(|s| s.keyframe));
    }

    #[test]
    fn ebml_lacing_huge_sizes_do_not_overflow() {
        // EBML lacing with count=255, first size 2^56-1 and maximal
        // positive deltas: the lace-size sum overflows usize in the
        // old code (debug panic / release wrap).  The block must be
        // dropped whole, with no samples emitted.
        let mut data = ebml_header_elem();
        let mut block = vec![0x81u8, 0, 0, 0x86, 254]; // track 1, EBML lacing
        block.extend_from_slice(&[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
        for _ in 0..253 {
            block.extend_from_slice(&[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
        }
        let cluster = cluster_elem(&[elem(&[0xA3], &block)]);
        data.extend_from_slice(&segment_elem(&[tracks_elem(1), cluster]));
        let m = Movie::open(&data).unwrap();
        assert!(m.samples.is_empty());
    }

    #[test]
    fn duration_uses_final_timestamp_scale_regardless_of_order() {
        // Duration element precedes TimestampScale in Info: the
        // conversion must still use the segment's final scale.
        let mut info = elem(&[0x44, 0x89], &2.5f64.to_be_bytes());
        info.extend_from_slice(&uint_elem(&[0x2A, 0xD7, 0xB1], 500_000));
        let mut data = ebml_header_elem();
        data.extend_from_slice(&segment_elem(&[
            elem(&[0x15, 0x49, 0xA9, 0x66], &info),
            tracks_elem(1),
        ]));
        let m = Movie::open(&data).unwrap();
        assert_eq!(m.duration_ns, Some(1_250_000.0));
    }

    #[test]
    fn mutation_fuzz_never_panics() {
        // Deterministic pseudo-random mutations (flips and truncations)
        // of two synthetic files: open() must return Ok or Err, never
        // panic, whatever bytes it is fed.
        let mut base = sample_file();
        let mut cluster = uint_elem(&[0xE7], 40);
        cluster.extend_from_slice(&simple_block(0x81, 0, 0x80, b"FRAME1"));
        cluster.extend_from_slice(&simple_block(0x82, 33, 0x82, b"\x01\x05AABBBCCC"));
        base.extend_from_slice(&elem(&[0x1F, 0x43, 0xB6, 0x75], &cluster));
        assert!(Movie::open(&base).is_ok());

        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut read = 0;
        for _ in 0..4000 {
            let mut data = base.clone();
            let flips = 1 + (next() % 8) as usize;
            for _ in 0..flips {
                let at = (next() as usize) % data.len();
                data[at] ^= (next() as u8).max(1);
            }
            if next() % 3 == 0 {
                let cut = (next() as usize) % data.len();
                data.truncate(cut);
            }
            let _ = Movie::open(&data);
            if let Ok(mut movie) = IndexedMovie::open_bytes(data) {
                read += (0..movie.places().len()).filter(|&i| movie.read(i).is_ok()).count();
            }
        }
        // It does not just refuse them.
        assert!(read > 1000, "{read}");
        // Pure random buffers of varying length must also be safe.
        for len in [0usize, 1, 3, 4, 7, 16, 64, 129] {
            let mut data = vec![0u8; len];
            for b in data.iter_mut() {
                *b = next() as u8;
            }
            let _ = Movie::open(&data);
        }
    }

    fn samples_of(data: &[u8]) -> Vec<(usize, i64, Option<u64>, bool, bool, i64, Vec<u8>)> {
        let mut movie = IndexedMovie::open_bytes(data.to_vec()).unwrap();
        let places = movie.places().to_vec();
        let read = |(i, p): (usize, Place)| {
            let data = movie.read(i).unwrap();
            (p.track, p.pts_ns, p.duration_ns, p.keyframe, p.discardable, p.discard_padding_ns, data)
        };
        places.into_iter().enumerate().map(read).collect()
    }

    /// Two tracks and clusters with every kind of lacing.
    fn laced_file(size: impl Fn(&[u8], &[u8]) -> Vec<u8>) -> Vec<u8> {
        let laced = |flags: u8, header: &[u8], frames: usize| {
            let mut block = vec![0x82, 0, 5, flags];
            block.extend(header);
            block.extend((0..frames).map(|i| i as u8));
            block
        };
        let blocks = [
            laced(0x80, &[], 9000),
            laced(0x02, &[2, 255, 45, 200], 900),
            laced(0x04, &[3], 400),
            laced(0x07, &[2, 0x40 | 1, 0x2c, 0x5f, 0xff], 1000),
        ];
        let mut segment = tracks_elem(2);
        for (index, block) in blocks.iter().enumerate() {
            let mut cluster = uint_elem(&[0xE7], 40 * index as u64);
            cluster.extend(elem(&[0xA3], block));
            let mut group = elem(&[0xA1], block);
            group.extend(uint_elem(&[0x9B], 12));
            group.extend(elem(&[0x75, 0xA2], &[0xff, 0x38]));
            cluster.extend(elem(&[0xA0], &group));
            segment.extend(size(&[0x1F, 0x43, 0xB6, 0x75], &cluster));
        }
        let mut file = ebml_header_elem();
        file.extend(size(&[0x18, 0x53, 0x80, 0x67], &segment));
        file
    }

    #[test]
    fn an_index_finds_the_samples_of_the_whole_file() {
        let data = laced_file(|id, content| elem(id, content));
        let movie = Movie::open(&data).unwrap();
        let whole: Vec<_> = movie
            .samples
            .iter()
            .map(|s| {
                let padding = s.discard_padding_ns;
                let data = s.stored.to_vec();
                (s.track, s.pts_ns, s.duration_ns, s.keyframe, s.discardable, padding, data)
            })
            .collect();
        assert!(whole.len() > 16 && whole.iter().any(|sample| sample.5 == -200));
        assert!(samples_of(&data) == whole);
        let indexed = IndexedMovie::open_bytes(data.clone()).unwrap();
        assert_eq!(indexed.tracks().len(), movie.tracks.len());

        // The same with sizes that the writer did not know.
        let unknown = laced_file(|id, content| {
            let mut out = id.to_vec();
            out.extend([0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
            out.extend(content);
            out
        });
        assert!(samples_of(&unknown) == whole);

        // And of a file that was cut off, all that it still has.
        let cut = samples_of(&unknown[..unknown.len() - 1500]);
        assert!(cut == whole[..whole.len() - 6]);
    }

    #[test]
    fn parses_cues_index() {
        let header = ebml_header_elem();
        let tracks = tracks_elem(1);
        // Offset from the Segment element start: 4-byte ID + 1-byte
        // size (payload < 127 bytes here) + the Tracks element.
        let cluster_rel = 5 + tracks.len() as u64;
        let cluster = cluster_elem(&[simple_block(0x81, 40, 0x80, b"KEY")]);
        let mut positions = uint_elem(&[0xF7], 1);
        positions.extend_from_slice(&uint_elem(&[0xF1], cluster_rel));
        positions.extend_from_slice(&uint_elem(&[0xF0], 12));
        positions.extend_from_slice(&uint_elem(&[0x53, 0x78], 1));
        let mut cue_point = uint_elem(&[0xB3], 40);
        cue_point.extend_from_slice(&elem(&[0xB7], &positions));
        let cues = elem(&[0x1C, 0x53, 0xBB, 0x6B], &elem(&[0xBB], &cue_point));
        let mut data = header.clone();
        data.extend_from_slice(&segment_elem(&[tracks, cluster, cues]));
        let m = Movie::open(&data).unwrap();
        assert_eq!(m.cues.len(), 1);
        let cue = m.cues[0];
        assert_eq!(cue.time_ns, 40_000_000);
        assert_eq!(cue.track_number, 1);
        let seg_pos = header.len() as u64;
        let cluster_at = data
            .windows(4)
            .position(|w| w == [0x1F, 0x43, 0xB6, 0x75])
            .unwrap() as u64;
        assert_eq!(cue.cluster_offset, cluster_at);
        assert_eq!(cluster_at, seg_pos + cluster_rel);
        assert_eq!(cue.relative_offset, Some(12));
        assert_eq!(cue.block_number, Some(1));
        // Seek helper finds the keyframe sample at its timecode.
        assert_eq!(m.sample_at_or_after(0, 40_000_000), Some(0));
        assert_eq!(m.sample_at_or_after(0, 40_000_001), None);
    }

    #[test]
    fn owned_movie_open_file_round_trips() {
        let data = sample_file();
        let owned = OwnedMovie::open(data.clone()).unwrap();
        assert_eq!(owned.tracks().len(), 2);
        assert_eq!(owned.video_track().unwrap().codec_id, "V_MPEGH/ISO/HEVC");
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/mkv_owned_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("owned.mkv");
        std::fs::write(&path, &data).unwrap();
        let from_file = OwnedMovie::open_file(path.to_str().unwrap()).unwrap();
        assert_eq!(from_file.tracks().len(), 2);
        assert_eq!(from_file.audio_track().unwrap().sample_rate, 48000.0);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_non_mkv_and_bad_doctype() {
        assert_eq!(Movie::open(b"\x00\x01\x02\x03xxxx").unwrap_err(), Error::NotMkv);
        let mut bad = sample_file();
        // Corrupt the DocType string in place.
        let pos = bad.windows(8).position(|w| w == b"matroska").unwrap();
        bad[pos..pos + 8].copy_from_slice(b"notmatr0");
        assert_eq!(
            Movie::open(&bad).unwrap_err(),
            Error::UnsupportedDocType("notmatr0".to_string())
        );
    }

    /// An element of eight size bytes, with any size.
    fn claims(id: &[u8], size: usize, payload: &[u8]) -> Vec<u8> {
        [id, &[1], &(size as u64).to_be_bytes()[1..], payload].concat()
    }

    /// Many elements in a row that all say they go on to the end of the file,
    /// so that each but for the limit would have all after it for a payload.
    fn overlapping(count: usize, id: &[u8], front: &[u8], inner: Option<&[u8]>) -> Vec<u8> {
        let one = |after: usize| match inner {
            None => claims(id, front.len() + after, front),
            Some(inner) => {
                // The parent ends early, its child does not.
                let child = claims(inner, front.len() + after, front);
                claims(id, child.len(), &child)
            }
        };
        let len = one(0).len();
        (0..count).rev().flat_map(|left| one(left * len)).collect()
    }

    #[test]
    fn work_is_linear_when_children_reach_past_their_parents() {
        const CLUSTER: &[u8] = &[0x1F, 0x43, 0xB6, 0x75];
        const SEGMENT: &[u8] = &[0x18, 0x53, 0x80, 0x67];
        let measure = |children: &[Vec<u8>], whole: bool| {
            let children = children.concat();
            let body = if whole { claims(SEGMENT, children.len(), &children) } else { children };
            let file = [ebml_header_elem(), body].concat();
            WORK.with(|work| work.set(0));
            let samples = Movie::open(&file).map_or(0, |movie| movie.samples.len());
            (WORK.with(|work| work.get()), file.len(), samples)
        };
        let block = [0x81, 0, 0, 0x80, 1];
        type Make<'a> = &'a dyn Fn(usize) -> (Vec<Vec<u8>>, bool);
        let cases: [(&str, Make); 9] = [
            ("block groups in small clusters", &|n| {
                let groups = overlapping(n, &[0xA0], &block, Some(&[0xA1]));
                let len = groups.len() / n;
                let clusters = groups.chunks(len).flat_map(|group| elem(CLUSTER, group));
                (vec![tracks_elem(1), clusters.collect()], true)
            }),
            ("block groups with one end", &|n| {
                let mut tail = [&simple_block(0x81, 0, 0x80, b"x")[..], &[0]].concat();
                for _ in 0..n.min(4000) / 2 {
                    let group = claims(&[0xA0], tail.len(), &[]);
                    let time = uint_elem(&[0xE7], 1);
                    tail.splice(0..0, [&[0x1F, 0x43, 0xB6, 0x75, 0xFF][..], &time, &group].concat());
                }
                (vec![tracks_elem(1), tail], true)
            }),
            ("simple blocks in small clusters", &|n| {
                (vec![tracks_elem(1), overlapping(n, CLUSTER, &block, Some(&[0xA3]))], true)
            }),
            ("clusters in small segments", &|n| {
                let tail = simple_block(0x81, 0, 0x80, b"x").repeat(n);
                let front = [&tracks_elem(1)[..], &claims(CLUSTER, 60 * n, &[])].concat();
                let segments = claims(SEGMENT, front.len(), &front).repeat(n);
                (vec![segments, tail], false)
            }),
            ("cue points", &|n| {
                let points = overlapping(n, &[0xBB], &[0xB3, 0x81, 1], Some(&[0xB7]));
                (vec![elem(&[0x1C, 0x53, 0xBB, 0x6B], &points)], true)
            }),
            ("cue times", &|n| {
                let points = overlapping(n, &[0xBB], &[7; 9], Some(&[0xB3]));
                (vec![elem(&[0x1C, 0x53, 0xBB, 0x6B], &points)], true)
            }),
            ("codec names", &|n| {
                let entries = overlapping(n, &[0xAE], b"A_ALAC", Some(&[0x86]));
                let len = entries.len() / n;
                let tracks = entries.chunks(len * 900).next().map(<[u8]>::to_vec);
                (vec![elem(&[0x16, 0x54, 0xAE, 0x6B], &tracks.unwrap_or_default()), [0xEC, 0x81, 0].repeat(n)], true)
            }),
            ("checksums", &|n| {
                (vec![tracks_elem(1), overlapping(n, CLUSTER, &[0xBF, 0x84, 1, 2, 3, 4], None)], true)
            }),
            ("elements of unknown size", &|n| {
                let one = [&[0x1F, 0x43, 0xB6, 0x75, 0xFF, 0xA0, 0xFF, 0xA1, 0x85][..], &block].concat();
                (vec![tracks_elem(1), one.repeat(n)], true)
            }),
        ];
        for (name, make) in cases {
            let run = |n| {
                let (children, whole) = make(n);
                measure(&children, whole)
            };
            let (small, large) = (run(2000), run(8000));
            assert!(large.0 <= 5 * small.0 + 1000, "{name}: {small:?} {large:?}");
            for (work, len, samples) in [small, large] {
                // Four levels, each of which can have a checksum.
                assert!(work <= 5 * len && samples <= len, "{name}: {work} for {len} bytes");
            }
        }
    }

    #[test]
    fn a_child_ends_with_its_parent() {
        // A block of 20 bytes in a cluster that ends after three of them is not
        // whole, and not played.
        let block = claims(&[0xA3], 24, &[0x81, 0, 0, 0x80, 1, 2, 3]);
        let cluster = elem(&[0x1F, 0x43, 0xB6, 0x75], &block);
        let next = cluster_elem(&[simple_block(0x81, 5, 0x80, &[9; 20])]);
        let file = [ebml_header_elem(), segment_elem(&[tracks_elem(1), cluster, next])].concat();
        let movie = Movie::open(&file).unwrap();
        let data: Vec<_> = movie.samples.iter().map(|sample| sample.stored).collect();
        assert_eq!(data, [&[9; 20]]);
        // Sizes that do not fit into 32 bits, or into anything.
        for size in [1 << 32, (1 << 56) - 2] {
            let blocks = simple_block(0x81, 5, 0x80, &[9; 20]);
            let cluster = claims(&[0x1F, 0x43, 0xB6, 0x75], size, &blocks);
            let file = [ebml_header_elem(), segment_elem(&[tracks_elem(1), cluster])].concat();
            assert_eq!(Movie::open(&file).unwrap().samples.len(), 1);
        }
    }

    /// The data of all samples, which both readers have to agree on.
    fn played(file: &[u8]) -> Vec<Vec<u8>> {
        let mut index = IndexedMovie::open_bytes(file.to_vec()).unwrap();
        let count = index.places().len();
        let indexed: Vec<_> = (0..count).map(|i| index.read(i).unwrap()).collect();
        let movie = Movie::open(file).unwrap();
        let samples: Vec<_> = movie.samples.iter().map(|sample| sample.stored.to_vec()).collect();
        assert_eq!(samples, indexed);
        samples
    }

    /// Ten clusters of five blocks each, whose samples are all different.
    fn ten_clusters(unknown: bool) -> Vec<u8> {
        let clusters = (0..10u8).map(|c| {
            let blocks = (0..5u8).map(|b| simple_block(0x81, b.into(), 0x80, &[c * 5 + b; 60]));
            let mut children = vec![uint_elem(&[0xE7], c.into())];
            children.extend(blocks);
            let children = children.concat();
            if unknown {
                [&[0x1F, 0x43, 0xB6, 0x75, 0xFF][..], &children].concat()
            } else {
                elem(&[0x1F, 0x43, 0xB6, 0x75], &children)
            }
        });
        let children = [tracks_elem(1), clusters.collect::<Vec<_>>().concat()];
        if unknown {
            let start = [0x18, 0x53, 0x80, 0x67, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
            [&ebml_header_elem()[..], &start, &children.concat()].concat()
        } else {
            [ebml_header_elem(), segment_elem(&children)].concat()
        }
    }

    #[test]
    fn files_that_end_early_play_to_the_last_whole_block() {
        for unknown in [false, true] {
            let file = ten_clusters(unknown);
            let all = played(&file);
            assert_eq!(all.len(), 50);
            let first = file.windows(60).position(|w| w == [0; 60]).unwrap();
            for cut in first..=file.len() {
                let found = played(&file[..cut]);
                let whole = (0..50u8).take_while(|&i| file[..cut].ends_with(&[i; 60]) || file[..cut].windows(61).any(|w| w[..60] == [i; 60]));
                assert_eq!(found, all[..whole.count()], "cut at {cut}");
            }
        }
    }

    #[test]
    fn after_damage_it_goes_on_at_the_next_cluster() {
        for unknown in [false, true] {
            let file = ten_clusters(unknown);
            let clusters: Vec<usize> = (0..file.len()).filter(|&i| file[i..].starts_with(&ID_CLUSTER.to_be_bytes())).collect();
            assert_eq!(clusters.len(), 10);
            for at in clusters[3]..clusters[4] {
                for bad in [0x00, 0x01, 0xFF, file[at] ^ 0x10] {
                    let mut damaged = file.clone();
                    damaged[at] = bad;
                    let found = played(&damaged);
                    // Nothing but this cluster can be missing. If its size is
                    // damaged, or its name, not even that.
                    let mut others = (0..50u8).filter(|i| !(15..20).contains(i));
                    let kept = others.all(|i| found.contains(&vec![i; 60]));
                    assert!(kept, "byte {} is {bad:x}", at - clusters[3]);
                }
            }
            // Junk before the tracks, as in test4 of the official files.
            let tracks = file.windows(4).position(|w| w == ID_TRACKS.to_be_bytes()).unwrap();
            let mut junk = file.clone();
            junk.splice(tracks..tracks, [0x0A; 99]);
            if unknown {
                assert_eq!(played(&junk), played(&file));
            }
            // A hole with zeros, and with the start of a cluster that is none.
            let mut hole = file.clone();
            hole[clusters[3] + 20..clusters[6] + 2].fill(0);
            hole[clusters[4]..clusters[4] + 4].copy_from_slice(&ID_CLUSTER.to_be_bytes());
            let found = played(&hole);
            assert!(found.len() >= 30 && found[found.len() - 15..] == played(&file)[35..]);
        }
    }

    /// Whatever the damage, both readers find the same, and neither looks at the
    /// file more than a few times.
    #[test]
    fn damaged_files_take_no_more_work_than_others() {
        let files = [ten_clusters(false), ten_clusters(true)];
        let mut state = 0x9E37_79B9u32;
        let mut next = |n: usize| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as usize % n
        };
        let mut found = 0;
        for run in 0..30_000 {
            let mut file = files[run % 2].clone();
            for _ in 0..1 + next(4) {
                let at = next(file.len() - 8);
                match next(5) {
                    0 => file[at] ^= 1 << next(8),
                    1 => file[at] = next(256) as u8,
                    // Another cluster, group or block that says it goes far.
                    2 => {
                        let id = [&[0x1F, 0x43, 0xB6, 0x75][..], &[0xA0], &[0xA3]][next(3)];
                        let claim = claims(id, next(5000), &[]);
                        file.splice(at..at, claim);
                    }
                    3 => file.truncate(at.max(60)),
                    _ => {
                        let to = (at + next(200)).min(file.len());
                        let part = file[at..to].to_vec();
                        file.splice(at..at, part);
                    }
                }
                if file.len() < 70 {
                    break;
                }
            }
            WORK.with(|work| work.set(0));
            let movie = Movie::open(&file);
            let work = WORK.with(|work| work.get());
            assert!(work <= 8 * file.len() + 100, "{work} for {} bytes", file.len());
            let index = IndexedMovie::open_bytes(file.clone());
            let (Ok(movie), Ok(index)) = (&movie, &index) else {
                let errors = (movie.err(), index.err());
                assert!(matches!(errors, (Some(_), Some(_))), "{errors:?}");
                continue;
            };
            let place = |s: &Sample| s.stored.as_ptr() as usize - file.as_ptr() as usize;
            let samples = movie.samples.iter().map(|s| (s.pts_ns, place(s), s.stored.len()));
            let places = index.places().iter().map(|p| (p.pts_ns, p.offset as usize, p.size));
            let (samples, places): (Vec<_>, Vec<_>) = (samples.collect(), places.collect());
            let same = samples.iter().zip(&places).take_while(|(a, b)| a == b).count();
            let (a, b) = (samples.get(same), places.get(same));
            assert!(a.is_none() && b.is_none(), "run {run}, sample {same}: {a:?} {b:?}");
            found += movie.samples.len();
        }
        assert!(found > 500_000, "{found}");
    }

    #[test]
    fn few_bytes_do_not_become_many_entries() {
        let open = |children: &[Vec<u8>]| {
            let file = [ebml_header_elem(), segment_elem(children)].concat();
            Movie::open(&file).map(|m| (m.tracks.len(), m.samples.len(), m.cues.len()))
        };
        // 256 frames of one size, of no bytes at all.
        let empty = simple_block(0x81, 0, 0x84, &[255]);
        assert_eq!(open(&[tracks_elem(1), cluster_elem(&[empty])]), Ok((1, 0, 0)));
        // Empty frames with sizes of their own take a byte each.
        let laced = simple_block(0x81, 0, 0x82, &[&[255][..], &[0; 255]].concat());
        let few = cluster_elem(std::slice::from_ref(&laced));
        assert_eq!(open(&[tracks_elem(1), few]), Ok((1, 256, 0)));
        let many = cluster_elem(&[laced.repeat(6000)]);
        assert!(open(&[tracks_elem(1), many]).is_err());

        let entry = elem(&[0xAE], &uint_elem(&[0xD7], 1));
        let tracks = |n| elem(&[0x16, 0x54, 0xAE, 0x6B], &entry.repeat(n));
        assert_eq!(open(&[tracks(1000)]), Ok((1000, 0, 0)));
        assert!(open(&[tracks(1001)]).is_err());
        assert!(open(&[tracks(600), tracks(600)]).is_err());

        let point = elem(&[0xBB], &elem(&[0xB7], &[]).repeat(1000));
        let cues = |n| elem(&[0x1C, 0x53, 0xBB, 0x6B], &point.repeat(n));
        assert_eq!(open(&[cues(1000)]), Ok((0, 0, 1_000_000)));
        assert!(open(&[cues(1001)]).is_err());

        // The limits are those of the file: several of these elements, and
        // several segments, share them.
        assert_eq!(open(&[cues(400), cues(600)]), Ok((0, 0, 1_000_000)));
        assert!(open(&[cues(400), cues(601)]).is_err());
        let segments = |segments: &[Vec<Vec<u8>>]| {
            let segments: Vec<_> = segments.iter().map(|children| segment_elem(children)).collect();
            let file = [ebml_header_elem(), segments.concat()].concat();
            Movie::open(&file).map(|m| (m.tracks.len(), m.samples.len(), m.cues.len()))
        };
        assert_eq!(segments(&[vec![cues(400)], vec![cues(600)]]), Ok((0, 0, 1_000_000)));
        assert!(segments(&[vec![cues(400)], vec![cues(601)]]).is_err());
        assert_eq!(segments(&[vec![tracks(400)], vec![tracks(600)]]), Ok((1000, 0, 0)));
        assert!(segments(&[vec![tracks(400)], vec![tracks(601)]]).is_err());
        let half = || vec![tracks_elem(1), cluster_elem(&[laced.repeat(3000)])];
        assert_eq!(segments(&[half()]), Ok((1, 768_000, 0)));
        assert!(segments(&[half(), half()]).is_err());

        // Names are cut.
        let name = elem(&[0x86], &[b'x'; 5000]);
        let file = [ebml_header_elem(), segment_elem(&[elem(&[0x16, 0x54, 0xAE, 0x6B], &elem(&[0xAE], &name))])];
        assert_eq!(Movie::open(&file.concat()).unwrap().tracks[0].codec_id.len(), 1024);
    }
}
